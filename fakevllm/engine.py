"""A step-by-step imitation of vLLM's scheduler: continuous batching with chunked prefill.

Each step:
  1. Admit waiting requests first-come-first-served while there is room in the batch
     (max_num_seqs) and in the KV cache. Admission looks up the prefix cache, so cached
     prompt tokens are skipped.
  2. Every decoding request makes one token (taking one token of the step budget, and a new
     block every block_size tokens; if the cache is full the newest request is preempted).
  3. The rest of the budget (max_num_batched_tokens) goes to prefill chunks, oldest first.
  4. The step takes  decode cost(batch) + prefill cost  seconds, where a prefill chunk of c tokens
     starting at position p costs  c / linear rate + q * ((p+c)^2 - p^2)  (attention grows with
     position, so long prompts are read much more slowly; measured on a T4).
A request's first token comes out at the end of the step that finishes its prefill.

No model runs: output tokens are filler. Only timing, cache and queue behaviour are imitated.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import math
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from enum import Enum

from fakevllm.cache import Allocation, PrefixCache, block_hashes
from fakevllm.config import FakeReplicaConfig

FILLER_TOKEN_ID = 1000  # what every generated token is


class State(Enum):
    WAITING = "waiting"
    PREFILL = "prefill"
    DECODE = "decode"
    DONE = "done"


@dataclass(eq=False)
class Request:
    id: str
    prompt_ids: list[int]
    max_tokens: int
    arrival: float
    hashes: list[int] = field(default_factory=list)
    state: State = State.WAITING
    alloc: Allocation | None = None
    cached_tokens: int = 0  # prompt tokens served from cache at (last) admission
    to_compute: int = 0  # tokens left to prefill
    computed: int = 0  # tokens prefilled so far in this admission
    generated: int = 0
    preemptions: int = 0
    error: str | None = None
    scheduled_at: float | None = None  # first admission
    first_token_at: float | None = None
    finished_at: float | None = None
    events: asyncio.Queue[int | None] = field(default_factory=asyncio.Queue)

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)


@dataclass
class EngineStats:
    prompt_tokens: int = 0
    generation_tokens: int = 0
    prefix_queries: int = 0  # prompt tokens looked up in the prefix cache
    prefix_hits: int = 0  # of those, tokens found cached
    preemptions: int = 0
    finished: int = 0


class Engine:
    def __init__(
        self,
        cfg: FakeReplicaConfig,
        on_finish: Callable[[Request], None] | None = None,
        on_evict: Callable[[float], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.cache = PrefixCache(cfg.num_blocks, cfg.block_size, self.now, on_evict)
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.stats = EngineStats()
        self._on_finish = on_finish
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._ids = itertools.count()

    # --- clock: wall time divided by time_scale, so timings look like real seconds ----
    def now(self) -> float:
        return asyncio.get_running_loop().time() / self.cfg.time_scale

    async def _sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds * self.cfg.time_scale)

    # --- lifecycle -----------------------------------------------------------------
    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name="fakevllm-engine")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    # --- public API ------------------------------------------------------------------
    def submit(self, prompt_ids: list[int], max_tokens: int) -> Request:
        req = Request(
            id=f"req-{next(self._ids)}",
            prompt_ids=prompt_ids,
            max_tokens=max(1, max_tokens),
            arrival=self.now(),
            hashes=block_hashes(prompt_ids, self.cfg.block_size),
        )
        self.waiting.append(req)
        self._wake.set()
        return req

    async def stream(self, req: Request) -> AsyncIterator[int]:
        """Yield generated token ids; aborts the request if the consumer stops early."""
        try:
            while True:
                tok = await req.events.get()
                if tok is None:
                    return
                yield tok
        finally:
            if req.state is not State.DONE:
                self.abort(req)

    def abort(self, req: Request) -> None:
        if req in self.waiting:
            self.waiting.remove(req)
        if req in self.running:
            self.running.remove(req)
        self._release(req)
        req.state = State.DONE

    @property
    def num_waiting(self) -> int:
        return len(self.waiting)

    @property
    def num_running(self) -> int:
        return len(self.running)

    # --- scheduling ------------------------------------------------------------------
    def _release(self, req: Request) -> None:
        if req.alloc is not None:
            self.cache.release(req.alloc)
            req.alloc = None

    def _try_admit(self, req: Request) -> bool:
        bs = self.cfg.block_size
        total = req.prompt_len + req.generated  # after a preemption, recompute output too
        hit_blocks = self.cache.match(req.hashes)
        hit = hit_blocks * bs
        if hit >= req.prompt_len:  # vLLM always computes at least the last prompt token
            hit_blocks -= 1
            hit = hit_blocks * bs
        # room for every token so far plus the next one; decode grows it block by block
        anon = math.ceil((total + 1) / bs) - len(req.hashes)
        alloc = self.cache.acquire(req.hashes, anon)
        if alloc is None:
            return False
        req.alloc = alloc
        req.cached_tokens = hit
        req.to_compute = total - hit
        req.computed = 0
        req.state = State.PREFILL
        if req.scheduled_at is None:
            req.scheduled_at = self.now()
            self.stats.prefix_queries += req.prompt_len
            self.stats.prefix_hits += hit
            self.stats.prompt_tokens += req.prompt_len
        return True

    def _admit(self) -> None:
        while self.waiting and len(self.running) < self.cfg.max_num_seqs:
            req = self.waiting[0]
            if not self._try_admit(req):
                break  # first-come-first-served: the head blocks the queue
            self.waiting.popleft()
            self.running.append(req)

    def _preempt_newest(self) -> Request:
        victim = self.running.pop()
        self._release(victim)
        victim.state = State.WAITING
        victim.preemptions += 1
        self.stats.preemptions += 1
        self.waiting.appendleft(victim)
        return victim

    def _decode_step_cost(self, decodes: list[Request]) -> float:
        # the base applies to every step, prefill-only ones too (that is how it was fitted)
        context = sum(r.prompt_len + r.generated for r in decodes)
        return (
            self.cfg.decode_base_s
            + self.cfg.decode_per_seq_s * len(decodes)
            + self.cfg.decode_per_ktok_s * context / 1000
        )

    def _prefill_cost(self, chunks: list[tuple[Request, int]]) -> float:
        if not chunks:
            return 0.0
        cost = self.cfg.prefill_step_overhead_s
        for req, n in chunks:
            start = req.cached_tokens + req.computed
            cost += n / self.cfg.prefill_linear_tok_per_s
            cost += self.cfg.prefill_quadratic_s * ((start + n) ** 2 - start**2)
        return cost

    async def _loop(self) -> None:
        bs = self.cfg.block_size
        while True:
            if not self.running and not self.waiting:
                self._wake.clear()
                await self._wake.wait()
            self._admit()
            if not self.running:  # head of queue cannot fit even in an empty cache
                head = self.waiting.popleft()
                head.state = State.DONE
                head.error = "prompt does not fit in the KV cache"
                head.events.put_nowait(None)
                continue

            # decodes first; each may need a new block
            decodes: list[Request] = []
            for req in list(self.running):
                if req.state is not State.DECODE or req not in self.running:
                    continue
                assert req.alloc is not None
                needed = req.prompt_len + req.generated + 1
                while (len(req.alloc.hashes) + req.alloc.anon) * bs < needed:
                    if self.cache.grow(req.alloc):
                        continue
                    if self._preempt_newest() is req:
                        break
                if req not in self.running:
                    continue
                decodes.append(req)

            budget = self.cfg.max_num_batched_tokens - len(decodes)
            chunks: list[tuple[Request, int]] = []
            for req in self.running:
                if req.state is State.PREFILL and budget > 0:
                    take = min(budget, req.to_compute - req.computed)
                    chunks.append((req, take))
                    budget -= take
            await self._sleep(self._decode_step_cost(decodes) + self._prefill_cost(chunks))
            now = self.now()

            for req in decodes:
                if req.state is State.DECODE:  # not aborted during the step
                    self._emit(req, now)
            for req, n in chunks:
                if req.state is not State.PREFILL:
                    continue
                req.computed += n
                done_tokens = req.cached_tokens + req.computed
                assert req.alloc is not None
                self.cache.mark_computed(req.alloc, min(done_tokens, req.prompt_len) // bs)
                if req.computed >= req.to_compute:
                    req.state = State.DECODE
                    if req.first_token_at is None:
                        req.first_token_at = now
                        self._emit(req, now)

    def _emit(self, req: Request, now: float) -> None:
        req.generated += 1
        self.stats.generation_tokens += 1
        req.events.put_nowait(FILLER_TOKEN_ID)
        if req.generated >= req.max_tokens:
            req.state = State.DONE
            req.finished_at = now
            if req in self.running:
                self.running.remove(req)
            self._release(req)
            self.stats.finished += 1
            req.events.put_nowait(None)
            if self._on_finish:
                self._on_finish(req)
