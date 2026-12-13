"""What the gateway knows about each replica, and the loop that keeps it fresh.

Two sources, because they answer different questions:

* The gateway's own counts, updated on every request. Always current, and the only load
  signal that sees requests sent a moment ago:
  - `in_flight`: requests sent and not yet finished;
  - `pending_prefill_s`: predicted reading time of the requests sent that have not produced
    a first token yet. A new request waits roughly this long before its own reading starts.
* The replica's /metrics page, read every `poll_interval_s`: the queue inside vLLM, how full
  the KV cache is, preemptions, cache size. Up to one interval old.

Each replica also learns how fast it reads prompts (gateway/prefill.py) from the
responses that pass through.

A replica is taken out of routing after `unhealthy_after` failed polls in a row, or at once
when a request to it cannot connect; it comes back on the first good poll.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

from gateway.config import GatewayConfig
from gateway.footprint import FootprintLRU
from gateway.prefill import PrefillCoeffs, PrefillModel
from gateway.vllm_compat import ReplicaMetrics, parse_metrics


@dataclass
class Replica:
    index: int
    url: str
    healthy: bool = True
    in_flight: int = 0  # requests the gateway has sent and not yet finished
    pending_prefill_s: float = 0.0  # predicted reading time of requests not yet answering
    prefilling: int = 0  # requests sent that have not started answering (admission's W)
    queued_prefill_s: float = 0.0  # predicted reading time of turns held at the gateway
    prefill: PrefillModel = field(default_factory=PrefillModel)
    metrics: ReplicaMetrics = field(default_factory=ReplicaMetrics)
    metrics_at: float | None = None  # time.monotonic() of the last good poll
    failed_polls: int = 0
    # which sessions this replica probably still holds; None = assume home always remembers
    lru: FootprintLRU | None = None
    # running totals from responses passing through the gateway
    requests: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0

    @property
    def name(self) -> str:
        return f"r{self.index}"

    @property
    def block_size(self) -> int:
        return self.metrics.block_size or 64

    @property
    def answering(self) -> int:
        """Requests past their first token, i.e. decoding: these slow down while it reads."""
        return max(0, self.in_flight - self.prefilling)

    def snapshot(self) -> dict[str, object]:
        m = self.metrics
        return {
            "name": self.name,
            "url": self.url,
            "healthy": self.healthy,
            "in_flight": self.in_flight,
            "running": m.running,
            "waiting": m.waiting,
            "kv_usage": round(m.kv_usage, 4),
            "kv_capacity_tokens": m.kv_capacity_tokens,
            "preemptions": m.preemptions,
            "metrics_age_s": (
                round(time.monotonic() - self.metrics_at, 3) if self.metrics_at else None
            ),
            "pending_prefill_s": round(self.pending_prefill_s, 3),
            "answering": self.answering,
            "sessions_tracked": len(self.lru) if self.lru is not None else None,
            "prefilling": self.prefilling,
            "queued_prefill_s": round(self.queued_prefill_s, 3),
            "prefill_model": {
                **{k: float(v) for k, v in vars(self.prefill.coeffs).items()},
                "samples": self.prefill.n_samples,
                "fitted": self.prefill.fitted,
            },
            "requests": self.requests,
            "hit_rate": self.cached_tokens / self.prompt_tokens if self.prompt_tokens else None,
        }


class ReplicaPool:
    def __init__(
        self, cfg: GatewayConfig, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.cfg = cfg
        self._transport = transport
        seed = PrefillCoeffs(cfg.prefill_seed_c0, cfg.prefill_seed_a, cfg.prefill_seed_b)
        self.replicas = [
            Replica(
                i,
                u.rstrip("/"),
                prefill=PrefillModel(PrefillCoeffs(**vars(seed))),
                lru=FootprintLRU() if cfg.affinity_eviction_aware else None,
            )
            for i, u in enumerate(cfg.replicas)
        ]
        self._task: asyncio.Task[None] | None = None
        self._client: httpx.AsyncClient | None = None
        self.after_poll: list[Callable[[], None]] = []  # e.g. admission: room may have appeared

    def healthy(self) -> list[Replica]:
        return [r for r in self.replicas if r.healthy]

    def mark_failed(self, r: Replica) -> None:
        """A request could not connect: stop routing to it until a poll succeeds."""
        r.healthy = False
        r.failed_polls = max(r.failed_polls, self.cfg.unhealthy_after)

    async def poll_one(self, r: Replica) -> None:
        assert self._client is not None
        try:
            resp = await self._client.get(f"{r.url}/metrics")
            resp.raise_for_status()
            r.metrics = parse_metrics(resp.text)
            r.metrics_at = time.monotonic()
            r.failed_polls = 0
            r.healthy = True
        except (httpx.HTTPError, ValueError):
            r.failed_polls += 1
            if r.failed_polls >= self.cfg.unhealthy_after:
                r.healthy = False

    async def poll_all(self) -> None:
        await asyncio.gather(*(self.poll_one(r) for r in self.replicas))

    async def _loop(self) -> None:
        while True:
            await self.poll_all()
            for hook in self.after_poll:
                hook()
            await asyncio.sleep(self.cfg.poll_interval_s)

    async def start(self) -> None:
        self._client = httpx.AsyncClient(timeout=self.cfg.poll_timeout_s, transport=self._transport)
        await self.poll_all()  # route on real data from the first request
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        if self._client is not None:
            await self._client.aclose()
