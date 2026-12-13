"""Async session replay: sessions arrive as a Poisson process, turns follow each other.

* Session k starts at the k-th arrival of a Poisson process with rate `rate` sessions/s.
* Turn n+1 is sent `pre_gap` seconds after turn n's last token, so a slow server stretches
  the whole job, as it would for a real agent.
* Every request carries `X-Session-ID`; the last turn also `X-Session-End: true`.
* Output length is forced with max_tokens + ignore_eos, so every configuration does the
  same work.
* `targets` is a list of base URLs. With one target (the gateway) every request goes there;
  with several, the replayer itself picks one per request (`client_policy`), which stands in
  for a plain load balancer before the gateway exists.
* `timestamp_frac` > 0 (E6) puts a "Current time: ..." line at the top of the system
  prompt of that share of sessions, new on every turn: a deliberate cache break on every
  turn after the first, recorded as `injected_break` so the detector can be checked.
* `time_scale` < 1 runs everything faster (fake replicas must use the same value); all
  reported times are converted back to simulated seconds.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import itertools
import json
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import httpx

from replay.traces import ReplaySession


@dataclass
class TurnRecord:
    session_id: str
    source: str
    turn: int
    target: str
    sent_s: float  # since run start
    ttft_s: float | None
    latency_s: float | None  # send to last token
    est_prompt_tokens: int
    prompt_tokens: int | None
    cached_tokens: int | None
    output_tokens: int
    output_received: int
    pre_gap_s: float
    status: int
    error: str | None = None
    replica: str | None = None  # from the gateway's X-Gateway-Replica header, else the target
    injected_break: bool = False  # E6: this turn's system prompt was changed on purpose
    cache_break_header: str | None = None  # what the gateway's inline detector reported


@dataclass
class SessionRecord:
    session_id: str
    source: str
    n_turns: int
    arrival_s: float
    start_s: float | None
    end_s: float | None
    jct_s: float | None
    ok: bool


@dataclass
class ReplayConfig:
    targets: Sequence[str]
    model: str
    rate: float  # sessions per second
    seed: int = 0
    time_scale: float = 1.0
    client_policy: str = "round_robin"  # with several targets: round_robin | random
    timestamp_frac: float = 0.0  # E6: share of sessions with a changing timestamp on top
    request_timeout_s: float = 600.0


class Replayer:
    def __init__(self, cfg: ReplayConfig) -> None:
        self.cfg = cfg
        self._rr = itertools.cycle(range(len(cfg.targets)))
        self._rnd = random.Random(cfg.seed + 1)
        self.turns: list[TurnRecord] = []
        self.sessions: list[SessionRecord] = []
        self._t0 = 0.0
        self._wall0 = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)

    def stamped(self, session_id: str) -> bool:
        """Deterministic choice of the sessions that get a timestamp (E6)."""
        if self.cfg.timestamp_frac <= 0:
            return False
        h = hashlib.blake2b(f"{self.cfg.seed}:{session_id}".encode(), digest_size=8).digest()
        return int.from_bytes(h, "big") / 2**64 < self.cfg.timestamp_frac

    def _messages(self, s: ReplaySession, i: int) -> list[dict[str, str]]:
        msgs = [dict(m) for m in s.turn_messages(i)]
        if self.stamped(s.session_id):
            now = self._wall0 + dt.timedelta(seconds=self._now())
            line = f"Current time: {now.isoformat(timespec='milliseconds')}\n"
            if msgs and msgs[0].get("role") == "system":
                msgs[0]["content"] = line + (msgs[0].get("content") or "")
            else:
                msgs.insert(0, {"role": "system", "content": line})
        return msgs

    def _now(self) -> float:
        """Simulated seconds since the run started."""
        return (time.perf_counter() - self._t0) / self.cfg.time_scale

    async def _sleep(self, simulated_s: float) -> None:
        if simulated_s > 0:
            await asyncio.sleep(simulated_s * self.cfg.time_scale)

    def _pick_target(self) -> str:
        t = self.cfg.targets
        if len(t) == 1:
            return t[0]
        if self.cfg.client_policy == "random":
            return t[self._rnd.randrange(len(t))]
        return t[next(self._rr)]

    async def _turn(
        self, client: httpx.AsyncClient, s: ReplaySession, i: int, last: bool
    ) -> TurnRecord:
        turn = s.turns[i]
        target = self._pick_target()
        headers = {"X-Session-ID": s.session_id}
        if last:
            headers["X-Session-End"] = "true"
        body = {
            "model": self.cfg.model,
            "messages": self._messages(s, i),
            "max_tokens": turn.output_tokens,
            "ignore_eos": True,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        rec = TurnRecord(
            s.session_id, s.source, i, target, self._now(), None, None,
            turn.est_prompt_tokens, None, None, turn.output_tokens, 0, turn.pre_gap, 0,
        )  # fmt: skip
        rec.injected_break = i > 0 and self.stamped(s.session_id)
        try:
            async with client.stream(
                "POST", f"{target}/v1/chat/completions", json=body, headers=headers
            ) as resp:
                rec.status = resp.status_code
                rec.replica = resp.headers.get("x-gateway-replica", target)
                rec.cache_break_header = resp.headers.get("x-cache-break")
                if resp.status_code != 200:
                    rec.error = (await resp.aread()).decode(errors="replace")[:300]
                    return rec
                async for line in resp.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    d = json.loads(line[6:])
                    if d.get("usage"):
                        u = d["usage"]
                        rec.prompt_tokens = u.get("prompt_tokens")
                        rec.cached_tokens = (u.get("prompt_tokens_details") or {}).get(
                            "cached_tokens"
                        )
                    for ch in d.get("choices") or []:
                        delta = ch.get("delta") or {}
                        if delta.get("content"):
                            rec.output_received += 1
                            if rec.ttft_s is None:
                                rec.ttft_s = self._now() - rec.sent_s
            rec.latency_s = self._now() - rec.sent_s
        except httpx.HTTPError as e:
            rec.error = repr(e)[:300]
        return rec

    async def _session(
        self, client: httpx.AsyncClient, s: ReplaySession, arrival: float
    ) -> SessionRecord:
        await self._sleep(arrival - self._now())
        rec = SessionRecord(s.session_id, s.source, len(s.turns), arrival, None, None, None, True)
        for i, turn in enumerate(s.turns):
            if i > 0:
                await self._sleep(turn.pre_gap)
            tr = await self._turn(client, s, i, last=i == len(s.turns) - 1)
            self.turns.append(tr)
            if rec.start_s is None:
                rec.start_s = tr.sent_s
            if tr.error is not None or tr.latency_s is None:
                rec.ok = False
                break
            rec.end_s = tr.sent_s + tr.latency_s
        if rec.ok and rec.start_s is not None and rec.end_s is not None:
            rec.jct_s = rec.end_s - rec.start_s
        self.sessions.append(rec)
        return rec

    async def run(
        self,
        sessions: Sequence[ReplaySession],
        transport: httpx.AsyncBaseTransport | None = None,  # tests: an in-process app
    ) -> None:
        rnd = random.Random(self.cfg.seed)
        arrivals, t = [], 0.0
        for _ in sessions:
            arrivals.append(t)
            t += rnd.expovariate(self.cfg.rate)
        limits = httpx.Limits(max_connections=None, max_keepalive_connections=200)
        timeout = httpx.Timeout(self.cfg.request_timeout_s * max(self.cfg.time_scale, 0.05))
        async with httpx.AsyncClient(limits=limits, timeout=timeout, transport=transport) as client:
            self._t0 = time.perf_counter()
            await asyncio.gather(
                *(self._session(client, s, a) for s, a in zip(sessions, arrivals, strict=True))
            )

    def turn_rows(self) -> list[dict[str, object]]:
        return [asdict(t) for t in sorted(self.turns, key=lambda t: (t.sent_s, t.session_id))]

    def session_rows(self) -> list[dict[str, object]]:
        return [asdict(s) for s in sorted(self.sessions, key=lambda s: s.arrival_s)]
