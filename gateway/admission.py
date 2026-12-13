"""Continue-first admission: when replicas are busy, half-finished jobs go first.

vLLM serves requests first come, first served. A turn that resumes a half-finished job
(after a tool call) therefore waits behind brand-new jobs, and every such wait stretches
the job's total time. The gateway fixes the order without touching vLLM, by holding
requests back while a replica is busy:

* A replica is busy when at least `W` requests sent to it have not started answering yet
  (queued in vLLM or still reading their prompt). The gateway counts these itself
  (`Replica.prefilling`), so the number is never stale; vLLM's num_requests_waiting from
  the last poll is a floor.
* Two queues at the gateway: continuing turns (turn 2 onward of a session) and new ones
  (first turns).
* A continuing turn is routed on arrival (its home matters) and waits for that replica.
  A new turn waits in one shared queue and goes to whichever replica has room (the policy
  picks among those).
* Whenever there is room, it goes, in order: to a new turn that has waited longer than
  `T_max` (promoted: new jobs are delayed, never starved), then to continuing turns, then
  to the oldest new turn.

Whoever lets a request through also counts it in `prefilling`, so room taken in one pass
is seen by the next. With `enabled: false` every request is let through at once (the E4 vs
E5 ablation); `prefilling` is still counted, for the policies.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from gateway.policies import Policy, RouteRequest
from gateway.policies.base import expected_cached_tokens
from gateway.replicas import Replica, ReplicaPool


@dataclass(eq=False)
class Waiter:
    req: RouteRequest
    cls: str  # "new" | "continuing"
    exclude: frozenset[int]
    future: asyncio.Future[Replica]
    est_prefill_s: float = 0.0  # continuing: predicted reading time on its replica
    arrived: float = field(default_factory=time.monotonic)


class Admission:
    def __init__(
        self,
        pool: ReplicaPool,
        policy: Policy,
        enabled: bool,
        max_waiting: int,
        t_max_s: float,
        on_admit: Callable[[str, float, bool], None] | None = None,
    ) -> None:
        self.pool = pool
        self.policy = policy
        self.enabled = enabled
        self.max_waiting = max_waiting  # W
        self.t_max_s = t_max_s  # gateway (wall-clock) seconds
        self.continuing: dict[int, deque[Waiter]] = {r.index: deque() for r in pool.replicas}
        self.new: deque[Waiter] = deque()
        self._on_admit = on_admit  # (class, seconds waited, promoted)

    # --- state ------------------------------------------------------------------------
    def has_room(self, rep: Replica) -> bool:
        waiting = max(rep.prefilling, int(rep.metrics.waiting))
        return rep.healthy and waiting < self.max_waiting

    def queued(self) -> dict[str, int]:
        return {"new": len(self.new), "continuing": sum(len(q) for q in self.continuing.values())}

    def _room(self, exclude: frozenset[int]) -> list[Replica]:
        return [r for r in self.pool.healthy() if r.index not in exclude and self.has_room(r)]

    # --- entry point --------------------------------------------------------------------
    async def acquire(self, req: RouteRequest, exclude: frozenset[int] = frozenset()) -> Replica:
        """Wait until this request may be sent; return the replica to send it to.

        Raises LookupError when no healthy replica is left.
        """
        candidates = [r for r in self.pool.healthy() if r.index not in exclude]
        if not candidates:
            raise LookupError("no healthy replica")
        cls = req.session.priority if req.session is not None else "new"
        if not self.enabled:
            return self._let_through(self.policy.choose(req, candidates), cls, 0.0, False)

        loop = asyncio.get_running_loop()
        if cls == "continuing":
            rep = self.policy.choose(req, candidates)
            if self.has_room(rep) and not self.continuing[rep.index] and self._promoted() is None:
                return self._let_through(rep, cls, 0.0, False)
            w = Waiter(req, cls, exclude, loop.create_future(), est_prefill_s=_est(req, rep))
            self.continuing[rep.index].append(w)
            rep.queued_prefill_s += w.est_prefill_s
        else:
            room = self._room(exclude)
            if room and not self.new:
                return self._let_through(self.policy.choose(req, room), cls, 0.0, False)
            w = Waiter(req, cls, exclude, loop.create_future())
            self.new.append(w)
        try:
            return await w.future
        except asyncio.CancelledError:  # the client gave up while waiting
            self._forget(w)
            raise

    # --- handing out room ---------------------------------------------------------------
    def pump(self) -> None:
        """Give freed room to waiters. Called whenever room may have appeared."""
        if not self.enabled:
            return
        self._reroute_from_unhealthy()
        while self._pump_once():
            pass

    def _pump_once(self) -> bool:
        # 1. a new turn that waited too long goes first
        w = self._promoted()
        if w is not None:
            room = self._room(w.exclude)
            if room:
                self.new.remove(w)
                self._resolve(w, self.policy.choose(w.req, room), promoted=True)
                return True
        # 2. continuing turns, on their own replicas
        served = False
        for rep in self.pool.replicas:
            q = self.continuing[rep.index]
            while q and q[0].future.done():
                q.popleft()
            if q and self.has_room(rep):
                w = q.popleft()
                rep.queued_prefill_s = max(0.0, rep.queued_prefill_s - w.est_prefill_s)
                self._resolve(w, rep, promoted=False)
                served = True
        if served:
            return True
        # 3. the oldest new turn that has somewhere to go
        for w in list(self.new):
            if w.future.done():
                self.new.remove(w)
                continue
            room = self._room(w.exclude)
            if room:
                self.new.remove(w)
                self._resolve(w, self.policy.choose(w.req, room), promoted=False)
                return True
        return False

    def _promoted(self) -> Waiter | None:
        while self.new and self.new[0].future.done():
            self.new.popleft()
        if self.new and time.monotonic() - self.new[0].arrived > self.t_max_s:
            return self.new[0]
        return None

    def _resolve(self, w: Waiter, rep: Replica, promoted: bool) -> None:
        self._let_through(rep, w.cls, time.monotonic() - w.arrived, promoted)
        w.future.set_result(rep)

    def _let_through(self, rep: Replica, cls: str, waited: float, promoted: bool) -> Replica:
        rep.prefilling += 1  # the caller sends it now; decremented at its first token
        if self._on_admit is not None:
            self._on_admit(cls, waited, promoted)
        return rep

    def _reroute_from_unhealthy(self) -> None:
        for rep in self.pool.replicas:
            q = self.continuing[rep.index]
            if rep.healthy or not q:
                continue
            moving = [w for w in q if not w.future.done()]
            q.clear()
            rep.queued_prefill_s = 0.0
            for w in moving:
                candidates = [r for r in self.pool.healthy() if r.index not in w.exclude]
                if not candidates:
                    w.future.set_exception(LookupError("no healthy replica"))
                    continue
                target = self.policy.choose(w.req, candidates)
                w.est_prefill_s = _est(w.req, target)
                target.queued_prefill_s += w.est_prefill_s
                self.continuing[target.index].append(w)

    def _forget(self, w: Waiter) -> None:
        if w in self.new:
            self.new.remove(w)
        for idx, q in self.continuing.items():
            if w in q:
                q.remove(w)
                rep = self.pool.replicas[idx]
                rep.queued_prefill_s = max(0.0, rep.queued_prefill_s - w.est_prefill_s)


def _est(req: RouteRequest, rep: Replica) -> float:
    return rep.prefill.predict(expected_cached_tokens(req, rep), req.est_prompt_tokens)
