"""The three baseline policies."""

from __future__ import annotations

import hashlib
import itertools

from gateway.policies.base import Policy, RouteRequest
from gateway.replicas import Replica


class RoundRobin(Policy):
    name = "round_robin"

    def __init__(self) -> None:
        self._counter = itertools.count()

    def choose(self, req: RouteRequest, replicas: list[Replica]) -> Replica:
        return replicas[next(self._counter) % len(replicas)]


class LeastLoaded(Policy):
    """Fewest requests in flight, as counted by the gateway itself (always current).

    Ties go to the shorter vLLM queue, then the emptier KV cache (both from the last poll),
    then round-robin, so an idle cluster still spreads requests instead of piling on r0.
    """

    name = "least_loaded"

    def __init__(self) -> None:
        self._counter = itertools.count()

    def choose(self, req: RouteRequest, replicas: list[Replica]) -> Replica:
        start = next(self._counter)
        n = len(replicas)
        rotated = [replicas[(start + i) % n] for i in range(n)]
        return min(rotated, key=lambda r: (r.in_flight, r.metrics.waiting, r.metrics.kv_usage))


def _score(session_id: str, url: str) -> int:
    digest = hashlib.blake2b(f"{session_id}|{url}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


class SessionHash(Policy):
    """Every turn of a session goes to the same replica, chosen by hashing the session ID.

    Rendezvous hashing: each replica gets a score hash(session, replica) and the highest wins.
    If a replica leaves, only its own sessions move; the rest keep their home. Requests
    without a session ID are spread round-robin.
    """

    name = "session_hash"

    def __init__(self) -> None:
        self._fallback = RoundRobin()

    def choose(self, req: RouteRequest, replicas: list[Replica]) -> Replica:
        if req.session_id is None:
            return self._fallback.choose(req, replicas)
        sid = req.session_id
        return max(replicas, key=lambda r: _score(sid, r.url))
