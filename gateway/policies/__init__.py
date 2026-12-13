"""Routing policies: given a request and the healthy replicas, pick one.

Phase 3 has the three baselines from the design doc. Each ignores something on purpose:

* round_robin  : ignores both load and cache. The "plain load balancer" baseline.
* least_loaded : looks at load only. Spreads work evenly but scatters a session's turns.
* session_hash : looks at the session only. Every turn of a session lands on the same
                 replica (its cache stays warm) however busy that replica is.

* affinity_cost: weighs the two. Stays home unless another replica is predicted to answer
                 sooner even after reading the whole prompt again (phase 4).
"""

from __future__ import annotations

from gateway.policies.affinity_cost import AffinityCost
from gateway.policies.base import Policy, RouteRequest
from gateway.policies.simple import LeastLoaded, RoundRobin, SessionHash

POLICIES: dict[str, type[Policy]] = {
    "round_robin": RoundRobin,
    "least_loaded": LeastLoaded,
    "session_hash": SessionHash,
    "affinity_cost": AffinityCost,
}


def make_policy(
    name: str, affinity_margin_s: float = 1.0, affinity_interference_weight: float = 0.0
) -> Policy:
    if name == "affinity_cost":
        return AffinityCost(
            margin_s=affinity_margin_s, interference_weight=affinity_interference_weight
        )
    try:
        return POLICIES[name]()
    except KeyError:
        raise ValueError(f"unknown policy {name!r}; choose from {sorted(POLICIES)}") from None


__all__ = ["POLICIES", "Policy", "RouteRequest", "make_policy"]
