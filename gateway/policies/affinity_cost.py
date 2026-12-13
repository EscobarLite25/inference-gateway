"""affinity_cost: stay on the home replica unless moving is predicted to be faster.

For every healthy replica the policy predicts this turn's time to first token:

    predicted = wait for work already sent there + time to read what it has not cached

* At home, almost the whole prompt is cached, so reading is cheap; the risk is a long wait
  if home is busy.
* Anywhere else, nothing is cached, so the whole prompt is read again. On a T4 that is
  expensive and grows with the square of the length (about 14 s for 9K tokens).

Two refinements, each switchable (off = the phase 4 policy):

* eviction awareness (config `affinity_eviction_aware`): "cached" comes from a guess at
  what each replica still holds (gateway/footprint.py), so a home that has probably
  forgotten the session no longer looks cheap;
* interference (`interference_weight`): a replica's cost also includes the time its reading
  takes away from the requests already answering there (weight x reading x answering).

The session moves only when the best other replica beats home by more than `margin_s`; a
first turn (no home yet) goes wherever it costs least. The same idea as
NVIDIA Dynamo's KV router and llm-d's scorer, but from session history instead of the
engine's cache events.
"""

from __future__ import annotations

import itertools

from gateway.policies.base import Policy, RouteRequest, interference_s, predicted_ttft_s
from gateway.replicas import Replica


class AffinityCost(Policy):
    name = "affinity_cost"

    def __init__(self, margin_s: float = 1.0, interference_weight: float = 0.0) -> None:
        self.margin_s = margin_s
        self.interference_weight = interference_weight
        self._counter = itertools.count()

    def cost(self, req: RouteRequest, r: Replica) -> float:
        c = predicted_ttft_s(req, r)
        if self.interference_weight:
            c += self.interference_weight * interference_s(req, r)
        return c

    def _best(self, req: RouteRequest, replicas: list[Replica]) -> Replica:
        # rotate the starting point so exact ties (an idle cluster) are spread
        start = next(self._counter) % len(replicas)
        rotated = replicas[start:] + replicas[:start]
        return min(rotated, key=lambda r: (round(self.cost(req, r), 6), r.in_flight))

    def choose(self, req: RouteRequest, replicas: list[Replica]) -> Replica:
        home_idx = req.session.home if req.session is not None else None
        home = next((r for r in replicas if r.index == home_idx), None)
        if home is None:  # first turn, or home is down
            return self._best(req, replicas)
        others = [r for r in replicas if r is not home]
        if not others:
            return home
        best = self._best(req, others)
        if self.cost(req, best) + self.margin_s < self.cost(req, home):
            return best
        return home
