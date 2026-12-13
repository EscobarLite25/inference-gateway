"""affinity_cost: stay on the home replica unless moving is predicted to be faster.

For every healthy replica the policy predicts this turn's time to first token:

    predicted = wait for work already sent there + time to read what it has not cached

* At home, almost the whole prompt is cached, so reading is cheap; the risk is a long wait
  if home is busy.
* Anywhere else, nothing is cached, so the whole prompt is read again. On a T4 that is
  expensive and grows with the square of the length (about 14 s for 9K tokens).

The session moves only when the best other replica beats home by more than `margin_s`; a
first turn (no home yet) goes wherever it is predicted to start soonest. The same idea as
NVIDIA Dynamo's KV router and llm-d's scorer, but from session history instead of the
engine's cache events.
"""

from __future__ import annotations

import itertools

from gateway.policies.base import Policy, RouteRequest, predicted_ttft_s
from gateway.replicas import Replica


class AffinityCost(Policy):
    name = "affinity_cost"

    def __init__(self, margin_s: float = 1.0) -> None:
        self.margin_s = margin_s
        self._counter = itertools.count()

    def _best(self, req: RouteRequest, replicas: list[Replica]) -> Replica:
        # rotate the starting point so exact ties (an idle cluster) are spread
        start = next(self._counter) % len(replicas)
        rotated = replicas[start:] + replicas[:start]
        return min(rotated, key=lambda r: (round(predicted_ttft_s(req, r), 6), r.in_flight))

    def choose(self, req: RouteRequest, replicas: list[Replica]) -> Replica:
        home_idx = req.session.home if req.session is not None else None
        home = next((r for r in replicas if r.index == home_idx), None)
        if home is None:  # first turn, or home is down
            return self._best(req, replicas)
        others = [r for r in replicas if r is not home]
        if not others:
            return home
        best = self._best(req, others)
        if predicted_ttft_s(req, best) + self.margin_s < predicted_ttft_s(req, home):
            return best
        return home
