from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from gateway.replicas import Replica
from gateway.session import SessionRecord


@dataclass(frozen=True)
class RouteRequest:
    session_id: str | None
    path: str  # /v1/chat/completions or /v1/completions
    session: SessionRecord | None = None  # the session's state before this turn
    est_prompt_tokens: int = 0  # size of this turn's prompt, estimated without a tokenizer
    reusable_tokens: int | None = None  # set when the client changed an earlier message


def expected_cached_tokens(req: RouteRequest, rep: Replica) -> int:
    """Prompt tokens `rep` should already hold for this request, in full blocks.

    With a footprint model (`rep.lru`), any replica the session has used holds what is left of
    its last prompt there after the sessions used since have pushed it out of the cache.
    Without one (phase 4), home holds the whole last prompt and every other replica nothing.
    Shared openings such as a common system prompt are ignored either way, which makes
    moving look slightly more expensive than it is.
    """
    s = req.session
    if s is None:
        return 0
    if rep.lru is not None:
        held = rep.lru.still_held(s.session_id, rep.metrics.kv_capacity_tokens)
    elif s.home == rep.index:
        held = s.last_prompt_tokens or 0
    else:
        held = 0
    if not held:
        return 0
    full_blocks = held // rep.block_size * rep.block_size
    if req.reusable_tokens is not None:  # a cache break: only the part before it is reusable
        full_blocks = min(full_blocks, req.reusable_tokens // rep.block_size * rep.block_size)
    return min(full_blocks, req.est_prompt_tokens)


def predicted_ttft_s(req: RouteRequest, rep: Replica) -> float:
    """Wait for the work already sent to (or held at the gateway for) `rep`, plus reading
    what it does not have cached."""
    cached = expected_cached_tokens(req, rep)
    wait = rep.pending_prefill_s + rep.queued_prefill_s
    return wait + rep.prefill.predict(cached, req.est_prompt_tokens)


def interference_s(req: RouteRequest, rep: Replica) -> float:
    """Extra time the requests answering on `rep` lose while it reads this prompt.

    vLLM mixes prompt reading into the same steps as answering, so each answering request
    waits for roughly the whole reading time (summed over them all)."""
    reading = rep.prefill.predict(expected_cached_tokens(req, rep), req.est_prompt_tokens)
    return reading * rep.answering


class Policy(ABC):
    name: str

    @abstractmethod
    def choose(self, req: RouteRequest, replicas: list[Replica]) -> Replica:
        """Pick one of `replicas` (healthy, never empty). Must not change any state."""
