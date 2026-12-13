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
    """Prompt tokens `rep` should already hold for this request.

    The home replica holds the session's last prompt, in full blocks; any other replica is
    assumed to hold nothing of it. (Shared openings such as a common system prompt are
    ignored, which makes moving look slightly more expensive than it is.)
    """
    s = req.session
    if s is None or s.home != rep.index or not s.last_prompt_tokens:
        return 0
    full_blocks = s.last_prompt_tokens // rep.block_size * rep.block_size
    if req.reusable_tokens is not None:  # a cache break: only the part before it is reusable
        full_blocks = min(full_blocks, req.reusable_tokens // rep.block_size * rep.block_size)
    return min(full_blocks, req.est_prompt_tokens)


def predicted_ttft_s(req: RouteRequest, rep: Replica) -> float:
    """Wait for the work already sent to (or held at the gateway for) `rep`, plus reading
    what it does not have cached."""
    cached = expected_cached_tokens(req, rep)
    wait = rep.pending_prefill_s + rep.queued_prefill_s
    return wait + rep.prefill.predict(cached, req.est_prompt_tokens)


class Policy(ABC):
    name: str

    @abstractmethod
    def choose(self, req: RouteRequest, replicas: list[Replica]) -> Replica:
        """Pick one of `replicas` (healthy, never empty). Must not change any state."""
