"""Gateway settings."""

from __future__ import annotations

from pydantic import BaseModel, Field


class GatewayConfig(BaseModel):
    replicas: list[str] = Field(min_length=1, description="Base URLs of the vLLM replicas")
    policy: str = "round_robin"  # see gateway.policies.POLICIES

    # replica state collector
    poll_interval_s: float = 0.25  # how often /metrics and /health are read from each replica
    poll_timeout_s: float = 2.0
    unhealthy_after: int = 2  # consecutive failed polls before a replica is taken out

    # proxy
    connect_timeout_s: float = 5.0
    read_timeout_s: float = 900.0  # a 16K cold prefill under load can take minutes on a T4
    retry_on_connect_error: bool = True  # try another replica if one refuses the connection

    session_header: str = "x-session-id"
    session_end_header: str = "x-session-end"
    session_idle_timeout_s: float = 600.0
    default_chars_per_token: float = 4.0  # first-turn size estimate, before any usage is seen

    # ask vLLM for usage on every request (and strip it again when the client did not ask)
    force_usage: bool = True

    # prompt-reading cost model, seconds = c0 + a*new + b*(end^2 - start^2); T4 starting values
    prefill_seed_c0: float = 0.0227
    prefill_seed_a: float = 1.2e-4
    prefill_seed_b: float = 1.667e-7

    # affinity_cost: move a session only when that is predicted to save more than this
    affinity_margin_s: float = 1.0
    # ...guess which sessions each replica has already evicted (gateway/footprint.py) instead
    # of assuming home always remembers. False = the phase 4 behaviour
    affinity_eviction_aware: bool = True
    # ...and charge each choice for the slowdown its prompt reading causes the requests already
    # answering on that replica: + weight x reading time x answering requests. 0 = phase 4
    affinity_interference_weight: float = 1.0

    # continue-first admission (gateway/admission.py)
    continue_first: bool = False
    admission_max_waiting: int = 2  # W: a replica is busy at this many not-yet-answering requests
    admission_t_max_s: float = 10.0  # a new session waiting longer than this is promoted

    # cache-break detector (gateway/cachebreak.py)
    cachebreak_render: bool = True  # compare rendered tokens through the replica's /tokenize
    cachebreak_log: str | None = None  # JSON lines, one per break or eviction

    # fake replicas that run faster than real time: gateway timers (T_max, session idle
    # timeout) are given in replica seconds and multiplied by this. Real replicas: 1.0
    clock_scale: float = 1.0
