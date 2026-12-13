"""affinity_cost v2: the footprint (eviction) model and the interference cost."""

from __future__ import annotations

from gateway.footprint import FootprintLRU
from gateway.policies import RouteRequest, make_policy
from gateway.policies.base import expected_cached_tokens, interference_s
from gateway.replicas import Replica
from gateway.session import SessionRecord
from gateway.vllm_compat import ReplicaMetrics


def test_older_sessions_are_pushed_out_by_newer_ones() -> None:
    lru = FootprintLRU()
    lru.touch("a", 6000, 6500)
    lru.touch("b", 3000, 3500)
    lru.touch("c", 2000, 2500)
    assert lru.tokens_newer_than("a") == 6000
    assert lru.still_held("c", capacity=10_000) == 2000  # newest: untouched
    assert lru.still_held("a", capacity=10_000) == 4000  # only 4000 of 10000 left for it
    assert lru.still_held("a", capacity=5_000) == 0  # gone
    assert lru.still_held("a", capacity=None) == 6000  # size unknown: assume it is kept
    assert lru.still_held("zzz", capacity=10_000) == 0
    lru.touch("a", 6000, 6500)  # used again: newest now
    assert lru.tokens_newer_than("b") == 2500 + 6500


def test_prune_drops_entries_far_past_capacity() -> None:
    lru = FootprintLRU()
    for i in range(10):
        lru.touch(f"s{i}", 1000, 1000)
    lru.prune(capacity=3000)  # keeps the newest ~2x capacity
    assert "s9" in lru and "s0" not in lru
    assert 6 <= len(lru) <= 8


def rep_with_lru(i: int, capacity: int) -> Replica:
    r = Replica(i, f"http://r{i}", lru=FootprintLRU())
    r.metrics = ReplicaMetrics(block_size=64, num_gpu_blocks=capacity // 64)
    return r


def turn(home: int | None, est: int) -> RouteRequest:
    rec = SessionRecord("s", home=home, turns=3, last_prompt_tokens=8000)
    return RouteRequest("s", "/v1/chat/completions", rec, est)


def test_home_that_has_forgotten_the_session_is_not_counted_as_cached() -> None:
    reps = [rep_with_lru(0, 40_000), rep_with_lru(1, 40_000)]
    reps[1].lru.touch("s", 8000, 8200)  # type: ignore[union-attr]
    req = turn(home=1, est=8300)
    assert expected_cached_tokens(req, reps[1]) == 8000
    reps[1].lru.touch("other", 36_000, 36_000)  # type: ignore[union-attr]
    assert expected_cached_tokens(req, reps[1]) == 64 * (4000 // 64)  # partly pushed out
    reps[1].lru.touch("other2", 5_000, 5_000)  # type: ignore[union-attr]
    assert expected_cached_tokens(req, reps[1]) == 0
    # with home forgotten, nothing ties the session there: a less busy replica wins
    reps[1].pending_prefill_s = 2.0
    p = make_policy("affinity_cost")
    assert p.choose(req, reps).index == 0


def test_a_previous_home_still_counts() -> None:
    reps = [rep_with_lru(0, 40_000), rep_with_lru(1, 40_000), rep_with_lru(2, 40_000)]
    reps[0].lru.touch("s", 7000, 7200)  # type: ignore[union-attr]  # the session moved away
    reps[1].lru.touch("s", 8000, 8200)  # type: ignore[union-attr]
    reps[1].pending_prefill_s = 30.0  # home is jammed
    req = turn(home=1, est=8300)
    assert expected_cached_tokens(req, reps[0]) == 7000 // 64 * 64
    p = make_policy("affinity_cost")
    assert p.choose(req, reps).index == 0  # back to where most of it is still held


def test_interference_charges_reading_to_the_requests_answering_there() -> None:
    reps = [rep_with_lru(0, 40_000), rep_with_lru(1, 40_000)]
    req = RouteRequest("s", "/v1/chat/completions", SessionRecord("s"), 8000)
    reps[0].in_flight = 6  # 6 answering
    reps[1].in_flight = 2
    reps[1].prefilling = 1  # 1 answering, 1 still reading
    reps[1].pending_prefill_s = 1.0
    assert interference_s(req, reps[0]) > 5 * interference_s(req, reps[1])
    # without the interference term the first turn goes to the replica with no wait...
    assert make_policy("affinity_cost").choose(req, reps).index == 0
    # ...with it, to the one where reading 8K tokens disturbs fewer answers
    p = make_policy("affinity_cost", affinity_interference_weight=1.0)
    assert p.choose(req, reps).index == 1
