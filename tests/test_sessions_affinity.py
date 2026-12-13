"""Phase 4: sessions, the prompt-reading cost model, affinity_cost, and their wiring."""

from __future__ import annotations

import json
import random

import pytest

from gateway.policies import RouteRequest, make_policy
from gateway.policies.base import expected_cached_tokens, predicted_ttft_s
from gateway.prefill import PrefillCoeffs, PrefillModel
from gateway.replicas import Replica
from gateway.session import (
    InMemorySessionStore,
    SessionRecord,
    estimate_prompt_tokens,
    fingerprint,
    prompt_chars,
    resolve,
)
from tests.test_gateway import REPLICA_HEADER, chat, cluster


# --- cost model -----------------------------------------------------------------------
def test_seed_model_matches_the_t4_measurements() -> None:
    m = PrefillModel()
    # cold prefill measured on Kaggle (seconds): within 10%
    for tokens, measured in [(2048, 0.972), (4096, 3.29), (8192, 12.21), (12288, 26.67)]:
        assert m.predict(0, tokens) == pytest.approx(measured, rel=0.1)
    # warm: 64 new tokens at the end of a cached 8K prompt (measured 0.248 s)
    assert m.predict(8128, 8192) == pytest.approx(0.248, rel=0.3)


def test_model_refits_to_a_different_gpu() -> None:
    truth = PrefillCoeffs(c0=0.01, a=5e-5, b=4e-8)  # a faster card
    m = PrefillModel(min_samples=30, refit_every=10)
    rnd = random.Random(0)
    for _ in range(120):
        end = rnd.randint(500, 14000)
        start = rnd.choice([0, 0, end // 2, end - 600])
        t = truth.c0 + truth.a * (end - start) + truth.b * (end**2 - start**2)
        m.observe(end, start, t * rnd.uniform(0.97, 1.03))
    assert m.fitted
    assert m.predict(0, 9000) == pytest.approx(
        truth.c0 + truth.a * 9000 + truth.b * 9000**2, rel=0.1
    )


def test_model_ignores_requests_with_little_new_work() -> None:
    m = PrefillModel()
    m.observe(5000, 4990, 0.05)  # 10 new tokens: says nothing about reading speed
    assert m.n_samples == 0


# --- sessions -------------------------------------------------------------------------
def body(system: str, user: str, *more: str) -> dict[str, object]:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    msgs += [{"role": "assistant" if i % 2 == 0 else "user", "content": t} for i, t in
             enumerate(more)]  # fmt: skip
    return {"model": "m", "messages": msgs}


def test_header_wins_and_fingerprint_is_the_fallback() -> None:
    store = InMemorySessionStore(idle_timeout_s=60)
    a = resolve(store, "job-1", body("sys", "task"))
    assert a is not None and a.session_id == "job-1" and not a.fingerprint
    # no header: the same opening gives the same session, a different one a new session
    f1 = resolve(store, None, body("sys", "task A"))
    f2 = resolve(store, None, body("sys", "task A", "answer", "tool result"))
    f3 = resolve(store, None, body("sys", "task B"))
    assert f1 is f2 and f1 is not f3 and f1 is not None and f1.fingerprint
    assert len(store) == 3
    assert fingerprint({"messages": [{"role": "system", "content": "x"}]}) is None


def test_idle_sessions_expire() -> None:
    store = InMemorySessionStore(idle_timeout_s=10)
    rec = resolve(store, "old", body("s", "u"))
    assert rec is not None
    rec.last_seen -= 11
    resolve(store, "fresh", body("s", "u"))
    assert store.expire(now=rec.last_seen + 11.5) == 1
    assert store.get("old") is None and store.get("fresh") is not None


def test_prompt_size_is_estimated_from_the_last_turn() -> None:
    rec = SessionRecord("s", last_prompt_tokens=1000, last_prompt_chars=5000)  # 5 chars/token
    assert estimate_prompt_tokens(rec, 6000, default_chars_per_token=4.0) == 1200
    assert estimate_prompt_tokens(None, 4000, default_chars_per_token=4.0) == 1000
    assert prompt_chars(body("abc", "de")) == 5


# --- affinity_cost --------------------------------------------------------------------
def replicas(n: int) -> list[Replica]:
    return [Replica(i, f"http://r{i}") for i in range(n)]


def turn(home: int | None, last_prompt: int, est: int) -> RouteRequest:
    rec = SessionRecord("s", home=home, turns=0 if home is None else 3,
                        last_prompt_tokens=last_prompt or None)  # fmt: skip
    return RouteRequest("s", "/v1/chat/completions", rec, est)


def test_home_is_expected_to_hold_the_last_prompt_in_full_blocks() -> None:
    reps = replicas(2)
    req = turn(home=1, last_prompt=8050, est=8300)
    assert expected_cached_tokens(req, reps[1]) == 8000  # 125 full blocks of 64
    assert expected_cached_tokens(req, reps[0]) == 0


def test_stays_home_when_home_is_free() -> None:
    p = make_policy("affinity_cost")
    reps = replicas(3)
    assert p.choose(turn(home=2, last_prompt=8000, est=8300), reps).index == 2


def test_stays_home_through_a_short_wait() -> None:
    p = make_policy("affinity_cost")
    reps = replicas(3)
    reps[2].pending_prefill_s = 5.0  # busy, but re-reading 8K elsewhere costs ~12 s
    assert p.choose(turn(home=2, last_prompt=8000, est=8300), reps).index == 2


def test_moves_when_waiting_costs_more_than_reading_again() -> None:
    p = make_policy("affinity_cost")
    reps = replicas(3)
    reps[2].pending_prefill_s = 30.0
    req = turn(home=2, last_prompt=8000, est=8300)
    choice = p.choose(req, reps)
    assert choice.index != 2
    assert predicted_ttft_s(req, choice) + 1.0 < predicted_ttft_s(req, reps[2])


def test_short_sessions_move_more_easily_than_long_ones() -> None:
    p = make_policy("affinity_cost")
    reps = replicas(2)
    reps[1].pending_prefill_s = 3.0
    assert p.choose(turn(home=1, last_prompt=1000, est=1100), reps).index == 0  # cheap re-read
    assert p.choose(turn(home=1, last_prompt=8000, est=8300), reps).index == 1  # costly


def test_first_turns_go_where_they_start_soonest_and_spread_when_idle() -> None:
    p = make_policy("affinity_cost")
    reps = replicas(3)
    reps[0].pending_prefill_s, reps[1].pending_prefill_s = 4.0, 0.5
    assert p.choose(turn(home=None, last_prompt=0, est=3000), reps).index == 2
    idle = replicas(3)
    assert {p.choose(turn(None, 0, 3000), idle).index for _ in range(3)} == {0, 1, 2}


def test_a_dead_home_means_moving() -> None:
    p = make_policy("affinity_cost")
    reps = replicas(3)
    alive = [r for r in reps if r.index != 1]
    assert p.choose(turn(home=1, last_prompt=8000, est=8300), alive).index in {0, 2}


# --- wired into the gateway ------------------------------------------------------------
async def test_sessions_get_a_home_and_moves_are_counted() -> None:
    async with cluster("round_robin") as (c, _, gw):
        for _ in range(3):
            await c.post("/v1/chat/completions", json=chat(200), headers={"X-Session-ID": "j"})
        rec = gw.state.sessions.get("j")  # type: ignore[attr-defined]
        page = (await c.get("/metrics")).text
    assert rec.turns == 3 and rec.migrations == 2  # round-robin moved it every turn
    assert rec.home == 2 and rec.last_prompt_tokens > 200
    assert 'gateway_route_decisions_total{decision="move"} 2.0' in page
    assert 'gateway_migrations_total{reason="policy"} 2.0' in page


async def test_affinity_cost_keeps_a_session_home_when_the_cluster_is_quiet() -> None:
    async with cluster("affinity_cost") as (c, _, _):
        served = set()
        for i in range(4):
            r = await c.post("/v1/chat/completions", json=chat(300 + 40 * i),
                             headers={"X-Session-ID": "job"})  # fmt: skip
            served.add(r.headers[REPLICA_HEADER])
        state = (await c.get("/gateway/state")).json()
    assert len(served) == 1
    assert all(r["pending_prefill_s"] == 0 for r in state["replicas"])  # all released


async def test_session_end_frees_the_record() -> None:
    async with cluster("session_hash") as (c, _, gw):
        await c.post("/v1/chat/completions", json=chat(50), headers={"X-Session-ID": "x"})
        await c.post("/v1/chat/completions", json=chat(50),
                     headers={"X-Session-ID": "x", "X-Session-End": "true"})  # fmt: skip
        assert gw.state.sessions.get("x") is None  # type: ignore[attr-defined]


async def test_usage_is_requested_but_only_returned_when_asked_for() -> None:
    async with cluster("round_robin", n=1) as (c, _, gw):
        plain = {**chat(100), "stream": True}
        r = await c.post("/v1/chat/completions", json=plain, headers={"X-Session-ID": "u"})
        events = [json.loads(ln[6:]) for ln in r.text.splitlines()
                  if ln.startswith("data: {")]  # fmt: skip
        assert events and all(not e.get("usage") for e in events)  # stripped
        assert r.text.rstrip().endswith("data: [DONE]")
        rec = gw.state.sessions.get("u")  # type: ignore[attr-defined]
        assert rec.last_prompt_tokens is not None  # ...but the gateway saw it
        asked = {**plain, "stream_options": {"include_usage": True}}
        r = await c.post("/v1/chat/completions", json=asked)
        assert any(json.loads(ln[6:]).get("usage") for ln in r.text.splitlines()
                   if ln.startswith("data: {"))  # fmt: skip


async def test_replicas_learn_their_reading_speed_from_responses() -> None:
    async with cluster("round_robin", n=1) as (c, _, gw):
        for i in range(5):  # different openings: each prompt is read from scratch
            b = chat(400)
            b["messages"][0]["content"] = f"Job {i}. " + b["messages"][0]["content"]  # type: ignore[index]
            await c.post("/v1/chat/completions", json=b)
        rep = gw.state.pool.replicas[0]  # type: ignore[attr-defined]
    assert rep.prefill.n_samples == 5
