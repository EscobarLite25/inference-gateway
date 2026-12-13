"""Phase 6: the cache-break detector."""

from __future__ import annotations

import json
from pathlib import Path

from gateway.cachebreak import inline_check, rendered_check, snapshot, summarize
from tests.test_gateway import cluster

FILLER = " ".join(f"w{i}" for i in range(400))  # ~800 simple-tokenizer tokens


def msgs(system: str, *rest: tuple[str, str]) -> list[dict[str, str]]:
    return [{"role": "system", "content": system}] + [{"role": r, "content": c} for r, c in rest]


def body(messages: list[dict[str, str]], **extra: object) -> dict[str, object]:
    return {"model": "Qwen/Qwen2.5-1.5B-Instruct", "messages": messages, "max_tokens": 3,
            "ignore_eos": True, **extra}  # fmt: skip


# --- the two comparisons on their own ------------------------------------------------------
def test_appending_is_not_a_break() -> None:
    a = snapshot(body(msgs("sys", ("user", "task"))))
    b = snapshot(body(msgs("sys", ("user", "task"), ("assistant", "ok"), ("user", "more"))))
    assert inline_check(a, b) is None


def test_a_changed_message_is_found_to_the_character() -> None:
    a = snapshot(body(msgs("Time: 10:00. You are an agent.", ("user", "task"))))
    b = snapshot(body(msgs("Time: 10:01. You are an agent.", ("user", "task"), ("user", "x"))))
    brk = inline_check(a, b)
    assert brk is not None and brk.location == "system message 0, character 10"
    assert brk.reusable_chars == 10


def test_removed_messages_and_changed_tools_are_breaks() -> None:
    a = snapshot(body(msgs("s", ("user", "u1"), ("assistant", "a1"))))
    b = snapshot(body(msgs("s", ("user", "u1"))))
    assert inline_check(a, b).location == "assistant message 2 removed"  # type: ignore[union-attr]
    t1 = snapshot(body(msgs("s"), tools=[{"name": "a"}, {"name": "b"}]))
    t2 = snapshot(body(msgs("s"), tools=[{"name": "b"}, {"name": "a"}]))
    assert inline_check(t1, t2).location.startswith("tools")  # type: ignore[union-attr]


def test_rendered_break_needs_a_change_before_the_last_full_block() -> None:
    prev = list(range(200))  # L = 200, B = 64: full blocks cover 0..191
    tail_change = prev[:195] + [-1] * 10  # differs at 195, inside the partial block
    assert not rendered_check(prev, tail_change, 64).is_break
    early = [*prev[:70], -1, *prev[71:]]  # differs at 70: blocks 64..191 are lost
    v = rendered_check(prev, early, 64)
    assert v.is_break and v.d == 70 and v.wasted_tokens == 192 - 64
    assert not rendered_check(prev, [*prev, 5, 6, 7], 64).is_break  # plain growth
    # the generation prompt straddling a block boundary: not a break
    prev2 = list(range(193))  # full blocks end at 192; the last 3 tokens are the gen prompt
    assert not rendered_check(prev2, [*prev2[:191], -1, -2], 64).is_break


# --- through the gateway -----------------------------------------------------------------
async def run_session(c, sid: str, turns: list[list[dict[str, str]]]) -> list[str | None]:  # type: ignore[no-untyped-def]
    headers = []
    for i, m in enumerate(turns):
        h = {"X-Session-ID": sid}
        if i == len(turns) - 1:
            h["X-Session-End"] = "true"
        r = await c.post("/v1/chat/completions", json=body(m), headers=h)
        assert r.status_code == 200
        headers.append(r.headers.get("x-cache-break"))
    return headers


def growing(system: str, n: int, stamp: bool = False) -> list[list[dict[str, str]]]:
    turns, rest = [], [("user", "task " + FILLER)]
    for i in range(n):
        sys_text = (f"Current time: 2026-12-13 10:00:{i:02d}. " if stamp else "") + system
        turns.append(msgs(sys_text, *rest))
        rest = [*rest, ("assistant", f"step {i} " + FILLER[:200]), ("user", f"result {i}")]
    return turns


async def test_clean_sessions_raise_nothing(tmp_path: Path) -> None:
    logf = tmp_path / "breaks.jsonl"
    async with cluster("session_hash", gw_settings={"cachebreak_log": str(logf)}) as (c, _, gw):
        assert await run_session(c, "clean", growing("You are an agent.", 4)) == [None] * 4
        await gw.state.detector.drain()  # type: ignore[attr-defined]
        page = (await c.get("/metrics")).text
    assert not [ln for ln in page.splitlines() if ln.startswith("gateway_cache_breaks_total{")]
    assert not logf.exists() or logf.read_text() == ""


async def test_a_timestamp_at_the_top_is_caught_every_turn(tmp_path: Path) -> None:
    logf = tmp_path / "breaks.jsonl"
    async with cluster("session_hash", gw_settings={"cachebreak_log": str(logf)}) as (c, _, gw):
        turns = growing("You are an agent.", 4, stamp=True)
        headers = await run_session(c, "stamped", turns)
        await gw.state.detector.drain()  # type: ignore[attr-defined]
    assert headers[0] is None
    assert headers[1:] == ["system message 0, character 32"] * 3
    rows = [json.loads(x) for x in logf.read_text().splitlines()]
    assert [r["turn"] for r in rows] == [1, 2, 3]
    assert all(r["cause"] == "client" and r["wasted_tokens"] > 500 for r in rows)
    s = summarize(logf)
    assert s["by_cause"] == {"client": 3} and s["evictions"] == 0
    assert tuple(s["top_locations"][0]) == ("system message 0", 3)


async def test_a_template_that_drops_reasoning_is_blamed_on_the_template(tmp_path: Path) -> None:
    logf = tmp_path / "breaks.jsonl"
    settings = {"cachebreak_log": str(logf)}
    async with cluster("session_hash", n=1, gw_settings=settings,
                       tokenizer="simple-qwen3") as (c, _, gw):  # fmt: skip
        think = "<think>" + FILLER[:600] + "</think> calling the tool"
        t1 = msgs("You are an agent.", ("user", "task " + FILLER))
        t2 = msgs("You are an agent.", ("user", "task " + FILLER), ("assistant", think),
                  ("tool", "tool output " + FILLER[:300]))  # fmt: skip
        # a new user message: the template now drops the earlier reasoning
        t3 = [*t2, {"role": "assistant", "content": "done"}, {"role": "user", "content": "next"}]
        headers = await run_session(c, "qwen3", [t1, t2, t3])
        await gw.state.detector.drain()  # type: ignore[attr-defined]
    assert headers == [None, None, None]  # the client never changed what it sent
    rows = [json.loads(x) for x in logf.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["turn"] == 2 and rows[0]["cause"] == "template"
    assert rows[0]["location"].startswith("token ")


async def test_evictions_are_counted_apart_and_not_blamed_on_the_client(tmp_path: Path) -> None:
    logf = tmp_path / "breaks.jsonl"
    settings = {"cachebreak_log": str(logf)}
    async with cluster("session_hash", n=1, gw_settings=settings,
                       kv_capacity_tokens=2048) as (c, _, gw):  # fmt: skip
        a = growing("Agent A.", 2)
        await c.post("/v1/chat/completions", json=body(a[0]), headers={"X-Session-ID": "A"})
        # another job fills the small cache and pushes A's blocks out
        other = msgs("Agent B. " + FILLER, ("user", FILLER))
        await c.post("/v1/chat/completions", json=body(other), headers={"X-Session-ID": "B"})
        await c.post("/v1/chat/completions", json=body(a[1]), headers={"X-Session-ID": "A"})
        await gw.state.detector.drain()  # type: ignore[attr-defined]
        page = (await c.get("/metrics")).text
    rows = [json.loads(x) for x in logf.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["kind"] == "eviction" and rows[0]["cause"] is None
    assert rows[0]["eviction_missed_tokens"] >= 64
    assert "gateway_eviction_misses_total 1.0" in page
