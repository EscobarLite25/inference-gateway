from pathlib import Path

import pytest

from replay.traces import (
    FILLER_WORDS,
    TraceMessage,
    TraceSession,
    TraceTurn,
    filler,
    load_traces,
    prepare,
    save_traces,
)


def session(
    sid: str, first_key: str = "sys", gaps: tuple[float, ...] = (0.0, 1.0, 50.0)
) -> TraceSession:
    msgs = (
        TraceMessage("system", first_key, 400),
        TraceMessage("user", f"{sid}-task", 100),
        TraceMessage("assistant", f"{sid}-a1", 40),
        TraceMessage("tool", f"{sid}-t1", 2000),
        TraceMessage("assistant", f"{sid}-a2", 40),
        TraceMessage("tool", f"{sid}-t2", 8000),
    )
    turns = tuple(TraceTurn(n, 40, g) for n, g in zip((2, 4, 6), gaps, strict=True))
    return TraceSession(sid, "swebench", "m", msgs, turns)


def test_filler_is_deterministic_and_content_addressed() -> None:
    assert filler("k", 50) == filler("k", 50)
    assert filler("k", 50) != filler("other", 50)
    assert len(filler("k", 50).split()) == 50
    assert set(filler("k", 500).split()) <= set(FILLER_WORDS)


def test_filler_words_are_one_qwen_token_each() -> None:
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True
        )
    except OSError:
        pytest.skip("Qwen tokenizer not downloaded")
    text = filler("any", 3000)
    assert len(tok(text, add_special_tokens=False)["input_ids"]) == 3000


def test_shared_prefix_survives_but_unique_content_does_not() -> None:
    a, b = prepare([session("a"), session("b")], scale=0.25)[0]
    assert a.messages[0] == b.messages[0]  # same system prompt key -> same filler
    assert a.messages[1] != b.messages[1]


def test_scaling_gap_cap_and_tool_role() -> None:
    (s,), rep = prepare([session("a")], scale=0.25, gap_cap_s=30)
    assert len(s.messages[0]["content"].split()) == 100  # 400 * 0.25
    assert [t.output_tokens for t in s.turns] == [10, 10, 10]
    assert s.turns[2].pre_gap == 30.0 and rep.gaps_capped == 1
    assert s.messages[3]["role"] == "user"  # tool -> user
    assert s.turns[1].n_messages == 4 and len(s.turn_messages(1)) == 4


def test_long_session_is_cut_not_dropped() -> None:
    # turn 3 needs ~2,650 tokens at s=0.25; a 1,000-token limit keeps turns 1-2 only
    (s,), rep = prepare([session("a")], scale=0.25, max_model_len=1000)
    assert len(s.turns) == 2
    assert rep.sessions_truncated == 1 and rep.sessions_out == 1


def test_jsonl_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    save_traces([session("a"), session("b")], path)
    assert load_traces(path) == [session("a"), session("b")]
