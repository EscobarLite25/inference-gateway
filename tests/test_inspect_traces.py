from replay.inspect_traces import Session, message_hash, shared_prefix_tokens


def msg(role: str, content: str) -> dict[str, object]:
    return {"role": role, "content": content, "tool_calls": None}


def test_message_hash_ignores_nothing_that_matters() -> None:
    assert message_hash(msg("user", "a")) == message_hash(msg("user", "a"))
    assert message_hash(msg("user", "a")) != message_hash(msg("system", "a"))
    with_call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "ls", "arguments": "{}"}}],
    }
    assert message_hash(with_call) != message_hash(msg("assistant", ""))


def test_shared_prefix_counts_only_leading_identical_messages() -> None:
    sys_h, ex_h, a_h, b_h, tail_h = (message_hash(msg("x", c)) for c in "SEabT")
    ntok = {sys_h: 100, ex_h: 50, a_h: 7, b_h: 9, tail_h: 1000}
    sessions = {
        # share system + example, then diverge; the identical tail after divergence must not count
        "s1": Session(model="m", hashes=[sys_h, ex_h, a_h, tail_h]),
        "s2": Session(model="m", hashes=[sys_h, ex_h, b_h, tail_h]),
        "s3": Session(model="m", hashes=[a_h]),  # shares nothing at position 0
    }
    shared = shared_prefix_tokens(sessions, ntok)
    assert shared == {"s1": 150, "s2": 150, "s3": 0}
