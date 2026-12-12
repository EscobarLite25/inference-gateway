"""Agent traces: the JSONL format, building it from the LMCache dataset, and preparing replays.

Trace format (one JSON object per line, one line per session):

    {"session_id": "...", "source": "swebench", "model": "minimax-m2.5",
     "messages": [{"role": "system", "key": "9f3a...", "tokens": 6012}, ...],
     "turns":    [{"n_messages": 3, "output_length": 90, "pre_gap": 0.0}, ...]}

* `messages` is the session's full final conversation. Each message has a content `key`
  (a hash of its original text) and its length in `tokens`. A message may instead carry its
  real `content`, which is then sent verbatim (bring-your-own traces).
* Turn i sends the first `turns[i].n_messages` messages, asks for `output_length` tokens,
  and is sent `pre_gap` seconds after turn i-1's last token.

Preparing a replay (decisions in docs/phase0-trace-findings.md):
* every token count is multiplied by the scale factor s (default 0.25);
* filler is content-addressed: the same key always becomes the same filler words, so
  prompts that sessions share in the real traces stay shared in the replay;
* a session is cut at its last turn that fits in max_model_len, not dropped;
* tool gaps are capped (default 30 s);
* `tool` messages are sent as `user` messages (no tool-call ids to pair them with).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

# 211 common English words, each exactly one Qwen2.5 token with a leading space, so filler of
# n words is n tokens (checked by tests/test_traces.py when the tokenizer is available).
FILLER_WORDS = (  # noqa: SIM905  (a list literal would be 211 lines)
    "time year people way day man thing woman life child world school state family student "
    "group country problem hand part place case week company system program question work "
    "government number night point home water room mother area money story fact month lot "
    "right study book eye job word business issue side kind head house service friend "
    "father power hour game line end member law car city community name president team "
    "minute idea kid body information back parent face others level office door health "
    "person art war history party result change morning reason research girl guy moment "
    "air teacher force education foot boy age policy process music market sense nation "
    "plan college interest death experience effect use class control care field "
    "development role effort rate heart drug show leader light voice wife police mind "
    "price report decision son view relationship town road arm difference value building "
    "action model season society tax director position player record paper space ground "
    "form event official matter center couple site project activity star table need court "
    "oil situation cost industry figure street image phone data picture practice piece "
    "land product doctor wall patient worker news test movie north love support technology "
    "step baby computer type attention film tree source organization hair window evidence "
    "population truth song energy"
).split()

TEMPLATE_TOKENS_PER_MESSAGE = 5  # Qwen: <|im_start|>role\n ... <|im_end|>\n
GENERATION_PROMPT_TOKENS = 3  # <|im_start|>assistant\n


# --- the trace format -----------------------------------------------------------------
@dataclass(frozen=True)
class TraceMessage:
    role: str
    key: str
    tokens: int
    content: str | None = None


@dataclass(frozen=True)
class TraceTurn:
    n_messages: int
    output_length: int
    pre_gap: float


@dataclass(frozen=True)
class TraceSession:
    session_id: str
    source: str
    model: str
    messages: tuple[TraceMessage, ...]
    turns: tuple[TraceTurn, ...]

    def to_json(self) -> str:
        msgs = []
        for m in self.messages:
            d: dict[str, Any] = {"role": m.role, "key": m.key, "tokens": m.tokens}
            if m.content is not None:
                d["content"] = m.content
            msgs.append(d)
        turns = [
            {"n_messages": t.n_messages, "output_length": t.output_length, "pre_gap": t.pre_gap}
            for t in self.turns
        ]
        return json.dumps(
            {
                "session_id": self.session_id,
                "source": self.source,
                "model": self.model,
                "messages": msgs,
                "turns": turns,
            }
        )

    @staticmethod
    def from_json(line: str) -> TraceSession:
        d = json.loads(line)
        msgs = []
        for m in d["messages"]:
            content = m.get("content")
            key = m.get("key") or hashlib.blake2b(str(content).encode(), digest_size=12).hexdigest()
            msgs.append(TraceMessage(m["role"], key, int(m["tokens"]), content))
        turns = tuple(
            TraceTurn(int(t["n_messages"]), int(t["output_length"]), float(t["pre_gap"]))
            for t in d["turns"]
        )
        return TraceSession(
            d["session_id"], d.get("source", ""), d.get("model", ""), tuple(msgs), turns
        )


def save_traces(sessions: Iterable[TraceSession], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as fh:
        for s in sessions:
            fh.write(s.to_json() + "\n")
            n += 1
    return n


def load_traces(path: Path) -> list[TraceSession]:
    with path.open() as fh:
        return [TraceSession.from_json(line) for line in fh if line.strip()]


# --- building the trace file from the LMCache dataset ------------------------------------
def build_from_lmcache(data_dir: Path, tokenizer: str) -> tuple[list[TraceSession], int]:
    """Returns the sessions and how many were dropped for breaking the prefix property."""
    from replay.inspect_traces import count_tokens, scan, source_of

    paths = sorted(data_dir.glob("*.parquet"))
    raw, texts = scan(paths)
    ntok = count_tokens(texts, tokenizer)  # includes ~4 template tokens per message
    out: list[TraceSession] = []
    dropped = 0
    for sid, s in sorted(raw.items()):
        if not all(t.prefix_ok for t in s.turns):
            dropped += 1
            continue
        msgs = tuple(
            TraceMessage(role, h, max(1, ntok[h] - 4))
            for role, h in zip(s.roles, s.hashes, strict=True)
        )
        turns = tuple(
            TraceTurn(t.n_messages, t.output_length, t.pre_gap)
            for t in sorted(s.turns, key=lambda t: t.n_messages)
        )
        out.append(TraceSession(sid, source_of(sid), s.model, msgs, turns))
    return out, dropped


# --- preparing a replay ------------------------------------------------------------------
@lru_cache(maxsize=200_000)
def filler(key: str, n_tokens: int) -> str:
    """Deterministic filler of exactly n_tokens Qwen tokens; same key -> same text."""
    rnd = random.Random(key)
    return "".join(" " + rnd.choice(FILLER_WORDS) for _ in range(n_tokens))


@dataclass(frozen=True)
class ReplayTurn:
    n_messages: int
    output_tokens: int
    pre_gap: float
    est_prompt_tokens: int


@dataclass(frozen=True)
class ReplaySession:
    session_id: str
    source: str
    messages: tuple[dict[str, str], ...]  # rendered once; turn i sends messages[:n_messages]
    turns: tuple[ReplayTurn, ...]

    def turn_messages(self, i: int) -> list[dict[str, str]]:
        return list(self.messages[: self.turns[i].n_messages])


@dataclass
class PrepareReport:
    scale: float
    max_model_len: int
    gap_cap_s: float
    sessions_in: int = 0
    sessions_out: int = 0
    sessions_empty: int = 0  # even the first turn does not fit
    sessions_truncated: int = 0
    turns_in: int = 0
    turns_out: int = 0
    gaps_capped: int = 0
    by_source: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _scaled(n: int, scale: float) -> int:
    return max(1, round(n * scale))


def prepare(
    sessions: Sequence[TraceSession],
    scale: float = 0.25,
    max_model_len: int = 16384,
    gap_cap_s: float = 30.0,
    margin_tokens: int = 64,
) -> tuple[list[ReplaySession], PrepareReport]:
    rep = PrepareReport(scale, max_model_len, gap_cap_s, sessions_in=len(sessions))
    out: list[ReplaySession] = []
    for s in sessions:
        rendered: list[dict[str, str]] = []
        cum: list[int] = []  # estimated prompt tokens after each message
        total = GENERATION_PROMPT_TOKENS
        for m in s.messages:
            role = "user" if m.role == "tool" else m.role
            text = m.content if m.content is not None else filler(m.key, _scaled(m.tokens, scale))
            rendered.append({"role": role, "content": text})
            n = m.tokens if m.content is not None else _scaled(m.tokens, scale)
            total += n + TEMPLATE_TOKENS_PER_MESSAGE
            cum.append(total)
        turns: list[ReplayTurn] = []
        for t in s.turns:
            rep.turns_in += 1
            out_tok = _scaled(t.output_length, scale)
            est = cum[t.n_messages - 1]
            if est + out_tok + margin_tokens > max_model_len:
                break  # cut here: later turns are only longer
            gap = t.pre_gap
            if gap > gap_cap_s:
                gap = gap_cap_s
                rep.gaps_capped += 1
            turns.append(ReplayTurn(t.n_messages, out_tok, gap, est))
        if not turns:
            rep.sessions_empty += 1
            continue
        if len(turns) < len(s.turns):
            rep.sessions_truncated += 1
        rep.turns_out += len(turns)
        rep.by_source[s.source] = rep.by_source.get(s.source, 0) + 1
        out.append(ReplaySession(s.session_id, s.source, tuple(rendered), tuple(turns)))
    rep.sessions_out = len(out)
    return out, rep


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Build data/cache/sessions.jsonl from the dataset.")
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw/lmcache-agentic-traces/data"))
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", type=Path, default=Path("traces/lmcache_sessions.jsonl"))
    args = ap.parse_args()
    sessions, dropped = build_from_lmcache(args.data_dir, args.tokenizer)
    n = save_traces(sessions, args.out)
    print(f"wrote {n} sessions to {args.out}; dropped {dropped} that break the prefix property")


if __name__ == "__main__":
    main()
