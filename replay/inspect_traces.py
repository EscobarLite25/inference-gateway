"""Phase 0: inspect the LMCache agentic traces before building on them.

Answers, from the raw parquet files:
  * Does every turn's input extend the previous turn's input (the prefix property)?
  * Sessions, turns, sources, models; pre_gap and output_length distributions.
  * Context size in tokens (Qwen2.5 tokenizer), first turn and last turn.
  * How much of each session's prompt is shared with OTHER sessions, at message
    granularity. This decides how the replayer's filler must work: if sessions share
    a long system prompt, filler has to be content-addressed so the sharing survives.

Also writes data/cache/turns.parquet: one compact row per turn (no message text),
the input for the phase 2 trace loader.

Usage: python -m replay.inspect_traces <dir with parquet files> [--tokenizer NAME]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

COLUMNS = ["session_id", "model", "input", "output_length", "pre_gap"]


def message_text(msg: dict[str, Any]) -> str:
    """Text of one message as the model would see it, minus template tokens."""
    parts = [msg.get("content") or ""]
    for call in msg.get("tool_calls") or []:
        fn = call.get("function") or {}
        parts.append(f"{fn.get('name', '')}({fn.get('arguments', '')})")
    return "\n".join(parts)


def message_hash(msg: dict[str, Any]) -> str:
    payload = json.dumps(
        [msg.get("role"), message_text(msg), msg.get("tool_call_id"), msg.get("name")],
        ensure_ascii=False,
    )
    return hashlib.blake2b(payload.encode(), digest_size=12).hexdigest()


@dataclass
class Turn:
    n_messages: int
    output_length: int
    pre_gap: float
    prefix_ok: bool


@dataclass
class Session:
    model: str
    turns: list[Turn] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)  # roles of the longest input's messages
    hashes: list[str] = field(default_factory=list)  # message hashes of the longest input


def source_of(session_id: str) -> str:
    return session_id.split("__", 1)[0]


def scan(paths: list[Path]) -> tuple[dict[str, Session], dict[str, str]]:
    """Stream all rows; keep per-turn numbers and one copy of each distinct message."""
    sessions: dict[str, Session] = {}
    texts: dict[str, str] = {}  # message hash -> text, each distinct message once
    for path in paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=64, columns=COLUMNS):
            for row in batch.to_pylist():
                sid = row["session_id"]
                sess = sessions.setdefault(sid, Session(model=row["model"]))
                msgs = row["input"]
                hashes = [message_hash(m) for m in msgs]
                for h, m in zip(hashes, msgs, strict=True):
                    if h not in texts:
                        texts[h] = message_text(m)
                # prefix property against the longest input seen so far for this session
                prev = sess.hashes
                if len(hashes) >= len(prev):
                    prefix_ok = hashes[: len(prev)] == prev
                    sess.hashes = hashes
                    sess.roles = [str(m.get("role")) for m in msgs]
                else:  # rows out of order: check the other way round
                    prefix_ok = prev[: len(hashes)] == hashes
                sess.turns.append(
                    Turn(len(hashes), int(row["output_length"]), float(row["pre_gap"]), prefix_ok)
                )
        print(f"  scanned {path.name}: {len(sessions)} sessions so far", file=sys.stderr)
    return sessions, texts


def count_tokens(texts: dict[str, str], tokenizer_name: str) -> dict[str, int]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    keys = list(texts)
    counts: dict[str, int] = {}
    step = 512
    for i in range(0, len(keys), step):
        chunk = keys[i : i + step]
        enc = tok([texts[k] for k in chunk], add_special_tokens=False)["input_ids"]
        for k, ids in zip(chunk, enc, strict=True):
            counts[k] = len(ids) + 4  # ~4 template tokens per message (role markers)
    return counts


def shared_prefix_tokens(sessions: dict[str, Session], ntok: dict[str, int]) -> dict[str, int]:
    """Tokens at the start of each session's prompt that at least one other session also has.

    Message granularity: a message counts as shared only if it is identical and every
    message before it is identical too (that is what a prefix cache can reuse).
    """
    counts: dict[tuple[str, ...], int] = defaultdict(int)
    for s in sessions.values():
        for i in range(1, len(s.hashes) + 1):
            counts[tuple(s.hashes[:i])] += 1
    out: dict[str, int] = {}
    for sid, s in sessions.items():
        shared = 0
        for i in range(1, len(s.hashes) + 1):
            if counts[tuple(s.hashes[:i])] < 2:
                break
            shared += ntok[s.hashes[i - 1]]
        out[sid] = shared
    return out


def pct(a: Any, qs: tuple[int, ...] = (50, 95, 99)) -> str:
    arr = np.asarray(a, dtype=float)
    if arr.size == 0:
        return "n/a"
    return ", ".join(f"p{q}={np.percentile(arr, q):,.1f}" for q in qs) + f", max={arr.max():,.1f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", type=Path, default=Path("data/cache/turns.parquet"))
    args = ap.parse_args()

    paths = sorted(args.data_dir.glob("*.parquet"))
    if not paths:
        sys.exit(f"no parquet files in {args.data_dir}")
    print(f"scanning {len(paths)} files", file=sys.stderr)
    sessions, texts = scan(paths)
    print(f"tokenizing {len(texts):,} distinct messages with {args.tokenizer}", file=sys.stderr)
    ntok = count_tokens(texts, args.tokenizer)
    shared = shared_prefix_tokens(sessions, ntok)

    rows = []
    for sid, s in sessions.items():
        cum = np.cumsum([ntok[h] for h in s.hashes])
        for t_idx, t in enumerate(sorted(s.turns, key=lambda t: t.n_messages)):
            rows.append(
                {
                    "session_id": sid,
                    "source": source_of(sid),
                    "model": s.model,
                    "turn": t_idx,
                    "n_messages": t.n_messages,
                    "input_tokens": int(cum[t.n_messages - 1]),
                    "output_length": t.output_length,
                    "pre_gap": t.pre_gap,
                    "prefix_ok": t.prefix_ok,
                    "shared_prefix_tokens": shared[sid],
                }
            )
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)

    per_sess = df.groupby("session_id").agg(
        source=("source", "first"),
        turns=("turn", "count"),
        first_in=("input_tokens", "min"),
        last_in=("input_tokens", "max"),
        shared=("shared_prefix_tokens", "first"),
    )
    print("\n=== overview ===")
    print(f"rows {len(df):,}  sessions {len(per_sess):,}  distinct messages {len(texts):,}")
    print(per_sess.groupby("source").size().to_string())
    print("\nmodels:\n" + df.groupby("model")["session_id"].nunique().to_string())

    bad = df[~df["prefix_ok"]]
    print("\n=== prefix property (input[N] extends input[N-1]) ===")
    print(f"violations: {len(bad):,} turns in {bad['session_id'].nunique():,} sessions")

    print("\n=== timing and output ===")
    print("pre_gap s (turn>0):  " + pct(df.loc[df["turn"] > 0, "pre_gap"]))
    print("output_length:       " + pct(df["output_length"]))
    print(f"outputs > 500 tok:   {(df['output_length'] > 500).mean():.1%}")
    print("turns per session:   " + pct(per_sess["turns"]))

    print("\n=== context size, tokens (Qwen2.5 tokenizer, ~4 template tokens/msg) ===")
    print("all turns input:     " + pct(df["input_tokens"]))
    for src, g in per_sess.groupby("source"):
        print(f"{src:10s} first turn: {pct(g['first_in'], (50,))}   last turn: {pct(g['last_in'])}")

    print("\n=== shared with other sessions (message-level prefix) ===")
    frac = per_sess["shared"] / per_sess["first_in"]
    for src, g in per_sess.assign(frac=frac).groupby("source"):
        print(
            f"{src:10s} shared tokens {pct(g['shared'], (50,))}"
            f"   as share of first-turn prompt: median {g['frac'].median():.0%}"
        )

    print("\n=== fit at scale s with --max-model-len 16384 ===")
    for scale in (0.25, 0.4, 0.5):
        fits = (per_sess["last_in"] * scale) <= 16384 - 1024
        print(
            f"s={scale}: {fits.mean():.1%} of sessions fit whole; by source: "
            + ", ".join(f"{k}={v:.0%}" for k, v in fits.groupby(per_sess["source"]).mean().items())
        )
    print(f"\nwrote {args.out} ({len(df):,} rows)")


if __name__ == "__main__":
    main()
