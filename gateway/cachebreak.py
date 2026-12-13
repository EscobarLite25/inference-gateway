"""Cache-break detector: notices when a turn's prompt stops extending the previous one.

An agent's prompt normally grows by appending: every turn is the previous prompt plus the
last answer plus the tool result, so nearly all of it is in the replica's prefix cache.
One changed value early in the prompt (a timestamp, reordered tools) breaks that chain:
everything after the change is read again, every turn, with no error anywhere.

Each turn is compared with the previous turn's prompt (never with the model's output, so
the way an output re-tokenizes cannot raise a false break), in two ways:

1. Inline, by message (on the request path, microseconds, no tokenizer). Every message is
   hashed and compared with the previous turn's messages; for the first changed one the
   exact character is found. The response gets an `X-Cache-Break` header saying where.
2. Off the request path, by rendered tokens. The replica's own /tokenize renders the
   prompt with the served chat template, and the tokens are compared with the previous
   prompt's. This also catches breaks the template causes while the messages are a clean
   prefix (Qwen3 drops earlier reasoning once a new user message arrives).

What counts as a break: with L the previous prompt's length in tokens, d the first token
that differs and B the block size, a break is d < floor(L/B)*B (the change lands before
the last full block, so cached blocks are lost). Wasted tokens: floor(L/B)*B - floor(d/B)*B.
A difference inside the last partial block, such as the generation prompt, is normal.
So is a difference in the generation prompt itself (the last few tokens of the previous
prompt, `<|im_start|>assistant\n` for Qwen): the next prompt repeats it only when an
assistant message comes next, and when it straddles a block boundary one block is lost
however the client behaves. Found on the first replay: 3 such turns in 323.

Eviction cross-check: when a turn went to the session's home replica, vLLM's cached_tokens
should cover the unchanged prefix. A shortfall of at least one block means the replica
evicted the session's blocks: counted separately and never blamed on the client.

Every break and eviction is written as one JSON line (when a log file is set);
`python -m gateway.cachebreak summarize FILE` sums them up after a run.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import time
from array import array
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger("gateway.cachebreak")


# --- inline: by message -------------------------------------------------------------------
@dataclass(frozen=True)
class PromptSnapshot:
    """What a turn sent, kept until the next turn: per-message text and hashes."""

    roles: tuple[str, ...]
    texts: tuple[str, ...]
    hashes: tuple[str, ...]
    tools_text: str


def _message_text(m: dict[str, Any]) -> str:
    content = m.get("content")
    if isinstance(content, list):
        text = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    else:
        text = "" if content is None else str(content)
    extra = {k: m[k] for k in ("tool_calls", "name", "tool_call_id") if m.get(k)}
    return text + (json.dumps(extra, sort_keys=True) if extra else "")


def _h(text: str) -> str:
    return hashlib.blake2b(text.encode(), digest_size=8).hexdigest()


def snapshot(body: dict[str, Any]) -> PromptSnapshot:
    if "messages" in body:
        msgs = body.get("messages") or []
        roles = tuple(str(m.get("role", "")) for m in msgs)
        texts = tuple(_message_text(m) for m in msgs)
    else:  # /v1/completions: the whole prompt is one "message"
        p = body.get("prompt", "")
        roles, texts = ("prompt",), (json.dumps(p) if isinstance(p, list) else str(p),)
    tools = json.dumps(body["tools"], sort_keys=True) if body.get("tools") else ""
    return PromptSnapshot(roles, texts, tuple(_h(r + "\x00" + t) for r, t in
                                              zip(roles, texts, strict=True)), tools)  # fmt: skip


@dataclass(frozen=True)
class InlineBreak:
    message: int | None  # index of the first changed message; None: the tools changed
    role: str
    char: int  # first differing character inside it
    removed: bool = False  # the message was dropped from the new prompt
    reusable_chars: int = 0  # characters before the change (to estimate what is still cached)

    @property
    def location(self) -> str:
        if self.message is None:
            return f"tools, character {self.char}"
        if self.removed:
            return f"{self.role} message {self.message} removed"
        return f"{self.role} message {self.message}, character {self.char}"


def _first_diff(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def inline_check(prev: PromptSnapshot | None, new: PromptSnapshot) -> InlineBreak | None:
    """Did the client change something it had already sent?"""
    if prev is None:
        return None
    if prev.tools_text != new.tools_text:  # tools render before the messages
        return InlineBreak(None, "tools", _first_diff(prev.tools_text, new.tools_text))
    before = 0
    for i, old_hash in enumerate(prev.hashes):
        if i >= len(new.hashes):
            return InlineBreak(i, prev.roles[i], 0, removed=True, reusable_chars=before)
        if old_hash != new.hashes[i]:
            c = _first_diff(prev.texts[i], new.texts[i])
            role = new.roles[i] if new.roles[i] == prev.roles[i] else f"{prev.roles[i]}->"
            return InlineBreak(i, role, c, reusable_chars=before + c)
        before += len(prev.texts[i])
    return None


# --- off the request path: by rendered tokens ---------------------------------------------
@dataclass(frozen=True)
class RenderedVerdict:
    d: int  # first differing token
    prev_len: int  # L
    block: int  # B
    is_break: bool
    wasted_tokens: int


def first_token_difference(a: Sequence[int], b: Sequence[int], block: int = 64) -> int:
    n = min(len(a), len(b))
    i = 0
    while i + block <= n and a[i : i + block] == b[i : i + block]:  # whole blocks first
        i += block
    while i < n and a[i] == b[i]:
        i += 1
    return i


GENERATION_PROMPT_SLACK = 8  # tokens at the end of the previous prompt (see above)


def rendered_check(
    prev: Sequence[int], new: Sequence[int], block: int, slack: int = GENERATION_PROMPT_SLACK
) -> RenderedVerdict:
    d = first_token_difference(prev, new, block)
    full = len(prev) // block * block
    is_break = d < full and d < len(prev) - slack
    wasted = full - d // block * block if is_break else 0
    return RenderedVerdict(d, len(prev), block, is_break, wasted)


# --- one turn's evaluation ---------------------------------------------------------------
@dataclass
class TurnCheck:
    session_id: str
    turn: int
    replica: str
    block: int
    served_home: bool  # sent to the replica that served the session's previous turn
    inline: InlineBreak | None
    prev_render: asyncio.Task[array[int] | None] | None
    render: asyncio.Task[array[int] | None] | None
    cached_tokens: int | None = None
    prompt_tokens: int | None = None


class Detector:
    def __init__(
        self,
        client: httpx.AsyncClient,
        metrics: Any,  # GatewayMetrics (not imported: avoids a cycle)
        render: bool = True,
        log_path: str | None = None,
        render_timeout_s: float = 30.0,
    ) -> None:
        self.client = client
        self.gm = metrics
        self.render_enabled = render
        self.render_timeout_s = render_timeout_s
        self._log = open(log_path, "a", buffering=1) if log_path else None  # noqa: SIM115
        self._tasks: set[asyncio.Task[None]] = set()

    def close(self) -> None:
        if self._log is not None:
            self._log.close()

    def start_render(self, url: str, body: dict[str, Any]) -> asyncio.Task[array[int] | None]:
        return asyncio.create_task(self._render(url, body))

    async def _render(self, url: str, body: dict[str, Any]) -> array[int] | None:
        if "messages" in body:
            req: dict[str, Any] = {"model": body.get("model"), "messages": body["messages"],
                                   "add_generation_prompt": True}  # fmt: skip
            for k in ("tools", "chat_template_kwargs"):
                if body.get(k):
                    req[k] = body[k]
        else:
            req = {"model": body.get("model"), "prompt": body.get("prompt", "")}
        t0 = time.perf_counter()
        try:
            r = await self.client.post(f"{url}/tokenize", json=req, timeout=self.render_timeout_s)
            r.raise_for_status()
            tokens = array("l", r.json()["tokens"])
        except (httpx.HTTPError, ValueError, KeyError):
            self.gm.tokenize_errors.inc()
            return None
        self.gm.tokenize_seconds.observe(time.perf_counter() - t0)
        return tokens

    def finish(self, check: TurnCheck) -> None:
        """The turn was answered: evaluate it in the background."""
        task = asyncio.create_task(self._evaluate(check))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _evaluate(self, c: TurnCheck) -> None:
        prev = await c.prev_render if c.prev_render is not None else None
        new = await c.render if c.render is not None else None
        verdict = rendered_check(prev, new, c.block) if prev is not None and new else None

        cause = location = None
        wasted: int | None = None
        if verdict is not None and verdict.is_break:
            cause = "client" if c.inline is not None else "template"
            location = c.inline.location if c.inline is not None else f"token {verdict.d}"
            wasted = verdict.wasted_tokens
        elif verdict is None and c.inline is not None:  # no rendering: trust the messages
            cause, location = "client", c.inline.location

        shortfall = 0
        if c.served_home and verdict is not None and c.cached_tokens is not None:
            reusable = min(verdict.d, verdict.prev_len) // c.block * c.block
            if reusable - c.cached_tokens >= c.block:
                shortfall = reusable - c.cached_tokens

        if cause is not None:
            self.gm.cache_breaks.labels(cause).inc()
            self.gm.cache_break_wasted.labels(cause).inc(wasted or 0)
        if shortfall:
            self.gm.eviction_misses.inc()
            self.gm.eviction_missed_tokens.inc(shortfall)
        if cause is None and not shortfall:
            return
        rec = {
            "time": time.time(),
            "session_id": c.session_id,
            "turn": c.turn,
            "replica": c.replica,
            "kind": "break" if cause else "eviction",
            "cause": cause,
            "location": location,
            "first_diff_token": verdict.d if verdict else None,
            "prev_tokens": verdict.prev_len if verdict else None,
            "wasted_tokens": wasted,
            "eviction_missed_tokens": shortfall or None,
            "cached_tokens": c.cached_tokens,
            "prompt_tokens": c.prompt_tokens,
        }
        if cause is not None and shortfall:
            rec["kind"] = "break+eviction"
        log.info("cache %s %s", rec["kind"], json.dumps(rec))
        if self._log is not None:
            self._log.write(json.dumps(rec) + "\n")


# --- summary CLI --------------------------------------------------------------------------
def summarize(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    breaks = [r for r in rows if r["cause"]]
    evictions = [r for r in rows if r.get("eviction_missed_tokens")]

    def where(r: dict[str, Any]) -> str:  # "system message 0, character 14" -> "system message 0"
        return str(r["location"]).split(",")[0]

    return {
        "breaks": len(breaks),
        "by_cause": dict(Counter(r["cause"] for r in breaks)),
        "wasted_tokens_by_cause": {
            cause: sum(r["wasted_tokens"] or 0 for r in breaks if r["cause"] == cause)
            for cause in {r["cause"] for r in breaks}
        },
        "top_locations": Counter(where(r) for r in breaks).most_common(5),
        "sessions_with_breaks": len({r["session_id"] for r in breaks}),
        "evictions": len(evictions),
        "eviction_missed_tokens": sum(r["eviction_missed_tokens"] for r in evictions),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize a gateway cache-break log")
    ap.add_argument("command", choices=["summarize"])
    ap.add_argument("path", type=Path)
    args = ap.parse_args()
    print(json.dumps(summarize(args.path), indent=2))


if __name__ == "__main__":
    main()
