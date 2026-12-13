"""Session resolver and session store.

A session is one agent job. Its ID comes from the X-Session-ID header; without one, the
gateway falls back to a fingerprint, a hash of the system prompt plus the first user
message (a documented limitation: two jobs with the same opening share a fingerprint).

The store keeps one record per session: its home replica (where its cache is), how far it
has got, and what its last prompt looked like, so the next turn's size and cache reuse can
be estimated before it is sent. Records expire after an idle timeout, or right after a turn
marked X-Session-End: true.

The store is a small interface so a shared store (Redis) can replace the in-memory one
when several gateway copies run.
"""

from __future__ import annotations

import hashlib
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SessionRecord:
    session_id: str
    fingerprint: bool = False  # True when the ID was derived, not sent by the client
    home: int | None = None  # replica index that served the last turn
    turns: int = 0  # turns routed so far
    created: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    # the last answered turn, to estimate the next one
    last_prompt_tokens: int | None = None
    last_prompt_chars: int | None = None
    last_output_tokens: int = 0
    # running totals for reporting
    # cache-break detector: the last prompt as sent, and its rendering (a task) in tokens
    last_snapshot: Any = None
    render_task: Any = None
    migrations: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    ended: bool = False

    @property
    def chars_per_token(self) -> float | None:
        if self.last_prompt_tokens and self.last_prompt_chars:
            return self.last_prompt_chars / self.last_prompt_tokens
        return None

    @property
    def priority(self) -> str:
        """Admission class: a session's first turn is new, every later turn continuing."""
        return "new" if self.turns == 0 else "continuing"


class SessionStore(ABC):
    @abstractmethod
    def get(self, session_id: str) -> SessionRecord | None: ...

    @abstractmethod
    def put(self, rec: SessionRecord) -> None: ...

    @abstractmethod
    def delete(self, session_id: str) -> None: ...

    @abstractmethod
    def expire(self, now: float) -> int:
        """Drop sessions idle longer than the timeout; return how many."""

    @abstractmethod
    def __len__(self) -> int: ...


class InMemorySessionStore(SessionStore):
    def __init__(self, idle_timeout_s: float) -> None:
        self.idle_timeout_s = idle_timeout_s
        self._d: dict[str, SessionRecord] = {}

    def get(self, session_id: str) -> SessionRecord | None:
        return self._d.get(session_id)

    def put(self, rec: SessionRecord) -> None:
        self._d[rec.session_id] = rec

    def delete(self, session_id: str) -> None:
        self._d.pop(session_id, None)

    def expire(self, now: float) -> int:
        old = [k for k, r in self._d.items() if now - r.last_seen > self.idle_timeout_s]
        for k in old:
            del self._d[k]
        return len(old)

    def __len__(self) -> int:
        return len(self._d)


# --- reading requests --------------------------------------------------------------------
def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # OpenAI content parts
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return "" if content is None else json.dumps(content)


def prompt_chars(body: dict[str, Any]) -> int:
    """Size of the prompt in characters: the gateway has no tokenizer on the request path."""
    if "messages" in body:
        n = sum(len(_text(m.get("content"))) for m in body["messages"] or [])
        n += sum(len(json.dumps(m["tool_calls"])) for m in body["messages"] if m.get("tool_calls"))
    else:
        p = body.get("prompt", "")
        n = len(p) * 4 if isinstance(p, list) else len(_text(p))  # token ids: ~4 chars each
    if body.get("tools"):
        n += len(json.dumps(body["tools"]))
    return n


def fingerprint(body: dict[str, Any]) -> str | None:
    """Fallback session ID: system prompt + first user message."""
    msgs = body.get("messages") or []
    system = next((_text(m.get("content")) for m in msgs if m.get("role") == "system"), "")
    user = next((_text(m.get("content")) for m in msgs if m.get("role") == "user"), None)
    if user is None:
        return None
    digest = hashlib.blake2b(f"{system}\x00{user}".encode(), digest_size=12).hexdigest()
    return f"fp-{digest}"


def resolve(
    store: SessionStore, header_id: str | None, body: dict[str, Any]
) -> SessionRecord | None:
    """Find or create the session this request belongs to (None: no way to tell)."""
    sid, fp = header_id, False
    if not sid:
        sid, fp = fingerprint(body), True
    if not sid:
        return None
    rec = store.get(sid)
    if rec is None:
        rec = SessionRecord(session_id=sid, fingerprint=fp)
        store.put(rec)
    rec.last_seen = time.monotonic()
    return rec


def estimate_prompt_tokens(
    rec: SessionRecord | None, chars: int, default_chars_per_token: float
) -> int:
    """Tokens in this prompt, from the session's last turn when there is one.

    The last turn's exact token count plus the new characters at that session's own
    characters-per-token ratio; for a first turn, the default ratio.
    """
    if rec is not None and rec.last_prompt_tokens and rec.last_prompt_chars:
        cpt = rec.chars_per_token or default_chars_per_token
        return max(1, round(rec.last_prompt_tokens + (chars - rec.last_prompt_chars) / cpt))
    return max(1, round(chars / default_chars_per_token))
