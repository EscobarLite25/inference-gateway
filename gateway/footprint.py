"""A guess at which sessions a replica still holds in its KV cache.

vLLM keeps finished prompts in GPU memory and, when it needs room, throws away the blocks
used longest ago (LRU). The gateway cannot see the cache, but it sees every request it sends,
so it can keep the same ordering one level up: one entry per session, most recently used
last, with the number of tokens that session left behind.

If the sessions used *after* session S hold more tokens than the cache can keep, S's blocks
are the oldest and have gone first. A session's blocks are freed tail first, so what survives
is the start of its prompt, which is exactly the reusable part:

    still held(S) ~= min(tokens S left, capacity - tokens of sessions used after S)

This ignores requests still running (their blocks cannot be evicted) and openings shared
between sessions, so it is a rough guess; it only has to be better than "home always
remembers", which is wrong as soon as the cache is small.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class Footprint:
    reusable: int  # prompt tokens a next turn could reuse
    held: int  # tokens occupying the cache (prompt + answer)


class FootprintLRU:
    def __init__(self, max_entries: int = 100_000) -> None:
        self._entries: OrderedDict[str, Footprint] = OrderedDict()
        self.max_entries = max_entries

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def get(self, key: str) -> Footprint | None:
        return self._entries.get(key)

    def touch(self, key: str, reusable: int, held: int | None = None) -> None:
        """`key` was just used here, leaving `held` tokens of which `reusable` can be reused."""
        self._entries[key] = Footprint(reusable, max(reusable, held or 0))
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def forget(self, key: str) -> None:
        self._entries.pop(key, None)

    def tokens_newer_than(self, key: str) -> int:
        total = 0
        for k in reversed(self._entries):
            if k == key:
                return total
            total += self._entries[k].held
        return total

    def still_held(self, key: str, capacity: int | None) -> int:
        """Reusable tokens of `key` probably still in a cache of `capacity` tokens."""
        fp = self._entries.get(key)
        if fp is None:
            return 0
        if capacity is None:  # cache size unknown (replica not polled yet): assume no eviction
            return fp.reusable
        return max(0, min(fp.reusable, capacity - self.tokens_newer_than(key)))

    def prune(self, capacity: int | None) -> None:
        """Drop entries that are certainly gone: everything older than 2x the capacity."""
        if capacity is None:
            return
        total = 0
        for k in reversed(list(self._entries)):
            if total > 2 * capacity:
                del self._entries[k]
            else:
                total += self._entries[k].held
