"""Block-level prefix cache with reference counts and LRU eviction, modelled on vLLM's.

* A prompt is split into blocks of `block_size` tokens. Each full block is identified by a
  hash chained with the previous block's hash, so a block matches only if everything before
  it matches too. A trailing partial block is never shared.
* Blocks used by a running request have ref > 0 and cannot be evicted. When the last user
  releases a block it stays cached but becomes evictable (an LRU free list).
* A block is only reusable once it has been computed; a block another request is still
  prefilling can be shared but does not count as a hit.
* Output tokens and partial blocks are "anonymous": they take space but are never shared.
  (The replayer feeds previous outputs back as filler, so output blocks never hit anyway.)
* Usage, like vLLM's kv_cache_usage_perc, counts only blocks in use; cached-but-idle blocks
  count as free because they can be evicted on demand.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field


def block_hashes(token_ids: Sequence[int], block_size: int) -> list[int]:
    out: list[int] = []
    parent = 0
    for start in range(0, len(token_ids) - block_size + 1, block_size):
        parent = hash((parent, tuple(token_ids[start : start + block_size])))
        out.append(parent)
    return out


@dataclass
class _Block:
    ref: int = 0
    computed: bool = False
    last_access: float = 0.0


@dataclass
class Allocation:
    hashes: list[int] = field(default_factory=list)
    anon: int = 0


class PrefixCache:
    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        clock: Callable[[], float],
        on_evict: Callable[[float], None] | None = None,
    ) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._clock = clock
        self._on_evict = on_evict
        self._blocks: dict[int, _Block] = {}
        self._evictable: OrderedDict[int, None] = OrderedDict()  # ref == 0, oldest first
        self._anon = 0
        self.evictions = 0

    # --- capacity ---------------------------------------------------------------
    @property
    def used_blocks(self) -> int:
        """Blocks held by running requests (what vLLM reports as usage)."""
        return len(self._blocks) - len(self._evictable) + self._anon

    @property
    def usage(self) -> float:
        return self.used_blocks / self.num_blocks if self.num_blocks else 0.0

    def free_blocks(self) -> int:
        return self.num_blocks - self.used_blocks

    def _physical(self) -> int:
        return len(self._blocks) + self._anon

    def _make_room(self, n: int) -> None:
        while self._physical() + n > self.num_blocks and self._evictable:
            h, _ = self._evictable.popitem(last=False)
            blk = self._blocks.pop(h)
            self.evictions += 1
            if self._on_evict:
                self._on_evict(self._clock() - blk.last_access)

    # --- lookups ----------------------------------------------------------------
    def match(self, hashes: Sequence[int]) -> int:
        """Number of leading blocks that are cached and computed."""
        n = 0
        for h in hashes:
            blk = self._blocks.get(h)
            if blk is None or not blk.computed:
                break
            n += 1
        return n

    def blocks_needed(self, hashes: Sequence[int], extra_anon: int) -> int:
        """New physical-or-pinned blocks an acquire would take from the free pool."""
        need = extra_anon
        for h in hashes:
            blk = self._blocks.get(h)
            if blk is None or blk.ref == 0:
                need += 1
        return need

    # --- allocation -------------------------------------------------------------
    def acquire(self, hashes: Sequence[int], extra_anon: int) -> Allocation | None:
        if self.blocks_needed(hashes, extra_anon) > self.free_blocks():
            return None
        now = self._clock()
        new = sum(1 for h in hashes if h not in self._blocks) + extra_anon
        # never evict a block this request is about to reuse
        for h in hashes:
            self._evictable.pop(h, None)
            if h in self._blocks:
                self._blocks[h].ref += 1
        self._make_room(new)
        for h in hashes:
            blk = self._blocks.get(h)
            if blk is None:
                self._blocks[h] = _Block(ref=1, computed=False, last_access=now)
            else:
                blk.last_access = now
        self._anon += extra_anon
        return Allocation(list(hashes), extra_anon)

    def grow(self, alloc: Allocation, n: int = 1) -> bool:
        """Add anonymous blocks (decode output). False if the cache is full of pinned blocks."""
        if n > self.free_blocks():
            return False
        self._make_room(n)
        self._anon += n
        alloc.anon += n
        return True

    def mark_computed(self, alloc: Allocation, n_blocks: int) -> None:
        for h in alloc.hashes[:n_blocks]:
            self._blocks[h].computed = True

    def release(self, alloc: Allocation) -> None:
        now = self._clock()
        # tail first, as vLLM does: the end of a prompt becomes evictable before its start,
        # so under pressure a session loses its newest blocks and keeps its reusable prefix
        for h in reversed(alloc.hashes):
            blk = self._blocks.get(h)
            if blk is None:
                continue
            blk.ref -= 1
            blk.last_access = now
            if blk.ref == 0:
                if blk.computed:
                    self._evictable[h] = None
                else:  # never finished computing: useless, drop it
                    del self._blocks[h]
        self._anon -= alloc.anon
        alloc.hashes, alloc.anon = [], 0
