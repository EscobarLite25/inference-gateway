from fakevllm.cache import PrefixCache, block_hashes

BS = 4


def clock() -> float:
    return 0.0


def test_hashes_cover_full_blocks_and_chain() -> None:
    ids = list(range(10))
    h = block_hashes(ids, BS)
    assert len(h) == 2  # the trailing partial block is not hashed
    changed = block_hashes([99, *ids[1:]], BS)
    assert changed[0] != h[0] and changed[1] != h[1]  # a change early breaks every later block
    assert block_hashes(ids[:8], BS) == h  # a prefix has the same hashes


def test_only_computed_blocks_hit() -> None:
    c = PrefixCache(num_blocks=8, block_size=BS, clock=clock)
    h = block_hashes(list(range(8)), BS)
    alloc = c.acquire(h, 1)
    assert alloc is not None
    assert c.match(h) == 0  # still being prefilled
    c.mark_computed(alloc, 2)
    assert c.match(h) == 2
    c.release(alloc)
    assert c.match(h) == 2  # released blocks stay cached
    assert c.used_blocks == 0  # ...but count as free


def test_lru_evicts_oldest_released_first() -> None:
    times = iter(range(100))
    c = PrefixCache(num_blocks=4, block_size=BS, clock=lambda: float(next(times)))
    a, b, d = (block_hashes([k] * 8, BS) for k in (1, 2, 3))
    for h in (a, b):
        alloc = c.acquire(h, 0)
        assert alloc is not None
        c.mark_computed(alloc, 2)
        c.release(alloc)
    assert c.acquire(d, 0) is not None  # needs 2 blocks: evicts a, the oldest
    assert c.match(a) == 0
    assert c.match(b) == 2
    assert c.evictions == 2


def test_blocks_in_use_are_never_evicted() -> None:
    c = PrefixCache(num_blocks=4, block_size=BS, clock=clock)
    held = c.acquire(block_hashes([1] * 8, BS), 0)
    assert held is not None
    assert c.acquire(block_hashes([2] * 12, BS), 0) is None  # needs 3, only 2 free
    assert c.acquire(block_hashes([2] * 8, BS), 0) is not None


def test_reusing_an_evictable_block_pins_it() -> None:
    c = PrefixCache(num_blocks=3, block_size=BS, clock=clock)
    h = block_hashes([1] * 8, BS)
    first = c.acquire(h, 0)
    assert first is not None
    c.mark_computed(first, 2)
    c.release(first)
    again = c.acquire(h, 1)  # reuses both cached blocks + one new: must not evict its own blocks
    assert again is not None
    assert c.match(h) == 2
    assert c.used_blocks == 3


def test_eviction_takes_the_tail_of_a_prompt_first() -> None:
    cache = PrefixCache(num_blocks=12, block_size=BS, clock=clock)
    a = block_hashes(list(range(40)), BS)  # 10 blocks
    alloc = cache.acquire(a, extra_anon=0)
    assert alloc is not None
    cache.mark_computed(alloc, len(a))
    cache.release(alloc)
    b = block_hashes(list(range(1000, 1016)), BS)  # 4 new blocks: 2 of a's must go
    assert cache.acquire(b, extra_anon=0) is not None
    assert cache.match(a) == 8  # a keeps its first 8 blocks, loses its last 2
