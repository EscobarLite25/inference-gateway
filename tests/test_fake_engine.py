"""Engine behaviour that the gateway experiments depend on. Runs 1000x faster than real time."""

import asyncio

import pytest

from fakevllm.config import FakeReplicaConfig
from fakevllm.engine import Engine, Request


def cfg(**kw: object) -> FakeReplicaConfig:
    base: dict[str, object] = {"tokenizer": "simple", "time_scale": 0.001}
    base.update(kw)
    return FakeReplicaConfig.model_validate(base)


async def run(engine: Engine, req: Request) -> int:
    return len([t async for t in engine.stream(req)])


def ids(n: int, seed: int) -> list[int]:
    return [seed * 100_000 + i for i in range(n)]


async def test_repeated_prompt_hits_cache_and_is_faster() -> None:
    e = Engine(cfg())
    e.start()
    try:
        prompt = ids(4000, 1)
        a = e.submit(prompt, 4)
        assert await run(e, a) == 4
        b = e.submit(prompt, 4)
        await run(e, b)
        assert a.cached_tokens == 0
        assert b.cached_tokens == 4000 // 64 * 64  # all full blocks
        assert a.first_token_at and b.first_token_at
        ttft_a = a.first_token_at - a.arrival
        ttft_b = b.first_token_at - b.arrival
        assert ttft_a > 1.5  # 4000 tokens at 2000 tok/s is about 2 s
        assert ttft_b < ttft_a / 10
        assert e.stats.prefix_hits == b.cached_tokens
        assert e.stats.prefix_queries == 8000
    finally:
        await e.stop()


async def test_full_hit_still_recomputes_last_block() -> None:
    e = Engine(cfg())
    e.start()
    try:
        prompt = ids(1024, 2)  # exactly 16 blocks
        await run(e, e.submit(prompt, 1))
        b = e.submit(prompt, 1)
        await run(e, b)
        assert b.cached_tokens == 1024 - 64
    finally:
        await e.stop()


async def test_batch_cap_makes_requests_queue() -> None:
    e = Engine(cfg(max_num_seqs=2))
    e.start()
    try:
        reqs = [e.submit(ids(256, 10 + i), 20) for i in range(6)]
        for _ in range(3):  # let the engine loop run its first admission, not a whole step
            await asyncio.sleep(0)
        assert e.num_running == 2
        assert e.num_waiting == 4
        await asyncio.gather(*(run(e, r) for r in reqs))
        queue = [r.scheduled_at - r.arrival for r in reqs if r.scheduled_at is not None]
        # the last two waited for two full rounds of 20 decode steps (~1 s); the first barely waited
        assert queue[-1] > 0.5 and queue[-1] > 5 * queue[0]
    finally:
        await e.stop()


async def test_cache_pressure_evicts_old_sessions() -> None:
    # room for about 2.5 prompts of 1024 tokens
    e = Engine(cfg(kv_capacity_tokens=64 * 40))
    e.start()
    try:
        prompts = [ids(1024, 20 + i) for i in range(3)]
        for p in prompts:
            await run(e, e.submit(p, 1))
        again_first = e.submit(prompts[0], 1)
        await run(e, again_first)
        # partly evicted by the later prompts: its tail went first, its start is still there
        assert 0 < again_first.cached_tokens < 1024
        assert e.cache.evictions > 0
    finally:
        await e.stop()


async def test_abandoned_stream_frees_its_blocks() -> None:
    e = Engine(cfg())
    e.start()
    try:
        req = e.submit(ids(512, 30), 1000)
        gen = e.stream(req)
        await anext(gen)
        assert e.cache.used_blocks > 0
        await gen.aclose()  # client disconnects
        assert e.num_running == 0
        assert e.cache.used_blocks == 0
    finally:
        await e.stop()


async def test_full_cache_preempts_and_everything_still_finishes() -> None:
    # two requests that fit at admission but not once their outputs grow
    e = Engine(cfg(kv_capacity_tokens=64 * 12, max_num_seqs=4))
    e.start()
    try:
        reqs = [e.submit(ids(256, 40 + i), 200) for i in range(2)]
        counts = await asyncio.gather(*(run(e, r) for r in reqs))
        assert counts == [200, 200]
        assert e.stats.preemptions > 0
        assert e.cache.used_blocks == 0
    finally:
        await e.stop()


async def test_decode_slows_down_with_batch_size() -> None:
    async def mean_inter_token(batch: int) -> float:
        e = Engine(cfg())
        e.start()
        try:
            reqs = [e.submit(ids(64, 50 + i), 50) for i in range(batch)]
            await asyncio.gather(*(run(e, r) for r in reqs))
            spans = [
                (r.finished_at - r.first_token_at) / 49
                for r in reqs
                if r.finished_at and r.first_token_at
            ]
            return sum(spans) / len(spans)
        finally:
            await e.stop()

    one, many = await mean_inter_token(1), await mean_inter_token(32)
    assert many > one * 1.3


def test_decode_slows_with_the_context_it_reads() -> None:
    e = Engine(FakeReplicaConfig())  # T4 defaults
    short = [Request(f"s{i}", ids(1024, i), 128, 0.0) for i in range(16)]
    long = [Request(f"l{i}", ids(10_000, i), 128, 0.0) for i in range(4)]
    # phase 1.5 calibration: 16 sequences of ~1K tokens, as before the context term (0.8 ms/seq)
    assert e._decode_step_cost(short) == pytest.approx(0.0152 + 0.0008 * 16, rel=0.05)
    # phase 7: 4 agent conversations of 10K tokens decode about twice as slowly as 4 short ones
    assert e._decode_step_cost(long) > 1.9 * e._decode_step_cost(short[:4])
