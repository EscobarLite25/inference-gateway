"""Phase 5: continue-first admission."""

from __future__ import annotations

import asyncio

import pytest

from gateway.admission import Admission
from gateway.config import GatewayConfig
from gateway.policies import RouteRequest, make_policy
from gateway.replicas import ReplicaPool
from gateway.session import SessionRecord
from tests.test_gateway import REPLICA_HEADER, chat, cluster


def pool(n: int) -> ReplicaPool:
    return ReplicaPool(GatewayConfig(replicas=[f"http://r{i}" for i in range(n)]))


def turn(sid: str, home: int | None) -> RouteRequest:
    rec = SessionRecord(sid, home=home, turns=0 if home is None else 2,
                        last_prompt_tokens=None if home is None else 4000)  # fmt: skip
    return RouteRequest(sid, "/v1/chat/completions", rec, 4200)


def admission(p: ReplicaPool, w: int = 1, t_max: float = 60.0, on: bool = True) -> Admission:
    return Admission(p, make_policy("session_hash"), enabled=on, max_waiting=w, t_max_s=t_max)


def finish_prefill(adm: Admission, idx: int) -> None:
    """What the gateway does when a request on replica idx produces its first token."""
    adm.pool.replicas[idx].prefilling -= 1
    adm.pump()


async def settle() -> None:
    for _ in range(3):
        await asyncio.sleep(0)


async def test_requests_go_straight_through_while_there_is_room() -> None:
    p = pool(2)
    adm = admission(p, w=2)
    rep = await adm.acquire(turn("a", home=None))
    assert rep.prefilling == 1


async def test_continuing_turns_go_before_new_ones() -> None:
    p = pool(1)
    adm = admission(p, w=1)
    await adm.acquire(turn("busy", home=None))  # replica 0 now busy (W = 1)
    order: list[str] = []

    async def go(req: RouteRequest) -> None:
        await adm.acquire(req)
        order.append(req.session_id or "")

    new = asyncio.create_task(go(turn("new-job", home=None)))
    await settle()
    cont = asyncio.create_task(go(turn("old-job", home=0)))  # arrives later...
    await settle()
    assert order == [] and adm.queued() == {"new": 1, "continuing": 1}
    finish_prefill(adm, 0)
    await settle()
    assert order == ["old-job"]  # ...but goes first
    finish_prefill(adm, 0)
    await settle()
    assert order == ["old-job", "new-job"]
    await asyncio.gather(new, cont)


async def test_a_new_job_that_waited_too_long_is_promoted() -> None:
    p = pool(1)
    adm = admission(p, w=1, t_max=0.05)
    await adm.acquire(turn("busy", home=None))
    order: list[str] = []

    async def go(req: RouteRequest) -> None:
        await adm.acquire(req)
        order.append(req.session_id or "")

    tasks = [asyncio.create_task(go(turn("new-job", home=None)))]
    await asyncio.sleep(0.08)  # longer than T_max
    tasks.append(asyncio.create_task(go(turn("old-job", home=0))))
    await settle()
    finish_prefill(adm, 0)
    await settle()
    assert order == ["new-job"]  # promoted past the continuing turn
    finish_prefill(adm, 0)
    await asyncio.gather(*tasks)


async def test_new_jobs_take_any_replica_with_room() -> None:
    p = pool(2)
    adm = admission(p, w=1)
    first = await adm.acquire(turn("a", home=None))
    second = await adm.acquire(turn("b", home=None))
    assert {first.index, second.index} == {0, 1}  # spread, nobody waits
    assert adm.queued() == {"new": 0, "continuing": 0}


async def test_continuing_turns_wait_for_their_own_replica() -> None:
    p = pool(2)
    adm = admission(p, w=1)
    p.replicas[0].prefilling = 1  # home is busy, replica 1 is free
    task = asyncio.create_task(adm.acquire(turn("job", home=0)))
    await settle()
    assert not task.done() and adm.queued()["continuing"] == 1
    assert p.replicas[0].queued_prefill_s > 0  # visible to affinity_cost as extra wait
    finish_prefill(adm, 0)
    assert (await task).index == 0
    assert p.replicas[0].queued_prefill_s == 0


async def test_a_client_that_gives_up_leaves_the_queue() -> None:
    p = pool(1)
    adm = admission(p, w=1)
    p.replicas[0].prefilling = 1
    task = asyncio.create_task(adm.acquire(turn("job", home=0)))
    await settle()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert adm.queued() == {"new": 0, "continuing": 0}
    assert p.replicas[0].queued_prefill_s == 0


async def test_waiters_for_a_dead_replica_move_elsewhere() -> None:
    p = pool(2)
    adm = admission(p, w=1)
    p.replicas[0].prefilling = 1
    task = asyncio.create_task(adm.acquire(turn("job", home=0)))
    await settle()
    p.replicas[0].healthy = False
    adm.pump()
    assert (await task).index == 1


async def test_switched_off_everything_goes_at_once() -> None:
    p = pool(1)
    adm = admission(p, w=1, on=False)
    p.replicas[0].prefilling = 5
    assert (await adm.acquire(turn("job", home=None))).index == 0


async def test_through_the_gateway_with_continue_first_on() -> None:
    settings = {"continue_first": True, "admission_max_waiting": 1}
    async with cluster("affinity_cost", n=2, gw_settings=settings) as (c, _, _):

        async def job(i: int) -> set[str]:
            served = set()
            for t in range(3):
                r = await c.post("/v1/chat/completions", json=chat(300 + 30 * t, f" job {i}"),
                                 headers={"X-Session-ID": f"job-{i}"})  # fmt: skip
                assert r.status_code == 200
                served.add(r.headers[REPLICA_HEADER])
            return served

        homes = await asyncio.gather(*(job(i) for i in range(6)))
        state = (await c.get("/gateway/state")).json()
        page = (await c.get("/metrics")).text
    assert all(len(h) == 1 for h in homes)  # quiet cluster: sessions stay home
    assert state["continue_first"] is True and state["queued"] == {"new": 0, "continuing": 0}
    assert all(r["prefilling"] == 0 and r["in_flight"] == 0 for r in state["replicas"])
    assert "gateway_queue_wait_seconds_count" in page
