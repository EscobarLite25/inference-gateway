"""The gateway in front of fake replicas: routing, pass-through, failover, disconnects."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
from collections import Counter
from collections.abc import AsyncIterator

import httpx
import pytest
import uvicorn

from fakevllm.config import FakeReplicaConfig
from fakevllm.server import create_app as create_fake
from gateway.app import REPLICA_HEADER, create_app
from gateway.config import GatewayConfig
from gateway.policies import RouteRequest, make_policy
from gateway.replicas import Replica

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


class HostRouter(httpx.AsyncBaseTransport):
    """Sends http://rN/... to in-process app N; unknown or 'down' hosts refuse to connect."""

    def __init__(self, apps: dict[str, httpx.AsyncBaseTransport]) -> None:
        self.apps = apps
        self.down: set[str] = set()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host in self.down or host not in self.apps:
            raise httpx.ConnectError(f"{host} is down", request=request)
        return await self.apps[host].handle_async_request(request)


@contextlib.asynccontextmanager
async def cluster(
    policy: str, n: int = 3, gw_settings: dict[str, object] | None = None, **fake: object
) -> AsyncIterator[tuple[httpx.AsyncClient, HostRouter, object]]:
    cfg = FakeReplicaConfig.model_validate({"tokenizer": "simple", "time_scale": 0.001, **fake})
    fakes = [create_fake(cfg) for _ in range(n)]
    router = HostRouter({f"r{i}": httpx.ASGITransport(app=a) for i, a in enumerate(fakes)})
    gw = create_app(
        GatewayConfig(
            replicas=[f"http://r{i}" for i in range(n)], policy=policy, **(gw_settings or {})
        ),
        router,
    )
    async with contextlib.AsyncExitStack() as stack:
        for a in fakes:
            await stack.enter_async_context(a.router.lifespan_context(a))
        await stack.enter_async_context(gw.router.lifespan_context(gw))
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=gw), base_url="http://gw")
        async with client:
            yield client, router, gw


def chat(words: int, extra: str = "") -> dict[str, object]:
    return {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are an agent. " + "context " * words},
            {"role": "user", "content": "Do the task." + extra},
        ],
        "max_tokens": 4,
        "ignore_eos": True,
    }


async def test_round_robin_spreads_requests() -> None:
    async with cluster("round_robin") as (c, _, _):
        served = [
            (await c.post("/v1/chat/completions", json=chat(50))).headers[REPLICA_HEADER]
            for _ in range(9)
        ]
    assert Counter(served) == {"r0": 3, "r1": 3, "r2": 3}


async def test_session_hash_keeps_a_session_home_and_its_cache_warm() -> None:
    async with cluster("session_hash") as (c, _, _):
        homes = {}
        for s in range(12):
            body = chat(300, extra=f" session {s}")
            seen = set()
            for turn in range(3):
                r = await c.post(
                    "/v1/chat/completions", json=body, headers={"X-Session-ID": f"sess-{s}"}
                )
                assert r.status_code == 200
                seen.add(r.headers[REPLICA_HEADER])
                cached = r.json()["usage"]["prompt_tokens_details"]["cached_tokens"]
                if turn > 0:  # same replica again: the prompt is cached
                    assert cached > 0.8 * r.json()["usage"]["prompt_tokens"]
            assert len(seen) == 1
            homes[s] = seen.pop()
        state = (await c.get("/gateway/state")).json()
    assert len(set(homes.values())) > 1  # different sessions spread over replicas
    assert state["policy"] == "session_hash"
    assert sum(r["requests"] for r in state["replicas"]) == 36


async def test_round_robin_moves_sessions_and_loses_the_cache() -> None:
    async with cluster("round_robin") as (c, _, _):
        body = chat(300)
        hits = []
        for _ in range(3):
            r = await c.post("/v1/chat/completions", json=body, headers={"X-Session-ID": "s"})
            hits.append(r.json()["usage"]["prompt_tokens_details"]["cached_tokens"])
    assert hits == [0, 0, 0]  # three turns, three replicas, three cold prefills


async def test_streaming_passes_through_with_usage_and_metrics() -> None:
    async with cluster("round_robin", n=1) as (c, _, _):
        body = {**chat(100), "stream": True, "stream_options": {"include_usage": True}}
        r = await c.post("/v1/chat/completions", json=body)
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        events = [ln[6:] for ln in r.text.splitlines() if ln.startswith("data: ")]
        assert events[-1] == "[DONE]"
        last = json.loads(events[-2])
        assert last["choices"] == [] and last["usage"]["completion_tokens"] == 4
        assert "time_to_first_token_ms" in last["metrics"]
        await c.post("/v1/chat/completions", json=body)
        state = (await c.get("/gateway/state")).json()
        page = (await c.get("/metrics")).text
    rep = state["replicas"][0]
    assert rep["in_flight"] == 0 and rep["hit_rate"] > 0.3  # second request hit the cache
    assert 'gateway_requests_total{replica="r0",status="200"} 2.0' in page


async def test_a_dead_replica_is_skipped_and_none_left_gives_503() -> None:
    async with cluster("round_robin") as (c, router, gw):
        router.down.add("r1")
        served = [
            (await c.post("/v1/chat/completions", json=chat(20))).headers[REPLICA_HEADER]
            for _ in range(6)
        ]
        assert "r1" not in served and len(served) == 6
        state = (await c.get("/gateway/state")).json()
        assert [r["healthy"] for r in state["replicas"]] == [True, False, True]

        router.down.update({"r0", "r2"})
        r = await c.post("/v1/chat/completions", json=chat(20))
        assert r.status_code == 503
        assert (await c.get("/health")).status_code == 503

        router.down.clear()  # replicas return on the next successful poll
        await gw.state.pool.poll_all()
        assert (await c.post("/v1/chat/completions", json=chat(20))).status_code == 200


async def test_client_errors_pass_through_without_blaming_the_replica() -> None:
    async with cluster("round_robin", n=1, max_model_len=256) as (c, _, _):
        r = await c.post("/v1/chat/completions", json=chat(1000))
        assert r.status_code == 400  # prompt longer than max_model_len
        state = (await c.get("/gateway/state")).json()
    assert state["replicas"][0]["healthy"] is True


async def test_models_endpoint_comes_from_a_replica() -> None:
    async with cluster("least_loaded") as (c, _, _):
        r = await c.get("/v1/models")
    assert r.json()["data"][0]["id"] == MODEL


# --- policies on their own -------------------------------------------------------------
def replicas(n: int) -> list[Replica]:
    return [Replica(i, f"http://r{i}") for i in range(n)]


def test_least_loaded_picks_fewest_in_flight_then_shortest_queue() -> None:
    p = make_policy("least_loaded")
    reps = replicas(3)
    reps[0].in_flight, reps[1].in_flight, reps[2].in_flight = 2, 1, 1
    reps[1].metrics.waiting = 3
    assert p.choose(RouteRequest(None, "/"), reps).name == "r2"
    # an idle cluster is spread, not piled onto r0
    idle = replicas(3)
    assert {p.choose(RouteRequest(None, "/"), idle).name for _ in range(3)} == {"r0", "r1", "r2"}


def test_session_hash_only_moves_sessions_of_a_removed_replica() -> None:
    p = make_policy("session_hash")
    reps = replicas(4)
    before = {f"s{i}": p.choose(RouteRequest(f"s{i}", "/"), reps).name for i in range(400)}
    assert len(set(before.values())) == 4
    after = {s: p.choose(RouteRequest(s, "/"), reps[:3]).name for s in before}
    moved = [s for s in before if before[s] != after[s]]
    assert moved and all(before[s] == "r3" for s in moved)


def test_unknown_policy_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown policy"):
        make_policy("nope")


# --- real sockets: a client that hangs up stops the work on the replica -------------------
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextlib.asynccontextmanager
async def serve(app: object, port: int) -> AsyncIterator[None]:
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="warning"))  # type: ignore[arg-type]
    task = asyncio.create_task(server.serve())
    while not server.started:  # noqa: ASYNC110 (uvicorn offers no event to wait on)
        await asyncio.sleep(0.01)
    try:
        yield
    finally:
        server.should_exit = True
        await task


async def running(url: str) -> float:
    async with httpx.AsyncClient() as c:
        page = (await c.get(f"{url}/metrics")).text
    line = next(ln for ln in page.splitlines() if ln.startswith("vllm:num_requests_running{"))
    return float(line.rsplit(" ", 1)[1])


async def test_client_disconnect_aborts_the_request_on_the_replica() -> None:
    fake_port, gw_port = free_port(), free_port()
    fake_url = f"http://127.0.0.1:{fake_port}"
    fake = create_fake(FakeReplicaConfig(tokenizer="simple", time_scale=0.1))
    gw = create_app(GatewayConfig(replicas=[fake_url], poll_interval_s=0.05))
    async with serve(fake, fake_port), serve(gw, gw_port):
        body = {**chat(50), "max_tokens": 5000, "stream": True}
        async with (
            httpx.AsyncClient(timeout=30) as c,
            c.stream("POST", f"http://127.0.0.1:{gw_port}/v1/chat/completions", json=body) as r,
        ):
            got = 0
            async for line in r.aiter_lines():
                got += line.startswith("data: ")
                if got >= 3:
                    break  # leaving the block closes the connection mid-answer
        assert got == 3
        for _ in range(100):
            if await running(fake_url) == 0:
                break
            await asyncio.sleep(0.05)
        assert await running(fake_url) == 0  # the replica stopped generating
        async with httpx.AsyncClient() as c:
            state = (await c.get(f"http://127.0.0.1:{gw_port}/gateway/state")).json()
            page = (await c.get(f"http://127.0.0.1:{gw_port}/metrics")).text
    assert state["replicas"][0]["in_flight"] == 0
    assert 'gateway_client_disconnects_total{replica="r0"} 1.0' in page
