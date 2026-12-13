"""The gateway: an OpenAI-compatible proxy that schedules agent sessions over vLLM replicas.

    POST /v1/chat/completions, /v1/completions   routed by the configured policy
    GET  /v1/models                              from any healthy replica
    GET  /health                                 200 while at least one replica is routable
    GET  /metrics                                the gateway's own Prometheus page
    GET  /gateway/state                          replicas and sessions as the gateway sees them

For every request:

1. Resolve the session (X-Session-ID, else a fingerprint of the opening messages) and
   estimate the prompt's size from the session's last turn.
2. Admission (continue-first, when on) decides when the request may go; the policy decides
   where. Moving a session away from its home replica is a migration, counted with its
   reason.
3. Stream the request and the answer through unchanged. vLLM is always asked for usage;
   if the client did not ask for it, the usage chunk is removed again on the way back.
4. From the usage: update the session (home, size of its last prompt), the replica's
   prompt-reading cost model (vLLM's own time to first token), and the counters.
5. Cache breaks (gateway/cachebreak.py): the messages are compared with the previous
   turn's on the request path (an `X-Cache-Break` header says where they changed); the
   rendered tokens are compared off the path, with the eviction cross-check.

The gateway adds one response header, `X-Gateway-Replica`, naming the replica that served
the request. If the client disconnects mid-answer, the connection to the replica is closed
too, so vLLM aborts the request and frees its KV blocks.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.background import BackgroundTask

from gateway import cachebreak
from gateway.admission import Admission
from gateway.config import GatewayConfig
from gateway.metrics import GatewayMetrics
from gateway.policies import RouteRequest, make_policy
from gateway.policies.base import expected_cached_tokens
from gateway.replicas import Replica, ReplicaPool
from gateway.session import (
    InMemorySessionStore,
    SessionRecord,
    estimate_prompt_tokens,
    prompt_chars,
    resolve,
)
from gateway.vllm_compat import Usage, parse_usage

# never forwarded: they describe one hop, not the request
_HOP_HEADERS = {
    "host", "content-length", "connection", "keep-alive", "transfer-encoding", "te",
    "trailer", "upgrade", "proxy-authorization", "proxy-authenticate", "accept-encoding",
}  # fmt: skip
REPLICA_HEADER = "X-Gateway-Replica"
CACHE_BREAK_HEADER = "X-Cache-Break"


class SSERelay:
    """Passes a server-sent-event stream through, event by event.

    On the way it notices the first generated token, picks up the final usage object, and
    (when `strip_usage`) drops the usage-only event the client did not ask for.
    """

    def __init__(self, strip_usage: bool, on_first_token: Callable[[], None]) -> None:
        self._buf = b""
        self.strip_usage = strip_usage
        self.usage: Usage | None = None
        self.first_token_seen = False
        self._on_first_token = on_first_token

    def feed(self, chunk: bytes) -> bytes:
        self._buf += chunk
        *events, self._buf = self._buf.split(b"\n\n")
        return b"".join(e + b"\n\n" for e in events if self._keep(e))

    def flush(self) -> bytes:
        rest, self._buf = self._buf, b""
        return rest if rest and self._keep(rest) else b""

    def _keep(self, event: bytes) -> bool:
        if not event.startswith(b"data: {"):
            return True
        if not self.first_token_seen and _has_token(event):
            self.first_token_seen = True
            self._on_first_token()
        if b'"prompt_tokens"' in event:
            try:
                payload = json.loads(event[6:])
            except ValueError:
                return True
            usage = parse_usage(payload)
            if usage is not None:
                self.usage = usage
                if self.strip_usage and not payload.get("choices"):
                    return False
        return True


def _has_token(event: bytes) -> bool:
    try:
        payload = json.loads(event[6:])
    except ValueError:
        return False
    for ch in payload.get("choices") or []:
        if (ch.get("delta") or {}).get("content") or ch.get("text"):
            return True
    return False


def create_app(cfg: GatewayConfig, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    """`transport` lets tests route the upstream calls to in-process fake replicas."""
    pool = ReplicaPool(cfg, transport)
    policy = make_policy(
        cfg.policy,
        affinity_margin_s=cfg.affinity_margin_s,
        affinity_interference_weight=cfg.affinity_interference_weight,
    )
    store = InMemorySessionStore(cfg.session_idle_timeout_s * cfg.clock_scale)
    gm = GatewayMetrics(policy.name)

    def on_admit(cls: str, waited: float, promoted: bool) -> None:
        gm.queue_wait.labels(cls).observe(waited)
        if promoted:
            gm.promotions.inc()

    admission = Admission(
        pool,
        policy,
        enabled=cfg.continue_first,
        max_waiting=cfg.admission_max_waiting,
        t_max_s=cfg.admission_t_max_s * cfg.clock_scale,
        on_admit=on_admit,
    )
    pool.after_poll.append(admission.pump)
    timeout = httpx.Timeout(cfg.read_timeout_s, connect=cfg.connect_timeout_s)
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=512)
    client = httpx.AsyncClient(timeout=timeout, limits=limits, transport=transport)
    detector = cachebreak.Detector(
        client, gm, render=cfg.cachebreak_render, log_path=cfg.cachebreak_log
    )
    counter = {"requests": 0}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await pool.start()
        try:
            yield
        finally:
            await pool.stop()
            await detector.drain()
            detector.close()
            await client.aclose()

    app = FastAPI(title="agent-gateway", lifespan=lifespan)
    app.state.pool = pool
    app.state.policy = policy
    app.state.sessions = store
    app.state.admission = admission
    app.state.detector = detector
    app.state.metrics = gm

    def on_answered(
        rep: Replica,
        rec: SessionRecord | None,
        turn: int,
        chars: int,
        usage: Usage | None,
        check: cachebreak.TurnCheck | None,
    ) -> None:
        """A request finished with 200: learn from its usage."""
        if check is not None:
            check.cached_tokens = usage.cached_tokens if usage else None
            check.prompt_tokens = usage.prompt_tokens if usage else None
            detector.finish(check)
        if rec is not None:
            rec.home = rep.index
            rec.last_seen = time.monotonic()
        if usage is None or usage.prompt_tokens is None:
            return
        cached = usage.cached_tokens or 0
        rep.prompt_tokens += usage.prompt_tokens
        rep.cached_tokens += cached
        gm.prompt_tokens.labels(rep.name).inc(usage.prompt_tokens)
        gm.cached_tokens.labels(rep.name).inc(cached)
        if turn > 0:  # a continuing turn: what it had to read again
            gm.reread_tokens.inc(usage.prompt_tokens - cached)
        if usage.ttft_ms is not None:
            rep.prefill.observe(usage.prompt_tokens, cached, usage.ttft_ms / 1000)
        if rep.lru is not None and rec is not None:  # its blocks are now the newest there
            rep.lru.touch(
                rec.session_id,
                usage.prompt_tokens,
                usage.prompt_tokens + (usage.completion_tokens or 0),
            )
            rep.lru.prune(rep.metrics.kv_capacity_tokens)
        if rec is not None:
            rec.last_prompt_tokens = usage.prompt_tokens
            rec.last_prompt_chars = chars
            rec.last_output_tokens = usage.completion_tokens or 0
            rec.prompt_tokens += usage.prompt_tokens
            rec.cached_tokens += cached

    async def proxy(request: Request, path: str) -> Response:
        raw = await request.body()
        try:
            body: dict[str, Any] = json.loads(raw)
        except ValueError:
            return JSONResponse({"error": {"message": "body must be JSON"}}, status_code=400)
        streaming = bool(body.get("stream"))

        # 1. session and size
        rec = resolve(store, request.headers.get(cfg.session_header), body)
        turn = rec.turns if rec is not None else 0
        chars = prompt_chars(body)
        est_tokens = estimate_prompt_tokens(rec, chars, cfg.default_chars_per_token)
        ending = request.headers.get(cfg.session_end_header, "").lower() == "true"

        # cache break, inline: did the client change a message it had already sent?
        snap = cachebreak.snapshot(body)
        inline = None
        reusable: int | None = None
        if rec is not None:
            if rec.turns > 0:
                inline = cachebreak.inline_check(rec.last_snapshot, snap)
            if inline is not None:
                cpt = rec.chars_per_token or cfg.default_chars_per_token
                reusable = int(inline.reusable_chars / cpt)
            rec.last_snapshot = snap
        counter["requests"] += 1
        if counter["requests"] % 256 == 0:
            store.expire(time.monotonic())

        strip_usage = False
        if streaming and cfg.force_usage:
            opts = body.get("stream_options") or {}
            if not opts.get("include_usage"):
                body["stream_options"] = {**opts, "include_usage": True}
                raw = json.dumps(body).encode()
                strip_usage = True
        headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP_HEADERS}

        # 2. route and send; retry elsewhere only if nothing reached the replica
        req = RouteRequest(
            session_id=rec.session_id if rec else None,
            path=path,
            session=rec,
            est_prompt_tokens=est_tokens,
            reusable_tokens=reusable,
        )
        tried: set[int] = set()
        while True:
            t0 = time.perf_counter()
            try:
                rep = await admission.acquire(req, frozenset(tried))  # counts it in prefilling
            except LookupError:
                gm.no_replica.inc()
                return JSONResponse(
                    {"error": {"message": "no healthy replica", "type": "service_unavailable"}},
                    status_code=503,
                )
            gm.route_seconds.observe(time.perf_counter() - t0)
            tried.add(rep.index)

            est_prefill_s = rep.prefill.predict(expected_cached_tokens(req, rep), est_tokens)
            rep.in_flight += 1
            rep.pending_prefill_s += est_prefill_s
            if rep.lru is not None and rec is not None:  # in use from now: not evictable
                prev = rep.lru.get(rec.session_id)
                rep.lru.touch(
                    rec.session_id,
                    prev.reusable if prev else 0,
                    max(est_tokens, prev.held if prev else 0),
                )
            sent = time.perf_counter()
            try:
                upstream = await client.send(
                    client.build_request("POST", f"{rep.url}{path}", content=raw, headers=headers),
                    stream=True,
                )
            except httpx.HTTPError as e:
                rep.in_flight -= 1
                rep.prefilling -= 1
                rep.pending_prefill_s = max(0.0, rep.pending_prefill_s - est_prefill_s)
                admission.pump()
                if isinstance(e, httpx.ConnectError | httpx.ConnectTimeout):
                    pool.mark_failed(rep)
                    gm.upstream_errors.labels(rep.name, "connect").inc()
                    if cfg.retry_on_connect_error:
                        continue
                else:
                    gm.upstream_errors.labels(rep.name, type(e).__name__).inc()
                return _bad_gateway(rep, e)
            break

        rep.requests += 1
        check = None
        if rec is not None:
            # cache break, rendered: start the /tokenize call now, compare when answered
            prev_render = rec.render_task
            rec.render_task = (
                detector.start_render(rep.url, body) if cfg.cachebreak_render else None
            )
            check = cachebreak.TurnCheck(
                session_id=rec.session_id,
                turn=turn,
                replica=rep.name,
                block=rep.block_size,
                served_home=turn > 0 and rec.home == rep.index,
                inline=inline,
                prev_render=prev_render,
                render=rec.render_task,
            )
            rec.turns += 1
            if rec.home is None:
                gm.route_decisions.labels("new").inc()
            elif rec.home == rep.index:
                gm.route_decisions.labels("home").inc()
            else:
                home_ok = any(r.index == rec.home and r.healthy for r in pool.replicas)
                reason = "policy" if home_ok else "home_unhealthy"
                rec.migrations += 1
                gm.route_decisions.labels("move").inc()
                gm.migrations.labels(reason).inc()

        out_headers = {REPLICA_HEADER: rep.name}
        if inline is not None:
            out_headers[CACHE_BREAK_HEADER] = inline.location
        status = upstream.status_code
        state = {"prefill_pending": True, "released": False}

        def first_token() -> None:
            if state["prefill_pending"]:
                state["prefill_pending"] = False
                rep.prefilling -= 1
                rep.pending_prefill_s = max(0.0, rep.pending_prefill_s - est_prefill_s)
                gm.ttfb.labels(rep.name).observe(time.perf_counter() - sent)
                admission.pump()  # this replica may have room again

        def release() -> None:
            if not state["released"]:
                state["released"] = True
                first_token()
                rep.in_flight -= 1
                gm.requests.labels(rep.name, str(status)).inc()
                if ending and rec is not None:
                    store.delete(rec.session_id)
                    gm.session_ends.inc()

        # 3a. whole responses (and every error)
        if not streaming or status != 200:
            try:
                content = await upstream.aread()
            except httpx.HTTPError as e:
                gm.upstream_errors.labels(rep.name, type(e).__name__).inc()
                return _bad_gateway(rep, e)
            finally:
                await upstream.aclose()
                release()
            if status == 200:
                usage = None
                with suppress(ValueError):
                    usage = parse_usage(json.loads(content))
                on_answered(rep, rec, turn, chars, usage, check)
            return Response(
                content,
                status_code=status,
                media_type=upstream.headers.get("content-type", "application/json"),
                headers=out_headers,
            )

        # 3b. streams
        relay = SSERelay(strip_usage, first_token)

        async def stream() -> AsyncGenerator[bytes]:
            finished = False
            try:
                async for chunk in upstream.aiter_bytes():
                    out = relay.feed(chunk)
                    if out:
                        yield out
                tail = relay.flush()
                if tail:
                    yield tail
                finished = True
            except httpx.HTTPError:
                gm.upstream_errors.labels(rep.name, "stream").inc()
            finally:
                # also runs when the client disconnects (the task is cancelled): closing
                # the upstream connection makes vLLM abort the request
                if not finished:
                    gm.client_disconnects.labels(rep.name).inc()
                await upstream.aclose()
                release()
                if finished:
                    on_answered(rep, rec, turn, chars, relay.usage, check)

        return StreamingResponse(
            stream(),
            status_code=status,
            media_type=upstream.headers.get("content-type", "text/event-stream"),
            headers=out_headers,
            background=BackgroundTask(_close_and_release, upstream, release),
        )

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        return await proxy(request, "/v1/chat/completions")

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await proxy(request, "/v1/completions")

    @app.get("/v1/models")
    async def models() -> Response:
        for rep in pool.healthy():
            try:
                r = await client.get(f"{rep.url}/v1/models")
                return Response(r.content, r.status_code, media_type="application/json")
            except httpx.HTTPError:
                continue
        return JSONResponse({"error": {"message": "no healthy replica"}}, status_code=503)

    @app.get("/health")
    async def health() -> Response:
        ok = bool(pool.healthy())
        return JSONResponse({"healthy_replicas": len(pool.healthy())}, 200 if ok else 503)

    @app.get("/metrics")
    async def metrics() -> Response:
        gm.refresh(pool, len(store))
        for cls, n in admission.queued().items():
            gm.queued.labels(cls).set(n)
        return Response(generate_latest(gm.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/gateway/state")
    async def state() -> dict[str, Any]:
        return {
            "policy": policy.name,
            "sessions": len(store),
            "continue_first": admission.enabled,
            "queued": admission.queued(),
            "replicas": [r.snapshot() for r in pool.replicas],
        }

    return app


async def _close_and_release(upstream: httpx.Response, release: Callable[[], None]) -> None:
    """Safety net when the body generator never ran (client gone before the first chunk)."""
    await upstream.aclose()
    release()


def _bad_gateway(rep: Replica, e: Exception) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": f"replica {rep.name} failed: {e!r}", "type": "bad_gateway"}},
        status_code=502,
        headers={REPLICA_HEADER: rep.name},
    )
