"""HTTP face of the fake replica: the vLLM OpenAI-compatible endpoints the gateway uses.

  GET  /health, /v1/models, /metrics
  POST /tokenize, /v1/completions, /v1/chat/completions   (streaming and not)

Response shapes follow vLLM 0.35.0's OpenAI server as captured on a T4 in phase 1.5
(docs/phase1.5-kaggle-findings.md): `usage.prompt_tokens_details.{cached_tokens,
created_cache_tokens}` and, with --enable-per-request-metrics, a top-level `metrics` object
(also on the final usage chunk of a stream).
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from prometheus_client import generate_latest

from fakevllm.config import FakeReplicaConfig
from fakevllm.engine import Engine
from fakevllm.engine import Request as EngineRequest
from fakevllm.metrics import ReplicaMetrics
from fakevllm.tokenizer import Tokenizer, load_tokenizer


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(
        {"object": "error", "message": message, "type": "BadRequestError", "code": status},
        status_code=status,
    )


def _usage(req: EngineRequest, block_size: int) -> dict[str, Any]:
    full_blocks = req.prompt_len // block_size * block_size
    return {
        "prompt_tokens": req.prompt_len,
        "total_tokens": req.prompt_len + req.generated,
        "completion_tokens": req.generated,
        "prompt_tokens_details": {
            "cached_tokens": req.cached_tokens,
            "created_cache_tokens": max(0, full_blocks - req.cached_tokens),
        },
    }


def _timings(req: EngineRequest) -> dict[str, Any]:
    """vLLM's --enable-per-request-metrics object. Field names verified on vLLM 0.35.0.

    Whether real vLLM measures time_to_first_token_ms from arrival or from scheduling is NOT
    yet verified (the phase 1.5 run had no queueing). The design doc assumes scheduling; the
    fake follows it until a run with queueing settles it.
    """
    sched = req.scheduled_at if req.scheduled_at is not None else req.arrival
    first = req.first_token_at if req.first_token_at is not None else sched
    end = req.finished_at if req.finished_at is not None else first
    gen_ms = (end - first) * 1000
    itl = gen_ms / (req.generated - 1) if req.generated > 1 else 0.0
    return {
        "time_to_first_token_ms": (first - sched) * 1000,
        "time_to_first_content_token_ms": (first - sched) * 1000,
        "generation_time_ms": gen_ms,
        "queue_time_ms": (sched - req.arrival) * 1000,
        "mean_itl_ms": itl,
        "tokens_per_second": req.generated / (end - sched) if end > sched else 0.0,
    }


def create_app(cfg: FakeReplicaConfig, tokenizer: Tokenizer | None = None) -> FastAPI:
    tok = tokenizer or load_tokenizer(cfg.tokenizer, cfg.model)
    metrics = ReplicaMetrics(cfg)
    engine_box: dict[str, Engine] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        engine = Engine(cfg, on_finish=metrics.on_finish, on_evict=metrics.on_evict)
        engine.start()
        engine_box["e"] = engine
        yield
        await engine.stop()

    app = FastAPI(title="fake vLLM", lifespan=lifespan)
    app.state.cfg = cfg
    app.state.engine_box = engine_box

    def engine() -> Engine:
        return engine_box["e"]

    # --- plain endpoints -----------------------------------------------------------
    @app.get("/health")
    async def health() -> Response:
        return Response(status_code=200)

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": cfg.model,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "vllm",
                    "root": cfg.model,
                    "parent": None,
                    "max_model_len": cfg.max_model_len,
                }
            ],
        }

    @app.get("/metrics")
    async def prom() -> PlainTextResponse:
        metrics.refresh(engine())
        return PlainTextResponse(generate_latest(metrics.registry).decode())

    # --- tokenization -------------------------------------------------------------
    rendered: OrderedDict[str, list[int]] = OrderedDict()  # the gateway's /tokenize calls
    # render the same prompt as the request itself: tokenize it once (CPU time here would
    # otherwise stall the simulated engine)

    def prompt_ids(body: dict[str, Any], chat: bool) -> list[int]:
        if chat:
            key = json.dumps(
                [body.get("messages"), body.get("tools"), body.get("chat_template_kwargs"),
                 body.get("add_generation_prompt", True)], sort_keys=True,
            )  # fmt: skip
            if key in rendered:
                rendered.move_to_end(key)
                return list(rendered[key])
            text = tok.render_chat(
                body.get("messages") or [],
                tools=body.get("tools"),
                add_generation_prompt=body.get("add_generation_prompt", True),
                chat_template_kwargs=body.get("chat_template_kwargs"),
            )
            ids = tok.encode(text)
            rendered[key] = ids
            if len(rendered) > 64:
                rendered.popitem(last=False)
            return list(ids)
        prompt = body.get("prompt", "")
        if isinstance(prompt, list) and all(isinstance(x, int) for x in prompt):
            return list(prompt)
        if isinstance(prompt, list):  # batch of prompts: not needed here
            raise ValueError("batched prompts are not supported by the fake replica")
        return tok.encode(str(prompt))

    @app.post("/tokenize")
    async def tokenize(request: Request) -> Response:
        body = await request.json()
        ids = prompt_ids(body, chat="messages" in body)
        body_out = {"count": len(ids), "max_model_len": cfg.max_model_len, "tokens": ids}
        return JSONResponse({**body_out, "token_strs": None})

    # --- generation -----------------------------------------------------------------
    async def generate(request: Request, chat: bool) -> Response:
        body = await request.json()
        try:
            ids = prompt_ids(body, chat)
        except ValueError as e:
            return _error(400, str(e))
        max_tokens = int(
            body.get("max_tokens") or body.get("max_completion_tokens") or cfg.default_max_tokens
        )
        if len(ids) + max_tokens > cfg.max_model_len:
            return _error(
                400,
                f"This model's maximum context length is {cfg.max_model_len} tokens. However, "
                f"you requested {len(ids) + max_tokens} tokens ({len(ids)} in the messages, "
                f"{max_tokens} in the completion).",
            )
        await asyncio.sleep(cfg.request_overhead_s * cfg.time_scale)
        req = engine().submit(ids, max_tokens)
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
        created = int(time.time())
        model = body.get("model") or cfg.model
        text_piece = tok.decode_token(0)
        obj = "chat.completion" if chat else "text_completion"

        if not body.get("stream"):
            n = 0
            async for _ in engine().stream(req):
                n += 1
            if req.error:
                return _error(400, req.error)
            choice: dict[str, Any] = {"index": 0, "finish_reason": "length", "logprobs": None}
            if chat:
                choice["message"] = {"role": "assistant", "content": text_piece * n}
            else:
                choice["text"] = text_piece * n
            return JSONResponse(
                {
                    "id": rid,
                    "object": obj,
                    "created": created,
                    "model": model,
                    "choices": [choice],
                    "usage": _usage(req, cfg.block_size),
                    "metrics": _timings(req),
                }
            )

        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        chunk_obj = "chat.completion.chunk" if chat else "text_completion"

        def chunk(choices: list[dict[str, Any]], **extra: Any) -> str:
            payload = {"id": rid, "object": chunk_obj, "created": created, "model": model}
            payload["choices"] = choices
            payload.update(extra)
            return f"data: {json.dumps(payload)}\n\n"

        async def sse() -> AsyncIterator[str]:
            n = 0
            async for _ in engine().stream(req):
                n += 1
                if chat and n == 1:  # like vLLM: the role chunk comes with the first token
                    yield chunk([{"index": 0, "delta": {"role": "assistant", "content": ""}}])
                last = n >= req.max_tokens
                c: dict[str, Any] = {"index": 0, "finish_reason": "length" if last else None}
                if chat:
                    c["delta"] = {"content": text_piece}
                else:
                    c["text"] = text_piece
                yield chunk([c])
            if include_usage:
                yield chunk([], usage=_usage(req, cfg.block_size), metrics=_timings(req))
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await generate(request, chat=False)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await generate(request, chat=True)

    return app
