"""The fake replica's HTTP API, called the way the gateway and replayer will call vLLM."""

import json
from collections.abc import AsyncIterator

import httpx
import pytest

from fakevllm.config import FakeReplicaConfig
from fakevllm.server import create_app

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    cfg = FakeReplicaConfig(tokenizer="simple", time_scale=0.001, max_model_len=4096)
    app = create_app(cfg)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://fake") as c:
            yield c


def long_chat(words: int) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are an agent. " + "context " * words},
        {"role": "user", "content": "Do the task."},
    ]


async def test_models_and_health(client: httpx.AsyncClient) -> None:
    assert (await client.get("/health")).status_code == 200
    data = (await client.get("/v1/models")).json()["data"][0]
    assert data["id"] == MODEL
    assert data["max_model_len"] == 4096


async def test_tokenize_chat_and_plain(client: httpx.AsyncClient) -> None:
    chat = (await client.post("/tokenize", json={"model": MODEL, "messages": long_chat(10)})).json()
    plain = (await client.post("/tokenize", json={"model": MODEL, "prompt": "a b c"})).json()
    assert chat["count"] == len(chat["tokens"]) > plain["count"] == 5
    assert chat["max_model_len"] == 4096


async def test_chat_reports_cached_tokens_on_repeat(client: httpx.AsyncClient) -> None:
    body = {"model": MODEL, "messages": long_chat(300), "max_tokens": 5, "ignore_eos": True}
    first = (await client.post("/v1/chat/completions", json=body)).json()
    second = (await client.post("/v1/chat/completions", json=body)).json()
    assert first["usage"]["completion_tokens"] == 5
    assert first["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    cached = second["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert cached > 0.8 * second["usage"]["prompt_tokens"]
    created = first["usage"]["prompt_tokens_details"]["created_cache_tokens"]
    assert created == first["usage"]["prompt_tokens"] // 64 * 64
    assert set(second["metrics"]) == {
        "time_to_first_token_ms",
        "time_to_first_content_token_ms",
        "generation_time_ms",
        "queue_time_ms",
        "mean_itl_ms",
        "tokens_per_second",
    }
    assert first["choices"][0]["message"]["role"] == "assistant"


async def test_stream_with_usage_chunk(client: httpx.AsyncClient) -> None:
    body = {
        "model": MODEL,
        "messages": long_chat(20),
        "max_tokens": 3,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    async with client.stream("POST", "/v1/chat/completions", json=body) as resp:
        lines = [ln async for ln in resp.aiter_lines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    payloads = [json.loads(ln[6:]) for ln in lines[:-1]]
    assert payloads[0]["choices"][0]["delta"]["role"] == "assistant"
    content = [p for p in payloads if p["choices"] and p["choices"][0]["delta"].get("content")]
    assert len(content) == 3
    assert content[-1]["choices"][0]["finish_reason"] == "length"
    usage = payloads[-1]
    assert usage["choices"] == [] and usage["usage"]["completion_tokens"] == 3


async def test_completions_accepts_token_ids(client: httpx.AsyncClient) -> None:
    body = {"model": MODEL, "prompt": list(range(200)), "max_tokens": 2}
    out = (await client.post("/v1/completions", json=body)).json()
    assert out["usage"]["prompt_tokens"] == 200
    assert out["object"] == "text_completion"


async def test_too_long_prompt_is_rejected(client: httpx.AsyncClient) -> None:
    body = {"model": MODEL, "prompt": list(range(4090)), "max_tokens": 10}
    resp = await client.post("/v1/completions", json=body)
    assert resp.status_code == 400
    assert "maximum context length" in resp.json()["message"]


async def test_metrics_page_has_vllm_names(client: httpx.AsyncClient) -> None:
    body = {"model": MODEL, "messages": long_chat(100), "max_tokens": 2}
    await client.post("/v1/chat/completions", json=body)
    await client.post("/v1/chat/completions", json=body)
    text = (await client.get("/metrics")).text
    for name in (
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:kv_cache_usage_perc",
        "vllm:num_preemptions_total",
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "vllm:request_prefill_kv_computed_tokens_bucket",
        "vllm:time_to_first_token_seconds_bucket",
    ):
        assert name in text, name
    assert 'block_size="64"' in text
    hits = next(ln for ln in text.splitlines() if ln.startswith("vllm:prefix_cache_hits_total"))
    assert float(hits.split()[-1]) > 0
