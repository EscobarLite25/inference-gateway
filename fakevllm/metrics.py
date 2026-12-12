"""The /metrics page, with vLLM 0.35.0's metric names (per the design doc, taken from its source).

UNVERIFIED until the phase 1.5 Kaggle output (metrics_idle.txt) is compared with this file.
Counters are declared without `_total`; prometheus_client adds it, as vLLM's exporter does.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from fakevllm.config import FakeReplicaConfig
from fakevllm.engine import Engine, Request

_TIME_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 40, 80, 160)
_TOKEN_BUCKETS = (1, 64, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
_IDLE_BUCKETS = (0.1, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600, 1800)


class ReplicaMetrics:
    def __init__(self, cfg: FakeReplicaConfig) -> None:
        self.registry = CollectorRegistry()
        r, labels = self.registry, ["model_name"]
        self._model = cfg.model

        self.running = Gauge("vllm:num_requests_running", "Requests running", labels, registry=r)
        self.waiting = Gauge("vllm:num_requests_waiting", "Requests waiting", labels, registry=r)
        self.kv_usage = Gauge(
            "vllm:kv_cache_usage_perc", "KV cache usage, 1 = 100%", labels, registry=r
        )
        self.preemptions = Counter("vllm:num_preemptions", "Preemptions", labels, registry=r)
        self.prefix_queries = Counter(
            "vllm:prefix_cache_queries", "Prefix cache queries, in tokens", labels, registry=r
        )
        self.prefix_hits = Counter(
            "vllm:prefix_cache_hits", "Prefix cache hits, in tokens", labels, registry=r
        )
        self.prompt_tokens = Counter(
            "vllm:prompt_tokens", "Prefill tokens processed", labels, registry=r
        )
        self.generation_tokens = Counter(
            "vllm:generation_tokens", "Generation tokens processed", labels, registry=r
        )
        self.ttft = Histogram(
            "vllm:time_to_first_token_seconds", "TTFT", labels, buckets=_TIME_BUCKETS, registry=r
        )
        self.queue_time = Histogram(
            "vllm:request_queue_time_seconds",
            "Time waiting",
            labels,
            buckets=_TIME_BUCKETS,
            registry=r,
        )
        self.prefill_time = Histogram(
            "vllm:request_prefill_time_seconds",
            "Prefill time",
            labels,
            buckets=_TIME_BUCKETS,
            registry=r,
        )
        self.prefill_kv_computed = Histogram(
            "vllm:request_prefill_kv_computed_tokens",
            "Prompt tokens computed (not cached) per request",
            labels,
            buckets=_TOKEN_BUCKETS,
            registry=r,
        )
        self.idle_before_evict = Histogram(
            "vllm:kv_block_idle_before_evict_seconds",
            "How long an evicted block had been idle",
            labels,
            buckets=_IDLE_BUCKETS,
            registry=r,
        )
        info = Gauge(
            "vllm:cache_config_info",
            "Cache configuration",
            ["block_size", "num_gpu_blocks", "enable_prefix_caching", "cache_dtype"],
            registry=r,
        )
        info.labels(str(cfg.block_size), str(cfg.num_blocks), "True", "auto").set(1)

        self._last = {"queries": 0, "hits": 0, "prompt": 0, "gen": 0, "preempt": 0}

    def on_finish(self, req: Request) -> None:
        m = self._model
        assert req.scheduled_at is not None and req.first_token_at is not None
        self.ttft.labels(m).observe(req.first_token_at - req.arrival)
        self.queue_time.labels(m).observe(req.scheduled_at - req.arrival)
        self.prefill_time.labels(m).observe(req.first_token_at - req.scheduled_at)
        self.prefill_kv_computed.labels(m).observe(req.prompt_len - req.cached_tokens)

    def on_evict(self, idle_seconds: float) -> None:
        self.idle_before_evict.labels(self._model).observe(idle_seconds)

    def refresh(self, engine: Engine) -> None:
        """Copy live engine state into the gauges and counters before a scrape."""
        m, s = self._model, engine.stats
        self.running.labels(m).set(engine.num_running)
        self.waiting.labels(m).set(engine.num_waiting)
        self.kv_usage.labels(m).set(engine.cache.usage)
        for key, counter, value in (
            ("queries", self.prefix_queries, s.prefix_queries),
            ("hits", self.prefix_hits, s.prefix_hits),
            ("prompt", self.prompt_tokens, s.prompt_tokens),
            ("gen", self.generation_tokens, s.generation_tokens),
            ("preempt", self.preemptions, s.preemptions),
        ):
            counter.labels(m).inc(value - self._last[key])
            self._last[key] = value
