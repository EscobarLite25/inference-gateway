"""Everything the gateway knows about vLLM 0.35.0's formats, in one place.

Names and fields were checked against a real server on a T4 in phase 1.5
(docs/phase1.5-kaggle-findings.md, results/phase1.5/metrics_idle.txt). If a vLLM upgrade
renames something, this is the only file to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from prometheus_client.parser import text_string_to_metric_families

# gauges: current value
RUNNING = "vllm:num_requests_running"
WAITING = "vllm:num_requests_waiting"
KV_USAGE = "vllm:kv_cache_usage_perc"  # 0..1 despite the name
# counters: totals since start (exported with a _total suffix)
PREFIX_QUERIES = "vllm:prefix_cache_queries_total"
PREFIX_HITS = "vllm:prefix_cache_hits_total"
PREEMPTIONS = "vllm:num_preemptions_total"
# info: labels carry the cache size
CACHE_CONFIG = "vllm:cache_config_info"


@dataclass
class ReplicaMetrics:
    """One reading of a replica's /metrics page, summed over label sets (engines)."""

    running: float = 0.0
    waiting: float = 0.0
    kv_usage: float = 0.0
    prefix_queries: float = 0.0
    prefix_hits: float = 0.0
    preemptions: float = 0.0
    block_size: int | None = None
    num_gpu_blocks: int | None = None
    extra: dict[str, float] = field(default_factory=dict)

    @property
    def kv_capacity_tokens(self) -> int | None:
        if self.block_size is None or self.num_gpu_blocks is None:
            return None
        return self.block_size * self.num_gpu_blocks


_SUMMED = {
    RUNNING: "running",
    WAITING: "waiting",
    PREFIX_QUERIES: "prefix_queries",
    PREFIX_HITS: "prefix_hits",
    PREEMPTIONS: "preemptions",
}


def parse_metrics(text: str) -> ReplicaMetrics:
    m = ReplicaMetrics()
    kv: list[float] = []
    for fam in text_string_to_metric_families(text):
        for s in fam.samples:
            attr = _SUMMED.get(s.name)
            if attr is not None:
                setattr(m, attr, getattr(m, attr) + float(s.value))
            elif s.name == KV_USAGE:
                kv.append(float(s.value))
            elif s.name == CACHE_CONFIG:
                if "block_size" in s.labels:
                    m.block_size = int(s.labels["block_size"])
                if s.labels.get("num_gpu_blocks", "").isdigit():
                    m.num_gpu_blocks = int(s.labels["num_gpu_blocks"])
    if kv:  # one value per engine: the average is the fraction of all blocks in use
        m.kv_usage = sum(kv) / len(kv)
    return m


@dataclass
class Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    ttft_ms: float | None = None  # vLLM's own, from --enable-per-request-metrics
    queue_ms: float | None = None


def parse_usage(payload: dict[str, Any]) -> Usage | None:
    """Usage from a full response, or from the final chunk of a stream (choices == [])."""
    u = payload.get("usage")
    if not u:
        return None
    details = u.get("prompt_tokens_details") or {}
    metrics = payload.get("metrics") or {}
    return Usage(
        prompt_tokens=u.get("prompt_tokens"),
        completion_tokens=u.get("completion_tokens"),
        cached_tokens=details.get("cached_tokens"),
        ttft_ms=metrics.get("time_to_first_token_ms"),
        queue_ms=metrics.get("queue_time_ms"),
    )
