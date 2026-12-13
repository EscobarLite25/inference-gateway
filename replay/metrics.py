"""Job-level metrics from a replay, plus vLLM's own cache counters.

Reported per run (design doc, Metrics table): JCT p50/p95/p99; turn TTFT p50/p95 split into
first and later turns; prefix cache hit rate from vLLM counters summed over replicas (and,
as a cross-check, from each response's cached_tokens); preemptions; session goodput against
a JCT target; completed jobs per hour per GPU.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import httpx
import numpy as np
import pandas as pd
from prometheus_client.parser import text_string_to_metric_families

COUNTERS = {
    "queries": "vllm:prefix_cache_queries_total",
    "hits": "vllm:prefix_cache_hits_total",
    "preemptions": "vllm:num_preemptions_total",
    "prompt_tokens": "vllm:prompt_tokens_total",
    "generation_tokens": "vllm:generation_tokens_total",
}


def parse_counters(text: str) -> dict[str, float]:
    """Sum the counters we care about over all label sets on one /metrics page."""
    wanted = {v: k for k, v in COUNTERS.items()}
    out = dict.fromkeys(COUNTERS, 0.0)
    for fam in text_string_to_metric_families(text):
        for sample in fam.samples:
            key = wanted.get(sample.name)
            if key is not None:
                out[key] += float(sample.value)
    return out


async def scrape(replicas: Iterable[str]) -> dict[str, dict[str, float]]:
    out = {}
    async with httpx.AsyncClient(timeout=10) as c:
        for url in replicas:
            out[url] = parse_counters((await c.get(f"{url}/metrics")).text)
    return out


def counter_delta(
    before: dict[str, dict[str, float]], after: dict[str, dict[str, float]]
) -> dict[str, float]:
    total = dict.fromkeys(COUNTERS, 0.0)
    for url, vals in after.items():
        for k, v in vals.items():
            total[k] += v - before.get(url, {}).get(k, 0.0)
    return total


def _pcts(series: pd.Series, qs: Sequence[int]) -> dict[str, float | None]:
    arr = series.dropna().to_numpy(dtype=float)
    return {f"p{q}": (float(np.percentile(arr, q)) if arr.size else None) for q in qs}


def summarize(
    turns: pd.DataFrame,
    sessions: pd.DataFrame,
    counters: dict[str, float] | None,
    n_gpus: int,
    jct_target_s: float | None = None,
) -> dict[str, Any]:
    ok = sessions[sessions["ok"]]
    wall = float(ok["end_s"].max() - sessions["arrival_s"].min()) if len(ok) else 0.0
    good_turns = turns[turns["error"].isna()]
    first = good_turns[good_turns["turn"] == 0]
    later = good_turns[good_turns["turn"] > 0]
    out: dict[str, Any] = {
        "sessions": len(sessions),
        "sessions_ok": len(ok),
        "turns": len(turns),
        "turn_errors": int(turns["error"].notna().sum()),
        "jct_s": {**_pcts(ok["jct_s"], (50, 95, 99)), "mean": float(ok["jct_s"].mean())},
        "ttft_first_s": _pcts(first["ttft_s"], (50, 95)),
        "ttft_later_s": _pcts(later["ttft_s"], (50, 95)),
        "wall_s": wall,
        "jobs_per_hour_per_gpu": (len(ok) / wall * 3600 / n_gpus) if wall > 0 else None,
    }
    # where turns went: a "move" is a turn served by a different replica than the turn before
    if "replica" in good_turns and good_turns["replica"].notna().any():
        ordered = good_turns.sort_values(["session_id", "turn"])
        cur = ordered["replica"].to_numpy()
        prev = ordered.groupby("session_id")["replica"].shift().to_numpy()
        has_prev = ~pd.isna(prev)
        n_moved = int((cur[has_prev] != prev[has_prev]).sum())
        n_later = int(has_prev.sum())
        out["turn_move_rate"] = n_moved / n_later if n_later else None
        share = good_turns["replica"].value_counts(normalize=True)
        out["replica_share"] = {str(k): round(float(v), 4) for k, v in share.items()}
    prompt = good_turns["prompt_tokens"].sum()
    cached = good_turns["cached_tokens"].sum()
    out["client_hit_rate"] = float(cached / prompt) if prompt else None
    if counters is not None:
        q = counters["queries"]
        out["vllm_hit_rate"] = counters["hits"] / q if q else None
        out["vllm_counters"] = counters
    if jct_target_s is not None and wall > 0:
        within = int((ok["jct_s"] <= jct_target_s).sum())
        out["goodput_sessions_per_min"] = within / wall * 60
        out["jct_target_s"] = jct_target_s
    return out
