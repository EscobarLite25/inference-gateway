"""Run one experiment config: start replicas (fake ones, if asked), replay, save raw results.

    python -m experiments.run experiments/configs/e1_round_robin_fake.yaml

Writes, per repeat, turns.csv, sessions.csv and summary.json, plus config.yaml,
prepare_report.json and summary_all.json (mean and spread over repeats) to
results/<name>/<UTC time>/ for real replicas, or results/dev/... for fake ones
(fake numbers are for development only and are never reported).
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import yaml
from pydantic import BaseModel, Field

from replay.metrics import counter_delta, scrape, summarize
from replay.replayer import ReplayConfig, Replayer
from replay.traces import ReplaySession, load_traces, prepare


class TraceCfg(BaseModel):
    path: Path = Path("traces/lmcache_sessions.jsonl")
    scale: float = 0.25
    max_model_len: int = 16384
    gap_cap_s: float = 30.0
    sources: list[str] | None = None  # None = all
    n_sessions: int = 50
    sample_seed: int = 0


class FakeCfg(BaseModel):
    n: int = 4
    base_port: int = 8100
    settings: dict[str, Any] = Field(default_factory=dict)


class ReplicasCfg(BaseModel):
    fake: FakeCfg | None = None
    urls: list[str] = Field(default_factory=list)  # real replicas (when fake is None)


class ExperimentCfg(BaseModel):
    name: str
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    trace: TraceCfg = Field(default_factory=TraceCfg)
    rate: float  # sessions per second
    replicas: ReplicasCfg
    target: str = "client"  # "client": the replayer spreads requests; else the gateway URL
    client_policy: str = "round_robin"
    time_scale: float = 1.0
    repeats: int = 2
    seed: int = 0
    vary_seed_per_repeat: bool = True
    n_gpus: int | None = None  # for jobs/hour/GPU; defaults to the replica count
    jct_target_s: float | None = None


# --- fake replicas -------------------------------------------------------------------
def start_fake(
    cfg: FakeCfg, time_scale: float, model: str
) -> tuple[list[subprocess.Popen[bytes]], list[str]]:
    settings = {"time_scale": time_scale, "model": model, **cfg.settings}
    procs, urls = [], []
    for i in range(cfg.n):
        port = cfg.base_port + i
        cmd = [sys.executable, "-m", "fakevllm", "--port", str(port)]
        for k, v in settings.items():
            cmd += ["--set", f"{k}={v}"]
        procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, env=os.environ.copy()))
        urls.append(f"http://127.0.0.1:{port}")
    deadline = time.time() + 120
    for url in urls:
        while True:
            try:
                if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.time() > deadline:
                stop(procs)
                raise RuntimeError(f"fake replica {url} did not start")
            time.sleep(0.5)
    return procs, urls


def stop(procs: list[subprocess.Popen[bytes]]) -> None:
    for p in procs:
        p.terminate()
    for p in procs:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()


# --- one run -----------------------------------------------------------------------
def select_sessions(cfg: ExperimentCfg) -> tuple[list[ReplaySession], dict[str, Any]]:
    traces = load_traces(cfg.trace.path)
    if cfg.trace.sources:
        traces = [t for t in traces if t.source in cfg.trace.sources]
    prepared, report = prepare(
        traces, cfg.trace.scale, cfg.trace.max_model_len, cfg.trace.gap_cap_s
    )
    rnd = random.Random(cfg.trace.sample_seed)
    chosen = rnd.sample(prepared, min(cfg.trace.n_sessions, len(prepared)))
    info = report.as_dict()
    info["sampled_sessions"] = len(chosen)
    info["sampled_turns"] = sum(len(s.turns) for s in chosen)
    info["sampled_by_source"] = pd.Series([s.source for s in chosen]).value_counts().to_dict()
    return chosen, info


async def run_once(
    cfg: ExperimentCfg, sessions: list[ReplaySession], replica_urls: list[str], seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    targets = replica_urls if cfg.target == "client" else [cfg.target]
    before = await scrape(replica_urls)
    rp = Replayer(
        ReplayConfig(
            targets=targets,
            model=cfg.model,
            rate=cfg.rate,
            seed=seed,
            time_scale=cfg.time_scale,
            client_policy=cfg.client_policy,
        )
    )
    await rp.run(sessions)
    after = await scrape(replica_urls)
    turns, sess = pd.DataFrame(rp.turn_rows()), pd.DataFrame(rp.session_rows())
    summary = summarize(
        turns,
        sess,
        counter_delta(before, after),
        n_gpus=cfg.n_gpus or len(replica_urls),
        jct_target_s=cfg.jct_target_s,
    )
    summary["seed"] = seed
    return turns, sess, summary


KEY_METRICS = [
    ("jct_s", "p50"), ("jct_s", "p95"), ("jct_s", "mean"),
    ("ttft_later_s", "p50"), ("ttft_later_s", "p95"),
    ("vllm_hit_rate", None), ("jobs_per_hour_per_gpu", None),
]  # fmt: skip


def combine(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, sub in KEY_METRICS:
        vals = [s[key][sub] if sub else s[key] for s in summaries]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        mean = sum(vals) / len(vals)
        name = f"{key}.{sub}" if sub else key
        out[name] = {
            "mean": mean,
            "min": min(vals),
            "max": max(vals),
            "spread_pct": (max(vals) - min(vals)) / mean * 100 if mean else 0.0,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    args = ap.parse_args()
    cfg = ExperimentCfg.model_validate(yaml.safe_load(args.config.read_text()))
    fake = cfg.replicas.fake is not None

    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path("results") / ("dev" if fake else "") / cfg.name / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json")))

    sessions, info = select_sessions(cfg)
    info["fake_replicas"] = fake
    (out_dir / "prepare_report.json").write_text(json.dumps(info, indent=2))
    print(f"{cfg.name}: {info['sampled_sessions']} sessions, {info['sampled_turns']} turns, "
          f"rate {cfg.rate}/s, {cfg.repeats} repeats -> {out_dir}")  # fmt: skip

    summaries = []
    for rep in range(cfg.repeats):
        seed = cfg.seed + rep if cfg.vary_seed_per_repeat else cfg.seed
        procs: list[subprocess.Popen[bytes]] = []
        if cfg.replicas.fake is not None:  # fresh replicas each repeat: cold caches
            procs, urls = start_fake(cfg.replicas.fake, cfg.time_scale, cfg.model)
        else:
            urls = cfg.replicas.urls
        try:
            t0 = time.time()
            turns, sess, summary = asyncio.run(run_once(cfg, sessions, urls, seed))
        finally:
            stop(procs)
        rep_dir = out_dir / f"rep{rep}"
        rep_dir.mkdir()
        turns.to_csv(rep_dir / "turns.csv", index=False)
        sess.to_csv(rep_dir / "sessions.csv", index=False)
        summary["fake_replicas"] = fake
        summary["wall_clock_s_real"] = time.time() - t0
        (rep_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        summaries.append(summary)
        j = summary["jct_s"]
        print(f"  rep{rep} seed={seed}: JCT p50 {j['p50']:.1f}s p95 {j['p95']:.1f}s  "
              f"TTFT later p50 {summary['ttft_later_s']['p50']:.2f}s  "
              f"hit {summary.get('vllm_hit_rate') or 0:.1%}  errors {summary['turn_errors']}  "
              f"({summary['wall_clock_s_real']:.0f}s real)")  # fmt: skip

    combined = combine(summaries)
    (out_dir / "summary_all.json").write_text(json.dumps(combined, indent=2))
    for k, v in combined.items():
        print(f"  {k:28s} mean {v['mean']:9.3f}   spread {v['spread_pct']:5.1f}%")


if __name__ == "__main__":
    main()
