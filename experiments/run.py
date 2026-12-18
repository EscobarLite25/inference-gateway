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

from gateway.cachebreak import summarize as cachebreak_summary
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
    # real replicas keep their cache between repeats; empty it so each repeat starts cold.
    # Needs the servers started with VLLM_SERVER_DEV_MODE=1 (scripts/vllm_servers.sh does).
    reset_caches: bool = True


class GatewayRunCfg(BaseModel):
    policy: str = "round_robin"
    port: int = 9400
    settings: dict[str, Any] = Field(default_factory=dict)


class ExperimentCfg(BaseModel):
    name: str
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    trace: TraceCfg = Field(default_factory=TraceCfg)
    rate: float  # sessions per second
    replicas: ReplicasCfg
    # "client": the replayer spreads requests itself (no gateway)
    # "gateway": start our gateway (settings in `gateway`) in front of the replicas
    # any URL: a router that is already running (e.g. SGLang's, for E7)
    target: str = "client"
    client_policy: str = "round_robin"
    gateway: GatewayRunCfg = Field(default_factory=GatewayRunCfg)
    time_scale: float = 1.0
    repeats: int = 2
    seed: int = 0
    vary_seed_per_repeat: bool = True
    n_gpus: int | None = None  # for jobs/hour/GPU; defaults to the replica count
    jct_target_s: float | None = None
    timestamp_frac: float = 0.0  # E6: share of sessions with a changing timestamp on top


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
    for url in urls:
        wait_healthy(url, procs, "fake replica")
    return procs, urls


def reset_prefix_caches(urls: list[str]) -> None:
    """Empty each real replica's prefix cache, so a repeat does not reuse the last one's."""
    for url in urls:
        try:
            r = httpx.post(f"{url}/reset_prefix_cache", timeout=30)
        except httpx.HTTPError as e:
            raise SystemExit(f"could not reach {url} to empty its cache: {e}") from e
        if r.status_code != 200:
            raise SystemExit(
                f"{url}/reset_prefix_cache answered {r.status_code}: start vLLM with "
                "VLLM_SERVER_DEV_MODE=1 (scripts/vllm_servers.sh does), or set "
                "replicas.reset_caches: false and accept warm caches after the first repeat"
            )


def wait_healthy(url: str, procs: list[subprocess.Popen[bytes]], what: str) -> None:
    deadline = time.time() + 120
    while True:
        try:
            if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        exited = [p for p in procs if p.poll() is not None]
        if exited or time.time() > deadline:
            stop(procs)
            why = f"exited with code {exited[0].returncode}" if exited else "timed out"
            raise RuntimeError(f"{what} {url} did not start ({why}; is the port free?)")
        time.sleep(0.5)


def start_gateway(
    cfg: GatewayRunCfg, replica_urls: list[str], clock_scale: float = 1.0
) -> tuple[subprocess.Popen[bytes], str]:
    cmd = [sys.executable, "-m", "gateway", "--port", str(cfg.port), "--policy", cfg.policy]
    for url in replica_urls:
        cmd += ["--replica", url]
    # fake replicas run faster than real time: scale the gateway's timers the same way
    for k, v in {"clock_scale": clock_scale, **cfg.settings}.items():
        cmd += ["--set", f"{k}={v}"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, env=os.environ.copy())
    url = f"http://127.0.0.1:{cfg.port}"
    wait_healthy(url, [proc], "gateway")
    return proc, url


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
    cfg: ExperimentCfg,
    sessions: list[ReplaySession],
    replica_urls: list[str],
    seed: int,
    target_url: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    targets = replica_urls if target_url is None else [target_url]
    before = await scrape(replica_urls)
    rp = Replayer(
        ReplayConfig(
            targets=targets,
            model=cfg.model,
            rate=cfg.rate,
            seed=seed,
            time_scale=cfg.time_scale,
            client_policy=cfg.client_policy,
            timestamp_frac=cfg.timestamp_frac,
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


def break_report(path: Path, turns: pd.DataFrame) -> dict[str, Any]:
    """The detector's log, checked against what the replayer injected (E6)."""
    report = cachebreak_summary(path)
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    found = {(r["session_id"], r["turn"]) for r in rows if r["cause"]}
    hit = turns[turns["injected_break"]]
    injected = set(zip(hit["session_id"].astype(str), hit["turn"].astype(int), strict=True))
    report["injected_turns"] = len(injected)
    report["injected_found"] = len(injected & found)
    report["found_not_injected"] = len(found - injected)
    report["inline_headers"] = int(turns["cache_break_header"].notna().sum())
    return report


KEY_METRICS = [
    ("jct_s", "p50"), ("jct_s", "p95"), ("jct_s", "mean"),
    ("ttft_later_s", "p50"), ("ttft_later_s", "p95"),
    ("vllm_hit_rate", None), ("turn_move_rate", None), ("jobs_per_hour_per_gpu", None),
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


def run_config(cfg: ExperimentCfg, out_dir: Path | None = None) -> list[dict[str, Any]]:
    """Run every repeat of `cfg`; write results to `out_dir` (default results/[dev/]name/time).
    Returns the per-repeat summaries."""
    fake = cfg.replicas.fake is not None
    if out_dir is None:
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
            if cfg.replicas.reset_caches:
                reset_prefix_caches(urls)
        rep_dir = out_dir / f"rep{rep}"
        rep_dir.mkdir()
        breaks_log = rep_dir / "cache_breaks.jsonl"
        try:
            target_url: str | None = None
            if cfg.target == "gateway":
                scale = cfg.time_scale if cfg.replicas.fake is not None else 1.0
                gw_cfg = cfg.gateway.model_copy(deep=True)
                gw_cfg.settings.setdefault("cachebreak_log", str(breaks_log.resolve()))
                gw_proc, target_url = start_gateway(gw_cfg, urls, scale)
                procs.insert(0, gw_proc)  # stopped first
            elif cfg.target != "client":
                target_url = cfg.target
            t0 = time.time()
            turns, sess, summary = asyncio.run(run_once(cfg, sessions, urls, seed, target_url))
        finally:
            stop(procs)
        turns.to_csv(rep_dir / "turns.csv", index=False)
        sess.to_csv(rep_dir / "sessions.csv", index=False)
        summary["fake_replicas"] = fake
        summary["wall_clock_s_real"] = time.time() - t0
        if breaks_log.exists():
            summary["cache_breaks"] = break_report(breaks_log, turns)
        (rep_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        summaries.append(summary)
        j = summary["jct_s"]
        print(f"  rep{rep} seed={seed}: JCT p50 {j['p50']:.1f}s p95 {j['p95']:.1f}s  "
              f"TTFT later p50 {summary['ttft_later_s']['p50']:.2f}s  "
              f"hit {summary.get('vllm_hit_rate') or 0:.1%}  "
              f"moves {summary.get('turn_move_rate') or 0:.1%}  errors {summary['turn_errors']}  "
              f"({summary['wall_clock_s_real']:.0f}s real)")  # fmt: skip

    combined = combine(summaries)
    (out_dir / "summary_all.json").write_text(json.dumps(combined, indent=2))
    for k, v in combined.items():
        print(f"  {k:28s} mean {v['mean']:9.3f}   spread {v['spread_pct']:5.1f}%")
    return summaries


def load_config(path: Path) -> ExperimentCfg:
    return ExperimentCfg.model_validate(yaml.safe_load(path.read_text()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    args = ap.parse_args()
    run_config(load_config(args.config))


if __name__ == "__main__":
    main()
