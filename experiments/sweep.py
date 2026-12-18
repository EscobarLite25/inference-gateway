"""Run one experiment config under several variants and arrival rates.

    uv run python -m experiments.sweep experiments/sweeps/affinity_v2_tight.yaml

The sweep file names a base config, the variants (overrides merged into it) and the rates:

    name: affinity_v2_tight
    base: experiments/configs/e4_affinity_cost_fake_tight.yaml
    rates: [0.05, 0.1, 0.15]
    repeats: 3
    variants:
      session_hash: {gateway: {policy: session_hash}}
      affinity_v2:  {gateway: {settings: {affinity_eviction_aware: true}}}

Cells run rate by rate, every variant at one rate before the next rate, so a sweep cut short
still has comparable columns. Each cell is an ordinary run (results/dev/<name>/<time>/<cell>
for fake replicas, results/<name>/... for real ones), and `sweep_summary.csv` plus a table at
the end put them side by side.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
import traceback
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from experiments.run import ExperimentCfg, run_config


def merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def row(variant: str, rate: float, seed: int, s: dict[str, Any]) -> dict[str, Any]:
    return {
        "variant": variant,
        "rate": rate,
        "seed": seed,
        "jct_p50": s["jct_s"]["p50"],
        "jct_p95": s["jct_s"]["p95"],
        "ttft_later_p50": s["ttft_later_s"]["p50"],
        "ttft_later_p95": s["ttft_later_s"].get("p95"),
        "hit_rate": s.get("vllm_hit_rate"),
        "move_rate": s.get("turn_move_rate"),
        "errors": s.get("turn_errors"),
        "real_s": s.get("wall_clock_s_real"),
    }


def table(df: pd.DataFrame) -> str:
    g = df.groupby(["rate", "variant"], sort=False)
    t = g.agg(
        seeds=("seed", "count"),
        jct_p50=("jct_p50", "mean"),
        jct_p95=("jct_p95", "mean"),
        jct_p95_max=("jct_p95", "max"),
        ttft_later_p50=("ttft_later_p50", "mean"),
        hit=("hit_rate", "mean"),
        moves=("move_rate", "mean"),
        errors=("errors", "sum"),
    )
    return t.round(3).to_string()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep", type=Path)
    ap.add_argument("--only", nargs="*", help="run just these variants")
    args = ap.parse_args()
    spec = yaml.safe_load(args.sweep.read_text())
    base = yaml.safe_load(Path(spec["base"]).read_text())
    variants: dict[str, dict[str, Any]] = spec["variants"]
    if args.only:
        variants = {k: v for k, v in variants.items() if k in args.only}

    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    fake = (base.get("replicas") or {}).get("fake") is not None  # real GPUs: results/, not dev/
    out = Path("results/dev" if fake else "results") / spec["name"] / stamp
    out.mkdir(parents=True, exist_ok=True)
    (out / "sweep.yaml").write_text(args.sweep.read_text())
    rows: list[dict[str, Any]] = []
    started = time.time()
    for rate in spec["rates"]:
        for name, over in variants.items():
            raw = merge(base, over or {})
            raw.update(rate=rate, repeats=spec.get("repeats", raw.get("repeats", 2)))
            raw["name"] = f"{spec['name']}/{name}_rate{rate}"
            cfg = ExperimentCfg.model_validate(raw)
            cell = out / f"{name}_rate{rate}"
            print(f"\n=== {name} at {rate}/s ({(time.time() - started) / 60:.0f} min in) ===")
            try:
                summaries = run_config(cfg, cell)
            except Exception:  # keep the rest of the sweep going
                traceback.print_exc()
                (cell / "FAILED").write_text(traceback.format_exc())
                continue
            rows += [row(name, rate, cfg.seed + i, s) for i, s in enumerate(summaries)]
            pd.DataFrame(rows).to_csv(out / "sweep_summary.csv", index=False)

    df = pd.DataFrame(rows)
    (out / "sweep_info.json").write_text(json.dumps({"real_s": time.time() - started}))
    if not df.empty:
        text = table(df)
        (out / "sweep_table.txt").write_text(text + "\n")
        print("\n" + text)
    print(f"\n{out}  ({(time.time() - started) / 3600:.1f} h)")


if __name__ == "__main__":
    main()
