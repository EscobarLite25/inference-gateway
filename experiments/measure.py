"""Check a vLLM server before running experiments on it, and measure the numbers the gateway and
the fake replica assume. The same checks as the Kaggle notebook (phase 7, part 1), plus one.

    uv run python -m experiments.measure http://localhost:8000
    uv run python -m experiments.measure http://localhost:8000 --only flags decode

Results go to results/measure/<server>-<time>/ (one JSON file per check) and a summary is printed.

  flags     the server has the settings the gateway needs (fails fast if not)
  ttft      M1: does time_to_first_token_ms leave out queueing? (gateway/prefill.py relies on it)
  stall     M2: how long does reading a prompt stall the requests answering on the same GPU?
            (the weight of affinity_cost's interference term, ~1.0 on a T4)
  eviction  M3: when the cache is full, does vLLM drop the end of an old prompt first, and does
            the gateway's footprint model predict how much is left? (gateway/footprint.py)
  decode    M4: how much slower is each answer token when the GPU holds long conversations?
            (decode_per_ktok_s of the fake replica; 0.63 ms per 1K tokens on a T4)

Everything sends unique random token ids, so nothing is cached unless a check sends it twice.
`eviction` empties the prefix cache first (needs VLLM_SERVER_DEV_MODE=1, which
scripts/vllm_servers.sh sets) and, on a large cache, sends many prompts: minutes on a T4.
Do not run it against a server that is serving anything else.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np

CHECKS = ("flags", "ttft", "stall", "eviction", "decode")


class Server:
    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/")
        self.client = httpx.Client(timeout=httpx.Timeout(900, connect=10))
        models = self.client.get(f"{self.url}/v1/models").json()["data"]
        self.model: str = models[0]["id"]
        self.max_len: int = models[0].get("max_model_len") or 16384

    def metrics(self) -> str:
        return self.client.get(f"{self.url}/metrics").text

    def cache_config(self) -> dict[str, str]:
        line = next((ln for ln in self.metrics().splitlines()
                     if ln.startswith("vllm:cache_config_info")), "")  # fmt: skip
        return dict(re.findall(r'(\w+)="([^"]*)"', line))

    def reset_cache(self) -> bool:
        try:
            return self.client.post(f"{self.url}/reset_prefix_cache").status_code == 200
        except httpx.HTTPError:
            return False

    def stream(self, ids: list[int], max_tokens: int) -> dict[str, Any]:
        """One streamed completion: send time, the time of every token, usage, vLLM's metrics."""
        payload = {"model": self.model, "prompt": ids, "max_tokens": max_tokens,
                   "ignore_eos": True, "stream": True,
                   "stream_options": {"include_usage": True}}  # fmt: skip
        sent, times = time.perf_counter(), []
        usage: dict[str, Any] | None = None
        metrics: dict[str, Any] | None = None
        with self.client.stream("POST", f"{self.url}/v1/completions", json=payload) as r:
            r.raise_for_status()
            for ln in r.iter_lines():
                if not ln.startswith("data: ") or ln == "data: [DONE]":
                    continue
                d = json.loads(ln[6:])
                usage = d.get("usage") or usage
                metrics = d.get("metrics") or metrics
                if d.get("choices") and d["choices"][0].get("text"):
                    times.append(time.perf_counter())
        return {"sent": sent, "times": times, "usage": usage, "metrics": metrics}


def ids(n: int, seed: int) -> list[int]:
    rnd = random.Random(seed)
    return [rnd.randint(1000, 30000) for _ in range(n)]


def cached(r: dict[str, Any]) -> int | None:
    v = ((r["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    return int(v) if v is not None else None


_seed = iter(range(10**6, 10**9, 7919))  # every prompt in one run is different


def fresh(n: int) -> list[int]:
    return ids(n, next(_seed))


# --- checks ------------------------------------------------------------------------------
def check_flags(s: Server) -> dict[str, Any]:
    cfg = s.cache_config()
    p = fresh(200)
    r = s.stream(p, 4)
    again = s.stream(p, 4)  # same prompt: its 3 full blocks should come from the cache
    cap = cfg.get("kv_cache_size_tokens")
    out: dict[str, Any] = {
        "model": s.model,
        "max_model_len": s.max_len,
        "prefix_caching": cfg.get("enable_prefix_caching") == "True",
        "block_size": cfg.get("block_size"),
        "kv_cache_tokens": int(cap) if cap else None,
        "cache_config_info": bool(cfg),
        "usage_cached_tokens": cached(r) is not None,
        "per_request_metrics": bool(r["metrics"]) and "time_to_first_token_ms" in r["metrics"],
        "cache_hits_work": (cached(again) or 0) > 0,
        "reset_prefix_cache": s.reset_cache(),
    }  # fmt: skip
    need = {
        "prefix_caching": "--enable-prefix-caching",
        "cache_config_info": "--kv-cache-metrics",
        "usage_cached_tokens": "--enable-prompt-tokens-details",
        "per_request_metrics": "--enable-per-request-metrics",
        "cache_hits_work": "(a repeated prompt was not served from the cache)",
    }
    missing = [flag for k, flag in need.items() if not out[k]]
    verdict = (
        "all flags present"
        if not missing
        else ("missing: " + " ".join(missing) + " (see scripts/vllm_servers.sh)")
    )
    if not out["reset_prefix_cache"]:
        verdict += (
            "; /reset_prefix_cache is off, so repeats cannot start from an empty "
            "cache (start with VLLM_SERVER_DEV_MODE=1, or set reset_caches: "
            "false in the experiment config)"
        )
    out.update(missing=missing, ok=not missing, verdict=verdict)  # fmt: skip
    return out


def check_ttft(s: Server, n: int = 16, tokens: int = 4096) -> dict[str, Any]:
    with ThreadPoolExecutor(n) as ex:
        res = list(ex.map(lambda p: s.stream(p, 8), [fresh(tokens) for _ in range(n)]))
    rows = [{"client_ttft_s": r["times"][0] - r["sent"],
             "vllm_ttft_s": (r["metrics"] or {}).get("time_to_first_token_ms", 0) / 1000,
             "vllm_queue_s": (r["metrics"] or {}).get("queue_time_ms", 0) / 1000}
            for r in res if r["times"]]  # fmt: skip
    med = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
    excludes = med["vllm_ttft_s"] < 0.6 * med["client_ttft_s"]
    return {"rows": rows, "median": med, "excludes_queueing": excludes,
            "verdict": "excludes queueing: the gateway's speed fit is right" if excludes else
            "INCLUDES queueing: fit gateway/prefill.py on time_to_first_token_ms - "
            "queue_time_ms instead"}  # fmt: skip


def stall_trial(s: Server, n_dec: int, long_tokens: int) -> dict[str, Any]:
    with ThreadPoolExecutor(n_dec + 1) as ex:
        futs = [ex.submit(s.stream, fresh(512), 2500) for _ in range(n_dec)]
        time.sleep(4)  # all answering by now
        long_r = ex.submit(s.stream, fresh(long_tokens), 1).result()
        dec = [f.result() for f in futs]
    t_send, t_first = long_r["sent"], long_r["times"][0]
    extra = []
    for r in dec:
        gaps = list(zip(r["times"], r["times"][1:], strict=False))
        before = [b - a for a, b in gaps if b < t_send]
        during = [(a, b) for a, b in gaps if b > t_send and a < t_first]
        if len(before) >= 5 and during:
            base = statistics.median(before[-50:])
            extra.append(sum((b - a) - base for a, b in during))
    reading = t_first - t_send
    return {"answering": n_dec, "prompt_tokens": long_tokens, "reading_s": reading,
            "delay_per_answer_s": statistics.mean(extra) if extra else None,
            "ratio": statistics.mean(extra) / reading if extra and reading else None}  # fmt: skip


def check_stall(s: Server) -> dict[str, Any]:
    cap = s.cache_config().get("kv_cache_size_tokens")
    room = int(cap) if cap else 10**6
    rows = []
    for n_dec in (4, 8, 16):
        for long_tokens in (4096, 8192, 12288):
            if n_dec * 3100 + long_tokens > 0.9 * room or long_tokens >= s.max_len:
                continue  # would not fit: the answers would be preempted, not stalled
            rows.append(stall_trial(s, n_dec, long_tokens))
            print(f"    stall: {rows[-1]}")
    ratios = [r["ratio"] for r in rows if r["ratio"] is not None]
    w = statistics.mean(ratios) if ratios else None
    return {"rows": rows, "weight": w,
            "verdict": "no trial fitted in the cache" if w is None else
            f"each answering request loses {w:.0%} of the reading time: "
            f"set affinity_interference_weight to {w:.2f}"}  # fmt: skip


def check_eviction(s: Server, size: int = 8192) -> dict[str, Any]:
    cfg = s.cache_config()
    if "kv_cache_size_tokens" not in cfg:
        return {"verdict": "skipped: no cache_config_info (--kv-cache-metrics)"}
    cap, bs = int(cfg["kv_cache_size_tokens"]), int(cfg.get("block_size") or 64)
    size = min(size, s.max_len - 64)
    fit = cap // (size + 1)  # how many such prompts the cache holds
    rows = []
    for k in (fit - 2, fit - 1, fit, fit + 1):
        if k < 1:
            continue
        if not s.reset_cache():
            return {"verdict": "skipped: /reset_prefix_cache unavailable (VLLM_SERVER_DEV_MODE=1)"}
        p = fresh(size)
        s.stream(p, 1)
        for _ in range(k):
            s.stream(fresh(size), 1)
        again = s.stream(p, 1)
        full = size // bs * bs
        predicted = max(0, min(full, (cap - k * (size + 1)) // bs * bs))
        rows.append({"others": k, "cached_again": cached(again), "predicted": predicted})
        print(f"    eviction: {rows[-1]}")
    partial = [r for r in rows if r["predicted"] not in (0, size // bs * bs)]
    tail_first = all((r["cached_again"] or 0) > 0 for r in partial) if partial else None
    exact = all(r["cached_again"] == r["predicted"] for r in rows)
    verdict = (
        "end of the oldest prompt goes first"
        if tail_first
        else "START of the oldest prompt goes first: the footprint model and the fake replica "
        "assume the opposite"
    )
    verdict += "; footprint model exact" if exact else "; footprint model off: compare the rows"
    return {"rows": rows, "capacity": cap, "tail_first": tail_first, "model_exact": exact,
            "verdict": verdict}  # fmt: skip


def check_decode(s: Server) -> dict[str, Any]:
    """n requests with L-token prompts answer together; time between their tokens."""
    cap = s.cache_config().get("kv_cache_size_tokens")
    room = int(cap) if cap else 10**6
    rows = []
    for n in (1, 4, 8):
        for length in (1024, 4096, 8192, 12288):
            if length >= s.max_len - 300 or n * (length + 300) > 0.9 * room:
                continue  # would not fit: preemptions would distort the timing
            prompts = [fresh(length) for _ in range(n)]
            for p in prompts:  # read them into the cache first, so all start answering at once
                s.stream(p, 1)
            with ThreadPoolExecutor(n) as ex:
                res = list(ex.map(lambda p: s.stream(p, 256), prompts))
            start = max(r["times"][0] for r in res)  # everyone is answering from here
            end = min(r["times"][-1] for r in res)  # until the first one finishes
            gaps = [
                b - a
                for r in res
                for a, b in zip(r["times"], r["times"][1:], strict=False)
                if a >= start and b <= end
            ]
            if len(gaps) < 10:
                continue
            rows.append({"answering": n, "prompt_tokens": length,
                         "ms_per_token": 1000 * statistics.median(gaps),
                         "context_k": n * (length + 128) / 1000})  # fmt: skip
            print(f"    decode: {rows[-1]}")
    out: dict[str, Any] = {"rows": rows}
    if len(rows) >= 3:
        A = np.array([[1, r["answering"], r["context_k"]] for r in rows])
        y = np.array([r["ms_per_token"] for r in rows])
        base, per_req, per_k = (float(c) for c in np.linalg.lstsq(A, y, rcond=None)[0])
        out["fit_ms"] = {"base": base, "per_request": per_req, "per_1k_context": per_k}
        out["verdict"] = (
            f"each answer token takes {base:.1f} ms + {per_req:.2f} ms per request answering + "
            f"{per_k:.2f} ms per 1K tokens they hold (T4: 15.2 + 0.11 + 0.63); set the fake "
            f"replica's decode_per_ktok_s to {per_k / 1000:.5f}"
        )
    else:
        out["verdict"] = "too few trials fitted in the cache"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("url")
    ap.add_argument("--only", nargs="*", choices=CHECKS, default=list(CHECKS))
    args = ap.parse_args()
    s = Server(args.url)
    tag = re.sub(r"\W+", "_", s.url.split("//")[-1])
    out = Path("results/measure") / f"{tag}-{dt.datetime.now(dt.UTC):%Y%m%dT%H%M%SZ}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{s.url}: {s.model}, max_model_len {s.max_len} -> {out}")
    s.stream(fresh(256), 4)  # warm-up
    fns = {"flags": check_flags, "ttft": check_ttft, "stall": check_stall,
           "eviction": check_eviction, "decode": check_decode}  # fmt: skip
    summary = {}
    for name in [c for c in CHECKS if c in args.only]:
        print(f"  {name} ...")
        t0 = time.time()
        res = fns[name](s)
        res["seconds"] = round(time.time() - t0)
        (out / f"{name}.json").write_text(json.dumps(res, indent=2, default=float))
        summary[name] = res.get("verdict")
        print(f"  {name}: {res.get('verdict')}")
        if name == "flags" and not res["ok"]:
            break  # the other checks need these flags
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
