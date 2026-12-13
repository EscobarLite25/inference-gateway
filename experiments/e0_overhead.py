"""E0: how much time does the gateway add to one request?

Sends the same small requests straight to one replica, then through the gateway, one at a
time, and compares latencies. Run on a fake replica it measures the gateway's own cost
(the replica's time is identical either way); run against a real replica it also shows
whether the extra hop matters next to real model time.

    python -m experiments.e0_overhead                       # starts a fake replica + gateway
    python -m experiments.e0_overhead --replica URL         # use a running replica
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx

from experiments.run import FakeCfg, GatewayRunCfg, start_fake, start_gateway, stop

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def body(i: int, stream: bool) -> dict[str, object]:
    b: dict[str, object] = {
        "model": MODEL,
        "messages": [{"role": "user", "content": f"Request {i}: say hello."}],
        "max_tokens": 8,
        "ignore_eos": True,
        "temperature": 0.0,
    }
    if stream:
        b |= {"stream": True, "stream_options": {"include_usage": True}}
    return b


async def measure(url: str, n: int, stream: bool) -> dict[str, float]:
    total, first = [], []
    async with httpx.AsyncClient(timeout=60) as c:
        for i in range(n + 10):
            t0 = time.perf_counter()
            if stream:
                ttfb = None
                async with c.stream("POST", f"{url}/v1/chat/completions", json=body(i, True)) as r:
                    async for _ in r.aiter_bytes():
                        if ttfb is None:
                            ttfb = time.perf_counter() - t0
                assert ttfb is not None
            else:
                r = await c.post(f"{url}/v1/chat/completions", json=body(i, False))
                assert r.status_code == 200, r.text
                ttfb = time.perf_counter() - t0
            if i >= 10:  # warm-up
                total.append(time.perf_counter() - t0)
                first.append(ttfb)
    q = statistics.quantiles
    return {
        "total_p50_ms": statistics.median(total) * 1e3,
        "total_p99_ms": q(total, n=100)[98] * 1e3,
        "first_byte_p50_ms": statistics.median(first) * 1e3,
    }


async def run(replica: str, gateway: str, n: int) -> dict[str, object]:
    out: dict[str, object] = {}
    for stream in (False, True):
        kind = "stream" if stream else "plain"
        direct = await measure(replica, n, stream)
        via = await measure(gateway, n, stream)
        out[kind] = {
            "direct": direct,
            "gateway": via,
            "added_p50_ms": via["total_p50_ms"] - direct["total_p50_ms"],
            "added_p99_ms": via["total_p99_ms"] - direct["total_p99_ms"],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replica", help="a running replica; default: start a fake one")
    ap.add_argument("-n", type=int, default=300)
    ap.add_argument("--out", type=Path, default=Path("results/dev/e0_overhead.json"))
    args = ap.parse_args()
    procs = []
    try:
        if args.replica:
            replica = args.replica
        else:  # simple tokenizer: keeps the fake's own CPU work small and constant
            fp, urls = start_fake(FakeCfg(n=1, base_port=8190, settings={"tokenizer": "simple"}),
                                  1.0, MODEL)  # fmt: skip
            procs += fp
            replica = urls[0]
        gp, gateway = start_gateway(GatewayRunCfg(port=9090), [replica])
        procs.insert(0, gp)
        result = asyncio.run(run(replica, gateway, args.n))
    finally:
        stop(procs)
    result["fake_replica"] = not args.replica
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
