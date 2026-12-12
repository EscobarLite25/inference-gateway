"""Run fake vLLM replicas.

  python -m fakevllm --port 8100                 # one replica
  python -m fakevllm --replicas 4 --port 8100    # four replicas on ports 8100-8103

Every field of FakeReplicaConfig can be set with --set name=value, e.g.
  --set kv_capacity_tokens=40000 --set tokenizer=simple
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time

import uvicorn

from fakevllm.config import FakeReplicaConfig
from fakevllm.server import create_app


def parse_sets(pairs: list[str]) -> dict[str, str]:
    out = {}
    for p in pairs:
        key, _, value = p.partition("=")
        if key not in FakeReplicaConfig.model_fields:
            sys.exit(
                f"unknown setting {key!r}; choose from {sorted(FakeReplicaConfig.model_fields)}"
            )
        out[key] = value
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--replicas", type=int, default=1)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    args = ap.parse_args()
    overrides = parse_sets(args.set)

    if args.replicas == 1:
        cfg = FakeReplicaConfig.model_validate(overrides)
        print(f"fake vLLM on http://{args.host}:{args.port}  {cfg.model_dump()}", flush=True)
        uvicorn.run(create_app(cfg), host=args.host, port=args.port, log_level="warning")
        return

    procs = []
    for i in range(args.replicas):
        cmd = [sys.executable, "-m", "fakevllm", "--port", str(args.port + i), "--host", args.host]
        for s in args.set:
            cmd += ["--set", s]
        procs.append(subprocess.Popen(cmd, env=os.environ.copy()))
    print(f"started {args.replicas} replicas on ports {args.port}-{args.port + args.replicas - 1}")

    def stop(*_: object) -> None:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(timeout=10)
        sys.exit(0)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    while all(p.poll() is None for p in procs):
        time.sleep(0.5)
    stop()


if __name__ == "__main__":
    main()
