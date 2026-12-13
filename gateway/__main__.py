"""Run the gateway.

  python -m gateway --port 9400 --policy session_hash \\
      --replica http://127.0.0.1:8100 --replica http://127.0.0.1:8101

Every GatewayConfig field can be set with --set name=value, e.g. --set poll_interval_s=0.5
"""

from __future__ import annotations

import argparse
import sys

import uvicorn

from gateway.app import create_app
from gateway.config import GatewayConfig
from gateway.policies import POLICIES


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--port", type=int, default=9400)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--replica", action="append", required=True, metavar="URL")
    ap.add_argument("--policy", default="round_robin", choices=sorted(POLICIES))
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    args = ap.parse_args()
    settings: dict[str, object] = {"replicas": args.replica, "policy": args.policy}
    for pair in args.set:
        key, _, value = pair.partition("=")
        if key not in GatewayConfig.model_fields:
            sys.exit(f"unknown setting {key!r}; choose from {sorted(GatewayConfig.model_fields)}")
        settings[key] = value
    cfg = GatewayConfig.model_validate(settings)
    print(f"gateway on http://{args.host}:{args.port}  policy={cfg.policy}  "
          f"replicas={cfg.replicas}", flush=True)  # fmt: skip
    uvicorn.run(create_app(cfg), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
