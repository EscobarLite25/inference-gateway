"""Write grafana/dashboards/agent-gateway.json (run after changing a panel here).

    python3 deploy/monitoring/build_dashboard.py

Every panel is one PromQL query over the gateway's /metrics (gateway/metrics.py) or the
replicas' /metrics (vLLM names; the fake replica uses the same ones). Times from fake replicas
are 4x faster than real (time_scale 0.25).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT = Path(__file__).parent / "grafana/dashboards/agent-gateway.json"
DS = {"type": "prometheus", "uid": "prom"}
W = 24  # grid width


def ts(title: str, exprs: list[tuple[str, str]], unit: str = "short", desc: str = "",
       stack: bool = False, w: int = 8, h: int = 8, minv: float | None = 0,
       maxv: float | None = None) -> dict[str, Any]:  # fmt: skip
    return {
        "type": "timeseries", "title": title, "description": desc, "datasource": DS,
        "targets": [{"refId": chr(65 + i), "expr": e, "legendFormat": lg, "datasource": DS}
                    for i, (e, lg) in enumerate(exprs)],
        "fieldConfig": {"defaults": {
            "unit": unit, "min": minv, "max": maxv,
            "custom": {"lineWidth": 2, "fillOpacity": 10 if stack else 0, "showPoints": "never",
                       "stacking": {"mode": "normal" if stack else "none"}},
        }, "overrides": []},
        "options": {"legend": {"displayMode": "list", "placement": "bottom"},
                    "tooltip": {"mode": "multi", "sort": "desc"}},
        "_w": w, "_h": h,
    }  # fmt: skip


def stat(title: str, expr: str, unit: str = "short", desc: str = "", w: int = 4,
         decimals: int | None = None, legend: str = "") -> dict[str, Any]:  # fmt: skip
    return {
        "type": "stat", "title": title, "description": desc, "datasource": DS,
        "targets": [{"refId": "A", "expr": expr, "legendFormat": legend, "datasource": DS,
                     "instant": True}],
        "fieldConfig": {"defaults": {"unit": unit, "decimals": decimals,
                                     "color": {"mode": "fixed", "fixedColor": "text"}},
                        "overrides": []},
        "options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "none",
                    "graphMode": "none", "textMode": "auto" if not legend else "name"},
        "_w": w, "_h": 4,
    }  # fmt: skip


def row(title: str) -> dict[str, Any]:
    return {"type": "row", "title": title, "collapsed": False, "panels": [], "_w": W, "_h": 1}


R = "[1m]"
HIT = (f"sum by (replica) (rate(gateway_cached_tokens_total{R})) / "
       f"sum by (replica) (rate(gateway_prompt_tokens_total{R}))")  # fmt: skip

PANELS = [
    row("Overview"),
    stat("Routing policy", "last_over_time(gateway_info[5m])", legend="{{policy}}", w=5,
         desc="The gateway's --policy (one series, value 1)."),
    stat("Requests / s", f"sum(rate(gateway_requests_total{R}))", "reqps", decimals=2),
    stat("Sessions active", "last_over_time(gateway_sessions_active[5m])", decimals=0),
    stat("Cache hit (gateway view)",
         f"sum(rate(gateway_cached_tokens_total{R})) / sum(rate(gateway_prompt_tokens_total{R}))",
         "percentunit", "Prompt tokens the replicas already had cached, last minute.", decimals=1),
    stat("Healthy replicas", "sum(last_over_time(gateway_replica_healthy[5m]))", decimals=0,
         w=3),
    stat("Errors / s", f"sum(rate(gateway_upstream_errors_total{R})) or vector(0)", "reqps",
         decimals=2,
         w=3),

    row("Load on each replica"),
    ts("Requests in flight", [("gateway_in_flight", "{{replica}}")],
       desc="Sent by the gateway and not finished (reading + answering)."),
    ts("Predicted reading time queued", [("gateway_pending_prefill_seconds", "{{replica}}")], "s",
       "Predicted prompt-reading time of requests sent that have not produced a first token: "
       "roughly how long a new request would wait before its own reading starts."),
    ts("KV cache usage", [("gateway_replica_kv_usage", "{{replica}}")], "percentunit",
       "How full each replica's GPU memory for prompts is. At 100% it starts evicting.",
       maxv=1),
    ts("vLLM: running", [("sum by (instance) (vllm:num_requests_running)", "{{instance}}")],
       desc="Requests the engine is working on (straight from each replica's /metrics)."),
    ts("vLLM: waiting", [("sum by (instance) (vllm:num_requests_waiting)", "{{instance}}")],
       desc="Requests queued inside the engine. Continue-first admission keeps this low."),
    ts("vLLM: preemptions / s",
       [(f"sum by (instance) (rate(vllm:num_preemptions_total{R}))", "{{instance}}")], "reqps",
       "Requests pushed out of GPU memory mid-flight because it ran out."),

    row("Cache: what is reused, what is read again"),
    ts("Cache hit rate per replica", [(HIT, "{{replica}}")], "percentunit",
       "Share of prompt tokens already cached on the replica that served them.", maxv=1),
    ts("Tokens read again / s", [(f"rate(gateway_reread_tokens_total{R})", "continuing turns"),
                                 (f"rate(gateway_eviction_missed_tokens_total{R})",
                                  "because home evicted them")], "short",
       "Uncached prompt tokens of continuing turns. Each one costs GPU time and stalls the "
       "requests answering on that replica."),
    ts("Evictions and cache breaks / s",
       [(f"rate(gateway_eviction_misses_total{R})", "home had evicted the session"),
        (f"sum by (cause) (rate(gateway_cache_breaks_total{R}))", "cache break: {{cause}}")],
       "short", "Turns that lost cached tokens: home forgot them, or the prompt changed "
       "(client edit or chat template)."),

    row("Routing decisions"),
    ts("Where turns go / s", [(f"sum by (decision) (rate(gateway_route_decisions_total{R}))",
                               "{{decision}}")], "reqps",
       "new = first turn; home = stayed on the session's replica; move = sent elsewhere.",
       stack=True),
    ts("Moves / s by reason", [(f"sum by (reason) (rate(gateway_migrations_total{R}))",
                                "{{reason}}")], "reqps",
       "Turns sent away from their home replica, and why."),
    ts("Held at the gateway (continue-first)", [("gateway_queued", "{{cls}}")],
       desc="Requests waiting at the gateway for a replica with room, by class (new / "
       "continuing). Only with continue_first on."),

    row("Latency"),
    ts("First byte from replica (p50 / p95)",
       [(f"histogram_quantile(0.5, sum by (le, replica) "
         f"(rate(gateway_upstream_first_byte_seconds_bucket{R})))", "p50 {{replica}}"),
        (f"histogram_quantile(0.95, sum by (le, replica) "
         f"(rate(gateway_upstream_first_byte_seconds_bucket{R})))", "p95 {{replica}}")], "s",
       "Send to first byte; for streams this is close to time to first token."),
    ts("Wait at the gateway (p95)",
       [(f"histogram_quantile(0.95, sum by (le, cls) "
         f"(rate(gateway_queue_wait_seconds_bucket{R})))", "{{cls}}")], "s",
       "Time a request was held by continue-first admission before being sent."),
    ts("vLLM time to first token (p95)",
       [(f"histogram_quantile(0.95, sum by (le, instance) "
         f"(rate(vllm:time_to_first_token_seconds_bucket{R})))", "{{instance}}")], "s",
       "Measured inside each replica (excludes queueing at the gateway)."),
]  # fmt: skip


def layout(panels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    x = y = row_h = 0
    out = []
    for i, p in enumerate(panels):
        w, h = p.pop("_w"), p.pop("_h")
        if x + w > W:
            x, y, row_h = 0, y + row_h, 0
        p["gridPos"] = {"x": x, "y": y, "w": w, "h": h}
        p["id"] = i + 1
        x += w
        row_h = max(row_h, h)
        if p["type"] == "row":
            x, y, row_h = 0, y + h, 0
        out.append(p)
    return out


def main() -> None:
    dash = {
        "uid": "agent-gateway", "title": "Agent gateway", "tags": ["agent-gateway"],
        "timezone": "browser", "refresh": "5s", "schemaVersion": 39, "editable": True,
        "time": {"from": "now-30m", "to": "now"}, "panels": layout(PANELS),
        "description": "Live view of the agent-aware gateway and its replicas "
                       "(docs/monitoring.md).",
    }  # fmt: skip
    OUT.write_text(json.dumps(dash, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
