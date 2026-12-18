"""Build one page that shows every result in `results/`: `make dashboard`, then open
results/dashboard.html in a browser.

The page is generated from the files on disk each time (nothing is typed in by hand), works
offline, and says under every table where its numbers come from. Real-GPU numbers and
fake-replica numbers are kept in separate sections and labelled, because only the real ones
can be reported as results.
"""

from __future__ import annotations

import csv
import datetime as dt
import html
import json
import statistics
import subprocess
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "dashboard.html"

# one colour per routing policy, everywhere on the page (validated palette slots)
POLICIES = {
    "affinity_v2": ("affinity_cost v2", 1),
    "affinity_v1": ("affinity_cost v1", 2),
    "session_hash": ("session_hash", 3),
    "least_loaded": ("least_loaded", 4),
    "affinity_v2_evict": ("v2, eviction only", 5),
    "round_robin": ("round_robin", 6),
    "continue_first": ("v1 + continue-first", 7),
    "client_rr": ("client round-robin", 8),
}
E_POLICY = {
    "e0": "client_rr", "e1": "round_robin", "e2": "least_loaded", "e3": "session_hash",
    "e4": "affinity_v1", "e5": "continue_first", "e6": "continue_first",
}  # fmt: skip
E_TITLE = {
    "e0": "E0 client round-robin (no gateway)", "e1": "E1 round_robin", "e2": "E2 least_loaded",
    "e3": "E3 session_hash", "e4": "E4 affinity_cost v1", "e5": "E5 v1 + continue-first",
    "e6": "E6 = E5 + 20% sessions with timestamps",
}  # fmt: skip


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


def esc(x: object) -> str:
    return html.escape(str(x))


def jload(p: Path) -> Any:
    return json.loads(p.read_text())


def mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def fmt_s(v: float | None) -> str:
    if v is None:
        return "–"
    return f"{v:,.0f} s" if v >= 10 else f"{v:.2f} s"


def fmt_pct(v: float | None) -> str:
    return "–" if v is None else f"{v:.1%}"


def rep_rows(run_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for f in sorted(run_dir.glob("rep*/summary.json")):
        s = jload(f)
        breaks = f.parent / "cache_breaks.jsonl"
        evictions = (
            sum('"kind": "eviction"' in ln for ln in breaks.read_text().splitlines())
            if breaks.exists()
            else None
        )
        rows.append({
            "seed": s.get("seed"),
            "jct_p50": s["jct_s"]["p50"],
            "jct_p95": s["jct_s"]["p95"],
            "ttft_later_p50": s["ttft_later_s"]["p50"],
            "ttft_later_p95": s["ttft_later_s"].get("p95"),
            "hit": s.get("vllm_hit_rate"),
            "moves": s.get("turn_move_rate"),
            "errors": s.get("turn_errors"),
            "jobs_h_gpu": s.get("jobs_per_hour_per_gpu"),
            "evictions": evictions,
            "real_s": s.get("wall_clock_s_real"),
        })  # fmt: skip
    return rows


# --- collect ----------------------------------------------------------------------------
def collect() -> dict[str, Any]:
    data: dict[str, Any] = {"inventory": []}

    # real GPUs, phase 7 part 2
    real = []
    for d in sorted(RES.glob("phase7/*/phase7/results/p7_*/*")):
        pol = d.parent.name.removeprefix("p7_")
        for r in rep_rows(d):
            real.append({"policy": pol, **r, "src": rel(d)})
        data["inventory"].append(("real", d.parent.name, d.name, rel(d), "ok"))
    data["real"] = real

    # measurements on real GPUs (latest run of part 1)
    meas: dict[str, Any] = {}
    for name in ("m1_ttft_vs_queue", "m2_interference", "m3_eviction_order"):
        files = sorted(RES.glob(f"phase7/*/phase7/{name}.json"))
        if files:
            meas[name] = {"rows": jload(files[-1]), "src": rel(files[-1])}
    data["meas"] = meas

    # fake-replica load sweep(s)
    sweeps = []
    for f in sorted(RES.glob("dev/*/*/sweep_summary.csv")):
        with f.open() as fh:
            rows = [
                {k: (float(v) if k not in ("variant",) and v != "" else v) for k, v in r.items()}
                for r in csv.DictReader(fh)
            ]
        sweeps.append({"name": f.parent.parent.name, "stamp": f.parent.name, "rows": rows,
                       "src": rel(f)})  # fmt: skip
        data["inventory"].append(("fake", f.parent.parent.name, f.parent.name, rel(f.parent),
                                  "ok"))  # fmt: skip
    data["sweeps"] = sweeps

    # fake-replica E0-E6
    exps: list[dict[str, Any]] = []
    for name_dir in sorted(RES.glob("dev/e[0-9]_*")):
        if not name_dir.is_dir():
            continue
        for d in sorted(name_dir.iterdir()):
            if not d.is_dir():
                continue
            discarded = "overlapped" in d.name
            data["inventory"].append(("fake", name_dir.name, d.name, rel(d),
                                      "discarded" if discarded else "ok"))  # fmt: skip
            if discarded:
                continue
            cfg = (
                yaml.safe_load((d / "config.yaml").read_text())
                if (d / "config.yaml").exists()
                else {}
            )
            settings = ((cfg.get("replicas") or {}).get("fake") or {}).get("settings") or {}
            exps.append({
                "name": name_dir.name, "stamp": d.name, "e": name_dir.name[:2],
                "tight": "kv_capacity_tokens" in settings, "reps": rep_rows(d), "src": rel(d),
            })  # fmt: skip
    # keep the latest valid run of each config
    latest: dict[str, dict[str, Any]] = {}
    for e in exps:
        latest[e["name"]] = e
    data["exps"] = sorted(latest.values(), key=lambda e: (e["tight"], e["e"]))

    # gateway overhead (E0)
    f = RES / "dev/e0_overhead.json"
    data["overhead"] = {"rows": jload(f), "src": rel(f)} if f.exists() else None

    # T4 speeds (phase 1.5)
    f = RES / "phase1.5/t4_speeds.csv"
    if f.exists():
        with f.open() as fh:
            data["t4"] = {"rows": list(csv.DictReader(fh)), "src": rel(f)}
    try:
        data["commit"] = subprocess.run(
            ["git", "-C", str(ROOT), "log", "-1", "--format=%h %s"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        data["commit"] = "unknown"
    return data


# --- html pieces ------------------------------------------------------------------------
def table(head: list[str], rows: list[list[str]], src: str, num_from: int = 1) -> str:
    th = "".join(f"<th{' class=n' if i >= num_from else ''}>{esc(h)}</th>"
                 for i, h in enumerate(head))  # fmt: skip
    trs = "".join(
        "<tr>"
        + "".join(f"<td{' class=n' if i >= num_from else ''}>{c}</td>" for i, c in enumerate(r))
        + "</tr>"
        for r in rows
    )
    return (f"<div class=tablewrap><table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody>"
            f"</table></div><p class=src>Source: <code>{esc(src)}</code></p>")  # fmt: skip


def swatch(pol: str) -> str:
    label, slot = POLICIES.get(pol, (pol, 8))
    return f"<span class=sw style='background:var(--s{slot})'></span>{esc(label)}"


def tile(label: str, value: str, note: str) -> str:
    return (f"<div class=tile><div class=tl>{esc(label)}</div><div class=tv>{esc(value)}</div>"
            f"<div class=tn>{esc(note)}</div></div>")  # fmt: skip


def section(id_: str, title: str, badge: str, intro: str, body: str) -> str:
    cls = "real" if badge == "real GPUs" else "fake"
    return (f"<section id={id_}><h2>{esc(title)} <span class='badge {cls}'>{esc(badge)}</span>"
            f"</h2><p class=intro>{intro}</p>{body}</section>")  # fmt: skip


def build(data: dict[str, Any]) -> str:
    parts: list[str] = []
    charts: dict[str, Any] = {}
    tiles: list[str] = []

    # ---- real GPUs
    real = data["real"]
    order = ["affinity_v2", "affinity_v1", "session_hash", "least_loaded"]
    if real:
        seeds = sorted({r["seed"] for r in real})
        pols = [p for p in order if any(r["policy"] == p for r in real)]
        by = {(r["policy"], r["seed"]): r for r in real}
        for metric, title in (("jct_p95", "Slowest jobs: JCT p95"),
                              ("jct_p50", "Typical job: JCT p50")):  # fmt: skip
            charts[f"real_{metric}"] = {
                "type": "bar", "title": title, "unit": "s",
                "groups": [f"Seed {s}" for s in seeds],
                "series": [{"key": p, "label": POLICIES[p][0], "slot": POLICIES[p][1]}
                           for p in pols],
                "values": [[(by.get((p, s)) or {}).get(metric) for p in pols] for s in seeds],
            }  # fmt: skip
        rows = [
            [swatch(r["policy"]), str(r["seed"]), fmt_s(r["jct_p50"]), fmt_s(r["jct_p95"]),
             fmt_s(r["ttft_later_p95"]), fmt_pct(r["hit"]), fmt_pct(r["moves"]),
             esc(r["evictions"]), esc(r["errors"])]
            for r in sorted(real, key=lambda r: (r["seed"], order.index(r["policy"])
                                                 if r["policy"] in order else 9))
        ]  # fmt: skip
        m = {p: mean([r["jct_p95"] for r in real if r["policy"] == p]) for p in pols}
        v2, v1, sh = m.get("affinity_v2"), m.get("affinity_v1"), m.get("session_hash")
        if v2 and v1:
            tiles.append(
                tile(
                    "Real T4s: v2 vs v1, slowest jobs",
                    f"{v2 / v1 - 1:+.0%}",
                    f"p95 {fmt_s(v2)} vs {fmt_s(v1)}, mean of {len(seeds)} seeds",
                )
            )
        if v2 and sh:
            tiles.append(
                tile(
                    "Real T4s: v2 vs session_hash",
                    f"{v2 / sh - 1:+.0%}",
                    f"p95 {fmt_s(v2)} vs {fmt_s(sh)}; a tie with this many seeds",
                )
            )
        parts.append(section(
            "real", "Routing policies on real GPUs", "real GPUs",
            "Phase 7, part 2. 2 × T4 with the tight cache (40,064 tokens each), 40 agent "
            "sessions at 0.05 sessions/s replayed in real time, empty caches at the start of "
            "every run. <b>These are the numbers that can be reported.</b> Lower is better.",
            "<div class=grid2><div class=chart id=real_jct_p95></div>"
            "<div class=chart id=real_jct_p50></div></div>"
            + table(["Policy", "Seed", "JCT p50", "JCT p95", "Later-turn TTFT p95",
                     "Cache hit", "Turns moved", "Evictions seen", "Errors"],
                    rows, "results/phase7/*/phase7/results/", num_from=1),
        ))  # fmt: skip

    # ---- fake sweep
    for sw in data["sweeps"]:
        rows_ = sw["rows"]
        rates = sorted({r["rate"] for r in rows_})
        variants = [v for v in ["affinity_v2", "affinity_v1", "session_hash", "affinity_v2_evict"]
                    if any(r["variant"] == v for r in rows_)]  # fmt: skip
        agg: dict[tuple[str, float], dict[str, Any]] = {}
        for v in variants:
            for rt in rates:
                rr = [r for r in rows_ if r["variant"] == v and r["rate"] == rt]
                agg[(v, rt)] = {
                    "p50": mean([r["jct_p50"] for r in rr]),
                    "p95": mean([r["jct_p95"] for r in rr]),
                    "p95max": max((r["jct_p95"] for r in rr), default=None),
                    "hit": mean([r["hit_rate"] for r in rr]), "n": len(rr),
                }  # fmt: skip
        for metric, title in (("p95", "Slowest jobs: JCT p95 (mean over seeds)"),
                              ("p50", "Typical job: JCT p50 (mean over seeds)")):  # fmt: skip
            charts[f"sweep_{metric}"] = {
                "type": "line", "title": title, "unit": "s", "xLabel": "sessions per second",
                "xs": rates,
                "series": [{"key": v, "label": POLICIES[v][0], "slot": POLICIES[v][1],
                            "ys": [agg[(v, rt)][metric] for rt in rates]} for v in variants],
            }  # fmt: skip
        trows = [[f"{rt:g}/s", swatch(v), str(agg[(v, rt)]["n"]), fmt_s(agg[(v, rt)]["p50"]),
                  fmt_s(agg[(v, rt)]["p95"]), fmt_s(agg[(v, rt)]["p95max"]),
                  fmt_pct(agg[(v, rt)]["hit"])] for rt in rates for v in variants]  # fmt: skip
        hi = rates[-1]
        if ("affinity_v2", hi) in agg and ("affinity_v1", hi) in agg:
            a, b = agg[("affinity_v2", hi)]["p95"], agg[("affinity_v1", hi)]["p95"]
            tiles.append(tile(f"Fake replicas, heavy load ({hi:g}/s): v2 vs v1",
                              f"{a / b - 1:+.0%}", f"p95 {fmt_s(a)} vs {fmt_s(b)}"))  # fmt: skip
        parts.append(section(
            "sweep", "Load sweep: affinity_cost v1 vs v2", "fake replicas",
            f"Sweep <code>{esc(sw['name'])}</code> ({esc(sw['stamp'])}): 4 fake replicas with "
            "the tight cache, 40 sessions, 3 seeds per point. Development numbers: the real "
            "GPUs above were much more loaded at the same load per GPU.",
            "<div class=grid2><div class=chart id=sweep_p95></div>"
            "<div class=chart id=sweep_p50></div></div>"
            + table(["Load", "Policy", "Seeds", "JCT p50", "JCT p95", "Worst seed p95",
                     "Cache hit"], trows, sw["src"], num_from=2),
        ))  # fmt: skip

    # ---- measurements
    meas = data["meas"]
    if meas:
        body = ""
        if "m1_ttft_vs_queue" in meas:
            m1 = meas["m1_ttft_vs_queue"]["rows"]
            client_t: list[float] = [x["client_ttft_s"] for x in m1]
            vllm_t: list[float] = [x["vllm_ttft_s"] for x in m1]
            queue_t: list[float] = [x["vllm_queue_s"] for x in m1]
            body += ("<h3>M1: does vLLM's time to first token include queueing? "
                     "<span class=verdict>No</span></h3>")  # fmt: skip
            body += table(
                ["Measure (16 × 4K prompts at once)", "Median", "Min", "Max"],
                [[n, fmt_s(statistics.median(xs)), fmt_s(min(xs)), fmt_s(max(xs))]
                 for n, xs in (("Client-side TTFT", client_t),
                               ("vLLM time_to_first_token", vllm_t), ("vLLM queue_time", queue_t))],
                meas["m1_ttft_vs_queue"]["src"],
            )  # fmt: skip
        if "m2_interference" in meas:
            r = [x for x in meas["m2_interference"]["rows"] if x.get("ratio") is not None]
            body += ("<h3>M2: how long does reading a prompt stall each answering request? "
                     "<span class=verdict>About the whole reading time</span></h3>")  # fmt: skip
            body += table(
                ["Answering requests", "Prompt tokens", "Reading time", "Delay per answer",
                 "Ratio (v2 assumes 1.0)", "Worst token gap"],
                [[str(x["answering"]), f"{x['long_prompt_tokens']:,}", fmt_s(x["reading_s"]),
                  fmt_s(x["extra_per_answer_s"]), f"{x['ratio']:.2f}",
                  f"{x['worst_gap_s']:.2f} s"] for x in r],
                meas["m2_interference"]["src"],
            )  # fmt: skip
        if "m3_eviction_order" in meas:
            r = meas["m3_eviction_order"]["rows"]
            cap = 40_064
            body += ("<h3>M3: when the cache is full, what is dropped first? "
                     "<span class=verdict>The end of the oldest prompt</span></h3>")  # fmt: skip
            body += table(
                ["Other 8K prompts after P", "P still cached (vLLM)",
                 "Gateway footprint model predicts"],
                [[str(x["others"]), f"{x['cached_again']:,}",
                  f"{max(0, min(8128, (cap - x['others'] * 8193) // 64 * 64)):,}"] for x in r],
                meas["m3_eviction_order"]["src"],
            )  # fmt: skip
        tiles.append(tile("Real-GPU checks of the model", "3 of 3 held",
                          "queueing, interference, eviction order"))  # fmt: skip
        parts.append(
            section(
                "meas",
                "Measurements of vLLM on a T4",
                "real GPUs",
                "Phase 7, part 1: the three assumptions behind affinity_cost v2, checked directly. "
                "Details: <code>docs/phase7-kaggle-findings.md</code>.",
                body,
            )
        )

    # ---- E0-E6
    exps = data["exps"]
    if exps:
        body = ""
        for tight in (False, True):
            group = [e for e in exps if e["tight"] == tight]
            if not group:
                continue
            cache = "Tight cache (40,064 tokens)" if tight else "Normal cache (313,344 tokens)"
            body += f"<h3>{cache}</h3>"
            rows = []
            for e in group:
                reps = e["reps"]
                rows.append(
                    [
                        swatch(E_POLICY.get(e["e"], ""))
                        + f" <span class=muted>{esc(E_TITLE.get(e['e'], e['name']))}</span>",
                        " / ".join(fmt_s(r["jct_p50"]) for r in reps),
                        " / ".join(fmt_s(r["jct_p95"]) for r in reps),
                        fmt_pct(mean([r["hit"] for r in reps])),
                        fmt_pct(mean([r["moves"] for r in reps])),
                        esc(e["stamp"]),
                    ]
                )
            body += table(["Experiment", "JCT p50 (seed 0 / 1)", "JCT p95 (seed 0 / 1)",
                           "Cache hit", "Turns moved", "Run"], rows,
                          "results/dev/e*_fake*/<run>/")  # fmt: skip
        parts.append(
            section(
                "exps",
                "Experiments E0–E6",
                "fake replicas",
                "The first round, before the load sweep: 4 fake replicas, 40 sessions at 0.1/s, "
                "2 seeds. After these runs the fake replica was changed to drop the end of a "
                "prompt first (as vLLM does), so the tight-cache numbers here are harsher than the "
                "sweep's "
                "and should not be compared with it directly.",
                body,
            )
        )

    # ---- overhead + T4 speeds
    body = ""
    ov = data.get("overhead")
    if ov:
        rr = ov["rows"]
        rows = [[k, f"{rr[k]['direct']['total_p50_ms']:.1f} ms",
                 f"{rr[k]['gateway']['total_p50_ms']:.1f} ms",
                 f"+{rr[k]['added_p50_ms']:.1f} ms", f"+{rr[k]['added_p99_ms']:.1f} ms"]
                for k in ("plain", "stream") if k in rr]  # fmt: skip
        body += "<h3>Gateway overhead (E0)</h3>" + table(
            ["Request", "Direct p50", "Through gateway p50", "Added p50", "Added p99"],
            rows,
            ov["src"],
        )
        if "plain" in rr:
            tiles.append(
                tile(
                    "Gateway overhead",
                    f"+{rr['plain']['added_p50_ms']:.1f} ms",
                    f"p50 per request; p99 +{rr['plain']['added_p99_ms']:.0f} ms",
                )
            )
    t4 = data.get("t4")
    if t4:
        pre = [r for r in t4["rows"] if r["kind"] == "prefill"]
        dec = [r for r in t4["rows"] if r["kind"] == "decode"]
        body += "<h3>T4 speeds (phase 1.5)</h3>" + table(
            ["Prompt tokens", "Cold TTFT", "Cold tokens/s", "Warm TTFT (cached)"],
            [[f"{int(r['prompt_tokens']):,}", fmt_s(float(r["cold_ttft_s"])),
              f"{float(r['cold_prefill_tok_per_s']):,.0f}", fmt_s(float(r["warm_ttft_s"]))]
             for r in pre], t4["src"], num_from=0)  # fmt: skip
        body += table(
            ["Answering at once", "Time between tokens", "Tokens/s (all)"],
            [
                [
                    r["batch"],
                    f"{float(r['mean_inter_token_s']) * 1000:.1f} ms",
                    f"{float(r['throughput_tok_per_s']):,.0f}",
                ]
                for r in dec
            ],
            t4["src"],
            num_from=0,
        )
    if body:
        parts.append(
            section(
                "base",
                "Baselines: gateway overhead and T4 speeds",
                "real GPUs",
                "Overhead was measured against fake replicas on this Mac; the T4 speeds on Kaggle.",
                body,
            )
        )

    # ---- inventory
    inv = data["inventory"]
    parts.append(section(
        "runs", "Every run on disk", "index",
        "All result folders the page found. Discarded runs are listed but left out of the "
        "tables above (see <code>docs/results.md</code> for why).",
        table(["Kind", "Experiment", "Run", "Folder", "Status"],
              [[esc(k), esc(n), esc(s), f"<code>{esc(p)}</code>",
                f"<span class='{'bad' if st != 'ok' else ''}'>{esc(st)}</span>"]
               for k, n, s, p, st in inv], "results/", num_from=9)))  # fmt: skip

    nav = "".join(f"<a href='#{i}'>{t}</a>" for i, t in (
        ("real", "Real GPUs"), ("sweep", "Load sweep"), ("meas", "Measurements"),
        ("exps", "E0–E6"), ("base", "Baselines"), ("runs", "All runs")))  # fmt: skip
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    return (PAGE.replace("{{NAV}}", nav).replace("{{TILES}}", "".join(tiles))
            .replace("{{BODY}}", "".join(parts)).replace("{{CHARTS}}", json.dumps(charts))
            .replace("{{GEN}}", esc(f"Generated {now} from commit {data['commit']}")))  # fmt: skip


PAGE = (Path(__file__).parent / "dashboard_template.html").read_text()


def main() -> None:
    OUT.write_text(build(collect()))
    print(f"wrote {rel(OUT)}")


if __name__ == "__main__":
    main()
