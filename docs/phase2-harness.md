# Phase 2: the measurement harness

```bash
make build-traces                                   # once: traces/lmcache_sessions.jsonl (committed)
# round-robin done by the replayer, no gateway (this config was e1_round_robin_fake.yaml in phase 2)
uv run python -m experiments.run experiments/configs/e0_client_round_robin_fake.yaml
```

| Piece | File | Does |
|---|---|---|
| Trace format and builder | `replay/traces.py` | JSONL format; builds 766 sessions from the dataset; scale, cut, gap cap, content-addressed filler |
| Replayer | `replay/replayer.py` | Poisson session arrivals; turn n+1 waits for turn n plus its tool gap; `X-Session-ID`; forced output length |
| Metrics | `replay/metrics.py` | JCT, TTFT (first and later turns), vLLM hit rate from counter deltas, client-side hit rate, jobs/hour/GPU, goodput |
| Runner | `experiments/run.py` | YAML config in; starts fresh fake replicas per repeat; raw CSVs and summaries out |

Prepared at `s = 0.25`, 16K context, 30 s gap cap: 765 of 766 sessions kept, 16 truncated, 17 of
24,684 turns cut, 153 gaps capped. Median session: 34 turns, prompt about 2.3K tokens at turn 1
and 9.1K at its last turn; mean output 52 tokens; mean tool gap 1.1 s.

## Done check (fake replicas, development numbers only)

E1, round-robin over 4 fake replicas, 40 sessions (1,386 turns), 0.1 sessions/s, 4× time compression.

| Metric | Same seed, rep 0 | Same seed, rep 1 | Spread |
|---|---|---|---|
| JCT p50 | 127.3 s | 125.5 s | 1.4% |
| JCT p95 | 260.1 s | 272.6 s | 4.7% |
| JCT mean | | | 1.1% |
| Later-turn TTFT p50 | 0.40 s | 0.41 s | 1.1% |
| Later-turn TTFT p95 | | | 8.0% |
| vLLM hit rate | 86.8% | 86.6% | 0.2% |

The harness reproduces itself within 5% on everything except the TTFT p95 tail. With different
arrival seeds (seed 0 vs 1) the spread is larger (JCT p50 23%), because 40 sessions are few. So
comparisons need either the same seeds across configurations (the plan: repeat i uses seed i in
every configuration) or more sessions per run.

## A first lesson: round-robin keeps most of the cache when the cache is big

Round-robin still reached an **87% prefix hit rate**. With 4 replicas and long sessions, every
replica has seen every session after about 4 turns, and with a loose cache (340K tokens per
replica) nothing gets evicted. A turn then misses only the tokens added since that replica last
saw the session: a few turns' worth, out of a 9K-token context.

So the design doc's line "without pressure, round-robin still loses, because a turn often lands
on a replica that never saw the session" holds only for a session's first few turns. Most of the
difference between routing policies has to come from cache pressure (the tight capacity) and
from load. This makes the planned tight-capacity runs the important ones.
