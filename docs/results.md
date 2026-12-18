# Results so far (fake replicas: development numbers, not claims)

Every number on this page comes from the **fake vLLM replica** (calibrated to a T4, see
`docs/fake-replica.md`). The numbers show which way things move and help find problems.
They are not results. Real results come from phase 7 on GPUs.

## Setup (all runs)

- 40 agent sessions (1,386 turns) sampled from the LMCache traces, scaled to s = 0.25.
- Sessions arrive at random, 0.1 per second on average. Repeat 1 uses seed 0, repeat 2 seed 1;
  every configuration sees the same two arrival patterns.
- 4 fake replicas, run 4× faster than real time. Times are in simulated seconds.
- **Normal cache:** 313,344 tokens per replica (T4 at 0.85 memory utilization), about 30
  average sessions. **Tight cache:** 40,064 tokens, about 4 average sessions.
- Raw output: `results/dev/<config>/<time>/rep{0,1}/` (git-ignored; the folder named in each row).

Columns: JCT = job completion time. Values are repeat 1 / repeat 2, except hit rate, turns
moved and jobs/hour/GPU, which are means. Hit rate is vLLM's prefix-cache hit rate, summed
over replicas.

## E0: gateway overhead

Small requests one at a time, direct to one fake replica vs through the gateway (300 each):

| | Added p50 | Added p99 |
|---|---|---|
| Non-streaming | 3.5 ms | 19.5 ms |
| Streaming | 2.2 ms | 38.9 ms |

The full-replay check agrees: round-robin through the gateway (E1) and done by the client
(E0 row below) are within run-to-run noise.

## E0–E6, normal cache

| Configuration | JCT p50 (s) | JCT p95 (s) | Hit rate | Turns moved | Jobs/h/GPU |
|---|---|---|---|---|---|
| E0 round-robin by the client, no gateway | 515 / 531 | 722 / 794 | 87% | 75% | 32 |
| E1 `round_robin` | 495 / 614 | 725 / 825 | 87% | 75% | 33 |
| E2 `least_loaded` | 277 / 365 | 509 / 550 | 87% | 46% | 37 |
| E3 `session_hash` | 123 / 156 | 267 / 286 | 96% | 0% | 56 |
| E4 `affinity_cost` | 130 / 144 | 236 / 285 | 96% | 1% | 56 |
| E5 `affinity_cost` + continue-first | 130 / 139 | 316 / 278 | 96% | 1% | 58 |
| E6 E5 + timestamp in 20% of sessions | 322 / 163 | 656 / 514 | 84% | 5% | 31 |

## E1–E6, tight cache

| Configuration | JCT p50 (s) | JCT p95 (s) | Hit rate | Turns moved | Jobs/h/GPU |
|---|---|---|---|---|---|
| E1 `round_robin` | 2,073 / 1,909 | 3,032 / 3,077 | 44% | 78% | 10 |
| E2 `least_loaded` | 645 / 1,008 | 989 / 1,275 | 70% | 33% | 23 |
| E3 `session_hash` | 128 / 183 | 421 / 1,595 | 90% | 0% | 31 |
| E4 `affinity_cost` | 130 / 142 | 393 / 1,039 | 91% | 1% | 35 |
| E5 `affinity_cost` + continue-first | 136 / 146 | 295 / 1,598 | 91% | 1% | 35 |
| E6 E5 + timestamp in 20% of sessions | 442 / 159 | 1,411 / 1,983 | 73% | 4% | 17 |

## E6: cache-break detection

| | Normal, rep 1 | Normal, rep 2 | Tight, rep 1 | Tight, rep 2 |
|---|---|---|---|---|
| Injected breaks (turns) | 225 | 114 | 225 | 114 |
| Found | 225 | 114 | 225 | 114 |
| Reported but not injected | 0 | 0 | 0 | 0 |
| Evictions (counted apart) | 0 | 0 | 169 | 172 |

The two repeats inject into different sessions (8 vs 3), which is why their totals differ.

## What this says (on fake replicas)

1. **Keeping a session on its home replica is by far the biggest effect.** With a normal
   cache, the three session-aware policies (E3–E5) finish typical jobs about 4× faster than
   round-robin, at about 1.7× the jobs per hour per GPU. Load awareness alone (E2) gets part
   of the way, but it still moves 46% of turns.
2. **The hit rate hides most of the difference.** Round-robin still hits 87% of prompt tokens,
   because sessions share their openings. The 13% it misses is the long tail of each
   conversation, and on a T4 that is the expensive part to read.
3. **With a normal cache, E3, E4 and E5 tie.** Staying home is almost always cheapest, and
   affinity_cost moves only about 1% of turns.
4. **With a tight cache, the tail is the problem, and no policy here fixes it.** Typical jobs
   stay fast (p50 about 130–180 s), but on the second arrival pattern p95 reaches 1,000–1,600 s
   for E3, E4 and E5 alike.
5. **Why the tail is slow: prefill interference.** In the slowest sessions of that repeat,
   most of the time is spent *after* the first token. Single turns took over 200 s to
   generate about 50 tokens. Each engine step mixes everyone's next token with one 512-token
   chunk of any prompt being read. On a T4, a chunk late in a 12K prompt takes about 2 s, so
   while one session re-reads a long context, every other session on that replica gets one
   token about every 2 s. With a tight cache, evictions (about 170 per run) make long re-reads
   frequent.
6. **Cache breaks are expensive for everyone.** Timestamps in 20% of sessions nearly doubled
   the median JCT for all sessions, because the broken sessions' re-reads slow their replicas.
   The detector found every injected break, raised no false ones, and kept evictions apart.

## What this suggests for the next iteration

- **affinity_cost should know when home has forgotten a session.** It assumes the home replica
  still holds the last prompt. With a tight cache that is often false; the eviction
  cross-check already sees it, so the signal is available.
- **affinity_cost should price the slowdown it causes, not only the wait it suffers.**
  Sending a long re-read to a replica slows every session decoding there.
- **Check prefill interference on a real T4.** Measure inter-token latency of a decoding
  request while a long prompt is read on the same server. Phase 1.5 measured decode only
  with short prompts.
- **More repeats and a load sweep.** With 2 seeds, the tight-cache p95 depends heavily on the
  arrival pattern. The design doc asks for 3 repeats near the knee; the rate (0.1/s) was not
  swept.

## affinity_cost v2: load sweep, tight cache (commit abd9305)

This sweep tests the two fixes suggested above:

- **Eviction-aware:** `gateway/footprint.py` guesses what each replica has already evicted.
- **Interference cost:** a replica's cost adds reading time × requests answering there.

Setup:

- **Base config:** E4 tight.
- **Sweep:** 4 variants × 3 rates × 3 seeds. It ran with `python -m experiments.sweep experiments/sweeps/affinity_v2_tight.yaml` and took 2.4 h, with 0 errors.
- **Raw results:** `results/dev/affinity_v2_tight/20261213T084830Z/`.
- **Changed since E1–E6:** the fake replica now frees a prompt's blocks tail first, like vLLM (confirmed on a T4: `docs/phase7-kaggle-findings.md`). Old tight runs are therefore not directly comparable; v1 was rerun here.

The table gives JCT in simulated seconds, as the mean over seeds 0–2. "Worst p95" is the highest p95 among the 3 seeds.

| Rate | Variant | JCT p50 | JCT p95 | Worst p95 | Hit rate |
|---|---|---|---|---|---|
| 0.05 | session_hash | 121 | 448 | 801 | 94.9% |
| 0.05 | affinity v1 | 120 | 249 | 267 | 95.7% |
| 0.05 | v2, eviction only | 120 | 245 | 262 | 95.8% |
| 0.05 | **v2** | **117** | **229** | **244** | 95.8% |
| 0.10 | session_hash | 153 | 452 | 577 | 94.7% |
| 0.10 | affinity v1 | 139 | 271 | 288 | 95.6% |
| 0.10 | v2, eviction only | 144 | 272 | 286 | 95.5% |
| 0.10 | **v2** | **131** | **252** | **268** | 95.6% |
| 0.15 | session_hash | 342 | 1182 | 2393 | 88.3% |
| 0.15 | affinity v1 | 210 | 754 | 1122 | 91.6% |
| 0.15 | v2, eviction only | 167 | 851 | 1896 | 92.0% |
| 0.15 | **v2** | **156** | **331** | **440** | 95.0% |

What it says (fake replicas only, so this is development evidence, not a result):

- **v2 is best at every load and on every seed.**
  - At light load it gains about 7–8% on p95, which is within seed-to-seed noise.
  - At 0.15/s, p95 drops by 56% against v1 (331 s vs 754 s) and by 72% against session_hash.
  - The worst seed drops from 1,122 s to 440 s.
- **The interference cost is what makes the difference.** Eviction awareness alone helps on seeds 0 and 2 but is worse on seed 1 (1,896 s): it moves sessions to cheap-looking replicas without seeing the stall those moves cause.
- **v2 also keeps the cache warmest under load** (95.0% vs 91.6%). Spreading the long re-reads stops them from evicting each other.
- **Next:** check this on real T4s (phase 7, part 2).

## Runs that were discarded

- First tight-cache attempt: the Mac slept during the runs (`docs/dev-workflow.md`, pitfalls).
- `e1_round_robin_fake_tight/..._rep1-overlapped-with-smoke-tests` and
  `e2_least_loaded_fake_tight/..._rep0-overlapped-with-smoke-tests` ran alongside other CPU
  work. They were rerun; the reruns are in the table.
