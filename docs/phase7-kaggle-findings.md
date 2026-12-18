# Phase 7, part 1: measurements on Kaggle T4s (2026-12-13)

Notebook: `notebooks/kaggle_phase7.ipynb`, run on code commit `cb9df55` (recorded in the results as `69b1383`, its ID before the history was rewritten to change the author email), with `RUN_EXPERIMENTS = False`.

- **Software:** vLLM 0.35.0, torch 2.14.0, transformers 5.20.2.
- **Hardware:** 2 × Tesla T4.
- **Model:** Qwen2.5-1.5B-Instruct, fp16, chunked prefill of 512 tokens.
- **Caches:**
  - GPU 0: 313,344 tokens.
  - GPU 1: 40,064 tokens (626 blocks of 64).

## M1: vLLM's time to first token does not include queueing

The test sent 16 different 4K-token prompts at once.

| | Median | Range |
|---|---|---|
| Client-side TTFT | 26.4 s | 3.1–49.8 s |
| vLLM `time_to_first_token_ms` | 3.9 s | 3.1–4.0 s |
| vLLM `queue_time_ms` | 22.4 s | 0–45.7 s |

For every request, client TTFT ≈ `queue_time_ms` + `time_to_first_token_ms`.

**Consequence:** the gateway's prefill fit (`gateway/prefill.py`, fed from `time_to_first_token_ms`) measures reading time, not waiting. No change is needed.

One detail: a prompt read while another prompt is also being read takes about 3.9 s instead of 3.1 s. Two prompts share each 512-token step, so under load the fitted speed is up to ~25% pessimistic.

## M2: reading a prompt stalls each answering request for about the whole reading time

The test started N requests producing long answers, then sent one long new prompt. For each answering request, it measured how much later its tokens came than its normal pace.

| Answering | Prompt | Reading time | Delay per answer | Ratio | Worst gap between tokens (normal ≈ 20 ms) |
|---|---|---|---|---|---|
| 4 | 4,096 | 3.25 s | 3.06 s | 0.94 | 0.68 s |
| 4 | 8,192 | 12.29 s | 11.93 s | 0.97 | 1.39 s |
| 4 | 12,288 | 26.44 s | 25.95 s | 0.98 | 2.04 s |
| 8 | 4,096 | 3.45 s | 3.21 s | 0.93 | 0.70 s |
| 8 | 8,192 | 12.26 s | 11.86 s | 0.97 | 1.36 s |
| 8 | 12,288 | 26.53 s | 25.97 s | 0.98 | 2.01 s |
| 16 | 4,096 | 3.53 s | 3.26 s | 0.92 | 0.69 s |
| 16 | 8,192 | 12.46 s | 11.99 s | 0.96 | 1.34 s |
| 16 | 12,288 | 26.87 s | 26.20 s | 0.97 | 1.98 s |

- **Each answering request loses 92–98% of the reading time.** This does not depend on how many requests are answering. The total harm is therefore reading time × number answering, which is exactly the shape of `affinity_cost` v2's interference term.
- **The weight of 1.0 is right.** 0.96 would be marginally closer.
- **Answering requests barely slow the reading down:** 3.25 s with 4 answering, 3.53 s with 16.
- **Users see the stall as a stutter.** During a 12K read, tokens arrive about every 2 s instead of every 20 ms.

## M3: when the cache is full, vLLM drops the end of an old prompt first

On the 40,064-token server, the test read prompt P (8,192 tokens), then K other 8,192-token prompts, then P again.

| K others | Tokens after P | P cached again | Footprint model predicts |
|---|---|---|---|
| 3 | 24,576 | 8,128 (all full blocks) | 8,128 |
| 4 | 32,768 | **7,232** | **7,232** |
| 5 | 40,960 | 0 | 0 |
| 6 | 49,152 | 0 | 0 |

With 4 others the cache was 14 blocks short. P lost its last 14 blocks and kept its first 113. That is tail first, as in the updated fake replica (`fakevllm/cache.py`).

The gateway's eviction guess (`gateway/footprint.py`) predicts every row exactly. For K = 4, the 4 newer prompts hold 4 × 8,193 tokens, leaving 40,064 − 32,772 = 7,292 for P; rounded down to full blocks, that is 7,232.

## What this changes

Nothing in the code. All three assumptions behind `affinity_cost` v2 hold on real T4s:

1. The prefill fit uses the right number.
2. The interference weight is about 1.
3. The eviction model and the fake replica's eviction order match vLLM.

The fake-replica sweep (`experiments/sweeps/affinity_v2_tight.yaml`) is therefore modelling the right effects. Part 2 (real-GPU experiments) can run on the same commit.

# Phase 7, part 2: real-GPU experiments (run 2026-12-13, analysed 2026-12-18)

Same notebook and commit (`cb9df55`). Raw results are in `results/phase7/part2/phase7/`.

- **What ran:** 4 routing policies × 2 seeds through the gateway to 2 T4s, both with the tight cache (40,064 tokens).
- **Load:** 40 sessions at 0.05 sessions/s, replayed in real time.
- **Duration:** 7.0 h in total, with 0 errors.
- **Measurements re-run:** part 1 ran again with the same verdicts (M1 queue median 22.6 s vs vLLM TTFT 4.0 s).

The table gives times in seconds. "Later TTFT" is the time to first token of continuing turns.

| Policy | Seed | JCT p50 | JCT p95 | Later TTFT p95 | Hit rate | Turns moved | Evictions seen |
|---|---|---|---|---|---|---|---|
| session_hash | 0 | 164 | **535** | 2.9 | 94.5% | 0% | 44 |
| affinity v1 | 0 | 212 | 1617 | 44.2 | 81.2% | 0.9% | 272 |
| **affinity v2** | 0 | 173 | 671 | 4.3 | 93.5% | 0.6% | 56 |
| least_loaded | 0 | 346 | 1694 | 43.2 | 76.7% | 21.9% | 214 |
| session_hash | 1 | 339 | 2923 | 72.6 | 69.7% | 0% | 443 |
| affinity v1 | 1 | 1764 | 3577 | 74.1 | 55.5% | 1.7% | 717 |
| **affinity v2** | 1 | **220** | **2638** | 65.2 | 70.9% | 0.6% | 453 |
| least_loaded | 1 | 2444 | 4117 | 92.3 | 46.5% | 19.3% | 635 |

"Evictions seen" counts the turns where the cache-break detector found that home had dropped part of the session.

## What it says

1. **v2 fixes v1 on real GPUs.**
   - JCT p95 falls by 59% on seed 0 and 26% on seed 1.
   - p50 on seed 1 falls from 1,764 s to 220 s.
   - Evictions fall by a factor of 5 on seed 0.
   - v1 is much worse here than on the fake replicas.
2. **v2 is about level with session_hash, not ahead of it.**
   - session_hash is better on seed 0 (535 vs 671).
   - v2 is better on seed 1 (p50 220 vs 339, p95 2,638 vs 2,923).
   - With 2 seeds this is a tie. The fake sweep had v2 clearly ahead, so the fake overstates v2's lead over session_hash.
3. **least_loaded is worst, as expected.** It moves about 20% of turns and has the lowest hit rate.
4. **The real cluster is under much more pressure than the fake one at "the same" load.**
   - Seed 1 overloads every policy: hit rates are 47–71% and p95 is 44–69 min.
   - On the fakes (4 replicas at 0.1/s), p95 at this per-GPU load was about 250 s.
   - Suspected causes, not yet checked:
     - 2 replicas leave less room to balance than 4.
     - Real prompt sizes from the Qwen tokenizer may differ from the fake's.
   - Until this is explained, the fake numbers should not be read as predictions of real ones.

## Open questions

- **Why does v1 cause 5–6 times more evictions than session_hash while moving only ~1% of turns?** The hypothesis is that first turns are placed by predicted wait alone, piling long sessions onto one replica's memory. v2's interference term would counter that.
  - Check: per-replica tokens held over time in the v1 runs (`turns.csv`).
- **Why is the real cluster so much more loaded than the fake?**
  - Check: prompt tokens per turn, real vs fake.
- **More seeds** (at least 3) before any claim about v2 vs session_hash.
