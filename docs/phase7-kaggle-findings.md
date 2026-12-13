# Phase 7, part 1: measurements on Kaggle T4s (2026-12-13)

Notebook: `notebooks/kaggle_phase7.ipynb`, run on code commit `69b1383`, with `RUN_EXPERIMENTS = False`.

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
