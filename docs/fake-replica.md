# The fake vLLM replica

A GPU-free stand-in for one vLLM 0.35.0 server, so the replayer and the gateway can be built and
tested on a laptop. **Its numbers are for development only and are never reported as results.**

```bash
make fake-replicas                       # 4 replicas on ports 8100-8103
make fake-replicas N=2 ARGS="--set kv_capacity_tokens=40000"   # tight cache
python -m fakevllm --port 8100 --set tokenizer=simple          # one replica, no tokenizer download
```

## What it imitates

| Behaviour | How |
|---|---|
| API | `/health`, `/v1/models` (with `max_model_len`), `/tokenize`, `/v1/completions`, `/v1/chat/completions`, streaming with `stream_options.include_usage`, `/metrics` |
| Tokens | Real Qwen2.5 tokenizer and chat template (`tokenizer=hf`), or a word tokenizer for tests |
| Prefix cache | 64-token blocks with chained hashes; only full, computed blocks hit; LRU eviction; blocks in use are never evicted; the last prompt block is always recomputed |
| Scheduling | First-come-first-served admission up to `max_num_seqs`; chunked prefill with a 512-token budget per step; decodes before prefills; preempts the newest request when the cache is full |
| Speed | Fitted to a T4 (phase 1.5): decode step 15.2 ms + 0.8 ms per running sequence; a prefill chunk of c tokens at position p costs c / 14,151 + 1.667e-7·((p+c)² − p²) s, plus 9 ms per prefill step and 22.7 ms per request |
| Response data | `usage.prompt_tokens_details.{cached_tokens, created_cache_tokens}`; the real `metrics` object (`time_to_first_token_ms`, `time_to_first_content_token_ms`, `generation_time_ms`, `queue_time_ms`, `mean_itl_ms`, `tokens_per_second`), also on the last stream chunk |
| Metrics | Real names and labels (`engine="0"`, `model_name`); `cache_config_info` with `num_gpu_blocks` and `kv_cache_size_tokens` |

## Checked against real vLLM 0.35.0 on a T4 (phase 1.5)

See `docs/phase1.5-kaggle-findings.md`. Fake vs T4, same prompts:

| Cold prefill tokens | 512 | 1,024 | 2,048 | 4,096 | 8,192 | 12,288 |
|---|---|---|---|---|---|---|
| T4 TTFT (s) | 0.129 | 0.323 | 0.972 | 3.29 | 12.21 | 26.67 |
| fake TTFT (s) | 0.131 | 0.327 | 0.986 | 3.36 | 12.27 | 26.82 |

| Decode batch (1K prompts) | 1 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| T4 inter-token (ms) | 18.1 | 22.5 | 29.9 | 44.7 | 75.5 | 128.6 |
| fake inter-token (ms) | 18.4 | 24.6 | 32.4 | 47.1 | 75.9 | 125.4 |

Warm (fully cached) TTFT is within 0.03 s. Tokens from the fake's HF tokenizer equal real `/tokenize` output.

## Still not verified

- Whether real `time_to_first_token_ms` is measured from arrival or from scheduling (phase 1.5 had
  no queueing). The fake measures it from scheduling.
- Behaviour under heavy load: preemption order and when eviction happens relative to admission.

## Smoke test (2026-12-13, old provisional speeds: prefill 2,000 tok/s)

One SWE-bench session (`astropy-12907`, MiniMax), turns sent either to the session's home replica
or to a replica that never saw it:

| Turn | Replica | Prompt | Cached | TTFT |
|---|---|---|---|---|
| 1 | home | 8,496 | 8,448 | 0.04 s |
| 1 | other | 8,496 | 0 | 4.49 s |
| 2 | home | 8,745 | 8,448 | 0.19 s |
| 2 | other | 8,745 | 0 | 4.49 s |

40 concurrent 1.5K-token prompts on one replica: TTFT median 17.9 s, max 34.2 s (queueing).
