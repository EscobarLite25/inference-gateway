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
| Speed | Step time = overhead + decode cost (grows with batch size) + prefill tokens / 2,000 tok/s |
| Response data | `usage.prompt_tokens_details.cached_tokens`; per-request timings in `metrics` |

## Not yet verified against real vLLM 0.35.0

The phase 1.5 Kaggle notebook (`notebooks/kaggle_sanity.ipynb`) checks these. Fix the fake to match its output:

- Exact metric names, and whether counters also export `_created` series.
- The response fields added by `--enable-per-request-metrics` (here a guessed `metrics` object).
- `/tokenize` response fields.
- Speed constants: decode base and per-sequence cost (guesses), prefill rate (from earlier rounds).

## Smoke test (2026-12-13, 4 replicas, real time, real Qwen tokenizer)

One SWE-bench session (`astropy-12907`, MiniMax), turns sent either to the session's home replica
or to a replica that never saw it:

| Turn | Replica | Prompt | Cached | TTFT |
|---|---|---|---|---|
| 1 | home | 8,496 | 8,448 | 0.04 s |
| 1 | other | 8,496 | 0 | 4.49 s |
| 2 | home | 8,745 | 8,448 | 0.19 s |
| 2 | other | 8,745 | 0 | 4.49 s |

40 concurrent 1.5K-token prompts on one replica: TTFT median 17.9 s, max 34.2 s (queueing).
