# Phase 1.5: vLLM 0.35.0 on Kaggle T4s (2026-12-13)

Notebook: `notebooks/kaggle_sanity.ipynb`. Raw outputs kept in `results/phase1.5/`.
Kaggle had Python 3.13, torch 2.14.0, transformers 5.20.2, 2 × Tesla T4. vLLM 0.35.0 installed in 229 s.

40 of 43 checks passed. The 3 failures:

| Check | Why | Action |
|---|---|---|
| `vllm:lora_requests_info` missing | Only exported with `--enable-lora` | None: not used |
| HF template ≠ `/tokenize` | Notebook bug: transformers 5 returns a `BatchEncoding` from `apply_chat_template(tokenize=True)` | Fixed in the notebook. Checked locally: identical tokens (22/22) |
| vllm-router crashed | The SGLang router from the step before was still running (`terminate()` only stopped its shell) and held Prometheus port 29000, which vllm-router also uses | Fixed: routers run in their own process group and are killed with it; vllm-router gets `--prometheus-port 29001` |

## Facts the gateway can rely on

- **All 15 flags exist** in 0.35.0, including `--enable-per-request-metrics` and `--kv-cache-memory-bytes`.
- **KV cache**:
  - At `--gpu-memory-utilization 0.85` and a 16K limit, it holds **313,344 tokens** (4,896 blocks of 64). That is 19 full-length sessions.
  - The tight server (`--kv-cache-memory-bytes 1150000000`) holds **40,064 tokens**, only 2.45 full-length sessions. Use it for the cache-pressure experiments.
- **Metric names**:
  - Every name the design doc needs exists.
  - Labels are `engine="0"` and `model_name`.
  - `cache_config_info` carries `block_size`, `num_gpu_blocks` and `kv_cache_size_tokens`, so the gateway can read each replica's capacity without configuration.
  - Useful extras: `vllm:prompt_tokens_cached_total`, `vllm:kv_block_reuse_gap_seconds`, `vllm:kv_block_lifetime_seconds`, `vllm:num_requests_waiting_by_reason`.
- **Usage**: `prompt_tokens_details = {cached_tokens, created_cache_tokens, multimodal_tokens}`.
  - Cold 3,038-token chat: 0 cached, 3,008 created.
  - Same chat again: 3,008 cached, which is every full block.
- **Per-request metrics**:
  - The object is `metrics = {time_to_first_token_ms, time_to_first_content_token_ms, generation_time_ms, queue_time_ms, mean_itl_ms, tokens_per_second}`.
  - It is top-level in normal responses, and on the final usage chunk of a stream.
- **/tokenize** returns `{count, max_model_len, tokens, token_strs}`. `/v1/completions` accepts token-id prompts.
- **Routers**: SGLang's router installs and routes (`python -m sglang_router.launch_router --worker-urls … --policy cache_aware`). vLLM Router installs; it still has to be retried with the port fix.

## T4 speeds (Qwen2.5-1.5B-Instruct, fp16, chunked prefill 512)

| Prompt tokens | 512 | 1,024 | 2,048 | 4,096 | 8,192 | 12,288 |
|---|---|---|---|---|---|---|
| Cold TTFT (s) | 0.129 | 0.323 | 0.972 | 3.29 | 12.21 | 26.67 |
| Cold rate (tok/s) | 3,955 | 3,168 | 2,107 | 1,244 | 671 | 461 |
| Warm TTFT (s) | 0.045 | 0.059 | 0.082 | 0.135 | 0.248 | 0.342 |

| Decode batch | 1 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| Inter-token (ms) | 18.1 | 22.5 | 29.9 | 44.7 | 75.5 | 128.6 |
| Throughput (tok/s) | 49 | 135 | 188 | 233 | 257 | 265 |

**Prefill on a T4 is quadratic, not a fixed rate.** Each 512-token chunk re-reads all earlier tokens in attention. A least-squares fit (cold fits within 1%) gives:

```
prefill time ≈ 22.7 ms + 9 ms per 512-token step + new / 14,151 tok/s + 1.667e-7 · (end² − start²)
```

Here `start` is where computing begins (the cached length) and `end` is the prompt length.

## What this changes

1. **A cache miss costs much more than the design doc assumes.**
   - The doc uses a flat 2,000 tok/s. Re-reading a 9K-token session (the median last turn in our traces at s = 0.25) actually takes about **14.5 s**, not 4.5 s.
   - That is 13 times the mean tool gap (1.14 s).
   - Keeping sessions on their home replica matters even more than planned. The ~13% of turns that miss under round-robin will dominate its JCT.
2. **`affinity_cost` must model re-read cost as `a·n + b·(end² − start²)`**, not `n / rate`.
   - The gateway can fit `a` and `b` per replica from its own traffic. Every response gives `prompt_tokens`, `cached_tokens` and the TTFT inside `metrics`, so `start`, `end` and the time are all known.
   - The design doc's cost model section needs this update.
3. **Fake replica recalibrated** to these numbers (see `docs/fake-replica.md`). It now matches cold prefill within 3% and decode within 10%.

## Still open

- **Does `time_to_first_token_ms` count queueing?** The notebook never queued a request. The next Kaggle run should send 20 long prompts at once and compare `time_to_first_token_ms` with `queue_time_ms` plus the client-side TTFT.
- **Retry vLLM Router** with the fixed notebook section 8.
