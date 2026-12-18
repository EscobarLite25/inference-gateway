"""Settings for one fake vLLM replica.

Defaults imitate vLLM 0.35.0 serving Qwen2.5-1.5B-Instruct on one T4 (fp16, chunked prefill 512),
fitted to the phase 1.5 Kaggle measurements (docs/phase1.5-kaggle-findings.md):

  prefill chunk of c tokens starting at position p:  c / 14,151 + 1.667e-7 * ((p+c)^2 - p^2)  s
  decode step with B running sequences holding K tokens in all:
                                                     15.2 ms + 0.11 ms * B + 0.63 ms * K/1000
  every step that prefills adds                       9 ms;  every request adds 22.7 ms

Prefill is quadratic on a T4: reading 12K tokens cold takes 26.7 s (461 tok/s), not 6 s.
The decode numbers are lower than the raw inter-token times (17 ms + 1.75 ms * B) because those
also contain the prefill work that ran in the same steps; with prefill modelled separately, these
values reproduce the measured inter-token times within 10% for batches of 1 to 64.
The context term (each decode step reads every running sequence's KV cache) was fitted on the
phase 7 real-GPU runs, where agent conversations of 8-12K tokens decode up to twice as slowly
as the 1K-token phase 1.5 batches; at 1K tokens per sequence it gives the same 0.8 ms per
sequence as before (docs/phase7-kaggle-findings.md, "Why the real GPUs were busier").
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class FakeReplicaConfig(BaseModel):
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer: str = Field(
        default="hf",
        description="'hf' loads the model's Hugging Face tokenizer and chat template; "
        "'simple' uses a built-in word tokenizer (tests, no download); 'simple-qwen3' adds "
        "Qwen3's habit of dropping earlier reasoning from the prompt.",
    )
    max_model_len: int = 16384

    # KV cache
    block_size: int = 64  # vLLM 0.35.0 on T4 reported 64
    kv_capacity_tokens: int = 313_344  # T4, gpu-memory-utilization 0.85: 4,896 blocks of 64

    # scheduler (vLLM defaults / Round 3 settings)
    max_num_seqs: int = 128
    max_num_batched_tokens: int = 512  # chunked-prefill budget per step

    # speed model (measured on a T4, see the module docstring)
    prefill_linear_tok_per_s: float = 14_151.0
    prefill_quadratic_s: float = 1.667e-7  # seconds per (token position)^2 of attention
    prefill_step_overhead_s: float = 0.009
    decode_base_s: float = 0.0152
    decode_per_seq_s: float = 0.00011
    decode_per_ktok_s: float = 0.00063  # per 1,000 tokens of context across the decode batch
    request_overhead_s: float = 0.0227  # API server: parsing, tokenizing, detokenizing

    # run everything this many times faster than real time (tests only; results use 1.0)
    time_scale: float = 1.0

    default_max_tokens: int = 16

    @property
    def num_blocks(self) -> int:
        return self.kv_capacity_tokens // self.block_size
