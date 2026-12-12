"""Settings for one fake vLLM replica.

Defaults imitate vLLM 0.35.0 serving Qwen2.5-1.5B-Instruct on one T4. The speed numbers are
PROVISIONAL until the phase 1.5 Kaggle notebook (notebooks/kaggle_sanity.ipynb) measures them:
prefill about 2,000 tokens/s comes from the earlier Kaggle rounds; the decode numbers are guesses.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class FakeReplicaConfig(BaseModel):
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer: str = Field(
        default="hf",
        description="'hf' loads the model's Hugging Face tokenizer and chat template; "
        "'simple' uses a built-in word tokenizer (tests, no download).",
    )
    max_model_len: int = 16384

    # KV cache
    block_size: int = 64  # vLLM 0.35.0 on T4 reported 64
    kv_capacity_tokens: int = 339_968  # T4, gpu-memory-utilization 0.85 (5,312 blocks of 64)

    # scheduler (vLLM defaults / Round 3 settings)
    max_num_seqs: int = 128
    max_num_batched_tokens: int = 512  # chunked-prefill budget per step

    # speed model: step time = overhead + decode cost + prefill tokens / prefill rate
    prefill_tok_per_s: float = 2000.0
    decode_base_s: float = 0.022  # one decode step with a single running sequence
    decode_per_seq_s: float = 0.0006  # extra time per additional running sequence
    step_overhead_s: float = 0.002

    # run everything this many times faster than real time (tests only; results use 1.0)
    time_scale: float = 1.0

    default_max_tokens: int = 16

    @property
    def num_blocks(self) -> int:
        return self.kv_capacity_tokens // self.block_size
