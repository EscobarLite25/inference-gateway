# agent-gateway

A learning re-implementation of agent-aware inference routing for vLLM (session affinity
priced against re-read cost, continue-first admission, prompt-cache-break detection),
benchmarked with replayed agent traces against round-robin and production routers.

## Setup

```bash
make install         # uv sync (Python 3.12)
make fetch-traces    # ~2.4 GB, LMCache agentic traces (CC-BY-4.0)
make inspect-traces  # prints trace statistics, writes data/cache/turns.parquet
make check           # ruff + mypy + pytest
```

See `docs/phase0-trace-findings.md` for what the traces contain.

Trace data: LMCache Agentic Dataset Collection, https://huggingface.co/datasets/sammshen/lmcache-agentic-traces (CC-BY-4.0).
