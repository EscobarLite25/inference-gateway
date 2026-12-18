# agent-gateway

A small, OpenAI-compatible gateway that sits in front of unmodified vLLM servers and
schedules **agent sessions** rather than single requests, plus a benchmark that replays
recorded agent traffic and times **whole jobs**.

This is a **learning project**. It re-implements, in a few small Python files, ideas that
production routers already use (llm-d's endpoint picker, NVIDIA Dynamo's KV router,
SGLang's router), and measures how much of their gain a simple gateway can recover. It is
not a new routing method and not a replacement for those projects.

## Why agents need this

An agent loops: model call, tool call, model call, with a prompt that grows every turn.
Request-level load balancing hurts agents in three ways:

1. **Scattered sessions.** Turns land on replicas that never saw the conversation, so each
   one re-reads the whole growing prompt instead of reusing its prefix cache. On a T4,
   re-reading is expensive: 12K tokens take 27 s cold and 0.3 s cached.
2. **Queueing after every tool call.** A turn resuming a half-finished job waits behind
   brand-new jobs.
3. **Silent cache breaks.** One changing value early in the prompt (a timestamp, reordered
   tools) turns every turn into a full re-read, with no error anywhere.

## What is in it

| Piece | What it does |
|---|---|
| **Gateway** (`gateway/`) | Streaming OpenAI-compatible proxy. Session tracking, four routing policies (`round_robin`, `least_loaded`, `session_hash`, `affinity_cost`), continue-first admission, a cache-break detector, health checks and failover, Prometheus metrics |
| **Fake vLLM** (`fakevllm/`) | GPU-free stand-in for vLLM 0.35.0, calibrated to a real T4 (prefill within 3%, decode within 10%). For development on a laptop; its numbers are never reported as results |
| **Replayer** (`replay/`) | Replays 766 real agent sessions (LMCache agentic traces) with their tool gaps, and computes job completion time, turn TTFT, cache hit rate and jobs/hour/GPU |
| **Experiments** (`experiments/`) | One YAML file per experiment (E0–E6); a runner that starts replicas and the gateway, replays, and saves raw CSVs and summaries |

## Quick start (laptop, no GPU)

```bash
make install        # Python 3.12 via uv; or: pip install -r requirements-dev.txt
make check          # lint, type check, tests (~20 s)

# try the gateway by hand
make fake-replicas                      # terminal 1: 4 fake vLLM servers on 8100-8103
make gateway POLICY=affinity_cost       # terminal 2: the gateway on 9400
curl -s localhost:9400/v1/chat/completions -H 'X-Session-ID: demo' \
  -d '{"model":"Qwen/Qwen2.5-1.5B-Instruct","messages":[{"role":"user","content":"hi"}],"max_tokens":8}'
curl -s localhost:9400/gateway/state    # replicas and sessions as the gateway sees them

# run an experiment (starts its own replicas and gateway; results in results/dev/)
make experiment CFG=experiments/configs/e4_affinity_cost_fake.yaml
```

The first run downloads the Qwen2.5 tokenizer from Hugging Face (a few MB; no model
weights, no torch).

## Repository map

```
gateway/            the gateway (start with app.py; docs/architecture.md walks through it)
  policies/         round_robin, least_loaded, session_hash, affinity_cost
fakevllm/           the GPU-free vLLM stand-in
replay/             trace format and builder, replayer, job-level metrics
experiments/        runner, E0 overhead benchmark, configs/ (one YAML per experiment)
traces/             766 prepared agent sessions (committed, CC-BY-4.0)
notebooks/          Kaggle notebook that checked vLLM 0.35.0 on T4s (phase 1.5)
results/phase1.5/   raw output of that notebook
results/dev/        fake-replica runs (git-ignored: development numbers only)
tests/              pytest, no GPU needed
docs/               design notes, per-phase findings, how-tos
```

## Documentation

| Read | For |
|---|---|
| [docs/results.md](docs/results.md) | Every experiment so far (fake replicas) and what it suggests |
| [docs/phase7-kaggle-findings.md](docs/phase7-kaggle-findings.md) | Real-GPU measurements and experiments (2 × T4) |
| [docs/running-on-your-gpus.md](docs/running-on-your-gpus.md) | Run everything on vLLM servers you host yourself (`make vllm-up`, `make measure`) |
| `make dashboard` → `results/dashboard.html` | One page with every result on disk, real and fake |
| [docs/monitoring.md](docs/monitoring.md) | Live Prometheus + Grafana view of a running gateway (`make monitor`) |
| [docs/architecture.md](docs/architecture.md) | How a request flows through the gateway, component by component |
| [docs/gateway-design-notes.md](docs/gateway-design-notes.md) | Where the implementation differs from the design doc, and why |
| [docs/dev-workflow.md](docs/dev-workflow.md) | Day-to-day: running experiments, adding a policy, pitfalls |
| [docs/phase0-trace-findings.md](docs/phase0-trace-findings.md) | What the agent traces contain; how they were scaled to fit a T4 |
| [docs/fake-replica.md](docs/fake-replica.md) | What the fake vLLM imitates, and how closely |
| [docs/phase1.5-kaggle-findings.md](docs/phase1.5-kaggle-findings.md) | Real vLLM 0.35.0 on a T4: formats, metric names, speeds |
| [docs/phase2-harness.md](docs/phase2-harness.md) | The replay harness and its repeatability check |

## Status

| Phase | | Status |
|---|---|---|
| 0 | Trace study and scaling decisions | done |
| 1 / 1.5 | Fake vLLM; checked against real vLLM on Kaggle T4s | done |
| 2 | Replay harness | done |
| 3 | Gateway core and baseline policies (E0–E3) | done |
| 4 | Session store and `affinity_cost` (E4) | done, runs on fake replicas |
| 5 | Continue-first admission (E5) | done, runs on fake replicas |
| 6 | Cache-break detector (E6) | done, runs on fake replicas |
| 7 | Real-GPU runs (Kaggle or rented) | next |
| 8 | Docker, Prometheus/Grafana dashboard, model pools | planned |
| 9 | Comparison with SGLang's router and vLLM Router (E7), write-up | planned |

No result in this repository is a claim yet: everything so far ran on fake replicas.

## Dependencies

`pyproject.toml` is the source of truth; `uv.lock` pins exact versions. The
`requirements*.txt` files are generated for pip users. After changing dependencies:

```bash
uv lock
make requirements
```

vLLM itself is not a dependency: it runs only on the GPU machines (pinned to 0.35.0).

## Data and licence

Code: Apache-2.0. Trace data: [LMCache agentic traces](https://huggingface.co/datasets/sammshen/lmcache-agentic-traces), CC-BY-4.0 (see `traces/README.md`).
