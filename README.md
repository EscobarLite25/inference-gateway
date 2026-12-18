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

## Results so far

On 2 × T4 GPUs (Kaggle), with each GPU's cache capped at 40K tokens so that it fills up,
40 recorded agent sessions were replayed through the gateway, once per routing policy and seed.
Job completion time (JCT) is how long a whole agent job takes, first turn to last:

| Policy | What it does | JCT p95, seed 0 | JCT p95, seed 1 |
|---|---|---|---|
| `least_loaded` | each turn to the least busy GPU | 1,694 s | 4,117 s |
| `affinity_cost` v1 | stay where the cache is, move if predicted faster | 1,617 s | 3,577 s |
| `session_hash` | always the same GPU per session | **535 s** | 2,923 s |
| `affinity_cost` v2 | v1, plus guessing evictions and the slowdown it causes others | 671 s | **2,638 s** |

- Keeping a session where its cache is matters most: the slowest jobs finish 1.4–3× sooner
  than with plain load balancing.
- v2 fixes v1's problems, but with 2 seeds it is level with simple `session_hash`, not ahead.
- These are small runs (2 seeds, 2 GPUs). They are findings to check, not claims.
  Details: [docs/phase7-kaggle-findings.md](docs/phase7-kaggle-findings.md).

## Getting started

You need Python 3.12 and [uv](https://docs.astral.sh/uv/) (`pip install uv`), or plain pip.
The gateway itself runs anywhere. vLLM needs an NVIDIA GPU on Linux.

```bash
git clone <this repository's URL> agent-gateway && cd agent-gateway
make install        # Python 3.12 via uv; or: pip install -r requirements-dev.txt
make check          # lint, type check, tests (~20 s, no GPU)
```

Then pick one of three ways to run it.

### A. On a laptop, no GPU

Fake vLLM servers stand in for GPUs. Good for trying the gateway and developing policies;
their numbers are not results.

```bash
make fake-replicas                      # terminal 1: 4 fake vLLM servers on 8100-8103
make gateway POLICY=affinity_cost       # terminal 2: the gateway on 9400
curl -s localhost:9400/v1/chat/completions -H 'X-Session-ID: demo' \
  -d '{"model":"Qwen/Qwen2.5-1.5B-Instruct","messages":[{"role":"user","content":"hi"}],"max_tokens":8}'
curl -s localhost:9400/gateway/state    # replicas and sessions as the gateway sees them

# a whole experiment (starts its own replicas and gateway; results in results/dev/)
make experiment CFG=experiments/configs/e4_affinity_cost_fake.yaml
```

The first run downloads the Qwen2.5 tokenizer from Hugging Face (a few MB; no model
weights, no torch).

### B. On your own GPUs

One vLLM 0.35.0 server per GPU, the gateway in front. Full guide:
[docs/running-on-your-gpus.md](docs/running-on-your-gpus.md).

```bash
pip install vllm==0.35.0                # in its own environment, on the GPU machine
make vllm-up                            # one server per GPU on 8000, 8001, ...
make measure URL=http://localhost:8000  # checks the server is set up as the gateway needs

cp experiments/configs/real_template.yaml experiments/configs/my_run.yaml
# edit the lines marked EDIT (server URLs, number of GPUs, load), then:
make experiment CFG=experiments/configs/my_run.yaml
```

### C. On Kaggle's free T4s

The notebook that produced the results above:
[docs/phase7-kaggle.md](docs/phase7-kaggle.md).

### Looking at results

- `make dashboard` writes `results/dashboard.html`: every run on disk, real and fake, in one page.
- `make monitor` starts Prometheus and Grafana for a live view while a run is going
  ([docs/monitoring.md](docs/monitoring.md); needs Docker).

## Repository map

```
gateway/            the gateway (start with app.py; docs/architecture.md walks through it)
  policies/         round_robin, least_loaded, session_hash, affinity_cost
fakevllm/           the GPU-free vLLM stand-in
replay/             trace format and builder, replayer, job-level metrics
experiments/        runner, sweeps, hardware check (measure.py), results dashboard
  configs/          one YAML per experiment; real_template.yaml for your own GPUs
  sweeps/           several policies and loads in one go
traces/             766 prepared agent sessions (committed, CC-BY-4.0)
scripts/            vLLM server start/stop, trace download, Kaggle bundle
deploy/monitoring/  Prometheus + Grafana (docker compose)
notebooks/          Kaggle notebooks (phase 1.5 sanity check, phase 7 real-GPU runs)
results/phase*/     raw output of the real-GPU runs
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
| [docs/phase7-kaggle.md](docs/phase7-kaggle.md) | Run the real-GPU notebook on Kaggle |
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
| 7 | Real-GPU runs on Kaggle (2 × T4) | done; more seeds needed |
| 8 | Prometheus/Grafana dashboard, run on your own GPUs | done |
| 8b | Docker image for the gateway, model pools | planned |
| 9 | Comparison with SGLang's router and vLLM Router (E7), write-up | planned |

Real-GPU results so far come from 2 seeds on 2 T4s: enough to show direction, not to
rank `affinity_cost` v2 against `session_hash`.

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
