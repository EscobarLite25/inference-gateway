# Running on your own GPUs

This guide runs the gateway and its experiments on vLLM servers you host yourself (a
workstation, a cloud VM or a cluster node), instead of Kaggle or the fake replicas. All the
results so far came from 2 × T4 (16 GB) on Kaggle ([phase7-kaggle-findings.md](phase7-kaggle-findings.md)).
Any NVIDIA GPU that vLLM supports will do.

What you will do:

1. Install the gateway and, separately, vLLM 0.35.0.
2. Start one vLLM server per GPU (`make vllm-up`).
3. Check each server and measure its speeds (`make measure`).
4. Copy the template config, put in your URLs and load, and run.
5. Watch it live (optional), then compare the results.

## 1. Install

The gateway, replayer and experiment runner need Python 3.12 and no GPU:

```bash
make install            # uv sync; or: pip install -r requirements-dev.txt
make check              # lint, types, tests: should all pass
```

vLLM goes in its own environment, because it brings its own PyTorch and CUDA:

```bash
python3.12 -m venv ~/vllm-env
~/vllm-env/bin/pip install vllm==0.35.0
```

**Keep vLLM at 0.35.0.** The gateway reads the metric names, response fields and cache
behaviour of this version, and every result in `docs/` comes from it. Newer versions
rename metrics and change defaults. If you must upgrade, run `make measure` (step 3)
first: it tells you what broke.

## 2. Start the servers

`scripts/vllm_servers.sh` starts one server per GPU on ports 8000, 8001, …, with the flags
the gateway depends on:

```bash
VLLM=~/vllm-env/bin/vllm make vllm-up         # every GPU nvidia-smi sees
VLLM=~/vllm-env/bin/vllm GPUS=0,1 make vllm-up # only GPUs 0 and 1
make vllm-status
make vllm-down
```

It prints each server's URL and its cache size in tokens. Logs go to `logs/`.

| Setting (environment variable) | Default | When to change it |
|---|---|---|
| `VLLM` | `vllm` | when vLLM is not on your PATH |
| `MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` | to test another model (see [Another model](#another-model)) |
| `GPUS` | all | to use only some GPUs |
| `BASE_PORT` | 8000 | if 8000+ is taken |
| `KV_BYTES` | empty (use `GPU_UTIL`) | `1150000000` to reproduce the Kaggle "tight" cache |
| `GPU_UTIL` | 0.85 | share of GPU memory vLLM may take when `KV_BYTES` is empty |
| `MAX_LEN` | 16384 | the longest conversation; the replayed traces need 16384 |
| `DEV_MODE` | 1 | see [Security](#security) |
| `EXTRA_ARGS` | | more `vllm serve` flags |

Why each flag is there:

| Flag | What the gateway uses it for |
|---|---|
| `--enable-prefix-caching` | the cache the whole project is about |
| `--max-num-batched-tokens 512` | reads prompts in 512-token pieces, as in the measurements the cost model starts from |
| `--enable-prompt-tokens-details` | `usage.cached_tokens` in every answer: how the gateway sees cache hits and evictions |
| `--enable-per-request-metrics` | `time_to_first_token_ms` per answer: how the gateway learns each GPU's reading speed |
| `--kv-cache-metrics` | the cache size on `/metrics`: needed to guess what each GPU has evicted |
| `VLLM_SERVER_DEV_MODE=1` | enables `/reset_prefix_cache`, so each repeat starts with an empty cache |

One server per GPU is what the gateway expects: it spreads sessions *between* servers. With
tensor parallelism (one server across several GPUs) start the servers by hand with the
same flags, and count each server as one replica.

### Cache size matters more than GPU speed

Routing pays off when the GPUs' caches cannot hold every conversation at once, so that
sending a conversation back where it was read before saves real work. On Kaggle the cache
was capped at about 40,000 tokens per T4 (`KV_BYTES=1150000000`), on purpose.

- **To compare with the Kaggle results:** use `KV_BYTES=1150000000` and the same model and
  load per GPU. A faster GPU still gives lower times, but the policies should rank the same.
- **To see what happens on your hardware as it is:** leave `KV_BYTES` empty. A 24–80 GB
  GPU holds hundreds of thousands of tokens of the 1.5B model, so at the Kaggle load all
  policies will look alike. Raise the load (step 4) until the cache fills up. The "KV cache usage" and
  "Evictions and cache breaks" panels in Grafana (step 5) show when it does.

## 3. Check each server

```bash
make measure URL=http://localhost:8000
make measure URL=http://localhost:8000 ONLY="flags decode"   # only some checks
```

This runs the Kaggle part 1 checks against your server, plus one more. Each check prints a
verdict, and the JSON goes to `results/measure/`:

| Check | Question | Kaggle T4 answer |
|---|---|---|
| `flags` | Does the server have every setting above? Fails fast if not | yes |
| `ttft` | Does vLLM's TTFT leave out time spent queueing? The gateway's speed model needs it to | yes |
| `stall` | How much does reading a new prompt slow the answers already in progress? | 0.92–0.98 of the reading time |
| `eviction` | When the cache is full, what goes first, and does the gateway predict what is left? | end of the oldest prompt; exact |
| `decode` | How much slower is each answer token when the GPU holds long conversations? | 15 ms + 0.63 ms per 1K tokens held |

Run it on an idle server only: it fills and empties the cache. A bigger cache makes
`eviction` and `decode` take longer, since they fill it on purpose.

What to do with the answers:

- `flags` fails: restart the server with the missing flag.
- `ttft` says TTFT *includes* queueing: your vLLM is not 0.35.0. `gateway/prefill.py` would
  mistake a busy GPU for a slow one.
- `stall` is far from 1: set `affinity_interference_weight` in the config to that value.
- `eviction` is not exact: the eviction-aware routing (v2) guesses wrongly on this vLLM.
  Compare with v1 (`affinity_eviction_aware: false`).
- `decode`: nothing to change for real runs. To make the fake replica imitate this GPU,
  copy the printed `decode_per_ktok_s` into `fakevllm/config.py`.

Nothing else needs tuning per GPU. The gateway starts from T4 reading speeds and refits them
per server from the answers it proxies, after a few dozen requests.

## 4. Run an experiment

```bash
cp experiments/configs/real_template.yaml experiments/configs/my_run.yaml
# edit the lines marked EDIT: name, URLs, n_gpus, rate (and model if you changed it)
make experiment CFG=experiments/configs/my_run.yaml
```

The runner starts the gateway on port 9400 in front of your servers, empties their caches,
replays 40 real agent sessions (coding agents with tool calls between turns), and stops the
gateway. Results go to `results/<name>/<time>/`, the same layout as every other run.

**Load.** `rate` is new sessions per second for all GPUs together. The Kaggle runs used
0.05 on 2 GPUs, so 0.025 per GPU: start there. Each run lasts until its slowest session
finishes; on 2 T4s that was 25–80 minutes.

**The four policies side by side**, as on Kaggle:

```bash
uv run python -m experiments.sweep experiments/sweeps/real_template.yaml
uv run python -m experiments.sweep experiments/sweeps/real_template.yaml --only affinity_v2 session_hash
```

It reads `experiments/configs/real_template.yaml`, so edit that file (or point `base:` at
your copy). Add more `rates` to find where the policies separate. The table at the end, and
`sweep_summary.csv`, compare them.

If the runner stops with "reset_prefix_cache answered 404", the servers were started
without `VLLM_SERVER_DEV_MODE=1`. Restart them with the script, or set
`replicas.reset_caches: false`. Then every repeat after the first starts with a warm cache,
and repeats are no longer comparable.

## 5. Watch and compare

- **Live:** `make monitor` starts Prometheus and Grafana ([monitoring.md](monitoring.md)).
  Put your servers' `host:port` in `deploy/monitoring/targets/replicas.json`. When Docker
  runs on another machine than the servers, replace `host.docker.internal` with their address.
- **After:** `make dashboard` adds your runs to `results/dashboard.html`, next to the Kaggle
  and fake ones.

## Another model

Everything works with any chat model vLLM serves. Set `MODEL=` for the servers and `model:`
in the config to the same name. Three things change:

- The traces were cut to fit 16K tokens with the Qwen2.5 tokenizer. Another tokenizer counts
  differently, so keep `MAX_LEN` (and `trace.max_model_len`) a little above 16384, or
  some long turns will be refused.
- A bigger model leaves less room for the cache at the same `KV_BYTES` per token, and reads
  prompts more slowly: the gateway relearns both from the server.
- The results are no longer comparable with the Kaggle ones. Compare policies within your
  own runs.

## Security

This is a research setup, not a production deployment:

- Neither the gateway nor the servers check who is calling. Keep them on a private network
  or behind your own proxy. Do not open ports 8000+ or 9400 to the internet.
- `VLLM_SERVER_DEV_MODE=1` adds endpoints that change the server's state
  (`/reset_prefix_cache` and others). Use it on test servers only. For anything shared, start
  with `DEV_MODE=0` and set `replicas.reset_caches: false`.
- Grafana from `make monitor` lets anyone who can reach port 3300 in as admin.

## What stays the same

No code changes are needed for your own GPUs: replica URLs, model, load and cache size are
all settings. Only touch code to add a policy ([dev-workflow.md](dev-workflow.md)) or to
support a vLLM version other than 0.35.0.
