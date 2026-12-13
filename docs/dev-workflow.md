# Development workflow

## Everyday commands

```bash
make check                     # ruff + mypy (strict) + pytest; run before every commit
make fmt                       # format and auto-fix
make fake-replicas N=4         # fake vLLM servers on 8100..8103
make gateway POLICY=session_hash
make experiment CFG=experiments/configs/e3_session_hash_fake.yaml
make e0                        # gateway overhead (direct vs through the gateway)
```

## Running experiments

- **Each experiment is a YAML file** in `experiments/configs/`. It sets the trace sample, the
  arrival rate, the replicas (fake or real URLs), and the target: `client` (replayer spreads
  requests, no gateway), `gateway` (starts our gateway), or the URL of another router.
- **Each repeat starts fresh** replicas and a fresh gateway, so caches start cold. Repeat *i*
  uses seed *i* in every config, so runs of different policies pair up.
- **Output** goes to `results/<name>/<UTC time>/` for real replicas, or
  `results/dev/<name>/<UTC time>/` for fake ones. Each `rep<i>/` folder holds:
  - `turns.csv`, `sessions.csv`: raw, one row per turn or session
  - `summary.json`: job completion time, TTFT, hit rate, move rate, jobs/hour/GPU
  - `cache_breaks.jsonl`: breaks and evictions
  - `summary_all.json`: mean and spread over repeats
- **Fake runs use `time_scale: 0.25`** (4× faster than real time). All reported times are
  converted back to simulated seconds, and the gateway's timers are scaled to match.

### Pitfalls (each one has already cost a run)

| Pitfall | What to do |
|---|---|
| The Mac sleeps during a long run; the sleep is counted as waiting time and the results are wrong | Wrap long runs in `caffeinate -i -s ...` and keep the lid open |
| Editing `gateway/` or `fakevllm/` while a batch runs: the next config starts processes from the edited code | Work in a copy, or wait for the batch to finish |
| Other CPU-heavy work alongside a run (tests, a second replay). Small-cache runs are sensitive to timing | Run batches alone; label overlapped runs |
| Port 9000 is in use on the main dev machine | The gateway defaults to 9400; fake replicas use 8100+ |
| Small-cache runs are noisy (p95 can double between seeds) | Compare policies on the same seeds, use 3+ repeats before drawing conclusions |
| Fake-replica numbers look like results | They never are: report only `results/<name>/` runs from real GPUs |

## Adding things

- **A policy:** see "Adding a policy" in `docs/architecture.md`.
- **A gateway setting:** add a field to `GatewayConfig` (`gateway/config.py`) with a comment
  saying what it does; it is then settable with `--set` and from YAML.
- **A vLLM metric or response field:** add it to `gateway/vllm_compat.py` only, after checking
  the name on a real server (`results/phase1.5/metrics_idle.txt` has the full 0.35.0 page).
- **An experiment:** copy the nearest YAML and change one thing; keep the seeds.
- **Dependencies:** edit `pyproject.toml`, then `uv lock` and `make requirements`.

## Conventions

- Policies and admission are pure logic on plain state, so they are unit-tested without
  servers (`tests/test_sessions_affinity.py`, `tests/test_admission.py`).
- End-to-end tests run the gateway in front of in-process fake replicas
  (`tests/test_gateway.py`, the `cluster()` helper).
- Every tunable lives in a config file, never in code.
- Comments explain *why*, in plain words; each module starts with a docstring describing its
  job.
