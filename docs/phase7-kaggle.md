# Phase 7: running on real GPUs (Kaggle, 2 × T4)

Notebook: `notebooks/kaggle_phase7.ipynb`. Edit its source, `notebooks/src/kaggle_phase7.py`, then run `make notebooks`.

## How to run it

1. **Package the code.** Run `make kaggle-bundle`, which writes `dist/agent-gateway-src.zip`.
   - The zip holds the committed code and the traces. It leaves out `results/`.
   - It records the commit in a file named `BUNDLE_COMMIT`.
   - Uncommitted changes are left out, so commit first.
2. **Upload the zip to Kaggle** as a private dataset (Datasets → New dataset). Kaggle unzips it; the notebook handles both the unzipped folder and the zip.
3. **Set up the notebook.** Create a notebook from `notebooks/kaggle_phase7.ipynb` and set:
   - Accelerator: **GPU T4 x2**
   - Internet: **On**
   - Input: add the dataset from step 2
4. **Choose what runs** with the switches in the first code cell:
   - `RUN_MEASUREMENTS` (about 45 minutes)
   - `RUN_EXPERIMENTS` (about 4–6 hours)
   - `RUN_ROUTERS` (SGLang router comparison; off by default)
5. **Start it** with **Save Version → Save & Run All (Commit)**. It runs without the browser, for up to 12 hours.
6. **Download the results.** Get `phase7.zip` from the version's Output tab. The zip is rewritten after every step, so a run that was cut off still leaves its finished parts.

## What it does

### Part 1: measurements

Each measurement answers something the fake replicas cannot:

| | Question | Why it matters | Expected if our assumptions hold |
|---|---|---|---|
| M1 | Does vLLM's `time_to_first_token_ms` include time spent queueing? | The gateway fits each GPU's reading speed from this number. If queueing is inside it, the fit is wrong under load. | It excludes queueing, and `queue_time_ms` holds the wait |
| M2 | How much does reading a long prompt slow the requests already answering on that GPU? | `affinity_cost` v2 charges `weight × reading time × answering requests`. M2 measures the weight. | `ratio` ≈ 1 |
| M3 | When the cache is full, does vLLM drop the end of an old prompt first? | The gateway's eviction guess (`gateway/footprint.py`) and the fake replica both assume it does. | With 4 others, P is still mostly cached; with 6, nothing is left |

GPU 0 uses a roomy cache for M1 and M2. GPU 1 uses the tight (~40K-token) cache for M3.

### Part 2: experiments

- **Setup:** both GPUs use the tight cache.
- **Load:** 40 sessions at 0.05 per second, replayed in real time. That is the same load per GPU as the fake runs (4 replicas at 0.1).
- **Variants** run in this order, for seed 0 and then seed 1:
  - `affinity_v2`
  - `affinity_v1`
  - `session_hash`
  - `least_loaded`
- **Each run:**
  - starts from empty caches (`/reset_prefix_cache`, enabled by `VLLM_SERVER_DEV_MODE=1`; the server is restarted if that fails)
  - gets a fresh gateway
  - writes the same files as the fake runs, under `results/p7_<variant>/`
- **Time limit:** a new run starts only if it should finish before `TIME_BUDGET_H`.

## Afterwards

These are the first numbers that can be reported as results. Fake-replica numbers are for development only.

If M1 shows that queueing is included, change the gateway to fit on `time_to_first_token_ms − queue_time_ms`. If M2's ratio is far from 1, set `affinity_interference_weight` to the measured value.
