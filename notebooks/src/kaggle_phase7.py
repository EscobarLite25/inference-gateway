# %% [markdown]
# # Phase 7: the gateway on real GPUs (Kaggle, 2 x T4)
#
# **Settings:** Accelerator = **GPU T4 x2**, Internet = **On**.
# **Input:** add the dataset you made from `agent-gateway-src.zip` (`make kaggle-bundle`).
# **Run it with "Save Version -> Save & Run All (Commit)"** so it keeps going without the browser open.
#
# Two parts, each switchable in the next cell:
#
# **Part 1: measurements (about 45 minutes).** Three questions the fake replicas cannot answer:
# 1. **Does vLLM's reported time-to-first-token include time spent queueing?** The gateway learns
#    each GPU's reading speed from that number. If queueing is inside it, the learned speed is wrong.
# 2. **How much does reading a long prompt slow the answers already running on the same GPU?**
#    `affinity_cost` v2 charges "reading time x number of answering requests". This measures the real
#    slowdown per answering request, i.e. the right weight for that charge.
# 3. **When the cache is full, which blocks does vLLM throw away first?** The gateway's eviction guess
#    and the fake replica both assume the end of an old prompt goes first and its start survives.
#
# **Part 2: experiments (about 4-6 hours).** The same agent sessions as the fake experiments, replayed
# in real time through the gateway to two real vLLM servers with the small ("tight") cache, once per
# routing policy and seed. Each run starts from empty caches.
#
# Everything is zipped to `/kaggle/working/phase7.zip` (after every run, so a cut-off session still
# leaves results). **Download it and give it to Claude.**

# %%
RUN_MEASUREMENTS = True
RUN_EXPERIMENTS = True
RUN_ROUTERS = False  # E7: also replay through SGLang's router (cache_aware) for comparison

VLLM_VERSION = "0.35.0"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PORTS = (8000, 8001)  # one vLLM server per GPU
TIGHT_KV_BYTES = 1_150_000_000  # about 40K tokens: the cache size of the fake "tight" runs
GATEWAY_PORT = 9400

# experiments: 2 GPUs at 0.05 sessions/s is the same load per GPU as 4 fake replicas at 0.1
RATE = 0.05
N_SESSIONS = 40
SEEDS = [0, 1]
VARIANTS = {  # run in this order, seed by seed, so a cut-off run still has comparable pairs
    "affinity_v2": {"policy": "affinity_cost",
                    "settings": {"affinity_eviction_aware": True, "affinity_interference_weight": 1.0}},
    "affinity_v1": {"policy": "affinity_cost",
                    "settings": {"affinity_eviction_aware": False, "affinity_interference_weight": 0}},
    "session_hash": {"policy": "session_hash", "settings": {}},
    "least_loaded": {"policy": "least_loaded", "settings": {}},
}
TIME_BUDGET_H = 10.5  # Kaggle stops a session at 12 h: no new run starts after this

import glob, json, os, shutil, subprocess, sys, time, traceback, zipfile
from pathlib import Path

T_START = time.time()
WORK = Path("/kaggle/working")
OUT = WORK / "phase7"
OUT.mkdir(parents=True, exist_ok=True)
LOG: dict = {"model": MODEL, "vllm": VLLM_VERSION, "events": []}


def note(msg, **kw):
    print(msg, kw if kw else "")
    LOG["events"].append({"t": round(time.time() - T_START), "msg": msg, **kw})


def save(name, data):
    p = OUT / name
    p.write_text(data if isinstance(data, str) else json.dumps(data, indent=2, default=str))
    return p


def sh(cmd, timeout=None):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def zip_all():
    save("log.json", LOG)
    with zipfile.ZipFile(WORK / "phase7.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob("*"):
            z.write(p, p.relative_to(WORK))


save("nvidia-smi.txt", sh("nvidia-smi")[1])

# %% [markdown]
# ## 1. Find the code, install vLLM and the gateway's few extra packages (about 5 minutes)

# %%
REPO = WORK / "agent-gateway"
if not REPO.exists():
    found = glob.glob("/kaggle/input/**/gateway/app.py", recursive=True)
    zips = glob.glob("/kaggle/input/**/agent-gateway-src*.zip", recursive=True)
    if found:  # Kaggle unzipped the upload
        shutil.copytree(Path(found[0]).parent.parent, REPO)
    elif zips:
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(REPO)
    else:
        raise SystemExit("Add the agent-gateway-src dataset as an input (see the first cell).")
os.chdir(REPO)
sys.path.insert(0, str(REPO))
note("code", commit=(REPO / "BUNDLE_COMMIT").read_text().strip() if (REPO / "BUNDLE_COMMIT").exists() else None)

t0 = time.time()
rc, out = sh(f"pip install -q vllm=={VLLM_VERSION} 2>&1 | tail -5", timeout=1800)
note("install vllm", ok=rc == 0, seconds=round(time.time() - t0))
# the gateway needs only these on top of what vLLM brings (no torch/transformers changes)
rc, out = sh("pip install -q pydantic-settings prometheus-client pyyaml pyarrow 2>&1 | tail -5")
note("install gateway extras", ok=rc == 0)
save("pip_freeze_key.txt", sh("pip freeze | grep -i -E '^(vllm|torch|transformers|fastapi|httpx|pydantic)'")[1])

# %% [markdown]
# ## 2. Start one vLLM server per GPU
#
# `VLLM_SERVER_DEV_MODE=1` turns on `/reset_prefix_cache`, so each run can start from an empty cache
# without restarting the server. If that endpoint is missing, the servers are restarted instead.

# %%
import requests

SERVERS: dict = {}


def start_server(gpu, tight):
    port = PORTS[gpu]
    cmd = ["vllm", "serve", MODEL, "--port", str(port), "--dtype", "half",
           "--enable-prefix-caching", "--max-num-batched-tokens", "512", "--max-model-len", "16384",
           "--enable-prompt-tokens-details", "--enable-per-request-metrics", "--kv-cache-metrics"]
    cmd += (["--kv-cache-memory-bytes", str(TIGHT_KV_BYTES)] if tight
            else ["--gpu-memory-utilization", "0.85"])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), VLLM_SERVER_DEV_MODE="1")
    log = open(OUT / f"vllm_gpu{gpu}_{'tight' if tight else 'normal'}.log", "a")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    SERVERS[gpu] = {"proc": proc, "tight": tight, "url": f"http://localhost:{port}"}
    return proc


def stop_server(gpu):
    s = SERVERS.pop(gpu, None)
    if s and s["proc"].poll() is None:
        os.killpg(s["proc"].pid, 15)
        try:
            s["proc"].wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(s["proc"].pid, 9)


def wait_ready(gpu, timeout=900):
    s, t0 = SERVERS[gpu], time.time()
    while time.time() - t0 < timeout:
        if s["proc"].poll() is not None:
            raise RuntimeError(f"vLLM on GPU {gpu} exited ({s['proc'].returncode}); see its log")
        try:
            if requests.get(f"{s['url']}/health", timeout=2).status_code == 200:
                return time.time() - t0
        except requests.RequestException:
            pass
        time.sleep(3)
    raise RuntimeError(f"vLLM on GPU {gpu} did not start in {timeout}s")


def capacity(url):
    for ln in requests.get(f"{url}/metrics").text.splitlines():
        if ln.startswith("vllm:cache_config_info"):
            return ln
    return None


def reset_caches():
    """Empty both prefix caches; restart a server if its reset endpoint fails."""
    for gpu in list(SERVERS):
        url = SERVERS[gpu]["url"]
        try:
            ok = requests.post(f"{url}/reset_prefix_cache", timeout=30).status_code == 200
        except requests.RequestException:
            ok = False
        if not ok:
            note("reset_prefix_cache failed: restarting", gpu=gpu)
            tight = SERVERS[gpu]["tight"]
            stop_server(gpu)
            start_server(gpu, tight)
            wait_ready(gpu)


# Part 1 wants a roomy cache on GPU 0 (many long answers at once) and the tight one on GPU 1.
start_server(0, tight=not RUN_MEASUREMENTS)
start_server(1, tight=True)
for g in (0, 1):
    note("server ready", gpu=g, seconds=round(wait_ready(g)), cache=capacity(SERVERS[g]["url"]))
A, B = SERVERS[0]["url"], SERVERS[1]["url"]

# %% [markdown]
# ## Part 1 helpers: unique prompts and per-token timing

# %%
import random
import statistics
from concurrent.futures import ThreadPoolExecutor


def filler_ids(n, seed):
    """`n` random token ids: unique per seed, so nothing is cached unless we send it twice."""
    rnd = random.Random(seed)
    return [rnd.randint(1000, 30000) for _ in range(n)]


def stream(base, ids, max_tokens):
    """Stream one completion. Returns send time, the time of every token, usage and vLLM's metrics."""
    payload = {"model": MODEL, "prompt": ids, "max_tokens": max_tokens, "ignore_eos": True,
               "stream": True, "stream_options": {"include_usage": True}}
    sent, times, usage, metrics = time.perf_counter(), [], None, None
    with requests.post(f"{base}/v1/completions", json=payload, stream=True, timeout=900) as resp:
        for ln in resp.iter_lines():
            if not ln.startswith(b"data: ") or ln == b"data: [DONE]":
                continue
            d = json.loads(ln[6:])
            usage = d.get("usage") or usage
            metrics = d.get("metrics") or metrics
            if d.get("choices") and d["choices"][0].get("text"):
                times.append(time.perf_counter())
    return {"sent": sent, "times": times, "usage": usage, "metrics": metrics}


def cached(r):
    return ((r["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens")


def ttft(r):
    return r["times"][0] - r["sent"] if r["times"] else None


stream(A, filler_ids(256, 1), 4)  # warm-up
stream(B, filler_ids(256, 2), 4)

# %% [markdown]
# ## Part 1.1: does vLLM's time-to-first-token include queueing?
#
# 16 different 4K-token prompts at once. Only one or two can be read at a time, so most wait. If
# vLLM's `time_to_first_token_ms` grows like the client's TTFT, it includes the wait; if it stays
# near the single-request reading time (~3.3 s), it does not. `queue_time_ms` should hold the wait.

# %%
if RUN_MEASUREMENTS:
    try:
        prompts = [filler_ids(4096, 100 + i) for i in range(16)]
        with ThreadPoolExecutor(16) as ex:
            res = list(ex.map(lambda p: stream(A, p, 8), prompts))
        rows = [{"client_ttft_s": ttft(r),
                 "vllm_ttft_s": (r["metrics"] or {}).get("time_to_first_token_ms", 0) / 1000,
                 "vllm_queue_s": (r["metrics"] or {}).get("queue_time_ms", 0) / 1000,
                 "metrics": r["metrics"]} for r in res]
        save("m1_ttft_vs_queue.json", rows)
        c = [r["client_ttft_s"] for r in rows]
        v = [r["vllm_ttft_s"] for r in rows]
        q = [r["vllm_queue_s"] for r in rows]
        verdict = ("includes queueing" if statistics.median(v) > 0.6 * statistics.median(c)
                   else "excludes queueing")
        note("M1 ttft", client_median=round(statistics.median(c), 2),
             vllm_median=round(statistics.median(v), 2), queue_median=round(statistics.median(q), 2),
             verdict=verdict)
    except Exception:
        note("M1 failed", error=traceback.format_exc()[-800:])
    zip_all()

# %% [markdown]
# ## Part 1.2: how much does reading a long prompt slow the answers already running?
#
# Start N requests that are producing long answers; once they are all answering, send one long new
# prompt. For each answering request, add up how much later its tokens came than its normal pace
# while the long prompt was being read. `affinity_cost` v2 assumes each one loses about the whole
# reading time (weight 1.0); `ratio` below is the measured value of that weight.

# %%
def interference_trial(n_dec, long_tokens, seed):
    decs = [filler_ids(512, seed * 1000 + i) for i in range(n_dec)]
    with ThreadPoolExecutor(n_dec + 1) as ex:
        futs = [ex.submit(stream, A, p, 2500) for p in decs]  # outlast the long read
        time.sleep(4)  # every one is answering by now (their prompts are short)
        long_r = ex.submit(stream, A, filler_ids(long_tokens, seed * 1000 + 999), 1).result()
        dec_r = [f.result() for f in futs]
    t_send, t_first = long_r["sent"], long_r["times"][0]
    extra, worst_gap, bases = [], [], []
    for r in dec_r:
        gaps = list(zip(r["times"], r["times"][1:]))
        before = [b - a for a, b in gaps if b < t_send]
        base = statistics.median(before[-50:]) if len(before) >= 5 else None
        during = [(a, b) for a, b in gaps if b > t_send and a < t_first]
        if base is None or not during:
            continue
        bases.append(base)
        extra.append(sum((b - a) - base for a, b in during))
        worst_gap.append(max(b - a for a, b in during))
    reading = t_first - t_send
    return {"answering": n_dec, "long_prompt_tokens": long_tokens, "reading_s": reading,
            "vllm_ttft_s": (long_r["metrics"] or {}).get("time_to_first_token_ms", 0) / 1000,
            "extra_per_answer_s": statistics.mean(extra) if extra else None,
            "ratio": (statistics.mean(extra) / reading) if extra and reading else None,
            "worst_gap_s": max(worst_gap) if worst_gap else None,
            "normal_gap_s": statistics.mean(bases) if bases else None,
            "measured_answers": len(extra)}


if RUN_MEASUREMENTS:
    rows = []
    try:
        for n_dec in (4, 8, 16):
            for long_tokens in (4096, 8192, 12288):
                try:
                    row = interference_trial(n_dec, long_tokens, seed=len(rows) + 1)
                except Exception:
                    row = {"answering": n_dec, "long_prompt_tokens": long_tokens,
                           "error": traceback.format_exc()[-400:]}
                rows.append(row)
                note("M2 trial", **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
                save("m2_interference.json", rows)
    except Exception:
        note("M2 failed", error=traceback.format_exc()[-800:])
    zip_all()

# %% [markdown]
# ## Part 1.3: when the small cache is full, what does vLLM throw away first?
#
# On the tight server (~40K tokens): read prompt P (8K), then K other 8K prompts, then P again.
# With 4 others the cache is just over full, so a little of P must go. If P's *end* goes first, P is
# still mostly cached (the gateway's assumption). If its *start* goes first, nothing of P is reusable.

# %%
if RUN_MEASUREMENTS:
    rows = []
    try:
        for k in (3, 4, 5, 6):
            reset_caches()
            p = filler_ids(8192, 5000 + k)
            first = stream(B, p, 1)
            for i in range(k):
                stream(B, filler_ids(8192, 6000 + 10 * k + i), 1)
            again = stream(B, p, 1)
            rows.append({"others": k, "tokens_sent_after": 8192 * k, "cached_first": cached(first),
                         "cached_again": cached(again), "ttft_again_s": ttft(again)})
            note("M3", **rows[-1])
        save("m3_eviction_order.json", rows)
        save("m3_capacity.txt", capacity(B) or "")
    except Exception:
        note("M3 failed", error=traceback.format_exc()[-800:])
    zip_all()

# %% [markdown]
# ## Part 2: experiments
#
# Both GPUs now get the tight cache. Each run: empty both caches, start the gateway with one policy,
# replay `N_SESSIONS` agent sessions at `RATE` per second in real time, stop. Results of each run go
# to `results/p7_<variant>/<time>/rep0/` (same files as the fake runs).

# %%
import yaml


def experiment_cfg(name, seed, target="gateway", gateway=None):
    return {
        "name": name, "model": MODEL, "rate": RATE, "time_scale": 1.0, "repeats": 1, "seed": seed,
        "trace": {"scale": 0.25, "max_model_len": 16384, "gap_cap_s": 30,
                  "n_sessions": N_SESSIONS, "sample_seed": 0},
        "replicas": {"urls": [A, B]}, "n_gpus": 2, "target": target,
        "gateway": {"port": GATEWAY_PORT, **(gateway or {})},
    }


RUN_TIMES: list[float] = []


def run_one(name, seed, **kw):
    est = max(RUN_TIMES) if RUN_TIMES else 45 * 60
    if time.time() - T_START + est > TIME_BUDGET_H * 3600:
        note("skipped: out of time", run=name, seed=seed)
        return
    reset_caches()
    cfg_path = OUT / f"{name}_seed{seed}.yaml"
    cfg_path.write_text(yaml.safe_dump(experiment_cfg(name, seed, **kw)))
    t0 = time.time()
    with open(OUT / f"{name}_seed{seed}.log", "w") as log:
        rc = subprocess.run([sys.executable, "-m", "experiments.run", str(cfg_path)], cwd=REPO,
                            stdout=log, stderr=subprocess.STDOUT).returncode
    RUN_TIMES.append(time.time() - t0)
    note("run done", run=name, seed=seed, ok=rc == 0, minutes=round(RUN_TIMES[-1] / 60, 1),
         tail=(OUT / f"{name}_seed{seed}.log").read_text()[-600:])
    dest = OUT / "results"
    dest.mkdir(exist_ok=True)
    for d in glob.glob(str(REPO / "results" / name / "*")):
        shutil.copytree(d, dest / name / Path(d).name, dirs_exist_ok=True)
    zip_all()


if RUN_EXPERIMENTS:
    if not SERVERS[0]["tight"]:  # Part 1 ran GPU 0 with the roomy cache
        stop_server(0)
        start_server(0, tight=True)
        note("GPU 0 restarted with the tight cache", seconds=round(wait_ready(0)),
             cache=capacity(A))
    for seed in SEEDS:
        for variant, gw in VARIANTS.items():
            run_one(f"p7_{variant}", seed, gateway=gw)

# %% [markdown]
# ## Part 2b (optional): SGLang's router for comparison (E7)

# %%
if RUN_EXPERIMENTS and RUN_ROUTERS:
    rc, out = sh("pip install -q sglang-router 2>&1 | tail -3", timeout=900)
    note("install sglang-router", ok=rc == 0)
    router = subprocess.Popen(
        f"{sys.executable} -m sglang_router.launch_router --worker-urls {A} {B} "
        f"--policy cache_aware --port 30000",
        shell=True, stdout=open(OUT / "sglang_router.log", "w"), stderr=subprocess.STDOUT,
        start_new_session=True)
    time.sleep(20)
    try:
        for seed in SEEDS:
            run_one("p7_sglang_cache_aware", seed, target="http://localhost:30000")
    finally:
        os.killpg(router.pid, 15)

# %% [markdown]
# ## Summary

# %%
rows = []
for f in sorted(glob.glob(str(OUT / "results" / "*" / "*" / "rep0" / "summary.json"))):
    s = json.loads(Path(f).read_text())
    rows.append({"run": Path(f).parts[-4], "seed": s.get("seed"),
                 "jct_p50": s["jct_s"]["p50"], "jct_p95": s["jct_s"]["p95"],
                 "ttft_later_p50": s["ttft_later_s"]["p50"], "hit": s.get("vllm_hit_rate"),
                 "moves": s.get("turn_move_rate"), "errors": s.get("turn_errors")})
if rows:
    import pandas as pd

    table = pd.DataFrame(rows).sort_values(["seed", "run"])
    print(table.round(3).to_string(index=False))
    save("summary_table.txt", table.round(3).to_string(index=False))
for g in list(SERVERS):
    stop_server(g)
note("finished", hours=round((time.time() - T_START) / 3600, 2))
zip_all()
print("\nDownload /kaggle/working/phase7.zip (Output tab, or the file browser on the right).")
