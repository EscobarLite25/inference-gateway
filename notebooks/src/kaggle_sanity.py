# %% [markdown]
# # Phase 1.5: vLLM sanity check on a Kaggle T4
#
# Settings: **Accelerator = GPU T4 x2**, **Internet = On**. Then *Run all*. Takes about 30-40 minutes,
# most of it installing vLLM.
#
# What it records, so the fake replica and the gateway match the real thing:
# 1. Which planned `vllm serve` flags exist in the pinned version.
# 2. A real `/metrics` page, `/v1/models`, `/tokenize` and chat responses (streamed and not).
# 3. T4 speeds: prompt reading (prefill), cache-hit speedup, decode speed at several batch sizes.
# 4. Whether the "tight" cache setting starts (`--kv-cache-memory-bytes` + `--max-model-len 16384`).
# 5. Whether SGLang's router and vLLM Router install and route to vLLM (needed for E7).
#
# Nothing fails the whole run: every check records its outcome. At the end everything is zipped to
# `/kaggle/working/sanity.zip`. **Download that file and give it to Claude.**

# %%
VLLM_VERSION = "0.35.0"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT = "/kaggle/working/sanity"
PORT_A, PORT_B = 8000, 8001  # GPU 0: normal server; GPU 1: tight-cache server
TIGHT_KV_BYTES = 1_150_000_000  # about 40K tokens for the 1.5B model, the doc's "tight" capacity

import json, os, subprocess, sys, time, traceback
from pathlib import Path

Path(OUT).mkdir(parents=True, exist_ok=True)
RESULTS: dict = {"vllm_version_requested": VLLM_VERSION, "model": MODEL, "checks": {}}


def record(name, ok, detail=None):
    RESULTS["checks"][name] = {"ok": bool(ok), "detail": detail}
    print(("OK   " if ok else "FAIL ") + name + (f": {detail}" if detail is not None else ""))


def save(name, data):
    p = Path(OUT) / name
    p.write_text(data if isinstance(data, str) else json.dumps(data, indent=2, default=str))
    return p


def sh(cmd, timeout=None):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


print(sh("nvidia-smi")[1])
save("nvidia-smi.txt", sh("nvidia-smi")[1])

# %% [markdown]
# ## 1. Install vLLM (5-10 minutes)

# %%
t0 = time.time()
rc, log = sh(f"pip install -q vllm=={VLLM_VERSION} 2>&1 | tail -20", timeout=1800)
save("pip_install_vllm.txt", log)
record("install_vllm", rc == 0, f"{time.time() - t0:.0f}s")
rc, freeze = sh("pip freeze | grep -i -E '^(vllm|torch|transformers|xformers|flashinfer)'")
save("pip_freeze_key.txt", freeze)
print(freeze)

# %% [markdown]
# ## 2. Which planned flags exist

# %%
rc, help_text = sh("vllm serve --help=all", timeout=300)
if rc != 0 or "--max-model-len" not in help_text:
    rc, help_text = sh("vllm serve --help", timeout=300)
save("vllm_serve_help.txt", help_text)

PLANNED_FLAGS = [
    "--enable-prefix-caching", "--enable-chunked-prefill", "--max-num-batched-tokens",
    "--max-model-len", "--gpu-memory-utilization", "--kv-cache-memory-bytes", "--block-size",
    "--enable-prompt-tokens-details", "--enable-per-request-metrics", "--kv-cache-metrics",
    "--kv-cache-metrics-sample", "--max-num-seqs", "--dtype", "--enable-lora", "--max-loras",
]
flags_found = {f: (f in help_text) for f in PLANNED_FLAGS}
RESULTS["flags"] = flags_found
for f, ok in flags_found.items():
    record(f"flag {f}", ok)

# %% [markdown]
# ## 3. Start two servers: normal on GPU 0, tight cache on GPU 1

# %%
import requests


def build_cmd(port, extra):
    base = [
        "vllm", "serve", MODEL, "--port", str(port), "--dtype", "half",
        "--enable-prefix-caching", "--max-num-batched-tokens", "512",
    ]
    wanted = ["--enable-prompt-tokens-details", "--enable-per-request-metrics", "--kv-cache-metrics"]
    base += [f for f in wanted if flags_found.get(f)]
    return base + extra


def start(port, gpu, extra, logname):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    cmd = build_cmd(port, extra)
    save(f"{logname}.cmd.txt", " ".join(cmd))
    return subprocess.Popen(cmd, env=env, stdout=open(f"{OUT}/{logname}.log", "w"), stderr=subprocess.STDOUT)


def wait_ready(port, proc, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False, f"exited with {proc.returncode}"
        try:
            if requests.get(f"http://localhost:{port}/health", timeout=2).status_code == 200:
                return True, f"{time.time() - t0:.0f}s"
        except requests.RequestException:
            pass
        time.sleep(3)
    return False, "timeout"


proc_a = start(PORT_A, 0, ["--gpu-memory-utilization", "0.85", "--max-model-len", "16384"], "server_a")
tight = ["--max-model-len", "16384"]
tight += (["--kv-cache-memory-bytes", str(TIGHT_KV_BYTES)] if flags_found.get("--kv-cache-memory-bytes")
          else ["--gpu-memory-utilization", "0.30"])
proc_b = start(PORT_B, 1, tight, "server_b_tight")

ok_a, why_a = wait_ready(PORT_A, proc_a)
record("server_a_starts", ok_a, why_a)
ok_b, why_b = wait_ready(PORT_B, proc_b)
record("server_b_tight_starts", ok_b, why_b)
for name in ("server_a", "server_b_tight"):
    rc, lines = sh(f"grep -i -E 'KV cache|concurrency|block|num_gpu_blocks|tokens' {OUT}/{name}.log | head -20")
    print(f"--- {name} ---\n{lines}")

# %% [markdown]
# ## 4. Real endpoints: /v1/models, /metrics, /tokenize

# %%
A = f"http://localhost:{PORT_A}"
models = requests.get(f"{A}/v1/models").json()
save("v1_models.json", models)
record("v1_models_has_max_model_len", "max_model_len" in json.dumps(models), models["data"][0].get("max_model_len"))

metrics_text = requests.get(f"{A}/metrics").text
save("metrics_idle.txt", metrics_text)
EXPECTED_METRICS = [
    "vllm:kv_cache_usage_perc", "vllm:num_requests_running", "vllm:num_requests_waiting",
    "vllm:num_preemptions", "vllm:prefix_cache_queries", "vllm:prefix_cache_hits",
    "vllm:cache_config_info", "vllm:request_prefill_kv_computed_tokens",
    "vllm:request_prefill_time_seconds", "vllm:kv_block_idle_before_evict_seconds",
    "vllm:lora_requests_info", "vllm:time_to_first_token_seconds",
]
for m in EXPECTED_METRICS:
    record(f"metric {m}", m in metrics_text)
block_line = next((ln for ln in metrics_text.splitlines() if ln.startswith("vllm:cache_config_info")), "")
record("cache_config_info_line", bool(block_line), block_line[:400])

msgs = [{"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Say hello."}]
tok_chat = requests.post(f"{A}/tokenize", json={"model": MODEL, "messages": msgs}).json()
tok_plain = requests.post(f"{A}/tokenize", json={"model": MODEL, "prompt": "Say hello."}).json()
save("tokenize_chat.json", tok_chat)
save("tokenize_plain.json", tok_plain)
record("tokenize_chat_works", "tokens" in tok_chat, {k: v for k, v in tok_chat.items() if k != "tokens"})

# does the HF chat template give the same tokens? (the fake replica relies on this)
try:
    from transformers import AutoTokenizer
    hf = AutoTokenizer.from_pretrained(MODEL)
    # tokenize=False then encode: with tokenize=True, transformers 5 returns a BatchEncoding
    text = hf.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    hf_ids = hf(text, add_special_tokens=False)["input_ids"]
    record("hf_template_matches_vllm_tokenize", list(hf_ids) == tok_chat.get("tokens"),
           {"hf_len": len(hf_ids), "vllm_len": len(tok_chat.get("tokens", []))})
except Exception as e:
    record("hf_template_matches_vllm_tokenize", False, repr(e))

# %% [markdown]
# ## 5. Response formats: usage, cached_tokens, per-request timings, streaming

# %%
import random

random.seed(0)


def filler_ids(n, seed):
    rnd = random.Random(seed)
    return [rnd.randint(1000, 30000) for _ in range(n)]


long_msgs = [{"role": "user", "content": "lorem " * 3000 + "\nSummarize in one word."}]
body = {"model": MODEL, "messages": long_msgs, "max_tokens": 16, "ignore_eos": True}
r1 = requests.post(f"{A}/v1/chat/completions", json=body).json()
r2 = requests.post(f"{A}/v1/chat/completions", json=body).json()  # same prompt: should hit cache
save("chat_response_cold.json", r1)
save("chat_response_warm.json", r2)
u1, u2 = r1.get("usage", {}), r2.get("usage", {})
record("usage_has_prompt_tokens_details", "prompt_tokens_details" in u2, u2)
record("warm_request_reports_cached_tokens",
       ((u2.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) > 0,
       {"cold": u1.get("prompt_tokens_details"), "warm": u2.get("prompt_tokens_details")})
top_keys = sorted(set(r2) - {"choices", "usage"})
record("per_request_metrics_fields", True, {"top_level_keys": top_keys,
                                            "usage_keys": sorted(u2)})

stream_body = dict(body, stream=True, stream_options={"include_usage": True})
with requests.post(f"{A}/v1/chat/completions", json=stream_body, stream=True) as resp:
    sse = [ln.decode() for ln in resp.iter_lines() if ln]
save("chat_stream_sse.txt", "\n".join(sse))
record("stream_has_usage_chunk", any('"usage"' in ln and '"prompt_tokens"' in ln for ln in sse), sse[-2:])

comp = requests.post(f"{A}/v1/completions", json={"model": MODEL, "prompt": filler_ids(64, 1),
                                                   "max_tokens": 4, "ignore_eos": True}).json()
save("completions_token_ids_response.json", comp)
record("completions_accepts_token_ids", "choices" in comp, comp.get("usage"))

# %% [markdown]
# ## 6. T4 speeds: prefill, cache hit, decode by batch size

# %%
import csv
from concurrent.futures import ThreadPoolExecutor


def timed_completion(base, prompt_ids, max_tokens):
    """Stream one completion; return (ttft_s, total_s, n_chunks, usage)."""
    t0 = time.perf_counter()
    ttft, n, usage = None, 0, None
    payload = {"model": MODEL, "prompt": prompt_ids, "max_tokens": max_tokens, "ignore_eos": True,
               "stream": True, "stream_options": {"include_usage": True}}
    with requests.post(f"{base}/v1/completions", json=payload, stream=True) as resp:
        for ln in resp.iter_lines():
            if not ln or not ln.startswith(b"data: ") or ln == b"data: [DONE]":
                continue
            d = json.loads(ln[6:])
            if d.get("usage"):
                usage = d["usage"]
            if d.get("choices") and d["choices"][0].get("text"):
                n += 1
                if ttft is None:
                    ttft = time.perf_counter() - t0
    return ttft, time.perf_counter() - t0, n, usage


rows = []
timed_completion(A, filler_ids(256, 999), 4)  # warm-up
# prefill: unique prompts (cold), then the same prompt again (warm)
for n_tok in (512, 1024, 2048, 4096, 8192, 12288):
    ids = filler_ids(n_tok, 10_000 + n_tok)
    cold = timed_completion(A, ids, 1)
    warm = timed_completion(A, ids, 1)
    rows.append({"kind": "prefill", "prompt_tokens": n_tok, "batch": 1,
                 "cold_ttft_s": cold[0], "warm_ttft_s": warm[0],
                 "cold_prefill_tok_per_s": n_tok / cold[0] if cold[0] else None,
                 "warm_cached_tokens": ((warm[3] or {}).get("prompt_tokens_details") or {}).get("cached_tokens")})
    print(rows[-1])

# decode: N concurrent requests, 1K-token unique prompts, 128 output tokens each
for batch in (1, 4, 8, 16, 32, 64):
    prompts = [filler_ids(1024, 50_000 + batch * 100 + i) for i in range(batch)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(batch) as ex:
        res = list(ex.map(lambda p: timed_completion(A, p, 128), prompts))
    wall = time.perf_counter() - t0
    per_tok = [(tot - ttft) / max(n - 1, 1) for ttft, tot, n, _ in res if ttft]
    rows.append({"kind": "decode", "prompt_tokens": 1024, "batch": batch, "wall_s": wall,
                 "mean_inter_token_s": sum(per_tok) / len(per_tok),
                 "throughput_tok_per_s": batch * 128 / wall,
                 "mean_ttft_s": sum(r[0] for r in res) / batch})
    print(rows[-1])

keys = sorted({k for r in rows for k in r})
with open(f"{OUT}/t4_speeds.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
save("metrics_after_load.txt", requests.get(f"{A}/metrics").text)
record("speed_measurements", True, f"{len(rows)} rows in t4_speeds.csv")

# %% [markdown]
# ## 7. Tight-cache server: evictions under pressure

# %%
if ok_b:
    B = f"http://localhost:{PORT_B}"
    # 8 "sessions" of 8K tokens each = 64K tokens, more than a ~40K cache: early ones get evicted
    sess = [filler_ids(8192, 70_000 + i) for i in range(8)]
    first = [timed_completion(B, s, 1) for s in sess]
    again = [timed_completion(B, s, 1) for s in sess]
    tight_rows = [{"session": i, "ttft_first_s": f[0], "ttft_again_s": a[0],
                   "cached_again": ((a[3] or {}).get("prompt_tokens_details") or {}).get("cached_tokens")}
                  for i, (f, a) in enumerate(zip(first, again))]
    save("tight_cache_evictions.json", tight_rows)
    save("metrics_tight_after.txt", requests.get(f"{B}/metrics").text)
    for r in tight_rows:
        print(r)
    record("tight_cache_shows_evictions", any((r["cached_again"] or 0) < 8000 for r in tight_rows))
else:
    record("tight_cache_shows_evictions", False, "server B did not start")

# %% [markdown]
# ## 8. E7 routers: do they install and route to vLLM?

# %%
def try_router(name, pip_names, launch_cmds, port):
    installed = None
    for pkg in pip_names:
        rc, log = sh(f"pip install -q {pkg} 2>&1 | tail -5", timeout=900)
        save(f"pip_{pkg.replace('/', '_')}.txt", log)
        if rc == 0:
            installed = pkg
            break
    if not installed:
        record(f"{name}_install", False, pip_names)
        return
    record(f"{name}_install", True, installed)
    for cmd in launch_cmds:
        # own process group, so stopping it also stops the router (not just the shell)
        proc = subprocess.Popen(cmd, shell=True, stdout=open(f"{OUT}/{name}.log", "w"),
                                stderr=subprocess.STDOUT, start_new_session=True)
        time.sleep(20)
        try:
            r = requests.post(f"http://localhost:{port}/v1/chat/completions",
                              json={"model": MODEL, "messages": msgs, "max_tokens": 8},
                              headers={"X-Session-ID": "test"}, timeout=60)
            okr = r.status_code == 200
            record(f"{name}_routes", okr, {"cmd": cmd, "status": r.status_code, "body": r.text[:300]})
        except Exception as e:
            okr = False
            record(f"{name}_routes", False, {"cmd": cmd, "error": repr(e)})
        os.killpg(proc.pid, 15)
        proc.wait(timeout=30)
        if okr:
            return


try:
    try_router(
        "sglang_router",
        ["sglang-router", "sgl-model-gateway"],
        [f"python -m sglang_router.launch_router --worker-urls {A} --policy cache_aware --port 30000",
         f"sgl-model-gateway --worker-urls {A} --policy cache_aware --port 30000"],
        30000,
    )
except Exception:
    record("sglang_router_routes", False, traceback.format_exc()[-500:])

try:
    try_router(
        "vllm_router",
        ["vllm-router"],
        # vllm-router is a fork of SGLang's router: both default to Prometheus port 29000
        [f"vllm-router --worker-urls {A} --policy consistent_hash --port 30001 --prometheus-port 29001",
         f"vllm-router --worker-urls {A} --policy consistent_hash --port 30001",
         f"python -m vllm_router.launch_router --worker-urls {A} --policy consistent_hash --port 30001"],
        30001,
    )
except Exception:
    record("vllm_router_routes", False, traceback.format_exc()[-500:])

# %% [markdown]
# ## 9. Save everything

# %%
for p in (proc_a, proc_b):
    p.terminate()
save("results.json", RESULTS)
n_ok = sum(c["ok"] for c in RESULTS["checks"].values())
print(f"\n{n_ok}/{len(RESULTS['checks'])} checks OK")
for k, c in RESULTS["checks"].items():
    if not c["ok"]:
        print("FAIL", k, c["detail"])
sh(f"cd /kaggle/working && zip -qr sanity.zip sanity")
print("\nDownload /kaggle/working/sanity.zip (Output tab, or the file browser on the right).")
