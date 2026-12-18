#!/usr/bin/env bash
# Start, check or stop one vLLM server per GPU, with the flags the gateway relies on.
#
#   scripts/vllm_servers.sh start                 # every GPU nvidia-smi sees, ports 8000, 8001, ...
#   GPUS=0,1 KV_BYTES=1150000000 scripts/vllm_servers.sh start   # 2 GPUs, small ("tight") cache
#   scripts/vllm_servers.sh status
#   scripts/vllm_servers.sh stop
#
# Settings (environment variables):
#   VLLM        the vllm command, e.g. /opt/vllm-env/bin/vllm  (vllm on PATH)
#   MODEL       model to serve                     (Qwen/Qwen2.5-1.5B-Instruct, as in all results)
#   GPUS        comma-separated GPU ids            (all GPUs)
#   BASE_PORT   port of the first server; +1 each  (8000)
#   KV_BYTES    fixed KV-cache size in bytes; empty = use GPU_UTIL of the card
#               1150000000 gives ~40K tokens for the 1.5B model: the cache-pressure setting
#   GPU_UTIL    --gpu-memory-utilization when KV_BYTES is empty   (0.85)
#   MAX_LEN     --max-model-len                    (16384)
#   DEV_MODE    1 = enable /reset_prefix_cache, which the experiment runner uses to start every
#               repeat from an empty cache. Testing only: do not expose such a server publicly. (1)
#   LOG_DIR     where logs and pid files go        (logs/)
#   EXTRA_ARGS  more `vllm serve` flags. One GPU per server only: for tensor parallelism
#               (several GPUs per server) start the servers by hand with the same flags.
#
# Why these flags (docs/running-on-your-gpus.md):
#   --enable-prefix-caching           the cache the whole gateway is about
#   --max-num-batched-tokens 512      chunked prefill size the cost model was fitted with
#   --enable-prompt-tokens-details    usage.cached_tokens: how the gateway learns hits/evictions
#   --enable-per-request-metrics      time_to_first_token_ms: how it learns reading speed
#   --kv-cache-metrics                cache_config_info on /metrics: capacity for eviction guesses
set -euo pipefail
cd "$(dirname "$0")/.."

VLLM=${VLLM:-vllm}
MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
BASE_PORT=${BASE_PORT:-8000}
KV_BYTES=${KV_BYTES:-}
GPU_UTIL=${GPU_UTIL:-0.85}
MAX_LEN=${MAX_LEN:-16384}
DEV_MODE=${DEV_MODE:-1}
LOG_DIR=${LOG_DIR:-logs}
EXTRA_ARGS=${EXTRA_ARGS:-}
if [[ -z "${GPUS:-}" ]]; then
  GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)
fi
IFS=, read -r -a gpu_list <<< "$GPUS"
mkdir -p "$LOG_DIR"

urls() {
  local i=0
  for _ in "${gpu_list[@]}"; do echo "http://localhost:$((BASE_PORT + i))"; i=$((i + 1)); done
}

start() {
  local i=0
  for gpu in "${gpu_list[@]}"; do
    local port=$((BASE_PORT + i)) log="$LOG_DIR/vllm_gpu${gpu}.log"
    local mem=(--gpu-memory-utilization "$GPU_UTIL")
    [[ -n "$KV_BYTES" ]] && mem=(--kv-cache-memory-bytes "$KV_BYTES")
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$gpu VLLM_SERVER_DEV_MODE=$DEV_MODE nohup "$VLLM" serve "$MODEL" \
      --port "$port" --dtype auto --max-model-len "$MAX_LEN" "${mem[@]}" \
      --enable-prefix-caching --max-num-batched-tokens 512 \
      --enable-prompt-tokens-details --enable-per-request-metrics --kv-cache-metrics \
      $EXTRA_ARGS > "$log" 2>&1 &
    echo $! > "$LOG_DIR/vllm_gpu${gpu}.pid"
    echo "GPU $gpu -> port $port (log $log)"
    i=$((i + 1))
  done
  echo "waiting for the servers to load (a few minutes the first time)..."
  for url in $(urls); do
    for _ in $(seq 1 300); do
      curl -sf "$url/health" > /dev/null && break
      sleep 3
    done
    curl -sf "$url/health" > /dev/null || { echo "$url did not start; see $LOG_DIR/"; exit 1; }
    cap=$(curl -s "$url/metrics" | grep -o 'kv_cache_size_tokens="[0-9]*"' | head -1)
    echo "ready: $url  $cap"
  done
  echo
  echo "Replica URLs for the gateway / experiment config:"
  urls | sed 's/^/  - /'
}

status() {
  for url in $(urls); do
    if curl -sf "$url/health" > /dev/null; then echo "up    $url"; else echo "down  $url"; fi
  done
}

stop() {
  for gpu in "${gpu_list[@]}"; do
    local pidf="$LOG_DIR/vllm_gpu${gpu}.pid"
    [[ -f "$pidf" ]] || continue
    kill "$(cat "$pidf")" 2> /dev/null && echo "stopped GPU $gpu" || true
    rm -f "$pidf"
  done
}

case "${1:-}" in
  start) start ;;
  status) status ;;
  stop) stop ;;
  urls) urls ;;
  *) echo "usage: $0 start|status|stop|urls" >&2; exit 2 ;;
esac
