#!/usr/bin/env bash
# Downloads the LMCache agentic traces dataset (CC-BY-4.0, ~2.4 GB of parquet).
# https://huggingface.co/datasets/sammshen/lmcache-agentic-traces
set -euo pipefail

REPO="sammshen/lmcache-agentic-traces"
DEST="$(cd "$(dirname "$0")/.." && pwd)/data/raw/lmcache-agentic-traces"
BASE="https://huggingface.co/datasets/${REPO}/resolve/main"

mkdir -p "${DEST}/data"
curl -sL --retry 3 -o "${DEST}/README.md" "${BASE}/README.md"
for i in 0 1 2 3 4; do
  f="data/train-0000${i}-of-00005.parquet"
  if [[ -s "${DEST}/${f}" ]]; then
    echo "have ${f}"
  else
    echo "fetching ${f}"
    curl -sL --retry 3 -o "${DEST}/${f}" "${BASE}/${f}"
  fi
done
ls -la "${DEST}/data"
