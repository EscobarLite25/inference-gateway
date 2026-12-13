#!/usr/bin/env bash
# Package the committed code + traces for Kaggle: dist/agent-gateway-src.zip.
# Upload it as a Kaggle dataset and add that dataset to notebooks/kaggle_phase7.ipynb.
# Only committed files go in (results/ left out), so the run matches a known commit.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
commit=$(git rev-parse --short HEAD)
tmp=$(mktemp -d)
git archive --format=tar HEAD -- . ':!results' | tar -x -C "$tmp"
echo "$commit" > "$tmp/BUNDLE_COMMIT"
rm -f dist/agent-gateway-src.zip
(cd "$tmp" && zip -qr - .) > dist/agent-gateway-src.zip
rm -rf "$tmp"
if ! git diff --quiet HEAD -- gateway replay experiments fakevllm; then
  echo "note: uncommitted code changes are NOT in the bundle" >&2
fi
echo "dist/agent-gateway-src.zip ($(du -h dist/agent-gateway-src.zip | cut -f1), commit $commit)"
