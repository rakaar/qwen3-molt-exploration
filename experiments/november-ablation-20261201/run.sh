#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
py=/opt/conda/bin/python
"$py" -u fetch_model.py > download.log 2>&1 &
download_pid=$!
if ! command -v gcc >/dev/null; then
  (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gcc libc6-dev) > compiler.log 2>&1 &
  gcc_pid=$!
fi
"$py" -m pip install --disable-pip-version-check --no-cache-dir transformers==4.57.6 > deps.log 2>&1
wait "$download_pid"
if [[ -n "${gcc_pid:-}" ]]; then wait "$gcc_pid"; fi
"$py" -u measure.py
sha256sum ablation.json native-reference.json model-verified.json measure.py run.sh L29-T2375.npz fetch_model.py expected-base-verification.json > SHA256SUMS
