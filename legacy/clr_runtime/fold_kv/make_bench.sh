#!/usr/bin/env bash
# Run the folding-KV runtime benchmark (latency + quality vs context length).
# Usage: bash clr_runtime/fold_kv/make_bench.sh [--quick]
set -euo pipefail
cd "$(dirname "$0")/../.."          # repo root: .../coherence-lattice-compression
PY=../.venv/bin/python
mkdir -p out
exec "$PY" -m clr_runtime.fold_kv.bench --out out/fold_runtime_bench.json "$@"
