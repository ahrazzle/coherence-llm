#!/usr/bin/env bash
# One-command Colab Ultra GPU runner for coherence-llm v0.3.0 qualification.
#
# Usage:
#   ./gates/run_qualify_v0_3_0_colab.sh            # auto-picks G4 -> A100 -> H100 -> L4
#   ./gates/run_qualify_v0_3_0_colab.sh G4         # force a specific GPU
#   ./gates/run_qualify_v0_3_0_colab.sh L4
#
# Safety guarantees:
#   - Always downloads /content/v0_3_0_package_qualification_gpu.json before teardown
#   - Always terminates the Colab session on exit, error, or Ctrl-C
#   - Confirms 0 active sessions and 0.00/hr usage at the end

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COLAB="${COLAB_BIN:-$HOME/.local/bin/colab}"
SESSION="${COLAB_SESSION:-qual-v030}"
REQUESTED_GPU="${1:-}"
OUT_LOCAL="$REPO_ROOT/results/v0_3_0_package_qualification_gpu.json"
REMOTE_JSON="/content/v0_3_0_package_qualification_gpu.json"

TMP_DIR="$(mktemp -d)"
PKG_TAR="$TMP_DIR/coherence_llm_pkg.tar.gz"
SETUP_PY="$TMP_DIR/setup_pkg.py"
PROVISIONED=0

cleanup() {
  local exit_code=$?
  echo ""
  echo "[qualify] Running cleanup (exit_code=${exit_code})..."
  if [[ "$PROVISIONED" -eq 1 ]]; then
    echo "[qualify] Downloading partial or final receipt from ${SESSION}..."
    mkdir -p "$(dirname "$OUT_LOCAL")"
    "$COLAB" --auth=adc download -s "$SESSION" "$REMOTE_JSON" "$OUT_LOCAL" || \
      echo "[qualify] Note: receipt not yet present on remote VM."
    echo "[qualify] Stopping Colab session '${SESSION}'..."
    "$COLAB" --auth=adc stop -s "$SESSION" || true
    "$COLAB" --auth=adc sessions || true
    "$COLAB" --auth=adc usage || true
  fi
  rm -rf "$TMP_DIR"
  exit "$exit_code"
}
trap cleanup EXIT INT TERM

if [[ ! -x "$COLAB" ]]; then
  echo "ERROR: colab CLI not found at $COLAB" >&2
  exit 1
fi

echo "[qualify] Packaging coherence-llm from $REPO_ROOT ..."
tar --exclude='.venv' --exclude='.git' --exclude='__pycache__' \
    --exclude='target' --exclude='*.pyc' \
    -czf "$PKG_TAR" -C "$REPO_ROOT" .

cat > "$SETUP_PY" <<'EOF'
import importlib, importlib.util, os, subprocess, sys, torch

subprocess.check_call(["rm", "-rf", "/content/coherence-llm"])
subprocess.check_call(["mkdir", "-p", "/content/coherence-llm"])
subprocess.check_call(["tar", "-xzf", "/content/coherence_llm_pkg.tar.gz", "-C", "/content/coherence-llm"])

# Ensure required runtime dependencies & Transformers CacheLayerMixin / Qwen3 support
missing = [pkg for pkg in ("datasets", "yaml", "accelerate") if importlib.util.find_spec(pkg) is None]
if missing:
    pip_names = ["pyyaml" if p == "yaml" else p for p in missing]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pip_names])

need_tf_upgrade = False
try:
    from transformers.cache_utils import CacheLayerMixin  # noqa: F401
    from transformers.models.qwen3 import Qwen3ForCausalLM  # noqa: F401
except Exception:
    need_tf_upgrade = True

if need_tf_upgrade:
    print("Upgrading transformers for CacheLayerMixin + Qwen3 support...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "transformers>=4.56.0"])
    print("NEED_KERNEL_RESTART", flush=True)

# Non-editable install + live-kernel sys.path & cache refresh (avoids .pth reload miss in IPython)
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", "/content/coherence-llm"
])
if "/content/coherence-llm" not in sys.path:
    sys.path.insert(0, "/content/coherence-llm")
importlib.invalidate_caches()

import coherence_llm
import transformers
name = torch.cuda.get_device_name(0)
vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(
    f"SETUP_OK coherence_llm={coherence_llm.__version__} transformers={transformers.__version__} "
    f"torch={torch.__version__} gpu={name} ({vram:.1f} GiB)",
    flush=True,
)
EOF

if [[ -n "$REQUESTED_GPU" ]]; then
  GPU_LIST=("$REQUESTED_GPU")
else
  GPU_LIST=("G4" "A100" "H100" "L4")
fi

for gpu in "${GPU_LIST[@]}"; do
  echo "[qualify] Attempting to provision Colab session '${SESSION}' with GPU=${gpu}..."
  if "$COLAB" --auth=adc new -s "$SESSION" --gpu "$gpu"; then
    PROVISIONED=1
    echo "[qualify] Provisioned '${SESSION}' on ${gpu}."
    break
  else
    echo "[qualify] ${gpu} unavailable; trying next..."
  fi
done

if [[ "$PROVISIONED" -ne 1 ]]; then
  echo "ERROR: Could not provision any requested GPU (${GPU_LIST[*]})." >&2
  exit 1
fi

echo "[qualify] Uploading package tarball..."
"$COLAB" --auth=adc upload -s "$SESSION" "$PKG_TAR" /content/coherence_llm_pkg.tar.gz

echo "[qualify] Installing coherence-llm on remote GPU..."
SETUP_LOG="$TMP_DIR/setup.log"
"$COLAB" --auth=adc exec -s "$SESSION" -f "$SETUP_PY" --timeout 0 | tee "$SETUP_LOG"
if ! grep -q "SETUP_OK" "$SETUP_LOG"; then
  echo "ERROR: Remote setup failed (did not print SETUP_OK). Aborting before suite." >&2
  exit 1
fi

if grep -q "NEED_KERNEL_RESTART" "$SETUP_LOG"; then
  echo "[qualify] Restarting remote kernel to load upgraded transformers cleanly..."
  "$COLAB" --auth=adc restart-kernel -s "$SESSION"
  sleep 4
fi

echo "[qualify] Running full 8B BF16 qualification suite (gates/qualify_v0_3_0_gpu.py)..."
RUN_LOG="$TMP_DIR/run.log"
"$COLAB" --auth=adc exec -s "$SESSION" -f "$REPO_ROOT/gates/qualify_v0_3_0_gpu.py" --timeout 0 | tee "$RUN_LOG"
if ! grep -q "ALL SUITES COMPLETE" "$RUN_LOG"; then
  echo "WARNING: Remote qualification did not print ALL SUITES COMPLETE; check output above." >&2
  exit 1
fi

echo "[qualify] Qualification completed! Receipt will be saved to: $OUT_LOCAL"
