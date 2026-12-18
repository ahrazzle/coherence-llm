# Reproducing the Living FoldKV Cold-Memory Radar Study

This study tests whether a self-adjusting cold-memory index lets frozen language models find and use archived facts on their own after eliminating the fixed recency shortcut and removing all external reminders. You can verify every checksum, statistical test, and confirmatory verdict offline without loading any model weights, or replay the full 3-model inference from the locked pre-run commit.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** Run all commands from the audit repository root.

### 1. Fast Offline Verification (Zero Model Weights Required)

Checks every SHA-256 sidecar, verifies the locked source bundle digest, and recomputes `summary.json` and all 46 Holm-adjusted contrasts from the raw per-history receipts under both normal (`-B`) and optimized (`-B -O`) Python. Because `--replay` is omitted in offline mode, the recomputed summary sets `replay_verified_byte_exact: false` while matching every other field of committed [evidence/summary.json](evidence/summary.json) (which was generated with `--replay` against the Pass-2 `-O` outputs in Section 3):

```bash
set -eu
(cd living_radar/evidence && shasum -a 256 -c *.sha256)
git archive cd834b27530e89c6052178335a22638d5882cdd1 living_radar | shasum -a 256
# Expected: dabd87e7aa785e2f2b1f21aec9c7185f8e600a934f93cedf7b9aaba4b8d3e4f7

PYTHONDONTWRITEBYTECODE=1 python3 -B living_radar/score.py living_radar/evidence --save /tmp/living_radar_offline_b.json
PYTHONDONTWRITEBYTECODE=1 python3 -B -O living_radar/score.py living_radar/evidence --save /tmp/living_radar_offline_bo.json
cmp /tmp/living_radar_offline_b.json /tmp/living_radar_offline_bo.json
python3 -B -c '
import json
a = json.load(open("living_radar/evidence/summary.json"))
b = json.load(open("/tmp/living_radar_offline_b.json"))
if not (a.pop("replay_verified_byte_exact") is True and b.pop("replay_verified_byte_exact") is False and a == b):
    raise SystemExit("offline summary mismatch")
print("OFFLINE_SUMMARY_MATCH=OK")
'
```

### 2. Unit & Parity Test Suite (Requires Pinned Local Inputs)

Requires the pinned Python environment (`torch`, `transformers`), the pinned `coherence-llm@c365f413f` export in `.local/llm`, and offline model files in `.local/bridge/models/{135,360}` (matching [bridge/MODELS.sha256](../bridge/MODELS.sha256)) and `.local/donors/qwen` (matching [donors/models.json](../donors/models.json)).

```bash
set -eu
PYTHONDONTWRITEBYTECODE=1 python3 -B living_radar/test_living_radar.py
PYTHONDONTWRITEBYTECODE=1 python3 -B -O living_radar/test_living_radar.py
```

### 3. Full Confirmatory Inference & Byte-Exact Replay from Pre-Run Lock

`run.py` refuses to execute on a dirty Git tree and writes files exclusively (`xb`) to fresh directories. Use a clean detached checkout at the pre-run lock commit `cd834b27530e89c6052178335a22638d5882cdd1` (keeping `.local/` available in that worktree), run both normal (`-B`) and optimized (`-B -O`) passes into fresh `.local/living_radar/` folders, then score and compare against the committed receipts:

```bash
set -eu
release=$(git rev-parse HEAD)
git switch --detach cd834b27530e89c6052178335a22638d5882cdd1
git archive HEAD living_radar | shasum -a 256

# Pass 1 (normal Python)
PYTHONDONTWRITEBYTECODE=1 python3 -B -u living_radar/run.py .local/living_radar/repro_main --models smol135 smol360 qwen05

# Pass 2 (optimized Python -O)
PYTHONDONTWRITEBYTECODE=1 python3 -B -O -u living_radar/run.py .local/living_radar/repro_opt --models smol135 smol360 qwen05

git switch --detach "$release"

# Verify byte-exact replay between Pass 1, Pass 2, and committed receipts
PYTHONDONTWRITEBYTECODE=1 python3 -B living_radar/score.py .local/living_radar/repro_main --replay .local/living_radar/repro_opt
PYTHONDONTWRITEBYTECODE=1 python3 -B -O living_radar/score.py living_radar/evidence --replay .local/living_radar/repro_opt
```

CPU kernel, BLAS, or library version differences across hardware may affect floating-point bitwise replay, though all six deterministic receipts matched byte-for-byte across Pass 1 (`-B`) and Pass 2 (`-B -O`) on Apple Silicon CPU (`torch` deterministic mode, 4 threads, interop 1).

### 4. Reading the Evidence Files

* `evidence/smol135.json`, `evidence/smol360.json`, `evidence/qwen05.json`: Complete raw per-history records (`128` histories = `64` counterfactual pairs × `12` arms per model), including pre-run lock digests, verified model file SHA-256 maps, EOS IDs, per-history block/offset placement, full 3-token greedy IDs and pre-EOS decoded text, target NLL, `val_blk` and `name_blk` unfold hit rates, actual post-softmax answer attention mass, living coupling telemetry (`top1_blk`, `top2_blks`, `pr_k_trace`, `mean_abs_dk`, `max_abs_dk`, `min_state`, `max_state`), and backing cache byte breakdowns.
* `evidence/summary.json`: Deterministic output of `score.py` containing all arm metrics, pair-clustered & Wilson 95% CIs, template/straddle breakdowns, all 46 Holm-adjusted contrasts across Families 1–3, explicit kill-condition verdicts, and `replay_verified_byte_exact: true`.
* `evidence/replay.json`: Pass 1 (`-B`) vs. Pass 2 (`-B -O`) byte counts and SHA-256 parity manifest (`3,048,482` total raw bytes).
* `evidence/timing.json`: Wall-clock timing and single-lane pair-0 per-arm latencies for Pass 1 and Pass 2 (kept strictly outside deterministic evidence payloads so timings never perturb SHA-256 replay).
