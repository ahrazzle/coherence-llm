# Reproducing Living Radar v2A (Anytime Within-Token Awakening)

This study tests whether opening archived cold memory earlier inside the entity-name token rescues the smallest reader's recall gap, and whether a zero-knob event-gated within-token preview can realize that gain blindly across three frozen models. You can verify every checksum, statistical test, and confirmatory verdict offline without loading model weights, or replay the full 3-model inference from the locked pre-run commit.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** Run all commands from the audit repository root.

### 1. Fast Offline Verification (Zero Model Weights Required)

Checks every SHA-256 sidecar, verifies the locked source bundle digest, and recomputes `summary.json` and all 20 Holm-adjusted contrasts (plus early-window diagnostics and Qwen portability sentinel) from the raw per-history receipts under both normal (`-B`) and optimized (`-B -O`) Python. Because `--replay` is omitted in offline mode, the recomputed summary sets `replay_verified_byte_exact: false` while matching every other field of committed [evidence/summary.json](evidence/summary.json) (which was generated with `--replay` against the Pass-2 `-O` outputs in Section 3):

```bash
set -eu
(cd living_radar_v2a/evidence && shasum -a 256 -c *.sha256)
git archive 90742bfb4f8567033cc2e697fc53f6b62b520d5f living_radar_v2a | shasum -a 256
# Expected: 9bfd4b43e9d959c496284912d6bbda05125cef3fb7fc5c2d3ad1a967198f71c9

PYTHONDONTWRITEBYTECODE=1 python3 -B living_radar_v2a/score.py living_radar_v2a/evidence --save /tmp/v2a_offline_b.json
PYTHONDONTWRITEBYTECODE=1 python3 -B -O living_radar_v2a/score.py living_radar_v2a/evidence --save /tmp/v2a_offline_bo.json
cmp /tmp/v2a_offline_b.json /tmp/v2a_offline_bo.json
python3 -B -c '
import json
a = json.load(open("living_radar_v2a/evidence/summary.json"))
b = json.load(open("/tmp/v2a_offline_b.json"))
if not (a.pop("replay_verified_byte_exact") is True and b.pop("replay_verified_byte_exact") is False and a == b):
    raise SystemExit("offline summary mismatch")
print("OFFLINE_SUMMARY_MATCH=OK")
'
```

### 2. Unit & Causality Test Suite (Requires Pinned Local Inputs)

Requires the pinned Python environment (`torch`, `transformers`), the pinned `coherence-llm@c365f413f` export in `.local/llm`, and offline model files matching [bridge/MODELS.sha256](../bridge/MODELS.sha256) and [donors/models.json](../donors/models.json).

```bash
set -eu
PYTHONDONTWRITEBYTECODE=1 python3 -B living_radar_v2a/test_v2a.py
PYTHONDONTWRITEBYTECODE=1 python3 -B -O living_radar_v2a/test_v2a.py
```

### 3. Full Confirmatory Inference & Byte-Exact Replay from Pre-Run Lock

`run.py` refuses to execute on a dirty Git tree and writes exclusively (`xb`) to fresh directories. Use a clean detached checkout at the pre-run lock commit `90742bfb4f8567033cc2e697fc53f6b62b520d5f` (with `.local/` present):

```bash
set -eu
release=$(git rev-parse HEAD)
git switch --detach 90742bfb4f8567033cc2e697fc53f6b62b520d5f
git archive HEAD living_radar_v2a | shasum -a 256

# Pass 1 (normal Python)
PYTHONDONTWRITEBYTECODE=1 python3 -B -u living_radar_v2a/run.py .local/living_radar_v2a/repro_main --models smol135 smol360 qwen05

# Pass 2 (optimized Python -O)
PYTHONDONTWRITEBYTECODE=1 python3 -B -O -u living_radar_v2a/run.py .local/living_radar_v2a/repro_opt --models smol135 smol360 qwen05

git switch --detach "$release"

# Verify byte-exact replay between Pass 1, Pass 2, and committed receipts
PYTHONDONTWRITEBYTECODE=1 python3 -B living_radar_v2a/score.py .local/living_radar_v2a/repro_main --replay .local/living_radar_v2a/repro_opt
PYTHONDONTWRITEBYTECODE=1 python3 -B -O living_radar_v2a/score.py living_radar_v2a/evidence --replay .local/living_radar_v2a/repro_opt
```

CPU kernel, BLAS, or library version differences across hardware may affect floating-point bitwise replay, though all three raw model receipts (`8,002,778` total bytes) matched byte-for-byte between Pass 1 (`-B`) and Pass 2 (`-B -O`) on Apple Silicon CPU (`torch` deterministic mode, 4 threads, interop 1).

### 4. Reading the Evidence Files

* `evidence/smol135.json`, `evidence/smol360.json`, `evidence/qwen05.json`: Complete raw per-history records (`256` histories = `128` counterfactual pairs × `14` arms per model), including pre-run lock digests, verified model file SHA-256 maps, EOS IDs, block/offset placement, `name_q_pos`, full 3-token greedy IDs and pre-EOS decoded text, target NLL, `tname_l6_9_val_blk_hit_rate`, `tname_ge3_val_blk_hit_rate`, `tlast_val_blk_hit_rate`, actual post-softmax answer attention mass, living telemetry (`first_wake_layer_on_name`, `any_preview_fired_on_name`, `top1_strict_matches_val_blk`, `mean_abs_dk`), and cache byte breakdowns.
* `evidence/summary.json`: Deterministic output of `score.py` containing all arm summaries, pair-clustered & Wilson 95% CIs, paired-difference 95% CIs, all 20 Holm-adjusted contrasts across Families 1–3, early-window `forced_L3 vs forced_L10` diagnostics, Qwen portability sentinel, explicit kill-condition verdicts, and `replay_verified_byte_exact: true`.
* `evidence/replay.json`: Pass 1 (`-B`) vs. Pass 2 (`-B -O`) byte counts and SHA-256 parity manifest (`8,002,778` total raw bytes).
* `evidence/timing.json`: Wall-clock timing and single-lane pair-0 per-arm latencies for Pass 1 and Pass 2 (kept strictly outside deterministic evidence payloads).
