# Reproducing Dual-Band Coherence-Capital Living Attention Suppression (v3)

This study tests whether combining a lower-middle unique-word attention band with an upper-middle status-reading living band, re-reading the short question ending under the fused blind focus field, and letting the upper-middle band keep adapting gently during answer generation recovers multi-step arithmetic across named distractions and shared-name revisions while openly probing its adversarial negation boundary. You can verify the vocabulary isolation, checksums, and every trajectory, trace aggregate, exact finite-sample statistical test, and verdict offline using stock Python 3 standard library only (zero `torch`, zero `transformers`, zero model weights), or replay both full confirmatory inference passes cleanly in an isolated clone from the locked pre-run commit.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** Run all commands from the audit repository root. In Section 1, `audit_vocab.py` and `score.py` require **pure Python 3 standard library only**, while the shell checksum and archive provenance commands also use `shasum` and `git`. Sections 2 and 3 require Python with `torch` and `transformers` plus the pinned offline model checkpoints in `.local/` (reported workstation inference environment — not embedded inside the deterministic receipts: `macOS-15.6.1-arm64`, Python `3.11.7`, `torch 2.15.0`, `transformers 5.26.0`, Apple Silicon MPS `torch.float32`).

### 1. Fast Offline Verification (Pure-Stdlib Audit & Scorer + `git` / `shasum` Integrity Checks)

Checks all 6 SHA-256 sidecars, verifies the pre-run source bundle digest at lock commit `c8f4077d3f3d41cdd4b2652b5118c6e961680a8d`, verifies zero vocabulary overlap via `audit_vocab.py`, and recomputes `summary.json`, all 3 matched-subset ceiling gates, both safety guards (including exact `clean` token-ID identity), the joint 3-family conjunctive Holm verdicts (`F1`, `F2`, `F3`, including the exact finite-sample bounded-mean mixture e-value NI tests against both v1 controllers), all 9 Family 4 mechanism Holm contrasts, descriptive factorial interactions, all probe & adversarial boundary contrasts, and all 11 retirement triggers directly from raw generated text under both `-B` and `-B -O`. Because `--replay` is omitted in offline mode, the recomputed summary sets `replay_verified_byte_exact: false` while matching every other field of committed [evidence/summary.json](evidence/summary.json):

```bash
set -eu
(cd living_attention_reasoning_v3/evidence && shasum -a 256 -c *.sha256)
git archive --format=tar c8f4077d3f3d41cdd4b2652b5118c6e961680a8d living_attention_reasoning_v3 | shasum -a 256
# Expected: 643c345d8feb1fede22e3a51e07919d6b7cadeaace77db019c787b563dfd0c3b

PYTHONDONTWRITEBYTECODE=1 python3 -B living_attention_reasoning_v3/audit_vocab.py
PYTHONDONTWRITEBYTECODE=1 python3 -B living_attention_reasoning_v3/score.py living_attention_reasoning_v3/evidence --save /tmp/lar_v3_offline_b.json
PYTHONDONTWRITEBYTECODE=1 python3 -B -O living_attention_reasoning_v3/score.py living_attention_reasoning_v3/evidence --save /tmp/lar_v3_offline_bo.json
cmp /tmp/lar_v3_offline_b.json /tmp/lar_v3_offline_bo.json
python3 -B -c '
import json
a = json.load(open("living_attention_reasoning_v3/evidence/summary.json"))
b = json.load(open("/tmp/lar_v3_offline_b.json"))
if not (a.pop("replay_verified_byte_exact") is True and b.pop("replay_verified_byte_exact") is False and a == b):
    raise SystemExit("offline summary mismatch")
print("OFFLINE_V3_SUMMARY_MATCH=OK")
'
rm -f /tmp/lar_v3_offline_b.json /tmp/lar_v3_offline_bo.json
```

### 2. Unit, Causality, Exact Finite-Sample NI, Zero-Bias Replay & Eager-Parity Test Suite (Requires Pinned Local Models)

Requires offline model files in `.local/donors/qwen` and `.local/bridge/models/360` matching [donors/models.json](../donors/models.json) and [bridge/MODELS.sha256](../bridge/MODELS.sha256). Model-backed tests run strictly on `DEV_V3` (`DEV_PARITY_SEED = 202`, never exposing `CONF_V3` or `CONF_SEED = 20261222` to model inference):

```bash
set -eu
PYTHONDONTWRITEBYTECODE=1 python3 -B living_attention_reasoning_v3/test_suite.py
PYTHONDONTWRITEBYTECODE=1 python3 -B -O living_attention_reasoning_v3/test_suite.py
```

### 3. Full Confirmatory Inference & Byte-Exact Replay in an Isolated Clone (Zero Mutation to Existing Branches)

`run.py` refuses to execute on a dirty Git tree, requires both models (`qwen05` and `smol360`) in a single fresh invocation, writes exclusively (`xb`), records `python_optimize` and `dont_write_bytecode` in `timing.json`, and embeds `provenance.git_branch` in every deterministic receipt. The published receipts were produced on a clean checkout of branch `research/living-attention-reasoning-v3` at lock commit `c8f4077d3f3d41cdd4b2652b5118c6e961680a8d`. Running from a detached HEAD (or another branch name) reproduces identical trajectories, traces, and `summary.json`, but records a different `provenance.git_branch` and therefore will not match the raw SHA-256 digests byte-for-byte.

To reproduce the exact published raw bytes **without modifying any branch or ref in your working repository**, clone into a fresh temporary directory, check out branch `research/living-attention-reasoning-v3` at `c8f4077d3f3d41cdd4b2652b5118c6e961680a8d` inside that isolated clone, and link the offline checkpoints inside a real `.local/` directory (so `.gitignore`'s `.local/` rule keeps `git status --porcelain` clean):

```bash
set -eu
REPO_ROOT=$(pwd)
REPRO_DIR=$(mktemp -d /tmp/lar_v3_repro.XXXXXX)
trap 'rm -rf "$REPRO_DIR"' EXIT

git clone --no-checkout "$REPO_ROOT" "$REPRO_DIR"
git -C "$REPRO_DIR" checkout -B research/living-attention-reasoning-v3 c8f4077d3f3d41cdd4b2652b5118c6e961680a8d
mkdir -p "$REPRO_DIR/.local/donors" "$REPRO_DIR/.local/bridge/models"
ln -s "$REPO_ROOT/.local/donors/qwen" "$REPRO_DIR/.local/donors/qwen"
ln -s "$REPO_ROOT/.local/bridge/models/360" "$REPRO_DIR/.local/bridge/models/360"

test -z "$(git -C "$REPRO_DIR" status --porcelain)"
git -C "$REPRO_DIR" archive --format=tar c8f4077d3f3d41cdd4b2652b5118c6e961680a8d living_attention_reasoning_v3 | shasum -a 256
# Expected: 643c345d8feb1fede22e3a51e07919d6b7cadeaace77db019c787b563dfd0c3b

# Pass 1 (normal Python -B: python_optimize=0, dont_write_bytecode=1)
(cd "$REPRO_DIR" && PYTHONDONTWRITEBYTECODE=1 python3 -B -u living_attention_reasoning_v3/run.py "$REPO_ROOT/.local/living_attention_reasoning_v3/repro_pass1" --device mps --batch-size 16)

# Pass 2 (optimized Python -B -O: python_optimize=1, dont_write_bytecode=1)
(cd "$REPRO_DIR" && PYTHONDONTWRITEBYTECODE=1 python3 -B -O -u living_attention_reasoning_v3/run.py "$REPO_ROOT/.local/living_attention_reasoning_v3/repro_pass2" --device mps --batch-size 16)

# Verify byte-exact replay between Pass 1, Pass 2, and committed receipts (pure stdlib)
PYTHONDONTWRITEBYTECODE=1 python3 -B living_attention_reasoning_v3/score.py .local/living_attention_reasoning_v3/repro_pass1 --replay .local/living_attention_reasoning_v3/repro_pass2
PYTHONDONTWRITEBYTECODE=1 python3 -B -O living_attention_reasoning_v3/score.py living_attention_reasoning_v3/evidence --replay .local/living_attention_reasoning_v3/repro_pass2
```

GPU/MPS kernel, Metal driver, or PyTorch version differences across hardware may affect floating-point bitwise replay, though both raw model receipts (`16,073,302` total bytes) matched byte-for-byte between Pass 1 (`-B`) and Pass 2 (`-B -O`) on Apple Silicon MPS (`torch.float32`, `batch_size = 16`; reported workstation environment: Python `3.11.7`, `torch 2.15.0`, `transformers 5.26.0`).

### 4. Reading the Evidence Files

* `evidence/qwen05.json`, `evidence/smol360.json`: Complete minified raw per-history records (`5,952` trajectories on `qwen05`, `2,432` on `smol360`; `8,384` total), including pre-run lock provenance, `vocab_audit`, verified model-file SHA-256 maps, explicit `arm_configs`, `trace_schema`, deduplicated Phase-1 `listen_traces` (`q2_coh_shared`, `q3_apraw_shared`, `v1_mid_shared`), per-history `focus` records (`replay_start`, `replay_len`, `k2_qend`, `k3_qend`, `k_qend`, `delta_qend`, `q3_qend_top`, `latent_qend_top`, `applied_qend_top`, `fusion_clipped`, `first_gen_id`), live Phase-2 `gen_trace` arrays for adaptive arms, and `gen_summary` records with separate generation-only vs. whole-sequence coupling movement and clipping (`gen_mean_abs_dk`, `total_mean_abs_dk`, `gen_clip_count`, `total_clip_count`). *(Note: `gen_steps_active` stays `0` on `dense`, `causal_oracle_16`, and single-block `clean` rows; frozen-controller rows (`dual_frozen`, `q3_frozen`, `v1_frozen_qend`) record positive `gen_steps_active` while maintaining `gen_mean_abs_dk == 0.0` and `gen_clip_count == 0`.)*
* `evidence/summary.json`: Deterministic pure-stdlib output of `score.py` containing all 3 matched-subset ceiling gates, both safety guards, arm summaries with Wilson and pair-clustered 95% CIs, joint 3-family conjunctive Holm verdicts (`F1`, `F2`, `F3`), exact finite-sample mixture e-value NI p-values and 95% lower bounds (`ni_p_ind_traj`, `ni_log_e_value`, `delta_ind_traj_lower95_onesided`), all 9 Family 4 mechanism Holm contrasts, descriptive factorial interactions, `multi_rev` descriptive harm guard, all 15 descriptive/probe contrasts, all 11 retirement triggers, and `replay_verified_byte_exact: true`.
* `evidence/replay.json`: Pass 1 (`-B`, `python_optimize: 0`, `dont_write_bytecode: 1`) vs. Pass 2 (`-B -O`, `python_optimize: 1`, `dont_write_bytecode: 1`) byte counts and SHA-256 parity manifest (`16,073,302` total raw bytes).
* `evidence/timing.json`, `evidence/timing_pass2.json`: Per-model, per-condition, per-arm wall-clock timings plus interpreter flags for Pass 1 (`-B`) and Pass 2 (`-B -O`), kept strictly outside deterministic evidence payloads.
