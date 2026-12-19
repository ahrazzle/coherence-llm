# Reproducing Two-Phase Read-Then-Focus Living Attention Suppression (v2)

This study tests whether a blind two-stage "read-then-focus" attention controller — finishing the question untouched, rewinding only the short question ending, and replaying it under the committed focus field — helps two frozen small models solve multi-step arithmetic under distracting notes and shared-name revisions. You can re-score every trajectory, trace aggregate, statistical test, and verdict offline using stock Python 3 standard library only (zero `torch`, zero `transformers`, zero model weights), check all hashes with `git` and `shasum`, or replay both full inference passes cleanly in an isolated clone from the locked pre-run commit.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** Run all commands from the audit repository root. In Section 1, `score.py` itself requires **pure Python 3 standard library only**, while the shell checksum and archive provenance commands also use `shasum` and `git`. Sections 2 and 3 require Python with `torch` and `transformers` plus the pinned offline model checkpoints in `.local/` (reference inference environment: `macOS-15.6.1-arm64`, Python `3.11.7`, `torch 2.15.0`, `transformers 5.26.0`, Apple Silicon MPS `torch.float32`).

### 1. Fast Offline Verification (Pure-Stdlib Scorer + `git` / `shasum` Integrity Checks)

Checks all 6 SHA-256 sidecars, verifies the pre-run source bundle digest at lock commit `b5357c4d3679b5e72ae90dacccbab968db6c22c8`, and recomputes `summary.json`, all 4 ceiling gates (including exact matched-pair drops), both safety guards (including exact `clean` token-ID identity), the joint 3-family conjunctive Holm verdicts (`F1`, `F2`, `F3_sup`), the separate `F3` noninferiority lower bound, all 12 Family 4 mechanism Holm contrasts, all 12 descriptive/probe contrasts, and all 10 retirement triggers directly from raw generated text under both `-B` and `-B -O`. Because `--replay` is omitted in offline mode, the recomputed summary sets `replay_verified_byte_exact: false` while matching every other field of committed [evidence/summary.json](evidence/summary.json):

```bash
set -eu
(cd living_attention_reasoning_v2/evidence && shasum -a 256 -c *.sha256)
git archive --format=tar b5357c4d3679b5e72ae90dacccbab968db6c22c8 living_attention_reasoning_v2 | shasum -a 256
# Expected: f286895e501fe006b90379be29eec5710ff1609197b6cb3deec613e176902ec2

PYTHONDONTWRITEBYTECODE=1 python3 -B living_attention_reasoning_v2/score.py living_attention_reasoning_v2/evidence --save /tmp/lar_v2_offline_b.json
PYTHONDONTWRITEBYTECODE=1 python3 -B -O living_attention_reasoning_v2/score.py living_attention_reasoning_v2/evidence --save /tmp/lar_v2_offline_bo.json
cmp /tmp/lar_v2_offline_b.json /tmp/lar_v2_offline_bo.json
python3 -B -c '
import json
a = json.load(open("living_attention_reasoning_v2/evidence/summary.json"))
b = json.load(open("/tmp/lar_v2_offline_b.json"))
if not (a.pop("replay_verified_byte_exact") is True and b.pop("replay_verified_byte_exact") is False and a == b):
    raise SystemExit("offline summary mismatch")
print("OFFLINE_V2_SUMMARY_MATCH=OK")
'
rm -f /tmp/lar_v2_offline_b.json /tmp/lar_v2_offline_bo.json
```

### 2. Unit, Causality, Zero-Bias Replay & Eager-Parity Test Suite (Requires Pinned Local Models)

Requires offline model files in `.local/donors/qwen` and `.local/bridge/models/360` matching [donors/models.json](../donors/models.json) and [bridge/MODELS.sha256](../bridge/MODELS.sha256). Model-backed tests run strictly on `DEV_PARITY_SEED = 202` (never exposing `CONF_SEED = 20261221` to model inference):

```bash
set -eu
PYTHONDONTWRITEBYTECODE=1 python3 -B living_attention_reasoning_v2/test_suite.py
PYTHONDONTWRITEBYTECODE=1 python3 -B -O living_attention_reasoning_v2/test_suite.py
```

### 3. Full Confirmatory Inference & Byte-Exact Replay in an Isolated Clone (Zero Mutation to Existing Branches)

`run.py` refuses to execute on a dirty Git tree, requires both models (`qwen05` and `smol360`) in a single fresh invocation, writes exclusively (`xb`), and embeds `provenance.git_branch` in every deterministic receipt. The published receipts were produced on a clean checkout of branch `research/living-attention-reasoning-v2` at lock commit `b5357c4d3679b5e72ae90dacccbab968db6c22c8`. Running from a detached HEAD (or another branch name) reproduces identical trajectories, traces, and `summary.json`, but records a different `provenance.git_branch` and therefore will not match the raw SHA-256 digests byte-for-byte.

To reproduce the exact published raw bytes **without modifying any branch or ref in your working repository**, clone into a fresh temporary directory, check out branch `research/living-attention-reasoning-v2` at `b5357c4d3679b5e72ae90dacccbab968db6c22c8` inside that isolated clone, and link the offline checkpoints inside a real `.local/` directory (so `.gitignore`'s `.local/` rule keeps `git status --porcelain` clean):

```bash
set -eu
REPO_ROOT=$(pwd)
REPRO_DIR=$(mktemp -d /tmp/lar_v2_repro.XXXXXX)
trap 'rm -rf "$REPRO_DIR"' EXIT

git clone --no-checkout "$REPO_ROOT" "$REPRO_DIR"
git -C "$REPRO_DIR" checkout -B research/living-attention-reasoning-v2 b5357c4d3679b5e72ae90dacccbab968db6c22c8
mkdir -p "$REPRO_DIR/.local/donors" "$REPRO_DIR/.local/bridge/models"
ln -s "$REPO_ROOT/.local/donors/qwen" "$REPRO_DIR/.local/donors/qwen"
ln -s "$REPO_ROOT/.local/bridge/models/360" "$REPRO_DIR/.local/bridge/models/360"

test -z "$(git -C "$REPRO_DIR" status --porcelain)"
git -C "$REPRO_DIR" archive --format=tar b5357c4d3679b5e72ae90dacccbab968db6c22c8 living_attention_reasoning_v2 | shasum -a 256
# Expected: f286895e501fe006b90379be29eec5710ff1609197b6cb3deec613e176902ec2

# Pass 1 (normal Python -B, python_optimize=0)
(cd "$REPRO_DIR" && PYTHONDONTWRITEBYTECODE=1 python3 -B -u living_attention_reasoning_v2/run.py "$REPO_ROOT/.local/living_attention_reasoning_v2/repro_pass1" --device mps --batch-size 16)

# Pass 2 (optimized Python -B -O, python_optimize=1)
(cd "$REPRO_DIR" && PYTHONDONTWRITEBYTECODE=1 python3 -B -O -u living_attention_reasoning_v2/run.py "$REPO_ROOT/.local/living_attention_reasoning_v2/repro_pass2" --device mps --batch-size 16)

# Verify byte-exact replay between Pass 1, Pass 2, and committed receipts (pure stdlib)
PYTHONDONTWRITEBYTECODE=1 python3 -B living_attention_reasoning_v2/score.py .local/living_attention_reasoning_v2/repro_pass1 --replay .local/living_attention_reasoning_v2/repro_pass2
PYTHONDONTWRITEBYTECODE=1 python3 -B -O living_attention_reasoning_v2/score.py living_attention_reasoning_v2/evidence --replay .local/living_attention_reasoning_v2/repro_pass2
```

GPU/MPS kernel, Metal driver, or PyTorch version differences across hardware may affect floating-point bitwise replay, though both raw model receipts (`13,223,536` total bytes) matched byte-for-byte between Pass 1 (`-B`) and Pass 2 (`-B -O`) on Apple Silicon MPS (`torch.float32`, `batch_size = 16`, Python `3.11.7`, `torch 2.15.0`, `transformers 5.26.0`).

### 4. Reading the Evidence Files

* `evidence/qwen05.json`, `evidence/smol360.json`: Complete minified raw per-history records (`6,272` trajectories on `qwen05`, `3,200` on `smol360`; `9,472` total), including pre-run lock provenance, verified model-file SHA-256 maps, explicit `arm_configs`, `trace_schema`, deduplicated Phase-1 `listen_traces` (per-token `tok_ids`, `cb`, `cb_top`, `k_top`, `k_margin`, `rho`, `gate`), per-history `focus` records (`replay_start`, `replay_len`, `k_qend`, `delta_qend`, `latent_qend_top`, `applied_qend_top`, `first_gen_id`), live Phase-2 `gen_trace` arrays for `v1_living_ema` and `rq_apraw_hyst`, and `gen_summary` records with separate generation-only vs. whole-sequence coupling movement and clipping (`gen_mean_abs_dk`, `total_mean_abs_dk`, `gen_clip_count`, `total_clip_count`). *(Note: `gen_steps_active` stays `0` for non-adaptive/single-block paths `dense`, `causal_oracle_16`, and `clean`.)*
* `evidence/summary.json`: Deterministic pure-stdlib output of `score.py` containing all 4 ceiling gates, both safety guards, arm summaries with Wilson and pair-clustered 95% CIs, joint 3-family conjunctive Holm verdicts (`F1`, `F2`, `F3_sup`), separate `F3` noninferiority, all 12 Family 4 mechanism Holm contrasts, 12 descriptive/probe contrasts, 10 retirement triggers, and `replay_verified_byte_exact: true`.
* `evidence/replay.json`: Pass 1 (`-B`, `python_optimize: 0`) vs. Pass 2 (`-B -O`, `python_optimize: 1`) byte counts and SHA-256 parity manifest (`13,223,536` total raw bytes).
* `evidence/timing.json`, `evidence/timing_pass2.json`: Per-model, per-condition, per-arm wall-clock timings for Pass 1 (`-B`) and Pass 2 (`-B -O`), kept strictly outside deterministic evidence payloads.
