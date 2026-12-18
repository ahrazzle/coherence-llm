# Reproducing Living Attention Suppression for Small-Model Reasoning

This study tests whether blind, causal middle-layer attention-excess suppression rescues multi-step arithmetic reasoning under parallel distractor interference across two frozen small models, without touching model weights, KV precision, or positional encodings. You can verify every checksum, parsed trajectory, statistical test, and confirmatory verdict offline without loading model weights, or replay both full inference passes from the locked pre-run commit.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** Run all commands from the audit repository root using a Python environment with `torch` and `transformers` installed (`score.py` imports `CONDITION_ARMS` from `controller.py`, which imports `torch`, though zero model weights are loaded during offline verification).

### 1. Fast Offline Verification (Zero Model Weights Required)

Checks all 6 SHA-256 sidecars, verifies the pre-run source bundle digest at lock commit `95802a9f2f12ec3a11e7ccd5554d23a1925c559c`, and recomputes `summary.json`, all 4 ceiling gates, both safety guards, all 20 Holm-adjusted contrasts across Families 1–4, all 7 descriptive contrasts, and all retirement triggers directly from the raw generated text under both `-B` and `-B -O`. Because `--replay` is omitted in offline mode, the recomputed summary sets `replay_verified_byte_exact: false` while matching every other field of committed [evidence/summary.json](evidence/summary.json):

```bash
set -eu
(cd living_attention_reasoning/evidence && shasum -a 256 -c *.sha256)
git archive 95802a9f2f12ec3a11e7ccd5554d23a1925c559c living_attention_reasoning | shasum -a 256
# Expected: e352b77dd8dcc58a1848a572003414a36da9e60145eb72a950bb2d86abfaf0a4

PYTHONDONTWRITEBYTECODE=1 python3 -B living_attention_reasoning/score.py living_attention_reasoning/evidence --save /tmp/lar_offline_b.json
PYTHONDONTWRITEBYTECODE=1 python3 -B -O living_attention_reasoning/score.py living_attention_reasoning/evidence --save /tmp/lar_offline_bo.json
cmp /tmp/lar_offline_b.json /tmp/lar_offline_bo.json
python3 -B -c '
import json
a = json.load(open("living_attention_reasoning/evidence/summary.json"))
b = json.load(open("/tmp/lar_offline_b.json"))
if not (a.pop("replay_verified_byte_exact") is True and b.pop("replay_verified_byte_exact") is False and a == b):
    raise SystemExit("offline summary mismatch")
print("OFFLINE_SUMMARY_MATCH=OK")
'
```

### 2. Unit, Causality & Eager-Parity Test Suite (Requires Pinned Local Models)

Requires offline model files in `.local/donors/qwen` and `.local/bridge/models/360` matching [donors/models.json](../donors/models.json) and [bridge/MODELS.sha256](../bridge/MODELS.sha256). Model-backed tests run strictly on `DEV_PARITY_SEED = 202` (never exposing `CONF_SEED = 20261220` to model inference):

```bash
set -eu
PYTHONDONTWRITEBYTECODE=1 python3 -B living_attention_reasoning/test_suite.py
PYTHONDONTWRITEBYTECODE=1 python3 -B -O living_attention_reasoning/test_suite.py
```

### 3. Full Confirmatory Inference & Byte-Exact Replay from Pre-Run Lock

`run.py` refuses to execute on a dirty Git tree, writes exclusively (`xb`) to fresh directories, and embeds `provenance.git_branch` in every deterministic receipt. The published receipts were produced on a clean checkout of branch `research/living-attention-reasoning` at lock commit `95802a9f2f12ec3a11e7ccd5554d23a1925c559c`. Running from a detached HEAD (or another branch name) reproduces identical trajectories, metrics, and `summary.json`, but records `provenance.git_branch: "HEAD"` and therefore will not match the raw SHA-256 digests byte-for-byte.

To reproduce the exact published raw bytes (preserving the current release commit via a temporary branch pointer, and running from a clean tree with `.local/` present):

```bash
set -eu
release_commit=$(git rev-parse HEAD)
# Save release tip, then temporarily place branch research/living-attention-reasoning at the pre-run lock commit
git branch -f repro-release-backup "$release_commit"
git checkout -B research/living-attention-reasoning 95802a9f2f12ec3a11e7ccd5554d23a1925c559c
git archive HEAD living_attention_reasoning | shasum -a 256

# Pass 1 (normal Python -B)
PYTHONDONTWRITEBYTECODE=1 python3 -B -u living_attention_reasoning/run.py .local/living_attention_reasoning/repro_pass1 --device mps --batch-size 16

# Pass 2 (optimized Python -B -O)
PYTHONDONTWRITEBYTECODE=1 python3 -B -O -u living_attention_reasoning/run.py .local/living_attention_reasoning/repro_pass2 --device mps --batch-size 16

# Restore branch tip cleanly and remove temporary backup pointer
git checkout -B research/living-attention-reasoning repro-release-backup
git branch -D repro-release-backup

# Verify byte-exact replay between Pass 1, Pass 2, and committed receipts
PYTHONDONTWRITEBYTECODE=1 python3 -B living_attention_reasoning/score.py .local/living_attention_reasoning/repro_pass1 --replay .local/living_attention_reasoning/repro_pass2
PYTHONDONTWRITEBYTECODE=1 python3 -B -O living_attention_reasoning/score.py living_attention_reasoning/evidence --replay .local/living_attention_reasoning/repro_pass2
```

GPU/MPS kernel, Metal driver, or PyTorch version differences across hardware may affect floating-point bitwise replay, though both raw model receipts (`15,098,477` total bytes) matched byte-for-byte between Pass 1 (`-B`) and Pass 2 (`-B -O`) on Apple Silicon MPS (`torch.float32`, `batch_size = 16`).

### 4. Reading the Evidence Files

* `evidence/qwen05.json`, `evidence/smol360.json`: Complete raw per-history records (`5,248` generated trajectories per model across `4` conditions and `2–11` arms), including pre-run lock provenance, verified model-file SHA-256 maps, controller config, `prefill_end`, `prompt_len`, `target_name`, `target_slot`, expected 3-step `states` & `answer`, greedy `gen_ids` (up to `GEN_TOKENS = 44`, truncating early on EOS) and raw decoded `text`, `qend_hit`, `end_hit`, `qend_target_delta`, `qend_loser_delta`, `end_target_delta`, `end_loser_delta`, and `mean_abs_dk`.
* `evidence/summary.json`: Deterministic output of `score.py` containing all ceiling gates, safety guards, arm summaries with Wilson and pair-clustered 95% CIs, all 20 Holm-adjusted contrasts across Families 1–4, 7 descriptive contrasts, explicit retirement triggers, and `replay_verified_byte_exact: true`.
* `evidence/replay.json`: Pass 1 (`-B`) vs. Pass 2 (`-B -O`) byte counts and SHA-256 parity manifest (`15,098,477` total raw bytes).
* `evidence/timing.json`, `evidence/timing_pass2.json`: Per-model, per-condition, per-arm wall-clock timings for Pass 1 (`python_optimize: 0`) and Pass 2 (`python_optimize: 1`), kept strictly outside deterministic evidence payloads.
