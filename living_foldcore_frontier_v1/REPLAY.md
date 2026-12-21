# Deterministic Replay & Verification Ledger — Living FoldCore Frontier Suite v1

## 1. Locked Pre-Run Provenance

- **Branch:** `research/living-foldcore-frontier-v1`
- **Pre-Run Lock Commit (`HEAD` during both Pass 1 & Pass 2):** `fef12cefb23fa9d15adcde0000a1a1e331f4f971`
- **`git_dirty` during Pass 1 & Pass 2:** `false`
- **`pre_run_bundle_sha256` (10 locked files):** `9fdee98eaf9a6ef2ef4e57c29a055c1c7da15c160c60db946e4919b81ec6bcc0`
- **Reserved Confirmatory Seed:** `CONF_SEED = 20261223`
- **Hardware / Runtime (`run_meta.json` / `pass2_run_meta.json`):** `macOS-15.6.1-arm64-arm-64bit` (Apple Silicon MPS `float32`), Python `3.11.7`, PyTorch `2.15.0`, Transformers `5.26.0`, `PYTHONHASHSEED=0`
- **Local Models (repository-relative):**
  - `Qwen/Qwen2.5-0.5B-Instruct`: `.local/donors/qwen`
  - `LiquidAI/LFM2-350M`: `.local/donors/liquid`

---

## 2. Exact Two-Pass Execution Commands

Executed from repository root on clean lock commit `fef12cefb23fa9d15adcde0000a1a1e331f4f971`:

```bash
# Pass 1 (-B, sys.flags.optimize == 0, includes 32-world x 3-rep balanced F2 timing)
PYTHONHASHSEED=0 <venv>/bin/python -B -m living_foldcore_frontier_v1.run \
  --mode conf --seed 20261223 \
  --out-dir .local/living_foldcore_frontier_v1/pass1_clean

# Pass 2 (-B -O, sys.flags.optimize == 1, --skip-timing)
PYTHONHASHSEED=0 <venv>/bin/python -B -O -m living_foldcore_frontier_v1.run \
  --mode conf --seed 20261223 --skip-timing \
  --out-dir .local/living_foldcore_frontier_v1/pass2_clean
```

**Startup 5-Way Dev-Only Parity Matrix (recorded identically in both Pass 1 & Pass 2 on `DEV_PARITY_SEED = 202`):**
- `f1_b1_phys_vs_masked_gen_and_transitions = "4/4"`
- `f2_b1_phys_vs_masked_gen_and_transitions = "4/4"`
- `f3_b16_vs_b1_exact = "16/16"` (`f3_max_batch_exercised = 16`, `f3_max_new_tokens = 48`)
- `persistent_2rebuilds_plus_growth_max_err = 0.0`
- `replay_prefix_max_err = 0.0`

---

## 3. Byte-Exact Replay Verification Table

Pass 1 (`opt=0`, PID `74487`) and Pass 2 (`opt=1`, PID `71907`) produced **100% byte-identical** outputs across all 5 canonical deterministic shards. An earlier local partial run directory (`.local/living_foldcore_frontier_v1/pass1`, preserved locally outside Git) also contains `f1_qwen05.json` and `f2_qwen05.json` matching the exact same SHA-256 digests below.

| Canonical File | Bytes | Pass 1 (`-B`, `opt=0`) SHA-256 | Pass 2 (`-B -O`, `opt=1`) SHA-256 | Exact Match |
|---|---:|---|---|---|
| `f1_qwen05.json` | `2,265,828` | `b5354db925704fbf9c4cad19da7a9c35edbca5f46cf4f206603475d2a093f2f5` | `b5354db925704fbf9c4cad19da7a9c35edbca5f46cf4f206603475d2a093f2f5` | **YES (also matches partial archive)** |
| `f2_qwen05.json` | `2,199,725` | `8242d793f1732c658a3d5d4bc5d9288e1f1d09a63b8e6fb891dd72e2ee92f841` | `8242d793f1732c658a3d5d4bc5d9288e1f1d09a63b8e6fb891dd72e2ee92f841` | **YES (also matches partial archive)** |
| `f3_qwen05.json` | `6,810,617` | `e6f717b4ea318b88bbdabd461ad88b89cdb241ea573897a9e6eb213b60a2b65f` | `e6f717b4ea318b88bbdabd461ad88b89cdb241ea573897a9e6eb213b60a2b65f` | **YES** |
| `lfm2_radar.json` | `49,937` | `560121855d5661a7138e5909df0081aed9ae9aa974bfc8c2d7b6f1ff964ab299` | `560121855d5661a7138e5909df0081aed9ae9aa974bfc8c2d7b6f1ff964ab299` | **YES** |
| `manifest.json` | `651` | `a651cfb843851a166f8186fccc66a725863c5d64851ebb947cb30667ff1dd314` | `a651cfb843851a166f8186fccc66a725863c5d64851ebb947cb30667ff1dd314` | **YES** |

**Additional Committed Files in `evidence/`:**
- `timing_f2_qwen05.json`: `972530c291b842bb0f012aa1cff2f1f10cfd1c7d1bcde2cd6dc3b5adf65509aa`
- `verdict.json`: `c626f5e708076fd0082db3a958a01ceec7913005ae18e3e6561a9e93e2cb208d` (`22,538` bytes)
- `run_meta.json` (Pass 1, `opt=0`, PID `74487`) & `pass2_run_meta.json` (Pass 2, `opt=1`, PID `71907`)

---

## 4. Pure-Stdlib Re-Verification Commands

**Important disclosure:** The committed `living_foldcore_frontier_v1/evidence/` directory stores the Pass 1 canonical shards, timing receipt, verdict, and metadata sidecars (plus `pass2_run_meta.json`). The separate Pass 2 directory (`.local/living_foldcore_frontier_v1/pass2_clean`) is Git-ignored and lives outside the tracked tree. Therefore:

- On a **fresh clone** containing only the committed repository files, you can verify all committed `.sha256` sidecars, locked bundle digest (`compute_bundle_sha256()`), and vocabulary audit immediately without PyTorch or model weights.
- To execute the full two-pass confirmatory `score.py --replay-dir` check on a fresh clone, first regenerate Pass 2 (`-B -O --skip-timing`, §2 above) into a separate directory on Apple Silicon MPS (using commit `fef12cefb23fa9d15adcde0000a1a1e331f4f971`), then run `score.py` below. On the original workstation where `.local/living_foldcore_frontier_v1/pass2_clean` is present, these commands run directly with Python stdlib only:

```bash
# 1. Verify all 9 committed SHA-256 sidecars in evidence/ (works on any clone)
(cd living_foldcore_frontier_v1/evidence && shasum -a 256 -c *.sha256)

# 2. Verify vocabulary audit and zero bundle drift (works on any clone)
python3 -B -m living_foldcore_frontier_v1.audit_vocab
python3 -B -c "from living_foldcore_frontier_v1.score import compute_bundle_sha256; print(compute_bundle_sha256())"

# 3. Full two-pass replay & statistical recomputation (requires separate Pass 2 directory)
python3 -B -m living_foldcore_frontier_v1.score \
  --dir living_foldcore_frontier_v1/evidence \
  --replay-dir .local/living_foldcore_frontier_v1/pass2_clean \
  --out /tmp/verdict_check_opt0.json

python3 -B -O -m living_foldcore_frontier_v1.score \
  --dir living_foldcore_frontier_v1/evidence \
  --replay-dir .local/living_foldcore_frontier_v1/pass2_clean \
  --out /tmp/verdict_check_opt1.json

cmp -s living_foldcore_frontier_v1/evidence/verdict.json /tmp/verdict_check_opt0.json
cmp -s /tmp/verdict_check_opt0.json /tmp/verdict_check_opt1.json
```
