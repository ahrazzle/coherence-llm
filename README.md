# Coherence LLM (`project-89/coherence-llm`)

**Plug-and-play Reversible Virtual-Memory KV (`M7+M8` + 3-bit KIVI Cold + 4-bit Clean IR Radar + IVF + 64K Re-Basing + DeepSeek MLA), Real-Time Binary-Counter Monoid Folding (`W + O(log T)`), Platonic Portable Cross-Model Memory, Lohe Dynamical Anatomy, Audited Zero-Training Geometric Optimizations, and Zero-Backprop / Zero-Drift Healing for standard HuggingFace LLMs.**

> **Core Ethos:** *No hype, all physics, math, and geometry.* Every mechanism in `coherence_llm` is mapped in [`CLAIM_THEOREM_MAP.yaml`](CLAIM_THEOREM_MAP.yaml) to frozen benchmark scripts (`gates/`), raw multi-family JSON artifacts (`results/`), explicit negative/retracted results (`papers/knife_edge/`, `Gates 16B/17B`), verbatim independent Claude Opus adversarial referee audits (`audits/OPUS_PASS*.md`), automated pytest checks (`tests/`), and machine-checked Lean 4 theorems in [`project-89/Foundation`](https://github.com/project-89/Foundation) (**3,637 proven theorems**, `0 sorry`, standard axioms only, including [`CoherenceLLMPlugAndPlayLaws.lean`](https://github.com/project-89/Foundation/blob/main/Foundation/Rung0_Substrate/CoherenceLLMPlugAndPlayLaws.lean)).

---

## Why We Never Claim an "$O(1)$ General KV Cache" (Radical-Honesty Virtual Memory)

Lossy KV summaries alone **cannot** recover arbitrary buried exact facts (passkeys, UUIDs, single-character flags) once evicted — we proved and published that boundary in [`papers/knife_edge/`](papers/knife_edge/) (`0/6` clean decision flips recovered across 7 lossy repair actuators on Gemma 4 26B).

Instead of hiding cold storage behind an "$O(1)$" headline, `coherence-llm` separates **active accelerator KV** from **reversible cold storage** and **always reports both**:

- **Hot Active KV (`W + O(log T)` or `S + W + k·B`):** stays flat on-accelerator independent of total context length $T$.
- **Reversible Cold Shadow (3-bit KIVI + 4-bit clean pre-RoPE IR centroid radar):** scales linearly $O(T)$ in host RAM at `~3.5–5×` **whole-cache** compression, unfolding only the top-$k$ matching blocks back into exact attention on demand.

### Reproduce It Locally on Your Own Machine (`examples/demo_5min_fold_kv.py`)

```bash
pip install -e ".[dev]"
python examples/demo_5min_fold_kv.py --model Qwen/Qwen2.5-3B-Instruct --lengths 1024,2048,4096
# Runs in <1 min on NVIDIA CUDA, ~9 min on Apple Silicon MPS (pass --lengths 1024,2048 for ~3 min, or --dry-run-tiny for <2s CPU)
```

Measured locally on `Qwen/Qwen2.5-3B-Instruct` (BF16, Apple Silicon MPS, `W = 256`, `block_size = 32`, `k_unfold = 8`, `3-bit` KIVI cold archive; raw receipt: [`results/demo_5min_local_qwen25_3b.json`](results/demo_5min_local_qwen25_3b.json)):

| Prompt Length $T$ | Native Full BF16 KV | `MonoidFold` Lossy-Only (`W + O(log T)`) | `FoldKV` Hot KV + 4-bit IR Radar | `FoldKV` **Whole-Cache** (Hot + 3-bit Cold Archive) | Buried 6-Digit Passkey (`Native` / `Lossy` / `FoldKV Unfold`) |
|---:|---:|---:|---:|---:|:---:|
| **1,024** | `36.32 MiB` | `264` slots (`4` bins, `3.91×`) | **`9.49 MiB`** (`3.83×` hot) | **`15.61 MiB`** (`2.33×` whole) | `HIT` / `MISS` / **`HIT`** |
| **2,048** | `72.32 MiB` | `265` slots (`5` bins, `7.76×`) | **`9.73 MiB`** (`7.43×` hot) | **`24.01 MiB`** (`3.01×` whole) | `HIT` / `MISS` / **`HIT`** |
| **4,096** | `144.32 MiB` | `266` slots (`6` bins, `15.43×`) | **`10.21 MiB`** (`14.14×` hot) | **`40.79 MiB`** (`3.54×` whole) | `HIT` / `MISS` / **`HIT`** |

*Every doubling of $T$ adds exactly `+1` binary-counter summary bin (`4 → 5 → 6`) while lossy-only folding drops every buried passkey (`0/3` — live Knife-Edge Law) and `FoldKV` reversible unfold recovers `3/3 (100%)` while keeping hot KV virtually flat (`9.49 → 10.21 MiB`, plus a fixed `9.00 MiB` transient decode unfold slice) and reporting every byte of the 3-bit cold shadow.*

### Companion Compiled C++/Metal/CUDA Runtime (`project-89/llama.cpp-fold`) — Verified Live to `1,048,576` (`1M`) Tokens

This repository (`coherence-llm`) is the **pure-PyTorch HuggingFace reference library & multi-family audit suite**. For compiled flat-throughput GGUF inference on Apple Silicon Metal, CUDA, or CPU, use our companion fork **[`project-89/llama.cpp-fold`](https://github.com/project-89/llama.cpp-fold)** ([`FOLD_RUNTIME_README.md`](https://github.com/project-89/llama.cpp-fold/blob/fold-kv/FOLD_RUNTIME_README.md)):

```bash
./build/bin/llama-cli -m gemma-4-26B-A4B-it-Q4_0.gguf \
  --fold-kv --fold-exact-window 256 \
  --fold-unfold --fold-unfold-tau 0.52 --fold-unfold-span 16
```

Measured live on an **Apple M1 Max MacBook (`64 GB` Unified RAM, Metal)** running official `ggml-org/gemma-4-26B-A4B-it-GGUF` (`Q4_0`, `13.61 GiB`, `W = 256`, `-b 2048`, `-n 128`, `swa_full = false`; raw receipt: [`results/llamacpp_fold_1m_apple_silicon.json`](results/llamacpp_fold_1m_apple_silicon.json)):

| Prompt Length $T$ | Stock `llama.cpp` Prefill / Decode | **Fold-KV (`--fold-kv`) Prefill / Decode** | Stock Peak RSS (`KV Cells`) | **Fold-KV Peak RSS (`KV Cells`, `Bins`)** | Buried Passkey (`--fold-kv` vs `--fold-unfold`) |
|---:|---:|---:|---:|---:|:---:|
| **2,048** | `1,130.1` / `25.82 t/s` | `553.5` / **`32.73 t/s`** | `14.41 GiB` (`6,144`) | **`14.24 GiB`** (`3,072`, `3` bins) | — |
| **16,384** | `410.2` / `26.00 t/s` | **`471.9`** / **`41.35 t/s`** | `14.76 GiB` (`20,480`) | **`14.46 GiB`** (`3,072`, `6` bins) | `MISS` / **`EXACT HIT`** (`15.60 GiB` host) |
| **65,536** | `231.2` / `15.14 t/s` *(capped)* | **`454.2`** / **`41.69 t/s`** | `15.89 GiB` (`69,632`) | **`14.50 GiB`** (`3,072`, `8` bins) | `MISS` / **`EXACT HIT`** (`20.16 GiB` host) |
| **131,072 (`128K`)** | — | — | — | — | `MISS` / **`EXACT HIT`** (`24.18 GiB` host) |
| **262,144 (`256K`)** | — | **`445.2`** / **`40.10 t/s`** | — | **`14.47 GiB`** (`3,072`, `10` bins) | — |
| **524,288 (`512K`)** | — | **`421.3`** / **`45.64 t/s`** | — | **`14.47 GiB`** (`3,072`, `11` bins) | — |
| **1,048,576 (`1M`)** | — | **`422.0`** / **`40.07 t/s`** | — | **`14.50 GiB`** (`3,072`, `12` bins) | — |

- **Explicit architectural & memory disclosures:** (1) Gemma 4 26B-A4B is a hybrid model (`5/30` full-attention global layers folded by `--fold-kv`, `25/30` native SWA layers), so flat `2K → 1M` scaling combines Fold-KV on all global layers with native SWA on local layers; (2) flat `14.50 GiB` RSS & `422 / 40.07 t/s` at `1M` are for lossy `--fold-kv` (`0/3` buried passkeys without unfold); (3) `--fold-unfold` nails `3/3 (100%)` exact verbatim recovery up to `128K` via an $O(T)$ host-side FP16 mirror + BLAS scan (`15.6 → 24.2 GiB` RSS; porting `coherence-llm`'s 3-bit KIVI cold archive + `SphericalIVFIndex` into C++ is the next speedup); (4) non-Gemma-4 architectures and YaRN RoPE fail closed cleanly (`ctest -R "test-fold"` `2/2 PASS`).

### Try It on Your Own Larger Local Models (7B / 8B / 26B / 30B+)

**We directly invite you to stress-test `coherence-llm` and `llama.cpp-fold` on your own larger local models, GPUs, and Apple Silicon Macs—and open an issue or PR with your receipts (including failures or edge cases!).**

```bash
# 1. Larger dense 7B/8B local models (Apple Silicon 32-64GB or 24GB+ NVIDIA GPU)
python examples/demo_5min_fold_kv.py --model Qwen/Qwen2.5-7B-Instruct --lengths 2048,4096,8192
python examples/demo_5min_fold_kv.py --model Qwen/Qwen3-8B --lengths 2048,8192,16384,32768

# 2. Beyond-trained-context position re-basing (e.g., 8K-native Llama-3-8B pushed to 16K-32K)
python examples/demo_5min_fold_kv.py --model NousResearch/Meta-Llama-3-8B-Instruct --lengths 4096,16384,32768 --rebase-positions

# 3. Full stacked compression + reversible folding on a 7B+ model
#    (Lohe Anatomy -> Physical GQA Compaction -> SplitUV 25% Q/K -> Zero-Backprop Tuning Fork -> FoldKV + LivingCache)
python gates/bench_full_stack_7b_local.py --model Qwen/Qwen2.5-7B-Instruct --lengths 2048,4096

# 4. 30B+ MoE models on 48GB+ GPU / 64GB+ unified RAM
python examples/demo_5min_fold_kv.py --model Qwen/Qwen3-30B-A3B --lengths 2048,8192,16384
```

*Local 7B Full-Stack Receipt ([`results/full_stack_7b_apple_silicon.json`](results/full_stack_7b_apple_silicon.json), `Qwen/Qwen2.5-7B-Instruct` on Apple M1 Max MPS): pristine `FoldKV` hits `2/2` buried passkeys (`7.43×` / `14.14×` hot, `3.01×` / `3.54×` whole vs `0/2` lossy `MonoidFold`). Composing all pillars on the same live 7B model (`25%` physical GQA KV compaction on layers `12–15` + `25%` zero-training `SplitUV` Q/K cut across all `28` layers + zero-backprop `Tuning Fork` cutting `o_proj` error `0.2482 → 0.0150`, `128.5M` weights removed) further shrinks active/whole KV (`37.34 → 36.01 MiB` at `2K`, `63.45 → 61.19 MiB` at `4K`) and passes `LivingCache` SHA-256 round-trip, achieving exact recall at `2K` (`518293`) and `4/6` prefix digits (`847362 → 847321`) at `4K` under tiny `768`-token calibration (demonstrating why larger calibration + validation-gated `Chord-KL` rollback is recommended alongside aggressive mid-layer GQA compaction).*

---

## Plug-and-Play in 5 Pillars

```python
from coherence_llm import anatomy, attach_monoid_fold, attach_fold_memory, LivingCache, PortableVault, optimize, heal

# 1. Lohe Dynamical Anatomy scan (||w_h||/||x|| kick, RoPE UV/IR split, spectral PR, chart phase)
report = anatomy.scan(model, calib_texts, tokenizer=tokenizer)

# 2a. Flat W + O(log T) Real-Time Monoid Summarization (binary-counter LSM bins + log(mass) + C3-L + optional unfold)
with attach_monoid_fold(model, exact_window=256, rung="c3l-gated", retain_evicted=True, auto_unfold_k=2) as mcache:
    out = model.generate(**inputs, past_key_values=mcache, max_new_tokens=64)
    print(mcache.memory_stats())

# 2b. Reversible Virtual-Memory KV (M7+M8 streaming + 3-bit KIVI cold + clean IR radar + IVF + 64K re-basing)
with attach_fold_memory(model, block_size=32, k_unfold=8, cold_bits=3, index_mode="ivf", rebase_positions=True) as cache:
    out = model.generate(**inputs, past_key_values=cache, max_new_tokens=64)
    LivingCache.save(cache, "session.lcache")   # fail-closed SHA-256 zero-prefill session resume

# 3. Gate 18 Platonic Portable Memory (Base->Chat MLA transfer & cross-tokenizer Procrustes charts)
vault = PortableVault.from_cache(cache, source_model="Qwen/Qwen3-8B")
vault.save("session_memory.npz")

# 4. Strictly audited zero-training optimizations + physical GQA compaction + llama.cpp imatrix
pristine = heal.capture_pristine_targets(model, calib_ids)
optimize.apply_split_uv_factoring(model, cut_ratio=0.30)                          # Gate 13B / 16A Part 4
optimize.fold_kv_groups_mean_bias(model, report, groups_per_layer=1, compact=True) # Gate 2 / 7 physical shrink

# 5. Zero-backprop analytical Tuning Fork + transactional zero-drift Top-K Chord-KL healing (Gate 4)
tf_report = heal.heal_closed_form_tuning_fork(model, calib_ids, pristine)
```

---

## Certified Multi-Family Results (Opus Passes 1–3C, Zero Data Leakage)

| Pillar | Mechanism | Certified Result (5 Model Families up to 30.5B) | Formal Lean 4 Backing (`Foundation`) |
|---|---|---|---|
| **Flat-Inference Real-Time Folding (`MonoidFoldCache`)** | Binary-Counter (LSM) Monoid Bins (`W + S + popcount(M) <= W + S + floor(log2 M) + 1`), Exact `+ log(mass)` Readout, Mass-Gated C3-L 2nd-Moment Curvature, & Hybrid Monoid-Inverse Unfold | Exact `<1e-4` HF parity pre-eviction, exact `<1e-5` uniform-block `+log(B)` conservation, bit-exact SHA-256 strict unfold/refold round-trip, & hybrid auto-unfold buried-needle recovery | `FoldCoreVirtualMemoryLaws` (`monoid_fold_unfold_conservation_and_block_deriv`), `FoldCoreGaugeCapitalBridge` (`foldCore_flatFoldRuntime_correspondence_and_collision_obstruction`, `knifeEdge_twoFact_collision_error_and_nested_frontier_law`), `NPDHalvingAndAffineFiltration` (`npd_le_log_of_halving`) |
| **Reversible Virtual Memory (`coherence_llm.memory`)** | `M7+M8` 100%-Compressed Streaming + Clean Post-Quant Pre-RoPE IR / MLA (`MLAFoldLayer`) Centroid Radar + 3-bit KIVI Cold + `LivingCache` (`Gates 15, 16A, 16B, 17A`) | Streaming identity `KL = 8.8e-4`; `20/20` S1N (`4–40%` depths), `17/20 (85%)` decoys, `WT dNLL +0.034` vs `0/50` static eviction; cross-family `>=90%` S1N at `k=4` on Qwen3-8B (`45/50` vs 4-bit Quest `7/50`, `p=7.5e-11`), Gemma 4 26B (`50/50` vs `3/50`, `p=1.4e-14`), Qwen3-30B-A3B (`27/30`), & DeepSeek-V2-Lite MLA (`23/30 -> 28/30`, `p=4.8e-7`) | `CoherenceLLMPlugAndPlayLaws` (RoPE invertibility, clean-mask zero-UV-leak, Dirichlet Nyquist attenuation), `FoldCoreVirtualMemoryLaws` (M22), `RingBufferRoPEKVShareLaws` (M20), `FoldCoreGaugeCapitalBridge` (M23) |
| **Sub-Linear RG Indexing (`SphericalIVFIndex`)** | Semantic IVF over Pre-RoPE IR Centroids (`Gate 16A Part 3`) | `20/20` S1N at 32K scanning **`4.74×` fewer** nodes vs contiguous time-averaged tree `10/20` (`McNemar p = 0.0020`) | `FoldCoreVirtualMemoryLaws` (M22), `FiberBundleBaseRouting` |
| **64K Position Re-Basing (`rebase_positions=True`)** | Window-Anchored Content-Frame Position Re-Basing (`Gate 17D`, 65,540 tok) | `12/12 (100%)` attending to **`0.39%`** of history with all rotary positions `< 2K` vs `0/12` window-only (`p = 4.9e-4`; non-inferiority vs native `12/12`) | `FoldCoreVirtualMemoryLaws` (M22: `window_anchored_rebasing_bounded_rope_invariance`), `CoherenceLLMPlugAndPlayLaws` |
| **Platonic Portable Memory (`coherence_llm.portable`)** | Zero-Prefill MLA Transfer & Cross-Tokenizer Procrustes Alignment (`Gate 18`) | DeepSeek-V2-Lite Base→Chat MLA transfer `20/20` (incl. 3-bit KIVI, `raw R² = 0.874`); cross-tokenizer `Qwen3-8B ↔ Llama-3-8B` **`198/200 (99.0%)` Top-1 (`100%` Top-4)** at `D=128` on hidden states & native `M8` IR centroids | `PlatonicProcrustes`, `ZeroNNFrontierTheorems`, `OutOfSampleSpectralTransferLaws` (M18), `IsotropySNRTradeoffLaws` (M21) |
| **Lohe Dynamical Anatomy (`coherence_llm.anatomy`)** | Relative Residual Kick `||w_h||/||x||` ($\approx \Delta\theta_h$), `chart_phase` (`ORDERED`/`CRITICAL`/`DISORDERED`), & Mean-Bias Folding (`Gates 2, 7`) | Top-10% head impact **`AUC = 0.75–0.90`** across WikiText / ARC / GSM8K (replacing demoted `tau = 0.96/sqrt(d)` which scored `0.44–0.64`); static mean-bias fold cuts ablation damage **`2.3–18.5×`** vs zero-ablation at `k=64` | `CoherenceLLMPlugAndPlayLaws` (`meanBias_folding_pythagorean_optimality`), `AttentionResidualJacobianBridge`, `GeneralizedDirectedLoheField`, `PlatonicOscillatorBridge`, `Critical.lean` (`K_BKT` `.assumed`) |
| **Zero-Training Factoring & Compaction (`coherence_llm.optimize`)** | Physical `SplitUVFactoredLinear` (`Gates 13B, 16A Part 4`), Physical GQA Compaction (`compact_folded_kv_groups`), Lohe GGUF `imatrix`, Casimir ASVD (`M4`), & RR-KV (`M5`) | `15–30%` physical QK cut (`1.26×` Q/K microbench, zero calibration/training) beating uniform equal-param SVD by `+15pp` BoolQ & `+10pp` GSM8K; exact `<1e-4` logits parity after physical GQA compaction | `CoherenceLLMPlugAndPlayLaws` (`splitUV_ir_exactness_and_param_criterion`, `meanBias_folding_pythagorean_optimality`), `PlatonicProcrustes`, `FoldCurrentIntegrity` |
| **Resonant Healing (`coherence_llm.heal`)** | Zero-Backprop Closed-Form Analytical Tuning Fork + Zero-Drift Top-K Chord-KL Micro-TX (`Gates 3, 4`) | Cuts layer reconstruction error sharply (`o_proj 38.7% -> 11.9%`, `down_proj 24.8% -> 2.95%`), cuts step-0 grad norm `10×`, exact zero-drift (`dW = 0`) on pristine models, & automatic validation-gated rollback | `CoherenceLLMPlugAndPlayLaws` (`ridge_tuning_fork_optimality_and_zero_drift`, `topK_chordKL_nonneg_and_zero_drift`) |
| **Video DiT Modality (`modalities/video_dit/`)** | Exact Dead-Write Block Pruning (`MiniMax-H3`) | Block-49 exact dead-write pruning (`72/72` byte-identical, `25%` local FFN & Q/O rows removed) | Custody-Verified |

---

## Explicit Retractions & Scoped Negatives (Published Openly)

We do **not** hide failed mechanisms or bake them into default optimizers:
- **Legacy `tau = 0.96 / sqrt(d)` BKT screen (DEMOTED):** Scored `AUC = 0.44–0.64` on pre-LN transformers in Gate 2 because residual norm `||x_l||` grows `10–100×` with depth. Retired from `coherence_llm` in favor of relative residual kick `||w_h|| / ||x||` (preserved intact under `legacy/` for archival reproducibility).
- **Knife-Edge Lossy-Only KV Compression (`papers/knife_edge/`):** `0/6` clean decision flips recovered across 7 repair actuators on Gemma 4 26B; compressed-side fragility probe `AUC = 0.6167 < 0.75`. This is why `FoldKVCache` uses exact-shadow reversible unfold rather than lossy-only summaries.
- **Static Calibration-Ranked Dense MLP & MoE Pruning (`Gates 16B / 17B`):** Specializes to calibration domains at the direct expense of OOD Code/ARC, and dropped calibration routing mass does *not* predict downstream damage (`p ≈ 1e-6`). Excluded from default `coherence_llm.optimize` pipelines.
- **Other Withheld / Falsified Paths:** Anderson-IPR "fact crystals" (falsified under energy-matched controls in Gates 2–3); `Gate 17C` $\chi(\omega, l)$ spectroscopy (withheld due to double final norm + Nyquist artifact); `Gate 16A Part 5` OV antisymmetry depth trend after `diag(γ)` (`ρ = -0.208, p = 0.224`); contiguous time-averaged 2-level trees (dilute needles in Gate 13/14A); `Gate 18A Test 2` asymmetric Question→Chunk mean-pooled retrieval (`0/30`).
- **Pre-LN Formal Scope (`Foundation` `THESIS-TRANSFORMER`):** Lean 4 proves structural correspondence for post-LN sphere retractions and algebraic virtual-memory/Procrustes laws; pre-LN transformers are *not* claimed to be physically reciprocal oscillators without held-out interventional proof (`XFER-OSCILLATOR-IDENTIFICATION` remains `FRONTIER`).

---

## Install & Quick Verification

```bash
# Install editable package + CLI + dev tools
pip install -e ".[dev]"

# Built-in math & invariant self-check (CPU, <1s, zero downloads)
coherence-llm verify

# Inspect any HuggingFace model's RoPE UV/IR bands & virtual-memory projections (no weights downloaded)
coherence-llm info Qwen/Qwen3-8B

# Run full CPU end-to-end test suite (live HF Llama, Qwen3, GPT-2, FoldKVCache parity, IVF, 64K re-basing, PortableVault, SplitUV, mean-bias fold, and zero-leak checks)
pytest tests

# Run self-contained synthetic CPU quickstart (<2s, zero downloads)
python examples/quickstart.py

# Run real-model local Fold-KV vs MonoidFold vs Native demo
python examples/demo_5min_fold_kv.py --model Qwen/Qwen2.5-3B-Instruct --lengths 1024,2048,4096

# Build & test optional native Rust kernels (CPU-only; drop flags for Apple Silicon Metal)
cargo test --manifest-path clr_runtime_rs/Cargo.toml --no-default-features --features cpu-only
```

---

## Repository Layout

```text
coherence-llm/
├── coherence_llm/             # Clean, audited plug-and-play Python library & CLI
│   ├── model_adapter.py       # Architecture-agnostic HF introspection & honest KV projections
│   ├── anatomy/               # Lohe Dynamical Anatomy (||w_h||/||x|| kick, PR, UV/IR, chart_phase)
│   ├── memory/                # MonoidFoldCache (flat W+O(log T)), FoldKVCache (M7+M8), 3-bit KIVI, IVF, 64K re-basing, MLAFoldLayer, LivingCache
│   ├── portable/              # OutOfSampleCRTChart, CrossModelAligner, SHA-256 PortableVault
│   ├── optimize/              # SplitUVFactoredLinear, mean-bias fold, physical GQA compact, Lohe imatrix, Casimir ASVD, RR-KV
│   ├── heal/                  # Zero-Backprop Analytical Tuning Fork & Zero-Drift Top-K Chord-KL Micro-TX
│   └── cli.py                 # Unified CLI (`coherence-llm info | scan | imatrix | verify`)
├── CLAIM_THEOREM_MAP.yaml     # Machine-verified claim <-> Lean 4 theorem <-> Gate JSON <-> pytest map
├── tests/                     # End-to-end CPU unit, HF parity, claim, Lean-link, demo, and integrity tests
├── examples/                  # Self-contained quickstart & real-model radical-honesty Fold-KV demo
├── gates/                     # Frozen benchmark scripts (Gates 1–18 + v0.3.0 GPU qualification)
├── results/                   # Raw multi-family JSON artifacts (Gates 1–18 + local demo receipt)
├── audits/                    # Verbatim independent Claude Opus audits (Passes 1–3C)
├── papers/knife_edge/         # Pre-registered knife-edge KV falsification study
├── docs/anatomy/              # Deep technical anatomy references
├── modalities/video_dit/      # Video DiT exact dead-write pruning (MiniMax-H3)
├── clr_runtime_rs/            # Optional native Rust/Metal kernels (TQ3 / Q4 / RR-KV)
└── legacy/                    # Preserved archival clr_optimize & clr_runtime prototypes
```

---

## License, Stewardship & Ecosystem (`project-89/`)

- **Code:** Apache-2.0 ([`LICENSE`](LICENSE)). **Prose, Papers & Audits:** CC-BY-4.0. **Stewardship:** [`STEWARDSHIP.md`](STEWARDSHIP.md). **Citation:** [`CITATION.cff`](CITATION.cff).

| Repository | Scope |
|---|---|
| **[`project-89/coherence-lattice`](https://github.com/project-89/coherence-lattice)** | Thin workspace entry-point meta-repo (`.gitmodules`, `PROGRAM_MAP.md`, `CONVERGENCE_LEDGER.md`, portal `site/`) |
| **[`project-89/Foundation`](https://github.com/project-89/Foundation)** | Lean 4 formal proofs (**3,637 proven**, `0 sorry`) + `Living Mind` physics & lattice-physics experiments |
| **[`project-89/coherence-llm`](https://github.com/project-89/coherence-llm)** | **This repository** — Plug-and-play Lohe Anatomy, Reversible Virtual-Memory KV (`M7+M8`), Platonic Portable Memory, & Zero-Training Optimizations for standard LLMs |
| **[`project-89/llama.cpp-fold`](https://github.com/project-89/llama.cpp-fold)** | Companion C++/Metal/CUDA `llama.cpp` GGUF runtime fork (`--fold-kv` / `--fold-unfold`) |
| **[`project-89/platonic-manifolds`](https://github.com/project-89/platonic-manifolds)** | Zero-NN analytical representation geometry (`zero_nn`), Platonic Rotation & 3D molecular resonance |
| **[`project-89/geometry-of-consciousness`](https://github.com/project-89/geometry-of-consciousness)** | Falsifiable consciousness measurement framework for brains (EEG/ECoG) & transformers |
| **`project-89/living-mind`** | Pure-physics continuous-time coupled-oscillator organism (zero neural nets, zero PyTorch) |
