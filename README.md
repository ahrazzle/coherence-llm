# Coherence LLM (`project-89/coherence-llm`)

**Plug-and-play Lohe Dynamical Anatomy, Reversible Virtual-Memory KV (`M7+M8`), Platonic Portable Cross-Model Memory, and Audited Zero-Training Geometric Optimizations for standard HuggingFace LLMs.**

> **Core Ethos:** *No hype, all physics, math, and geometry.* Every mechanism in `coherence_llm` is backed by frozen benchmark scripts (`gates/`), raw multi-family JSON artifacts (`results/`), explicit negative/retracted results (`papers/knife_edge/`, `Gates 16B/17B`), verbatim independent Claude Opus adversarial referee audits (`audits/OPUS_PASS*.md`), and machine-checked Lean 4 theorems in [`project-89/Foundation`](https://github.com/project-89/Foundation) (**3,022 registered nodes**, `0 sorry`, standard axioms only).

---

## Plug-and-Play in 4 Lines

```python
from coherence_llm import anatomy, attach_fold_memory, PortableVault, optimize

# 1. Lohe Dynamical Anatomy scan (||w_h||/||x|| kick, RoPE UV/IR split, spectral PR — zero training)
report = anatomy.scan(model, calib_texts, tokenizer=tokenizer)

# 2. Reversible Virtual-Memory KV (M7+M8 streaming + 3-bit KIVI cold + clean IR radar + IVF + 64K re-basing)
with attach_fold_memory(model, block_size=32, k_unfold=8, cold_bits=3, index_mode="ivf", rebase_positions=True) as cache:
    out = model.generate(**inputs, past_key_values=cache, max_new_tokens=64)
    print(cache.memory_stats())

# 3. Gate 18 Platonic Portable Memory (Base->Chat MLA transfer & cross-tokenizer Procrustes charts)
vault = PortableVault.from_cache(cache, source_model="Qwen/Qwen3-8B")
vault.save("session_memory.npz")

# 4. Strictly audited zero-training optimizations (zero OOD-regressing static pruning by default)
optimize.apply_split_uv_factoring(model, cut_ratio=0.30)      # Gate 13B / 16A Part 4
optimize.fold_heads_mean_bias(model, report, k_total=32)      # Gate 2 / 7
```

---

## Certified Multi-Family Results (Opus Passes 1–3C, Zero Data Leakage)

| Pillar | Mechanism | Certified Result (5 Model Families up to 30.5B) | Formal Lean 4 Backing (`Foundation`) |
|---|---|---|---|
| **Reversible Virtual Memory (`coherence_llm.memory`)** | `M7+M8` 100%-Compressed Streaming + Clean Post-Quant Pre-RoPE IR / MLA Centroid Radar + 3-bit KIVI Cold (`Gates 15, 16A, 16B, 17A`) | Streaming identity `KL = 8.8e-4`; `20/20` S1N (`4–40%` depths), `17/20 (85%)` decoys, `WT dNLL +0.034` vs `0/50` static eviction; cross-family `>=90%` S1N at `k=4` on Qwen3-8B (`45/50` vs 4-bit Quest `7/50`, `p=7.5e-11`), Gemma 4 26B (`50/50` vs `3/50`, `p=1.4e-14`), Qwen3-30B-A3B (`27/30`), & DeepSeek-V2-Lite MLA (`23/30 -> 28/30`, `p=4.8e-7`) | `FlatFoldRuntime`, `FoldRuntimeNPDComposition`, `NestedFoldComplexity`, `RingBufferRoPEKVShareLaws` (M20), `FoldCoreGaugeCapitalBridge` (M23) |
| **Sub-Linear RG Indexing (`SphericalIVFIndex`)** | Semantic IVF over Pre-RoPE IR Centroids (`Gate 16A Part 3`) | `20/20` S1N at 32K scanning **`4.74×` fewer** nodes vs contiguous time-averaged tree `10/20` (`McNemar p = 0.0020`) | `FoldCoreGaugeCapitalBridge` (M23: Coherence Capital radar law) |
| **64K Position Re-Basing (`rebase_positions=True`)** | Window-Anchored Content-Frame Position Re-Basing (`Gate 17D`, 65,540 tok) | `12/12 (100%)` attending to **`0.39%`** of history with all rotary positions `< 2K` vs `0/12` window-only (`p = 4.9e-4`; non-inferiority vs native `12/12`) | `FoldCoreVirtualMemoryLaws` (M22: `window_anchored_rebasing_bounded_rope_invariance`) |
| **Platonic Portable Memory (`coherence_llm.portable`)** | Zero-Prefill MLA Transfer & Cross-Tokenizer Procrustes Alignment (`Gate 18`) | DeepSeek-V2-Lite Base→Chat MLA transfer `20/20` (incl. 3-bit KIVI, `raw R² = 0.874`); cross-tokenizer `Qwen3-8B ↔ Llama-3-8B` **`198/200 (99.0%)` Top-1 (`100%` Top-4)** at `D=128` on hidden states & native `M8` IR centroids | `PlatonicProcrustes`, `PlatonicSubspaceGeometry`, `FiberBundleBaseRouting`, `ZeroNNFrontierTheorems` |
| **Lohe Dynamical Anatomy (`coherence_llm.anatomy`)** | Relative Residual Kick `||w_h||/||x||` ($\approx \Delta\theta_h$) + Static Mean-Bias Head Folding (`Gates 2, 7`) | Top-10% head impact **`AUC = 0.75–0.90`** across WikiText / ARC / GSM8K (replacing demoted `tau = 0.96/sqrt(d)` which scored `0.44–0.64`); static mean-bias fold cuts ablation damage **`2.3–18.5×`** vs zero-ablation at `k=64` | `NormalizedResidualRetraction`, `GeneralizedDirectedLoheField`, `LoheContinuousDepthLimit`, `AttentionResidualJacobianBridge` |
| **Zero-Training Factoring (`coherence_llm.optimize`)** | Physical `SplitUVFactoredLinear` (`Gates 13B, 16A Part 4`) + Casimir ASVD (`M4`) + RR-KV (`M5`) | `15–30%` physical QK cut (`1.26×` Q/K microbench, zero calibration/training) beating uniform equal-param SVD by `+15pp` BoolQ & `+10pp` GSM8K | `IsotropySNRTradeoffLaws` (M21), `OutOfSampleSpectralTransferLaws` (M18) |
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

# Run full CPU end-to-end test suite (tests live HF Llama, Qwen3, GPT-2, FoldKVCache parity, IVF, 64K re-basing, PortableVault, SplitUV, mean-bias fold, and zero-leak checks)
pytest tests

# Run self-contained quickstart demo (CPU, <2s)
python examples/quickstart.py

# Build & test optional native Rust kernels (CPU-only; drop flags for Apple Silicon Metal)
cargo test --manifest-path clr_runtime_rs/Cargo.toml --no-default-features --features cpu-only
```

---

## Repository Layout

```text
coherence-llm/
├── coherence_llm/             # Clean, audited plug-and-play Python library & CLI
│   ├── model_adapter.py       # Architecture-agnostic HF introspection & honest KV projections
│   ├── anatomy/               # Lohe Dynamical Anatomy (||w_h||/||x|| kick, dtheta, PR, UV/IR)
│   ├── memory/                # FoldKVCache (HF Cache), 3-bit KIVI, clean IR radar, IVF, 64K re-basing
│   ├── portable/              # OutOfSampleCRTChart, CrossModelAligner, SHA-256 PortableVault
│   ├── optimize/              # SplitUVFactoredLinear, mean-bias head fold, Casimir ASVD, RR-KV
│   └── cli.py                 # Unified CLI (`coherence-llm info | scan | verify`)
├── tests/                     # End-to-end CPU unit, HF parity, and repo integrity tests
├── examples/                  # Self-contained quickstart scripts
├── gates/                     # Frozen benchmark scripts (Gates 1–18)
├── results/                   # Raw multi-family JSON artifacts (Gates 1–18)
├── audits/                    # Verbatim independent Claude Opus audits (Passes 1–3C)
├── papers/knife_edge/         # Pre-registered knife-edge KV falsification study
├── docs/anatomy/              # Deep technical anatomy references
├── modalities/video_dit/      # Video DiT exact dead-write pruning (MiniMax-H3)
├── clr_runtime_rs/            # Optional native Rust/Metal kernels (TQ3 / Q4 / RR-KV)
└── legacy/                    # Preserved April–July clr_optimize & clr_runtime prototypes (archival)
```

---

## License, Stewardship & Ecosystem (`project-89/`)

- **Code:** Apache-2.0 ([`LICENSE`](LICENSE)). **Prose, Papers & Audits:** CC-BY-4.0. **Stewardship:** [`STEWARDSHIP.md`](STEWARDSHIP.md). **Citation:** [`CITATION.cff`](CITATION.cff).

| Repository | Scope |
|---|---|
| **`project-89/coherence-lattice`** | Thin workspace entry-point meta-repo (`.gitmodules`, `PROGRAM_MAP.md`, `CONVERGENCE_LEDGER.md`, portal `site/`) |
| **`project-89/Foundation`** | Lean 4 formal proofs (**3,022** nodes, `0 sorry`) + `Living Mind` physics & lattice-physics experiments |
| **`project-89/coherence-llm`** | **This repository** — Plug-and-play Lohe Anatomy, Reversible Virtual-Memory KV (`M7+M8`), Platonic Portable Memory, & Zero-Training Optimizations for standard LLMs |
| **`project-89/llama.cpp-fold`** | Companion C++/Metal/CUDA `llama.cpp` GGUF runtime fork (`--fold-kv` / `--fold-unfold`) |
| **`project-89/platonic-manifolds`** | Zero-NN analytical representation geometry (`zero_nn`), Platonic Rotation & 3D molecular resonance |
| **`project-89/geometry-of-consciousness`** | Falsifiable consciousness measurement framework for brains (EEG/ECoG) & transformers |
| **`project-89/living-mind`** | Pure-physics continuous-time coupled-oscillator organism (zero neural nets, zero PyTorch) |
