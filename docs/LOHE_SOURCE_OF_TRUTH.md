---
# PROJECT 89 DOCUMENT METADATA
doc_id: lohe-compression-source-of-truth-001
version: 2.6.1
last_updated: 2026-11-26
status: open-source-canonical-post-opus-pass4
author: Michael Sharpe, Antigravity
contributors: [Claude Opus (Adversarial Referee — Passes 1A/1B/1C/2/3A/3B/3C, Pre-Run 19C & Pass 4 Gate 19C)]
parent_docs:
  - doc_id: root-index-001
    relationship: unifies
child_docs:
  - doc_id: lohe-compression-registry-001
    relationship: indexes
related_docs:
  - doc_id: coherence-lattice-open-source-publishing-plan-001
    relationship: coordinates
  - doc_id: coherence-lattice-convergence-ledger-001
    relationship: coordinates
  - doc_id: gate19c-preregistration-001
    relationship: coordinates
domain: intelligence
sub_domain: compression
keywords: lohe, coupled-oscillators, transformer-anatomy, gauge-bundles, fold-kv, clr-repair, source-of-truth, ir-radar, moe-carving, mla, platonic-memory, lohecore
last_sync: 2026-11-26
sync_notes: v2.6.0 prepares the program for open-source release under project-89/coherence-compression (patent hold lifted per program open-source decision) and incorporates EVERY P0/P1 finding from Claude Opus Pass 3A (LoheCore Gate 19/19B retired), Pass 3B (Gates 16A, 17A/B/C/D, 18A/B — withholding 17C completely, dropping index 35 from 16A settling, downgrading diag(γ) OV depth, relabeling query-agnostic SnapKV-style), and Pass 3C (Gate 16B Gemma 4 + Qwen3-30B-A3B — cross-family radar robustness, MoE specialization trade-offs, Gemma checkpoint provenance & Qwen router double-softmax caveats). Records Gate 19C (Opus pre-run reviewed v1.0.1) Stage 2 & Stage 1A results with Stage 1B + post-run audit in flight.
---

# Coherence Lattice / Lohe Transformer Program — Single Source of Truth (v2.6.0)

> [!NOTE]
> **OPEN-SOURCE RELEASE CANDIDATE (v2.6.0 — Post-Opus Passes 1–3C).**
> Previously held under internal provisional review (prior U.S. Provisional `64/031,983` noted for historical record); now cleared for open-source publication as **`project-89/coherence-compression`** (paired Anatomy + Compression Stack) alongside **`project-89/llama.cpp-fold`** and future **`project-89/lohecore`** per [`OPEN_SOURCE_PUBLISHING_PLAN.md`](README.md#coherence-lattice-ecosystem-project-89).
>
> **Audited Standing:** Every script and raw JSON from Gates 1–19B has undergone multi-pass independent adversarial review by Claude Opus (`docs/analysis/OPUS_*.md`). Every P0/P1 defect, scope boundary, retraction, and contrary result is stated explicitly inline below.

**Evidential Tier Vocabulary (strictly separated):**
- **PROVEN (Lean 4)** — Machine-checked in canonical `foundation-main` (0 `sorry`), with exact architectural premises stated.
- **ALGEBRAIC IDENTITY** — Exact linear-algebraic or group-theoretic identity (not Lean-checked unless noted).
- **MEASURED** — Artifact-backed, multi-sample empirical result on named checkpoints with explicit controls.
- **PRELIMINARY** — Artifact-backed initial signal with known small-N, single-seed, single-passage, or missing-baseline limits; requires scaling before paper claims.
- **HYPOTHESIS** — Motivated physical framing or untested extrapolation.
- **BOUNDED-NEGATIVE / DEAD** — Falsified or ceiling-bounded path; retained permanently so compute is never wasted re-proposing it.

---

## 1. The Unified Paradigm (Scoped Precisely to Actual Architectures)

The program models transformer forward passes through a **dynamical-geometric design frame**—asking how representations move, which symmetries exist, and where compressibility breaks down:

1. **Hypersphere Retraction vs. Pre-Norm Residual Growth — [PROVEN (Lean 4) for post-LN/normalized shell; SCOPED for pre-LN]:**
   - `NormalizedResidualRetraction.lean` proves that `Norm(x + Δx)` is an exact retraction Euler step on $S^{d-1}$ with a quadratic defect bound.
   - **Critical architectural boundary (Opus B2):** Modern checkpoints (GPT-2, SmolLM2, Qwen3, Llama, Gemma) are **pre-LN**: $x_{l+1} = x_l + f(\text{Norm}(x_l))$. Their residual stream is *not* re-projected onto a fixed-radius sphere after each addition—its norm $\|x_l\|$ grows $10\times$–$100\times$ with depth, and RMSNorm's learned per-element gain $\gamma$ defines an ellipsoid unless absorbed into downstream weights. What lives on the normalized shell is the **sublayer input** $\hat{x}_l = \text{Norm}(x_l)$, and a head's directional effect scales inversely with the local residual radius $\|x_l\|$.
2. **Directed Matrix-Coupled Lohe Transport — [PROVEN structurally (`GeneralizedDirectedLoheField.lean`) / FRONTIER as physical identity]:**
   - Tangential single-head attention equals a directed, non-reciprocal, state-dependent matrix-coupled Lohe field (`tangentialAttention_eq_generalizedDirectedLoheField`) with $O(d)$ common-isometry covariance (`tangentialAttention_commonIsometry`).
   - **Honest scope:** Because attention is non-reciprocal ($Q \neq K$), causally masked, and state-dependent, classical symmetric Kuramoto/Lohe synchronization and Equilibrium Propagation theorems do **not** transfer as corollaries. `XFER-OSCILLATOR-IDENTIFICATION` remains an open frontier claim (0 Lean nodes).
3. **RoPE as a Discrete $U(1)^{d_h/2}$ Connection — [ALGEBRAIC IDENTITY]:**
   - Rotary Position Embedding acts by block-diagonal 2D rotations $R(m\theta)$ giving exact relative-position covariance $q_m \cdot k_n = q \cdot R((n-m)\theta) k$, exact inverse-RoPE content transport, and exact within-bin cumulant conjugation $q^\top R\Sigma R^\top q = (R^\top q)^\top \Sigma (R^\top q)$.
4. **Reparameterization Symmetries & Architectural Symmetry Breaking — [ALGEBRAIC IDENTITY]:**
   - Per-head / per-GQA-group $W_V \leftrightarrow W_O$ admits an exact $GL(d_h, \mathbb{R})$ reparameterization redundancy (untouched by RoPE).
   - Global $O(d_{\text{model}})$ residual invariance is **already broken by the architecture** (elementwise SwiGLU/GELU activations and per-coordinate norm gains $\gamma$) prior to training, and further concentrated onto an anisotropic empirical subspace during training.
5. **Compressibility as a Regime-Dependent Phenomenon — [MEASURED (scoped to Gemma 4 26B, single closure) / HYPOTHESIS generally]:**
   - On Gemma 4 26B-A4B-it (16K context, `closure_l5kv0_free_energy_g1024`, $n=26$ samples, 4 clean knife-edge positions), ordered/repeated content folded cleanly while knife-edge decision positions broke across all 7 tested repair actuators and 5 merge granularities ($g \in \{4..1024\}$, 0/6 flips recovered), and all 4 compressed-side detectors failed (differential probe `G4` AUC `0.6167 < 0.75`). This is a **scoped empirical refutation** of the tested lossy summary/gate families on one model (Qwen3-8B showed 0/6 flips on the same passages), motivating—not proving universally—a dual hot-summary + exact-unfold architecture.

---

## 2. Dynamical Anatomy & Observability Atlas (Audited Nov 2026)

| Organ / Observable | Exact Definition | Audited Tier & Honest Evidence (Including Confounds) | Source Artifact |
|---|---|---|---|
| **Relative Write Magnitude & Geodesic Angle ($\Delta\theta_h \approx \|w\|/\|x\|$)** | $\Delta\theta_h = \arctan(\|w_\perp\|/(\|x\| + w_\parallel))$ vs. relative write norm $\|w\|/\|x\|$ | **PRELIMINARY (2 models, needs mean-ablation & CIs):** On GPT-2 (144 heads vs. EXP-98 zero-ablation GT, 17 unsafe), `dtheta` achieves AUC **0.8504–0.8532** ($r = +0.312$–$+0.318$), **nearly identical to plain relative write norm `||w||/||x||` (AUC `0.8476`, $r = +0.298$)** and `||w_perp||/||x||` (`0.8527`), while far stronger than `|w_par|/||x||` (`0.6989`, $r = +0.002$) and raw unnormalized norms (`0.50–0.59`). On SmolLM2-135M (90 zero-ablated heads, **only 6 unsafe**, 95% CI $\approx [0.77, 1.0]$), `dtheta` reaches AUC **0.9187** ($r = +0.444$, $p = 1.18\times 10^{-5}$). *Note:* below-0.5 AUCs (`radial_cos_abs` `0.2835`) equal `0.7165` when sign-flipped. *Conclusion:* Dividing by residual radius $\|x\|$ drives the gain; geodesic tangent refinement gives a small additional edge over total relative norm and cleanly demotes the old $\tau = 0.96/\sqrt{d}$ screen. | `results/lohe_dynamical_anatomy_20261124.json`, `results/verification_controls_20261124.json` |
| **Radial-Dominated Head Scalar Folding** | Replace head write with mean scalar gain $\bar{\alpha}_h x$ (`alpha_rad_mean * x`) | **PRELIMINARY (2 models, $k \le 8$ only):** Max radial fraction is 0.47–0.51 (no "purely radial" heads exist). Cuts zero-ablation $\Delta\text{CE}$ at $k=4, 8$ on both models (GPT-2 $k=4$: `+0.1069 → +0.0612`, `-42.8%`; SmolLM2 $k=4$: `+0.0454 → +0.0357`, `-21.4%`), **but worsens damage at $k=12$ on SmolLM2** (`+0.213 → +0.260`, ratio `0.818`). | `results/lohe_dynamical_anatomy_20261124.json` |
| **Hodge ($S_l / A_l$) Depth Atlas & Radial Fraction** | Decompose tangent linear fit $J_l = S_l + A_l$ (Nov 24 local) vs. `diag(γ)`-corrected $W_O W_V$ sym/antisym split (Gate 16A Part 5) | **FALSIFIED / NON-SIGNIFICANT AFTER `diag(γ)` (Opus Pass 3B):** Tangent Jacobian fits were null on SmolLM2 ($r=-0.192, p=0.32$) and non-significant on GPT-2 ($r=-0.536, p=0.089$). Gate 16A Part 5 tested Qwen3-8B with exact `diag(γ_input_layernorm)`: the depth correlation **does not survive** (`raw ρ = -0.377, p = 0.023 -> diag(γ) ρ = -0.208, p = 0.224`). Demoted. | `results/gate16a_opus_closure_streaming_and_semantic_tree_20261125.json` |
| **Anderson-IPR MLP Localization** | $\text{IPR}_c = N\sum_t a_c^4 / (\sum_t a_c^2)^2$ | **FALSIFIED (Gates 2 & 3):** Contradictory across GPT-2 vs. SmolLM2 locally, and cleanly falsified under exact energy matching (`<1–3.6%`) on Qwen3-8B (Gate 2) and 5-seed SmolLM2 / 3-seed Qwen3-8B OOD locking controls (Gate 3: `Δmargin = -0.001`, `Δacc = 0.00pp` vs. random lock). Permanently retired. | `results/gate2_lohe_anatomy_qwen3_8b_20261124.json`, `results/gate3_ipr_clr_ood_qwen3_8b_20261124.json` |
| **Chart-Phase Atlas & Knife-Edge Separatrices** | Key-correlation decay exponent $\eta$ (`chart_phase.py`); differential probe `G4` | **MEASURED-CONFIRMED (single model: Gemma 4 26B, 60,480 charts, $n=26$ probe samples):** Carrier L17/L23 92–94% ORDERED, 1–2% CRITICAL; L5 93% DISORDERED; `G4` AUC `0.6167` (refuted). | `papers/knife_edge/paper.md` |
| **Per-Weight vs. Full-Layer Granularity** | Uncentered second-moment SVD at $2\times d_{\text{total}}$ on $W_O$/$W_Q$ vs. full layer output | **MEASURED (SmolLM2-360M, GPT-2):** Per-weight $W_O$/$W_Q$ compresses 10.0% physical params (2.58× Q+O FLOPs, $\Delta +0.097$); full-layer residual bottlenecks hit a physics wall ($\Delta +1.92$ to $+6.06$). | `fiber_bundle_compression/PARADIGM_SHIFT.md` |

*Checkpoint Provenance Note (Opus B3):* The SmolLM2-135M experiments used the frozen local checkpoint from the Sept 5 repair custody directory (SHA-verified stock `HuggingFaceTB/SmolLM2-135M` weights per `repair_precision_preregister.py`), with `n_eval=8` sequences (`base_ce = 3.5790`) in `lohe_dynamical_anatomy_20261124.json` and `n_eval=4` (`base_ce = 3.2014`) in `verification_controls_20261124.json`. Full replication on fresh HF download + unified eval split is required prior to publication.

---

## 3. Compression Mechanisms, Audits & Dead Paths

### A. Active Mechanisms (Audited Tiers & Honest Byte Accounting)

| ID | Mechanism | Axis | Tier | Audited Numbers & Explicit Scope / Caveats | Code / Artifact |
|---|---|---|---|---|---|
| **M1** | **Relative-Norm / $\Delta\theta_h$ Head Pruning + Radial Scalar Fold ($k \le 8$)** | Attention Size & KV | **PRELIMINARY** | AUC `0.850–0.853` (GPT-2, vs. `0.848` `||w||/||x||`); `0.919` (SmolLM2, 6/90 unsafe). Needs full-model mean-ablation, multi-corpus CIs. Replaces demoted radial-cosine $\tau = 0.96/\sqrt{d}$. | `scripts/analysis/lohe_dynamical_anatomy_exp.py`, `results/verification_controls_20261124.json` |
| **M2** | **Power-Ranked MLP Channel Pruning ($\mathbb{E}[h^2]$) & MoE Expert Pruning** | MLP/MoE Size | **MEASURED / SHIPPED** | Channel 20% $\to \Delta +0.11$ post-repair (Qwen3-8B); MoE expert 20% $\to \Delta +0.043$ (OLMoE, Gemma 4 26B). | `clr_optimize/channels.py`, `clr_optimize/moe.py` |
| **M3** | **5-Axis Continuous-CLR v3 + Physical Layer/Head/Expert Compaction** | Multi-Axis Size | **MEASURED / SHIPPED** | Qwen3-8B v3: `3.84 GiB` Q3_K_M @ `40.6 t/s`; physical layer compaction `0.00` CE drift on smoke. | `clr_optimize/continuous_clr.py`, `clr_optimize/compaction.py` |
| **M4** | **Uncentered Casimir ASVD + `FactoredLinear` ($W_O$, $W_Q$)** | Attention Size & FLOPs | **MEASURED / SHIPPED** | SmolLM2-360M: `10.0%` physical param cut, `2.58×` Q+O FLOPs, $\Delta +0.097$, zero training. | `clr_optimize/asvd.py`, `clr_optimize/export.py` |
| **M5** | **CLR Mixed-Bit KV Quantization + Random Rotation (RR)** | KV Memory | **MEASURED / SHIPPED** | Qwen3-8B: `2.4–2.8` bit avg KV (`83–85%` KV savings); small negative $\Delta\text{loss}$ (`-0.002`) is within noise floor (needs CI). | `clr_optimize/kv.py`, `llama.cpp`, `clr_runtime_rs` |
| **M6** | **Weight Quantization (Q3_K_M + CLR imatrix; Rust TQ3 / Q4)** | Weight Size | **MEASURED / SHIPPED** | Qwen3-8B: `15.27 GiB` BF16 $\to$ `2.8–3.8 GiB` (`4.0–5.5×`, note stock Q3_K_M alone is ~4×); Gemma 4 26B: `10.2–11.33 GiB` @ `49–51.7 t/s`. | `clr_optimize/imatrix.py`, `clr_optimize/weights.py`, `clr_runtime_rs` |
| **M7** | **$O(\log T)$ Monoid Fold-KV + Reversible Index-Triggered Unfold** | Long-Context KV & Decode | **MEASURED / SHIPPED** | Gemma 4 26B hybrid (5/30 full-attn layers fold, so flat decode is partly architectural): flat `44.5–46 t/s` (`2K→524K`) & `13.2 GB RSS` (`2K→524K`, ~`1M` noisy); $T \le W$ byte-identical; unfold matches stock needle ceiling (`6/9` exact, `9/9` first-token; `Ahab@16K_k3` `9/9`). | `project-89/llama.cpp-fold` (`df149494900e`), `FOLD_RUNTIME_README.md` |
| **M8** | **$U(1)$ RoPE UV/IR Key-Plane Drop ($\theta_m B \ge \pi/2$)** | Folded KV Size | **PRELIMINARY (1 model, 1 passage, 64 tok)** | Drops `28.1%` ($B=32$, `46/64`) to `40.6%` ($B=128$, `38/64`) of folded key dims analytically. At $B=128$: **157.5× folded-region / ≈4.8× whole-cache** ($T=1284, S=4, W=256$) vs. `126.0×` folded full-dim, costing `+0.0027` NLL (`0.1043` vs `0.1016`), `+0.0010` KL_mean (`0.0562` vs `0.0552`), `57/64` vs `56/64` top-1. Needs 50+ passages & equal-byte baselines. | `scripts/analysis/rope_uvir_gqa_fiber_fold_exp.py`, `results/verification_controls_20261124.json` |
| **M9** | **Query-Prior-Weighted GQA Multi-Atom Fold (SnapKV-class)** | Folded KV Fidelity | **PRELIMINARY (1 model, 1 passage, 64 tok)** | **Causal caveat (Opus B4):** Warm queries (`pos 1267–1282`) are causal w.r.t. eval (`1284–1348`) but *not* available when `[4:1028]` exits a streaming ring window—this is SnapKV-class query-aware folding. **Whole-cache bytes (Opus B5):** `m=4` is **7.9× folded / ≈3.3× whole-cache** (`ΔNLL +0.0346`, `KL_p90 0.0674`); `m=8` is **3.9× folded / ≈2.5× whole-cache** (`ΔNLL +0.0076`, `KL_med 0.0108`). Note: unweighted joint $(K,V)$ gave virtually the same error as K-only (`0.0631` vs `0.0661`, K-only better `p90`); query-prior weighting drove the gain. Does **not** yet close Qwen3-8B Stage-1. | `scripts/analysis/rope_uvir_gqa_fiber_fold_exp.py`, `results/verification_controls_20261124.json` |
| **M10** | **Exact Dead-Write Pruning on Video DiTs (MiniMax-H3 A3)** | Video DiT Size | **MEASURED (Singapore 4×A100)** | Block-49 zero-gated text writes allow `25%` local FFN & Q/O removal with `72/72` byte-identical outputs (unfused Python slower). | `video-coherence-compression/` |

### B. Bounded Negatives & Dead Paths (Retained Permanently)

- **Linear Wilson-Loop Projection & Joint `W_O W_Q` Surgery (A/B/C):** DEAD (`WILSON_SURGERY_RESULTS.md`).
- **Full Residual-Stream Bottleneck / Torus Autoencoders ($k=5..50$):** DEAD post-hoc (`PARADIGM_SHIFT.md`).
- **Winding Distillation & GIT v1–v8:** DEAD / NEGATIVE (`GIT_NEGATIVES_HANDOFF.md`).
- **Fisher-Information Compression Basis:** DEAD (SVD wins cleanly).
- **Unfused Activation-Sparse MLP (`index_select` / block-sparse):** DEAD until fused Metal/CUDA kernel (Python prototype lost `0.62×` vs. dense).
- **Compressed-Side Fragility Gates (`G1–G4`) & Static Owner-Agreement Authorizers (`R38–R48`):** FALSIFIED / NO-GO.
- **Per-Query-Head FP32 Mode Dictionaries (Stage-1 Storage):** STORAGE NO-GO (`2.78×` native bytes; 8-mode nonlinear mechanism supported on Qwen3-8B).
- **Unconditional BKT Claim for $\tau = 0.96/\sqrt{d}$ & Video DiT Static Screen:** FALSIFIED / DEMOTED (`CLAIM_LEDGER.md`, `MOTIF_GEOMETRIC_FOLD_TRANSFER.md`).
- **Rank-2 Single-Layer "Zero Loss" Claim:** WITHDRAWN (`CLAIM_LEDGER.md`).
- **Uniform All-Layer 50% $d_V$ Cut on $d_h=64$ Models:** BOUNDED (`+0.66–0.91` CE; note balanced $GL(d_h)$ lost to orthogonal $O(d_h)$ at $d_V=8$ on GPT-2: `3.133` vs `3.074`).

---

## 4. Orthogonal Stacking Matrix (Honest Whole-System Accounting)

| Budget | Governing Mechanisms | Measured Stack Today | Mandatory Accounting Rules |
|---|---|---|---|
| **1. Weight Size (GiB)** | M1 + M2 + M3 + M4 + M6 | **Stack A (MEASURED per model):** Gemma 4 26B `11.33 GiB` @ `49 t/s`; Qwen3-8B `2.8–3.8 GiB` (`4.0–5.5×` vs `15.27 GiB` BF16). | Always compare against **stock Q3_K_M** (~4× baseline) to isolate CLR's marginal gain; use consistent **GiB** throughout. |
| **2. Long-Context KV Memory** | M5 × M7 × M8 × M9 | **Gemma 4 hybrid Fold+RR:** flat `44.5–46 t/s`, `13.2 GB RSS` (`2K→524K`). **M8/M9 (SmolLM2 135M, $T=1284$):** `2.5×–4.8×` **whole-cache** (`3.9×–157.5×` folded-region only). | Always report **whole-cache** bytes (`sinks + window + folded + archive`) alongside folded-region ratios, and benchmark against equal-byte **StreamingLLM, KIVI (4-bit), SnapKV, H2O**. |
| **3. Per-Token Decode Compute** | Physical head/layer/expert removal (M1–M3) + `FactoredLinear` (M4) + fused MoE sparse Metal kernel | Bandwidth-bound wins measured (`49–55 t/s`). Dense sparse-MLP kernel **unshipped**. | **Stack A × Stack B partial evaluation** ran on `T > 16K` long-context tasks in Gates 14A/14B (`W4-experts` + MoE carving + live IR-Radar), while short tasks (`<=384` tok) were Stack-A-only; full physical end-to-end GGUF/Metal deployment remains unshipped. Never multiply weight ratio × KV ratio into a fake total ratio. |

---

## 5. Resynchronization & Training Frontiers (Audited)

1. **CLR Resynchronization (`clr-a9` / `shannon_recovery.py`) — [ACTIVE FRONTIER, CONFOUNDS EXPLICIT]:**
   - **Gemma 4 26B-it v12 Caveat (Opus §3):** The uncompressed baseline WikiText-2 PPL of `275.67` on an instruction-tuned checkpoint strongly indicates chat-template/domain mismatch; recovery to `43.45` therefore conflates repair with domain adaptation of an IT model (matching v12's long-tail factual corruption). Must be re-evaluated with proper chat template or on the base model before publishing as "6.34× beyond-baseline recovery."
   - **Nov 24 SmolLM2-135M Micro-Transaction & IPR Controls (Honest Reading):**
     - *Active-support $\lambda_2$:* Pure bug fix excluding dead vertices (`0.000 → 0.1094` post-damage; converges to `0.080–0.082` across all arms including plain Adam, so it is a hygiene fix, not an arm discriminator).
     - *Micro-step transactions + LR halving:* Effectively prevents the plain-Adam overfitting/divergence (`val_trace` `1.936 → 2.82`) and whole-run abort no-ops from the Sept 5 audit. However, `+117.9%` in-domain ARC recovery includes fine-tuning gain (no pristine+same-steps control yet), and IPR-lock (`117.9%`) did not beat random-lock (`115.7%`).
     - *OOD Control (`ipr_ood_forgetting_control_20261124.json`):* Pruning *lowered* raw ARC answer NLL (`3.918 → 3.381`), making raw NLL delta vs. damaged an invalid forgetting metric (the `fact_recovery_pct` sign-guard bug in `ipr_locked_clr_repair_exp.py` has been fixed). On the meaningful **correct-token margin** metric (1 seed, 48 items, no CI yet), IPR-lock edged random-lock by `+0.014` (`-1.638` vs `-1.652`, unlocked `-1.718`) at `70.4%` vs `71.4%` prose recovery. Requires 5+ seeds, pristine+steps control, and micro-tx-only ablation before claiming a real IPR-locking gain.
2. **Fold-Aware Training (`fold_aware_finetune.py`) — [MEASURED]:**
   - Differentiable parallel-fold surrogate (zero straight-through bias, no RL) recovering `42–62%` of fold quality loss at `+5.7%` full-KV PPL.

---

## 6. Lean 4 Formalization Map (`project-89/Foundation`)

Canonical Lean repository (`project-89/Foundation`, live `origin/main = 9106e0eb4`): **3,022 registered nodes (`3,021` proven, `1` assumed `K_BKT = 2/π`, `0 sorry`, standard axioms only)** — note: in-repo `coherence_lattice/foundation/` is a historical decoy checkout and must not be treated as canonical `main`.
- **Proved Transformer / Lohe / Spin-Fiber Modules (`Foundation/Rung0_Substrate/`):** `GeneralizedDirectedLoheField`, `NormalizedResidualRetraction` (post-LN scope), `LoheContinuousDepthLimit`, `BridgeLohe`, `AttentionResidualJacobianBridge`, `FlatFoldRuntime`, `WeightedDirectedQuotient`, `ApproximateLockedQuotient`, `NPDGeometricCoarsening`, `NestedFoldComplexity`, `FoldRuntimeNPDComposition`, `FoldCurrentIntegrity`, `CoherenceShannonRepair`, plus new Wave 3/4 modules (`HopfBellObstruction`, `DicyclicDihedralObstruction`, `FrobeniusSchurObstruction`, and staged `PlatonicProcrustes` / `OrthogonalHubFactorization`).
- **Open Program Frontiers (0 Lean nodes):** `XFER-OSCILLATOR-IDENTIFICATION`, `XFER-COMPRESSION-GEOMETRY`.

---

## 7. Validation Gates Status & Remaining Open Items (Post-Opus Pass 2, 2026-11-25)

Original Nov 24 gates status (executed across Gates 1–15; full audit in `docs/analysis/OPUS_FULL_CODE_AND_RESULTS_AUDIT_2026-11-25.md`):
1. **M1 ($\Delta\theta_h$ vs `||w||/||x||`):** **EXECUTED (Gate 2, SmolLM2-135M + Qwen3-8B, 3 corpora, zero & mean ablation).** Remaining open: Llama-3-8B replication & token-level bootstrap variance.
2. **M8/M9 (UV/IR + Fold/Radar):** **EXECUTED (Gates 1, 5, 6, 8, 11A-v2, 12, 13, 14A, 14B, 15 across 4 model families up to 30.5B).** Remaining open: true global observation-window SnapKV & H2O equal-byte baselines, exact-KV/KIVI3 ceiling arm on the `n=50/30` Gate 15A suite, partial-`k` oracle scoring-index check, clean post-quant IR mask re-run on Gemma 4 & Qwen3-30B at `n=50`, and true streaming (compressed-prefill) eval.
3. **CLR Repair (R1) & MoE Carving (M12):** **EXECUTED (Gates 3, 4, 7, 10, 11B, 12, 14A, 14B, 15B).** Remaining open: Gemma-IT chat-template PPL re-eval, **mass-matched** random expert-drop + published frequency-pruning baselines with `n>=100` generative GSM-EM and out-of-domain CE, format-disjoint random controls on dense Qwen3-8B & pure-MoE Qwen3-30B, and calibrated non-BoolQ replacement on base Gemma 4.
4. **Open-Source Release Status:** Cleared for open-source publication as **`project-89/coherence-llm`** (`Apache-2.0` code / `CC-BY-4.0` prose) paired with **`project-89/llama.cpp-fold`** (`MIT`).

---

## 8. GPU Scale-Up Verdict — Opus Gates 1–3 Executed on Cloud Blackwell G4 & L4 (2026-11-24, v2.1.0)

Executed all three Opus-specified validation gates across official stock `HuggingFaceTB/SmolLM2-135M` (`sha256=37c6ffb2240575bb`) and `Qwen/Qwen3-8B` (`sha256=130d597c1ee3c743`) using Google AI Ultra GPUs (`NVIDIA RTX PRO 6000 Blackwell 95 GiB` + `2x NVIDIA L4 22 GiB`; total spend `4.46` CUs; all VMs terminated). Raw artifacts:
- `results/gate1_causal_fiber_fold_qwen3_8b_20261124.json`
- `results/gate2_lohe_anatomy_qwen3_8b_20261124.json`
- `results/gate3_ipr_clr_ood_qwen3_8b_20261124.json`

### Gate 1 — Streaming-Causal Fiber-Bundle KV Fold vs. Equal-Byte Baselines (`Qwen/Qwen3-8B`, 50 passages @ 2K + 16 passages @ 8K, 4,224 scored tokens)
- **Harness verified:** `exact_patch_check` matches unpatched `Qwen3-8B` (`ΔNLL = +0.0006 [-0.0008, +0.0020]`, `KL = 0.0007`, `top1 = 98.5%`).
- **Validated (`M8` UV-drop + Causal Past Prior + Joint $(K,V)$ over K-only):**
  - Analytical $U(1)$ RoPE UV-drop (`uvir_drop`) matches or numerically improves over full-dim folding at zero NLL cost (`uvir_drop_B32_m1 - content_B32_m1 = -0.0011` @ 2K, `-0.0104 [-0.0235, +0.0011]` @ 8K; `gqa_joint_kv_B32_m4_uvir_drop_causal` raises whole-cache ratio `6.53× -> 7.09×` at 8K with `Δ = -0.0019 [-0.0053, +0.0012]` nats).
  - Strictly streaming-causal past-window prior `[e, e+64)` beats uniform folding (`-0.1382 [-0.181, -0.099]` @ 2K, `88%` wins; `-0.1071 [-0.165, -0.052]` @ 8K, `93.8%` wins) and sits within `+0.010–0.019` nats of the non-causal warm-query oracle (95% CI crosses zero at both lengths).
  - Joint $(K,V)$ fiber coupling significantly beats K-only at equal bytes at 2K (`-0.0228 [-0.0346, -0.0124]`, `78%` wins; `-0.0069 [-0.0178, +0.0052]` at 8K).
- **Decisive Boundary / Falsification (Zero-Shot `+log(B)` Centroid Folding vs. Equal-Byte Eviction & KIVI):**
  - At equal whole-cache bytes (`4.47×` @ 2K, `6.55×` @ 8K), **causal SnapKV exact-token eviction** (`ΔNLL = +0.0762` @ 2K, `+0.0535` @ 8K) beats `gqa_joint_kv_B32_m4_causal` (`+0.1816` / `+0.1585`) by **`+0.105` nats** (95% CI strictly positive at both lengths; folding wins only `6–12%` of passages).
  - At $m=1$, `uvir_drop_B32_m1` (`+0.4037` @ 2K, `+0.3683` @ 8K) is significantly worse than `streaming_llm_evict` (`+0.3285` / `+0.2966`) by `+0.072–0.075` nats.
  - `int4_kivi_approx` (`3.60×` whole-cache @ 8K) is near-lossless (`ΔNLL = +0.0059 [-0.0039, +0.0152]`, `KL = 0.0062`, `top1 = 96.3%`).
  - **Physics conclusion:** On an unadapted 8B model, assigning blurred averaged centroids full `+log(B)` softmax mass steals attention weight from sharp exact tokens. Zero-shot KV compression is dominated by **causal SnapKV exact-token selection + 4-bit KIVI**; monopole/centroid folding requires **R2 fold-aware adaptation** (or non-mass-inflated background storage) to beat eviction.

### Gate 2 — Multi-Corpus Lohe Anatomy (`SmolLM2-135M` all 270 heads + `Qwen3-8B` 288 stratified heads, 3 corpora, zero & mean ablation)
- **Relative residual write norm (`dtheta` $\approx \|w\|/\|x\| \approx \|w_\perp\|/\|x\|$) validated across 3 corpora & both ablation types:**
  - Stock `SmolLM2-135M` (270/270 heads): `top10_AUC = 0.89–0.90` (zero) and `0.85–0.89` (mean) across WikiText / ARC / GSM8K, vs. `|cos|` `0.44–0.62` and raw `||w||` `0.43–0.55`.
  - `Qwen3-8B` (288/1,152 heads): `top10_AUC = 0.75–0.81` (zero) and `0.73–0.82` (mean) across WikiText / ARC / GSM8K, vs. `|cos|` `0.60–0.64` and raw `||w||` `0.51–0.71`.
  - `dtheta`, `||w||/||x||`, and `||w_perp||/||x||` are statistically indistinguishable to 3 decimal places on both models — confirming the governing invariant in pre-norm transformers is **depth-invariant relative residual perturbation $\|w_h\|/\|x\|$**.
- **Radial scalar folding vs. constant mean-vector bias folding:**
  - On `Qwen3-8B`, pruning + radial-folding $k=16$ most-radial heads improves CE across all 3 corpora (`-0.0109` WikiText, `-0.0374` ARC, `-0.1044` GSM8K; note zero-ablation alone is also negative on ARC `-0.0168` and GSM `-0.0843`, and at $k=32$ WikiText radial fold worsens to `+0.0703`). At larger $k=64$ (and on SmolLM2), **constant mean-vector bias folding** (`mean_ablation`, saving query/output weights & compute when physically compacted, not KV unless a full GQA group is removed) beats scalar radial fold by `1.7–16×` (`+0.021` vs. `+0.340` WikiText; `+0.127` vs. `+0.211` GSM8K) and zero-ablation by `2.3–18.5×`.
- **Anderson-IPR "Fact Crystal" Hypothesis FALSIFIED under true energy matching (`<1–3.6%` mismatch):**
  - On `Qwen3-8B`, top-5% high-IPR MLP channels (`22,104` ch) carry only `2.7–3.9%` of MLP energy; masking them causes `+0.22–0.46` ΔCE and *lowers* high-surprisal NLL (`-0.31` to `-0.66`), opposite of rare-fact selectivity. Matching the same energy with low-IPR channels requires `113K–136K` delocalized backbone channels and collapses CE (`+3.74–7.56` nats). Random energy-matched masking (`73K–80K` ch) closely matches high-IPR (`+0.24–0.88`).
- **Hodge $W_O W_V$ depth atlas:** Statistically significant negative depth trend on both stock `SmolLM2-135M` (`r = -0.6974, p = 1.84e-5`, `0.498 -> 0.284`) and `Qwen3-8B` (`r = -0.3748, p = 0.0243`, `0.465 -> 0.445`, modest amplitude at 8B).

### Gate 3 — Multi-Seed Geometric CLR Repair & OOD Retention (`SmolLM2-135M` 5 seeds / 200 ARC items; `Qwen3-8B` 3 seeds / 150 ARC items)
- **Micro-step transactional rollback + LR halving (`microtx_unlocked`) VALIDATED:**
  - On `Qwen3-8B`: prevents catastrophic `plain_adam_fixed_lr` divergence (`prose_CE = 3.686 ± 0.122`, `-187.4%`) and restores prose cleanly to `2.840 ± 0.017` (`pristine_same_steps = 2.707 ± 0.031`).
  - On `SmolLM2-135M` (5 seeds): beats `plain_adam_fixed_lr` on both prose (`4.376` vs. `4.645`) and OOD ARC margin (`+0.0775 [+0.0468, +0.1082]`).
- **Anderson-IPR channel locking FALSIFIED on both models:**
  - `clr_ipr_locked - clr_random_energy_matched`: `Δmargin = -0.0036 [-0.0090, +0.0019]`, `Δacc = -0.10pp` on SmolLM2 (5 seeds); `Δmargin = -0.0010 [-0.0124, +0.0103]`, `Δacc = 0.00pp` on Qwen3-8B (3 seeds).
  - `microtx_unlocked` outperforms both Casimir+locked CLR arms on prose recovery (`2.840` vs. `2.947` on Qwen3-8B; `4.376` vs. `4.616` on SmolLM2) with equal or better OOD retention.
  - Pure prose repair recovers prose fluency but does not restore structurally deleted ARC factual accuracy (`57.3% -> 51.3%` damaged -> `50.7–51.6%` across all repaired arms on Qwen3-8B).

---

## 9. Gate 4 & Gate 5 Verdict — Zero-Drift Resonant Repair & 16.9× Combined Memory Stack (`Qwen/Qwen3-8B`, Blackwell G4, 2026-11-24, v2.2.0)

Executed on `NVIDIA RTX PRO 6000 Blackwell 95 GiB` (`1.62` CUs spent; total session spend `6.08` CUs; `0` active sessions). Raw artifacts:
- `results/gate4_resonant_repair_qwen3_8b_20261124.json`
- `results/gate5_hybrid_memory_stack_qwen3_8b_20261124.json`

### Gate 4 — Level-2 Zero-Drift Resonant-Field Repair (`Qwen/Qwen3-8B`, 18 strided pruned layers, disjoint WikiText / GSM8K / 150 ARC-Challenge OOD)
- **Zero-drift verified (`pristine_plus_chord_kl`):** Running top-64 KL spectrum matching on the undamaged model yields `WT_KL = 0.0063`, `GSM_KL = 0.0090`, and exact `ARC_OOD = 57.3% -> 57.3%` (zero false restoring force). By contrast, plain text CE (`text_ce_microtx`) *degraded* pristine KL (`WT_KL: 0.283 -> 0.462`, `GSM_KL: 0.427 -> 0.547`).
- **Pure Closed-Form Analytical Layer-by-Layer Tuning Fork (`closed_form_a0p05` — `12.98s`, ZERO backpropagation!):**
  - Reconstructs lost layer signals analytically via ridge normal equations (`o_proj` rel err `38.7% -> 11.9%`; `down_proj` rel err `24.8% -> 2.95%`).
  - Cuts held-out `GSM_KL` nearly in half (`0.4266 -> 0.2475`; `0.2136` at `a=0.20`) and showed a noisy small-sample (`n=150`) ARC bounce (`51.3% -> 54.7%`, `+3.33pp [-2.0, +8.67]`, **subsequently NOT replicated across all `n=1,172` ARC items in Gate 7**). *(Methodological caveat: Arm 4 selected ridge `α` on `eval_wt` test KL rather than `val_gate`, and layer `err_after` is in-sample.)*
- **Combined (`tuning_fork_plus_chord_kl`):** Cuts step-0 gradient norm `10×` (`5.17 -> 0.55`) and achieves the lowest held-out KL divergence to the original model (`WT_KL = 0.2219` vs. `0.4623` text CE; `GSM_KL = 0.1851` vs. `0.5469` text CE — **2–3× closer to pristine**).

### Gate 5 — Combined Memory Stack, Hybrid Sharp+Fold, and 8K Needle Retrieval (`Qwen/Qwen3-8B`, 50 passages @ 2K, 16 @ 8K, 24 buried 8K Passkey needles)
- **`snapkv_m4_plus_kivi4_uvdrop` (Orthogonal Zero-Shot Winner):**
  - Achieves **`16.89×` whole-cache compression (`35.2×` folded region)** @ 8K with `ΔNLL = +0.0546`, `KL = 0.1193`, `top1 = 89.4%` — matching BF16 `snapkv_causal_m4` (`6.55×`, `+0.0535`) for `+0.0011` nats while compressing **2.6× harder**! At 2K (`n=50`): `7.25×` whole-cache (`35.1×` folded) at `+0.0758` (numerically beating BF16 `snapkv_causal_m4`'s `+0.0762`).
- **Hybrid 3-Sharp + 1-Fold Background:** Setting `zero_mass` (`+0.0731` @ 8K) or `helmholtz_damped` (`+0.0784`) beats naive `log(29)` (`+0.1110`), confirming mass inflation was the primary culprit, though 4 exact sharp tokens (`+0.0535`) still beat 3 sharp + 1 fold on continuation NLL.
- **8K Buried Passkey Needle-in-a-Haystack (24 probes at 10–90% depth inside folded history):**
  - `exact_full_kv` and **`int4_kivi_full` (`3.60×` whole-cache)** both score **`100.0%` exact 5-digit recall (`NLL = 0.0000`)**.
  - **Every lossy eviction and single-pass folding method** (`streaming_llm`, `snapkv_causal_m4`, `snapkv_m4+kivi4`, and all `hybrid_3sharp_1fold_*` arms) scores **`0.0%` exact passkey recall** (`NLL = 2.66–2.77`).
  - **Architectural law:** Unasked-for exact needles inside long history cannot survive single-pass causal eviction or averaging in hot memory — proving why a **two-tier architecture** (`16.9×` hot `SnapKV+KIVI4+UVdrop` + query-triggered cold `M7` Unfold of 4-bit KIVI blocks) is strictly necessary for simultaneous ultra-high compression and 100% long-range exact recall.

---

## 10. Gate 6 & Gate 7 Verdict — $U(1)$ IR-Radar Unfold Breakthrough & Full 1,172-ARC Geometry Audit (`Qwen/Qwen3-8B`, Blackwell G4, 2026-11-24, v2.3.0)

Executed on `NVIDIA RTX PRO 6000 Blackwell 95 GiB` (`1.22` CUs spent; cumulative Gates 1–7 spend `7.30` CUs; `0` active sessions). Raw artifacts:
- `results/gate6_two_tier_resonant_unfold_qwen3_8b_20261124.json`
- `results/gate7_full_arc_closed_form_bias_fold_qwen3_8b_20261124.json`

### Gate 6 — Initial Two-Tier Analytical $U(1)$ IR-Radar + Cold 4-bit KIVI Unfold (`Qwen/Qwen3-8B` @ 8K, Pre-X1 Pilot — Superseded by Strict Gates 11A-v2 & 15)
- **Initial Pilot Signal (`ir_radar_unfold_k4_kivi4` & `k8` — `M7 + M8` unified; note: pre-X1 exact-prefill question tokens and no `window_only` null, subsequently validated under strict pre-question decode with `window_only=0%` and `n=50` McNemar `p < 10⁻¹²` in Gates 11A-v2 & 15):**
  - Using 4-bit quantized analytical $U(1)$ IR-only folded block keys (UV planes $\theta_m B \ge \pi/2$ analytically zeroed) as a hot GPU resonant radar (`~256×` smaller than native KV) to unfold only `4` (`1.6%` of history) or `8` (`3.2%`) cold 4-bit KIVI blocks per decode step achieved:
    - **`k=4`:** `25.8×` hot GPU VRAM compression (`21.1×` active attention token reduction), `100.0%` exact 8K passkey recall (`24/24`, `NLL = 0.0000`), and `WT8K ΔNLL = +0.0606` (`KL = 0.0907`). *(Note: `snapkv_m4_plus_box_unfold_k4` achieved the lowest WT8K `ΔNLL = +0.0218` in Gate 6 at larger hot budget, though its byte formula omitted full-dim cold keys.)*
    - **`k=8`:** `23.4×` hot GPU VRAM compression (`15.9×` active tokens), `100.0%` exact 8K passkey recall (`NLL = 0.0000`), and `WT8K ΔNLL = +0.0427` (`KL = 0.0652`).
  - **Box-radar comparison (note: round-to-nearest box bounds here; fixed to outward `floor/ceil` in Gates 11A-v2–15):** `box_radar_unfold_k4_kivi4` scored `91.7%` needle (`NLL = 0.2365`) and `+0.1630` WikiText `ΔNLL` (`2.7×` worse than `ir_radar_unfold_k4_kivi4`).
  - **Cold archive quantization floor:** `kivi_3bit_full` (`4.5×`) also achieves `100.0%` exact 8K needle recall (`NLL = 0.0000`, `WT8K ΔNLL = +0.0261`), whereas `kivi_2bit_full` (`6.2×`) degrades (`91.7%` needle, `+0.3585`).
  - **IP Status:** **HIGHEST-PRIORITY NOVEL IP (OPEN-SOURCE)** — combine `M7` Unfold + `M8` $U(1)$ IR-Only Resonant Block Radar into provisional filing before any external disclosure!

### Gate 7 — Full 1,172-Item ARC-Challenge Audit (`Qwen/Qwen3-8B`, 18 strided pruned layers, zero ARC calibration; note ARC reused across Gates 4/7/9)
- **Prevention wins over post-hoc repair on ARC (`n = 1,172`):**
  - **Lohe relative-kick pruning (`||w_h||/||x||`) vs. weight-norm pruning:** Cuts `GSM_KL` by `-35%` (`0.1654 -> 0.1080`) and improves `ARC(1172)` from `48.98% -> 50.34%` (`+1.37pp [-0.34, +3.07]`).
  - **Constant Mean-Vector Bias Folding (`lohe_relkick_plus_meanbias`):** Yields an uncorrected margin gain of `Δmargin = +0.01242` (`95% CI = [+0.00193, +0.02276]`, 1 of 9 paired comparisons without multiplicity correction) and accuracy `50.51%` (`+0.17pp [-0.85, +1.19]` vs. `50.34%`, highest of all pruned arms).
- **Closed-form linear-algebra tuning fork + Top-64 Full-Chord KL (`n = 1,172` honest check):**
  - Cuts held-out calibration-domain KL cleanly (`WT_KL: 0.261 -> 0.203`; `GSM_KL: 0.106 -> 0.0862` closed-form, `0.0827` with Full-Chord KL), but Gate 4's small-sample `+3.3pp` ARC bounce (`n=150`) did **not** hold across all 1,172 items (`50.34% -> 49.06%`, `-1.28pp [-3.07, +0.51]`; `-1.45pp` vs. `50.51%` mean-bias). Closed-form projection onto a 2-domain (WikiText+GSM8K) activation subspace heals those domains without recovering unseen reasoning circuits.

---

## 11. Gates 8, 9 & 10 Verdict — Pre-X1 32K Pilot, Equal-Rank-Sum UV/IR SVD Pilot & Format-Confounded Reasoning Core Pilot (2026-11-24, v2.4.0 — Audited & Superseded in §12)

Raw artifacts downloaded and verified; all sessions from this track terminated (`lohe-g4-b`, `lohe-l4-core`):
- `results/gate8_ir_radar_32k_multineedle_2families_20261124.json`
- `results/gate9_trackB_geometry_compression_qwen3_8b_20261124.json`
- `results/gate10_reasoning_core_min_proof_qwen3_8b_20261124.json`

### Gate 8 (Track A) — Pre-X1 32K Pilot (`Qwen/Qwen3-8B` @ 32K + `DeepSeek-R1-Distill-Llama-8B` @ 16K; Superseded by Strict Gates 11A-v2, 13 & 15)
*(Caveats: question tokens inside exact prefill [X1], no `window_only` null, full-span KIVI [X3], Llama lacked BOS [X4] — all fixed in Gates 11A-v2, 13, 15.)*
- **`Qwen/Qwen3-8B` @ 32,772 tokens (`F = 32,512`, WITH QK-Norm):**
  - `ir_radar_unfold_k4_kivi4` (`82.1×` hot VRAM): `100.0%` 1-needle / `77.8%` 3-needle / `WT ΔNLL = +0.1621` vs. Quest box (`58.3×`, `25.0%` / `50.0%` / `+0.2467`).
  - `ir_radar_unfold_k8_kivi4` (`76.0×` hot VRAM): `100.0%` / `83.3%` / `WT ΔNLL = +0.0815` vs. Quest (`+0.1983`); `k=16` (`70.8×`, 3-bit cold): `100%` / `88.9%` / `+0.0646`.
- **Cross-Family Boundary — `DeepSeek-R1-Distill-Llama-8B` @ 16,388 tokens (`Llama-3.1-8B` arch, NO QK-Norm):**
  - `kivi_4bit_full`: `100% / 100%` (`WT -0.0004`); `kivi_3bit_full`: `100% / 97.2%` (`+0.0111`). On WikiText-16K, `ir_radar_unfold` beat Quest (`+0.1140` vs. `+0.1579` at `k=8`), whereas on non-QK-Norm needles unweighted `ir_centroid` dropped (`62.5% / 38.9%` at `k=4`) vs. Quest (`100% / 91.7%`), motivating the Pre-RoPE Content-Frame IR-Only Box tested strictly in Gate 11A-v2.

### Gate 9 (Track B) — Equal-Rank-Sum UV/IR SVD Pilot, Cross-Layer KV & Broad Pruning (`Qwen/Qwen3-8B`, all 36 layers)
- **Exp B3 (Equal-Rank-Sum Pilot — superseded by True Equal-Parameter `r(m+n)` Knee in Gate 13B and Falsified at 85% UV Cut in Gate 11B):**
  - Effective SVD rank is lower in high-frequency planes (`W_Q`: `940.2` vs. `1170.5`; `W_K`: `355.4` vs. `388.7`).
  - At **50% equal rank-sum** (NOT equal `r(m+n)` parameters — see Opus disclosure below and Gate 13B exact equal-parameter test): `uniform_svd` (`WT +0.2428`, `ARC500 46.0% [-10.0pp]`), `compress_ir_only` (`+1.9491`, `33.4% [-22.6pp]`), `compress_uv_only` (85% UV cut: `+0.0587`, `55.2% [-0.8pp]`). *Important cross-references:* at keep `0.75` uniform beat UV-only on WT, and Gate 11B subsequently showed this **85% UV cut degrades generative `GSM-50-EM` by `-18.0pp` (`90% -> 72%`)** — the true equal-parameter sweet spot is **`30%` physical QK cut** (Gate 13B).
  - **IP Status:** **HIGH-PRIORITY NOVEL IP (OPEN-SOURCE).**
- **Exp B2 (Cross-Layer KV):** Adjacent deep layers (`L30–33`) reached `0.954–0.964` **in-sample** linear $R^2$ (`1024` regressors on `1536` tokens — held-out $R^2$ untested). Linear transport replaced `11.1%` (`4/36`) KV layers for `+0.0223` WT CE and `-1.00pp` ARC (`56.0% -> 55.0%`), saving KV memory only if recomputed per decode step (`O(T d^2)`).
- **Exp B1 (All-36L Pruning Sweep):** Even with unseeded self-generated calibration, all-36L closed-form repair improves WT/GSM CE (`3.75 -> 3.41` at 20%) but trails `Lohe+MeanBias` on ARC (`46.0%` vs. `47.2%` at 20%; `37.8%` vs. `42.2%` at 30%).

### Gate 10 — Initial Open- vs. Closed-Book SciQ Dissociation Pilot (`Qwen/Qwen3-8B`, 300 matched `allenai/sciq` items; Format-Confounded & Superseded by Gates 11B, 14A, 14B, 15B)
- **Pilot observation (with critical Opus Pass 2 reframing!):**
  - `reason_mlp_40pct` (`68.7%` active block weights): Closed-book dropped `-13.33pp` (`91.67% -> 78.33%`) while open-book held `95.67% -> 95.67%` (paired bootstrap dissociation `+13.33pp [+8.67, +18.00]`; margin `+0.7658 [+0.3381, +1.2022]`; note `reason_mlp_30pct` margin dissociation CI crossed zero).
  - **CRITICAL REFRAMING (Opus Pass 2 P0):** In Gate 10 itself, **`wiki_mlp_30pct` produced an EVEN LARGER dissociation (`+19.67pp [+14.3, +25.0]`)** than `reason_mlp_40pct`, AND Gate 15B subsequently showed **uniform random 50% expert drops reproduce the same `~20pp` closed-vs-open SciQ dissociation** (`CL 78.0% / OP 98.3%`). Therefore, **open-vs-closed SciQ dissociation is a generic property of capacity loss (closed-book memorization is generically more fragile than open-book reading), NOT a ranking-specific proof of a "Geometric Reasoning Core"!** Furthermore, Gate 11B falsified dense 30–40% MLP carving on BoolQ (`-15.6` to `-18.4pp`) and generative GSM8K-EM (`-12` to `-32pp`).
  - **Architectural Design Rule (Survives):** Pruning attention heads + IR $(W_Q, W_K)$ in `geo_core_40pct_full` broke needle recall (`100% -> 81.2%`, `50%` w/ radar), whereas keeping attention intact preserved `100%` needle recall (`16/16`).

> [!NOTE]
> **Opus Code Audit Methodological Disclosures for Gates 1–10 (Passes 1A–1C, 2026-11-24/25):**
> Line-by-line review of every script in `scripts/analysis/colab_gates/` verified core attention/RoPE/GQA/mask math and identified the following exact scoping caveats, all incorporated into Gates 11A-v2–15 below:
> - **Exact-Prefill Compressed-Decode Protocol (Gates 1, 5, 6, 8, 11–15):** All long-context KV evaluations prefill the prefix `[0, T_hist-1)` with exact attention so window tokens (`W=256`) carry exact upstream hidden states; decode queries at `>= T_hist-1` read compressed caches. Always interpret absolute needle recall relative to `window_only_k0` (which scored **`0.0%`** across every strict suite in Gates 11A-v2–15).
> - **Gate 1 & Gate 5 Baselines:** The Gate 1/5 "causal SnapKV" arm is specifically **block-local causal top-`m`** (`m=4` per `B=32` block using `[e, e+64)` queries), which is weaker than global observation-window SnapKV; Gate 5's `0%` needle result reflects that the question sits inside the end window after block-local eviction. Gate 1/5/6/8 KIVI used single-span `F` channel min/max (upgraded to true group-wise `G=64` KIVI in Gates 11A-v2–15).
> - **Gate 2:** The OV symmetric/antisymmetric split omits `diag(γ_input_layernorm)` (not basis-invariant under non-orthogonal scaling; "Hodge" is informal shorthand for matrix sym/antisym splitting); `dtheta` clamped its denominator at `1e-6` (`<= π/2`); `"param_sha256"` is a 128-element tensor head/tail fingerprint.
> - **Gate 3:** Verified from raw JSON that `Qwen3-8B` ran on `NVIDIA RTX PRO 6000 Blackwell (95 GiB)`, taking the `>= 35 GB` branch (avoiding the `< 35 GB` gradient-checkpointing `use_reentrant=True` bug). Within each seed, `clr_random_energy_matched` drew random-lock indices from the same RNG before shuffling batch order (minor batch-order confound).
> - **Gate 4:** Ridge `α` for Arm 4 (`tuning_fork_plus_chord_kl`) was selected on `eval_wt` (test) rather than `val_gate`, and `err_after` (`38.7% -> 11.9%`, `24.8% -> 2.95%`) is in-sample on the calibration set.
> - **Gate 6 & Gate 8:** Box-radar 4-bit bounds used round-to-nearest (fixed to outward `floor(k_min) / ceil(k_max)` in Gates 11A-v2–15); Gate 6's hot-SnapKV byte formula assumed UV-dropped keys while forward used full-dim `k_cold`; Gate 8's needle question tokens sat inside exact prefill (X1) and Llama lacked `<|begin_of_text|>` BOS (X4) — both fixed in Gate 11A-v2.
> - **Gate 7 & Gate 9 B1:** Under GQA (`32` Q heads, `8` KV heads), pruning individual query heads saves query/output weights and compute when physically compacted, NOT KV cache unless an entire KV group is removed; ARC-Challenge was reused across Gates 4/7/9 (not independent OOD).
> - **Gate 9 B2/B3:** B3 compared **equal rank-sum**, not equal factorized parameters `r(m+n)`, and copied weights back dense (fixed to true exact `r(m+n)` equal-parameter comparison in Gate 13 Part B). B2's `R²` (`0.954–0.964`) was in-sample (`1024` regressors on `1536` tokens), and cross-layer linear transport saves KV memory only if recomputed per decode step.
> - **Gate 10:** `p_ids[:320]` right-truncated `27/300` long open-book SciQ prompts (fixed via left-passage-only truncation preserving question/answer stems in Gates 12–15); `cal_reason` used SciQ-train format matching `sciq_open` (fixed via format-disjoint GSM8K+WikiText calibration in Gates 14A/14B/15); active weight fractions denote block params excluding embeddings/`lm_head`.

---

## 12. Overnight Scale-Up, Adversarial Falsification & Opus Audit Closure — Gates 11A–15 Across 4 Model Families up to 30.5B MoE (2026-11-25, v2.5.0)

Executed on Google AI Ultra `NVIDIA L4 22 GiB` GPUs (all `lohe-*` sessions cleanly terminated; balance `2,377.35` CUs remaining). All L4 `26B`/`30.5B` runs use **BF16 attention, norms, routers, shared MLPs, and embeddings + group-wise INT4 (`G=64`) MoE experts** (`W4-g64-experts + BF16-attn`, explicitly labeled throughout). Raw artifacts:
- `results/gate11a_universal_radar_qwen3_20261124.json`
- `results/gate11a_v2_strict_radar_llama_20261124.json`
- `results/gate11a_v2_strict_radar_qwen3_20261124.json`
- `results/gate11b_adversarial_falsification_qwen3_8b_20261124.json`
- `results/gate12_gemma4_26b_scaleup_20261124.json`
- `results/gate13_ologt_tree_and_uvqk_knee_qwen3_8b_20261125.json`
- `results/gate14a_gemma4_26b_fullstack_ab_and_tree_20261125.json`
- `results/gate14b_qwen3_30b_a3b_scaleup_20261125.json`
- `results/gate15_opus_controls_closure_20261125.json`

### Gate 11A-v2 — Strict Pre-Question Universal Radar Law (`Qwen/Qwen3-8B` & `DeepSeek-R1-Distill-Llama-8B` @ 16K)
Fixed Opus X1 (question tokens placed strictly in the compressed decode tier), X3 (group-wise KIVI `G=64`), X4 (`BOS=128000` on Llama), outward `floor/ceil` box quantization, and added `window_only_k0` & `random_blocks_k4` null arms (both scored **`0.0%` across all 4 needle suites** on both models):
- **`Qwen/Qwen3-8B` (QK-Norm, `ir_dims = 100/128`, `54 B/blk` centroid vs. `136 B/blk` Quest box):**
  - `quest_lab_full_box_k4` (`38.21×`): `Q-1N=50%`, **`S-1N=0.0%`**, `S-3N=16.7%`, **`S-DEC=0.0%`**, `WT ΔNLL = +0.3953`.
  - `content_ir_only_box_k4` (`40.84×`): `Q-1N=30%`, `S-1N=10%`, `S-3N=0.0%`, `S-DEC=20%`, `WT +0.4129` (proving QK-Norm spherical geometry — not UV spin alone — causes hypercube bounding boxes to lose discriminability!).
  - **`ir_centroid_norm_k4` (`47.07×`, `54 B/blk`):** `Q-1N=90%`, `S-1N=70%`, `S-3N=33.3%`, `S-DEC=50%`, `WT +0.1416` (equal-`k` comparison vs. `quest_lab_full_box_k4`: `+70pp` S1N, `+50pp` SDEC, `2.79×` lower WT ΔNLL).
  - **`ir_centroid_norm_k8` (`42.77×`, `54 B/blk`):** `Q-1N=100%`, `S-1N=100%`, `S-3N=58.3%`, `S-DEC=80%`, `WT ΔNLL = +0.1040` (vs. `content_ir_only_box_k8` at equal `k=8`: `100%` vs `90%` S1N, `80%` vs `50%` SDEC, `3.37×` lower WT `+0.1040` vs `+0.3509`).
- **`DeepSeek-R1-Distill-Llama-8B` (NO QK-Norm, `BOS=128000`, `ir_dims = 98/128`, `53 B/blk` centroid vs. `106 B/blk` content-IR box vs. `136 B/blk` Quest; *note: all radars struggled on Llama decoys, `<=30%`, with `ir_centroid_norm_k4 = 0%`*):**
  - `quest_lab_full_box_k4` (`38.21×`): `Q-1N=100%`, `S-1N=80%`, `S-3N=16.7%`, `S-DEC=20%`, `WT +0.1339`.
  - **`content_ir_only_box_k4` (`41.04×`, `22%` smaller than Quest):** `Q-1N=100%`, `S-1N=90%`, `S-3N=25%`, `S-DEC=10%`, `WT +0.1475`.
  - **`content_ir_only_box_k8` (`37.73×`):** `Q-1N=100%`, `S-1N=100%`, `S-3N=58.3%`, `S-DEC=30%`, `WT +0.1012`.
  - **`ir_centroid_norm_k4` / `k8` (`47.20×` / `42.88×`, `53 B/blk`):** Best LM perplexity at equal `k` (`k=4`: `WT +0.0289` vs Quest `+0.1339` = `4.6×` lower; `k=8`: `+0.0133` vs box `k=8` `+0.1012` = `7.6×` lower), `S-1N=60–70%`, `S-DEC=0–10%`.
- **Architecture-Aware Radar Policy (`hasattr(attn, "k_norm")`, `n=10` per suite here; `n=50/30` in Gate 15A):** On QK-Norm spherical models (`Qwen3-8B`, `Gemma 4 26B`, `Qwen3-30B-A3B`), **`ir_centroid_norm`** dominates decisively at ultra-tight `k=4` (`2.5×` smaller index) and matches/edges boxes at `k=8` with much lower LM perplexity; box radars degrade sharply as `d_h` grows (`0%` on Gemma 4 `d_h=512`, `8%` at `k=4` on Qwen3-8B, though `quest_box_k8` recovers to `94%` S1N on Qwen3-8B in Gate 15A!). On non-QK-Norm models (`Llama-3.1-8B`), **`content_ir_only_box`** (`22%` smaller than Quest) leads single/3-needle recall while **`ir_centroid_norm`** leads LM perplexity.

### Gate 11B — Adversarial Falsification of Zero-Shot Dense-MLP Carving & Aggressive 85% UV-QK Cut (`Qwen/Qwen3-8B`)
Tested Gate 9/10 mechanisms on non-extractive `BoolQ (n=250)` and multi-step generative `GSM8K-50 EM` (zero training; *note: pristine `8K-Needle(rad)` was `81.25%` (`13/16`) vs `100%` for carved MLP arms — noise at `n=16`*):
- `pristine`: `BoolQ = 86.0%`, `GSM-50-EM = 90.0%`, `8K-Needle(full) = 100%`.
- `uv_only_qk_svd_keep100_ir` (85% UV rank cut): `BoolQ = 81.6% (-4.4pp [-8.4, -0.8])`, `GSM-EM = 72.0% (-18.0pp [-32.0, -4.0])`, `8K-Needle(full) = 100%` → **85% UV cut overshoots the knee** (knee located at `30%` physical QK cut in Gate 13 Part B).
- `reason_mlp_30pct`: `BoolQ = 70.4% (-15.6pp [-22.4, -9.2])`, `GSM-EM = 78.0% (-12.0pp [-22.0, -2.0])`, `8K-Needle(full) = 100%`.
- `reason_mlp_40pct`: `BoolQ = 67.6% (-18.4pp [-25.6, -11.6])`, `GSM-EM = 58.0% (-32.0pp [-46.0, -20.0])`, `8K-Needle(full) = 100%`.
- **Falsification verdict:** Dense-MLP zero-shot carving (`30–40%`) preserves open-book extractive QA and needles, **but significantly degrades non-extractive inference (`BoolQ`) and multi-step generative math (`GSM8K-EM`)** because dense MLPs entangle factual and procedural weights.

### Gate 12 & Gate 14A — 26B Hybrid MoE Scale-Up (`google/gemma-4-26B-A4B`, `W4-g64-experts + BF16-attn`, `16.43 GiB` VRAM)
Loaded all 657 text tensors (`25.23B` total, `22.84B` across 3,840 experts, `5` global `K=V` `d_h=512` layers with `384/512` NoPE dims and `400/512` IR dims at `B=32`, `BOS=2`). Passed X2 exactness (`KL = 0.001102`, `attn_max_logit_diff = 4.41406` [higher than Qwen/Llama's `0.72–0.75` due to `d_h=512` + 262K vocab BF16 tail], `peak_vram = 19.14 GiB`, `Base WT-16K PPL = 4.84`) and router exactness (`max_diff = 0.000000`). *Caveats:* hot-VRAM ratios cover the **5 global attention layers**; Gate 12/14A radars ran prior to Gate 15's clean post-quant IR mask fix and used `n=10–12` probes; **base Gemma 4 BoolQ (`60.8–61.2%`) sits at/below majority-class (`~62%`) and is uninformative/invalid on this harness** (drifting `2.8pp` between Gate 14A `65.6%` and Gate 15 `62.8%`).
- **Global-Layer 16K Radar Results (Gate 12 Test 1 + Gate 14A Part 1):**
  - `window_only_k0` & `random_blocks_k4`: **`0.0%`** across all 4 needle suites (`WT ΔNLL +0.0936` / `+0.1033`).
  - `kivi_4bit_full_g64` (`3.58×`): `100%` all 4 suites (`WT -0.0046`); `kivi_3bit_full_g64` (`4.59×`): **`100%` all 4 suites (`WT +0.0097`)**.
  - `quest_lab_full_box_k4` (`38.81×`, `520 B/blk`) AND `content_ir_only_box_k4` (`41.52×`, `408 B/blk`): **BOTH collapsed to `0.0% / 0.0% / 0.0% / 0.0%` across EVERY single needle suite (`d_h = 512` QK-Norm curse of dimensionality)!**
  - `ir_centroid_norm_k4` (`47.58×`, `204 B/blk`): `Q-1N=100%`, `S-1N=100%`, `S-3N=33.3%`, `S-DEC=60%` (`70%` raw), `WT +0.0229` (`+0.0184` raw).
  - **`ir_centroid_norm_k8` (`43.27×`, `204 B/blk`):** `Q-1N=100%`, `S-1N=100%`, `S-3N=41.7%`, `S-DEC=90.0%`, `WT ΔNLL = +0.0089` (matching full 3-bit KIVI's `+0.0097` on WT ΔNLL at `9.4×` tighter hot global KV, while full KIVI-3 retains `100%` vs `41.7%` on S3N).
  - **`flat_ir_k32_kivi3` (Gate 14A, `31.50×`, 3-bit cold):** `S-1N=100%`, `S-3N=91.7%`, `S-DEC=80.0%`, `WT ΔNLL = +0.0139`.
- **Hybrid-MoE Carving (`Gemma 4 26B`, Gate 12 Test 2 + Gate 14A Part 2 — see Gate 15B for Random Control!):**
  - Gate 12 (`cal_reason` included SciQ-train — format-confounded): `wiki_experts_30pct_cut` (`18.38B`) dropped generative `GSM-30-EM` **`-30.0pp` (`66.7% -> 36.7%`)** (showing calibration domain decisively governs downstream math!), whereas `reason_experts_50pct_cut` (`13.81B`, `-45.3%` params) held `CL=95.3%`, `OP=99.0%`, `GSM-EM=63.3%` (`-3.3pp [-16.7, +10.0]`), `GSM-CE=1.608`, `S16K-N=100%`.
  - Gate 14A Part 2 (**strictly format-disjoint** GSM8K+WikiText calibration — ZERO SciQ; Stack B `ir_k16_kivi3` active on `T > 16K` tasks only; short SciQ/BoolQ/GSM prompts are Stack-A-only):
    - `disjoint_50pct_carve` (`13.81B`): `CL=77.0%`, `OP=99.7%`, **`GSM-30-EM = 53.3%` (`-13.3pp` vs Gate 12 pristine `66.7%`!)**, `S16K-1N=100%`, `S3N=66.7%`, `SDEC=90.0%`, `WT16K ΔNLL=+0.2343`.
    - `disjoint_65pct_carve` (`10.38B`, `<41.1%` total params): `CL=67.3%`, `OP=98.0%`, **`GSM-30-EM = 63.3%`**, `S16K-1N=100%`, `S3N=75.0%`, `SDEC=80.0%`, `WT16K ΔNLL=+0.4949`.

### Gate 13 — 32K Flat vs. 2-Level Tree Scaling & True Equal-Parameter `r(m+n)` UV-Only QK SVD Knee (`Qwen/Qwen3-8B`)
- **Part A (32K Context, 3-bit KIVI `G=64` cold, X2 `KL = 0.000809`):**
  - `window_only_k0`: `0%/0%/0%` (`WT +0.4602`). `quest_box_k8_kivi3` (`56.13×`): `S1N=10%`, `S3N=25%`, `SDEC=20%`, `WT +0.2201`.
  - **Equal-`k` (`k=8`) comparison:** `flat_ir_centroid_k8_kivi3` (`77.81×` hot VRAM) scores **`S1N=100%` vs `10%`**, **`S3N=75%` vs `25%`**, **`SDEC=60%` vs `20%`**, and **`WT +0.1328` vs `+0.2201`** (`1.66×` lower WT error at `1.39×` tighter hot VRAM!).
  - **`flat_ir_centroid_k16_kivi3` (`68.97×`, `42.45×` active tok):** `S1N=100%`, `S3N=83.3%`, `SDEC=70%`, `WT +0.0314`.
  - **`flat_ir_centroid_k32_kivi3` (`56.20×`, `25.52×` active tok):** `S1N=100%`, `S3N=83.3%`, `SDEC=70%`, `WT ΔNLL = +0.0059` (equal hot VRAM to Quest `k=8`, unfolding `4×` more blocks).
  - **Clean Falsification of Contiguous Time-Averaged 2-Level Trees (`B_super=256`, constant-factor `3.2–5.3×` scan reduction, NOT asymptotic $O(\log T)$):** Both `Qwen3-8B @ 32K` (`tree_L2_m1_24_k32`: `WT +0.0050` matching flat, but `S1N` fell `100% -> 80%`, `10%` at `m1=8`, `40%` at `m1=16`) and `Gemma 4 26B @ 16K` (Gate 14A: `WT +0.0134`, `S1N` fell `100% -> 70%`) prove that **averaging 256 contiguous time-adjacent tokens dilutes 15-token semantic needles**. True sub-linear $O(\log T)$ radar indexing beyond `~1M` tokens requires **semantic clustering (spherical k-means / IVF / HNSW over fine `B=32` IR centroids)**, not contiguous time-averaging.
- **Part B (Exact `r(m+n)` Equal-Factorized-Parameter High-Frequency-Half vs. Uniform QK SVD — ZERO training, ZERO calibration data):**
  - `pristine`: `WT=2.802`, `BoolQ=86.0%`, `GSM-50-EM=90.0%`, `S8K(full/rad)=100%/100%`.
  - `20.0%` physical QK cut: **UV-only** `WT=2.828`, `BoolQ=84.8% (-1.2pp [-3.2, +0.8])`, `GSM=86.0% (-4.0pp [-14, +6])` vs. **Uniform** `WT=2.881`, `BoolQ=72.4% (-13.6pp)`, `GSM=82.0%`.
  - **`30.0%` physical QK cut (Verified Sweet Spot):** **UV-only** **`WT=2.793` (below pristine!), `BoolQ=84.0% (-2.0pp [-4.8, +0.4])`, `GSM=88.0% (-2.0pp [-12, +8])`, `S8K(full/rad)=100%/100%`** vs. **Uniform** `WT=2.961`, `BoolQ=68.4% (-17.6pp [-23.6, -11.6])`, `GSM=78.0% (-12.0pp)`.
  - `40.0%` physical QK cut: **UV-only** `WT=2.928`, `BoolQ=83.6% (-2.4pp)`, `GSM=76.0% (-14.0pp)` vs. **Uniform** `WT=3.085`, `BoolQ=56.8% (-29.2pp)`, `GSM=68.0% (-22.0pp)`.
  - *Explicit physics caveats (Opus Pass 1C/2):* `uv_dims` spans the high-frequency half (RoPE planes `0..31`), overlapping the `B=32` radar's IR band (`planes 14..31`), and Qwen3's full-head `q_norm`/`k_norm` couples truncation into IR scaling via head RMS; weights were evaluated via dense reconstruction (materialization as `FactoredLinear` is required for physical memory/FLOP reduction).

### Gate 14B — 30.5B PURE MoE Scale-Up (`Qwen/Qwen3-30B-A3B`, 48 Layers, 6,144 Experts, ZERO Shared Dense MLP, `W4-g64-experts + BF16-attn`)
Loaded in `18.06 GiB` VRAM (`30.53B` total, `28.99B` experts), passed X2 exactness (`KL = 0.001570`, `peak_vram = 19.32 GiB`, `Base WT-16K PPL = 5.56`) and router exactness (`max_diff = 0.000000`, `topk_indices_equal = True`):
- **Test 1 (16K Radar — 4th Model Family, `n=10` per suite, pre-clean-mask):**
  - `window_only_k0`: `0.0%` S1N / `0.0%` SDEC (`WT +0.3126`). `quest_box_k4_kivi3`: `60.0%` S1N / `40.0%` SDEC (`WT +0.1550`).
  - **Equal-`k` (`k=4`):** `ir_centroid_norm_k4_kivi3`: **`100.0%` S1N / `80.0%` SDEC (`WT +0.0724`)** (`+40pp` on both suites and `2.14×` lower WT error than Quest `k=4` at `<40%` radar bytes).
  - `ir_centroid_norm_k8_kivi3`: `100.0%` S1N / `80.0%` SDEC (`WT +0.0194`). `ir_centroid_norm_k16_kivi3`: **`100.0%` S1N / `100.0%` SDEC (`WT +0.0223`, `KL = 0.0695`)**.
- **Test 2 (Format-Disjoint Pure-MoE Carving — No Random Control Yet, No GSM):**
  - `pristine_30p5b` (`30.53B`, W4-experts): `CL=93.0%`, `OP=90.7%` *(note: pristine OP < CL, suggesting a prompt/scoring-bias effect!)*, `BoolQ=85.2%`, `S16K-1N=100%`.
  - `pure_moe_30pct_carve` (`21.83B`, `-28.5%` params; identical to `..._plus_ir_k8_kivi3` because short SciQ/BoolQ bypass Stack B and both hit `100%` on `S16K-1N`, though identical `1579.9s` vs `1579.5s` runtimes require verifying radar dispatch on 16K-1N in follow-up): `CL=82.3% (-10.7pp)`, `OP=92.3% (+1.6pp)`, `BoolQ=82.8% (-2.4pp)`, `S16K-1N=100.0%`.
  - `pure_moe_50pct_carve_plus_ir_k8_kivi3` (`16.04B`, `-47.5%` params): `CL=63.0% (-30.0pp)`, `OP=97.7% (+7.0pp)`, `BoolQ=69.2% (-16.0pp)`, `S16K-1N=100.0%`.
- **3-Regime Carving Model — `[HYPOTHESIS]` (One Model per Regime, Missing Pure-MoE Random Control & GSM):** Preliminary cross-architecture pattern suggests dense MLPs (`Qwen3-8B`) degrade sharply on BoolQ/GSM-EM at `30–40%`, pure MoEs (`Qwen3-30B-A3B`) preserve BoolQ near `~30%` (`-2.4pp`) but degrade at `50%` (`-16.0pp`), and hybrid shared-MLP+MoE models (`Gemma 4 26B`) cushion short multiple-choice/in-domain CE up to `50%` — requires matched random/mass-matched controls and identical benchmarks across all 3 families before elevating to a law.

### Gate 15 — Closure of Claude Opus Pass 1C Controls & Critical Random-Drop Finding (`Qwen3-8B` + `Gemma 4 26B`)
- **Part A (`Qwen/Qwen3-8B` @ 16K, 3-bit KIVI `G=64` cold):**
  - **Full-Unfold Identity Test (`k_unf = N_b = 504`, cold quant OFF — validates gather & merged-softmax; partial-`k` oracle scoring-index check remains open):** **PASSED** with **`KL = 0.000796`, `ΔNLL = +0.002957`**.
  - **Clean Post-Quant IR Mask Fix (`fake_quant_4bit_masked`):** Fixed in code (computes min/max strictly over active IR dims and zeros UV dims post-quantization; `max|UV_after_quant| = 0.0`). *Open:* exact delta vs. old mask not run side-by-side, and Gemma 12/14A + Qwen3-30B 14B ran with the prior mask.
  - **High-Power `n=50` STRICT-1N & `n=30` STRICT-10DECOY (Wilson 95% CIs & exact two-sided McNemar tests; *note: 50 probes reuse 10 background passages, and no exact-KV ceiling arm was run so the 3/50 common failures across all top arms remain unattributed*):**
    - `window_only_k0`: `S1N = 0.0% [0.0, 7.1]` (`0/50`) | `SDEC = 0.0% [0.0, 11.3]` (`0/30`).
    - `quest_box_k4_kivi3` (`136 B/blk`): `S1N = 8.0% [3.1, 18.8]` (`4/50`) | `SDEC = 10.0% [3.5, 25.6]` (`3/30`).
    - `quest_box_k8_kivi3` (`136 B/blk`): `S1N = 94.0% [83.8, 97.9]` (`47/50`) | `SDEC = 56.7% [39.2, 72.6]` (`17/30`) *(note: beats `ir_k4` on SDEC `56.7%` vs `43.3%` at `2×` unfolded blocks and `2.5×` radar bytes)*.
    - **`ir_centroid_clean_k4_kivi3` (`54 B/blk`, `2.5×` smaller radar):** **`S1N = 94.0% [83.8, 97.9]` (`47/50`)** | **`SDEC = 43.3% [27.4, 60.8]` (`13/30`)** — **Equal-`k` McNemar vs. `quest_box_k4`: `43–0` (`p = 2.27×10⁻¹³`, stored rounded `0.0` in JSON) on S1N, `10–0` (`p = 0.00195`) on SDEC; ties `quest_box_k8` on S1N at half the unfolded blocks!**
    - **`ir_centroid_clean_k8_kivi3` (`54 B/blk`):** **`S1N = 94.0% [83.8, 97.9]` (`47/50`)** | **`SDEC = 73.3% [55.5, 85.8]` (`22/30`)** — **Equal-`k` McNemar vs. `quest_box_k8`: statistical tie on S1N (`3–3`, `p = 1.0`), directional non-significant edge on SDEC (`6–1`, `+16.7pp`, `p = 0.125`) at `2.5×` smaller radar index!** vs. `window_only`: `47–0` (`p = 1.42×10⁻¹⁴`) S1N, `22–0` (`p = 4.77×10⁻⁷`) SDEC.
  - **Honest Gate 15A Headline:** **At tight `k=4`, IR centroid dominates Quest massively (`94% vs 8%`, `p = 2.3×10⁻¹³`); at `k=8`, it is a statistical tie with a `2.5×` smaller radar index (`54` vs `136 B/blk`).**
- **Part B (`google/gemma-4-26B-A4B`, `W4-g64-experts` w/ FP16 scales + `BF16-attn`):**
  - **Strict Loader Audit:** **`657/657` exact tensor shape asserts PASSED**, `assert num_kv_shared_layers == 0` PASSED, **Layer-0 BF16-vs-INT4g64 (on `randn` probe, proving non-transposed `gate_up` layout): `cos = 0.98901`, `rel_err = 0.1498`** (a substantial `~15%` per-layer RTN quantization error — confirming why L4 arms must always be labeled `W4-g64-experts`).
  - **Matched Count-Based Random-Expert-Drop Controls (Disjoint GSM8K+WikiText Calibration vs. Uniform Random Expert Drops):**
    - `pristine_w4_experts`: `CL=97.0%`, `OP=99.0%`, `BoolQ=60.8%` *(invalid: at/below majority class)*, `WT-CE=2.516`, `GSM-CE=1.595`.
    - `disjoint_ranked_30pct`: `CL=86.7%`, `OP=98.7%`, `BoolQ=62.0%`, `WT-CE=2.630 (+0.114)`, `GSM-CE=1.589 (-0.006)` vs. `random_drop_30pct_s1`: `CL=87.0%`, `OP=97.7%`, `BoolQ=72.4%`, `WT-CE=3.306 (+0.790 — 6.9× worse)`, `GSM-CE=1.966 (+0.371)`.
    - `disjoint_ranked_50pct`: `CL=77.0%`, `OP=99.3%`, `BoolQ=62.8%`, `WT-CE=3.015 (+0.499)`, `GSM-CE=1.595 (-0.0002)` vs. 2-seed `random_drop_50pct` (`s1`: `CL=78.0%, OP=98.3%, BoolQ=68.4%, WT=3.677, GSM=2.240`; `s2`: `CL=69.7%, OP=93.3%, BoolQ=62.8%, WT=4.386, GSM=2.899`; mean: `OP=95.8%`, `WT=4.032 (+1.516 — 3.04× worse)`, `GSM=2.570 (+0.974 — 2.65× perplexity ratio)`).
  - **Honest Mechanistic Interpretation (Opus Pass 2 P0 Remediation):**
    1. **SciQ closed-vs-open dissociation (`~20pp`) is REPRODUCED by uniform random expert drops (`s1`: `CL 78.0% / OP 98.3%`),** proving closed-book trivia is generically more fragile to capacity loss than open-book reading — **NOT a ranking-specific proof of a "Geometric Reasoning Core."**
    2. **Routing-mass ranking protects in-domain calibration cross-entropy (`WT-CE` `3.0×–6.9×` better; `GSM-CE` `-0.0002` vs `+0.974` random mean) — an expected frequency/usage-pruning win against count-matched random drops.** Because `GSM-CE` (`~2K` tokens, no CI) shares the `"Problem:/Solution:"` template with GSM8K-train calibration while actual generative `GSM-30-EM` in Gate 14A dropped `66.7% -> 53.3%` at `50%` disjoint carving (and `36.7%` under `wiki_experts_30pct`), do **not** call `GSM-CE` "zero generative math loss." Next control needed: **mass-matched random drop + published frequency-pruning baseline with `n>=100` generative GSM-EM and out-of-domain CE!**

---

## 13. Theoretical & Hardware Scaling Ceilings — `[HYPOTHESIS / ENGINEERING PROJECTIONS]`

*(Explicitly labeled `HYPOTHESIS`: memory/bandwidth equations below are exact analytical calculations, but model-quality survival at `122B–2.8T` and `1M–10M` context extrapolates from our `8B–30.5B` / `16K–32K` measurements and requires direct checkpoint verification — notably, whether pure-MoE models without shared dense MLPs cap zero-shot carving near `~30%` rather than `~50%`.)*

1. **Context Window Ceiling (`Stack B` — `U(1)` IR-Radar + 3-Bit KIVI Cold Unfold):**
   - At `T = 1M` tokens (`k=16` unfolded blocks, `B=32`): Gemma 4 26B (`5` global layers, `K=V`) shrinks `40.00 GiB -> 0.278 GiB` hot GPU (`143.7×`), `8.75 GiB` cold 3-bit KIVI (fits in unified RAM!), `0.51 ms` flat radar scan on M5 Max (`614 GB/s`); `Qwen3-30B-A3B` (`48` layers) shrinks `96.00 GiB -> 0.387 GiB` (`248.1×`), `20.24 GiB` cold 3-bit; MLA models (`DeepSeek-V4.1-Flash`, `GLM-5.3`, `Kimi K3.1 Pro` — whose `512/576` latent KV is *already* `88.9%` native NoPE!) shrink `67.5–108 GiB -> 0.53–0.84 GiB` (`128.4×`), `14.8–23.6 GiB` cold.
   - At `T = 10M` tokens: cold 3-bit archives (`87.5–236 GiB`) live on NVMe SSD (`2–6%` of a 4 TB SSD), with `4.3–11.6 MiB` per-step unfold transfer (`~0.6–1.5 ms` sequential bandwidth + `~1–3 ms` NVMe random-IOPS queueing). Beyond `~1M` tokens, flat radar scan crosses `~1–5 ms/tok`; true sub-linear $O(\log T)$ scaling requires **semantic spherical k-means / IVF / HNSW indexing over fine `B=32` IR centroids** (replacing contiguous time-averaging falsified in Gate 13/14A).
2. **Model Scale Ceiling on Local Apple Silicon (`Stack A` — 50% MoE Carving + Quantization):**
   - *M1 Max (64 GB RAM, `400 GB/s`, ~48 GiB usable):* Fits `Gemma 4 26B` carved (`13.8B`, `6.2 GiB` Q3_K_M; measured uncarved `llama.cpp-fold` `49–52 tok/s`), `Qwen3-30B-A3B` (`21.8B` at 30% carve = `9.8 GiB` Q3), `Qwen3.5-122B-A10B` (`67.1B` at 50% carve = `30.2 GiB` Q3 / `38.9 GiB` Q4).
   - *M5 Max (128 GB RAM, `614 GB/s` = `1.535×` M1 Max, 4 TB SSD, ~106 GiB usable):* Fits `GLM-5.3-Flash (320B)` carved 50% (`169.6B`, `76.3 GiB` Q3 / `98.4 GiB` Q4), `Qwen3.5-397B-A17B` carved 50% (`210.4B`, `94.7 GiB` Q3), and **`DeepSeek-V4.1-Flash (552B MoE + 196B SSD-mappable Engram, 16B active)`** carved 50% (`292.6B`, `87.8 GiB` IQ2_XXS in unified RAM + Engram on 4 TB NVMe!). Models `>= 750B` (`GLM-5.3 753B`, `Muse Spark Open 816B`, `DeepSeek-V4-Pro 1.6T`, `Kimi K3.1 Pro 2.8T`) exceed 128 GB unified RAM even after 50% MoE carving (`119–437 GiB` IQ2) and require multi-node RAM or NVMe expert streaming (`~5–15 tok/s`).
   - *Caveat:* `>= 122B` projections extrapolate the Gate 12/14A/14B/15 `26B–30.5B` carving results and require empirical validation on each checkpoint (especially whether pure-MoE architectures without shared MLPs cap zero-shot carving near `~30%` vs. `~50%` with shared MLPs or post-carve spectral alignment).

---

## 14. Opus Pass 3B & 3C Closure — Gates 16A, 16B, 17 & 18 Across 5 Model Families (2026-11-26, v2.6.0)

Independently audited line-by-line (code + raw JSON) in `docs/analysis/OPUS_PASS3B_GATES16_18_AUDIT_2026-11-25.md` and `docs/analysis/OPUS_PASS3C_GATE16B_AUDIT_2026-11-26.md`. **Zero data leakage found across all four gates.** Raw artifacts:
- `results/gate16a_opus_closure_streaming_and_semantic_tree_20261125.json`
- `results/gate16b_gemma4_and_qwen30b_opus_closure_20261125.json` (`results/gate16b_part_a_gemma4_ckpt_20261125.json`)
- `results/gate17_frontier_mla_dense_and_spectroscopy_20261125.json`
- `results/gate18_platonic_portable_memory_20261125.json`

### Gate 16A — Qwen3-8B Streaming, Semantic IVF, Physical `SplitUVFactoredLinear` & Anatomy Closure (Opus Pass 3B)
- **Part 1 (16K Decode-Time Radar, `n=50` S1N / `n=30` SDEC, 4-bit floor/ceil Quest metadata):**
  - Partial-`k=4` oracle gather/plumbing identity **PASSED** (`KL = 0.000581`). Exact ceiling `50/50, 30/30`; full KIVI-3 `50/50, 30/30` (`KL = 0.0076`); window-only `0/50, 0/30`.
  - Old vs. clean post-quant IR mask: **identical** (`45/50` and `17/30`, McNemar `1:1, p = 1.0`).
  - **Equal-`k` IR vs. 4-bit Quest:** At `k=4`, `IR clean` wins decisively — **`45/50` vs `7/50`** (`39:1, p = 7.5×10⁻¹¹`) and SDEC **`17/30` vs `1/30`** (`16:0, p = 3.1×10⁻⁵`). At `k=8`, `IR clean` (`48/50` `[86.5, 98.9]`, `21/30` `[52.1, 83.3]`, `KL = 0.120`) vs. `Quest k8` (`45/50`, `15/30`) is **not significant** (`p = 0.45 / 0.11`), and `IR k8` remains below exact on decoys (`21/30 vs 30/30`, `p = 0.0039`).
  - **Query-Agnostic Static Eviction (`M=256`, Opus P0-3 relabel):** Compress-before-question `SnapKV-style` (observation window on filler tokens prior to question) and `H2O` both score **`0/50, 0/30`** even with unquantized BF16 tokens. *(Do NOT label as query-aware SnapKV.)*
- **Part 2 (100% True Compressed-Prefill Streaming @ 16K):**
  - Streaming identity **PASSED** (`KL = 8.8×10⁻⁴`). `IR k16`: **`20/20`** *(Opus P1-9 caveat: `strict_1n[:20]` covers depths `4–40%` only)*, decoys full coverage **`17/20` (`85.0%` `[64.0, 94.8]`)**, `WT dNLL = +0.034`. `IR k8`: `18/20, 10/20 (+0.064)` vs. `Quest k8`: `10/20, 6/20 (+0.264)`.
- **Part 3 (32K Simulated Sub-Linear RG Semantic IVF vs. Contiguous Tree):**
  - `IVF p6` hits **`20/20` S1N, `10/15` SDEC** scanning **`214` simulated nodes (`4.74×` fewer than flat)** vs. contiguous tree `10/20, 8/15` (**McNemar `10:0, p = 0.0020`** on S1N!); `IVF kpre p8` hits `20/20, 12/15 (80%)` vs. flat `20/20, 11/15`. *(Caveats: simulated via dense mask, no 32K exact/window ceiling arm.)*
- **Part 4 (Physical `SplitUVFactoredLinear`):** 15% QK parameter cut (`754.97M -> 641.76M`, `197.2 MiB` VRAM, `17.35 vs 18.75 ms` Q/K microbench): `WT 3.055 vs 3.003`, `BoolQ 85.6% vs 86.0%`; 30% cut (`420.3 MiB`, `14.89 ms = 1.26×`): `WT 3.001`, `BoolQ 83.6%` *(Opus P1-11: WT/BoolQ ordering is noise-level on `8×128` tokens; no long-context recall check after factoring)*.
- **Part 5 (Anatomy Closure — Opus P0-1 & P1-12):**
  - **OV antisymmetry depth trend DOES NOT SURVIVE `diag(γ)`:** `raw ρ = -0.377 (p=0.023) -> diag(γ) ρ = -0.208 (p=0.224)` (**demoted**).
  - **Held-out cross-layer KV $R^2$ (`n=1,536` fit, `d=1,024`, pre-`k_norm`/pre-RoPE):** `K = 0.54–0.80`, `V = 0.10–0.75` (high estimator variance vs. Gate 9 in-sample `0.96`).
  - **Settling arrays (`Opus P0-1`):** Valid for layers `0–34` only (`L34` logit-lens agreement `68.4%`); **index 35 DROPPED** (`hidden_states[-1]` already applies final RMSNorm in HF, causing double final norm).

### Gate 16B — Gemma 4 26B-A4B & Qwen3-30B-A3B Closure (`W4-g64-experts + BF16-attn`, Opus Pass 3C Conditional Pass)
- **Cross-Family 16K Clean-Mask Radar Robustness (Opus Pass 3C C2–C5):**
  - **Gemma 4 26B (`n=50/20`, global layers only compressed; *P0-1 provenance caveat: Part A loaded from earlier-session checkpoint without SHA-256 stamp*):** `exact 50/50, 18/20`; `window 0/50, 0/20`; `IR clean k4 = 50/50 (100% [92.9, 100]), 9/20 (45%)` vs. 4-bit floor/ceil `Quest k4 = 3/50 (6%), 1/20 (5%)` (**McNemar `47:0, p = 1.4×10⁻¹⁴`** on S1N; nominal `p = 0.0215` on SDEC); `IR clean k8 = 50/50 (100%), 13/20 (65%)`.
  - **Qwen3-30B-A3B (`n=30/20`, all 48 layers compressed):** `exact 30/30, 20/20`; `window 0/30, 0/20`; `IR clean k4 = 27/30 (90.0%), 8/20 (40%)` vs. `Quest k4 = 28/30 (93.3%), 10/20 (50%)` (**statistically indistinguishable, `p = 1.0`**!); `IR clean k8 = 28/30 (93.3%), 15/20 (75%)`.
  - **Certified Cross-Model Synthesis:** IR-centroid's verified advantage is **cross-family robustness (`>=90%` S1N at `k=4` on Qwen3-8B, Gemma 4, and Qwen3-30B; `76.7%` on MLA)** while 4-bit floor/ceil Quest swings wildly (`3.3%–93.3%`) — *not* universal dominance over Quest (and BF16-bound Quest remains untested). Decoy scores (`40–45%` at `k=4`, `65–75%` at `k=8`) sit near the uniform `k/10` template-block rate.
- **MoE Pruning Controls — Honest Specialization Trade-Off (Opus Pass 3C C6–C9, ~4K cal tokens):**
  - **Gemma 4 26B (`pristine: ARC-E 87.3%, GSM100 39.0%, WT 2.516, CodeOOD 1.186`):**
    - At equal `50%` expert count, `disjoint_mass_ranked_50pct` (`8.1%` mass: `ARC 68.7%, GSM 27.0%, WT 3.013, Code 1.771`) matches reimplemented `published_freq_count_50pct` (`ARC 69.0%, GSM 28.0%, WT 3.011, Code 1.683`) and beats `count_matched_random_50pct` sharply on GSM (`27% vs 2%`) and WT (`3.01 vs 3.61`). `contrastive_gsm_minus_wiki_50pct` (`39.8%` mass) lifts reasoning/code (`ARC 76.3%, GSM 35.0%, Code 1.354`) at severe prose cost (`WT 4.182`).
    - At matched `8.1%` routing mass, `mass_matched_random_vs_50pct` (`9.8%` experts dropped: `ARC 85.3%, GSM 35.0%, WT 2.690, Code 1.287`) crushes `disjoint_mass_ranked_50pct` (`p ≈ 10⁻⁶` on ARC) — proving **dropped calibration mass does NOT predict downstream damage**. Even at `30%` cut (`1.8%` mass), ARC drops `-10.3pp` (`87.3 -> 77.0%, p ≈ 8×10⁻⁴`) and CodeOOD rises `+0.23` nats (`1.186 -> 1.413`).
  - **Qwen3-30B-A3B (*P0-2 caveat: likely double-softmax in `Qwen3MoeTopKRouter` hook — labeled "calibration-ranked", NOT "mass-ranked", pending router source check!*):** `pristine: ARC 73.5%, GSM60 61.7%, WT 2.935, Code 1.450`. At `50%` cut, calibration-ranked holds `GSM60 45.0%` vs `count_random_50pct 0.0%` and better WT (`3.337 vs 3.989`), **but degrades OOD MBPP Code CE sharply worse than count-random** (`2.24 vs 1.78` at `30%`; `3.17 vs 2.10` at `50%`) and ties random on ARC (`56.5% vs 56.0%`). *(GSM60 ordering `30% 38.3% < 50% 45.0%` and `mass_matched_random 33.3%` is non-monotonic noise under 220-tok cap without chat template; no GSM ordering claimed.)*

### Gate 17 — 5th Family (`DeepSeek-V2-Lite` MLA), Dense Controls, Withheld Spectroscopy & 64K Re-Basing (Opus Pass 3B)
*(Provenance caveat P1-3: Parts A–C resumed from checkpoints without script SHA.)*
- **Part A (5th Family — `DeepSeek-V2-Lite` 15.7B MoE MLA, `W4` experts, `n=30/20`):**
  - Exactness **PASSED** (`KL = 6.96×10⁻⁴`). `exact 30/30, 20/20`; `kivi3_latent 30/30, 19/20 (+0.0097)`; `window 0/30`.
  - Absorbed-latent block-centroid radar beats **4-bit head-shared absorbed-latent Quest** at matched budgets: **`k4: 23/30 vs 1/30` (`22:0, p = 4.8×10⁻⁷`)**, **`k8: 23/30 vs 2/30` (`21:0, p = 9.5×10⁻⁷`; SDEC `7/20 vs 0/20, p = 0.016`)**, and **`k16: 28/30` (`93.3% [78.7, 98.2]`, SDEC `11/20`; Quest `k16` not run)**. *(Opus P1-2 caveats: 512/534 dims are native NoPE latent so this certifies latent-centroid radar pending U(1) ablation; fp32/split-range & per-head Quest needed before claiming universal Quest failure on MLA.)*
- **Part B (`Qwen3-8B` Dense MLP Controls):** At matched `8.0%` dropped MLP energy, `disjoint_ranked_30pct` (`30%` channels) is **far worse** than `energy_matched_random` (`8.5%` channels) on `SciQ-CL` (`72.3 vs 90.0%`), `ARC-E` (`53.5 vs 74.5%`), and `CodeOOD` (`2.030 vs 1.647`), winning only on in-domain `GSM-50` (`36 vs 18%`, since calibration contained GSM8K-train; Opus P1-13).
- **Part C ($\chi(\omega, l)$ Spectroscopy): WITHHELD COMPLETELY (Opus P0-2)** — double final norm on `hidden_states[-1]`, DFT Nyquist factor `T` vs `T/2` at `k=128`, unnormalized residual growth, and broadband token-0 perturbation at `L5→6`.
- **Part D (`64K` Window-Anchored Content-Frame Position Re-Basing, `T_hist = 65,540`):**
  - `content_rebased_ir_k8` (attending **`0.39%`** of history per query, all rotary positions `< 2K`, 3-bit cold archive) and `k16` BOTH score **`12/12` (`100%` `[75.8, 100]`)** vs. `rebased_window_only = 0/12` (**McNemar `12:0, p = 4.9×10⁻⁴`**). **Honest scope (Opus P1-4):** certifies **non-inferiority** (not positional-failure rescue) because `native_ood_exact_64k` also scored `12/12`.

### Gate 18 — Platonic Portable Cross-Model Memory (Opus Pass 3B Certified — Zero Leakage!)
- **Part B (`DeepSeek-V2-Lite` Base → Chat Zero-Prefill MLA Latent Transfer):**
  - Exactness `KL <= 5.2×10⁻⁴`. **`20/20` (`100%`)** across `raw_identity`, `SO(512)` Procrustes, Ridge, `kivi3_procrustes`, `kivi3_ridge`, and `chat_native_exact` vs. **`0/20` (`+11.31` nats)** random rotation and `0/20` window-only!
  - **Honest scope (Opus P1-7):** The MLA latent basis survives SFT/RLHF intact (`raw R² = 0.8736`, `Procrustes R² = 0.8764`, no measurable Procrustes gain over identity; `dNLL -0.094` reflects Base-like latents predicting raw WikiText better than Chat-native latents, NOT "transport beats native").
- **Part A Test 1 (`Qwen3-8B ↔ DeepSeek-R1-Distill-Llama-8B` Cross-Tokenizer Held-Out Chunk ID):**
  - Pre-specified `D=128` square-root whitened out-of-sample chart hits **`198/200 = 99.0%` (`[96.4, 99.7]`) Top-1, `100%` Top-4 (`MRR = 0.994 / 0.995`)** for **both** `mid_hidden` AND native **`M8` pre-RoPE IR-Key centroids** vs. `<= 0.5%` random (`unwhitened 73.0% / 91.5%`). *(Caveat: shuffled-pair Procrustes null still needed.)*
- **Part A Test 2 (`~12K` Question → Chunk Mean-Pooled Retrieval): CONFIRMED NEGATIVE** (`0–5/30` across all arms, including Model B's native radar `0/30` — asymmetric question→passage retrieval fails under mean-pooled hidden scoring, isolating the bottleneck cleanly from cross-model transport).

---

## 15. Next-Generation Native Geometric Core (`LoheCore` — Staging for `project-89/lohecore`)

- **Gates 19 & 19B (`LoheCore` v1/v2):** **RETIRED / PRELIMINARY ONLY** per Claude Opus Pass 3A (`docs/analysis/OPUS_PASS3A_LOHECORE_AUDIT_2026-11-25.md`).
- **Gate 19C (`gate19c_lohecore_opus_closure.py`, `sha=196498854541315e` — COMPLETED & AUDITED IN OPUS PASS 4):**
  - Pre-run reviewed (`OPUS_PRERUN_GATE19C_REVIEW_2026-11-25.md`, `OPUS_PRERUN_GATE19C_AMENDMENT_2026-11-25.md`, `GATE19C_PREREGISTRATION_2026-11-25.md` `v1.0.1`), executed to `EXIT=0` across Stages `0 + 1A + 1B` (`NVIDIA L4`, `13.58h`, `results/gate19c_stage_1_all_20261125.json`) and Stages `2A + 2B` (`NVIDIA L4`, `4.91h`, `results/gate19c_stage_2_all_20261125.json`), evaluated in one deterministic Holm–Bonferroni pass (`scripts/analysis/eval_gate19c_holm.py` → `results/gate19c_holm_summary_20261126.json`), and independently audited verbatim in **`docs/analysis/OPUS_PASS4_GATE19C_AUDIT_2026-11-26.md`** (`claude-opus-5-5`).
  - **Overall Opus Pass 4 Verdict: `FAIL` on the pre-registered program (`3/11` tested endpoints passed: `E4a, E5a, E5c`; `8/11` failed: `E2, E3a, E3b, E4b, E4c, E5b, E6, E7`; `1` untestable: `E8`).** None of the 4 headline hypotheses survived pre-registration. **Spin-out of `project-89/lohecore` is HELD until `Gate 19D` clears P0 controls.**
  - **Pre-Registered Endpoints (`E1–E8`, canonical family size `m=12` gives `p_holm = 0.012`; `m=11` sensitivity `0.011`; item-level bootstrap holds 3 trained networks fixed, so seed-level evidence is `3/3` sign agreement `p=0.125`, paired seed `t = 1.50 / 1.87 / 2.25`, `df=2`, `p = 0.14 / 0.10 / 0.08`):**
    - **`E1` (Positive-control sanity gate, Stage 0 `seed=101`):** **PASS** (`llama_qknorm_4L` `1x = 1.000` at `lr=1.5e-4`), *caveat:* on confirmatory seeds `[211, 212, 213]`, `llama_4L` (seed 212) and `llama_12L` (seed 211) each failed to escape the `~0.21` bag-of-values saddle on `1/3` seeds.
    - **`E2` (`MQAR@4x: su2 − best Llama`), `E3a` (`su2 − u1`), `E3b` (`su2 − t2`):** **ALL FAIL.** `split_fiber_llama_4L` (`7.37 MFLOP/tok`, `262K tok/s`, `6.4×` faster than `su2`), `lohe_v2_t2_abelian`, and `lohe_v2_su2_nonabelian` all hit `3/3` `100.0% → 100.0% → 100.0%`; `E2` failed `3/3` sign rule due to ceiling ties (`[0.0, +0.8025, 0.0]` vs `llama_4L:YaRN`), `E3a` failed (`[+0.726, +0.799, 0.0]`, `u1` training instability on 2/3 seeds at upper-edge `lr=2.4e-3`), `E3b` tied identically (`0.0`). Under `m78_k8` sparse unfold, `split_fiber` held `1.000`, `t2` `0.989`, `su2` dropped to `0.925`. **Attribution:** MQAR 4× length extrapolation is explained by **Pillar 2 (split positional fiber on plain Llama)**, not LoheCore dynamics.
    - **`E4a` ($S_3$ `su2 − u1`: `+5.57` `[5.27, 5.86]`), `E5a` ($A_5$ `su2 − u1`: `+4.80` `[4.72, 4.89]`), `E5c` ($A_5$ `su2 − looped_llama_4L`: `+5.76` `[5.68, 5.85]`):** **NARROW PRE-REG PASSES (`3/3` sign agreement, `p_holm = 0.012` at `m=12`)**, with mandatory caveats: (i) **no architecture solves $A_5$** (`id24_fin = 0.009–0.020 ≈ 1/60` chance across ALL arms; the `~11.5–12.1` horizon ceiling matches the shortest `wl ∈ {12, 18, 24}` curriculum length), (ii) **`E4a`/`E5a` are fiber-DOF confounded** (`su2` = `96`, `t2` = `64`, `u1` = `32` active fiber DOF; `90.6K / 181.2K / 271.9K` dead spin params), and (iii) `E5c` comparator `looped_llama_4L` used its $S_3$-selected LR (`1.5e-4`) and stayed near chance loss (`3.7–3.9`) on $A_5$.
    - **`E4b` ($S_3$ `su2 − t2`: `+1.02`, 2/3 seeds), `E4c` ($S_3$ `su2 − looped_llama_4L`: `-4.63`), `E5b` ($A_5$ `su2 − t2`: `-1.11`, seeds `[-6.58, -7.66, +10.91]`):** **ALL FAIL.** **`lohe_v2_t2_abelian` (`8.06`, seeds `[11.44, 11.59, 1.15]`) averaged higher than `su2` (`6.95`, seeds `[4.86, 3.93, 12.06]`) on non-solvable $A_5$** despite $A_5$ being perfect (trivial abelianization) and `su2` having 50% more fiber DOF (`96` vs `64`) — proving the prefix horizon is carried by nonlinear MLP/attention/coupling dynamics rather than a homomorphic fiber algebra. **Under Rule `P1-3`, non-Abelian `SU(2)` attribution is UNSUPPORTED.** On $S_3$, **`looped_llama_4L`** beat `su2` (`21.30` vs `16.66`) and at test-time depth `S=10` nearly solved OOD `L=32` (`ood_32_S10 = 31.74/32`, final acc `0.92–0.98`), while `su2` degraded with extra depth on `2/3` seeds.
    - **`E6` (`lohe_v2_sphere` WikiText `ctx1024 − ctx256`: `+0.0221` nats, `3/3` wrong direction) & `E7` (`sphere − llama_12L:trunc256`: `+0.4409` nats, `3/3` wrong direction):** **BOTH FAIL** on Stage 2A (`1,500 steps = 12.29M` tokens, `bs=32 × 256 = 8,192 tok/step`; `153.40 → 156.73 PPL`). *(Single-seed Stage 2B at `6,000 steps = 49.15M` tokens flips sign on `sphere`: `55.82 → 53.86 → 54.33 PPL`, `ctx1024 − ctx256 = -0.027` nats, `p=0.022`, matching `llama_4L:trunc256 = 54.34` but trailing `llama_12L:trunc256 = 48.36` — showing E6 depends on budget, not rescuing E6.)*
    - **`E8` (Pillar 4 adaptive halting on `su2`):** **UNTESTABLE** (only `1/3` seeds on $A_5$/$S_3$ and `0/3` on $Z_2$ cleared `val S10 − S3 >= 0.05`). Across **ALL 18 tested runs (`36` trigger × run points across 5 architectures)**, `separatrix_perturb` lost to equal-compute fixed depth in `17/18` runs and `dtheta_settling` lost in `16/18` (`35/36` weakly Pareto-dominated by a single fixed depth using equal or fewer blocks, including `looped_llama_4L` $S_3$ where `3/3` seeds were testable with `+0.80` depth gain). **Both `separatrix_perturb` and `dtheta_settling` triggers are RETIRED as claimed mechanisms.**
  - **Exploratory Findings (`Source of Truth ONLY` — STRICTLY WITHHELD FROM PUBLIC BRIEF per Opus Pass 4 §4.2/§4.3):**
    - *Most robust positive in Gate 19C:* **`split_fiber_llama_4L` (Pillar 2 on plain Llama)** hits `3/3` `100%` MQAR `1x → 4x` (`100%` `m78_k8`, `6.4×` faster than `su2`) and extrapolates gracefully on WikiText up to `4×` (`54.63 → 53.06 → 53.59` at `49.15M` tokens).
    - *Undertrained Stage 2A WikiText (`1,500 steps = 12.29M` fresh tokens, 3 seeds `[301, 302, 303]`):* `lohe_v2_su2_nonabelian` (`83.62 → 81.80 → 83.10 PPL`, `m78_k8 = 83.36`) and `lohe_v2_u1_abelian` (`84.45 → 82.86 → 84.35 PPL`) outperformed `llama_qknorm_12L:trunc256` (`98.99 PPL`) by `-0.1765` / `-0.1607` nats (`3/3` seeds, seed-level paired `t ≈ 4.1, p ≈ 0.027`; LR asymmetry ruled out as main driver because `llama_12L` peaked interior at `0.0032` and `su2` already beat `llama_12L` at matched `0.0032`: `4.960` vs `5.044`). **Mandatory caveats (why NOT public):** (1) **short-context only** (`ctx1024 − ctx256 = -0.0068, p=0.61`; only `ctx512 < ctx256` reached `-0.0224, p=0.003, 3/3`), (2) **heavily undertrained** (`83–99 PPL`, no converged `49M`-tok run for `su2`/`u1`/`t2`), (3) **`1.83×` slower wall-clock** (`28.9K` vs `52.9K tok/s` — at wall-clock parity Llama-12L plausibly catches/passes `su2`), (4) **`91%` of the gain is shared with Abelian `u1`** (`su2 − u1` not `3/3`), and `t2` was omitted from Stage 2A.
    - *Post-Pass-4 CPU Verification Closure (`Opus §6 VERIFY #1–#9` resolved 2026-11-26):* **Strict FP32 causality & cross-batch isolation audit (`Opus P0-2 / VERIFY #7`) PASSED `0.000e+00` max diff across ALL 10 arms** (`future_leak_max_diff = 0.000e+00`, `cross_batch_max_diff = 0.000e+00`, independent eval window slices). Confirmed `Stage 2A = 1,500 steps (12.29M toks)` vs `Stage 2B = 6,000 steps (49.15M toks)` at `8,192 tok/step`; confirmed `wl ∈ {12, 18, 24}` and `S_train ∈ [3, 7]`; confirmed `blocks_per_item` counts perturbation readouts (`3.2–3.6` vs `1.45–1.53`) and the 3 equal-accuracy `sep`/`dth` runs differed on `22–34/300` items; confirmed `analytic_flops_per_token` omits fiber-transport ops.
  - **Mandatory `Gate 19D` (`LoheCore-v3`) P0 Entry Requirements (before any `project-89/lohecore` release):** (1) Seed-as-unit inference (`≥8` confirmatory seeds + convergence-rate vs conditional-performance split), (2) DOF-matched Abelian `T³` (`96` DOF) + zero dead rows + strictly homomorphic fiber-only $A_5$ mechanistic test, (3) fused Triton/`torch.compile` spin kernel + measured profiler FLOPs, (4) **`≥49M`-token multi-seed WikiText** pitting `su2`, `t2`, `u1`, `split_fiber_llama_12L`, `llama_12L` at matched FLOPs AND wall-clock, (5) fix baseline `std=0.02` embedding/RMSNorm init so Llama trains `100%` of seeds + middle-of-plateau 2-seed LR selection + per-task LR on $A_5$, (6) harder MQAR off ceiling (`split_fiber_llama` as primary comparator), and (7) Pillar 4 forced-halt bit-exact equivalence + oracle/random halting nulls if testing new off-cone/holonomy triggers (`EXP-NEXT-04`).
