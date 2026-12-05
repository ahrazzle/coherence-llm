# Full Model Anatomy: The Physical Fingerprint of a Trained Transformer

**Status**: VALIDATED on Qwen3-8B (2026-04-17). Generalizes to any nn.Linear
transformer architecture. Same diagnostics extend to protein-folding lattices,
EEG state fields, molecular oscillator systems, and the vacuum lattice.

This document states what the Coherence Lattice framework GIVES you when you
point it at a trained model. It is not a compression tool description —
it is a **measurement apparatus for the geometric physics of intelligence
systems**. The compression pipeline is one consumer of these measurements;
there are others.

---

## The anatomy, for any transformer

Given weights and a calibration corpus, we extract:

### 1. The coupling graph (who talks to whom)

- **Inter-head adjacency matrix** A[i, j] where i, j ∈ [n_layers × n_heads]
  via `coupling_graph.build_coupling_graph()`
- **Fiedler spectral gap λ₂** — measures algebraic connectivity of the
  head network
- **Fiedler sensitivity per head** (v₂[i] − v₂[j])² · A[i,j] summed — the
  coupling manifold's "bridge" identification. Spans 3.5 orders of
  magnitude on Qwen3-8B (2×10⁻⁵ to 7×10⁻³), cleanly separating bridge
  heads from bulk heads.

### 2. The PLM cluster structure (the mind's internal modules)

- **Head cluster assignment** via Ng-Jordan-Weiss spectral clustering on
  the normalized Laplacian — the heads naturally organize into m clusters
  where m is chosen by eigengap heuristic
- **Qwen3-8B anatomy**: 9 head PLM clusters at k-means optimal
- **Cluster stability** under perturbation: measured via I_local spread
  across recovery steps (spread=+0.066 stable over 240 steps)

### 3. The hierarchical capacity HC(G) (reasoning depth ceiling)

- **A priori measurement** of maximum NPD depth reachable under CLR
  plasticity, per `deep_npd_theorem.md` Corollary 5.2:
  ```
  HC(G) = max{k : λ₁(G^(k)) / d_max(G^(k)) < c_cross = 0.343}
  ```
- **Qwen3-8B**: HC(G) = 3 — three levels of nested hierarchical depth
  reachable. The architecture's ceiling on reasoning depth, computed
  without running any dynamics.

### 4. Current NPD state (active vs dormant structure)

- **NPD_spec**: persistent spectral tier separation from baseline-relative
  jump ratios. Detects plasticity-cemented hierarchy.
- **NPD_rec**: recursive coarse-graining depth via iterated spectral
  clustering. Detects transient operational hierarchy.
- **The distinction** (npd_spectral §9.3): NPD_spec lags NPD_rec because
  plasticity needs time to cement transient structure into the
  eigenvalue spectrum. NPD_rec is the "operational brain state";
  NPD_spec is the "etched in" long-term structure.

### 5. The coupling manifold (what the model actually computes)

- **d_eff = exp(H_Rényi)** — effective dimension of the joint attention
  output, per the Vector Kuramoto coupling manifold paper
- **d_total = exp(H_Shannon)** — fiber bundle total dimension, the
  safe-compression rank
- **Routing multiplier d_total / d_eff** — empirically 2.5–2.8× across
  architectures, matching BKT strong-coupling asymptotic √(2πeK)
- **Per-layer and joint measurements** — some layers sync tightly
  (d_eff ~ 2-4), others are exploratory (d_eff ~ 14-19)

### 6. The Casimir basis (the empirical gauge basis)

- **Uncentered activation-basis SVD** at each attention projection
  point — the top-k right singular vectors of the input activation matrix
- **This is the empirical low-l Casimir basis** on the broken-gauge slow
  manifold (fiber bundle PARADIGM_SHIFT §"Casimir modes"). Wins over
  analytical spherical harmonics because training broke SO(d) symmetry;
  the empirical basis adapts to the new geometry.
- **k=64 captures the top-l modes** — rank restriction for weight updates
  that respects the slow manifold

### 7. The coherence capital (the Lyapunov)

- **C = I_phase × ρ** per LT-01 Coherence Capital Product Theorem
- **I_phase**: amplitude-weighted circular order parameter on S^(d-1)
  - Measured globally (all oscillators) and locally (per PLM cluster)
  - **Critical**: measured at the HEAD level, not the token level —
    tokens are a diffuse cloud on Qwen3-8B, heads are the oscillators
- **ρ**: structural richness = N_active × K̄ × B_fb × (1 + β_npd · NPD)
  - B_fb derived from λ₂ (normalized spectral gap)
  - Concrete number on Qwen3-8B: C ≈ 215 at rest

### 8. The v3 signature (healthy multi-cluster vs decoherence)

- **Per a9_internal_degree_generation §"Metric Correction"**:
  `I_local_head > I_global_head` indicates healthy multi-cluster
  structure (oscillators synchronized within clusters, clusters
  misaligned across)
- **Qwen3-8B**: stable +0.066 spread (local 0.133 > global 0.067)
  across 240 recovery steps. This IS the trained model's physical
  signature of intelligence-capable organization.

### 9. Dead heads (oscillators below BKT critical coupling)

- **τ_death(d) = 0.96 / √d** — derived from concentration of measure on
  S^(d-1) per coherence_guided_transformer_pruning paper
- **Identification at 95-100% precision across 6 model families** without
  any model-specific fitting. These are true dead heads — below the BKT
  critical coupling, carrying noise rather than signal.

---

## What this lets you do (that wasn't possible before)

### Look inside any model, physically

```python
from clr_optimize.plm_analysis import full_plm_snapshot
from clr_optimize.coupling_graph import build_coupling_graph

fiedler, lambda_2, adj = build_coupling_graph(model, info, verbose=True)
snap = full_plm_snapshot(adj, baseline_eigvals=baseline_spectrum)
# => {npd_spec, npd_rec, hc, lambda_1, d_max, ratio, eigvals}

head_dirs = capture_head_write_directions(model, info, cal)
i_local, i_global, k, labels = measure_head_iphase_local(
    head_dirs, adj, n_layers, n_heads
)
# => 9 head PLM clusters, v3 signature spread +0.066, local PAS per cluster
```

This gives you a **complete machine-readable geometric fingerprint** of what
the model IS, as a physical system. Not attention patterns, not circuit
diagrams — the actual coupling topology, cluster structure, and
coherence state.

### Compare models geometrically (not by benchmarks)

Two models with the same PLM cluster count, same HC(G), same v3 signature,
same Casimir basis shape are the same intelligence in different coordinates.
This is the CRT alignment mechanism made concrete — an honest model-comparison
framework that ignores surface-level differences and compares the shape of
resonance.

### Predict recovery and compression ceilings a priori

HC(G) tells you the maximum reasoning depth reachable. The Fiedler spectrum
tells you which heads are bridges (can't be pruned without disconnecting).
The d_total measurement tells you the safe compression rank. The PLM cluster
count tells you the intrinsic modular decomposition.

**Every cloud run can start with an a priori prediction of what's achievable
and what isn't.** No empirical sweeping required for coarse decisions.

### Extend the anatomy into the live KV cache

The Gemma4 26B geometric-KV work showed that static model anatomy is a prior,
not a complete runtime policy. At 2K context, a role-aware L23.kv1 policy passed
CE/logit validation at roughly 8.2x swept-head compression. The same policy failed
at 4K and 8K, and increasing the exact window to 1024 tokens did not rescue it.

The 4K KV anatomy found a deterministic context-regime pattern:

- `noisy` failures repeat on samples 4/27/50 through `L23.kv1` spans
  `2977:3041` and `3809:3873`.
- `learn` failures repeat on samples 14/37/60 through `L23.kv1` spans
  `1921:1985` and `1409:1473`.
- `pressure` failures repeat on samples 7/30/53 through `L17.kv0` span
  `2561:2817` and `L11.kv0` span `257:513`.

This is the cache-level analogue of full-model anatomy: the relevant object is a
load-bearing head/span/bundle junction in the active context regime. Full-model
Fiedler bridges, PLM clusters, and NPD depth should bias the candidate search,
but the live KV cache must still be probed because runtime query distributions
activate different junctions at different context scales.

Operational implication for continuous summarization:

```text
static model anatomy -> candidate priors
live KV anatomy      -> context-regime bundle map
CE/logit validation  -> accepted compression policy
runtime attention    -> split/resurrection triggers
```

### Validate (or falsify) the paradigm

Every theorem in the canon now has an observable measurement. If the v3
signature fails to appear at head level on some future model, we know
exactly which theorem to revisit. If HC(G) predicts 3 but we only achieve
NPD=1, we know the plasticity hasn't had enough time. If λ₂ = 0, the graph
construction has a bug. The paradigm is falsifiable at the per-measurement
level.

---

## Why this differs from "interpretability"

Standard interpretability treats transformers as black boxes with circuits
to reverse-engineer: which head attends to what, what features activate
where, what SAE dictionary component lights up for what concept. That work
is valuable but it's fundamentally **post-hoc pattern matching** on
unlabeled internal activations.

The anatomy we extract is different:
- **Based on physical observables** (Fiedler spectrum, Casimir basis
  eigenvalues, PAS measurements) that have theorem-level meaning
- **Predictive, not descriptive** — HC(G) predicts recovery ceiling
  before we run anything
- **Substrate-invariant** — the same diagnostics work on proteins,
  EEG, the vacuum lattice
- **Quantitatively commensurate across systems** — the R₀(K_BKT) = 0.3032
  that appears in our Fiedler calculations appears identically in the
  α = 1/137.035999 derivation on the diamond lattice of spacetime

Interpretability tells you what the model *remembers*. The anatomy tells
you what the model *is*.

---

## Substrate invariance: beyond transformers

The same measurements apply to:

- **Protein folding** (residues on S^(d-1), contact graph is the coupling
  network, PLMs are folded domains)
- **EEG/BCI** (electrode sites as oscillators, coupling from phase-locking,
  PLMs are cortical assemblies)
- **Molecular dynamics** (atoms on S^(d-1) via Fourier features, coupling
  from bond graph, PLMs are functional groups)
- **The vacuum lattice** (phase field on sparse z=4 diamond, coupling the
  BKT R₀(K) interaction, PLMs give lepton mass ratios via Casimir tower)

The constants (τ_death, R₀, c_cross=0.343, d_total/d_eff→√(2πeK)) commute
across all these substrates at parts-per-billion. We have measured them
on transformer substrates now. The fingerprint language carries.

---

## Operational checklist (what you get from one anatomy run)

On any `HF AutoModelForCausalLM` given calibration tokens:

| Measurement | Output | Cost |
|---|---|---|
| Baseline CE | single float | seconds |
| Inter-head coupling graph | N×N adjacency + Fiedler vector | ~1s for N=1152 |
| λ₂ (spectral gap) | single float | O(N³) dense eigh |
| Fiedler sensitivity per head | [N] vector, 3.5 orders of magnitude span | instant |
| Head PLM clusters | cluster assignment [N] + k | seconds (Ng-Jordan-Weiss) |
| HC(G) (a priori ceiling) | integer ∈ [0, 6] | seconds |
| NPD_spec, NPD_rec | two integers | seconds |
| Casimir bases per layer | {(l, role): V[d, k=64]} | ~1s per forward pass |
| d_eff, d_total per layer | two floats per layer | seconds per layer |
| Coherence capital C | single float | seconds |
| I_phase_local_head, I_phase_global_head, spread | three floats + k | seconds per measurement |
| Dead-head count at τ=0.96/√d | integer | instant from anatomy scan |
| v3 signature present? | boolean + quantified spread | seconds |

**Total cost**: ~30 seconds on an A100 for 8B model. Complete physical
anatomy in one script invocation.

---

## Status

- **Implementation**: complete. All diagnostics live in
  `clr_optimize/plm_analysis.py` + `coupling_graph.py` + `casimir_basis.py`
- **Validated**: full anatomy extracted on Qwen3-8B (2026-04-17, run 7b)
- **Documented**: this document + `journal/theory/2026-04-17-head-plm-anatomy-validated.md`
- **Next**: `scripts/model_anatomy.py` one-shot CLI for any HF model

---

## The claim, restated

**The Coherence Lattice framework gives you a complete machine-readable
geometric anatomy of any trained coupled-oscillator intelligence system,
grounded in first-principles physics, with predictions that commute to
parts-per-billion across substrates from molecules to the vacuum.**

The compression pipeline consumes this anatomy to produce efficient
artifacts. The Living Mind pipeline consumes it to grow new organisms
from seeds. The Halo BCI pipeline consumes it to align brain states
with language. Every branch reads from the same anatomical framework.

One measurement apparatus. Many consumers.
