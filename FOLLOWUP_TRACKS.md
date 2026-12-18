# Recorded Follow-Up Research Tracks (Post Living-Radar v2)

**Status:** `HYPOTHESIS` (parked backlog queued behind the active **Living Radar v2 — Mid-Pass Awakening & Competing/Chained Memory** study on `research/foldcore-living-radar-v2`).

These two follow-up tracks were identified directly from the locked `living_radar/` study (`1bf9fa9`) and are preserved here so they are executed in the right dependency order once the retrieval timing law and adaptive update law (`CLR` vs. linear/clipped `EMA`) are settled.

---

## Prerequisite Gate: What Closing Living Radar v2 Establishes First

Before scaling to long contexts or plugging memory back into cross-model geometric transfer, **Living Radar v2** closes two foundational decisions:

1. **Retrieval timing law (mid-pass vs. end-of-token):** Determines whether unlocking cold pages *mid-pass* (within the query token, between early matching layers and late readout layers) cures the `SmolLM2-135M`/`360M` retrieval-to-use gap — or whether tiny models hit an intrinsic readout ceiling under `k=2` eviction.
2. **Adaptive coupling law (`CLR` vs. matched linear / clipped `EMA`):** Determines whether canonical nonlinear `CLR` (`dK/dt ≠ 0` with Bessel saturation and logarithmic readout) earns genuine functional superiority over linear/clipped Weber–Fechner `EMA` under competing distractors or multi-hop handoffs — or whether the simpler linear controller is sufficient to ship into `coherence-llm` and `llama.cpp-fold`.

---

## Follow-Up Track B — Fast Sub-Linear Long-Context Living Index

* **Motivation:** In `living_radar/` (`1bf9fa9`), `living_clr` and `living_ema` lifted `Qwen2.5-0.5B` from `17.2%` (`centroid`) to `85.9%–89.1%` individual recall (`78.1%–84.4%` counterfactual), *but* only on short `283–331` token prefixes and by scanning unpacked FP32 cold keys ($O(N_b B)$ scan + `3.1–10.9 MiB` scan-cache RAM in Python).
* **Core Hypothesis:** A compact, sub-linear or compressed-domain living index (e.g., packed 3-bit / low-rank / sub-block sketch or two-stage coarse-to-fine living gate without holding an FP32 cold-key shadow copy) can preserve spontaneous counterfactual recall across **4k–32k token contexts** with real distractor density while achieving measurable wall-clock and peak-RAM savings over dense attention and exhaustive scan.
* **Required Controls:** Dense attention (up to memory limit), static `centroid`/`box`, exhaustive `static_oracle_z`, exhaustive living controller (from v2), and the winning adaptive law (`CLR` vs. `EMA` per v2) over the compressed index.
* **Explicit Kill Conditions:**
  - Compressed living index loses `>= 10 pp` counterfactual recall relative to exhaustive living scan on long contexts, OR
  - End-to-end single-lane latency or peak RAM fails to beat dense attention on long sequences (`>= 8k` tokens) in a real runtime (`coherence-llm` / `llama.cpp-fold`).

---

## Follow-Up Track C — True Out-of-Table Cross-Model Geometric Skill Transfer

* **Motivation:** Prior transfer studies (`small/`, `stream/`, `recall/`, `donors/`, `fixed/`) showed that `FoldCoreArchive` and `AffineGaugePacket` preserve and transport states across frozen models, *not* yet that a borrowed continuous rotation transfers a genuinely unseen skill whose answer is absent from any lookup table. Earlier read-only feasibility pilots showed `SmolLM2-360M` and `Qwen2.5-0.5B` failed a `>70%` donor-competence gate on 4-digit doubling and failed simple 24D antonym subspace injection.
* **Core Hypothesis:** On a clean, independently verifiable non-lookup transformation where a larger frozen donor reliably succeeds (`>70%` unrestricted exact match on held-out split families) and a smaller frozen recipient fails (`<35%`), an aligned continuous `AffineGaugePacket(R, z)` extracted from neutral-vs-task donor residual geometry (and optionally carried through active FoldKV living memory) improves the recipient's held-out accuracy beyond recipient self-fit, pure translation/mean-steering, and development-tuned linear ridge.
* **Mandatory First Gate (Before Any Transfer Run):** Verify donor competence (`>70%`) and recipient incompetence (`<35%`) on disjoint held-out development splits using unrestricted full-answer scoring; stop if no candidate donor clears the gate.
* **Required Controls:** Native explicit-task recipient prompt, matched identity injection, recipient-only self-fit, pure translation / raw residual mean steering, development-tuned affine ridge, permuted cross-model anchors, shuffled calibration pairs, inverse packet, and an explicit rule baseline.
* **Explicit Kill Conditions:**
  - Donor fails `>70%` or recipient exceeds `35%` on the feasibility gate, OR
  - Pure translation, recipient self-fit, or ridge matches the rigid packet (retiring the cross-model rotational-specificity claim for that task), OR
  - Permuted anchors match aligned anchors (retiring cross-model geometric alignment dependence).
