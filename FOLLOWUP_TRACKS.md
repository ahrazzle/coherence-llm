# Recorded Follow-Up Research Tracks (Post Living-Radar v2A)

**Status:** `HYPOTHESIS` (queued backlog following the closed **Living Radar v2A** locked study and **Dev Gate B** competition diagnostic on `research/foldcore-living-radar-v2`).

---

## Closed Prerequisite Findings (What Living Radar v2A + Dev Gate B Settled)

Before scaling to long contexts or revisiting cross-model transfer, our locked v2A confirmatory study (`living_radar_v2a/`) and dev-only Gate B competition pilot settled two foundational architectural decisions:

1. **Retrieval timing law — ship clean end-of-token living updates, NOT mid-pass layer-by-layer preview:**
   - Locked `living_radar_v2a/` (`N = 128` pairs = `256` histories/model, `768` total) **confirmed** Hypothesis A1 that guaranteeing early access on `SmolLM2-135M` produces a `+23.44 pp` CF gain (`forced_L3 = 67.2%` vs `forced_tlast = 43.8%` CF, `Holm p = 3.62e-6`; `forced_L3` vs `forced_L10 = +24.22 pp` CF), while no early-name timing advantage was established on `SmolLM2-360M` (`+3.91 pp` CF, `raw p = 0.3018`, `Holm p = 0.9053`) or `Qwen2.5-0.5B` (`+0.78 pp` CF).
   - However, blind **Event-Gated Anytime Preview** **failed** on fresh confirmatory names (`1/6` Family 1, `0/8` Family 2, `1/6` Family 3; composite `timing_causality_135m_pass = false`): `75%` of fresh `SmolLM2-135M` histories (`192/256`) failed to wake by layer `9` (`135/256` woke at layers `10+`, including `128/256` at `L18–19`, and `57/256` never woke), and non-name previews reduced recall on both `SmolLM2-135M` (`anytime_skip_name` vs `clr_end`: `−10.16 pp` CF) and `SmolLM2-360M` (`−8.59 pp` CF).
   - Plain **end-of-token living radar (`clr_end` / `ema_end`)** outperformed anytime preview across all three models and replicated strongly on this larger zero-sink-leak panel (`Qwen2.5-0.5B`: `93.0%` ind / `89.1%` CF, exact tie between `clr_end` and `ema_end`; `SmolLM2-360M`: `57.4%–59.0%` ind / `43.8%–44.5%` CF; `SmolLM2-135M`: `37.5%–38.3%` ind / `21.9%–22.7%` CF).
2. **Adaptive coupling law — no isolated Bessel `I_1/I_0` advantage established; logarithmic readout & distractor-clearing matter:**
   - Across both locked single-hop studies (`living_radar/` Family 2 `0/6`, `living_radar_v2a/` Family 2 `0/8`) and an exploratory development-only 5-condition competing-mention pilot (recorded in session logs, not backed by locked receipts in `living_radar_v2a/evidence/`), canonical Bessel `CLR` did not beat matched linear `EMA` on single-hop recall or Astra's surgical no-Bessel `add_K` control under 3-way competition (`Qwen05` dev: `clr` `185/240 (85 cf)` vs `add_K` `187/240 (87 cf)`; `Smol360` dev: exact tie `155/240 (53 cf)`).
   - Two actionable exploratory findings surfaced in that dev pilot instead: (a) **logarithmic readout compression** (`log(1+M)` / `log(K/K_0)`) outperformed unbounded linear `EMA` under competing mentions (`Qwen05` dev: `+5.8` to `+8.3 pp` CF; `Smol360` dev: `ema_log` `+4.2 pp` CF), and (b) **slow passive decay (`0.85`) without active lateral suppression** jammed all living controllers on `switch` and `rep_irrel` (`Qwen05` dev: `40–54%`, below stateless `static_z` `56–58%`).

---

## Follow-Up Track B — Fast Sub-Linear Long-Context Living Index (Recommended Next)

* **Core Hypothesis:** Building on the empirically promising **end-of-token Weber–Fechner living controller with logarithmic readout** (plus testing **active lateral suppression / competitive reset** to cure `switch`/`rep_irrel` distractor hangover), a compact sub-linear or compressed-domain index (packed 3-bit / low-rank / sub-block sketch or two-stage coarse-to-fine living gate without holding an FP32 cold-key shadow copy) can preserve spontaneous counterfactual recall across **4k–32k token contexts** with real distractor density while achieving measurable wall-clock and peak-RAM savings over dense attention and exhaustive scan.
* **Required Controls:** Dense attention (up to memory limit), static `centroid`/`box`, exhaustive `static_oracle_z`, exhaustive end-of-token `ema_log` / `clr_end`, distractor-switch stress (`switch` / `rep_irrel`), and compressed-index living radar.
* **Explicit Kill Conditions:**
  - Compressed living index loses `>= 10 pp` counterfactual recall relative to exhaustive end-of-token living scan on long contexts, OR
  - Active lateral suppression fails to restore `switch`/`rep_irrel` recall above `static_oracle_z` without hurting neutral recall, OR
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
