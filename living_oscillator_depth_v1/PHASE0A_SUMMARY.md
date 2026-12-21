# Phase 0A Summary — Living Looped Inner-Layer Oscillator Depth Pilot

**Evidence Tier:** `PRELIMINARY / EXPLORATORY` (Phase 0A DEV Pilot — **Verdict: `PIVOT_HONEST_NEGATIVE`**, NOT promoted to Phase 1 confirmatory)  
**Branch:** `research/living-oscillator-depth-v1` (branched cleanly off audited `living_coherence_reasoning_v1` commit `ceaab2d88498fdd6cbc74ee130f3804214979ba1`)  
**Frozen Reader:** `Qwen/Qwen2.5-0.5B-Instruct` (`float32` MPS; zero neural networks added, zero gradient training, zero keyword/regex routing)

---

## Plain-English Summary

1. **What we tested:** Whether looping an anatomy-selected inner block of a small frozen model's layers — paired with closed-form orthogonal/contractive chart return maps, sphere anchoring, living coupling updates across cycles, and Coherence-Capital-inspired adaptive stopping — unlocks multi-hop reasoning depth without scratchpad tokens or training.
2. **Outcome:** **Clear, honest negative (`PIVOT`) on zero-training frozen-layer looping, paired with a striking discovery from instrument calibration.**
   - All six technical verification gates passed cleanly (single-pass identity, block-attention parity, pre-bias radar invariance, exact whole-state rollback, and zero vocabulary overlap).
   - **Instrument calibration bombshell:** When handed only the three relevant memos on a clean desk — even in reversed order, with zero scratchpad tokens — the frozen small model solved every single three-hop chain perfectly. Burying those exact same memos inside a crowded thirty-block document caused single-pass accuracy to collapse all the way down to near zero, with half the answers falling back to copying the demonstration example.
   - **Looped cavity verdict:** On held-out development worlds, looping frozen inner layers with living couplings tied the static frozen-coupling loop, barely moved above single-pass overall, and was actually edged out by the shuffled random-coupling control. Adaptive Coherence-Capital-inspired stopping tied plain confidence-only stopping and grew more confident on wrong answers in over half of the two-hop cases.
3. **Mechanically, *why*:**
   - First, the frozen model did not lack three-hop latent depth on clean inputs — its failure on crowded documents was **competitive retrieval and interference collapse**.
   - Second, cycle-by-cycle radar telemetry revealed the exact breakdown of zero-training frozen looping: on cycle one, the middle layers locked onto the first clue over half the time, **but across cycles two, three, and four, attention never once hopped to the second or third clue** — and by cycle three it began losing its lock on the first clue as well. Because the frozen weights were never trained to recycle an exit representation back into a fresh entity-lookup query at an earlier layer, looping rotated the hidden state without launching a second lookup; worse, reinforcing the first-clue block caused the living couplings on the not-yet-seen second and third blocks to decay, actively blinding later cycles to them.
   - Out-of-sample neutral chart alignment did confirm real geometric structure (closed-form rigid orthogonal alignment matched entry charts dramatically better than random rotations and preserved full effective rank, whereas regularized anisotropic ridge collapsed effective rank tenfold).
4. **What this tells us to try next:**
   - **Do not burn confirmatory compute forcing zero-training loops onto a frozen single-pass model.** Looping inner layers for latent multi-hop relay genuinely requires either recurrent-trained weights (as in Google's Looped Transformers) or a native coupled-oscillator substrate built for continual evolution (`Living Mind`).
   - **Move directly to Phase 0B (Prose Boundary & Oracle-Evidence Isolation Mechanism) and Clean-Desk Multi-Hop Relay:** Since our calibration just proved this exact frozen model already achieves perfect direct-answer three-hop accuracy once the three relevant memos are placed cleanly on its desk, isolating *how* to segment continuous prose cleanly and retrieve multi-hop memos onto a clean desk without losing context is where the huge immediate unlock lives.

---

## Technical Details & Receipts

- **Phase 0A-0 Mandatory Gates (`test_0a.py`):** `6/6 PASS` (`gate3_tau1_hf_max_abs_diff = 4.51e-5`, exact greedy decode match, `gate4_block_vs_seq_max_abs_diff = 5.99e-5`, `gate4_prebias_radar_invar_diff = 0.0`, exact `tau*=1` & `tau*=2` rollback parity, `gate6_tau1_suffix_causal_diff = 0.0`, `0/96` vocab overlap with `living_coherence_reasoning_v1`).
- **Neutral Out-of-Sample Return Map Quality (`calib_eval`, `24` fit / `12` eval neutral paragraphs):**
  - Anatomy-selected 10-layer cavity `[4, 13]`: `Procrustes cos = 0.7496`, `AffineProcrustes 0.7412`, `PolarOrthOnly 0.7403`, `MeanShiftOnly 0.7217`, `AnisoClip 0.6972 (eff_rank = 5.25 vs 58.26)`, `NormOnly 0.6870`, `RandOrth 0.2911`.
  - Deeper middle cavity `[8, 17]`: `AffineProcrustes cos = 0.8312`, `Procrustes 0.8304`, `PolarOrthOnly 0.8303`, `MeanShiftOnly 0.7893`, `AnisoClip 0.7540 (eff_rank = 6.04 vs 59.83)`, `NormOnly 0.7539`, `RandOrth 0.3634`.
  - Frozen external `CLR` null scale (`16` mismatched prompts): `c_scale = 0.137043` (`null_max_q90 = 0.06167`).
- **Phase 0A-1 Instrument Calibration (`16` DEV-tune worlds, `SinglePass tau=1`, direct `Code:`):**
  - `single_memo`: `100.0%` (`16/16`), `oracle_3memo_fwd`: `100.0%` (`16/16`), `oracle_3memo_rev`: `100.0%` (`16/16`), `demoCopy = 0.0%`.
  - Full 30-block competing docs: `full_h1 = 56.2%` (`demoCopy = 12.5%`), `full_h2 = 18.8%` (`25.0%`), `full_h3 = 0.0%` (`50.0%`).
- **Phase 0A-2B Locked DEV-Screen (`32` untouched worlds, `NormOnly_CLR` preselected from DEV-tune `[4, 13]`):**
  - `SinglePass`: `h1 = 43.8%`, `h2 = 0.0%`, `h3 = 3.1%`, `h23 = 1.6%` (`candTop1 = 7.8%`).
  - `Reset_CLR`: `h1 = 43.8%`, `h2 = 6.2%`, `h3 = 3.1%`, `h23 = 4.7%`.
  - `Winner_Static (dK/dt = 0)`: `h1 = 43.8%`, `h2 = 6.2%`, `h3 = 6.2%`, `h23 = 6.2%`.
  - `Winner_FrozenAfter1`: `h1 = 43.8%`, `h2 = 6.2%`, `h3 = 6.2%`, `h23 = 6.2%`.
  - `Winner_CLR_Fixed4`: `h1 = 43.8%`, `h2 = 9.4%`, `h3 = 3.1%`, `h23 = 6.2%` (`gain_vs_best_control = 0.0 pp`).
  - `Winner_ShuffledCLR`: `h1 = 40.6%`, `h2 = 12.5%`, `h3 = 3.1%`, `h23 = 7.8%`.
  - `Winner_CLR_Halt_Cp05`: `h1 = 43.8%`, `h2 = 3.1%`, `h3 = 3.1%`, `h23 = 3.1%` (tied `Halt_BornP00 = 3.1%`; `wrong_confidence_increases`: `10/32` h1, `17/32` h2, `14/32` h3).
  - `h3` cavity radar top-block hit `[Hop1, Hop2, Hop3]`: `tau=1: [53.1%, 0.0%, 0.0%]`, `tau=2: [50.0%, 0.0%, 0.0%]`, `tau=3: [21.9%, 0.0%, 0.0%]`, `tau=4: [21.9%, 0.0%, 0.0%]`.
- **Raw Local Receipt:** `.local/living_oscillator_depth_v1/phase0a/phase0a_results.json` (`1,707.8 s` on Apple Silicon MPS; all scripts and raw data permanently preserved).
