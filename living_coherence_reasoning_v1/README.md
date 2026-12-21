# Living Coherence Reasoning Suite v1

## What Happened — The Plain-English Story

### 1. What hypotheses were we testing?
We set out to answer two linked questions about why a small, completely frozen language model struggles to reason accurately when distracting or contradictory notes sit in its memory, and whether pure coupled-oscillator attention geometry (zero extra neural networks, zero fine-tuning, zero external calculators, and zero keyword rules) can fix the problem:

1. **Can a single-pass attention controller tell when a question has competing same-name notes versus one unique match, and wait until the question finishes before focusing?** Earlier, our mid-layer word-matching signal was fooled by negation prompts ("ignore the cancelled one") because the word "cancelled" lit up the cancelled note. Here we tested a smooth self-adjusting gate that senses whether mid-layer attention splits across multiple competing notes or locks onto one unique note, and when notes compete, hands control to a deeper semantic reading captured at the exact moment the question ends and the answer is about to begin.
2. **Does reading distracting notes earlier in a prompt corrupt how the model stores the *correct* note inside its memory — even after the controller has already picked the right note?** To test this causally rather than guessing, we built a four-way matched experiment starting from the exact same chosen note. One version kept the full messy memory and softly dimmed distractors; a second kept the messy memory and strictly blocked distractors during answering; a third prevented the chosen note from ever seeing the distracting notes during initial reading while keeping every single word in its exact original position; and a fourth rebuilt a clean, compact prompt containing only the chosen note and the question.

We also ran three secondary checks to probe where these mechanisms stop working: unseen opposite-direction phrasings ("set aside the approved version and calculate the cancelled one" versus the reverse), a step-by-step competition sweep, and a blind fixed-chunk prose reading task where no note boundaries exist at all.

### 2. Did they pass, fail, or come back mixed?
**Both primary hypotheses passed decisively on completely untouched held-out tests, while the secondary studies revealed two sharp, illuminating boundary conditions:**

- **Single-pass smart routing passed every single primary test.** On adversarial negation, it simultaneously beat full dense attention and both earlier specialist controllers by wide margins, while matching or outperforming every specialist across multi-revision conflicts, named distraction, long cluttered histories, and safety checks — including bit-for-bit identical answers on clean single-note prompts.
- **Causal prefill decontamination passed with overwhelming strength.** Isolating the chosen note from earlier distractors at identical original positions produced almost the entire leap in accuracy, while the negative control (when the chosen note happened to come first, with no distractors before it) produced identical answers every single time. The clean compact version generalized strongly to brand-new opposite-direction instructions that never appeared in development.
- **Two honest limits showed up clearly in the secondary checks:**
  - In the single-pass ablation, freezing the attention weights right after the question ended gave the exact same accuracy as letting them keep drifting while writing the answer — so the single-pass gain comes from the combined single-pass controller as a whole and not from drift during generation. Among individual component ablations, replacing the turn-handoff reading sharply hurt adversarial negation, while the individual contributions of the adaptive competition gate and deeper suppression remained statistically unresolved.
  - On blind fixed-size chunks of multi-hop prose (sliced without note boundaries), isolating selected chunks during initial reading actually *hurt* compared with keeping the untouched full-document reading.

### 3. Mechanically, *why* did it behave that way?
Two physical mechanisms frame both the primary wins and the honest negative on blind prose:

- **Why the single-pass controller worked — and what remains unresolved:** The single-pass controller combines three ingredients: a competition-sensitive mid-layer gate, a deeper semantic reading captured right at the turn handoff once the full grammar of the question finishes, and deeper distractor dimming. The combined controller passed every primary test. In the two smaller ablation studies, freezing the couplings during generation left accuracy unchanged. Individually, replacing the turn-handoff reading sharply collapsed adversarial negation accuracy (strong secondary evidence that waiting until the question finishes matters), whereas ablating the adaptive competition gate or deeper dimming alone produced smaller, statistically inconclusive shifts. We therefore attribute the primary single-pass win to the combined controller and leave the individual weights of the gate and deeper dimming unresolved.
- **Why prefill decontamination worked enormously on competing notes — and why blind prose remains an open boundary:** A standard causal reader processes a document strictly left to right. When a later target note is read after several cancelled or conflicting versions of the same case, its stored memory states absorb distracting signals from those earlier notes during initial reading. Merely hiding the earlier notes afterward cannot erase what already leaked into the surviving note's cached states! Blocking those earlier notes during initial reading — even without moving a single word's position — immediately restores near-perfect execution whenever the right note was chosen.
  By contrast, in blind fixed-token prose, removing surrounding pages during initial reading hurt performance relative to keeping the full-document reading. Crucially, independent inspection of every losing example showed that nearly all of them preserved every relevant memo completely intact (and every loss kept the exact answer substrings), and sentence boundaries were never varied independently in this experiment. Thus the harm from removing prior context on blind prose is firmly established, whereas whether broken sentence structure specifically caused it remains a working hypothesis rather than a proven mechanism.

### 4. What does this tell us to try next?
1. **Scope clean-desk re-prefill to structured, self-contained notes until prose boundaries are tested directly.** On note-delimited conflicts, internal geometric retrieval followed by clean re-prefill removes prior-prefix contamination decisively. On blind fixed-size prose pages, however, isolating retrieved pages hurt relative to keeping full-document reading, so isolated re-prefill should not be assumed to help on unsegmented prose without direct testing.
2. **Directly test sentence-aligned versus fixed-cut prose boundaries — and scale to larger frozen readers.** Because the blind prose study changed prior contextual exposure without independently varying sentence-boundary alignment (and most losses kept all relevant memos intact), the clean next step is a controlled comparison of sentence-aligned versus mid-sentence-cut reading alongside broader context-retention ablations, plus replicating the matched four-arm causal contamination law on larger frozen open-weights models once dedicated cloud GPU capacity is allocated.

---

## Technical Details & Receipts

**Evidence Tier:** `MEASURED (Audited)`  
**Frozen Reader:** `Qwen/Qwen2.5-0.5B-Instruct` (`float32` on Apple Silicon MPS; zero fine-tuning, zero trained router, zero external calculator, zero keyword rules)  
**Pre-Run Lock Commit:** `02f2b7b33d18d45c479207cef59f16d062ec4d0b` (`git_dirty: false`)  
**Pre-Run Bundle SHA-256:** `7dbd5e0a839dc14674f04763215058f1c3663ee2bec958389c2bc7b501644026`  
**Reserved Confirmatory Seed:** `CONF_REASONING_V1 = 20261224` (`6,453` excluded normalized historical/DEV/scratch/demo tuples, `443` excluded entities, `1,075` excluded filler content words, `6` excluded DEV paraphrase words, `0` collisions)

### 1. Primary Two-Family Holm-Bonferroni Verdicts ($\alpha = 0.05$)

| Primary Family | Raw $p$ | Holm-Adjusted $p$ | Guards & $+5\text{ pp}$ Floors | Verdict |
|---|---:|---:|:---:|:---:|
| **`F1_UnicityHandoff`** (Single-pass `U`) | `3.48e-05` | **`3.48e-05`** | PASS | **PASS** |
| **`F2_PrefillDecontam`** (Causal `F > S` & `C > U`) | `8.31e-37` | **`1.66e-36`** | PASS | **PASS (`CONFIRMED_PRIMARY`)** |

*Both primary families passed jointly (`both_primary_passed: true`, `confirmatory_credit_eligible: true`).*

### 2. Primary Family 1 (`F1_UnicityHandoff`) — Single-Pass `U` Results

| Condition | Independent Worlds | `U` | Comparator | Mean Diff ($\bar{D}$) | 95% LCB | Exact Mixture $p$ | Guard / Role |
|---|---:|---:|---|---:|---:|---:|---|
| `adv_negation` | 384 | **37.37%** | `P3_add` (`6.90%`) | `+30.47 pp` | `+25.29 pp` | `1.55e-36` | Primary superiority (`m=0`, `>=+5 pp`) |
| `adv_negation` | 384 | **37.37%** | `Q3_hyst` (`24.22%`) | `+13.15 pp` | `+7.90 pp` | `2.03e-10` | Primary superiority (`m=0`, `>=+5 pp`) |
| `adv_negation` | 384 | **37.37%** | `dense` (`14.84%`) | `+22.53 pp` | `+16.77 pp` | `1.37e-22` | Primary superiority (`m=0`, `>=+5 pp`) |
| `multi_rev` | 512 | **48.63%** | `Q3_hyst` (`45.41%`) | `+3.22 pp` | `-0.85 pp` | `7.71e-07` | Primary NI (`m=-0.05`) |
| `misleading` | 512 | **85.35%** | `P3_add` (`83.89%`) | `+1.46 pp` | `-1.18 pp` | `9.80e-08` | Primary NI (`m=-0.05`) |
| `long_clean` | 192 | **98.70%** | `P3_add` (`96.88%`) | `+1.82 pp` | `-0.81 pp` | `3.48e-05` | Primary NI (`m=-0.05`) |
| `long_clutter` | 224 | **79.02%** | `P3_add` (`56.92%`) | `+22.10 pp` | `+15.29 pp` | `7.59e-19` | Primary NI (`m=-0.05`) |
| `clean` | 64 | **100.00%** | `dense` (`100.00%`) | `0.00 pp` | — | — | `128/128` exact token-ID identity |
| `neutral_pad` | 192 | **99.48%** | `dense` (`97.92%`) | `+1.56 pp` | — | — | Loss `<= 2 pp` guard PASS |
| `status_switch` *(diag)* | 384 | **29.95%** | `dense` (`17.58%`) / `Q3` (`26.82%`) / `P3` (`29.30%`) | `+12.37` / `+3.12` / `+0.65 pp` | — | `4.54e-12` / `2.09e-03` / `1.0` | Diagnostic (no regression) |

**Regularization, Ablation Scope & Generation-Time Plasticity Disclosures:**
- Under $\epsilon = 0.05M + 0.02$ and $0 \le K_b \le M \le 100$, the attainable bias floor is $2\log(5.02/105.02) = -6.08144$, so `cap_log = 8.0` is nonbinding over the allowed coupling range.
- Matched `64`-world secondary ablations (`arith_secondary.json`, exact paired mixture $p$-values for `U - arm`):

| Ablation Arm | `adv_negation` Acc | `U - arm` | Mixture $p$ | `misleading` Acc | `U - arm` | Mixture $p$ |
|---|---:|---:|---:|---:|---:|---:|
| `U` (combined controller) | `34.38%` | — | — | `82.03%` | — | — |
| `U_frozen` (freeze after question-end) | `34.38%` | `0.00 pp` | `1.0` | `82.03%` | `0.00 pp` | `1.0` |
| `U_orig_gen` (legacy generation update) | `34.38%` | `0.00 pp` | `1.0` | `82.03%` | `0.00 pp` | `1.0` |
| `U_k3_norm` (replace handoff `H_3` with accumulated `K3`) | `14.06%` | `+20.31 pp` | `0.001199` | `84.38%` | `-2.34 pp` | `1.0` |
| `U_w2_half` (fixed `w2 = 0.5` instead of `u2` gate) | `30.47%` | `+3.91 pp` | `0.629659` | `77.34%` | `+4.69 pp` | `0.302520` |
| `U_cap_log16` (shallower `cap_log = log(16)`) | `31.25%` | `+3.13 pp` | `0.376244` | `82.03%` | `0.00 pp` | `1.0` |

- Generation-time `Q3` coupling updates fired actively during decode (`2,948` nonzero updates and `51` winner flips on `adv_negation`; `3,517` updates and `112` flips on `multi_rev`), altering generated tokens in `8/128` (`adv_negation`) and `2/128` (`misleading`) histories relative to `U_frozen`. Separate primary versus secondary batching also produced tiny MPS floating-point differences in recorded initial coupling vectors (`16/128` `adv_negation` histories, max `0.0016`; `12/128` `misleading` histories, max `0.0003`), with `0` selector changes and `2` `adv_negation` token differences overlapping those discrepancies; the `0.00 pp` accuracy ties between `U`, `U_frozen`, and `U_orig_gen` remain exact.
- **Scoped Mechanism Attribution:** **We attribute `F1_UnicityHandoff`'s primary success to the combined single-pass controller (`U`), withhold any claim that post-handoff generation-time coupling drift drove the F1 accuracy lift, report the turn-handoff ablation (`U_k3_norm`, `+20.31 pp`, `p = 0.0012` on `adv_negation`) separately as strong secondary evidence on negation, and leave the individual contributions of the adaptive unicity gate (`u2`) and deeper confinement (`cap_log = 8.0` / `-6.08144`) statistically unresolved in the 64-world secondary ablations.**

### 3. Primary Family 2 (`F2_PrefillDecontam`) — Causal Prefill Contamination Decomposition

Exact algebraic paired decomposition $C - U = (S - U) + (F - S) + (C - F)$ (`max residual = 0.0`) from identical pre-replay `top_qend(U)` (`0/1,536` selector mismatches):

| Condition (`N=384` worlds) | `U` | `S` (Stale orig) | `F` (Fresh orig) | `C` (Fresh compact) | `S - U` | **`F - S` (Causal Prefix)** | `C - F` (Compact) | `C - U` (Total) | `b* == 0` `S == F` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`adv_negation`** | 37.37% | 41.67% | **65.36%** | **68.88%** | `+4.30 pp` | **`+23.70 pp`** (`150W/1L`, `p=2.46e-29`) | `+3.52 pp` (`28W/1L`, `p=1.97e-04`) | **`+31.51 pp`** (`p=8.31e-37`) | **`276/276`** |
| **`status_switch`** | 29.95% | 33.72% | **83.07%** | **83.20%** | `+3.78 pp` | **`+49.35 pp`** (`244W/1L`, `p=1.42e-58`) | `+0.13 pp` (`2W/1L`, `p=0.880`) | **`+53.26 pp`** (`p=1.14e-61`) | **`108/108`** |
| **Pooled within-world mixture** | — | — | — | — | — | **`+36.52 pp`** (`282W/1L`, `LCB95=+32.70 pp`, **`p=3.16e-47`**) | — | — | **`384/384` (100%)** |

- **Pre-treatment `top_qend == tgt` subgroup conversion:**
  - `adv_negation` when `b* > 0` (`n = 399`): `U 40.35% -> S 46.37% -> F 91.98% -> C 98.75%` (vs `b* == 0`, `n = 139`: `S = F = C = 97.12%`).
  - `status_switch` when `b* > 0` (`n = 541`): `U 21.44% -> S 28.10% -> F 98.15% -> C 98.34%` (vs `b* == 0`, `n = 108`: `U = S = F = C = 99.07%`).
- **`C` Safety Guards:** `clean` `128/128 (100.0%)` exact token-ID identity with `dense`; `neutral_pad` `99.48%` vs `dense` `97.92%` (`+1.56 pp`).
- **Honest Retrieval Characterization:** On note-delimited arithmetic, `C` is explicitly a form of **internal geometric retrieval followed by regeneration**. Its scientific contribution is the zero-keyword geometric selector and the controlled original-position causal isolation (`F - S`) proving prior-prefix cache contamination.

### 4. Secondary Studies (Zero Primary Rescue Credit)

1. **64-World Selector Controls & `C` Transfer (`arith_secondary.json`):**
   - `adv_negation`: `C` (`U`) `66.41%` vs `C_from_Q3` `37.50%` (`p = 0.0014`), `C_from_rand` `14.84%` (`p = 7.70e-09`), `C_from_P3` `3.91%` (`p = 1.35e-11`); `100%` coincident-selection output identity (`C_from_P3: 32/32`, `C_from_Q3: 63/63`, `C_from_rand: 20/20`).
   - `misleading`: `C` (`U`) `100.0%` (`128/128`) == `C_from_P3` `100.0%` vs `C_from_Q3` `85.16%` (`p = 0.0062`), `C_from_rand` `13.28%` (`p = 2.60e-16`); `100%` coincident-selection output identity (`C_from_P3: 128/128`, `C_from_Q3: 109/109`, `C_from_rand: 17/17`).
   - Descriptive `C` transfer (`64` worlds): `long_clean` `100.0%`, `long_clutter` `76.56% -> 96.88%` (`+20.31 pp`, `p = 5.72e-04`), `multi_rev` `44.53% -> 69.53%` (`+25.00 pp`, `p = 0.0020`).
2. **Paired Opposite-Instruction Unseen Wording (`48` worlds × 2 reversed directions × 2 orders, zero DEV-exposed paraphrase words):**
   - `C`: **`69.79%`** overall (`approved 81.25%`, `cancelled 58.33%`, **`both_directions_correct = 42.71%`**, `all_4_variants = 39.58%`; `bypass_evaluate 78.12%`, `set_aside_calculate 61.46%`; `clause_0 61.46%`, `clause_1 78.12%`).
   - Comparators: `U` `34.90%` (`both_dir 9.38%`), `Q3_hyst` `33.33%` (`both_dir 10.42%`), `P3_add` `31.77%` (`both_dir 9.38%`), `dense` `12.50%` (`both_dir 1.04%`).
3. **Matched Structural Competition Probe (`32` worlds × 2 orders × 2 question modes; qualified for BPE name-length shifts):**
   - `valid_only`: `k=1` (`u2_med=0.712, w2_med=0.825`, `route_U=100%`) -> `k=2` (`0.245, 0.008`, `route_U=79.7%`) -> `k=3` (`0.254, 0.010`, `route_U=68.8%`) -> `k=6` (`0.491, 0.337`, `route_U=76.6%`).
   - `adv_negation`: lexical negation lure lowers `u2_med` even at `k=1` (`0.393, w2_med=0.117`, `route_U=100%` vs `K2=32.8%`).
4. **Honest Negative — `F3_BlindProseDecontam` (`64` leak-free 3-hop blind-64 prose worlds, zero note boundaries):**
   - Strict 3-field (`twin0`): `living_phys` **`12/64 (18.75%)`** == `stale_union_original` **`12/64 (18.75%)`** > `fresh_union_compact` `7/64 (10.94%)` > `fresh_union_original` `6/64 (9.38%)` > `dense` `3/64 (4.69%)` > `yoked_random_union_compact` `0/64 (0.00%)`.
   - Counterfactual both-correct: `living_phys 9/64 (14.06%)`, `fresh_union_compact 6/64 (9.38%)`, `dense 2/64 (3.12%)`.
   - Crucial causal contrast (secondary, unadjusted): **`fresh_union_original` vs `stale_union_original` = `0W / 6L` (`-9.38 pp`, `p = 0.03125`)**, establishing genuine harm from removing prior contextual exposure during isolated prefill on blind fixed-64 prose (even though `fresh_union_compact` lifted Hop-1 Director `59.4% -> 71.9%` and beat `yoked_random` `7W / 0L`, `p = 0.0156`). Scout unions spanned `2–9` pages (`median 6.0`, `all_3_hops_covered = 28.1%`, `yoked_retained_tok_rel_err = 0.0`).
   - **Mechanism Qualification (Syntactic Disruption Unproven — Hypothesis Only):** Independent token-span reconstruction across all six discordant losses (worlds `2, 3, 33, 36, 58, 63`) verified that all six retained every designated answer substring, five of six (`2, 3, 36, 58, 63`) retained all three relevant memos completely intact (`0, 0, 0` missing tokens; only world `33` missed `12` tokens of one memo), and world `58` generated the correct substantive values while failing strict output grammar. Because sentence-boundary alignment was never independently manipulated in `F3`, syntactic/sentence-boundary disruption is **not** established and remains a hypothesis alongside broader loss of prior contextual exposure.
5. **Descriptive Balanced `B=1` Timing (`32` arithmetic histories + `32` prose worlds × 3 cyclic reps, zero shared prefill):**
   - Arithmetic medians: `dense` `794.5 ms` (`11,743.5` logical KV-proxy toks), `U` `1,702.3 ms` (`2.08×` dense, `12,746.0` KV-proxy toks), `C` `1,421.0 ms` (`1.83×` dense, median paired `0.86×` `U`, `8,361.5` KV-proxy toks — `29%` lower on the locked logical KV-proxy metric than `dense`).
   - Prose medians: `dense` `1,546.4 ms` (`47,953.0` KV-proxy toks), `living_phys` `2,315.4 ms` (`1.49×` dense, `11,056.5` KV-proxy toks), `fresh_union_compact` `3,129.1 ms` (`2.02×` dense, `23,392.5` KV-proxy toks).
   - **KV-Proxy Disclosure:** The `logical_kv_toks` field (summarized as `median_logical_kv_toks` in `engine.py` / `timing.json`) is the locked logical KV-token proxy and does **not** account for full quadratic attention interactions during selection or the extra radar scans; it must not be interpreted as an end-to-end compute or memory-traffic reduction.

### 5. Deterministic Artifacts & SHA-256 Receipts

| Artifact | SHA-256 | Pass 1 (`-B`) ≡ Pass 2 (`-B -O`) |
|---|---|---|
| `evidence/arith_primary.json` | `0fa731198fa8a748542975501d736077f2a370574971440dd19b4db7f9202c21` | Byte-exact (`19,576,942` bytes) |
| `evidence/arith_secondary.json` | `4a79cf93e2167cf8ca40f07cdb4263ff8c78e648154556d406e6a33b27bd8d04` | Byte-exact (`4,177,807` bytes) |
| `evidence/prose_decontam.json` | `26d8abe783dad6247cf734e390d76ef505dd94fbb149942474bba336f490d7ff` | Byte-exact (`360,788` bytes) |
| `evidence/manifest.json` | `61d5a5c379e4b0bef220da6cc7754c223a044365cc58d03f5854cd547a1df850` | Byte-exact (`560` bytes) |
| `evidence/timing.json` | `3d635ce8c4b5ea3726f050c249f15a2f9766e7e6d8f0d12d1da2cf9d405ee561` | Pass 1 descriptive timing |
| `evidence/verdict.json` | `15d28d441ecaf25e8b71b2db4351a658dcb27667221798978cc3fe6f82752b72` | Byte-exact under `-B` and `-B -O` (`51,106` bytes) |

- **Audit Trail (Co-Design, Pre-Run & Cold-Start Post-Run):**
  - Co-Design: [Astra Co-Design: living\_coherence\_reasoning\_v1 (Track 2 Unicity-Hando...](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Ae0fdd6c7-cda3-4147-a88b-64fea59ede1d%3Adelegate-task%3Aastra-codesign-living-coherence-reasoning-v1-01)
  - Pre-Run Review R1: [Astra Pre-Run Review R1: living\_coherence\_reasoning\_v1](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Aea1c9254-e447-4ec0-9ae4-93a463a01791%3Adelegate-task%3Aastra-prerun-review-living-coherence-reasoning-v1-r1)
  - Pre-Run Verification R2 (`0 P0 / 0 P1`, GO): [Astra Pre-Run Verification R2: living\_coherence\_reasoning\_v1](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Ad84b549d-ac1b-41fa-9024-b124f523b899%3Adelegate-task%3Aastra-prerun-review-living-coherence-reasoning-v1-r2)
  - Cold-Start Post-Run Audit R1 (provenance, replay, primary math, causal controls, leakage & timing PASS; `AUDIT_FAIL` for 2 P1 report attribution corrections applied above): [Astra Cold-Start Post-Run Audit: living\_coherence\_reasoning\_v1](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A8adeb761-9896-4037-88d5-887937b8b665%3Adelegate-task%3Aastra-postrun-audit-living-coherence-reasoning-v1-01)
  - Post-Run Verification R2 (`0 P0 / 0 P1`, `AUDIT_PASS` — `MEASURED (Audited)`): [Astra Post-Run Verification R2: living\_coherence\_reasoning\_v1](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Aa03f0777-375c-482a-80b1-fdbcda697ecf%3Adelegate-task%3Aastra-postrun-audit-living-coherence-reasoning-v1-r2)
