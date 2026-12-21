# Living FoldCore Working Memory Frontier Suite v1

## Conceptual Story

### 1. What were we testing?

In a standard language model, the entire document remains available in working memory throughout generation, with no built-in mechanism that adapts which buried passages stay active as a multi-step answer unfolds. Earlier work explored a living, self-adjusting coupled-oscillator working-memory controller—one whose internal coupling weights keep evolving step by step while answering, with no neural-network router and no training.

In this locked local study on a small language model, we tested that unified living-memory engine across three fronts at once, alongside a passive listening check on a separate hybrid architecture:

1. **Living Memory vs. Frozen and Matched Controls (Frontier 1):** When a question names only the starting clue of a multi-step symbolic trail buried in clutter, can a living working-memory controller—which anchors on the starting clue and can dynamically switch in a cold clue while answering—decisively outperform keeping the full document active, freezing a matched pair of guesses at the end of the question, or waking random clues on a closely matched schedule and token budget?
2. **Blind Fixed-Size Page Slicing on Natural Prose (Frontier 2):** Real documents do not arrive pre-sliced into neat note cards. Here we buried a multi-step chain inside long, leak-free natural prose dossiers and chopped each document blindly into uniform fixed-size pages with zero knowledge of note boundaries, using a physical hot-buffer gather path on every step. Could the living controller still beat full attention, frozen controls, and the matched random-schedule intervention, satisfy a strict downstream-page coverage criterion before each answer field, and meet a steep reduction in active decode attention tokens?
3. **Resolving Two-Band Conflict Without Sacrificing Other Regimes (Frontier 3):** Our previous two-band arithmetic controller added a literal name-matching band directly onto a deeper semantic band. That excelled against different-name distractors, yet broke badly when a cancelled note repeated the exact project name. Here we tested a smooth single-gate hierarchy: let the deeper band dominate when its internal margin is large, and blend in the literal band as that margin shrinks. Could this fixed gate repair the cancellation failure while staying within strict non-inferiority bounds against the best specialist on every other stress test and remaining completely harmless on clean prompts?
4. **Cross-Architecture Listening Check:** Strictly without steering or altering generation, does the same passive listening signal also localize the relevant note inside a hybrid convolution-and-attention model?

### 2. Did it pass, fail, or come back mixed?

**Mixed—two clear, decisive passes and one honest failure, paired with important engineering and scope caveats.**

- **Frontier 1 passed decisively.** The living controller outperformed full attention, matched static freezing, and the matched random-schedule control by large margins, nearly matching the accuracy of a clutter-free prompt on the same small model.
- **Frontier 2 passed decisively on accuracy, causal page-coverage timing, and decode attention-token reduction—but failed its separate wall-clock speed test.** Even with blind fixed-size page cuts and zero note boundaries, the living controller beat full attention, static freezing, and the matched random-schedule control several times over while meeting its active decode-token reduction bar with zero fallbacks to full attention. However, the separate physical timing protocol failed cleanly: this prototype ran noticeably slower in wall-clock milliseconds than full attention on the small local model. In addition, two smaller-slice mechanism ablations (removing the cooldown window and swapping boundary-aware sharpness for ordinary sharpness) came back statistically null: removing the cooldown showed only a small directional drop, and the sharpness swap tied exactly in accuracy.
- **Frontier 3 failed its overall conjunctive test.** The smooth gate delivered a genuine **partial repair of additive interference** on adversarial cancellation and passed every clean-prompt safety, neutral-padding, long-context, and standard multi-revision check. However, it missed two required non-inferiority bars simultaneously: it still lagged well behind the pure semantic band on adversarial cancellation, and it simultaneously lagged behind simple addition on misleading distractors.
- **The hybrid-architecture listening check succeeded cleanly**, localizing every target note strictly from untouched listening (a result scoped strictly to cross-architecture observability, matching a simple lexical baseline and making no adaptive-routing claim).
- **Larger cloud models remain deferred:** Cross-scale replication on larger models is deferred to a separately locked follow-on suite and receives zero interim credit here.

### 3. Mechanically, *why* did it behave that way?

- **Why living memory outperformed static and matched-budget controls on Frontiers 1 and 2:** When a question names only the entry point of a chain, keeping the entire cluttered document in attention dilutes focus on a small model, while freezing a small static window at the end of the question only occasionally happens to cover downstream clues by chance. The living controller starts with a small active window around the initial anchor, quiets background clutter, and updates its cold-memory radar during generation so downstream pages can be brought into the active buffer as the answer progresses. In the prose task, most qualifying wakes activated downstream pages sequentially, with a smaller fraction activating both downstream pages together or inheriting an earlier cover; because the matched random-schedule control kept a nearly identical active-token budget and swap schedule yet rarely succeeded, the accuracy advantage comes from *which* pages the living coupling activates rather than from context shrinkage alone.
- **Why Frontier 2's small ablations did not separate cleanly:** On the smaller ablation slice, turning off the cooldown allowed slightly more cursor demotions and lost a handful of answers—a gentle directional signal too small to reach statistical significance at that sample size. Swapping spatial sharpness for ordinary sharpness altered transitions on a small number of worlds (none of which overlapped the worlds with page-split answer spans in that slice) and left final accuracy completely tied, so this study does not establish an accuracy advantage for spatial sharpness at this page-padding geometry.
- **Why Frontier 2 cut active decode tokens sharply yet ran slower in wall-clock time:** Active-token reduction measures decode-step attention KV tokens, not total runtime overhead. Both the full-attention baseline and the living controller process question tokens sequentially in this locked engine, and the living controller additionally runs radar scans, question replay, and hot-buffer management on top of decode steps. On a small model at single-item batch size in Python on Apple Silicon, those extra non-decode and per-step overheads outweighed the decode attention work saved. (The recorded timing receipts measure post-prefill total and decode intervals rather than isolating each sub-component.)
- **Why Frontier 3's single smoothness gate fell short on both sides:** The locked single-gate formula relies solely on the deeper band's internal margin, which cannot distinguish two opposite situations. On adversarial cancellation, the true note and cancelled decoy share the same project name, leaving the deeper band in a tight contest with a modest margin—so the gate stays partially open and lets the literal band redirect many histories back onto the cancelled decoy. On misleading distractors, the reverse occurs: when the deeper band drifts confidently onto a distractor, its large margin closes the gate and blocks the literal band even when the literal band had the true target locked; additionally, a substantial share of misleading accuracy losses occurred even when the fused coupling still placed the true target in the top slot, showing that top-slot routing alone is not the entire gap.

### 4. What does this tell us to try next?

1. **Replace Frontier 3's single scalar margin gate with cross-band structural conflict detection:** Rather than relying on the deeper band's margin alone, test a law that inspects whether the literal band itself sees multiple same-name competitors versus a single unambiguous literal match, so same-name cancellation conflicts can suppress literal interference without shutting out a clean literal anchor against different-name distractors.
2. **Run the deferred Stage 2 cross-scale study and optimize the runtime path:** Once cloud GPU capacity is available, lock a separate follow-on suite on larger models to measure how living paging scales toward oracle ceilings. On the systems side, proposed optimizations to test in a future engineering benchmark include parallelizing question-phase radar scans, eliminating redundant replay overhead, and moving hot-buffer gather operations into native compiled kernels at longer contexts where attention memory bandwidth dominates.

---

## Technical Details & Receipts

- **Evidence Tier:** `MEASURED (Audited)` — independent cold-start post-run audit completed (`0 P0`; numerical evidence, byte-exact replay, and all preregistered statistical decisions independently reproduced; all documentation P1/P2 findings resolved below with zero edits to locked source or evidence). Stage 2 Cloud GPU replication (`Qwen2.5-3B-Instruct`, `Qwen2.5-7B-Instruct`) is explicitly `DEFERRED_TO_SEPARATE_LOCKED_SUITE` (`interim_credit = 0`).
- **Locked Protocol:** [`PROTOCOL.md`](PROTOCOL.md)
- **Replay Ledger:** [`REPLAY.md`](REPLAY.md)
- **Pre-Run Lock Commit (`git_dirty = false`):** `fef12cefb23fa9d15adcde0000a1a1e331f4f971`
- **`pre_run_bundle_sha256`:** `9fdee98eaf9a6ef2ef4e57c29a055c1c7da15c160c60db946e4919b81ec6bcc0`
- **Reserved Confirmatory Seed:** `CONF_SEED = 20261223` (`CONF_FRONTIER_V1`, `0` overlap across `232` entity identifiers, `32` prose fillers, `12` neutral notes, `211` excluded historical/dev/demo entities, `568` excluded filler words, and `3,835` excluded historical/dev arithmetic tuples + dynamic live-DEV tuple exclusion; `1,491` distinct confirmatory arithmetic tuples with `0` overlap against `382` live DEV tuples and `3,835` historical exclusions).
- **Two-Pass Byte-Exact Replay (`Apple Silicon MPS`, `float32`):** Pass 1 (`-B`, `opt=0`, PID `74487`) and Pass 2 (`-B -O --skip-timing`, `opt=1`, PID `71907`) produced **100% byte-identical** outputs across all 5 canonical shards (`f1_qwen05.json`, `f2_qwen05.json`, `f3_qwen05.json`, `lfm2_radar.json`, `manifest.json`). Pure-stdlib scoring (`score.py`) under `-B` and `-B -O` reproduced `evidence/verdict.json` (`22,538` bytes, `sha256 = c626f5e708076fd0082db3a958a01ceec7913005ae18e3e6561a9e93e2cb208d`) byte-for-byte.

### Stage 1 Joint Primary Holm-Bonferroni Summary (`alpha = 0.05`)

| Family | Model & Task | Independent Worlds | Raw Family $p$ | Holm-Adjusted $p$ | Verdict |
|---|---|---:|---:|---:|---|
| **F1** | `Qwen2.5-0.5B-Instruct` — 16-note symbolic 2-hop (`dK/dt ≠ 0` vs static/frozen/yoked) | `256` (`×2` CF twins) | `6.81e-12` | **`2.04e-11`** | **PASSED** |
| **F2** | `Qwen2.5-0.5B-Instruct` — 3-hop leak-free prose, blind 64-tok pages (`R_active >= 75%`) | `192` (`×2` CF twins) | `1.80e-04` | **`3.60e-04`** | **PASSED** |
| **F3** | `Qwen2.5-0.5B-Instruct` — Hierarchical coupled cross-band (`coupled_raw6`, `max_new=48`) | `256` / main cond (`×2` orders) | `1.0000` | **`1.0000`** | **FAILED** (`4/6` primary + all safety passed; `2/5` NI tests failed, i.e., `2/6` primary components) |

---

### Frontier 1 (`F1`) — Living Plasticity (`dK/dt ≠ 0`) vs. Static/Frozen/Yoked (`N = 256` worlds)

**Prerequisites (`passed = true`):** `clean_dense - dense = +24.22 pp` (`>= 10 pp`); `oracle_all - dense = +42.19 pp` (`>= 8 pp`).

| Arm | Strict Primary (`twin=0`, `n=256`) | CF Both-Correct (`n=256`) | Reconstructed Downstream Wake | `living_phys` vs Arm (Primary McNemar, W/L) | Primary $p$ | Clustered Sign-Flip $p$ |
|---|---:|---:|---:|---|---:|---:|
| **`living_phys`** | **`32.81%` (`84/256`)** | **`30.86%` (`79/256`)** | **`33.20%` (`85/256`)** | — | — | — |
| `dense` | `9.38%` (`24/256`) | `8.20%` (`21/256`) | `0.00%` | **`+23.44 pp`** (`71W / 11L`) | `6.81e-12` | `2.54e-12` |
| `frozen2` | `1.56%` (`4/256`) | `1.56%` (`4/256`) | `0.00%` | **`+31.25 pp`** (`81W / 1L`) | `3.43e-23` | `9.31e-25` |
| `random_cursor_yoked`* | `8.98%` (`23/256`) | `1.56%` (`4/256`) | `8.98%` (`23/256`) | **`+23.83 pp`** (`61W / 0L`) | `8.67e-19` | `8.27e-25` |
| `frozen1` (diag) | `0.00%` (`0/256`) | — | — | `+32.81 pp` (`84W / 0L`) | `1.03e-25` | — |
| `shuffled_live` (diag) | `4.30%` (`11/256`) | — | — | `+28.52 pp` (`78W / 5L`) | `6.40e-18` | — |
| `clean_dense` (ceil) | `33.59%` (`86/256`) | — | — | — | — | — |
| `oracle_all` (ceil) | `51.56%` (`132/256`) | — | — | — | — | — |

*\*`random_cursor_yoked` is a mechanistic yoked-cursor intervention (not an independent deployment baseline). Yoked budget match: `129` vs `129` faults, `8,360,880` vs `8,383,992` active decode KV tokens (`0.28%` relative diff), mean gen len `10.445` vs `10.469`. Systems: `R_active = 48.40%` (`8,360,880 / 16,202,688` decode KV tokens), `dense_fallbacks = 0` (`unconditional_k2_bound_held = true`), hop-0 covered at step 0 on `256/256` (`100%`). Note: `frozen2` had initial step-0 downstream hop coverage on `8/256` worlds.*

---

### Frontier 2 (`F2`) — Blind 64-Token Fixed-Page Physical Cold-Block Paging (`N = 192` worlds)

**Leakage audit (`chance = 16.67%`):** `first = 16.15%` (`31/192`), `highest_freq = 16.15%` (`31/192`), `last = 19.27%` (`37/192`), `longest = 17.19%` (`33/192`), `shortest = 21.35%` (`41/192`), `smallest_id = 15.62%` (`30/192`) — all well below `35%`.
**Prerequisites (`passed = true`):** `clean_dense - dense = +96.88 pp`; `oracle_all - dense = +54.69 pp`; `oracle_k2 - dense = +18.23 pp`.
**Document geometry:** Mean `pre_cut = 2,656.1` tokens, mean `num_pages = 38.3` blind 64-token pages (`page_neighbor_pad = 1`), `23` answer spans split across page cuts (`hop0 = 6`, `hop1 = 1`, `hop2 = 16`).

| Arm | Strict Primary (`twin=0`, `n=192`) | CF Both-Correct (`n=192`) | Reconstructed 3-Hop Wake | `living_phys` vs Arm (Primary McNemar, W/L) | Primary $p$ | Clustered Sign-Flip $p$ |
|---|---:|---:|---:|---|---:|---:|
| **`living_phys`** | **`13.54%` (`26/192`)** | **`11.46%` (`22/192`)** | **`15.62%` (`30/192`)** | — | — | — |
| `dense` | `3.12%` (`6/192`) | `2.08%` (`4/192`) | `0.00%` | **`+10.42 pp`** (`24W / 4L`) | `1.80e-04` | `5.06e-05` |
| `frozen2` | `2.08%` (`4/192`) | `2.08%` (`4/192`) | `0.00%` | **`+11.46 pp`** (`23W / 1L`) | `2.98e-06` | `3.93e-06` |
| `random_cursor_yoked`* | `3.65%` (`7/192`) | `3.12%` (`6/192`) | `1.04%` (`2/192`) | **`+9.90 pp`** (`20W / 1L`) | `2.10e-05` | `9.30e-06` |
| `frozen1` (diag) | `3.12%` (`6/192`) | — | — | `+10.42 pp` (`21W / 1L`) | `1.10e-05` | — |
| `shuffled_live` (diag) | `1.04%` (`2/192`) | — | — | `+12.50 pp` (`24W / 0L`) | `1.19e-07` | — |
| `oracle_k2` (ceil) | `21.35%` (`41/192`) | — | — | — | — | — |
| `oracle_all` (ceil) | `57.81%` (`111/192`) | — | — | — | — | — |
| `clean_dense` (ceil) | `100.00%` (`192/192`) | — | — | — | — | — |

**F2 Systems & Post-Prefill Timing Telemetry (strictly limited to recorded counters):**
- **Active Decode Attention KV Reduction (`resource_guard_75pct_passed = true`):** `R_active = 80.16%` (`36,289,728` active vs `182,891,040` full decode KV tokens; `>= 75%` guard passed; excludes radar-scan and question-phase work). `dense_fallbacks = 0` (`unconditional_k2_bound_held = true`).
- **Recorded Buffer Sizes:** Resident backing KV `62.925 MiB` (`65,982,080` bytes) vs persistent hot-slot gather buffer `15.089 MiB` (`15,822,336` bytes); both remain resident simultaneously in this prototype.
- **Cursor Dynamics & Coverage Breakdown (`n=192` primary):** `189` faults (`0.98`/traj), `63` demotions (`0.33`/traj), `350` refractory exclusions (`1.82`/traj). Initial step-0 hop-0 coverage was `182/192` (`173` direct anchors + `9` neighbor-pad exposures); hop-1 covered before field: `87/192`; hop-2 covered before field: `44/192`. Of the `30` worlds satisfying `reconstruct_genuine_downstream_wake`, `21` had strictly successive downstream activations, `7` activated both downstream hops simultaneously, and `2` already covered hop-1 at step 0. (`frozen2` had initial step-0 coverage of hop-1 / hop-2 on `17` / `22` worlds.)
- **Yoked Budget Match:** `189` vs `188` faults (yoked world `53` terminated early), `36,289,728` vs `35,271,072` active decode KV tokens (`2.81%` relative diff), mean gen len `15.818` vs `15.464`.
- **Balanced Post-Prefill Physical Timing (`32` worlds × `3` alternating reps, `B=1` FP32 MPS, `timing_f2_qwen05.json`):**
  - **`post_prefill_speed_claim_passed = false`**
  - Median paired `post_prefill_e2e_ms` speed ratio (`dense / living_phys`): **`0.5449×`** (`0/32` faster, sign-test `p = 1.0`; median `dense = 628.77 ms` vs `living_phys = 1121.70 ms`; median within-repetition non-decode residuals `266.24 ms` vs `731.11 ms` — both arms step through question tokens sequentially in `engine.py:640–652`, while `living_phys` additionally performs radar updates and question replay in `engine.py:687–698`; individual sub-phase costs are not isolated in the timing receipt).
  - Median paired `decode_ms` speed ratio: **`0.7586×`** (`9/32` faster, `23/32` slower, sign-test `p = 0.9965`; median `dense = 361.21 ms` [`21.40 ms/tok`] vs `living_phys = 397.93 ms` [`28.07 ms/tok`]).

---

### Frontier 3 (`F3`) — Hierarchical Coupled Cross-Band Resonance (`N = 256` main worlds, `max_new = 48`)

**Safety Guards (`passed = true`):**
- `clean` (`64` worlds × `2` orders): **`100.0%` exact token-ID identity** (`128/128`) with `dense` (`94.53%`, `121/128` strict accuracy, `0` truncations).
- `neutral_pad` (`128` worlds × `2` orders): `coupled_raw6 = 96.09%` (`246/256`) vs `dense = 94.92%` (`243/256`; `+1.17 pp`, `>= -2.0 pp` guard passed, `0` truncations).
- `status_switch` (descriptive, `128` worlds × `2` orders): `coupled_raw6 = 30.47%` (`78/256`), `P3_add = 33.59%` (`86/256`; `-3.12 pp`), `Q3_hyst = 30.08%` (`77/256`), `dense = 21.48%` (`55/256`).

**2-Order Mean Strict Accuracy (`eos_hit == True` required) & Primary Component Results (`4/6` primary passed; `2/5` NI tests failed):**

| Condition | `dense` | `P3_add` | `Q3_hyst` | **`coupled_raw6`** | Primary Test (`coupled_raw6`) | Result |
|---|---:|---:|---:|---:|---|---|
| `adv_negation` | `11.72%` (`60/512`) | `7.23%` (`37/512`) | `25.78%` (`132/512`) | **`16.02%` (`82/512`)** | Superiority vs `P3_add` (o0: `+15.62 pp`, `40W/0L`, `p = 1.82e-12`; 2-ord: `+8.79 pp`, `45/95 = 47.37%` of `Q3_hyst - P3_add` gap) | **PASSED** (partial repair) |
| `adv_negation` | `11.72%` | `7.23%` | `25.78%` | **`16.02%`** | Exact NI (`m = -5 pp`) vs `Q3_hyst` (`diff = -9.77 pp`, `LCB95 = -14.22 pp`, `p = 1.0`) | **FAILED** |
| `multi_rev` | `10.74%` (`55/512`) | `38.48%` (`197/512`) | `40.04%` (`205/512`) | **`39.84%` (`204/512`)** | Exact NI (`m = -5 pp`) vs `Q3_hyst` (`diff = -0.20 pp`, `LCB95 = -2.34 pp`, `p = 1.17e-04`) | **PASSED** |
| `misleading` | `26.56%` (`136/512`) | `81.84%` (`419/512`) | `69.14%` (`354/512`) | **`73.24%` (`375/512`)** | Exact NI (`m = -5 pp`) vs `P3_add` (`diff = -8.59 pp`, `LCB95 = -12.95 pp`, `p = 1.0`) | **FAILED** |
| `long_clean` | `89.45%` (`458/512`) | `95.31%` (`488/512`) | `95.31%` (`488/512`) | **`95.31%` (`488/512`)** | Exact NI (`m = -5 pp`) vs `P3_add` (`diff = 0.00 pp`, `LCB95 = -1.73 pp`, `p = 2.39e-05`) | **PASSED** |
| `long_clutter` | `44.14%` (`226/512`) | `59.18%` (`303/512`) | `55.47%` (`284/512`) | **`59.77%` (`306/512`)** | Exact NI (`m = -5 pp`) vs `P3_add` (`diff = +0.59 pp`, `LCB95 = -2.60 pp`, `p = 4.25e-04`) | **PASSED** |

**Mechanistic `w_q2` & Routing Breakdown (`512` histories/cond; fixed exponent `6` tested vs specialist arms without an exponent sweep):**
- On `adv_negation`: `P3_add` routes `top=tgt 26/512 (5.1%)`, `top=can 475/512 (92.8%)`; `Q3_hyst` splits `top=tgt 233/512 (45.5%)`, `top=can 205/512 (40.0%)`; under `coupled_raw6`, `w_q2` mean `0.2951` (median `0.2134`, `> 0.5` on `122/512`), shifting `102` histories from a correct `Q3_hyst` target onto the cancelled decoy (`top=tgt 132/512 [25.8%]`, `top=can 353/512 [68.9%]`).
- On `misleading`: `P3_add` routes `top=tgt 512/512 (100.0%)`; `Q3_hyst` drops to `447/512 (87.3%)`; under `coupled_raw6`, `w_q2` mean `0.0967` (median `0.0165`, `< 0.1` on `393/512`), yielding `top=tgt 477/512 (93.2%)` (`35` lost additive targets, `29` with `w_q2 < 0.1`). Notably, `29` of the `45` net accuracy losses vs `P3_add` retained the correct question-end top slot, showing that top-slot routing loss is part of—not the sole—cause of the accuracy gap.
- Truncations (`eos_hit == False`, counted as failures) fell sharply relative to `dense` on cluttered conditions (`adv_negation`: `41` vs `107`; `misleading`: `4` vs `84`; `multi_rev`: `53` vs `193`; `long_clutter`: `1` vs `25`).

---

### Predeclared 8-Contrast Diagnostic Holm Set (Separate from Primary Credit)

| Contrast | `n` | Arm A vs Arm B | Diff | W / L | Raw $p$ | Holm $p$ | Signed `>= 5 pp` + Holm `< 0.05` |
|---|---:|---|---:|---|---:|---:|---|
| `F1_living_vs_frozen1` | `256` | `32.81%` vs `0.00%` | `+32.81 pp` | `84 / 0` | `1.03e-25` | `8.27e-25` | **PASSED (gain)** |
| `F1_living_vs_shuffled` | `256` | `32.81%` vs `4.30%` | `+28.52 pp` | `78 / 5` | `6.40e-18` | `4.48e-17` | **PASSED (gain)** |
| `F2_living_vs_shuffled` | `192` | `13.54%` vs `1.04%` | `+12.50 pp` | `24 / 0` | `1.19e-07` | `7.15e-07` | **PASSED (gain)** |
| `F2_living_vs_frozen1` | `192` | `13.54%` vs `3.12%` | `+10.42 pp` | `21 / 1` | `1.10e-05` | `5.48e-05` | **PASSED (gain)** |
| `F3_coupled_vs_P3_multi_rev` | `256` | `51.95%` vs `49.61%` | `+2.34 pp` | `8 / 2` | `0.1094` | `0.4375` | null (gain) |
| `F2_ref6_vs_ref0` (worlds `0..63`) | `64` | `14.06%` vs `9.38%` | `+4.69 pp` | `3 / 0` | `0.2500` | `0.7500` | null (gain; `21` vs `25` demotions) |
| `F3_coupled_vs_dense_adv_negation` | `256` | `26.95%` vs `23.44%` | `+3.52 pp` | `37 / 28` | `0.3211` | `0.7500` | null (gain) |
| `F2_spatial_vs_ordinary_sharp` (worlds `0..63`) | `64` | `14.06%` vs `14.06%` | `0.00 pp` | `0 / 0` | `1.0000` | `1.0000` | null (exact tie; `6/64` diff transitions, `3/64` diff gen; `0/6` overlap with `9` split-span worlds) |

---

### Cross-Architecture Hybrid Radar Observability (`LiquidAI/LFM2-350M`, `N = 192` worlds)

Scoped strictly to untouched-listening cross-architecture observability (layers `[5, 8, 10]`, zero bias, zero replay; not adaptive routing):
- **Untouched Radar Localization:** **`192/192` (`100.00%`)**
- vs Uniform Chance (`6.25%`): exact binomial `p = 6.44e-232`
- vs `first_pos` (`15/192`, `7.81%`): `+92.19 pp` (`177W / 0L`, exact McNemar `p = 1.04e-53`)
- `lexical_oracle`: `192/192` (`100.00%`)

---

### Audit Trail & Evidence Receipts

- **Cold-Start Post-Run Audit (`gpt-6.3-astra`, `xhigh`, read-only):**
  - **Scientific & Replay Verification:** **PASS (`0 P0`)** — independently verified `10/10` locked files, `pre_run_bundle_sha256`, `9/9` evidence sidecars, byte-exact Pass 1 vs Pass 2 replay across all 5 canonical shards, exact `verdict.json` SHA-256 (`c626f5e708076fd0082db3a958a01ceec7913005ae18e3e6561a9e93e2cb208d`), and raw-row recomputation across all `5,696` F1/F2 records, `12,288` F3 histories, `32` timing worlds, and `192` LFM2 worlds.
  - **Documentation Review Findings (all resolved in this file and [`REPLAY.md`](REPLAY.md) without touching any locked source or evidence):** Corrected `dense` vs `living_phys` sequential question-phase description (`P1.1`), replaced "more than half" with exact `47.37%` partial repair (`P1.2`), narrowed mechanistic wording to recorded coverage/routing observations (`P1.3`), moved quantitative magnitudes out of the opening conceptual story, switched buffer units to `MiB`, clarified `2/5` NI (`2/6` primary) failures and `173 + 9` F2 step-0 coverage, removed speculative sharpness-split attribution, and clarified Pass 2 replay prerequisites in `REPLAY.md` (`P2`).
  - *(Pre-run co-design and two-round pre-run review were conducted in external session threads prior to lock commit `fef12cefb23fa9d15adcde0000a1a1e331f4f971` and are not bundled inside this directory.)*
- **Committed Evidence Files (`evidence/`):**
  - `evidence/f1_qwen05.json` (`sha256: b5354db925704fbf9c4cad19da7a9c35edbca5f46cf4f206603475d2a093f2f5`)
  - `evidence/f2_qwen05.json` (`sha256: 8242d793f1732c658a3d5d4bc5d9288e1f1d09a63b8e6fb891dd72e2ee92f841`)
  - `evidence/f3_qwen05.json` (`sha256: e6f717b4ea318b88bbdabd461ad88b89cdb241ea573897a9e6eb213b60a2b65f`)
  - `evidence/lfm2_radar.json` (`sha256: 560121855d5661a7138e5909df0081aed9ae9aa974bfc8c2d7b6f1ff964ab299`)
  - `evidence/manifest.json` (`sha256: a651cfb843851a166f8186fccc66a725863c5d64851ebb947cb30667ff1dd314`)
  - `evidence/timing_f2_qwen05.json` (`sha256: 972530c291b842bb0f012aa1cff2f1f10cfd1c7d1bcde2cd6dc3b5adf65509aa`)
  - `evidence/verdict.json` (`sha256: c626f5e708076fd0082db3a958a01ceec7913005ae18e3e6561a9e93e2cb208d`, byte-identical under `-B` and `-B -O`)
  - `evidence/run_meta.json` (Pass 1, `opt=0`, PID `74487`) & `evidence/pass2_run_meta.json` (Pass 2, `opt=1`, PID `71907`)
