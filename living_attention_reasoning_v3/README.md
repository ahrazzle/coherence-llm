# Dual-Band Coherence-Capital Living Attention Suppression (v3)

## Plain-English Summary

### 1. What hypothesis were we testing?
In our earlier two-phase study, a blind, training-free attention controller that read a question untouched, re-read the short question ending while gently quieting distracting notes, and kept adapting slowly while generating its answer showed real promise — but still had an uncomfortable split personality. On notes that all shared the same name, letting the focus keep adapting during generation worked best; on differently named notes, a noisy late turn-boundary signal occasionally knocked the upper-middle focus off track and hurt accuracy relative to our very first prototype.

For this third study, we built a single unified controller on two complementary depth zones inside two frozen small language models, with zero model retraining and zero per-model tuning:
- A **lower-middle band** designed to spot a word that uniquely singles out one note, filtered through a sharp winner-take-most gate so it stays quiet when every note shares the same word.
- Our unchanged **upper-middle band** designed to read approval/status cues across notes and keep adapting gently while the answer is being written.

We fused both signals once at the end of the question, re-read the short question ending under the resulting blind focus field, and then let the upper-middle band keep adapting during answer generation. Crucially, we locked the entire test in advance on a **brand-new, machine-verified zero-overlap vocabulary** (zero shared names or background notes with any earlier study), tested it against matched frozen and shuffled controls, and deliberately included an adversarial negation phrasing (*"ignoring the cancelled one"*) to measure where a unique-word detector breaks instead of hiding that weakness.

### 2. Did it pass, fail, or come back mixed?
**The headline confirmatory goals passed cleanly, while the finer piece-by-piece breakdown came back sharply mixed — and deeply informative.**
- **All three primary recovery goals and both safety checks passed together** on the fresh zero-overlap benchmark, with exact token-for-token identity on clean single-note prompts, positive gains on harmless background clutter, strong recovery on shared-name revisions, strong cross-model recovery on differently named distractions, and decisive retention — in fact, clear gains — over both earlier first-generation controllers under an exact finite-sample safety test.
- **However, testing each component one at a time gave a much more nuanced verdict.** Re-reading the full short question ending under the focus field earned clear standalone statistical credit on **both** models' differently named distraction tasks (though not on shared-name revisions). By contrast, neither the new lower-middle unique-word band nor the answer-time adaptation cleared the strict standalone component bar on its own — and on shared-name revisions, the single-band upper-middle living controller actually edged out the dual-band controller slightly, triggering our pre-registered harm guard against claiming that the lower band leaves shared-name revisions untouched.
- **Both probe boundaries behaved transparently.** On an alternative revision phrasing, the dual-band controller cleanly beat the unmodified model; on an explicit cancelled-note switch, it locked onto the cancelled note every single time and nearly matched the oracle ceiling, falling just shy of the pre-registered margin over the unmodified baseline; and on the deliberate negation trap, the lower unique-word band failed as predicted, falling below the simpler upper-middle living controller (which itself only led the unmodified baseline descriptively without reaching significance).

### 3. Mechanically, what did the internal traces reveal?
Recording direct token-by-token internal traces alongside the answers reveals clear mechanisms and associations behind both the wins and the failure modes (while reminding us that internal lock shifts explain much, though not all, of the trajectory-level differences):
- **Where full question replay did the heavy lifting:** On both models' differently named distraction tasks, re-reading the full short question while distracting notes were already quieted produced large, statistically confirmed accuracy jumps over re-reading only the final prompt token. By contrast, on shared-name revisions, full question replay added only a small, statistically unconfirmed edge over one-token replay — so confirmed replay credit belongs specifically to the differently named distraction cells.
- **Why the new lower-middle band was a double-edged sword:** On differently named notes, the lower band rescued every single note where the deeper band had been pulled off target by a late formatting token at the end of the prompt (though only part of those rescued locks translated into newly solved multi-step answers, especially on multi-piece case names). On shared-name revisions, however, the traces exposed a concrete structural quirk of the transformer itself: when all six notes repeat the exact same rare case name, the lower-middle layers show a strong **first-mention bias** toward the very first note in the list. Every single question-end override caused by the lower band on shared-name revisions pulled focus onto that very first slot, and most — though not all — of the trajectory losses against the upper-middle-only controller coincided with those overrides (a couple of losses occurred even when both controllers kept the same winning block, reflecting differences in focus strength).
- **Why the negation trap fired as predicted:** When the question explicitly mentioned *"ignoring the cancelled one,"* the word *"cancelled"* uniquely matched the cancelled note in the lower band on every single trial. Because the lower band only responds to unique matching words — not grammatical negation — it locked strongly onto the forbidden note and created high-confidence traps that gentle answer-time adaptation could not unwind, letting the upper-middle-only controller clearly outperform the dual-band controller (while the upper-middle controller's smaller descriptive edge over the unmodified baseline remained statistically unestablished).
- **Why answer-time adaptation looked smaller here than in the second study:** During generation, the living controller stayed genuinely active on shared-name revisions — recovering more missed locks than it lost and nudging both individual accuracy and matched-pair wins (getting both opposite operation orders right on the same problem) modestly upward — while remaining nearly quiet when the initial lock was already confident. On this fresh vocabulary, however, the deeper band already started with a higher initial lock rate, leaving less room for large answer-time rescues, and on the smaller model's named-note task, keeping the focus frozen after question replay slightly edged out continuing to adjust during generation (not statistically significant).

### 4. What does this tell us to try next?
1. **Fix or remove the lower-band first-mention leak:** Either strip the first-mention bias from the lower band (for example, normalizing each note against a shared-token baseline or gating the lower band off whenever multiple notes respond to the same name) **or** evaluate the simpler upper-middle living controller directly as a primary candidate, since on this benchmark it nearly matched the oracle ceiling on shared-name revisions, stayed well ahead of both first-generation controllers on named distractions, and avoided the dual-band collapse on the adversarial negation trap.
2. **Test negation-aware mechanisms beyond raw unique-word matching:** The deliberate negation probe showed cleanly that this lower-middle lexical-uniqueness rule fails on *"ignoring X."* Testing whether higher-layer relational or contrast signals can handle negated instructions without a naive word-match boost is an open hypothesis for a follow-up study.
3. **Keep full question-suffix replay as the core for named distractions:** Across two independent studies and two model families, re-reading the short question suffix under a blind, prefill-preserving focus field is now the most consistently replicated standalone mechanism on differently named distraction tasks.

---

## Technical Details & Receipts

**Evidence Tier:** `PRELIMINARY / EXPLORATORY` (locked confirmatory study with verified zero-overlap vocabulary, exact finite-sample paired noninferiority testing, deterministic `-B` / `-B -O` byte-exact replay, direct per-token traces, and independent adversarial pre-run + post-run audits).

### 1. Lock Provenance, Vocabulary Isolation & Byte-Exact Replay

| Field | Verified Value |
|---|---|
| Pre-run lock commit (`HEAD`) | `c8f4077d3f3d41cdd4b2652b5118c6e961680a8d` (`research/living-attention-reasoning-v3`) |
| `pre_run_bundle_sha256` | `643c345d8feb1fede22e3a51e07919d6b7cadeaace77db019c787b563dfd0c3b` |
| Confirmatory seed & vocabulary | `CONF_SEED = 20261222`, `CONF_V3` (`12` names `Aspen..Willow`, `8` neutral notes in [conf_vocab.json](conf_vocab.json)) |
| Static AST vocabulary audit | `0` overlap across `35` historical names, `22` historical notes, `DEV_V3` (`12` names, `8` notes), and `CONF_V3` ([audit_vocab.py](audit_vocab.py)) |
| Historical tuple exclusions | `544` tuples (all v1 approved targets + v2 approved & cancelled variants), excluded on both approved and cancelled v3 targets |
| `panel_sha256` | `7d365b8ad9f96bf4c66ae4a1aa65327f1f44f9632d80353eb1cb7f1376f5441f` |
| Confirmatory matrix | `8,384` trajectories/pass (`5,952` `qwen05` + `2,432` `smol360`), `torch.float32`, Apple Silicon MPS, `batch_size = 16` |
| Replay verification (`-B` vs. `-B -O`) | **`replay_verified_byte_exact: true`** (`16,073,302` raw bytes, `python_optimize = [0, 1]`, `dont_write_bytecode = [1, 1]`) |
| Strict operand audit | **`0`** mismatches across all `8,384` trajectories (`11` strict-credited extra-line rows, all in `dense`: `10` `qwen05/misleading`, `1` `qwen05/multi_rev`; `0` in `P3` or any controlled arm) |
| Protocol deviations | **None (`0`)** |

### 2. Prerequisite Interference-Ceiling Gates & Safety Guards

All three primary cells cleared both matched-pair distractor drop (`>= 10.0 pp` on identical target-problem pairs `0..63`) and full-cell oracle restoration (`>= 8.0 pp`). Both safety guards passed with zero clean token mismatches across all `256` clean histories (`128` per model):

| Model / Cell | Clean `dense` | Cond `dense` | Matched-Pair Drop (`n=64`) | Full-Panel Drop | `causal_oracle_16` | Oracle Restore | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `qwen05 misleading` (`96p`) | `89.84%` | `24.48%` | `65.62 pp` | `65.36 pp` | `63.54%` | `+39.06 pp` | **PASS** |
| `qwen05 multi_rev` (`128p`) | `89.84%` | `13.28%` | `73.44 pp` | `76.56 pp` | `37.89%` | `+24.61 pp` | **PASS** |
| `smol360 misleading` (`96p`) | `53.91%` | `3.12%` | `53.91 pp` | `50.78 pp` | `42.19%` | `+39.06 pp` | **PASS** |

| Safety Cell | `dense` `ind_traj` (hits) | `P3` `ind_traj` (hits) | `Δ_ind_traj` (`95% CI`) | `CF` W/T/L | Token Mismatches | Guard |
|---|---:|---:|---:|---|---:|---|
| `qwen05 clean` (`64p`) | `89.84%` (`115/128`) | `89.84%` (`115/128`) | `+0.00 pp` (`[0.00, 0.00]`) | `0 / 64 / 0` | `0 / 128` | **PASS** |
| `smol360 clean` (`64p`) | `53.91%` (`69/128`) | `53.91%` (`69/128`) | `+0.00 pp` (`[0.00, 0.00]`) | `0 / 64 / 0` | `0 / 128` | **PASS** |
| `qwen05 neutral_pad` (`64p`) | `84.38%` (`108/128`) | `88.28%` (`113/128`) | `+3.91 pp` (`[+0.59, +7.22]`) | `4 / 60 / 0` | n/a | **PASS** |
| `smol360 neutral_pad` (`64p`) | `50.78%` (`65/128`) | `52.34%` (`67/128`) | `+1.56 pp` (`[-4.20, +7.32]`) | `5 / 57 / 2` | n/a | **PASS** |

### 3. Primary Conjunctive Families (`F1`, `F2`, `F3`) — Joint 3-Family Holm (`α = 0.05`)

All three primary families passed simultaneously (`F1`: `Holm p = 1.33e-08`, `F2`: `Holm p = 2.50e-07`, `F3`: `Holm p = 8.94e-05`). Noninferiority components in `F3` use the locked exact finite-sample permutation-invariant bounded-mean mixture e-value over $u_k = k/100$ ($k = 1 \dots 100$) with margin `-5.0 pp`:

| Family | Component | Type | `Δ_ind_traj` | `Δ_ind_relax` / `L_0.95` (NI) | `Δ_cf_traj` (W/T/L) | Component `p` | Family `Holm p` | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`F1`** (`qwen05 multi_rev`, `128p`) | `P3 - dense` | Superiority | `+20.31 pp` | `+19.92 pp` | `+7.03 pp` (`9/119/0`) | `4.44e-09` | **`1.33e-08`** | **PASS** |
| | `P3 - dual_shuffled` | Superiority | `+32.42 pp` | `+34.77 pp` | `+7.03 pp` (`9/119/0`) | `1.80e-21` | | |
| | `P3 - v1_living_ema` | Superiority | `+19.92 pp` | `+20.31 pp` | `+1.56 pp` (`2/126/0`) | `4.29e-13` | | |
| | `P3 - v1_frozen_qend` | Superiority | `+28.52 pp` | `+28.91 pp` | `+6.25 pp` (`8/120/0`) | `2.71e-19` | | |
| **`F2`** (`smol360 misleading`, `96p`) | `P3 - dense` | Superiority | `+31.25 pp` | `+31.25 pp` | `+11.46 pp` (`11/85/0`) | `1.78e-15` | **`2.50e-07`** | **PASS** |
| | `P3 - dual_shuffled` | Superiority | `+34.38 pp` | `+34.90 pp` | `+11.46 pp` (`11/85/0`) | `5.55e-17` | | |
| | `P3 - dual_r1` | Superiority | `+19.27 pp` | `+18.23 pp` | `+6.25 pp` (`7/88/1`) | `1.25e-07` | | |
| **`F3`** (`qwen05 misleading`, `96p`) | `P3 - dense` | Superiority | `+34.38 pp` | `+35.42 pp` | `+22.92 pp` (`22/74/0`) | `3.48e-16` | **`8.94e-05`** | **PASS** |
| | `P3 - dual_shuffled` | Superiority | `+57.81 pp` | `+60.42 pp` | `+30.21 pp` (`29/67/0`) | `2.07e-25` | | |
| | `P3 - v1_living_ema` | Exact NI (`-5 pp`) | `+13.54 pp` | `L_0.95 = +5.98 pp` (`log E = 12.10`) | `+9.38 pp` (`9/87/0`) | `5.57e-06` | | |
| | `P3 - v1_frozen_qend` | Exact NI (`-5 pp`) | `+9.38 pp` | `L_0.95 = +2.61 pp` (`log E = 9.32`) | `+9.38 pp` (`10/85/1`) | `8.94e-05` | | |

*(Unadjusted descriptive superiority-only diagnostic for `F3`: `descriptive_f3_qwen_superiority_only_unadjusted_pass: true`, `raw_p = 3.48e-16`.)*

### 4. Full 10-Arm Accuracy & Direct-Trace Telemetry Across Primary Cells

#### `qwen05 / misleading` (`96` pairs = `192` histories)

| Arm | `ind_traj` (hits) | `95% CI` | `ind_relax` | `cf_traj` (pairs) | `q3H` | `qLat` | `eLat` | `lost/gain` | `gen \|ΔK\|` | `fClip` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `causal_oracle_16` | `63.54%` (`122/192`) | `[57.47%, 69.61%]` | `66.67%` | `35.42%` (`34/96`) | — | — | — | `0 / 0` | `0.0000` | `0` |
| `dual_frozen` | `59.90%` (`115/192`) | `[53.63%, 66.16%]` | `62.50%` | `31.25%` (`30/96`) | `88.0%` | `100.0%` | `100.0%` | `0 / 0` | `0.0000` | `138` |
| **`P3` (`dual_hyst`)** | **`58.85%` (`113/192`)** | `[52.53%, 65.18%]` | `61.46%` | `30.21%` (`29/96`) | `88.0%` | `100.0%` | `99.0%` | `2 / 0` | `0.0723` | `138` |
| `q3_hyst` | `55.73%` (`107/192`) | `[49.10%, 62.36%]` | `57.81%` | `28.12%` (`27/96`) | `88.0%` | `88.0%` | `87.0%` | `12 / 10` | `0.1895` | `0` |
| `q3_frozen` | `53.12%` (`102/192`) | `[46.04%, 60.21%]` | `54.69%` | `28.12%` (`27/96`) | `88.0%` | `88.0%` | `88.0%` | `0 / 0` | `0.0000` | `0` |
| `dual_r1` | `49.48%` (`95/192`) | `[43.24%, 55.72%]` | `56.77%` | `18.75%` (`18/96`) | `88.0%` | `100.0%` | `97.9%` | `4 / 0` | `0.0701` | `138` |
| `v1_frozen_qend` | `49.48%` (`95/192`) | `[42.91%, 56.05%]` | `59.38%` | `20.83%` (`20/96`) | — | `100.0%` | `100.0%` | `0 / 0` | `0.0000` | `0` |
| `v1_living_ema` | `45.31%` (`87/192`) | `[38.19%, 52.43%]` | `52.60%` | `20.83%` (`20/96`) | — | `100.0%` | `80.7%` | `37 / 0` | `0.8963` | `0` |
| `dense` | `24.48%` (`47/192`) | `[18.15%, 30.80%]` | `26.04%` | `7.29%` (`7/96`) | — | — | — | `0 / 0` | `0.0000` | `0` |
| `dual_shuffled` | `1.04%` (`2/192`) | `[-0.39%, 2.48%]` | `1.04%` | `0.00%` (`0/96`) | `88.0%` | `100.0%` | `95.8%` | `8 / 0` | `0.1019` | `138` |

#### `qwen05 / multi_rev` (`128` pairs = `256` histories)

| Arm | `ind_traj` (hits) | `95% CI` | `ind_relax` | `cf_traj` (pairs) | `q3H` | `qLat` | `eLat` | `lost/gain` | `gen \|ΔK\|` | `fClip` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `causal_oracle_16` | `37.89%` (`97/256`) | `[32.71%, 43.07%]` | `43.36%` | `8.59%` (`11/128`) | — | — | — | `0 / 0` | `0.0000` | `0` |
| `q3_hyst` | `36.72%` (`94/256`) | `[31.56%, 41.87%]` | `41.02%` | `7.81%` (`10/128`) | `82.0%` | `82.0%` | `80.5%` | `18 / 14` | `0.2748` | `0` |
| `q3_frozen` | `35.55%` (`91/256`) | `[30.92%, 40.18%]` | `41.41%` | `3.91%` (`5/128`) | `82.0%` | `82.0%` | `82.0%` | `0 / 0` | `0.0000` | `0` |
| **`P3` (`dual_hyst`)** | **`33.59%` (`86/256`)** | `[28.37%, 38.82%]` | `36.33%` | `7.03%` (`9/128`) | `82.0%` | `69.5%` | `73.8%` | `14 / 25` | `0.2826` | `0` |
| `dual_frozen` | `32.42%` (`83/256`) | `[27.49%, 37.35%]` | `37.89%` | `4.69%` (`6/128`) | `82.0%` | `69.5%` | `69.5%` | `0 / 0` | `0.0000` | `0` |
| `dual_r1` | `32.03%` (`82/256`) | `[27.08%, 36.98%]` | `37.11%` | `4.69%` (`6/128`) | `82.0%` | `69.5%` | `74.6%` | `13 / 26` | `0.2782` | `0` |
| `v1_living_ema` | `13.67%` (`35/256`) | `[8.85%, 18.50%]` | `16.02%` | `5.47%` (`7/128`) | — | `10.9%` | `28.9%` | `2 / 48` | `0.8261` | `0` |
| `dense` | `13.28%` (`34/256`) | `[9.44%, 17.12%]` | `16.41%` | `0.00%` (`0/128`) | — | — | — | `0 / 0` | `0.0000` | `0` |
| `v1_frozen_qend` | `5.08%` (`13/256`) | `[2.24%, 7.92%]` | `7.42%` | `0.78%` (`1/128`) | — | `10.9%` | `10.9%` | `0 / 0` | `0.0000` | `0` |
| `dual_shuffled` | `1.17%` (`3/256`) | `[-0.14%, 2.49%]` | `1.56%` | `0.00%` (`0/128`) | `82.0%` | `69.5%` | `37.1%` | `113 / 30` | `0.5693` | `0` |

#### `smol360 / misleading` (`96` pairs = `192` histories)

| Arm | `ind_traj` (hits) | `95% CI` | `ind_relax` | `cf_traj` (pairs) | `q3H` | `qLat` | `eLat` | `lost/gain` | `gen \|ΔK\|` | `fClip` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `causal_oracle_16` | `42.19%` (`81/192`) | `[35.03%, 49.35%]` | `42.71%` | `18.75%` (`18/96`) | — | — | — | `0 / 0` | `0.0000` | `0` |
| `dual_frozen` | `36.98%` (`71/192`) | `[30.13%, 43.82%]` | `36.98%` | `13.54%` (`13/96`) | `100.0%` | `100.0%` | `100.0%` | `0 / 0` | `0.0000` | `0` |
| `q3_frozen` | `36.46%` (`70/192`) | `[29.73%, 43.18%]` | `36.46%` | `12.50%` (`12/96`) | `100.0%` | `100.0%` | `100.0%` | `0 / 0` | `0.0000` | `0` |
| **`P3` (`dual_hyst`)** | **`34.38%` (`66/192`)** | `[27.68%, 41.07%]` | `34.90%` | `11.46%` (`11/96`) | `100.0%` | `100.0%` | `87.0%` | `25 / 0` | `0.1133` | `0` |
| `q3_hyst` | `34.38%` (`66/192`) | `[27.68%, 41.07%]` | `34.90%` | `11.46%` (`11/96`) | `100.0%` | `100.0%` | `87.0%` | `25 / 0` | `0.1177` | `0` |
| `v1_frozen_qend` | `22.40%` (`43/192`) | `[16.09%, 28.70%]` | `22.92%` | `7.29%` (`7/96`) | — | `71.9%` | `71.9%` | `0 / 0` | `0.0000` | `0` |
| `dual_r1` | `15.10%` (`29/192`) | `[9.46%, 20.75%]` | `16.67%` | `5.21%` (`5/96`) | `100.0%` | `100.0%` | `90.6%` | `18 / 0` | `0.1037` | `0` |
| `v1_living_ema` | `14.06%` (`27/192`) | `[8.69%, 19.43%]` | `14.06%` | `4.17%` (`4/96`) | — | `71.9%` | `31.8%` | `77 / 0` | `0.4605` | `0` |
| `dense` | `3.12%` (`6/192`) | `[0.69%, 5.56%]` | `3.65%` | `0.00%` (`0/96`) | — | — | — | `0 / 0` | `0.0000` | `0` |
| `dual_shuffled` | `0.00%` (`0/192`) | `[0.00%, 0.00%]` | `0.00%` | `0.00%` (`0/96`) | `100.0%` | `100.0%` | `86.5%` | `26 / 0` | `0.1306` | `0` |

### 5. Family 4 — 9-Test Mechanism Decomposition (Separate Joint Holm, `α = 0.05`, `|Δ| >= 5.0 pp`)

`2 / 9` contrasts passed — **both** for full question-suffix replay (`P3 - dual_r1`, noting that `smol360` overlaps `F2` and is not an independent replication). Zero negative mechanism-harm contrasts cleared Holm:

| Cell | Mechanism | Contrast | `Δ_ind_traj` (`95% CI`) | `Δ_cf_traj` (W/T/L) | Raw `p` | `Holm p` | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| `qwen05 multi_rev` | `q2_lexical_channel` | `P3 - q3_hyst` | `-3.12 pp` (`[-5.23, -1.02]`) | `-0.78 pp` (`0/127/1`) | `0.00781` | `0.05469` | FAIL *(harm guard triggered)* |
| `qwen05 misleading` | `q2_lexical_channel` | `P3 - q3_hyst` | `+3.12 pp` (`[-0.06, +6.31]`) | `+2.08 pp` (`2/94/0`) | `0.10938` | `0.65625` | FAIL |
| `smol360 misleading` | `q2_lexical_channel` | `P3 - q3_hyst` | `+0.00 pp` (`[0.00, 0.00]`) | `+0.00 pp` (`0/96/0`) | `1.00000` | `1.00000` | FAIL |
| `qwen05 multi_rev` | `generation_plasticity` | `P3 - dual_frozen` | `+1.17 pp` (`[-2.51, +4.85]`) | `+2.34 pp` (`3/125/0`) | `0.68143` | `1.00000` | FAIL |
| `qwen05 misleading` | `generation_plasticity` | `P3 - dual_frozen` | `-1.04 pp` (`[-2.48, +0.39]`) | `-1.04 pp` (`0/95/1`) | `0.50000` | `1.00000` | FAIL |
| `smol360 misleading` | `generation_plasticity` | `P3 - dual_frozen` | `-2.60 pp` (`[-5.27, +0.06]`) | `-2.08 pp` (`0/94/2`) | `0.12500` | `0.65625` | FAIL |
| `qwen05 multi_rev` | `full_question_replay` | `P3 - dual_r1` | `+1.56 pp` (`[-2.35, +5.47]`) | `+2.34 pp` (`5/121/2`) | `0.55905` | `1.00000` | FAIL |
| **`qwen05 misleading`** | **`full_question_replay`** | **`P3 - dual_r1`** | **`+9.38 pp` (`[+4.49, +14.26]`)** | **`+11.46 pp` (`11/85/0`)** | **`3.32e-04`** | **`0.00266`** | **PASS** |
| **`smol360 misleading`** | **`full_question_replay`** | **`P3 - dual_r1`** | **`+19.27 pp` (`[+12.56, +25.98]`)** | **`+6.25 pp` (`7/88/1`)** | **`1.25e-07`** | **`1.13e-06`** | **PASS** |

* **Descriptive paired factorial interactions $I = (P3 - \text{dual\_frozen}) - (\text{q3\_hyst} - \text{q3\_frozen})$:**
  * `qwen05 misleading`: `I = -3.65 pp` (`95% CI [-6.26, -1.03]`, unadjusted `p = 0.0156`) — `q3_hyst` rescued `10/23` missed `Q3` locks over `q3_frozen` (`+2.60 pp`), whereas `P3` started at `100.0%` `qLat` and lost `2` locks during generation (`-1.04 pp`).
  * `qwen05 multi_rev`: `I = 0.00 pp` (`95% CI [-2.17, +2.17]`, `p = 1.00`) — both `P3 - dual_frozen` and `q3_hyst - q3_frozen` added `+1.17 pp` (`+11/-8` histories).
  * `smol360 misleading`: `I = -0.52 pp` (`95% CI [-1.54, +0.50]`, `p = 1.00`).

### 6. Template Generalization & Adversarial `K2` Failure-Boundary Probes (`qwen05`)

| Probe | `dense` | `causal_oracle_16` | `q3_hyst` | `P3` | `P3 - dense` (`p`) | `P3 - q3_hyst` (`p`) | `P3` `qLat` (`appH` / `canH`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `wording_probe` (`48p`) | `13.54%` (`13/96`) | `39.58%` (`38/96`) | `25.00%` (`24/96`) | `25.00%` (`24/96`) | `+11.46 pp` (`0.0192`) | `+0.00 pp` (`1.000`) | `57.3%` (`q3_hyst`: `66.7%`) |
| `status_switch_probe` (`48p`) | `17.71%` (`17/96`) | `23.96%` (`23/96`) | `16.67%` (`16/96`) | `21.88%` (`21/96`) | `+4.17 pp` (`0.5572`) | `+5.21 pp` (`0.1797`) | `100.0%` (`0.0%` / `100.0%`) |
| `adv_negation_probe` (`32p`) | `9.38%` (`6/64`) | n/a | `15.62%` (`10/64`) | **`4.69%` (`3/64`)** | `-4.69 pp` (`0.4531`) | **`-10.94 pp` (`0.0156`)** | `6.2%` (`6.2%` / **`90.6%`**) |

### 7. Direct-Trace Forensics & Stratification

* **`multi_rev` slot-0 primacy override (`32/32 = 100%`):** Across `256` `qwen05 multi_rev` histories, `K2` overrode a correct `Q3` lock to a wrong block **`32/256` times** and rescued a wrong `Q3` lock **`0/256` times** (`qLat: 82.0% -> 69.5%`, `P3 vs q3_hyst` history W/L = `+0/-8`, `-3.12 pp`; `5/8` losses coincided with those correct-to-wrong overrides while `2/8` retained the same correct winning block in both arms). **All `32/32` (`100.0%`) overrides landed on block slot `0` (the first note in the prompt)**, distributed across all five distractor tags (`wrong draft`: `10`, `rejected`: `8`, `obsolete`: `7`, `void`: `4`, `cancelled`: `3`) and concentrated on multi-token / rare names (`Indigo`: `14`, `Otter`: `7`, `Lotus`: `5`, `Aspen`: `3`, `Sable`: `2`, `Pine`: `1`). None created high-margin traps (`>= 0.7`: `0/78`), and Phase-2 hysteresis recovered `25/78` wrong `qEnd` locks (`eLat: 69.5% -> 73.8%`).
* **`misleading` `K2` rescues (`23/23 = 100%`):** On `qwen05 misleading`, `q3_hyst` missed `23/192` `qEnd` locks (`qLat = 88.0%`) and `K2` rescued **all `23/23` (`100.0%`)** (`qLat = 100.0%`, `P3 vs q3_hyst` history W/L = `+7/-1`, `+3.12 pp`, with `5/23` rescued locks yielding newly correct trajectories). Gains concentrated on multi-token names (`name_tok_len >= 2`: `P3` `37/56 = 66.1%` vs. `q3_hyst` `32/56 = 57.1%`, `5/56 = +8.9 pp`; `name_tok_len == 1`: `P3` `76/136 = 55.9%` vs. `q3_hyst` `75/136 = 55.1%`).
* **`adv_negation_probe` lexical hijack (`64/64 = 100%` `' cancelled'` firing):** Token `' cancelled'` fired `act2 >= 0.25` in **`64/64` (`100%`)** histories, pulling `P3` onto `cancelled_slot` in `58/64` (`90.6%`) histories with `13/64` high-margin (`>= 0.7`) traps (`0/13` recovered during generation), producing `+0/-7` history losses against `q3_hyst` (`4.69%` vs. `15.62%`, `p = 0.0156`).
* **Order-0 (`(x+a)*k-b`) vs. Order-1 (`x*k+a-b`) stratification:** On `qwen05`, `P3` reached `86.5%` / `31.2%` (`misleading`) and `58.6%` / `8.6%` (`multi_rev`, vs. `q3_hyst` `63.3%` / `10.2%`, `oracle` `66.4%` / `9.4%`). On `smol360 misleading`, `P3` reached `30.2%` (`order 0`) and `38.5%` (`order 1`, vs. `oracle` `34.4%` / `50.0%`).

### 8. All 11 Preregistered Retirement Triggers (`summary.json`)

| Trigger | Value | Exact Basis |
|---|---|---|
| `invalidate_clean_token_mismatch` | `false` | `0 / 256` clean token-ID mismatches (`128` per model) |
| `block_broad_safety_claim` | `false` | `neutral_pad` `Δ_ind_traj = +3.91 pp` (`qwen05`), `+1.56 pp` (`smol360`) (`>= -2.0 pp`) |
| `retire_shared_name_recovery` | `false` | `F1` **PASS** (`Holm p = 1.33e-08`, all 4 superiority guards passed) |
| `retire_smol_full_replay_advantage` | `false` | `F2` **PASS** (`Holm p = 2.50e-07`, all 3 superiority guards passed) |
| `withhold_qwen_full_retention` | `false` | `F3` **PASS** (`Holm p = 8.94e-05`, both superiority + both finite-sample e-value NI guards passed) |
| `block_cross_model_recovery` | `false` | Both `F2` and `F3` passed |
| `report_mechanism_specific_harm` | `false` | `0` negative Family 4 contrasts passed Holm (`P3 - q3_hyst` `multi_rev` `Holm p = 0.0547`) |
| **`withhold_q2_entity_rescue_credit`** | **`true`** | `P3 - q3_hyst` on `qwen05 misleading` = `+3.12 pp` (`< 5.0 pp` threshold) and `Holm p = 0.656` (`>= 0.05`) |
| **`withhold_generation_plasticity_replication`** | **`true`** | `P3 - dual_frozen` on `qwen05 multi_rev` = `+1.17 pp` (`< 5.0 pp` threshold) and `Holm p = 1.00` (`>= 0.05`) |
| **`withhold_q2_preserves_multirev_claim`** | **`true`** | Descriptive harm guard triggered (`Δ_cf_traj(P3 - q3_hyst) = -0.78 pp < 0.0` on `qwen05 multi_rev`) |
| **`restrict_to_original_template`** | **`true`** | `status_switch_probe` `Δ_ind_traj(P3 - dense) = +4.17 pp < +5.0 pp` (despite `qLat = 100.0%` and `wording_probe = +11.46 pp`) |

### 9. Runtime & Honest Overhead Accounting

This research harness runs eager attention with materialized pre-bias attention reads in full `torch.float32` on MPS (`batch_size = 16`); **no wall-clock speedup or RAM reduction over fused production SDPA/FlashAttention is claimed.**
* **Pass 1 (`-B`):** `qwen05` `1972.48s` (`load 0.81s`), `smol360` `900.47s` (`load 0.62s`); `P3 / dense` wall-clock ratio ranged from **`1.09x`** (`qwen05 multi_rev`: `93.3s` vs. `85.8s`) to **`1.67x`** (`qwen05 neutral_pad`: `46.6s` vs. `27.9s`).
* **Pass 2 (`-B -O`):** `qwen05` `2487.97s` (`load 1.07s`), `smol360` `1109.16s` (`load 1.00s`); `P3 / dense` wall-clock ratio ranged from **`0.86x`** (`qwen05 multi_rev`: `95.2s` vs. `110.8s`) to **`2.24x`** (`qwen05 misleading`: `135.0s` vs. `60.4s`).

### 10. Verified Artifact & Checkpoint Manifest

* **Suite files (locked at `c8f4077d3f3d41cdd4b2652b5118c6e961680a8d`):** [PROTOCOL.md](PROTOCOL.md), [conf_vocab.json](conf_vocab.json), [audit_vocab.py](audit_vocab.py), [panel.py](panel.py), [controller.py](controller.py), [run.py](run.py), [score.py](score.py), [test_suite.py](test_suite.py).
* **Reproduction guide:** [REPLAY.md](REPLAY.md).
* **Immutable evidence files & SHA-256 sidecars (`evidence/*.sha256`):**
  * [evidence/qwen05.json](evidence/qwen05.json): `50eba3dbfecd7f27b11712fb5e4abe6163e47e1f5eb4e8b5b026c44ba8d5f5e7` (`11,445,364` bytes)
  * [evidence/smol360.json](evidence/smol360.json): `42e9ed52aef9e7327a5c5b61e744d2b3c8a3b4e5850416915e9bc7241c640159` (`4,627,938` bytes)
  * [evidence/summary.json](evidence/summary.json): `5f32ef074082a5c55786c79f7f7ad254279fe670502745697f75b96b5a18c2c3`
  * [evidence/replay.json](evidence/replay.json): `66b6209511c1c883f12796b47cdea0509128a21563a7a98f1a76283be82af574`
  * [evidence/timing.json](evidence/timing.json): `c4c3ad2e5c68bd9c5cf48f372aecd78ec978869e20755d51a7a86326e6eaf44c`
  * [evidence/timing_pass2.json](evidence/timing_pass2.json): `145217e8a76fd1b7526a27716d939f483b6e54077eea2ab939657a29aafbcdbf`
* **Verified offline checkpoint files (9 files across both models):**
  * `Qwen/Qwen2.5-0.5B-Instruct` ([donors/models.json](../donors/models.json)): `config.json` `18e18afc...`, `generation_config.json` `e558847a...`, `model.safetensors` `fdf756fa...`, `tokenizer.json` `c0382117...`, `tokenizer_config.json` `5b5d4f65...`.
  * `HuggingFaceTB/SmolLM2-360M-Instruct` ([bridge/MODELS.sha256](../bridge/MODELS.sha256)): `config.json` `224f7235...`, `model.safetensors` `e6bffe74...`, `tokenizer.json` `9ca9acdd...`, `tokenizer_config.json` `4ec77d44...`.
