# Does Two-Phase Read-Then-Focus Living Attention Rescue Small-Model Reasoning Across Distractors and Shared-Name Revisions?

## Story Emerging from the Data

In our first study, a blind self-adjusting focus rule helped small frozen models ignore distracting notes with distinct names, yet fell short when every competing note carried the exact same name and only one draft was marked approved. On the smaller model, it also drifted off target mid-calculation once arithmetic digits began pulling attention away from the right note. Earlier development tests suggested a simple two-stage idea: **let the model finish reading the entire question untouched while an upper-middle listener tracks where attention lands, then rewind only the short ending of the question and re-read it with competing notes dimmed before holding that focus steady during the calculation.**

We tested this two-stage "read-then-focus" rule on two frozen small models from different families across six tasks: clean single-note problems, unrelated neutral clutter, differently named distracting notes, shared-name drafts with only one approved note, a reworded revision question, and a switched question asking for the cancelled draft on identical notes. Alongside our main frozen-calculation rule, we compared simpler versions that replayed only one token or skipped replay, used fixed forgetting instead of activity-driven forgetting, used no memory across question tokens, or kept gentle living adjustment running during calculation instead of freezing it.

**The results came back cleanly mixed: the two-stage rule passed both safety checks and rescued differently named distraction across both models, yet failed its strict shared-name revision gate and its check for matching our earlier controller on the larger model's named distraction — and an independent post-run audit caught a real protocol slip in our name list.**

First, on safety, the rule caused zero harm. Even while running the full rewind-and-replay loop on clean single-note problems, both models produced exact token-for-token identical outputs to untouched attention, and unrelated neutral clutter stayed safely within bounds.

Second, on differently named distractors, the main two-stage rule substantially improved step-by-step accuracy over untouched attention and scrambled dimming on both models. On the smaller model, replaying the entire short question ending clearly beat replaying just the final token, which is consistent with competing notes contaminating the question ending itself when it is read before dimming starts. At the same time, the main rule did not meet the stricter bar for matching our earlier online controller on the larger model's named distractors, and it trailed our earlier question-end-frozen baseline slightly on both models, so we do not claim it unconditionally upgrades named-distraction accuracy over the earlier design.

Third, on the harder shared-name revisions, the main frozen-calculation rule produced a large jump in single-problem accuracy over untouched attention, scrambled dimming, and both earlier controllers — yet **failed** its preregistered shared-name gate on one required check because it solved fewer paired opposite-order problems than our earlier online controller. We therefore formally retire the primary shared-name breakthrough claim. On the smaller model, shared-name accuracy stayed at zero. Furthermore, our sensitivity probes triggered the rule restricting claims to the original question wording: when we changed the prompt to ask for the cancelled draft on identical notes, the listener did switch its internal focus off the approved draft and onto the cancelled draft, yet final accuracy barely moved over untouched attention (and rewording the approval question remained statistically uncertain).

**Fourth, an important protocol disclosure caught by independent audit:** although our arithmetic problems were completely fresh and non-overlapping, three of the twelve case names used in this study overlapped an earlier development name list because of a typo in our pre-run test list. We have kept the locked code and raw data completely unchanged and explicitly retract the claim of strict vocabulary separation from earlier development names; checking only the nine completely unseen target names shows the same pattern, though a fresh locked run would be needed for strict zero-name-overlap confirmation.

**What our step-by-step traces suggest happened — and the clearest surprise in the data:**

1. **Why activity-driven forgetting cuts both ways:** On differently named distractors, slowing forgetting on quiet tokens beat both fixed forgetting and a memoryless readout on both models. In the traces, quiet chat formatting tokens follow the requested name; slowing forgetting preserves the name peak across those quiet tokens, whereas fixed forgetting washes it out before the answer begins. On shared-name revisions, the reverse happened: the repeated case name created an early false spike on the opening note, and carrying that overhang across quiet tokens left less clean separation when the approval cue finally arrived near the end of the question, letting fixed forgetting edge ahead.
2. **Why gentle living adjustment during calculation beat freezing on shared-name revisions:** On shared-name revisions, freezing at the end of the question often left competing notes only partly dimmed, which especially hurt the harder multiply-first order. Keeping the focus rule **alive** during calculation — locking tightly when confident while staying flexible when uncertain — steadily deepened suppression of competing notes on already-found problems and occasionally recovered missed targets. After full multiple-testing correction, this living-calculation variant decisively beat frozen execution on shared-name revisions, landing near the privileged reference ceiling while holding steady on both models' named-distraction accuracy (though on the larger model's named distractors it still lost some locks and switched slightly more often than the earlier online rule, without hurting accuracy).
3. **Why the main rule slipped slightly on the larger model's named distractors:** Listening only in upper-middle layers with rapid updates made the main rule more sensitive to a noisy late chat-turn token right before the answer, which occasionally shifted focus onto an adjacent note — a distraction our earlier broader-band, slower listener ignored.

**What this tells us to try next.** Rather than freezing focus before early shared-name overhang clears — or trading off named-distraction stability against late revision responsiveness — the traces point to two concrete next steps: first, run a clean zero-overlap vocabulary confirmation if strict name freshness is required; second, test a controller that pairs **gentle living adjustment during calculation** (which earned controlled mechanism credit here) with a clean way to clear early shared-name overhang once late semantic cues arrive, and test whether that combination lifts opposite-order pairs and varied question phrasings before exploring faster fused attention kernels.

---

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · locked confirmatory study with disclosed protocol deviation (`PD-1`).** [Protocol](PROTOCOL.md) · [Panel](panel.py) · [Controller](controller.py) · [Runner](run.py) · [Scorer](score.py) · [Unit suite](test_suite.py) · [Raw receipts & hashes](evidence/) · [Reproduction](REPLAY.md).

### Protocol Deviation Disclosure (`PD-1` — Caught in Cold-Start Post-Run Audit)

* **Historical vocabulary overlap (`P0-1`):** [PROTOCOL.md](PROTOCOL.md) §3 claimed zero overlap between v2 `CONF_CASE_NAMES` and all pre-v2 historical vocabularies. Independent post-run audit cross-checked [living_attention_reasoning/test_suite.py](../living_attention_reasoning/test_suite.py) (`DEV_CASE_NAMES = {"Alpha", "Bravo", "Cedar", "Delta", "Ember", "Frost", "Grove", "Haven"}`) against [living_attention_reasoning_v2/test_suite.py](test_suite.py) (`dev_names` mistakenly listed `Birch, Cinder, Drift, Elm, Fern, Gale`), revealing that **`Cedar`, `Delta`, and `Ember`** overlapped the historical dev list and occurred as target names in **`35/128` `multi_rev` pairs** and **`25/96` `misleading` pairs** (and as distractors in additional prompts).
* **Integrity & remediation:** Pre-run lock commit `b5357c4d3679b5e72ae90dacccbab968db6c22c8`, all 6 locked files, and all immutable receipts are preserved completely unaltered. Target arithmetic tuples `(x, a, b, k)` remain `100%` disjoint from historical dev (`101`, `202`) and v1 (`20261220`) panels with zero answer leakage. Any claim of strict Case-name disjointness from pre-v2 development is formally retracted; a genuinely fresh vocabulary confirmation requires a new locked run.
* **Post-hoc sensitivity check (strictly non-confirmatory, excluding `{Cedar, Delta, Ember}` targets — `9` unseen names only):**
  * `qwen05 multi_rev` (`186` fresh-target histories vs. `70` overlap): `dense 9.7%`, `v1_living_ema 14.5%`, `P 32.3%` (`overlap 31.4%`), `rq_fixed35 39.8%`, `rq_apraw_hyst 39.8%` (`overlap 37.1%`).
  * `smol360 misleading` (`142` fresh-target histories vs. `50` overlap): `dense 2.8%`, `rq_fixed35 12.7%`, `rq_r1 16.9%`, `v1_living_ema 19.7%`, `P 25.4%` (`overlap 22.0%`), `rq_apraw_hyst 23.9%`.
  * `qwen05 misleading` (`142` fresh-target histories vs. `50` overlap): `dense 19.7%`, `rq_fixed35 37.3%`, `P 43.7%` (`overlap 34.0%`), `rq_apraw_hyst 43.7%`, `v1_living_ema 46.5%`.
  * `smol360 multi_rev` (`54` fresh-target histories vs. `10` overlap): `dense 3.7%`, `v1_living_ema 3.7%`, `P 0.0%`.

### Scope, Lookahead Disclosure & Living-Lattice Framing

* **Question-conditioned two-pass lookahead (explicit disclosure):** Primary `P` (`rq_q3_apraw`) reads the full user question untouched in Phase 1 (`δ ≡ 0`), crops **only** the short question suffix (`~11–16` tokens) via `DynamicCache.crop(-(max_in - pre_cut))` while keeping the premise KV cache (`[:pre_cut]`) `100%` untouched, and replays that question suffix under the blind Phase-1 suppression field (`β = 2.0`, `inject_scale = 2000.0`, unchanged RoPE `position_ids`). Matched ablations vary specific components explicitly declared in `ARM_CONFIGS`: `rq_r0` performs zero question replay (`replay_len = 0`), `rq_r1` crops and replays only the single final prompt token (`replay_len = 1`), `rq_aplog_b4` uses bundled logarithmic injection (`10.0 * log1p(c_b / c_0)`) and `β = 4.0`, `rq_fixed35` uses fixed `ρ ≡ 0.35`, `rq_last1` uses memoryless `ρ ≡ 1.0`, `rq_shuffled` applies a pair-shared derangement in Phase 2, and `rq_apraw_hyst` enables Phase-2 hysteresis. All two-pass arms relinquish v1's single-pass online commitment constraint while remaining strictly blind to answers, future generated tokens, and ground-truth labels (`dW/dt = 0`, zero backpropagation, zero KV quantization).
* **Living-lattice distinction (`dK/dt ≠ 0` vs. `dK/dt = 0`):**
  * **Phase 1 (Listen, `δ ≡ 0`):** Active adaptive coupling updates (`dK/dt ≠ 0`) across `Q3 = [L//2, 3L//4)` for v2 arms (`P`, `rq_shuffled`, `rq_r1`, `rq_r0`, `rq_fixed35`, `rq_apraw_hyst`, `rq_aplog_b4`), memoryless reset for `rq_last1`, and online `Mid = [L//4, 3L//4)` updates for `v1_living_ema` / `v1_frozen_qend`.
  * **Phase 2 (Focus & Solve):** Primary `P` executes with **frozen** couplings (`dK/dt = 0`, verified by `mean_gen_abs_dk = 0.0000` and `mean_gen_clip_count = 0.0000`), while **`rq_apraw_hyst`** executes with active margin-gated living hysteresis (`dK/dt ≠ 0` during generation, `ω_t = (1 - margin_t)^3`) and wins preregistered Family 4 credit (`+7.03 pp`, `Holm p = 0.0117` on `qwen05 multi_rev`).
* **Confirmatory panel (`CONF_SEED = 20261221`):** `panel_sha256 = ca38e5ed4e7eec287b908c9c55a6e0e0c2ed4ae8bc679400ff196fe1e687ad13`, zero model inference exposure prior to pre-run lock commit `b5357c4d3679b5e72ae90dacccbab968db6c22c8`. Selective confirmatory matrix totals **`9,472` trajectories per pass** (`6,272` on `Qwen/Qwen2.5-0.5B-Instruct`, `3,200` on `HuggingFaceTB/SmolLM2-360M-Instruct`), with algebraic uniformity of static `lex_scores` (`lexical_cap16 ≡ dense`) verified on `100%` of `multi_rev` and `wording_probe` prompts.
* **Domain & telemetry boundary:** Synthetic 3-step noncommuting integer arithmetic in 6-note folders (`191–359` token prompts). Does not claim open-ended reasoning transfer, fused-SDPA speedups, or Lean-proven software conformance. Note on `gen_steps_active` in raw JSON: `controller.py` returns early before incrementing `gen_steps_active` for non-adaptive/single-block paths (`dense`, `causal_oracle_16`, `clean`), which is unused by `score.py` and does not affect any metric or verdict.

---

### Complete 2-Model Confirmatory Results (`CONF_SEED = 20261221`)

Strict primary metric: **Ind Traj** = all three pipe-separated binary step equations (`s1, s2, s3`) strictly parsed from the **first non-empty output line** (`parse_strict_eq3`) and exact across all `2N` histories (pair-clustered 95% CI; `6` credited `qwen05 dense` histories contained extra text on subsequent lines while every credited first-line equation had verified operands and arithmetic); **CF Traj** = both Order-0 and Order-1 counterfactual histories simultaneously strict-exact across `N` pairs (Wilson 95% CI). Fairness guard: **Ind Rel** = relaxed final-integer match on the first non-empty line; **Fmt** = strict 3-step format rate. Direct-trace telemetry: **qLat / qApp / eLat** = target hit rate of latent `K` at `qEnd`, applied `delta` at `qEnd`, and latent `K` at generation end (`—` where non-adaptive internal `K` is unused); **Lost/Gain** = target locks lost/gained during Phase-2 generation; **dT / dL** = mean generation-end logit bias on target vs. distractors (pooled across both orders); **g\|ΔK\| / t\|ΔK\|** = mean generation-only vs. whole-sequence absolute coupling movement.

#### `Qwen2.5-0.5B-Instruct` (`L = 24`, `Q3 = [12, 18)`, `v1 Mid = [6, 18)`, `6,272` trajectories)

##### `clean` (`64` pairs = `128` histories, prompts `191–197` tokens)

| Arm | Ind Traj (`/128`) | Ind 95% CI | CF Traj (`/64`) | CF 95% CI | Ind Rel | Fmt | qLat | qApp | eLat | Lost/Gain | dT | dL | g\|ΔK\| | t\|ΔK\| |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 100 (78.1%) | [70.9, 85.3] | 39 (60.9%) | [48.7, 71.9] | 78.1% | 99.2% | — | — | — | 0/0 | +0.000 | +0.000 | 0.0000 | 0.0000 |
| **`P`** | **100 (78.1%)** | **[70.9, 85.3]** | **39 (60.9%)** | **[48.7, 71.9]** | **78.1%** | **99.2%** | **100.0%** | **100.0%** | **100.0%** | **0/0** | **+0.000** | **+0.000** | **0.0000** | **0.0000** |

*(Exact token-ID identity: `0/128` mismatches even while `P` executes full `rq` cache crop + question-suffix replay.)*

##### `neutral_pad` (`64` pairs = `128` histories, prompts `277–291` tokens)

| Arm | Ind Traj (`/128`) | Ind 95% CI | CF Traj (`/64`) | CF 95% CI | Ind Rel | Fmt | qLat | qApp | eLat | Lost/Gain | dT | dL | g\|ΔK\| | t\|ΔK\| |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 100 (78.1%) | [70.9, 85.3] | 39 (60.9%) | [48.7, 71.9] | 78.1% | 99.2% | — | — | — | 0/0 | +0.000 | +0.000 | 0.0000 | 0.0000 |
| `causal_oracle_16` | 100 (78.1%) | [70.9, 85.3] | 39 (60.9%) | [48.7, 71.9] | 78.1% | 100.0% | — | 100.0% | — | 0/0 | +0.000 | −2.773 | 0.0000 | 0.0000 |
| **`P`** | **100 (78.1%)** | **[70.9, 85.3]** | **39 (60.9%)** | **[48.7, 71.9]** | **78.1%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0/0** | **+0.000** | **−2.772** | **0.0000** | **6.4138** |

##### `misleading` (`96` pairs = `192` histories, prompts `315–324` tokens)

| Arm | Ind Traj (`/192`) | Ind 95% CI | CF Traj (`/96`) | CF 95% CI | Ind Rel | Fmt | qLat | qApp | eLat | Lost/Gain | dT | dL | g\|ΔK\| | t\|ΔK\| |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 33 (17.2%) | [12.0, 22.4] | 2 (2.1%) | [0.6, 7.3] | 19.3% | 37.5% | — | — | — | 0/0 | +0.000 | +0.000 | 0.0000 | 0.0000 |
| `causal_oracle_16` | 114 (59.4%) | [53.5, 65.2] | 27 (28.1%) | [20.1, 37.8] | 64.1% | 73.4% | — | 100.0% | — | 0/0 | +0.000 | −2.773 | 0.0000 | 0.0000 |
| `v1_living_ema` | 82 (42.7%) | [35.2, 50.2] | 21 (21.9%) | [14.8, 31.1] | 49.0% | 65.6% | 97.9% | 97.9% | 77.1% | 41/1 | −0.389 | −2.326 | 0.8756 | 0.8492 |
| `v1_frozen_qend` | 89 (46.4%) | [39.5, 53.2] | 19 (19.8%) | [13.1, 28.9] | 55.2% | 65.6% | 97.9% | 97.9% | 97.9% | 0/0 | −0.003 | −2.199 | 0.0000 | 0.7377 |
| **`P`** | **79 (41.1%)** | **[33.7, 48.5]** | **19 (19.8%)** | **[13.1, 28.9]** | **44.8%** | **65.1%** | **79.2%** | **79.2%** | **79.2%** | **0/0** | **−0.080** | **−2.191** | **0.0000** | **5.7886** |
| `rq_shuffled` | 9 (4.7%) | [1.4, 8.0] | 1 (1.0%) | [0.2, 5.7] | 4.7% | 62.5% | 79.2%* | 3.1% | 79.2%* | 0/0 | −2.129 | −1.781 | 0.0000 | 5.7886 |
| `rq_r1` | 67 (34.9%) | [28.1, 41.7] | 12 (12.5%) | [7.3, 20.6] | 40.6% | 52.1% | 79.2% | 79.2% | 79.2% | 0/0 | −0.080 | −2.191 | 0.0000 | 5.7886 |
| `rq_fixed35` | 67 (34.9%) | [27.8, 42.0] | 14 (14.6%) | [8.9, 23.0] | 39.1% | 64.6% | 73.4% | 73.4% | 73.4% | 0/0 | −0.158 | −2.135 | 0.0000 | 7.3833 |
| `rq_last1` | 64 (33.3%) | [25.8, 40.8] | 16 (16.7%) | [10.5, 25.4] | 36.5% | 67.2% | 66.7% | 66.7% | 66.7% | 0/0 | −0.328 | −2.256 | 0.0000 | 7.1680 |
| `rq_apraw_hyst` | 80 (41.7%) | [34.0, 49.3] | 21 (21.9%) | [14.8, 31.1] | 45.3% | 68.2% | 79.2% | 79.2% | 71.4% | 29/14 | −0.315 | −2.234 | 0.2757 | 1.4299 |
| `rq_aplog_b4` | 78 (40.6%) | [33.2, 48.1] | 19 (19.8%) | [13.1, 28.9] | 44.3% | 68.8% | 76.0% | 76.0% | 76.0% | 0/0 | −0.156 | −2.255 | 0.0000 | 2.6290 |

##### `multi_rev` (`128` pairs = `256` histories, prompts `325–345` tokens, `lexical_cap16 ≡ dense` verified)

| Arm | Ind Traj (`/256`) | Ind 95% CI | CF Traj (`/128`) | CF 95% CI | Ind Rel | Fmt | qLat | qApp | eLat | Lost/Gain | dT | dL | g\|ΔK\| | t\|ΔK\| |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 26 (10.2%) | [6.7, 13.7] | 0 (0.0%) | [0.0, 2.9] | 15.6% | 30.5% | — | — | — | 0/0 | +0.000 | +0.000 | 0.0000 | 0.0000 |
| `causal_oracle_16` | 101 (39.5%) | [33.8, 45.1] | 16 (12.5%) | [7.8, 19.3] | 44.5% | 45.7% | — | 100.0% | — | 0/0 | +0.000 | −2.773 | 0.0000 | 0.0000 |
| `v1_living_ema` | 40 (15.6%) | [10.6, 20.7] | 8 (6.2%) | [3.2, 11.8] | 19.1% | 61.7% | 16.4% | 16.4% | 32.0% | 9/49 | −1.614 | −2.201 | 0.8123 | 0.7847 |
| `v1_frozen_qend` | 18 (7.0%) | [4.0, 10.1] | 0 (0.0%) | [0.0, 2.9] | 13.3% | 43.4% | 16.4% | 16.4% | 16.4% | 0/0 | −0.914 | −1.476 | 0.0000 | 0.6808 |
| **`P`** | **82 (32.0%)** | **[27.3, 36.7]** | **4 (3.1%)** | **[1.2, 7.8]** | **43.8%** | **44.1%** | **80.1%** | **80.1%** | **80.1%** | **0/0** | **−0.058** | **−1.863** | **0.0000** | **5.1999** |
| `rq_shuffled` | 14 (5.5%) | [2.8, 8.2] | 0 (0.0%) | [0.0, 2.9] | 6.6% | 48.0% | 80.1%* | 5.1% | 80.1%* | 0/0 | −1.695 | −1.535 | 0.0000 | 5.1999 |
| `rq_r1` | 87 (34.0%) | [29.8, 38.2] | 1 (0.8%) | [0.1, 4.3] | 41.8% | 47.3% | 80.1% | 80.1% | 80.1% | 0/0 | −0.058 | −1.863 | 0.0000 | 5.1999 |
| `rq_r0` | 69 (27.0%) | [22.5, 31.4] | 1 (0.8%) | [0.1, 4.3] | 32.0% | 42.6% | 80.1% | 80.1% | 80.1% | 0/0 | −0.058 | −1.863 | 0.0000 | 5.1999 |
| `rq_fixed35` | 98 (38.3%) | [33.6, 43.0] | 7 (5.5%) | [2.7, 10.9] | 46.5% | 50.8% | 90.2% | 90.2% | 90.2% | 0/0 | −0.029 | −1.976 | 0.0000 | 6.5342 |
| `rq_last1` | 94 (36.7%) | [31.3, 42.1] | 12 (9.4%) | [5.4, 15.7] | 42.6% | 50.8% | 84.4% | 84.4% | 84.4% | 0/0 | −0.104 | −2.208 | 0.0000 | 6.1856 |
| `rq_apraw_hyst` | 100 (39.1%) | [34.1, 44.0] | 10 (7.8%) | [4.3, 13.8] | 44.9% | 55.1% | 80.1% | 80.1% | 81.6% | 9/13 | −0.280 | −2.242 | 0.2596 | 1.3114 |
| `rq_aplog_b4` | 91 (35.5%) | [30.5, 40.5] | 8 (6.2%) | [3.2, 11.8] | 43.8% | 48.4% | 88.3% | 88.3% | 88.3% | 0/0 | −0.033 | −2.207 | 0.0000 | 2.6372 |

##### Descriptive Sensitivity Probes on Unchanged `multi_rev` Premises (`qwen05`, `32` pairs = `64` histories each)

| Condition | Arm | Ind Traj (`/64`) | Ind 95% CI | CF Traj (`/32`) | Ind Rel | Fmt | qLat (target) | qLat `(approved)` | qApp | dT | dL |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wording_probe` (`328–348` tok) | `dense` | 9 (14.1%) | [6.1, 22.0] | 0 (0.0%) | 15.6% | 35.9% | — | — | — | +0.000 | +0.000 |
| `wording_probe` | **`P`** | **14 (21.9%)** | **[13.1, 30.6]** | **0 (0.0%)** | **25.0%** | **35.9%** | **70.3%** | — | **70.3%** | **−0.125** | **−1.860** |
| `wording_probe` | `rq_shuffled` | 7 (10.9%) | [2.4, 19.4] | 1 (3.1%) | 14.1% | 56.2% | 70.3%* | — | 12.5% | −1.490 | −1.587 |
| `status_switch_probe` (`325–345` tok) | `dense` | 10 (15.6%) | [7.5, 23.8] | 0 (0.0%) | 21.9% | 29.7% | — | — | — | +0.000 | +0.000 |
| `status_switch_probe` | `causal_oracle_16` | 19 (29.7%) | [19.0, 40.3] | 2 (6.2%) | 37.5% | 39.1% | — | — | 100.0% | +0.000 | −2.773 |
| `status_switch_probe` | **`P`** | **11 (17.2%)** | **[6.8, 27.6]** | **2 (6.2%)** | **23.4%** | **32.8%** | **71.9%** | **3.1%** | **71.9%** | **−0.251** | **−2.072** |
| `status_switch_probe` | `rq_shuffled` | 4 (6.2%) | [0.4, 12.1] | 0 (0.0%) | 6.2% | 40.6% | 71.9%* | 3.1%* | 6.2% | −2.003 | −1.721 |

---

#### `SmolLM2-360M-Instruct` (`L = 32`, `Q3 = [16, 24)`, `v1 Mid = [8, 24)`, `3,200` trajectories)

##### `clean` (`64` pairs = `128` histories, prompts `197–203` tokens)

| Arm | Ind Traj (`/128`) | Ind 95% CI | CF Traj (`/64`) | CF 95% CI | Ind Rel | Fmt | qLat | qApp | eLat | Lost/Gain | dT | dL | g\|ΔK\| | t\|ΔK\| |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 55 (43.0%) | [33.7, 52.2] | 14 (21.9%) | [13.5, 33.4] | 43.0% | 100.0% | — | — | — | 0/0 | +0.000 | +0.000 | 0.0000 | 0.0000 |
| **`P`** | **55 (43.0%)** | **[33.7, 52.2]** | **14 (21.9%)** | **[13.5, 33.4]** | **43.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0/0** | **+0.000** | **+0.000** | **0.0000** | **0.0000** |

*(Exact token-ID identity: `0/128` mismatches through full `rq` crop + question-suffix replay.)*

##### `neutral_pad` (`64` pairs = `128` histories, prompts `284–297` tokens)

| Arm | Ind Traj (`/128`) | Ind 95% CI | CF Traj (`/64`) | CF 95% CI | Ind Rel | Fmt | qLat | qApp | eLat | Lost/Gain | dT | dL | g\|ΔK\| | t\|ΔK\| |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 54 (42.2%) | [33.1, 51.2] | 13 (20.3%) | [12.3, 31.7] | 44.5% | 98.4% | — | — | — | 0/0 | +0.000 | +0.000 | 0.0000 | 0.0000 |
| `causal_oracle_16` | 52 (40.6%) | [31.7, 49.6] | 12 (18.8%) | [11.1, 30.0] | 42.2% | 100.0% | — | 100.0% | — | 0/0 | +0.000 | −2.773 | 0.0000 | 0.0000 |
| **`P`** | **52 (40.6%)** | **[31.7, 49.6]** | **12 (18.8%)** | **[11.1, 30.0]** | **42.2%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0/0** | **+0.000** | **−2.773** | **0.0000** | **4.1695** |

##### `misleading` (`96` pairs = `192` histories, prompts `327–338` tokens)

| Arm | Ind Traj (`/192`) | Ind 95% CI | CF Traj (`/96`) | CF 95% CI | Ind Rel | Fmt | qLat | qApp | eLat | Lost/Gain | dT | dL | g\|ΔK\| | t\|ΔK\| |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 6 (3.1%) | [0.7, 5.6] | 0 (0.0%) | [0.0, 3.8] | 4.7% | 49.0% | — | — | — | 0/0 | +0.000 | +0.000 | 0.0000 | 0.0000 |
| `causal_oracle_16` | 64 (33.3%) | [26.6, 40.1] | 11 (11.5%) | [6.5, 19.4] | 33.3% | 86.5% | — | 100.0% | — | 0/0 | +0.000 | −2.773 | 0.0000 | 0.0000 |
| `v1_living_ema` | 32 (16.7%) | [10.4, 22.9] | 8 (8.3%) | [4.3, 15.6] | 17.2% | 91.7% | 94.3% | 94.3% | 43.2% | 98/0 | −0.961 | −1.931 | 0.4820 | 0.4651 |
| `v1_frozen_qend` | 51 (26.6%) | [19.6, 33.5] | 11 (11.5%) | [6.5, 19.4] | 27.6% | 91.7% | 94.3% | 94.3% | 94.3% | 0/0 | −0.016 | −2.225 | 0.0000 | 0.4048 |
| **`P`** | **47 (24.5%)** | **[18.0, 31.0]** | **8 (8.3%)** | **[4.3, 15.6]** | **25.5%** | **87.5%** | **100.0%** | **100.0%** | **100.0%** | **0/0** | **+0.000** | **−2.321** | **0.0000** | **4.7611** |
| `rq_shuffled` | 2 (1.0%) | [−0.4, 2.5] | 0 (0.0%) | [0.0, 3.8] | 1.0% | 79.7% | 100.0%* | 0.0% | 100.0%* | 0/0 | −2.300 | −1.861 | 0.0000 | 4.7611 |
| `rq_r1` | 29 (15.1%) | [9.1, 21.1] | 7 (7.3%) | [3.6, 14.3] | 16.7% | 46.9% | 100.0% | 100.0% | 100.0% | 0/0 | +0.000 | −2.321 | 0.0000 | 4.7611 |
| `rq_r0` | 25 (13.0%) | [7.9, 18.1] | 3 (3.1%) | [1.1, 8.8] | 13.5% | 68.8% | 100.0% | 100.0% | 100.0% | 0/0 | +0.000 | −2.321 | 0.0000 | 4.7611 |
| `rq_fixed35` | 23 (12.0%) | [7.2, 16.7] | 2 (2.1%) | [0.6, 7.3] | 12.5% | 89.1% | 49.5% | 49.5% | 49.5% | 0/0 | −0.420 | −1.609 | 0.0000 | 6.8068 |
| `rq_last1` | 20 (10.4%) | [5.8, 15.0] | 2 (2.1%) | [0.6, 7.3] | 10.9% | 90.1% | 28.1% | 28.1% | 28.1% | 0/0 | −1.351 | −1.798 | 0.0000 | 6.1635 |
| `rq_apraw_hyst` | 46 (24.0%) | [17.5, 30.4] | 8 (8.3%) | [4.3, 15.6] | 25.0% | 87.0% | 100.0% | 100.0% | 82.8% | 33/0 | −0.140 | −2.232 | 0.1321 | 1.1889 |
| `rq_aplog_b4` | 43 (22.4%) | [16.1, 28.7] | 7 (7.3%) | [3.6, 14.3] | 23.4% | 85.9% | 86.5% | 86.5% | 86.5% | 0/0 | −0.065 | −2.232 | 0.0000 | 2.0861 |

##### `multi_rev` (`32` pairs = `64` histories, prompts `340–359` tokens, descriptive)

| Arm | Ind Traj (`/64`) | Ind 95% CI | CF Traj (`/32`) | CF 95% CI | Ind Rel | Fmt | qLat | qApp | eLat | Lost/Gain | dT | dL | g\|ΔK\| | t\|ΔK\| |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 3 (4.7%) | [−0.4, 9.8] | 0 (0.0%) | [0.0, 10.7] | 4.7% | 40.6% | — | — | — | 0/0 | +0.000 | +0.000 | 0.0000 | 0.0000 |
| `causal_oracle_16` | 10 (15.6%) | [6.4, 24.9] | 1 (3.1%) | [0.6, 15.7] | 15.6% | 37.5% | — | 100.0% | — | 0/0 | +0.000 | −2.773 | 0.0000 | 0.0000 |
| `v1_living_ema` | 2 (3.1%) | [−3.0, 9.2] | 1 (3.1%) | [0.6, 15.7] | 3.1% | 39.1% | 9.4% | 9.4% | 15.6% | 0/4 | −1.731 | −1.968 | 0.3807 | 0.3804 |
| **`P`** | **0 (0.0%)** | **[0.0, 0.0]** | **0 (0.0%)** | **[0.0, 10.7]** | **0.0%** | **28.1%** | **10.9%** | **10.9%** | **10.9%** | **0/0** | **−1.897** | **−1.837** | **0.0000** | **3.1561** |

*\*`rq_shuffled` `qLat`/`eLat` measure un-permuted Phase-1 `K`, whereas `qApp` and `dT`/`dL` reflect the pair-shared non-identity derangement applied in Phase 2.*

---

### Locked Preregistered Verdicts, Conjunctive Families & Retirement Triggers

Recomputed deterministically by pure-stdlib [score.py](score.py) in [evidence/summary.json](evidence/summary.json) per [PROTOCOL.md](PROTOCOL.md) §5:

| Gate / Family / Trigger | Result | Exact Summary |
|---|---|---|
| Ceiling gate (`drop ≥ 10.0 pp`, `oracle16_restore ≥ 8.0 pp`) | **PASS (4/4)** | `qwen05`: `misleading` drop `−60.94 pp` (`−57.03 pp` matched-64), restore `+42.19 pp`; `multi_rev` drop `−67.97 pp` (`−65.62 pp` matched-64), restore `+29.30 pp`. `smol360`: `misleading` drop `−39.84 pp` (`−38.28 pp` matched-64), restore `+30.21 pp`; `multi_rev` drop `−38.28 pp` (`−43.75 pp` matched-32: `48.4% → 4.7%`), restore `+10.94 pp`. |
| Safety — `clean` token-ID identity | **PASS (2/2)** | `0/128` mismatches on `qwen05`, `0/128` mismatches on `smol360` (`invalidate_clean_token_mismatch = false`). |
| Safety — `neutral_pad` (`Δ_ind_traj ≥ −2.0 pp`) | **PASS (2/2)** | `qwen05`: `+0.00 pp` (`[−3.78, +3.78]`, `p = 1.0`); `smol360`: `−1.56 pp` (`[−6.89, +3.77]`, `p = 0.7744`); `qLat = 100.0%` on both (`block_broad_safety_claim = false`). |
| **`F1` — `Qwen05 multi_rev` Shared-Name Recovery** (`4` components, joint 3-family Holm) | **FAIL** | `conjunctive_raw_p = 5.59e-06`, `conjunctive_holm_p = 1.12e-05`, **all 4** met `Δ_ind_traj ≥ +8.0 pp` (`+16.41` to `+26.56 pp`) and `Δ_ind_relax ≥ +5.0 pp` (`+24.61` to `+37.11 pp`), **FAILED solely on CF guard `P vs v1_living_ema`: `Δ_cf_traj = −3.12 pp` (`2/120/6`)** → **`retire_shared_name_recovery = true`**. |
| **`F2` — `Smol360 misleading` Full-Replay Recovery** (`3` components, joint 3-family Holm) | **PASS** | `conjunctive_raw_p = 7.25e-05`, `conjunctive_holm_p = 7.25e-05`; `P` beat `dense` (`+21.35 pp`), `rq_shuffled` (`+23.44 pp`), and `rq_r1` (`+9.38 pp`) on every criterion → `retire_smol_full_replay_advantage = false`. |
| **`F3_sup` — `Qwen05 misleading` Retention Superiority** (`2` components, joint 3-family Holm) | **PASS** | `conjunctive_raw_p = 1.79e-10`, `conjunctive_holm_p = 5.37e-10`; `P` beat `dense` (`+23.96 pp`, CF `+17.71 pp`) and `rq_shuffled` (`+36.46 pp`, CF `+18.75 pp`) → `block_cross_model_recovery = false`. |
| **`F3` Noninferiority (`P` vs `v1_living_ema`, `qwen05 misleading`)** | **FAIL** | `Δ_ind_traj = −1.56 pp` (`[−8.28, +5.16]`), one-sided 95% lower bound **`−7.20 pp ≤ −5.00 pp`** → **`withhold_qwen_v1_noninferiority = true`**. |
| **`F4` Mechanism Decomposition** (`12` two-sided tests, joint Holm) | **6/12 PASS** | Activity pacing (`3/3`: `+6.25 pp`, `+12.50 pp`, `−6.25 pp`); persistent memory (`2/3`: `+7.81 pp`, `+14.06 pp`); Phase-2 generation plasticity (`1/3`: `rq_apraw_hyst > P` `+7.03 pp` on `qwen05 multi_rev`); bundled log+slope (`0/3`). All 3 positive mechanism withholdings = **`false`**. |
| **Template sensitivity trigger** | **TRIGGERED** | Triggered solely by `status_switch_probe` `Δ_ind_traj(P - dense) = +1.56 pp < +5.0 pp` (`wording_probe` was `+7.81 pp ≥ +5.0 pp` though nonsignificant, and `status_switch_probe` `qLat = 71.9% ≥ 50%`, `qLat_approved = 3.1%`) → **`restrict_to_original_template = true`**. |

#### Primary Conjunctive Families (`F1`, `F2`, `F3_sup` — Joint 3-Family Holm)

| Family | Model / Cond | Contrast (`P` vs.) | Δ Ind (pp) | Ind 95% CI | Raw p (Ind) | Δ Ind Rel (pp) | Δ CF (pp) | CF W/T/L | Raw p (CF) | Eff/CF Guard | Family Holm p | Family Pass |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---|
| `F1` | `qwen05 multi_rev` | `dense` | +21.88 | [+16.81, +26.94] | 2.29e-13 | +28.12 | +3.12 | 4/124/0 | 0.1250 | True | 1.12e-05 | **False** |
| `F1` | `qwen05 multi_rev` | `rq_shuffled` | +26.56 | [+21.03, +32.10] | 4.65e-15 | +37.11 | +3.12 | 4/124/0 | 0.1250 | True | 1.12e-05 | **False** |
| `F1` | `qwen05 multi_rev` | `v1_living_ema` | +16.41 | [+9.87, +22.94] | 5.59e-06 | +24.61 | **−3.12** | 2/120/6 | 0.2891 | **False** | 1.12e-05 | **False** |
| `F1` | `qwen05 multi_rev` | `v1_frozen_qend` | +25.00 | [+20.26, +29.74] | 3.00e-17 | +30.47 | +3.12 | 4/124/0 | 0.1250 | True | 1.12e-05 | **False** |
| `F2` | `smol360 misleading` | `dense` | +21.35 | [+14.91, +27.80] | 8.73e-10 | +20.83 | +8.33 | 8/88/0 | 0.00781 | True | 7.25e-05 | **True** |
| `F2` | `smol360 misleading` | `rq_shuffled` | +23.44 | [+16.64, +30.24] | 5.18e-10 | +24.48 | +8.33 | 8/88/0 | 0.00781 | True | 7.25e-05 | **True** |
| `F2` | `smol360 misleading` | `rq_r1` | +9.38 | [+4.95, +13.80] | 7.25e-05 | +8.85 | +1.04 | 1/95/0 | 1.0000 | True | 7.25e-05 | **True** |
| `F3_sup` | `qwen05 misleading` | `dense` | +23.96 | [+17.47, +30.45] | 1.79e-10 | +25.52 | +17.71 | 17/79/0 | 1.53e-05 | True | 5.37e-10 | **True** |
| `F3_sup` | `qwen05 misleading` | `rq_shuffled` | +36.46 | [+28.32, +44.60] | 2.44e-13 | +40.10 | +18.75 | 19/76/1 | 4.01e-05 | True | 5.37e-10 | **True** |

#### Family 4 — Mechanism Decomposition (`12` Two-Sided Tests, Joint Holm; Pass requires `gate_pass`, `|Δ_ind_traj| ≥ 5.0 pp`, `Holm p < 0.05`)

| Model | Condition | Mechanism | Contrast | Δ Ind (pp) | Ind 95% CI | Raw p | Holm p | Δ CF (pp) | CF W/T/L | Pass |
|---|---|---|---|---:|---|---:|---:|---:|---:|---|
| `qwen05` | `multi_rev` | Activity pacing | `P` vs `rq_fixed35` | **−6.25** | [−10.17, −2.33] | 0.00316 | **0.0221** | −2.34 | 1/123/4 | **True** *(rev)* |
| `qwen05` | `misleading` | Activity pacing | `P` vs `rq_fixed35` | **+6.25** | [+2.62, +9.88] | 9.77e-04 | **0.00879** | +5.21 | 5/91/0 | **True** |
| `smol360` | `misleading` | Activity pacing | `P` vs `rq_fixed35` | **+12.50** | [+7.91, +17.09] | 2.38e-07 | **2.86e-06** | +6.25 | 6/90/0 | **True** |
| `qwen05` | `multi_rev` | Persistent memory | `P` vs `rq_last1` | −4.69 | [−9.60, +0.23] | 0.0885 | 0.5308 | −6.25 | 0/120/8 | False |
| `qwen05` | `misleading` | Persistent memory | `P` vs `rq_last1` | **+7.81** | [+3.38, +12.24] | 8.54e-04 | **0.00854** | +3.12 | 4/91/1 | **True** |
| `smol360` | `misleading` | Persistent memory | `P` vs `rq_last1` | **+14.06** | [+8.89, +19.23] | 3.87e-07 | **4.26e-06** | +6.25 | 6/90/0 | **True** |
| `qwen05` | `multi_rev` | Phase-2 plasticity | `rq_apraw_hyst` vs `P` | **+7.03** | [+2.86, +11.20] | 0.00146 | **0.0117** | +4.69 | 7/120/1 | **True** |
| `qwen05` | `misleading` | Phase-2 plasticity | `rq_apraw_hyst` vs `P` | +0.52 | [−2.19, +3.23] | 1.0000 | 1.0000 | +2.08 | 2/94/0 | False |
| `smol360` | `misleading` | Phase-2 plasticity | `rq_apraw_hyst` vs `P` | −0.52 | [−2.30, +1.25] | 1.0000 | 1.0000 | +0.00 | 0/96/0 | False |
| `qwen05` | `multi_rev` | Bundled log+slope | `rq_aplog_b4` vs `P` | +3.52 | [−0.72, +7.75] | 0.1504 | 0.7522 | +3.12 | 4/124/0 | False |
| `qwen05` | `misleading` | Bundled log+slope | `rq_aplog_b4` vs `P` | −0.52 | [−1.54, +0.50] | 1.0000 | 1.0000 | +0.00 | 0/96/0 | False |
| `smol360` | `misleading` | Bundled log+slope | `rq_aplog_b4` vs `P` | −2.08 | [−4.56, +0.40] | 0.2188 | 0.8750 | −1.04 | 0/95/1 | False |

#### Preregistered Descriptive & Probe Contrasts (Outside Holm Families)

| Contrast | Δ Ind (pp) | Ind 95% CI | Raw p (Ind) | Δ Ind Rel (pp) | Δ CF (pp) | CF W/T/L | Raw p (CF) |
|---|---:|---|---:|---:|---:|---:|---:|
| `qwen05 misleading`: `P` vs `rq_r1` | +6.25 | [+2.08, +10.42] | 0.00754 | +4.17 | +7.29 | 7/89/0 | 0.0156 |
| `qwen05 misleading`: `P` vs `v1_frozen_qend` | −5.21 | [−10.92, +0.50] | 0.1103 | −10.42 | +0.00 | 3/90/3 | 1.0000 |
| `qwen05 multi_rev`: `P` vs `rq_r0` | +5.08 | [+0.36, +9.80] | 0.0531 | +11.72 | +2.34 | 4/123/1 | 0.3750 |
| `qwen05 multi_rev`: `P` vs `rq_r1` | −1.95 | [−5.62, +1.72] | 0.4049 | +1.95 | +2.34 | 3/125/0 | 0.2500 |
| `smol360 misleading`: `P` vs `rq_r0` | +11.46 | [+4.89, +18.03] | 0.00132 | +11.98 | +5.21 | 6/89/1 | 0.1250 |
| `smol360 misleading`: `P` vs `v1_living_ema` | +7.81 | [+3.15, +12.48] | 0.00225 | +8.33 | +0.00 | 1/94/1 | 1.0000 |
| `smol360 misleading`: `P` vs `v1_frozen_qend` | −2.08 | [−6.65, +2.49] | 0.5099 | −2.08 | −3.12 | 0/93/3 | 0.2500 |
| `smol360 multi_rev`: `P` vs `dense` | −4.69 | [−9.82, +0.44] | 0.2500 | −4.69 | +0.00 | 0/32/0 | 1.0000 |
| `qwen05 wording_probe`: `P` vs `dense` | +7.81 | [−3.06, +18.69] | 0.2668 | +9.38 | +0.00 | 0/32/0 | 1.0000 |
| `qwen05 wording_probe`: `P` vs `rq_shuffled` | +10.94 | [−2.79, +24.67] | 0.1907 | +10.94 | −3.12 | 0/31/1 | 1.0000 |
| `qwen05 status_switch`: `P` vs `dense` | +1.56 | [−8.74, +11.87] | 1.0000 | +1.56 | +6.25 | 2/30/0 | 0.5000 |
| `qwen05 status_switch`: `P` vs `rq_shuffled` | +10.94 | [−1.30, +23.17] | 0.1465 | +17.19 | +6.25 | 2/30/0 | 0.5000 |

---

### Direct Per-Token Trace Diagnostics & Post-Hoc Observations

Recomputed directly from recorded `listen_traces`, `focus`, `gen_trace`, and `gen_summary` in [evidence/qwen05.json](evidence/qwen05.json) and [evidence/smol360.json](evidence/smol360.json) (outside preregistered confirmatory gates):

1. **Order-0 vs. Order-1 asymmetry explains `F1`'s counterfactual bottleneck (`qwen05 multi_rev`):**
   * `dense` solved `26/128` Order-0 (add-first) histories and **`0/128`** Order-1 (multiply-first) histories (`causal_oracle_16`: `83/128` O0, `18/128` O1).
   * Primary `P` solved `75/128` O0 (`90%` of oracle) but only `7/128` O1 (`fmt = 17/128`) despite `qLat = 104/128 (81.2%)` on O1, alongside a pooled-order mean distractor suppression of `dL = −1.863` (vs. `−2.773` oracle, `−2.208` `rq_last1`, `−2.242` `rq_apraw_hyst`).
2. **Direct trace breakdown of Phase-2 living hysteresis (`rq_apraw_hyst` vs. `P`, preregistered F4 win `+7.03 pp`, `Holm p = 0.0117`):**
   * Out of `21` `qwen05 multi_rev` histories won by `rq_apraw_hyst` over frozen `P`, **`17/21`** were already locked onto the target at `qEnd` and stayed locked while Phase-2 hysteresis deepened mean distractor suppression from **`dL = −1.872` to `−2.351`** (and `4/21` recovered missed locks during generation, giving `−1.831 → −2.322` across all `21` wins; `13` gained vs. `9` lost overall; `switch_count = 0.227`), raising strict accuracy to `100/256 (39.1%)` (`O0 = 89/128`, `O1 = 11/128`, `CF = 10/128 = 7.8%`, `fmt = 55.1%`).
   * *Post-hoc descriptive comparisons (strictly non-confirmatory — `rq_apraw_hyst` was NOT the preregistered primary arm):* on `qwen05 multi_rev`, `rq_apraw_hyst` tracked `causal_oracle_16` (`101/256 = 39.5%`, `Δ = −0.39 pp`, `p = 1.0`) and exceeded `dense` (`+28.91 pp`, CF `+7.81 pp`, `10/118/0`, `p = 0.00195`), `v1_living_ema` (`+23.44 pp`, CF `+1.56 pp`, `2/126/0`), and `v1_frozen_qend` (`+32.03 pp`, CF `+7.81 pp`). On `smol360 misleading`, hysteresis cut generation-time switching `4×` vs. `v1_living_ema` (`0.224` vs. `0.922`, holding `24.0%` vs. `P`'s `24.5%`). On `qwen05 misleading`, hysteresis held `41.7%` accuracy (`21/96` CF) while still losing `29` locks (gaining `14`) with `switch_count = 0.375` (slightly above `v1_living_ema`'s `0.339`).
3. **Direct listen-trace breakdown of the activity-pacing tradeoff:**
   * **`smol360 misleading`:** Tail tokens `(-6..-1)` are `'<|im_end|>'`, `'\n'`, `'<|im_start|>'`, `'ass'`, `'istant'`, `'\n'`. Under `q3_apraw`, the across-history mean `rho` dropped to `0.00–0.01` across `t-4..t-2`, holding `K-hit = 100.0%` (`192/192`) through `t-1` (mean `rho = 0.30`). Under `rq_fixed35` (`rho ≡ 0.35`), quiet-token decay dropped `K-hit` from `97.9%` (`t-2`) to `49.5%` (`t-1`), costing `−12.50 pp`.
   * **`qwen05 multi_rev`:** Tail tokens `(-6..-1)` are `'.'`, `'<|im_end|>'`, `'\n'`, `'<|im_start|>'`, `'assistant'`, `'\n'`. Across the early question window (indices `[1:7]`, i.e., `6` steps per history × `256` histories = `1,536` steps), `cb_top == 0` fired in `28.9%` of steps (`444/1536`), while the `(approved)` signal arrived primarily at `(-2, 'assistant')` (`cb-hit = 50.4%`) and `(-1, '\n')` (`cb-hit = 84.4%`). Fixed `rho = 0.35` cleared early slot-0 overhang before `t-2` (`K-hit = 90.2%`, `ind = 38.3%`), whereas `q3_apraw` kept more overhang (`K-hit = 80.1%`, `ind = 32.0%`).
   * **`qwen05 misleading` (why `P` missed noninferiority):** `q3_apraw` reached `K-hit = 98.4%` at `(-6, '.')`, then dropped from `93.8%` (`t-3`) to `79.7%` (`t-2`, `'assistant'`) and `79.2%` (`t-1`), with `32/40` final misses falling onto the immediately preceding slot (`22` `slot 2 → 1` and `10` `slot 5 → 4`, plus pair 44's two histories going `5 → 3`), whereas slower broader-band `v1_mid_shared` stayed at `97.9%`.

---

### Honest Compute, Latency & Memory Accounting

All confirmatory passes ran on Apple Silicon MPS (`macOS-15.6.1-arm64`, Python `3.11.7`, `torch 2.15.0`, `transformers 5.26.0`) in `torch.float32` (`batch_size = 16`, `q_len`-grouped batching, greedy decode `GEN_TOKENS = 44` stopping early on any EOS in tokenizer/`model.config`/`model.generation_config`). Persistent controller state uses one FP32 `(L_band, H, B)` baseline tensor (`Q3`: `6 × 14 × 6 × 4 = 2,016` B on `qwen05`; `8 × 15 × 6 × 4 = 2,880` B on `smol360`) plus 6 coupling floats. **Systems caveat:** `living_mid` runs eager attention with materialized pre-bias softmax reads rather than fused SDPA/FlashAttention; wall times below compare `P` (including its `~11–16`-token `rq` replay pass) against eager `dense` (spanning **`−0.55%` to `+35.47%`** across all conditions and both passes, including thermal variance) and claim no speedup over fused production kernels.

| Model | Pass 1 (`-B`) Total (s) | Pass 2 (`-B -O`) Total (s) | `misleading` Eager `dense` P1/P2 (s) | `misleading` `P` P1/P2 (s) | `misleading` `rq_apraw_hyst` P1/P2 (s) | `multi_rev` Eager `dense` P1/P2 (s) | `multi_rev` `P` P1/P2 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen05` | 2,174.9 | 1,470.6 | 54.9 / 42.4 | 71.5 / 47.1 | 71.2 / 48.2 | 79.1 / 53.6 | 83.4 / 62.7 |
| `smol360` | 1,023.6 | 741.8 | 59.1 / 39.0 | 73.6 / 47.6 | 53.7 / 47.6 | 16.5 / 15.1 | 19.3 / 18.4 |

*(Complete per-arm timings are stored outside deterministic receipts in [evidence/timing.json](evidence/timing.json) and [evidence/timing_pass2.json](evidence/timing_pass2.json).)*

---

### Provenance, Independent Adversarial Audit & Byte-Exact Replay

* **Pre-run locked commit:** `b5357c4d3679b5e72ae90dacccbab968db6c22c8` (clean local branch `research/living-attention-reasoning-v2`, signed off `0 P0, 0 P1` after 2 bounded pre-run cold-start adversarial review rounds by `gpt-6.3-astra`).
* **Pre-run source bundle SHA-256 (`git archive --format=tar b5357c4d3679b5e72ae90dacccbab968db6c22c8 living_attention_reasoning_v2`):** `f286895e501fe006b90379be29eec5710ff1609197b6cb3deec613e176902ec2`.
* **Confirmatory panel SHA-256 (`CONF_SEED = 20261221`):** `ca38e5ed4e7eec287b908c9c55a6e0e0c2ed4ae8bc679400ff196fe1e687ad13`.
* **Model manifests verified inside `run.py` before inference:** `qwen05` (`5` files verified against [donors/models.json](../donors/models.json)), `smol360` (`4` files verified against [bridge/MODELS.sha256](../bridge/MODELS.sha256)).
* **Cold-start post-run audit (`gpt-6.3-astra`):** Independently verified the lock commit, pre-run bundle digest, zero diff across all 6 locked files, all 6 evidence sidecars, all 9 local model-checkpoint hashes, all `13,223,536` byte-identical replay bytes across `-B` and `-B -O`, all `1,344` prompt layouts, all `9,472` generated answers, `0/256` clean token mismatches, `3,712` listen traces, `54,597` live generation steps, all ceiling gates, safety guards, primary families, all `24` mechanism/descriptive contrasts, all `10` retirement triggers, and pure-stdlib offline reproduction of `evidence/summary.json`. The post-run audit uncovered **`P0-1`** (3-name overlap `{Cedar, Delta, Ember}` with v1's `DEV_CASE_NAMES` — disclosed above as Protocol Deviation `PD-1` with locked files untouched) plus `8 P1` and `3 P2` documentation/reproduction corrections, all resolved here and in [REPLAY.md](REPLAY.md).
* **Bit-exact `-B` vs. `-B -O` deterministic replay (`13,223,536` raw bytes, 100% identical):**
  * [evidence/qwen05.json](evidence/qwen05.json) — `e087b3ac1d02445b790268904e43e410bcf1c61883dedd0cf350e60294bc9def` (`8,728,559` B)
  * [evidence/smol360.json](evidence/smol360.json) — `b198dd9a759cc86c9c8a27ed493ba14602f3fd5786dae25ac4cee7e8e68d31e9` (`4,494,977` B)
  * [evidence/summary.json](evidence/summary.json) — `f6de567bc83b2c188df78e1f54dbd981bac3d86158f49dab43ea67c59ef971e6` (identical under pure-stdlib `python3 -B` and `python3 -B -O`)
  * [evidence/replay.json](evidence/replay.json) — `a14a4c60afb77298f6368c0dd27bda0ebb8d3d12951c5dedb2aa5bb9a3c81fe0`
  * [evidence/timing.json](evidence/timing.json) — `877f59bac0ca064667e85bdff17b3d93ba14b5167c1d16ed4aef31ca72dbc839` (Pass 1 `-B`, `python_optimize: 0`)
  * [evidence/timing_pass2.json](evidence/timing_pass2.json) — `3058cdbe2a2c0c3e15199244aa4df07c0bf04ee21b63954a702a5306f73cc9e8` (Pass 2 `-B -O`, `python_optimize: 1`)
