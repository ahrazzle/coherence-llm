# Two-Phase Read-Then-Focus Living Attention Suppression (v2) — Preregistered Protocol

**Status:** `HYPOTHESIS` (pre-run lock prior to confirmatory inference)
**Evidence Tier (post-run target):** `PRELIMINARY / EXPLORATORY` (locked confirmatory study with deterministic replay, direct per-token trace receipts, and independent adversarial audit)

---

## 1. Scientific Question, Mechanistic Diagnosis & Living-Lattice Framing

Our completed v1 confirmatory study (`living_attention_reasoning/`, commit `9f8ddb1`) established that blind mid-layer living attention suppression rescued multi-step reasoning on named distraction (`misleading`) across both frozen models (`Qwen2.5-0.5B` and `SmolLM2-360M`), while failing its harder shared-name revision gate (`multi_rev`, `2/6` contrasts; retired) and trailing question-end freezing on `SmolLM2-360M` named distraction (`30.7%` vs. `18.2%`).

Subsequent development-only per-token microscope runs (`seed = 202`, strictly disjoint from confirmatory seeds) identified three specific mechanisms behind those v1 limits:
1. **Shared-name induction dominance & depth localization:** On `multi_rev`, repeated case-name tokens triggered a large first-occurrence excess spike onto slot `0` in lower-middle layers (`Q1/Q2`), burying the smaller turn-boundary semantic signal in upper-middle layers (`Q3 = [L//2, 3L//4)`), while online mid-question suppression blinded non-zero slots before the question finished.
2. **Empty-token decay vs. activity-paced relaxation:** Fixed rapid decay across chat-template tokens eroded `SmolLM2-360M`'s name peak before generation, whereas **activity-paced relaxation** ($\rho_t = 0.70\,m_t^2 / (m_t^2 + c_0^2)$ with $m_t = \max_b c_b(t)$, $c_0 = 0.005$) leaves empty template tokens nearly static while letting genuine late semantic cues overwrite earlier shared-name broadcasts.
3. **Question-conditioned two-pass focusing (`Read-Then-Focus`, `rq`):** Delaying suppression until after the question finishes without replaying the question suffix leaves token `0` unsuppressed (`r0`) or leaves the question-suffix KV states distractor-contaminated (`r1`). Rewinding **only** the short question suffix (`~12–16` tokens via `DynamicCache.crop(-(max_in - pre_cut))`, keeping the `~300`-token premise KV cache `100%` untouched) and replaying those question tokens under the blind Phase-1 suppression field aligns the blind intervention window with the matched soft oracle (`causal_oracle_16`).

### Explicit Epistemic & Substrate Boundary
* **Question-conditioned two-pass inference (explicit lookahead disclosure):** The primary controller `P` (`rq_q3_apraw`) has **full-question lookahead** during its second pass over the short question suffix. It remains strictly blind to answers, future generated tokens, and ground-truth labels, with zero weight edits (`dW/dt = 0`), zero backpropagation, zero KV quantization, and unchanged RoPE `position_ids` — but it relinquishes v1's strict single-pass online commitment constraint.
* **Living-lattice dynamics (`dK/dt ≠ 0` vs. `dK/dt = 0`):**
  - **Phase 1 (Listen, `δ ≡ 0`):** Active adaptive coupling updates (`dK/dt ≠ 0`) accumulate upper-middle-layer (`Q3`) attention excess across the untouched question tokens.
  - **Phase 2 (Focus & Solve):** Primary `P` executes with **frozen** committed couplings (`dK/dt = 0` during focus replay and generation) so arithmetic output digits cannot de-lock focus. Continuous generation-time plasticity (`dK/dt ≠ 0` during Phase 2) is tested explicitly by the matched **`rq_apraw_hyst`** arm and earns credit **only** if it beats frozen `P` under Family 4 Holm control.
  - **Explicit scale disclosure:** In `P`, linear injection is $(10.0 / c_0)\,c_b = 2000\,c_b$ (compared to v1's entropy-gated $400\,g_t\,c_b$), paired with activity-paced relaxation $\rho_t \in [0, 0.70]$; `rq_fixed35` matches the exact `2000 * c_b` injection and `β = 2.0` suppression to isolate activity pacing cleanly.

---

## 2. Models, Hardware & Deterministic Execution Contract

* **Primary checkpoints (identical to v1, verified by SHA-256 manifest before inference):**
  - `qwen05`: `Qwen/Qwen2.5-0.5B-Instruct` (`L = 24`, `Q3 = [12, 18)`, v1 `Mid = [6, 18)`), verified against `donors/models.json`.
  - `smol360`: `HuggingFaceTB/SmolLM2-360M-Instruct` (`L = 32`, `Q3 = [16, 24)`, v1 `Mid = [8, 24)`), verified against `bridge/MODELS.sha256`.
* **Zero per-model hyperparameter tuning:** All shared controller constants (`c0 = 0.005`, `rmax = 0.70`, `inject_scale = 2000.0`, `cap = log(16)`, `eps_rel = 0.05`, `eps_abs = 0.02`, `active_thresh = 0.05`, `base_ema_keep = 0.98`, `Q3 = [L//2, 3L//4)`) and every per-arm frozen `ArmConfig` field (`band`, `listen_mode`, `replay_mode`, `gen_mode`, `beta`, `shuffled`, `suppress_in_listen`; zero implicit string-based parameter overrides) are identical across both checkpoints.
* **Precision & determinism:** Full IEEE `float32` on Apple Silicon MPS (`--device mps`, fallback `--device cpu`), greedy decoding (`do_sample = False`, `GEN_TOKENS = 44`, stopping early on any EOS token in the union of tokenizer, `model.config`, and `model.generation_config` with zero post-EOS controller updates), `q_len`-grouped batching (`1 <= batch_size <= 16`), and restored panel ordering in every receipt.
* **Startup parity & zero-bias replay guard:** Before any confirmatory inference, `run.py` hard-asserts on a development-seed history (`DEV_PARITY_SEED = 202`) that:
  1. Registered `living_mid` attention (`delta == 0`) matches stock HuggingFace `eager` attention token-for-token; AND
  2. Zero-bias `rq` cache crop + question-suffix replay (`rq_zero_check`, `delta ≡ 0`) reproduces `dense` generated token IDs **bit-for-bit identically** (closing the objection that `DynamicCache.crop` or double-passing the question introduces numerical drift).
* **Replay verification:** Confirmatory runs execute both models (`qwen05` and `smol360`) in a single invocation from a clean locked Git commit on branch `research/living-attention-reasoning-v2` under both `python3 -B` (`python_optimize == 0`) and `python3 -B -O` (`python_optimize >= 1`) into distinct fresh directories; `score.py --replay` verifies distinct directories, full two-model coverage in both `timing.json` files, one unoptimized (`0`) and one optimized (`>= 1`) mode, and `100%` byte-exact raw receipt equality (`replay_verified_byte_exact: true`).

---

## 3. Fresh Disjoint Confirmatory Panel (`CONF_SEED = 20261221`)

Strictly disjoint from all historical development seeds (`101`, `202`, `777`), v1 candidate/confirmatory seeds (`20261219`, `20261220`), and prior radar seeds (`20261217`, `20261218`):
* **12 fresh Case names** (`Alder`, `Amber`, `Cedar`, `Delta`, `Ember`, `Fossil`, `Granite`, `Ivory`, `Juniper`, `Kestrel`, `Laurel`, `Marble`) and **8 fresh neutral notes** with zero overlap against all pre-v2 historical vocabularies (v1 `Beryl..Slate`, prior dev `Alpha..Haven`, and all pre-v2 neutral notes). *(Disclosure: v2's own exploratory 2-pair harness dry run and startup parity guard reuse `panel.py`'s vocabulary on `seed = 202` strictly to exercise tokenization/replay plumbing, with zero target-tuple overlap against the untouched confirmatory panel `CONF_SEED = 20261221`.)*
* **Explicit historical arithmetic tuple exclusion:** `build_panel()` reconstructs historical `(x, a, b, k)` target tuples from dev (`101`, `202`) and v1 (`20261220`) and rejects any collision.
* **Balanced 3-pair starting-value anti-shortcut layout:** Every 6-block stress condition uses `{x0, x0}, {x1, x1}, {x2, x2}` shuffled uniformly across slots `0..5`.
* **Counterfactual status-switch symmetry:** In `multi_rev`, the `(cancelled)` block also flips operation order cleanly between Order 0 and Order 1 (`order` vs `1 - order`) and satisfies the exact same zero-answer-leak filter, so `status_switch_probe` reuses **byte-identical** premise blocks from `multi_rev` pairs `0..31` while forming a genuine noncommuting counterfactual pair on a different target block (`order` preserves the parent pairing key `0`/`1`, while `target_order` records the cancelled block's actual arithmetic order).

### Selective Confirmatory Matrix (`9,472` Trajectories Total per Pass)
| Condition | `qwen05` Pairs (`Arms`) | `smol360` Pairs (`Arms`) | Purpose |
|---|---:|---:|---|
| `clean` | `64` (`2`: `dense`, `P`) | `64` (`2`: `dense`, `P`) | Exact token-ID identity safety check |
| `neutral_pad` | `64` (`3`: `dense`, `causal_oracle_16`, `P`) | `64` (`3`: `dense`, `causal_oracle_16`, `P`) | Benign clutter safety guard |
| `misleading` | `96` (`11`: `dense`, `causal_oracle_16`, `v1_living_ema`, `v1_frozen_qend`, `P`, `rq_shuffled`, `rq_r1`, `rq_fixed35`, `rq_last1`, `rq_apraw_hyst`, `rq_aplog_b4`) | `96` (`12`: same + `rq_r0`) | Cross-model retention (F3), Smol replay recovery (F2), mechanism ablations (F4) |
| `multi_rev` | `128` (`12`: all `11` + `rq_r0`) | `32` (`4`: `dense`, `causal_oracle_16`, `v1_living_ema`, `P`) | Primary shared-name recovery (F1) + mechanism ablations (F4); Smol descriptive |
| `wording_probe` | `32` (`3`: `dense`, `P`, `rq_shuffled`) | — | Descriptive phrasing sensitivity (*"For Case X, compute the valid revision."*) on unchanged `multi_rev` pairs `0..31` |
| `status_switch_probe` | `32` (`4`: `dense`, `causal_oracle_16`, `P`, `rq_shuffled`) | — | Descriptive query-conditioned switching (*"Compute the cancelled Case X."*) on unchanged `multi_rev` pairs `0..31` (note: shares `"cancelled"` lexically; tests non-hardwired switching off `(approved)`, not zero-overlap negative-tag disambiguation) |

*(On `multi_rev`, `panel.py` and `test_suite.py` assert that all 6 blocks share identical `lex_scores`, so static token-overlap `lexical_cap16` produces `delta ≡ 0` identically to `dense` without burning a duplicate pass.)*

---

## 4. Exact Locked Two-Phase Controller Laws (`controller.py`)

Let premise blocks occupy disjoint token spans $B_0, \dots, B_{N-1}$ strictly before `prefill_end` (excluding the first 4 sink tokens). Prefill of `[:prefill_end]` runs untouched (`CTRL.active = False`).

### Observation & Suppression Primitives (All Layers Receive Committed Bias)
* Inside the arm's observation band (`Q3 = [L//2, 3L//4)` for v2 arms; `Mid = [L//4, 3L//4)` for v1 comparators), extract true **pre-bias** max-token softmax mass $m_{\ell,h,b}(t) = \max_{j \in B_b} A_{\text{pre}}^{(\ell,h)}(t, j)$.
* Causal baseline subtraction: initialize $\bar{m}(t_0) = m(t_0)$; for $t > t_0$:
  $$e_b(t) = \operatorname{mean}_{\ell \in \text{band},\, h} \max(0, m_{\ell,h,b}(t) - \bar{m}_{\ell,h,b}(t)), \qquad \bar{m}(t+1) = 0.98\,\bar{m}(t) + 0.02\,m(t), \qquad c_b(t) = \max(0, e_b(t) - \min_j e_j(t)).$$
* Lateral suppression readout (applied across **all** transformer layers $0 \dots L-1$ strictly to premise blocks): when `max(K) >= 0.05`,
  $$\delta_b = \operatorname{clip}\!\left(\beta \log \frac{K_b + \epsilon}{\max_j K_j + \epsilon},\; -\log 16,\; 0\right), \qquad \epsilon = 0.05 \max_j K_j + 0.02.$$

### Arm Specifications (Explicit `ArmConfig`)
1. **`P` (`rq_q3_apraw`, Sole Primary):** `Q3`, Phase 1 untouched (`δ ≡ 0`), $m_t = \max_b c_b(t)$, $a_t = m_t^2 / (m_t^2 + 0.005^2)$, $\rho_t = 0.70\,a_t$, $K_b(t+1) = \operatorname{clip}((1 - \rho_t) K_b(t) + 2000\,c_b(t),\; 0,\; 100)$. Phase 2 crops KV cache to `pre_cut`, replays `[pre_cut .. max_in - 1]` with frozen $\delta(K_{\text{qend}})$ ($\beta = 2.0$), and holds $\delta$ frozen through greedy generation (`dK/dt = 0` in Phase 2).
2. **`rq_shuffled`:** Identical Phase 1 to `P`, then applies a pair-shared non-identity derangement `perm(pair_id)` to $\delta(K_{\text{qend}})$ before Phase-2 `rq` replay and frozen generation.
3. **`rq_r1` / `rq_r0`:** Identical to `P` (`β = 2.0` explicitly) except Phase-2 replay is 1-token turn-boundary crop (`past.crop(-1)`) for `rq_r1`, or zero replay (bias starts at generated token 1) for `rq_r0`.
4. **`rq_fixed35`:** Identical to `P` (`2000 * c_b`, `rq`, `β = 2.0`, frozen Phase 2) with fixed $\rho_t \equiv 0.35$.
5. **`rq_last1`:** Identical to `P` (`rq`, `β = 2.0`, frozen Phase 2) using zero persistent memory: $K_b = \operatorname{clip}(2000\,c_b(t_{\text{last}}),\; 0,\; 100)$.
6. **`rq_apraw_hyst`:** Identical to `P` through Phase 1 + `rq` replay (`β = 2.0`), then active Phase-2 living hysteresis (`dK/dt ≠ 0` during generation): letting $\text{margin}_t = 0$ when $K_{(1)} < 0.05$, else $\operatorname{clip}((K_{(1)} - K_{(2)}) / (K_{(1)} + 10^{-6}), 0, 1)$, and $\omega_t = (1 - \text{margin}_t)^3$, updates $K_b(t+1) = \operatorname{clip}((1 - 0.05\,\omega_t\,a_t) K_b(t) + 300\,\omega_t\,c_b(t),\; 0,\; 100)$ on each active pre-EOS generated token.
7. **`rq_aplog_b4` (Bundled Secondary Comparator):** Identical to `P` except Phase 1 uses Weber–Fechner logarithmic injection $10.0\,\log(1 + c_b / 0.005)$ and suppression uses $\beta = 4.0$ (bundled encoding+slope comparator; cannot isolate log encoding alone).
8. **`v1_living_ema` & `v1_frozen_qend`:** Exact v1 controllers (`Mid = [L//4, 3L//4)`, online mid-question bias, `rho_base = 0.03`, `gain = 400`, `gate = max(0.01, h^3)`, `β = 2.0`).

### Compact Direct Per-Token Traces
Every raw receipt stores a schema dictionary plus:
* Shared Phase-1 `Q3` listening traces (stored once per history and referenced by `P`, `rq_shuffled`, `rq_r1`, `rq_r0`, `rq_apraw_hyst`) and per-arm listen traces for distinct Phase-1 trajectories (`v1_living_ema`, `rq_fixed35`, `rq_aplog_b4`): question `tok_ids`, 6-element `c_b`, `cb_top` (`-1` zero, `-2` tie), `k_top`, `k_margin`, `rho`, and `gate` where applicable.
* Per-history focus record: `replay_start`, `replay_len`, `k_qend`, `delta_qend`, `latent_qend_top`, `applied_qend_top`, `first_gen_id`.
* Active pre-EOS generation trace & summary: `gen_steps_active` counts consumed pre-EOS generated tokens fed back into the model (so a horizon-truncated 44-token decode samples `first_gen_id` from `qEnd`/replay logits and consumes `43` generated tokens at steps `0..42`; an immediate-EOS output has `0` steps). For live Phase-2 arms (`v1_living_ema`, `rq_apraw_hyst`), `gen_trace` records per-consumed-step `k_top`, `k_margin`, **post-update** commitment biases `dT`, `dL` (applied at the next decode step), and `abs_dk`. Across all arms, `gen_summary` reports `gen_steps_active`, `first_lock_step`, `first_loss_step`, `recovery_count`, `switch_count`, separate generation-only vs. whole-sequence movement and clipping (`gen_mean_abs_dk`, `gen_clip_count`, `total_mean_abs_dk`, `total_clip_count` — where frozen Phase-2 arms like `P` report `gen_mean_abs_dk = 0` and `gen_clip_count = 0`), and end-of-sequence `end_latent_top`, `end_applied_top`, `end_target_delta`, `end_loser_delta`.

---

## 5. Preregistered Statistical Analysis, Conjunctive Families & Retirement Triggers

All tests respect **pair-level clustering**:
* **Primary endpoint (`ind_traj`) & fairness guard (`ind_relax`):** Exact deterministic two-sided pair-clustered sign-flip permutation test on pair totals $D_p \in \{-2, -1, 0, +1, +2\}$ (exact integer DP) + paired Wald 95% CI on $D_p / 2$.
* **Counterfactual directional guard (`cf_traj`, `cf_relax`):** Exact two-sided McNemar test + paired Wald 95% CI. Because `128` pairs have low statistical power for sparse CF discordance (`~11–21%` nominal power under dev rates), `cf_traj` serves as a directional guard (`Δ_cf_traj > 0.0 pp`) with separate McNemar reporting; CF superiority is withheld unless independently significant.

### Prerequisite Interference-Ceiling Gate
Per `(model, condition)`: `dense(clean) - dense(cond) >= 10.0 pp` `ind_traj` (both full-panel and matched-pair drop over `pairs 0..min(N_clean, N_cond)-1` reported — `64` pairs on `misleading` & `qwen05 multi_rev`, `32` pairs on `smol360 multi_rev`) AND `causal_oracle_16 - dense(cond) >= 8.0 pp` `ind_traj`.

### Three Primary Conjunctive Families (`F1`, `F2`, `F3_sup`) — Joint 3-Family Holm at `α = 0.05`
For each conjunctive family $F_k$, compute each required component contrast's effect sizes and exact two-sided `raw_p_ind_traj`, define the conjunctive family p-value $p_{F_k} = \max_{c \in F_k} p_{\text{raw}}(c)$ (with `1.0` if any contrast has non-positive direction, $\Delta_{\text{ind\_traj}} \le 0$), and Holm-adjust `[p_F1, p_F2, p_F3_sup]` jointly at `α = 0.05`. A primary family passes iff its cell `gate_pass == true`, its Holm-adjusted family p-value `< 0.05`, AND **every** required component contrast satisfies `Δ_ind_traj >= +8.0 pp`, `Δ_ind_relax >= +5.0 pp`, and `Δ_cf_traj > 0.0 pp`:
1. **`F1` — `Qwen05 multi_rev` Shared-Name Recovery (`128` pairs, 4 components):** `P` beats `{dense, rq_shuffled, v1_living_ema, v1_frozen_qend}` (plus asserted `lexical_cap16 ≡ dense`).
2. **`F2` — `Smol360 misleading` Full-Replay Recovery (`96` pairs, 3 components):** `P` beats `{dense, rq_shuffled, rq_r1}`. *(Descriptive `P vs v1_living_ema` and `P vs v1_frozen_qend` reported separately; never called an "upgrade" unless `P` beats BOTH.)*
3. **`F3_sup` — `Qwen05 misleading` Retention Superiority (`96` pairs, 2 components):** `P` beats `{dense, rq_shuffled}`.
   * **Separate `F3` Noninferiority Test (`P` vs `v1_living_ema` on `qwen05 misleading`):** Passes iff cell `gate_pass == true` AND the one-sided 95% paired lower confidence bound (`Δ_ind_traj - 1.6448536269514722 * SE`) is strictly `> -5.0 pp` (`ind_traj`). A nonsignificant difference alone earns zero noninferiority credit.

### Family 4 — Mechanism Decomposition (`12` Two-Sided Contrasts, Joint Holm at `α = 0.05`)
Across gated cells `{qwen05 multi_rev, qwen05 misleading, smol360 misleading}`, test 4 mechanism pairs (`3` cells × `4` = `12` tests; pass requires cell `gate_pass == true`, `|Δ_ind_traj| >= 5.0 pp`, `Holm p_ind_traj < 0.05`):
* `P` vs `rq_fixed35` (activity-paced relaxation credit)
* `P` vs `rq_last1` (Phase-1 persistent coupling memory credit)
* `rq_apraw_hyst` vs `P` (Phase-2 generation-time plasticity credit)
* `rq_aplog_b4` vs `P` (bundled log-encoding + slope comparison)

### Safety Guards & Mandatory Retirement Triggers (`retirement_criteria` in `summary.json`)
* **`clean_token_identity_pass`:** `gen_ids(P) == gen_ids(dense)` on `128/128` clean histories for both models (`invalidate_clean_token_mismatch = not clean_token_identity_pass`).
* **`neutral_pad_safety_pass`:** `Δ_ind_traj(P - dense) >= -2.0 pp` on both models (`block_broad_safety_claim = not neutral_pad_safety_pass`).
* **`retire_shared_name_recovery`:** `not F1.pass`.
* **`retire_smol_full_replay_advantage`:** `not F2.pass`.
* **`block_cross_model_recovery`:** `not (F2.pass and F3_sup.pass)`.
* **`withhold_qwen_v1_noninferiority`:** `not F3_noninferiority.pass`.
* **`withhold_activity_pacing_credit`:** no positive F4 win for `P > rq_fixed35`.
* **`withhold_persistent_memory_credit`:** no positive F4 win for `P > rq_last1`.
* **`withhold_generation_plasticity_credit`:** no positive F4 win for `rq_apraw_hyst > P`.
* **`restrict_to_original_template`:** `wording_probe` `Δ_ind_traj(P - dense) < +5.0 pp` OR `status_switch_probe` `Δ_ind_traj(P - dense) < +5.0 pp` OR `status_switch_probe` `qHit_target < 0.50`.
* **Runtime honesty:** This research harness uses eager attention with materialized pre-bias softmax reads; no speedup or RAM reduction over fused production SDPA/FlashAttention is claimed.
