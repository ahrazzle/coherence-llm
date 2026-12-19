# Dual-Band Coherence-Capital Living Attention Suppression (v3) — Preregistered Protocol

**Status:** `HYPOTHESIS` (pre-run lock prior to confirmatory inference)
**Evidence Tier (post-run target):** `PRELIMINARY / EXPLORATORY` (locked confirmatory study with verified zero-overlap vocabulary, deterministic `-B` / `-B -O` replay, direct per-token traces, and independent adversarial audit)

---

## 1. Scientific Question, Mechanistic Motivation & Honest Failure Boundary

Our completed v2 confirmatory study (`living_attention_reasoning_v2/`, commit `9214592`) established two sharp findings and three open limitations:
1. Full question-suffix replay (`rq`) rescued `SmolLM2-360M` named distraction over 1-token replay (`+9.38 pp`, `Holm p = 7.25e-05`), and **margin-gated Phase-2 living hysteresis** (`rq_apraw_hyst`, `dK/dt ≠ 0` during generation) beat frozen execution on `Qwen2.5-0.5B multi_rev` (`+7.03 pp`, `Holm p = 0.0117`, reaching `39.1%` vs. `causal_oracle_16` `39.5%`, `10/128` CF) while remaining flat (`±0.52 pp`) on both models' named distraction.
2. However, v2's frozen single-band `Q3` primary (`v2_P`) failed `F1` (`qwen05 multi_rev`) on the `P vs v1_living_ema` CF guard (`4/128` vs. `8/128`), failed `F3` noninferiority on `qwen05 misleading` (`−1.56 pp`, lower bound `−7.20 pp`) because `Q3` alone was vulnerable to a late noisy `'assistant'`/`'\n'` spike (`qLat` dropped `98.4% → 79.2%`), and incurred Protocol Deviation `PD-1` (3-name overlap with v1 `DEV_CASE_NAMES`).

Development-only multi-band diagnostics (`seed = 202`, strictly disjoint from `CONF_SEED = 20261222`) revealed complementary behavior across the two middle-layer sub-bands:
* **`Q2 = [L//4, L//2)` (lower-middle lexical-uniqueness band):** Fires with high amplitude and high winner sharpness (`(c_(1) - c_(2))/c_(1) ≈ 0.87`) when a query token uniquely matches one premise note (`misleading`, explicit `status_switch_probe`), and remains contested/diffuse (`sharp ≈ 0.43–0.58`) when all 6 notes share the same case name (`multi_rev`).
* **`Q3 = [L//2, 3L//4)` (upper-middle semantic/status band):** Resolves `(approved)` at late turn-boundary tokens (`'assistant'`, `'\n'`) on `Qwen2.5-0.5B` and maintains `100%` lock across quiet chat-template tokens on `SmolLM2-360M` under activity-paced relaxation.

**Central v3 hypothesis:** Combining a sharpness-gated `Q2` lexical-uniqueness channel (`K_2`) with v2's unchanged `Q3` activity-paced channel (`K_3`), fused once at question-end (`K = clip(K_2 + K_3, 0, 100)`) for full question-suffix replay (`rq`), followed by v2's unchanged margin-gated Phase-2 living hysteresis observing `Q3` only (`dK/dt ≠ 0` in both Phase 1 and Phase 2), will (a) establish `F1` shared-name recovery on `Qwen2.5-0.5B`, (b) preserve `F2` full-replay recovery on `SmolLM2-360M`, and (c) pass strengthened `F3` retention on `Qwen2.5-0.5B` (superiority over `dense` & `dual_shuffled` AND noninferiority against **both** `v1_living_ema` and `v1_frozen_qend`), while cleanly decomposing the `Q2` channel, Phase-2 living hysteresis, and full question replay in Family 4.

### Explicit Epistemic, Substrate & Failure-Boundary Disclosures
* **Operational scope of `K_2` (no semantic overclaim):** `K_2` is an operational **lexical-uniqueness detector**, not a semantic entity parser. Pre-lock development diagnostics on `DEV_V3` (`seed = 202`) confirmed that deliberately misleading wording containing a unique distractor word (*"Compute the valid Case X, ignoring the cancelled one."*, or `(wrong revision)` colliding with *"valid revision"*) strongly activates `K_2` (`32/32` histories) and hijacks `P3` (`kfH` dropped `31.2% → 6.2%` and `53.1% → 0.0%`, creating high-margin traps that Phase-2 hysteresis cannot undo). We therefore include **`adv_negation_probe`** (*"Compute the valid Case X, ignoring the cancelled one."*) directly in the locked v3 suite to measure this exact failure boundary openly rather than hiding it.
* **Question-conditioned two-pass lookahead:** `P3` and all `rq` / `r1` arms read the full user question untouched in Phase 1 (`δ ≡ 0`), crop **only** the short question suffix (`~11–16` tokens, or `1` token for `dual_r1`) while keeping the entire premise KV cache `[:pre_cut]` `100%` untouched, and replay those tokens under the blind committed bias (`β = 2.0`, unchanged RoPE `position_ids`, `dW/dt = 0`, zero backpropagation, zero KV quantization).
* **Living-lattice dynamics (`dK/dt ≠ 0` in BOTH phases):** Primary `P3` (`dual_hyst`) is actively plastic in Phase 1 (`Q2 + Q3` independent causal updates) AND actively plastic in Phase 2 (`Q3`-only margin-gated living hysteresis during generation). Matched `dual_frozen` and `q3_frozen` provide explicit `dK/dt = 0` Phase-2 controls; `dense` and `causal_oracle_16` provide `dK/dt = 0` static baselines.
* **Runtime honesty:** This research harness uses eager attention with materialized pre-bias softmax reads; no speedup or RAM reduction over fused production SDPA/FlashAttention is claimed.

---

## 2. Models, Verified Zero-Overlap Vocabulary & Deterministic Execution

* **Primary checkpoints (identical to v1/v2, SHA-256 verified before loading):**
  * `qwen05`: `Qwen/Qwen2.5-0.5B-Instruct` (`L = 24`, `Q2 = [6, 12)`, `Q3 = [12, 18)`, `Mid = [6, 18)`), verified against `donors/models.json`.
  * `smol360`: `HuggingFaceTB/SmolLM2-360M-Instruct` (`L = 32`, `Q2 = [8, 16)`, `Q3 = [16, 24)`, `Mid = [8, 24)`), verified against `bridge/MODELS.sha256`.
* **Zero per-model hyperparameter tuning:** All shared controller constants (`c2 = 0.015`, `sh2_pow = 4`, `r2_max = 0.50`, `inj2 = 1500.0`, `c3 = 0.005`, `r3_max = 0.70`, `inj3 = 2000.0`, `hyst_rho = 0.05`, `hyst_inj = 300.0`, `beta = 2.0`, `cap = log(16)`, `eps_rel = 0.05`, `eps_abs = 0.02`, `active_thresh = 0.05`, `base_ema_keep = 0.98`) and all frozen `ArmConfig` fields are identical across both checkpoints.
* **Strict vocabulary & seed isolation (`audit_vocab.py` + lazy `conf_vocab.json`):**
  * Reserved confirmatory seed **`CONF_SEED = 20261222`**, with confirmatory names (`Aspen..Willow`) and 8 neutral notes stored in locked `conf_vocab.json`. Static pre-lock auditing (`audit_vocab.py`) reads `conf_vocab.json` solely for lexical disjointness checks, while `panel.py` loads `conf_vocab.json` into model-facing prompt construction **only** when `mode == "confirmatory"` and `seed == 20261222`.
  * Separate `DEV_V3` vocabulary (`Acorn..Spruce` + 8 distinct dev neutral notes) is used by default for `test_suite.py`, startup parity guards (`DEV_PARITY_SEED = 202`), and all exploratory runs — guaranteeing zero model-facing exposure of `CONF_V3` prior to confirmatory execution.
  * Static pre-lock AST audit (`audit_vocab.py`) verifies zero case-insensitive name overlap, zero note/topic overlap, and zero shared alphabetic body words across all historical v1/v2/dev vocabularies, `DEV_V3`, and `CONF_V3`.
  * Historical arithmetic tuple exclusion reconstructs `544` historical exclusion tuples — covering all actual historical targets (v1 `101`/`202`/`20261220` approved targets and v2 `202`/`20261221` approved & queried cancelled targets) plus conservatively excluded unqueried v2 cancelled variants — and rejects collisions on **both approved and cancelled v3 target tuples**.
* **Precision, startup guards & byte-exact replay:** Full IEEE `float32` on MPS (`--device mps`, fallback `--device cpu`), greedy decoding (`GEN_TOKENS = 44`, stopping early on the EOS union of tokenizer, `model.config`, and `model.generation_config`), `q_len`-grouped batching (`1 <= batch_size <= 16`). Startup guards on `DEV_V3` (`seed = 202`) assert `living_mid` (`delta == 0`) `==` stock HF `eager` AND zero-bias `rq` crop+replay `==` `dense` token-for-token. Confirmatory runs execute both models in one clean-tree invocation under `-B` (`python_optimize == 0`, `dont_write_bytecode >= 1`) and `-B -O` (`python_optimize >= 1`, `dont_write_bytecode >= 1`) into distinct fresh directories; pure-stdlib `score.py --replay` certifies both flags and `100%` byte-exact raw receipt equality (`replay_verified_byte_exact: true`).

---

## 3. Selective Confirmatory Matrix (`8,384` Trajectories per Pass)

10-arm core on all three primary cells: `{dense, causal_oracle_16, v1_living_ema, v1_frozen_qend, P3, dual_shuffled, dual_frozen, q3_hyst, q3_frozen, dual_r1}`.

| Model & Condition | Pairs | Arms | Trajectories | Purpose |
|---|---:|---|---:|---|
| `qwen05 clean` | `64` | `2`: `dense`, `P3` | `256` | Exact token-ID identity safety check (full `rq` replay exercised) |
| `qwen05 neutral_pad` | `64` | `2`: `dense`, `P3` | `256` | Benign clutter safety guard (`≥ −2.0 pp`) |
| `qwen05 misleading` | `96` | `10`-arm core | `1,920` | Strengthened `F3` (superiority + NI vs. both v1) + `F4` |
| `qwen05 multi_rev` | `128` | `10`-arm core | `2,560` | Primary shared-name recovery `F1` + `F4` (`lexical_cap16 ≡ dense`) |
| `qwen05 wording_probe` | `48` | `4`: `dense`, `causal_oracle_16`, `P3`, `q3_hyst` | `384` | Phrasing sensitivity (*"For Case X, compute the valid revision."*) on unchanged `multi_rev` pairs `0..47` |
| `qwen05 status_switch_probe` | `48` | `4`: `dense`, `causal_oracle_16`, `P3`, `q3_hyst` | `384` | Lexical status-switch test (*"Compute the cancelled Case X."*) on unchanged `multi_rev` pairs `0..47` (`lexical_cap16 ≡ causal_oracle_16`) |
| `qwen05 adv_negation_probe` | `32` | `3`: `dense`, `P3`, `q3_hyst` | `192` | Explicit `K2` failure-boundary probe (*"Compute the valid Case X, ignoring the cancelled one."*) on unchanged `multi_rev` pairs `0..31` |
| `smol360 clean` | `64` | `2`: `dense`, `P3` | `256` | Exact token-ID identity safety check (full `rq` replay exercised) |
| `smol360 neutral_pad` | `64` | `2`: `dense`, `P3` | `256` | Benign clutter safety guard (`≥ −2.0 pp`) |
| `smol360 misleading` | `96` | `10`-arm core | `1,920` | `F2` full-replay recovery + cross-model replication + `F4` |
| **Total** | | | **`8,384`** | *(Smol shared-name recovery remains explicitly outside scope)* |

---

## 4. Exact Locked Dual-Band Controller Laws (`controller.py`)

Premise blocks occupy disjoint spans $B_0, \dots, B_{N-1}$ strictly before `prefill_end` (excluding the first 4 sink tokens). Prefill `[:pre_cut]` runs untouched (`CTRL.active = False`).

### Independent Causal Observation Bands & Lateral Readout
* Extract true **pre-bias** max-token softmax mass $m_{\ell,h,b}(t) = \max_{j \in B_b} A_{\text{pre}}^{(\ell,h)}(t, j)$.
* Maintain **independent** slow causal baselines $\bar{m}^{(2)}(t)$ on `Q2 = [L//4, L//2)` and $\bar{m}^{(3)}(t)$ on `Q3 = [L//2, 3L//4)` (and $\bar{m}^{(\text{mid})}$ on `Mid = [L//4, 3L//4)` for v1 comparators), initialized on question token $t_0$ and updated via $0.98\,\bar{m} + 0.02\,m$ for $t > t_0$ during Phase 1 (and $\bar{m}^{(3)}$ only during live Phase-2 generation; **never** during `focus_q` replay):
  $$e_b^{(k)}(t) = \operatorname{mean}_{\ell \in \text{band}_k,\, h} \max(0, m_{\ell,h,b}(t) - \bar{m}_{\ell,h,b}^{(k)}(t)), \qquad c_b^{(k)}(t) = \max(0, e_b^{(k)}(t) - \min_j e_j^{(k)}(t)).$$
* Lateral suppression readout (applied across **all** layers $0 \dots L-1$ strictly to premise blocks): when $\max_j K_j \ge 0.05$,
  $$\delta_b = \operatorname{clip}\!\left(2.0 \log \frac{K_b + \epsilon}{\max_j K_j + \epsilon},\; -\log 16,\; 0\right), \qquad \epsilon = 0.05 \max_j K_j + 0.02.$$

### Arm Specifications (Explicit Frozen `ArmConfig`)
1. **`P3` (`dual_hyst`, Sole Primary):**
   * **Phase 1 (Listen, `δ ≡ 0`, observing `Q2` and `Q3`):**
     * `Q2` lexical-uniqueness channel: $m_2 = \max_b c_b^{(2)}$, $\text{sh}_2 = (c_{(1)}^{(2)} - c_{(2)}^{(2)}) / (c_{(1)}^{(2)} + 10^{-12})$ (`0` if $m_2 \le 10^{-12}$), $g_2 = \text{sh}_2^4$, $\text{eff}_2 = m_2 g_2$, $a_2 = \text{eff}_2^2 / (\text{eff}_2^2 + 0.015^2)$, $\rho_2 = 0.50\,a_2$,
       $$K_{2,b}(t+1) = \operatorname{clip}\!\big((1 - \rho_2) K_{2,b}(t) + 1500\,a_2\,g_2\,c_b^{(2)}(t),\; 0,\; 100\big).$$
     * `Q3` semantic/status channel (identical to v2): $m_3 = \max_b c_b^{(3)}$, $a_3 = m_3^2 / (m_3^2 + 0.005^2)$, $\rho_3 = 0.70\,a_3$,
       $$K_{3,b}(t+1) = \operatorname{clip}\!\big((1 - \rho_3) K_{3,b}(t) + 2000\,c_b^{(3)}(t),\; 0,\; 100\big).$$
   * **Fusion once at `qEnd`:** $K_b(\text{qEnd}) = \operatorname{clip}(K_{2,b}(\text{qEnd}) + K_{3,b}(\text{qEnd}),\; 0,\; 100)$. Never re-adds $K_2$ afterward.
   * **Phase 2a (Focus Replay):** Crop KV cache to `pre_cut` (`past.crop(-(max_in - pre_cut))`), replay `[pre_cut .. max_in - 1]` with frozen $\delta(K(\text{qEnd}))$ and zero baseline/coupling updates.
   * **Phase 2b (Living Hysteresis Generation, `dK/dt ≠ 0`, observing `Q3` ONLY):** Identical to v2 `rq_apraw_hyst`: on each consumed active pre-EOS generated token (`0..gen_steps_active-1`), letting $\text{margin}_t = 0$ when $K_{(1)} < 0.05$ else $\operatorname{clip}((K_{(1)} - K_{(2)}) / (K_{(1)} + 10^{-6}), 0, 1)$ and $\omega_t = (1 - \text{margin}_t)^3$,
     $$K_b(t+1) = \operatorname{clip}\!\big((1 - 0.05\,\omega_t\,a_3(t)) K_b(t) + 300\,\omega_t\,c_b^{(3)}(t),\; 0,\; 100\big).$$
2. **`dual_shuffled`:** Identical Phase 1 and Phase-2 living hysteresis dynamics in original block coordinates (consuming its own causal post-intervention `Q3` observations), applying pair-shared derangement `perm(pair_id)` strictly at `current_delta()` in `focus_q` and `gen`.
3. **`dual_frozen`:** Identical to `P3` through Phase 1 + `rq` replay, then **frozen** (`dK/dt = 0`) during generation (`gen_mean_abs_dk = 0`, `gen_clip_count = 0`).
4. **`q3_hyst`:** Identical to `P3` with `K_2 ≡ 0` (exact v2 `rq_apraw_hyst`).
5. **`q3_frozen`:** Identical to `q3_hyst` with frozen Phase 2 (exact v2 primary `P`).
6. **`dual_r1`:** Identical to `P3` except Phase-2a replay crops only the single final prompt token (`past.crop(-1)`).
7. **`v1_living_ema` & `v1_frozen_qend`:** Exact v1 controllers (`Mid = [L//4, 3L//4)`, online mid-question bias, `rho_base = 0.03`, `gain = 400`, `gate = max(0.01, h^3)`, `β = 2.0`).

---

## 5. Preregistered Statistical Plan, Conjunctive Families & Retirement Triggers

All decisions use **full floating-point precision** on pair-clustered statistics:
* **Primary endpoint (`ind_traj`) & fairness guard (`ind_relax`):** Exact two-sided pair-clustered sign-flip permutation test on pair totals $D_p \in \{-2, -1, 0, +1, +2\}$ + paired Wald 95% CI on $D_p / 2$. First-nonempty-line strict 3-equation parser (`parse_strict_eq3`), paired with an explicit operand-and-operator correctness audit (`audit_strict_eq3_operands`) reported in `summary.json`.
* **Counterfactual directional guard (`cf_traj`, `cf_relax`):** Exact two-sided McNemar test + paired 95% CI. Serves strictly as a directional guard (`Δ_cf_traj > 0.0`); counterfactual superiority is withheld unless independently significant.
* **Prerequisite interference-ceiling gate (every primary cell):** matched-pair drop `dense(clean) - dense(cond) >= 10.0 pp` on identical target-problem pairs `0..min(N_clean, N_cond)-1` (full-panel drop also reported) AND full-cell `causal_oracle_16 - dense(cond) >= 8.0 pp`.
* **Superiority component criteria:** `Δ_ind_traj >= +8.0 pp`, `Δ_ind_relax >= +5.0 pp`, `Δ_cf_traj > 0.0 pp`, positive direction (`dir_p = 1.0` if `Δ_ind_traj <= 0.0` else `raw_p_ind_traj`).
* **Noninferiority (`−5.0 pp` margin) component criteria (exact finite-sample bounded-mean mixture e-value):** For independent paired unit differences $X_p = D_p / 2 \in [-1, +1]$ and $m = -0.05$, compute the permutation-invariant mixture e-value over the fixed grid $u_k = k / 100$ ($k = 1, \dots, 100$),
  $$E_{\text{NI}}(m) = \frac{1}{100} \sum_{k=1}^{100} \prod_{p=1}^n \left((1 - u_k) + u_k \frac{X_p + 1}{1 + m}\right), \qquad p_{\text{NI}}(m) = \min\!\big(1,\, 1 / E_{\text{NI}}(m)\big),$$
  which satisfies $\mathbb{E}_P[E_{\text{NI}}(m)] \le 1$ and $\mathbb{P}_P(p_{\text{NI}}(m) \le \alpha) \le \alpha$ for **every** distribution $P$ on $[-1, +1]$ with $\mathbb{E}_P[X] \le m$, **every** $n \ge 1$, and **every** $\alpha \in (0, 1)$ (zero asymptotic approximation, zero variance assumptions). Invert $\log E_{\text{NI}}(m) = \log 20$ by bisection for the exact finite-sample one-sided 95% lower confidence bound $L_{0.95}$ ($L_{0.95} > -0.05$ and $p_{\text{NI}}(-0.05) < 0.05$).

### Three Primary Conjunctive Families (`F1`, `F2`, `F3`) — Joint 3-Family Holm at `α = 0.05`
Each family p-value is $p_{F_k} = \max_{c \in F_k} p_c$; Holm-adjust `[p_F1, p_F2, p_F3]` jointly at `α = 0.05`. A family passes iff its cell `gate_pass == true`, every component effect/NI guard passes, AND `conjunctive_holm_p < 0.05`:
1. **`F1` — `Qwen05 multi_rev` Shared-Name Recovery (`128` pairs, 4 superiority components):** `P3` beats `{dense, dual_shuffled, v1_living_ema, v1_frozen_qend}`.
2. **`F2` — `Smol360 misleading` Full-Replay Recovery (`96` pairs, 3 superiority components):** `P3` beats `{dense, dual_shuffled, dual_r1}`.
3. **`F3` — `Qwen05 misleading` Strengthened Retention (`96` pairs, 4 components):** `P3` superiority over `{dense, dual_shuffled}` **AND** `-5.0 pp` finite-sample e-value noninferiority against **BOTH** `v1_living_ema` AND `v1_frozen_qend` (both exact $p_{\text{NI}}$ values enter `p_F3`). *(An unadjusted descriptive superiority-only diagnostic `descriptive_f3_qwen_superiority_only_unadjusted_pass` and individual NI bounds are also reported separately and do not carry multiplicity-adjusted primary credit.)*

### Family 4 — Mechanism Decomposition (`9` Two-Sided Contrasts, Separate Joint Holm at `α = 0.05`)
Across the 3 primary cells `{qwen05 multi_rev, qwen05 misleading, smol360 misleading}`, test:
* `P3 - q3_hyst` (incremental `Q2` lexical-uniqueness channel)
* `P3 - dual_frozen` (Phase-2 generation-time living hysteresis)
* `P3 - dual_r1` (full question-suffix replay; note Smol replay overlaps `F2` and is not an independent replication)

Pass requires cell `gate_pass == true`, `|Δ_ind_traj| >= 5.0 pp`, and `Holm p < 0.05`. Positive wins earn mechanism credit; negative wins report mechanism-specific harm. Descriptive paired factorial interaction $I = (P3 - \text{dual\_frozen}) - (\text{q3\_hyst} - \text{q3\_frozen})$ is reported per cell (no formal interaction claim without multiplicity control).

### Mandatory Safety Guards & Retirement Triggers (`retirement_criteria` in `summary.json`)
* **`invalidate_clean_token_mismatch`:** any `gen_ids(P3) != gen_ids(dense)` across `256` clean histories (`128` per model).
* **`block_broad_safety_claim`:** either model `neutral_pad` `Δ_ind_traj(P3 - dense) < -2.0 pp`.
* **`retire_shared_name_recovery`:** `not F1.pass`.
* **`retire_smol_full_replay_advantage`:** `not F2.pass`.
* **`withhold_qwen_full_retention`:** `not F3.pass`.
* **`block_cross_model_recovery`:** `not (F2.pass and F3.pass)`.
* **`withhold_q2_entity_rescue_credit`:** no positive F4 pass for `P3 - q3_hyst` on `qwen05 misleading`.
* **`withhold_generation_plasticity_replication`:** no positive F4 pass for `P3 - dual_frozen` on `qwen05 multi_rev`.
* **`report_mechanism_specific_harm`:** any negative F4 pass (`delta_ind_traj < 0` and `pass`).
* **`withhold_q2_preserves_multirev_claim`:** descriptive harm guard on `qwen05 multi_rev` (`Δ_ind_traj(P3 - q3_hyst) <= -5.0 pp` OR `Δ_cf_traj(P3 - q3_hyst) < 0.0`).
* **`restrict_to_original_template`:** `wording_probe` `Δ_ind_traj(P3 - dense) < +5.0 pp` OR `status_switch_probe` `Δ_ind_traj(P3 - dense) < +5.0 pp` OR `status_switch_probe` `qend_latent_hit_rate(P3) < 0.50`.
