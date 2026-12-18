# Living Attention Suppression for Small-Model Reasoning Trajectories — Preregistered Protocol

**Status:** `HYPOTHESIS` (pre-run lock prior to confirmatory inference)
**Evidence Tier (post-run target):** `PRELIMINARY / EXPLORATORY` (locked confirmatory study with deterministic replay and independent adversarial audit)

---

## 1. Scientific Question & Living-Lattice Framing

Frozen small Transformers (`dW/dt = 0`) frequently fail multi-step arithmetic reasoning under contextual interference even when full-precision dense attention can see every premise token cleanly: competing notes bleed wrong operands into intermediate reasoning steps, or outdated revisions hijack the active computation.

We test whether a **blind, causal, zero-neural-network living coupling field (`dK/dt ≠ 0`)** driven exclusively by each model's own **pre-bias middle-half-layer attention excess** — without weight edits, backpropagation, external retrievers, quantization, KV eviction, or rotary position rebasing — improves complete 3-step reasoning trajectories under interference while leaving clean and neutrally padded reasoning intact.

* **Baseline & ablation comparators:**
  - `dense`: unmodified full-precision dense attention (`dK/dt = 0`, zero intervention).
  - `lexical_cap16`: full-question static token-overlap comparator (reads the complete question before intervening on its first token; outside the strict prior-token observation constraint governing the living controllers).
  - `recency_cap16`: static positional comparator always favoring the newest premise block (`dK/dt = 0`).
  - `stateless`: zero persistent excess coupling (`dK/dt = 0` for the coupling vector, using only the previous token's excess) while retaining the slow causal RoPE baseline EMA so baseline estimation is matched.
  - `frozen_qend`: identical to `living_ema` (including identical entropy-gated updates) through every question token, then freezes coupling updates during generation (`dK/dt = 0` for generated tokens) to isolate generation-time plasticity cleanly.
  - `shuffled`: updates the exact same live coupling field as `living_ema`, then applies a pair-shared non-identity derangement to block identities before applying suppression bias.
* **Active (`dK/dt ≠ 0`) living controllers:** `living_ema` (primary — self-stabilized entropy-gated excess accumulator), `living_clr` (secondary — canonical Bessel $I_1(K)/I_0(K)$ coupling drift), and `living_addK` (surgical no-Bessel control identical to `living_clr` with $I_1/I_0 \equiv 1$).
* **Privileged causal ceilings (same untouched dense prefill KV cache & unchanged RoPE positions):** `causal_oracle` (`-1e4` hard mask on irrelevant/outdated blocks starting at question token 0) and `causal_oracle_16` (`-\log 16` soft mask matched to the controller's suppression cap).

### Prior Development Falsifications & Seed Disclosure
Prior strictly development-only exploratory runs (`seed = 101`, `seed = 202`) retired three candidate paths before locking this suite:
1. **Native residual $S^{D-1}$ trajectory reranking (M1):** Retired on dev — on `SmolLM2-360M` (57 mixed sets), all spherical coherence and geodesic curvature scores fell near or below chance (`S_living` within-problem AUC `0.484` vs. `0.553` shuffled layers), while combining geometry with confidence hurt both models (`−3.1` to `−4.7 pp` CF).
2. **Zero-overlap world-knowledge referrals (`crimson → red`, `Paris → France`):** Retired on dev — middle-layer attention hit rates stayed near chance (`12–25%`) because `0.36B–0.5B` checkpoints failed to bridge those aliases internally.
3. **`SmolLM2-135M` on 3-step explicit arithmetic:** Retired on dev — failed the `≥ 85%` format gate (`50–58%` format, `< 10%` accuracy).
4. **Pre-lock parity exposure disclosure:** During R1 review, our initial unit test executed parity-only generation on a single history from candidate seed `20261219` (without scoring correctness or tuning parameters). Candidate seed `20261219` was immediately retired and replaced by fresh reserved confirmatory seed **`20261220`**, and all model-dependent tests and startup parity checks now execute strictly on development seed `202`.

---

## 2. Models, Hardware & Deterministic Execution Contract

* **Primary checkpoint:** `Qwen/Qwen2.5-0.5B-Instruct` (`L = 24`, middle-half layers `[6, 18)`), verified against `donors/models.json`.
* **Cross-architecture replication:** `HuggingFaceTB/SmolLM2-360M-Instruct` (`L = 32`, middle-half layers `[8, 24)`), verified against `bridge/MODELS.sha256`.
* **Zero per-model hyperparameter tuning:** Every controller constant (`gain`, `rho_base`, `cap`, `eps`, `beta`, middle-half fraction `[L//4, 3L//4)`) is identical across both checkpoints.
* **Precision & determinism:** Full IEEE `float32` on Apple Silicon MPS (`--device mps`, fallback `--device cpu`) with greedy decoding (`do_sample=False`, `max_new_tokens=44`), `100%` untouched dense prefill KV cache up to question start, and explicit unchanged RoPE `position_ids` across all arms. To preserve exact `pre_cut` alignment under variable question lengths, `run.py` groups histories by exact question suffix length `len(ids) - prefill_end` before batching (size `<= 16`) and restores original panel ordering in every receipt.
* **Startup parity guard:** Before any confirmatory inference, `run.py` hard-asserts token-for-token equality between our registered `living_mid` attention (`delta == 0`) and stock HuggingFace `eager` attention on a development-seed history for both models (covering that parity check; full batch-layout invariants are verified offline across the entire panel in `test_suite.py`).
* **Replay verification:** Confirmatory runs execute from a clean locked Git commit under both `python3 -B` (Pass 1, `python_optimize = 0`) and `python3 -B -O` (Pass 2, `python_optimize >= 1`) into distinct directories; `score.py --replay` requires distinct directories, verifies byte-exact equality across all raw per-model JSON receipts (`replay_verified_byte_exact: true`), and verifies distinct optimization modes in `timing.json`. Wall-clock timing lives strictly in `timing.json`, never inside deterministic payloads.

---

## 3. Fresh Disjoint Confirmatory Panel (`seed = 20261220`)

Strictly disjoint from all historical development seeds (`101`, `202`, `777`), retired candidate seed (`20261219`), and prior radar seeds (`20261217`, `20261218`), using **12 fresh case names** (`Beryl`, `Cobalt`, `Dune`, `Flint`, `Garnet`, `Hazel`, `Jasper`, `Linden`, `Maple`, `Onyx`, `Quartz`, `Slate`) and **8 fresh neutral notes** strictly disjoint from all historical development experiment vocabularies (`Alpha..Haven` and historical dev notes). *(Note: the runtime startup parity fixture calls `build_panel(seed=202, ...)` using the same name pool on disjoint arithmetic instances purely to verify eager-attention equality without touching `CONF_SEED = 20261220`.)*

### Counterfactual Noncommuting Arithmetic Task & Balanced Starting-Value Anti-Shortcut Design
Each pair draws three distinct starting values `x_0, x_1, x_2 ∈ [127, 389]`, with target operands `(x_0, a, b, k)` (`a ∈ [47, 149]`, `b ∈ [37, 149]`, `k ∈ {2, 3, 4}`):
* **Order 0:** `s1 = x_0 + a`, `s2 = s1 * k`, `s3 = s2 - b`
* **Order 1:** `s1 = x_0 * k`, `s2 = s1 + a`, `s3 = s2 - b`

To preserve hard shared-number operand interference while **eliminating all starting-value/position shortcuts**, the 6 premise blocks in `misleading` and `multi_rev` use **three balanced starting-value pairs** (`{x_0, x_0}`, `{x_1, x_1}`, `{x_2, x_2}`) — one distractor shares `x_0` with the target, two distractors share `x_1`, and two distractors share `x_2` — **shuffled uniformly at random across all 6 slots `0..5`**! Thus every starting integer occurs identically twice in random positions, so any position-and-number-only blind rule achieves only `1/6 = 16.7%` chance.

Eligibility filters: all 3 intermediate states strictly positive and distinct; `s3` distinct across Order 0 and Order 1; no proper subset of operations produces `s3`; and `s3` appears **nowhere** as an integer token in the entire rendered prompt (including system prompt, 2-shot demos, and all distractor blocks across all four conditions).

### Four Matched Conditions
| Condition | Pairs (`Histories`) | Description | Purpose |
|---|---:|---|---|
| `clean` | `64` (`128`) | Single target Case block (`n_blocks = 1`) | Clean safety check (`δ ≡ 0` by construction) |
| `neutral_pad` | `64` (`128`) | Target Case + 5 fresh neutral encyclopedia notes (random slot `0..5`) | Benign clutter safety check |
| `misleading` | `96` (`192`) | Target Case + 5 parallel competing arithmetic Cases with balanced 3-pair starting values shuffled across slots `0..5` | Cross-model interference benchmark |
| `multi_rev` | `96` (`192`) | ALL 6 blocks share the **exact same Case name** with balanced 3-pair starting values shuffled across slots `0..5`: 5 tagged `(cancelled)`, `(rejected)`, `(void)`, `(obsolete)`, `(wrong draft)` + 1 tagged `(approved)`; queried as *"Compute the valid Case X."* (zero lexical overlap between `"valid"` and `"approved"`) | Anti-lexical semantic-conflict benchmark (`lexical_cap16 ≡ dense`) |

### Strict & Fairness-Guard Parsers
* **Primary outcome (`ind_traj`, `cf_traj`):** Strict 3-step trajectory exact match — the first non-empty line must split into **exactly 3** pipe-separated segments (trailing `|` or extra 4th segments are **rejected** as malformed!), each matching a single binary arithmetic equation `^\s*[+-]?\d+\s*[+\-*]\s*[+-]?\d+\s*=\s*([+-]?\d+)\s*$`, whose 3 RHS integers equal `[s1, s2, s3]` identically. Malformed outputs remain in the denominator (`False`).
* **Mandatory fairness guard (`ind_relax`, `cf_relax`):** Last `= <int>` (or fallback last integer on the first non-empty line) equals `s3`, ensuring formatting-only separator drops or trailing pipes cannot inflate measured gains.

---

## 4. Exact Locked Living Attention Suppression Law

Let premise blocks occupy disjoint token spans $B_0, \dots, B_{N-1}$ strictly before question start (`prefill_end`, excluding the first 4 sink tokens). Prefill of `[:prefill_end]` runs untouched (`CTRL.active = False`).

Starting at `t_0 = prefill_end` and continuing through every question and generated token:
1. **Pre-bias layer observation (causal prior-token commitment):** Inside every middle-half layer $\ell \in [\lfloor L/4\rfloor, \lfloor 3L/4\rfloor)$, compute that layer's pre-bias attention probabilities $A_{\text{pre}}^{(\ell,h)}(t) = \operatorname{softmax}(Q_t K^\top / \sqrt{d_h} + M_{\text{causal}})$ strictly **before** adding the committed prior-token suppression bias $\delta_{t,b}$ inside layer $\ell$ (upstream layers $< \ell$ already receive $\delta_{t,b}$ from tokens $< t$), and extract $m_{\ell,h,b}(t) = \max_{j \in B_b} A_{\text{pre}}^{(\ell,h)}(t, j)$.
2. **Causal baseline subtraction (strips RoPE recency bias):** Initialize $\bar{m}_{\ell,h,b}(t_0) = m_{\ell,h,b}(t_0)$ on the first query token. For each subsequent token $t > t_0$:
   $$e_b(t) = \operatorname{mean}_{\ell \in \text{mid},\, h}\max\!\big(0,\; m_{\ell,h,b}(t) - \bar{m}_{\ell,h,b}(t)\big), \qquad \bar{m}(t+1) = 0.98\,\bar{m}(t) + 0.02\,m(t),$$
   $$c_b(t) = \max\!\big(0,\; e_b(t) - \min_j e_j(t)\big).$$
3. **Entropy-gated self-stabilization (zero hardcoded question boundary):** Let $E_b(t)$ be current positive excess coupling ($K_b(t)$ for `living_ema`/`frozen_qend`/`shuffled`, $\max(0, K_b(t) - 1)$ for `living_clr`/`living_addK`). When $\sum_b E_b(t) < 0.25$, set normalized entropy $h_t = 1$; otherwise $p_b = (E_b + 10^{-6}) / (\sum_j E_j + N \cdot 10^{-6})$, $h_t = -\sum_b p_b \log p_b / \log N$, and $g_t = \max(0.01, h_t^3)$.
4. **Single end-of-token commit (`gain = 400.0`, `rho_base = 0.03`, `r_coord = 66.0`, `cap = log 16`):**
   * `living_ema` (and `frozen_qend` during question tokens only; `shuffled` before block derangement): $K_b(t+1) = \operatorname{clip}\big((1 - 0.03 g_t) K_b(t) + 400 g_t c_b(t),\; 0,\; 100\big)$, $K_b(0) = 0$.
   * `living_clr`: $K_b(t+1) = \operatorname{clip}\big(K_b(t) + g_t [400 c_b(t) \frac{I_1(K_b(t))}{I_0(K_b(t))} - \frac{2(K_b(t)-1)}{66}],\; 0.1,\; 100\big)$, $K_b(0) = 1$.
   * `living_addK`: identical to `living_clr` with $I_1/I_0 \equiv 1$.
5. **Next-token causal lateral suppression (applied to token $t+1$ only; zero bias for `step < 2` or `max E < 0.05`):**
   $$\delta_{t+1, b} = \operatorname{clip}\!\left(2.0 \log \frac{E_b(t+1) + \epsilon_t}{\max_j E_j(t+1) + \epsilon_t},\; -\log 16,\; 0\right), \qquad \epsilon_t = 0.05 \max_j E_j(t+1) + 0.02.$$

### Arms Evaluated per Condition
* `clean`: `dense`, `living_ema`.
* `neutral_pad`: `dense`, `causal_oracle`, `causal_oracle_16`, `living_ema`, `living_clr`, `living_addK`.
* `misleading` & `multi_rev` (all 11 arms): `dense`, `causal_oracle`, `causal_oracle_16`, `lexical_cap16`, `recency_cap16`, `living_ema`, `living_clr`, `living_addK`, `frozen_qend`, `stateless`, `shuffled`.

---

## 5. Preregistered Statistical Analysis, Gates & Kill Conditions

All statistical tests respect **pair-level clustering** (counterfactual Order 0 and Order 1 share `(x, a, b, k)` and are NEVER treated as independent observations):
* **Individual-level paired contrasts (`ind_traj`, `ind_relax`):** Exact deterministic two-sided pair-clustered sign-flip permutation test on pair difference totals $D_p = \Delta_{p,0} + \Delta_{p,1} \in \{-2, -1, 0, +1, +2\}$ across the $N$ independent pairs (computed by exact integer dynamic programming, zero Monte Carlo noise) + paired normal/Wald 95% CI on pair means $D_p / 2$ (noting standard Wald approximation limits under sparse discordance).
* **Counterfactual pair-level contrasts (`cf_traj`, `cf_relax`):** Exact two-sided McNemar test on discordant pairs + paired normal/Wald 95% CI on pair differences in `{-1, 0, +1}`.
* **Multiple-testing control:** Holm–Bonferroni within each prespecified family.

### Prerequisite Interference-Ceiling Gate (Per `(model, condition)`)
Before evaluating ANY superiority family on a `(model, condition)` cell, require:
1. `dense(clean) - dense(cond) >= 10.0 pp` on `ind_traj` (both full-panel and arithmetic-matched first-64-pair drop reported!), AND
2. `max(causal_oracle, causal_oracle_16) - dense(cond) >= 8.0 pp` on `ind_traj`.
If a cell fails this gate (e.g., if `smol360` fails competence on `multi_rev`), all superiority claims on that cell are **withheld** (`gate_pass = false`).

### Four Prespecified Confirmatory Families
A superiority contrast in Families 1–3 passes iff: cell `gate_pass == true`, `Δ_ind_traj >= +8.0 pp`, `Holm p_ind_traj < 0.05`, `Δ_ind_relax >= +5.0 pp`, AND `Δ_cf_traj > 0.0 pp`.

1. **Family 1 (`qwen05`, `misleading`, 4 tests):** `living_ema` vs. `{dense, recency_cap16, stateless, shuffled}`. *(Descriptive comparisons vs. `lexical_cap16` and `causal_oracle_16` reported alongside.)*
2. **Family 2 (`qwen05`, `multi_rev`, 6 tests — Decisive Anti-Lexical Family):** `living_ema` vs. `{dense, lexical_cap16, recency_cap16, stateless, frozen_qend, shuffled}`.
3. **Family 3 (`smol360`, `misleading`, 4 tests — Cross-Model Replication):** `living_ema` vs. `{dense, recency_cap16, stateless, shuffled}`.
4. **Family 4 (Controller Mechanism Head-to-Head, 6 tests across eligible cells):** `living_clr` vs. `living_addK` and `living_clr` vs. `living_ema` on `{qwen05 misleading, qwen05 multi_rev, smol360 misleading}`. Each contrast requires cell `gate_pass == true`, `|Δ_ind_traj| >= 5.0 pp`, and `Holm p_ind_traj < 0.05`; Bessel-specific credit requires a positive significant contrast against `living_addK`, else verdict is `"inconclusive_no_bessel_advantage_established"`.

### Safety Guards & Explicit Kill Conditions (Separately Reported in `score.py`)
* **`clean` safety guard:** `living_ema` must match `dense` identically (`Δ_ind_traj == 0.0 pp`, `Δ_cf_traj == 0.0 pp`).
* **`neutral_pad` safety guard:** Warns (`neutral_pad_safety_pass = false`) if `living_ema - dense < -2.0 pp` `ind_traj` on either model.
* **Mandatory retirement triggers (`retirement_criteria` in `summary.json`, distinct from full-family `all_passed`):**
  - `retire_cross_model_suppression`: true if Family 1 (`qwen05 misleading`) OR Family 3 (`smol360 misleading`) fails `dense` or `shuffled`.
  - `retire_anti_lexical_live_plasticity`: true if Family 2 (`qwen05 multi_rev`) fails `dense`, `lexical_cap16`, `frozen_qend`, or `shuffled`.
  - `withhold_bessel_credit`: true unless Family 4 establishes `living_clr > living_addK` on at least one gated cell.
  - Note openly: this harness runs dense full-precision attention with a mid-layer pre-bias softmax read; **no wall-clock speedup or RAM reduction over dense attention is claimed here** (runtime latency overhead is measured and reported honestly in `timing.json`).
