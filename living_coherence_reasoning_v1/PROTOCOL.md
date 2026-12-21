# Preregistration Protocol — Living Coherence Reasoning Suite v1

**Status:** Pre-Run Locked Specification (Local Apple Silicon MPS `float32`; Two Independent Confirmatory Primary Families + Preregistered Secondary Studies)
**Reserved Confirmatory Seed:** `CONF_REASONING_V1 = 20261224` (lazily loaded from `conf_vocab.json`, NFKC case-folded AST-verified zero overlap against v1, v2, v3, Frontier v1 CONF+DEV, current DEV pools, all DEV scratch scripts, demonstrations, and all 6 DEV-exposed paraphrase words)
**Frozen Reader:** `Qwen/Qwen2.5-0.5B-Instruct` (weights strictly frozen; zero additional neural network, zero trained head, zero fine-tuning, zero external calculator, zero lexical keyword routing rules)
**Evidence Tier Target:** `MEASURED (Audited)` upon completion of distinct clean-HEAD Pass 1 (`-B`) and Pass 2 (`-B -O --skip-timing`) byte-exact replay and independent cold-start post-run audit.

---

## 1. Scientific Scope & Living-Lattice Thesis (`dK/dt != 0`)

This suite tests two distinct, falsifiable physical mechanisms discovered on bounded DEV diagnostics (`DEV_SEED = 202`) for improving multi-step reasoning inside a frozen small language model through pure coupled-oscillator attention geometry:

1. **Primary Family 1 (`F1_UnicityHandoff` — Track 2, Single-Pass Living Attention Bias `U`):**
   Replaces Frontier v1's scalar cross-band gate (`coupled_raw6`, which failed Frontier 3 due to lexical `' cancelled'` hijacks) with two purely geometric, zero-keyword signals:
   - **Structural `Q2` unicity:** $u_2 = \mathrm{margin}\left(\sum_{t} c_2(t)\right)$, passed through a smooth Hill gate $w_2 = u_2^6 / (u_2^6 + 0.55^6)$, measuring whether mid-layer lexical resonance isolates one unique note or splits across competing same-entity notes.
   - **Post-grammar turn-handoff semantic resonance:** $H_3 = \mathrm{norm}_{100}(e_3(t_{\mathrm{end}}))$, sampling `Q3` block resonance at the exact final assistant turn-handoff token (`id = 198`, immediately following the assistant role marker `[151645, 198, 151644, 77091, 198]`) after the full negation/selection grammar of the question has completed.
   - **Fused coupling & deep living confinement:** $K_{\mathrm{qend}} = \mathrm{clip}((1 - w_2) H_3 + w_2 K_2, 0, 100)$, applied via $\delta_b = \max(-8.0, 2 \log((K_b + \epsilon) / (M + \epsilon)))$ with $\epsilon = 0.05 M + 0.02$, while keeping generation-time `Q3` coupling plasticity alive (`dK/dt != 0`).
   - **Honest regularization disclosure:** Over $0 \le K_b \le M \le 100$, the most negative attainable bias under $\epsilon = 0.05 M + 0.02$ is $2 \log(5.02 / 105.02) = -6.08144$. Thus `cap_log = 8.0` is nonbinding over the permitted coupling range, deeper than Frontier v1's `log(16) = 2.7726`.

2. **Primary Family 2 (`F2_PrefillDecontam` — Track 1, Matched 4-Arm Causal Prefill Contamination Law):**
   Tests whether earlier distracting/cancelled blocks in a causal prompt contaminate the hidden KV states of *later* retained blocks during prefill — damaging execution even when the reader knows the exact right block. From the identical Phase-1 listening winner $b^* = \mathrm{top}_{\mathrm{qend}}(U)$ (strictly pre-replay, never post-generation):
   - **`U`:** Single-pass `unicity_ho_ev_deep` (all notes present, continuous living bias, full causal prefill, original positions, living `Q3` decode).
   - **`S` (Stale, original positions):** Full causal prefill (exposed to preceding distractors), then hard-exclude evicted blocks (`-1e4`) during question suffix replay and decode at original positions.
   - **`F` (Fresh isolated, IDENTICAL original positions & RoPE):** 4D causal prefill isolation mask (`float("-inf")` strictly where query is retained, key is evicted, and `key < query`) at every layer, then identical hard-exclude question suffix replay and decode at identical original positions.
   - **`C` (Fresh compact, practical deployment candidate):** Exact token-index compaction `ret = build_retained_indices(spans, pre_cut, {b*})`, `compact_ids = [ids[i] for i in ret] + ids[pre_cut:]`, fresh prefill and greedy decode.
   - **Exact algebraic paired decomposition (`ALGEBRAIC IDENTITY`):**
     $$C - U = (S - U) + (F - S) + (C - F)$$
     isolating exclusive access (`S - U`), **causal prior-prefix contamination at identical positions (`F - S`, the scientific centerpiece)**, and positional compaction (`C - F`).
   - **Honest retrieval characterization:** On note-delimited arithmetic, `C` is explicitly characterized as **internal geometric retrieval followed by regeneration** from supplied block boundaries. Its distinctive scientific contribution is the zero-keyword geometric selector and the controlled causal measurement (`F - S`) of prior contextual exposure on retained memory.
   - **Essential first-block negative control:** Whenever $b^* = 0$, no distractor block precedes $b^*$, so `S` and `F` MUST produce 100% exact token-ID identical generations (`S == F`).

3. **Preregistered Secondary Studies (Zero Primary Rescue Credit):**
   - **`F3_BlindProseDecontam` (`64` leak-free 3-hop prose worlds, zero note boundaries):** Tests transfer to arbitrary fixed 64-token pages using a genuine complete `living_phys` scout trajectory whose applied `hot_transitions` union feeds Stage-2 `stale_union_original`, `fresh_union_original`, `fresh_union_compact`, and budget-matched `yoked_random_union_compact` (plus twin-1 counterfactual both-correct on `dense`, `living_phys`, `fresh_union_compact`). Described honestly as an offline two-pass union read with no unconditional `k = 2` memory claim.
   - **Paired Opposite-Instruction Unseen Wording Probe (`48` independent worlds × 2 opposite directions × 2 orders):** Newly sealed word-bag-symmetric opposite-direction templates (`set_aside_calculate`, `bypass_evaluate`) counterbalancing clause order across worlds while holding document & vocabulary identical inside each opposite-direction pair, strictly excluding all 6 DEV-exposed paraphrase words (`voided`, `revoked`, `invalidated`, `disregarding`, `excluding`, `omitting`).
   - **Matched Structural Competition Probe (`32` independent worlds × 2 orders × 2 question modes [`valid_only`, `adv_negation`] × `k_match in {1, 2, 3, 6}`):** Holds all 6 slots, tags, question, operands, and target position constant while varying only how many blocks share the target entity name, separating pure entity-name competition (`valid_only`) from lexical negation-lure competition (`adv_negation`). *Qualification:* replacing entity names with distinct BPE lengths can shift tokenized prompt length and target offset; exact shift counts vs `k_match = 1` are recorded alongside `u2`/`w2`.
   - **64-World Track-2 Ablations & Selector Controls (`worlds 0..63` of `adv_negation` and `misleading`):** Fixed `w2 = 0.5`, accumulated `K3` normalized (`U_k3_norm`), `cap_log = log(16)`, frozen generation (`U_frozen` with explicit update/displacement/flip/gen-diff telemetry), original Frontier generation update (`U_orig_gen`), plus `C_from_P3`, `C_from_Q3`, `C_from_rand`, and 64-world descriptive `C` transfer checks on `multi_rev`, `long_clean`, `long_clutter`.
   - **Omitted DEV Negatives Preserved Publicly:** Clean 8-step/12-step refractory wave, DoLa, verbal self-verification, naive multi-branch voting, 2-pass `settle2`, and `markov_ref_wave` remain outside confirmatory claims and are documented honestly as DEV negatives.

---

## 2. Locked Physics Constants (`engine.CONTROLLER_CONSTANTS`)

| Mechanism | Locked Parameter | Value |
|---|---|---|
| Structural `Q2` unicity gate | `(tau, p)` | `(0.55, 6.0)` on `u2 = margin(sum_t c2(t))` |
| Turn-handoff token | `handoff_token_id`, `handoff_suffix_ids` | `198`, `[151645, 198, 151644, 77091, 198]` |
| Deep living bias (`U`) | `cap_log_deep`, effective floor, `(eps_rel, eps_abs)` | `8.0` (floor `-6.08144`, nonbinding), `(0.05, 0.02)` |
| Frontier comparator bias (`P3_add`, `Q3_hyst`) | `cap_log_frontier` | `log(16)` |
| `Q2` listen update | `(c0, sh_pow, rho_max, inj_arith, inj_anchor)` | `(0.015, 4, 0.50, 1500.0, 2500.0)` |
| `Q3` listen update (comparators) | `(c0, rho_max, inj)` | `(0.005, 0.70, 2000.0)` |
| `U` generation plasticity (`dK/dt != 0`) | `g3 = margin(c3)^3`, `a3(m3*g3, 0.005)` | `rho=0.05*a3`, `inj=300*a3*g3*c3` |
| Hard eviction (`S`, `F` replay/decode) | `evict_bias_hard` | `-1e4` |
| 4D prefill isolation (`F`) | `prefill_isolation_mask_value` | `float("-inf")` on `ret_mask & ev_mask & (k < q)` |
| Blind-64 prose scout (`living_phys`) | `(page_size, neighbor_pad, sharp_pad, wake_ratio, refractory)` | `(64, 1, 1, 0.30, 6)` |
| Decoding caps | `ARITH_MAX_NEW_TOKENS`, `PROSE_MAX_NEW_TOKENS` | `48`, `26` |

---

## 3. Primary Statistical Contract (Two-Family Holm at $\alpha = 0.05$)

Independent worlds are the sole inferential unit. For arithmetic, let $D_i = \frac{1}{2}\sum_{o=0}^{1} (Y_{i,o}^A - Y_{i,o}^B) \in \{-1, -0.5, 0, 0.5, 1\}$. For the F2 causal mixture, let $D_{i,\mathrm{mix}} = \frac{1}{2}(D_{i,\mathrm{adv}} + D_{i,\mathrm{ss}})$ over the shared `N = 384` worlds `0..383`.

Every primary superiority and non-inferiority comparison uses the exact permutation-invariant finite-sample bounded-mean mixture e-value test (`score.exact_bounded_mean_mixture_evalue`):
$$E(m) = \frac{1}{100}\sum_{k=1}^{100} \prod_{i=1}^{N} \left[1 + \frac{k}{100}\frac{D_i - m}{1 + m}\right], \qquad p = \min\!\left(1, \frac{1}{E(m)}\right).$$
- **Superiority:** $m = 0.0$ paired with a fixed observed practical gain floor $\bar{D} \ge +0.05$ (`+5.0 pp`).
- **Non-Inferiority (NI):** $m = -0.05$ (`-5.0 pp` margin).
- **Conjunctive family p-value:** $p_{F_j} = \max_{c \in F_j} p_c$; any failed guard, negative control, or `+5.0 pp` observed floor sets $p_{F_j} = 1.0$ **before** Holm-Bonferroni adjustment across `{F1_UnicityHandoff, F2_PrefillDecontam}` at $\alpha = 0.05$.

| Family | Condition / Endpoint | Independent Worlds | Required Conjunctive Components & Guards |
|---|---|---:|---|
| **F1_UnicityHandoff** | `adv_negation` | 384 | Superiority (`m=0`, `+5 pp` floor) of `U` vs `P3_add`, `Q3_hyst`, AND `dense` individually |
| | `multi_rev` | 512 | NI (`m=-0.05`) of `U` vs `Q3_hyst` |
| | `misleading` | 512 | NI (`m=-0.05`) of `U` vs `P3_add` |
| | `long_clean` | 192 | NI (`m=-0.05`) of `U` vs `P3_add` |
| | `long_clutter` | 224 | NI (`m=-0.05`) of `U` vs `P3_add` |
| | `clean` / `neutral_pad` | 64 / 192 | `U == dense` 100% exact `gen_ids` identity on `clean`; `U - dense >= -2.0 pp` on `neutral_pad` |
| | `status_switch` (diag) | 384 | Reported forward/reverse diagnostic (`U` vs `dense`, `P3_add`, `Q3_hyst`); not primary gate |
| **F2_PrefillDecontam** | `adv_negation` | 384 | `C > U` superiority (`m=0`, `+5 pp` floor) |
| | `status_switch` | 384 | `C > U` superiority (`m=0`, `+5 pp` floor) |
| | Shared `adv` + `status` | 384 | **Centerpiece `F > S` superiority** (`m=0`, `+5 pp` floor) on equally weighted within-world mixture |
| | `clean` / `neutral_pad` | 64 / 192 | `C == dense` 100% exact `gen_ids` identity on `clean`; `C - dense >= -2.0 pp` on `neutral_pad` |
| | Causal guards | 384 × 2 × 2 | 100% shared `top_qend(U)` selector integrity across `S/F/C`; **100% exact `S == F` token-ID identity whenever `b* == 0`** |

**Explicit statistical & parsing disclosures:**
- Whole-response strict single-line grammar requiring exact operands, exact operator order, exact chaining, and `eos_hit == True` (truncated outputs always fail in both arithmetic and secondary prose strict/counterfactual scoring). Outcome taxonomy reports `correct`, `token_limit_trunc`, `early_eos` (strictly empty or truncated pipe-equation prefix), `wrong_op_order`, `wrong_operand`, `arith_err`, and `malformed` separately.
- Exact $S_6$-exchangeable unambiguous-answer tuple sampling: all 6 tuples per world are drawn i.i.d. uniformly from the fixed excluded eligible population and the entire 6-tuple is rejected on any tuple, 12-answer, or operand-answer collision (then shuffled), giving identical marginal and joint distributions across all 6 roles (`approved`, `cancelled`, distractors).
- Order-specific exact McNemar tests (on both superiority AND non-inferiority components) and pre-treatment `top_qend == tgt` subgroups (`b* == 0` vs `b* > 0`) are reported alongside all primary world-level tests. Mechanistic confirmation language is strictly gated on the final guarded, Holm-adjusted family verdict (`F2_PrefillDecontam`).
- Balanced `B=1` timing (`32` arithmetic histories across `dense, U, C` + `32` prose worlds across `dense, living_phys, fresh_union_compact`, 3 cyclic reps, 4 DEV warmups, zero shared prefill, disjoint phase timings with zero double-counting) is stored separately in `timing.json` and treated as descriptive.

---

## 4. Leakage Seal, Startup Parity, and Two-Pass Replay Contract

- **Vocabulary & Tuple Seal (`audit_vocab.py`):** Verifies NFKC case-folded zero overlap across all CONF pools (`32` cases/projects, `24` directors, `24` ports, `32` stems, `64` audit codes, `32` prose fillers, `12` neutral notes, `8` word-bag-symmetric sealed wording templates), `443` excluded entities, `1,075` excluded filler content words, `6` excluded DEV paraphrase words, `17` excluded seeds, and `6,453` normalized historical/DEV/scratch/demo arithmetic tuples (including all `135` scratch 3-op subsequences, all `6` demo subsequences, and all pre-fix DEV exposure tuples, plus live exclusion of current DEV panels in `build_arith_panel("conf")`).
- **Startup DEV Parity Matrix (`engine.verify_dev_parity` on `DEV_PARITY_SEED = 202`):** Verifies `0` handoff suffix mismatches (`id=198`), `0` token-slice vs string reconstruction mismatches across all 4 DEV arithmetic conditions, `16/16` forced first-block (`b* == 0`) exact `S == F` token-ID identity, `8/8` genuine `B=16` shared-listen vs standalone `B=1` parity across all 7 primary arms (`U, U_frozen, P3_add, Q3_hyst, S, F, C`), `4/4` blind-64 prose physical vs masked parity, `4/4` forced prefix-`{0,1,2}` exact `stale_union_original == fresh_union_original` identity, and `0.0` persistent hot-buffer error across 2 rebuilds + capacity growth.
- **Distinct Two-Pass Byte-Exact Replay:**
  - Pass 1: `PYTHONHASHSEED=0 python -B -m living_coherence_reasoning_v1.run --mode conf --seed 20261224 --out-dir ...` (`sys_flags_optimize == 0`)
  - Pass 2: `PYTHONHASHSEED=0 python -B -O -m living_coherence_reasoning_v1.run --mode conf --seed 20261224 --skip-timing --out-dir ...` (`sys_flags_optimize >= 1`)
  - `score.py --dir <pass1> --replay-dir <pass2>` refuses confirmatory credit unless Pass 1 and Pass 2 are distinct clean-HEAD directories with `opt1 == 0`, `opt2 >= 1`, and 100% byte-identical canonical shards (`arith_primary.json`, `arith_secondary.json`, `prose_decontam.json`, `manifest.json`).
