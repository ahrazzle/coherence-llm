# Preregistration Protocol — Living FoldCore Working Memory Frontier Suite v1

**Status:** Pre-Run Locked Specification (Stage 1 Local Primary Study; Stage 2 Cloud GPU Cross-Scale Replication explicitly deferred to a separately locked follow-on suite with zero interim credit here)
**Reserved Confirmatory Seed:** `CONF_SEED = 20261223` (`CONF_FRONTIER_V1`, lazily loaded from `conf_vocab.json`, AST-verified zero overlap against v1, v2, v3, current DEV pools, all development scripts, and demonstrations)
**Evidence Tier Target:** `MEASURED (Audited)` upon completion of distinct deterministic Pass 1 (`-B`) and Pass 2 (`-B -O`) byte-exact replay on Apple Silicon MPS and independent post-run audit.

---

## 1. Scientific Scope & Living-Lattice Hypothesis (`dK/dt ≠ 0`)

This suite tests one unified, zero-neural-network coupled-oscillator working-memory mechanism (**Living FoldCore**) across three falsifiable comparative frontiers:

1. **Frontier 1 (`F1`) — Living Plasticity (`dK/dt ≠ 0`) vs. Matched Static/Frozen Controls (`dK/dt = 0`):**
   Multi-hop pointer-chasing chains buried in clutter where downstream hops are unnamed in the question. Tests the comparative hypothesis that a 2-timescale activity-paced living cursor (`K_anchor` + refractory cold-challenger `K_cursor(t)`, constant `k = 2` core budget) outperforms full dense attention, matched 2-core static freezing (`frozen2`), and a budget-matched mechanistic yoked random-cursor intervention (`random_cursor_yoked`).
2. **Frontier 2 (`F2`) — Blind Fixed-Token Physical Cold-Block FoldCore Paging (Zero Note Boundaries):**
   100% leak-free 3-hop free-form natural prose dossiers sliced blindly into non-overlapping 64-token fixed pages (`page_neighbor_pad = 1`, spatial peak-to-sidelobe sharpness `sharpness(c, pad=1)`), executed on ONE shared `B=1` persistent hot-slot physical KV gather engine that records accuracy, causal per-step applied hot-page transitions against exact answer-bearing token spans, active attention KV-token reduction $R_{\text{active}} \ge 75\%$, resident backing-KV vs. hot-buffer bytes, and balanced post-prefill physical timing.
3. **Frontier 3 (`F3`) — Hierarchical Coupled Cross-Band Resonance + Cross-Architecture Radar Observability:**
   Replaces v3's blind additive fusion (`K2 + K3`, which suffered lexical `' cancelled'` hijacks on adversarial negation) with smooth margin-gated hierarchical resonance $K = \mathrm{clip}(K_3 + (1 - \mathrm{margin}(K_3))^6 K_2, 0, 100)$, testing repair of adversarial negation while proving exact finite-sample non-inferiority against `Q3_hyst` on shared-name revision/negation AND against `P3_add` on named distraction, `long_clean`, and `long_clutter`. Paired with an untouched-listening radar-only localization diagnostic on hybrid conv+attention `LiquidAI/LFM2-350M` (strictly scoped as cross-architecture observability, not adaptive routing).

---

## 2. Locked Physics Constants (`engine.CONTROLLER_CONSTANTS`)

| Mechanism | Locked Parameter | Value |
|---|---|---|
| Cold-block radar | Exact 3D-BMM GQA-native K-only `Q2` scan | `|Q2| / (2L) = 1/8 = 12.5%` logical full KV elements |
| Baseline EMA | `(keep, new)` | `(0.98, 0.02)` |
| Anchor (`Q2` listen) | `(c0, sh_pow, rho_max, inj)` | `(0.015, 4, 0.50, 2500.0)` |
| Living cursor (`Q2` gen) | `(wake_ratio, c0, sh_pow, rho_max, inj, refractory)` | `(0.30, 0.015, 4, 0.85, 4000.0, 6)` |
| Blind page geometry (`F2`) | `(page_size, page_neighbor_pad, sharpness_pad)` | `(64, 1, 1)` |
| Semantic band (`Q3`, v2/v3 law) | `(c0, rho_max, inj, gen_rho, gen_inj, hyst_pow)` | `(0.005, 0.70, 2000.0, 0.05, 300.0, 3)` |
| Hierarchical coupling (`F3`) | `w_q2` | `(1 - margin(K3))^6` |
| Continuous suppression (`F3`) | `cap_log`, `(eps_rel, eps_abs)`, `max_new` | `log(16)`, `(0.05, 0.02)`, `48` tokens |
| Hard eviction (`F1`/`F2` masked parity) | `evict_bias` | `-1e4` (physical path removes cold tokens via exact retained-index `index_select`) |

---

## 3. Stage 1 Primary Families, Statistical Contract & Design Disclosures

All Stage 1 runs execute on Apple Silicon MPS (`float32`; no silent CPU fallback in confirmatory mode). Three conjunctive primary families (`F1`, `F2`, `F3`) on `Qwen/Qwen2.5-0.5B-Instruct` are jointly Holm-Bonferroni adjusted at $\alpha = 0.05$ with $p_{F_j} = \max_{c \in F_j} p_c$. Any failed prerequisite sets $p_{F_j} = 1.0$ prior to Holm adjustment.

| Family | Panel & Independent Worlds | Primary Arm | Required Conjunctive Comparators | Primary Tests & Guards |
|---|---|---|---|---|
| **F1** | 16-note symbolic 2-hop, `N = 256` independent worlds (`x2` counterfactual twins) | `living_phys` (`B=1` physical) | `dense`, `frozen2`, `random_cursor_yoked` | Exact McNemar on primary `twin=0`; `>= +5.0 pp` vs all 3; relaxed `> 0`; counterfactual both-correct `> 0`; independently reconstructed genuine downstream waking vs yoked `> 0`; `clean - dense >= 10 pp`; `oracle_all - dense >= 8 pp` |
| **F2** | Leak-free 3-hop prose, ~39 blind 64-tok pages (`n_fillers=42`), `N = 192` independent worlds (`x2` counterfactual twins) | `living_phys` (`B=1` physical) | `dense`, `frozen2`, `random_cursor_yoked` | Exact McNemar on primary `twin=0`; `>= +5.0 pp` vs all 3; relaxed `> 0`; counterfactual both-correct `> 0`; independently reconstructed genuine downstream waking vs yoked `> 0`; `clean - dense >= 10 pp`; `max(oracle_all, oracle_k2) - dense >= 8 pp`; **`R_active >= 75.0%`**; withhold unconditional `k=2` claim if `dense_fallbacks > 0` |
| **F3** | Paired 2-order arithmetic sampled i.i.d. with replacement from fixed historically-excluded tuple population (`N = 256` worlds/main cond; `64` `clean`; `128` `neutral_pad`, `status_switch`; `max_new = 48`) | `coupled_raw6` (batched `B=16`, parity-verified vs `B=1`) | `P3_add`, `Q3_hyst`, `dense` (safety) | Superiority vs `P3_add` on `adv_negation` (`>= +5.0 pp` order-0 McNemar & 2-order mean); exact finite-sample permutation-invariant mixture e-value NI (`m = -0.05`, `u_k = k/100`) vs `Q3_hyst` on `adv_negation` & `multi_rev` AND vs `P3_add` on `misleading`, `long_clean`, `long_clutter`; `clean` 100% exact token-ID identity with `dense`; `neutral_pad` loss `<= 2.0 pp` |

**Explicit statistical & design disclosures:**
- **Whole-response single-line grammar & truncation policy:** Strict parsers enforce single-nonempty-line whole-response grammar (rejecting trailing extra lines, wrong operands, broken chaining, or wrong operators). In `F3`, truncated outputs (`eos_hit == False`) ALWAYS count as failures.
- **Independent causal routing reconstruction (`score.py`):** `genuine_downstream_wake` is reconstructed strictly from stored `hot_transitions`, exact `answer_required_pages` (all pages intersecting the answer-bearing token span), and `hop_field_pipe_step`. Missing field delimiters fail the deadline; dense fallbacks or simultaneous step-0 exposure fail downstream waking.
- **Mechanistic yoked control:** `random_cursor_yoked` uses the anchor and recorded activation schedule of `living_phys` while matching expanded page count and minimizing retained-token budget delta (respecting refractory exclusions). It is labeled explicitly as a mechanistic intervention (not an independent deployment baseline), and residual KV-token/fault/EOS matching telemetry is reported.
- **Clustered trajectory sign-flip diagnostic:** Exact DP sign-flip tests over paired-world totals $D_i \in \{-2, -1, 0, 1, 2\}$ are exact under the stronger paired sign-symmetry null on exchangeable world differences.
- **Honest semantic-recovery framing on `F3`:** If `coupled_raw6` beats `P3_add` on `adv_negation` but trails `dense` or fails `Q3_hyst` retention, report **partial repair of additive interference** rather than broad semantic negation recovery. `status_switch` (`128` worlds) is reported descriptively (delta vs `P3_add`); `wording_probe` is omitted from v1.
- **Recorded systems telemetry:** Systems claims are strictly limited to recorded telemetry (`R_active`, resident backing-KV bytes, persistent hot-buffer bytes, fault/demotion/fallback counts, and post-prefill `B=1` latency). Peak device allocator telemetry and fixed-workload throughput benchmarks are outside v1 scope.

**Predeclared 8-Contrast Diagnostic Holm Set (separate from primary credit; signed `>= 5 pp` + Holm `p < 0.05`, reporting harms symmetrically):**
1. `F1`: `living_phys` vs `frozen1`
2. `F1`: `living_phys` vs `shuffled_live`
3. `F2`: `living_phys` vs `frozen1`
4. `F2`: `living_phys` vs `shuffled_live`
5. `F2`: `living_phys` (`refractory=6`) vs `living_ref0` (`refractory=0`) on `worlds 0..63`
6. `F2`: `living_phys` (`pad=1` spatial sharpness) vs `living_ord_sharp` (`pad=0` ordinary sharpness) on `worlds 0..63`
7. `F3`: `coupled_raw6` vs `dense` on `adv_negation`
8. `F3`: `coupled_raw6` vs `P3_add` on `multi_rev`

**Cross-Architecture Hybrid Radar Observability Diagnostic (`LiquidAI/LFM2-350M`):**
`192` independent `F1` symbolic worlds, strictly untouched question listening (zero bias, zero replay) on architecture-specific middle attention layers `[5, 8, 10]` vs `uniform_random` (`6.25%`), `first_pos`, and `lexical_oracle`. Scoped strictly to cross-architecture observability.

**Post-Prefill Physical Timing Sub-Protocol (separate systems claim):**
`32` uniformly spaced `F2` worlds (`B=1`, 4 dev-only warmups, 3 balanced alternating repetitions of `dense` vs `living_phys` from fresh identical prefix state using identical precommitted tie orders), isolated in `timing_f2_qwen05.json`. Aggregated via `statistics.median` within and across worlds; speed claim requires median paired `post_prefill_e2e_ms` ratio `> 1.05x` and one-sided exact sign test `p < 0.05`.

**Stage 2 Cloud GPU Cross-Scale Replication (`Qwen2.5-3B-Instruct` & `Qwen2.5-7B-Instruct`):**
Explicitly deferred to a separately locked follow-on suite (`living_foldcore_frontier_v2_gpu/`) once cloud GPU capacity is available; receives zero interim credit in v1.

---

## 4. Leakage Seal, Startup Parity, and Two-Pass Replay Contract

- **Vocabulary & Tuple Seal (`audit_vocab.py`):** Verified zero case-folded overlap across all 7 entity pools (`232` identifiers), `32` prose fillers, `12` F3 neutral notes, `211` excluded historical/dev/demo entities (including live AST inspection of `DEV_VOCAB` in `panel.py`), `568` excluded filler content words, and `3,835` excluded v1/v2/v3/dev arithmetic tuples (`historical_exclusions.json`), plus dynamic exclusion of live `build_f3_panel("dev", n_main=64)` tuples inside `build_f3_panel("conf")`.
- **Prose Leakage Audit (`panel.audit_prose_leakage`):** Automated check verifying uniform audit-code multiplicity and chance-level question-blind heuristics (`longest`, `shortest`, `first`, `last`, `smallest_id`, `highest_freq` all `<= 0.35`).
- **Startup Dev Parity Matrix (`engine.verify_dev_parity`):** Executed strictly on `DEV_PARITY_SEED = 202` before confirmatory inference: `B=1` physical vs masked checking both `gen_ids` AND full `hot_transitions` (`F1` & `F2`), persistent hot buffer vs fresh `index_select` across 2 genuine rebuilds (including boundary page `0` and partial final page `nb - 1`) plus forced capacity growth (`max_abs_err == 0.0`), genuine single-group `B=16` vs `B=1` parity on `F3` at `max_new = 48`, and crop-replay prefix identity (`0.0`).
- **Distinct Two-Pass Byte-Exact Replay:**
  - Pass 1: `PYTHONHASHSEED=0 python -B -m living_foldcore_frontier_v1.run --mode conf --seed 20261223 --out-dir ...` (`run_meta.json`: `sys_flags_optimize == 0`)
  - Pass 2: `PYTHONHASHSEED=0 python -B -O -m living_foldcore_frontier_v1.run --mode conf --seed 20261223 --skip-timing --out-dir ...` (`run_meta.json`: `sys_flags_optimize >= 1`)
  - `score.py --dir <pass1> --replay-dir <pass2>` refuses confirmatory credit unless Pass 1 and Pass 2 are distinct directories with `opt1 == 0`, `opt2 >= 1`, and 100% byte-identical shards across all 5 canonical files (`f1_qwen05.json`, `f2_qwen05.json`, `f3_qwen05.json`, `lfm2_radar.json`, `manifest.json`).
