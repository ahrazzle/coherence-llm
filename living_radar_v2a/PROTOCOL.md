# Living FoldKV Radar v2A — Event-Gated Anytime Within-Token Awakening (Preregistered Protocol)

**Status:** `PRELIMINARY / EXPLORATORY` (locked prior to confirmatory inference).  
**Scope:** Frozen open-weights Transformers (`dW/dt = 0`) paired with an active, dynamic cold-memory coupling lattice (`dK/dt ≠ 0` under canonical `CLR` and matched linear `EMA`, plus Weber–Fechner log-ratio homeostasis) operating directly inside pinned `coherence-llm@c365f413f` native M7+M8 `FoldKVCache` (3-bit KIVI cold storage + Gate 17D content-frame position re-basing). Static checkpoints and non-adaptive radars serve as explicit static controls (`dK/dt = 0`).

---

## 1. Scientific Question & Hypotheses

The locked v1 study (`living_radar/`, commit `1bf9fa9`) showed that end-of-token living cold-memory coupling (`clr_end` / `ema_end`) lifted `Qwen2.5-0.5B` from `17.2%` (`centroid`) to `85.9%–89.1%` individual recall (`78.1%–84.4%` counterfactual), yet `SmolLM2-135M` failed Family 1 (`24.2%` ind / `15.6%` cf despite `59.3%` final-token block hit rate, `accessibility_only = True`) and `SmolLM2-360M` reached `56.2%` / `37.5%` (`accessibility_only = True`).

Development-only timing ablations (`seed = 101, 202`, strictly disjoint from all confirmatory panels) revealed two architectural facts:
1. On `SmolLM2-135M`, the matched forced-unfold onset ladder exhibited a sharp cliff between layers 6 and 10 of the entity-name token (`t_name`), while Layer 2 already carried a strong entity-match drive.
2. Across architectures, the first strong entity-match layer varies (`L2` in `SmolLM2-135M`, `L17` in `SmolLM2-360M`, `L3` in `Qwen2.5-0.5B`), so a single hardcoded split layer `m` hurts mismatched architectures.

This study tests two preregistered hypotheses using **one zero-knob, architecture-agnostic within-token awakening law** evaluated identically across all three models with zero per-model retuning:

- **Hypothesis A1 (Causal Early-Name Timing on `SmolLM2-135M`):** Under matched `z`-GQA companion selection schedules, opening the target cold block early during the entity-name token (`forced_L3`, prior to layers `6–9`) substantially improves exact-complete counterfactual recall over opening it only at the final answer cue (`forced_tlast`).
- **Hypothesis A2 (Zero-Knob Event-Gated Anytime Awakening):** Accumulating unscaled cumulative sharpness drive layer-by-layer within token $t$ and triggering an **event-gated transient preview** (with zero hardcoded split layer and a single end-of-token state commit from the frozen token-entry snapshot) automatically awakens cold memory at each architecture's native matching depth, substantially improving `SmolLM2-135M` exact-complete counterfactual recall over end-of-token living radar (`clr_end`), name-skipped preview (`anytime_skip_name`), shuffled-preview identity control (`anytime_clr_shuf`), and static exhaustive scanning (`static_oracle`, `static_oracle_z`).
- **Hypothesis A3 (Matched Linear Mirror & Cross-Model Portability):** Test the identical event-gated anytime preview on matched linear `EMA` (`anytime_ema` vs `ema_end` and `anytime_clr` vs `anytime_ema`), replicate on `SmolLM2-360M`, and monitor `Qwen2.5-0.5B` as a portability sentinel with explicit regression flagging (`> 5.0 pp`).

### Event-Gated Continuous Anytime Preview (`dK/dt ≠ 0`, Zero Hardcoded Split Layer)

All FoldKV arms share identical prefix compression (`block_size=16`, `sink_tokens=4`, `window_size=24`, `k_unfold=2`, `cold_bits=3`, `kivi_group_size=16`, `rebase_positions=True`, `index_mode="flat"`), untouched weights, identical queries, and zero external reminders. Locked v1 controller parameters are carried forward unchanged:
$K_0 = 0.5$, $K_{\min} = 0.4$, $K_{\max} = 20.0$, $\eta = 1.5$, $\gamma = 4.0$, $r = 20.0$, $\beta = 5.0$, $\tau = \log 2$, matched linear EMA $\rho = 1 - 2\eta/r = 0.85$, $\eta_{\text{ema}} = 1.5$.

For token $t \ge 0$, let $S_{\text{commit}}(t)$ denote the frozen controller state at token entry (`K` for CLR, `M` for EMA), and let $B_{\le \ell}(t-1)$ denote the running mean baseline for the unscaled cumulative sharpness drive $C_\ell(t) = \sum_{j=0}^{\ell} D_j(t)$ through layer $\ell \in \{0, \dots, L-1\}$.

1. **Layer 0 selection:** Uses $S_{\text{commit}}(t)$ directly (no lookahead).
2. **Event-gated transient preview at layer $\ell \in \{1, \dots, L-1\}$ (for $t \ge 1$):** Using ONLY strictly earlier layers $0, \dots, \ell - 1$ of token $t$, compute the Weber–Fechner log-ratio contrast from unscaled cumulative drive $C_{\ell-1}(t)$ against $B_{\le \ell-1}(t-1)$ with natural floor $\varepsilon_{\ell-1} = \max(0.5,\, \mathrm{median}_j B_{\le \ell-1, j}(t-1))$:
   $$r_{\ell-1, b}(t) = \log\!\frac{C_{\ell-1, b}(t) + \varepsilon_{\ell-1}}{B_{\le \ell-1, b}(t-1) + \varepsilon_{\ell-1}}, \qquad c_{\ell-1, b}(t) = \max\!\bigl(0,\; r_{\ell-1, b}(t) - \mathrm{median}_j r_{\ell-1, j}(t) - \log 2\bigr).$$
   - If $\max_b c_{\ell-1, b}(t) = 0$ (no block has crossed the $2\times$ doubling gate), layer $\ell$ uses $\widetilde S_\ell(t) = S_{\text{commit}}(t)$ identically (zero premature passive decay on quiet/punctuation tokens).
   - If $\max_b c_{\ell-1, b}(t) > 0$, layer $\ell$ uses the temporary preview $\widetilde S_\ell(t) = U\bigl(S_{\text{commit}}(t),\, c_{\ell-1}(t)\bigr)$ where $U$ is the single-step CLR or EMA update. The preview is strictly transient and never mutates $S_{\text{commit}}(t)$ or $B_{\le \ell}$.
3. **Single committed update at token exit:** After layer $L-1$ completes, commit **once** from the original token-entry snapshot $S_{\text{commit}}(t)$ using the full-token cumulative drive $C_{L-1}(t)$ against $B_{\le L-1}(t-1)$:
   $$S_{\text{commit}}(t+1) = U\bigl(S_{\text{commit}}(t),\, c_{L-1}(t)\bigr).$$
   Update each depth baseline $B_{\le \ell}$ once with $C_\ell(t)$ (`t = 0` initializes every $B_{\le \ell}(0) = C_\ell(0)$ and performs neither previews nor controller updates). Newly archived cold blocks during a query are initialized to $S_0$ and each depth baseline's current median.

---

## 2. Experimental Arms (14 Arms, Shared Prefix Cache)

| Arm | Type | Scientific Role |
|---|---|---|
| `dense` | Full attention | Untouched native competence reference |
| `forced_all` | Matched forced (`k=2`) | Target span unfolded on all query tokens (matched `z`-GQA companion) |
| `forced_L0` | Matched forced (`k=2`) | Target span first unfolded at layer `0` of `t_name` onward |
| `forced_L3` | Matched forced (`k=2`) | Target span first unfolded at layer `3` of `t_name` onward |
| `forced_L10` | Matched forced (`k=2`) | Target span first unfolded at layer `10` of `t_name` onward (compares guaranteed unfolding across layers `3–9` vs `forced_L3`) |
| `forced_tlast` | Matched forced (`k=2`) | Target span first unfolded at the final query token `t_last` onward |
| `static_oracle` | Static (`dK/dt = 0`) | Original raw 3-bit pre-RoPE scan |
| `static_oracle_z` | Static (`dK/dt = 0`) | Original per-head standardized 3-bit pre-RoPE scan |
| `clr_end` | Living CLR (`dK/dt ≠ 0`) | Original v1 end-of-token CLR (no within-token preview) |
| `ema_end` | Living EMA (`dM/dt ≠ 0`) | Original v1 end-of-token linear EMA (no within-token preview) |
| `anytime_clr` | Living CLR (`dK/dt ≠ 0`) | Proposed Event-Gated Continuous Anytime Preview CLR |
| `anytime_ema` | Living EMA (`dM/dt ≠ 0`) | Identical Event-Gated Continuous Anytime Preview linear EMA |
| `anytime_clr_shuf` | Broken preview identity | Deranges ONLY the fresh preview contrast $c_{\ell-1}(t)$ (zero fixed points, using one pair-shared shuffle seed across `orig` and `swap`); keeps true committed CLR |
| `anytime_skip_name` | Name-timing ablation | Event-Gated Anytime Preview CLR on every token EXCEPT `t_name` |

**Matched forced-ladder rule:** Before onset on any forced arm, blocks are selected by `static_oracle_z`. At and after onset (including generation), when `name_blk != val_blk`, unfold `[name_blk, val_blk]`; when `name_blk == val_blk` and `val_blk` is absent from the `z`-GQA top-2, keep the strongest non-target `z`-GQA candidate in slot 0 and place `val_blk` in slot 1 (preserving `k=2`, sorted chronologically). This removes the raw-oracle companion confound present in v1 `forced_span`.

---

## 3. Confirmatory Panel & Anti-Shortcut Guarantees

- **Fresh independent confirmatory seed:** `seed = 20261218` (strictly distinct from dev seeds `101, 202` and v1 confirmatory seed `20261217`), **`N = 128` independent counterfactual pairs (`256` histories per model; `768` total confirmatory histories across 3 models)**.
- **Strict vocabulary separation:** Uses the verified 24 confirmatory names, 32 confirmatory items, and 12 fresh confirmatory prose filler sentences having strict whole-word separation between confirmatory names/items and all development names, items, and filler words (verified single-token with leading space in both SmolLM2 and Qwen2.5 tokenizers).
- **Balance & placement invariants:** Uniformly balanced across all `8` entity slots × `2` templates (`entry`, `key`) = `8` pairs per cell. Programmatically enforced on both tokenizers: all 8 names and items lie strictly inside cold archived blocks; target and swap answer blocks sit strictly before `n_archived_blocks - 2`; `orig` and `swap` have identical prefix lengths, block boundaries, and query IDs, differing only in swapping two items in strictly distinct cold blocks; `target_name` occurs **uniquely** once in `query_ids` at index `name_q_pos < len(query_ids) - 1`.

---

## 4. Endpoints, Statistical Plan & Kill Conditions

### Scoring Rule (Complete Pre-EOS Greedy Reply)
Identical to v1: generate 3 greedy tokens (`do_sample=False`, full vocabulary untouched), truncate at the first model-defined EOS token (`eos_token_ids`) before decoding with `skip_special_tokens=False`, and score **exact-complete correct** iff the pre-EOS text begins (after optional whitespace) with the exact target item followed immediately by a registered boundary delimiter (`.`, `,`, `;`, `:`, whitespace/newline, or end-of-text).

### Statistical Unit, Confirmatory Guard & Multiplicity Families
- **Independent unit:** Counterfactual pair (`N = 128` per model). Primary outcome is **counterfactual-pair exact accuracy** (`1` iff BOTH `orig` and `swap` are exact-complete correct, exact two-sided paired sign / McNemar test dropping ties, Wilson 95% CI), paired with an **individual-history accuracy effect-size guard** (pair-clustered 95% CI, exact two-sided paired sign test also logged).
- **Strict confirmatory guard:** `score.py` issues confirmatory verdicts ONLY when all three models (`smol135`, `smol360`, `qwen05`) are present with identical clean Git lock (`commit` + `pre_run_bundle_sha256`), identical `panel_sha256`, `split == "confirmatory"`, `seed == 20261218`, `n_pairs == 128`, and exact family sizes `6`, `8`, `6`. Partial/dev runs require `--exploratory` and emit `confirmatory_verdicts: null`.
- **Family 1 — Primary Anytime Awakening (`SmolLM2-135M`, 6 CF contrasts, Holm-adjusted jointly across all 6):**
  Each contrast requires `Δ_cf >= +8.0 pp`, `Holm p_cf < 0.05`, AND `Δ_ind >= +5.0 pp`:
  1. `forced_L3 > forced_tlast`
  2. `anytime_clr > clr_end`
  3. `anytime_clr > anytime_skip_name`
  4. `anytime_clr > anytime_clr_shuf`
  5. `anytime_clr > static_oracle`
  6. `anytime_clr > static_oracle_z`
- **Family 2 — Matched EMA Mirror & Controller Head-to-Head (8 CF contrasts, Holm-adjusted jointly across all 8):**
  - Mirror timing/static checks (`Δ_cf >= +8.0 pp`, `Holm p_cf < 0.05`, `Δ_ind >= +5.0 pp`):
    - `smol135`: `anytime_ema > ema_end`, `anytime_ema > static_oracle`, `anytime_ema > static_oracle_z`
    - `smol360`: `anytime_ema > ema_end`, `anytime_ema > static_oracle_z`
  - Controller head-to-head (`Δ_cf >= +5.0 pp`, `Holm p_cf < 0.05`, `Δ_ind > 0`):
    - `anytime_clr > anytime_ema` on `smol135`, `smol360`, and `qwen05`.
- **Family 3 — Cross-Scale Replication (`SmolLM2-360M`, 6 CF contrasts, Holm-adjusted jointly across all 6):**
  Same 6 contrasts and thresholds (`Δ_cf >= +8.0 pp`, `Holm p_cf < 0.05`, `Δ_ind >= +5.0 pp`) on `SmolLM2-360M`.
- **Portability Sentinel (`Qwen2.5-0.5B`, non-inferiority warning monitor):**
  Reports `anytime_clr - clr_end` and `anytime_ema - ema_end` (both ind and cf with paired-difference 95% CIs and paired sign-test p-values); flags `portability_warning = True` whenever either metric regresses by `> 5.0 pp`. (Not a formal equivalence proof.)
- **Preregistered Early-Window Diagnostic (logged outside Family 1–3 Holm pools):** `forced_L3 > forced_L10` on all 3 models, quantifying the effect of guaranteed unfolding across layers `3–9` of `t_name`.

### Explicit Numerical Kill Conditions & Decision Precedence
Evaluated deterministically in `score.py`:
1. **Readout gate (precedence 1):** On a model, `forced_all` must beat `static_oracle_z` by `>= +15.0 pp` individual accuracy; otherwise flag `readout_bottleneck = True` and withhold radar-superiority verdicts on that model.
2. **Tiered timing credit on `SmolLM2-135M` (precedence 2):**
   - `timing_causality_135m_pass`: requires Family 1 tests 1, 2, and 3 (`forced_L3 > forced_tlast`, `anytime_clr > clr_end`, `anytime_clr > anytime_skip_name`).
   - `blind_identity_timing_135m_pass`: requires tests 1–4 (adding `anytime_clr > anytime_clr_shuf`).
   - `family1_full_pass`: requires all 6 Family 1 tests (adding `static_oracle` and `static_oracle_z`).
   - Analogous `timing_causality_360m_pass`, `blind_identity_timing_360m_pass`, `family3_full_pass` on `SmolLM2-360M`.
3. **Preview accessibility-only diagnostic (precedence 3):** Evaluated independently of the readout gate and individual-accuracy guard on all three models: if `anytime_clr` increases mean `t_name` layers `6–9` target-block hit rate by `>= +10.0 pp` over `clr_end` while failing counterfactual-pair superiority (`Δ_cf < +8.0 pp` or `Holm p_cf >= 0.05` for `smol135`/`smol360`; `Δ_cf < +8.0 pp` or `raw p_cf >= 0.05` for sentinel `qwen05`), set `preview_accessibility_only_flags[model] = True`. (Note that on `qwen05`, `clr_end` starts near ceiling so this flag records accessibility increase without further CF gain rather than readout failure.)
4. **Controller comparison boundary (precedence 4):** Failing `anytime_clr > anytime_ema` in Family 2 is **inconclusive** (does NOT prove equivalence or Bessel superiority). If `anytime_ema` passes its mirror checks while `anytime_clr` fails or trails, report that linear anytime preview succeeded without requiring Bessel feedback.
5. **Portability warning (precedence 5):** Any `Qwen2.5-0.5B` regression `> 5.0 pp` on ind or cf flags `portability_warning_clr` / `portability_warning_ema = True`.
6. **Compute & memory boundary (precedence 6):** Like v1, this Python harness scans dequantized 3-bit KIVI `cold_blocks_pre` ($O(N_b B)$) and holds unpacked FP32 cold-key shadow tensors (`research_fp32_scan_cache_bytes`) plus per-depth baselines (`anytime_state_bytes = (L + 1) * N_b * 4` bytes). No $O(1)$ retrieval latency or net runtime RAM savings are claimed.
