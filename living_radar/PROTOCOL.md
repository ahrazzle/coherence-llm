# Living FoldKV Cold-Memory Radar — Preregistered Protocol

**Status:** `PRELIMINARY / EXPLORATORY` (locked prior to confirmatory inference).  
**Scope:** Frozen open-weights Transformers (`dW/dt = 0`) paired with an active, dynamic cold-memory coupling lattice (`dK/dt ≠ 0` under canonical `CLR` + Weber–Fechner log-ratio homeostasis) operating directly inside native `FoldKVCache` (M7+M8 with 3-bit KIVI cold storage and Gate 17D content-frame position re-basing). Static checkpoints and non-adaptive radars serve as explicit static controls (`dK/dt = 0`).

---

## 1. Scientific Question & Hypotheses

Prior streaming tests (`stream/`, `recall/`) established that cold-archived FoldKV states survive 3-bit quantization and Gate 17D re-basing, yet spontaneous native attention failed to retrieve and use the right cold block without an external reminder — and the relevant block had always occupied the penultimate cold slot, leaving a trivial recency shortcut.

This study eliminates all positional and reminder shortcuts on fresh, randomized, counterfactual-swapped multi-entity histories across **three frozen models from two independent architectures** (`SmolLM2-135M-Instruct`, `SmolLM2-360M-Instruct`, `Qwen2.5-0.5B-Instruct`) using **one single locked parameter set with zero per-model tuning**.

### Core Mechanism (`living_clr`, `dK/dt ≠ 0`)
All FoldKV arms share identical prefix compression (`block_size=16`, `sink_tokens=4`, `window_size=24`, `k_unfold=2`, `cold_bits=3`, `kivi_group_size=16`, `rebase_positions=True`, `index_mode="flat"`), untouched model weights, identical queries, and zero external reminders or task knowledge.

During causal token-by-token processing of the query and greedy generation (`t = 0, 1, ...`), each cold block $b \in \{0, \dots, N_b - 1\}$ carries two scalar states (8 bytes/block): a running homeostatic baseline $B_b$ and a living coupling $K_b > 0$.

1. **Per-head z-normalized cold-key matching:** At layer $\ell$, for each query head $(h, g)$ and cold block $b$, compute the max pre-RoPE dot product against the 3-bit dequantized cold keys $s_{\ell,h,g,b} = \max_{\tau \in b} (q_{\text{pre}} \cdot k_{\text{pre},\tau}) / \sqrt{d_h}$, then standardize across blocks within each head:
   $$z_{\ell,h,g,b} = \frac{s_{\ell,h,g,b} - \mu_{\ell,h,g}}{\sigma_{\ell,h,g} + 10^{-6}}.$$
   Each KV head selects its top-$k$ (`k=2`) blocks by $\max_g z_{\ell,h,g,b} + \beta \log(K_b / K_0)$, sorted chronologically for Gate 17D re-basing.
2. **Collective cross-layer sharpness drive:** Across all heads and layers of token $t$, accumulate blind selectivity-weighted block resonance:
   $$D_b(t) = \sum_{\ell, h, g} \bigl(\max(0,\, z^{(1)}_{\ell,h,g} - z^{(2)}_{\ell,h,g})\bigr)^2 \, \mathrm{softmax}_b(3 z_{\ell,h,g}).$$
3. **Weber–Fechner log-ratio homeostasis (2× doubling gate):** On token $t = 0$ of the query stream, initialize $B_b(0) = D_b(0)$. For $t \ge 1$, compute scale-invariant relative contrast with $\varepsilon = \max(0.5,\, \mathrm{median}_j B_j(t-1))$:
   $$r_b(t) = \log\!\frac{D_b(t) + \varepsilon}{B_b(t-1) + \varepsilon}, \qquad c_b(t) = \max\!\bigl(0,\; r_b(t) - \mathrm{median}_j r_j(t) - \log 2\bigr).$$
   Update $B_b(t) = \frac{t}{t+1} B_b(t-1) + \frac{1}{t+1} D_b(t)$. If a new cold block is archived mid-stream, initialize its $K = K_0$ and $B = \mathrm{median}_j B_j$.
4. **Canonical CLR coupling update (`Foundation/Rung0_Substrate/CLR.lean`):**
   $$K_b(t+1) = \mathrm{clip}\!\left(K_b(t) + \eta\left[\gamma\,c_b(t)\,\frac{I_1(K_b(t))}{I_0(K_b(t))} - \frac{2 K_b(t)}{r}\right],\; K_{\min},\; K_{\max}\right).$$

**Locked parameters (frozen from dev, identical across all 3 models and all templates):**
$K_0 = 0.5$, $K_{\min} = 0.4$, $K_{\max} = 20.0$, $\eta = 1.5$, $\gamma = 4.0$, $r = 20.0$, $\beta = 5.0$.

---

## 2. Experimental Arms (12 Arms, Shared Prefix Cache)

| Arm | Type | Scientific Role |
|---|---|---|
| `dense` | Full attention | Native model competence reference (no eviction) |
| `forced_span` | Privileged reference | Unfolds true `[n_blk, v_blk]` (`k=2`) — verifies cold storage & native readout |
| `centroid` | Static (`dK/dt = 0`) | Existing FoldKV default (`ir_centroid_clean`) |
| `box` | Static (`dK/dt = 0`) | Existing FoldKV `content_ir_box` radar |
| `random` | Static chance | Seeded uniform random `k=2` cold blocks |
| `newest2` | Static shortcut | Always unfolds `[N_b - 2, N_b - 1]` (recency shortcut check) |
| `static_oracle` | Static exhaustive | Per-token 3-bit pre-RoPE scan, raw GQA `amax` |
| `static_oracle_z` | Static exhaustive (`≡ frozen_clr, η=0`) | Per-token 3-bit pre-RoPE scan, per-head z-GQA `amax` |
| `shuffled_clr` | Broken causal identity | Identical CLR dynamics fed deranged `c_b` (`(b + shift) % N_b`, zero fixed points) |
| `nohab_clr` | Ablation (no temporal baseline) | Identical token-0 skip and CLR ODE driven by instantaneous spatial median reference $\log\frac{D_b(t) + m(t)}{2 m(t)}$ where $m(t)=\max(0.5,\mathrm{median}_j D_j(t))$, same $\tau=\log 2$ |
| `living_ema` | Matched linear controller | Identical `D_b`, Weber–Fechner `c_b`, z-GQA, and matched passive latent decay $\rho = 1 - 2\eta/r = 0.85$: $M_b(t+1) = 0.85 M_b(t) + 1.5 c_b(t)$, bias $5.0 M_b$ |
| `living_clr` | Living CLR (`dK/dt ≠ 0`) | Proposed Weber–Fechner canonical CLR cold-memory radar |

---

## 3. Confirmatory Panel & Anti-Shortcut Guarantees

- **Strict dev separation:** All 24 confirmatory names and 32 confirmatory items have strict whole-word separation from every development name (`Alice..Henry`), development item (`apple..palace`), development filler word, and confirmatory filler word; the 12 confirmatory prose filler sentences are distinct fresh sentences disjoint from the 6 development filler sentences (ordinary background prose words may recur between filler pools). All names and items are verified single-token (with leading space) in both SmolLM2 and Qwen2.5 tokenizers.
- **Sample size:** **64 independent counterfactual pairs (128 histories)** evaluated identically on each of the 3 models (**384 total confirmatory histories**, 192 independent model-pair units).
- **Randomization & balance:**
  - 8 distinct people with 8 distinct items per history.
  - Queried person uniformly balanced across all 8 entity slots `0..7` (`8` pairs per slot) and across 2 templates (`entry`: `Entry: {n} -> {v}.` / `Answer: Entry: {n} ->`; `key`: `Key: {n} = {v}.` / `Answer: Key: {n} =`, `32` pairs each).
  - Randomized leading padding (`0..10` words), randomized inter-entry filler selection and extra-sentence position, and two trailing-delay counts (`3` vs `4` filler sentences) so block index (for slots `1..7`; slot `0` maps to early block `0`), intra-block token offset `0..15`, sequence length, and boundary straddling vary across pairs with zero `<pad>` tokens. Note that on a few Qwen pairs the `"Entry:"` marker of slot `0` may land inside the 4-token sink while every entity name and answer value token remains strictly cold.
  - Programmatic assertion: all 8 entity names and answer values sit strictly inside cold archived blocks (`>= SINK_TOKENS` and `< cold_end_pos`) and every target/swap answer block sits strictly before `n_archived_blocks - 2` (outside the `newest2` recency window).
- **Privileged reference (`forced_span`):** When `name_blk != val_blk`, unfolds `[name_blk, val_blk]`. When `name_blk == val_blk` and `val_blk` is absent from the oracle top-2, keeps the strongest non-target oracle candidate in slot 0 and places `val_blk` in slot 1 (preserving `k=2`).
- **Paired counterfactual swap:** Each pair `(orig, swap)` has identical names, fillers, block boundaries, token offsets, and query; only the queried person's item is swapped with another person's item residing in a **strictly different** cold block (`v_blk_target != v_blk_other`).

---

## 4. Endpoints, Statistical Plan & Kill Conditions

### Scoring Rule (Complete Greedy Reply, Zero Candidate Filtering)
Generate 3 greedy tokens (`do_sample=False`, full vocabulary head untouched). Truncate generated token IDs at the first model-defined EOS token (`eos_token_ids`) before decoding with `skip_special_tokens=False` (preserving exact pre-EOS token boundaries and rejecting replies that begin with EOS). A response is scored **exact-complete correct** iff the pre-EOS decoded reply begins (after optional whitespace) with the exact target item word followed immediately by one of the registered boundary delimiters (`.`, `,`, `;`, `:`, whitespace/newline, or end-of-text) — case-insensitive exact word match, rejecting prefix fragments or article-prefixed detours on the primary score (article-tolerant score is logged as a secondary diagnostic).

### Statistical Unit, Confirmatory Guard & Multiplicity Control
- Independent unit: **counterfactual pair** (`N = 64` per model). Individual-history accuracy reports pair-clustered 95% confidence intervals (from pair means in `{0, 0.5, 1.0}`); counterfactual-pair accuracy reports exact Wilson 95% intervals.
- **Strict confirmatory guard:** `score.py` issues confirmatory pass/fail verdicts ONLY when all three registered models (`smol135`, `smol360`, `qwen05`) are present with identical clean Git lock (`commit` + `pre_run_bundle_sha256`), identical `panel_sha256`, `split == "confirmatory"`, `seed == 20261217`, `n_pairs == 64`, and exact family sizes `16`, `6`, `24`. Partial or dev runs require `--exploratory` and emit `confirmatory_verdicts: null`.
- Two primary pair-level outcomes:
  1. **Individual-history accuracy** (pair sum in `{0, 1, 2}` compared by two-sided exact paired sign test dropping tied pairs).
  2. **Counterfactual-pair exact accuracy** (`1` iff BOTH `orig` and `swap` are exact-complete correct, `0` otherwise; two-sided exact paired sign / McNemar test dropping ties).
- **Family 1 — Primary Living Recall (`SmolLM2-135M`, 8 contrasts × 2 primary outcomes = 16 tests, Holm-adjusted jointly across all 16):**
  `living_clr` vs `{centroid, box, random, newest2, static_oracle, static_oracle_z, shuffled_clr, nohab_clr}`.
  - **Pass criterion:** Positive net gain $\ge +10$ percentage points AND Holm-adjusted $p < 0.05$ on **both** individual accuracy and counterfactual-pair accuracy against every control in Family 1.
- **Family 2 — Complete-Controller Comparison: `living_clr` vs. `living_ema` (3 models × 2 primary outcomes = 6 tests, Holm-adjusted jointly):**
  Compares the complete `living_clr` controller (nonlinear Bessel ODE + logarithmic readout + clipping) against the complete `living_ema` controller (matched passive latent decay $\rho = 0.85$, identical drive & homeostasis) on `SmolLM2-135M`, `SmolLM2-360M`, and `Qwen2.5-0.5B`. Note that this compares the two complete controllers and does not isolate the Bessel nonlinearity alone.
  - **Pass criterion:** Positive net gain $\ge +5$ percentage points AND Holm-adjusted $p < 0.05$ on both outcomes.
- **Family 3 — Zero-Tuning Cross-Scale & Cross-Family Generalization (`SmolLM2-360M` and `Qwen2.5-0.5B`, 2 models × 6 key controls `{centroid, box, static_oracle, static_oracle_z, shuffled_clr, nohab_clr}` × 2 outcomes = 24 tests, Holm-adjusted jointly):**
  - **Pass criterion:** Positive net gain $\ge +10$ percentage points AND Holm-adjusted $p < 0.05$ on both outcomes.

### Secondary Telemetry & Honest Cost Accounting
Recorded per history and arm: full-vocabulary target NLL (nats), target-block unfold hit rate at the final query token across all layers, actual post-softmax attention mass on the answer-bearing token at the final query token across all layers, final `K`/`M` top-1 block lock accuracy, mean `|dK/dt|`, participation ratio `PR(K)`, measured `FoldKVCache` backing bytes, measured research FP32 scan-cache overhead, and single-lane + batched wall-clock latency.

### Explicit Numerical Kill Conditions & Decision Precedence
Evaluated deterministically inside `score.py`:
1. **Readout-competence gate (precedence 1):** On a given model, `forced_span` must beat BOTH `centroid` and `box` by $\ge +15.0$ pp on individual accuracy. If violated on a model, flag `readout_bottleneck = True` for that model and withhold radar-superiority claims on it.
2. **Causal-identity & homeostasis gates (precedence 2):** On `SmolLM2-135M`, `living_clr` must clear Family 1 against `shuffled_clr` ($\ge +10$ pp, Holm $p < 0.05$ on both outcomes) to claim causal block-identity dependence, and against `nohab_clr` ($\ge +10$ pp, Holm $p < 0.05$ on both outcomes) to claim homeostatic-habituation necessity. Failing either kills that mechanistic claim.
3. **Accessibility-only kill (precedence 3):** If `living_clr` increases `mean_val_blk_hit_rate` by $\ge +10$ pp over `static_oracle` on a model while failing counterfactual-pair accuracy ($\Delta_{\text{cf}} < +10$ pp or Holm $p \ge 0.05$), classify that model as an accessibility-only gain.
4. **Controller-comparison boundary (precedence 4):** Failing Family 2 (`living_clr` vs `living_ema`) is **inconclusive** (does NOT prove equivalence, and does NOT establish `living_clr` superiority over `living_ema`). Only contrasts that explicitly pass their Holm-adjusted thresholds earn confirmatory credit; do not over-claim Bessel nonlinearity when Family 2 does not pass.
5. **Compute & memory boundary:** Do not claim asymptotic $O(1)$ long-context scan savings or net runtime memory reduction in this Python implementation: `living_clr` scans 3-bit KIVI `cold_blocks_pre` ($O(N_b B)$ like `static_oracle`) and caches unpacked FP32 cold-key tensors in RAM for fast batched evaluation; any hypothetical metadata saving from omitting `centroid`/`box` tensors (`radar_meta_bytes`) is reported strictly separately from measured runtime memory.
