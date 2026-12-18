# Can a living cold-memory radar let frozen readers find and use archived facts on their own?

## Story Emerging from the Data

Earlier experiments showed that compressed notes survive cold storage inside a language model's folding memory, yet the reader rarely found and used the right note on its own without an explicit reminder. A follow-up audit also uncovered a hidden shortcut in that earlier setup: the relevant note had always sat in the exact same position near the end of archived memory, meaning a trivial "always look at the newest pages" rule would have retrieved it every time.

In this study, we eliminated the fixed recency shortcut and removed all external reminders. We placed eight people and eight distinct facts across randomized depths inside fresh stories, waited until every fact had been archived into compressed cold storage, and created paired stories where two people's answers were swapped so we could verify genuine causal memory use rather than guessing. We then tested a simple hypothesis: if the memory index itself is *alive* — continuously adjusting to steady background noise and building up persistent focus onto whichever archived page suddenly lights up as a question unfolds — can frozen readers spontaneously recover and speak the right fact on their own? We also tested whether our specific nonlinear biological-style update rule actually outperformed a matched simpler running average fed the very same adaptation signal.

**The verdict is mixed and strongly scale-dependent, with an honest null on the specific update rule.** On the smallest reader, the experiment **failed** its pre-registered standard: the living compass pulled the right page into view far more often than static retrieval, yet the tiny reader still failed to turn that recovered page into the right spoken answer most of the time, and both pre-registered mechanistic checks on that reader failed. On the medium reader, the living compass produced substantial gains over standard compressed retrieval, though it fell short of clearing every pre-registered hurdle simultaneously — which also caused the joint cross-model generalization test to fail. On the largest reader — from an entirely different model family, running the exact same locked settings with zero retuning — the living compass **cleared every static and broken-control hurdle in its cross-model generalization test**, recovering most of the gap toward full uncompressed reading while still trailing full attention on both single and swapped accuracy. Crucially, however, our specific nonlinear update rule did **not** beat the matched simpler running average on any of the three readers (leaving the head-to-head controller comparison inconclusive); the simpler adaptive average slightly edged ahead across all three.

Three observed patterns — together with working mechanistic hypotheses that remain to be directly tested — summarize what happened:

1. **Static compressed retrieval gets trapped near the front of memory.** Ordinary compressed indexes recovered facts stored at the very beginning of a story, then collapsed almost completely for facts buried deeper in memory. In our locked runs, adaptive retrieval broke out of that front-only collapse and recovered facts across every depth — though retrieval remained depth-dependent and the very opening slot stayed linked to the opening block of memory.
2. **Adaptive persistence helped strongly on the largest reader, while formal mechanistic gates remained model-dependent.** On the largest reader, removing background-noise habituation or scrambling which archived page received focus caused steep accuracy drops; on the smallest reader, however, the pre-registered causal-identity and habituation gates failed. One working hypothesis is that carrying focus from reading the person's name to reaching the final answer cue bridges two different stages of attention, whereas stateless per-token search resets between them.
3. **Finding a page is not the same as using it, and linear persistence matched nonlinear coupling.** Even when the living compass locked cleanly onto the right page by the end of the question, the smallest reader still frequently stumbled — especially on one of the two question formats, where it often echoed a digit or a name instead of the stored item. Because the living update applies only after each token finishes, a plausible post-hoc hypothesis (not directly instrumented here) is that the tiniest reader needs the right page already open *during* the name token rather than only at the final cue, whereas larger readers could still read the answer cleanly at the cue. Meanwhile, because both the nonlinear update rule and the matched linear average received the exact same adaptation drive and achieved similar recall, this study does not establish an advantage for the specific nonlinear formula over simpler linear persistence.

What this tells us to try next is concrete: first, test opening the locked memory *within* the name token itself (between early matching layers and late readout layers) to see whether that unlocks the smallest reader's gap between finding a page and speaking its answer. Second, keep the matched linear adaptive controller alongside the nonlinear rule as we move toward multi-hop queries, longer contexts, and genuinely fast compressed indexes — since this study prioritized clean causal isolation over runtime speed and scanned unpacked cold keys directly in Python.

---

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · locked confirmatory study.** [Protocol](PROTOCOL.md) · [Panel](panel.py) · [Radar](radar.py) · [Runner](run.py) · [Scorer](score.py) · [Unit suite](test_living_radar.py) · [Raw receipts & hashes](evidence/) · [Reproduction](REPLAY.md).

### Scope & Epistemic Framing

* **Substrate boundary (`dW/dt = 0` vs. `dK/dt ≠ 0`):** All three readers (`HuggingFaceTB/SmolLM2-135M-Instruct`, `HuggingFaceTB/SmolLM2-360M-Instruct`, `Qwen/Qwen2.5-0.5B-Instruct`) are frozen open-weights Transformers (`dW/dt = 0`). The six non-adaptive radars (`centroid`, `box`, `random`, `newest2`, `static_oracle`, `static_oracle_z`) serve as explicit static controls (`dK/dt = 0`). `living_clr` and `living_ema` introduce dynamic cold-memory coupling (`dK/dt ≠ 0`) directly inside pinned `coherence-llm@c365f413f` native M7+M8 `FoldKVCache` (`block_size=16`, `sink_tokens=4`, `window_size=24`, `k_unfold=2`, `cold_bits=3`, `kivi_group_size=16`, `rebase_positions=True`, `index_mode="flat"`).
* **Zero per-model retuning:** One locked hyperparameter set (`K_0=0.5`, `K_min=0.4`, `K_max=20.0`, `eta=1.5`, `gamma=4.0`, `r=20.0`, `beta=5.0`, Weber–Fechner gate `tau=log(2)`, matched EMA passive decay `rho = 1 - 2*eta/r = 0.85`, `eta_ema=1.5`) was fixed on disjoint development histories and evaluated identically on all 3 models across 64 independent counterfactual pairs (128 histories per model, 384 confirmatory histories total).
* **Domain boundary:** Single-hop synthetic entity-to-item recall on 283–331 token prefixes with aggressive eviction (`window_size=24`). Does not establish general long-context reasoning, sub-linear $O(1)$ retrieval latency, net runtime memory reduction in Python, or Lean-proven runtime equivalence.

### Complete 3-Model Results (`N = 64` Counterfactual Pairs = `128` Histories per Model)

Primary outcomes: **Ind** = exact-complete pre-EOS match across 128 histories with pair-clustered 95% CI; **CF** = both `orig` and `swap` histories exact-complete correct across 64 pairs with Wilson 95% CI. Secondary telemetry: **NLL** = mean full-vocabulary target negative log probability (nats); **vHit** = mean fraction of layer/KV-head slots unfolding `val_blk` at the final query token; **vMass** = mean post-softmax attention mass on the answer-bearing token at the final query token; **Lock1** = final top-1 living state `argmax` matches `val_blk` (out of 128; includes 2/3/3 uniform-state ties on `living_clr` and 1/2/1 on `living_ema` across `smol135`/`smol360`/`qwen05`). Article-tolerant counts equaled exact counts for every arm and model (0 article-prefixed rescues). On `qwen05`, `living_clr` still trailed `dense` by `−12.50 pp` individual and `−18.75 pp` counterfactual accuracy.

#### `SmolLM2-135M-Instruct` (`straddled = 12/128`)

| Arm | Type | Ind (`/128`) | Ind 95% CI | CF (`/64`) | CF 95% CI | NLL | vHit | vMass | Lock1 |
|---|---|---:|---|---:|---|---:|---:|---:|---:|
| `dense` | Full attention | 81 (63.3%) | [53.5, 73.1] | 31 (48.4%) | [36.6, 60.4] | 1.961 | 100.0% | 0.0160 | — |
| `forced_span` | Privileged (`k=2`) | 89 (69.5%) | [59.6, 79.4] | 38 (59.4%) | [47.1, 70.5] | 1.965 | 100.0% | 0.0251 | — |
| `centroid` | Static (`dK/dt=0`) | 22 (17.2%) | [8.1, 26.2] | 10 (15.6%) | [8.7, 26.4] | 6.884 | 21.7% | 0.0063 | — |
| `box` | Static (`dK/dt=0`) | 11 (8.6%) | [3.0, 14.2] | 2 (3.1%) | [0.9, 10.7] | 7.221 | 18.9% | 0.0052 | — |
| `random` | Static chance | 0 (0.0%) | [0.0, 0.0] | 0 (0.0%) | [0.0, 5.7] | 10.050 | 11.9% | 0.0014 | — |
| `newest2` | Static recency | 0 (0.0%) | [0.0, 0.0] | 0 (0.0%) | [0.0, 5.7] | 11.694 | 0.0% | 0.0000 | — |
| `static_oracle` | Static scan | 24 (18.8%) | [11.0, 26.5] | 5 (7.8%) | [3.4, 17.0] | 5.691 | 20.1% | 0.0087 | — |
| `static_oracle_z` | Static z-scan (`≡ frozen_clr`) | 27 (21.1%) | [13.0, 29.2] | 6 (9.4%) | [4.4, 19.0] | 5.573 | 19.0% | 0.0094 | — |
| `shuffled_clr` | Broken identity | 11 (8.6%) | [3.9, 13.3] | 0 (0.0%) | [0.0, 5.7] | 8.192 | 10.9% | 0.0043 | 5/128 |
| `nohab_clr` | No temporal baseline | 18 (14.1%) | [5.8, 22.4] | 8 (12.5%) | [6.5, 22.8] | 7.278 | 15.9% | 0.0068 | 16/128 |
| `living_ema` | Matched linear (`dM/dt≠0`) | 34 (26.6%) | [17.1, 36.1] | 11 (17.2%) | [9.9, 28.2] | 5.914 | 57.9% | 0.0129 | 61/128 |
| **`living_clr`** | **Living CLR (`dK/dt≠0`)** | **31 (24.2%)** | **[15.0, 33.5]** | **10 (15.6%)** | **[8.7, 26.4]** | **6.297** | **59.3%** | **0.0122** | **67/128** |

#### `SmolLM2-360M-Instruct` (`straddled = 12/128`)

| Arm | Type | Ind (`/128`) | Ind 95% CI | CF (`/64`) | CF 95% CI | NLL | vHit | vMass | Lock1 |
|---|---|---:|---|---:|---|---:|---:|---:|---:|
| `dense` | Full attention | 108 (84.4%) | [76.5, 92.2] | 50 (78.1%) | [66.6, 86.5] | 0.639 | 100.0% | 0.0279 | — |
| `forced_span` | Privileged (`k=2`) | 108 (84.4%) | [77.2, 91.6] | 48 (75.0%) | [63.2, 84.0] | 0.992 | 100.0% | 0.0303 | — |
| `centroid` | Static (`dK/dt=0`) | 30 (23.4%) | [13.4, 33.4] | 13 (20.3%) | [12.3, 31.7] | 5.768 | 20.9% | 0.0090 | — |
| `box` | Static (`dK/dt=0`) | 23 (18.0%) | [11.3, 24.6] | 2 (3.1%) | [0.9, 10.7] | 5.565 | 19.3% | 0.0079 | — |
| `random` | Static chance | 1 (0.8%) | [0.0, 2.3] | 0 (0.0%) | [0.0, 5.7] | 9.532 | 11.8% | 0.0015 | — |
| `newest2` | Static recency | 0 (0.0%) | [0.0, 0.0] | 0 (0.0%) | [0.0, 5.7] | 11.495 | 0.0% | 0.0000 | — |
| `static_oracle` | Static scan | 54 (42.2%) | [31.7, 52.7] | 19 (29.7%) | [19.9, 41.8] | 3.138 | 22.4% | 0.0172 | — |
| `static_oracle_z` | Static z-scan (`≡ frozen_clr`) | 47 (36.7%) | [26.7, 46.8] | 15 (23.4%) | [14.7, 35.1] | 3.842 | 21.4% | 0.0150 | — |
| `shuffled_clr` | Broken identity | 38 (29.7%) | [20.5, 38.9] | 10 (15.6%) | [8.7, 26.4] | 5.216 | 15.4% | 0.0114 | 5/128 |
| `nohab_clr` | No temporal baseline | 27 (21.1%) | [11.1, 31.0] | 13 (20.3%) | [12.3, 31.7] | 6.458 | 19.8% | 0.0087 | 11/128 |
| `living_ema` | Matched linear (`dM/dt≠0`) | 73 (57.0%) | [47.3, 66.8] | 25 (39.1%) | [28.1, 51.3] | 2.909 | 49.3% | 0.0212 | 52/128 |
| **`living_clr`** | **Living CLR (`dK/dt≠0`)** | **72 (56.2%)** | **[46.6, 65.9]** | **24 (37.5%)** | **[26.7, 49.7]** | **3.100** | **51.4%** | **0.0214** | **52/128** |

#### `Qwen2.5-0.5B-Instruct` (`straddled = 18/128`)

| Arm | Type | Ind (`/128`) | Ind 95% CI | CF (`/64`) | CF 95% CI | NLL | vHit | vMass | Lock1 |
|---|---|---:|---|---:|---|---:|---:|---:|---:|
| `dense` | Full attention | 126 (98.4%) | [96.3, 100.0] | 62 (96.9%) | [89.3, 99.1] | 0.182 | 100.0% | 0.0406 | — |
| `forced_span` | Privileged (`k=2`) | 124 (96.9%) | [93.2, 100.0] | 61 (95.3%) | [87.1, 98.4] | 0.200 | 100.0% | 0.0539 | — |
| `centroid` | Static (`dK/dt=0`) | 22 (17.2%) | [8.1, 26.2] | 10 (15.6%) | [8.7, 26.4] | 5.923 | 22.4% | 0.0125 | — |
| `box` | Static (`dK/dt=0`) | 18 (14.1%) | [6.4, 21.8] | 6 (9.4%) | [4.4, 19.0] | 5.999 | 20.9% | 0.0101 | — |
| `random` | Static chance | 1 (0.8%) | [0.0, 2.3] | 0 (0.0%) | [0.0, 5.7] | 9.211 | 12.3% | 0.0033 | — |
| `newest2` | Static recency | 0 (0.0%) | [0.0, 0.0] | 0 (0.0%) | [0.0, 5.7] | 12.454 | 0.0% | 0.0000 | — |
| `static_oracle` | Static scan | 54 (42.2%) | [32.6, 51.8] | 15 (23.4%) | [14.7, 35.1] | 3.621 | 29.1% | 0.0229 | — |
| `static_oracle_z` | Static z-scan (`≡ frozen_clr`) | 76 (59.4%) | [49.4, 69.3] | 28 (43.8%) | [32.3, 55.9] | 2.483 | 31.6% | 0.0293 | — |
| `shuffled_clr` | Broken identity | 23 (18.0%) | [9.1, 26.8] | 9 (14.1%) | [7.6, 24.6] | 7.900 | 12.2% | 0.0115 | 3/128 |
| `nohab_clr` | No temporal baseline | 39 (30.5%) | [20.1, 40.8] | 15 (23.4%) | [14.7, 35.1] | 4.973 | 52.4% | 0.0243 | 16/128 |
| `living_ema` | Matched linear (`dM/dt≠0`) | 114 (89.1%) | [82.3, 95.8] | 54 (84.4%) | [73.6, 91.3] | 1.008 | 89.3% | 0.0535 | 97/128 |
| **`living_clr`** | **Living CLR (`dK/dt≠0`)** | **110 (85.9%)** | **[78.9, 93.0]** | **50 (78.1%)** | **[66.6, 86.5]** | **0.935** | **90.1%** | **0.0540** | **100/128** |

---

### Locked Preregistered Verdicts & Holm-Adjusted Contrasts

All verdicts were computed deterministically by [score.py](score.py) from [evidence/summary.json](evidence/summary.json) (`mode: "confirmatory"`, exact family sizes `16`, `6`, `24`).

| Gate / Family | Verdict | Summary |
|---|---|---|
| Readout gate (all 3 models) | **PASS** | `forced_span` beat `centroid`/`box` by `+52.3/+60.9 pp` (`smol135`), `+60.9/+66.4 pp` (`smol360`), `+79.7/+82.8 pp` (`qwen05`) |
| Family 1 — Primary Living Recall (`smol135`, 16 tests) | **FAIL (5/16)** | Passed only `random` (ind/cf), `newest2` (ind/cf), `shuffled_clr` (cf); `causal_identity_135m_pass = false`, `homeostasis_135m_pass = false`, `accessibility_only = true` |
| Family 2 — Complete-Controller (`living_clr` vs. `living_ema`, 6 tests) | **FAIL (0/6)** | `inconclusive_no_clr_advantage_established`; `living_ema` led numerically on all 3 models (`-0.8` to `-6.3 pp`). No superiority for Bessel-CLR over matched linear EMA established (and non-significance is not a proof of equivalence). |
| Family 3 — Cross-Model Generalization (`smol360` + `qwen05`, 24 tests) | **PARTIAL (19/24)** | Joint pass `false`: **`qwen05` passed 12/12** (`accessibility_only = false`), **`smol360` passed 7/12** (`accessibility_only = true`, missed Holm-adjusted CF vs `centroid`/`nohab_clr`/`static_oracle_z` and both vs `static_oracle`) |

#### Family 1 (`SmolLM2-135M`, 16 Tests, Holm-Adjusted Jointly; Requires `Δ ≥ +10 pp` & `Holm p < 0.05`)

| Contrast (`living_clr` vs.) | Outcome | Δ (pp) | W / T / L | Raw p | Holm p | Pass |
|---|---|---:|---:|---:|---:|---|
| `centroid` | ind / cf | +7.03 / +0.00 | 17/36/11 · 9/46/9 | 0.3449 / 1.0000 | 1.0000 / 1.0000 | False / False |
| `box` | ind / cf | +15.62 / +12.50 | 19/39/6 · 9/54/1 | 0.0146 / 0.0215 | 0.1610 / 0.1934 | False / False |
| `random` | ind / cf | +24.22 / +15.62 | 21/43/0 · 10/54/0 | 9.54e-7 / 0.00195 | 1.53e-5 / 0.0273 | **True / True** |
| `newest2` | ind / cf | +24.22 / +15.62 | 21/43/0 · 10/54/0 | 9.54e-7 / 0.00195 | 1.53e-5 / 0.0273 | **True / True** |
| `static_oracle` | ind / cf | +5.47 / +7.81 | 16/33/15 · 9/51/4 | 1.0000 / 0.2668 | 1.0000 / 1.0000 | False / False |
| `static_oracle_z` | ind / cf | +3.12 / +6.25 | 16/32/16 · 9/50/5 | 1.0000 / 0.4240 | 1.0000 / 1.0000 | False / False |
| `shuffled_clr` | ind / cf | +15.62 / +15.62 | 19/39/6 · 10/54/0 | 0.0146 / 0.00195 | 0.1610 / 0.0273 | False / **True** |
| `nohab_clr` | ind / cf | +10.16 / +3.12 | 18/37/9 · 10/46/8 | 0.1221 / 0.8145 | 0.9766 / 1.0000 | False / False |

#### Family 2 (`living_clr` vs. `living_ema`, 6 Tests, Holm-Adjusted Jointly; Requires `Δ ≥ +5 pp` & `Holm p < 0.05`)

| Model | Outcome | Δ (pp) | W / T / L | Raw p | Holm p | Pass |
|---|---|---:|---:|---:|---:|---|
| `smol135` | ind / cf | −2.34 / −1.56 | 4/52/8 · 1/61/2 | 0.3877 / 1.0000 | 1.0000 / 1.0000 | False / False |
| `smol360` | ind / cf | −0.78 / −1.56 | 5/54/5 · 3/57/4 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | False / False |
| `qwen05` | ind / cf | −3.12 / −6.25 | 1/57/6 · 1/58/5 | 0.1250 / 0.2188 | 0.7500 / 1.0000 | False / False |

#### Family 3 (Cross-Scale & Cross-Family Generalization, 24 Tests, Holm-Adjusted Jointly; Requires `Δ ≥ +10 pp` & `Holm p < 0.05`)

| Model | Contrast (`living_clr` vs.) | Outcome | Δ (pp) | W / T / L | Raw p | Holm p | Pass |
|---|---|---|---:|---:|---:|---:|---|
| `smol360` | `centroid` | ind / cf | +32.81 / +17.19 | 34/24/6 · 17/41/6 | 8.36e-6 / 0.0347 | 1.00e-4 / 0.1734 | **True** / False |
| `smol360` | `box` | ind / cf | +38.28 / +34.38 | 40/19/5 · 23/40/1 | 7.88e-8 / 2.98e-6 | 1.10e-6 / 3.87e-5 | **True / True** |
| `smol360` | `static_oracle` | ind / cf | +14.06 / +7.81 | 25/26/13 · 14/41/9 | 0.0730 / 0.4049 | 0.2189 / 0.4049 | False / False |
| `smol360` | `static_oracle_z` | ind / cf | +19.53 / +14.06 | 26/30/8 · 15/43/6 | 0.00294 / 0.0784 | 0.0205 / 0.2189 | **True** / False |
| `smol360` | `shuffled_clr` | ind / cf | +26.56 / +21.88 | 31/25/8 · 18/42/4 | 2.94e-4 / 0.00434 | 0.00265 / 0.0261 | **True / True** |
| `smol360` | `nohab_clr` | ind / cf | +35.16 / +17.19 | 34/23/7 · 18/39/7 | 2.53e-5 / 0.0433 | 2.79e-4 / 0.1734 | **True** / False |
| `qwen05` | `centroid` | ind / cf | +68.75 / +62.50 | 49/13/2 · 42/20/2 | 1.18e-12 / 1.13e-10 | 2.59e-11 / 2.25e-9 | **True / True** |
| `qwen05` | `box` | ind / cf | +71.88 / +68.75 | 53/10/1 · 44/20/0 | 6.11e-15 / 1.14e-13 | 1.47e-13 / 2.61e-12 | **True / True** |
| `qwen05` | `static_oracle` | ind / cf | +43.75 / +54.69 | 42/18/4 · 39/21/4 | 5.10e-9 / 3.11e-8 | 8.67e-8 / 4.97e-7 | **True / True** |
| `qwen05` | `static_oracle_z` | ind / cf | +26.56 / +34.38 | 31/26/7 · 29/28/7 | 1.16e-4 / 3.13e-4 | 0.00116 / 0.00265 | **True / True** |
| `qwen05` | `shuffled_clr` | ind / cf | +67.97 / +64.06 | 50/11/3 · 44/17/3 | 5.52e-12 / 2.46e-10 | 1.16e-10 / 4.68e-9 | **True / True** |
| `qwen05` | `nohab_clr` | ind / cf | +55.47 / +54.69 | 45/14/5 · 39/21/4 | 4.21e-9 / 3.11e-8 | 7.58e-8 / 4.97e-7 | **True / True** |

---

### Post-Hoc Descriptive Diagnostics

**PRELIMINARY / EXPLORATORY · post hoc descriptive diagnostics** (recomputed directly from the locked raw receipts in `evidence/*.json`; not additional confirmatory hypotheses).

1. **Front-block bias vs. deeper-slot retrieval (exact hits out of 16 per entity slot `0..7`):**
   * `smol135`: `centroid` `[14, 7, 1, 0, 0, 0, 0, 0]` (`1/96` on slots `2..7`); `living_clr` `[3, 3, 7, 3, 6, 2, 2, 5]` (`25/96` on slots `2..7`, while trailing `centroid` on slots `0..1`, where `living_clr` locked `val_blk` on only `2/16` and `3/16` histories — a post-hoc hypothesis is that a high initial baseline $B_0(0)$ makes doubling harder on block 0, though initial per-block $B_b(0)$ trajectories were not logged).
   * `smol360`: `centroid` `[16, 7, 5, 1, 0, 0, 0, 1]` (`7/96` on slots `2..7`); `living_clr` `[12, 10, 12, 10, 8, 6, 4, 10]` (`50/96` on slots `2..7`).
   * `qwen05`: `centroid` `[16, 6, 0, 0, 0, 0, 0, 0]` (`0/96` on slots `2..7`); `living_clr` `[14, 14, 15, 15, 14, 11, 12, 15]` (`82/96` on slots `2..7`); `living_ema` `[12, 15, 16, 15, 15, 12, 14, 15]` (`87/96` on slots `2..7`).
2. **Retrieval vs. utilization gap on `SmolLM2-135M`:**
   * Conditioned on `living_clr` having final top-1 `argmax` equal to `val_blk` (`Lock1`, which includes `2`/`3`/`3` uniform-state ties on `smol135`/`smol360`/`qwen05`): `smol135` answered correctly on only **24/67 (35.8%)** despite `95.4%` mean final-token `vHit` on its 43 locked misses (where `vMass` dropped to `0.0123` vs `0.0272` on hits); by contrast, `smol360` answered **43/52 (82.7%)** and `qwen05` answered **90/100 (90.0%)** when locked.
   * Template split on `smol135`: `living_clr` rose from `12/64` (`static_oracle_z`) to `23/64` on `entry` (`Entry: Name -> Item.`), but fell from `15/64` to `8/64` on `key` (`Key: Name = Item.`). Across all **43** locked misses on `smol135` (`29` on `key`, `14` on `entry`), `13` emitted `"1"` (all `13` on `key`) and `10` echoed the queried name (`8` on `key`, `2` on `entry`). Because living updates apply *after* token `t`, a post-hoc hypothesis (not directly measured, as telemetry records final-query accessibility rather than name-token accessibility) is that `SmolLM2-135M` often needs the target block unfolded already during the name token (as in `forced_span`, which achieved `49/64` on `entry` and `40/64` on `key`), whereas `Qwen2.5-0.5B` and `SmolLM2-360M` mostly read the answer cleanly once unlocked at the final cue.
3. **Comparing `living_clr` and `living_ema` (descriptive):**
   * `living_clr` had final top-1 `argmax` equal to `val_blk` slightly more often than `living_ema` on `smol135` (`67` vs `61`) and `qwen05` (`100` vs `97`, with lower NLL `0.935` vs `1.008`), and tied on `smol360` (`52` vs `52`). At the individual-history level, exact-correctness flags of `living_clr` and `living_ema` agreed on `113/128` (`smol135`), `117/128` (`smol360`), and `120/128` (`qwen05`) histories.
   * On locked histories, mean absolute top-1 selection bias above the controller's neutral reference ($5\log(K_{\max}/K_0)$ vs $5 M_{\max}$) was `4.39` vs `6.22` (`smol135`), `2.17` vs `3.03` (`smol360`), and `7.06` vs `11.72` (`qwen05`). Note that absolute top-1 bias depends on each controller's floor/reference level (`K_min=0.4` adds `-1.12` to unstimulated blocks in `living_clr`, whereas `M_min=0.0` stays at `0.0` in `living_ema`), so the hypothesis that stronger effective reinforcement accounts for `living_ema`'s small numerical edge remains post-hoc and untested.
4. **Block-boundary straddling (`name_blk != val_blk`):**
   * On `qwen05` (`18` straddled histories), both `living_clr` and `living_ema` solved **14/18 (77.8%)** (vs `0/18` for `centroid`/`box` and `6/18` for `static_oracle_z`). On `smol360` (`12` straddled histories), `living_clr` solved **8/12** (`living_ema` `7/12`, `centroid` `4/12`, `box` `0/12`). On `smol135` (`12` straddled histories), `living_clr` solved **0/12** (`forced_span` `10/12`).

---

### Honest Compute, Latency & Memory Accounting

Per [PROTOCOL.md](PROTOCOL.md) §4.5, **this Python implementation does NOT claim $O(1)$ retrieval latency or net runtime memory savings.** `living_clr`, `living_ema`, `nohab_clr`, `shuffled_clr`, `static_oracle`, and `static_oracle_z` scan dequantized 3-bit KIVI `cold_blocks_pre` ($O(N_b B)$) and hold unpacked FP32 cold-key copies in RAM (`research_fp32_scan_cache_bytes`) to batch all 22 FoldKV lanes cleanly. Hypothetical metadata savings from omitting `centroid`/`box` tensors (`radar_meta_bytes`) are separated explicitly from measured runtime cache bytes.

| Model | Prefix / Blocks | `FoldKVCache` Total (MiB) | Cold 3-bit Payload (MiB) | `radar_meta` (MiB) | Research FP32 Scan Cache (MiB) | Living State (B) | Pass-1 Wall (s) | Pass-2 `-O` Wall (s) | Pass-1 Single-Lane `living_clr` / `centroid` (ms, pair 0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `smol135` | 297–331 / 16–18 | 31.34 | 7.07 | 1.53 | 6.11 | 139.1 | 1,361.8 | 1,190.6 | 2,444 / 2,132 |
| `smol360` | 297–331 / 16–18 | 55.71 | 12.57 | 2.72 | 10.87 | 139.1 | 1,902.1 | 1,765.2 | 2,857 / 2,791 |
| `qwen05` | 283–318 / 15–18 | 16.05 | 3.58 | 0.77 | 3.10 | 132.2 | 1,259.3 | 1,168.1 | 2,014 / 1,362 |

*(Cache figures above are mean per-history prefix-cache backing bytes recorded before the query, converted to MiB = bytes / $2^{20}$ from `summary.json` `mean_cache_bytes`; exact raw byte counts are in [evidence/summary.json](evidence/summary.json) and full Pass-1 & Pass-2 timing breakdowns are in [evidence/timing.json](evidence/timing.json).)*

---

### Provenance, Adversarial Audit & Byte-Exact Replay

* **Pre-run locked commit:** `cd834b27530e89c6052178335a22638d5882cdd1` (clean local branch `research/foldcore-living-radar`).
* **Pre-run source bundle SHA-256 (`git archive HEAD living_radar`):** `dabd87e7aa785e2f2b1f21aec9c7185f8e600a934f93cedf7b9aaba4b8d3e4f7`.
* **Confirmatory panel SHA-256 (`seed=20261217`, `n_pairs=64`):** `c153ba711dee925885ea5bc1855122e7106305a76c600740f4afb2ed9adbf86b`.
* **Pinned FoldKV source:** `coherence-llm@c365f413f` loaded from `.local/llm` (runtime-asserted on every run).
* **Model manifests verified before inference:** [bridge/MODELS.sha256](../bridge/MODELS.sha256) (`SmolLM2-135M` & `SmolLM2-360M`) and [donors/models.json](../donors/models.json) (`Qwen2.5-0.5B`).
* **Independent adversarial audit (`gpt-6.3-astra` referee):** Pre-run code/protocol reviews (R1/R2 prior to commit `cd834b27`, recorded in session logs rather than bundled inside `evidence/`) closed token-0 schedule parity, confirmatory family-size guards, EOS-truncated scoring, target-vocabulary separation, and explicit readout-gate precedence. A post-run cold-start audit independently reconstructed all 4,608 pre-EOS replies, all 36 model-arm summaries, all 46 Holm-adjusted sign tests, all 6 sidecars, locked archive digests, and byte-identical `evidence/summary.json` (`64,889` bytes, `0 P0`), and flagged two reporting calibrations (qualifying Qwen's Family-3-only pass and recasting uninstrumented mechanistic explanations as hypotheses) plus five precision/wording edits, all incorporated into this report and [REPLAY.md](REPLAY.md) without altering locked code, protocol, or evidence.
* **Bit-exact `-B` vs. `-B -O` deterministic replay (`3,048,482` raw bytes, 100% identical):**
  * [evidence/smol135.json](evidence/smol135.json) — `31c63b704377ebb14633b62fc57b26a1fad00d3cff2d5e6a5b968e0f66da2f38` (`1,018,015` B)
  * [evidence/smol360.json](evidence/smol360.json) — `b56c4e6d6f91d870f115fa0df73441a07d92fbe3585ab2ae1f070f1207fdab07` (`1,006,828` B)
  * [evidence/qwen05.json](evidence/qwen05.json) — `445f03f7ce0a8c5d1ef769ed7ded871d645130959b3326ee11e36132c8c2a0ce` (`1,023,639` B)
  * [evidence/summary.json](evidence/summary.json) — `aa531c30babd5c103eaf3c764425fbca831cd86b0cfc9fe9cede36e8c75927ed` (identical under `python3 -B` and `python3 -B -O`)
  * [evidence/replay.json](evidence/replay.json) — `82108314a6bfec486e5f4b5eaf20c762df38c0aeace56199035808f42c03fd9b`
  * [evidence/timing.json](evidence/timing.json) — `f689d7b6a06ac78bfd4afb7add17e974c95706d3a828b7acf21bec235dfa6d6e`
