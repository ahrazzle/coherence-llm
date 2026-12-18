# Does within-token memory awakening cure the smallest reader's recall gap?

## Story Emerging from the Data

Our earlier living-memory study left behind a sharp mystery: the smallest frozen reader could often find the right compressed page by the end of a question, yet it still failed to speak the stored answer most of the time. Because the memory compass waited until each word finished moving through every layer before unlocking the matching archived page, we tested two linked hypotheses on a fresh, much larger set of randomized counterfactual stories across all three models:

1. **Timing causality:** Does the smallest reader genuinely need the right archived page open *earlier* — while it is still reading the person's name — rather than waiting until the final answer cue?
2. **Blind within-token awakening:** Can a zero-knob, architecture-agnostic **event-gated anytime preview** — accumulating clues layer-by-layer inside each word and temporarily opening a page the moment it crosses a clear contrast threshold, while still committing memory state only once at the end of the word — automatically unlock that early window and improve spontaneous recall over end-of-token living memory?

**The outcome is a crystal-clear split verdict: the isolated forced early-timing test passed decisively on the smallest reader, while the composite timing-causality gate and blind within-token awakening failed cleanly across the board.**

First, our matched forced-timing ladder confirmed that guaranteeing early access to the right page during the middle-early layers of the person's name helps the smallest reader substantially. Guaranteeing the right page early during the name rescued a large share of counterfactual pairs compared with guaranteeing the exact same page only at the final cue (when the static scan could still find the page on some histories before onset, just without a guarantee) — and even outperformed reading the entire uncompressed story, plausibly by shielding the tiny reader from distracting background prose. By contrast, no early-name timing advantage was established on the medium reader or the largest reader; both read the answer reliably even when guaranteed access began only at the final cue.

Second, however, our blind within-token preview **failed** to realize that gain on fresh confirmatory names — failing the composite timing-causality standard and performing slightly *worse* than plain end-of-token living memory on both smaller readers, while staying close to unchanged on the largest reader. Meanwhile, our head-to-head comparison between the nonlinear biological-style update rule and the matched simpler linear running average remained **inconclusive** (the linear rule nudged slightly ahead under anytime preview and tied identically under end-of-token memory on the largest reader).

**Why did blind within-token preview succeed in early development trials yet fail on fresh confirmatory stories?** Two patterns in the recorded results point to the main cause and a concrete hypothesis:

1. **Early signal insufficiency on fresh names:** On the small set of common names used in development, an early matching layer in the smallest reader fired strongly enough to cross the activation threshold right before the critical reading window. On the larger pool of fresh confirmatory names, that early layer fired far less reliably — so three-quarters of fresh confirmatory histories failed to wake before the early reading window had already closed.
2. **Non-name preview drop (and a working hypothesis):** Our surgical ablation that ran previews on every word *except* the person's name still performed noticeably worse than plain end-of-token living memory on both smaller readers. A plausible working hypothesis — not directly proven by the saved per-token telemetry — is that enabling previews on ordinary prompt scaffolding words before the name allowed spurious early matches to perturb the cached representations before the person's name even arrived.

**What this settles — and what to do next.** Together with our separate development-only competition pilot (exploratory session runs, not backed by locked receipts in this bundle, where the nonlinear Bessel feedback did not beat a matched no-feedback control even under heavy three-way competition, while logarithmic readout compression beat unbounded linear persistence and slow decay got jammed by irrelevant distractors), this cleanly closes the current exploratory fork:

- **Do not ship mid-pass layer-by-layer preview** into the production folding cache. Plain **end-of-token living memory** outperformed anytime preview on every model here, and on this cleaner, zero-sink-leak panel it delivered strong gains over static cold scanning across all three readers — reaching near-dense counterfactual recall on the largest reader with zero per-model tuning.
- **Move forward into Track B (Fast Sub-Linear Long-Context Living Index)** built on empirically promising **end-of-token Weber–Fechner homeostasis with logarithmic readout** (plus testing active lateral suppression to prevent stale distractor hangover), rather than adding within-token preview complexity or claiming an unverified Bessel advantage.

---

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · locked confirmatory study.** [Protocol](PROTOCOL.md) · [Panel](panel.py) · [Radar](radar.py) · [Runner](run.py) · [Scorer](score.py) · [Unit suite](test_v2a.py) · [Raw receipts & hashes](evidence/) · [Reproduction](REPLAY.md).

### Scope & Epistemic Framing

* **Substrate boundary (`dW/dt = 0` vs. `dK/dt ≠ 0`):** Frozen open-weights Transformers (`HuggingFaceTB/SmolLM2-135M-Instruct`, `HuggingFaceTB/SmolLM2-360M-Instruct`, `Qwen/Qwen2.5-0.5B-Instruct`; `dW/dt = 0`) paired with pinned `coherence-llm@c365f413f` native M7+M8 `FoldKVCache` (`block_size=16`, `sink_tokens=4`, `window_size=24`, `k_unfold=2`, `cold_bits=3`, `kivi_group_size=16`, `rebase_positions=True`, `index_mode="flat"`). Static radars (`static_oracle`, `static_oracle_z`) serve as explicit `dK/dt = 0` controls against active `dK/dt ≠ 0` end-of-token and event-gated anytime living controllers (`clr_end`, `ema_end`, `anytime_clr`, `anytime_ema`, `anytime_clr_shuf`, `anytime_skip_name`).
* **Fresh confirmatory panel:** `seed = 20261218` (`panel_sha256 = d940012c4a30da3318583714ac7a6f5aebf2376970341c79aaf7910a4577a5a7`), `N = 128` independent counterfactual pairs (`256` histories per model, `768` total confirmatory histories), strictly disjoint from dev seeds (`101`, `202`) and v1 confirmatory seed (`20261217`), with `4..18` neutral leading pad words ensuring zero sink-marker leakage and randomizing all 8 entity slots.
* **Domain boundary:** Single-hop synthetic entity-to-item recall on 279–347 token prefixes with aggressive eviction (`window_size=24`). Does not claim general long-context reasoning, sub-linear $O(1)$ retrieval latency, net runtime memory reduction in Python, or Lean-proven runtime equivalence.

### Complete 3-Model Results (`N = 128` Counterfactual Pairs = `256` Histories per Model)

Primary outcome: **CF** = both `orig` and `swap` histories exact-complete pre-EOS correct across `128` pairs (Wilson 95% CI). Effect-size guard: **Ind** = exact-complete pre-EOS match across `256` histories (pair-clustered 95% CI). Secondary telemetry: **NLL** = mean full-vocabulary target negative log probability (nats); **L6–9** = mean target-block unfold hit rate across layers `6–9` of `t_name`; **vHit** = mean target-block unfold hit rate across all layers at `t_last`; **vMass** = mean post-softmax attention mass on the answer-bearing token at `t_last`; **Wake (`medL`)** = histories where the target block crossed the preview contrast gate on `t_name` and median first wake layer. Article-tolerant counts equaled exact counts on every arm and model (`0` article rescues).

#### `SmolLM2-135M-Instruct` (`L = 30`, prefixes `299–347`, blocks `16–19`, `straddled = 32/256`)

| Arm | Ind (`/256`) | Ind 95% CI | CF (`/128`) | CF 95% CI | NLL | L6–9 | vHit | vMass | Wake (`medL`) |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| `dense` | 151 (59.0%) | [52.2, 65.8] | 53 (41.4%) | [33.2, 50.1] | 2.227 | 100.0% | 100.0% | 0.0173 | — |
| `forced_all` | 212 (82.8%) | [77.9, 87.7] | 90 (70.3%) | [61.9, 77.5] | 1.621 | 100.0% | 100.0% | 0.0299 | — |
| `forced_L0` | 208 (81.2%) | [76.2, 86.3] | 87 (68.0%) | [59.5, 75.4] | 1.721 | 100.0% | 100.0% | 0.0302 | — |
| **`forced_L3`** | **206 (80.5%)** | **[75.2, 85.7]** | **86 (67.2%)** | **[58.7, 74.7]** | **1.735** | **100.0%** | **100.0%** | **0.0302** | — |
| `forced_L10` | 149 (58.2%) | [51.1, 65.3] | 55 (43.0%) | [34.7, 51.6] | 3.218 | 13.3% | 100.0% | 0.0230 | — |
| `forced_tlast` | 148 (57.8%) | [50.6, 65.1] | 56 (43.8%) | [35.5, 52.4] | 3.233 | 13.3% | 100.0% | 0.0229 | — |
| `static_oracle` | 50 (19.5%) | [14.1, 25.0] | 10 (7.8%) | [4.3, 13.8] | 5.649 | 13.7% | 18.9% | 0.0090 | — |
| `static_oracle_z` | 50 (19.5%) | [13.8, 25.3] | 13 (10.2%) | [6.0, 16.6] | 5.679 | 13.3% | 18.3% | 0.0094 | — |
| `clr_end` | 98 (38.3%) | [31.4, 45.2] | 29 (22.7%) | [16.3, 30.6] | 5.215 | 13.7% | 67.5% | 0.0163 | — |
| `ema_end` | 96 (37.5%) | [30.6, 44.4] | 28 (21.9%) | [15.6, 29.8] | 5.034 | 14.8% | 66.8% | 0.0166 | — |
| `anytime_clr` | 73 (28.5%) | [22.1, 34.9] | 19 (14.8%) | [9.7, 22.0] | 6.040 | 17.0% | 61.7% | 0.0146 | 199/256 (L18) |
| `anytime_ema` | 88 (34.4%) | [27.9, 40.9] | 22 (17.2%) | [11.6, 24.7] | 5.754 | 16.8% | 62.9% | 0.0154 | 199/256 (L18) |
| `anytime_clr_shuf` | 77 (30.1%) | [23.4, 36.7] | 22 (17.2%) | [11.6, 24.7] | 6.097 | 14.8% | 62.6% | 0.0134 | 203/256 (L8) |
| `anytime_skip_name` | 80 (31.2%) | [25.2, 37.3] | 16 (12.5%) | [7.8, 19.3] | 5.928 | 16.1% | 62.5% | 0.0145 | — |

#### `SmolLM2-360M-Instruct` (`L = 32`, prefixes `299–347`, blocks `16–19`, `straddled = 32/256`)

| Arm | Ind (`/256`) | Ind 95% CI | CF (`/128`) | CF 95% CI | NLL | L6–9 | vHit | vMass | Wake (`medL`) |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| `dense` | 213 (83.2%) | [78.0, 88.4] | 94 (73.4%) | [65.2, 80.3] | 0.650 | 100.0% | 100.0% | 0.0273 | — |
| `forced_all` | 227 (88.7%) | [84.7, 92.6] | 101 (78.9%) | [71.0, 85.1] | 0.791 | 100.0% | 100.0% | 0.0319 | — |
| `forced_L0` | 227 (88.7%) | [84.3, 93.0] | 104 (81.2%) | [73.6, 87.1] | 0.782 | 100.0% | 100.0% | 0.0323 | — |
| `forced_L3` | 231 (90.2%) | [86.2, 94.3] | 107 (83.6%) | [76.2, 89.0] | 0.887 | 100.0% | 100.0% | 0.0311 | — |
| `forced_L10` | 224 (87.5%) | [82.8, 92.2] | 103 (80.5%) | [72.8, 86.4] | 1.042 | 23.9% | 100.0% | 0.0308 | — |
| `forced_tlast` | 225 (87.9%) | [83.4, 92.3] | 102 (79.7%) | [71.9, 85.7] | 1.129 | 23.9% | 100.0% | 0.0311 | — |
| `static_oracle` | 104 (40.6%) | [34.0, 47.2] | 27 (21.1%) | [14.9, 29.0] | 3.448 | 18.9% | 21.9% | 0.0161 | — |
| `static_oracle_z` | 109 (42.6%) | [35.6, 49.5] | 33 (25.8%) | [19.0, 34.0] | 3.716 | 23.9% | 21.2% | 0.0150 | — |
| `clr_end` | 147 (57.4%) | [50.1, 64.7] | 56 (43.8%) | [35.5, 52.4] | 2.878 | 21.7% | 56.9% | 0.0218 | — |
| `ema_end` | 151 (59.0%) | [51.8, 66.1] | 57 (44.5%) | [36.2, 53.2] | 2.746 | 22.3% | 57.0% | 0.0227 | — |
| `anytime_clr` | 136 (53.1%) | [45.9, 60.3] | 48 (37.5%) | [29.6, 46.1] | 3.288 | 19.7% | 52.4% | 0.0205 | 191/256 (L18) |
| `anytime_ema` | 144 (56.2%) | [49.2, 63.3] | 51 (39.8%) | [31.8, 48.5] | 3.196 | 19.7% | 52.9% | 0.0211 | 189/256 (L18) |
| `anytime_clr_shuf` | 140 (54.7%) | [47.4, 62.0] | 52 (40.6%) | [32.5, 49.3] | 3.450 | 17.9% | 50.9% | 0.0197 | 198/256 (L8) |
| `anytime_skip_name` | 134 (52.3%) | [45.3, 59.4] | 45 (35.2%) | [27.4, 43.8] | 3.512 | 22.1% | 50.5% | 0.0206 | — |

#### `Qwen2.5-0.5B-Instruct` (`L = 24`, prefixes `279–330`, blocks `15–18`, `straddled = 28/256`, Portability Sentinel)

| Arm | Ind (`/256`) | Ind 95% CI | CF (`/128`) | CF 95% CI | NLL | L6–9 | vHit | vMass | Wake (`medL`) |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| `dense` | 252 (98.4%) | [96.6, 100.0] | 125 (97.7%) | [93.3, 99.2] | 0.124 | 100.0% | 100.0% | 0.0421 | — |
| `forced_all` | 253 (98.8%) | [97.5, 100.0] | 125 (97.7%) | [93.3, 99.2] | 0.114 | 100.0% | 100.0% | 0.0580 | — |
| `forced_L0` | 252 (98.4%) | [96.9, 100.0] | 124 (96.9%) | [92.2, 98.8] | 0.154 | 100.0% | 100.0% | 0.0583 | — |
| `forced_L3` | 252 (98.4%) | [96.9, 100.0] | 124 (96.9%) | [92.2, 98.8] | 0.140 | 100.0% | 100.0% | 0.0583 | — |
| `forced_L10` | 253 (98.8%) | [97.5, 100.0] | 125 (97.7%) | [93.3, 99.2] | 0.146 | 40.8% | 100.0% | 0.0579 | — |
| `forced_tlast` | 251 (98.0%) | [96.4, 99.7] | 123 (96.1%) | [91.2, 98.3] | 0.173 | 40.8% | 100.0% | 0.0579 | — |
| `static_oracle` | 106 (41.4%) | [34.4, 48.4] | 32 (25.0%) | [18.3, 33.2] | 3.698 | 26.7% | 27.2% | 0.0219 | — |
| `static_oracle_z` | 152 (59.4%) | [52.4, 66.4] | 56 (43.8%) | [35.5, 52.4] | 2.480 | 40.8% | 30.0% | 0.0280 | — |
| `clr_end` | 238 (93.0%) | [89.2, 96.7] | 114 (89.1%) | [82.5, 93.4] | 0.730 | 39.5% | 92.7% | 0.0549 | — |
| `ema_end` | 238 (93.0%) | [89.2, 96.7] | 114 (89.1%) | [82.5, 93.4] | 0.774 | 40.2% | 91.6% | 0.0547 | — |
| `anytime_clr` | 235 (91.8%) | [87.8, 95.8] | 112 (87.5%) | [80.7, 92.2] | 0.855 | 82.6% | 91.3% | 0.0541 | 241/256 (L4) |
| `anytime_ema` | 237 (92.6%) | [88.8, 96.4] | 113 (88.3%) | [81.6, 92.8] | 0.765 | 82.7% | 90.9% | 0.0546 | 241/256 (L4) |
| `anytime_clr_shuf` | 184 (71.9%) | [65.6, 78.2] | 74 (57.8%) | [49.2, 66.0] | 2.211 | 19.4% | 91.7% | 0.0453 | 210/256 (L6) |
| `anytime_skip_name` | 233 (91.0%) | [86.9, 95.1] | 110 (85.9%) | [78.9, 90.9] | 0.845 | 41.9% | 91.5% | 0.0540 | — |

---

### Locked Preregistered Verdicts & Holm-Adjusted Contrasts

Recomputed deterministically by [score.py](score.py) in [evidence/summary.json](evidence/summary.json) (`mode: "confirmatory"`, exact family sizes `6`, `8`, `6`).

| Gate / Verdict | Result | Summary |
|---|---|---|
| Readout gate (`forced_all − static_oracle_z ≥ 15 pp` ind) | **PASS (3/3)** | `smol135`: `+63.28 pp`; `smol360`: `+46.09 pp`; `qwen05`: `+39.45 pp` |
| Family 1 — Primary Anytime Awakening (`smol135`, 6 tests) | **FAIL (1/6)** | `forced_L3 > forced_tlast` **PASSED** (`+23.44 pp` CF, `Holm p = 3.62e-6`); all 5 blind `anytime_clr` contrasts **FAILED** (`timing_causality_135m_pass = false`, `blind_identity_timing_135m_pass = false`, `family1_full_pass = false`) |
| Family 2 — EMA Mirror & CLR vs. EMA H2H (8 tests) | **FAIL (0/8)** | `ema_135m_mirror_pass = false`, `ema_360m_mirror_pass = false`, `clr_vs_ema_h2h_status = "inconclusive_no_clr_advantage_established"` (`anytime_ema` led numerically on all 3 models: `−2.34`, `−2.34`, `−0.78 pp` CF) |
| Family 3 — Cross-Scale Replication (`smol360`, 6 tests) | **FAIL (1/6)** | Only `anytime_clr > static_oracle` passed (`+16.41 pp` CF, `Holm p = 0.00639`); `forced_L3 > forced_tlast` null (`+3.91 pp`, `Holm p = 0.9053`); `timing_causality_360m_pass = false`, `family3_full_pass = false` |
| Preview accessibility-only flags | `smol135: false`, `smol360: false`, `qwen05: true` | On `smol135`/`smol360`, `anytime_clr` failed to raise `L6–9` hit rate by `≥ 10 pp` (`+3.4 pp` / `−1.9 pp`); on sentinel `qwen05`, `L6–9` jumped `+43.1 pp` (`39.5% → 82.6%`) with `clr_end` already near ceiling (`89.1%` CF) |
| Qwen portability sentinel (`> 5 pp` regression warning) | **NO WARNING** | `clr`: `−1.56 pp` CF (`[-6.9, +3.8]`, `p = 0.7744`), `−1.17 pp` ind (`[-4.1, +1.8]`); `ema`: `−0.78 pp` CF (`[-5.9, +4.3]`, `p = 1.0000`), `−0.39 pp` ind (`[-3.4, +2.6]`). *(Not a formal equivalence proof.)* |

#### Family 1 (`SmolLM2-135M`, 6 CF Tests, Joint Holm; Requires `Δ_cf ≥ +8 pp`, `Holm p_cf < 0.05`, `Δ_ind ≥ +5 pp`)

| Contrast | Δ CF (pp) | CF 95% CI | CF W/T/L | Raw p (CF) | Holm p (CF) | Δ Ind (pp) | Pass |
|---|---:|---|---:|---:|---:|---:|---|
| `forced_L3` vs `forced_tlast` | +23.44 | [+14.9, +32.0] | 34/90/4 | 6.04e-07 | 3.62e-06 | +22.66 | **True** |
| `anytime_clr` vs `clr_end` | −7.81 | [−15.5, −0.1] | 8/102/18 | 0.0755 | 0.3776 | −9.77 | False |
| `anytime_clr` vs `anytime_skip_name` | +2.34 | [−2.2, +6.9] | 6/119/3 | 0.5078 | 1.0000 | −2.73 | False |
| `anytime_clr` vs `anytime_clr_shuf` | −2.34 | [−9.4, +4.7] | 9/107/12 | 0.6636 | 1.0000 | −1.56 | False |
| `anytime_clr` vs `static_oracle` | +7.03 | [−0.2, +14.3] | 16/105/7 | 0.0931 | 0.3776 | +8.98 | False |
| `anytime_clr` vs `static_oracle_z` | +4.69 | [−2.8, +12.2] | 15/104/9 | 0.3075 | 0.9224 | +8.98 | False |

#### Family 2 (EMA Mirror & Controller Head-to-Head, 8 CF Tests, Joint Holm)

| Model | Contrast | Δ CF (pp) | CF 95% CI | CF W/T/L | Raw p (CF) | Holm p (CF) | Δ Ind (pp) | Pass |
|---|---|---:|---|---:|---:|---:|---:|---|
| `smol135` | `anytime_ema` vs `ema_end` | −4.69 | [−12.5, +3.1] | 10/102/16 | 0.3269 | 1.0000 | −3.12 | False |
| `smol135` | `anytime_ema` vs `static_oracle` | +9.38 | [+1.7, +17.0] | 19/102/7 | 0.0290 | 0.2027 | +14.84 | False |
| `smol135` | `anytime_ema` vs `static_oracle_z` | +7.03 | [−0.9, +14.9] | 18/101/9 | 0.1221 | 0.7325 | +14.84 | False |
| `smol360` | `anytime_ema` vs `ema_end` | −4.69 | [−13.1, +3.7] | 12/98/18 | 0.3616 | 1.0000 | −2.73 | False |
| `smol360` | `anytime_ema` vs `static_oracle_z` | +14.06 | [+3.9, +24.2] | 32/82/14 | 0.0114 | 0.0908 | +13.67 | False |
| `smol135` | `anytime_clr` vs `anytime_ema` | −2.34 | [−6.9, +2.2] | 3/119/6 | 0.5078 | 1.0000 | −5.86 | False |
| `smol360` | `anytime_clr` vs `anytime_ema` | −2.34 | [−9.7, +5.0] | 10/105/13 | 0.6776 | 1.0000 | −3.12 | False |
| `qwen05` | `anytime_clr` vs `anytime_ema` | −0.78 | [−4.8, +3.3] | 3/121/4 | 1.0000 | 1.0000 | −0.78 | False |

#### Family 3 (`SmolLM2-360M` Cross-Scale Replication, 6 CF Tests, Joint Holm)

| Contrast | Δ CF (pp) | CF 95% CI | CF W/T/L | Raw p (CF) | Holm p (CF) | Δ Ind (pp) | Pass |
|---|---:|---|---:|---:|---:|---:|---|
| `forced_L3` vs `forced_tlast` | +3.91 | [−2.0, +9.8] | 10/113/5 | 0.3018 | 0.9053 | +2.34 | False |
| `anytime_clr` vs `clr_end` | −6.25 | [−13.7, +1.2] | 8/104/16 | 0.1516 | 0.6064 | −4.30 | False |
| `anytime_clr` vs `anytime_skip_name` | +2.34 | [−4.0, +8.7] | 10/111/7 | 0.6291 | 1.0000 | +0.78 | False |
| `anytime_clr` vs `anytime_clr_shuf` | −3.12 | [−10.9, +4.7] | 11/102/15 | 0.5572 | 1.0000 | −1.56 | False |
| `anytime_clr` vs `static_oracle` | +16.41 | [+7.2, +25.6] | 30/89/9 | 0.00107 | 0.00639 | +12.50 | **True** |
| `anytime_clr` vs `static_oracle_z` | +11.72 | [+2.1, +21.3] | 28/87/13 | 0.0275 | 0.1377 | +10.55 | False |

#### Preregistered Early-Window Diagnostic (`forced_L3` vs. `forced_L10`, Guaranteed Unfolding Across Layers `3–9` of `t_name`)

* `smol135`: **+24.22 pp CF** (`[+15.3, +33.1]`, `W/T/L = 36/87/5`, `raw p = 7.84e-07`) and **+22.27 pp ind** (`raw p = 1.28e-09`).
* `smol360`: `+3.12 pp CF` (`[−2.6, +8.9]`, `W/T/L = 9/114/5`, `raw p = 0.4240`) and `+2.73 pp ind` (`raw p = 0.3018`).
* `qwen05`: `−0.78 pp CF` (`[−2.3, +0.7]`, `W/T/L = 0/127/1`, `raw p = 1.0000`) and `−0.39 pp ind` (`raw p = 1.0000`).

---

### Post-Hoc Descriptive Diagnostics

**PRELIMINARY / EXPLORATORY · post hoc descriptive diagnostics** (recomputed directly from `evidence/*.json`; outside preregistered confirmatory families).

1. **Early-signal insufficiency on fresh confirmatory names (`smol135` wake-layer distribution):**
   * On `smol135` `anytime_clr`, only **64/256 (25.0%)** of confirmatory histories woke early (`L ≤ 9`, top early layers: `L3` `26`, `L2` `24`, `L1` `4`), whereas **135/256 (52.7%)** woke late (`L ≥ 10`, top late layers: `L18` `115`, `L19` `13`) and `57/256` never woke. Conditioned on wake timing (outcome-adjacent, non-causal), `smol135` exact accuracy was `25/64 (39.1%)` for early wakes vs `38/135 (28.1%)` for late wakes (`anytime_ema`: `30/61 = 49.2%` early vs `46/138 = 33.3%` late). On `qwen05`, by contrast, `222/256 (86.7%)` woke early (`L4` `129`, `L3` `60`, `L2` `25`), yet `clr_end` was already at `93.0%` ind / `89.1%` CF.
2. **Non-name preview interference (`anytime_skip_name` vs. `clr_end`):**
   * Because `anytime_skip_name` disables previews on `t_name` while keeping them active on all other query tokens, comparing it against `clr_end` isolates non-name preview harm: `smol135` dropped **`−10.16 pp` CF (`raw p = 0.0146`) / `−7.03 pp` ind (`raw p = 0.0213`)**, `smol360` dropped **`−8.59 pp` CF (`raw p = 0.0266`) / `−5.08 pp` ind (`raw p = 0.0807`)**, and `qwen05` shifted `−3.12 pp` CF (`raw p = 0.3438`).
3. **End-of-token living radar replication on this larger, zero-sink-leak panel (`clr_end` & `ema_end` vs. `static_oracle_z`):**
   * `smol135`: `clr_end` `+12.50 pp` CF (`raw p = 0.0070`) / `+18.75 pp` ind (`raw p = 6.74e-05`); `ema_end` `+11.72 pp` CF (`raw p = 0.0201`) / `+17.97 pp` ind (`raw p = 2.17e-04`).
   * `smol360`: `clr_end` `+17.97 pp` CF (`raw p = 6.06e-04`) / `+14.84 pp` ind (`raw p = 0.00219`); `ema_end` `+18.75 pp` CF (`raw p = 5.36e-04`) / `+16.41 pp` ind (`raw p = 6.36e-04`).
   * `qwen05`: `clr_end` and `ema_end` both reached **`93.0%` ind / `89.1%` CF** (`238/256` and `114/128`), beating `static_oracle_z` by **`+45.31 pp` CF (`raw p < 7.66e-14`) / `+33.59 pp` ind (`raw p < 1.34e-13`)**.

---

### Honest Compute, Latency & Memory Accounting

Per [PROTOCOL.md](PROTOCOL.md) §4.6, **no $O(1)$ retrieval latency or net runtime RAM reduction is claimed in this Python harness.** Living and static-oracle arms scan dequantized 3-bit KIVI `cold_blocks_pre` ($O(N_b B)$) and cache unpacked FP32 cold-key tensors (`research_fp32_scan_cache_bytes`) alongside per-depth baselines (`anytime_state_bytes = (L + 1) * N_b * 4` bytes).

| Model | Prefix / Blocks | `FoldKVCache` Total (MiB) | Cold 3-bit Payload (MiB) | `radar_meta` (MiB) | Research FP32 Scan Cache (MiB) | EoT State (B) | Anytime State (B) | Pass-1 Wall (s) | Pass-2 `-O` Wall (s) | Pass-1 Single-Lane `anytime_clr` / `clr_end` (ms, pair 0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `smol135` | 299–347 / 16–19 | 32.34 | 7.33 | 1.58 | 6.34 | 144.2 | 2,234.9 | 1,789.7 | 855.5 | 1,395 / 1,257 |
| `smol360` | 299–347 / 16–19 | 57.49 | 13.02 | 2.82 | 11.26 | 144.2 | 2,379.1 | 2,356.5 | 1,614.1 | 2,206 / 1,986 |
| `qwen05` | 279–330 / 15–18 | 16.30 | 3.66 | 0.79 | 3.17 | 135.1 | 1,689.1 | 1,754.9 | 1,051.4 | 1,630 / 1,523 |

*(Cache figures are mean per-history prefix-cache backing bytes recorded before the query, converted to MiB = bytes / $2^{20}$ from [evidence/summary.json](evidence/summary.json). `EoT State (B)` and `Anytime State (B)` report theoretical persistent-state requirements (`2 * N_b * 4` vs. `(1 + L) * N_b * 4` bytes); the Python research harness allocates per-depth baseline/snapshot containers uniformly across all lanes including end-of-token lanes. Full Pass-1 & Pass-2 timings are in [evidence/timing.json](evidence/timing.json).)*

---

### Provenance, Adversarial Audit & Byte-Exact Replay

* **Pre-run locked commit:** `90742bfb4f8567033cc2e697fc53f6b62b520d5f` (clean local branch `research/foldcore-living-radar-v2`).
* **Pre-run source bundle SHA-256 (`git archive HEAD living_radar_v2a`):** `9bfd4b43e9d959c496284912d6bbda05125cef3fb7fc5c2d3ad1a967198f71c9`.
* **Confirmatory panel SHA-256 (`seed=20261218`, `n_pairs=128`):** `d940012c4a30da3318583714ac7a6f5aebf2376970341c79aaf7910a4577a5a7`.
* **Pinned FoldKV source:** `.local/llm` import resolution is runtime-asserted inside `run.py`; the 34 exported package files were independently verified against `coherence-llm@c365f413f` out-of-band (not hash-authenticated inside `run.py`).
* **Model manifests verified before inference:** [bridge/MODELS.sha256](../bridge/MODELS.sha256) and [donors/models.json](../donors/models.json).
* **Independent adversarial audit (`gpt-6.3-astra` referee):** Pre-run reviews (R1/R2 prior to `90742bf`, recorded in session logs) closed 2 P1s (pair-shared shuffle seed across `orig`/`swap`, decoupled CF-only accessibility diagnostic across all 3 models) and 3 P2s (dev filler collision, layers `3–9` wording, paired-difference 95% CIs) with `0 P0, 0 P1, 0 P2` (`APPROVE FOR LOCK`). A post-run cold-start audit independently decoded all `10,752` pre-EOS replies, verified all 42 arm summaries, all 20 Holm-adjusted tests, all 6 sidecars, all 13 model-file hashes, `8,002,778` identical replay bytes, and byte-identical `evidence/summary.json` (`0 P0`), flagging two reporting calibrations (distinguishing passed A1 from the failed composite timing gate, framing pre-name interference as a hypothesis, and exact wake-layer wording) plus four precision/clarity notes, all incorporated without touching locked code, protocol, or evidence.
* **Bit-exact `-B` vs. `-B -O` deterministic replay (`8,002,778` raw bytes, 100% identical):**
  * [evidence/smol135.json](evidence/smol135.json) — `ec8997ae36ad412c7c4e06ab2f10c70b7ee23c7f77f54bd5a3a3d792b58d2ba7` (`2,674,164` B)
  * [evidence/smol360.json](evidence/smol360.json) — `6f01c027f9505024a638667eaf3b633725885092d72df711614c0fb7eafeecab` (`2,654,295` B)
  * [evidence/qwen05.json](evidence/qwen05.json) — `93720ba17893ab3533fa7840bb086422e0739368c86dc1a6397faddeea1db7dc` (`2,674,319` B)
  * [evidence/summary.json](evidence/summary.json) — `ba4b4c45fdfd5486a643b4eadfacebef7b7ef9e4cb43d64ee579daf1ca3404a4` (identical under `python3 -B` and `python3 -B -O`)
  * [evidence/replay.json](evidence/replay.json) — `6d8c37535af0707c68e540342726514f78ce855fd8f6730c5e804b8f2fb61479`
  * [evidence/timing.json](evidence/timing.json) — `f086308c3faaca25feca3c9c4110d758d65178b03d63e8bec432602b0eaefab1`
