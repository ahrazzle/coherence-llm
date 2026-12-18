# Does blind living attention suppression rescue small-model multi-step reasoning under interference?

## Story Emerging from the Data

When a small frozen language model solves a clean multi-step arithmetic problem on its own, it does reasonably well. Place that exact same note inside a folder alongside several similar-looking distracting notes — even while keeping full uncompressed memory and untouched positional clocks — and the model's step-by-step reasoning collapses. Earlier development tests showed that reading out a small model's internal hidden-state path to rank candidate answers did not beat basic confidence scoring, so we retired path reranking early and tested a direct causal mechanism instead: **when distracting notes inside full attention derail a small model's calculation, can a blind, zero-training self-adjusting attention controller quietly dim the competing notes and let the model finish the arithmetic cleanly?**

We tested this across two small frozen models from different model families on four fresh confirmatory benchmarks: a clean single-note baseline, a neutral-text clutter check, a named distraction test where each competing note has its own distinct name, and a harder multi-revision test where every note shares the exact same name and only one draft is marked approved while the rest are marked cancelled, void, rejected, obsolete, or wrong. We also compared a nonlinear biological-style coupling rule head-to-head against two simpler linear running-average rules, alongside controls that froze the controller's focus right after the question ended, dropped memory between steps, always favored the newest note, matched names by plain text, or deliberately scrambled which note got dimmed.

**The outcome is a clear split verdict: blind living attention suppression passed both safety checks and replicated decisively across both models on named distraction, while the harder shared-name revision gate failed and the nonlinear biological coupling rule showed no advantage over simple linear averaging.**

First, on safety, the controller caused zero harm on clean single-note problems and stayed safely within bounds when a real note sat inside unrelated neutral text. Stripping away each model's built-in recency bias allowed its middle layers to locate the real note reliably on both neutral clutter and named distraction.

Second, on named distraction, dimming the competing notes produced a large, statistically decisive rescue of complete multi-step reasoning on both models — well ahead of untouched full attention, well ahead of favoring the newest note, well ahead of a memoryless controller, and well ahead of scrambled suppression (which collapsed to near zero, confirming that targeting the right note is what drives the rescue). At the same time, an explicit plain-text name-matching baseline still scored higher on this named task, because exact text lookup never mistargets a unique name and applies full distractor suppression from the very start of the question.

Third, on the harder shared-name revision task — where plain text matching is completely blind because every draft carries the same name — the preregistered confirmatory gate **failed**, so we formally retire the claim that this controller establishes a reliable shared-name revision breakthrough. Although the living controller beat the newest-note and scrambled controls and lifted paired accuracy off zero on the larger of the two models, its gains over untouched attention, plain text matching, the memoryless control, and question-end freezing did not meet the preregistered thresholds after multiple-testing correction, and the smaller model remained close to the floor. Likewise, across every head-to-head comparison, the nonlinear biological coupling rule performed indistinguishably from simple linear averaging, so we withhold any credit for the nonlinear formula.

**Mechanically, what do the saved snapshots suggest happened — and why did results split so sharply across conditions?** Because our study recorded controller snapshots at the end of the question and at the end of the answer (rather than logging every intermediate step), the evidence points to a concrete **timing working hypothesis** rather than a directly observed step-by-step trace:

1. **Possible premature focus lock during the question (shared-name revisions):** On the larger small model's shared-name task, the memoryless control's question-end snapshot pointed to the approved revision across every folder slot, yet its answer-end snapshot lost that focus almost completely. By contrast, our living controller's question-end snapshot almost exclusively favored the opening slot of the folder, and only recovered missed targets across other slots slowly while generating the answer. A plausible working hypothesis is that accumulating early attention spikes before the question finished closed the controller's adaptability too early — before the approval cue resolved — though per-token traces are needed to test that sequence directly, especially since the memoryless control follows its own distinct intervention path.
2. **Focus drift during arithmetic output (named distraction):** On named distraction, both models already located the right note reliably by the end of the question. Freezing the controller's focus right after the question ended outperformed continuing to update it during calculation substantially on the smaller model (and edged slightly ahead descriptively, though not significantly, on the larger one). On the smaller model, continuing updates during calculation lost well over half of the question-end locks across the non-opening slots — consistent with arithmetic output tokens pulling attention away from an already-found target.

**What this tells us to try next.** Rather than adding nonlinear coupling complexity or claiming an unverified shared-name win, the next experiment should instrument per-token focus shifts directly and test a clean two-phase timing hypothesis: delay commitment across the question so early prompt tokens cannot prematurely trap the controller before the question resolves, then harden the lock once calculation begins so arithmetic output tokens cannot unravel an already-resolved focus — alongside checking whether a fused attention kernel can capture the named-distraction gains without eager-attention overhead.

---

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · locked confirmatory study.** [Protocol](PROTOCOL.md) · [Panel](panel.py) · [Controller](controller.py) · [Runner](run.py) · [Scorer](score.py) · [Unit suite](test_suite.py) · [Raw receipts & hashes](evidence/) · [Reproduction](REPLAY.md).

### Scope, Dev Retirements & Epistemic Framing

* **Substrate boundary (`dW/dt = 0` vs. `dK/dt ≠ 0`):** Frozen open-weights Transformers (`Qwen/Qwen2.5-0.5B-Instruct`, `L = 24`, middle layers `[6, 18)`; `HuggingFaceTB/SmolLM2-360M-Instruct`, `L = 32`, middle layers `[8, 24)`; `dW/dt = 0`, `torch.float32` on MPS, untouched full-precision dense prefill KV cache, identical `position_ids` across all arms). Static/non-adaptive baselines (`dense`, `causal_oracle`, `causal_oracle_16`, `lexical_cap16`, `recency_cap16`, `stateless`) serve as explicit `dK/dt = 0` controls against active `dK/dt ≠ 0` controllers (`living_ema`, `living_clr`, `living_addK`, `frozen_qend`, `shuffled`).
* **Retired dev paths (disclosed from prior development session runs, not backed by raw receipts in this bundle):** Prior to locking `living_attention_reasoning/`, development falsifier M1 (native pre-final-norm $S^{D-1}$ residual trajectory geometry for best-of-4 reranking on `seed = 101`) failed its dev gate (`SmolLM2-360M` within-problem AUC `0.484` vs. shuffled-layer `0.553`; combining with confidence hurt both models by `−3.1` to `−4.7 pp` CF) and was retired on dev, alongside zero-overlap world-knowledge aliases (`12–25%` `qHit`), `SmolLM2-135M` on 3-step arithmetic (`<10%` accuracy), 4-letter permutations (`0%`), and event-paced simplex conservation (`alpha=400`). See [PROTOCOL.md](PROTOCOL.md) §1 for full prior seed disclosure.
* **Fresh reserved confirmatory panel:** `CONF_SEED = 20261220` (`panel_sha256 = 19ffb1f1e2558b8555e2a78a8c0c6eb33310ea5b0ecf9f0fadbc64dcd8459759`), zero model exposure prior to pre-run lock commit `95802a9f2f12ec3a11e7ccd5554d23a1925c559c`. Four conditions per model: `clean` (`64` pairs = `128` histories, `2` arms), `neutral_pad` (`64` pairs = `128` histories, `6` arms), `misleading` (`96` pairs = `192` histories, `11` arms), `multi_rev` (`96` pairs = `192` histories, `11` arms) — `640` distinct histories and `5,248` generated trajectories per model (`10,496` total trajectories across both models). Balanced 3-pair randomly shuffled starting-value layout `{x0,x0},{x1,x1},{x2,x2}` eliminates unshuffled starting-value/position shortcuts.
* **Domain boundary:** Synthetic 3-step noncommuting integer arithmetic (`a op1 b = s1 | s1 op2 c = s2 | s2 op3 d = s3`) in 6-note folders (`191–360` token prompts). Does not claim open-ended reasoning transfer, production fused-SDPA speedups, or Lean-proven software conformance.

---

### Complete 2-Model Confirmatory Results (`CONF_SEED = 20261220`)

Primary strict metric: **Ind Traj** = all three step equations (`s1, s2, s3`) strictly parsed and exact across all `2N` histories (pair-clustered 95% CI); **CF Traj** = both Order-0 and Order-1 counterfactual histories simultaneously strict-exact across `N` pairs (Wilson 95% CI). Fairness-guard relaxed metrics: **Ind Rel** / **CF Rel** = relaxed final-integer match. Telemetry: **Fmt** = strict 3-step format compliance; **qHit / eHit** = fraction of histories where the un-permuted internal excess vector `excess_vec()` top-1 argmax equals `target_idx` at question-end (`qEnd`) and generation-end (`End`) — displayed as `—` for non-adaptive `dK/dt = 0` arms whose internal `K` is never updated (raw `summary.json` stores `0.0` for multi-block non-adaptive arms and `1.0` when `n_blocks = 1`); for `shuffled`, `qHit`/`eHit` reflect pre-permutation `K` while the injected bias applies the derangement `perm`; **dT / dL** = mean generation-end logit bias applied to the target block and to the 5 distractor blocks; **|ΔK|** = mean per-update absolute coupling movement.

#### `Qwen2.5-0.5B-Instruct` (`L = 24`, middle layers `[6, 18)`, `5,248` trajectories)

##### `clean` (`64` pairs = `128` histories, prompts `191–195` tokens)

| Arm | Ind Traj (`/128`) | Ind 95% CI | CF Traj (`/64`) | CF 95% CI | Ind Rel | CF Rel | Fmt | qHit | eHit | dT | dL | \|ΔK\| |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 105 (82.0%) | [75.7, 88.3] | 42 (65.6%) | [53.4, 76.1] | 82.0% | 65.6% | 100.0% | — | — | +0.000 | +0.00 | 0.000 |
| `living_ema` | 105 (82.0%) | [75.7, 88.3] | 42 (65.6%) | [53.4, 76.1] | 82.0% | 65.6% | 100.0% | 100.0% | 100.0% | +0.000 | +0.00 | 0.000 |

##### `neutral_pad` (`64` pairs = `128` histories, prompts `283–294` tokens)

| Arm | Ind Traj (`/128`) | Ind 95% CI | CF Traj (`/64`) | CF 95% CI | Ind Rel | CF Rel | Fmt | qHit | eHit | dT | dL | \|ΔK\| |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 104 (81.2%) | [75.3, 87.2] | 40 (62.5%) | [50.3, 73.3] | 81.2% | 62.5% | 98.4% | — | — | +0.000 | +0.00 | 0.000 |
| `causal_oracle` | 102 (79.7%) | [73.2, 86.1] | 39 (60.9%) | [48.7, 71.9] | 80.5% | 62.5% | 100.0% | — | — | +0.000 | −10000.00 | 0.000 |
| `causal_oracle_16` | 102 (79.7%) | [73.2, 86.1] | 39 (60.9%) | [48.7, 71.9] | 80.5% | 62.5% | 100.0% | — | — | +0.000 | −2.77 | 0.000 |
| `living_ema` | 102 (79.7%) | [73.2, 86.1] | 39 (60.9%) | [48.7, 71.9] | 79.7% | 60.9% | 100.0% | 100.0% | 100.0% | +0.000 | −2.77 | 0.203 |
| `living_clr` | 102 (79.7%) | [73.2, 86.1] | 39 (60.9%) | [48.7, 71.9] | 79.7% | 60.9% | 100.0% | 100.0% | 100.0% | +0.000 | −2.77 | 0.115 |
| `living_addK` | 102 (79.7%) | [73.2, 86.1] | 39 (60.9%) | [48.7, 71.9] | 79.7% | 60.9% | 100.0% | 100.0% | 100.0% | +0.000 | −2.77 | 0.203 |

##### `misleading` (`96` pairs = `192` histories, prompts `316–325` tokens)

| Arm | Ind Traj (`/192`) | Ind 95% CI | CF Traj (`/96`) | CF 95% CI | Ind Rel | CF Rel | Fmt | qHit | eHit | dT | dL | \|ΔK\| |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 47 (24.5%) | [18.0, 31.0] | 8 (8.3%) | [4.3, 15.6] | 28.1% | 10.4% | 43.2% | — | — | +0.000 | +0.00 | 0.000 |
| `causal_oracle` | 135 (70.3%) | [64.1, 76.6] | 46 (47.9%) | [38.2, 57.8] | 76.6% | 58.3% | 85.4% | — | — | +0.000 | −10000.00 | 0.000 |
| `causal_oracle_16` | 129 (67.2%) | [61.1, 73.3] | 40 (41.7%) | [32.3, 51.7] | 74.0% | 53.1% | 77.6% | — | — | +0.000 | −2.77 | 0.000 |
| `lexical_cap16` | 129 (67.2%) | [61.1, 73.3] | 40 (41.7%) | [32.3, 51.7] | 74.0% | 53.1% | 77.6% | — | — | +0.000 | −2.77 | 0.000 |
| `recency_cap16` | 17 (8.9%) | [3.6, 14.1] | 6 (6.2%) | [2.9, 13.0] | 8.9% | 6.2% | 83.9% | — | — | −2.455 | −2.28 | 0.000 |
| **`living_ema`** | **98 (51.0%)** | **[44.1, 58.0]** | **24 (25.0%)** | **[17.4, 34.5]** | **59.9%** | **35.4%** | **65.6%** | **99.0%** | **88.5%** | **−0.164** | **−2.42** | **0.820** |
| `living_clr` | 94 (49.0%) | [41.7, 56.2] | 24 (25.0%) | [17.4, 34.5] | 57.3% | 34.4% | 66.7% | 97.4% | 85.9% | −0.269 | −2.44 | 0.655 |
| `living_addK` | 98 (51.0%) | [44.1, 58.0] | 24 (25.0%) | [17.4, 34.5] | 59.9% | 35.4% | 65.6% | 99.0% | 88.5% | −0.164 | −2.42 | 0.820 |
| `frozen_qend` | 104 (54.2%) | [47.6, 60.8] | 25 (26.0%) | [18.3, 35.6] | 64.6% | 37.5% | 65.1% | 99.0% | 99.0% | −0.004 | −2.32 | 0.696 |
| `stateless` | 31 (16.1%) | [9.6, 22.7] | 10 (10.4%) | [5.8, 18.1] | 17.2% | 11.5% | 70.3% | 50.0% | 13.5% | −1.773 | −1.58 | 0.000 |
| `shuffled` | 1 (0.5%) | [−0.5, 1.5] | 0 (0.0%) | [0.0, 3.8] | 0.5% | 0.0% | 44.8% | 100.0%* | 28.1%* | −1.937 | −1.65 | 0.946 |

##### `multi_rev` (`96` pairs = `192` histories, prompts `327–341` tokens, anti-lexical)

| Arm | Ind Traj (`/192`) | Ind 95% CI | CF Traj (`/96`) | CF 95% CI | Ind Rel | CF Rel | Fmt | qHit | eHit | dT | dL | \|ΔK\| |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 20 (10.4%) | [6.3, 14.5] | 0 (0.0%) | [0.0, 3.8] | 14.1% | 0.0% | 29.2% | — | — | +0.000 | +0.00 | 0.000 |
| `causal_oracle` | 67 (34.9%) | [27.9, 41.9] | 13 (13.5%) | [8.1, 21.8] | 39.6% | 18.8% | 41.7% | — | — | +0.000 | −10000.00 | 0.000 |
| `causal_oracle_16` | 73 (38.0%) | [31.3, 44.8] | 13 (13.5%) | [8.1, 21.8] | 42.7% | 19.8% | 43.8% | — | — | +0.000 | −2.77 | 0.000 |
| `lexical_cap16` | 20 (10.4%) | [6.3, 14.5] | 0 (0.0%) | [0.0, 3.8] | 14.1% | 0.0% | 29.2% | — | — | +0.000 | +0.00 | 0.000 |
| `recency_cap16` | 4 (2.1%) | [0.1, 4.1] | 0 (0.0%) | [0.0, 3.8] | 3.1% | 0.0% | 14.1% | — | — | −2.282 | −2.32 | 0.000 |
| **`living_ema`** | **33 (17.2%)** | **[11.1, 23.3]** | **7 (7.3%)** | **[3.6, 14.3]** | **19.3%** | **11.5%** | **67.7%** | **19.3%** | **35.9%** | **−1.575** | **−2.20** | **0.799** |
| `living_clr` | 35 (18.2%) | [11.9, 24.6] | 8 (8.3%) | [4.3, 15.6] | 20.8% | 12.5% | 68.8% | 19.3% | 36.5% | −1.589 | −2.24 | 0.659 |
| `living_addK` | 33 (17.2%) | [11.1, 23.3] | 7 (7.3%) | [3.6, 14.3] | 19.3% | 11.5% | 67.7% | 19.3% | 35.9% | −1.574 | −2.20 | 0.799 |
| `frozen_qend` | 18 (9.4%) | [4.5, 14.3] | 4 (4.2%) | [1.6, 10.2] | 13.5% | 7.3% | 52.1% | 19.3% | 19.3% | −0.966 | −1.61 | 0.700 |
| `stateless` | 28 (14.6%) | [9.4, 19.8] | 3 (3.1%) | [1.1, 8.8] | 18.8% | 9.4% | 42.7% | 75.5% | 18.2% | −1.697 | −1.52 | 0.000 |
| `shuffled` | 4 (2.1%) | [0.1, 4.1] | 0 (0.0%) | [0.0, 3.8] | 2.1% | 0.0% | 27.6% | 20.3%* | 22.4%* | −1.711 | −1.61 | 1.145 |

---

#### `SmolLM2-360M-Instruct` (`L = 32`, middle layers `[8, 24)`, `5,248` trajectories)

##### `clean` (`64` pairs = `128` histories, prompts `197–203` tokens)

| Arm | Ind Traj (`/128`) | Ind 95% CI | CF Traj (`/64`) | CF 95% CI | Ind Rel | CF Rel | Fmt | qHit | eHit | dT | dL | \|ΔK\| |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 71 (55.5%) | [45.9, 65.0] | 23 (35.9%) | [25.3, 48.2] | 55.5% | 35.9% | 100.0% | — | — | +0.000 | +0.00 | 0.000 |
| `living_ema` | 71 (55.5%) | [45.9, 65.0] | 23 (35.9%) | [25.3, 48.2] | 55.5% | 35.9% | 100.0% | 100.0% | 100.0% | +0.000 | +0.00 | 0.000 |

##### `neutral_pad` (`64` pairs = `128` histories, prompts `289–297` tokens)

| Arm | Ind Traj (`/128`) | Ind 95% CI | CF Traj (`/64`) | CF 95% CI | Ind Rel | CF Rel | Fmt | qHit | eHit | dT | dL | \|ΔK\| |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 59 (46.1%) | [36.8, 55.4] | 16 (25.0%) | [16.0, 36.8] | 46.1% | 25.0% | 99.2% | — | — | +0.000 | +0.00 | 0.000 |
| `causal_oracle` | 58 (45.3%) | [35.9, 54.8] | 16 (25.0%) | [16.0, 36.8] | 46.1% | 25.0% | 100.0% | — | — | +0.000 | −10000.00 | 0.000 |
| `causal_oracle_16` | 60 (46.9%) | [37.4, 56.4] | 17 (26.6%) | [17.3, 38.5] | 47.7% | 26.6% | 100.0% | — | — | +0.000 | −2.77 | 0.000 |
| `living_ema` | 57 (44.5%) | [34.7, 54.3] | 17 (26.6%) | [17.3, 38.5] | 45.3% | 26.6% | 100.0% | 100.0% | 100.0% | +0.000 | −2.77 | 0.168 |
| `living_clr` | 58 (45.3%) | [35.6, 55.0] | 17 (26.6%) | [17.3, 38.5] | 46.1% | 26.6% | 100.0% | 100.0% | 100.0% | +0.000 | −2.77 | 0.088 |
| `living_addK` | 57 (44.5%) | [34.7, 54.3] | 17 (26.6%) | [17.3, 38.5] | 45.3% | 26.6% | 100.0% | 100.0% | 100.0% | +0.000 | −2.77 | 0.167 |

##### `misleading` (`96` pairs = `192` histories, prompts `331–340` tokens)

| Arm | Ind Traj (`/192`) | Ind 95% CI | CF Traj (`/96`) | CF 95% CI | Ind Rel | CF Rel | Fmt | qHit | eHit | dT | dL | \|ΔK\| |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 5 (2.6%) | [−0.4, 5.6] | 2 (2.1%) | [0.6, 7.3] | 3.1% | 2.1% | 46.4% | — | — | +0.000 | +0.00 | 0.000 |
| `causal_oracle` | 63 (32.8%) | [25.4, 40.2] | 15 (15.6%) | [9.7, 24.2] | 33.3% | 15.6% | 81.8% | — | — | +0.000 | −10000.00 | 0.000 |
| `causal_oracle_16` | 68 (35.4%) | [28.2, 42.7] | 15 (15.6%) | [9.7, 24.2] | 35.9% | 15.6% | 88.0% | — | — | +0.000 | −2.77 | 0.000 |
| `lexical_cap16` | 68 (35.4%) | [28.2, 42.7] | 15 (15.6%) | [9.7, 24.2] | 35.9% | 15.6% | 88.0% | — | — | +0.000 | −2.77 | 0.000 |
| `recency_cap16` | 9 (4.7%) | [1.4, 8.0] | 1 (1.0%) | [0.2, 5.7] | 5.2% | 1.0% | 75.5% | — | — | −2.455 | −2.28 | 0.000 |
| **`living_ema`** | **35 (18.2%)** | **[12.4, 24.1]** | **5 (5.2%)** | **[2.2, 11.6]** | **18.2%** | **5.2%** | **89.6%** | **96.4%** | **43.2%** | **−0.817** | **−1.89** | **0.468** |
| `living_clr` | 36 (18.8%) | [12.7, 24.8] | 6 (6.2%) | [2.9, 13.0] | 18.8% | 6.2% | 91.7% | 92.2% | 44.3% | −0.841 | −1.94 | 0.366 |
| `living_addK` | 35 (18.2%) | [12.4, 24.1] | 5 (5.2%) | [2.2, 11.6] | 18.2% | 5.2% | 89.6% | 96.4% | 43.2% | −0.820 | −1.89 | 0.469 |
| `frozen_qend` | 59 (30.7%) | [24.0, 37.4] | 10 (10.4%) | [5.8, 18.1] | 31.2% | 10.4% | 89.1% | 96.4% | 96.4% | −0.018 | −2.29 | 0.396 |
| `stateless` | 14 (7.3%) | [3.5, 11.1] | 1 (1.0%) | [0.2, 5.7] | 7.3% | 1.0% | 95.3% | 15.6% | 9.9% | −1.938 | −1.55 | 0.000 |
| `shuffled` | 2 (1.0%) | [−1.0, 3.1] | 1 (1.0%) | [0.2, 5.7] | 1.0% | 1.0% | 73.4% | 98.4%* | 15.6%* | −1.476 | −1.33 | 0.519 |

##### `multi_rev` (`96` pairs = `192` histories, prompts `341–360` tokens, descriptive)

| Arm | Ind Traj (`/192`) | Ind 95% CI | CF Traj (`/96`) | CF 95% CI | Ind Rel | CF Rel | Fmt | qHit | eHit | dT | dL | \|ΔK\| |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 1 (0.5%) | [−0.5, 1.5] | 0 (0.0%) | [0.0, 3.8] | 2.6% | 0.0% | 40.1% | — | — | +0.000 | +0.00 | 0.000 |
| `causal_oracle` | 27 (14.1%) | [8.5, 19.6] | 5 (5.2%) | [2.2, 11.6] | 14.6% | 5.2% | 41.1% | — | — | +0.000 | −10000.00 | 0.000 |
| `causal_oracle_16` | 29 (15.1%) | [9.3, 20.9] | 6 (6.2%) | [2.9, 13.0] | 16.1% | 6.2% | 40.6% | — | — | +0.000 | −2.77 | 0.000 |
| `lexical_cap16` | 1 (0.5%) | [−0.5, 1.5] | 0 (0.0%) | [0.0, 3.8] | 2.6% | 0.0% | 40.1% | — | — | +0.000 | +0.00 | 0.000 |
| `recency_cap16` | 7 (3.6%) | [0.7, 6.6] | 1 (1.0%) | [0.2, 5.7] | 3.6% | 1.0% | 72.4% | — | — | −2.282 | −2.32 | 0.000 |
| `living_ema` | 11 (5.7%) | [1.7, 9.8] | 3 (3.1%) | [1.1, 8.8] | 5.7% | 3.1% | 48.4% | 19.8% | 19.3% | −1.838 | −2.01 | 0.391 |
| `living_clr` | 11 (5.7%) | [1.7, 9.8] | 3 (3.1%) | [1.1, 8.8] | 5.7% | 3.1% | 49.0% | 19.8% | 19.8% | −1.916 | −2.09 | 0.294 |
| `living_addK` | 11 (5.7%) | [1.7, 9.8] | 3 (3.1%) | [1.1, 8.8] | 5.7% | 3.1% | 48.4% | 19.8% | 19.3% | −1.838 | −2.01 | 0.391 |
| `frozen_qend` | 11 (5.7%) | [1.7, 9.8] | 3 (3.1%) | [1.1, 8.8] | 6.2% | 3.1% | 48.4% | 19.8% | 19.8% | −1.823 | −1.92 | 0.418 |
| `stateless` | 7 (3.6%) | [0.7, 6.6] | 1 (1.0%) | [0.2, 5.7] | 4.7% | 1.0% | 53.1% | 16.7% | 4.7% | −1.910 | −1.46 | 0.000 |
| `shuffled` | 2 (1.0%) | [−0.4, 2.5] | 0 (0.0%) | [0.0, 3.8] | 1.0% | 0.0% | 33.3% | 19.8%* | 21.9%* | −1.330 | −1.30 | 0.568 |

*\*`shuffled` `qHit`/`eHit` measure un-permuted internal `K`, whereas `current_delta()` applies a pair-shared derangement `perm` before injecting the attention bias (causing `dT = −1.33` to `−1.94` suppression of the target block).*

---

### Locked Preregistered Verdicts, Gates & Holm-Adjusted Contrasts

Recomputed deterministically by [score.py](score.py) in [evidence/summary.json](evidence/summary.json) (`mode: "confirmatory"`, exact family sizes `4`, `6`, `4`, `6`) per [PROTOCOL.md](PROTOCOL.md) §5.

| Gate / Verdict | Result | Exact Summary |
|---|---|---|
| Ceiling gate (`distractor_drop ≥ 10.0 pp` and `oracle_restore ≥ 8.0 pp` `ind_traj`) | **PASS (4/4)** | `qwen05`: `misleading` drop `−57.6 pp` (`−56.2 pp` matched-64), restore `+45.8 pp`; `multi_rev` drop `−71.6 pp` (`−71.1 pp` matched-64), restore `+27.6 pp`. `smol360`: `misleading` drop `−52.9 pp` (`−53.1 pp` matched-64), restore `+32.8 pp`; `multi_rev` drop `−54.9 pp` (`−54.7 pp` matched-64), restore `+14.6 pp`. |
| Safety guard — `clean` (exact `0.0 pp` loss) | **PASS (2/2)** | `qwen05`: `0.00 pp` (`0/64/0` CF W/T/L); `smol360`: `0.00 pp` (`0/64/0` CF W/T/L). |
| Safety guard — `neutral_pad` (`Δ_ind_traj ≥ −2.0 pp`) | **PASS (2/2)** | `qwen05`: `−1.56 pp` ind (`[−5.32, +2.20]`, `p = 0.6875`), `−1.56 pp` CF (`2/59/3`); `smol360`: `−1.56 pp` ind (`[−6.89, +3.77]`, `p = 0.7744`), `+1.56 pp` CF (`3/59/2`). `qHit = eHit = 100.0%` on both models. |
| **Family 1 — `Qwen05 misleading`** (`4` tests, Holm) | **PASS (4/4)** | `family1_qwen_misleading_pass = true` (all 4 passed the unified Families 1–3 rule; all 4 also had `Holm p_cf_traj < 0.05`). |
| **Family 2 — `Qwen05 multi_rev` anti-lexical** (`6` tests, Holm) | **FAIL (2/6)** | `family2_qwen_multi_rev_anti_lexical_pass = false` (passed `vs recency_cap16` and `vs shuffled`; failed `vs dense`, `vs lexical_cap16`, `vs stateless`, and `vs frozen_qend`, where `Δ_ind_traj = +7.81 pp` fell just below `+8.0 pp` despite `Holm p_ind_traj = 0.0173`). |
| **Family 3 — `Smol360 misleading` replication** (`4` tests, Holm) | **PASS (4/4)** | `family3_smol360_misleading_replication_pass = true`; `cross_model_misleading_pass = true`. |
| **Family 4 — Controller H2H (`living_clr` vs `addK`/`ema`)** (`6` tests, Holm) | **NULL (0/6)** | `inconclusive_no_bessel_advantage_established` (`0/6` wins; `living_clr` differed by `−2.08 pp` to `+1.04 pp` ind). |
| **Retirement triggers ([PROTOCOL.md](PROTOCOL.md) §5)** | **Split** | `retire_cross_model_suppression = false`; **`retire_anti_lexical_live_plasticity = true`**; **`withhold_bessel_credit = true`**. |

*Unified pass rule for Families 1–3 ([PROTOCOL.md](PROTOCOL.md) §5, [score.py](score.py)):* cell `gate_pass == true`, `Δ_ind_traj ≥ +8.0 pp`, `Holm p_ind_traj < 0.05`, `Δ_ind_relax ≥ +5.0 pp`, AND `Δ_cf_traj > 0.0 pp`. Counterfactual Holm p-values (`Holm p (CF)`) are also reported in `summary.json` for reference.

#### Family 1 — `Qwen2.5-0.5B misleading` (`4` Tests, Joint Holm)

| Contrast (`living_ema` vs.) | Δ Ind (pp) | Ind 95% CI | Raw p (Ind) | Holm p (Ind) | Δ Ind Rel (pp) | Δ CF (pp) | CF W/T/L | Raw p (CF) | Holm p (CF) | Pass |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `dense` | +26.56 | [+20.59, +32.54] | 5.46e-13 | 5.46e-13 | +31.77 | +16.67 | 16/80/0 | 3.05e-05 | 6.10e-05 | **True** |
| `recency_cap16` | +42.19 | [+34.88, +49.49] | 2.60e-18 | 7.81e-18 | +51.04 | +18.75 | 18/78/0 | 7.63e-06 | 2.29e-05 | **True** |
| `stateless` | +34.90 | [+28.07, +41.72] | 5.55e-17 | 1.11e-16 | +42.71 | +14.58 | 14/82/0 | 1.22e-04 | 1.22e-04 | **True** |
| `shuffled` | +50.52 | [+43.49, +57.56] | 2.12e-22 | 8.47e-22 | +59.38 | +25.00 | 24/72/0 | 1.19e-07 | 4.77e-07 | **True** |

#### Family 2 — `Qwen2.5-0.5B multi_rev` Anti-Lexical (`6` Tests, Joint Holm)

| Contrast (`living_ema` vs.) | Δ Ind (pp) | Ind 95% CI | Raw p (Ind) | Holm p (Ind) | Δ Ind Rel (pp) | Δ CF (pp) | CF W/T/L | Raw p (CF) | Holm p (CF) | Δ CF Rel | Pass |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dense` | +6.77 | [−0.43, +13.97] | 0.0920 | 0.2760 | +5.21 | +7.29 | 7/89/0 | 0.0156 | 0.0938 | +11.46 pp (`p=9.77e-4`) | False |
| `lexical_cap16` | +6.77 | [−0.43, +13.97] | 0.0920 | 0.2760 | +5.21 | +7.29 | 7/89/0 | 0.0156 | 0.0938 | +11.46 pp (`p=9.77e-4`) | False |
| `recency_cap16` | +15.10 | [+8.59, +21.61] | 1.28e-05 | 7.67e-05 | +16.15 | +7.29 | 7/89/0 | 0.0156 | 0.0938 | +11.46 pp (`p=9.77e-4`) | **True** |
| `stateless` | +2.60 | [−3.78, +8.99] | 0.5247 | 0.5247 | +0.52 | +4.17 | 5/90/1 | 0.2188 | 0.4375 | +2.08 pp (`p=0.7539`) | False |
| `frozen_qend` | +7.81 | [+2.72, +12.91] | 0.00433 | 0.0173 | +5.73 | +3.12 | 4/91/1 | 0.3750 | 0.4375 | +4.17 pp (`p=0.2188`) | False* |
| `shuffled` | +15.10 | [+8.43, +21.77] | 2.40e-05 | 1.20e-04 | +17.19 | +7.29 | 7/89/0 | 0.0156 | 0.0938 | +11.46 pp (`p=9.77e-4`) | **True** |

*\*`living_ema vs frozen_qend` met `Holm p_ind_traj < 0.05` (`0.0173`), `Δ_ind_relax ≥ +5.0 pp` (`+5.73 pp`), and `Δ_cf_traj > 0` (`+3.12 pp`), but failed `Δ_ind_traj ≥ +8.0 pp` (`+7.8125 pp`).*

#### Family 3 — `SmolLM2-360M misleading` Cross-Model Replication (`4` Tests, Joint Holm)

| Contrast (`living_ema` vs.) | Δ Ind (pp) | Ind 95% CI | Raw p (Ind) | Holm p (Ind) | Δ Ind Rel (pp) | Δ CF (pp) | CF W/T/L | Raw p (CF) | Holm p (CF) | Pass |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `dense` | +15.62 | [+10.13, +21.12] | 1.01e-07 | 3.02e-07 | +15.10 | +3.12 | 3/93/0 | 0.2500 | 0.5000 | **True** |
| `recency_cap16` | +13.54 | [+7.83, +19.25] | 7.69e-06 | 1.14e-05 | +13.02 | +4.17 | 4/92/0 | 0.1250 | 0.5000 | **True** |
| `stateless` | +10.94 | [+6.54, +15.34] | 5.72e-06 | 1.14e-05 | +10.94 | +4.17 | 4/92/0 | 0.1250 | 0.5000 | **True** |
| `shuffled` | +17.19 | [+11.23, +23.14] | 4.84e-08 | 1.94e-07 | +17.19 | +4.17 | 5/90/1 | 0.2188 | 0.5000 | **True** |

#### Family 4 — Controller Head-to-Head (`6` Two-Sided Tests, Joint Holm; Pass requires cell `gate_pass == true`, `|Δ_ind_traj| ≥ 5.0 pp`, `Holm p_ind_traj < 0.05`)

| Model | Condition | Contrast | Δ Ind (pp) | Ind 95% CI | Raw p (Ind) | Holm p (Ind) | Δ CF (pp) | CF W/T/L | Pass |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `qwen05` | `misleading` | `living_clr` vs `living_addK` | −2.08 | [−4.09, −0.07] | 0.1250 | 0.7500 | +0.00 | 0/96/0 | False |
| `qwen05` | `misleading` | `living_clr` vs `living_ema` | −2.08 | [−4.09, −0.07] | 0.1250 | 0.7500 | +0.00 | 0/96/0 | False |
| `qwen05` | `multi_rev` | `living_clr` vs `living_addK` | +1.04 | [−0.39, +2.48] | 0.5000 | 1.0000 | +1.04 | 1/95/0 | False |
| `qwen05` | `multi_rev` | `living_clr` vs `living_ema` | +1.04 | [−0.39, +2.48] | 0.5000 | 1.0000 | +1.04 | 1/95/0 | False |
| `smol360` | `misleading` | `living_clr` vs `living_addK` | +0.52 | [−0.50, +1.54] | 1.0000 | 1.0000 | +1.04 | 1/95/0 | False |
| `smol360` | `misleading` | `living_clr` vs `living_ema` | +0.52 | [−0.50, +1.54] | 1.0000 | 1.0000 | +1.04 | 1/95/0 | False |

#### Preregistered Descriptive Contrasts (Outside Holm Families)

| Contrast | Δ Ind (pp) | Ind 95% CI | Raw p (Ind) | Δ CF (pp) | CF W/T/L | Raw p (CF) |
|---|---:|---|---:|---:|---:|---:|
| `qwen05 misleading`: `frozen_qend` vs `dense` | +29.69 | [+23.43, +35.94] | 3.70e-14 | +17.71 | 17/79/0 | 1.53e-05 |
| `qwen05 misleading`: `living_ema` vs `lexical_cap16` | −16.15 | [−21.86, −10.43] | 2.04e-07 | −16.67 | 1/78/17 | 1.45e-04 |
| `qwen05 misleading`: `living_ema` vs `causal_oracle_16` | −16.15 | [−21.86, −10.43] | 2.04e-07 | −16.67 | 1/78/17 | 1.45e-04 |
| `smol360 misleading`: `frozen_qend` vs `dense` | +28.12 | [+21.67, +34.58] | 2.84e-14 | +8.33 | 8/88/0 | 0.00781 |
| `smol360 misleading`: `living_ema` vs `lexical_cap16` | −17.19 | [−23.32, −11.06] | 1.79e-07 | −10.42 | 0/86/10 | 0.00195 |
| `smol360 misleading`: `living_ema` vs `causal_oracle_16` | −17.19 | [−23.32, −11.06] | 1.79e-07 | −10.42 | 0/86/10 | 0.00195 |
| `smol360 multi_rev`: `living_ema` vs `dense` | +5.21 | [+1.24, +9.18] | 0.0156 | +3.12 | 3/93/0 | 0.2500 |

---

### Post-Hoc Mechanistic Diagnostics & Timing Hypothesis

**PRELIMINARY / EXPLORATORY · post-hoc descriptive diagnostics** (recomputed directly from committed `evidence/{qwen05,smol360}.json`; strictly outside preregistered confirmatory gates). Because `controller.py` records only two endpoint snapshots per history (`qend_*` and `end_*`, without per-token traces), and because `stateless` follows its own causal intervention history, the mechanistic interpretations below are **working timing hypotheses** consistent with the recorded snapshots rather than directly observed token-by-token causal sequences.

1. **Snapshot contrast on `Qwen2.5-0.5B multi_rev` (`stateless` vs. `living_ema`):**
   * At question-end (`qEnd`), `stateless` recorded `qend_hit` on **145/192 (75.5%)** of histories across all 6 folder positions (slot hit rates `52.9%–94.1%`: slot `0` `27/38 = 71.1%`, slot `1` `18/34 = 52.9%`, slot `2` `22/30 = 73.3%`, slot `3` `27/32 = 84.4%`, slot `4` `19/24 = 79.2%`, slot `5` `32/34 = 94.1%`; mean `qend_target_delta = −0.185`, `qend_loser_delta = −2.003`), while its generation-end snapshot fell to `eHit = 18.2%` (`35/192`).
   * By contrast, `living_ema` (and `frozen_qend`) recorded `qend_hit` on only **37/192 (19.3%)** of histories, concentrated in slot `0` (`{0: 34, 1: 3, 2..5: 0}`). Continuing updates during generation gained **`+35`** target locks across all 6 slots (`{0: 4, 1: 5, 2: 8, 3: 4, 4: 7, 5: 7}`, losing `3`; `living_clr` gained `+40`, losing `7`), raising `eHit` to `35.9%` (`36.5%` for `living_clr`). One plausible timing hypothesis is that accumulating early-question excess locked `living_ema` onto slot `0` and reduced `gate = max(0.01, h^3)` before late question resolution — a hypothesis that requires per-token trace logging in a follow-up study to verify directly.
2. **Generation-time lock retention on `misleading` (`frozen_qend` vs. `living_ema`):**
   * On `smol360 misleading`, `frozen_qend` outperformed `living_ema` by **`+12.50 pp` ind (`[+7.69, +17.31]`, `raw p = 1.49e-06`)** and `+5.21 pp` CF (`5/91/0` W/T/L, `raw p = 0.0625`), reaching `30.7%` ind (near `causal_oracle` `32.8%`). While `frozen_qend` preserved `185/192 (96.4%)` question-end locks through generation (`dT = −0.018`), `living_ema` lost **`103/185`** locks and gained `1` between `qEnd` and `End` (`eHit = 43.2%`, `dT = −0.817`), with all `103` losses occurring in slots `1..5` (`{1: 29, 2: 29, 3: 17, 4: 25, 5: 3}`, `0` lost in slot `0`).
   * On `qwen05 misleading`, the descriptive difference between `frozen_qend` and `living_ema` was small and statistically nonsignificant (`+3.12 pp` ind, `[−0.93, +7.18]`, `raw p = 0.2131`; `+1.04 pp` CF, `3/91/2`, `raw p = 1.0`), with `frozen_qend` retaining `190/192 (99.0%)` locks vs. `20/190` lost and `0` gained by `living_ema` (`{2: 9, 3: 7, 4: 2, 5: 2}`, `0` lost in slot `0`).

---

### Honest Compute, Latency & Memory Accounting

All confirmatory passes ran on Apple Silicon MPS in `torch.float32` (`batch_size = 16`, `q_len`-grouped batching, greedy decode horizon `GEN_TOKENS = 44` with early stop on EOS). Persistent controller state requires one FP32 baseline tensor `(L_mid, H, B)` per history (`12 × 14 × 6 × 4 = 4,032` B on `Qwen2.5-0.5B`; `16 × 15 × 6 × 4 = 5,760` B on `SmolLM2-360M`) plus a theoretical `24` B FP32 coupling vector (`6` floats; the Python reference implementation stores these in Python lists). **Crucial systems caveat:** Because our research attention hook (`living_mid`) uses eager attention with materialized pre-bias attention probabilities rather than fused SDPA/FlashAttention, the `dense` baseline here also runs eager attention; per-arm wall times below compare `living_*` against eager `dense` (`−7.6%` to `+25.4%` depending on pass and thermal variance), and do **not** claim parity with fused production attention kernels.

| Model | Pass 1 (`-B`) Total (s) | Pass 2 (`-B -O`) Total (s) | `misleading` Eager `dense` P1 / P2 (s) | `misleading` `living_ema` P1 / P2 (s) | `misleading` `living_clr` P1 / P2 (s) | `misleading` `frozen_qend` P1 / P2 (s) |
|---|---:|---:|---:|---:|---:|---:|
| `qwen05` | 1,191.9 | 1,131.5 | 42.1 / 46.6 | 38.9 / 46.5 | 39.6 / 52.6 | 46.1 / 44.6 |
| `smol360` | 1,196.9 | 1,123.2 | 39.5 / 39.4 | 46.5 / 41.5 | 49.5 / 42.1 | 42.0 / 41.2 |

*(Full per-condition, per-arm wall-clock timings are preserved outside deterministic receipts in [evidence/timing.json](evidence/timing.json) and [evidence/timing_pass2.json](evidence/timing_pass2.json).)*

---

### Provenance, Adversarial Audit & Byte-Exact Replay

* **Pre-run locked commit:** `95802a9f2f12ec3a11e7ccd5554d23a1925c559c` (clean local branch `research/living-attention-reasoning`).
* **Pre-run source bundle SHA-256 (`git archive HEAD living_attention_reasoning`):** `e352b77dd8dcc58a1848a572003414a36da9e60145eb72a950bb2d86abfaf0a4`.
* **Confirmatory panel SHA-256 (`CONF_SEED = 20261220`):** `19ffb1f1e2558b8555e2a78a8c0c6eb33310ea5b0ecf9f0fadbc64dcd8459759`.
* **Model manifests verified inside `run.py` before inference:** `qwen05` (`5` files verified against [donors/models.json](../donors/models.json)), `smol360` (`4` files verified against [bridge/MODELS.sha256](../bridge/MODELS.sha256)).
* **Independent adversarial audit (`gpt-6.3-astra` referee):** Two pre-run review rounds (recorded in session logs prior to lock `95802a9`) preceded confirmatory inference. A cold-start **post-run audit** independently verified the lock commit, pre-run archive digest, zero diff across all 6 locked files, all 6 evidence sidecars, all 9 local model-checkpoint hashes, all `15,098,477` byte-identical replay bytes across `-B` and `-B -O`, tokenizer decoding and arithmetic correctness across all `10,496` trajectories (including all `3,045` strict successes), all `60` arm summaries & CIs, all `4` ceiling gates, both safety guards, all `20` Holm-adjusted contrasts, all `7` descriptive contrasts, and byte-exact reconstruction of `evidence/summary.json` (`0 P0`). The post-run audit raised `3 P1` and `3 P2` documentation/reproduction findings — correcting the printed Families 1–3 and ceiling thresholds to match `PROTOCOL.md`/`score.py`, fixing `REPLAY.md` §3 for embedded `git_branch` byte-exactness, qualifying the timing mechanism as a working hypothesis given two-snapshot logging, correcting `GATE_MIN = 0.01` and `GEN_TOKENS = 44`, simplifying the plain-English opening and slot-rate wording, and aligning the evidence tier (`PRELIMINARY / EXPLORATORY`) with `PROTOCOL.md` — all incorporated here without altering any locked code, protocol, or evidence file.
* **Bit-exact `-B` vs. `-B -O` deterministic replay (`15,098,477` raw bytes, 100% identical):**
  * [evidence/qwen05.json](evidence/qwen05.json) — `6934d9beb4e13cdc4f43dbe1abf1f4477ea1668eb44e5d7ff38a291461f52ddd` (`7,463,614` B)
  * [evidence/smol360.json](evidence/smol360.json) — `241b1205294baebd720195a27564a3b82ba583832fc2fa083864f0929184c0ed` (`7,634,863` B)
  * [evidence/summary.json](evidence/summary.json) — `1b4dd80fc7a9243e7c7e47892281d442dfd4d46d2d5add288cf6179803da82a3` (identical under `-B` and `-B -O`)
  * [evidence/replay.json](evidence/replay.json) — `ffe9419a1eb8f57a73d2fb1ec1a1c24310d0b19dc866a4d1af348f5d1bd74e91`
  * [evidence/timing.json](evidence/timing.json) — `1fa664c5ccfe82d01aae12a980e0d0ad4abbad68d4441343b104ad5ee03bd743` (Pass 1 `-B`)
  * [evidence/timing_pass2.json](evidence/timing_pass2.json) — `6cd4b9bef0f996a3962bcf925062bfdbe33ccc00586ff920c2f3686ad92d9e11` (Pass 2 `-B -O`)
