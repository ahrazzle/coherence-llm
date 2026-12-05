# Opus Pass 3B: Adversarial audit of Gates 16A, 17 and 18

I found no data leakage in any of the three gates, and the core positive results hold up:
- recall from compressed history on Qwen3-8B, both at decode time and in true streaming;
- semantic IVF fixing the contiguous-tree dilution at 32K;
- the block-centroid radar on DeepSeek's latent-attention (MLA) layout;
- 64K position re-basing matching native recall;
- the Base→Chat MLA latent transplant;
- cross-model chunk identification.

Three things are wrong as reported or worded and must not go into SoT v2.6 as they stand:
- the final-layer entries of the 16A settling arrays;
- all of the 17C χ(ω,l) spectroscopy (same root bug, plus normalisation artifacts);
- the "real SnapKV" comparison, which is query-agnostic in this test setup.

Quest's collapse on MLA comes from neither an indexing nor a maths bug, but its fairness is not established. Several headlines need budget-matched or pre-specified numbers instead.

**Severity:** P0 = a number is wrong, or a claim is false as worded; fix before SoT. P1 = a real confound, fairness or power problem; the claim can go in only with the stated caveat. P2 = labels, provenance, comments, minor statistics.

---

## P0: must fix before SoT v2.6

**P0-1 · 16A Part 5: the settling arrays' last layer is applied the final norm twice**
- `logit_lens_top1_agree[35] = 0.4902`. `lm_head(norm(h_L))` *is* the model's own logits, so last-layer agreement must be 1.0 by construction.
- 0.49 proves `hidden_states[-1]` is not the raw layer-35 output. It is already final-normed (HF puts `last_hidden_state` there), and the code applies `model.model.norm` a second time.
- `dtheta[35] = 1.209 rad` compares an un-normed state with a normed one, so it is the same artifact.
- **Fix:** drop index 35 from both arrays, or hook `layers[-1]` output. Layers 0–34 are valid; L34 agreement is 68.4%.

**P0-2 · 17C: χ(ω,l) is not a frequency response. Withhold it entirely.**
- (a) The final layer uses the same normed `hidden_states[-1]`. The "L36 drop" to 7.5–20 is the norm, not attenuation.
- (b) The response is broadband, not coherent with the injected wave:
  - From layer index 6 onward, χ is flat across k = 1…64 (e.g. L27 ranges 47.5–63.1).
  - k = 128 sits at about 0.47× the others. That is the DFT convention: a Nyquist cosine has |X[T/2]| = T, against T/2 for interior bins, so dividing a broadband response by the injected bin halves χ at Nyquist.
  - At layer 0, where the residual stream passes δ straight through, k128/k64 = 1.39/1.45 ≈ 0.96, with no halving.
- (c) There is a step of about 9× at one layer (index 5→6: 3.57→31.7 at k = 1, and 1.78→16.6 at k = 128), the same at every ω. That is one broadband event. My hypothesis (untested) is a perturbation of massive activations at token 0, where cos(0) = 1 gives the maximum injection.
- (d) χ is not normalised by ‖h_l‖, so residual-norm growth with depth enters it directly.
- (e) An injection of ε = 0.01·‖h‖ over 4,096 dims is roughly 1–3 BF16 ULPs per element (estimate). The realised bf16 perturbation is therefore not the `delta0` used as the denominator.
- **Fix:** run in fp32, or sweep ε with a linearity check. Use relative gain normalised by ‖h_l‖, exclude token 0, compare the coherent bin against off-bin noise, correct the Nyquist/DC normalisation, and hook the pre-norm final state.

**P0-3 · 16A Part 1: "Real SnapKV" is query-agnostic here, so "IR k8 vs SnapKV, p = 7.1e-15" is false as worded**
- The observation window is `q_lab[T_hist-32:T_hist]`, which is the last 32 WikiText filler tokens. The question sits at ≥ T_hist, in the decode region.
- SnapKV's whole mechanism is a window that contains the question. On top of that, SnapKV and H2O here are one-shot static evictions, while the IR radar and Quest re-select for every decode token.
- **What is valid:** query-agnostic static eviction at M = 256 (SnapKV-style and H2O) scores 0/50 and 0/30. The H2O arm is fine as an H2O result, since H2O is query-agnostic by design. Note the baselines even got unquantized BF16 tokens.
- **Fix:** relabel as "compress-before-question", or add a query-aware SnapKV arm whose observation window is the question tokens.

---

## The four specific checks

### Gate 17A: why Quest collapsed to 3.3% / 6.7%

**There is no bug in the scoring path:**
- Quest scores `q_dec_full_lat · [c_kv ; k_pe_rot]`. That is the absorbed logit the exactness check verified (KL 6.96e-4).
- `relu(q)·max + (q−relu(q))·min` is the correct Quest upper bound. Rounding the minimum down and the maximum up keeps it a valid bound after 4-bit quantization.
- Quest gets the same inputs as the IR arm: exact latents for its metadata, the same 3-bit unfold path, and the same single selection shared across 16 heads (`amax(dim=0)`).

**Fairness is not shown. Four things plausibly explain a fall to the window floor:**
1. **Metadata quantization.** Quest uses 4-bit floor/ceil with *one range per block vector*. That range spans 512 RMS-normed latent dims plus 64 `k_pe` dims, which DeepSeek-V2 never normalises (`kv_a_layernorm` only covers `c`). If `k_pe` or an outlier channel sets the range, every typical dim's bound is inflated by up to one coarse step, differently in each block. Published Quest keeps fp16 min/max. On Qwen3, where `k_norm` bounds the key scale, the same 4-bit Quest reached 45/50 at k8.
2. **Dimensionality.** The bound equals q·midrange + Σ|q_d|·halfrange_d. In a dense 576-d space the spread term dominates, so Quest picks high-spread blocks rather than relevant ones.
   - The data fit this: Quest k8 helps general continuation (WT dNLL 0.233 vs 0.541 for window-only, about the same as IR k4 at 0.220) but finds the needle only 2/30 times.
3. **Head sharing.** Taking the max over 16 heads of loose bounds lets whichever heads have the largest ‖q_lat‖₁ make the choice. The IR arm is hit less, because centroid scores are close to the true logits.
4. **Missing arm.** Quest k16 was never run, so IR's 93.3% (k16) has no Quest counterpart.

**Attribution caveat:** 512 of the radar's 534 dims are the NoPE latent; the U(1)-IR part is only 22 RoPE dims. This supports a *latent block-centroid* radar, not specifically the U(1) theory, until latent-only and RoPE-only ablations exist (P1-2).

**To settle it:**
- fp32 metadata;
- separate quantization ranges for `c` and `k_pe`;
- per-head expanded-K Quest (192-d, per-head top-k union at equal tokens);
- Quest k16;
- a log of the needle block's rank under Quest, IR and the true block max, per layer, at the first answer token;
- oracle k4/k8 on MLA.

Decision rule: if Quest with fp32 metadata and per-head keys stays below about 20% at k8, the collapse is intrinsic to box bounds in MLA latent space and the claim stands. If it recovers toward Qwen3's 90%, the metadata choices caused it.

**Wording allowed now:** "Beats an absorbed-latent, 4-bit, head-shared Quest at matched budget:
- k4: 23/30 vs 1/30 (22:0, p = 4.8e-7);
- k8: 23/30 vs 2/30 (21:0, p = 9.5e-7);
- decoy test (SDEC) at k8: 7/20 vs 0/20 (p = 0.016);
- k16: IR 28/30, Quest not run."

Do not pair 93.3% with 3.3%/6.7%.

### Gate 17D: 64K content-frame re-basing

**Proven:**
- Streaming content-frame re-basing at T_hist = 65,540 recalls 12/12 (Wilson [0.758, 1.0]).
  - Every prefill chunk and the question attend only to sinks, the top-k 3-bit cold blocks, and a local window of about 256–319 tokens.
  - All rotary positions stay below about 2K.
- The re-based window-only floor is 0/12 (McNemar 12:0, p = 4.9e-4).
- Each query attends to 256/65,280 = 0.39% of history (k8). That is the per-query attended fraction; all history is still stored at 3 bits.

**Not proven:**
- Rescuing a positional failure. Native exact attention also scores 12/12 at 65.5K, so Qwen3-8B did not collapse past its nominal 40,960 limit. This is non-inferiority at n = 12 with a 75.8% lower bound, not superiority.
- Quality: there is no WT NLL at 64K.
- Harder tasks: no decoy or multi-key probes at 64K.

To prove a rescue, use a baseline that does collapse, e.g. Llama-3-8B (8K context) at 32–64K, or Qwen3 at ≥128K without YaRN.

### Gate 18A Test 1: leakage between the 500 anchors and the 200 held-out chunks

**Zero textual leakage, and the out-of-sample fitting is correct.**
- Anchors are `val_chunks[0:500]`. Held-out chunks are `val_chunks[550:750]`, with an exact-duplicate filter and an assert.
- `OutOfSampleCRTChart.fit` (mean, basis, whitening scale) and `R_b2a` are fit on anchors only. Held-out chunks pass through frozen charts. No test-set statistics are used.

**Residual caveats:**
- Both pools come from one contiguous validation stream with a gap of about 1,400 words, so the same articles can appear on both sides. That is topical overlap, not text overlap, and there is no near-duplicate check (P2).
- The identity and random-rotation controls are weak nulls. A capacity-matched null would be Procrustes fit on *shuffled* anchor pairs.

**Number:** the code fixes D = 128 with square-root whitening a priori, and that cell gives **198/200 = 99.0%** (Wilson [96.4, 99.7]) for both features. 100% occurs only at D = 109 and D = 256, chosen after seeing results (P1-5).

### Gate 18B: Base→Chat MLA latent transport

**Zero leakage.**
- Calibration passages are `val_chunks[800:960]` (validation split).
- The recall (S1N) and WikiText (WT) histories come from `eval_chunks[0:4600]` (test split plus train stream), so they are disjoint by split and by string filter.
- All transforms are fit on calibration latents only. The diagnostic R² uses a 12/4 split of the calibration passages.

**Interpretation:**
- Raw identity already scores 20/20. The MLA latent basis survives post-training: held-out cosine 0.92–0.998, R² 0.79–0.997.
- Procrustes adds nothing measurable:
  - recall 20/20 vs 20/20 (0:0 discordant);
  - mean held-out R² up only +0.0028 (0.8736 → 0.8764), and *worse than identity on 9/27 layers*;
  - the "8.67° rotation" is a property of the fitted matrix and includes estimation noise. It is not evidence of a systematic rotation.
- The dNLL ordering is identity −0.094 < Procrustes −0.057 < ridge −0.007 ≈ Chat-native 0. NLL tracks how *Base-like* the history latents remain: Chat predicts raw WikiText better from a Base-encoded history than from its own.
  - This is **not** "transport beats native". Chat's own latents are the wrong ceiling for raw-text continuation.
  - The missing reference is Base-native WT NLL. Paired confidence intervals are also missing.
- The random-rotation control collapses (0/20, +11.31 nats), so the model is genuinely sensitive to latent orientation. That makes the identity result meaningful.
- Recall is saturated at n = 20, so it cannot rank the transports (P1-7).

---

## Remaining P1 findings

- **P1-2 · 17A:** the headline mixes budgets, and the U(1) attribution is unablated (see above).
- **P1-3 · 17 provenance:** Parts A–C were *resumed from checkpoints*.
  - Total elapsed is 9,262.2 s, while the Part D arms alone sum to 9,197.6 s. Parts A (≥2,372 s) and B/C (≥1,446 s) cannot have run in that process.
  - Part D is also missing from the script's docstring, which suggests the script was edited after A–C ran.
  - No code hash was stored, so I cannot certify that this script produced the A–C numbers.
- **P1-4 · 17D:** the positional-failure premise is not demonstrated (above).
- **P1-5 · 18A:** the pre-specified Test 1 cell is 99.0%, not 100%.
- **P1-6 · 18A Test 2 is a valid NEGATIVE.**
  - All seven retrieval arms score 0–5/30, and chunk recall equals recall exactly in every arm.
  - **Model B's own native radar scores 0/30**, at chance (k8 picks 8 of 348 chunks, 2.3% per haystack).
  - The bottleneck is therefore the query→chunk scorer (mean-pooled mid-layer hidden state of the question text), not cross-model transport. Test 1's symmetric same-text matching does not carry over to question→passage retrieval.
  - The k16 arm's 5/30 is nominally above chance (one-sided binomial p ≈ 0.011 against uniform selection) but does not survive correction across six arms.
  - Don't headline the latency figures; recall was lost.
- **P1-7 · 18B:** recall saturation, the dNLL interpretation and the Procrustes angle (above). A noise-null for the angle is still needed.
- **P1-8 · 16A Part 1:** IR beats Quest significantly only at k4 on Qwen3.
  - At k8: recall 5:2 (p = 0.45) and decoys 8:2 (p = 0.11), both not significant.
  - IR k8 is still significantly below exact on decoys: 21/30 vs 30/30, 9:0, p = 0.0039.
  - Quest metadata here is 4-bit floor/ceil, not fp16.
- **P1-9 · 16A Part 2:** `strict_1n[:20]` covers needle depths 4–40% only (depth = 0.04 + 0.92·i/49). The streaming "20/20" is depth-limited. Decoy coverage is full.
- **P1-10 · 16A Part 3:**
  - There is no exact or window-only arm at 32K, so the decoy ceiling is unknown.
  - The "sub-linear" scan is simulated: it scores every block, then masks.
  - No paired tests were run. From the JSON: IVF vs contiguous tree on recall is 10:0, p = 0.0020 (exact, since IVF hit all 20).
- **P1-11 · 16A Part 4:** the evaluations are at noise level.
  - WT CE uses only 8×128 tokens, and BoolQ only 250 items.
  - The 30% cut (CE 3.0011) beats both dense (3.0033) and the 15% cut (3.0546), so the ordering is noise.
  - There is no long-context recall check after factoring.
  - `q_norm`/`k_norm` mean the "exact IR rows" are exact only before normalisation.
- **P1-12 · 16A Part 5 held-out KV R²:**
  - 1,536 tokens to fit a 1024×1024 map (n/d ≈ 1.5).
  - The gap between in-sample and held-out R² (up to 0.79 for V at L34→35) is estimator variance.
  - There is no intercept, and the features are taken before `k_norm` and before RoPE.
- **P1-13 · 17B "format-disjoint" is false for GSM8K and WT.**
  - Calibration includes GSM8K-train and WT-2-train. That is the only metric where ranked beats energy-matched random (GSM 36% vs 18%).
  - Each random control uses a single seed.
  - BoolQ in damaged arms falls to or below the ~62% majority rate, and is non-monotonic (ranked 30% → 58.0%, ranked 40% → 63.6%). It is uninformative.

## P2 findings

| Where | Finding |
|---|---|
| 16A P1, 17A | The recall and decoy sets share haystacks (16A passages 20–49; 17A passages 10–29), and the WT passages are the recall haystacks 0–7. "Disjoint" holds only within each set. |
| 16A P1 | The oracle identity test checks gather/dense plumbing with replayed `top_blk`, not the scoring. It uses one passage, 16 positions and no cold quantization, and passes with a 1.7× margin. `max_36L_out_diff 0.5` is accumulated drift, not a per-layer figure. |
| 16A P1, P3, 17A | No random-block arm at equal budget, so "any extra context" can't be separated from scoring on WT. |
| 16A all | WT dNLL is resolved on only 384–512 tokens. Old-vs-clean (0.158 vs 0.160) and KIVI's −0.011 are noise; prefer `wt_kl`. |
| 16A P1, 17A | Decode-time selection with exact prefill: window-only = 0% bounds the leak, but label it "decode-time". Only 16A P2 and 17D are compressed-prefill results. |
| 16A P2 | Streaming WT dNLL can't be compared with Part 1: its local context is 256–511 tokens (window-only 0.357 vs 0.480). |
| 16A P3 | The "safety fallback" comment is false: `topk` over −inf returns arbitrary blocks. The kpre level-1 features are fp32 while ultra-IR is 4-bit. k-means build cost is not counted. |
| 16A P4 | VRAM saved is 197.2 / 420.3 MiB vs 215.9 / 432.1 MiB implied by the exact parameter deltas, so report parameters. Latency is a 512-token q/k-projection microbenchmark only. |
| 17A | The model runs W4 round-to-nearest routed experts (group 64). MLA's k blocks are shared by 16 heads, against 8 separate sets on Qwen3, so budgets aren't comparable across architectures. The docstring's claims about other models' KV geometry are unverified here. |
| 17B | GSM8K exact match (220 tokens, last number extracted) is sensitive to truncation; the pristine 40% is low. |
| 18A | Vocab sizes are `tok.vocab_size` without added tokens. "Llama-3-8B" is actually R1-Distill-Llama-8B. Test 2 haystacks are about 12K tokens (11,898 / 12,270), not 16K. `ptr=4000` overlaps Part B's `eval_chunks[0:4600]`; harmless, but the comment is wrong. Llama's BOS token enters the mean-pooled features with weight 1/len. |
| 18B | The exactness check covers only the last position of one 256-token sequence. Recall is scored as a substring of 8 greedy tokens, more lenient than 16A/17. Maps are fit on 256-token contexts but applied to 3,840-token histories. |

---

## Verified headline numbers for SoT v2.6

All McNemar p-values were recomputed and match the JSON; Wilson intervals were spot-checked.

**16A · Qwen3-8B**

| Claim | Number |
|---|---|
| P1 at 16K, decode-time (recall n=50 / decoys n=30) | Exact 50/50, 30/30. KIVI-3 full 50/50, 30/30 (KL 0.0076). Window-only 0/50, 0/30. |
| IR clean k4 / k8 | k4: 45/50, 17/30 (KL 0.168). k8: 48/50 [86.5, 98.9], 21/30 [52.1, 83.3] (KL 0.120). |
| Quest k4 / k8 | 7/50, 1/30 · 45/50, 15/30 |
| IR vs Quest | k4: recall 39:1, p = 7.5e-11; decoys 16:0, p = 3.1e-5. k8: not significant (0.45 / 0.11). |
| Old vs clean mask | Identical: 45/50 and 17/30, 1:1 discordant, p = 1.0. No effect. |
| Query-agnostic eviction, M=256 | SnapKV-style 0/50, 0/30. H2O 0/50, 0/30. |
| P2 streaming at 16K | Identity KL 8.8e-4. IR k16: 20/20 (depths 4–40%), 17/20 [64.0, 94.8], dNLL +0.034. IR k8: 18/20, 10/20, +0.064. Quest k8: 10/20, 6/20, +0.264. |
| P3 at 32K | IVF p6: 20/20, 10/15, 214 simulated nodes (4.74×). Flat: 20/20, 11/15. Contiguous tree: 10/20, 8/15. IVF vs tree on recall: p = 0.0020. |
| P4 | 15% parameter cut (754,974,720 → 641,757,312): WT CE 3.003 → 3.055, BoolQ 86.0 → 85.6. Noise-level. |
| P5 | OV antisymmetry-vs-depth: raw ρ = −0.377 (p = 0.023) → diag(γ) ρ = −0.208 (p = 0.22). **Does not survive.** Held-out K R² 0.54–0.80, V R² 0.10–0.75. Settling valid only for layers 0–34. |

**17**

| Claim | Number |
|---|---|
| A · MLA (W4 experts), recall n=30 / decoys n=20 | Exactness KL 6.96e-4. Exact 30/30, 20/20. KIVI-3 latent 30/30, 19/20. Window 0/30. IR k4 23/30 [59.1, 88.2], k8 23/30, k16 28/30 [78.7, 98.2]. IR decoys 2, 7, 11/20. Quest k4 1/30, k8 2/30, k16 not run. IR k16 decoys vs exact: 9:0, p = 0.0039. |
| B · dense | At matched 8% energy, ranked (30% of channels) is far worse than random (8.5% of channels): SciQ-CL 72.3 vs 90.0, ARC-E 53.5 vs 74.5. At matched channel count, ranked wins on CE (WT 3.55 vs 4.45; code 2.03 vs 2.97) and on everything at 40%. At 30%, ARC-E reverses (53.5 vs 59.5). One random seed. |
| C | **Withheld (P0-2).** |
| D · 65,540 tokens | Native 12/12. Re-based window-only 0/12. Content re-based k8 12/12 [75.8, 100] (0.39% per query), k16 12/12. Non-inferiority only. |

**18**

| Claim | Number |
|---|---|
| B · Base→Chat | Exactness KL ≤ 5.2e-4. Held-out R²: raw 0.8736, Procrustes 0.8764, ridge 0.8624. Recall 20/20 for identity, Procrustes, ridge, both KIVI-3 arms and Chat-native. Window 0/20. Random rotation 0/20 (+11.31). dNLL: identity −0.094, Procrustes −0.057, ridge −0.007 (not "better than native"). |
| A · Test 1, pre-specified D=128 square-root whitened | mid_hidden 198/200 (99.0%), top-4 100%, MRR 0.994. m8_ir_key 198/200, MRR 0.995. Random ≤ 0.5%. Unwhitened 73.0% / 91.5%. |
| A · Test 2 (~12K) | Exact 30/30. All retrieval arms 0–5/30. Native-B radar 0/30. **NEGATIVE.** |

## Reruns, in priority order

1. **17A Quest adjudication:** fp32 and split-range metadata, per-head keys, k16, needle-rank log, oracle k on MLA. About 1 L4-hour.
2. **16A Part 1:** query-aware SnapKV arm.
3. **Remove the double final norm** wherever `hidden_states[-1]` is used (16A Part 5, 17C), then redo 17C with the P0-2 fixes.
4. **17D on a baseline that collapses,** plus decoys and NLL at 64K.
5. **18B:** Base-native WT NLL, per-passage paired CIs, a harder discriminating task (decoys, chat-format QA), and a noise-null for the Procrustes angle.
6. **18A:** attention-native retrieval for Test 2; shuffled-pair Procrustes null for Test 1.
7. **Smaller items:**
   - KV R² with ≥16K tokens, an intercept and a λ sweep;
   - ≥5 seeds and stored paired arrays for 17B;
   - exact and window-only arms at 32K;
   - a random-block arm;
   - a script hash in every checkpoint.

Nothing was run or edited. I audited the scripts and JSON you pasted, not the repo copies. This session has no plan-file or ExitPlanMode tools, so the audit is in this reply instead of a plan file.
