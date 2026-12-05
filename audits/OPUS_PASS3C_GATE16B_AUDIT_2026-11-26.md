# Opus Pass 3C: Gate 16B referee report (Gemma 4 26B-A4B + Qwen3-30B-A3B)

**Verdict: conditional pass, scoped down.** The Gemma 4 single-needle result passes. The claim that the IR (low-frequency) centroid selector beats Quest does not carry over to Qwen3. Most of the MoE pruning rankings can't be certified. One provenance problem blocks all of Part A. One likely bug in how Qwen's "routing mass" is computed blocks every Qwen claim that uses mass.

## 0. Findings that change the verdict

1. **Part A was not produced by this run (P0, provenance).** The arm timings add up to about 22,750 s for Part A (radar 8,134 s, MoE 14,616 s) and about 14,501 s for Part B. The recorded total is only 14,874 s. So Part A was loaded from `/content/gate16b_part_a_gemma4_ckpt.json`, written by an earlier process. Nothing ties that file to this version of the script: `hashlib` is imported but never used, and the torch, transformers and GPU fields describe the Part B session. The script was edited between sessions; the resume block and the ENOSPC comment show at least `main()` changed. So the "clean mask" label on the Part A numbers is unverified.
2. **Qwen "mass" is probably softmaxed twice (P0, check before anything else).**
   - The Qwen hook takes the router's first output and applies `softmax` to it.
   - Your own Gemma exactness assert shows that in this transformers build the router's first output is already probabilities: stock `p0` equals `softmax(scores)` with max_diff 0.
   - If `Qwen3MoeTopKRouter` behaves the same way (I believe the v5 TopKRouter overwrites `router_logits` with the softmax), each selection adds about (1+p)/(E+1). "Mass" then becomes roughly the selection count plus a small tie-break.
   - Consequences: Qwen `disjoint_ranked_*` is really frequency ranking. Every Qwen `avg_routing_mass_dropped_pct` is wrong, and so is the target for the Qwen mass-matched random arm.
   - Check: `inspect.getsource(mq.Qwen3MoeTopKRouter.forward)` in the run environment.
3. **IR beating Quest is specific to Gemma and confounded by quantization.**
   - On Gemma, IR wins 50 vs 3 (p = 1.4e-14). On Qwen it's 27 vs 28 (p = 1.0).
   - The Quest box was quantized to 4 bits with floor/ceil, one range per vector across all channels. IR was quantized to 4 bits with nearest rounding, over IR channels only. There is no Quest arm with BF16 bounds.
   - Quest getting 3/50 on Gemma looks like near-random block selection. That is what you'd expect if quantization steps on outlier channels swamp the box bound.
4. **Decoy accuracy (SDEC) sits near k/10.** IR k4 scores 45% on Gemma and 40% on Qwen; IR k8 scores 65% and 75%; Quest k4 on Qwen scores 50%. Picking uniformly among the ten same-template entries predicts about 0.4 (k4) and 0.8 (k8) times the ceiling. The data show no sign that either selector prefers the FINAL entry over the decoys.
5. **Calibration is far smaller than it reads.** `chunk_bos`/`chunk_q` keep only the first 16×128 tokens of each concatenated text:
   - "300 GSM problems" is roughly the first 10–15.
   - "150 MBPP" is roughly the first 15–25.
   - The wiki calibration is the opening of the first WikiText-2 train article.
   - The wiki eval is the first test article or two.
   - Each CE metric covers 2,032 predicted tokens and has no interval.

## 1. Leakage and harness audit

**No defect found in:**
- **Causal masking.** The window-block offset `S+W-1` is correct. The `logits_to_keep=al+1`, `[:al]` slice predicts exactly the answer tokens. Each query position selects blocks using only its own query, so no future token leaks in. Teacher forcing is equivalent to a greedy prefix match.
- **The floor control.** Window-only scores 0/50 and 0/30, so the window, the sinks and the exact-prefill hidden states carry no needle signal that can be recovered.
- **The clean mask.** The quantization range comes from IR channels only, and non-IR channels are re-zeroed after dequantization, so no spurious high-frequency terms leak in.
- **The Quest bounds.** Floor/ceil keeps them valid upper bounds.
- **KIVI-3.** K is quantized per channel over 64-token groups and V per token, on the fold only, identically for both selectors.
- **Calibration/eval separation.** GSM train is separate from GSM test, WikiText-2 train from test, and ARC and MBPP are never used for calibration.
- **Gemma KV sharing.** `num_kv_shared_layers == 0` is asserted.

**Issues:**
- **Router exactness proves less than its name.** The check uses layer 0, 16 random Gaussian tokens, and the unmasked path only. It shows the patched router is a no-op when nothing is masked. It does not show:
  - that routing matches the BF16 model (the router's inputs come from a model with 4-bit experts);
  - that the masked path behaves correctly;
  - anything about Qwen. Qwen has no exactness assert at all, despite the docstring, and its patch casts top-k weights to bf16, where stock probably keeps fp32.
- **No parity arm.** `exact_full_kv` runs stock attention. Every compressed arm runs the reimplementation (on Gemma an fp32 chunked prefix and a manual joint softmax). With no "custom path, all 504 blocks, BF16" arm, the gap to exact mixes three things: selection loss, KIVI-3 loss, and reimplementation drift.
- **No arm with BF16 fetched blocks.** So the SDEC loss can't be split between selection and the 3-bit KV.
- **Gemma's sliding-window layers are never compressed.** The latest needle (i=49) sits about 1,040 tokens before the first answer position. If `sliding_window` is about 1024, that is right at the edge. Window-only = 0/50 shows nothing leaked in this run, but only by luck of the geometry. The script should assert it.
- **The IR subset isn't logged.**
  - On Qwen (θ = 1e6, head dim 128), pairs j ≥ 14 count as IR: 50 of 64 pairs, 78% of dims.
  - On Gemma's global layers it is unknown. If inv_freq contains zero-frequency (NoPE) channels, they are all classed as IR. The Gemma IR centroid would then be mostly a position-free semantic centroid.
- **The metadata cost is not equal.** Quest stores two vectors per block over all dims; IR stores one vector over IR dims only. This favours IR on cost and should be stated.
- **"Pristine" means 4-bit experts (W4-g64).** The BF16 PPL gap check the docstring promises is not in the code.

## 2. Statistics

All Wilson intervals and McNemar p-values match the JSON (2⁻⁴⁶, 2⁻⁴⁹, 22/1024, 2⁻¹², 2⁻²⁷, 2⁻¹⁴, 1.0, 0.625). The discordant counts agree with the marginals.

**Tests the script didn't run that matter most.** These are worked out from the marginals; where exact is 100%, every disagreement is an exact-only hit.

| Contrast | Hits | Exact McNemar p |
|---|---|---|
| Qwen S1N, IR k4 vs exact | 27 vs 30 | 0.25 |
| Qwen S1N, IR k8 vs exact | 28 vs 30 | 0.50 |
| Qwen SDEC, IR k4 vs exact | 8 vs 20 | 4.9e-4 |
| Qwen SDEC, IR k8 vs exact | 15 vs 20 | 0.0625 |
| Gemma SDEC, IR k4 vs exact | 9 vs 18 | between 0.0039 and 0.0225 (per-item split not saved) |
| Gemma SDEC, IR k8 vs exact | 13 vs 18 | between 0.0625 and 0.18 |

**Multiple comparisons.** The Gemma SDEC result, IR k4 vs Quest k4 (p = 0.0215), survives Holm correction within Gemma's four tests. Across the gate's eight radar tests it ranks sixth, where the Holm threshold is 0.0167, so it fails. Report it as nominal.

**Qwen, IR vs Quest.** The paired S1N difference is −3.3 pp, with an approximate 95% CI of −15 to +8 pp. The data support neither superiority nor equivalence.

**Power** (smallest detectable difference, 80% power, unpaired): GSM n=60 about 25 pp; n=100 about 19 pp; ARC n=300 about 10 pp; n=200 about 13 pp.

**MoE arms.** No tests were run and per-item vectors weren't saved. The figures below are approximate unpaired z-tests with no multiplicity correction. Unpaired tests are usually conservative compared with paired ones.

- **Gemma:**
  - ARC, pristine 87.3 vs mass-ranked 30% 77.0: p ≈ 8e-4 (Wilson CIs don't overlap).
  - ARC, mass-ranked 50% 68.7 vs mass-matched random 85.3: p ≈ 1e-6.
  - ARC, mass-ranked 50% vs count random 50% 60.7: p ≈ 0.04 (marginal).
  - ARC, contrastive 76.3 vs mass-ranked 50%: p ≈ 0.035 (marginal).
  - GSM, mass-ranked 50% 27 vs count random 50% 2: clearly significant.
  - GSM, pristine 39 vs mass-ranked 50% 27: p ≈ 0.07, not significant.
  - Mass ranking and frequency counting are indistinguishable on every metric.
- **Qwen:**
  - GSM, mass-ranked 30% 23/60 vs 50% 27/60: p ≈ 0.46. The non-monotonic result is noise.
  - GSM, pristine 37 vs mass-matched random 20 (only 2% of experts dropped): p ≈ 0.001. This is an anomaly; see §3.
  - ARC, mass-ranked vs random: not significant at 30% or at 50%.

## 3. MoE controls: what each one actually tests

- **Count-matched random** compares methods at equal compression. Calibration ranking beats random on the calibration domains (GSM, WikiText) in both models.
- **Mass-matched random** drops the same calibration mass using about 5× fewer experts (12.6 vs 64 per layer on Gemma; 2.6 vs 38 on Qwen). It is not an alternative compression method. It tests whether dropped calibration mass predicts damage, and the answer is no.
- **Frequency count vs mass ranking:** same results within noise. On Qwen they may literally be the same thing if the double softmax is confirmed.
- **Contrastive (GSM minus wiki)** keeps the rare experts and drops the wiki-favoured ones. At 50% it does better than mass ranking on ARC and code, but WikiText CE rises by 1.67 nats. It trades general language modelling for task performance, not a free win.

**One reading covers all of this:** ranking experts on calibration data specializes the model to that data. It protects what the calibration set contains. The experts it drops as "unused" are where skills outside the calibration set live. On Gemma, dropped calibration mass is inversely related to ARC/code damage: the contrastive arm drops 39.8% of mass and gets ARC 76.3; mass ranking drops 8.1% and gets 68.7.

**The Qwen GSM60 anomaly** has three candidate explanations, none tested yet:
1. With a 220-token cap, and the post-trained Qwen3 checkpoint prompted without its chat template, exact match mostly measures whether the answer finishes within the budget. That is extremely sensitive to any perturbation.
2. Answers are compared as exact strings with no numeric normalization, and the last-number fallback can pick up a number from a continuation that wasn't split off.
3. The single random draw happened to hit a high-impact expert.

Diagnose it by logging the truncation rate, output length and whether `####` appears, and by running five seeds.

## 4. Structured verdict

### (a) Certified for SoT v2.6

C2 and C3 hold only once P0-1 is resolved.

- **C1. Harness (Gemma only).** All 657 language-model tensors matched the meta-model shapes. `num_kv_shared_layers = 0`. The unmasked router patch is a no-op (layer 0, max_diff 0.0). This certifies the harness only; it does not show routing matches the BF16 model.
- **C2. Gemma, 16K, single needle (S1N).** IR-centroid-clean k4 and k8 score 50/50 (Wilson [92.9, 100]), equal to exact; window-only scores 0/50.
  - Setup: 4-bit summaries, KIVI-3 fetched blocks, 128 or 256 of 16,128 fold tokens fetched.
  - Scope: synthetic 5-digit needle in a WikiText haystack, teacher-forced strict exact match, exact prefill, only global layers compressed, 4-bit experts.
- **C3. Gemma, S1N, IR k4 vs Quest k4.** IR wins 50 vs 3 (47/0 discordant, p = 1.4e-14). The certified wording must say the Quest box was quantized to 4 bits with floor/ceil.
- **C4. Qwen, 16K, S1N.**
  - Scores: IR k4 27/30, IR k8 28/30, Quest k4 28/30, exact 30/30, window-only 0/30.
  - IR and Quest are indistinguishable, and neither differs significantly from exact.
  - Allowed cross-model claim: "IR-centroid reaches ≥90% S1N at k4 on both models; 4-bit Quest ranges from 6% to 93%."
- **C5. SDEC, both models.** Compression costs the ability to tell the real code from decoys.
  - IR k4 vs exact: Qwen p = 4.9e-4; Gemma p ≤ 0.023.
  - The IR k8 shortfall (−25 pp on both) is not significant at n=20.
  - Scores are consistent with the k/10 reference.
- **C6. Pruning at equal expert count, both models.** Calibration-ranked 50% beats count-random 50% by a wide margin on GSM (27 vs 2 on Gemma; 27/60 vs 0/60 on Qwen) and on WikiText CE. Scope: calibration domains only, one random seed.
- **C7. Gemma, mass-ranked 30%.** ARC drops 10.3 pp (p ≈ 8e-4) and code CE rises by 0.23 nats; GSM is unchanged. Mass ranking equals frequency counting within noise.
- **C8. Both models.** Dropped calibration mass does not predict damage (Gemma ARC, mass-ranked 50% vs mass-matched random, p ≈ 1e-6). Scope: about 4K calibration tokens of GSM plus wiki.
- **C9. Qwen, code CE.** Calibration-ranked pruning is worse than count-random on MBPP code CE: 2.24 vs 1.78 at 30%, 3.17 vs 2.10 at 50%. The effect is large, but no CE interval was computed. Label it "calibration-ranked", not "mass-ranked", until P0-2 is resolved.

### (b) Defects

**P0 (blocking):**
1. **Provenance.** Part A comes from a previous session and no script hash is recorded.
2. **Qwen double softmax.** Verify, then relabel or recompute.
3. **The docstring promises things the code never does.** Strike any SoT sentence that cites these from Gate 16B:
   - the BF16 PPL gap check;
   - SciQ closed/open evaluation (so the "zero SciQ in calibration" guarantee is meaningless);
   - the Qwen router assert;
   - Qwen frequency-count, contrastive and mass-matched-50% arms;
   - the "calibrated" ARC (it is plain length-normalized log-likelihood);
   - the "300 GSM" and "150 MBPP" sample sizes.
4. **Retractions:**
   - "IR beats Quest" stated without scope (Qwen contradicts it).
   - "Mass-ranked pruning preserves out-of-domain capability" or "beats random" stated without scope (Qwen code and Gemma ARC at 30% contradict it).
   - "Mass ranking improves on frequency counting" (no evidence).
   - "A 30% cut is lossless" (true only on GSM).
   - Any ordering of the Qwen arms by GSM60.

**P1:**
- No Quest arm with BF16 bounds.
- No parity arm.
- No arm with BF16 fetched blocks.
- Per-item vectors were not saved.
- CE metrics have no interval.
- Calibration is about 4K tokens.
- Both random controls use a single seed.
- The GSM eval caps output at 220 tokens, compares strings exactly, and doesn't log truncation; Qwen is run without its chat template.
- The masked router path is never checked. Add an assert that dropped expert indices never appear in `top_k_index`.
- The arm sets differ between models, and so do the sample sizes.

**P2:**
- SDEC haystacks reuse S1N backgrounds (chunks 30–49 on Gemma, 10–29 on Qwen), so don't pool the two probes.
- Log the IR channel count and the `sliding_window` value.
- The contrastive selector isn't "geometric"; it is a difference of routing masses.
- The "published" frequency baseline is a reimplementation; label it so.
- The "/657" in the load message is hard-coded.
- Qwen mass-matched random overshoots its target by 21% (1.72% vs 1.42%).
- Record whether the Gemma repo is a base or a tuned checkpoint.

### (c) Cross-model synthesis

1. **The radar protocols differ in difficulty.** On Gemma only the global layers are compressed; the local layers keep their full sliding window. On Qwen all 48 layers are compressed with a 256-token window. Gemma's 100% does not mean Gemma is "more compressible."
2. **Quest's collapse happens only on Gemma.** A plausible cause is how Gemma's global-layer keys are shaped (larger head dim, k_norm scaling, possibly NoPE channels or K=V) interacting with per-vector 4-bit floor/ceil quantization. Treat this as a hypothesis until the BF16-bound control and per-channel key-range logs exist.
3. **IR's real advantage is robustness across models, not peak accuracy.**
4. **The MoE results split by architecture.** On Gemma (dense MLP plus experts), calibration ranking is at least as good as random on all four metrics at 50%. On Qwen (pure MoE) it does much worse on code and ties on ARC. Two explanations fit:
   - The dense MLP acts as a fallback for skills outside the calibration set.
   - Qwen's experts are more sharply specialized.

   To tell them apart, measure how much routing mass the dropped experts receive on MBPP and ARC prompts in each model.
5. **Some differences aren't architectural.** Qwen/Qwen3-30B-A3B is the post-trained checkpoint (the base model is the `-Base` repo), so the GSM baselines (39% vs 62%) and GSM sensitivity don't reflect architecture.

## 5. Minimal Gate 16C to close the P0/P1 items

1. Inspect the Qwen router source. If its first output is probabilities, remove the second softmax and rerun the mass-ranked and mass-matched arms.
2. Record a sha256 of the script in every output. Rerun the Gemma radar from scratch (about 2.3 h on the L4).
3. Add radar arms: Quest with BF16 bounds, IR with BF16 summaries, the custom path with all blocks in BF16, and BF16 fetched blocks. Log `is_ir` and `sliding_window`, save per-item vectors, and add a hit rate for whether the FINAL entry's block was fetched.
4. Fix the MoE evaluation:
   - at least 5 seeds for each random arm;
   - dropped routing mass measured on each eval domain;
   - at least 64K calibration tokens, with the composition documented;
   - bootstrap intervals for CE;
   - GSM with at least 512 new tokens, numeric normalization and truncation logging;
   - Qwen run with its chat template, or the `-Base` checkpoint instead;
   - Holm correction over pre-specified contrasts;
   - the same arm set on both models.

This review covers only the pasted script and JSON; I didn't run anything. I couldn't read SoT v2.6, the earlier Opus passes, the transformers 5.22.1 source, or Gemma 4's config (sliding window, RoPE layout, K=V). The P0-2 bug and the architecture hypotheses above depend on those.
