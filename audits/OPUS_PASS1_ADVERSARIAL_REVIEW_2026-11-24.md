Warning: this sign-in ends between 2026-11-28 and 2026-12-01 (in 4 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# Referee Report: Lohe Compression Source of Truth, Registry, and the Nov 24 Experiments

*I audited only the pasted documents and JSON summaries. This session had no file access, so I could not open the scripts or `rope_uvir_gqa_fiber_fold_20261124.json`.*

## 1. Verdict and overall assessment

**Major revision. Do not send this to collaborators yet.** Several headline claims are contradicted by the project's own JSONs. One metric field is broken by a code bug. The byte accounting inflates the KV ratios several-fold. The "2 families" label is false for the Anderson-IPR result. The Source of Truth (SoT) also discloses, in plain text, the mechanisms it marks as held for patent filing.

## 2. Blocking defects and code or math bugs

- **B1. `fact_recovery_pct` is garbage.** It reads 1.1e10 to 2.0e10 in every arm. In this damage model, damaged fact NLL (3.143) is *lower* than pristine (3.463), so the recovery denominator is negative or zero and gets clamped to an epsilon. Anything that reads this field is broken. It also shows that this damage model does not damage facts as measured by NLL.
- **B2. The sphere picture does not describe these models.** GPT-2 and SmolLM2 are pre-norm. In a pre-norm model the residual stream is `x + Δ(Norm(x))`, and nothing renormalizes it. `NormalizedResidualRetraction` covers post-norm `Norm(x+Δx)`. The data confirm this: `sym_norm` grows from 105 to 1265, and SmolLM2 L28 is 97.5% radial. On a sphere the radial share would be zero. The `lean_backing` listed for M1 is decorative.
- **B3. Checkpoint provenance is unclear.** The "SmolLM2-135M" anatomy ran on `.../worktrees/fold-shannon-recovery/.../repair_precision_execution_20260905/model`. That is a repair artifact in another worktree, not shown to be the stock model. Base CE also differs between files (3.579 in JSON1 vs 3.2014 in the controls file). The SoT cites JSON1 for AUC 0.9187, but JSON1's `exp1a_exp98_correlation` for this model is `{}`. The number exists only in the controls file.
- **B4. The M9 prior is not causal at fold time.** The atoms for the folded region [4:1028] are weighted by queries from positions 1267–1282. In a streaming runtime the fold happens when tokens leave the window, so those queries would not exist yet. The scheme is query-aware compression of the SnapKV type, scored on the 64 tokens right after the query window. That is the best case for it.
- **B5. Byte accounting.** The ratios count only the folded region. Including the 4 sink and 256 window tokens, the whole-cache ratios are:

| Headline (folded region) | Whole cache |
|---|---|
| 7.9× | ≈3.3× |
| 3.9× | ≈2.5× |
| 157.5× | ≈4.8× |

  "0.127× native GQA BF16 bytes" is false as written.

## 3. Major scientific confounds and missing controls

- **Δθ is relative write norm.** On GPT-2, `||w||/||x||` scores AUC 0.8476 against 0.8532 for Δθ. "Crushing" is measured against unnormalized baselines, and residual norm grows 10–100× with depth. The geodesic interpretation adds nothing that was measured.
- **The SmolLM2 AUC rests on 6 unsafe heads out of 90.** The Hanley–McNeil standard error is about 0.08, so the 95% CI is roughly [0.77, 1.0]. The report does not say why 90 of the 270 heads were chosen or how the "unsafe" threshold was set. The ground truth uses zero-ablation, not mean-ablation.
- **Below-0.5 AUCs are reported as "crushed."** GPT-2 `radial_cos_abs` at 0.2835 is 0.7165 with the sign flipped. EXP-98 structural is 0.727 flipped.
- **M8/M9 rest on one passage with 64 scored tokens.** One token equals 1.56% top-1. Equal-byte baselines are missing:
  - StreamingLLM (sink + window, folded region evicted)
  - KIVI or 4-bit KV (≈4× at near-zero ΔNLL; M5 already claims about 6.7×)
  - SnapKV or H2O
  - Uniform subsampling
- **Joint (K,V) adds nothing.** K-only m4 gives ΔNLL 0.0661 vs 0.0631 for joint, and K-only has the better p90 (0.1082 vs 0.1154). All of the gain comes from prior weighting.
- **"Solves Stage-1 storage wall" is not supported.** Stage-1 was Qwen3-8B; this is one 135M passage.
- **The CLR repair result has two confounds:**
  - Recovery above 100% on in-domain ARC is fine-tuning gain. There is no control running the same steps on the pristine model.
  - The plain-Adam validation trace drops to 1.936 and climbs to 2.82, which is overfitting. The headline flip is an LR or early-stopping effect.
- **Repair arms and controls are missing or mislabelled:**
  - IPR lock (117.9%) is no better than the random-lock control (115.7%), whose validation trace is lower.
  - "Unconstrained" Adam logs 6 micro-rollbacks, so the rollback criterion is not tied to validation.
  - There is no arm with micro-transactions + LR halving and no lock.
- **The fact evaluation may overlap the repair training data.** Answer NLL falls from 3.46 to 1.14 and margin goes from −0.83 to +2.07. Check that evaluation items are disjoint from training items.
- **Active λ₂ is a bug fix, not a finding.** It is nonzero simply because dead nodes are excluded. Damaged (0.109) scores higher than pristine (0.096). After repair, every arm, plain Adam included, lands at 0.080–0.082, so it does not tell arms apart.
- **The OOD "forgetting" sign is wrong.** Damage *lowered* OOD NLL (3.918 → 3.381), and every arm stays below pristine. Margin is the meaningful metric: IPR beats random by 0.014, on one seed and 48 items, with no paired CI. It is not "zero prose cost" either: IPR recovers 70.4% vs 71.4% for random.
- **The Gemma 26B-it uncompressed WikiText PPL of 275.67 points to a template or domain mismatch.** "Repair" down to 43 is domain adaptation of an instruct model. That fits the factual corruption seen in v12. The 5–6× "recovery" claim is meaningless.
- **Attribution in M7 and Stack A:**
  - Gemma 4 is hybrid and only 5 of 30 layers fold, so flat decode speed is largely architectural.
  - Stack A needs stock Q3_K_M as a baseline, since Q3_K_M alone gives about 4×.

## 4. Number-by-number audit (against the raw JSONs)

**Matches:**
- 0.8504; 0.9187 / r 0.444 / p 1.18e-5 (controls file only)
- 42.8% / 21.4% (k=4); 117.9%; 26.4% / 11.4%
- 0.0346 / 0.0674; 0.0076 / 0.0108
- 157.5 / 126.0; KL 0.0267 / 0.0269; 89.1%
- IPR 1.92 / 2.75 / 0.078 / ≈25×; GPT-2 3.15×; GL +0.66 / 0.91; L28 97.5%

**Mismatches:**
- **Radial fold, SmolLM2 k=12:** the fold is *worse* than zero-ablation (ratio 0.818). Omitted.
- **Δθ on GPT-2:** 0.8504 / r 0.3178 in the main run vs 0.8532 / 0.3118 in the extra control. These are two definitions or two runs, and the difference is unreconciled.
- **M8 "28–47% dropped":** the data show 28.1% (46/64) and 40.6% (38/64).
- **M8 "matching or beating" full-dim fold:**
  - NLL is worse: 0.1043 vs 0.1016.
  - KL_mean is worse: 0.0562 vs 0.0552.
  - p90 is worse: 0.1394 vs 0.1391.
  - The top-1 edge is 57 vs 56 tokens out of 64.
- **Hodge "monotonic 0.480→0.349":** the series is 0.471, 0.459, 0.480, 0.349, 0.374. r = −0.536 with p = 0.089, not significant. SmolLM2's null (p = 0.32) is omitted. A ratio of about 0.5 is the iid-random null.
- **"Mid-layers 94–98% tangent":** L10 is 58.6% tangent and L15 is 88.6%.
- **IPR "energy-matched" is not matched:** masked energy is 0.0699 vs 0.1287. Against the near-matched arm (0.115), the high-surprisal ratio is 1.92 / 1.12 = 1.7×. Total CE is 2.16 vs 2.00. High-IPR high/low-surprisal ratio is 1.012, so there is no selectivity.
- **GPT-2 IPR goes the other way:**
  - High-IPR masking hits *low*-surprisal tokens harder (2.23 vs 1.07).
  - Low-IPR masking is more entity-selective (3.19 vs 1.34).
  - So the "2 families" label is false.
- **"Tiny w_perp" radial heads do not exist:** max radial fraction is 0.47 / 0.51.
- **"GL beats O":** false at d_v=8 on GPT-2 (3.133 vs 3.074).
- **RSS range:** SoT says 2K→524K; the registry says 2K→1M.
- **Qwen3 "3.8–5.9×":** GB and GiB are mixed. 16.4 GB is 15.27 GiB, which gives about 4.0–5.5×.
- **M5 negative ΔCE at 2.4-bit:** this is inside the noise floor. Report a CI.

## 5. What genuinely survives adversarial scrutiny

- Relative write magnitude (Δθ ≈ `||w||/||x||`) predicts unsafe heads far better than the τ=0.96/√d radial screen. Demoting τ is correct.
- The radial scalar fold reduces ablation damage at k ≤ 8 in both models.
- Within a bin, RoPE planes with θB ≥ π/2 average to near zero. Dropping them costs about +0.003 nats. This is expected analytically and useful for engineering.
- Query-prior weighting improves a multi-atom fold at equal bytes (0.063 → 0.035), on one passage.
- Micro-transactions with LR halving prevent divergent repair.
- Uniform 50% d_V cuts are honestly bounded. The dead-paths table is good practice.

## 6. Required edits before collaboration or scaling

1. Fix the `recovery_pct` sign guard and recompute every derived field.
2. Rewrite §1.1 for pre-norm models and remove `lean_backing` from M1.
3. Hash-verify the SmolLM2 checkpoint. Rerun JSON1 on the stock HF model and reconcile the two base CEs.
4. Δθ:
   - Report it head-to-head against relative norm on both models, with bootstrap CIs.
   - Use mean-ablation ground truth on all 270 heads.
   - Pre-register the unsafe threshold and use at least 3 corpora.
   - Downgrade the tier to PRELIMINARY.
5. IPR: restate it as a single-model result, include the contrary GPT-2 result, do a true energy match, and move "fact crystals" to HYPOTHESIS.
6. M8/M9:
   - Use at least 50 passages at several lengths.
   - Report whole-cache bytes.
   - Add the StreamingLLM, KIVI and SnapKV equal-byte baselines.
   - Use only queries available at fold time.
   - Strike "solves Stage-1."
7. Repair:
   - Run at least 5 seeds.
   - Add the pristine + same-steps control and the micro-tx-only arm.
   - Use hashed, disjoint fact sets.
   - Report paired-bootstrap margin CIs.
   - Retire the "forgetting vs damaged" framing.
8. Gemma: evaluate with the chat template or on the base model, then restate R1.
9. Use GiB throughout and add a stock Q3_K_M baseline.
10. IP:
    - The SoT itself discloses held mechanisms: the θ_mB ≥ π/2 cutoff, the monoid-inverse unfold, the deterministic-bin differentiable fold, and prior-weighted GQA atoms. Split it into a public document and a private annex before anyone outside sees it.
    - Check what 64/031,983 covers. If it is the "universal dimensional threshold," it may protect the τ claim the SoT marks FALSIFIED, while nothing for M7–M9 or R2 has been filed.
    - Releasing "OPEN" Δθ head pruning may create prior art against your own adiabatic-pruning draft. Ask counsel.
    - Strip the absolute `/Users/...` paths and keep the Colab notebooks unshared.
