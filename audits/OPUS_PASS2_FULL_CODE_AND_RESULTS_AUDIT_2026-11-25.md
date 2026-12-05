---
doc_id: opus-full-code-and-results-audit-2026-11-25
version: 1.0.0
last_updated: 2026-11-25
status: final-referee-record
author: Claude Opus (Adversarial Referee, Fresh Context)
contributors: [Antigravity (Packet Assembly & Remediation)]
domain: intelligence
sub_domain: compression
keywords: opus-audit, code-review, results-verification, ip-check, falsification
---

# Complete Claude Opus Adversarial Code & Results Audit (Gates 1–15, 2026-11-24 to 2026-11-25)

This document preserves verbatim all four independent fresh-context Claude Opus (`claude -p --model opus`) referee reports executed during the overnight compression validation campaign:
- **Pass 1A:** Line-by-line code audit of Gates 1–6 (+ Gemma 4 pre-flight checklist)
- **Pass 1B:** Line-by-line code audit of Gates 7–12 (identifying X1–X6 and Gemma 4 pre-launch P0s)
- **Pass 1C:** Line-by-line code audit of Hardened Gates 11A-v2, 12, 13, 14A, 14B (driving Gate 15 controls)
- **Pass 2:** Line-by-line audit of Gate 15 + number-by-number verification across all 19 raw JSON artifacts + SoT v2.5 + Public Brief v1.2 IP/honesty audit.

*Remediation note:* Every P0/P1 prose, framing, internal-consistency, and IP-safety finding from Pass 2 was subsequently applied to `LOHE_COMPRESSION_SOURCE_OF_TRUTH.md` (v2.5.1), `LOHE_COMPRESSION_REGISTRY.yaml` (v2.5.1), and `PUBLIC_COLLABORATION_BRIEF.md` (v1.3 — held pending patent counsel sign-off on `dtheta`). Open experimental follow-ups are preserved in Pass 2 Section 5 ("Top 5 next runs").

---

# PART IV (LATEST): PASS 2 — GATE 15 CODE, FULL RESULTS (GATES 1–15), CLOSURE CHECKLIST & PUBLIC BRIEF AUDIT

# PASS 2 Audit — Gate 15 code, results Gates 1–15, Pass 1 closure, public brief

## Verdict

- **Gate 15 code: no correctness bug found.** I checked the merged-softmax math, the causal mask indexing, GQA head grouping, the Wilson interval, the exact McNemar test, outward box rounding, and the INT4 pack/unpack. All are correct. What's wrong is test coverage: four of the controls look closed but don't fully test what they claim.
- **Number transcription: about 95% correct.** I recomputed about 150 numbers from the raw JSONs and nearly all match. The real problems are interpretation and omissions. Gate 15's own random-drop control contradicts the program's main MoE story, and neither document says so.
- **Public brief v1.2: NOT CLEARED to send.** It has one factual error about calibration, two misleading omissions, and one item that should wait for patent counsel.

---

## 1. Gate 15 code audit

**Verified correct:**
- **`wilson_ci`:** formula is right. For 0/50 it gives [0, 0.0713], matching the JSON.
- **`mcnemar_exact_p`:** computes 2·P(Bin(n, ½) ≤ min). I hand-checked 43–0 → 2.27e‑13, 47–0 → 1.42e‑14, 22–0 → 4.77e‑7, 10–0 → 0.00195, 6–1 → 0.125 and 3–3 → 1.0. All correct.
- **Decode mask:** `dec_start_sw = S+W-1` with `triu(diagonal=1)` masks key i exactly when i > W−1+l. `L_sw = S+W+L_dec−1` is covered with no gaps.
- **GQA grouping:** `q_dec[0].reshape(n_kv, n_groups, …)` matches the `repeat_interleave` layout. The `amax(dim=1)` gives one block selection per KV head.
- **Gather shapes:** `k_cold_blk[h_idx, tb_c]` has the right shape, and K and V are gathered with the same index.
- **Quest box:** `floor(min)` and `ceil(max)` with the clamp is a true outward bound.
- **IR band:** Qwen3 with θ=1e6 and B=32 gives planes m ≥ 14, so 50 planes and 100 dims. This matches `ir_dims=100`.
- **Gemma weight layout:** the BF16 reference `F.linear(x, gu_bf[ei])` would raise a shape error if the checkpoint were stored transposed (H ≠ 2I). So the layer‑0 check really does confirm the layout. The shape assert alone does not, because it only compares the checkpoint against the HF skeleton, not against the layout `CleanInt4Experts` assumes.

**Findings:**

| Sev | Finding |
|---|---|
| **P1** | **The identity test can't catch scoring or indexing bugs.** With `k_unf = N_b` every block is selected, and softmax doesn't care about order. So a wrong score→block mapping, or a radar that scores the wrong block, would still pass. It validates gather and merge only. *Fix:* add an oracle radar (exact per-block max q·k) at k = 4 and compare it against a dense reference that masks the same blocks. |
| **P1** | **The IR-mask check is built to pass.** `uv_max == 0.0` is guaranteed by the `torch.where` line, so it can't fail. It does not test the real bug, which was UV dims polluting the quant scale. The docstring promises to "quantify the exact delta" between old and new masking, but no arm runs the old method. Also, the Gemma radar results (Gates 12/14A) and the Qwen3‑30B results (14B) were produced **before** this fix. They still carry the old mask unless they are re-run. |
| **P1** | **The high-power suite has no exact-KV or full-KIVI3 ceiling arm.** All three good arms stop at 47/50. Those three failures might also fail under full exact KV, for example because of the trailing-space tokenization in the prompt. Without a ceiling arm we can't say what 94% means. The decoy test (n=30) has no ceiling either. |
| **P1** | **The random-drop control matches expert *count*, not routing *mass*.** Dropping the least-used experts is guaranteed to hurt less than dropping average ones. So this replicates a known baseline (frequency-ranked expert pruning). It doesn't support anything "geometric". *Fix:* add a mass-matched random arm and an established published criterion as a baseline. |
| P2 | The patched `make_r` router is never checked against the HF router. Gate 12's `max_diff=0` check isn't repeated, and every arm, including pristine, runs through `make_r`. The pristine numbers are close to Gate 12, so this is probably fine, but it isn't asserted. |
| P2 | Docstring vs code: it says "2 seeds avg" but 30% has one seed. It says "zero-truncation SciQ" but `build_tail` truncates the end of each passage at 384 tokens. |
| P2 | `round(p, 8)` writes `p_value: 0.0` into the JSON. The 2.3e‑13 in the SoT is recomputed by hand and isn't in the artifact. Store raw or log p. |
| P2 | The 50 needle probes reuse 10 background passages, so the Wilson intervals assume more independence than exists and are slightly too narrow. |
| P2 | The layer‑0 check uses `randn` inputs, not real normalized hidden states. A 15% relative error per layer is large; describe it as such, not as "faithful". |
| P2 | Provenance: the JSON has no data hashes, no library versions and no script commit. `OUT_PATH` doesn't match the renamed artifact name. |

---

## 2. Number-by-number results audit

**Matched exactly (sample):**
- Gate 1: all paired differences and confidence intervals.
- Gate 2: AUC ranges (0.89–0.90, 0.75–0.81, 0.73–0.82, |cos| 0.44–0.64 / 0.60–0.64, w_norm 0.43–0.55 / 0.51–0.71); IPR energies, ΔCE and channel counts; Hodge r and p.
- Gate 3: all means, SDs and intervals.
- Gate 4: KLs, relative errors, ARC numbers.
- Gate 5: 16.894× / 35.249× / +0.05464 / 2.58×.
- Gate 6: all arms, including the "2.7× worse" ratio.
- Gate 8: all arms.
- Gate 9: B1/B2/B3, including 12.5× and 4.1×.
- Gate 10: dissociation 13.33 [8.67, 18.0] and margin 0.7658.
- Gate 11A‑v2 and 11B: all arms.
- Gate 12, 13 and 14A: all arms and ratios (37.5×, 3.8×, 10.1×, 8.0×, 2.1×, 9.4×).
- Gate 14B: −28.5%, −47.5%, +37.0pp.
- Gate 15: every Wilson interval, McNemar count, CE delta, 6.9×, 3.04×, +0.974 and 2.65× (that last one is the perplexity ratio e^0.974).

**Mismatches, cherry-picks and omissions:**

| Sev | Where | Problem |
|---|---|---|
| **P0** | Gate 15 B, Gates 12/14A/14B, Gate 10 | **The random control reproduces the SciQ dissociation.** `random_drop_50pct_s1` gives CL 78.0 / OP 98.3. Ranked 50% gives CL 77.0 / OP 99.3. The closed-minus-open gap is about 20pp for ranked and about 20pp for the random mean. In Gate 10, **wiki-ranked** `wiki_mlp_30pct` has a *larger* dissociation (19.67pp [14.3, 25.0]) than reason-ranked 40% (13.33pp). So closed-book is simply more fragile to any capacity loss. The "encyclopedia vs reasoning separation" and the "Geometric Reasoning Core proof" are **not specific to the ranking**. Neither document says this. |
| **P0** | Gate 15 B "zero math loss / generative mathematical reasoning" | GSM‑CE is teacher-forced cross-entropy on about 2K tokens of the **same "Problem:/Solution:" template the ranking was calibrated on** (GSM8K‑train). That is in-domain distribution matching, not generative reasoning. The real generative metric at the same 50% carve (Gate 14A) is **GSM‑EM 53.3% vs 66.7% pristine**, which is omitted. Gate 12 `wiki_experts_30pct` GSM‑EM 36.7% (−30pp) shows the calibration domain decides the outcome, and is also omitted. |
| **P1** | All Gemma BoolQ (Gates 12, 14A, 15) | Pristine BoolQ is 60.8–61.2%, which is at or below the majority-class rate (~62% "Yes"). In this harness the metric carries no information for Gemma. Saying the effect is "retired" is not enough; the metric is invalid for this model. Also, the "same" arm (ranked 50%) scores BoolQ 65.6 in 14A and 62.8 in 15, a 2.8pp drift between supposedly identical runs. |
| **P1** | Gate 12 exactness | `attn_max_logit_diff = 4.41406` is omitted. Only KL = 0.0011 is cited as a pass. Qwen and Llama were 0.72–0.75. |
| **P1** | "Universal radar law" (11A‑v2) | **Gate 15 contradicts it.** On QK-Norm Qwen3‑8B, `quest_box_k8` gets 94% S1N and 56.7% SDEC, so boxes don't "fail catastrophically". 14B `quest_box_k4` gets 60%. The law rests on n=10 per suite. Also omitted: on Llama, **every radar scores ≤30% on the decoy suite**, and `ir_centroid_norm_k4` scores 0% there. |
| **P1** | Gate 15 A | Omitted that `quest_box_k8` beats `ir_centroid_clean_k4` on decoys (56.7 vs 43.3). The ir‑k8 vs quest‑k8 decoy gain is not significant (p = 0.125), and the two tie on S1N (3–3). The honest headline is: **at k=4 the IR centroid dominates; at k=8 it's a statistical tie with a 2.5× smaller index.** |
| **P1** | Gate 14B | Two problems. First, `pure_moe_30pct_carve` and `…_plus_ir_k8_kivi3` are identical on every metric, with runtimes 1579.9 vs 1579.5 s. Confirm the radar patch was actually active. Second, pristine OP (90.7) is *below* CL (93.0), so the +7pp OP rise looks like a scoring-bias shift, the same pattern as BoolQ on Gemma. There is no random control on the pure-MoE model. |
| **P1** | "3-regime carving law" | One model per regime. Dense used SciQ-format calibration; the MoEs used format-disjoint calibration. The metrics differ (no GSM at all in 14B). No random controls. This is at most a hypothesis. |
| **P1** | Gate 2 radial fold | "k=16–32 improves CE across all 3 corpora" is false: WikiText k=32 fold is **+0.0703**. At k=16, zero-ablation is also negative (ARC −0.0168, GSM −0.0843), so most of the "improvement" is pruning itself. "Mean beats radial by 3–15×" is actually **1.7–16×** (GSM 0.127 vs 0.211). |
| **P1** | Gate 12 "ir_k8 beats full 3‑bit KIVI" | Only on WikiText ΔNLL (0.0089 vs 0.0097, no interval). KIVI3 scores 100% on all needle suites vs 41.7% S3N for the radar. |
| **P1** | §10/§11 Gate 6/8 "BREAKTHROUGH" headlines | There is no `window_only` null in Gate 6 or 8, and Gate 8 had the question inside the exact prefill (X1). Only Gates 11A‑v2 and later are valid strict tests, but the headlines still stand unqualified. |
| **P1** | Internal contradictions | §2 says Hodge on SmolLM2 is null (r=−0.19, p=0.32); Gate 2 says r=−0.70, p=1.8e‑5. §2 lists IPR as HYPOTHESIS though it is now falsified. §4 says "never run end-to-end" though 14A partly did. §7 gates aren't marked done. §9's Gate 4 "+3.3pp" headline isn't struck. §11's Gate 9 B3 "BREAKTHROUGH" isn't cross-referenced to 11B, where the same 85% UV cut costs −18pp GSM‑EM. |
| **P1** | Gate 7 | The one "significant" margin result (lower bound 0.0019) is 1 of 9 paired tests with no multiplicity correction, and its accuracy difference is +0.17pp [−0.85, 1.19]. "50.51 → 49.06, −1.28pp [−3.07, 0.51]" mixes two baselines: 50.51→49.06 is −1.45pp, and the interval belongs to the 50.34→49.06 comparison. "GSM_KL → 0.083" is the chord arm (0.0827), not closed-form (0.0862). |
| P2 | Comparisons at different k | "3.8×" and "10.1×" compare ir‑k8 vs quest‑k4. "8.0×" (14B) is the same mismatch. "37.5× at identical hot VRAM" compares 32 blocks unfolded vs 8. The fair comparison (`flat_ir_k8` vs `quest_k8`: WT 0.133 vs 0.220, S1N 100 vs 10) still wins clearly, so cite that one. |
| P2 | Small range and precision errors | "+2–11pp BoolQ" is actually +1.2 to +11.6. Gate 10's "p < 10⁻⁵" isn't supported by any artifact. "GSM‑CE +0.000" reports a 0.0002 nat difference on 2K tokens with no interval. |
| P2 | Omitted results | Gate 6 `snapkv_m4_plus_box_unfold_k4` has the best WT (+0.0218). Gate 9 `uniform_svd` at keep 0.75 beats UV‑only on WT. Gate 11B pristine radar needle was 81% (13/16) while the carved arms got 100%, which is noise at n=16. Gate 10 `reason_30` margin dissociation interval crosses zero. |
| P2 | §13 projections | These are projections to models I can't verify, including 50% pure-MoE carving that contradicts the program's own ~30% boundary. Label them HYPOTHESIS. |

---

## 3. Pass 1A–1C closure checklist

| Finding | Status |
|---|---|
| Full-unfold identity test (1C) | **Closed for gather/merge.** Still open: scoring→block index validation (partial-k oracle). |
| Post-quant IR mask pollution (1C) | **Closed in code.** Still open: the effect was never measured, and the Gemma 12/14A and Qwen3‑30B 14B radar results ran with the old mask. |
| n=10 power (1C) | **Partly closed:** Qwen3‑8B S1N and decoy only. Open: exact ceiling arm, S3N, and all other models (still n=10). |
| Gemma shape / KV-sharing / BF16-vs-INT4 (1C) | **Closed.** Router equivalence of the patched forward not re-asserted (P2). |
| Random expert-drop control (1C) | **Run, but it reopens the problem.** It's count-matched, not mass-matched, and it shows the SciQ dissociation isn't specific to the ranking. |
| X1 question in prefill / X3 grouped KIVI / X4 Llama BOS / outward box rounding | **Closed in Gates 11A‑v2+.** Gate 6/8 headlines in the SoT still need explicit demotion. |
| Gates 1/5 SnapKV is block-local, not global | **Open.** Real SnapKV and H2O equal-byte baselines never run (§7 item 2). |
| Gate 4 α tuned on test data | **Closed by reframing** (Gate 7 supersedes it); §9 headline still stale. |
| Gate 9 B3 equal rank-sum vs equal parameters | **Closed** by Gate 13B. Open: dense reconstruction only; no `FactoredLinear` runtime memory or FLOP measurement. |
| Gate 9 B2 R² measured in-sample | **Open.** |
| Gate 10 truncation and SciQ-format calibration | **Fixed for MoE only.** Dense Qwen3‑8B was never re-run format-disjoint, and Gate 10/11B numbers are still cited, including in the public brief. |
| ARC reused across Gates 4/7/9 | **Open** (no fresh held-out set). |
| Gate 2 sym/antisym split omits diag(γ) | **Open** (disclosed only). |
| Gate 3 batch-order confound | **Open, minor.** |
| Gate 13 UV/IR band overlap and q_norm coupling | **Open.** "UV-only" really means "high-frequency half" and overlaps the radar's IR band. |
| Gemma‑IT chat-template baseline PPL 275 (§5) | **Open.** |
| Exact-prefill protocol is optimistic | **Inherent; open** until a true streaming eval is run. |

---

## 4. Public brief v1.2 audit

**(a) IP leakage**

| Sev | Finding |
|---|---|
| **P0 (process)** | SoT §7.4 says counsel must first confirm whether publishing Δθ_h creates prior art against `adiabatic_pruning`. The brief already publishes Δθ_h / ‖w‖/‖x‖ head-ranking results and mean-bias folding. **Hold the brief until counsel answers.** |
| P1 | "Static **frequency-stratified factorization** tracks remain under provisional patent hold." Read next to "rotary positional parallel transport" in §1, this gives away the idea behind the Gate 9/13 UV-only QK SVD. Replace it with something generic like "certain weight-factorization and indexing methods". |
| P2 | "Exact-shadow fallback" (§2B) and "merge granularity g∈{4..1024}" hint at the hot-summary + exact-unfold architecture. Probably acceptable, but have counsel look. |
| ✓ | No mention of M7 Unfold, M8 radar or the θB ≥ π/2 cutoff, R2, C3‑L, or IR centroids. |

**(b) Factual alignment with the raw JSONs**

| Sev | Finding |
|---|---|
| **P0** | The 11‑25 addendum intro says all experiments ranked "strictly on GSM8K + WikiText with zero SciQ/BoolQ exposure" across all three classes, **including Dense Qwen3‑8B**. False: the dense SciQ numbers (95.7–96.3%, −13.3pp) come from Gate 10, which used SciQ-format calibration (SoT disclosure). |
| **P0** | The hybrid section omits that random drops give the same SciQ dissociation (78.0 / 98.3), while the brief calls the random control a "clean separation". |
| **P0** | "GSM‑CE … zero math loss" is presented as mathematical reasoning, without saying the calibration is in-domain and without the GSM‑EM drop (66.7 → 53.3, Gate 14A). |
| P1 | "~30% as the BoolQ-safe boundary" is based on two data points with no control. "Completely outperforms" random is an overclaim for a count-matched baseline. |
| P1 | The "pre-registered falsifications" and "multi-pass adversarial auditing" claims overstate. Gates 11–15 show no pre-registration, and this pass finds open P0s. |
| P1 | Gemma BoolQ 60.8% should be described as at or below majority-class, not just as "low". |
| P2 | Mean-bias "reduces damage by 3–15× vs zero-ablation": the actual range is 2.3–18.5× (GSM 0.290 vs 0.127). |
| P2 | "588 proven nodes" leaves out the one assumed axiom (K_BKT = 2/π). |
| P2 | Platonic Rotation 99.3% and the 82% activation sparsity aren't in any supplied artifact, so I couldn't verify them. |
| P2 | "Consistently outperforming raw write norm": on Qwen3 WikiText the intervals overlap (0.706 vs 0.755). |
| ✓ | All other brief numbers match the JSONs: 657/657, cos 0.9890, rel 0.1498, MoE CE deltas, 3.04×, 6.9×, Gate 14B numbers, Hodge, IPR, Gate 3, ARC‑1172 margin. |

**Minimum fixes before the brief goes out:**
1. Correct the dense calibration statement.
2. Add the random-drop SciQ result and reframe the section as "closed-book is generically fragile; routing-mass ranking protects calibration-domain CE".
3. Report GSM‑EM next to GSM‑CE.
4. Remove "frequency-stratified".
5. Get counsel sign-off on Δθ_h.

---

## Top 5 next runs (highest value per GPU-hour)

1. Gate 15A with an `exact_full_kv` and a `kivi3_full` arm on the same 50 + 30 probes, plus a partial-k oracle identity test.
2. Mass-matched random expert drop and a published frequency-based expert-pruning baseline on Gemma, with **GSM‑EM (n ≥ 100)** and an out-of-domain CE set.
3. Random-channel and random-expert controls for dense Qwen3‑8B (format-disjoint) and for Qwen3‑30B, measuring the SciQ dissociation.
4. Re-run the Gemma and Qwen3‑30B radar arms with the clean IR mask at n = 50.
5. Swap BoolQ on Gemma for a calibrated metric, or confirm the tokenization and template.

I was in plan mode, but none of the plan-file or exit-plan tools were available here, so this report is the only output. No files were read or changed.


---

# PART III: PASS 1C — HARDENED SCRIPTS CODE AUDIT (GATES 11A-v2, 12, 13, 14A, 14B)

# Adversarial review of the five hardened scripts (Gates 11A-v2, 12, 13, 14A, 14B)

**Verdict:** the arithmetic is mostly right now. Every index path I traced is correct: the causal masks, the tree index mapping, the INT4 pack/unpack, the router masking, and the `r(m+n)` count. The problems are in the claims and the controls. Two prior criticisms are still open in some scripts (X1 nulls, and format-disjoint calibration in Gate 12). There is one silent quantization bug, repeated in all five files. And several headline claims in the docstrings do not match what the code actually runs. I read only the listings you pasted and ran nothing; every point below comes from tracing the code by hand.

## 1. Did the prior critiques close?

| Item | 11A-v2 | 12 | 13 | 14A | 14B |
|---|---|---|---|---|---|
| X1 strict needles | ✓ | ✓ | ✓ | ✓ | ✓ (no 3N) |
| X1 null arms | ✓ window + random | ✓ window + random | ⚠ window only; the docstring promises `random_blocks_k8` but `arms` at L408-418 has none | ✗ Part 1 has no exact, window, random or quest arm | ⚠ window only; the docstring L18-19 promises random |
| X2 exactness check | ⚠ | ⚠ | ⚠ | ✗ none; the new `make_gemma4_tree_radar_fwd` is never validated | ⚠ |
| X3 group-wise KIVI G=64 | ✓ K side; V side see P2 | ✓ | ✓ | ✓ | ✓ |
| X4 BOS | ✓ Llama; not applicable to Qwen3 (no BOS token) | ✓ | not applicable | ✓ | not applicable |
| Outward box rounding | ✓ bound holds, but see the masking bug | ✓ | ✓ | — | ✓ |
| Passage-only truncation | — | ✓ L501 | ✓ L308 | ✓ | ✓ L318 |
| `r(m+n)` accounting | — | — | ✓ arithmetic; ✗ the "IR exact" claim | — | — |
| Format-disjoint calibration | — | ✗ **not closed**: `cal_reason` still uses SciQ-train "Context/Question/Answer" text (L697, L700) | — | ✓ L341-342 | ✓ L440-444 |

**What the X2 check misses:** it only compares the `exact_patched` path against the native model. None of the compressed-path code is ever checked, including gather, `topk`, merged softmax, `sc_unf` reshape and KIVI. Also, `KL<0.01` is about 10× too loose for a mathematically exact rewrite in BF16. Add a **full-unfold identity test**: two-tier with `k_unf=N_b` and quantization disabled must reproduce the exact model (tolerance about 1e-3 KL). That one test validates every gather path.

## 2. P0/P1 bugs and confounds

**P1 — the "IR-only" centroids and boxes are polluted by quantization.** This bug appears in every script: 11a L219-221, L227-229, L253; 12 L451-453, L477; 13 L245, L257, L268; 14A L161, L174; 14B L298.
- The code zeroes the non-IR dims first, then quantizes across the whole `d_h`.
- Because the zeros fall inside `[xmin, xmax]`, each zero comes back as an arbitrary value of size up to `sc/2`. Floor/ceil versions give up to one full step, and it varies per block.
- So the radar score picks up `q_UV · noise`, and that noise differs from block to block. The "IR-only" ablations are contaminated.
- The byte accounting also assumes only `n_ir` dims are stored.
- Fix: quantize only the IR slice, or re-apply `torch.where(mask, ·, 0)` after quantizing.

**P1 — "Zero-leakage" is overclaimed** (11a L10-11, 12 L22-23). The haystack prefix is prefilled exactly, so the W=256 window tokens have already attended to the needle at every layer. Needle information can reach the question through the window's K/V. `window_only_k0` measures that leakage floor. Report radar − window_only with paired McNemar tests, and drop the "retrieve from scratch" wording.

**P0 (for the 14A claim) — Stack B is never active on SciQ, BoolQ or GSM.**
- Prompts are ≤ 384 tokens, so `hidden_states.shape[1] <= T_hist` routes every call back to the native forward (14A L105; 14B L242 has the same guard). The "simultaneous A×B" numbers for SciQ, BoolQ and GSM-EM (14A L507-510, 14B L567-569) are Stack-A-only.
- 14A Part 2 also has no pristine, A-only or B-only arm (L492-495). The effects can't be attributed without a 2×2 design.
- The docstring promises "30% carve + optional 30% UV-only SVD" (L12-14), and the print at L327 says 30%/40%. The code runs 50% and 65% with **no SVD at all**.

**P0 — no random-expert-drop control at matched fraction in any carving arm** (12 L883, 14A L492, 14B L547). Without it, "calibration-ranked core" can't be told apart from "any 30% drop is fine, because Gemma has a shared dense MLP". Gate 12's wiki-vs-reason comparison is a partial control only, and it is format-confounded.

**P1 — Gate 13 Part B "keeps 100% of IR exact" is false on two counts.**
- (a) The UV set is planes 0-31 (`uv_dims`, L511). By the radar's own definition (`inv_freq·31 < π/2` with Qwen3 θ=1e6), IR starts at pair index ≈14. So planes 14-31 are IR to the radar but get SVD-compressed here. That directly confounds `S8K(rad)`.
- (b) Qwen3's `q_norm` and `k_norm` (L178-179) are RMSNorms over the whole head. An error in the UV dims changes the RMS, which rescales the "exact" IR dims too.
- The parameter-count arithmetic itself (L538, L547-553) is correct.

**P1 — the O(log T) tree claim is false.** The tree has two fixed levels: scan cost = N_b/8 + 8·m1, which is still linear in T. It is a constant-factor saving of 3-5×. The code also computes **all** fine centroids for every block (13 L262-268, 14A L155-161), so the scan saving exists only in the accounting. `compute_tree_stats` (13 L136-140) leaves the fine nodes out of hot VRAM ("can live in RAM"). That means a host-to-GPU fetch per decode step, per KV head and per layer, which is neither modelled nor timed. The tree index mapping itself is correct (L273-278).

**P1 — Gate 13 at 64K is out of distribution.** Qwen3-8B has `max_position_embeddings=40960` and no YaRN is set (L675). The 64K exact baseline is degraded, so absolute recall numbers at that length are not interpretable. Only within-run deltas are.

**P1 — Gemma loader: shapes are never checked, so a layout mismatch could pass silently** (12 L201-213).
- `set_module_param` and `_pack_tensor_int4_g64` never assert against the meta skeleton's shapes.
- If `experts.gate_up_proj` is stored on disk as `[E,H,2I]`, `_unpack_one`'s reshape (L109) still succeeds because the element count matches, and the weights become garbage.
- Bypassing `from_pretrained` also skips any HF weight-conversion mapping.
- Add `assert t.shape == meta_shape` for every tensor. Also add a one-layer check of dequantized versus BF16 expert output, with relative error below about 2%.

**P1 — Gemma KV-sharing is not guarded** (12 L357-361, 14A L104-108). The long-sequence global path ignores `shared_kv_states` and never writes it. Assert `getattr(text_cfg, "num_kv_shared_layers", 0) == 0`.

**P1 — INT4 experts change the model under test.** On an L4, "pristine 26B" is a model whose experts are round-to-nearest INT4 with min-max scaling (12 L514, all of 14B). Label every number W4-experts, and report the gap to BF16 (WT PPL at least) on a box with ≥ 64 GiB.

**P1 — the probe counts are too small to support most claims.** Strict needles are n=10, 12 and 10, so a 95% CI is about ±30 pp. GSM generation is n=30 or 50, about ±15 pp. Most comparisons between arms can't reach significance. Use at least 50 per probe type, report Wilson CIs, and use McNemar for paired arms.

**P1 — promised components are missing.** Gate 13's "Part C ridge-on-validation" (L30-31) has no code at all. 14A has no X2 assert. 14B's docstring promises a 40% carve and random nulls, but the code runs 30% and 50% with no random arm.

## 3. P2 items

- **BoolQ yes/no tokens (12 L724-725, 14A L383-384):** add `assert yes_id != no_id`. On SentencePiece, `" Yes"` can tokenize to `▁` first, which would make BoolQ score as "always No".
- **V quantization:** one min/scale over the full row (11a L69-72). For Gemma's `d_h=512` this is much coarser than KIVI's channel groups. It biases against KIVI.
- **14B L182 / L67-75:** nothing counts that all 128×3 projections per layer were loaded, so an unloaded `torch.empty` expert would pass the meta-tensor check.
- **Dequant precision (12 L110, 14B L105):** dequant arithmetic and the scales are BF16. That is about 6% of a quantization step at q=15. Use FP16 scales.
- **Loader correctness is never checked.** Both exactness checks run on the same loaded weights, so a loader error passes them. Add a reference-logit check against `from_pretrained` on a short sequence, at least once.
- **Gemma hot-VRAM× covers the 5 global layers only.** State that the ratio isn't model-wide.

## 4. Verified correct (traced by hand)

- **Decode mask:** `sc_sw` offset `S+W-1` and the block length match a K length of `S+W+L_dec-1` (11a L191, and the same pattern in all files).
- **Exact-path mask:** L178.
- **Rotation algebra:** the content-relative box score `R(−p̄)q · R(p−p̄)k` (11a L226-240).
- **GQA head order:** `q_dec_g` and `sc_unf` reshapes are consistent.
- **Tree indexing:** the tree gather and the candidate-to-global index mapping.
- **Router masking:** −inf before softmax, then top-k, renormalize, `per_expert_scale`. Exactness is checked at zero tolerance (12 L777-782, 14B L481-485).
- **INT4 nibble pack/unpack:** order and group broadcast (12 L90-91 / L107-110; 14B L84-85 / L102-105).
- **14B checkpoint keys:** `parts[2]`, `[5]`, `[6]` parse correctly.
- **Gate-up layout:** gate and up are stacked so `chunk(2)` works.
- **Teacher-forced slicing:** `logits_to_keep = al+1`, then `[:al]`.
- **Block/group divisibility:** every `F_len` is divisible by 64 and by 256.

## 5. Minimum fixes before trusting any numbers

1. Re-apply the mask after quantizing in every IR radar.
2. Add the full-unfold identity test to every forward, including an exactness check in 14A.
3. Add a random-expert-drop arm at matched fraction, and remove SciQ from Gate 12's calibration.
4. Run 14A as a 2×2 design, and evaluate Stack B only on long-context tasks.
5. Align Part B's UV set with the radar's IR boundary, or state the norm coupling explicitly.
6. Rename the tree to "2-level / constant-factor" rather than O(log T).
7. Raise the probe counts and add CIs.
8. Add shape and KV-sharing asserts in the Gemma loader.


---

# PART II: PASS 1B — CODE AUDIT (GATES 7–12 PRE-LAUNCH)

# Adversarial audit of Gates 7–12

This is a static read of the code you pasted. I ran nothing. I also couldn't open the installed `transformers` Gemma 4 source in this session, so every Gemma 4 API point below is marked **VERIFY**, not stated as a bug.

## Problems that affect several gates

**X1. Needle tests let exact attention do the retrieval (P0 for how the radar results can be read).** This affects Gate 8 (L162–175), Gate 10 (L303), Gate 11A (L132), Gate 11B (L98) and Gate 12 (L140).
- The prefix `out_prefix` (all positions before `T_hist-1`) uses exact, uncompressed attention at every layer.
- The question tokens sit at `[T_hist-len(q), T_hist)` (e.g. Gate 8 L323). So every question token except the last attends exactly to the needle in every layer.
- Their hidden states, which carry the retrieved code, then sit in the exact window W that the compressed decode query reads.
- Result: needle accuracy mostly measures "the last token reads the window". It does not measure "the radar found the block". The protocol is valid in the Quest sense (exact prefill), but it can't support the claim that the radar retrieves needles.
- **Fix:**
  - Add a `window_only` null arm (sink + W, F dropped) and a `random_blocks` arm with the same k.
  - Add a strict protocol where the decode tier starts before the question.
  - If `window_only` scores close to `exact`, the needle results say nothing about the radar.

**X2. There is no check that each patched forward is exact (P0 for Gate 12, P1 elsewhere).** No gate runs its reimplemented attention with zero compression and compares it to the original logits. Add one arm per gate, for example two_tier with `k_unf = N_b` and `cold_bits = 16`, or a `kind="exact_patched"` path. Then assert the max |Δlogit| is at bf16 noise level before any other arm runs.

**X3. The KIVI baseline is much weaker than real KIVI (P1).** `fake_quant_kivi_nbits` (Gate 8 L85, and its copies) quantizes keys per channel with one min/max over the whole F span: 16K–32K tokens. Real KIVI uses token groups of 32–128. This handicaps both `kivi_*bit_full` and the cold tier, and it flatters the radar-vs-KIVI comparison. The byte accounting at L117/L126 is internally consistent with this single group. With group-wise quantization you must add `2·d_h·2·(F/G)` bytes of scales.

**X4. Llama and Gemma inputs have no BOS (P1 for Llama, P0 for Gemma).** Every input is built with `add_special_tokens=False`. Llama-3 without `<|begin_of_text|>` behaves worse and its attention sink moves. Gemma is known to degrade badly without `<bos>`. The `S=4` "sink" is then just 4 arbitrary WikiText tokens.

**X5. Repeated use of the ARC test set (P1, statistical).** Gate 7 says the relative-kick scorer won in Gate 2, and Gate 4 used ARC-150 as its evaluation. If those choices (scorer, ridge α, cut sizes) were made by looking at ARC test numbers, then the Gate 7/9 ARC results are not clean OOD. None of the 9 paired comparisons in Gate 7 are corrected for multiple testing.

**X6. "Qwen/Qwen3-8B" is the post-trained model, not the base model (P2).** All Qwen gates feed it raw text with no chat template. That is the same template criticism Gate 12 is trying to close for Gemma. It's consistent across arms, but say so.

---

## Gate 7: `gate7_full_arc_closed_form_bias_fold_qwen3_8b.py`

**Verdict: MINOR CAVEATS** (one overclaim in the accounting).

**Checked and sound:**
- **ARC scoring (L172–173).** `log_probs[p_len-1 : p_len+c_len-1]` predicts tokens `p_len…p_len+c_len-1`. Right padding with a causal mask is safe. Strict `>` counts ties as wrong, which is conservative.
- **Per-head decomposition (L232–233).** The o_proj input is head-major after `transpose(1,2).reshape`, and `view(d_model, n_q, d_h)` matches the column index `h·d_h+j`.
- **Pruning masks.** Masking down_proj columns removes channel j. Masking o_proj columns per head is correct. Both mask shapes broadcast correctly in the KL polish, and the `pm_dev` keys match `named_parameters` names.
- **Mean-bias fold.** Replacing a pruned head with E[w_h] is a valid mean-field substitution.
- **Bias-aware closed form (L361).** Subtracting the static bias from Y when the hook adds it after o_proj is exactly right.
- **Sequential closed form.** X is recaptured after earlier layers are repaired. The targets are pristine outputs. Ridge is scaled by the mean of the diagonal. All correct.
- **State between arms.** `restore_snap` covers q/o/down on the target layers, which is everything modified. Hooks are attached and removed correctly. Arm 7 builds on arm 6 on purpose, and its paired comparison matches that.
- **Data splits.** Calibration uses train splits, rollback uses WT validation, evaluation uses test splits. No ARC data enters calibration. The tail-bucket KL is a valid lower bound on the full KL.

**Caveats:**
1. **"Zero runtime KV/attention cost" is false (L12–13, L573).** Qwen3-8B has 32 query heads and 8 KV heads. Pruning 4 query heads per layer frees KV only if all 4 query heads of one group are pruned, and that isn't enforced. The q_proj rows of pruned heads are also still computed. The real saving is o_proj columns plus the query compute of those heads, and only if they are physically removed.
2. **fp16 storage of Y (L227, L242).** Qwen's large activations could overflow fp16 in down_proj outputs. That would give inf, then NaN in the solve. Store Y as bf16 or fp32 (2.4 GB as fp16; fp32 doubles that), or assert `isfinite`.
3. **Docstring vs code.** The `solve_proj` default is α=0.05; it's called with 0.08. Harmless.
4. **Decoder-layer pre-hook (L221) depends on `hidden_states` being passed positionally.** It is in current Qwen3, but if it's ever passed as a keyword, this fails with IndexError.

## Gate 8: `gate8_ir_radar_32k_multineedle_2families.py`

**Verdict: MINOR CAVEATS on the code; the needle claims are invalidated by X1.**

**Checked and sound:**
- **RoPE helpers.** `rotate_half`, `rope_cos_sin` and `cat(freqs,freqs)` match HF's half-split convention.
- **Llama 3.1 RoPE scaling.** `rotary_emb.inv_freq` is stored after llama3 scaling, so the radar rotation matches. `attention_scaling` is 1.0 for llama3.
- **IR mask.** The test `inv_freq·(B-1) < π/2` combined with `cat([is_ir, is_ir])` selects dims m and m+d/2 for each plane. Correct.
- **IR centroid frame (L207–210).** R(t̄)·mean(k_pre), scored against post-RoPE q, is the correct relative-frame approximation. For Qwen it correctly uses keys after k_norm and before RoPE.
- **GQA mapping.** `q_dec[0].reshape(n_kv, n_groups, …)` matches `repeat_interleave`'s mapping (h → h//G), and the inverse reshapes at L259/L262 match.
- **Causality.** `dec_start = S+F+W-1` (kivi path) and `S+W-1` (two-tier path) both map column c to absolute position `T_hist-1+c`. The triu mask is correct, and the softmax over [sw | unfolded] is joint and exact.
- **Quest bound.** The upper bound q⁺·k_max + q⁻·k_min is correct. Its byte count is correct too.
- **Answer alignment.** Correct at L389 and L408.

**Caveats:**
1. The ranking and the claims depend on X1 and X3.
2. **Rounded box bounds (L216–217).** Round-to-nearest 4-bit quantization of k_min/k_max breaks the upper-bound guarantee. Use floor for k_min and ceil for k_max.
3. **Missing costs in the accounting (L106–136).** It leaves out the radar scan over all N_b blocks, the per-step transfer of cold blocks, and the fact that each KV head selects different blocks.
4. **Full logits (L354, L389).** These compute logits for all positions: about 10 GB of bf16 at 32K × 152K vocab. Use `logits_to_keep` as Gates 11/12 do.
5. **Little statistical power.** The WT CI comes from bootstrapping n=8 passages, which is meaningless. Needle n=16/36 has no CI at all; for a binomial, ±~20pp.
6. **Context length.** `T_hist+T_eval = 32,836` for Qwen, which is past its native 32,768. Minor.

## Gate 9: `gate9_trackB_geometry_compression_suite_qwen3_8b.py`

**Verdict: MATERIAL BUG in the B3 accounting; MINOR CAVEATS for B1/B2.**

**B3, UV/IR SVD (L364–409):**
- **Dim selection is correct.** `uv_dims = 0..31 ∪ 64..95` is planes 0–31, which are the highest frequencies in HF's layout.
- **Equal-rank-sum logic is correct for q and k.** For example, q at 0.75 gives 1024+2048 = 3072 = uniform; k gives 256+512 = 768.
- **BUG: "equal 25%/50% QK param cuts" is false.**
  - A rank-r factorization of an m×n matrix costs r(m+n) parameters.
  - Uniform rank 0.5 on q (4096²) costs 2048·8192 = 16.8M, which is **0% saved**.
  - Uniform rank 0.75 costs **+50% parameters**.
  - The split arms cost (r₁+r₂)(m/2+n), which is fewer parameters at the same rank.
  - The weights are also copied back dense, so nothing is actually saved.
  - The comparison is equal-rank, not equal-parameter. Relabel it, or match parameter counts.
- **Confound.** Qwen3's `q_norm`/`k_norm` RMS-normalize each head over all 128 dims after projection. Truncating the UV rows changes the RMS, which rescales the IR dims too. So this isn't a plane-local intervention.

**B2, cross-layer KV:**
- The cosine/R² is computed on post-RoPE K at matched positions, which is fine.
- **Overfit R² (L204–211).** R² is in-sample: 1024 regressors fit on 1,536 tokens. The resonance atlas is optimistic and the pair ranking is overfit. Report held-out R².
- The donor/receiver exclusion logic is correct, and src < dst guarantees the cache is filled before it's read.
- The SDPA mask pass-through is OK. HF's boolean SDPA masks use True = attend.
- **`linear_transport` "memory saved" (L294) only holds if the transported KV is recomputed every decode step.** That costs O(T·d²) per step. Say so.

**B1:**
- Sound: restore covers o/down; the bias hooks stay attached during the closed form, and `Y − b` is subtracted correctly; the masks are correct.
- **Caveat 1.** The self-generated calibration uses unseeded sampling, so it isn't reproducible (L84). Prompt + 112 tokens is about 128, so many sequences are padded with EOS.
- **Caveat 2.** Pruning 3/6/9 query heads saves no KV under GQA (same as Gate 7, caveat 1).
- **Caveat 3.** "500 untouched ARC" is the same test set Gate 7 used (see X5).

## Gate 10: `gate10_reasoning_core_min_proof_qwen3_8b.py`

**Verdict: MATERIAL BUG** (prompt truncation, plus the active-weight accounting).

1. **P0 truncation bug (L112–113).** `p_ids = p_ids[:320]` cuts off the end of the prompt. For long SciQ passages that removes `Question: … Answer:`, and the choice gets appended to a truncated passage. This only affects the open-book condition, so it biases the dissociation statistic directly. Truncate the passage from the left and keep the question and answer stem whole.
2. **P1 accounting (L472–478).** `qk_rem = 21.0·0.50` for "UV50" is wrong:
   - In factorized form the true QK remainder is about 71% (q ≈ 12.6M/16.8M, k ≈ 2.4M/4.2M).
   - Stored dense, as the code does, the remainder is 100%.
   - The fraction also leaves out embedding and lm_head (about 1.2B of Qwen3-8B's 8.2B). Label it "block params".
3. **P1 confound: calibration format matches the test.** `cal_reason` is SciQ-train in `Context/Question/Answer` form, which matches the `sciq_open` eval format. `cal_wiki` differs in both domain and format. So "reasoning-ranked" means "ranked on the eval format", and the dissociation is confounded by in-distribution calibration.
4. **P1 ceiling effect.** Pristine open-book accuracy is probably above 90%, so it has less room to fall than closed-book. Report the change relative to headroom, or as a logit/margin difference. The margin version is already computed; lead with it.
5. **Sound:**
   - The permutation is shared between open and closed, so pairing is correct.
   - The hook signatures are right (pre-hooks take `inp`).
   - Hooks are removed between arms, and `restore()` covers q/k/o/down.
   - The paired bootstrap is correct.
6. **Inefficiency.** The `geo_core_40pct_plus_ir_radar` arm reruns every SciQ/WT/GSM evaluation identically; only the needle test differs. Wasted time.

## Gate 11A: `gate11a_universal_radar_fast.py`

**Verdict: MINOR CAVEATS on the code; X1 and X4 apply.**

**Checked and sound:**
- **`logits_to_keep` alignment.** Keeping al+1 logits and taking `[:al]` maps positions `T_hist-1…` to targets `tok[T_hist:]`.
- **Content-frame box.** q·R(t)k = (R(−t̄)q)·R(t−t̄)k, which the code implements exactly via `cos_neg_bar`/`sin_neg_bar` and `cos_rel`/`sin_rel`. The bound is exact on the IR dims before quantization. Dropping UV makes it a heuristic, not a bound; state that.

**Caveats:**
1. Underpowered: n = 10/12/8 needles, 6 passages.
2. **Decoy placement.** The true decoy slot is `i%10` for i<8, so it never lands in slots 8–9. That's a depth bias.
3. **No length assert.** `load_wikitext_passages` has no assert, so a short passage would silently misalign the targets.

## Gate 11B: `gate11b_adversarial_falsification_qwen3_8b.py`

**Verdict: MINOR CAVEATS.**

**Sound:**
- **BoolQ.** Right padding with `logits[len-1]` is correct. `" Yes"`/`" No"` are single tokens in Qwen.
- **GSM generation.** Left padding goes through `generate`, which builds position_ids from the mask. The `\nQuestion:` split and the regex are OK.
- **Bootstrap.** Paired, correct.
- **Strict UV SVD.** IR is kept exact.

**Caveats:**
1. **Truncation at L179.** `passage[:1400]` characters can cut out the evidence, and `ids[:384]` could in rare cases cut the instruction tail.
2. **GSM power.** n=50 gives about ±14pp CIs, which can't resolve small regressions.
3. **Docstring.** It says 4 arms; the code runs 5.

---

## Gate 12: `gate12_gemma4_26b_scaleup.py` (pre-launch)

**Verdict: DO NOT LAUNCH yet.** It has one certain validity bug, several unverified API assumptions that will crash if wrong, and missing exactness checks.

**P0, certain:**
1. **No BOS anywhere except GSM generation (L266, 277, 390–395, 409, 419).** Gemma without `<bos>` gives a broken baseline. That defeats the stated purpose, a "clean base-model baseline". Prepend `tokenizer.bos_token_id` to every sequence. GSM generation does get BOS through `tokenizer(...)`'s default, so the arms are currently inconsistent with each other. Insert needles at positions ≥ S so BOS stays in the sink.
2. **The prompt-truncation bug from Gate 10 (L409).**
3. **Router mismatch between arms (L571 vs L544–556).** The pristine arm uses `orig_router_fwd`, but the pruned arms use a hand-written copy. Any difference in normalization, upcasting, softmax-vs-topk order, or renormalization becomes a confound in the pristine-vs-pruned comparison. **Fix:** run pristine through `r_fwd` with an empty mask, and assert `r_fwd(empty) ≡ orig` (probs, weights and indices) on a calibration batch first.
4. **No exactness check for the attention patch (X2).** It mirrors `q_norm`/`k_norm`/`v_norm`, the K=V path and the scaling by hand, without checking against the original. Required: patched with zero compression vs original, max |Δlogit| ≈ 0 on one 16K+65 sequence.
5. **X1 applies:** add `window_only` and `random_blocks` arms.

**P0, VERIFY against the installed `modeling_gemma4.py` (each one either crashes or silently invalidates):**
- **`full_attention_inv_freq` (L245).**
  - It must exist and have shape `[global_head_dim/2]`, with zeros for the NoPE planes and half-split layout.
  - If HF implements partial rotary by slicing (NeoX/Phi style, `inv_freq` of length rot_dim/2), then `rope_cos_sin` gives 128 dims instead of 512 and `apply_rope` fails to broadcast.
  - Add: `assert inv_freq_full.numel()*2 == cfg.global_head_dim`.
  - Also check whether the RoPE `attention_scaling` ≠ 1.
- **Single-tensor RoPE call (L124, L129).** It assumes `mg.apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=2)` takes a single tensor (Gemma-3n style). The Gemma-3 style signature (q, k, cos, sin) would fail.
- **Attention attributes.** `self.sliding_window` (None for global layers), `self.v_proj` (None when K=V), `self.v_norm`, `self.scaling` and `self.head_dim` must all exist.
  - For K=V, is V really `v_norm(k_proj(x))` taken before `k_norm`, as the code assumes?
  - Is there attention logit softcapping, an output gate, or any per-layer scalar the patch leaves out?
- **Return signature.** The patch returns `(attn_output, None)`; check that it matches.
- **Config and router names (L253, L436, L552).**
  - `cfg.global_head_dim`, `cfg.num_experts` and `cfg.top_k_experts` must exist.
  - `layer.router` must exist on **every** layer; if some layers are dense, this raises AttributeError.
  - The router must output `(probs, top_k_weights, top_k_index)`, and the router must have `.config`, `.norm`, `.scale`, `.scalar_root_size`, `.proj` and `.per_expert_scale`.
- **SDPA with d_h=512.** PyTorch's flash kernel tops out at head_dim 256. If SDPA falls back to the math backend at T=16,388, it materializes about n_q·T² scores (16 heads → ~17 GB in fp32) on top of ~52 GB of weights. That likely OOMs at the 60 GiB the assert (L239) allows. Smoke-test the peak memory for one 16K forward in the exact arm and in a patched arm.
- **Left-padded BoolQ (L478–482).** Pad query rows that are fully masked can produce NaN in SDPA. If those NaNs then reach V at pad positions, 0·NaN poisons the real tokens. HF usually handles this, but check `isfinite` on `l_last` in the smoke test.

**P1:**
- **No compression or byte stats are reported for TEST 1,** so the "hot VRAM" claims can't be computed. Note that K=V already halves the global KV natively.
- **Loading.** `.to(device)` after `from_pretrained` needs about 52 GB of host RAM. Use `device_map="cuda"`.
- **Routing mass (L434) uses `tw`, which already includes `per_expert_scale`.** So the ranking mixes routing frequency with a learned scale. Decide which one you mean and say so.
- **Docstring vs code.**
  - The docstring promises TEST 3/4 (Lohe anatomy, UV/IR SVD); they aren't implemented.
  - Probe counts: the docstring says 16 single needles; the code has 12. The "12 3-needles" in the docstring are 8 haystacks × 3 = 24 queries in code.
  - It says 80–95 GiB; the assert allows 60.
- **Power.** GSM-gen n=30 can't detect anything smaller than about ±17pp.

---

## Fixes ranked by severity

**P0**
1. **Gate 12:** prepend BOS to every sequence (and for the Llama arms in Gates 8 and 11A).
2. **Gate 12:** run two exactness checks before anything else: the attention patch with zero compression, and the router reimplementation with an empty mask. Run pristine through the same code path as the pruned arms.
3. **Gate 12:** verify the Gemma 4 APIs listed above (`inv_freq` shape, RoPE signature, K=V/`v_norm`, scaling and softcapping, router names on every layer). Smoke-test peak memory for one 16K forward.
4. **Gates 8, 10, 11A, 11B, 12:** add `window_only` and `random_blocks` null arms, plus a strict version with the question in the decode tier. Until then, the needle results don't show that the radar retrieves anything.
5. **Gates 10 and 12:** truncate the passage from the left, never the question/answer stem.

**P1**
6. **Gate 9 B3 and Gate 10 `calc_active_frac`:** rework the parameter accounting. Equal rank isn't equal parameters, the dense copy-back saves 0%, and embeddings are excluded.
7. **Gates 7 and 9:** remove the "zero KV cost" claim for query-head pruning under GQA, or prune whole KV groups.
8. **All radar gates:** switch to group-wise KIVI (G=32–128) and count its scales; use floor/ceil when quantizing the box bounds.
9. **Gate 10:** fix the calibration format confound and lead with the margin dissociation to address the ceiling effect.
10. **Gate 9 B2:** report held-out transport R².
11. **Gate 7:** apply a multiple-comparison correction, and record which hyperparameters or policies were ever chosen on ARC test numbers.
12. **Statistical power:** increase n for needles, GSM-gen and WT-long, and give every arm-vs-exact difference a CI.

**P2**
- Store Gate 7/9 targets in bf16/fp32 with an `isfinite` assert.
- Use `logits_to_keep` in Gate 8.
- Seed the Gate 9 self-generation.
- Assert passage lengths.
- Cover the decoy slots evenly.
- Reconcile the docstrings with the code.
- Label Qwen3-8B as post-trained.

Plan mode was on and this session didn't expose the file tools, so I didn't write the plan file or change anything.


---

# PART I: PASS 1A — CODE AUDIT (GATES 1–6)

I couldn't save a plan file in this session because no file-writing tool was available, so the full review is below. One gap first: **the Gate 12 script (Gemma 4 26B-A4B) is not in what you pasted.** You sent Gates 1–6 only. I can't sign off Gate 12 before launch until I see the file. A checklist of what most likely breaks when these patches move to Gemma is at the end.

I traced every index, reshape and mask by hand but ran nothing. Items marked "verify" depend on the version of `transformers` you have installed.

---

## Gate 1: `gate1_causal_fiber_fold_qwen3_8b.py`

**Verdict: MINOR CAVEATS.** No math bug. There is one protocol caveat, and it contradicts the "streaming-causal" wording.

**Checks that pass**
- **RoPE.** `rotate_half` (L42–45) and `rope_cos_sin_at_pos` with `cat(freqs, freqs)` (L52–56) match Qwen3's half-split layout. `ir_mask = cat([is_ir, is_ir])` (L189) correctly pairs dim j with dim j+d/2. `k_pre` is taken after k_norm and before RoPE (L426), so the "content" frame is right.
- **Causal-past prior (L126–129).** The slice has length F−B+P. Unfolding it with size P and step B gives exactly N_b windows, and window b starts at e=S+(b+1)B. The permute then reshape to `(n_kv, n_groups)` matches HF's `repeat_kv` and your `repeat_interleave` mapping (query head h → KV head h // n_groups). The last window ends before S+F+P ≤ T_hist−1 (P ≤ W), so no decode query is ever used.
- **Warm oracle (L153).** Uses positions T_hist−17 … T_hist−2, all before the first decode query. Nothing leaks from the targets; it only breaks the streaming assumption, as labelled.
- **Decode mask (L519–524).** k_cat is [sinks S | folded N_f | positions S+F … T_tot−1]. Position T_hist−1 lands at offset S+N_f+W−1, and L_dec = T_eval+1, so the triangle ends exactly at L_k. The `exact` arm reproduces the full model, and your sanity assert confirms it.
- **Target alignment (L391–392).** Logits at T_hist−1 … T_hist+62 predict tokens T_hist … T_hist+63. Correct.
- **Recursive split bookkeeping (L299–311).** The `cat` is the identity and `reshape(-1, half, d)` keeps groups head-major. Atom masses log(G/m) are count-based, which is correct.
- **Byte formulas.** KIVI: 0.5 bytes per element for K and V, plus d_h K scales and F V scales. Folded atoms: (k_dims + d_h)·2 + 2. Both are right per KV head per layer. SnapKV at m=4 and the joint_kv fold at m=4 really do have equal budgets (512 vs 514 bytes per atom).

**Caveats**
1. **P1: prefill is exact, only decode is compressed (L436–441).** Every prefix position, including the 256 window tokens and the folded tokens themselves, gets its K/V from exact full attention in every layer. Only the last 64 queries see the compressed cache. In real streaming, the window tokens' K/V would have been computed against an already-folded history. All arms, including StreamingLLM, share this advantage, so the paired comparisons stay fair. But the absolute ΔNLL is optimistic, and "strictly streaming-causal" is true only of how the prior picks tokens, not of where the K/V came from. Describe it as "post-prefill compression for decode."
2. **P1: the SnapKV baseline is weaker than real SnapKV (L246, prior at L133–135).** The softmax runs over the B=32 keys of one block, and every block gets exactly m=4 slots. Real SnapKV uses a global softmax from an observation window at the end of the prompt, pools the scores, and spreads the budget unevenly. Call this baseline "block-local causal top-m".
3. **P2: `active_k_dims_recorded` holds only the last call's value (L422/502).** For joint_kv with m=4, the split groups don't cover contiguous positions, so `span` (L187) and therefore n_ir change from layer to layer and passage to passage. The byte accounting uses whichever value came last. Accumulate a mean instead. The monopole arms are unaffected because their span is always B−1.
4. **P2: the split ranks by √w·proj, not by proj (L269–289).** The top eigenvector of the Gram matrix gives u_i ∝ √w_i·(dk_i·v), so with a non-uniform prior, the median split is distorted toward low-weight tokens. The docstring says "exact leading singular vector" but the ordering key isn't that. Sort by `dk @ v1` instead.
5. **P2: the window grows during decode.** By the last scored token it holds W+63 exact tokens while the accounting assumes W. The bias is small and optimistic.
6. **P2: KIVI scales are taken over all F tokens (L98).** That needs the future of F, so it can't be done while streaming, and it is coarser than KIVI's group-wise scales. That handicaps the baseline.
7. **P2: statistics.** The percentile bootstrap at n=16 under-covers. You run 9 paired tests with no multiplicity correction. The 2K and 8K passages start at the same tokens (L82), so the two regimes aren't independent. Infinite fold ratios serialize as `Infinity`, which isn't strict JSON.

---

## Gate 2: `gate2_lohe_anatomy_qwen3_8b.py`

**Verdict: MINOR CAVEATS.** One interpretive problem (P1) and one clamp bug (P2).

**Checks that pass:**
- The per-head residual write `einsum(xv, W_h)` (L176) is exact because o_proj has no bias.
- The radial α = Σw·x / Σx·x (L192–193, L250) is the correct least-squares scalar.
- In the radial fold (L421–428), attn_out − w_h + α_h·x is algebraically consistent, because x is the pre-norm residual that the attention write is added to.
- Mean ablation uses the calibration-split mean and is evaluated on the eval split, so they are disjoint.
- The AUC formula (L101–102) is the correct Mann–Whitney estimate.
- The GQA head mapping in the Hodge function (L617) is correct.

**Caveats:**
1. **P1: the symmetric/antisymmetric split isn't basis-invariant (L614–620).** The OV map acting on the residual is actually W_O·W_V·diag(γ_input_layernorm). The code leaves out γ, and the sym/antisym energy fraction changes under any non-orthogonal rescaling, so the depth trend may just reflect γ. Include diag(γ), or report an invariant such as the spectrum of the symmetric part of the normalized operator. "Hodge" is also the wrong name for this.
2. **P2: dθ is capped near 90° (L186).** `clamp_min(1e-6)` on (‖x‖ + w·x̂) means any head that writes against x by more than ‖x‖ reads as about π/2 instead of more than π/2. Use `atan2(wperp, xn + wdx)` with no clamp.
3. **P1: statistical power.** Each corpus has 1,024 eval tokens (8×128, L53). The head bootstrap resamples heads only, not tokens, so the CIs leave out token-sampling variance in ΔCE. The 1%-of-CE "unsafe" labels will be noisy.
4. **P2: the "param_sha256" (L40–50) hashes only the first and last 64 values of each tensor.** It is a fingerprint, not a checkpoint hash. Rename it, or hash the safetensors files.
5. **P2: the IPR controls are matched on energy but not on channel count, and can overlap the high-IPR set (L521–549).** Only the low-vs-high mismatch is reported; random-vs-high is not. The selectivity ratio d_hi/|d_lo| is unstable when d_lo ≈ 0.
6. **P2 (verify):** `register_forward_pre_hook` on the decoder layer (L228) assumes `hidden_states` is passed positionally. It will throw IndexError if your `transformers` version passes it by keyword.

---

## Gate 3: `gate3_ipr_clr_ood_qwen3_8b.py`

**Verdict: MATERIAL BUG in the <35 GB branch, plus a confound in every branch.**

1. **P0, conditional on hardware (L500): gradient checkpointing with every input frozen.** HF's `gradient_checkpointing_enable()` defaults to `use_reentrant=True` and only calls `enable_input_require_grads()` for PEFT models. With the embeddings frozen, nothing entering a checkpointed block requires grad, so the loss has no `grad_fn`. `loss.backward()` will then raise, or in some versions every grad comes back None and each step does nothing without warning. Fix: `model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})` or call `model.enable_input_require_grads()`. Find out which branch your Qwen run actually took.
2. **P1: data order differs between arms (L315, L340, L372).** `rng = default_rng(seed+1009)` draws the random-lock permutations first, but only in the `clr_random_energy_matched` arm, and then draws `order` from the same generator. So within one seed, that arm trains on a different batch order from the others. Seeds are also the only source of variation, since `torch.manual_seed` controls nothing in a model with no dropout. Use a separate `default_rng(seed)` for `order`.
3. **P2: the configuration depends on GPU memory (L480–507).** Damage level, target layers and the trainable set all change with VRAM, but the JSON records only `target_layers`. Also log `head_prune`, `mlp_prune`, `trainable_suffixes` and `step_bs`.

**Checks that pass:**
- The Casimir projection U·Uᵀ·g acts on the output rows, so it commutes with the column prune and lock masks. Re-masking (L399–402) is redundant but harmless.
- Pruned columns stay at exactly zero, because they get zero grad, zero Adam moments, and are multiplied by the mask after every step.
- The pristine snapshot covers every pruned parameter.
- The ARC scoring slice `p_len-1 : p_len+c_len-1` is correct. Right-padding without an attention mask is safe under causal attention.
- The WikiText cal/train/val/test splits and the ARC test items are disjoint.

---

## Gate 4: `gate4_resonant_repair_qwen3_8b.py`

**Verdict: MATERIAL BUG.** The test set is used for model selection.

1. **P1, contamination (L622–624): the ridge α is chosen on held-out test KL.** `best_cf_snap` is picked using `ev["wt_kl"]`, which comes from `eval_wt`, the WikiText **test** set. Arm 4 (`tuning_fork_plus_chord_kl`) then starts from that snapshot and is reported on the same test set. Select on `val_gate` instead. Edge case: if every α gives a NaN KL, `best_cf_snap` stays None and `restore_snapshot(None)` crashes.
2. **P1, interpretation: the closed-form `err_after` (L366) is in-sample.** For down_proj, the solve has |S|≈9,830 unknowns per output row and only N=4,096 calibration tokens, so it is underdetermined and ridge carries it. Report the relative error on a held-out split.
3. **P2: the "zero false force" result (Control 0, L589) is guaranteed by the math.** At q=p, the gradient of the top-64-plus-tail KL is exactly zero. The only remaining gradients come from bf16 noise in batch-2 training versus batch-4 capture, and Adam rescales any nonzero gradient to roughly lr per element. So any drift you see measures Adam turning noise into full-size steps, not a force from the loss. To make a real claim, report the gradient norm alongside the update norm.
4. **P2:** Pristine layer outputs are stored as fp16 (L295, L299). Qwen's large outlier activations could overflow 65,504 and produce inf, then NaN in the solve. Store them as bf16 or fp32.
5. **P2:** Everything runs with one seed (42), so the arm comparisons carry no seed variance.

**Checks that pass:**
- Top-64-plus-tail KL is a valid lower bound on the full KL (coarse-graining). The q_tail formula is correct, and chord tensors are indexed by sequence, so batch size doesn't matter.
- The sequential layer-by-layer solve correctly sees the upstream repairs.
- The ridge normal equations and the column-mask re-application are right.
- The splits are disjoint, apart from item 1.

---

## Gate 5: `gate5_hybrid_memory_stack_qwen3_8b.py`

**Verdict: MINOR CAVEATS in the code, plus a P1 problem with the headline claim.**

1. **P1: the needle result can't separate retrieval from eviction.** The question tokens sit only in the last ~15 positions, inside the window. The causal prior scores block b using the queries right after it (positions e … e+64), never the question. So every prior-based eviction or fold arm is blind to the question by design, and 0% is guaranteed. "Single-pass eviction fails the needle" is shown only for this block-local variant, not for SnapKV, which scores tokens from the question window. Add a real SnapKV baseline: global top-k from the last ~32 query positions, with pooling.
2. **P2: `uv_drop` on exact SnapKV tokens (L165–167) zeroes the high-frequency dimensions of individual keys.** The UV-drop argument is that phases cancel inside an averaged group, which doesn't apply to a single token. It's a fine ablation, but it isn't the analytical result.
3. **P2: accounting.** For hybrid with kivi4, the K scale count uses `avg_nd` when the sharp tokens carry all d_h channels (L272). The naive and zero masses are constants and need no stored bytes. Both errors are conservative and small.
4. **P2:** 24 probes reuse 16 haystacks. Report Wilson CIs for exact-match accuracy.

**Checks that pass:**
- The Helmholtz mass math (L218–227) is correct: `scores.permute(0,2,1,3,4).reshape(M, G·P, B)` matches the head-major M order of `kl_b`, the gathers line up, and calibration uses causal past queries only.
- Needle construction keeps length T_hist and places the needle inside [S, S+F).
- Digit tokenization is consistent because Qwen splits digits one per token.
- The patched forward is the same as Gate 1's, so Gate 1's mask and alignment checks carry over.

---

## Gate 6: `gate6_two_tier_resonant_unfold_qwen3_8b.py`

**Verdict: MINOR CAVEATS, plus one false mathematical claim (P1).**

1. **P1: the "exact upper bound" doesn't hold after quantization (L271–272).** `fake_quant_tensor_4bit_per_block` rounds to nearest, so the quantized k_max can fall below the true max and k_min can rise above the true min. Use outward rounding: ceil for k_max, floor for k_min. The bound is also taken over the exact keys `k_f_raw`, while attention runs over the quantized `k_cold`. The interval formula Σ q⁺·kmax + q⁻·kmin is itself correct.
2. **P1: the hot-SnapKV tier differs between accounting and code (L173 vs L296–302).** The byte count assumes 4-bit UV-dropped keys (n_ir + d_h dimensions). The forward pass uses `k_cold` with all d_h dimensions and asymmetric KIVI, not Gate 5's tier. `total_with_cold_x` also leaves out `snap_bytes`.
3. **P2: `kivi_full` reports byte compression in the token-ratio column (L144).** Every token is attended, so `active_attn_tok_x` should be 1.0.
4. **P2: Gate 6's quantizer isn't Gate 5's.** Gate 6 is asymmetric with 16 levels and a zero point; Gate 5 is symmetric absmax with 15 levels. "Gate 5's KIVI scored 100%" therefore isn't the same quantizer you are sweeping here.

**Checks that pass:**
- Picking blocks with the current decode query (L289) is legitimate retrieval at query time, as in Quest, with no leak.
- Masking `k_cold` per (KV head, token) is equivalent to unfolding the selected blocks.
- Sinks and window are always visible, so no attention row is all −inf.
- The KIVI byte formula with scale and zero point per channel and per token (L142) is correct.

---

## All fixes, ranked

| # | Sev | File:Line | Fix |
|---|---|---|---|
| 1 | P0* | gate3:500 | `use_reentrant=False` or `enable_input_require_grads()` (*only matters for the <35 GB branch; check which branch ran) |
| 2 | P1 | gate4:622 | Choose α on `val_gate`, not test `wt_kl`; rerun Arm 4 |
| 3 | P1 | gate5/6 needle, gate1:133 | Add a real SnapKV baseline (observation window, global top-k); rename the current one "block-local causal top-m" |
| 4 | P1 | gate1/5/6 fwd | Describe the protocol as "exact prefill, compressed decode", not streaming |
| 5 | P1 | gate3:315/372 | Use a separate RNG for data order so arms see the same batches |
| 6 | P1 | gate6:271 | Outward rounding for the box radar, or drop the "exact bound" claim |
| 7 | P1 | gate2:614 | Include diag(γ) in the OV operator, or use an invariant measure |
| 8 | P1 | gate6:173 | Make hot-SnapKV accounting match what the code does |
| 9 | P2 | gate1:422 | Average n_ir over calls instead of keeping the last value |
| 10 | P2 | gate1:289 | Sort by the raw projection |
| 11 | P2 | gate2:186 | Remove the clamp on the dθ denominator |
| 12 | P2 | gate4:295 | Store pristine outputs as bf16/fp32, not fp16 |
| 13 | P2 | gate6:144 | `active_attn_tok_x = 1.0` for kivi_full |
| 14 | P2 | all | Multiplicity correction, Wilson CIs for needles, honest fingerprint name |

---

## Gate 12 (Gemma 4 26B-A4B): what will probably break

I don't have this file, and I can't confirm Gemma 4's architecture from memory. Check each item below against the actual `modeling_gemma*` file in your installed `transformers`.

1. **Mixed local and global attention layers.** Gemma 2 and 3 alternate sliding-window and global layers. A patched forward that ignores `self.sliding_window` silently turns local layers into global attention, which makes every arm meaningless, including the patched-exact check.
2. **Two sets of RoPE parameters.** Gemma 3 uses a different `rope_theta` for local and global layers and passes separate position embeddings. If you read `inv_freq` from `model.model.rotary_emb` alone and use it for every layer, UV/IR masks and refolded keys are wrong on local layers. Look up each layer's frequencies.
3. **Attention scaling.** Gemma scales by `query_pre_attn_scalar**-0.5`, not by head_dim. Use `self.scaling` everywhere, as your Qwen code does, and never `1/sqrt(d_h)`. If the model has logit softcapping, a patched path without it is not exact.
4. **Extra norms and head_dim.** Check for `v_norm` (present in Gemma 3n) and for a head_dim other than 128. Also confirm whether RoPE is half-split.
5. **Mixture-of-experts layers.** `layer.mlp.down_proj` may not exist (experts are separate modules), which would break the IPR, energy and pruning code from Gates 2–4.
6. **Module path.** With the multimodal wrapper, the layers live at `model.model.language_model.layers` and the patch target is `modeling_gemmaX.GemmaXAttention`. Patching the wrong class does nothing, and that only gets caught if the patched-exact check runs at every context length, not only 2K.
7. **BOS token.** `add_special_tokens=False` drops `<bos>`, and Gemma degrades badly without it. Prepend BOS and shift S so the sinks include it.
8. **Memory.** The weights take about 52 GB in bf16. Full logits at 8K over a ~262K vocabulary are about 4.3 GB in bf16. Pass `logits_to_keep` / `num_logits_to_keep`.
9. **The guard.** Keep the `exact_patch_check` assert and run it at both 2K and 8K before any other arm. At 8K it is currently skipped (Gate 1, L669).

Send me the Gate 12 file and I'll go through it line by line against these points.
