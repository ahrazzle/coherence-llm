---
# PROJECT 89 DOCUMENT METADATA
doc_id: motif-ha001-head-causal-discovery-prereg-001
version: 1.1.0
last_updated: 2026-08-13
status: preregistered-local-discovery-only-unarmed
author: Codex
contributors: []

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: motif-vf001-prereg-001
    relationship: pre_data_scope_amendment_to
child_docs: []
related_docs:
  - doc_id: motif-first-anatomy-pilot-001
    relationship: follows
  - doc_id: video-baseline-custody-001
    relationship: uses_public_development_cases

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: experiment-preregistration
keywords: motif-video, attention-heads, dead-heads, oscillators, causal-discovery

# SYNCHRONIZATION
last_sync: 2026-08-13
sync_notes: FP32 reconstructed gated structural paths and whole-head partition safety frozen before data
---

# MOTIF-HA001: Head Anatomy and Causal Discovery Pilot

## Status and pre-data scope amendment

`PREREGISTERED_LOCAL_DISCOVERY_ONLY_UNARMED`.

HA-001 is a pre-data, run-specific amendment below VF-001. It narrows the next work to
development mechanics and local response. It does not relax, replace, or satisfy any
VF-001 causal, decoded-continuation, Calibration-B, held-out, conformal, physical-fold,
quality, speed, regeneration, repair, or publication gate.

The experiment is split into two chambers:

- **HA-001A** may run an observation-only head scout over two exact public development
  trajectories. It may emit only `dead_like_nomination` and
  `oscillator_like_nomination` proposal tags.
- **HA-001B** specifies the five local intervention arms and falsification laws, but is
  `UNARMED_REQUIRES_SEPARATE_BUDGET_AMENDMENT`. It may not run under HA-001A's resource
  or cost envelope.

No HA-001 artifact may say a head is causally dead, a causal oscillator, safe to prune,
safe to fold, or evidence that the dead-head pruning law transfers to video. Those
claims require the complete VF-001 causal and blinded held-out program.

The active Fold R7 experiment is false authority and out of scope. HA-001 must not
modify, monitor, query, release, rerun, reuse, or otherwise touch any Fold R7 resource,
receipt, service, checkpoint, worktree, process, or result.

## Exact lineage, model, and address space

The research branch descends from exact commit
`0b5a6f7f4e2df688362a1e9bd783b77bf5e4a89d`. The pre-amendment parent is
`f3269bac1defb6981c72749b6d8f3a498d2dff3e`.

The only model is `Motif-Technologies/Motif-Video-2B` at checkpoint revision
`6748a1f5861a859aca13b30a0c65dd6f9942ca35`, using Diffusers commit
`a3608b512ed7248499a44c61d954965ed9bdae4d`. The pinned transformer source has
41,610 bytes and SHA-256
`67658ccec6b5b057206f9e76e755ec3e727c098a5f539d11ebbcc751d17bc5b4`.

The head tensor is the exact output of Diffusers' attention dispatch before
`.flatten(2, 3)`, with shape `[B,T,12,128]`. The 52 processor sites contain 624
head addresses:

- 12 dual-stream self-attention sites;
- 16 single-stream self-attention sites;
- 16 single-stream cross-attention sites;
- 8 decoder self-attention sites.

The video prefix is exactly 114,080 tokens packed as `31×46×80`. A structural head
address is not eligible for a whole-head proposal unless every partition written by
zeroing that head is measured independently:

- dual-stream self-attention: `video` and `text`;
- single-stream self-attention: `video` and `text`;
- single-stream cross-attention: `video` queries only;
- decoder self-attention: `stream_a` and `stream_b`, each 114,080 video tokens.

This is 88 site-partitions and 1,056 partition-head addresses per scan context. The
same roster governs structural interventions in HA-001B. A video-prefix-only score may
be retained as a diagnostic, but it can never nominate a whole head.

The first and last two layers of every attention stack are protected from nomination:

- dual self: `0,1,10,11`;
- single self: `0,1,14,15`;
- single cross: `0,1,14,15`;
- decoder self: `0,1,6,7`.

This leaves 36 eligible sites and 432 eligible heads. Protection is a conservative
discovery wall, not evidence that protected layers are special.

## Frozen public-development split

All six trajectories are from the committed `development` partition of
`custody/public_prompt_bank.json`, whose exact file SHA-256 is
`0a364f8838e5b67c224584333c6c25bb1808a14732a87adeea070dbb52d3d80d`.
Seeds use `sha256(master_seed,prompt_id,replicate_index)-63bit` with master seed
`890735`.

HA-001A nomination uses only `dev-identity-01`, replicates zero and one, with seeds
`3981975081745729530` and `4876381332041954604`.

HA-001B validation, if separately armed later, uses only:

- `dev-motion-01`, replicates zero and one, seeds `9154128041562631331` and
  `802686125156673864`;
- `dev-texture-01`, replicates zero and one, seeds `1976121095712164787` and
  `7846713598673088465`.

These are a nomination/validation split inside public development data. The word
“validation” here means local development validation, never a held-out or scientific
validation claim.

## HA-001A: observation-only nomination scout

Both cases use the frozen 50-step scheduler and APG branch order: conditional then
unconditional. Head rows are captured at steps `0,12,25,37,49`. Therefore HA-001A has
exactly 200 transformer forwards and 1,040 site capture scopes. Across the exact
partition roster, it has 1,760 partition-site contexts and 21,120 partition-head rows.
The 12,480 video/`stream_a` head-context rows may additionally carry the bounded
spatiotemporal diagnostics below.

For each site, the bounded retained sketch is `[8,2,2,12,8] = 3,072` values:

- latent-frame indices `0,4,9,13,17,21,26,30`;
- row indices `0,45`;
- column indices `0,79`;
- within-head feature indices `0,18,36,54,73,91,109,127`.

Eligibility is computed on GPU over exactly 128 tokens per receiving partition. The
`video` and `stream_a` sample is the Cartesian product of the eight frozen frames with
rows `0,15,30,45` and columns `0,26,53,79`. The `text` sample uses local text indices
`0,4,...,508`, which begin at joint post-SDPA offset `114080`. The `stream_b` sample
uses the same 128 video-grid local indices at joint offset `114080`. Only reduced
scalars and the bounded video/`stream_a` sketch may cross to CPU. Full activations and
attention maps are forbidden.

### Frozen reconstruction of the exact gated receiving path

For head `h`, let `I_h = [128h,128(h+1))` and let `H_{h,p}` be its post-SDPA tensor on
the 128 sampled tokens of receiving partition `p`. Shared linear biases are excluded:
they are not attributable to one head. The primary signal `s_{h,p}` reconstructs the
timestep-conditioned, elementwise-gated contribution made by that head along the exact
receiving path at the matched residual add:

- dual self, video:
  `(H_{h,video} @ attn.to_out[0].weight[:,I_h]^T) ⊙ gate_msa`;
- dual self, text:
  `(H_{h,text} @ attn.to_add_out.weight[:,I_h]^T) ⊙ c_gate_msa`;
- single or decoder self, partition `p`:
  `(H_{h,p} @ block.proj_out.weight[:,I_h]^T) ⊙ gate`, where `I_h` is in the
  first 1,536 attention-input columns of `proj_out`;
- single cross, video:
  `(H_{h,video} @ cross_attn.to_out[0].weight[:,I_h]^T @`
  `block.proj_out.weight[:,:1536]^T) ⊙ gate`.

Here `gate_msa` is captured from dual `norm1` output 1, `c_gate_msa` from dual
`norm1_context` output 1, and `gate` from single/decoder `norm` output 1; each exact
gate has shape `[B,1536]` and is broadcast only across sampled tokens. The dual
receivers are the exact pre-add `hidden_states` and `encoder_hidden_states`. The
single/decoder receiver is the corresponding partition of the exact block-input
residual before its residual add. The cross receiver is that same pre-add video
residual, not the intermediate `attn_output`; its two linear projections must both be
composed before eligibility is measured.

All source activations, projection weights, timestep gates, and matched residuals are
the exact runtime BF16 tensors. For the bounded selected tokens only, the runner casts
them to FP32, performs the head projection, gate multiplication, cosine, and RMS in
FP32, and precomposes the two single-cross linear weights in FP32. This is a frozen,
deterministic mathematical reconstruction of the exact structural path. It is not a
byte-exact replay of the fused BF16 runtime write and supplies neither a physical-write
claim nor causal intervention/pruning evidence.

For FP32-cast exact matched pre-add residual tokens `r_p`, primary per-token
eligibility is

`e_{h,p} = cosine(s_{h,p}, r_p, eps=1e-8)`.

Every partition-head row emits exactly:

- `eligibility_mean`: signed mean of `e_{h,p}` over its 128 tokens;
- `eligibility_mean_abs`: mean of `abs(e_{h,p})` over those tokens;
- `projected_signal_rms`: RMS of the frozen FP32 reconstructed gated write `s_{h,p}`;
- `head_output_rms`: partition-local post-SDPA head RMS, diagnostic only.

Only video/`stream_a` diagnostic rows additionally emit
`direction_autocorrelation_from_prior_selected_step`, `vector_coherence`,
`spectral_participation`, the three temporal fractions, and the three spatial
fractions from the retained sketch. Those frequency/coherence fields are not copied
onto `text` or `stream_b`. An implementation may optionally emit distinctly named
`diagnostic_ungated_eligibility_mean` and
`diagnostic_ungated_eligibility_mean_abs`, but they are diagnostics only and may never
enter `T_p`, `A_p`, proposal membership, or rank.

Fractions are finite, non-negative, and each temporal/spatial triplet sums to one within
`1e-6`. No correlational observable supplies missing intervention evidence. A missing
partition, wrong gate, wrong downstream composition, or wrong pre-add receiver makes
the entire structural head unresolved; video-only evidence can never substitute.

### Frozen nomination law

The transferred threshold is frozen before observation as

`tau = 0.96 / sqrt(1536) = 0.024494897427831782`.

For each required receiving partition `p` of one head, across its exact
`2 cases × 5 steps × 2 branches = 20` rows:

`T_p = abs(mean(eligibility_mean_p))`

and

`A_p = mean(eligibility_mean_abs_p)`.

A partition is individually dead-like iff `T_p < tau` and `A_p < tau`. A partition is
individually oscillator-like iff `T_p < tau`, `A_p >= 2*tau`, and its signed
`eligibility_mean` strictly changes sign between steps 0 and 49 in each of the four
`(replicate, branch)` pairs. Zero at either endpoint is not a reversal.

A whole head enters the dead-like proposal pool iff **every** required receiving
partition is individually dead-like. A whole head enters the oscillator-like proposal
pool iff every required partition is individually dead-like or oscillator-like, at
least one partition is oscillator-like, and every oscillator-like partition proves its
own four endpoint reversals. Reversal evidence cannot migrate between partitions; a
dominant-partition switch is not an oscillator. Thus cancellation cannot quietly enter
the dead-like pool, while a quiet side partition does not veto a genuine oscillator in
another partition.

Dead-like candidates rank by
`(max_p T_p ascending, max_p A_p ascending, tie_receipt ascending)`. Oscillator-like
candidates rank by `(min A_p among oscillator partitions descending, minimum endpoint`
`reversal magnitude across oscillator partitions×replicates×branches descending,`
`max A_p among dead-like partitions ascending, tie_receipt ascending)`, with the third
quantity frozen to zero when there are no dead-like partitions.
The tie receipt is SHA-256 of canonical JSON over seed `890739`, site ID, and head
index. Selection fills the two dead-like slots first, then the two oscillator-like
slots. Within a role, the second slot takes the best remaining candidate from a
different stage when one exists; otherwise it takes the best remaining rank. The
whole slate permits at most one nominated head per processor site and at most two per
attention stack, so a site cannot occupy both roles. The unique slate is at most four
heads. Missing or non-finite rows make that head unresolved rather than eligible.

HA-001A can falsify the simplest transfer scout in either direction:

- no eligible head with every required partition below both dead walls means no
  dead-like nomination;
- no eligible head meeting the complete-partition composite amplitude and
  same-partition reversal law means no oscillator-like nomination.

Neither outcome is a causal result.

## HA-001B: unarmed local intervention validation

HA-001B is fully specified so the proposal order cannot move after HA-001A, but it is
not authorized to execute. It requires a separate, future cost/resource amendment.

For the unique nominated candidate union, it would replay steps `6,25,43`, both APG
branches, all four public-development validation trajectories, and all five arms:

1. exact zeroing;
2. other-head mean replacement;
3. equal-L2-norm seeded orthogonal phase scrambling;
4. amplitude-only control using the identical orthogonal draw and matched displacement;
5. same-site matched-random-head zeroing.

The matched-random address is frozen deterministically before Phase B. Its pool is
every non-nominated head in the target's processor site. For each head, energy is the
mean across all required partition/scan cells of squared FP32 reconstructed
`projected_signal_rms`, floored at `1e-30` before the natural logarithm. Select the
disjoint pool member with minimum absolute log-energy distance to the target, then the
existing target-head tie receipt. The ordered pool, selected control, distance, and
selection-law version are receipt-bound; runtime randomness cannot choose the head.

Every structural arm applies across every required receiving partition for its site:
video+text for dual/single self-attention, both 114,080-token streams for decoder self,
and video for single cross-attention. The untouched APG branch, guider state, scheduler
state, input latent, conditioning tensors, and random state remain byte-identical to
baseline. The changed branch is recombined through the frozen APG rule and one exact
scheduler step.

For the guided velocity `v` and next latent `z_next`, local damage is

`D_local = 0.5 * (||v_arm-v_B0||2/(||v_B0||2+1e-8) +`
`||z_next_arm-z_next_B0||2/(||z_next_B0||2+1e-8))`.

At most four unique candidates may run. The maximum is therefore
`4 candidates × 4 cases × 3 steps × 2 branches × 5 arms = 480` intervention replays.
There is no decoded continuation, perturbed full trajectory, repair, folding, quality
evaluation, or speed profiling in HA-001B.

Within each of the six `(step, branch)` cells, the two replicates are averaged inside
each of the two prompt groups. The exact VF-001 cluster bootstrap draws 10,000 samples
of two prompt groups with replacement under seed `890741`. Its 95% interval uses the
2.5th percentile with NumPy method `lower` and the 97.5th percentile with method
`higher`.

A head is only `local_dead_consistent` when both zero and mean-replacement have 95%
upper damage bound `<=0.02` in each of the six cells. It is only
`local_oscillator_consistent` when the phase-scramble 95% lower bound minus the
amplitude-control 95% upper bound is `>=0.10` in each cell. Missing arms or cells yield
`LOCAL_UNRESOLVED`. These local tags are diagnostic only and cannot be promoted to
VF-001 causal roles.

## Mechanics gates

Before HA-001A may emit nominations, the runner must prove all of the following in one
receipt-bound execution:

1. exact branch/base/model/checkpoint/config and selected execution-source bytes, plus
   byte equality with the prior successful A100 installed-package inventory;
2. one physical A100-SXM4-40GB and the frozen deterministic SDPA policy;
3. exact runtime traversal of all 52 declared processor sites and 624 head addresses;
4. exact `[B,T,12,128]` post-SDPA pre-flatten tensors and the 114,080-token video prefix;
5. the exact required partition roster and frozen 128-token sample for every site;
6. every exact BF16 source tensor, structural projection path, partition boundary, and
   matched pre-add receiver at every site, reconstructed by the frozen FP32 law;
7. observation wrappers return the original tensor object unchanged;
8. every processor, gate hook, receiver hook, and dispatch function is restored on
   normal exit and exception;
9. the exact 200-forward order and complete 21,120 partition-head row roster;
10. bounded retention, finite observables, byte receipts, and diagnostic-only isolation
    of any ungated measurement;
11. no attention maps, full activations, decoded video, or unlisted outputs retained;
12. checkpoint bytes are unchanged after execution.

Any failed mechanics gate represents `MECHANICS_INDETERMINATE_NO_NOMINATIONS` as a
nonzero guest service, retained stderr, and no scientific result JSON. In
particular, a runtime or schema that cannot emit every partition-qualified gated-path
reconstruction must fail readiness; it may not fall back to a video-only structural
proposal.

## HA-001A work, cost, and TTL wall

The current envelope applies only to HA-001A:

- two baseline nomination trajectories and no intervention arms;
- at most 200 transformer forwards;
- expected model time at most four hours;
- one `a2-highgpu-1g` VM in `us-central1-f`, one A100-SXM4-40GB, one launch attempt,
  no fallback;
- guest soft deadline 21,600 seconds (6 hours);
- host delete-watchdog deadline 23,400 seconds (6.5 hours);
- provider hard-delete deadline 28,800 seconds (8 hours);
- at most 64 MiB (`67,108,864` bytes) for both the serialized result and total egress;
- hard cost ceiling `$29.763347` with no credit assumed.

The committed contract is not launch authority. A launch still needs the separately
authenticated host capability and fresh provider checks. HA-001B has no cost envelope
and remains unarmed.

## Abort and claim laws

Abort without retry or fallback on any identity, source, checkpoint, topology, shape,
partition roster/boundary, branch-order, scheduler, timestep-gate source/shape/value,
head projection, downstream linear composition, pre-add receiver, finite-value,
completeness, retention, serialized-result/egress ceiling, no-op, restoration, SDPA,
device, deadline, cost, receipt, or cloud-envelope mismatch; on OOM, timeout,
exception, unexpected network access, extra output, or evidence of a Fold R7 touch; or
when any work ceiling would be exceeded.

Partial results cannot be padded, relabeled, imputed, or used to change thresholds,
steps, cases, candidate caps, or tie breaks. A null result is useful. A broken receipt
is compost, not authority.

The decisive future transfer claim remains outside HA-001: causal intervention on
complete declared grids, decoded same-seed continuation, blinded held-out quality,
physical pruning/folding, actual end-to-end wall-clock gain, and no increased
regeneration rate. Until those gates pass, the dead-head pruning law has not been
confirmed to transfer to video models.
