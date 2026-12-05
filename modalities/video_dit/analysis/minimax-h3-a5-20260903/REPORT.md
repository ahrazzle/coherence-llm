---
doc_id: minimax-h3-a5-posthoc-autopsy-001
version: 1.0.0
last_updated: 2026-09-03
status: posthoc-analysis-not-confirmation
author: Codex
contributors: []
parent_docs:
  - doc_id: minimax-h3-a5-downstream-harvest-001
    relationship: analyzes
domain: intelligence
sub_domain: video-compression
keywords: h3, causal-repair, off-target-damage, finite-displacement, nonlinearity
last_sync: 2026-09-03
sync_notes: Analyze retained A5 bytes without changing the experiment or launching compute
---

# A5 Autopsy: Where The Repair Predictor Breaks

A5 produced valid, replayable mechanics data. Its selection gates rejected all three probe
states. This analysis explains several rejection mechanisms and identifies one cooperative
pair worth testing. It does not rescue the preregistered result or authorize a shortcut.

Every percentage below is normalized **squared output-error recovery relative to the folded
baseline**, unless explicitly labeled otherwise. Positive recovery means less error; negative
recovery means more error. These are not video-quality percentages. Layer addresses are the
zero-based indices in the retained runner.

## 1. Credit The Correction, Charge The Damage

Let `T = native_output - folded_output`, `R = repaired_output - folded_output`, and
`E = ||T||²`. The exact finite-displacement identity is

`recovery = 2<T,R>/E - ||R_parallel_to_T||²/E - ||R_orthogonal_to_T||²/E`.

The first term credits movement toward the desired output. The remaining terms charge the
entire movement, including newly introduced off-target error. This is exact algebra from
the retained output vectors, not a Taylor approximation or a new empirical law.

A5's directional score uses the first-order term to rank candidates, subject to a stability
gate. That gate correctly refused deployment. Positive directional alignment alone would
have been misleading: at restoration fraction 1/8, **23 of 53 positively aligned cell/output
responses still increased error**. Across all 72 cell/output combinations at that fraction,
the median share of response energy orthogonal to the repair target was **98.57%**.

For layer 26/video at timestep 0.45 and fraction 1/8, the video output decomposes as:

| Contribution | Normalized recovery contribution |
| --- | ---: |
| Movement toward the desired output | +57.15% |
| Parallel displacement cost | -8.17% |
| Target-orthogonal displacement cost | -86.38% |
| Actual net recovery | **-37.39%** |

This is not merely overstepping along the right direction. Off-target motion accounts for
most of the response energy in this example. The analysis tests also include pure parallel
overshoot, so those two mechanisms are not conflated.

Importantly, this output-target orthogonality is **not** the hidden receiver-tangent geometry
recorded by the activation hooks. The two decompositions use different vectors and spaces.

## 2. The Tested Perturbations Are Not Locally Linear

Doubling a repair fraction from 1/8 to 1/4 would double its output response, without changing
direction, under a linear approximation. Across the 72 cell/output combinations:

- Median output-response norm multiplier: **1.297**, not 2.
- Median cosine between the two response directions: **0.703**, not 1.
- Increasing the fraction from 1/4 to 1 gave a median norm multiplier of **1.676**, not 4.

No candidate met the 10% two-output secant-agreement criterion at any probe timestep:
**0/36 cell/timestep combinations**. Even the best candidate's worse-output disagreement was
43.0%, 48.4%, and 53.2% at the three timesteps. All three original winner-gap tests also failed;
loosening only the 10% criterion would not reverse those decisions.

The response can change sign non-monotonically. Layer 26/video at timestep 0.8 improves both
outputs at fraction 1/8, harms both at 1/4, and improves both at full restoration. Simply
turning the repair strength down is not an established solution.

There are limited dose-dependent opportunities in the saved data:

| Timestep | Both outputs improve at 1/8 | At 1/4 | At full restoration |
| --- | ---: | ---: | ---: |
| 0.80 | 3/12 | 1/12 | 4/12 |
| 0.45 | 2/12 | 4/12 | 0/12 |
| 0.05 | 1/12 | 1/12 | 1/12 |

These are descriptive counts, not statistically authorized cells. Some gains are tiny:
the sole full-restoration joint improvement at timestep 0.05 recovers only **0.024%** of
audio fold damage. A post-hoc best candidate is not a validated selector.

## 3. Coupling Is Real, But A Simple Additive Map Misses It

At timestep 0.45, the pair **layer 26/video + layer 40/audio** is a concrete nonlinear
cooperation witness in the globally folded model:

| Intervention or prediction | Video recovery | Audio recovery |
| --- | ---: | ---: |
| Restore layer 26/video alone | -99.11% | +2.37% |
| Restore layer 40/audio alone | -5.36% | +10.18% |
| Add the two separately measured output responses | -130.15% | -14.82% |
| Actually restore both cells together | **+2.28%** | **+5.24%** |

The additive row includes the ordinary quadratic overlap penalty; it is not just the sum
of two error scores. The actual joint forward differs because changing one cell changes
the downstream response to the other. Across the 33 measured pairs and two output channels,
the additive output-response prediction got the sign of recovery wrong **17/66 times**.

This supports measuring state-dependent interactions rather than assuming independent parts.
It does **not** establish an oscillator realization, a periodic phase law, or a temporal-order
commutator: the runner always executes layers in native order. Only pairs containing the
selected lead were tested. This specific pair was not tested at timestep 0.05.

## 4. The Pair Objective Does Not Enforce Two-Output Protection

The original conditional rule minimizes the worst video/audio L2 error normalized by each
native output norm. That is a valid preregistered mechanics comparison, but it can exchange
damage between channels. At timestep 0.45 it selected layer 4/video as the companion:

- Selected pair: **-68.58% video recovery**, +15.11% audio recovery; worst relative L2 1.535.
- Cooperative pair above: +2.28% video recovery, +5.24% audio recovery; worst relative L2 1.622.

The first wins the stated scalar objective while making video worse than the folded baseline.
Any future authorization rule must impose per-output constraints before ranking candidates.
Protecting a folded baseline in this diagnostic would still fall far short of protecting
native quality in held-out decoded evaluation.

There is a second issue: the pair comparison always spends two cells. At timestep 0.8 none
of the 11 measured pairs improves both outputs over the one-cell lead. The selected two-cell
pair actually worsens both slightly relative to that lead. A production budget should be
an upper bound, with one-cell and native fallback choices, not an obligation to spend it.

## 5. What The Oscillator Measurements Do And Do Not Say

Native writes are often strongly tangent to their receiving residuals, and amplitude-weighted
phasor summaries differ from unweighted summaries. However, those measurements were recorded
in the **native model**, while causal repair responses were recorded around the **globally
rank-one-folded model**. Their operating states do not match. A causal bridge between the
native geometric score and the altered receiver dynamics has not been identified.

At every probe timestep, a rotated or amplified control beats the selected single-cell
native-direction repair on both outputs. This prevents a claim of privileged Shannon repair.
The quarter-turn control is a channel-space rotation, not a verified physical oscillator-phase
intervention. Equal-displacement matching was defined before BF16 quantization; the actual
quantized input displacements were not retained for an independent norm audit.

The only exactly zero sampled native-write sites are layer 49/text attention and FFN writes.
Those observations are not new dead-head certificates, and they do not justify extrapolating
to other modules or inputs.

## 6. Main Hypothesis To Test Next

The starting fold changes both scale tables across all 50 layers and all three modalities
at once. Its video-output relative L2 errors range from 0.93 to 1.83; audio ranges from 0.97
to 1.67. It is already a severely altered operating state. Our leading hypothesis is that
native local geometry is being asked to predict behavior too far from native operation.

That remains a hypothesis: A5 did not measure native-centered small perturbations, nor retain
folded-state hidden receivers. The contributions of nonlinear response, BF16 quantization,
and the artificial packed-input setting cannot be separated completely from these outputs.

The next mechanics packet should therefore:

1. Start from the intact model; change one layer/modality and one scale field at a time.
2. Measure several genuinely small, shrinking perturbations, recording actual post-BF16 input
   displacements and repeated native, folded, and no-op controls.
3. Require per-modality finite-error budgets; charge target-orthogonal damage, retain rejection,
   and re-evaluate the receiver state after any accepted intervention.
4. Test the 26/video + 40/audio interaction as an explicitly development-selected candidate,
   with balanced single/pair controls. Do not promote the post-hoc witness to confirmation.
5. Freeze any resulting rule before fresh prompt/seed, decoded identity/motion/detail/audio,
   equal-compute repair, blinded quality, and end-to-end wall-clock evaluation.

This is a proposed next design, not a preregistration or authorization to launch it.

## 7. Iteration Cost And Reproducibility

The tiny A5 diagnostic loop took **47.02 seconds**. The whole previous host run took about
50 minutes. Checkpoint acquisition, conversion, loading, verification, provisioning, and
receipt handling account for the rest. Batching bounded preregistered probes behind one
checkpoint setup is the clear research-throughput opportunity.

The diagnostic intervention implementation is not a compressed execution path: it computes
the original scales and then changes them. Its median forward was 0.255 s versus 0.184 s
for the uninstrumented native forwards in this run. Those small, differently instrumented
workloads are not an end-to-end video-generation benchmark or a speedup result.

Evidence boundaries:

- One synthetic packed-input template; three causal noise probes; no decoded video or fresh bank.
- Four ranks share identical output vectors and are **not four independent scientific replicates**.
- 108 single-cell arms, 33 pair arms, and six direction controls are analyzed without cherry-picked
  deletion of negative arms. Every retained output and original decision replays first.
- Nine focused tests cover exact algebra, sideways damage, parallel overshoot, nonlinear rescue,
  hostile shapes/nonfinite values, frozen evidence counts, and claim boundaries.
- No GPU, network request, cloud mutation, checkpoint download, or original experiment edit was
  performed for this autopsy. Original hashes remain the evidence anchors.

From the program root:

```sh
PYTHONDONTWRITEBYTECODE=1 /usr/local/bin/python3.11 analysis/minimax-h3-a5-20260903/autopsy.py
PYTHONDONTWRITEBYTECODE=1 /usr/local/bin/python3.11 -m unittest discover -s analysis/minimax-h3-a5-20260903 -p 'test_*.py' -v
```

The first command prints canonical [metrics.json](metrics.json). Source, report, tests, inputs,
and derived metrics are bound by [analysis-receipt.json](analysis-receipt.json).
See the unchanged [A5 preregistration](../../docs/MINIMAX_H3_A5_DOWNSTREAM_HARVEST.md) and
[original run receipt](../../custody/runs/minimax_h3_a5_singapore_20260903_run02/run-receipt.json).
