---
doc_id: minimax-h3-optimization-funnel-001
version: 1.0.0
last_updated: 2026-09-01
status: active
author: Codex
contributors: []
domain: intelligence
sub_domain: video-compression
keywords: minimax-h3, optimization, oscillator, folding, fasth3
---

# MiniMax H3 optimization funnel

Status: `OFFLINE_OPTIMIZATION_FUNNEL_READY_GPU_RESULTS_PENDING`.

No row below authorizes pruning, folding, quality, speed, launch, or release.

## Exact-zero seam

Block 49 has exact zero text attention write, FFN write, and whole-block delta
across all six sampled timesteps. A3 preserves text K/V while testing
progressively physical query/output/FFN skips.

## Gate-weighted FFN scouts

| Modality | Candidate | Worst relative write | Matched active control |
|---|---|---:|---|
| video | `transformer_blocks.4` | 0.02428773 | `transformer_blocks.26` |
| audio | `transformer_blocks.1` | 0.00399685 | `transformer_blocks.5` |
| text | `transformer_blocks.14` | 0.00655963 | `transformer_blocks.26` |

These are local causal scout candidates, not removal candidates. The score uses
the exact gated physical write divided by its receiving residual and cannot hide
average cancellation.

## Modulation regimes

| Field | Median effective rank | Top eigen fraction | Folding family |
|---|---:|---:|---|
| `scale_msa` | 1.6417 | 0.7727 | `low_rank_candidate` |
| `scale_mlp` | 3.0884 | 0.5216 | `low_rank_candidate` |
| `gate_msa` | 12.3383 | 0.2099 | `coherence_conditioned_only` |
| `gate_mlp` | 22.4916 | 0.0933 | `coherence_conditioned_only` |

## Frozen next experiments

1. `A3_block49_three_arm_byte_parity_then_physical_timing`
1. `A3_three_modality_gate_weighted_FFN_local_causal_scouts_with_controls`
1. `A3_scale_rank_1_2_4_reconstruction_vs_equal_storage_random_control`
1. `FastH3_exact_identity_VSA_kernel_A100_mechanics_profile`
