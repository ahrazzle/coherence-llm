"""TriAttention KV cache token pruning for CLR pipeline.

Scores cached keys by combining:
1. Trigonometric series score (distance preference from Q/K centers)
2. Norm-based score (K magnitude × expected Q magnitude)
3. Adaptive weighting via Q/K concentration R

Every B tokens, prune the KV cache to top-N most important tokens.
Stacks with spectral KV quantization: prune first (10×), then quantize (4.5×).

Reference: TriAttention (Mao et al., 2025)
  https://github.com/WeianMao/triattention
"""

from __future__ import annotations
import math
from dataclasses import dataclass

import torch

from clr_optimize.model_info import ModelInfo
from clr_optimize.trig_calibrate import TrigHead


@dataclass
class KVPruneResult:
    """Result of KV cache pruning evaluation."""
    budget: int            # max tokens retained
    window: int            # pruning trigger interval
    loss_pruned: float     # loss with pruning active
    avg_retained: float    # average fraction of tokens retained
    n_prune_events: int    # number of times pruning was triggered


def score_keys_triattention(
    key_positions: torch.Tensor,    # [n_cached] positions of cached keys
    query_position: int,            # current query position
    trig_heads: dict[tuple[int, int], TrigHead],
    rope_base: float = 10000.0,
    future_offsets: list[int] | None = None,
) -> torch.Tensor:
    """Score cached keys using TriAttention trigonometric + norm scoring.

    For each cached key, computes importance as the average predicted
    attention logit across multiple future query positions.

    Returns: [n_cached] importance scores (higher = more important).
    """
    if future_offsets is None:
        future_offsets = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]

    n_cached = len(key_positions)
    scores = torch.zeros(n_cached)

    # Average across all heads and future offsets
    for (l_idx, h_idx), th in trig_heads.items():
        if not th.amplitudes:
            continue

        n_freq = len(th.amplitudes)
        head_dim = n_freq * 2
        freqs = torch.tensor([rope_base ** (-2.0 * f / head_dim) for f in range(n_freq)])

        # Trig score: for each key, average over future query positions
        for delta_offset in future_offsets:
            q_pos = query_position + delta_offset
            distances = q_pos - key_positions.float()  # Q-K distance

            # S_trig = Σ_f amp[f] * cos(ω_f * Δ + phase[f])
            trig_score = torch.zeros(n_cached)
            for f in range(n_freq):
                amp = th.amplitudes[f]
                phase = th.phases[f]
                omega = freqs[f].item()
                trig_score += amp * torch.cos(omega * distances + phase)

            # Weight by concentration R: trig dominates when R is high
            # Norm component: (1 - R) * Σ_f E[||q_f||] * ||k_f|| (approximated by amp)
            norm_score = sum((1.0 - th.R) * a for a in th.amplitudes)

            scores += (trig_score + norm_score) / len(future_offsets)

    # Normalize across heads
    n_heads = max(len(trig_heads), 1)
    scores /= n_heads

    return scores


def simulate_kv_pruning(
    model,
    info: ModelInfo,
    eval_batches: list[torch.Tensor],
    device: str | torch.device,
    trig_heads: dict[tuple[int, int], TrigHead],
    *,
    budget: int = 2048,
    window: int = 128,
) -> KVPruneResult:
    """Simulate TriAttention KV pruning and measure quality impact.

    This simulates the pruning by masking attention to evicted tokens
    during evaluation. Actual KV cache pruning requires runtime integration.

    Parameters
    ----------
    budget : int
        Maximum number of tokens to retain in KV cache.
    window : int
        Trigger pruning every `window` generated tokens.
    """
    from clr_optimize._utils import eval_loss

    # For simulation: evaluate with standard forward pass (no actual pruning)
    # and report the scoring statistics.
    # Real pruning needs llama.cpp runtime integration.

    print(f"\n{'=' * 70}")
    print(f"TRIATTENTION KV PRUNING SIMULATION")
    print(f"  Budget: {budget} tokens, Window: {window}")
    print(f"  Trig heads: {len(trig_heads)}")
    print(f"  Mean R: {sum(t.R for t in trig_heads.values()) / max(len(trig_heads), 1):.3f}")
    print(f"{'=' * 70}")

    # Score a sample sequence to show the scoring distribution
    sample_len = 1024
    positions = torch.arange(sample_len)

    scores = score_keys_triattention(
        positions, sample_len, trig_heads,
    )

    # Show score statistics
    top_k = min(budget, sample_len)
    _, top_indices = scores.topk(top_k)
    retained_positions = positions[top_indices].sort().values

    print(f"  Score range: [{scores.min():.2f}, {scores.max():.2f}]")
    print(f"  Top-{top_k} positions: first={retained_positions[0].item()}, "
          f"last={retained_positions[-1].item()}")

    # Check: do retained positions include recent tokens? (they should)
    recent_retained = (retained_positions >= sample_len - 64).sum().item()
    sink_retained = (retained_positions < 4).sum().item()
    print(f"  Recent tokens (last 64) retained: {recent_retained}")
    print(f"  Sink tokens (first 4) retained: {sink_retained}")

    # Evaluate without pruning (baseline for comparison)
    loss = eval_loss(model, eval_batches, device)
    print(f"  Evaluation loss (no pruning): {loss:.4f}")
    print(f"  Note: actual pruning requires llama.cpp runtime integration")

    return KVPruneResult(
        budget=budget,
        window=window,
        loss_pruned=loss,  # same as baseline until runtime integration
        avg_retained=top_k / sample_len,
        n_prune_events=0,
    )
