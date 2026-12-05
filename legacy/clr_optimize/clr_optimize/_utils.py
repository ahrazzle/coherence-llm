"""Shared numeric helpers used across pipeline stages."""

from __future__ import annotations
import math
import torch
import torch.nn.functional as F
import numpy as np


# ------------------------------------------------------------------
# Participation ratio & spectral effective rank
# ------------------------------------------------------------------

def participation_ratio_from_rows(rows: torch.Tensor) -> float:
    """PR of a centred row matrix.  rows: [n, d] float tensor."""
    if rows.shape[0] <= 1:
        return 1.0
    centered = rows - rows.mean(dim=0, keepdim=True)
    fro_sq = (centered ** 2).sum()
    if fro_sq < 1e-12:
        return 1.0
    if centered.shape[0] <= centered.shape[1]:
        gram = centered @ centered.T
    else:
        gram = centered.T @ centered
    gram_fro_sq = (gram ** 2).sum()
    if gram_fro_sq < 1e-12:
        return 1.0
    pr = float((fro_sq ** 2) / gram_fro_sq)
    return max(1.0, min(float(centered.shape[1]), pr))


def spectral_effective_rank(singular_values: torch.Tensor) -> float:
    """r_eff = exp(H) where H = -sum p_i log p_i, p_i = sigma_i^2 / sum."""
    s2 = singular_values ** 2
    total = s2.sum()
    if total < 1e-12:
        return 1.0
    p = s2 / total
    p = p[p > 1e-12]
    H = -(p * p.log()).sum().item()
    return math.exp(H)


# ------------------------------------------------------------------
# Quantization helpers
# ------------------------------------------------------------------

def quantize_act_symmetric(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric absmax quantization of an activation tensor."""
    if bits >= 16:
        return x
    qmax = (1 << (bits - 1)) - 1
    scale = x.abs().max().clamp(min=1e-8) / qmax
    return (x / scale).round().clamp(-qmax, qmax) * scale


def build_rr_codebook(bits: int, head_dim: int, device: torch.device) -> torch.Tensor:
    """Build Lloyd-Max codebook for RR quantization at given bit width."""
    sd = 1.0 / math.sqrt(head_dim)
    n_levels = 2 ** bits
    samples = torch.randn(100_000, device="cpu") * sd
    centroids = torch.linspace(-3 * sd, 3 * sd, n_levels)
    for _ in range(100):
        dists = (samples.unsqueeze(1) - centroids.unsqueeze(0)).abs()
        assignments = dists.argmin(dim=1)
        for i in range(n_levels):
            mask = assignments == i
            if mask.sum() > 0:
                centroids[i] = samples[mask].mean()
    return centroids.sort().values.to(device)


def rr_quantize_tensor(
    x_heads: torch.Tensor,
    n_heads: int,
    head_dim: int,
    Pi: torch.Tensor,
    codebook: torch.Tensor,
    batch: int,
    seq: int,
    dtype: torch.dtype,
) -> None:
    """Apply RR quantize-dequantize to a multi-head tensor **in-place**."""
    Pi_local = Pi.to(x_heads.device)
    cb_local = codebook.to(x_heads.device)
    for h in range(n_heads):
        xh = x_heads[:, :, h, :].reshape(-1, head_dim).float()
        norms = xh.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        rotated = (xh / norms) @ Pi_local.T
        dists = (rotated.unsqueeze(-1) - cb_local).abs()
        idx = dists.argmin(dim=-1)
        deq = cb_local[idx]
        x_heads[:, :, h, :] = (
            (deq @ Pi_local) * norms
        ).reshape(batch, seq, head_dim).to(dtype)


# ------------------------------------------------------------------
# Evaluation helpers
# ------------------------------------------------------------------

def _needs_mm_token_type_ids(model) -> bool:
    """Check if model requires mm_token_type_ids (Gemma 4 conditional generation)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return "Gemma4ForConditionalGeneration" in type(base).__name__


def eval_loss(model, batches: list[torch.Tensor], device: str | torch.device) -> float:
    """Mean cross-entropy loss over batches.

    Falls back to manual fp32 loss computation if model's built-in loss
    returns NaN (happens with Gemma 3 and other models that overflow in
    FP16/BF16 cross-entropy due to large vocab size).

    Auto-detects Gemma 4 multimodal models and passes mm_token_type_ids=0
    (text-only) to avoid runtime errors.
    """
    pass_mm = _needs_mm_token_type_ids(model)
    losses = []
    model.eval()
    with torch.no_grad():
        for b in batches:
            ids = b.to(device)
            fwd_kwargs = dict(
                input_ids=ids,
                labels=ids,
                use_cache=False,
                return_dict=True,
            )
            if pass_mm:
                fwd_kwargs["mm_token_type_ids"] = torch.zeros_like(ids)
            out = model(**fwd_kwargs)
            loss_val = float(out.loss)

            # Fallback: compute loss manually in fp32 if model returns NaN
            if math.isnan(loss_val) and out.logits is not None:
                logits = out.logits.float()
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = ids[:, 1:].contiguous()
                loss_val = float(F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                ))

            losses.append(loss_val)
    return float(np.mean(losses))


def time_inference(
    model,
    batches: list[torch.Tensor],
    device: str | torch.device,
    n_runs: int = 3,
) -> float:
    """Average time per batch (seconds)."""
    model.eval()
    with torch.no_grad():
        model(input_ids=batches[0].to(device), use_cache=False)
    import time as _time
    t0 = _time.time()
    n_batches = min(4, len(batches))
    with torch.no_grad():
        for _ in range(n_runs):
            for b in batches[:n_batches]:
                model(input_ids=b.to(device), use_cache=False, return_dict=True)
    return (_time.time() - t0) / (n_runs * n_batches)
