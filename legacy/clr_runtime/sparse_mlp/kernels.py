"""Sparse SwiGLU kernels.

A gated (SwiGLU) MLP computes, for input x [.., H]:

    g = x @ Wg.T          # Wg: [F, H]   -> [.., F]
    u = x @ Wu.T          # Wu: [F, H]   -> [.., F]
    h = silu(g) * u       # [.., F]
    y = h @ Wd.T          # Wd: [H, F]   -> [.., H]

RUNG 1 (index_select): We must run gate to know which of the F intermediate
channels are active, so gate_proj is always dense. For up_proj / down_proj we
only touch the active channel subset:

    act = |silu(g)| > tau           # [.., F] bool
    idx = nonzero(act)              # k active channels
    u_k = x @ Wu[idx].T             # [.., k]
    h_k = silu(g)[idx] * u_k        # [.., k]
    y   = h_k @ Wd[:, idx].T        # [.., H]

This is EXACT when tau=0 only in the sense that silu(g)==0 channels write zero;
for tau>0 it is an approximation (drops small-magnitude channels). silu can be
slightly negative near 0 so |silu(g)| is the right activation magnitude.

The win is purely FLOP/bandwidth reduction on up/down. index_select + a smaller
matmul carries gather overhead, so below some sparsity the dense path wins.

RUNG 2 (blocked): reshape F into B blocks of size F/B; keep a block active if
ANY channel in it exceeds tau. Compute up/down on whole active blocks so the
matmul stays dense (contiguous) on selected blocks -- no per-element gather, at
the cost of coarser sparsity (block granularity dilutes the active fraction).
"""

import torch
import torch.nn.functional as F


def dense_swiglu(x, Wg, Wu, Wd):
    """Reference dense gated MLP. x:[..,H] Wg/Wu:[Fdim,H] Wd:[H,Fdim] -> [..,H]"""
    g = x @ Wg.t()
    u = x @ Wu.t()
    h = F.silu(g) * u
    return h @ Wd.t()


def active_mask(g, tau):
    """Boolean mask of active channels from gate pre-activations g:[..,F]."""
    return F.silu(g).abs() > tau


def sparse_swiglu_indexed(x, Wg, Wu, Wd, tau=0.0, g_precomputed=None):
    """RUNG 1: index_select sparse path. Single-token (or small batch) decode.

    x: [..,H]. Returns y:[..,H] and the active count k (int) for reporting.
    Assumes a single active pattern (batch 1 decode); for batch>1 we take the
    UNION of active channels across the batch (still correct, less sparse).
    """
    g = g_precomputed if g_precomputed is not None else x @ Wg.t()
    s = F.silu(g)                                   # [..,F]
    mask = s.abs() > tau                            # [..,F]
    if mask.dim() > 1:
        mask_any = mask.reshape(-1, mask.shape[-1]).any(0)
    else:
        mask_any = mask
    idx = mask_any.nonzero(as_tuple=False).squeeze(-1)   # [k]
    k = int(idx.numel())
    if k == 0:
        return x.new_zeros(*x.shape[:-1], Wd.shape[0]), 0
    Wu_k = Wu.index_select(0, idx)                  # [k,H]
    Wd_k = Wd.index_select(1, idx)                  # [H,k]
    u_k = x @ Wu_k.t()                              # [..,k]
    s_k = s.index_select(-1, idx)                   # [..,k]
    h_k = s_k * u_k
    y = h_k @ Wd_k.t()                              # [..,H]
    return y, k


def sparse_swiglu_blocked(x, Wg, Wu, Wd, tau=0.0, block=32, g_precomputed=None):
    """RUNG 2: block-sparse path. Active granularity = blocks of `block` channels.

    Precondition: F % block == 0. Keeps selected blocks contiguous so up/down
    matmuls run dense on a gathered-block weight view (one index_select of
    blocks, not per-channel). Returns y:[..,H], active_channel_count.
    """
    g = g_precomputed if g_precomputed is not None else x @ Wg.t()
    s = F.silu(g)                                   # [..,F]
    Fdim = s.shape[-1]
    nblk = Fdim // block
    mask = s.abs() > tau                            # [..,F]
    mask_any = mask.reshape(-1, Fdim).any(0)        # [F]
    blk_active = mask_any.reshape(nblk, block).any(1)   # [nblk]
    blk_idx = blk_active.nonzero(as_tuple=False).squeeze(-1)  # [kb]
    kb = int(blk_idx.numel())
    if kb == 0:
        return x.new_zeros(*x.shape[:-1], Wd.shape[0]), 0
    # channel indices for the active blocks (contiguous within each block)
    ch = (blk_idx.unsqueeze(1) * block + torch.arange(block, device=x.device)).reshape(-1)
    Wu_k = Wu.index_select(0, ch)                   # [kb*block, H]
    Wd_k = Wd.index_select(1, ch)                   # [H, kb*block]
    u_k = x @ Wu_k.t()
    s_k = s.index_select(-1, ch)
    h_k = s_k * u_k
    y = h_k @ Wd_k.t()
    return y, kb * block
