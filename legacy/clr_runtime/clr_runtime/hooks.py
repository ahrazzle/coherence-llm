"""Runtime hooks for CLR-optimized models.

These hooks implement inference-time optimizations:
- KV cache compression (mixed-precision random rotation quantization)
- Mixed-precision MLP (gate-negative activation quantization)

The hooks are described in runtime_hooks.json saved alongside the model.
No knowledge of the optimization pipeline is needed — just the hook configs.
"""

from __future__ import annotations
import json, math
from pathlib import Path
import torch
import torch.nn.functional as F


# ============================================================
# KV Cache Compression Hooks
# ============================================================

def _build_codebook(bits: int, head_dim: int, device: str) -> torch.Tensor:
    """Build Lloyd-Max codebook for RR quantization at given bit width."""
    sd = 1.0 / math.sqrt(head_dim)
    n_levels = 2 ** bits
    samples = torch.randn(100000) * sd
    centroids = torch.linspace(-3 * sd, 3 * sd, n_levels)
    for _ in range(100):
        dists = (samples.unsqueeze(1) - centroids.unsqueeze(0)).abs()
        assignments = dists.argmin(dim=1)
        for i in range(n_levels):
            mask = assignments == i
            if mask.sum() > 0:
                centroids[i] = samples[mask].mean()
    return centroids.sort().values.to(device)


def _rr_quantize_heads(x_heads, n_heads, head_dim, Pi, codebook, batch, seq, dtype):
    """Apply RR quantize-dequantize to a multi-head tensor in-place."""
    Pi_local = Pi.to(x_heads.device)
    cb_local = codebook.to(x_heads.device)
    for h in range(n_heads):
        xh = x_heads[:, :, h, :].reshape(-1, head_dim).float()
        norms = xh.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        rotated = (xh / norms) @ Pi_local.T
        dists = (rotated.unsqueeze(-1) - cb_local).abs()
        idx = dists.argmin(dim=-1)
        deq = cb_local[idx]
        x_heads[:, :, h, :] = ((deq @ Pi_local) * norms).reshape(
            batch, seq, head_dim).to(dtype)


def install_kv_hooks(model, config: dict, device: str = "auto") -> list:
    """Install KV compression hooks from runtime config.

    Args:
        model: HuggingFace model
        config: KV hook config from runtime_hooks.json, containing:
            - per_layer_k_bits: dict mapping layer index to K bit width
            - per_layer_v_bits: dict mapping layer index to V bit width
            - head_dim: int
            - n_kv_heads: int
            - n_heads: int (for fused QKV splitting)
            - seed: int (for reproducible rotation matrix)
        device: device string

    Returns:
        List of hook handles (keep reference to prevent GC)
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else \
                 "mps" if torch.backends.mps.is_available() else "cpu"

    head_dim = config["head_dim"]
    n_kv_heads = config["n_kv_heads"]
    n_heads = config["n_heads"]
    seed = config.get("seed", 42)
    per_layer_k_bits = {int(k): v for k, v in config["per_layer_k_bits"].items()}
    per_layer_v_bits = {int(k): v for k, v in config["per_layer_v_bits"].items()}

    # Rotation matrix (deterministic from seed)
    G = torch.randn(head_dim, head_dim, generator=torch.Generator().manual_seed(seed))
    Pi, _ = torch.linalg.qr(G)
    Pi = Pi.to(device)

    # Build codebooks for each unique bit width
    all_bits = set(per_layer_k_bits.values()) | set(per_layer_v_bits.values())
    codebooks = {b: _build_codebook(b, head_dim, device) for b in all_bits}

    # Find decoder layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = list(model.model.layers)
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        layers = list(model.transformer.h)
    else:
        print("  Warning: could not find decoder layers for KV hooks")
        return []

    hooks = []
    for l_idx, layer in enumerate(layers):
        kb = per_layer_k_bits.get(l_idx, 4)
        vb = per_layer_v_bits.get(l_idx, 4)
        k_cb = codebooks[kb]
        v_cb = codebooks[vb]
        v_residual = (vb <= 2)
        v_cb_resid = codebooks.get(min(vb, 2), codebooks[vb])

        # Find attention module
        attn = None
        for name in ("self_attn", "attention", "linear_attn", "attn"):
            if hasattr(layer, name):
                attn = getattr(layer, name)
                break
        if attn is None:
            continue

        # Check for fused QKV first
        if hasattr(attn, "in_proj_qkv"):
            def make_fused_hook(Pi=Pi, k_cb=k_cb, v_cb=v_cb, v_residual=v_residual,
                                v_cb_resid=v_cb_resid, n_h=n_heads, n_kv=n_kv_heads, hd=head_dim):
                def _hook(mod, inp, out):
                    x = out
                    if x.dim() != 3:
                        return out
                    batch, seq, total_dim = x.shape
                    q_dim = n_h * hd
                    k_dim = n_kv * hd
                    v_dim = n_kv * hd
                    if total_dim < q_dim + k_dim + v_dim:
                        return out
                    q = x[:, :, :q_dim]
                    k = x[:, :, q_dim:q_dim + k_dim]
                    v = x[:, :, q_dim + k_dim:q_dim + k_dim + v_dim]
                    rest = x[:, :, q_dim + k_dim + v_dim:] if total_dim > q_dim + k_dim + v_dim else None

                    k_heads = k.view(batch, seq, n_kv, hd)
                    _rr_quantize_heads(k_heads, n_kv, hd, Pi, k_cb, batch, seq, x.dtype)

                    v_heads = v.view(batch, seq, n_kv, hd)
                    if v_residual:
                        v_orig = v_heads.clone()
                        _rr_quantize_heads(v_heads, n_kv, hd, Pi, v_cb, batch, seq, x.dtype)
                        v_resid = v_orig - v_heads
                        _rr_quantize_heads(v_resid, n_kv, hd, Pi, v_cb_resid, batch, seq, x.dtype)
                        v_heads += v_resid
                    else:
                        _rr_quantize_heads(v_heads, n_kv, hd, Pi, v_cb, batch, seq, x.dtype)

                    parts = [q, k.view(batch, seq, k_dim), v.view(batch, seq, v_dim)]
                    if rest is not None:
                        parts.append(rest)
                    return torch.cat(parts, dim=-1)
                return _hook
            hooks.append(attn.in_proj_qkv.register_forward_hook(make_fused_hook()))
            continue

        # Separate K/V projections
        for proj_idx, proj_name in enumerate(["k_proj", "v_proj"]):
            if not hasattr(attn, proj_name):
                continue
            proj = getattr(attn, proj_name)
            is_k = (proj_idx == 0)
            cb = k_cb if is_k else v_cb
            do_residual = (not is_k) and v_residual

            def make_hook(Pi=Pi, cb=cb, do_residual=do_residual, cb_resid=v_cb_resid,
                          n_kv=n_kv_heads, hd=head_dim):
                def _hook(mod, inp, out):
                    x = out
                    batch, seq, dim = x.shape
                    nh = n_kv
                    x_heads = x.view(batch, seq, nh, hd)
                    if do_residual:
                        x_orig = x_heads.clone()
                        _rr_quantize_heads(x_heads, nh, hd, Pi, cb, batch, seq, x.dtype)
                        x_resid = x_orig - x_heads
                        _rr_quantize_heads(x_resid, nh, hd, Pi, cb_resid, batch, seq, x.dtype)
                        x_heads += x_resid
                    else:
                        _rr_quantize_heads(x_heads, nh, hd, Pi, cb, batch, seq, x.dtype)
                    return x_heads.reshape(batch, seq, dim).to(x.dtype)
                return _hook
            hooks.append(proj.register_forward_hook(make_hook()))

    return hooks


# ============================================================
# Mixed-Precision MLP Hooks
# ============================================================

def install_mlp_hooks(model, config: dict) -> list:
    """Install mixed-precision MLP hooks from runtime config.

    Args:
        model: HuggingFace model
        config: MLP hook config from runtime_hooks.json, containing:
            - gate_neg_bits: int (quantization bits for gate-negative channels)
            - layers: list[int] (which layers to apply, or null for all)

    Returns:
        List of hook handles
    """
    gate_neg_bits = config.get("gate_neg_bits", 4)
    target_layers = config.get("layers", None)  # None = all

    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = list(model.model.layers)
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        layers = list(model.transformer.h)
    else:
        return []

    hooks = []
    for l_idx, layer in enumerate(layers):
        if target_layers is not None and l_idx not in target_layers:
            continue
        if not hasattr(layer, "mlp") or not hasattr(layer.mlp, "gate_proj"):
            continue

        def make_hook(bits=gate_neg_bits):
            def _hook(mod, inp, out):
                gate_out = out
                pos_mask = gate_out > 0
                result = gate_out.clone()
                neg_vals = gate_out[~pos_mask]
                if neg_vals.numel() > 0 and bits < 16:
                    qmax = max(1, (1 << (bits - 1)) - 1)
                    scale = neg_vals.abs().max().clamp(min=1e-8) / qmax
                    result[~pos_mask] = (neg_vals / scale).round().clamp(-qmax, qmax) * scale
                return result.to(out.dtype)
            return _hook
        hooks.append(layer.mlp.gate_proj.register_forward_hook(make_hook()))

    return hooks


# ============================================================
# Combined hook installer
# ============================================================

def install_hooks(model, hooks_config: dict, device: str = "auto") -> list:
    """Install all runtime hooks from a combined config dict.

    Args:
        model: HuggingFace model
        hooks_config: full runtime_hooks.json content
        device: device string

    Returns:
        List of all hook handles
    """
    all_hooks = []

    if hooks_config.get("kv_compression", {}).get("enabled"):
        kv_hooks = install_kv_hooks(model, hooks_config["kv_compression"], device)
        all_hooks.extend(kv_hooks)
        print(f"  KV compression: {len(kv_hooks)} hooks installed")

    if hooks_config.get("mixed_mlp", {}).get("enabled"):
        mlp_hooks = install_mlp_hooks(model, hooks_config["mixed_mlp"])
        all_hooks.extend(mlp_hooks)
        print(f"  Mixed MLP: {len(mlp_hooks)} hooks installed")

    return all_hooks
