"""Monkey-patch a HuggingFace Qwen3 MLP forward with the rung-1 sparse path.

Qwen3MLP.forward is: down_proj(act_fn(gate_proj(x)) * up_proj(x)).
We replace it with the index_select sparse kernel. At tau=0 the output is
bit-comparable to dense up to floating-point reassociation (silu(g)==0
channels contribute exactly zero; nonzero channels are computed identically).
"""

from dataclasses import dataclass
import torch
import torch.nn.functional as F
from .kernels import sparse_swiglu_indexed


@dataclass
class SparseMLPConfig:
    tau: float = 0.0
    enabled: bool = True


def _make_forward(mlp, cfg):
    Wg = mlp.gate_proj.weight   # [F,H]
    Wu = mlp.up_proj.weight     # [F,H]
    Wd = mlp.down_proj.weight   # [H,F]

    def forward(x):
        if not cfg.enabled:
            g = x @ Wg.t()
            h = F.silu(g) * (x @ Wu.t())
            return h @ Wd.t()
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        y, _ = sparse_swiglu_indexed(x2, Wg, Wu, Wd, tau=cfg.tau)
        return y.reshape(*orig_shape[:-1], Wd.shape[0])

    return forward


def patch_qwen3_mlp(model, tau=0.0):
    """Patch every Qwen3MLP in `model`. Returns the shared SparseMLPConfig so
    the caller can toggle `.enabled` / `.tau` live and A/B benchmark."""
    cfg = SparseMLPConfig(tau=tau, enabled=True)
    n = 0
    for module in model.modules():
        if module.__class__.__name__ == "Qwen3MLP":
            module.forward = _make_forward(module, cfg)
            n += 1
    if n == 0:
        raise RuntimeError("no Qwen3MLP modules found to patch")
    cfg.n_patched = n
    return cfg
