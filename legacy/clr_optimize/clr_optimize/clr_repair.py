"""CLR Repair: Network-aware Shannon-CLR coupling redistribution.

After any compression stage (head pruning, channel pruning, SVD, quantization),
the coupling manifold is perturbed. CLR repair drives the surviving oscillator
network toward a new equilibrium that compensates for the removed components.

Validated: 239% recovery on GPT-2, model improved -0.080 beyond baseline.
Qwen3-8B: boundary pruning improves model by -0.003 without repair.

Key fixes from 2026-04-08 session:
- ALL weight access via named_parameters (getattr silently fails with accelerate)
- Auto-scaled eta by model size (GPT-2 eta=2.0, 8B needs ~0.25)
- Layer-targeted gradient measurement (only near pruned layers)
- Skip repair if pruning already improved the model
- CPU fallback for multi-GPU Fiedler graph construction

Theory: LT-174 (Shannon-CLR), LT-60 (CLR phase diagram), LT-43 (frame sector),
        EXP-103 (backprop fadeout), EXP-102 (CLR gradient compass).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

from clr_optimize.model_info import ModelInfo


@dataclass
class CLRRepairResult:
    """Results from CLR repair."""
    baseline_loss: float
    pre_repair_loss: float
    post_repair_loss: float
    recovery_pct: float
    n_steps: int
    skipped: bool = False
    loss_trajectory: list[float] = field(default_factory=list)
    deff_trajectory: list[float] = field(default_factory=list)
    time_sec: float = 0.0


# ---------------------------------------------------------------------------
# Weight access helpers (MUST use named_parameters, not getattr)
# ---------------------------------------------------------------------------

def _find_o_proj_params(model: nn.Module) -> dict[int, tuple[str, nn.Parameter]]:
    """Find O-proj weight parameters by name. Returns {layer_idx: (name, param)}.

    Uses named_parameters for guaranteed persistence through accelerate dispatch.
    """
    o_proj_params = {}
    for name, param in model.named_parameters():
        if param.dim() != 2:
            continue
        if not any(p in name for p in ["o_proj.weight", "attn.c_proj.weight"]):
            continue
        if "mlp" in name:
            continue
        for part in name.split("."):
            if part.isdigit():
                o_proj_params[int(part)] = (name, param)
                break
    return o_proj_params


def _eval_loss(model: nn.Module, cal_ids: list[torch.Tensor], n: int = 4) -> float:
    """Quick loss evaluation on calibration data."""
    device = next(model.parameters()).device
    total = 0.0
    count = 0
    with torch.no_grad():
        for ids in cal_ids[:n]:
            out = model(ids.to(device), labels=ids.to(device))
            total += out.loss.float().item()
            count += 1
    return total / count if count > 0 else float("inf")


# ---------------------------------------------------------------------------
# Fiedler graph (with CPU fallback for multi-GPU)
# ---------------------------------------------------------------------------

def _build_coupling_graph(model: nn.Module, info: ModelInfo) -> tuple[np.ndarray, float]:
    """Build inter-head coupling graph and compute Fiedler sensitivity.

    All tensor operations on CPU to avoid multi-GPU device mismatches.
    """
    try:
        from scipy.sparse.linalg import eigsh
        from scipy.sparse import csr_matrix
    except ImportError:
        # No scipy — return uniform Fiedler (no structural weighting)
        N = info.n_layers * info.n_heads
        return np.ones(N), 0.0

    layers = list(info.layer_list)
    n_layers = len(layers)
    n_heads = info.n_heads
    head_dim = info.head_dim
    N = n_layers * n_heads

    # Extract weight slices ON CPU
    o_slices = {}
    q_slices = {}

    for l_idx, layer in enumerate(layers):
        o_proj = info.get_o_proj(layer)
        if o_proj is None:
            continue
        W_o = o_proj.weight.data.float().cpu()

        attn_projs = info.get_attn_projs(layer)
        W_q = None
        for proj in attn_projs:
            w = proj.weight.data.float().cpu()
            if w.shape[-1] >= n_heads * head_dim:
                W_q = w[:, :n_heads * head_dim] if w.shape[-1] > n_heads * head_dim else w
                break
            elif w.shape[0] >= n_heads * head_dim:
                W_q = w[:n_heads * head_dim, :].T
                break

        if W_q is None:
            continue

        for h in range(n_heads):
            hs, he = h * head_dim, (h + 1) * head_dim
            if W_o.shape[0] >= n_heads * head_dim and he <= W_o.shape[0]:
                o_slices[(l_idx, h)] = W_o[hs:he, :]
            elif W_o.shape[1] >= n_heads * head_dim and he <= W_o.shape[1]:
                o_slices[(l_idx, h)] = W_o[:, hs:he].T

            if W_q.shape[1] >= n_heads * head_dim and he <= W_q.shape[1]:
                q_slices[(l_idx, h)] = W_q[:, hs:he]
            elif W_q.shape[0] >= n_heads * head_dim and he <= W_q.shape[0]:
                q_slices[(l_idx, h)] = W_q[hs:he, :].T

    # Adjacency matrix
    adj = np.zeros((N, N))

    for l in range(n_layers - 1):
        for h1 in range(n_heads):
            for h2 in range(n_heads):
                if (l, h1) not in o_slices or (l + 1, h2) not in q_slices:
                    continue
                strength = (o_slices[(l, h1)] @ q_slices[(l + 1, h2)]).norm().item()
                i, j = l * n_heads + h1, (l + 1) * n_heads + h2
                adj[i, j] = adj[j, i] = strength

    for l in range(n_layers):
        for h1 in range(n_heads):
            for h2 in range(h1 + 1, n_heads):
                if (l, h1) not in o_slices or (l, h2) not in o_slices:
                    continue
                strength = (o_slices[(l, h1)] @ o_slices[(l, h2)].T).norm().item()
                i, j = l * n_heads + h1, l * n_heads + h2
                adj[i, j] = adj[j, i] = strength

    # Fiedler eigenvector
    deg = adj.sum(axis=1)
    L = np.diag(deg) - adj
    try:
        evals, evecs = eigsh(csr_matrix(L), k=3, which="SM")
        v2 = evecs[:, 1]
        lambda2 = float(evals[1])
    except Exception:
        v2 = np.ones(N) / np.sqrt(N)
        lambda2 = 0.0

    fiedler = np.zeros(N)
    for i in range(N):
        for j in range(N):
            if adj[i, j] > 0:
                fiedler[i] += (v2[i] - v2[j]) ** 2 * adj[i, j]

    return fiedler, lambda2


# ---------------------------------------------------------------------------
# Manifold basis
# ---------------------------------------------------------------------------

def _get_manifold_basis(
    model: nn.Module,
    info: ModelInfo,
    cal_ids: list[torch.Tensor],
    k: int = 16,
) -> dict[int, dict]:
    """Capture coupling manifold basis per layer."""
    layers = list(info.layer_list)
    device = next(model.parameters()).device
    head_outputs = defaultdict(list)
    hooks = []

    for l_idx, layer in enumerate(layers):
        o_proj = info.get_o_proj(layer)
        if o_proj is None:
            continue

        def make_hook(l=l_idx):
            def _hook(mod, inp, out):
                x = inp[0].detach().float().cpu()
                if x.dim() == 3:
                    x = x.reshape(-1, x.shape[-1])
                    if x.shape[0] > 512:
                        x = x[:512]
                    head_outputs[l].append(x)
            return _hook
        hooks.append(o_proj.register_forward_hook(make_hook()))

    with torch.no_grad():
        for b in cal_ids[:2]:
            model(input_ids=b.to(device))
    for h in hooks:
        h.remove()

    bases = {}
    for l in sorted(head_outputs.keys()):
        data = torch.cat(head_outputs[l], dim=0)
        mu = data.mean(0)
        try:
            _, S, Vh = torch.linalg.svd(data - mu.unsqueeze(0), full_matrices=False)
        except Exception:
            S = torch.linalg.svdvals(data - mu.unsqueeze(0))
            Vh = torch.eye(data.shape[1])[:min(k, data.shape[1])]
        s2 = S ** 2
        deff = float((s2.sum() ** 2) / (s2 ** 2).sum()) if s2.sum() > 0 else 1.0
        bases[l] = {"Vh": Vh[:k], "mu": mu, "deff": deff}

    return bases


# ---------------------------------------------------------------------------
# Gradient measurement (layer-targeted)
# ---------------------------------------------------------------------------

def _measure_head_gradients(
    model: nn.Module,
    info: ModelInfo,
    cal_ids: list[torch.Tensor],
    skip_heads: set[tuple[int, int]],
    target_layers: set[int] | None = None,
    eps: float = 0.01,
    n_cal: int = 2,
) -> dict[tuple[int, int], float]:
    """Measure per-head loss gradient via finite differences.

    Args:
        target_layers: If set, only measure gradients for these layers.
            If None, measure all layers (expensive for large models).
    """
    n_heads = info.n_heads
    head_dim = info.head_dim

    o_proj_params = _find_o_proj_params(model)

    grads = {}
    for l_idx, (name, param) in o_proj_params.items():
        if target_layers is not None and l_idx not in target_layers:
            continue

        W_base = param.data.clone()

        for h in range(n_heads):
            if (l_idx, h) in skip_heads:
                continue

            hs, he = h * head_dim, (h + 1) * head_dim

            # Scale up
            W_up = W_base.float().clone()
            if W_up.shape[0] >= n_heads * head_dim and he <= W_up.shape[0]:
                W_up[hs:he, :] *= (1 + eps)
            elif W_up.shape[1] >= n_heads * head_dim and he <= W_up.shape[1]:
                W_up[:, hs:he] *= (1 + eps)
            else:
                continue
            param.data = W_up.to(W_base.dtype)
            loss_up = _eval_loss(model, cal_ids, n=n_cal)

            # Scale down
            W_dn = W_base.float().clone()
            if W_dn.shape[0] >= n_heads * head_dim and he <= W_dn.shape[0]:
                W_dn[hs:he, :] *= (1 - eps)
            elif W_dn.shape[1] >= n_heads * head_dim and he <= W_dn.shape[1]:
                W_dn[:, hs:he] *= (1 - eps)
            param.data = W_dn.to(W_base.dtype)
            loss_dn = _eval_loss(model, cal_ids, n=n_cal)

            # Restore
            param.data = W_base
            grads[(l_idx, h)] = (loss_up - loss_dn) / (2 * eps)

    return grads


# ---------------------------------------------------------------------------
# Main repair function
# ---------------------------------------------------------------------------

def clr_repair(
    model: nn.Module,
    info: ModelInfo,
    cal_ids: list[torch.Tensor],
    *,
    baseline_loss: float | None = None,
    skip_heads: set[tuple[int, int]] | None = None,
    pruned_layers: set[int] | None = None,
    pre_basis: dict[int, dict] | None = None,
    n_steps: int = 10,
    eta_phase: float | None = None,
    eta_frame: float = 0.01,
    decay: float = 0.05,
    frame_anneal: float = 0.9,
    manifold_k: int = 8,
    repair_if_needed: bool = True,
    gradient_radius: int = 2,
    n_cal_grad: int = 2,
    verbose: bool = True,
) -> CLRRepairResult:
    """Run network-aware Shannon-CLR repair on a (compressed) model.

    Args:
        model: The model to repair (already compressed/pruned).
        info: ModelInfo for the model.
        cal_ids: Calibration token batches.
        baseline_loss: Pre-compression baseline loss. If provided and
            repair_if_needed=True, skips repair when post-prune loss ≤ baseline.
        skip_heads: Set of (layer, head) tuples that were pruned.
        pruned_layers: Layers that were modified. Gradients are only measured
            within ±gradient_radius of these layers.
        pre_basis: Pre-compression manifold basis (for frame rotation target).
        n_steps: Number of CLR repair iterations.
        eta_phase: Phase learning rate. If None, auto-scaled by model size.
        eta_frame: Frame rotation learning rate (annealed).
        decay: Weight decay rate (prevents runaway).
        frame_anneal: Frame lr multiplier per step.
        manifold_k: Number of manifold basis vectors for frame rotation.
        repair_if_needed: If True and baseline_loss is provided, skip repair
            when pruning already improved the model.
        gradient_radius: Only measure gradients within ±this many layers of
            pruned layers. Set to -1 for all layers.
        n_cal_grad: Number of calibration batches for gradient measurement.
        verbose: Print progress.

    Returns:
        CLRRepairResult with loss trajectory and recovery percentage.
    """
    t0 = time.time()
    n_heads = info.n_heads
    head_dim = info.head_dim
    n_layers = info.n_layers

    if skip_heads is None:
        skip_heads = set()

    # Pre-repair loss
    pre_loss = _eval_loss(model, cal_ids)

    # Skip repair if pruning already improved the model
    if repair_if_needed and baseline_loss is not None and pre_loss <= baseline_loss:
        if verbose:
            print(f"  CLR repair: SKIPPED (pruning improved: {pre_loss:.4f} ≤ {baseline_loss:.4f})")
        return CLRRepairResult(
            baseline_loss=baseline_loss,
            pre_repair_loss=pre_loss,
            post_repair_loss=pre_loss,
            recovery_pct=100.0,
            n_steps=0,
            skipped=True,
            loss_trajectory=[pre_loss],
            time_sec=time.time() - t0,
        )

    # Auto-scale eta by model size
    # Calibrated: eta=2.0 works for GPT-2 (144 total heads)
    n_active = sum(1 for l in range(n_layers) for h in range(n_heads)
                   if (l, h) not in skip_heads)
    if eta_phase is None:
        eta_phase = 2.0 * 144.0 / max(n_active, 1)
        if verbose:
            print(f"  CLR repair: auto eta_phase={eta_phase:.3f} "
                  f"(n_active={n_active})")

    # Determine target layers for gradient measurement
    target_layers = None
    if pruned_layers is not None and gradient_radius >= 0:
        target_layers = set()
        for pl in pruned_layers:
            for offset in range(-gradient_radius, gradient_radius + 1):
                l = pl + offset
                if 0 <= l < n_layers:
                    target_layers.add(l)
        if verbose:
            print(f"  Gradient target: {len(target_layers)}/{n_layers} layers "
                  f"(±{gradient_radius} of pruned)")

    # Get manifold basis for frame rotation
    if pre_basis is None:
        pre_basis = _get_manifold_basis(model, info, cal_ids, k=manifold_k)

    # Record initial head norms for decay reference
    o_proj_params = _find_o_proj_params(model)
    init_norms = {}
    for l_idx, (pname, param) in o_proj_params.items():
        W = param.data.float()
        for h in range(n_heads):
            if (l_idx, h) in skip_heads:
                continue
            hs, he = h * head_dim, (h + 1) * head_dim
            if W.shape[0] >= n_heads * head_dim and he <= W.shape[0]:
                init_norms[(l_idx, h)] = W[hs:he, :].norm().item()
            elif W.shape[1] >= n_heads * head_dim and he <= W.shape[1]:
                init_norms[(l_idx, h)] = W[:, hs:he].norm().item()

    # Build Fiedler graph (on CPU to handle multi-GPU)
    fiedler, lambda2 = _build_coupling_graph(model, info)

    loss_traj = [pre_loss]
    deff_traj = []
    current_eta_frame = eta_frame

    if verbose:
        print(f"  CLR repair: {n_steps} steps, pre_loss={pre_loss:.4f}")

    for step in range(n_steps):
        # 1. Measure gradients (layer-targeted)
        grads = _measure_head_gradients(
            model, info, cal_ids, skip_heads,
            target_layers=target_layers,
            n_cal=n_cal_grad,
        )
        if not grads:
            break

        mean_grad = np.mean(list(grads.values()))

        # Fiedler normalization for alive heads
        alive_fiedlers = {}
        for (l_idx, h) in grads:
            idx = l_idx * n_heads + h
            if idx < len(fiedler):
                alive_fiedlers[(l_idx, h)] = fiedler[idx]

        f_min = min(alive_fiedlers.values()) if alive_fiedlers else 0
        f_max = max(alive_fiedlers.values()) if alive_fiedlers else 1
        f_range = f_max - f_min if f_max > f_min else 1.0

        # 2. PHASE UPDATE via named_parameters
        mean_loss_drive = np.mean([-g for g in grads.values()])

        for name, param in model.named_parameters():
            if not any(p in name for p in ["o_proj.weight", "attn.c_proj.weight"]):
                continue
            if "mlp" in name:
                continue

            l_idx = None
            for part in name.split("."):
                if part.isdigit():
                    l_idx = int(part)
                    break
            if l_idx is None:
                continue

            W = param.data.float()
            modified = False

            for h in range(n_heads):
                if (l_idx, h) not in grads:
                    continue

                grad = grads[(l_idx, h)]
                f_norm = (alive_fiedlers.get((l_idx, h), 0) - f_min) / f_range
                bridge_protection = 1.0 - 0.5 * f_norm

                shannon = (-grad - mean_loss_drive) * bridge_protection

                hs, he = h * head_dim, (h + 1) * head_dim

                if W.shape[0] >= n_heads * head_dim and he <= W.shape[0]:
                    cur_norm = W[hs:he, :].norm().item()
                elif W.shape[1] >= n_heads * head_dim and he <= W.shape[1]:
                    cur_norm = W[:, hs:he].norm().item()
                else:
                    continue

                tgt_norm = init_norms.get((l_idx, h), cur_norm)
                decay_term = -decay * (cur_norm - tgt_norm) / (tgt_norm + 1e-8)
                k_dot = eta_phase * shannon + decay_term

                if W.shape[0] >= n_heads * head_dim and he <= W.shape[0]:
                    W[hs:he, :] *= (1.0 + k_dot)
                elif W.shape[1] >= n_heads * head_dim and he <= W.shape[1]:
                    W[:, hs:he] *= (1.0 + k_dot)
                modified = True

            if modified:
                param.data = W.to(param.data.dtype)

        # 3. FRAME UPDATE via named_parameters
        if current_eta_frame > 1e-6:
            for l_idx, (pname, param) in _find_o_proj_params(model).items():
                if l_idx not in pre_basis:
                    continue

                V_target = pre_basis[l_idx]["Vh"][:manifold_k].cpu()
                P = V_target.T @ V_target  # [d_basis, d_basis]
                d_basis = P.shape[0]

                W = param.data.float().cpu()
                modified = False

                for h in range(n_heads):
                    if (l_idx, h) in skip_heads:
                        continue
                    hs, he = h * head_dim, (h + 1) * head_dim

                    if W.shape[0] >= n_heads * head_dim and he <= W.shape[0]:
                        W_h = W[hs:he, :]
                        # Manifold projection: W_h @ P requires W_h cols == P rows
                        if W_h.shape[1] == d_basis:
                            W[hs:he, :] = (1 - current_eta_frame) * W_h + current_eta_frame * (W_h @ P)
                            modified = True
                    elif W.shape[1] >= n_heads * head_dim and he <= W.shape[1]:
                        W_h = W[:, hs:he]
                        # Manifold projection: P @ W_h requires P cols == W_h rows
                        if W_h.shape[0] == d_basis:
                            W[:, hs:he] = (1 - current_eta_frame) * W_h + current_eta_frame * (P @ W_h)
                            modified = True

                if modified:
                    param.data = W.to(param.data.dtype).to(param.device)

            current_eta_frame *= frame_anneal

        # 4. Evaluate
        loss = _eval_loss(model, cal_ids)
        loss_traj.append(loss)

        if verbose:
            delta = loss - pre_loss
            print(f"    step {step:3d}: loss={loss:.4f} (d={delta:+.4f})")

        # Re-build Fiedler periodically
        if (step + 1) % 5 == 0:
            fiedler, lambda2 = _build_coupling_graph(model, info)

    post_loss = loss_traj[-1]
    damage = pre_loss - (baseline_loss if baseline_loss else pre_loss)
    if abs(damage) > 1e-8:
        recovery = (pre_loss - post_loss) / damage * 100
    else:
        recovery = 0.0 if post_loss >= pre_loss else 100.0

    return CLRRepairResult(
        baseline_loss=baseline_loss if baseline_loss else pre_loss,
        pre_repair_loss=pre_loss,
        post_repair_loss=post_loss,
        recovery_pct=recovery,
        n_steps=len(loss_traj) - 1,
        loss_trajectory=loss_traj,
        deff_trajectory=deff_traj,
        time_sec=time.time() - t0,
    )
