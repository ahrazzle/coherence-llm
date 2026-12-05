"""Stage 2b: Continuous CLR head sculpting with interleaved repair.

Instead of bulk-pruning heads to zero, iteratively:
  1. MEASURE: find the most redundant head (lowest marginal d_eff)
  2. SCULPT: reduce it to rank-2 SVD of its O-proj columns (soft prune)
  3. REPAIR: run CLR eligibility-based repair on surviving heads
  4. ACCEPT/REVERT: keep the sculpt if quality stays within tolerance

This gives far better quality than one-shot pruning because each individual
sculpt is immediately absorbed by the repair step before the next sculpt.
Error accumulation is prevented; the model adapts incrementally.

Extracted from scripts/continuous_sculpt_fast.py (EXP-102 validated:
eligibility direction = loss gradient direction → 1000× faster than
finite-difference CLR).
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from clr_optimize.model_info import ModelInfo
from clr_optimize.clr_repair import _find_o_proj_params, _eval_loss


@dataclass
class SculptResult:
    n_sculpted: int
    n_reverted: int
    n_rounds: int
    pruned_heads: list[tuple[int, int]]
    baseline_loss: float
    final_loss: float
    delta: float
    time: float
    history: list[dict] = field(default_factory=list)
    loss: float | None = None


def _measure_head_eligibility(model, info, cal_ids, pruned_set, n_cal=4):
    """Per-head CLR eligibility from ONE forward pass per cal batch.

    Eligibility = cosine(head_write_back_direction, layer_residual_delta).
    """
    layers = list(info.layer_list)
    n_heads = info.n_heads
    head_dim = info.head_dim
    device = next(model.parameters()).device

    elig_accum = defaultdict(float)
    n_batches = 0

    for cal_batch in cal_ids[:n_cal]:
        pre_residuals = {}
        post_residuals = {}
        pre_oproj_inputs = {}
        hooks = []

        for l_idx, layer in enumerate(layers):
            def make_pre(ll=l_idx):
                def _h(mod, args):
                    x = args[0] if isinstance(args[0], torch.Tensor) else args[0][0]
                    pre_residuals[ll] = x.detach().float().cpu()
                return _h

            def make_post(ll=l_idx):
                def _h(mod, args, out):
                    x = out[0] if isinstance(out, tuple) else out
                    post_residuals[ll] = x.detach().float().cpu()
                return _h

            hooks.append(layer.register_forward_pre_hook(make_pre()))
            hooks.append(layer.register_forward_hook(make_post()))

            o_proj = info.get_o_proj(layer)
            if o_proj:
                def make_o_hook(ll=l_idx):
                    def _h(mod, inp, out):
                        x = inp[0].detach().float().cpu()
                        if x.dim() == 3:
                            pre_oproj_inputs[ll] = x.reshape(-1, n_heads, head_dim)
                    return _h
                hooks.append(o_proj.register_forward_hook(make_o_hook()))

        with torch.no_grad():
            model(cal_batch.to(device))

        for h in hooks:
            h.remove()

        for l_idx in range(len(layers)):
            if l_idx not in pre_residuals or l_idx not in post_residuals:
                continue
            if l_idx not in pre_oproj_inputs:
                continue

            # Move everything to CPU for the eligibility computation
            # (avoids MPS/CPU device mismatch)
            delta = (post_residuals[l_idx].cpu() - pre_residuals[l_idx].cpu()).reshape(-1, info.d_model)
            delta_norm = delta / (delta.norm(dim=-1, keepdim=True) + 1e-8)

            oproj_in = pre_oproj_inputs[l_idx].cpu()
            N = min(oproj_in.shape[0], delta_norm.shape[0])
            for h_idx in range(n_heads):
                if (l_idx, h_idx) in pruned_set:
                    continue
                head_write = oproj_in[:N, h_idx, :]
                head_write_norm = head_write / (head_write.norm(dim=-1, keepdim=True) + 1e-8)
                # Expand to d_model by zero-padding (the O-proj maps head_dim → d_model)
                # For the cosine, we need to project through O-proj, but as an approximation
                # we use the raw head_dim-space cosine with the delta projected back
                cos = (head_write_norm * delta_norm[:N, h_idx * head_dim:(h_idx + 1) * head_dim]).sum(dim=-1).mean().item() if head_dim * (h_idx + 1) <= delta_norm.shape[1] else 0.0
                elig_accum[(l_idx, h_idx)] += cos

        n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in elig_accum.items()}


def _clr_repair_fast(model, info, cal_ids, pruned_set, n_steps=30,
                      eta=2.0, decay=0.05, n_cal=4):
    """Fast CLR repair using eligibility (1 forward pass per step)."""
    n_heads = info.n_heads
    head_dim = info.head_dim
    o_params = _find_o_proj_params(model)

    init_norms = {}
    for l_idx, (pname, param) in o_params.items():
        W = param.data.float().cpu()
        for h in range(n_heads):
            if (l_idx, h) in pruned_set:
                continue
            hs, he = h * head_dim, (h + 1) * head_dim
            if W.shape[0] >= n_heads * head_dim and he <= W.shape[0]:
                init_norms[(l_idx, h)] = W[hs:he, :].norm().item()
            elif W.shape[1] >= n_heads * head_dim and he <= W.shape[1]:
                init_norms[(l_idx, h)] = W[:, hs:he].norm().item()

    for step in range(n_steps):
        eligs = _measure_head_eligibility(model, info, cal_ids, pruned_set, n_cal=n_cal)
        if not eligs:
            break
        mean_elig = np.mean(list(eligs.values()))

        for name, param in model.named_parameters():
            if not any(p in name for p in ["o_proj.weight", "o_proj.up.weight",
                                            "o_proj.down.weight",
                                            "attn.c_proj.weight"]):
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

            w_device = param.data.device
            w_dtype = param.data.dtype
            W = param.data.float().cpu()
            modified = False
            for h in range(n_heads):
                if (l_idx, h) not in eligs:
                    continue
                elig = eligs[(l_idx, h)]
                shannon = elig - mean_elig
                hs, he = h * head_dim, (h + 1) * head_dim

                if W.shape[0] >= n_heads * head_dim and he <= W.shape[0]:
                    cur_norm = W[hs:he, :].norm().item()
                elif W.shape[1] >= n_heads * head_dim and he <= W.shape[1]:
                    cur_norm = W[:, hs:he].norm().item()
                else:
                    continue

                tgt_norm = init_norms.get((l_idx, h), cur_norm)
                decay_term = -decay * (cur_norm - tgt_norm) / (tgt_norm + 1e-8)
                k_dot = max(-0.1, min(0.1, eta * shannon + decay_term))

                if W.shape[0] >= n_heads * head_dim and he <= W.shape[0]:
                    W[hs:he, :] *= (1.0 + k_dot)
                elif W.shape[1] >= n_heads * head_dim and he <= W.shape[1]:
                    W[:, hs:he] *= (1.0 + k_dot)
                modified = True

            if modified:
                param.data = W.to(device=w_device, dtype=w_dtype)

    return _eval_loss(model, cal_ids)


def sculpt_heads(
    model,
    info: ModelInfo,
    cal_ids: list[torch.Tensor],
    *,
    max_rounds: int = 30,
    repair_steps: int = 30,
    tolerance: float = 0.05,
    soft_rank: int = 2,
    verbose: bool = True,
) -> SculptResult:
    """Iterative head sculpting with interleaved CLR repair.

    Each round: measure → soft-prune one head → repair → accept/revert.
    """
    t0 = time.time()
    n_heads = info.n_heads
    head_dim = info.head_dim
    n_layers = info.n_layers

    baseline_loss = _eval_loss(model, cal_ids)
    current_loss = baseline_loss
    pruned_set: set[tuple[int, int]] = set()
    history = []

    if verbose:
        print(f"\n{'='*70}")
        print(f"STAGE 2b: CONTINUOUS CLR HEAD SCULPTING")
        print(f"{'='*70}")
        print(f"  {n_layers}L × {n_heads}H × {head_dim}d")
        print(f"  Baseline: {baseline_loss:.4f}")
        print(f"  max_rounds={max_rounds}, repair_steps={repair_steps}, "
              f"tolerance={tolerance}")

    n_sculpted = 0
    n_reverted = 0

    for round_num in range(max_rounds):
        # Find the most redundant head
        o_params = _find_o_proj_params(model)

        # Simple marginal importance: measure eligibility and pick the
        # most negative (least important)
        eligs = _measure_head_eligibility(
            model, info, cal_ids, pruned_set, n_cal=min(4, len(cal_ids)))
        if not eligs:
            break

        alive = [(k, v) for k, v in eligs.items() if k not in pruned_set]
        if not alive:
            break
        alive.sort(key=lambda x: x[1])
        target, target_elig = alive[0]
        l_idx, h_idx = target

        if verbose:
            n_alive = sum(1 for hh in range(n_heads) if (l_idx, hh) not in pruned_set)
            print(f"\n  Round {round_num+1}: target L{l_idx}H{h_idx} "
                  f"(elig={target_elig:+.4f}, {n_alive}/{n_heads} alive)")

        # Backup ALL O-proj weights (not just the target head's) because
        # _clr_repair_fast modifies all O-proj weights globally during repair.
        # If the round is reverted, we must undo the repair's global changes.
        if l_idx not in o_params:
            continue
        full_backup = {ll: pp.data.clone() for ll, (_, pp) in o_params.items()}

        pname, param = o_params[l_idx]

        # Soft prune: reduce to rank-2 SVD (all on CPU, write back to device)
        w_device = param.data.device
        w_dtype = param.data.dtype
        W = param.data.float().cpu()
        hs, he = h_idx * head_dim, (h_idx + 1) * head_dim
        if W.shape[0] >= n_heads * head_dim and he <= W.shape[0]:
            block = W[hs:he, :]
            U, S, Vh = torch.linalg.svd(block, full_matrices=False)
            r = min(soft_rank, len(S))
            W[hs:he, :] = U[:, :r] @ torch.diag(S[:r]) @ Vh[:r, :]
        elif W.shape[1] >= n_heads * head_dim and he <= W.shape[1]:
            block = W[:, hs:he]
            U, S, Vh = torch.linalg.svd(block, full_matrices=False)
            r = min(soft_rank, len(S))
            W[:, hs:he] = U[:, :r] @ torch.diag(S[:r]) @ Vh[:r, :]
        param.data = W.to(device=w_device, dtype=w_dtype)
        pruned_set.add(target)

        pruned_loss = _eval_loss(model, cal_ids)

        # Repair
        n_active = sum(1 for l2 in range(n_layers)
                       for h2 in range(n_heads) if (l2, h2) not in pruned_set)
        eta = 2.0 * 144.0 / max(n_active, 1)
        repaired_loss = _clr_repair_fast(
            model, info, cal_ids, pruned_set,
            n_steps=repair_steps, eta=eta, n_cal=min(4, len(cal_ids)),
        )

        delta = repaired_loss - current_loss
        if verbose:
            print(f"    prune: {pruned_loss:.4f} → repair: {repaired_loss:.4f} "
                  f"(Δ from current: {delta:+.4f})")

        # Accept / revert
        if delta > tolerance:
            # Restore ALL O-proj weights (repair modified them globally)
            for ll, (_, pp) in o_params.items():
                pp.data = full_backup[ll]
            pruned_set.discard(target)
            n_reverted += 1
            if verbose:
                print(f"    REVERTED (Δ {delta:+.4f} > tolerance {tolerance})")
        else:
            current_loss = repaired_loss
            n_sculpted += 1
            if verbose:
                d_from_base = repaired_loss - baseline_loss
                print(f"    ACCEPTED ({len(pruned_set)} heads sculpted, "
                      f"Δ from baseline: {d_from_base:+.4f})")
            history.append({
                "round": round_num + 1,
                "target": target,
                "elig": target_elig,
                "pruned_loss": pruned_loss,
                "repaired_loss": repaired_loss,
                "delta_from_baseline": repaired_loss - baseline_loss,
            })

        # Early stopping: 3 consecutive reverts means we've exhausted
        # the safe sculpting budget
        consecutive_reverts = 0
        for i in range(round_num, -1, -1):
            if any(h.get("round") == i + 1 for h in history):
                break
            consecutive_reverts += 1
        if consecutive_reverts >= 3:
            if verbose:
                print(f"  Early stopping: {consecutive_reverts} consecutive reverts")
            break

    elapsed = time.time() - t0
    final_loss = _eval_loss(model, cal_ids)

    if verbose:
        print(f"\n  Sculpting complete: {n_sculpted} heads sculpted, "
              f"{n_reverted} reverted, {elapsed:.1f}s")
        print(f"  Loss: {baseline_loss:.4f} → {final_loss:.4f} "
              f"(Δ={final_loss - baseline_loss:+.4f})")
        print(f"  Heads sculpted: {sorted(pruned_set)}")

    return SculptResult(
        n_sculpted=n_sculpted,
        n_reverted=n_reverted,
        n_rounds=max_rounds,
        pruned_heads=sorted(pruned_set),
        baseline_loss=baseline_loss,
        final_loss=final_loss,
        delta=round(final_loss - baseline_loss, 4),
        time=round(elapsed, 1),
        history=history,
    )
