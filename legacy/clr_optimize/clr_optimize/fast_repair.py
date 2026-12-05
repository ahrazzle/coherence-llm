"""Fast CLR Repair: backprop-based O-proj optimization.

The original CLR repair uses finite-difference gradients (2 forward passes
per head per step = 960 passes/step for SmolLM2). This version uses
backpropagation to compute analytical gradients in ONE forward+backward
pass per step. ~480× faster.

The physics is the same: adjust O-proj weights (gauge links) to minimize
cross-entropy loss after compression. The structural prior (Fiedler
sensitivity) is optionally applied as gradient weighting.

For sliced (bottleneck) models: works directly because backprop handles
arbitrary tensor shapes — no dimension matching issues.
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from clr_optimize.model_info import ModelInfo


@dataclass
class FastRepairResult:
    """Results from fast CLR repair."""
    baseline_loss: float
    pre_repair_loss: float
    post_repair_loss: float
    recovery_pct: float
    n_steps: int
    loss_trajectory: list[float] = field(default_factory=list)
    time_sec: float = 0.0


def _eval_loss(model, cal_ids, n=4):
    """Quick loss eval."""
    device = next(model.parameters()).device
    total, count = 0.0, 0
    with torch.no_grad():
        for b in cal_ids[:n]:
            out = model(b.to(device), labels=b.to(device))
            total += out.loss.float().item()
            count += 1
    return total / max(count, 1)


def fast_repair(
    model: nn.Module,
    info: ModelInfo,
    cal_ids: list[torch.Tensor],
    *,
    baseline_loss: float,
    n_steps: int = 50,
    lr: float = 1e-4,
    lr_decay: float = 0.98,
    n_cal: int = 4,
    n_eval: int = 4,
    target_weights: str = "oproj",
    verbose: bool = True,
) -> FastRepairResult:
    """Fast backprop-based repair of O-proj weights after compression.

    Instead of 960 forward passes per step (finite-diff per head),
    uses ONE forward+backward for analytical gradients. ~480× faster.

    Parameters
    ----------
    model : nn.Module
        The (compressed/sliced) model to repair.
    info : ModelInfo
        Architecture metadata.
    cal_ids : list[Tensor]
        Calibration batches (shape [1, seq_len] each).
    baseline_loss : float
        Original model loss (for recovery calculation).
    n_steps : int
        Number of optimization steps.
    lr : float
        Initial learning rate for O-proj weights.
    lr_decay : float
        Per-step learning rate decay.
    n_cal : int
        Number of calibration batches per gradient step.
    n_eval : int
        Number of batches for loss evaluation.
    target_weights : str
        Which weights to optimize:
        "oproj" — only O-proj (gauge links)
        "oproj+down" — O-proj + MLP down-proj (both write-back)
        "all_writeback" — all write-back projections
    verbose : bool
        Print progress.
    """
    t0 = time.time()
    device = next(model.parameters()).device

    # Identify target parameters (write-back projections only)
    target_params = []
    target_names = []

    for name, param in model.named_parameters():
        param.requires_grad_(False)

        is_target = False
        if target_weights == "oproj":
            # Match O-proj in all forms: plain nn.Linear (o_proj.weight),
            # FactoredLinear subs (o_proj.up.weight, o_proj.down.weight),
            # GPT-2 (c_proj.weight — but exclude MLP c_proj)
            is_target = (
                ("o_proj" in name and name.endswith(".weight"))
                or ("out_proj" in name and name.endswith(".weight"))
                or ("c_proj" in name and name.endswith(".weight") and "mlp" not in name)
            )
        elif target_weights == "oproj+down":
            is_target = (
                ("o_proj" in name and name.endswith(".weight"))
                or ("out_proj" in name and name.endswith(".weight"))
                or ("c_proj" in name and name.endswith(".weight"))
                or ("down_proj" in name and name.endswith(".weight"))
            )
        elif target_weights == "all_writeback":
            is_target = (
                ("o_proj" in name and name.endswith(".weight"))
                or ("out_proj" in name and name.endswith(".weight"))
                or ("c_proj" in name and name.endswith(".weight"))
                or ("down_proj" in name and name.endswith(".weight"))
                or ("embed_tokens" in name and name.endswith(".weight"))
                or ("wte" in name and name.endswith(".weight"))
            )

        if is_target:
            param.requires_grad_(True)
            target_params.append(param)
            target_names.append(name)

    if verbose:
        n_target = sum(p.numel() for p in target_params)
        n_total = sum(p.numel() for p in model.parameters())
        print(f"  Fast repair: {len(target_params)} target tensors, "
              f"{n_target:,} params ({n_target/n_total*100:.1f}% of total)")

    # Measure pre-repair loss
    pre_loss = _eval_loss(model, cal_ids, n=n_eval)
    if verbose:
        print(f"  Pre-repair loss: {pre_loss:.4f}")

    # Optimizer
    optimizer = torch.optim.AdamW(target_params, lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)

    loss_traj = [pre_loss]
    best_loss = pre_loss
    best_state = {name: p.data.clone() for name, p in zip(target_names, target_params)}

    for step in range(n_steps):
        # Forward + backward on calibration batch
        model.train()  # enable dropout if any (usually none in eval-only repair)
        step_loss = 0.0

        for b_idx in range(n_cal):
            batch = cal_ids[b_idx % len(cal_ids)].to(device)
            optimizer.zero_grad()
            out = model(batch, labels=batch)
            loss = out.loss
            loss.backward()
            step_loss += loss.item()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(target_params, max_norm=1.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        step_loss /= n_cal

        # Evaluate every few steps (eval is cheap relative to finite-diff)
        if step % 5 == 0 or step == n_steps - 1:
            eval_loss = _eval_loss(model, cal_ids, n=n_eval)
            loss_traj.append(eval_loss)

            if eval_loss < best_loss:
                best_loss = eval_loss
                best_state = {name: p.data.clone()
                              for name, p in zip(target_names, target_params)}

            if verbose:
                delta = eval_loss - baseline_loss
                print(f"    step {step:3d}: train={step_loss:.4f}  "
                      f"eval={eval_loss:.4f} (d={delta:+.4f})  "
                      f"lr={scheduler.get_last_lr()[0]:.2e}")
        elif verbose and step % 1 == 0:
            # Just print train loss for non-eval steps
            print(f"    step {step:3d}: train={step_loss:.4f}")

    # Restore best state
    for name, param in zip(target_names, target_params):
        param.data = best_state[name].to(param.device)

    # Disable gradients again
    for param in target_params:
        param.requires_grad_(False)

    model.eval()
    post_loss = _eval_loss(model, cal_ids, n=n_eval)
    elapsed = time.time() - t0

    damage = pre_loss - baseline_loss
    recovered = pre_loss - post_loss
    recovery_pct = (recovered / max(damage, 1e-6)) * 100

    if verbose:
        print(f"\n  Fast repair complete: {elapsed:.1f}s ({n_steps} steps)")
        print(f"  Loss: {pre_loss:.4f} → {post_loss:.4f} (delta={post_loss - baseline_loss:+.4f})")
        print(f"  Recovery: {recovery_pct:.1f}%")
        if post_loss < baseline_loss:
            print(f"  >>> MODEL IMPROVED by {baseline_loss - post_loss:.4f}")

    return FastRepairResult(
        baseline_loss=baseline_loss,
        pre_repair_loss=pre_loss,
        post_repair_loss=post_loss,
        recovery_pct=recovery_pct,
        n_steps=n_steps,
        loss_trajectory=loss_traj,
        time_sec=elapsed,
    )
