"""Main orchestrator: optimize_model() calls all stages in sequence."""

from __future__ import annotations
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from clr_optimize._constants import (
    ALL_STAGES,
    DEFAULT_STAGES,
    DEFAULT_SEQ_LEN,
    DEFAULT_N_CAL,
    DEFAULT_N_EVAL,
    DEFAULT_SEED,
    DEFAULT_SVD_RANK,
    DEFAULT_KV_BITS,
    DEFAULT_DAMPING,
    DEFAULT_DTYPE,
    DAMPEN_SKIP_MODEL_TYPES,
)
from clr_optimize._utils import eval_loss, time_inference
from clr_optimize.model_info import ModelInfo
from clr_optimize.calibration import load_calibration
from clr_optimize.anatomy import scan as anatomy_scan
from clr_optimize.heads import prune_heads
from clr_optimize.kv import compress_kv
from clr_optimize.channels import prune_channels
from clr_optimize.dampen import dampen_weights
from clr_optimize.asvd import load_phase3_profile, materialize_attn_qo
from clr_optimize.qk_prune import prune_qk_pairs
from clr_optimize.sculpt import sculpt_heads
from clr_optimize.fast_repair import fast_repair
from clr_optimize.weights import quantize_weights
from clr_optimize.mlp import apply_mixed_mlp
from clr_optimize.export import export_model
from clr_optimize.hf_loader import load_hf_text_model, load_tokenizer_like, nan_probe
from clr_optimize.wilson import (
    compute_wilson_loops, wilson_compression_budget, WilsonResult,
    measure_manifold_fiber, d_total_from_spectrum,
)


def _interleaved_repair(model, info, cal_batches, eval_batches, device,
                         base_loss, n_steps, lr, targets, stage_name, results):
    """Short repair pass between stages. Only runs if damage > threshold.

    IMPORTANT: uses EVAL batches (not cal batches) for the loss measurement
    to detect overfitting. The repair itself trains on cal batches but the
    best-state selection uses eval loss. n_steps should be low (10) to avoid
    overfitting — see the 2026-04-12 Qwen3-8B run where 25 steps pushed
    cal-loss below baseline while eval-loss stayed above.
    """
    pre_loss = eval_loss(model, eval_batches, device)
    damage = pre_loss - base_loss
    if damage < 0.01:
        return  # no meaningful damage (raised from 0.005 to 0.01)
    print(f"  [interleaved repair after {stage_name}] "
          f"damage={damage:+.4f}, running {n_steps} steps...")
    fr = fast_repair(
        model, info, cal_batches,
        baseline_loss=base_loss,
        n_steps=n_steps,
        lr=lr,
        target_weights=targets,
        n_cal=min(4, len(cal_batches)),
        n_eval=min(4, len(eval_batches)),
        verbose=False,
    )
    recovered = fr.pre_repair_loss - fr.post_repair_loss
    print(f"  [interleaved repair] recovered {recovered:+.4f} "
          f"({fr.recovery_pct:.0f}%), now Δ={fr.post_repair_loss - base_loss:+.4f}")
    results.setdefault("interleaved_repairs", []).append({
        "after_stage": stage_name,
        "pre": round(fr.pre_repair_loss, 4),
        "post": round(fr.post_repair_loss, 4),
        "recovered": round(recovered, 4),
        "recovery_pct": round(fr.recovery_pct, 1),
    })


def optimize_model(
    model_name: str,
    *,
    stages: str = "all",
    output: str = "./clr_output",
    device: str = "auto",
    dtype: str = DEFAULT_DTYPE,
    seed: int = DEFAULT_SEED,
    # Data
    cal_path: str | None = None,
    seq_len: int = DEFAULT_SEQ_LEN,
    n_cal: int = DEFAULT_N_CAL,
    n_eval: int = DEFAULT_N_EVAL,
    # Pruning
    tier: str = "ultra_safe",
    rank: int = DEFAULT_SVD_RANK,
    # KV
    kv_bits: int = DEFAULT_KV_BITS,
    # Dampening
    damping: float = DEFAULT_DAMPING,
    # ASVD materialization (Q and O projections)
    asvd_q_rank: int | None = None,
    asvd_o_rank: int | None = None,
    # Paradigm-informed per-layer rank ceiling from a Phase 3 JSON profile.
    # When set, each layer's ASVD rank is capped at
    # ``asvd_rank_profile_scale * profile[layer]`` (hybrid ASVD improvement
    # #1 from DIMENSIONAL_REDUCTION_ROADMAP Phase 5).
    asvd_rank_profile: str | None = None,
    asvd_rank_profile_field: str = "sufficient_rank",
    asvd_rank_profile_scale: float = 1.0,
    # KV rotation mode for spectral calibration
    kv_rotation: str = "pca",
    # QK pair pruning (RoPE-safe per-head pair zeroing)
    qk_pair_fraction: float = 0.7,
    # CLR repair (backprop O-proj healing after structural modifications)
    repair_steps: int = 50,
    repair_lr: float = 1e-4,
    repair_targets: str = "oproj",
    # Head sculpting (replaces bulk pruning when tier != "ultra_safe")
    sculpt_rounds: int = 30,
    sculpt_repair_steps: int = 30,
    sculpt_tolerance: float = 0.05,
    # Interleaved repair (short passes between stages — keep LOW to prevent
    # overfitting when cal tokens << O-proj params. 10 steps is ~40% recovery
    # without overfitting; 25+ steps can push cal-loss below baseline which
    # means the repair is memorizing calibration sequences.)
    interleaved_repair: bool = True,
    interleaved_steps: int = 10,
) -> dict:
    """Optimize a HuggingFace causal LM using the full CLR pipeline.

    This is the single entry point.  It loads the model, runs calibration,
    and applies the requested stages in order.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier (e.g. ``"meta-llama/Llama-3.2-1B"``).
    stages : str
        Comma-separated stage names, or ``"all"`` for the full pipeline.
        Valid stages: anatomy, prune, channels, kv, wquant, mixmlp,
        dampen, evaluate, export.
    output : str
        Output directory for results and exported model.
    device : str
        ``"auto"``, ``"cuda"``, ``"mps"``, or ``"cpu"``.
    dtype : str
        ``"float16"``, ``"bfloat16"``, or ``"float32"``.
    tier : str
        Head pruning aggressiveness: ``"ultra_safe"``, ``"conservative"``,
        ``"aggressive"``.
    rank : int
        SVD rank for head compensation.
    kv_bits : int
        Default KV quantization bits (anatomy overrides per-layer).
    damping : float
        Spectral dampening strength (0 = none, 0.1 = default).

    Returns
    -------
    results : dict
        Full pipeline results including baseline, per-stage metrics, and
        final evaluation.
    """
    # Seeds
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Device
    if device == "auto":
        device = (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if stages == "all":
        stage_set = ALL_STAGES
    elif stages == "default":
        stage_set = DEFAULT_STAGES
    else:
        stage_set = set(stages.split(","))

    print("=" * 70)
    print("CLR OPTIMIZATION PIPELINE v2")
    print(f"  Model: {model_name}")
    print(f"  Stages: {', '.join(sorted(stage_set))}")
    print(f"  Device: {device}")
    print(f"  SVD rank: {rank}, KV bits: {kv_bits}")
    print(f"  Tier: {tier}, Damping: {damping}")
    print("=" * 70)

    # Load model
    print(f"\nLoading {model_name}...")
    tokenizer = load_tokenizer_like(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype]

    load_kwargs: dict = {"torch_dtype": torch_dtype, "trust_remote_code": True}
    if device == "cuda":
        load_kwargs["device_map"] = "auto"

    model = load_hf_text_model(model_name, load_kwargs=load_kwargs)
    if device != "cuda":
        model = model.to(device)
    model.eval()

    # NaN safety probe: catch any dtype issues the heuristics missed
    if not nan_probe(model, device):
        if torch_dtype != torch.bfloat16:
            print("  [auto-fix] Reloading model in BF16 to fix NaN...")
            del model
            import gc; gc.collect()
            load_kwargs["torch_dtype"] = torch.bfloat16
            model = load_hf_text_model(model_name, load_kwargs=load_kwargs)
            if device != "cuda":
                model = model.to(device)
            model.eval()

    info = ModelInfo(model)
    print(f"  {info.summary()}")

    # Calibration data
    print("\nLoading calibration data...")
    cal_batches, eval_batches = load_calibration(
        tokenizer,
        cal_path=cal_path,
        seq_len=seq_len,
        n_cal=n_cal,
        n_eval=n_eval,
        seed=seed,
    )
    print(f"  Cal: {len(cal_batches)}, Eval: {len(eval_batches)}, seq_len: {seq_len}")

    results: dict = {"model": model_name, "device": device, "info": info.summary()}

    # Baseline
    print("\n--- BASELINE ---")
    base_loss = eval_loss(model, eval_batches, device)
    base_time = time_inference(model, eval_batches, device)
    print(f"  Loss: {base_loss:.4f} (PPL {math.exp(base_loss):.2f})")
    print(f"  Time: {base_time * 1000:.1f}ms/batch")
    baseline = {"loss": base_loss, "time": base_time}
    results["baseline"] = {
        "loss": round(base_loss, 4),
        "ppl": round(math.exp(base_loss), 2),
        "time_ms": round(base_time * 1000, 1),
    }

    # Runtime hooks config (accumulated across stages, saved at export)
    runtime_hooks: dict = {}

    # ---- Stage 1: Anatomy ----
    anatomy = None
    if "anatomy" in stage_set:
        anatomy = anatomy_scan(model, info, cal_batches, device)
        results["anatomy"] = {
            "profile": anatomy.profile,
            "dead_heads": len(anatomy.dead_heads),
            "tiers": {k: len(v) for k, v in anatomy.tiers.items()},
            "scan_time": anatomy.scan_time,
            "head_measurements": anatomy.head_measurements,
            "measurement_contract": anatomy.measurement_contract,
        }

    # ---- Stage 1b: Wilson Loop Gauge Geometry (zero forward passes) ----
    wilson = None
    wilson_budgets = None
    if anatomy is not None or "anatomy" in stage_set:
        print(f"\n--- WILSON LOOP GAUGE SCAN ---")
        wilson = compute_wilson_loops(model, info)
        anat_profile = anatomy.profile if anatomy else None
        wilson_budgets = wilson_compression_budget(wilson, info, anat_profile)
        results["wilson"] = {
            "attn_deff": {str(k): round(v, 1) for k, v in wilson.attn_deff.items()},
            "mlp_deff": {str(k): round(v, 1) for k, v in wilson.mlp_deff.items()},
            "layer_importance": {str(k): round(v, 4) for k, v in wilson.layer_importance.items()},
            "scan_time": round(wilson.scan_time, 3),
        }
        # Display summary
        print(f"  Wilson scan: {wilson.scan_time:.3f}s")
        attn_vals = list(wilson.attn_deff.values())
        mlp_vals = list(wilson.mlp_deff.values())
        if attn_vals:
            print(f"  Attn d_eff: [{min(attn_vals):.0f}, {max(attn_vals):.0f}] "
                  f"(mean {np.mean(attn_vals):.0f} of {info.d_model})")
        if mlp_vals:
            print(f"  MLP  d_eff: [{min(mlp_vals):.0f}, {max(mlp_vals):.0f}] "
                  f"(mean {np.mean(mlp_vals):.0f} of {info.d_model})")
        # Show per-layer budget summary
        if wilson_budgets:
            low_imp = [l for l, b in wilson_budgets.items() if b["importance"] < 0.005]
            high_imp = [l for l, b in wilson_budgets.items() if b["importance"] > 0.02]
            if low_imp:
                print(f"  Low-importance layers (compress hard): {low_imp}")
            if high_imp:
                print(f"  High-importance layers (protect): {high_imp}")

    # ---- Stage 1c: Fiber Bundle Dimension (one forward pass) ----
    fiber_dims = None
    if anatomy is not None or "anatomy" in stage_set:
        print(f"\n--- FIBER BUNDLE DIMENSION SCAN ---")
        fiber_results, fiber_time = measure_manifold_fiber(model, info, cal_batches)
        fiber_dims = fiber_results
        results["fiber"] = {}
        print(f"  Fiber scan: {fiber_time:.3f}s")
        print(f"  {'Layer':>6} {'d_eff':>7} {'d_total':>8} {'Fiber':>7} "
              f"{'Multiplier':>11} {'E@d_eff':>8} {'E@d_total':>10}")
        print(f"  {'-'*65}")
        for l in sorted(fiber_results.keys()):
            f = fiber_results[l]
            print(f"  {l:>6} {f['d_eff']:>7.1f} {f['d_total_int']:>8} "
                  f"{f['fiber_dims']:>7.1f} {f['routing_multiplier']:>11.2f}× "
                  f"{f['energy_at_deff']*100:>7.1f}% "
                  f"{f['energy_at_dtotal']*100:>9.1f}%")
            results["fiber"][str(l)] = {
                "d_eff": round(f["d_eff"], 1),
                "d_total": f["d_total_int"],
                "routing_multiplier": round(f["routing_multiplier"], 2),
            }
        deff_avg = np.mean([f["d_eff"] for f in fiber_results.values()])
        dtot_avg = np.mean([f["d_total_int"] for f in fiber_results.values()])
        mult_avg = np.mean([f["routing_multiplier"] for f in fiber_results.values()])
        print(f"\n  Average: d_eff={deff_avg:.1f}, d_total={dtot_avg:.0f}, "
              f"multiplier={mult_avg:.2f}×")
        print(f"  Safe residual stream reduction: {info.d_model} → {dtot_avg:.0f} "
              f"({info.d_model/dtot_avg:.1f}× compression)")

    # ---- Pre-calibrate spectral d_eff for head pruning rank selection ----
    # Quick spectral scan gives activation d_eff per layer, used by both
    # head pruning (SVD rank) and KV compression (spectral rotation).
    spectral_kv = None
    if ("kv" in stage_set or "prune" in stage_set):
        from clr_optimize.kv import calibrate_spectral
        spectral_kv = calibrate_spectral(
            model, info, cal_batches, device, n_cal_batches=4,
            rotation_mode=kv_rotation,
        )

    # ---- Stage 2: Head pruning / sculpting ----
    if "prune" in stage_set:
        if anatomy is None:
            anatomy = anatomy_scan(model, info, cal_batches, device)

        # Use sculpting (iterative prune-one-repair) when sculpt stage is requested
        if "sculpt" in stage_set:
            # Sculpting: iterative single-head prune → CLR repair → accept/revert
            sr = sculpt_heads(
                model, info, cal_batches,
                max_rounds=sculpt_rounds,
                repair_steps=sculpt_repair_steps,
                tolerance=sculpt_tolerance,
                verbose=True,
            )
            sr.loss = round(sr.final_loss, 4)
            results["sculpt"] = asdict(sr)
            print(f"  Post-sculpt loss: {sr.final_loss:.4f} "
                  f"(Δ={sr.delta:+.4f}, {sr.n_sculpted} heads sculpted)")

            # Post-sculpt finalization: fully zero the sculpted heads' Q/K/V/O
            # to convert the rank-2 soft prune to rank-0 hard prune.  This
            # frees the Q/K/V parameters for those heads so ASVD sees a
            # lower effective rank and can compress more aggressively.
            if sr.pruned_heads:
                n_zeroed = 0
                hd = info.head_dim
                for l_idx, h_idx in sr.pruned_heads:
                    layer = list(info.layer_list)[l_idx]
                    attn = None
                    for name in ("self_attn", "attention", "attn"):
                        if hasattr(layer, name):
                            attn = getattr(layer, name)
                            break
                    if attn is None:
                        continue
                    hs, he = h_idx * hd, (h_idx + 1) * hd
                    # Zero Q rows for this head
                    if hasattr(attn, "q_proj"):
                        w = attn.q_proj.weight.data
                        if he <= w.shape[0]:
                            w[hs:he] = 0
                            n_zeroed += 1
                    # Zero O columns for this head
                    o = info.get_o_proj(layer)
                    if o is not None:
                        w = o.weight.data
                        if he <= w.shape[1]:
                            w[:, hs:he] = 0
                        elif he <= w.shape[0]:
                            w[hs:he] = 0
                        n_zeroed += 1
                    # Note: K/V are GQA-shared — only zero if ALL Q heads
                    # sharing this KV head are sculpted. Skipping for safety.
                post_zero_loss = eval_loss(model, eval_batches, device)
                print(f"  Post-finalize (rank-2→0): loss={post_zero_loss:.4f} "
                      f"(Δ={post_zero_loss - base_loss:+.4f}), "
                      f"zeroed {n_zeroed} weight blocks")
        else:
            # Ultra-safe bulk pruning (existing path)
            activation_d_eff = None
            if spectral_kv:
                activation_d_eff = {
                    l: s.d_eff for (l, t), s in spectral_kv.items() if t == 'k'
                }
            hp = prune_heads(model, info, anatomy, device, tier=tier, rank=rank,
                             activation_d_eff=activation_d_eff)
            post_loss = eval_loss(model, eval_batches, device)
            hp.loss = round(post_loss, 4)
            hp.delta = round(post_loss - base_loss, 4)
            results["prune"] = asdict(hp)
            print(f"  Post-prune loss: {post_loss:.4f} "
                  f"(delta={post_loss - base_loss:+.4f})")

        # Interleaved repair after head pruning (but NOT after sculpting,
        # because sculpting already does its own internal CLR repair per round.
        # Running Adam-based fast_repair on top of eligibility-based CLR repair
        # tends to overfit — the sculpted O-proj weights are already at a local
        # optimum from the sculpting repair, and Adam just memorizes cal data.)
        if interleaved_repair and "clr_repair" in stage_set and "sculpt" not in stage_set:
            _interleaved_repair(
                model, info, cal_batches, eval_batches, device,
                base_loss, interleaved_steps, repair_lr, repair_targets,
                "prune/sculpt", results,
            )

        # Record dead heads for GGUF converter (per-layer head index lists)
        pruned_set = anatomy.tiers.get(tier, [])
        if pruned_set:
            dead_by_layer: dict[str, list[int]] = {}
            for (l_idx, h_idx) in pruned_set:
                dead_by_layer.setdefault(str(l_idx), []).append(h_idx)
            runtime_hooks["coherence"] = {
                "dead_heads": dead_by_layer,
                "tier": tier,
                "tau": info.tau,
            }

    # ---- Stage 3: KV compression ----
    if "kv" in stage_set:
        first_layer = list(info.layer_list)[0]
        has_kv = bool(info.get_kv_projs(first_layer)) or info.get_fused_qkv_proj(first_layer) is not None
        if has_kv:
            kv_result = compress_kv(
                model, info, eval_batches, device,
                anatomy=anatomy, kv_bits=kv_bits,
                cal_batches=cal_batches,
            )
            results["kv"] = asdict(kv_result)
            # Record per-layer KV bit allocations for GGUF converter
            from clr_optimize.kv import _allocate_kv_bits
            layer_k_bits, layer_v_bits = _allocate_kv_bits(info, anatomy, kv_bits)
            runtime_hooks["kv_compression"] = {
                "bits": kv_bits,
                "seed": seed,
                "rr_enabled": True,
                "rr_seed": seed,
                "per_layer_k_bits": {str(k): v for k, v in layer_k_bits.items()},
                "per_layer_v_bits": {str(k): v for k, v in layer_v_bits.items()},
            }
            print(f"  KV delta: {kv_result.loss_kv - base_loss:+.4f}")
        else:
            print("  KV: skipped (no K/V projections found)")

    # ---- Stage 3b: Channel pruning ----
    if "channels" in stage_set:
        if anatomy is None:
            anatomy = anatomy_scan(model, info, cal_batches, device)
        ch = prune_channels(model, info, cal_batches, device, anatomy=anatomy)
        post_ch_loss = eval_loss(model, eval_batches, device)
        ch.loss = round(post_ch_loss, 4)
        ch.delta = round(post_ch_loss - base_loss, 4)
        results["channels"] = asdict(ch)
        print(f"  Post-channel-prune loss: {post_ch_loss:.4f} "
              f"(delta={post_ch_loss - base_loss:+.4f})")

        # Interleaved repair after channel pruning
        if interleaved_repair and "clr_repair" in stage_set:
            _interleaved_repair(
                model, info, cal_batches, eval_batches, device,
                base_loss, interleaved_steps, repair_lr, repair_targets,
                "channels", results,
            )

    # ---- Stage 4: Spectral dampening ----
    if "dampen" in stage_set:
        model_type = getattr(getattr(model, "config", None), "model_type", "")
        if model_type in DAMPEN_SKIP_MODEL_TYPES:
            print(f"  Dampen: skipped ({model_type} has QK-norm, already well-conditioned)")
            results["dampen"] = {"skipped": True, "reason": "qk_norm"}
        else:
            dr = dampen_weights(model, info, damping=damping)
            results["dampen"] = asdict(dr)

    # ---- Stage 3d: QK pair pruning (RoPE-safe per-head pair zeroing) ----
    # Zeros the lowest-contribution RoPE pairs in q_proj / k_proj weights.
    # Runs AFTER dampen, BEFORE asvd (so the pair-pruned weights get a
    # slightly better ASVD factoring because the effective rank is lower).
    if "qk_prune" in stage_set:
        # Only for RoPE models with even head_dim
        if info.head_dim % 2 == 0 and info.arch in ("llama", "qwen", "smollm", "mistral", "gemma", "gemma4"):
            qkp = prune_qk_pairs(
                model, info, cal_batches, device,
                pair_fraction=qk_pair_fraction,
            )
            post_qkp_loss = eval_loss(model, eval_batches, device)
            qkp.loss = round(post_qkp_loss, 4)
            qkp.delta = round(post_qkp_loss - base_loss, 4)
            results["qk_prune"] = asdict(qkp)
            print(f"  Post-QK-prune loss: {post_qkp_loss:.4f} "
                  f"(delta={post_qkp_loss - base_loss:+.4f})")

            # Interleaved repair after QK prune
            if interleaved_repair and "clr_repair" in stage_set:
                _interleaved_repair(
                    model, info, cal_batches, eval_batches, device,
                    base_loss, interleaved_steps, repair_lr, repair_targets,
                    "qk_prune", results,
                )
        else:
            print(f"  QK pair pruning: skipped "
                  f"(arch={info.arch}, head_dim={info.head_dim})")
            results["qk_prune"] = {"skipped": True}

    # ---- Stage 4a: ASVD materialization (Q + W_O → FactoredLinear) ----
    # Runs AFTER dampen (so we factor dampened weights) and BEFORE wquant
    # (so the quantizer sees the factored sub-matrices and routes them
    # through the hybrid dispatch added in clr_optimize.weights).
    if "asvd" in stage_set:
        # Automatic rank selection: prefer measured fiber_dims if available.
        q_rank = asvd_q_rank
        o_rank = asvd_o_rank
        if (q_rank is None or o_rank is None) and fiber_dims is not None:
            # Use the mean d_total across layers with architecture-specific
            # multipliers: Q at ~1.2× (Q input space is narrower), O at 2×.
            dtots = [f["d_total_int"] for f in fiber_dims.values()]
            if dtots:
                mean_dtot = int(round(sum(dtots) / len(dtots)))
                if q_rank is None:
                    q_rank = max(16, int(round(1.2 * mean_dtot)))
                if o_rank is None:
                    o_rank = max(16, int(round(2.0 * mean_dtot)))
                print(f"  ASVD auto-rank from fiber scan: "
                      f"mean d_total={mean_dtot}, q_rank={q_rank}, o_rank={o_rank}")

        # Paradigm-informed per-layer ceiling from Phase 3 profile (optional).
        rank_profile = None
        if asvd_rank_profile:
            try:
                rank_profile = load_phase3_profile(
                    asvd_rank_profile, field=asvd_rank_profile_field,
                )
                print(
                    f"  ASVD Phase 3 profile loaded from {asvd_rank_profile} "
                    f"(field={asvd_rank_profile_field}, "
                    f"{len(rank_profile)} layers, "
                    f"scale={asvd_rank_profile_scale})"
                )
            except Exception as e:
                print(
                    f"  WARN: failed to load ASVD rank profile "
                    f"{asvd_rank_profile}: {e}"
                )
                rank_profile = None

        ar = materialize_attn_qo(
            model, info, cal_batches, device,
            q_rank=q_rank, o_rank=o_rank,
            rank_profile=rank_profile,
            rank_profile_scale=asvd_rank_profile_scale,
        )
        post_asvd_loss = eval_loss(model, eval_batches, device)
        ar.loss = round(post_asvd_loss, 4)
        ar.delta = round(post_asvd_loss - base_loss, 4)
        results["asvd"] = asdict(ar)
        print(f"  Post-ASVD loss: {post_asvd_loss:.4f} "
              f"(delta={post_asvd_loss - base_loss:+.4f})")

        # Interleaved repair after ASVD materialization
        if interleaved_repair and "clr_repair" in stage_set:
            _interleaved_repair(
                model, info, cal_batches, eval_batches, device,
                base_loss, interleaved_steps, repair_lr, repair_targets,
                "asvd", results,
            )

    # ---- Stage 4ab: CLR repair (backprop O-proj healing) ----
    # Runs AFTER all structural modifications (prune, channels, qk_prune, asvd)
    # but BEFORE quantization, so the repair gradients flow through the
    # structurally-modified (but not yet quantized) model.  The repair
    # optimizes write-back projections (O-proj and optionally down-proj) to
    # minimize task CE, absorbing the damage from pruning/compression.
    if "clr_repair" in stage_set:
        # Measure current damage
        pre_repair_loss = eval_loss(model, eval_batches, device)
        damage = pre_repair_loss - base_loss
        if damage > 0.005:  # only repair if there's meaningful damage
            print(f"\n{'='*70}")
            print(f"STAGE 4ab: CLR FAST REPAIR ({repair_steps} steps, "
                  f"targets={repair_targets}, lr={repair_lr})")
            print(f"{'='*70}")
            print(f"  Damage to repair: {damage:+.4f} "
                  f"(loss {pre_repair_loss:.4f} vs baseline {base_loss:.4f})")

            fr = fast_repair(
                model, info, cal_batches,
                baseline_loss=base_loss,
                n_steps=repair_steps,
                lr=repair_lr,
                target_weights=repair_targets,
                n_cal=min(4, len(cal_batches)),
                n_eval=min(4, len(eval_batches)),
                verbose=True,
            )
            results["clr_repair"] = {
                "pre_repair_loss": round(fr.pre_repair_loss, 4),
                "post_repair_loss": round(fr.post_repair_loss, 4),
                "recovery_pct": round(fr.recovery_pct, 1),
                "n_steps": fr.n_steps,
                "time": round(fr.time_sec, 1),
                "delta_after": round(fr.post_repair_loss - base_loss, 4),
                "target_weights": repair_targets,
            }
            print(f"  Post-repair delta: {fr.post_repair_loss - base_loss:+.4f}")
        else:
            print(f"  CLR repair: SKIPPED (damage {damage:+.4f} is negligible)")
            results["clr_repair"] = {"skipped": True, "damage": round(damage, 4)}

    # ---- Stage 4b: Weight quantization ----
    if "wquant" in stage_set:
        wq = quantize_weights(
            model, info, cal_batches, eval_batches, device,
            anatomy=anatomy,
        )
        post_wq_loss = eval_loss(model, eval_batches, device)
        wq.loss = round(post_wq_loss, 4)
        wq.delta = round(post_wq_loss - base_loss, 4)
        results["wquant"] = asdict(wq)
        print(f"  Post-quantize loss: {post_wq_loss:.4f} (delta={post_wq_loss - base_loss:+.4f})")

    # ---- Stage 4c: Mixed-precision MLP ----
    if "mixmlp" in stage_set:
        mm = apply_mixed_mlp(model, info, eval_batches, device, gate_neg_bits=4)
        delta = mm.loss - base_loss
        results["mixmlp"] = {
            "gate_neg_bits": mm.gate_neg_bits,
            "n_hooks": mm.n_hooks,
            "loss": mm.loss,
        }
        runtime_hooks["mixed_mlp"] = {"gate_neg_bits": 4}
        print(f"  Mixed MLP delta={delta:+.4f}")

    # ---- Stage 5: Evaluate ----
    if "evaluate" in stage_set:
        print(f"\n{'=' * 70}")
        print("STAGE 5: EVALUATION")
        print(f"{'=' * 70}")

        loss = eval_loss(model, eval_batches, device)
        inf_time = time_inference(model, eval_batches, device)
        delta = loss - base_loss
        speedup = base_time / inf_time if inf_time > 0 else 0
        total_params = sum(p.numel() for p in model.parameters())
        total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

        print(f"  Loss: {loss:.4f} (delta={delta:+.4f})")
        print(f"  PPL: {math.exp(loss):.2f} (baseline: {math.exp(base_loss):.2f})")
        print(f"  Time: {inf_time * 1000:.1f}ms (speedup={speedup:.2f}x)")
        print(f"  Params: {total_params / 1e9:.2f}B, Size: {total_bytes / 1e9:.2f} GB")

        # Spearman-CE gap diagnostic: measures prompt-group distance
        # preservation vs task CE preservation.  Catches failures where
        # semantic-type probes look fine but next-token prediction is broken
        # (the Spearman-vs-CE mismatch, Section 11 of the paper).
        spearman_report = None
        try:
            from clr_optimize.spearman_gap import SpearmanCEEvaluator
            sp_eval = SpearmanCEEvaluator(tokenizer, model, device)
            sp_eval.capture_baseline(model, baseline_ce=base_loss)
            spearman_report = sp_eval.evaluate(model, post_ce=loss)
            print(f"  Spearman(base,post): {spearman_report['spearman_mean']:+.4f}")
            print(f"  Spearman-CE gap:     {spearman_report['gap']:+.4f}")
        except Exception as e:
            print(f"  Spearman diagnostic unavailable: {e}")

        results["final"] = {
            "loss": round(loss, 4),
            "delta": round(delta, 4),
            "ppl": round(math.exp(loss), 2),
            "time_ms": round(inf_time * 1000, 1),
            "speedup": round(speedup, 2),
            "params_B": round(total_params / 1e9, 2),
            "size_GB": round(total_bytes / 1e9, 2),
        }
        if spearman_report is not None:
            results["final"]["spearman_mean"] = round(spearman_report["spearman_mean"], 4)
            results["final"]["spearman_gap"] = round(spearman_report["gap"], 4)
            results["final"]["spearman_per_group"] = {
                k: round(v, 4) for k, v in spearman_report.get("spearman_per_group", {}).items()
            }

    # ---- Stage 6: Export ----
    if "export" in stage_set:
        er = export_model(
            model, tokenizer, info, results, out_dir,
            source_model=model_name,
            stages_applied=stages,
            runtime_hooks=runtime_hooks if runtime_hooks else None,
        )
        results["export"] = asdict(er)

    # ---- Summary ----
    print(f"\n{'=' * 70}")
    print("PIPELINE COMPLETE")
    print(f"{'=' * 70}")
    if "final" in results:
        f = results["final"]
        print(f"  Baseline: loss={base_loss:.4f}, {base_time * 1000:.1f}ms")
        print(f"  Final:    loss={f['loss']:.4f} (delta={f['delta']:+.4f}), "
              f"{f['time_ms']:.1f}ms (speedup={f['speedup']:.2f}x)")

    out_path = out_dir / f"{model_name.replace('/', '_')}_pipeline_v2.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"\n  Results: {out_path}")

    return results
