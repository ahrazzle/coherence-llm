"""CLI entry points: clr-optimize and clr-serve."""

from __future__ import annotations
import click

from clr_optimize._constants import (
    DEFAULT_SEQ_LEN,
    DEFAULT_N_CAL,
    DEFAULT_N_EVAL,
    DEFAULT_SEED,
    DEFAULT_SVD_RANK,
    DEFAULT_KV_BITS,
    DEFAULT_DAMPING,
    DEFAULT_DTYPE,
)
from clr_optimize.hf_loader import load_hf_text_model, load_tokenizer_like


@click.command("clr-optimize")
@click.argument("model")
@click.option("--stages", default="default",
              help="'default' (no channels), 'all' (with channels), or comma-separated stage names")
@click.option("--output", default="./clr_output", help="Output directory")
@click.option("--device", default="auto", help="auto, cuda, mps, or cpu")
@click.option("--dtype", default=DEFAULT_DTYPE,
              type=click.Choice(["float16", "bfloat16", "float32"]))
@click.option("--seed", default=DEFAULT_SEED, type=int)
@click.option("--cal-path", default=None, help="Path to calibration text (default: WikiText-2)")
@click.option("--seq-len", default=DEFAULT_SEQ_LEN, type=int)
@click.option("--n-cal", default=DEFAULT_N_CAL, type=int)
@click.option("--n-eval", default=DEFAULT_N_EVAL, type=int)
@click.option("--tier", default="ultra_safe",
              type=click.Choice(["ultra_safe", "conservative", "aggressive"]))
@click.option("--rank", default=DEFAULT_SVD_RANK, type=int, help="SVD rank for head compensation")
@click.option("--kv-bits", default=DEFAULT_KV_BITS, type=int, help="KV quantization bits")
@click.option("--kv-rotation", default="pca", type=click.Choice(["pca", "bilinear"]),
              help="KV rotation: pca (SpectralQuant) or bilinear (gauge-aware Q^T K basis)")
@click.option("--damping", default=DEFAULT_DAMPING, type=float, help="Spectral dampening strength")
@click.option("--asvd-q-rank", default=None, type=int,
              help="ASVD rank for Q projection (default: auto from fiber scan, ~1.2*d_total)")
@click.option("--asvd-o-rank", default=None, type=int,
              help="ASVD rank for O projection (default: auto from fiber scan, ~2*d_total)")
@click.option("--asvd-rank-profile", default=None, type=str,
              help="Phase 3 per-boundary JSON profile to use as per-layer "
                   "ASVD rank ceiling (e.g. out/phase3/qwen3_8b_per_boundary.json)")
@click.option("--asvd-rank-profile-field", default="sufficient_rank", type=str,
              help="Which field to read from the Phase 3 profile "
                   "(sufficient_rank / d_95 / d_99). Default: sufficient_rank")
@click.option("--asvd-rank-profile-scale", default=1.0, type=float,
              help="Multiplier on the profile rank before capping "
                   "(1.0 = Phase 3 bound; 2.0 = 2*d_total fiber-preserving)")
@click.option("--qk-pair-fraction", default=0.7, type=float,
              help="Fraction of RoPE pairs to keep per Q head (0.7 = drop 30%%)")
@click.option("--repair-steps", default=50, type=int,
              help="CLR repair optimization steps (0 = skip repair)")
@click.option("--repair-lr", default=1e-4, type=float, help="CLR repair learning rate")
@click.option("--repair-targets", default="oproj",
              type=click.Choice(["oproj", "oproj+down", "all_writeback"]),
              help="Which write-back weights to optimize during repair")
@click.option("--sculpt-rounds", default=30, type=int,
              help="Max sculpting rounds (iterative prune-one-repair)")
@click.option("--sculpt-tolerance", default=0.05, type=float,
              help="Max CE increase per sculpt round before reverting")
@click.option("--no-interleaved-repair", is_flag=True, default=False,
              help="Disable interleaved repair between stages")
def optimize_cmd(
    model, stages, output, device, dtype, seed,
    cal_path, seq_len, n_cal, n_eval,
    tier, rank, kv_bits, kv_rotation, damping,
    asvd_q_rank, asvd_o_rank,
    asvd_rank_profile, asvd_rank_profile_field, asvd_rank_profile_scale,
    qk_pair_fraction,
    repair_steps, repair_lr, repair_targets,
    sculpt_rounds, sculpt_tolerance, no_interleaved_repair,
):
    """Optimize MODEL using CLR-guided compression.

    MODEL is a HuggingFace model name (e.g. meta-llama/Llama-3.2-1B).

    Examples:

        clr-optimize gpt2 --stages anatomy

        clr-optimize meta-llama/Llama-3.2-1B --stages all --device cuda

        clr-optimize HuggingFaceTB/SmolLM2-135M --tier conservative --output ./out

        # Full pipeline including the 10% materialized ASVD:
        clr-optimize HuggingFaceTB/SmolLM2-360M \\
            --stages anatomy,prune,channels,kv,dampen,asvd,wquant,mixmlp,evaluate,export \\
            --asvd-q-rank 140 --asvd-o-rank 232
    """
    from clr_optimize.pipeline import optimize_model

    optimize_model(
        model,
        stages=stages,
        output=output,
        device=device,
        dtype=dtype,
        seed=seed,
        cal_path=cal_path,
        seq_len=seq_len,
        n_cal=n_cal,
        n_eval=n_eval,
        tier=tier,
        rank=rank,
        kv_bits=kv_bits,
        kv_rotation=kv_rotation,
        damping=damping,
        asvd_q_rank=asvd_q_rank,
        asvd_o_rank=asvd_o_rank,
        asvd_rank_profile=asvd_rank_profile,
        asvd_rank_profile_field=asvd_rank_profile_field,
        asvd_rank_profile_scale=asvd_rank_profile_scale,
        qk_pair_fraction=qk_pair_fraction,
        repair_steps=repair_steps,
        repair_lr=repair_lr,
        repair_targets=repair_targets,
        sculpt_rounds=sculpt_rounds,
        sculpt_repair_steps=30,
        sculpt_tolerance=sculpt_tolerance,
        interleaved_repair=not no_interleaved_repair,
    )


@click.command("clr-scan")
@click.argument("model")
@click.option("--device", default="auto", help="auto, cuda, mps, or cpu")
@click.option("--dtype", default="bfloat16",
              type=click.Choice(["float16", "bfloat16", "float32"]))
@click.option("--figures", default=None, help="Directory to save visualization figures")
@click.option("--json", "json_path", default=None, help="Path to save anatomy JSON")
@click.option("--n-cal", default=8, type=int, help="Number of calibration batches")
@click.option("--seq-len", default=DEFAULT_SEQ_LEN, type=int)
@click.option("--seed", default=DEFAULT_SEED, type=int)
def scan_cmd(model, device, dtype, figures, json_path, n_cal, seq_len, seed):
    """Scan MODEL and produce a full CLR anatomy report.

    Loads any HuggingFace transformer, runs a lightweight anatomy scan,
    and prints a comprehensive report showing where coherence lives,
    which heads are dead, how KV bits should be allocated, and estimated
    memory savings.

    Examples:

        clr-scan gpt2

        clr-scan meta-llama/Llama-3.2-1B --figures ./figures --json anatomy.json

        clr-scan HuggingFaceTB/SmolLM2-135M --dtype float16 --device cpu
    """
    import random
    import time

    import numpy as np
    import torch
    from clr_optimize.anatomy import scan as anatomy_scan
    from clr_optimize.calibration import load_calibration
    from clr_optimize.model_info import ModelInfo
    from clr_optimize.analytics import (
        anatomy_report,
        plot_anatomy,
        plot_head_elig_matrix,
        export_anatomy_json,
    )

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

    torch_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype]

    print(f"Loading {model}...")
    tokenizer = load_tokenizer_like(model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict = {"torch_dtype": torch_dtype, "trust_remote_code": True}
    if device == "cuda":
        load_kwargs["device_map"] = "auto"

    mdl = load_hf_text_model(model, load_kwargs=load_kwargs)
    if device != "cuda":
        mdl = mdl.to(device)
    mdl.eval()

    info = ModelInfo(mdl)
    print(f"  {info.summary()}")

    # Calibration
    print("Loading calibration data...")
    cal_batches, _eval_batches = load_calibration(
        tokenizer, seq_len=seq_len, n_cal=n_cal, n_eval=0, seed=seed,
    )
    print(f"  {len(cal_batches)} calibration batches, seq_len={seq_len}")

    # Anatomy scan
    anatomy = anatomy_scan(mdl, info, cal_batches, device, n_scan_batches=n_cal)

    # Report
    report = anatomy_report(anatomy, info)
    print("\n" + report)

    # Optional figures
    if figures:
        print(f"\nSaving figures to {figures}/...")
        paths = plot_anatomy(anatomy, info, figures)
        heatmap = plot_head_elig_matrix(anatomy, info, figures)
        if not heatmap.endswith(".png"):
            print(f"  Note: {heatmap}")
        else:
            paths.append(heatmap)
        for p in paths:
            print(f"  Saved: {p}")

    # Optional JSON
    if json_path:
        export_anatomy_json(anatomy, info, json_path)
        print(f"\nJSON exported to {json_path}")


@click.command("clr-serve")
@click.argument("model_dir")
@click.option("--host", default="0.0.0.0")
@click.option("--port", default=8000, type=int)
@click.option("--device", default="auto")
@click.option("--dtype", default="float16",
              type=click.Choice(["float16", "bfloat16", "float32"]))
def serve_cmd(model_dir, host, port, device, dtype):
    """Serve an exported CLR-optimized model via OpenAI-compatible API.

    MODEL_DIR is the path to the exported model (containing clr_meta.json).

    Requires: pip install clr-optimize[serve]
    """
    from clr_optimize.serve import serve_model

    serve_model(model_dir, host=host, port=port, device=device, dtype=dtype)
