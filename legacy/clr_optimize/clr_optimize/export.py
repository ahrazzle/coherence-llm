"""Stage 6: Export -- save optimized model + metadata artifacts."""

from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from clr_optimize.model_info import ModelInfo


@dataclass
class ExportResult:
    export_dir: str
    n_factored_fused: int = 0
    n_bilinear_fused: int = 0


def _fuse_bilinear_mlps(model) -> int:
    """Replace BilinearFactoredMLP gate/up views with standard nn.Linear.

    Bilinear MLP factoring is currently an in-memory PyTorch compression.
    Standard HF model classes and llama.cpp conversion expect concrete
    gate_proj/up_proj weights in the original architecture. This fusion keeps
    the low-rank approximation values while restoring a normal state_dict.

    Returns the number of MLP modules fused.
    """
    replacements: list[tuple[nn.Module, object]] = []
    for _name, mod in model.named_modules():
        bilinear = getattr(mod, "_bilinear", None)
        if bilinear is None:
            continue
        if not all(hasattr(bilinear, attr) for attr in ("U", "V_gate", "V_up")):
            continue
        replacements.append((mod, bilinear))

    n_fused = 0
    for mlp, bilinear in replacements:
        device = bilinear.U.device
        dtype = bilinear.U.dtype
        W_gate = (bilinear.V_gate.data @ bilinear.U.data.t()).to(
            device=device, dtype=dtype,
        )
        W_up = (bilinear.V_up.data @ bilinear.U.data.t()).to(
            device=device, dtype=dtype,
        )
        d_ff, d_model = W_gate.shape

        gate = nn.Linear(
            d_model, d_ff,
            bias=(getattr(bilinear, "bias_gate", None) is not None),
            device=device, dtype=dtype,
        )
        up = nn.Linear(
            d_model, d_ff,
            bias=(getattr(bilinear, "bias_up", None) is not None),
            device=device, dtype=dtype,
        )
        gate.weight.data = W_gate
        up.weight.data = W_up
        if gate.bias is not None:
            gate.bias.data = bilinear.bias_gate.data.to(device=device, dtype=dtype)
        if up.bias is not None:
            up.bias.data = bilinear.bias_up.data.to(device=device, dtype=dtype)

        setattr(mlp, "gate_proj", gate)
        setattr(mlp, "up_proj", up)
        try:
            delattr(mlp, "_bilinear")
        except AttributeError:
            pass
        n_fused += 1

    return n_fused


def _fuse_factored_linears(model) -> int:
    """Replace all FactoredLinear modules with equivalent nn.Linear modules
    so that save_pretrained produces a standard state_dict that any HuggingFace
    loader (transformers, llama.cpp, vLLM, TGI) can read.

    The fused weight is `up.weight @ down.weight` — the effective rank-k
    approximation — stored as a dense matrix.  On-disk size is full-rank
    (the param savings from FactoredLinear are NOT preserved in this format),
    but the QUANTIZED VALUES in the fused weight are the correctly compressed
    ones.  For packed-bit format export that preserves the factored structure,
    a custom format is needed (deferred to future work).

    Returns the number of modules fused.
    """
    def _is_factored_linear(mod: nn.Module) -> bool:
        return (
            hasattr(mod, "down")
            and hasattr(mod, "up")
            and isinstance(getattr(mod, "down", None), nn.Linear)
            and isinstance(getattr(mod, "up", None), nn.Linear)
        )

    n_fused = 0
    # Walk registered PyTorch children, not vars(parent). nn.Module children
    # live in _modules; the old attribute scan missed ASVD replacements and
    # let .down/.up weights leak into HF/GGUF export.
    replacements: list[tuple[nn.Module, str, nn.Module]] = []
    for _parent_name, parent_mod in model.named_modules():
        for child_name, child in list(parent_mod.named_children()):
            if _is_factored_linear(child):
                replacements.append((parent_mod, child_name, child))

    for parent, attr_name, factored in replacements:
        # Fuse: effective weight = up.weight @ down.weight
        device = factored.up.weight.device
        dtype = factored.up.weight.dtype
        W_fused = (factored.up.weight.data @ factored.down.weight.data).to(
            device=device, dtype=dtype,
        )
        bias = (
            factored.up.bias.data.to(device=device, dtype=dtype)
            if factored.up.bias is not None else None
        )
        out_dim, in_dim = W_fused.shape

        new_linear = nn.Linear(in_dim, out_dim, bias=(bias is not None),
                                device=device, dtype=dtype)
        new_linear.weight.data.copy_(W_fused)
        if bias is not None:
            new_linear.bias.data.copy_(bias)
        setattr(parent, attr_name, new_linear)
        n_fused += 1

    return n_fused


def export_model(
    model,
    tokenizer,
    info: ModelInfo,
    results: dict,
    output_dir: str | Path,
    *,
    source_model: str = "unknown",
    stages_applied: str = "all",
    runtime_hooks: dict | None = None,
) -> ExportResult:
    """Export optimized model + tokenizer + metadata to disk.

    Parameters
    ----------
    model : nn.Module
        The (modified) HuggingFace model.
    tokenizer
        The model's tokenizer.
    info : ModelInfo
        Architecture metadata.
    results : dict
        Accumulated pipeline results dict.
    output_dir : str or Path
        Root output directory.  The model is saved under ``output_dir/exported_model``.
    source_model : str
        Name of the original HuggingFace model (for provenance).
    stages_applied : str
        Comma-separated list (or ``"all"``) of stages that were run.
    runtime_hooks : dict, optional
        Hook configuration for inference reload (written to ``runtime_hooks.json``).
    """
    print(f"\n{'=' * 70}")
    print("STAGE 6: EXPORT")
    print(f"{'=' * 70}")

    export_dir = Path(output_dir) / "exported_model"
    export_dir.mkdir(parents=True, exist_ok=True)

    # Fuse any bilinear MLP views first. They are not standard HF modules and
    # would otherwise save _bilinear.U/V_* parameters that vanilla model
    # classes cannot load.
    n_bilinear_fused = _fuse_bilinear_mlps(model)
    if n_bilinear_fused > 0:
        print(f"  Fused {n_bilinear_fused} BilinearFactoredMLP → gate/up nn.Linear for export")
        print(f"  (Note: bilinear factor savings are not preserved in HF/GGUF yet;"
              f" custom runtime export is the next step.)")

    # Fuse any FactoredLinear modules back to standard nn.Linear for
    # HuggingFace save_pretrained compatibility.  The quantized weight values
    # are preserved in the fused dense matrix.
    n_fused = _fuse_factored_linears(model)
    if n_fused > 0:
        print(f"  Fused {n_fused} FactoredLinear → nn.Linear for export")
        print(f"  (Note: factored param savings not preserved in HF format;"
              f"  use packed-bit export for on-disk savings)")

    # Save model weights + config
    print(f"  Saving model to {export_dir}...")
    model.save_pretrained(export_dir)

    # Save tokenizer
    tokenizer.save_pretrained(export_dir)

    # Pipeline metadata
    meta = {
        "pipeline_version": "2.0",
        "package_version": "0.1.0",
        "source_model": source_model,
        "tau": info.tau,
        "stages_applied": stages_applied,
        "results": results,
        "architecture": info.summary(),
    }
    (export_dir / "clr_meta.json").write_text(
        json.dumps(meta, indent=2, default=str)
    )

    # Runtime hooks (for load_optimized to re-install inference hooks)
    if runtime_hooks:
        (export_dir / "runtime_hooks.json").write_text(
            json.dumps(runtime_hooks, indent=2, default=str)
        )

    print(f"  Exported to {export_dir}")
    print(f"  Metadata: clr_meta.json")
    if runtime_hooks:
        print(f"  Runtime hooks: runtime_hooks.json")

    return ExportResult(
        export_dir=str(export_dir),
        n_factored_fused=n_fused,
        n_bilinear_fused=n_bilinear_fused,
    )
