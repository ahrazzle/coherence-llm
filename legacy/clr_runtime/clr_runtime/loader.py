"""Load CLR-optimized models with automatic hook installation."""

from __future__ import annotations
import json
from pathlib import Path
import torch
from clr_runtime.hooks import install_hooks


def load_model(
    model_path: str,
    device: str = "auto",
    dtype: str = "auto",
    trust_remote_code: bool = True,
):
    """Load a CLR-optimized model and auto-install runtime hooks.

    Args:
        model_path: path to exported model directory (from clr-optimize)
            or a HuggingFace model name (runs without hooks)
        device: "auto", "cuda", "mps", "cpu"
        dtype: "auto", "float16", "bfloat16", "float32"
        trust_remote_code: passed to HF from_pretrained

    Returns:
        (model, tokenizer) tuple with hooks installed
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else \
                 "mps" if torch.backends.mps.is_available() else "cpu"

    model_dir = Path(model_path)

    # Load tokenizer
    print(f"Loading {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    load_kwargs = {"trust_remote_code": trust_remote_code}
    if dtype != "auto":
        dt_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
        load_kwargs["torch_dtype"] = dt_map.get(dtype, torch.float16)
    if device == "cuda":
        load_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    if device != "cuda":
        model = model.to(device)
    model.eval()

    # Check for CLR metadata and install hooks
    meta_path = model_dir / "clr_meta.json"
    hooks_path = model_dir / "runtime_hooks.json"

    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        print(f"  CLR-optimized model (pipeline v{meta.get('pipeline_version', '?')})")
        if "stages_applied" in meta:
            print(f"  Stages: {meta['stages_applied']}")

    hooks = []
    if hooks_path.exists():
        hooks_config = json.loads(hooks_path.read_text())
        print(f"  Installing runtime hooks...")
        hooks = install_hooks(model, hooks_config, device)
        print(f"  {len(hooks)} hooks active")
    else:
        print(f"  No runtime_hooks.json found — running without hooks")

    # Store hooks on model to prevent garbage collection
    model._clr_hooks = hooks

    return model, tokenizer
