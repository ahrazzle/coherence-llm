"""Load an optimized model and optionally serve it via FastAPI.

``load_optimized`` re-installs any runtime hooks (KV compression,
mixed-precision MLP) that were active at export time.

``serve_model`` starts a minimal FastAPI server with an OpenAI-compatible
``/v1/completions`` endpoint.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Optional

import torch

from clr_optimize.hf_loader import load_hf_text_model, load_tokenizer_like


def load_optimized(
    model_dir: str | Path,
    *,
    device: str = "auto",
    dtype: str = "float16",
) -> tuple:
    """Load an exported CLR-optimized model and auto-install runtime hooks.

    Parameters
    ----------
    model_dir : str or Path
        Path to the exported model directory (containing ``clr_meta.json``).
    device : str
        ``"auto"``, ``"cuda"``, ``"mps"``, or ``"cpu"``.
    dtype : str
        ``"float16"``, ``"bfloat16"``, or ``"float32"``.

    Returns
    -------
    model : nn.Module
        The loaded model with runtime hooks installed.
    tokenizer
        The loaded tokenizer.
    """
    model_dir = Path(model_dir)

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

    load_kwargs: dict = {"torch_dtype": torch_dtype, "trust_remote_code": True}
    if device == "cuda":
        load_kwargs["device_map"] = "auto"

    tokenizer = load_tokenizer_like(str(model_dir))
    model = load_hf_text_model(str(model_dir), load_kwargs=load_kwargs)
    if device != "cuda":
        model = model.to(device)
    model.eval()

    # Re-install runtime hooks if present
    hooks_path = model_dir / "runtime_hooks.json"
    if hooks_path.exists():
        from clr_optimize.model_info import ModelInfo
        info = ModelInfo(model)
        hooks_cfg = json.loads(hooks_path.read_text())

        if hooks_cfg.get("kv_compression"):
            from clr_optimize.kv import install_kv_hooks
            kv_cfg = hooks_cfg["kv_compression"]
            install_kv_hooks(
                model, info, device,
                kv_bits=kv_cfg.get("bits", 4),
                seed=kv_cfg.get("seed", 42),
            )
            print(f"  Installed KV compression hooks ({kv_cfg.get('bits', 4)}-bit)")

        if hooks_cfg.get("mixed_mlp"):
            from clr_optimize.mlp import install_mixed_mlp_hooks
            mlp_cfg = hooks_cfg["mixed_mlp"]
            install_mixed_mlp_hooks(
                model, info,
                gate_neg_bits=mlp_cfg.get("gate_neg_bits", 4),
            )
            print(f"  Installed mixed MLP hooks ({mlp_cfg.get('gate_neg_bits', 4)}-bit gate-neg)")

    # Load metadata for informational display
    meta_path = model_dir / "clr_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        print(f"  Source: {meta.get('source_model', 'unknown')}")
        print(f"  Stages: {meta.get('stages_applied', 'unknown')}")

    return model, tokenizer


def serve_model(
    model_dir: str | Path,
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    device: str = "auto",
    dtype: str = "float16",
) -> None:
    """Start a minimal FastAPI server with an OpenAI-compatible completions endpoint.

    Requires ``pip install clr-optimize[serve]``.
    """
    try:
        from fastapi import FastAPI
        from fastapi.responses import JSONResponse
        import uvicorn
    except ImportError:
        raise ImportError(
            "Serve dependencies not installed. Run: pip install clr-optimize[serve]"
        )

    model, tokenizer = load_optimized(model_dir, device=device, dtype=dtype)
    actual_device = next(model.parameters()).device

    app = FastAPI(title="CLR-Optimized Model Server")

    @app.post("/v1/completions")
    async def completions(request: dict):
        prompt = request.get("prompt", "")
        max_tokens = request.get("max_tokens", 128)
        temperature = request.get("temperature", 1.0)

        inputs = tokenizer(prompt, return_tensors="pt").to(actual_device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=max(temperature, 0.01),
                do_sample=temperature > 0,
            )
        text = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True)

        return JSONResponse({
            "choices": [{"text": text, "index": 0, "finish_reason": "length"}],
            "model": str(model_dir),
        })

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    print(f"\n  Serving on http://{host}:{port}")
    print(f"  POST /v1/completions  |  GET /health")
    uvicorn.run(app, host=host, port=port)
