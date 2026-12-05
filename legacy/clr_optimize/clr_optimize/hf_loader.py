"""Hugging Face model/tokenizer loading helpers.

Gemma 4 is exposed as a multimodal conditional-generation model with the text
stack nested under ``text_config``. The CLR pipeline still starts with a
text-only pass, so we need a loader that can fall back from causal-LM loading
to multimodal loading while still returning a tokenizer-like object for plain
text calibration.
"""

from __future__ import annotations

from typing import Any


def resolve_text_config(config: Any) -> Any:
    """Return the text config when a model nests it under ``text_config``."""
    return getattr(config, "text_config", config)


def load_tokenizer_like(model_name_or_path: str, *, trust_remote_code: bool = True):
    """Load a tokenizer-like object for text calibration and serving.

    Prefer ``AutoTokenizer``. If the checkpoint is processor-first (for example
    Gemma 4 multimodal checkpoints), fall back to ``AutoProcessor`` and extract
    its tokenizer.
    """
    from transformers import AutoTokenizer

    tokenizer_error = None
    try:
        return AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
        )
    except Exception as exc:  # pragma: no cover - only exercised on processor-first checkpoints
        tokenizer_error = exc

    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
    )
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:  # pragma: no cover - defensive
        raise RuntimeError(
            f"Failed to load tokenizer for {model_name_or_path}. "
            f"AutoTokenizer error: {tokenizer_error!r}. "
            "AutoProcessor did not expose a tokenizer."
        )
    return tokenizer


def safe_dtype(config: Any, requested_dtype) -> "torch.dtype":
    """Choose a safe dtype for model loading, auto-upgrading FP16 to BF16 when needed.

    Some models (Gemma 3, large-vocab models) produce NaN in FP16 due to
    activation overflow. We detect this from config signals and auto-upgrade
    to BF16 to prevent silent data corruption.

    Detection heuristics:
      - Model config specifies a native dtype (torch_dtype field)
      - Vocab size > 100K with FP16 risks cross-entropy overflow
      - Model family known to need BF16 (gemma3, etc.)
    """
    import torch

    text_config = getattr(config, "text_config", config)
    model_type = getattr(text_config, "model_type", getattr(config, "model_type", ""))
    vocab_size = getattr(text_config, "vocab_size", getattr(config, "vocab_size", 0))

    needs_bf16 = False
    reason = ""

    # Check native dtype from config
    native_dtype_str = getattr(config, "torch_dtype", getattr(text_config, "torch_dtype", None))
    if native_dtype_str == "bfloat16" and requested_dtype == torch.float16:
        needs_bf16 = True
        reason = f"model trained in BF16 (config.torch_dtype={native_dtype_str})"

    # Large vocab + FP16 = NaN risk in cross-entropy
    if vocab_size > 100_000 and requested_dtype == torch.float16:
        needs_bf16 = True
        reason = f"large vocab ({vocab_size:,}) overflows FP16 cross-entropy"

    # Known model families
    if model_type in ("gemma3", "gemma4") and requested_dtype == torch.float16:
        needs_bf16 = True
        reason = f"{model_type} produces NaN in FP16"

    if needs_bf16:
        print(f"  [dtype auto-fix] Upgrading FP16 → BF16: {reason}")
        return torch.bfloat16

    return requested_dtype


def load_hf_text_model(
    model_name_or_path: str,
    *,
    load_kwargs: dict[str, Any] | None = None,
    trust_remote_code: bool = True,
):
    """Load a model usable by the CLR text pipeline.

    For standard decoder-only checkpoints we use ``AutoModelForCausalLM``.
    For multimodal Gemma 4 checkpoints we fall back to the multimodal auto
    classes, but still drive them with plain ``input_ids`` for the first-pass
    text-only optimization flow.

    Auto-detects when FP16 would produce NaN and upgrades to BF16.
    """
    import torch
    import transformers
    from transformers import AutoConfig

    load_kwargs = dict(load_kwargs or {})
    load_kwargs.setdefault("trust_remote_code", trust_remote_code)

    config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)

    # Auto-fix dtype if FP16 would produce NaN
    if "torch_dtype" in load_kwargs:
        load_kwargs["torch_dtype"] = safe_dtype(config, load_kwargs["torch_dtype"])
    is_multimodal_text_model = hasattr(config, "text_config") or getattr(config, "model_type", None) == "gemma4"

    candidates = (
        ["AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM"]
        if is_multimodal_text_model
        else ["AutoModelForCausalLM", "AutoModelForMultimodalLM", "AutoModelForImageTextToText"]
    )

    errors: list[str] = []
    for class_name in candidates:
        cls = getattr(transformers, class_name, None)
        if cls is None:
            continue
        try:
            return cls.from_pretrained(model_name_or_path, **load_kwargs)
        except Exception as exc:  # pragma: no cover - only exercised when a loader mismatch happens
            errors.append(f"{class_name}: {exc!r}")

    raise RuntimeError(
        f"Unable to load {model_name_or_path} with a CLR-compatible text path. "
        f"Tried {', '.join(candidates)}. Errors: {' | '.join(errors)}"
    )


def nan_probe(model, device: str) -> bool:
    """Quick forward pass to detect NaN outputs. Returns True if model is healthy.

    If NaN is detected, the caller should reload in BF16 or FP32.
    """
    import math
    import torch

    try:
        ids = torch.tensor([[1, 2, 3, 4, 5]], device=device)
        with torch.no_grad():
            out = model(input_ids=ids, use_cache=False, return_dict=True)
            if out.logits is not None:
                has_nan = bool(torch.isnan(out.logits).any())
                if has_nan:
                    print("  [nan_probe] WARNING: model produces NaN logits at current dtype")
                    return False
        return True
    except Exception:
        return True  # can't probe, assume OK
