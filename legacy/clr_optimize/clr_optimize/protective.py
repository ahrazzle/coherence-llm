"""Knowledge-protective KL anchor for CLR recovery (TARGETED-CLR).

See docs/analysis/TARGETED_CLR_DESIGN_2026-07-18.md.

The CLR-a9 repair settles couplings under generic self-distilled text and never
sees long-tail knowledge, so the naming/knowledge subspace drifts freely
(the "Kuramoto-Strogache" confabulation). This module builds a distributional
anchor to the *undamaged base*: before compression, the base model greedily
answers a long-tail knowledge corpus and we cache its top-k next-token
distribution over (prompt+answer); during recovery we add

    lambda * KL( base_topk || repaired )   averaged over answer positions

to the recovery loss. The KL gradient accumulates into the same param.grad the
Shannon-weighted update reads, so the machinery is untouched — only the scalar
loss gains a second term.
"""
from __future__ import annotations

import functools
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


PROTECTIVE_CACHE_SCHEMA = "protective-cache-v2"
PROMPT_HASH_SPEC = "sha256:utf8-exact-v1"
CACHE_HASH_SPEC = "sha256:canonical-metadata+tensors-v1"


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _stable_identity_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_stable_identity_value(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _stable_identity_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    return str(value)


def protective_model_identity(model: nn.Module) -> dict[str, Any]:
    """Cryptographically bind a cache to topology, revision, and all weights."""

    model = getattr(model, "_orig_mod", model)
    config = getattr(model, "config", None)
    config_fields = (
        "_name_or_path",
        "model_type",
        "architectures",
        "_commit_hash",
        "revision",
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "intermediate_size",
        "torch_dtype",
    )
    selected_config = {
        field: _stable_identity_value(getattr(config, field))
        for field in config_fields
        if config is not None and getattr(config, field, None) is not None
    }
    if config is not None and callable(getattr(config, "to_dict", None)):
        full_config = _stable_identity_value(config.to_dict())
    elif config is not None:
        full_config = _stable_identity_value(vars(config))
    else:
        full_config = None

    named_parameters = list(model.named_parameters())
    named_buffers = list(model.named_buffers())
    schema_hasher = hashlib.sha256()
    total_parameters = 0
    for name, parameter in named_parameters:
        total_parameters += int(parameter.numel())
        schema_hasher.update(
            _canonical_json(
                {
                    "name": name,
                    "shape": list(parameter.shape),
                    "dtype": str(parameter.dtype),
                }
            )
        )

    weight_hasher = hashlib.sha256()
    chunk_bytes = 16 * 1024 * 1024
    for name, parameter in named_parameters:
        if parameter.device.type == "meta":
            raise ValueError(
                "cannot establish exact model identity while parameters "
                f"remain on the meta device ({name})"
            )
        weight_hasher.update(name.encode("utf-8"))
        byte_view = (
            parameter.detach()
            .contiguous()
            .view(torch.uint8)
            .reshape(-1)
        )
        for start in range(0, byte_view.numel(), chunk_bytes):
            chunk = (
                byte_view[start:start + chunk_bytes]
                .to(device="cpu")
                .contiguous()
                .numpy()
            )
            weight_hasher.update(memoryview(chunk))

    buffer_schema_hasher = hashlib.sha256()
    buffer_hasher = hashlib.sha256()
    for name, buffer in named_buffers:
        buffer_schema_hasher.update(
            _canonical_json(
                {
                    "name": name,
                    "shape": list(buffer.shape),
                    "dtype": str(buffer.dtype),
                }
            )
        )
        if buffer.device.type == "meta":
            raise ValueError(
                "cannot establish exact model identity while buffers remain "
                f"on the meta device ({name})"
            )
        buffer_hasher.update(name.encode("utf-8"))
        byte_view = (
            buffer.detach()
            .contiguous()
            .view(torch.uint8)
            .reshape(-1)
        )
        for start in range(0, byte_view.numel(), chunk_bytes):
            chunk = (
                byte_view[start:start + chunk_bytes]
                .to(device="cpu")
                .contiguous()
                .numpy()
            )
            buffer_hasher.update(memoryview(chunk))

    return {
        "class": f"{type(model).__module__}.{type(model).__qualname__}",
        "config": selected_config,
        "config_hash_spec": "sha256:canonical-full-config-v1",
        "config_sha256": hashlib.sha256(
            _canonical_json(full_config)
        ).hexdigest(),
        "parameter_count": total_parameters,
        "parameter_schema_sha256": schema_hasher.hexdigest(),
        "weight_hash_spec": "sha256:all-named-parameter-bytes-v1",
        "weight_sha256": weight_hasher.hexdigest(),
        "buffer_schema_sha256": buffer_schema_hasher.hexdigest(),
        "buffer_hash_spec": "sha256:all-named-buffer-bytes-v1",
        "buffer_sha256": buffer_hasher.hexdigest(),
    }


def protective_tokenizer_identity(tokenizer) -> dict[str, Any]:
    """Bind token IDs and chat rendering to one tokenizer revision."""

    init_kwargs = getattr(tokenizer, "init_kwargs", {}) or {}
    chat_template = getattr(tokenizer, "chat_template", None)
    try:
        tokenizer_length = int(len(tokenizer))
    except Exception:
        tokenizer_length = None

    vocab_hasher = hashlib.sha256()
    vocab = None
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        try:
            vocab = get_vocab()
        except Exception:
            vocab = None
    if isinstance(vocab, dict):
        for token, token_id in sorted(
            vocab.items(),
            key=lambda pair: (int(pair[1]), str(pair[0])),
        ):
            vocab_hasher.update(
                _canonical_json([str(token), int(token_id)])
            )

    backend_sha256 = None
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and callable(getattr(backend, "to_str", None)):
        try:
            backend_serialized = backend.to_str()
            backend_sha256 = hashlib.sha256(
                backend_serialized.encode("utf-8")
            ).hexdigest()
        except Exception:
            backend_sha256 = None

    added_tokens = {}
    for token_id, token in (
        getattr(tokenizer, "added_tokens_decoder", {}) or {}
    ).items():
        added_tokens[str(token_id)] = {
            field: _stable_identity_value(getattr(token, field, None))
            for field in (
                "content",
                "single_word",
                "lstrip",
                "rstrip",
                "normalized",
                "special",
            )
        }
    behavior_attributes = {
        name: _stable_identity_value(getattr(tokenizer, name, None))
        for name in (
            "padding_side",
            "truncation_side",
            "model_max_length",
            "clean_up_tokenization_spaces",
            "split_special_tokens",
            "add_bos_token",
            "add_eos_token",
            "add_prefix_space",
            "do_lower_case",
            "strip_accents",
            "tokenize_chinese_chars",
            "do_basic_tokenize",
            "legacy",
            "spaces_between_special_tokens",
            "use_default_system_prompt",
        )
    }
    behavior_config = {
        "init_kwargs": _stable_identity_value(init_kwargs),
        **behavior_attributes,
        "added_tokens": added_tokens,
    }
    # ``init_kwargs`` binds useful provenance, but Hugging Face rewrites file
    # paths and may materialize equivalent AddedToken objects after
    # save_pretrained()/from_pretrained().  Keep that strict receipt above and
    # also expose a location-independent digest for semantic comparisons
    # between the frozen calibration tokenizer and its staged checkpoint copy.
    semantic_behavior_config = {
        **behavior_attributes,
        "added_tokens": added_tokens,
    }

    return {
        "class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
        "name_or_path": _stable_identity_value(
            getattr(tokenizer, "name_or_path", None)
            or init_kwargs.get("name_or_path")
        ),
        "revision": _stable_identity_value(
            init_kwargs.get("revision")
            or init_kwargs.get("_commit_hash")
        ),
        "vocab_size": _stable_identity_value(
            getattr(tokenizer, "vocab_size", None)
        ),
        "length": tokenizer_length,
        "special_token_ids": {
            name: _stable_identity_value(getattr(tokenizer, name, None))
            for name in (
                "bos_token_id",
                "eos_token_id",
                "pad_token_id",
                "unk_token_id",
            )
        },
        "chat_template_sha256": (
            hashlib.sha256(
                _canonical_json(_stable_identity_value(chat_template))
            ).hexdigest()
            if chat_template else None
        ),
        "vocab_sha256": (
            vocab_hasher.hexdigest()
            if isinstance(vocab, dict) else None
        ),
        "backend_hash_spec": "sha256:tokenizers-backend-json-v1",
        "backend_sha256": backend_sha256,
        "behavior_config_hash_spec": (
            "sha256:canonical-tokenizer-behavior-config-v1"
        ),
        "behavior_config_sha256": hashlib.sha256(
            _canonical_json(behavior_config)
        ).hexdigest(),
        "semantic_behavior_hash_spec": (
            "sha256:canonical-location-independent-tokenizer-behavior-v1"
        ),
        "semantic_behavior_sha256": hashlib.sha256(
            _canonical_json(semantic_behavior_config)
        ).hexdigest(),
    }


def tokenizer_semantic_identity(
    identity: dict[str, Any],
) -> dict[str, Any]:
    """Project a tokenizer receipt onto path-independent runtime semantics."""

    return {
        key: identity.get(key)
        for key in (
            "class",
            "vocab_size",
            "length",
            "special_token_ids",
            "chat_template_sha256",
            "vocab_sha256",
            "backend_hash_spec",
            "backend_sha256",
            "semantic_behavior_hash_spec",
            "semantic_behavior_sha256",
        )
    }


def protective_cache_content_sha256(cache: dict) -> str:
    """Hash all cache semantics and every tensor byte."""

    hasher = hashlib.sha256()
    metadata = {
        "schema_version": cache["schema_version"],
        "cache_hash_spec": cache["cache_hash_spec"],
        "prompt_hash_spec": cache["prompt_hash_spec"],
        "prompt_sha256": list(cache["prompt_sha256"]),
        "model_identity": cache["model_identity"],
        "tokenizer_identity": cache["tokenizer_identity"],
        "generation": cache["generation"],
        "topk": int(cache["topk"]),
    }
    hasher.update(_canonical_json(metadata))
    for key in ("input_ids", "attn", "base_lp", "base_idx"):
        tensor = cache[key].detach().cpu().contiguous()
        hasher.update(key.encode("ascii"))
        hasher.update(_canonical_json({
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
        }))
        hasher.update(tensor.numpy().tobytes())
    return hasher.hexdigest()


def validate_protective_cache(
    cache: dict,
    *,
    model: nn.Module | None = None,
    tokenizer=None,
    expected_model_identity: dict[str, Any] | None = None,
    expected_tokenizer_identity: dict[str, Any] | None = None,
    expected_gen_tokens: int | None = None,
    expected_topk: int | None = None,
) -> dict[str, Any]:
    """Fail closed on stale, malformed, tampered, or wrong-model caches."""

    if not isinstance(cache, dict):
        raise ValueError("protective cache must be a dictionary")
    if cache.get("schema_version") != PROTECTIVE_CACHE_SCHEMA:
        raise ValueError(
            "protective cache schema is missing or obsolete; rebuild it"
        )
    if cache.get("cache_hash_spec") != CACHE_HASH_SPEC:
        raise ValueError("protective cache uses an unknown content-hash spec")
    if cache.get("prompt_hash_spec") != PROMPT_HASH_SPEC:
        raise ValueError("protective cache prompt provenance is unverifiable")

    tensor_specs = {
        "input_ids": (2, torch.long),
        "attn": (2, torch.bool),
        "base_lp": (3, torch.float16),
        "base_idx": (3, torch.int32),
    }
    for key, (rank, dtype) in tensor_specs.items():
        value = cache.get(key)
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"protective cache {key!r} is not a tensor")
        if value.dim() != rank or value.dtype != dtype:
            raise ValueError(
                f"protective cache {key!r} must be rank {rank} {dtype}, "
                f"got rank {value.dim()} {value.dtype}"
            )

    input_ids = cache["input_ids"]
    attn = cache["attn"]
    base_lp = cache["base_lp"]
    base_idx = cache["base_idx"]
    if input_ids.shape != attn.shape:
        raise ValueError("protective cache input_ids/attn shapes disagree")
    topk = int(cache.get("topk", 0))
    expected_3d = (*input_ids.shape, topk)
    if topk <= 0 or tuple(base_lp.shape) != expected_3d:
        raise ValueError("protective cache base_lp shape/topk disagree")
    if tuple(base_idx.shape) != expected_3d:
        raise ValueError("protective cache base_idx shape/topk disagree")
    if input_ids.shape[0] <= 0 or input_ids.shape[1] <= 0:
        raise ValueError("protective cache cannot be empty")
    if not bool(attn.any(dim=1).all()):
        raise ValueError(
            "every protective cache row must score at least one answer position"
        )
    if not bool(torch.isfinite(base_lp).all()):
        raise ValueError("protective cache contains non-finite base log-probs")
    if bool((base_idx < 0).any()):
        raise ValueError("protective cache contains a negative vocabulary index")

    hashes = cache.get("prompt_sha256")
    if not isinstance(hashes, (list, tuple)):
        raise ValueError("protective cache has no exact prompt hashes")
    if len(hashes) != input_ids.shape[0]:
        raise ValueError(
            "protective cache prompt count does not match tensor rows"
        )
    normalized_hashes = []
    for value in hashes:
        digest = str(value).lower()
        if len(digest) != 64:
            raise ValueError("protective cache contains a malformed prompt hash")
        try:
            int(digest, 16)
        except ValueError as exc:
            raise ValueError(
                "protective cache contains a non-hex prompt hash"
            ) from exc
        normalized_hashes.append(digest)

    generation = cache.get("generation")
    if not isinstance(generation, dict):
        raise ValueError("protective cache has no generation manifest")
    if int(generation.get("topk", -1)) != topk:
        raise ValueError("protective cache generation/topk metadata disagree")
    if generation.get("do_sample") is not False:
        raise ValueError("protective cache must be generated greedily")
    if (
        expected_gen_tokens is not None
        and int(generation.get("gen_tokens", -1)) != int(expected_gen_tokens)
    ):
        raise ValueError("protective cache generation length is not requested")
    if expected_topk is not None and topk != int(expected_topk):
        raise ValueError("protective cache top-k is not the requested value")

    stored_model_identity = cache.get("model_identity")
    stored_tokenizer_identity = cache.get("tokenizer_identity")
    if not isinstance(stored_model_identity, dict):
        raise ValueError("protective cache has no model identity")
    if not isinstance(stored_tokenizer_identity, dict):
        raise ValueError("protective cache has no tokenizer identity")
    if model is not None or expected_model_identity is not None:
        current = (
            protective_model_identity(model)
            if expected_model_identity is None
            else expected_model_identity
        )
        if current != stored_model_identity:
            raise ValueError(
                "protective cache belongs to a different model or weight state"
            )
    if tokenizer is not None or expected_tokenizer_identity is not None:
        current = (
            protective_tokenizer_identity(tokenizer)
            if expected_tokenizer_identity is None
            else expected_tokenizer_identity
        )
        if current != stored_tokenizer_identity:
            raise ValueError(
                "protective cache belongs to a different tokenizer/template"
            )

    expected_digest = str(cache.get("content_sha256", "")).lower()
    actual_digest = protective_cache_content_sha256(cache)
    if expected_digest != actual_digest:
        raise ValueError(
            "protective cache content digest mismatch; cache was altered "
            "or corrupted"
        )
    return {
        "prompt_sha256": normalized_hashes,
        "content_sha256": actual_digest,
        "model_identity": stored_model_identity,
        "tokenizer_identity": stored_tokenizer_identity,
        "generation": generation,
    }


def _preserve_model_mode(function):
    @functools.wraps(function)
    def wrapped(model: nn.Module, *args, **kwargs):
        was_training = model.training
        try:
            return function(model, *args, **kwargs)
        finally:
            model.train(was_training)

    return wrapped


def load_protective_prompts(path: str | Path) -> list[str]:
    prompts: list[str] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            prompts.append(obj["prompt"])
    return prompts


def _forward_kwargs(model: nn.Module, ids: torch.Tensor) -> dict:
    """Gemma 4 multimodal needs mm_token_type_ids=zeros on text-only input."""
    kw = {"input_ids": ids}
    if "Gemma4ForConditionalGeneration" in type(model).__name__:
        kw["mm_token_type_ids"] = torch.zeros_like(ids)
    return kw


def _render_chat(
    tokenizer,
    prompt: str,
    device,
) -> tuple[torch.Tensor, str]:
    chat_template = getattr(tokenizer, "chat_template", None)
    apply_template = getattr(tokenizer, "apply_chat_template", None)
    if chat_template:
        if not callable(apply_template):
            raise RuntimeError(
                "tokenizer declares a chat template but cannot render it"
            )
        msgs = [{"role": "user", "content": prompt}]
        try:
            enc = apply_template(
                msgs,
                return_tensors="pt",
                add_generation_prompt=True,
            )
            ids = enc.input_ids if hasattr(enc, "input_ids") else enc
        except Exception as exc:
            raise RuntimeError(
                "tokenizer declares a chat template, but protective prompt "
                "rendering failed"
            ) from exc
        rendering = "chat-template-v1"
    else:
        enc = tokenizer(prompt, return_tensors="pt")
        ids = (
            enc.input_ids
            if hasattr(enc, "input_ids")
            else enc["input_ids"]
        )
        rendering = "raw-tokenizer-fallback-v1"
    return ids.to(device), rendering


@torch.no_grad()
@_preserve_model_mode
def build_protective_cache(
    model: nn.Module,
    tokenizer,
    prompts: list[str],
    *,
    device,
    gen_tokens: int = 24,
    topk: int = 64,
    max_len: int = 160,
    declared_model_identity: dict[str, Any] | None = None,
    declared_tokenizer_identity: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict:
    """Cache the UNCOMPRESSED base's top-k next-token distribution over
    (prompt + base's own greedy answer) for each protective prompt.

    Must be called while ``model`` is still the uncompressed base.

    Returns a dict of CPU tensors:
      input_ids [P, Lmax] long, attn [P, Lmax] bool (answer-region mask),
      base_lp   [P, Lmax, K] float16 (base log-probs at top-k),
      base_idx  [P, Lmax, K] int32   (top-k vocab indices),
      topk int, prompt_sha256 list[str].
    """
    if not prompts:
        raise ValueError("protective cache requires at least one prompt")
    if gen_tokens <= 0 or topk <= 0 or max_len <= 0:
        raise ValueError("gen_tokens, topk, and max_len must be positive")
    model.eval()
    eos = tokenizer.eos_token_id
    pad = getattr(tokenizer, "pad_token_id", None)
    pad_id = pad if pad is not None else (eos if eos is not None else 0)

    seqs: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    lps: list[torch.Tensor] = []
    idxs: list[torch.Tensor] = []
    renderings: list[str] = []

    for i, prompt in enumerate(prompts):
        ids, rendering = _render_chat(tokenizer, prompt, device)
        renderings.append(rendering)
        prompt_len = ids.shape[1]
        gen = model.generate(
            **_forward_kwargs(model, ids),
            max_new_tokens=gen_tokens, do_sample=False, pad_token_id=pad_id,
        )
        full = gen[0]
        if full.shape[0] > max_len:
            full = full[:max_len]
        if full.shape[0] <= prompt_len:
            raise ValueError(
                "protective generation contains no retained answer token; "
                "increase max_len or inspect generation"
            )
        full = full.unsqueeze(0)
        out = model(**_forward_kwargs(model, full))
        logits = out.logits[0].float()          # [L, V]
        lp = F.log_softmax(logits, dim=-1)
        vlp, vidx = lp.topk(topk, dim=-1)         # [L, K]
        L = full.shape[1]
        # Mask: anchor on the ANSWER region (positions predicting answer tokens).
        # Position t predicts token t+1, so the answer's next-token distributions
        # live at positions >= prompt_len-1. Clamp to valid range.
        m = torch.zeros(L, dtype=torch.bool)
        start = max(0, min(prompt_len - 1, L - 1))
        m[start:] = True
        seqs.append(full[0].cpu())
        masks.append(m)
        lps.append(vlp.half().cpu())
        idxs.append(vidx.int().cpu())
        if verbose and (i % 25 == 0 or i == len(prompts) - 1):
            print(f"    protective cache {i + 1}/{len(prompts)} "
                  f"(prompt_len={prompt_len}, L={L})", flush=True)

    Lmax = max(s.shape[0] for s in seqs)
    P = len(seqs)
    input_ids = torch.full((P, Lmax), pad_id, dtype=torch.long)
    attn = torch.zeros((P, Lmax), dtype=torch.bool)
    base_lp = torch.zeros((P, Lmax, topk), dtype=torch.float16)
    base_idx = torch.zeros((P, Lmax, topk), dtype=torch.int32)
    for p in range(P):
        L = seqs[p].shape[0]
        input_ids[p, :L] = seqs[p]
        attn[p, :L] = masks[p]
        base_lp[p, :L] = lps[p]
        base_idx[p, :L] = idxs[p]

    cache = {
        "schema_version": PROTECTIVE_CACHE_SCHEMA,
        "cache_hash_spec": CACHE_HASH_SPEC,
        "input_ids": input_ids, "attn": attn,
        "base_lp": base_lp, "base_idx": base_idx, "topk": int(topk),
        "prompt_hash_spec": PROMPT_HASH_SPEC,
        "prompt_sha256": [
            hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            for prompt in prompts
        ],
        "model_identity": (
            protective_model_identity(model)
            if declared_model_identity is None
            else dict(declared_model_identity)
        ),
        "tokenizer_identity": (
            protective_tokenizer_identity(tokenizer)
            if declared_tokenizer_identity is None
            else dict(declared_tokenizer_identity)
        ),
        "generation": {
            "gen_tokens": int(gen_tokens),
            "topk": int(topk),
            "max_len": int(max_len),
            "do_sample": False,
            "pad_token_id": int(pad_id),
            "eos_token_id": (
                int(eos) if eos is not None else None
            ),
            "rendering_by_prompt": renderings,
        },
    }
    cache["content_sha256"] = protective_cache_content_sha256(cache)
    validate_protective_cache(cache)
    return cache


def save_protective_cache(cache: dict, path: str | Path) -> None:
    validate_protective_cache(cache)
    torch.save(cache, str(path))


def load_protective_cache(path: str | Path) -> dict:
    cache = torch.load(
        str(path),
        map_location="cpu",
        weights_only=True,
    )
    validate_protective_cache(cache)
    return cache


def _coarse_topk_other_kl(
    base_lp: torch.Tensor,
    repaired_lp: torch.Tensor,
    base_idx: torch.Tensor,
) -> torch.Tensor:
    """KL on the base top-K tokens plus one complement-mass bucket."""

    rep_topk = torch.gather(repaired_lp, -1, base_idx)
    tiny = torch.finfo(torch.float32).tiny
    base_top_p = base_lp.exp()
    base_other = (1.0 - base_top_p.sum(-1, keepdim=True)).clamp(min=tiny)
    base_p = torch.cat((base_top_p, base_other), dim=-1)
    base_p = base_p / base_p.sum(-1, keepdim=True).clamp(min=tiny)

    rep_top_p = rep_topk.exp()
    rep_other = (1.0 - rep_top_p.sum(-1, keepdim=True)).clamp(min=tiny)
    rep_p = torch.cat((rep_top_p, rep_other), dim=-1)
    rep_p = rep_p / rep_p.sum(-1, keepdim=True).clamp(min=tiny)
    return (
        base_p
        * (
            base_p.clamp(min=tiny).log()
            - rep_p.clamp(min=tiny).log()
        )
    ).sum(-1)


def protective_kl_backward(
    model: nn.Module,
    cache: dict,
    lambda_: float,
    *,
    device,
    rng: random.Random,
    micro_batch: int = 2,
) -> float:
    """Forward a protective micro-batch through the (compressed, being-repaired)
    model, compute sparse KL(base_topk || repaired) over the answer positions,
    scale by lambda, and backward — accumulating into the existing param.grad.

    Returns the (unscaled) KL scalar for logging.
    """
    P = cache["input_ids"].shape[0]
    b = min(micro_batch, P)
    sel = rng.sample(range(P), b)

    # Input goes on the model's first (embedding) device; the KL tensors must
    # live on the LOGITS device — under device_map="auto" the lm_head shard may
    # differ from cuda:0, so bind to out.logits.device after the forward.
    ids = cache["input_ids"][sel].to(device)
    out = model(**_forward_kwargs(model, ids))
    ldev = out.logits.device
    attn = cache["attn"][sel].to(ldev).float()            # [b, L]
    base_lp = cache["base_lp"][sel].to(ldev).float()      # [b, L, K]
    base_idx = cache["base_idx"][sel].to(ldev).long()     # [b, L, K]

    rep_lp = F.log_softmax(out.logits.float(), dim=-1)     # [b, L, V]
    # Preserve absolute top-K mass with an explicit OTHER bucket. Independently
    # renormalizing repaired top-K logits makes the anchor blind when a new
    # wrong token outside the base support takes almost all probability mass:
    # every gathered log-prob shifts together and the renormalization cancels
    # that shift. K+OTHER is a proper coarse-graining of the full vocabulary
    # and therefore sees that confabulation mode.
    kl = _coarse_topk_other_kl(base_lp, rep_lp, base_idx) # [b, L]
    kl = kl * attn
    denom = attn.sum().clamp(min=1.0)
    kl_loss = kl.sum() / denom

    (lambda_ * kl_loss).backward()
    return float(kl_loss.detach())
