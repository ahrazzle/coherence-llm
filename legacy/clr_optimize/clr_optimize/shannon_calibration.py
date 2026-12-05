"""Deterministic calibration and causal diagnostics for Shannon recovery.

This module is deliberately isolated from ``calibration.py`` and
``shannon_recovery.py``.  It addresses two failure modes found in the
Gemma-4 v12 / targeted-CLR lineage without silently changing the shipping
pipeline:

1. ``generate_self_distillation_corpus(seed=...)`` only seeds prompt order.
   Sampling in ``model.generate`` uses the ambient Torch RNG, so unrelated
   forwards and nominally identical builds can produce different recovery
   objectives.
2. Shannon recovery projects every recovery gradient through a rank-64
   activation basis captured from two calibration batches.  A protective
   long-tail gradient can therefore be present before projection and be
   almost entirely removed afterwards.

The tools below provide:

* per-sample deterministic generation, independent of ambient RNG history;
* content-addressed calibration manifests;
* deterministic activation-manifold k-center selection;
* deterministic sentinel/held-out knowledge splits;
* teacher-forced held-out gates that are never consumed by repair;
* exact gradient retained-energy and basis-stability diagnostics;
* an experimental protected-residual composition rule that preserves a
  bounded off-basis protective gradient instead of amputating it.

Nothing here mutates a model unless the caller explicitly applies a returned
gradient.  The intended first use is a preregistered diagnostic.  Integration
into ``shannon_recovery`` should happen only after the retained-energy gates
have been measured on a pinned compressed checkpoint.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import random
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


SCHEMA_VERSION = "shannon-calibration-v2"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def derive_sample_seed(seed: int, sample_index: int, prompt: str) -> int:
    """Derive a stable, order-addressed 63-bit Torch seed.

    A sample's RNG stream depends only on the declared build seed, its
    manifest index, and its prompt.  It does not depend on any prior forward
    pass, protective-cache build, failed generation, or process-global RNG
    history.
    """

    payload = _canonical_json(
        {"seed": int(seed), "sample_index": int(sample_index), "prompt": prompt}
    )
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


@contextlib.contextmanager
def isolated_rng(seed: int, *, strict: bool = False):
    """Seed Python/NumPy/Torch inside a state-restoring context.

    ``strict=False`` is the practical default for large-model generation:
    sampling becomes reproducible while unsupported deterministic GPU kernels
    are not forcibly rejected.  The generated corpus hash remains the final
    authority.  ``strict=True`` additionally asks Torch for deterministic
    algorithms and is useful for small-model repeatability checks.
    """

    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = None
    if torch.cuda.is_available():
        try:
            cuda_states = torch.cuda.get_rng_state_all()
        except Exception:
            cuda_states = None
    mps_state = None
    if hasattr(torch, "mps") and hasattr(torch.mps, "get_rng_state"):
        try:
            mps_state = torch.mps.get_rng_state()
        except Exception:
            mps_state = None
    deterministic_before = torch.are_deterministic_algorithms_enabled()
    warn_only_before = (
        torch.is_deterministic_algorithms_warn_only_enabled()
        if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled")
        else False
    )

    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        try:
            torch.mps.manual_seed(int(seed))
        except Exception:
            pass
    if strict:
        torch.use_deterministic_algorithms(True)

    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            try:
                torch.cuda.set_rng_state_all(cuda_states)
            except Exception:
                pass
        if mps_state is not None and hasattr(torch.mps, "set_rng_state"):
            try:
                torch.mps.set_rng_state(mps_state)
            except Exception:
                pass
        torch.use_deterministic_algorithms(
            deterministic_before,
            warn_only=warn_only_before,
        )


def _first_input_device(model: nn.Module) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def _needs_mm_token_type_ids(model: nn.Module) -> bool:
    base = (
        model.get_base_model()
        if hasattr(model, "get_base_model")
        else model
    )
    return "Gemma4ForConditionalGeneration" in type(base).__name__


def _render_prompt(tokenizer, prompt: str, device: torch.device) -> torch.Tensor:
    chat_template = getattr(tokenizer, "chat_template", None)
    apply_template = getattr(tokenizer, "apply_chat_template", None)
    if chat_template and callable(apply_template):
        try:
            encoded = apply_template(
                [{"role": "user", "content": prompt}],
                return_tensors="pt",
                add_generation_prompt=True,
            )
            ids = encoded.input_ids if hasattr(encoded, "input_ids") else encoded
        except Exception as exc:
            raise RuntimeError(
                "tokenizer declares a chat template, but rendering it failed; "
                "refusing to change calibration geometry"
            ) from exc
    else:
        encoded = tokenizer(prompt, return_tensors="pt")
        ids = (
            encoded.input_ids
            if hasattr(encoded, "input_ids")
            else encoded["input_ids"]
        )
    return ids.to(device)


@dataclass(frozen=True)
class GeneratedCalibrationSample:
    index: int
    prompt_index: int
    occurrence: int
    sample_seed: int
    prompt_sha256: str
    text_sha256: str
    token_count: int
    text: str = field(repr=False)

    def manifest_record(self, *, selected: bool) -> dict[str, Any]:
        record = asdict(self)
        record.pop("text")
        record["selected"] = bool(selected)
        return record


def _deterministic_prompt_schedule(
    prompts: Sequence[str],
    n_samples: int,
    seed: int,
) -> list[tuple[int, int, str]]:
    if not prompts:
        raise ValueError("prompts must not be empty")
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")

    scheduled: list[tuple[int, int, str]] = []
    occurrence = Counter()
    cycle = 0
    while len(scheduled) < n_samples:
        order = list(range(len(prompts)))
        random.Random(derive_sample_seed(seed, cycle, "prompt-schedule")).shuffle(order)
        for prompt_index in order:
            if len(scheduled) >= n_samples:
                break
            prompt = str(prompts[prompt_index])
            occ = occurrence[prompt_index]
            occurrence[prompt_index] += 1
            scheduled.append((prompt_index, occ, prompt))
        cycle += 1
    return scheduled


@torch.no_grad()
def generate_deterministic_candidates(
    model: nn.Module,
    tokenizer,
    prompts: Sequence[str],
    *,
    n_samples: int,
    seed: int,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.95,
    strict_determinism: bool = False,
    verbose: bool = False,
) -> list[GeneratedCalibrationSample]:
    """Generate a candidate calibration pool with an RNG stream per sample.

    Re-running this function with the same model weights, tokenizer, prompts,
    and arguments must produce the same ``text_sha256`` sequence.  A mismatch
    is surfaced by :func:`build_calibration_manifest`; it is never waved away
    as "same seed".
    """

    device = _first_input_device(model)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0

    schedule = _deterministic_prompt_schedule(prompts, n_samples, seed)
    was_training = model.training
    model.eval()
    samples: list[GeneratedCalibrationSample] = []

    try:
        for index, (prompt_index, occurrence, prompt) in enumerate(schedule):
            sample_seed = derive_sample_seed(seed, index, prompt)
            input_ids = _render_prompt(tokenizer, prompt, device)
            kwargs: dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "do_sample": bool(temperature > 0.0),
                "pad_token_id": int(pad_id),
                # Single prompts are unpadded, so the exact mask is all ones.
                # Passing it explicitly avoids the pad==eos ambiguity present
                # on GPT/Smol tokenizers.
                "attention_mask": torch.ones_like(input_ids),
            }
            if temperature > 0.0:
                kwargs["temperature"] = float(temperature)
                kwargs["top_p"] = float(top_p)
            if _needs_mm_token_type_ids(model):
                kwargs["mm_token_type_ids"] = torch.zeros_like(input_ids)

            # The per-sample context makes the result independent of all
            # preceding random consumers.
            with isolated_rng(sample_seed, strict=strict_determinism):
                generated = model.generate(input_ids, **kwargs)

            text = tokenizer.decode(generated[0], skip_special_tokens=False)
            samples.append(
                GeneratedCalibrationSample(
                    index=index,
                    prompt_index=prompt_index,
                    occurrence=occurrence,
                    sample_seed=sample_seed,
                    prompt_sha256=_sha256_bytes(prompt.encode("utf-8")),
                    text_sha256=_sha256_bytes(text.encode("utf-8")),
                    token_count=int(generated.shape[-1]),
                    text=text,
                )
            )
            if verbose and (
                (index + 1) % 10 == 0 or index + 1 == n_samples
            ):
                print(
                    f"  deterministic cal {index + 1}/{n_samples}",
                    flush=True,
                )
    finally:
        model.train(was_training)
    return samples


def _model_identity(model: nn.Module) -> dict[str, Any]:
    from clr_optimize.protective import protective_model_identity
    return protective_model_identity(model)


def build_calibration_manifest(
    model: nn.Module,
    samples: Sequence[GeneratedCalibrationSample],
    selected_indices: Sequence[int],
    *,
    seed: int,
    generation_config: Mapping[str, Any],
    selection: Mapping[str, Any],
    tokenizer=None,
    model_identity: Mapping[str, Any] | None = None,
    tokenizer_identity: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    selected = [int(i) for i in selected_indices]
    if len(set(selected)) != len(selected):
        raise ValueError("selected_indices contains duplicates")
    if any(i < 0 or i >= len(samples) for i in selected):
        raise IndexError("selected index outside candidate pool")

    corpus = "\n".join(samples[i].text for i in selected)
    selected_set = set(selected)
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "seed": int(seed),
        "model": dict(
            _model_identity(model)
            if model_identity is None else model_identity
        ),
        "tokenizer": (
            None
            if tokenizer is None and tokenizer_identity is None
            else dict(
                _tokenizer_identity(tokenizer)
                if tokenizer_identity is None else tokenizer_identity
            )
        ),
        "generation": dict(generation_config),
        "selection": {**dict(selection), "indices": selected},
        "candidate_count": len(samples),
        "selected_count": len(selected),
        "candidate_digest": _sha256_bytes(
            _canonical_json([sample.text_sha256 for sample in samples])
        ),
        "corpus_sha256": _sha256_bytes(corpus.encode("utf-8")),
        "samples": [
            sample.manifest_record(selected=sample.index in selected_set)
            for sample in samples
        ],
    }
    manifest["manifest_sha256"] = _sha256_bytes(
        _canonical_json({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    )
    return corpus, manifest


def bind_calibration_corpus_manifest(
    corpus: str,
    *,
    seed: int,
    model_identity: Mapping[str, Any],
    tokenizer_identity: Mapping[str, Any],
    source: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the round-trippable manifest for a corpus consumed by pipeline."""

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "seed": int(seed),
        "model": dict(model_identity),
        "tokenizer": dict(tokenizer_identity),
        "source": dict(source),
        "corpus_sha256": _sha256_bytes(corpus.encode("utf-8")),
    }
    manifest["manifest_sha256"] = _sha256_bytes(
        _canonical_json(manifest)
    )
    return manifest


def write_pinned_calibration(
    corpus: str,
    manifest: Mapping[str, Any],
    *,
    corpus_path: str | Path,
    manifest_path: str | Path,
) -> None:
    """Write the immutable build inputs expected by a reproducible run."""

    corpus_path = Path(corpus_path)
    manifest_path = Path(manifest_path)
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    corpus_path.write_text(corpus, encoding="utf-8")
    manifest_path.write_text(
        json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def verify_pinned_calibration(
    corpus_path: str | Path,
    manifest_path: str | Path,
    *,
    model: nn.Module | None = None,
    tokenizer=None,
    expected_model_identity: Mapping[str, Any] | None = None,
    expected_tokenizer_identity: Mapping[str, Any] | None = None,
    expected_generation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    corpus = Path(corpus_path).read_text(encoding="utf-8")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            "calibration manifest schema is missing or obsolete; "
            "regenerate the pinned calibration"
        )
    declared_manifest = manifest.get("manifest_sha256")
    observed_manifest = _sha256_bytes(
        _canonical_json(
            {
                key: value
                for key, value in manifest.items()
                if key != "manifest_sha256"
            }
        )
    )
    if not declared_manifest or declared_manifest != observed_manifest:
        raise ValueError(
            "calibration manifest hash mismatch: "
            f"expected {declared_manifest}, observed {observed_manifest}"
        )
    observed = _sha256_bytes(corpus.encode("utf-8"))
    expected = manifest.get("corpus_sha256")
    if observed != expected:
        raise ValueError(
            f"calibration corpus hash mismatch: expected {expected}, observed {observed}"
        )
    if model is not None or expected_model_identity is not None:
        current_model_identity = (
            _model_identity(model)
            if expected_model_identity is None
            else dict(expected_model_identity)
        )
        if manifest.get("model") != current_model_identity:
            raise ValueError(
                "calibration manifest belongs to a different model or "
                "weight state"
            )
    if tokenizer is not None or expected_tokenizer_identity is not None:
        expected_tokenizer = (
            _tokenizer_identity(tokenizer)
            if expected_tokenizer_identity is None
            else dict(expected_tokenizer_identity)
        )
        if manifest.get("tokenizer") != expected_tokenizer:
            raise ValueError(
                "calibration manifest belongs to a different "
                "tokenizer/template"
            )
    if expected_generation is not None:
        generation = manifest.get("generation")
        if not isinstance(generation, dict):
            raise ValueError("calibration manifest has no generation identity")
        mismatched = {
            key: (generation.get(key), value)
            for key, value in expected_generation.items()
            if generation.get(key) != value
        }
        if mismatched:
            raise ValueError(
                "calibration manifest generation settings do not match "
                f"the requested build: {mismatched}"
            )
    return manifest


def _tokenizer_identity(tokenizer) -> dict[str, Any]:
    from clr_optimize.protective import protective_tokenizer_identity
    return protective_tokenizer_identity(tokenizer)


def _decoder_layers(model: nn.Module):
    if (
        hasattr(model, "model")
        and hasattr(model.model, "language_model")
        and hasattr(model.model.language_model, "layers")
    ):
        return model.model.language_model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError(f"cannot locate decoder layers on {type(model).__name__}")


@torch.no_grad()
def capture_candidate_embeddings(
    model: nn.Module,
    tokenizer,
    samples: Sequence[GeneratedCalibrationSample],
    *,
    layer: int = -1,
    max_length: int = 512,
    verbose: bool = False,
) -> torch.Tensor:
    """Mean-pool one declared hidden layer for manifold-diverse selection.

    A hook captures only the requested layer, avoiding ``output_hidden_states``
    materialization across an entire 26B model.  Embeddings are L2-normalized
    and returned on CPU as ``[n_samples, d_model]``.
    """

    layers = _decoder_layers(model)
    layer_index = int(layer)
    if layer_index < 0:
        layer_index += len(layers)
    if not 0 <= layer_index < len(layers):
        raise IndexError(f"layer {layer} resolves outside 0..{len(layers) - 1}")

    device = _first_input_device(model)
    captured: list[torch.Tensor] = []

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(hidden.detach().float())

    handle = layers[layer_index].register_forward_hook(hook)
    was_training = model.training
    model.eval()
    embeddings: list[torch.Tensor] = []
    try:
        for index, sample in enumerate(samples):
            encoded = tokenizer(
                sample.text,
                return_tensors="pt",
                truncation=True,
                max_length=int(max_length),
            )
            input_ids = encoded.input_ids.to(device)
            attention_mask = getattr(encoded, "attention_mask", None)
            kwargs: dict[str, Any] = {"input_ids": input_ids}
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask.to(device)
            if _needs_mm_token_type_ids(model):
                kwargs["mm_token_type_ids"] = torch.zeros_like(input_ids)
            captured.clear()
            model(**kwargs)
            if not captured:
                raise RuntimeError(f"layer hook produced no activation for sample {index}")
            hidden = captured[-1]
            if attention_mask is None:
                pooled = hidden.mean(dim=1)
            else:
                mask = attention_mask.to(hidden.device, hidden.dtype).unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            embeddings.append(F.normalize(pooled[0], dim=0).cpu())
            if verbose and ((index + 1) % 10 == 0 or index + 1 == len(samples)):
                print(f"  manifold embedding {index + 1}/{len(samples)}", flush=True)
    finally:
        handle.remove()
        model.train(was_training)
    return torch.stack(embeddings, dim=0)


def _stable_argmax(values: torch.Tensor, keys: Sequence[str], seed: int) -> int:
    maximum = torch.max(values)
    candidates = torch.nonzero(
        torch.isclose(values, maximum, rtol=1e-7, atol=1e-9),
        as_tuple=False,
    ).flatten().tolist()
    return min(
        candidates,
        key=lambda i: _sha256_bytes(f"{seed}|{keys[i]}".encode("utf-8")),
    )


def farthest_first_kcenter(
    embeddings: torch.Tensor,
    k: int,
    *,
    seed: int,
    keys: Sequence[str] | None = None,
) -> list[int]:
    """Deterministic cosine k-center selection on the activation manifold."""

    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape [n, d]")
    n = embeddings.shape[0]
    if not 0 < k <= n:
        raise ValueError(f"k must be in 1..{n}")
    X = F.normalize(embeddings.detach().float().cpu(), dim=1)
    if keys is None:
        keys = [str(i) for i in range(n)]
    if len(keys) != n:
        raise ValueError("keys length must match embeddings")

    centroid = F.normalize(X.mean(dim=0), dim=0)
    first_distance = 1.0 - X @ centroid
    centers = [_stable_argmax(first_distance, keys, seed)]
    min_distance = 1.0 - X @ X[centers[0]]
    min_distance[centers[0]] = -1.0

    while len(centers) < k:
        nxt = _stable_argmax(min_distance, keys, seed)
        centers.append(nxt)
        distance = 1.0 - X @ X[nxt]
        min_distance = torch.minimum(min_distance, distance)
        min_distance[centers] = -1.0
    return centers


def selection_diagnostics(
    embeddings: torch.Tensor,
    selected_indices: Sequence[int],
) -> dict[str, float]:
    X = F.normalize(embeddings.detach().float().cpu(), dim=1)
    selected = torch.tensor(list(selected_indices), dtype=torch.long)
    if selected.numel() == 0:
        raise ValueError("selected_indices must not be empty")
    centers = X[selected]
    distance = 1.0 - X @ centers.t()
    nearest = distance.min(dim=1).values
    if len(selected_indices) > 1:
        pair = 1.0 - centers @ centers.t()
        tri = pair[torch.triu_indices(pair.shape[0], pair.shape[1], offset=1).unbind()]
        pair_mean = float(tri.mean())
        pair_min = float(tri.min())
    else:
        pair_mean = pair_min = 0.0
    return {
        "coverage_radius": float(nearest.max()),
        "coverage_mean_distance": float(nearest.mean()),
        "coverage_p95_distance": float(torch.quantile(nearest, 0.95)),
        "selected_pairwise_mean_distance": pair_mean,
        "selected_pairwise_min_distance": pair_min,
    }


@dataclass(frozen=True)
class KnowledgeExample:
    id: str
    prompt: str
    answer: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


def deterministic_knowledge_split(
    examples: Sequence[KnowledgeExample],
    *,
    seed: int,
    sentinel_fraction: float = 0.5,
) -> tuple[list[KnowledgeExample], list[KnowledgeExample]]:
    """Hash-split knowledge prompts into repair-visible and held-out sets."""

    if len(examples) < 2:
        raise ValueError(
            "knowledge split requires at least two examples so both the "
            "repair-visible and held-out sets are non-empty"
        )
    if not 0.0 < sentinel_fraction < 1.0:
        raise ValueError("sentinel_fraction must be between 0 and 1")
    ids = [example.id for example in examples]
    if len(set(ids)) != len(ids):
        raise ValueError("knowledge example ids must be unique")
    prompt_hashes = [
        _sha256_bytes(example.prompt.encode("utf-8"))
        for example in examples
    ]
    if len(set(prompt_hashes)) != len(prompt_hashes):
        raise ValueError(
            "knowledge example prompts must be unique by exact UTF-8 bytes"
        )
    ordered = sorted(
        examples,
        key=lambda example: _sha256_bytes(
            f"{seed}|{example.id}".encode("utf-8")
        ),
    )
    cut = max(1, min(len(ordered) - 1, round(len(ordered) * sentinel_fraction)))
    return ordered[:cut], ordered[cut:]


def teacher_forced_batches(
    tokenizer,
    examples: Sequence[KnowledgeExample],
    *,
    max_length: int = 256,
) -> list[dict[str, Any]]:
    """Create chat-native, answer-only-label batches for a knowledge gate.

    Instruction-tuned models must be evaluated in the same assistant-turn
    geometry they were trained on. When a chat template is declared, the
    prompt prefix is rendered with ``add_generation_prompt=True`` and the
    declared answer is appended without another BOS token. Tokenizers with no
    declared template use an explicit ``Question:/Answer:`` fallback. A
    declared-but-broken template is an error: silently changing the gate's
    distribution would invalidate its frozen baseline.
    """

    def token_ids(text: str, *, add_special_tokens: bool) -> list[int]:
        encoded = tokenizer(text, add_special_tokens=add_special_tokens)
        values = (
            encoded.input_ids
            if hasattr(encoded, "input_ids")
            else encoded["input_ids"]
        )
        if isinstance(values, torch.Tensor):
            values = values.flatten().tolist()
        return [int(token) for token in values]

    batches: list[dict[str, Any]] = []
    for example in examples:
        chat_template = getattr(tokenizer, "chat_template", None)
        apply_template = getattr(tokenizer, "apply_chat_template", None)
        if chat_template and callable(apply_template):
            try:
                prefix_text = apply_template(
                    [{"role": "user", "content": example.prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if not isinstance(prefix_text, str) or not prefix_text:
                    raise ValueError("chat template returned no prompt text")
            except Exception as exc:
                raise RuntimeError(
                    "tokenizer declares a chat template, but rendering "
                    f"knowledge example {example.id!r} failed"
                ) from exc
            add_special_tokens = False
            rendering = "chat-template-v1"
        else:
            prefix_text = (
                f"Question: {example.prompt.rstrip()}\nAnswer: "
            )
            add_special_tokens = True
            rendering = "question-answer-fallback-v1"

        # Tokenize the represented sequence once. Separately tokenizing and
        # concatenating the answer changes BPE boundaries.
        prefix_ids = token_ids(
            prefix_text,
            add_special_tokens=add_special_tokens,
        )
        ids = token_ids(
            prefix_text + example.answer,
            add_special_tokens=add_special_tokens,
        )
        answer_start = 0
        for prefix_token, full_token in zip(prefix_ids, ids):
            if prefix_token != full_token:
                break
            answer_start += 1
        if answer_start >= len(ids):
            raise ValueError(
                f"knowledge example {example.id!r} has no answer tokens"
            )
        answer_length = len(ids) - answer_start
        if answer_length >= max_length:
            raise ValueError(
                f"knowledge answer {example.id!r} uses {answer_length} "
                f"tokens, leaving no prompt room at max_length={max_length}"
            )

        if len(ids) > max_length:
            # Preserve the answer and trim old prompt context first.
            excess = len(ids) - max_length
            bos_id = getattr(tokenizer, "bos_token_id", None)
            has_bos = bool(ids and bos_id is not None and ids[0] == bos_id)
            removable = max(0, answer_start - int(has_bos))
            trim = min(excess, removable)
            keep_bos = ids[:1] if has_bos else []
            ids = keep_bos + ids[int(has_bos) + trim :]
            answer_start -= trim
            ids = ids[:max_length]
        labels = [-100] * answer_start + ids[answer_start:]
        input_ids = torch.tensor([ids], dtype=torch.long)
        batches.append(
            {
                "example_id": example.id,
                "input_ids": input_ids,
                "attention_mask": torch.ones_like(input_ids),
                "labels": torch.tensor([labels], dtype=torch.long),
                "rendering": rendering,
            }
        )
    return batches


def _batch_digest(batches: Sequence[Mapping[str, Any]]) -> str:
    hasher = hashlib.sha256()
    for batch in batches:
        for key in sorted(batch):
            hasher.update(key.encode("utf-8"))
            value = batch[key]
            if isinstance(value, torch.Tensor):
                tensor = value.detach().cpu().contiguous()
                hasher.update(str(tuple(tensor.shape)).encode("ascii"))
                hasher.update(str(tensor.dtype).encode("ascii"))
                hasher.update(tensor.numpy().tobytes())
            else:
                hasher.update(_canonical_json(value))
    return hasher.hexdigest()


@torch.no_grad()
def evaluate_knowledge_gate(
    model: nn.Module,
    batches: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Teacher-forced answer NLL, top-1 accuracy, and correct-token margin."""

    if not batches:
        raise ValueError("knowledge gate requires at least one batch")
    device = _first_input_device(model)
    was_training = model.training
    model.eval()
    nll_sum = 0.0
    correct = 0
    token_count = 0
    margins: list[float] = []
    per_example: dict[str, dict[str, float | int]] = {}
    try:
        for batch_index, batch in enumerate(batches):
            moved = {
                key: value.to(device)
                for key, value in batch.items()
                if isinstance(value, torch.Tensor)
            }
            gate_labels = moved.pop("labels")
            if _needs_mm_token_type_ids(model):
                moved["mm_token_type_ids"] = torch.zeros_like(moved["input_ids"])
            output = model(**moved)
            logits = output.logits[:, :-1].float()
            labels = gate_labels[:, 1:].to(logits.device)
            mask = labels.ne(-100)
            if not mask.any():
                example_id = str(batch.get("example_id", batch_index))
                raise ValueError(
                    "knowledge-gate example "
                    f"{example_id!r} has no scored answer labels"
                )
            flat_logits = logits[mask]
            flat_labels = labels[mask]
            log_probs = F.log_softmax(flat_logits, dim=-1)
            target_lp = log_probs.gather(1, flat_labels[:, None]).squeeze(1)
            example_nll_sum = float((-target_lp).sum())
            nll_sum += example_nll_sum
            prediction = flat_logits.argmax(dim=-1)
            example_correct = int(prediction.eq(flat_labels).sum())
            example_tokens = int(flat_labels.numel())
            correct += example_correct
            token_count += example_tokens
            target_logits = flat_logits.gather(1, flat_labels[:, None]).squeeze(1)
            masked = flat_logits.clone()
            masked.scatter_(1, flat_labels[:, None], -torch.inf)
            competitor = masked.max(dim=1).values
            example_margins = (
                target_logits - competitor
            ).detach().cpu().tolist()
            margins.extend(example_margins)
            example_id = str(batch.get("example_id", batch_index))
            if example_id in per_example:
                raise ValueError(
                    f"duplicate knowledge-gate example id {example_id!r}"
                )
            per_example[example_id] = {
                "answer_tokens": example_tokens,
                "answer_nll": example_nll_sum / example_tokens,
                "top1_accuracy": example_correct / example_tokens,
                "mean_correct_margin": statistics.fmean(example_margins),
                "min_correct_margin": min(example_margins),
            }
    finally:
        model.train(was_training)
    if token_count == 0:
        raise ValueError("knowledge gate has no scored answer tokens")
    return {
        "batch_sha256": _batch_digest(batches),
        "answer_tokens": token_count,
        "answer_nll": nll_sum / token_count,
        "answer_ppl": math.exp(min(50.0, nll_sum / token_count)),
        "top1_accuracy": correct / token_count,
        "mean_correct_margin": statistics.fmean(margins),
        "median_correct_margin": statistics.median(margins),
        "per_example": per_example,
    }


def token_tail_coverage(
    calibration_batches: Sequence[torch.Tensor | Mapping[str, torch.Tensor]],
    knowledge_batches: Sequence[Mapping[str, torch.Tensor]],
    *,
    max_ngram: int = 3,
) -> dict[str, Any]:
    """Measure whether answer tokens and phrases occur in calibration."""

    def input_ids(batch):
        if isinstance(batch, torch.Tensor):
            return batch
        return batch["input_ids"]

    cal_sequences = [
        [int(token) for token in input_ids(batch).detach().cpu().flatten().tolist()]
        for batch in calibration_batches
    ]
    answer_sequences: list[list[int]] = []
    for batch in knowledge_batches:
        ids = batch["input_ids"].detach().cpu().flatten()
        labels = batch["labels"].detach().cpu().flatten()
        answer_sequences.append(
            [int(token) for token, label in zip(ids.tolist(), labels.tolist()) if label != -100]
        )

    report: dict[str, Any] = {
        "calibration_tokens": sum(len(seq) for seq in cal_sequences),
        "knowledge_answer_tokens": sum(len(seq) for seq in answer_sequences),
    }
    for ngram in range(1, max_ngram + 1):
        cal_counts = Counter(
            tuple(seq[i : i + ngram])
            for seq in cal_sequences
            for i in range(max(0, len(seq) - ngram + 1))
        )
        answer_ngrams = [
            tuple(seq[i : i + ngram])
            for seq in answer_sequences
            for i in range(max(0, len(seq) - ngram + 1))
        ]
        seen = sum(1 for gram in answer_ngrams if cal_counts[gram] > 0)
        rare = sum(1 for gram in answer_ngrams if cal_counts[gram] <= 1)
        total = len(answer_ngrams)
        report[f"ngram_{ngram}_seen_fraction"] = seen / total if total else 0.0
        report[f"ngram_{ngram}_rare_le1_fraction"] = rare / total if total else 0.0
    full_seen = 0
    for answer in answer_sequences:
        if answer and any(
            any(cal[i : i + len(answer)] == answer for i in range(len(cal) - len(answer) + 1))
            for cal in cal_sequences
        ):
            full_seen += 1
    report["full_answer_seen_fraction"] = (
        full_seen / len(answer_sequences) if answer_sequences else 0.0
    )
    return report


@dataclass
class GradientSnapshot:
    mean_loss: float
    gradients: dict[str, torch.Tensor]


def _move_batch(
    model: nn.Module,
    batch: torch.Tensor | Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    device = _first_input_device(model)
    if isinstance(batch, torch.Tensor):
        ids = batch.to(device)
        moved = {"input_ids": ids, "labels": ids.clone()}
    else:
        moved = {
            key: value.to(device)
            for key, value in batch.items()
            if isinstance(value, torch.Tensor)
        }
        if "labels" not in moved:
            moved["labels"] = moved["input_ids"].clone()
    if _needs_mm_token_type_ids(model):
        moved["mm_token_type_ids"] = torch.zeros_like(moved["input_ids"])
    return moved


def capture_gradients(
    model: nn.Module,
    batches: Sequence[torch.Tensor | Mapping[str, torch.Tensor]],
    *,
    target_patterns: Sequence[str],
    seed: int = 0,
) -> GradientSnapshot:
    """Capture an exact mean gradient on a small declared parameter band.

    For a 26B checkpoint, call this layer-band by layer-band; do not request
    the entire q/o stack at once.  Existing gradients are rejected so an audit
    cannot silently eat an optimizer step.
    """

    if not batches:
        raise ValueError("gradient capture requires at least one batch")
    named = list(model.named_parameters())
    if any(param.grad is not None for _, param in named):
        raise RuntimeError("capture_gradients requires all existing .grad fields to be None")
    targets = [
        (name, param)
        for name, param in named
        if any(pattern in name for pattern in target_patterns)
    ]
    if not targets:
        raise ValueError(f"no parameters matched {list(target_patterns)}")

    requires_grad = {id(param): param.requires_grad for _, param in named}
    was_training = model.training
    for _, param in named:
        param.requires_grad_(False)
    for _, param in targets:
        param.requires_grad_(True)
    model.eval()
    total_loss = 0.0
    try:
        for batch_index, batch in enumerate(batches):
            sample_seed = derive_sample_seed(
                seed,
                batch_index,
                "gradient-capture",
            )
            with isolated_rng(sample_seed):
                output = model(**_move_batch(model, batch))
                loss = output.loss / len(batches)
                total_loss += float(loss.detach())
                loss.backward()
        gradients = {
            name: param.grad.detach().float().cpu().clone()
            for name, param in targets
            if param.grad is not None
        }
    finally:
        for _, param in named:
            param.grad = None
            param.requires_grad_(requires_grad[id(param)])
        model.train(was_training)
    return GradientSnapshot(mean_loss=total_loss, gradients=gradients)


def deterministic_activation_basis(
    activations: torch.Tensor,
    *,
    rank: int,
    max_rows: int | None = None,
    seed: int = 0,
) -> torch.Tensor:
    """Build an uncentered basis with deterministic row subsampling."""

    X = activations.detach().float().cpu()
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("activations must be [n>=2, d]")
    if max_rows is not None and X.shape[0] > max_rows:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        indices = torch.randperm(X.shape[0], generator=generator)[:max_rows]
        X = X[indices]
    _, _, vh = torch.linalg.svd(X, full_matrices=False)
    return vh[: min(int(rank), vh.shape[0])].t().contiguous()


def project_gradient(
    gradient: torch.Tensor,
    basis: torch.Tensor,
    *,
    axis: int = 1,
) -> torch.Tensor:
    V = basis.to(device=gradient.device, dtype=gradient.dtype)
    if axis == 1:
        if gradient.shape[1] != V.shape[0]:
            raise ValueError("basis dimension does not match gradient columns")
        return (gradient @ V) @ V.t()
    if axis == 0:
        if gradient.shape[0] != V.shape[0]:
            raise ValueError("basis dimension does not match gradient rows")
        return V @ (V.t() @ gradient)
    raise ValueError("axis must be 0 or 1")


def retained_gradient_energy(
    gradient: torch.Tensor,
    basis: torch.Tensor,
    *,
    axis: int = 1,
) -> float:
    projected = project_gradient(gradient.detach().float(), basis, axis=axis)
    denominator = float(gradient.detach().float().square().sum())
    if denominator <= 0.0:
        return 1.0
    return float(projected.square().sum()) / denominator


def subspace_similarity(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    """Principal-subspace overlap in [0, 1] plus worst principal angle."""

    qa, _ = torch.linalg.qr(a.detach().float().cpu(), mode="reduced")
    qb, _ = torch.linalg.qr(b.detach().float().cpu(), mode="reduced")
    singular = torch.linalg.svdvals(qa.t() @ qb).clamp(0.0, 1.0)
    overlap = float(singular.square().mean()) if singular.numel() else 0.0
    worst = float(torch.rad2deg(torch.acos(singular.min()))) if singular.numel() else 90.0
    return {
        "mean_squared_overlap": overlap,
        "worst_principal_angle_deg": worst,
    }


def compare_basis_sets(
    first: Mapping[Any, torch.Tensor],
    second: Mapping[Any, torch.Tensor],
) -> dict[str, Any]:
    shared = sorted(set(first).intersection(second), key=str)
    per_basis = {
        str(key): subspace_similarity(first[key], second[key])
        for key in shared
    }
    overlaps = [entry["mean_squared_overlap"] for entry in per_basis.values()]
    return {
        "shared_basis_count": len(shared),
        "mean_overlap": statistics.fmean(overlaps) if overlaps else 0.0,
        "min_overlap": min(overlaps) if overlaps else 0.0,
        "per_basis": per_basis,
    }


def _parameter_layer(name: str) -> int | None:
    parts = name.split(".")
    for marker in ("layers", "h", "blocks", "block"):
        for index, part in enumerate(parts[:-1]):
            if part == marker:
                try:
                    return int(parts[index + 1])
                except (ValueError, IndexError):
                    return None
    return None


def _parameter_role(name: str) -> str | None:
    if "o_proj" in name or ".attn.c_proj" in name:
        return "o_in"
    if any(token in name for token in ("q_proj", "k_proj", "v_proj", ".attn.c_attn")):
        return "qkv_in"
    return None


def gradient_retention_report(
    generic: Mapping[str, torch.Tensor],
    protective: Mapping[str, torch.Tensor],
    bases: Mapping[tuple[int, str], torch.Tensor],
) -> dict[str, Any]:
    """Compare generic and protective gradient energy surviving Casimir projection."""

    names = sorted(set(generic).intersection(protective))
    rows: list[dict[str, Any]] = []
    for name in names:
        layer = _parameter_layer(name)
        role = _parameter_role(name)
        if layer is None or role is None or (layer, role) not in bases:
            continue
        basis = bases[(layer, role)]
        try:
            generic_retained = retained_gradient_energy(generic[name], basis)
            protective_retained = retained_gradient_energy(protective[name], basis)
        except ValueError:
            continue
        g = generic[name].float()
        p = protective[name].float()
        dot = float((g * p).sum())
        cosine = dot / max(float(g.norm() * p.norm()), 1e-12)
        rows.append(
            {
                "parameter": name,
                "layer": layer,
                "role": role,
                "generic_retained_energy": generic_retained,
                "protective_retained_energy": protective_retained,
                "retention_gap": generic_retained - protective_retained,
                "raw_gradient_cosine": cosine,
            }
        )
    if not rows:
        return {"parameters": [], "verdict": "UNRESOLVED_NO_MATCHED_BASES"}
    generic_mean = statistics.fmean(row["generic_retained_energy"] for row in rows)
    protective_mean = statistics.fmean(row["protective_retained_energy"] for row in rows)
    tail_erasure = protective_mean < 0.25 and generic_mean > protective_mean + 0.20
    return {
        "parameters": rows,
        "generic_mean_retained_energy": generic_mean,
        "protective_mean_retained_energy": protective_mean,
        "mean_retention_gap": generic_mean - protective_mean,
        "verdict": "TAIL_GRADIENT_ERASURE_SUPPORTED" if tail_erasure else "TAIL_GRADIENT_ERASURE_NOT_ESTABLISHED",
    }


@dataclass
class AugmentedBasis:
    basis: torch.Tensor
    bulk_rank: int
    added_rank: int
    protective_residual_energy: float


def augment_basis_with_protective_residual(
    bulk_basis: torch.Tensor,
    protective_activations: torch.Tensor,
    *,
    max_extra_rank: int = 16,
    min_residual_energy: float = 0.05,
    capture_fraction: float = 0.90,
) -> AugmentedBasis:
    """Union the bulk basis with dominant protective-only activation modes."""

    V, _ = torch.linalg.qr(bulk_basis.detach().float().cpu(), mode="reduced")
    X = protective_activations.detach().float().cpu()
    if X.ndim != 2 or X.shape[1] != V.shape[0]:
        raise ValueError("protective activations must be [n, basis_input_dim]")
    residual = X - (X @ V) @ V.t()
    total_energy = float(X.square().sum())
    residual_energy = float(residual.square().sum()) / max(total_energy, 1e-12)
    if residual_energy < min_residual_energy or max_extra_rank <= 0:
        return AugmentedBasis(V, V.shape[1], 0, residual_energy)

    _, singular, vh = torch.linalg.svd(residual, full_matrices=False)
    energy = singular.square()
    cumulative = energy.cumsum(0) / energy.sum().clamp(min=1e-12)
    needed = int((cumulative < capture_fraction).sum()) + 1
    extra_rank = min(int(max_extra_rank), needed, vh.shape[0])
    extra = vh[:extra_rank].t()
    union, _ = torch.linalg.qr(torch.cat([V, extra], dim=1), mode="reduced")
    return AugmentedBasis(union, V.shape[1], extra_rank, residual_energy)


@dataclass
class ProtectedGradient:
    gradient: torch.Tensor
    generic_retained_energy: float
    protective_retained_energy: float
    protective_residual_scale: float
    protective_residual_norm: float


def compose_protected_gradient(
    generic_gradient: torch.Tensor,
    protective_gradient: torch.Tensor,
    basis: torch.Tensor,
    *,
    protective_lambda: float,
    residual_scale: float = 1.0,
    residual_cap_ratio: float = 0.25,
    axis: int = 1,
) -> ProtectedGradient:
    """Project bulk CE while retaining a norm-capped protective residual.

    The current pipeline projects ``g_generic + λ g_protective`` wholesale.
    This function instead computes

      P g_generic + λ(P g_protective + α(I-P)g_protective),

    with ``α`` capped so the off-basis residual cannot exceed
    ``residual_cap_ratio`` times the in-basis update norm.  The held-out gate
    is not used here; only a repair-visible sentinel/protective gradient may
    supply ``g_protective``.
    """

    generic = generic_gradient.detach().float()
    protective = protective_gradient.detach().float()
    projected_generic = project_gradient(generic, basis, axis=axis)
    projected_protective = project_gradient(protective, basis, axis=axis)
    residual = protective - projected_protective
    in_basis = projected_generic + float(protective_lambda) * projected_protective
    residual_norm = float(residual.norm())
    allowed = float(residual_cap_ratio) * max(float(in_basis.norm()), 1e-12)
    if protective_lambda <= 0.0 or residual_norm <= 0.0:
        applied_scale = 0.0
    else:
        applied_scale = min(float(residual_scale), allowed / (protective_lambda * residual_norm))
    composed = in_basis + float(protective_lambda) * applied_scale * residual
    return ProtectedGradient(
        gradient=composed,
        generic_retained_energy=retained_gradient_energy(generic, basis, axis=axis),
        protective_retained_energy=retained_gradient_energy(protective, basis, axis=axis),
        protective_residual_scale=applied_scale,
        protective_residual_norm=residual_norm,
    )
