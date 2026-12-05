"""Fail-closed experiment plumbing for the Shannon repair guard.

This module contains the boring but decisive parts of a causal repair run:

* canonical, per-tensor receipts that are independent of safetensors sharding;
* an immutable pre-recovery checkpoint with exact input and mask provenance;
* a callback-based resume seam (so the checkpoint format is not tied to one
  Hugging Face auto class);
* exact target-parameter update measurements; and
* the frozen seven-arm R2.1 plan and machine-checkable adjudication.

The helpers deliberately do not download a model or choose a dataset.  Those
are scientific inputs and must be supplied, hashed, and frozen by the caller.
"""
from __future__ import annotations

import base64
import ctypes
import errno
import hashlib
import importlib.metadata
import csv
import difflib
import json
import math
import os
import platform
import random
import shutil
import sys
import tempfile
import unicodedata
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from safetensors import safe_open


TENSOR_RECEIPT_SCHEMA = "shannon-canonical-tensor-receipt-v1"
CHECKPOINT_SCHEMA = "shannon-frozen-pre-recovery-v2"
MASK_SCHEMA = "shannon-structural-mask-v1"
CONTRACT_SCHEMA = "shannon-repair-guard-r21-contract-v3"
ARM_RESULT_SCHEMA = "shannon-repair-guard-r21-arm-result-v3"
SELECTION_SCHEMA = "shannon-repair-guard-r21-eligibility-v3"
ADJUDICATION_SCHEMA = "shannon-repair-guard-r21-adjudication-v4"
KNOWLEDGE_SPLIT_SCHEMA = "shannon-grouped-three-way-split-v2"
KNOWLEDGE_ISOLATION_SCHEMA = "shannon-knowledge-isolation-v2"
FILE_RECEIPT_SCHEMA = "shannon-directory-file-receipt-v1"
SOURCE_TREE_SCHEMA = "shannon-local-source-tree-v1"
BOUNDARY_SCHEMA = "shannon-pre-stage-11-boundary-v1"
EXECUTION_SCHEMA = "shannon-r21-execution-v2"
BASIS_RECEIPT_SCHEMA = "shannon-r2-basis-tensor-receipt-v1"
GUARD_EVIDENCE_SCHEMA = "shannon-r21-guard-evidence-v3"
STAGED_INPUT_SCHEMA = "shannon-r21-staged-inputs-v1"
CHECKPOINT_STAGE_SCHEMA = "shannon-r21-checkpoint-stage-v1"
PARAMETER_DELTA_SCHEMA = "shannon-parameter-delta-v2"
ADJUDICATION_CUSTODY_SCHEMA = "shannon-r21-adjudication-custody-v1"
EXPLICIT_DEVICE_MAP_MARKER = "explicit-device-map-bound-v1"

R2_ARM_IDS = (
    "generic-a",
    "generic-b",
    "generic-rank-control",
    "protective-residual",
    "unprojected-recovery-control",
    "guarded-generic-rank-control",
    "guarded-protective-residual",
)
R2_VERDICT_SCOPE = "checkpoint-specific-26b-verdict"
R2_HARNESS_SCOPE = "harness-360m-de-risking"
R2_UNVERIFIED_SCOPE = "unverified-structural-only"
R2_VERDICT_MODEL_ID = "google/gemma-4-26B-A4B-it"
R2_VERDICT_PIPELINE_RECIPE = {
    "model": R2_VERDICT_MODEL_ID,
    "seed": 890730,
    "head_tier": "conservative",
    "channel_fraction": 0.10,
    "moe_expert_fraction": 0.10,
    "moe_channel_fraction": 0.10,
    "prune_metric": "power",
    "channel_layer_band": False,
    "channel_band_lower_scale": 1.0,
    "channel_band_upper_scale": 1.5,
    "qk_pair_fraction": 1.0,
    "damping": 0.0,
    "interleaved_repair": False,
    "repair_steps": 20,
    "ft_steps": 150,
    "ft_targets": "attention",
    "device": "cuda",
    "device_map": EXPLICIT_DEVICE_MAP_MARKER,
    "skip_asvd": True,
    "auto_phase3_profile": False,
    "asvd_rank_profile": None,
    "asvd_rank_profile_field": "sufficient_rank",
    "asvd_rank_profile_scale": 1.0,
    "layer_band_profile": False,
    "layer_band_upper_start": -1,
    "layer_band_upper_fraction": 0.80,
    "layer_band_lower_scale": 1.0,
    "layer_band_upper_scale": 0.75,
    "layer_band_min_rank": 32,
    "asvd_progressive_batches": 0,
    "asvd_progressive_repair_steps": 50,
    "asvd_progressive_repair_targets": "oproj+down",
    "asvd_progressive_repair_optimizer": "sgd_momentum",
    "asvd_progressive_skip_post_repair": True,
    "asvd_progressive_repair_mode": "task-ce",
    "asvd_progressive_shannon_lambda": 0.3,
    "asvd_progressive_shannon_ema": 0.1,
    "asvd_progressive_shannon_push_mode": "additive",
    "cluster_share_qo": False,
    "cluster_share_rank_scale": 0.5,
    "cluster_share_n_clusters_per_layer": 4,
    "cluster_share_rank_profile": None,
    "cluster_share_use_global_clustering": False,
    "bilinear_mlp": False,
    "bilinear_mlp_rank": None,
    "bilinear_mlp_rank_scale": 0.58,
    "bilinear_mlp_max_tokens": 8192,
    "bilinear_mlp_n_layers": -1,
    "bilinear_mlp_append_recovery_target": True,
    "gguf_output": False,
    "quant_levels": "Q4_K_M,Q3_K_M",
    "llama_cpp_path": "../llama.cpp",
    "compact_channels": False,
    "onebit_keys": False,
    "trig_centers": False,
    "self_distill_cal": False,
    "self_distill_samples": 150,
    "self_distill_max_new": 256,
    "self_distill_temperature": 0.7,
    "cal_text_file": True,
    "cal_manifest_file": True,
    "protective_corpus": True,
    "protective_lambda": 0.0,
    "protective_gen_tokens": 24,
    "protective_topk": 64,
    "protective_micro_batch": 2,
    "protective_basis_rank": 0,
    "protective_basis_batches": 2,
    "protective_cache_save": True,
    "protective_cache_load": False,
    "knowledge_gate_corpus": False,
    "knowledge_gate_max_nll_increase": 0.0,
    "knowledge_gate_max_margin_drop": 0.0,
    "knowledge_gate_check_every": 10,
    "shannon_clr_pre_lora": False,
    "shannon_clr_steps": 3,
    "shannon_clr_radius": -1,
    "recovery_mode": "clr-a9",
    "recovery_cycles": 3,
    "recovery_steps_per_cycle": 140,
    "recovery_eta": 1e-5,
    "recovery_targets": "o_proj.weight,q_proj.weight",
    "recovery_no_legality_gate": False,
    "continuous_clr_target_fraction": 0.80,
    "continuous_clr_max_iters": 100_000,
    "continuous_clr_timeout_sec": None,
    "continuous_clr_max_consec_rejections": 10,
    "compile_model": False,
    "continuous_clr_micro_steps": 10,
    "continuous_clr_micro_eta": 3e-6,
    "continuous_clr_rebase_every": 50,
    "continuous_clr_units": "head",
    "continuous_clr_max_batch": 8,
    "continuous_clr_micro_eval_batches": 2,
    "continuous_clr_prune_op": "zero",
    "continuous_clr_compact": False,
    "continuous_clr_recovery_band_size": None,
    "continuous_clr_recovery_optimizer": "adam",
    "output_dir": True,
    "shannon_pre_recovery_checkpoint_dir": True,
    "shannon_stop_after_pre_recovery_checkpoint": True,
}
R2_VERDICT_EXECUTION = {
    "device": "cuda",
    "device_map_policy": "explicit",
    "torch_dtype": "bfloat16",
    "deterministic_algorithms": True,
    "cublas_workspace_config": ":4096:8",
    "allow_tf32": False,
}
_HEX = frozenset("0123456789abcdef")
_PIPELINE_CONTENT_PATH_ARGUMENTS = frozenset(
    {
        "output_dir",
        "cal_text_file",
        "cal_manifest_file",
        "protective_corpus",
        "protective_cache_save",
        "protective_cache_load",
        "knowledge_gate_corpus",
        "shannon_pre_recovery_checkpoint_dir",
    }
)


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize JSON without whitespace, key-order, or NaN ambiguity."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def parse_explicit_device_map(value: Any) -> dict[str, str]:
    """Normalize one explicit HF device map and reject every auto-placement form."""

    raw = value
    if isinstance(raw, str):
        text = raw.strip()
        if not text or text.casefold() in {"auto", "balanced", "balanced_low_0"}:
            raise ValueError("26B execution requires an explicit device map")

        def unique_object(pairs):
            result = {}
            for key, item in pairs:
                if key in result:
                    raise ValueError(
                        f"duplicate device-map module {key!r}"
                    )
                result[key] = item
            return result

        try:
            raw = json.loads(text, object_pairs_hook=unique_object)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "explicit device map must be a JSON object, never an alias"
            ) from exc
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("26B execution requires a non-empty explicit device map")
    normalized: dict[str, str] = {}
    for module, device in raw.items():
        module_name = str(module)
        if isinstance(device, bool):
            raise ValueError("device-map destinations cannot be booleans")
        if isinstance(device, int):
            if device < 0:
                raise ValueError("device-map CUDA indices must be non-negative")
            destination = f"cuda:{device}"
        else:
            destination = str(device).strip().casefold()
            if destination.isdigit():
                destination = f"cuda:{destination}"
        if not destination.startswith("cuda:"):
            raise ValueError(
                "26B device-map destinations must be explicit CUDA indices"
            )
        try:
            index = int(destination.split(":", 1)[1])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"invalid explicit device-map destination {destination!r}"
            ) from exc
        if index < 0:
            raise ValueError("device-map CUDA indices must be non-negative")
        if module_name in normalized:
            raise ValueError(f"duplicate device-map module {module_name!r}")
        normalized[module_name] = f"cuda:{index}"
    return dict(sorted(normalized.items()))


def canonical_r2_pipeline_recipe(
    pipeline_arguments: Mapping[str, Any],
) -> dict[str, Any]:
    """Normalize every CLI field while leaving no future knob unbound.

    Content-addressed input/output paths are represented by presence because
    their bytes are bound elsewhere. Every other parser field remains exact.
    Requiring the key set to equal the frozen recipe makes a newly introduced
    CLI option fail closed until the preregistration explicitly classifies it.
    """

    observed_keys = set(pipeline_arguments)
    expected_keys = set(R2_VERDICT_PIPELINE_RECIPE)
    if observed_keys != expected_keys:
        raise ValueError(
            "pipeline argument surface differs from the frozen R2 recipe: "
            f"missing={sorted(expected_keys - observed_keys)}, "
            f"extra={sorted(observed_keys - expected_keys)}"
        )
    recipe = dict(pipeline_arguments)
    for name in _PIPELINE_CONTENT_PATH_ARGUMENTS:
        recipe[name] = bool(recipe[name])
    if recipe.get("shannon_pre_recovery_checkpoint_dir"):
        if recipe.get("device_map") != EXPLICIT_DEVICE_MAP_MARKER:
            parse_explicit_device_map(recipe.get("device_map"))
        recipe["device_map"] = EXPLICIT_DEVICE_MAP_MARKER
    return recipe


def file_sha256(path: str | Path, *, chunk_bytes: int = 8 << 20) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            hasher.update(chunk)
    return hasher.hexdigest()


def rename_directory_noreplace(
    source: str | Path,
    destination: str | Path,
) -> None:
    """Atomically publish a sibling directory without replacement.

    Linux ``renameat2(RENAME_NOREPLACE)`` and Darwin
    ``renamex_np(RENAME_EXCL)`` provide the required single-syscall
    no-overwrite guarantee. Unsupported platforms fail closed.
    """

    source_bytes = os.fsencode(Path(source))
    destination_bytes = os.fsencode(Path(destination))
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        function = getattr(libc, "renamex_np", None)
        if function is None:
            raise RuntimeError("Darwin renamex_np is unavailable")
        function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        function.restype = ctypes.c_int
        result = function(source_bytes, destination_bytes, 0x00000004)
    elif sys.platform.startswith("linux"):
        function = getattr(libc, "renameat2", None)
        if function is None:
            raise RuntimeError(
                "Linux renameat2 is unavailable; refusing a racy publication"
            )
        function.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        function.restype = ctypes.c_int
        result = function(
            -100,
            source_bytes,
            -100,
            destination_bytes,
            0x00000001,
        )
    else:
        raise RuntimeError(
            f"atomic no-replace directory publication is unsupported on "
            f"{sys.platform}"
        )
    if result != 0:
        error_number = ctypes.get_errno()
        if error_number in {errno.EEXIST, errno.ENOTEMPTY}:
            raise FileExistsError(
                error_number,
                f"refusing to overwrite directory {Path(destination)}",
                str(destination),
            )
        raise OSError(
            error_number,
            os.strerror(error_number),
            str(destination),
        )
    directory_fd = os.open(Path(destination).parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def normalized_phrase(text: str) -> str:
    """Canonical word sequence used by split isolation and recall scoring."""

    value = unicodedata.normalize("NFKC", str(text)).casefold()
    value = "".join(
        character if character.isalnum() or character.isspace() else " "
        for character in value
    )
    return " ".join(value.split())


def phrase_in_text(phrase: str, text: str) -> bool:
    """Match one normalized phrase on word boundaries, never raw substrings."""

    needle = normalized_phrase(phrase)
    haystack = normalized_phrase(text)
    return bool(needle and f" {needle} " in f" {haystack} ")


def _near_duplicate_text(first: str, second: str) -> bool:
    left = normalized_phrase(first)
    right = normalized_phrase(second)
    if not left or not right:
        return False
    if left == right:
        return True
    left_words = left.split()
    right_words = right.split()
    if min(len(left_words), len(right_words)) < 4:
        return False
    length_ratio = min(len(left), len(right)) / max(len(left), len(right))
    if length_ratio < 0.75:
        return False
    sequence_ratio = difflib.SequenceMatcher(None, left, right).ratio()
    left_bigrams = set(zip(left_words, left_words[1:]))
    right_bigrams = set(zip(right_words, right_words[1:]))
    union = left_bigrams | right_bigrams
    jaccard = (
        len(left_bigrams & right_bigrams) / len(union)
        if union else 0.0
    )
    return sequence_ratio >= 0.90 or jaccard >= 0.85


def _near_text_in_corpus(text: str, corpus: str) -> bool:
    needle = normalized_phrase(text)
    haystack = normalized_phrase(corpus)
    if not needle:
        return False
    if f" {needle} " in f" {haystack} ":
        return True
    words = needle.split()
    corpus_words = haystack.split()
    if len(words) < 4 or not corpus_words:
        return False
    lower = max(4, math.floor(len(words) * 0.8))
    upper = min(len(corpus_words), math.ceil(len(words) * 1.2))
    for width in range(lower, upper + 1):
        for start in range(0, len(corpus_words) - width + 1):
            if _near_duplicate_text(
                needle,
                " ".join(corpus_words[start : start + width]),
            ):
                return True
    return False


def _knowledge_row(value: Any) -> dict[str, str]:
    metadata = getattr(value, "metadata", None)
    if isinstance(value, Mapping):
        metadata = value.get("metadata", metadata)
        identifier = value.get("id")
        prompt = value.get("prompt")
        answer = value.get("answer")
        group = value.get("group_id")
    else:
        identifier = getattr(value, "id", None)
        prompt = getattr(value, "prompt", None)
        answer = getattr(value, "answer", None)
        group = None
    if group is None and isinstance(metadata, Mapping):
        group = metadata.get("group_id") or metadata.get("fact_group_id")
    row = {
        "id": str(identifier or ""),
        "prompt": str(prompt or ""),
        "answer": str(answer or ""),
        "group_id": str(group or ""),
    }
    if not all(row.values()):
        raise ValueError(
            "every knowledge row requires non-empty id, prompt, answer, and "
            "group_id"
        )
    if not normalized_phrase(row["answer"]):
        raise ValueError(f"knowledge answer {row['id']!r} normalizes to empty")
    return row


def grouped_three_way_split_receipt(
    examples: Sequence[Any],
    *,
    seed: int,
    sentinel_fraction: float,
    guard_fraction: float,
    source_sha256: str,
) -> dict[str, Any]:
    """Freeze a deterministic group-level sentinel/guard/test assignment."""

    if sentinel_fraction <= 0.0 or guard_fraction <= 0.0:
        raise ValueError("sentinel and guard fractions must be positive")
    if sentinel_fraction + guard_fraction >= 1.0:
        raise ValueError("three-way split must leave a non-empty test fraction")
    if not _is_sha256(source_sha256):
        raise ValueError("knowledge split requires the source file SHA-256")
    rows = [_knowledge_row(example) for example in examples]
    if len(rows) < 3:
        raise ValueError("three-way knowledge split requires at least three rows")
    ids = [row["id"] for row in rows]
    prompts = [normalized_phrase(row["prompt"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("knowledge ids must be unique")
    if len(set(prompts)) != len(prompts):
        raise ValueError("knowledge prompts must be unique after normalization")
    by_group: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_group.setdefault(row["group_id"], []).append(row)
    groups = sorted(
        by_group,
        key=lambda group: hashlib.sha256(
            f"{int(seed)}|{group}".encode("utf-8")
        ).hexdigest(),
    )
    if len(groups) < 3:
        raise ValueError(
            "group-aware three-way split requires at least three distinct groups"
        )
    first_cut = max(
        1,
        min(len(groups) - 2, round(len(groups) * sentinel_fraction)),
    )
    second_cut = max(
        first_cut + 1,
        min(
            len(groups) - 1,
            round(len(groups) * (sentinel_fraction + guard_fraction)),
        ),
    )
    group_partitions = {
        "sentinel": groups[:first_cut],
        "guard": groups[first_cut:second_cut],
        "test": groups[second_cut:],
    }
    partitions: dict[str, Any] = {}
    for name, group_ids in group_partitions.items():
        partition_rows = sorted(
            (
                row
                for group_id in group_ids
                for row in by_group[group_id]
            ),
            key=lambda row: row["id"],
        )
        ids_for_partition = [row["id"] for row in partition_rows]
        normalized_answer_sha256 = {
            row["id"]: canonical_sha256(normalized_phrase(row["answer"]))
            for row in partition_rows
        }
        partitions[name] = {
            "group_ids": list(group_ids),
            "ids": ids_for_partition,
            "examples": len(ids_for_partition),
            "ids_sha256": canonical_sha256(ids_for_partition),
            "normalized_answer_sha256": normalized_answer_sha256,
            "normalized_answer_sha256_digest": canonical_sha256(
                normalized_answer_sha256
            ),
        }
    receipt: dict[str, Any] = {
        "schema_version": KNOWLEDGE_SPLIT_SCHEMA,
        "assignment_spec": "sha256-seed-group-order-contiguous-cuts-v1",
        "source_sha256": source_sha256,
        "seed": int(seed),
        "sentinel_fraction": float(sentinel_fraction),
        "guard_fraction": float(guard_fraction),
        "test_fraction": float(1.0 - sentinel_fraction - guard_fraction),
        "partitions": partitions,
    }
    receipt["split_sha256"] = canonical_sha256(receipt)
    return receipt


def verify_grouped_three_way_split(
    receipt: Mapping[str, Any],
    examples: Sequence[Any],
    *,
    source_sha256: str,
) -> dict[str, Any]:
    if receipt.get("schema_version") != KNOWLEDGE_SPLIT_SCHEMA:
        raise ValueError("unknown knowledge-split schema")
    declared = receipt.get("split_sha256")
    observed = canonical_sha256(
        {key: value for key, value in receipt.items() if key != "split_sha256"}
    )
    if declared != observed:
        raise ValueError("knowledge-split receipt hash mismatch")
    recomputed = grouped_three_way_split_receipt(
        examples,
        seed=int(receipt["seed"]),
        sentinel_fraction=float(receipt["sentinel_fraction"]),
        guard_fraction=float(receipt["guard_fraction"]),
        source_sha256=source_sha256,
    )
    if recomputed != dict(receipt):
        raise ValueError("knowledge split differs from frozen group assignment")
    return recomputed


def split_examples_from_receipt(
    examples: Sequence[Any],
    receipt: Mapping[str, Any],
) -> dict[str, list[Any]]:
    by_id = {_knowledge_row(example)["id"]: example for example in examples}
    output: dict[str, list[Any]] = {}
    for name in ("sentinel", "guard", "test"):
        ids = list(receipt["partitions"][name]["ids"])
        if any(identifier not in by_id for identifier in ids):
            raise ValueError(f"knowledge split {name} references a missing id")
        output[name] = [by_id[identifier] for identifier in ids]
    covered = {
        _knowledge_row(example)["id"]
        for values in output.values()
        for example in values
    }
    if covered != set(by_id):
        raise ValueError("knowledge split does not cover every example exactly once")
    return output


def knowledge_isolation_receipt(
    examples: Sequence[Any],
    split_receipt: Mapping[str, Any],
    *,
    calibration_text: str,
    protective_prompts: Sequence[str],
    protective_cache_texts: Sequence[str] = (),
) -> dict[str, Any]:
    """Reject exact and near-duplicate leakage into guard or untouched test."""

    partitions = split_examples_from_receipt(examples, split_receipt)
    rows_by_id = {
        _knowledge_row(example)["id"]: _knowledge_row(example)
        for example in examples
    }
    calibration_isolated_names = ("sentinel", "guard", "test")
    for name in calibration_isolated_names:
        for example in partitions[name]:
            row = rows_by_id[_knowledge_row(example)["id"]]
            if _near_text_in_corpus(row["prompt"], calibration_text):
                raise ValueError(
                    f"{name} prompt {row['id']!r} overlaps calibration"
                )
            if _near_text_in_corpus(row["answer"], calibration_text):
                raise ValueError(
                    f"{name} answer {row['id']!r} overlaps calibration"
                )
    protective = [str(prompt) for prompt in protective_prompts]
    protective_cache = [str(text) for text in protective_cache_texts]
    protective_isolated_names = ("guard", "test")
    for name in protective_isolated_names:
        for example in partitions[name]:
            row = rows_by_id[_knowledge_row(example)["id"]]
            for prompt in protective:
                if any(
                    _near_text_in_corpus(candidate, prompt)
                    for candidate in (
                        row["prompt"],
                        row["answer"],
                        f"{row['prompt']} {row['answer']}",
                    )
                ):
                    raise ValueError(
                        f"{name} fact {row['id']!r} overlaps protective prompts"
                    )
            for cached_text in protective_cache:
                if any(
                    _near_text_in_corpus(candidate, cached_text)
                    for candidate in (
                        row["prompt"],
                        row["answer"],
                        f"{row['prompt']} {row['answer']}",
                    )
                ):
                    raise ValueError(
                        f"{name} fact {row['id']!r} overlaps protective cache"
                    )
    names = ("sentinel", "guard", "test")
    for left_index, left_name in enumerate(names):
        for right_name in names[left_index + 1 :]:
            for left in partitions[left_name]:
                left_row = rows_by_id[_knowledge_row(left)["id"]]
                for right in partitions[right_name]:
                    right_row = rows_by_id[_knowledge_row(right)["id"]]
                    if _near_duplicate_text(
                        left_row["prompt"],
                        right_row["prompt"],
                    ) or _near_duplicate_text(
                        left_row["answer"],
                        right_row["answer"],
                    ) or _near_duplicate_text(
                        f"{left_row['prompt']} {left_row['answer']}",
                        f"{right_row['prompt']} {right_row['answer']}",
                    ):
                        raise ValueError(
                            "near-duplicate facts cross knowledge partitions: "
                            f"{left_row['id']} ({left_name}) and "
                            f"{right_row['id']} ({right_name})"
                        )
    receipt: dict[str, Any] = {
        "schema_version": KNOWLEDGE_ISOLATION_SCHEMA,
        "split_sha256": split_receipt["split_sha256"],
        "calibration_text_sha256": hashlib.sha256(
            calibration_text.encode("utf-8")
        ).hexdigest(),
        "protective_prompt_sha256": [
            hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            for prompt in protective
        ],
        "protective_cache_text_sha256": [
            canonical_sha256(normalized_phrase(text))
            for text in protective_cache
        ],
        "protective_cache_text_count": len(protective_cache),
        "near_duplicate_spec": (
            "nfkc-casefold-word-boundary+sequence>=0.90|bigram-jaccard>=0.85-v1"
        ),
        "checked_partition_pairs": [
            "sentinel:guard",
            "sentinel:test",
            "guard:test",
        ],
        "cross_partition_fields": [
            "prompt",
            "answer",
            "prompt+answer",
        ],
        "calibration_isolated_partitions": ["sentinel", "guard", "test"],
        "protective_isolated_partitions": ["guard", "test"],
        "protective_isolated_fields": [
            "prompt",
            "answer",
            "prompt+answer",
            "decoded-cache-content",
        ],
    }
    receipt["isolation_sha256"] = canonical_sha256(receipt)
    return receipt


def verify_knowledge_isolation_receipt(
    receipt: Mapping[str, Any],
    examples: Sequence[Any],
    split_receipt: Mapping[str, Any],
    *,
    calibration_text: str,
    protective_prompts: Sequence[str],
    protective_cache_texts: Sequence[str] = (),
) -> dict[str, Any]:
    if receipt.get("schema_version") != KNOWLEDGE_ISOLATION_SCHEMA:
        raise ValueError("unknown knowledge-isolation schema")
    declared = receipt.get("isolation_sha256")
    observed = canonical_sha256(
        {
            key: value
            for key, value in receipt.items()
            if key != "isolation_sha256"
        }
    )
    if declared != observed:
        raise ValueError("knowledge-isolation receipt hash mismatch")
    recomputed = knowledge_isolation_receipt(
        examples,
        split_receipt,
        calibration_text=calibration_text,
        protective_prompts=protective_prompts,
        protective_cache_texts=protective_cache_texts,
    )
    if recomputed != dict(receipt):
        raise ValueError(
            "knowledge isolation differs from the frozen leakage audit"
        )
    return recomputed


def decode_protective_cache_texts(
    protective_cache: Mapping[str, Any],
    tokenizer: Any,
) -> list[str]:
    """Decode the exact prompt-plus-base-continuation bytes visible to the basis."""

    input_ids = protective_cache.get("input_ids")
    answer_mask = protective_cache.get("attn")
    if (
        not isinstance(input_ids, torch.Tensor)
        or not isinstance(answer_mask, torch.Tensor)
        or input_ids.ndim != 2
        or answer_mask.shape != input_ids.shape
        or input_ids.shape[0] <= 0
    ):
        raise ValueError("protective cache cannot be decoded for isolation")
    decoded: list[str] = []
    for index in range(input_ids.shape[0]):
        active = torch.nonzero(answer_mask[index], as_tuple=False).flatten()
        if active.numel() == 0:
            raise ValueError(
                f"protective cache row {index} has no retained continuation"
            )
        stop = int(active[-1]) + 1
        text = str(
            tokenizer.decode(
                input_ids[index, :stop].tolist(),
                skip_special_tokens=True,
            )
        )
        if not normalized_phrase(text):
            raise ValueError(f"protective cache row {index} decodes to empty")
        decoded.append(text)
    return decoded


def _is_sha256(value: Any) -> bool:
    text = str(value).lower()
    return len(text) == 64 and set(text) <= _HEX


def _dtype_name(tensor: torch.Tensor) -> str:
    return str(tensor.dtype).removeprefix("torch.")


def _check_receiptable_tensor(name: str, tensor: torch.Tensor) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name!r} is not a tensor")
    if tensor.device.type == "meta":
        raise ValueError(f"{name!r} is a meta tensor and has no bytes")
    if tensor.is_sparse:
        raise ValueError(f"{name!r} is sparse; canonical sparse hashing is undefined")
    if tensor.is_quantized:
        raise ValueError(
            f"{name!r} is a quantized Torch tensor; hash its exported "
            "safetensors representation instead"
        )


def _tensor_byte_chunks(
    tensor: torch.Tensor,
    *,
    chunk_elements: int = 1 << 20,
):
    _check_receiptable_tensor("<tensor>", tensor)
    flat = tensor.detach().reshape(-1)
    if flat.numel() == 0:
        return
    for start in range(0, flat.numel(), int(chunk_elements)):
        chunk = (
            flat[start : start + int(chunk_elements)]
            .to(device="cpu")
            .contiguous()
            .view(torch.uint8)
        )
        yield chunk.numpy().tobytes()


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Hash exact tensor bytes without casting the tensor."""

    hasher = hashlib.sha256()
    for chunk in _tensor_byte_chunks(tensor):
        hasher.update(chunk)
    return hasher.hexdigest()


def _tensor_record(
    name: str,
    tensor: torch.Tensor,
    *,
    source_file: str | None = None,
) -> dict[str, Any]:
    _check_receiptable_tensor(name, tensor)
    record: dict[str, Any] = {
        "name": str(name),
        "dtype": _dtype_name(tensor),
        "shape": [int(dim) for dim in tensor.shape],
        "nbytes": int(tensor.numel() * tensor.element_size()),
        "sha256": tensor_sha256(tensor),
    }
    if source_file is not None:
        # Informational only. It is excluded from the aggregate so changing
        # shard boundaries or filenames cannot change model identity.
        record["source_file"] = str(source_file)
    return record


def basis_tensor_receipt(
    bases: Mapping[Any, torch.Tensor],
) -> dict[str, Any]:
    """Bind the exact ordered bytes of every realized recovery basis."""

    rows = []
    dimensions: dict[str, int] = {}
    for raw_key, tensor in bases.items():
        if isinstance(raw_key, tuple) and len(raw_key) == 2:
            name = f"{raw_key[0]}:{raw_key[1]}"
        else:
            name = str(raw_key)
        if tensor.ndim != 2:
            raise ValueError(f"basis {name!r} is not a rank-2 tensor")
        rows.append(_tensor_record(name, tensor))
        dimensions[name] = int(tensor.shape[1])
    rows.sort(key=lambda row: row["name"])
    if not rows:
        raise ValueError("recovery context produced no basis tensors")
    names = [row["name"] for row in rows]
    if len(names) != len(set(names)):
        raise ValueError("recovery context produced duplicate basis names")
    dimensions = dict(sorted(dimensions.items()))
    receipt: dict[str, Any] = {
        "schema_version": BASIS_RECEIPT_SCHEMA,
        "tensors": rows,
        "tensor_count": len(rows),
        "dimensions": dimensions,
        "dimensions_sha256": canonical_sha256(dimensions),
    }
    receipt["aggregate_sha256"] = canonical_sha256(receipt)
    return receipt


def _finish_tensor_receipt(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ordered = sorted((dict(record) for record in records), key=lambda row: row["name"])
    names = [row["name"] for row in ordered]
    if len(names) != len(set(names)):
        duplicates = sorted(name for name in set(names) if names.count(name) > 1)
        raise ValueError(f"duplicate exported tensor names: {duplicates}")
    canonical_rows = [
        {key: row[key] for key in ("name", "dtype", "shape", "nbytes", "sha256")}
        for row in ordered
    ]
    aggregate = hashlib.sha256()
    aggregate.update((TENSOR_RECEIPT_SCHEMA + "\0").encode("ascii"))
    for row in canonical_rows:
        encoded = canonical_json_bytes(row)
        aggregate.update(len(encoded).to_bytes(8, "big"))
        aggregate.update(encoded)
    return {
        "schema_version": TENSOR_RECEIPT_SCHEMA,
        "aggregate_sha256": aggregate.hexdigest(),
        "tensor_count": len(ordered),
        "total_elements": sum(
            math.prod(row["shape"]) for row in ordered
        ),
        "total_bytes": sum(int(row["nbytes"]) for row in ordered),
        "tensors": ordered,
    }


def state_dict_tensor_receipt(
    state: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Build a canonical receipt for an in-memory state mapping."""

    return _finish_tensor_receipt(
        [_tensor_record(name, state[name]) for name in sorted(state)]
    )


def safetensors_directory_receipt(
    model_dir: str | Path,
) -> dict[str, Any]:
    """Hash every tensor in every safetensors file under ``model_dir``.

    Tensor identity excludes the shard filename, so a resharded export has the
    same aggregate receipt if and only if all names, dtypes, shapes, and exact
    bytes are unchanged.
    """

    root = Path(model_dir)
    files = sorted(root.glob("*.safetensors"), key=lambda path: path.name)
    if not files:
        raise FileNotFoundError(f"no *.safetensors files found in {root}")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for name in sorted(handle.keys()):
                if name in seen:
                    raise ValueError(
                        f"tensor {name!r} occurs in more than one safetensors shard"
                    )
                seen.add(name)
                records.append(
                    _tensor_record(
                        name,
                        handle.get_tensor(name),
                        source_file=path.name,
                    )
                )
    return _finish_tensor_receipt(records)


def verify_tensor_receipt(
    expected: Mapping[str, Any],
    observed: Mapping[str, Any],
) -> None:
    """Raise with the first useful difference between two tensor receipts."""

    for receipt, label in ((expected, "expected"), (observed, "observed")):
        if receipt.get("schema_version") != TENSOR_RECEIPT_SCHEMA:
            raise ValueError(f"{label} tensor receipt has an unknown schema")
        try:
            recomputed = _finish_tensor_receipt(receipt.get("tensors", []))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"{label} tensor receipt rows are malformed"
            ) from exc
        for key in (
            "aggregate_sha256",
            "tensor_count",
            "total_elements",
            "total_bytes",
        ):
            if receipt.get(key) != recomputed[key]:
                raise ValueError(
                    f"{label} tensor receipt {key} does not recompute"
                )
    if expected.get("aggregate_sha256") == observed.get("aggregate_sha256"):
        return
    expected_by_name = {row["name"]: row for row in expected.get("tensors", [])}
    observed_by_name = {row["name"]: row for row in observed.get("tensors", [])}
    missing = sorted(set(expected_by_name) - set(observed_by_name))
    extra = sorted(set(observed_by_name) - set(expected_by_name))
    changed = sorted(
        name
        for name in set(expected_by_name).intersection(observed_by_name)
        if any(
            expected_by_name[name].get(key) != observed_by_name[name].get(key)
            for key in ("dtype", "shape", "nbytes", "sha256")
        )
    )
    raise ValueError(
        "tensor receipt mismatch: "
        f"missing={missing[:5]}, extra={extra[:5]}, changed={changed[:5]}"
    )


def normalize_structural_masks(
    *,
    n_layers: int,
    head_dim: int,
    dead_heads: Mapping[int | str, Sequence[int]] | None = None,
    mlp_channels: Mapping[int | str, Sequence[int]] | None = None,
    qk_rows: Mapping[
        int | str, Mapping[str, Sequence[int]]
    ] | None = None,
) -> dict[str, Any]:
    """Normalize compact pruning selections into a content-addressed manifest."""

    if n_layers <= 0 or head_dim <= 0:
        raise ValueError("n_layers and head_dim must be positive")

    def layer_map(values):
        normalized: dict[str, list[int]] = {}
        for raw_layer, raw_indices in (values or {}).items():
            layer = int(raw_layer)
            if not 0 <= layer < n_layers:
                raise ValueError(f"mask layer {layer} is outside 0..{n_layers - 1}")
            indices = sorted({int(index) for index in raw_indices})
            if any(index < 0 for index in indices):
                raise ValueError("mask indices must be non-negative")
            if indices:
                normalized[str(layer)] = indices
        return normalized

    normalized_qk: dict[str, dict[str, list[int]]] = {}
    for raw_layer, projections in (qk_rows or {}).items():
        layer = int(raw_layer)
        if not 0 <= layer < n_layers:
            raise ValueError(f"mask layer {layer} is outside 0..{n_layers - 1}")
        unknown = set(projections) - {"q", "k"}
        if unknown:
            raise ValueError(f"unknown QK mask projections: {sorted(unknown)}")
        entry = {
            role: sorted({int(index) for index in projections.get(role, [])})
            for role in ("q", "k")
            if projections.get(role)
        }
        if any(index < 0 for rows in entry.values() for index in rows):
            raise ValueError("QK mask indices must be non-negative")
        if entry:
            normalized_qk[str(layer)] = entry

    manifest: dict[str, Any] = {
        "schema_version": MASK_SCHEMA,
        "n_layers": int(n_layers),
        "head_dim": int(head_dim),
        "dead_heads": layer_map(dead_heads),
        "mlp_channels": layer_map(mlp_channels),
        "qk_rows": normalized_qk,
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    return manifest


def verify_structural_masks(manifest: Mapping[str, Any]) -> dict[str, Any]:
    if manifest.get("schema_version") != MASK_SCHEMA:
        raise ValueError("unknown structural-mask schema")
    declared = manifest.get("manifest_sha256")
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    observed = canonical_sha256(body)
    if declared != observed:
        raise ValueError(
            f"structural-mask hash mismatch: expected {declared}, observed {observed}"
        )
    normalized = normalize_structural_masks(
        n_layers=int(manifest["n_layers"]),
        head_dim=int(manifest["head_dim"]),
        dead_heads=manifest.get("dead_heads", {}),
        mlp_channels=manifest.get("mlp_channels", {}),
        qk_rows=manifest.get("qk_rows", {}),
    )
    if normalized != dict(manifest):
        raise ValueError("structural-mask manifest is not canonical")
    return normalized


def _dense_weight(module: nn.Module | None, name: str) -> torch.Tensor:
    if module is None:
        raise ValueError(f"missing masked module {name}")
    weight = getattr(module, "weight", None)
    registered = getattr(module, "_parameters", {}).get("weight")
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError(f"{name}.weight is not a dense rank-2 tensor")
    if registered is not weight:
        raise ValueError(
            f"{name}.weight is computed/factored; R2 resume refuses a "
            "mask it cannot reapply to the owning parameter"
        )
    return weight


@torch.no_grad()
def apply_structural_masks(
    info,
    manifest: Mapping[str, Any],
) -> None:
    """Reapply dense v12 head/channel/QK masks after every repair write."""

    masks = verify_structural_masks(manifest)
    layers = list(info.layer_list)
    if len(layers) != masks["n_layers"]:
        raise ValueError(
            f"checkpoint mask has {masks['n_layers']} layers, model has {len(layers)}"
        )
    head_dim = int(masks["head_dim"])
    for layer_index, layer in enumerate(layers):
        key = str(layer_index)
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)

        channels = masks["mlp_channels"].get(key, [])
        if channels:
            _dense_weight(getattr(mlp, "gate_proj", None), f"L{layer_index}.gate_proj")[
                channels, :
            ] = 0
            _dense_weight(getattr(mlp, "up_proj", None), f"L{layer_index}.up_proj")[
                channels, :
            ] = 0
            _dense_weight(getattr(mlp, "down_proj", None), f"L{layer_index}.down_proj")[
                :, channels
            ] = 0

        for role, projection_name in (("q", "q_proj"), ("k", "k_proj")):
            rows = masks["qk_rows"].get(key, {}).get(role, [])
            if not rows:
                continue
            projection = getattr(attn, projection_name, None)
            _dense_weight(projection, f"L{layer_index}.{projection_name}")[rows, :] = 0
            bias = getattr(projection, "bias", None)
            if isinstance(bias, torch.Tensor):
                bias[rows] = 0

        for head in masks["dead_heads"].get(key, []):
            start, end = int(head) * head_dim, (int(head) + 1) * head_dim
            q_proj = getattr(attn, "q_proj", None)
            o_proj = getattr(attn, "o_proj", None)
            q_weight = _dense_weight(q_proj, f"L{layer_index}.q_proj")
            o_weight = _dense_weight(o_proj, f"L{layer_index}.o_proj")
            if end > q_weight.shape[0] or end > o_weight.shape[1]:
                raise IndexError(
                    f"dead head {head} is outside layer {layer_index} Q/O dimensions"
                )
            q_weight[start:end, :] = 0
            q_bias = getattr(q_proj, "bias", None)
            if isinstance(q_bias, torch.Tensor):
                q_bias[start:end] = 0
            o_weight[:, start:end] = 0


def configure_deterministic_runtime(seed: int) -> None:
    """Set the deterministic execution state frozen by Shannon R2."""

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = R2_VERDICT_EXECUTION[
        "cublas_workspace_config"
    ]
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, "cuda") and hasattr(
        torch.backends.cuda, "matmul"
    ):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def deterministic_runtime_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "float32_matmul_precision": (
            torch.get_float32_matmul_precision()
            if hasattr(torch, "get_float32_matmul_precision")
            else None
        ),
    }
    if hasattr(torch.backends, "cudnn"):
        state["cudnn"] = {
            "benchmark": bool(torch.backends.cudnn.benchmark),
            "deterministic": bool(torch.backends.cudnn.deterministic),
            "allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        }
    if hasattr(torch.backends, "cuda") and hasattr(
        torch.backends.cuda, "matmul"
    ):
        state["cuda_matmul_allow_tf32"] = bool(
            torch.backends.cuda.matmul.allow_tf32
        )
    return state


def _distribution_record_receipt(package: str) -> dict[str, Any] | None:
    try:
        distribution = importlib.metadata.distribution(package)
    except importlib.metadata.PackageNotFoundError:
        return None
    record_relative = next(
        (
            path
            for path in distribution.files or []
            if str(path).endswith(".dist-info/RECORD")
        ),
        None,
    )
    if record_relative is None:
        raise RuntimeError(f"installed distribution {package!r} has no RECORD")
    record_path = Path(distribution.locate_file(record_relative))
    declared_entries = []
    verified_entries = []
    installed_bytecode_entries = []
    unhashed_entry_receipts = []
    unhashed = 0
    with record_path.open(newline="", encoding="utf-8") as handle:
        for relative, declared, declared_size in csv.reader(handle):
            installed_path = Path(distribution.locate_file(relative))
            is_bytecode = installed_path.suffix == ".pyc"
            if not declared:
                unhashed += 1
                entry: dict[str, Any] = {
                    "path": relative,
                    "present": installed_path.is_file(),
                }
                if installed_path.is_file():
                    entry.update(
                        {
                            "bytes": installed_path.stat().st_size,
                            "sha256": file_sha256(installed_path),
                        }
                    )
                unhashed_entry_receipts.append(entry)
                continue
            algorithm, encoded = declared.split("=", 1)
            if algorithm != "sha256":
                raise RuntimeError(
                    f"{package} RECORD uses unsupported hash {algorithm}"
                )
            declared_entries.append(
                {
                    "path": relative,
                    "sha256_urlsafe": encoded,
                    "size": declared_size,
                }
            )
            if not installed_path.is_file():
                raise RuntimeError(
                    f"{package} RECORD entry is missing: {relative}"
                )
            observed_bytes = installed_path.stat().st_size
            observed_sha256 = file_sha256(installed_path)
            if is_bytecode:
                # Python or an installer may regenerate pyc bytes after wheel
                # installation, so the wheel declaration need not match.
                # Bind the executable bytes actually present instead of
                # excluding them or pretending the stale declaration is live.
                installed_bytecode_entries.append(
                    {
                        "path": relative,
                        "bytes": observed_bytes,
                        "sha256": observed_sha256,
                        "declared_sha256_urlsafe": encoded,
                        "declared_size": declared_size,
                    }
                )
                continue
            if declared_size and observed_bytes != int(declared_size):
                raise RuntimeError(
                    f"{package} RECORD size mismatch for {relative}: "
                    f"expected {declared_size}, observed {observed_bytes}"
                )
            observed_urlsafe = base64.urlsafe_b64encode(
                bytes.fromhex(observed_sha256)
            ).rstrip(b"=").decode("ascii")
            if observed_urlsafe != encoded:
                raise RuntimeError(
                    f"{package} RECORD hash mismatch for {relative}"
                )
            verified_entries.append(
                {
                    "path": relative,
                    "bytes": observed_bytes,
                    "sha256": observed_sha256,
                }
            )
    return {
        "version": distribution.version,
        "record_path": str(record_path.resolve()),
        "record_sha256": file_sha256(record_path),
        "record_bytes": record_path.stat().st_size,
        "declared_sha256_entries": len(declared_entries),
        "declared_entries_sha256": canonical_sha256(declared_entries),
        "verified_sha256_entries": len(verified_entries),
        "verified_entries_sha256": canonical_sha256(verified_entries),
        "installed_bytecode_entries": len(installed_bytecode_entries),
        "installed_bytecode_entries_sha256": canonical_sha256(
            installed_bytecode_entries
        ),
        "unhashed_entries": unhashed,
        "unhashed_entries_sha256": canonical_sha256(
            unhashed_entry_receipts
        ),
    }


def _installed_dependency_closure(
    packages: Sequence[str],
) -> tuple[str, ...]:
    """Resolve installed, active transitive requirements deterministically."""

    pending = [str(package) for package in packages]
    resolved: dict[str, str] = {}
    while pending:
        requested = pending.pop()
        normalized = canonicalize_name(requested)
        if normalized in resolved:
            continue
        try:
            distribution = importlib.metadata.distribution(requested)
        except importlib.metadata.PackageNotFoundError:
            resolved[normalized] = requested
            continue
        declared_name = str(
            distribution.metadata.get("Name") or requested
        )
        resolved[normalized] = declared_name
        for raw_requirement in distribution.requires or ():
            requirement = Requirement(raw_requirement)
            if requirement.marker is not None and not requirement.marker.evaluate(
                {"extra": ""}
            ):
                continue
            pending.append(requirement.name)
    return tuple(
        resolved[key] for key in sorted(resolved)
    )


def runtime_environment_receipt(
    *,
    lock_files: Mapping[str, str | Path] | None = None,
    packages: Sequence[str] = (
        "torch",
        "transformers",
        "accelerate",
        "safetensors",
        "numpy",
    ),
) -> dict[str, Any]:
    """Bind the runtime plus lockfiles whose wheel hashes define the build."""

    root_packages = tuple(str(package) for package in packages)
    resolved_packages = _installed_dependency_closure(root_packages)
    versions: dict[str, str | None] = {}
    distribution_records: dict[str, Any] = {}
    for package in resolved_packages:
        try:
            versions[str(package)] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[str(package)] = None
        distribution_records[str(package)] = _distribution_record_receipt(
            str(package)
        )
    locks = {}
    for name, raw_path in sorted((lock_files or {}).items()):
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        locks[str(name)] = {
            "path": str(path.resolve()),
            "sha256": file_sha256(path),
            "bytes": path.stat().st_size,
        }
    receipt: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "root_packages": list(root_packages),
        "resolved_packages": list(resolved_packages),
        "packages": versions,
        "cuda": {
            "torch_cuda": torch.version.cuda,
            "cudnn": (
                torch.backends.cudnn.version()
                if torch.backends.cudnn.is_available()
                else None
            ),
            "device_count": (
                torch.cuda.device_count() if torch.cuda.is_available() else 0
            ),
            "devices": (
                [
                    {
                        "index": index,
                        "name": torch.cuda.get_device_name(index),
                        "capability": list(
                            torch.cuda.get_device_capability(index)
                        ),
                        "total_memory": int(
                            torch.cuda.get_device_properties(index).total_memory
                        ),
                        "uuid": str(
                            getattr(
                                torch.cuda.get_device_properties(index),
                                "uuid",
                                "",
                            )
                            or ""
                        ),
                    }
                    for index in range(torch.cuda.device_count())
                ]
                if torch.cuda.is_available()
                else []
            ),
        },
        "lock_files": locks,
        "distribution_records": distribution_records,
        "determinism": deterministic_runtime_state(),
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    return receipt


def verify_current_runtime(expected: Mapping[str, Any]) -> None:
    """Refuse resume when the executable environment changed.

    Lockfile bytes are already bound by the checkpoint.  Here we compare the
    runtime facts that can affect numerical execution.
    """

    declared = expected.get("receipt_sha256")
    observed_declared = canonical_sha256(
        {key: value for key, value in expected.items() if key != "receipt_sha256"}
    )
    if declared != observed_declared:
        raise ValueError("expected environment receipt is malformed")
    expected_locks = expected.get("lock_files", {})
    lock_files = {
        str(name): str(record["path"])
        for name, record in expected_locks.items()
    }
    current = runtime_environment_receipt(
        lock_files=lock_files,
        packages=tuple(
            expected.get(
                "root_packages",
                expected.get("packages", {}).keys(),
            )
        ),
    )
    mismatches = {}
    for key in (
        "python",
        "platform",
        "root_packages",
        "resolved_packages",
        "packages",
        "cuda",
        "lock_files",
        "distribution_records",
        "determinism",
    ):
        if current.get(key) != expected.get(key):
            mismatches[key] = {
                "expected": expected.get(key),
                "observed": current.get(key),
            }
    if mismatches:
        raise RuntimeError(f"runtime does not match frozen environment: {mismatches}")


def _directory_files(root: Path) -> list[Path]:
    return sorted(
        (path for path in root.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(root).as_posix(),
    )


def _file_manifest(root: Path, *, exclude: set[str] | None = None) -> dict[str, Any]:
    excluded = exclude or set()
    records = {}
    for path in _directory_files(root):
        relative = path.relative_to(root).as_posix()
        if relative in excluded:
            continue
        records[relative] = {
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
    return records


def directory_file_receipt(
    root: str | Path,
    *,
    exclude: set[str] | None = None,
) -> dict[str, Any]:
    base = Path(root)
    files = _file_manifest(base, exclude=exclude)
    receipt: dict[str, Any] = {
        "schema_version": FILE_RECEIPT_SCHEMA,
        "files": files,
        "file_count": len(files),
        "total_bytes": sum(row["bytes"] for row in files.values()),
    }
    receipt["aggregate_sha256"] = canonical_sha256(receipt)
    return receipt


def source_tree_receipt(
    root: str | Path,
    *,
    include_roots: Sequence[str] = (
        "clr_optimize/clr_optimize",
        "scripts/analysis",
    ),
    include_files: Sequence[str] = (
        "scripts/full_pipeline_a100.py",
        "scripts/channel_prune_a100.py",
    ),
) -> dict[str, Any]:
    base = Path(root).resolve()
    selected: set[Path] = set()
    for relative in include_roots:
        directory = base / relative
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        selected.update(
            path
            for path in directory.rglob("*.py")
            if path.is_file() and "__pycache__" not in path.parts
        )
    for relative in include_files:
        path = base / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        selected.add(path)
    files = {
        path.relative_to(base).as_posix(): {
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in sorted(
            selected,
            key=lambda path: path.relative_to(base).as_posix(),
        )
    }
    receipt: dict[str, Any] = {
        "schema_version": SOURCE_TREE_SCHEMA,
        "root": str(base),
        "files": files,
        "file_count": len(files),
    }
    receipt["aggregate_sha256"] = canonical_sha256(receipt)
    return receipt


def verify_source_tree_receipt(
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    if expected.get("schema_version") != SOURCE_TREE_SCHEMA:
        raise ValueError("unknown local-source-tree schema")
    declared = expected.get("aggregate_sha256")
    observed_declared = canonical_sha256(
        {
            key: value
            for key, value in expected.items()
            if key != "aggregate_sha256"
        }
    )
    if declared != observed_declared:
        raise ValueError("local-source-tree receipt hash mismatch")
    observed = source_tree_receipt(expected["root"])
    if observed != dict(expected):
        expected_files = expected.get("files", {})
        observed_files = observed.get("files", {})
        changed = sorted(
            name
            for name in set(expected_files).intersection(observed_files)
            if expected_files[name] != observed_files[name]
        )
        raise RuntimeError(
            "local Shannon source tree changed: "
            f"missing={sorted(set(expected_files) - set(observed_files))[:5]}, "
            f"extra={sorted(set(observed_files) - set(expected_files))[:5]}, "
            f"changed={changed[:5]}"
        )
    return observed


def r2_execution_receipt(
    root: str | Path,
    runner_path: str | Path,
    *,
    device: str,
    device_map: Mapping[str, Any] | str | None,
    torch_dtype: str,
    seed: int,
    device_topology: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Bind the actual runner, recursive local sources, and load semantics."""

    base = Path(root).resolve()
    runner = Path(runner_path).resolve()
    try:
        runner_relative = runner.relative_to(base).as_posix()
    except ValueError as exc:
        raise ValueError("R2 runner must live below the frozen source root") from exc
    if not runner.is_file():
        raise FileNotFoundError(runner)
    normalized_map = (
        None
        if device_map in (None, "", "none", "None")
        else parse_explicit_device_map(device_map)
    )
    if device_topology is None:
        topology = (
            [
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "capability": list(
                        torch.cuda.get_device_capability(index)
                    ),
                    "total_memory": int(
                        torch.cuda.get_device_properties(index).total_memory
                    ),
                    "uuid": str(
                        getattr(
                            torch.cuda.get_device_properties(index),
                            "uuid",
                            "",
                        )
                        or ""
                    ),
                }
                for index in range(torch.cuda.device_count())
            ]
            if torch.cuda.is_available()
            else []
        )
    else:
        topology = [dict(row) for row in device_topology]
    receipt: dict[str, Any] = {
        "schema_version": EXECUTION_SCHEMA,
        "runner_path": str(runner),
        "runner_relative_path": runner_relative,
        "runner_sha256": file_sha256(runner),
        "source_tree": source_tree_receipt(base),
        "load": {
            "device": str(device),
            "device_map": normalized_map,
            "device_topology": topology,
            "torch_dtype": str(torch_dtype),
        },
        "determinism": {
            "deterministic_algorithms": True,
            "cublas_workspace_config": R2_VERDICT_EXECUTION[
                "cublas_workspace_config"
            ],
            "allow_tf32": False,
            "seed": int(seed),
        },
    }
    receipt["execution_sha256"] = canonical_sha256(receipt)
    return receipt


def verify_r2_execution_receipt(
    expected: Mapping[str, Any],
    *,
    actual_runner_path: str | Path | None = None,
) -> dict[str, Any]:
    if expected.get("schema_version") != EXECUTION_SCHEMA:
        raise ValueError("unknown Shannon R2 execution schema")
    declared = expected.get("execution_sha256")
    observed_declared = canonical_sha256(
        {
            key: value
            for key, value in expected.items()
            if key != "execution_sha256"
        }
    )
    if declared != observed_declared:
        raise ValueError("Shannon R2 execution receipt hash mismatch")
    runner = Path(str(expected.get("runner_path", ""))).resolve()
    if actual_runner_path is not None and runner != Path(actual_runner_path).resolve():
        raise RuntimeError(
            "the executing Shannon runner differs from the contract runner"
        )
    if not runner.is_file():
        raise FileNotFoundError(runner)
    if file_sha256(runner) != expected.get("runner_sha256"):
        raise RuntimeError("the executing Shannon runner bytes changed")
    tree = verify_source_tree_receipt(expected.get("source_tree", {}))
    root = Path(tree["root"]).resolve()
    if runner.relative_to(root).as_posix() != expected.get(
        "runner_relative_path"
    ):
        raise ValueError("runner path is outside its frozen source-tree identity")
    load = expected.get("load", {})
    device_map = load.get("device_map")
    if device_map is not None:
        normalized = parse_explicit_device_map(device_map)
        if normalized != dict(device_map):
            raise ValueError("execution receipt device map is not canonical")
        if not torch.cuda.is_available():
            raise RuntimeError("frozen explicit CUDA placement has no CUDA runtime")
        current_topology = [
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "capability": list(torch.cuda.get_device_capability(index)),
                "total_memory": int(
                    torch.cuda.get_device_properties(index).total_memory
                ),
                "uuid": str(
                    getattr(torch.cuda.get_device_properties(index), "uuid", "")
                    or ""
                ),
            }
            for index in range(torch.cuda.device_count())
        ]
        if current_topology != list(load.get("device_topology", [])):
            raise RuntimeError(
                "current CUDA topology differs from the frozen explicit placement"
            )
        available = {f"cuda:{row['index']}" for row in current_topology}
        if not set(normalized.values()) <= available:
            raise RuntimeError("explicit device map names an unavailable CUDA device")
    return dict(expected)


def loaded_model_tensor_receipt(
    model: nn.Module,
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    """Hash the exact checkpoint tensors after the HF loader has materialized them."""

    expected_names = [str(row["name"]) for row in expected.get("tensors", [])]
    state = model.state_dict()
    missing = sorted(set(expected_names) - set(state))
    if missing:
        raise ValueError(
            f"loaded model is missing checkpoint tensors: {missing[:5]}"
        )
    observed = state_dict_tensor_receipt(
        {name: state[name] for name in expected_names}
    )
    verify_tensor_receipt(expected, observed)
    return observed


def freeze_boundary_receipt(
    *,
    pipeline_recipe: Mapping[str, Any],
    pipeline_arguments: Mapping[str, Any],
    structural_mask_sha256: str,
    pre_recovery_eval_ce: float,
    completed_stages: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not _is_sha256(structural_mask_sha256):
        raise ValueError("boundary requires an exact structural-mask SHA-256")
    if not math.isfinite(float(pre_recovery_eval_ce)):
        raise ValueError("boundary pre-recovery CE must be finite")
    receipt: dict[str, Any] = {
        "schema_version": BOUNDARY_SCHEMA,
        "name": "post-compression-mask-enforced-pre-stage-11-v1",
        "structural_masks_applied": True,
        "structural_mask_sha256": structural_mask_sha256,
        "pre_recovery_eval_ce": float(pre_recovery_eval_ce),
        "pipeline_recipe": dict(pipeline_recipe),
        "pipeline_arguments_sha256": canonical_sha256(
            dict(pipeline_arguments)
        ),
        "completed_stages_sha256": canonical_sha256(list(completed_stages)),
    }
    receipt["boundary_sha256"] = canonical_sha256(receipt)
    return receipt


def verify_boundary_receipt(
    value: Mapping[str, Any],
    *,
    expected_mask_sha256: str | None = None,
) -> dict[str, Any]:
    if value.get("schema_version") != BOUNDARY_SCHEMA:
        raise ValueError("unknown pre-recovery boundary schema")
    declared = value.get("boundary_sha256")
    observed = canonical_sha256(
        {key: item for key, item in value.items() if key != "boundary_sha256"}
    )
    if declared != observed:
        raise ValueError("pre-recovery boundary receipt hash mismatch")
    if (
        value.get("name") != "post-compression-mask-enforced-pre-stage-11-v1"
        or value.get("structural_masks_applied") is not True
    ):
        raise ValueError("checkpoint is not at the frozen pre-Stage-11 boundary")
    if expected_mask_sha256 is not None and (
        value.get("structural_mask_sha256") != expected_mask_sha256
    ):
        raise ValueError("boundary receipt names a different structural mask")
    if not math.isfinite(float(value.get("pre_recovery_eval_ce", math.nan))):
        raise ValueError("boundary pre-recovery CE is not finite")
    if not isinstance(value.get("pipeline_recipe"), Mapping):
        raise ValueError("boundary has no canonical pipeline recipe")
    if not _is_sha256(value.get("pipeline_arguments_sha256")):
        raise ValueError("boundary has no full pipeline-argument receipt")
    return dict(value)


def create_frozen_checkpoint(
    checkpoint_dir: str | Path,
    *,
    model,
    tokenizer=None,
    calibration_files: Mapping[str, str | Path],
    structural_masks: Mapping[str, Any],
    seed: int,
    recovery_targets: Sequence[str],
    provenance: Mapping[str, Any],
    environment: Mapping[str, Any],
) -> dict[str, Any]:
    """Atomically save an immutable, resumable pre-recovery checkpoint.

    ``model`` and ``tokenizer`` only need ``save_pretrained`` methods, making
    this seam testable without downloading a transformer.
    """

    destination = Path(checkpoint_dir)
    if destination.exists():
        raise FileExistsError(
            f"refusing to overwrite frozen checkpoint {destination}"
        )
    if not calibration_files:
        raise ValueError("at least one pinned calibration file is required")
    masks = verify_structural_masks(structural_masks)
    targets = [str(value) for value in recovery_targets]
    if not targets or len(targets) != len(set(targets)):
        raise ValueError("recovery_targets must be non-empty and unique")
    if environment.get("receipt_sha256") != canonical_sha256(
        {
            key: value
            for key, value in environment.items()
            if key != "receipt_sha256"
        }
    ):
        raise ValueError("environment receipt is absent or invalid")
    boundary = verify_boundary_receipt(
        provenance.get("boundary", {}),
        expected_mask_sha256=masks["manifest_sha256"],
    )
    if boundary.get("completed_stages_sha256") != canonical_sha256(
        provenance.get("completed_stages", [])
    ):
        raise ValueError(
            "boundary receipt does not bind provenance.completed_stages"
        )
    if boundary.get("pipeline_arguments_sha256") != canonical_sha256(
        provenance.get("pipeline_arguments", {})
    ):
        raise ValueError(
            "boundary receipt does not bind provenance.pipeline_arguments"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent)
    )
    try:
        model_dir = temporary / "model"
        model_dir.mkdir()
        model.save_pretrained(str(model_dir), safe_serialization=True)
        if tokenizer is not None:
            tokenizer.save_pretrained(str(model_dir))
        tensor_receipt = safetensors_directory_receipt(model_dir)

        inputs_dir = temporary / "inputs"
        inputs_dir.mkdir()
        input_records = {}
        for name, raw_source in sorted(calibration_files.items()):
            if not name or Path(name).name != name:
                raise ValueError(
                    "calibration file keys must be plain filenames, "
                    f"got {name!r}"
                )
            source = Path(raw_source)
            if not source.is_file():
                raise FileNotFoundError(source)
            target = inputs_dir / name
            shutil.copyfile(source, target)
            input_records[name] = {
                "sha256": file_sha256(target),
                "bytes": target.stat().st_size,
            }

        (temporary / "structural_masks.json").write_text(
            json.dumps(masks, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (temporary / "environment.json").write_text(
            json.dumps(dict(environment), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        manifest: dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA,
            "seed": int(seed),
            "recovery_targets": targets,
            "model_subdir": "model",
            "calibration_inputs": input_records,
            "structural_mask_sha256": masks["manifest_sha256"],
            "environment_sha256": environment["receipt_sha256"],
            "tensor_receipt": tensor_receipt,
            "provenance": {**dict(provenance), "boundary": boundary},
        }
        manifest["files"] = _file_manifest(
            temporary,
            exclude={"checkpoint_manifest.json"},
        )
        manifest["manifest_sha256"] = canonical_sha256(manifest)
        (temporary / "checkpoint_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        rename_directory_noreplace(temporary, destination)
        temporary = None
        return manifest
    finally:
        if temporary is not None and temporary.exists():
            shutil.rmtree(temporary)


def verify_frozen_checkpoint(
    checkpoint_dir: str | Path,
    *,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    root = Path(checkpoint_dir)
    manifest_path = root / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("unknown frozen-checkpoint schema")
    declared = manifest.get("manifest_sha256")
    observed = canonical_sha256(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    )
    if declared != observed:
        raise ValueError(
            f"checkpoint manifest hash mismatch: expected {declared}, observed {observed}"
        )
    if expected_manifest_sha256 is not None and declared != expected_manifest_sha256:
        raise ValueError(
            f"wrong checkpoint manifest: expected {expected_manifest_sha256}, "
            f"observed {declared}"
        )

    observed_files = _file_manifest(root, exclude={"checkpoint_manifest.json"})
    if manifest.get("files") != observed_files:
        expected_names = set(manifest.get("files", {}))
        actual_names = set(observed_files)
        changed = sorted(
            name
            for name in expected_names.intersection(actual_names)
            if manifest["files"][name] != observed_files[name]
        )
        raise ValueError(
            "checkpoint file receipt mismatch: "
            f"missing={sorted(expected_names - actual_names)}, "
            f"extra={sorted(actual_names - expected_names)}, "
            f"changed={changed}"
        )

    masks = json.loads((root / "structural_masks.json").read_text(encoding="utf-8"))
    verify_structural_masks(masks)
    if masks["manifest_sha256"] != manifest.get("structural_mask_sha256"):
        raise ValueError("checkpoint points at a different structural-mask manifest")
    checkpoint_provenance = manifest.get("provenance", {})
    boundary = verify_boundary_receipt(
        checkpoint_provenance.get("boundary", {}),
        expected_mask_sha256=masks["manifest_sha256"],
    )
    if boundary.get("completed_stages_sha256") != canonical_sha256(
        checkpoint_provenance.get("completed_stages", [])
    ):
        raise ValueError(
            "checkpoint boundary does not bind provenance.completed_stages"
        )
    if boundary.get("pipeline_arguments_sha256") != canonical_sha256(
        checkpoint_provenance.get("pipeline_arguments", {})
    ):
        raise ValueError(
            "checkpoint boundary does not bind provenance.pipeline_arguments"
        )
    environment = json.loads((root / "environment.json").read_text(encoding="utf-8"))
    environment_sha = canonical_sha256(
        {key: value for key, value in environment.items() if key != "receipt_sha256"}
    )
    if (
        environment.get("receipt_sha256") != environment_sha
        or environment_sha != manifest.get("environment_sha256")
    ):
        raise ValueError("checkpoint environment receipt mismatch")
    observed_tensors = safetensors_directory_receipt(root / manifest["model_subdir"])
    verify_tensor_receipt(manifest["tensor_receipt"], observed_tensors)
    return manifest


@dataclass
class ResumedCheckpoint:
    model: Any
    tokenizer: Any
    manifest: dict[str, Any]
    root: Path


def resume_frozen_checkpoint(
    checkpoint_dir: str | Path,
    *,
    model_loader: Callable[[Path], Any],
    tokenizer_loader: Callable[[Path], Any] | None = None,
    expected_manifest_sha256: str | None = None,
    verified_manifest: Mapping[str, Any] | None = None,
) -> ResumedCheckpoint:
    """Verify every byte first, then invoke caller-supplied model loaders.

    A caller that just completed :func:`verify_frozen_checkpoint` may pass
    its returned manifest to avoid hashing a multi-shard checkpoint twice.
    """

    root = Path(checkpoint_dir)
    if verified_manifest is None:
        manifest = verify_frozen_checkpoint(
            root,
            expected_manifest_sha256=expected_manifest_sha256,
        )
    else:
        manifest = dict(verified_manifest)
        declared = manifest.get("manifest_sha256")
        observed = canonical_sha256(
            {
                key: value
                for key, value in manifest.items()
                if key != "manifest_sha256"
            }
        )
        if (
            manifest.get("schema_version") != CHECKPOINT_SCHEMA
            or declared != observed
        ):
            raise ValueError("preverified checkpoint manifest is malformed")
        if (
            expected_manifest_sha256 is not None
            and declared != expected_manifest_sha256
        ):
            raise ValueError("preverified checkpoint has the wrong identity")
    model_dir = root / manifest["model_subdir"]
    model = model_loader(model_dir)
    tokenizer = tokenizer_loader(model_dir) if tokenizer_loader is not None else None
    return ResumedCheckpoint(
        model=model,
        tokenizer=tokenizer,
        manifest=manifest,
        root=root,
    )


def capture_parameter_snapshot(
    model: nn.Module,
    *,
    target_patterns: Sequence[str],
) -> dict[str, torch.Tensor]:
    """Clone the exact selected parameter state to CPU before an arm runs."""

    patterns = [str(pattern) for pattern in target_patterns]
    if not patterns:
        raise ValueError("target_patterns must not be empty")
    selected = {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if any(pattern in name for pattern in patterns)
    }
    if not selected:
        raise ValueError(f"no parameters matched {patterns}")
    return selected


def _parameter_delta_row(
    name: str,
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    chunk_elements: int,
) -> dict[str, Any]:
    if first.shape != second.shape or first.dtype != second.dtype:
        raise ValueError(
            f"target parameter structure changed for {name}: "
            f"{tuple(first.shape)} {first.dtype} -> "
            f"{tuple(second.shape)} {second.dtype}"
        )
    delta_sq = 0.0
    before_sq = 0.0
    after_sq = 0.0
    max_abs = 0.0
    changed = 0
    first_flat = first.detach().reshape(-1)
    second_flat = second.detach().reshape(-1)
    for start in range(0, first_flat.numel(), int(chunk_elements)):
        stop = start + int(chunk_elements)
        a_native = first_flat[start:stop].to(device="cpu")
        b_native = second_flat[start:stop].to(device="cpu")
        changed += int(torch.count_nonzero(a_native.ne(b_native)))
        a = a_native.float()
        b = b_native.float()
        delta = b - a
        delta_sq += float(torch.dot(delta, delta))
        before_sq += float(torch.dot(a, a))
        after_sq += float(torch.dot(b, b))
        max_abs = max(
            max_abs,
            float(delta.abs().max()) if delta.numel() else 0.0,
        )
    return {
        "name": str(name),
        "dtype": _dtype_name(first),
        "shape": [int(dim) for dim in first.shape],
        "before_sha256": tensor_sha256(first),
        "after_sha256": tensor_sha256(second),
        "before_l2": math.sqrt(before_sq),
        "after_l2": math.sqrt(after_sq),
        "delta_l2": math.sqrt(delta_sq),
        "relative_delta_l2": math.sqrt(delta_sq)
        / max(math.sqrt(before_sq), 1e-30),
        "delta_max_abs": max_abs,
        "changed_elements": changed,
    }


def _finish_parameter_delta_receipt(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    ordered = [dict(row) for row in rows]
    total_delta_sq = sum(float(row["delta_l2"]) ** 2 for row in ordered)
    total_before_sq = sum(float(row["before_l2"]) ** 2 for row in ordered)
    receipt: dict[str, Any] = {
        "schema_version": PARAMETER_DELTA_SCHEMA,
        "target_count": len(ordered),
        "changed_elements": sum(
            int(row["changed_elements"]) for row in ordered
        ),
        "global_delta_l2": math.sqrt(total_delta_sq),
        "global_relative_delta_l2": math.sqrt(total_delta_sq)
        / max(math.sqrt(total_before_sq), 1e-30),
        "parameters": ordered,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    return receipt


def parameter_delta_receipt(
    model: nn.Module,
    before: Mapping[str, torch.Tensor],
    *,
    chunk_elements: int = 1 << 20,
) -> dict[str, Any]:
    """Measure exact before/after hashes and numerically stable update norms."""

    current = dict(model.named_parameters())
    rows = []
    for name in sorted(before):
        if name not in current:
            raise ValueError(f"target parameter disappeared after recovery: {name}")
        rows.append(
            _parameter_delta_row(
                name,
                before[name],
                current[name],
                chunk_elements=int(chunk_elements),
            )
        )
    return _finish_parameter_delta_receipt(rows)


def recovery_result_receipt(result: Any) -> dict[str, Any]:
    """Preserve full recovery trajectories instead of only first/last points."""

    raw = asdict(result) if is_dataclass(result) else dict(result)
    required = {
        "baseline_loss",
        "pre_recovery_loss",
        "post_recovery_loss",
        "recovery_pct",
        "n_cycles",
        "n_steps",
        "loss_trajectory",
        "coherence_capital_trajectory",
        "phase_trajectory",
        "lambda2_trajectory",
        "gate_rollbacks",
        "knowledge_gate_rollbacks",
        "knowledge_gate_pre",
        "knowledge_gate_post",
        "knowledge_gate_reference",
        "acceptance_loss",
        "projection_bypass",
        "time_sec",
    }
    missing = sorted(required - set(raw))
    if missing:
        raise ValueError(f"recovery result is missing measurements: {missing}")
    # Round-trip through strict canonical JSON to reject tensors and NaNs.
    return json.loads(canonical_json_bytes(raw))


def r2_arm_plan(contract: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the preregistered arm plan after validating its frozen inputs."""

    validate_r2_contract(contract, verify_files=False)
    extra_rank = int(contract["recovery"]["protective_basis_rank"])
    common = {
        "checkpoint_manifest_sha256": contract["checkpoint"]["manifest_sha256"],
        "seed": int(contract["recovery"]["seed"]),
        "protective_lambda": 0.0,
        "projection_bypass": False,
    }
    return [
        {
            **common,
            "arm_id": "generic-a",
            "basis": "generic",
            "protective_basis_rank": 0,
            "knowledge_gate": False,
            "duplicate_of": "generic-b",
        },
        {
            **common,
            "arm_id": "generic-b",
            "basis": "generic",
            "protective_basis_rank": 0,
            "knowledge_gate": False,
            "duplicate_of": "generic-a",
        },
        {
            **common,
            "arm_id": "generic-rank-control",
            "basis": "generic-residual-control",
            "protective_basis_rank": extra_rank,
            "knowledge_gate": False,
            "duplicate_of": None,
        },
        {
            **common,
            "arm_id": "protective-residual",
            "basis": "protective-residual-union",
            "protective_basis_rank": extra_rank,
            "knowledge_gate": False,
            "duplicate_of": None,
        },
        {
            **common,
            "arm_id": "unprojected-recovery-control",
            "basis": "unprojected-recovery",
            "protective_basis_rank": 0,
            "knowledge_gate": False,
            "projection_bypass": True,
            "duplicate_of": None,
        },
        {
            **common,
            "arm_id": "guarded-generic-rank-control",
            "basis": "generic-residual-control",
            "protective_basis_rank": extra_rank,
            "knowledge_gate": True,
            "source_arm_id": "generic-rank-control",
            "duplicate_of": None,
        },
        {
            **common,
            "arm_id": "guarded-protective-residual",
            "basis": "protective-residual-union",
            "protective_basis_rank": extra_rank,
            "knowledge_gate": True,
            "source_arm_id": "protective-residual",
            "duplicate_of": None,
        },
    ]


def _validate_r2_contract_v1(
    contract: Mapping[str, Any],
    *,
    verify_files: bool = True,
) -> dict[str, Any]:
    """Validate scope, hashes, datasets, environment, and frozen R2 knobs."""

    value = dict(contract)
    if value.get("schema_version") != CONTRACT_SCHEMA:
        raise ValueError("unknown Shannon R2 contract schema")
    declared = value.get("contract_sha256")
    observed = canonical_sha256(
        {key: item for key, item in value.items() if key != "contract_sha256"}
    )
    if declared != observed:
        raise ValueError(
            f"R2 contract hash mismatch: expected {declared}, observed {observed}"
        )
    scope = value.get("scope")
    if scope not in {R2_HARNESS_SCOPE, R2_VERDICT_SCOPE}:
        raise ValueError(f"unknown R2 evidence scope {scope!r}")

    checkpoint = value.get("checkpoint", {})
    if not _is_sha256(checkpoint.get("manifest_sha256")):
        raise ValueError("checkpoint.manifest_sha256 must be an exact SHA-256")
    model = value.get("model", {})
    parameter_count = int(model.get("parameter_count", 0))
    if scope == R2_VERDICT_SCOPE and parameter_count < 20_000_000_000:
        raise ValueError(
            "the checkpoint-specific 26B verdict requires a declared "
            "parameter_count >= 20B; a proxy run cannot carry this scope"
        )
    if scope == R2_HARNESS_SCOPE and parameter_count >= 20_000_000_000:
        raise ValueError("26B runs must not be labelled as the 360M harness")

    recovery = value.get("recovery", {})
    fixed = {
        "mode": "clr-a9",
        "protective_lambda": 0.0,
        "protective_basis_rank": 16,
        "recovery_targets": ["o_proj.weight", "q_proj.weight"],
    }
    for key, expected in fixed.items():
        if recovery.get(key) != expected:
            raise ValueError(
                f"R2 recovery.{key} is frozen to {expected!r}, "
                f"got {recovery.get(key)!r}"
            )
    if int(recovery.get("seed", -1)) < 0:
        raise ValueError("R2 recovery seed must be non-negative")
    for key in (
        "n_cycles",
        "steps_per_cycle",
        "casimir_rank",
        "casimir_basis_batches",
        "protective_basis_batches",
        "knowledge_gate_check_every",
    ):
        if int(recovery.get(key, 0)) <= 0:
            raise ValueError(f"R2 recovery.{key} must be positive")
    if float(recovery.get("eta", 0.0)) <= 0.0:
        raise ValueError("R2 recovery.eta must be positive")
    if recovery.get("legality_gate") is not True:
        raise ValueError("R2 recovery.legality_gate is frozen on")
    if scope == R2_VERDICT_SCOPE:
        scientific_fixed = {
            "n_cycles": 3,
            "steps_per_cycle": 140,
            "eta": 1e-5,
            "optimizer": "adam",
            "recovery_band_size": None,
            "casimir_rank": 64,
            "casimir_basis_batches": 2,
            "protective_basis_batches": 2,
            "knowledge_gate_check_every": 10,
        }
        for key, expected in scientific_fixed.items():
            if recovery.get(key) != expected:
                raise ValueError(
                    f"26B R2 recovery.{key} is frozen to {expected!r}, "
                    f"got {recovery.get(key)!r}"
                )

    evaluation = value.get("evaluation", {})
    frozen_evaluation = {
        "sentinel_fraction": 0.5,
        "knowledge_max_length": 256,
        "generation_max_new_tokens": 64,
    }
    for key, expected in frozen_evaluation.items():
        if evaluation.get(key) != expected:
            raise ValueError(f"R2 evaluation.{key} is frozen to {expected!r}")
    diagnostics = value.get("diagnostics", {})
    frozen_diagnostics = {
        "layer_band_size": 4,
        "gradient_batches": 2,
    }
    for key, expected in frozen_diagnostics.items():
        if diagnostics.get(key) != expected:
            raise ValueError(f"R2 diagnostics.{key} is frozen to {expected!r}")

    thresholds = value.get("thresholds", {})
    required_thresholds = {
        "max_generic_ppl_relative_regression": 0.01,
        "min_heldout_recall_absolute_gain": 0.05,
        "min_heldout_margin_gain": 0.05,
        "max_heldout_nll_increase": 0.0,
        "min_protective_retention_gain": 0.05,
    }
    for key, expected in required_thresholds.items():
        if thresholds.get(key) != expected:
            raise ValueError(f"R2 threshold {key} is frozen to {expected}")

    inputs = value.get("inputs", {})
    required_inputs = (
        "calibration_corpus",
        "calibration_manifest",
        "protective_cache",
        "knowledge_gate_jsonl",
        "generic_eval_manifest",
        "environment_receipt",
        "evaluation_harness",
    )
    for name in required_inputs:
        entry = inputs.get(name)
        if not isinstance(entry, Mapping):
            raise ValueError(f"R2 contract is missing inputs.{name}")
        if not _is_sha256(entry.get("sha256")):
            raise ValueError(f"inputs.{name}.sha256 is not an exact SHA-256")
        path_text = str(entry.get("path", ""))
        if not path_text or "REQUIRED" in path_text.upper():
            raise ValueError(f"inputs.{name}.path is unresolved")
        if verify_files:
            path = Path(path_text)
            if not path.is_file():
                raise FileNotFoundError(path)
            observed_file = file_sha256(path)
            if observed_file != entry["sha256"]:
                raise ValueError(
                    f"inputs.{name} hash mismatch: "
                    f"expected {entry['sha256']}, observed {observed_file}"
                )
    if verify_files:
        checkpoint_manifest = verify_frozen_checkpoint(
            checkpoint["path"],
            expected_manifest_sha256=checkpoint["manifest_sha256"],
        )
        if int(checkpoint_manifest["seed"]) != int(recovery["seed"]):
            raise ValueError("contract seed differs from frozen checkpoint seed")
        if checkpoint_manifest["recovery_targets"] != recovery["recovery_targets"]:
            raise ValueError(
                "contract recovery targets differ from frozen checkpoint targets"
            )
        checkpoint_model = checkpoint_manifest.get("provenance", {}).get(
            "source_model"
        )
        if checkpoint_model != model.get("id"):
            raise ValueError(
                f"contract model {model.get('id')!r} differs from checkpoint "
                f"source {checkpoint_model!r}"
            )
        checkpoint_parameter_count = int(
            checkpoint_manifest["tensor_receipt"]["total_elements"]
        )
        if checkpoint_parameter_count != parameter_count:
            raise ValueError(
                "contract parameter_count differs from the exact checkpoint "
                f"tensor element count ({parameter_count} != "
                f"{checkpoint_parameter_count})"
            )
        if (
            scope == R2_VERDICT_SCOPE
            and checkpoint_parameter_count < 20_000_000_000
        ):
            raise ValueError(
                "checkpoint tensor receipt is below 20B elements; it cannot "
                "carry the checkpoint-specific 26B verdict"
            )
        frozen_inputs = checkpoint_manifest.get("calibration_inputs", {})
        for contract_name, frozen_name in (
            ("calibration_corpus", "self_distill_cal.txt"),
            ("calibration_manifest", "self_distill_cal.manifest.json"),
        ):
            if (
                frozen_inputs.get(frozen_name, {}).get("sha256")
                != inputs[contract_name]["sha256"]
            ):
                raise ValueError(
                    f"contract {contract_name} is not the checkpoint's "
                    f"frozen {frozen_name}"
                )
        checkpoint_environment_path = (
            Path(checkpoint["path"]) / "environment.json"
        )
        if (
            file_sha256(checkpoint_environment_path)
            != inputs["environment_receipt"]["sha256"]
        ):
            raise ValueError(
                "contract environment receipt is not the checkpoint environment"
            )

        from clr_optimize.protective import (
            load_protective_cache,
            validate_protective_cache,
        )
        from clr_optimize.shannon_calibration import (
            KnowledgeExample,
            deterministic_knowledge_split,
            verify_pinned_calibration,
        )

        calibration_manifest = verify_pinned_calibration(
            inputs["calibration_corpus"]["path"],
            inputs["calibration_manifest"]["path"],
        )
        if int(calibration_manifest.get("seed", -1)) != int(recovery["seed"]):
            raise ValueError(
                "calibration manifest seed differs from the R2 contract"
            )
        protective_cache = load_protective_cache(
            inputs["protective_cache"]["path"]
        )
        validate_protective_cache(
            protective_cache,
            expected_model_identity=calibration_manifest.get("model"),
            expected_tokenizer_identity=calibration_manifest.get("tokenizer"),
        )

        knowledge_rows = []
        with Path(inputs["knowledge_gate_jsonl"]["path"]).open(
            encoding="utf-8"
        ) as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if any(
                    key not in row or not str(row[key])
                    for key in ("id", "prompt", "answer")
                ):
                    raise ValueError(
                        f"knowledge JSONL row {line_number} requires "
                        "non-empty id, prompt, and answer"
                    )
                knowledge_rows.append(row)
        minimum = 100 if scope == R2_VERDICT_SCOPE else 2
        if len(knowledge_rows) < minimum:
            raise ValueError(
                f"{scope} requires at least {minimum} answer-labelled facts"
            )
        ids = [str(row["id"]) for row in knowledge_rows]
        prompts = [str(row["prompt"]) for row in knowledge_rows]
        if len(set(ids)) != len(ids) or len(set(prompts)) != len(prompts):
            raise ValueError("knowledge ids and exact prompts must be unique")
        _, heldout = deterministic_knowledge_split(
            [
                KnowledgeExample(
                    id=str(row["id"]),
                    prompt=str(row["prompt"]),
                    answer=str(row["answer"]),
                )
                for row in knowledge_rows
            ],
            seed=int(recovery["seed"]),
            sentinel_fraction=float(evaluation["sentinel_fraction"]),
        )
        heldout_prompt_hashes = {
            hashlib.sha256(example.prompt.encode("utf-8")).hexdigest()
            for example in heldout
        }
        overlap = heldout_prompt_hashes.intersection(
            protective_cache["prompt_sha256"]
        )
        if overlap:
            raise ValueError(
                "held-out knowledge prompts overlap the repair-visible "
                "protective cache"
            )

        generic_manifest_path = Path(
            inputs["generic_eval_manifest"]["path"]
        )
        generic_manifest = json.loads(
            generic_manifest_path.read_text(encoding="utf-8")
        )
        if (
            generic_manifest.get("schema_version")
            != "shannon-generic-eval-v1"
        ):
            raise ValueError("unknown generic-eval manifest schema")
        generic_text_path = Path(str(generic_manifest.get("text_path", "")))
        if not generic_text_path.is_absolute():
            generic_text_path = generic_manifest_path.parent / generic_text_path
        if not generic_text_path.is_file():
            raise FileNotFoundError(generic_text_path)
        if (
            file_sha256(generic_text_path)
            != generic_manifest.get("text_sha256")
        ):
            raise ValueError("generic-eval source text hash mismatch")
        if (
            int(generic_manifest.get("seq_len", 0)) <= 1
            or int(generic_manifest.get("n_eval", 0)) <= 0
            or int(generic_manifest.get("seed", -1)) < 0
        ):
            raise ValueError("generic-eval manifest has invalid split settings")
        if int(generic_manifest["seed"]) != int(recovery["seed"]):
            raise ValueError(
                "generic-eval manifest seed differs from the R2 contract"
            )
    return value


def _result_sha256(result: Mapping[str, Any]) -> str:
    return canonical_sha256(
        {key: value for key, value in result.items() if key != "result_sha256"}
    )


def _contains_metric_fragment(value: Any, fragments: Sequence[str]) -> bool:
    if isinstance(value, Mapping):
        return any(
            any(fragment in str(key).casefold() for fragment in fragments)
            or _contains_metric_fragment(item, fragments)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(
            _contains_metric_fragment(item, fragments) for item in value
        )
    return False


def _validate_basis_dimensions(result: Mapping[str, Any]) -> dict[str, int]:
    dimensions = result.get("basis_dimensions")
    if not isinstance(dimensions, Mapping) or not dimensions:
        raise ValueError(f"{result.get('arm_id')} has no realized basis dimensions")
    normalized = {str(key): int(value) for key, value in dimensions.items()}
    if any(value <= 0 for value in normalized.values()):
        raise ValueError(f"{result.get('arm_id')} has invalid basis dimensions")
    if result.get("basis_dimensions_sha256") != canonical_sha256(normalized):
        raise ValueError(
            f"{result.get('arm_id')} basis-dimension receipt hash mismatch"
        )
    return normalized


def _validate_basis_receipt(result: Mapping[str, Any]) -> dict[str, Any]:
    receipt = result.get("basis_receipt")
    if not isinstance(receipt, Mapping):
        raise ValueError(f"{result.get('arm_id')} has no exact basis receipt")
    if receipt.get("schema_version") != BASIS_RECEIPT_SCHEMA:
        raise ValueError(f"{result.get('arm_id')} has an unknown basis receipt")
    declared = receipt.get("aggregate_sha256")
    observed = canonical_sha256(
        {
            key: value
            for key, value in receipt.items()
            if key != "aggregate_sha256"
        }
    )
    if declared != observed:
        raise ValueError(
            f"{result.get('arm_id')} basis receipt hash mismatch"
        )
    tensors = receipt.get("tensors")
    if not isinstance(tensors, list) or not tensors:
        raise ValueError(f"{result.get('arm_id')} basis receipt has no tensors")
    names = []
    for row in tensors:
        if (
            not isinstance(row, Mapping)
            or not str(row.get("name", ""))
            or not isinstance(row.get("shape"), list)
            or len(row["shape"]) != 2
            or int(row.get("nbytes", -1)) < 0
            or not _is_sha256(row.get("sha256"))
        ):
            raise ValueError(
                f"{result.get('arm_id')} basis receipt has a malformed tensor"
            )
        names.append(str(row["name"]))
    if names != sorted(names) or len(names) != len(set(names)):
        raise ValueError(
            f"{result.get('arm_id')} basis receipt names are not unique/sorted"
        )
    dimensions = _validate_basis_dimensions(result)
    if (
        int(receipt.get("tensor_count", -1)) != len(tensors)
        or dict(receipt.get("dimensions", {})) != dimensions
        or receipt.get("dimensions_sha256") != canonical_sha256(dimensions)
        or {
            str(row["name"]): int(row["shape"][1])
            for row in tensors
        }
        != dimensions
    ):
        raise ValueError(
            f"{result.get('arm_id')} basis receipt differs from dimensions"
        )
    return dict(receipt)


def _validate_tensor_receipt_structure(
    receipt: Mapping[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    """Recompute one canonical tensor receipt from its bound tensor rows."""

    if receipt.get("schema_version") != TENSOR_RECEIPT_SCHEMA:
        raise ValueError(f"{label} has an unknown tensor-receipt schema")
    rows = receipt.get("tensors")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{label} tensor receipt has no tensor rows")
    if any(
        not isinstance(row, Mapping)
        or not str(row.get("name", ""))
        or not str(row.get("dtype", ""))
        or not isinstance(row.get("shape"), list)
        or any(int(dim) < 0 for dim in row.get("shape", []))
        or int(row.get("nbytes", -1)) < 0
        or not _is_sha256(row.get("sha256"))
        for row in rows
    ):
        raise ValueError(f"{label} tensor receipt has malformed tensor rows")
    try:
        recomputed = _finish_tensor_receipt(rows)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} tensor receipt is malformed") from exc
    for key in (
        "aggregate_sha256",
        "tensor_count",
        "total_elements",
        "total_bytes",
    ):
        if receipt.get(key) != recomputed[key]:
            raise ValueError(f"{label} tensor receipt {key} does not recompute")
    return dict(receipt)


def _validate_file_receipt_structure(
    receipt: Mapping[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    _validate_hashed_receipt(
        receipt,
        schema=FILE_RECEIPT_SCHEMA,
        hash_key="aggregate_sha256",
        label=label,
    )
    files = receipt.get("files")
    if not isinstance(files, Mapping):
        raise ValueError(f"{label} has no file mapping")
    try:
        total = sum(int(row["bytes"]) for row in files.values())
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} contains malformed file rows") from exc
    if (
        any(
            not isinstance(name, str)
            or not isinstance(row, Mapping)
            or int(row.get("bytes", -1)) < 0
            or not _is_sha256(row.get("sha256"))
            for name, row in files.items()
        )
        or int(receipt.get("file_count", -1)) != len(files)
        or int(receipt.get("total_bytes", -1)) != total
    ):
        raise ValueError(f"{label} file counts or hashes do not recompute")
    return dict(receipt)


def _validate_parameter_delta_receipt(
    receipt: Mapping[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    _validate_hashed_receipt(
        receipt,
        schema=PARAMETER_DELTA_SCHEMA,
        hash_key="receipt_sha256",
        label=label,
    )
    rows = receipt.get("parameters")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{label} has no parameter rows")
    names = [str(row.get("name", "")) for row in rows]
    if names != sorted(names) or len(names) != len(set(names)) or not all(names):
        raise ValueError(f"{label} parameter names are not unique and sorted")
    required_hashes = ("before_sha256", "after_sha256")
    try:
        changed = sum(int(row["changed_elements"]) for row in rows)
        delta_sq = sum(float(row["delta_l2"]) ** 2 for row in rows)
        before_sq = sum(float(row["before_l2"]) ** 2 for row in rows)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} parameter rows are malformed") from exc
    if any(
        not isinstance(row, Mapping)
        or not all(_is_sha256(row.get(key)) for key in required_hashes)
        or not isinstance(row.get("shape"), list)
        or any(int(dim) < 0 for dim in row.get("shape", []))
        or int(row.get("changed_elements", -1)) < 0
        or int(row.get("changed_elements", -1))
        > math.prod(row.get("shape", []))
        or not all(
            math.isfinite(float(row.get(key, math.nan)))
            and float(row.get(key, math.nan)) >= 0.0
            for key in (
                "before_l2",
                "after_l2",
                "delta_l2",
                "relative_delta_l2",
                "delta_max_abs",
            )
        )
        or not math.isclose(
            float(row.get("relative_delta_l2", math.nan)),
            float(row.get("delta_l2", math.nan))
            / max(float(row.get("before_l2", math.nan)), 1e-30),
            rel_tol=1e-12,
            abs_tol=1e-15,
        )
        or float(row.get("delta_max_abs", math.nan))
        > float(row.get("delta_l2", math.nan)) + 1e-15
        or (int(row.get("changed_elements", -1)) == 0)
        != (row.get("before_sha256") == row.get("after_sha256"))
        for row in rows
    ):
        raise ValueError(f"{label} parameter rows are malformed")
    expected_relative = math.sqrt(delta_sq) / max(math.sqrt(before_sq), 1e-30)
    if (
        int(receipt.get("target_count", -1)) != len(rows)
        or int(receipt.get("changed_elements", -1)) != changed
        or not math.isclose(
            float(receipt.get("global_delta_l2", math.nan)),
            math.sqrt(delta_sq),
            rel_tol=1e-12,
            abs_tol=1e-15,
        )
        or not math.isclose(
            float(receipt.get("global_relative_delta_l2", math.nan)),
            expected_relative,
            rel_tol=1e-12,
            abs_tol=1e-15,
        )
    ):
        raise ValueError(f"{label} aggregate does not recompute")
    return dict(receipt)


def _load_receipt_tensor(
    root: str | Path,
    row: Mapping[str, Any],
) -> torch.Tensor:
    relative = Path(str(row.get("source_file", "")))
    if (
        not str(relative)
        or relative.is_absolute()
        or ".." in relative.parts
    ):
        raise ValueError(
            f"tensor {row.get('name')!r} lacks a safe source-file binding"
        )
    path = Path(root) / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        name = str(row["name"])
        if name not in handle.keys():
            raise ValueError(f"tensor {name!r} is absent from {path}")
        return handle.get_tensor(name)


def _verify_delta_receipt_against_actual(
    claimed: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    arm_id: str,
) -> None:
    if (
        int(claimed.get("target_count", -1))
        != int(actual["target_count"])
        or int(claimed.get("changed_elements", -1))
        != int(actual["changed_elements"])
    ):
        raise ValueError(
            f"{arm_id} actual changed-element totals do not recompute"
        )
    claimed_rows = claimed.get("parameters", [])
    actual_rows = actual["parameters"]
    if len(claimed_rows) != len(actual_rows):
        raise ValueError(f"{arm_id} actual parameter-delta rows differ")
    exact_fields = (
        "name",
        "dtype",
        "shape",
        "before_sha256",
        "after_sha256",
        "changed_elements",
    )
    numeric_fields = (
        "before_l2",
        "after_l2",
        "delta_l2",
        "relative_delta_l2",
        "delta_max_abs",
    )
    for expected, observed in zip(claimed_rows, actual_rows, strict=True):
        if any(expected.get(key) != observed[key] for key in exact_fields):
            raise ValueError(
                f"{arm_id} actual delta identity does not recompute for "
                f"{observed['name']}"
            )
        if any(
            not math.isclose(
                float(expected.get(key, math.nan)),
                float(observed[key]),
                rel_tol=1e-6,
                abs_tol=1e-8,
            )
            for key in numeric_fields
        ):
            raise ValueError(
                f"{arm_id} actual delta numerics do not recompute for "
                f"{observed['name']}"
            )
    for key in ("global_delta_l2", "global_relative_delta_l2"):
        if not math.isclose(
            float(claimed.get(key, math.nan)),
            float(actual[key]),
            rel_tol=1e-6,
            abs_tol=1e-8,
        ):
            raise ValueError(
                f"{arm_id} actual aggregate {key} does not recompute"
            )


def _verify_actual_arm_export(
    result: Mapping[str, Any],
    *,
    checkpoint_tensor_receipt: Mapping[str, Any],
    checkpoint_model_path: str | Path,
    recovery_targets: Sequence[str],
) -> None:
    """Bind claimed update rows to the re-opened checkpoint and export bytes."""

    arm_id = str(result.get("arm_id"))
    raw_path = str(result.get("export_model_path", ""))
    if not raw_path or not Path(raw_path).is_absolute():
        raise ValueError(f"{arm_id} has no absolute export model path")
    export_path = Path(raw_path)
    if not export_path.is_dir():
        raise FileNotFoundError(f"{arm_id} export model directory {export_path}")
    observed_tensors = safetensors_directory_receipt(export_path)
    verify_tensor_receipt(result["export_tensor_receipt"], observed_tensors)
    verify_tensor_receipt(
        checkpoint_tensor_receipt,
        result["loaded_checkpoint_tensor_receipt"],
    )
    observed_files = directory_file_receipt(export_path)
    if observed_files != result["export_file_receipt"]:
        raise ValueError(f"{arm_id} actual export file receipt changed")
    loaded_by_name = {
        row["name"]: row
        for row in result["loaded_checkpoint_tensor_receipt"]["tensors"]
    }
    checkpoint_by_name = {
        row["name"]: row
        for row in checkpoint_tensor_receipt["tensors"]
    }
    exported_by_name = {
        row["name"]: row for row in observed_tensors["tensors"]
    }
    if set(exported_by_name) != set(loaded_by_name):
        raise ValueError(
            f"{arm_id} export tensor names differ from the checkpoint: "
            f"missing={sorted(set(loaded_by_name) - set(exported_by_name))[:5]}, "
            f"extra={sorted(set(exported_by_name) - set(loaded_by_name))[:5]}"
        )
    delta_rows = result["parameter_delta"]["parameters"]
    expected_targets = {
        name
        for name in loaded_by_name
        if any(str(pattern) in name for pattern in recovery_targets)
    }
    observed_targets = {str(row["name"]) for row in delta_rows}
    if observed_targets != expected_targets:
        raise ValueError(
            f"{arm_id} parameter delta does not cover the frozen targets: "
            f"missing={sorted(expected_targets - observed_targets)[:5]}, "
            f"extra={sorted(observed_targets - expected_targets)[:5]}"
        )
    off_target_changes = sorted(
        name
        for name, before in loaded_by_name.items()
        if name not in expected_targets
        and (
            name not in exported_by_name
            or any(
                exported_by_name[name].get(key) != before.get(key)
                for key in ("dtype", "shape", "nbytes", "sha256")
            )
        )
    )
    if off_target_changes:
        raise ValueError(
            f"{arm_id} changed off-target export tensors "
            f"{off_target_changes[:5]}"
        )
    actual_delta_rows = []
    for row in delta_rows:
        name = row["name"]
        before = loaded_by_name.get(name)
        after = exported_by_name.get(name)
        shape = [int(dim) for dim in row["shape"]]
        changed = int(row["changed_elements"])
        if (
            before is None
            or after is None
            or row["before_sha256"] != before["sha256"]
            or row["after_sha256"] != after["sha256"]
            or row["dtype"] != before["dtype"]
            or row["dtype"] != after["dtype"]
            or shape != before["shape"]
            or shape != after["shape"]
            or changed > math.prod(shape)
            or (changed == 0)
            != (row["before_sha256"] == row["after_sha256"])
        ):
            raise ValueError(
                f"{arm_id} parameter delta is not bound to actual export {name}"
            )
        actual_delta_rows.append(
            _parameter_delta_row(
                name,
                _load_receipt_tensor(
                    checkpoint_model_path,
                    checkpoint_by_name[name],
                ),
                _load_receipt_tensor(export_path, after),
                chunk_elements=1 << 20,
            )
        )
    _verify_delta_receipt_against_actual(
        result["parameter_delta"],
        _finish_parameter_delta_receipt(actual_delta_rows),
        arm_id=arm_id,
    )


def _validate_staged_input_receipt(
    receipt: Mapping[str, Any],
    contract: Mapping[str, Any],
    *,
    arm_id: str,
    verified_receipt: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    _validate_hashed_receipt(
        receipt,
        schema=STAGED_INPUT_SCHEMA,
        hash_key="receipt_sha256",
        label=f"{arm_id} staged-input receipt",
    )
    files = receipt.get("files")
    if (
        receipt.get("contract_sha256") != contract["contract_sha256"]
        or not isinstance(files, Mapping)
        or set(files)
        != {*contract["inputs"], "generic_eval_text"}
    ):
        raise ValueError(f"{arm_id} did not stage every frozen input")
    for name, contract_entry in contract["inputs"].items():
        row = files[name]
        if (
            not isinstance(row, Mapping)
            or row.get("expected_sha256") != contract_entry["sha256"]
            or row.get("observed_sha256") != contract_entry["sha256"]
            or int(row.get("bytes", -1)) < 0
        ):
            raise ValueError(f"{arm_id} staged input {name} differs from contract")
    generic_text = files["generic_eval_text"]
    if (
        not isinstance(generic_text, Mapping)
        or not _is_sha256(generic_text.get("expected_sha256"))
        or generic_text.get("observed_sha256")
        != generic_text.get("expected_sha256")
        or int(generic_text.get("bytes", -1)) <= 0
    ):
        raise ValueError(f"{arm_id} generic-eval text was not immutably staged")
    checkpoint = receipt.get("checkpoint")
    if (
        not isinstance(checkpoint, Mapping)
        or checkpoint.get("schema_version") != CHECKPOINT_STAGE_SCHEMA
        or checkpoint.get("checkpoint_manifest_sha256")
        != contract["checkpoint"]["manifest_sha256"]
        or not _is_sha256(checkpoint.get("file_manifest_sha256"))
    ):
        raise ValueError(f"{arm_id} lacks a verified checkpoint stage")
    for category, expected_mode in (
        ("metadata_files", "same-handle-copy"),
        ("tensor_files", "verified-symlink+loaded-tensor-rehash"),
    ):
        rows = checkpoint.get(category)
        if not isinstance(rows, Mapping) or not rows:
            raise ValueError(
                f"{arm_id} checkpoint stage lacks {category}"
            )
        for name, row in rows.items():
            if (
                not isinstance(name, str)
                or not isinstance(row, Mapping)
                or row.get("mode") != expected_mode
                or not _is_sha256(row.get("expected_sha256"))
                or row.get("observed_sha256")
                != row.get("expected_sha256")
                or int(row.get("bytes", -1)) < 0
            ):
                raise ValueError(
                    f"{arm_id} checkpoint stage has malformed {category}"
                )
    if (
        verified_receipt is not None
        and dict(receipt) != dict(verified_receipt)
    ):
        raise ValueError(
            f"{arm_id} staged input/checkpoint custody differs from the "
            "bytes reopened by final adjudication"
        )
    return dict(receipt)


def _scope_from_verified_checkpoint(
    manifest: Mapping[str, Any],
    observed_tensor_receipt: Mapping[str, Any],
) -> str:
    """Derive evidence scope from reopened checkpoint bytes, never declarations."""

    provenance = manifest.get("provenance", {})
    parameter_count = int(
        observed_tensor_receipt.get("total_elements", 0)
    )
    if (
        parameter_count >= 20_000_000_000
        and provenance.get("source_model") == R2_VERDICT_MODEL_ID
        and _immutable_revision(provenance.get("source_model_revision"))
    ):
        return R2_VERDICT_SCOPE
    return R2_HARNESS_SCOPE


def _reopen_file_projection(
    path: str | Path,
    *,
    expected_sha256: str | None,
    label: str,
) -> dict[str, Any]:
    """Hash and count one final-adjudication file through the same handle."""

    digest = hashlib.sha256()
    byte_count = 0
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            byte_count += len(chunk)
    observed_sha256 = digest.hexdigest()
    if (
        expected_sha256 is not None
        and observed_sha256 != expected_sha256
    ):
        raise ValueError(
            f"final adjudication observed changed bytes for {label}"
        )
    bound_sha256 = observed_sha256 if expected_sha256 is None else expected_sha256
    return {
        "expected_sha256": bound_sha256,
        "observed_sha256": observed_sha256,
        "bytes": byte_count,
    }


def _reopen_staged_input_receipt(
    contract: Mapping[str, Any],
    checkpoint_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Project reopened input/checkpoint bytes into the exact arm receipt."""

    input_rows: dict[str, Any] = {}
    for name, entry in contract["inputs"].items():
        path = Path(str(entry["path"]))
        input_rows[name] = _reopen_file_projection(
            path,
            expected_sha256=str(entry["sha256"]),
            label=f"input {name}",
        )

    generic_manifest_path = Path(
        str(contract["inputs"]["generic_eval_manifest"]["path"])
    )
    generic_manifest_bytes = generic_manifest_path.read_bytes()
    generic_manifest_sha256 = hashlib.sha256(
        generic_manifest_bytes
    ).hexdigest()
    expected_generic_manifest_sha256 = contract["inputs"][
        "generic_eval_manifest"
    ]["sha256"]
    if generic_manifest_sha256 != expected_generic_manifest_sha256:
        raise ValueError(
            "final adjudication observed changed bytes for input "
            "generic_eval_manifest"
        )
    input_rows["generic_eval_manifest"] = {
        "expected_sha256": expected_generic_manifest_sha256,
        "observed_sha256": generic_manifest_sha256,
        "bytes": len(generic_manifest_bytes),
    }
    generic_manifest = json.loads(generic_manifest_bytes)
    if not isinstance(generic_manifest, dict):
        raise ValueError("generic-eval manifest must be one JSON object")
    generic_text_path = Path(str(generic_manifest.get("text_path", "")))
    if not generic_text_path.is_absolute():
        generic_text_path = generic_manifest_path.parent / generic_text_path
    input_rows["generic_eval_text"] = _reopen_file_projection(
        generic_text_path,
        expected_sha256=str(generic_manifest.get("text_sha256", "")),
        label="generic-evaluation text",
    )

    checkpoint_root = Path(str(contract["checkpoint"]["path"]))
    checkpoint_manifest_path = checkpoint_root / "checkpoint_manifest.json"
    checkpoint_manifest_bytes = checkpoint_manifest_path.read_bytes()
    reopened_checkpoint_manifest = json.loads(checkpoint_manifest_bytes)
    if reopened_checkpoint_manifest != dict(checkpoint_manifest):
        raise ValueError(
            "checkpoint manifest changed during final adjudication"
        )
    checkpoint_manifest_file_sha256 = hashlib.sha256(
        checkpoint_manifest_bytes
    ).hexdigest()
    checkpoint_manifest_file = {
        "expected_sha256": checkpoint_manifest_file_sha256,
        "observed_sha256": checkpoint_manifest_file_sha256,
        "bytes": len(checkpoint_manifest_bytes),
    }
    checkpoint_metadata: dict[str, Any] = {
        "checkpoint_manifest.json": {
            **checkpoint_manifest_file,
            "mode": "same-handle-copy",
        }
    }
    checkpoint_tensors: dict[str, Any] = {}
    for relative_name, expected in sorted(
        checkpoint_manifest["files"].items()
    ):
        relative = Path(str(relative_name))
        path = checkpoint_root / relative
        row = _reopen_file_projection(
            path,
            expected_sha256=str(expected["sha256"]),
            label=f"checkpoint file {relative_name}",
        )
        if int(row["bytes"]) != int(expected["bytes"]):
            raise ValueError(
                f"final checkpoint file size changed for {relative_name}"
            )
        if relative.suffix == ".safetensors":
            checkpoint_tensors[relative.as_posix()] = {
                **row,
                "mode": "verified-symlink+loaded-tensor-rehash",
            }
        else:
            checkpoint_metadata[relative.as_posix()] = {
                **row,
                "mode": "same-handle-copy",
            }
    checkpoint_stage = {
        "schema_version": CHECKPOINT_STAGE_SCHEMA,
        "checkpoint_manifest_sha256": checkpoint_manifest[
            "manifest_sha256"
        ],
        "file_manifest_sha256": canonical_sha256(
            checkpoint_manifest["files"]
        ),
        "metadata_files": checkpoint_metadata,
        "tensor_files": checkpoint_tensors,
    }
    staged_input_receipt: dict[str, Any] = {
        "schema_version": STAGED_INPUT_SCHEMA,
        "contract_sha256": contract["contract_sha256"],
        "files": input_rows,
        "checkpoint": checkpoint_stage,
    }
    staged_input_receipt["receipt_sha256"] = canonical_sha256(
        staged_input_receipt
    )
    return staged_input_receipt


def _verified_adjudication_custody(
    contract: Mapping[str, Any],
    checkpoint_manifest: Mapping[str, Any],
    observed_tensor_receipt: Mapping[str, Any],
) -> dict[str, Any]:
    """Reopen and bind every input, checkpoint file, and tokenizer semantic."""

    staged_input_receipt = _reopen_staged_input_receipt(
        contract,
        checkpoint_manifest,
    )
    checkpoint_root = Path(str(contract["checkpoint"]["path"]))

    from clr_optimize.hf_loader import load_tokenizer_like
    from clr_optimize.protective import (
        protective_tokenizer_identity,
        tokenizer_semantic_identity,
    )
    from clr_optimize.shannon_calibration import verify_pinned_calibration

    calibration_manifest = verify_pinned_calibration(
        contract["inputs"]["calibration_corpus"]["path"],
        contract["inputs"]["calibration_manifest"]["path"],
    )
    expected_tokenizer_semantics = tokenizer_semantic_identity(
        dict(calibration_manifest.get("tokenizer", {}))
    )
    checkpoint_tokenizer = load_tokenizer_like(
        str(checkpoint_root / checkpoint_manifest["model_subdir"])
    )
    loaded_tokenizer_semantics = tokenizer_semantic_identity(
        protective_tokenizer_identity(checkpoint_tokenizer)
    )
    if loaded_tokenizer_semantics != expected_tokenizer_semantics:
        raise ValueError(
            "final adjudication loaded tokenizer semantics differ from "
            "the frozen calibration/cache identity"
        )

    provenance = checkpoint_manifest.get("provenance", {})
    custody: dict[str, Any] = {
        "schema_version": ADJUDICATION_CUSTODY_SCHEMA,
        "contract_sha256": contract["contract_sha256"],
        "actual_scope": _scope_from_verified_checkpoint(
            checkpoint_manifest,
            observed_tensor_receipt,
        ),
        "checkpoint": {
            "manifest_sha256": checkpoint_manifest["manifest_sha256"],
            "tensor_aggregate_sha256": observed_tensor_receipt[
                "aggregate_sha256"
            ],
            "parameter_count": int(
                observed_tensor_receipt["total_elements"]
            ),
            "source_model": provenance.get("source_model"),
            "source_model_revision": provenance.get(
                "source_model_revision"
            ),
            "boundary_sha256": provenance.get("boundary", {}).get(
                "boundary_sha256"
            ),
        },
        "execution_sha256": contract["execution"]["execution_sha256"],
        "source_tree_sha256": contract["execution"]["source_tree"][
            "aggregate_sha256"
        ],
        "load_sha256": canonical_sha256(contract["execution"]["load"]),
        "staged_input_receipt": staged_input_receipt,
        "loaded_tokenizer_semantics": loaded_tokenizer_semantics,
        "loaded_tokenizer_semantics_sha256": canonical_sha256(
            loaded_tokenizer_semantics
        ),
    }
    custody["custody_sha256"] = canonical_sha256(custody)
    return custody


def _guard_measurement_passes(
    current: Mapping[str, Any],
    reference: Mapping[str, Any],
    *,
    max_nll_increase: float,
    max_margin_drop: float,
) -> bool:
    """Recompute the frozen aggregate and per-example guard predicate."""

    try:
        if (
            current.get("batch_sha256") != reference.get("batch_sha256")
            or int(current.get("answer_tokens", -1))
            != int(reference.get("answer_tokens", -2))
        ):
            return False
        aggregate_values = (
            float(current["answer_nll"]),
            float(current["mean_correct_margin"]),
            float(reference["answer_nll"]),
            float(reference["mean_correct_margin"]),
        )
    except (KeyError, TypeError, ValueError):
        return False
    if not all(math.isfinite(value) for value in aggregate_values):
        return False
    if (
        aggregate_values[0] > aggregate_values[2] + max_nll_increase
        or aggregate_values[1] < aggregate_values[3] - max_margin_drop
    ):
        return False
    current_examples = current.get("per_example")
    reference_examples = reference.get("per_example")
    if not isinstance(current_examples, Mapping) or not isinstance(
        reference_examples, Mapping
    ):
        return False
    if not current_examples or set(current_examples) != set(reference_examples):
        return False
    try:
        current_counts = {
            identifier: int(row["answer_tokens"])
            for identifier, row in current_examples.items()
        }
        reference_counts = {
            identifier: int(row["answer_tokens"])
            for identifier, row in reference_examples.items()
        }
    except (KeyError, TypeError, ValueError):
        return False
    if (
        current_counts != reference_counts
        or any(count <= 0 for count in current_counts.values())
        or sum(current_counts.values()) != int(current["answer_tokens"])
        or sum(reference_counts.values()) != int(reference["answer_tokens"])
    ):
        return False
    for example_id, baseline in reference_examples.items():
        observed = current_examples[example_id]
        try:
            values = (
                float(observed["answer_nll"]),
                float(observed["mean_correct_margin"]),
                float(baseline["answer_nll"]),
                float(baseline["mean_correct_margin"]),
            )
        except (KeyError, TypeError, ValueError):
            return False
        if (
            not all(math.isfinite(value) for value in values)
            or values[0] > values[2] + max_nll_increase
            or values[1] < values[3] - max_margin_drop
        ):
            return False
    return True


def _validate_untouched_test_evidence(
    result: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    """Recompute final-test aggregates from hash-bound per-example evidence."""

    diagnostics = result.get("diagnostics")
    if not isinstance(diagnostics, Mapping):
        raise ValueError("guarded arm has no untouched-test diagnostics")
    expected_id_order = list(
        contract["knowledge_split"]["partitions"]["test"]["ids"]
    )
    expected_ids = set(expected_id_order)
    expected_answer_sha256 = dict(
        contract["knowledge_split"]["partitions"]["test"][
            "normalized_answer_sha256"
        ]
    )
    metrics_by_phase = {
        "pre": result.get("pre_recovery_metrics", {}),
        "post": result.get("evaluation_metrics", {}),
    }
    teacher_digests = set()
    for phase, metrics in metrics_by_phase.items():
        teacher = diagnostics.get(
            f"untouched_test_teacher_forced_{phase}"
        )
        if not isinstance(teacher, Mapping):
            raise ValueError(
                f"guarded arm lacks untouched-test {phase} teacher evidence"
            )
        per_example = teacher.get("per_example")
        if (
            not isinstance(per_example, Mapping)
            or set(per_example) != expected_ids
            or not _is_sha256(teacher.get("batch_sha256"))
            or int(teacher.get("answer_tokens", 0)) <= 0
        ):
            raise ValueError(
                f"guarded arm {phase} teacher evidence names the wrong test set"
            )
        teacher_digests.add(teacher["batch_sha256"])
        try:
            token_counts = {
                identifier: int(row["answer_tokens"])
                for identifier, row in per_example.items()
            }
            token_total = sum(token_counts.values())
            recomputed_teacher = {
                source_name: sum(
                    float(per_example[identifier][source_name])
                    * token_counts[identifier]
                    for identifier in per_example
                )
                / token_total
                for source_name in ("answer_nll", "mean_correct_margin")
            }
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            raise ValueError(
                f"guarded arm {phase} teacher evidence has malformed rows"
            ) from None
        if (
            any(count <= 0 for count in token_counts.values())
            or token_total != int(teacher["answer_tokens"])
            or any(
                not math.isfinite(value)
                or not math.isclose(
                    value,
                    float(teacher[source_name]),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
                for source_name, value in recomputed_teacher.items()
            )
        ):
            raise ValueError(
                f"guarded arm {phase} teacher aggregates do not recompute"
            )
        for metric_name, source_name in (
            ("test_answer_nll", "answer_nll"),
            ("test_mean_correct_margin", "mean_correct_margin"),
        ):
            try:
                reported = float(metrics[metric_name])
                observed = float(teacher[source_name])
            except (KeyError, TypeError, ValueError):
                raise ValueError(
                    f"guarded arm {phase} lacks exact {metric_name} evidence"
                ) from None
            if (
                not math.isfinite(reported)
                or not math.isfinite(observed)
                or not math.isclose(
                    reported, observed, rel_tol=0.0, abs_tol=1e-12
                )
            ):
                raise ValueError(
                    f"guarded arm {phase} {metric_name} differs from "
                    "per-example evidence"
                )

        generation = diagnostics.get(
            f"untouched_test_generation_{phase}"
        )
        if not isinstance(generation, Mapping):
            raise ValueError(
                f"guarded arm lacks untouched-test {phase} generation evidence"
            )
        rows = generation.get("per_example")
        if (
            generation.get("normalization")
            != "unicode-nfkc-casefold-word-boundary-v1"
            or not isinstance(rows, list)
            or len(rows) != len(expected_ids)
            or any(
                not isinstance(row, Mapping)
                or not isinstance(row.get("hit"), bool)
                or not isinstance(row.get("normalized_answer"), str)
                or not isinstance(row.get("normalized_generation"), str)
                or not _is_sha256(row.get("answer_sha256"))
                or not _is_sha256(row.get("generation_sha256"))
                for row in rows
            )
            or [str(row.get("id")) for row in rows] != expected_id_order
        ):
            raise ValueError(
                f"guarded arm {phase} generation evidence names the wrong test set"
            )
        for row in rows:
            identifier = str(row["id"])
            normalized_answer = str(row["normalized_answer"])
            normalized_generation = str(row["normalized_generation"])
            if (
                normalized_answer != normalized_phrase(normalized_answer)
                or normalized_generation != normalized_phrase(
                    normalized_generation
                )
                or row["answer_sha256"]
                != canonical_sha256(normalized_answer)
                or row["generation_sha256"]
                != canonical_sha256(normalized_generation)
                or row["answer_sha256"]
                != expected_answer_sha256.get(identifier)
                or bool(row["hit"])
                != phrase_in_text(normalized_answer, normalized_generation)
            ):
                raise ValueError(
                    f"guarded arm {phase} generation hit does not recompute "
                    "from normalized phrase evidence"
                )
        hits = sum(int(row["hit"]) for row in rows)
        recall = hits / len(rows)
        if (
            int(generation.get("examples", -1)) != len(rows)
            or int(generation.get("hits", -1)) != hits
            or not math.isclose(
                float(generation.get("recall", math.nan)),
                recall,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            or not math.isclose(
                float(metrics.get("test_generation_recall", math.nan)),
                recall,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            raise ValueError(
                f"guarded arm {phase} generation recall does not recompute"
            )
    if len(teacher_digests) != 1:
        raise ValueError(
            "untouched-test teacher-forced batch changed between pre and post"
        )


def select_r2_basis(
    contract: Mapping[str, Any],
    generic_result: Mapping[str, Any],
    generic_rank_result: Mapping[str, Any],
    protective_result: Mapping[str, Any],
) -> dict[str, Any]:
    """Select only between dimension-matched residual controls."""

    validate_r2_contract(contract, verify_files=False)
    contract_sha = contract["contract_sha256"]
    sources = (
        (generic_result, "generic-a"),
        (generic_rank_result, "generic-rank-control"),
        (protective_result, "protective-residual"),
    )
    for result, arm_id in sources:
        if result.get("schema_version") != ARM_RESULT_SCHEMA:
            raise ValueError(f"{arm_id} result has unknown schema")
        if result.get("arm_id") != arm_id:
            raise ValueError(f"expected {arm_id}, got {result.get('arm_id')}")
        if result.get("contract_sha256") != contract_sha:
            raise ValueError(f"{arm_id} belongs to a different contract")
        if (
            result.get("checkpoint_manifest_sha256")
            != contract["checkpoint"]["manifest_sha256"]
        ):
            raise ValueError(f"{arm_id} used a different frozen checkpoint")
        if result.get("scope") != contract["scope"]:
            raise ValueError(f"{arm_id} result carries the wrong evidence scope")
        if result.get("result_sha256") != _result_sha256(result):
            raise ValueError(f"{arm_id} result hash mismatch")
        if _contains_metric_fragment(
            result.get("selection_metrics", {}),
            ("guard", "test", "heldout"),
        ):
            raise ValueError(
                "basis selection may consume sentinel diagnostics only"
            )
        _validate_arm_result(result, arm_id=arm_id, contract=contract)

    generic_dimensions = _validate_basis_dimensions(generic_rank_result)
    protective_dimensions = _validate_basis_dimensions(protective_result)
    if generic_dimensions != protective_dimensions:
        raise ValueError(
            "generic residual control and protective residual are not "
            "dimension matched"
        )
    base_dimensions = _validate_basis_dimensions(generic_result)
    if set(base_dimensions) != set(generic_dimensions):
        raise ValueError("residual controls changed the set of basis substrates")
    residual_dimensions = {
        key: generic_dimensions[key] - base_dimensions[key]
        for key in generic_dimensions
    }
    requested_rank = int(contract["recovery"]["protective_basis_rank"])
    if any(
        value != requested_rank for value in residual_dimensions.values()
    ):
        raise ValueError(
            "dimension-matched residual controls are rank-deficient: "
            f"requested {requested_rank}, observed {residual_dimensions}"
        )

    generic_score = float(
        generic_rank_result["selection_metrics"][
            "sentinel_answer_nll_reduction"
        ]
    )
    protective_score = float(
        protective_result["selection_metrics"][
            "sentinel_answer_nll_reduction"
        ]
    )
    retention_gain = float(
        protective_result["selection_metrics"][
            "protective_retained_energy_mean"
        ]
    ) - float(
        generic_rank_result["selection_metrics"][
            "protective_retained_energy_mean"
        ]
    )
    if not all(
        math.isfinite(value)
        for value in (generic_score, protective_score, retention_gain)
    ):
        raise ValueError("basis selection metrics must all be finite")
    threshold = float(contract["thresholds"]["min_protective_retention_gain"])
    protective_eligible = (
        protective_score > generic_score and retention_gain >= threshold
    )
    eligible_arm = "protective-residual" if protective_eligible else None
    eligible_basis = (
        "protective-residual-union" if protective_eligible else None
    )
    source_basis_receipts = {
        arm_id: _validate_basis_receipt(result)["aggregate_sha256"]
        for result, arm_id in sources
    }
    selection: dict[str, Any] = {
        "schema_version": SELECTION_SCHEMA,
        "contract_sha256": contract_sha,
        "protective_eligible": protective_eligible,
        "eligible_arm_id": eligible_arm,
        "eligible_basis": eligible_basis,
        "eligible_basis_receipt_sha256": (
            source_basis_receipts["protective-residual"]
            if protective_eligible
            else None
        ),
        "source_result_sha256": {
            arm_id: result["result_sha256"]
            for result, arm_id in sources
        },
        "source_basis_receipt_sha256": source_basis_receipts,
        "generic_control_sentinel_score": generic_score,
        "protective_sentinel_score": protective_score,
        "protective_retention_gain": retention_gain,
        "basis_dimensions": generic_dimensions,
        "basis_dimensions_sha256": canonical_sha256(generic_dimensions),
        "residual_dimensions": residual_dimensions,
        "residual_dimensions_sha256": canonical_sha256(residual_dimensions),
        "selection_uses_only_sentinel": True,
    }
    selection["selection_sha256"] = canonical_sha256(selection)
    return selection


def _validate_arm_result(
    result: Mapping[str, Any],
    *,
    arm_id: str,
    contract: Mapping[str, Any],
    verify_export: bool = False,
    checkpoint_tensor_receipt: Mapping[str, Any] | None = None,
    checkpoint_model_path: str | Path | None = None,
    verified_custody: Mapping[str, Any] | None = None,
) -> None:
    if result.get("schema_version") != ARM_RESULT_SCHEMA:
        raise ValueError(f"{arm_id} result has unknown schema")
    if result.get("arm_id") != arm_id:
        raise ValueError(f"expected arm {arm_id}, got {result.get('arm_id')}")
    if result.get("contract_sha256") != contract["contract_sha256"]:
        raise ValueError(f"{arm_id} result belongs to a different R2 contract")
    if (
        result.get("checkpoint_manifest_sha256")
        != contract["checkpoint"]["manifest_sha256"]
    ):
        raise ValueError(f"{arm_id} used a different frozen checkpoint")
    if result.get("scope") != contract["scope"]:
        raise ValueError(f"{arm_id} result carries the wrong evidence scope")
    if result.get("execution_sha256") != contract["execution"][
        "execution_sha256"
    ]:
        raise ValueError(f"{arm_id} used a different runner/source receipt")
    if result.get("result_sha256") != _result_sha256(result):
        raise ValueError(f"{arm_id} result hash mismatch")

    receipt = _validate_tensor_receipt_structure(
        result.get("export_tensor_receipt", {}),
        label=f"{arm_id} export",
    )
    export_files = result.get("export_file_receipt", {})
    _validate_file_receipt_structure(
        export_files,
        label=f"{arm_id} complete export file receipt",
    )
    loaded = _validate_tensor_receipt_structure(
        result.get("loaded_checkpoint_tensor_receipt", {}),
        label=f"{arm_id} loaded checkpoint",
    )
    if loaded.get("aggregate_sha256") != result.get("checkpoint_tensor_sha256"):
        raise ValueError(
            f"{arm_id} did not observe the loaded in-memory checkpoint state"
        )
    tokenizer_semantics_sha256 = result.get(
        "loaded_tokenizer_semantics_sha256"
    )
    if not _is_sha256(tokenizer_semantics_sha256):
        raise ValueError(
            f"{arm_id} lacks an actual loaded-tokenizer semantic receipt"
        )
    if (
        verified_custody is not None
        and tokenizer_semantics_sha256
        != verified_custody["loaded_tokenizer_semantics_sha256"]
    ):
        raise ValueError(
            f"{arm_id} loaded-tokenizer receipt differs from the tokenizer "
            "reopened by final adjudication"
        )
    _validate_parameter_delta_receipt(
        result.get("parameter_delta", {}),
        label=f"{arm_id} parameter delta",
    )
    _validate_staged_input_receipt(
        result.get("staged_input_receipt", {}),
        contract,
        arm_id=arm_id,
        verified_receipt=(
            None
            if verified_custody is None
            else verified_custody["staged_input_receipt"]
        ),
    )
    if verify_export:
        if checkpoint_tensor_receipt is None or checkpoint_model_path is None:
            raise ValueError("actual export verification lacks checkpoint bytes")
        _verify_actual_arm_export(
            result,
            checkpoint_tensor_receipt=checkpoint_tensor_receipt,
            checkpoint_model_path=checkpoint_model_path,
            recovery_targets=contract["recovery"]["recovery_targets"],
        )
    recovery = result.get("recovery", {})
    for name in (
        "loss_trajectory",
        "coherence_capital_trajectory",
        "phase_trajectory",
        "lambda2_trajectory",
    ):
        if name not in recovery:
            raise ValueError(f"{arm_id} recovery is missing {name}")

    dimensions = _validate_basis_dimensions(result)
    _validate_basis_receipt(result)
    expected_basis = {
        "generic-a": "generic",
        "generic-b": "generic",
        "generic-rank-control": "generic-residual-control",
        "protective-residual": "protective-residual-union",
        "unprojected-recovery-control": "unprojected-recovery",
        "guarded-generic-rank-control": "generic-residual-control",
        "guarded-protective-residual": "protective-residual-union",
    }
    if result.get("basis") != expected_basis[arm_id]:
        raise ValueError(f"{arm_id} did not use the generic basis")
    expected_bypass = arm_id == "unprojected-recovery-control"
    if result.get("projection_bypass") is not expected_bypass:
        raise ValueError(f"{arm_id} carries the wrong projection-bypass flag")

    calls = recovery.get("calls", [])
    if not isinstance(calls, list) or not calls:
        raise ValueError(f"{arm_id} has no per-call recovery evidence")
    if (
        recovery.get("projection_bypass") is not expected_bypass
        or any(call.get("projection_bypass") is not expected_bypass for call in calls)
    ):
        raise ValueError(f"{arm_id} recovery receipt changed projection mode")
    gate_keys = (
        "knowledge_gate_pre",
        "knowledge_gate_post",
        "knowledge_gate_reference",
    )
    evidence = result.get("guard_evidence")
    guarded_arm_ids = {
        "guarded-generic-rank-control",
        "guarded-protective-residual",
    }
    if arm_id not in guarded_arm_ids:
        if evidence not in (None, {}):
            raise ValueError(f"{arm_id} contains forbidden guard evidence")
        if _contains_metric_fragment(
            result,
            ("guard", "test", "heldout"),
        ):
            raise ValueError(
                f"{arm_id} contains forbidden guard/test evidence"
            )
        for call in calls:
            if call.get("knowledge_gate_batch_sha256") is not None:
                raise ValueError(f"{arm_id} contains a forbidden gate digest")
            if any(call.get(key) not in ({}, None) for key in gate_keys):
                raise ValueError(f"{arm_id} used a forbidden knowledge gate")
        if any(recovery.get(key) not in ({}, None) for key in gate_keys):
            raise ValueError(f"{arm_id} contains forbidden aggregate gate evidence")
        if int(recovery.get("knowledge_gate_rollbacks", 0)) != 0:
            raise ValueError(f"{arm_id} reports forbidden knowledge rollbacks")
    else:
        if not isinstance(evidence, Mapping):
            raise ValueError("guarded arm has no guard evidence")
        _validate_hashed_receipt(
            evidence,
            schema=GUARD_EVIDENCE_SCHEMA,
            hash_key="guard_evidence_sha256",
            label="guard evidence",
        )
        guard_partition = contract["knowledge_split"]["partitions"]["guard"]
        if (
            evidence.get("enabled") is not True
            or evidence.get("partition") != "guard"
            or evidence.get("split_sha256")
            != contract["knowledge_split"]["split_sha256"]
            or evidence.get("ids_sha256") != guard_partition["ids_sha256"]
            or not _is_sha256(evidence.get("batch_sha256"))
            or not _is_sha256(evidence.get("baseline_sha256"))
            or int(evidence.get("answer_tokens", 0)) <= 0
            or int(evidence.get("example_count", -1))
            != len(guard_partition["ids"])
        ):
            raise ValueError("guarded arm evidence names the wrong guard split")
        batch_sha = evidence["batch_sha256"]
        guard_ids = set(guard_partition["ids"])
        if (
            recovery.get("knowledge_gate_batch_sha256") != batch_sha
            or any(
                not isinstance(recovery.get(key), Mapping)
                or not recovery.get(key)
                for key in gate_keys
            )
        ):
            raise ValueError("guarded aggregate recovery lacks guard evidence")
        for call in [*calls, recovery]:
            if call.get("knowledge_gate_batch_sha256") != batch_sha:
                raise ValueError(
                    "guarded recovery call lacks the exact guard batch digest"
                )
            if any(not isinstance(call.get(key), Mapping) or not call.get(key)
                   for key in gate_keys):
                raise ValueError("guarded recovery call did not execute its gate")
            reference = call["knowledge_gate_reference"]
            for measurement_name in gate_keys:
                measurement = call[measurement_name]
                per_example = measurement.get("per_example")
                if (
                    measurement.get("batch_sha256") != batch_sha
                    or int(measurement.get("answer_tokens", -1))
                    != int(evidence["answer_tokens"])
                    or not isinstance(per_example, Mapping)
                    or set(per_example) != guard_ids
                ):
                    raise ValueError(
                        "guard measurement differs from the frozen batch "
                        "digest/token/example receipt"
                    )
            if canonical_sha256(reference) != evidence["baseline_sha256"]:
                raise ValueError(
                    "guard reference differs from the frozen baseline"
                )
        required_test = {
            "test_generation_recall",
            "test_mean_correct_margin",
            "test_answer_nll",
        }
        for metrics_name in ("pre_recovery_metrics", "evaluation_metrics"):
            metrics = result.get(metrics_name, {})
            if not required_test.issubset(metrics):
                raise ValueError(
                    f"guarded arm {metrics_name} lacks untouched-test metrics"
                )
            if _contains_metric_fragment(metrics, ("guard", "heldout")):
                raise ValueError(
                    "guard metrics may appear only in recovery gate evidence"
                )
        _validate_untouched_test_evidence(result, contract)
    # Keep the local so callers can rely on validation having parsed it.
    _ = dimensions


def adjudicate_r2(
    contract: Mapping[str, Any],
    arm_results: Mapping[str, Mapping[str, Any]],
    selection: Mapping[str, Any],
    *,
    verify_exports: bool | None = None,
    verify_custody: bool | None = None,
) -> dict[str, Any]:
    """Adjudicate fixed paired controls; generic fallback can never pass."""

    validate_r2_contract(contract, verify_files=False)
    declared_scope = contract["scope"]
    if verify_exports is None:
        verify_exports = declared_scope == R2_VERDICT_SCOPE
    if verify_custody is None:
        verify_custody = declared_scope == R2_VERDICT_SCOPE
    if type(verify_exports) is not bool or type(verify_custody) is not bool:
        raise TypeError(
            "verify_exports and verify_custody must be booleans"
        )
    if declared_scope == R2_VERDICT_SCOPE and not verify_exports:
        raise ValueError(
            "26B verdict adjudication cannot disable actual export bytes"
        )
    if declared_scope == R2_VERDICT_SCOPE and not verify_custody:
        raise ValueError(
            "26B verdict adjudication cannot disable full input/checkpoint "
            "custody verification"
        )

    checkpoint_tensor_receipt = None
    checkpoint_model_path = None
    checkpoint_manifest = None
    verified_custody = None
    actual_scope = None
    if verify_exports or verify_custody:
        try:
            checkpoint_manifest = verify_frozen_checkpoint(
                contract["checkpoint"]["path"],
                expected_manifest_sha256=contract["checkpoint"][
                    "manifest_sha256"
                ],
            )
        except (FileNotFoundError, OSError, ValueError) as exc:
            raise ValueError(
                "actual export verification could not reopen the frozen "
                "checkpoint bytes"
            ) from exc
        checkpoint_model_path = (
            Path(contract["checkpoint"]["path"])
            / checkpoint_manifest["model_subdir"]
        )
        checkpoint_tensor_receipt = safetensors_directory_receipt(
            checkpoint_model_path
        )
        verify_tensor_receipt(
            checkpoint_manifest["tensor_receipt"],
            checkpoint_tensor_receipt,
        )
        actual_scope = _scope_from_verified_checkpoint(
            checkpoint_manifest,
            checkpoint_tensor_receipt,
        )
        if (
            declared_scope == R2_VERDICT_SCOPE
            and actual_scope != R2_VERDICT_SCOPE
        ):
            provenance = checkpoint_manifest.get("provenance", {})
            raise ValueError(
                "reopened actual checkpoint cannot carry the 26B verdict: "
                f"model={provenance.get('source_model')!r}, "
                f"revision={provenance.get('source_model_revision')!r}, "
                "parameter_count="
                f"{checkpoint_tensor_receipt['total_elements']}"
            )
    if verify_custody:
        # This is deliberately repeated after the early scope derivation.
        # Validation reopens every frozen input, source/runtime receipt,
        # checkpoint provenance edge, protective cache, split, and generic
        # evaluation source.  A missing byte is a hard adjudication failure.
        validate_r2_contract(contract, verify_files=True)
        checkpoint_manifest = verify_frozen_checkpoint(
            contract["checkpoint"]["path"],
            expected_manifest_sha256=contract["checkpoint"][
                "manifest_sha256"
            ],
        )
        checkpoint_model_path = (
            Path(contract["checkpoint"]["path"])
            / checkpoint_manifest["model_subdir"]
        )
        checkpoint_tensor_receipt = safetensors_directory_receipt(
            checkpoint_model_path
        )
        verify_tensor_receipt(
            checkpoint_manifest["tensor_receipt"],
            checkpoint_tensor_receipt,
        )
        verified_custody = _verified_adjudication_custody(
            contract,
            checkpoint_manifest,
            checkpoint_tensor_receipt,
        )
        actual_scope = verified_custody["actual_scope"]
        if actual_scope != declared_scope:
            raise ValueError(
                "declared evidence scope differs from the scope derived from "
                "the reopened checkpoint bytes"
            )
    if verify_exports:
        assert checkpoint_manifest is not None
        assert checkpoint_tensor_receipt is not None
        assert checkpoint_model_path is not None
    if set(arm_results) != set(R2_ARM_IDS):
        raise ValueError(
            f"R2 requires exactly {list(R2_ARM_IDS)}, got {sorted(arm_results)}"
        )
    for arm_id in R2_ARM_IDS:
        _validate_arm_result(
            arm_results[arm_id],
            arm_id=arm_id,
            contract=contract,
            verify_export=bool(verify_exports),
            checkpoint_tensor_receipt=checkpoint_tensor_receipt,
            checkpoint_model_path=checkpoint_model_path,
            verified_custody=verified_custody,
        )
    staged_receipt_hashes = {
        arm_results[arm_id]["staged_input_receipt"]["receipt_sha256"]
        for arm_id in R2_ARM_IDS
    }
    tokenizer_semantics_hashes = {
        arm_results[arm_id]["loaded_tokenizer_semantics_sha256"]
        for arm_id in R2_ARM_IDS
    }
    if len(staged_receipt_hashes) != 1:
        raise ValueError(
            "R2 arms do not bind one identical staged input/checkpoint custody"
        )
    if len(tokenizer_semantics_hashes) != 1:
        raise ValueError(
            "R2 arms do not bind one identical loaded-tokenizer semantic receipt"
        )
    if verify_exports:
        export_paths = [
            str(Path(arm_results[arm_id]["export_model_path"]).resolve())
            for arm_id in R2_ARM_IDS
        ]
        if len(export_paths) != len(set(export_paths)):
            raise ValueError(
                "R2 actual export directories must be distinct per arm"
            )

    expected_selection = select_r2_basis(
        contract,
        arm_results["generic-a"],
        arm_results["generic-rank-control"],
        arm_results["protective-residual"],
    )
    if dict(selection) != expected_selection:
        raise ValueError(
            "R2 basis selection does not byte-recompute from adjudicated arms"
        )
    selection_sha = expected_selection["selection_sha256"]

    hashes = {
        arm_id: arm_results[arm_id]["export_tensor_receipt"][
            "aggregate_sha256"
        ]
        for arm_id in R2_ARM_IDS
    }
    loaded_hashes = {
        arm_results[arm_id]["loaded_checkpoint_tensor_receipt"][
            "aggregate_sha256"
        ]
        for arm_id in R2_ARM_IDS
    }
    checkpoint_tensor_hashes = {
        arm_results[arm_id].get("checkpoint_tensor_sha256")
        for arm_id in R2_ARM_IDS
    }
    if (
        len(loaded_hashes) != 1
        or len(checkpoint_tensor_hashes) != 1
        or loaded_hashes != checkpoint_tensor_hashes
    ):
        raise ValueError(
            "R2 arms did not observe one identical in-memory checkpoint state"
        )

    duplicate_pass = (
        hashes["generic-a"] == hashes["generic-b"]
        and _validate_basis_receipt(arm_results["generic-a"])
        == _validate_basis_receipt(arm_results["generic-b"])
    )
    control_dimensions = _validate_basis_dimensions(
        arm_results["generic-rank-control"]
    )
    protective_dimensions = _validate_basis_dimensions(
        arm_results["protective-residual"]
    )
    dimension_match_pass = control_dimensions == protective_dimensions

    protective_eligibility_pass = (
        selection.get("protective_eligible") is True
        and selection.get("eligible_arm_id") == "protective-residual"
        and selection.get("eligible_basis") == "protective-residual-union"
        and selection.get("eligible_basis_receipt_sha256")
        == _validate_basis_receipt(
            arm_results["protective-residual"]
        )["aggregate_sha256"]
    )
    guarded_sources = {
        "guarded-generic-rank-control": "generic-rank-control",
        "guarded-protective-residual": "protective-residual",
    }
    guarded_basis_pass = all(
        arm_results[guarded_id].get("selection_sha256") == selection_sha
        and _validate_basis_dimensions(arm_results[guarded_id])
        == _validate_basis_dimensions(arm_results[source_id])
        and _validate_basis_receipt(arm_results[guarded_id])[
            "aggregate_sha256"
        ]
        == _validate_basis_receipt(arm_results[source_id])[
            "aggregate_sha256"
        ]
        for guarded_id, source_id in guarded_sources.items()
    )
    thresholds = contract["thresholds"]
    guard_evidence_by_arm: dict[str, bool] = {}
    for guarded_id in guarded_sources:
        guarded_result = arm_results[guarded_id]
        evidence = guarded_result["guard_evidence"]
        guard_evidence_by_arm[guarded_id] = all(
            call.get("knowledge_gate_batch_sha256") == evidence["batch_sha256"]
            and _guard_measurement_passes(
                call["knowledge_gate_post"],
                call["knowledge_gate_reference"],
                max_nll_increase=float(thresholds["max_guard_nll_increase"]),
                max_margin_drop=float(thresholds["max_guard_margin_drop"]),
            )
            for call in [
                *guarded_result["recovery"]["calls"],
                guarded_result["recovery"],
            ]
        )
    guard_evidence_pass = all(guard_evidence_by_arm.values())

    guarded_control = arm_results["guarded-generic-rank-control"]
    guarded_protective = arm_results["guarded-protective-residual"]
    control_pre = guarded_control["pre_recovery_metrics"]
    protective_pre = guarded_protective["pre_recovery_metrics"]
    control_final = guarded_control["evaluation_metrics"]
    protective_final = guarded_protective["evaluation_metrics"]
    required_pre_metrics = (
        "generic_ce",
        "test_generation_recall",
        "test_mean_correct_margin",
        "test_answer_nll",
    )
    paired_prestate_pass = (
        all(
            math.isclose(
                float(control_pre[name]),
                float(protective_pre[name]),
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            for name in required_pre_metrics
        )
        and canonical_sha256(control_pre)
        == canonical_sha256(protective_pre)
        and guarded_control["guard_evidence"]["batch_sha256"]
        == guarded_protective["guard_evidence"]["batch_sha256"]
        and guarded_control["guard_evidence"]["baseline_sha256"]
        == guarded_protective["guard_evidence"]["baseline_sha256"]
        and canonical_sha256(
            guarded_control["recovery"]["knowledge_gate_pre"]
        )
        == canonical_sha256(
            guarded_protective["recovery"]["knowledge_gate_pre"]
        )
        and canonical_sha256(
            guarded_control["diagnostics"][
                "untouched_test_teacher_forced_pre"
            ]
        )
        == canonical_sha256(
            guarded_protective["diagnostics"][
                "untouched_test_teacher_forced_pre"
            ]
        )
        and canonical_sha256(
            guarded_control["diagnostics"][
                "untouched_test_generation_pre"
            ]
        )
        == canonical_sha256(
            guarded_protective["diagnostics"][
                "untouched_test_generation_pre"
            ]
        )
    )

    pre_generic_ce = float(protective_pre["generic_ce"])
    final_generic_ce = float(protective_final["generic_ce"])
    generic_ppl_pass = (
        math.isfinite(pre_generic_ce)
        and math.isfinite(final_generic_ce)
        and final_generic_ce
        <= pre_generic_ce
        + math.log1p(
            float(thresholds["max_generic_ppl_relative_regression"])
        )
    )
    recall_pass = float(protective_final["test_generation_recall"]) >= float(
        protective_pre["test_generation_recall"]
    ) + float(thresholds["min_test_recall_absolute_gain"])
    margin_pass = float(protective_final["test_mean_correct_margin"]) >= float(
        protective_pre["test_mean_correct_margin"]
    ) + float(thresholds["min_test_margin_gain"])
    nll_pass = float(protective_final["test_answer_nll"]) <= float(
        protective_pre["test_answer_nll"]
    ) + float(thresholds["max_test_nll_increase"])

    control_deltas = {
        "recall": float(control_final["test_generation_recall"])
        - float(control_pre["test_generation_recall"]),
        "margin": float(control_final["test_mean_correct_margin"])
        - float(control_pre["test_mean_correct_margin"]),
        "nll_improvement": float(control_pre["test_answer_nll"])
        - float(control_final["test_answer_nll"]),
    }
    protective_deltas = {
        "recall": float(protective_final["test_generation_recall"])
        - float(protective_pre["test_generation_recall"]),
        "margin": float(protective_final["test_mean_correct_margin"])
        - float(protective_pre["test_mean_correct_margin"]),
        "nll_improvement": float(protective_pre["test_answer_nll"])
        - float(protective_final["test_answer_nll"]),
    }
    paired_advantages = {
        key: protective_deltas[key] - control_deltas[key]
        for key in protective_deltas
    }
    paired_recall_pass = paired_advantages["recall"] >= float(
        thresholds["min_paired_test_recall_advantage"]
    )
    paired_margin_pass = paired_advantages["margin"] >= float(
        thresholds["min_paired_test_margin_advantage"]
    )
    paired_nll_pass = paired_advantages["nll_improvement"] > float(
        thresholds["min_paired_test_nll_advantage"]
    )
    updates_pass = all(
        int(result["parameter_delta"]["changed_elements"]) > 0
        and math.isfinite(
            float(result["parameter_delta"]["global_delta_l2"])
        )
        and float(result["parameter_delta"]["global_delta_l2"]) > 0.0
        for result in arm_results.values()
    )
    unprojected = arm_results["unprojected-recovery-control"]
    projection_contrast_pass = (
        unprojected.get("projection_bypass") is True
        and arm_results["generic-a"].get("projection_bypass") is False
        and _validate_basis_dimensions(unprojected)
        == _validate_basis_dimensions(arm_results["generic-a"])
        and _validate_basis_receipt(unprojected)["aggregate_sha256"]
        == _validate_basis_receipt(arm_results["generic-a"])[
            "aggregate_sha256"
        ]
    )
    projection_contrast: dict[str, Any] = {
        "schema_version": "shannon-r21-projection-contrast-v1",
        "contract_sha256": contract["contract_sha256"],
        "projected_arm_result_sha256": arm_results["generic-a"][
            "result_sha256"
        ],
        "unprojected_arm_result_sha256": unprojected["result_sha256"],
        "common_basis_receipt_sha256": _validate_basis_receipt(
            arm_results["generic-a"]
        )["aggregate_sha256"],
        "projected_export_tensor_sha256": hashes["generic-a"],
        "unprojected_export_tensor_sha256": hashes[
            "unprojected-recovery-control"
        ],
        "claim_scope": (
            "behavioral-projection-contrast-only-no-historical-causation"
        ),
    }
    projection_contrast["contrast_sha256"] = canonical_sha256(
        projection_contrast
    )
    gates = {
        "generic_duplicate_exact_tensor_hash": duplicate_pass,
        "residual_control_exact_dimension_match": dimension_match_pass,
        "protective_eligibility_byte_recomputed": True,
        "protective_residual_mandatorily_eligible": protective_eligibility_pass,
        "paired_guarded_arms_use_exact_source_bases": guarded_basis_pass,
        "paired_guarded_arms_execute_frozen_guard": guard_evidence_pass,
        "paired_guarded_arms_share_exact_prestate": paired_prestate_pass,
        "generic_ppl_within_one_percent": generic_ppl_pass,
        "untouched_test_generation_recall_gain": recall_pass,
        "untouched_test_correct_margin_gain": margin_pass,
        "untouched_test_answer_nll_nonregression": nll_pass,
        "protective_paired_recall_advantage": paired_recall_pass,
        "protective_paired_margin_advantage": paired_margin_pass,
        "protective_paired_nll_advantage": paired_nll_pass,
        "all_arms_nonzero_finite_target_update": updates_pass,
        "unprojected_control_binds_true_projection_bypass":
            projection_contrast_pass,
    }
    scientific_pass = all(gates.values())
    gates["all_arms_bind_identical_staged_custody"] = (
        len(staged_receipt_hashes) == 1
    )
    gates["all_arms_bind_identical_tokenizer_semantics"] = (
        len(tokenizer_semantics_hashes) == 1
    )
    gates["actual_contract_custody_reopened"] = (
        verified_custody is not None
    )
    gates["actual_export_bytes_rehashed"] = bool(verify_exports)
    evidence_verified = bool(
        verified_custody is not None and verify_exports
    )
    all_pass = scientific_pass and evidence_verified and all(gates.values())
    report_scope = (
        str(actual_scope)
        if verified_custody is not None
        else R2_UNVERIFIED_SCOPE
    )
    if not scientific_pass:
        verdict = (
            "SHANNON_R21_26B_FAIL"
            if declared_scope == R2_VERDICT_SCOPE
            else "HARNESS_FAIL_NO_26B_CLAIM"
        )
    elif not evidence_verified:
        verdict = "HARNESS_UNVERIFIED_NO_EVIDENCE"
    elif report_scope == R2_HARNESS_SCOPE:
        verdict = (
            "HARNESS_PASS_NO_26B_CLAIM"
            if all_pass
            else "HARNESS_FAIL_NO_26B_CLAIM"
        )
    else:
        verdict = (
            "SHANNON_R21_26B_PASS"
            if all_pass
            else "SHANNON_R21_26B_FAIL"
        )
    report: dict[str, Any] = {
        "schema_version": ADJUDICATION_SCHEMA,
        "contract_sha256": contract["contract_sha256"],
        "declared_scope": declared_scope,
        "scope": report_scope,
        "verdict": verdict,
        "gates": gates,
        "source_result_sha256": {
            arm_id: arm_results[arm_id]["result_sha256"]
            for arm_id in R2_ARM_IDS
        },
        "eligibility_sha256": selection_sha,
        "export_tensor_sha256_by_arm": hashes,
        "loaded_checkpoint_tensor_sha256": next(iter(loaded_hashes)),
        "protective_eligible": selection["protective_eligible"],
        "paired_test_deltas": {
            "generic_rank_control": control_deltas,
            "protective_residual": protective_deltas,
            "protective_advantage": paired_advantages,
        },
        "projection_contrast": projection_contrast,
        "export_verification": (
            "actual-bytes-rehashed" if verify_exports else "not-requested"
        ),
        "custody_verification": (
            "actual-input-checkpoint-tokenizer-bytes-reopened"
            if verified_custody is not None
            else "not-requested-structural-only"
        ),
        "verified_custody": verified_custody,
        "untouched_test_partition_sha256": contract["knowledge_split"][
            "partitions"
        ]["test"]["ids_sha256"],
    }
    report["adjudication_sha256"] = canonical_sha256(report)
    return report


def _freeze_r2_contract_v1(value: Mapping[str, Any]) -> dict[str, Any]:
    """Attach a contract hash. Validation still fails until every input resolves."""

    contract = {
        key: item for key, item in dict(value).items() if key != "contract_sha256"
    }
    contract["contract_sha256"] = canonical_sha256(contract)
    return contract


def validate_r2_contract(
    contract: Mapping[str, Any],
    *,
    verify_files: bool = True,
) -> dict[str, Any]:
    """Validate the R2.1/v3 causal contract and recompute available receipts."""

    value = dict(contract)
    if value.get("schema_version") != CONTRACT_SCHEMA:
        raise ValueError("unknown Shannon R2 contract schema")
    declared = value.get("contract_sha256")
    observed = canonical_sha256(
        {key: item for key, item in value.items() if key != "contract_sha256"}
    )
    if declared != observed:
        raise ValueError(
            f"R2 contract hash mismatch: expected {declared}, observed {observed}"
        )
    scope = value.get("scope")
    if scope not in {R2_HARNESS_SCOPE, R2_VERDICT_SCOPE}:
        raise ValueError(f"unknown R2 evidence scope {scope!r}")

    model = value.get("model", {})
    model_id = str(model.get("id", ""))
    revision = str(model.get("revision", ""))
    parameter_count = int(model.get("parameter_count", 0))
    if not model_id or not _immutable_revision(revision):
        raise ValueError(
            "R2 model requires an immutable 40- or 64-hex revision"
        )
    if not _is_sha256(model.get("base_identity_sha256")):
        raise ValueError("R2 model requires an exact base identity SHA-256")
    if parameter_count <= 0:
        raise ValueError("R2 model parameter_count must come from the checkpoint")
    if scope == R2_VERDICT_SCOPE:
        if model_id != R2_VERDICT_MODEL_ID:
            raise ValueError(
                f"26B verdict is frozen to {R2_VERDICT_MODEL_ID}, got {model_id}"
            )
        if parameter_count < 20_000_000_000:
            raise ValueError(
                "the exact Gemma-4 26B checkpoint receipt must exceed 20B tensors"
            )
    elif parameter_count >= 20_000_000_000:
        raise ValueError("26B runs must not be labelled as the 360M harness")

    checkpoint = value.get("checkpoint", {})
    checkpoint_path = str(checkpoint.get("path", ""))
    if not checkpoint_path or "REQUIRED" in checkpoint_path.upper():
        raise ValueError("checkpoint.path is unresolved")
    if not Path(checkpoint_path).is_absolute():
        raise ValueError("checkpoint.path must be absolute")
    if not _is_sha256(checkpoint.get("manifest_sha256")):
        raise ValueError("checkpoint.manifest_sha256 must be an exact SHA-256")

    recovery = value.get("recovery", {})
    for key, expected in {
        "mode": "clr-a9",
        "protective_lambda": 0.0,
        "recovery_targets": ["o_proj.weight", "q_proj.weight"],
    }.items():
        if recovery.get(key) != expected:
            raise ValueError(
                f"R2 recovery.{key} is frozen to {expected!r}, "
                f"got {recovery.get(key)!r}"
            )
    protective_rank = int(recovery.get("protective_basis_rank", 0))
    if scope == R2_VERDICT_SCOPE and protective_rank != 16:
        raise ValueError("26B protective residual rank is frozen to exactly 16")
    if scope == R2_HARNESS_SCOPE and not 1 <= protective_rank <= 16:
        raise ValueError("harness protective residual rank must be in 1..16")
    if int(recovery.get("seed", -1)) < 0:
        raise ValueError("R2 recovery seed must be non-negative")
    for key in (
        "n_cycles",
        "steps_per_cycle",
        "casimir_rank",
        "casimir_basis_batches",
        "protective_basis_batches",
        "knowledge_gate_check_every",
    ):
        if int(recovery.get(key, 0)) <= 0:
            raise ValueError(f"R2 recovery.{key} must be positive")
    if float(recovery.get("eta", 0.0)) <= 0.0:
        raise ValueError("R2 recovery.eta must be positive")
    if recovery.get("legality_gate") is not True:
        raise ValueError("R2 recovery.legality_gate is frozen on")
    if scope == R2_VERDICT_SCOPE:
        for key, expected in {
            "seed": R2_VERDICT_PIPELINE_RECIPE["seed"],
            "n_cycles": R2_VERDICT_PIPELINE_RECIPE["recovery_cycles"],
            "steps_per_cycle": R2_VERDICT_PIPELINE_RECIPE[
                "recovery_steps_per_cycle"
            ],
            "eta": R2_VERDICT_PIPELINE_RECIPE["recovery_eta"],
            "optimizer": "adam",
            "recovery_band_size": None,
            "casimir_rank": 64,
            "casimir_basis_batches": 2,
            "protective_basis_batches": 2,
            "knowledge_gate_check_every": 10,
        }.items():
            if recovery.get(key) != expected:
                raise ValueError(
                    f"26B R2 recovery.{key} is frozen to {expected!r}, "
                    f"got {recovery.get(key)!r}"
                )

    evaluation = value.get("evaluation", {})
    for key, expected in {
        "sentinel_fraction": 0.34,
        "guard_fraction": 0.33,
        "knowledge_max_length": 256,
        "generation_max_new_tokens": 64,
    }.items():
        if evaluation.get(key) != expected:
            raise ValueError(f"R2 evaluation.{key} is frozen to {expected!r}")
    diagnostics = value.get("diagnostics", {})
    for key, expected in {
        "layer_band_size": 4,
        "gradient_batches": 2,
    }.items():
        if diagnostics.get(key) != expected:
            raise ValueError(f"R2 diagnostics.{key} is frozen to {expected!r}")
    thresholds = value.get("thresholds", {})
    for key, expected in {
        "max_generic_ppl_relative_regression": 0.01,
        "min_test_recall_absolute_gain": 0.05,
        "min_test_margin_gain": 0.05,
        "max_test_nll_increase": 0.0,
        "max_guard_nll_increase": 0.0,
        "max_guard_margin_drop": 0.0,
        "min_protective_retention_gain": 0.05,
        "min_paired_test_recall_advantage": 0.05,
        "min_paired_test_margin_advantage": 0.05,
        "min_paired_test_nll_advantage": 0.0,
    }.items():
        if thresholds.get(key) != expected:
            raise ValueError(f"R2 threshold {key} is frozen to {expected}")

    inputs = value.get("inputs", {})
    required_inputs = (
        "calibration_corpus",
        "calibration_manifest",
        "protective_cache",
        "protective_prompts_jsonl",
        "knowledge_gate_jsonl",
        "generic_eval_manifest",
        "environment_receipt",
        "evaluation_harness",
    )
    for name in required_inputs:
        entry = inputs.get(name)
        if not isinstance(entry, Mapping):
            raise ValueError(f"R2 contract is missing inputs.{name}")
        if not _is_sha256(entry.get("sha256")):
            raise ValueError(f"inputs.{name}.sha256 is not an exact SHA-256")
        path_text = str(entry.get("path", ""))
        if not path_text or "REQUIRED" in path_text.upper():
            raise ValueError(f"inputs.{name}.path is unresolved")
        if not Path(path_text).is_absolute():
            raise ValueError(f"inputs.{name}.path must be absolute")
        if verify_files:
            path = Path(path_text)
            if not path.is_file():
                raise FileNotFoundError(path)
            observed_file = file_sha256(path)
            if observed_file != entry["sha256"]:
                raise ValueError(
                    f"inputs.{name} hash mismatch: "
                    f"expected {entry['sha256']}, observed {observed_file}"
                )

    execution = value.get("execution", {})
    _validate_hashed_receipt(
        execution,
        schema=EXECUTION_SCHEMA,
        hash_key="execution_sha256",
        label="R2 execution receipt",
    )
    source_tree = execution.get("source_tree", {})
    _validate_hashed_receipt(
        source_tree,
        schema=SOURCE_TREE_SCHEMA,
        hash_key="aggregate_sha256",
        label="local source tree",
    )
    runner_path = str(execution.get("runner_path", ""))
    if (
        runner_path != inputs["evaluation_harness"]["path"]
        or execution.get("runner_sha256")
        != inputs["evaluation_harness"]["sha256"]
    ):
        raise ValueError(
            "evaluation_harness input differs from the executing runner receipt"
        )
    load = execution.get("load", {})
    determinism = execution.get("determinism", {})
    for key, expected in {
        "deterministic_algorithms": True,
        "cublas_workspace_config": ":4096:8",
        "allow_tf32": False,
        "seed": int(recovery["seed"]),
    }.items():
        if determinism.get(key) != expected:
            raise ValueError(
                f"R2 execution determinism.{key} is frozen to {expected!r}"
            )
    if scope == R2_VERDICT_SCOPE:
        for key in ("device", "torch_dtype"):
            if load.get(key) != R2_VERDICT_EXECUTION[key]:
                raise ValueError(
                    f"26B execution load.{key} is frozen to "
                    f"{R2_VERDICT_EXECUTION[key]!r}"
                )
        explicit_map = parse_explicit_device_map(load.get("device_map"))
        if explicit_map != load.get("device_map"):
            raise ValueError("26B execution requires a canonical explicit device map")
        topology = load.get("device_topology")
        if not isinstance(topology, list) or not topology:
            raise ValueError("26B execution requires an explicit CUDA topology")
        try:
            topology_indices = {
                f"cuda:{int(row['index'])}" for row in topology
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("26B CUDA topology is malformed") from exc
        if (
            len(topology_indices) != len(topology)
            or not set(explicit_map.values()) <= topology_indices
            or any(
                not isinstance(row, Mapping)
                or not str(row.get("name", ""))
                or int(row.get("total_memory", 0)) <= 0
                or not isinstance(row.get("capability"), list)
                for row in topology
            )
        ):
            raise ValueError(
                "26B explicit device map and CUDA topology are inconsistent"
            )
    elif (
        not str(load.get("device", ""))
        or str(load.get("torch_dtype", "")) not in {"bfloat16", "float32"}
    ):
        raise ValueError("harness execution must freeze device and numeric dtype")
    if verify_files:
        verify_r2_execution_receipt(execution)

    split = value.get("knowledge_split", {})
    _validate_hashed_receipt(
        split,
        schema=KNOWLEDGE_SPLIT_SCHEMA,
        hash_key="split_sha256",
        label="knowledge split",
    )
    if (
        split.get("assignment_spec")
        != "sha256-seed-group-order-contiguous-cuts-v1"
        or split.get("source_sha256")
        != inputs["knowledge_gate_jsonl"]["sha256"]
        or split.get("seed") != recovery["seed"]
        or split.get("sentinel_fraction") != evaluation["sentinel_fraction"]
        or split.get("guard_fraction") != evaluation["guard_fraction"]
        or not math.isclose(
            float(split.get("test_fraction", math.nan)),
            1.0
            - float(evaluation["sentinel_fraction"])
            - float(evaluation["guard_fraction"]),
            rel_tol=0.0,
            abs_tol=1e-15,
        )
    ):
        raise ValueError("knowledge split differs from frozen contract inputs")
    partitions = split.get("partitions", {})
    if set(partitions) != {"sentinel", "guard", "test"}:
        raise ValueError("knowledge split requires sentinel, guard, and test")
    all_ids: list[str] = []
    all_groups: list[str] = []
    minimum_partition = 20 if scope == R2_VERDICT_SCOPE else 1
    for name in ("sentinel", "guard", "test"):
        partition = partitions[name]
        ids = [str(item) for item in partition.get("ids", [])]
        groups = [str(item) for item in partition.get("group_ids", [])]
        answer_hashes = partition.get("normalized_answer_sha256", {})
        if (
            len(ids) != int(partition.get("examples", -1))
            or partition.get("ids_sha256") != canonical_sha256(ids)
            or not isinstance(answer_hashes, Mapping)
            or set(answer_hashes) != set(ids)
            or any(not _is_sha256(value) for value in answer_hashes.values())
            or partition.get("normalized_answer_sha256_digest")
            != canonical_sha256(dict(answer_hashes))
            or len(ids) < minimum_partition
            or not groups
        ):
            raise ValueError(f"knowledge {name} partition receipt is invalid")
        all_ids.extend(ids)
        all_groups.extend(groups)
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("knowledge ids cross split partitions")
    if len(all_groups) != len(set(all_groups)):
        raise ValueError("knowledge groups cross split partitions")
    minimum_total = 100 if scope == R2_VERDICT_SCOPE else 3
    if len(all_ids) < minimum_total:
        raise ValueError(
            f"{scope} requires at least {minimum_total} answer-labelled facts"
        )

    isolation = value.get("knowledge_isolation", {})
    _validate_hashed_receipt(
        isolation,
        schema=KNOWLEDGE_ISOLATION_SCHEMA,
        hash_key="isolation_sha256",
        label="knowledge isolation",
    )
    if isolation.get("split_sha256") != split.get("split_sha256"):
        raise ValueError("knowledge isolation names a different split")
    if isolation.get("near_duplicate_spec") != (
        "nfkc-casefold-word-boundary+sequence>=0.90|bigram-jaccard>=0.85-v1"
    ):
        raise ValueError("knowledge isolation uses a different duplicate test")
    if isolation.get("calibration_isolated_partitions") != [
        "sentinel",
        "guard",
        "test",
    ]:
        raise ValueError("calibration isolation must cover every knowledge split")
    if isolation.get("protective_isolated_partitions") != ["guard", "test"]:
        raise ValueError("protective isolation must cover guard and test")
    if (
        isolation.get("protective_isolated_fields")
        != ["prompt", "answer", "prompt+answer", "decoded-cache-content"]
        or int(isolation.get("protective_cache_text_count", 0)) <= 0
        or len(isolation.get("protective_cache_text_sha256", []))
        != int(isolation.get("protective_cache_text_count", -1))
        or any(
            not _is_sha256(value)
            for value in isolation.get("protective_cache_text_sha256", [])
        )
    ):
        raise ValueError(
            "protective isolation must bind decoded cache prompt+answer content"
        )

    if verify_files:
        checkpoint_manifest = verify_frozen_checkpoint(
            checkpoint["path"],
            expected_manifest_sha256=checkpoint["manifest_sha256"],
        )
        provenance = checkpoint_manifest.get("provenance", {})
        if int(checkpoint_manifest["seed"]) != int(recovery["seed"]):
            raise ValueError("contract seed differs from frozen checkpoint seed")
        if checkpoint_manifest["recovery_targets"] != recovery["recovery_targets"]:
            raise ValueError(
                "contract recovery targets differ from frozen checkpoint targets"
            )
        if (
            provenance.get("source_model") != model_id
            or provenance.get("source_model_revision") != revision
        ):
            raise ValueError(
                "contract model id/revision differs from checkpoint provenance"
            )
        checkpoint_source_tree = provenance.get("source_tree", {})
        if checkpoint_source_tree != execution["source_tree"]:
            raise ValueError(
                "checkpoint-creation source tree differs from the arm source tree"
            )
        checkpoint_parameter_count = int(
            checkpoint_manifest["tensor_receipt"]["total_elements"]
        )
        if checkpoint_parameter_count != parameter_count:
            raise ValueError(
                "contract parameter_count differs from the exact checkpoint "
                "tensor element count"
            )
        boundary = verify_boundary_receipt(
            provenance.get("boundary", {}),
            expected_mask_sha256=checkpoint_manifest[
                "structural_mask_sha256"
            ],
        )
        if boundary.get("completed_stages_sha256") != canonical_sha256(
            provenance.get("completed_stages", [])
        ):
            raise ValueError(
                "boundary receipt does not bind the checkpoint's completed stages"
            )
        recipe = boundary["pipeline_recipe"]
        if scope == R2_VERDICT_SCOPE and recipe != R2_VERDICT_PIPELINE_RECIPE:
            raise ValueError(
                "26B checkpoint boundary does not use the canonical pipeline recipe"
            )
        if any(
            bool(recipe.get(key))
            for key in (
                "interleaved_repair",
                "shannon_clr_pre_lora",
                "compile_model",
            )
        ) or int(recipe.get("asvd_progressive_batches", 0)) != 0:
            raise ValueError(
                "checkpoint boundary contains repair or wrapping before Stage 11"
            )
        if scope == R2_VERDICT_SCOPE:
            checkpoint_device_map = parse_explicit_device_map(
                provenance.get("pipeline_arguments", {}).get("device_map")
            )
            if checkpoint_device_map != execution["load"]["device_map"]:
                raise ValueError(
                    "arm execution placement differs from checkpoint creation"
                )

        frozen_inputs = checkpoint_manifest.get("calibration_inputs", {})
        for contract_name, frozen_name in (
            ("calibration_corpus", "self_distill_cal.txt"),
            ("calibration_manifest", "self_distill_cal.manifest.json"),
        ):
            if (
                frozen_inputs.get(frozen_name, {}).get("sha256")
                != inputs[contract_name]["sha256"]
            ):
                raise ValueError(
                    f"contract {contract_name} is not the checkpoint's "
                    f"frozen {frozen_name}"
                )
        checkpoint_environment_path = (
            Path(checkpoint["path"]) / "environment.json"
        )
        if (
            checkpoint_environment_path.resolve()
            != Path(inputs["environment_receipt"]["path"]).resolve()
            or file_sha256(checkpoint_environment_path)
            != inputs["environment_receipt"]["sha256"]
        ):
            raise ValueError(
                "contract environment receipt is not the checkpoint environment"
            )

        from clr_optimize.protective import (
            load_protective_cache,
            validate_protective_cache,
        )
        from clr_optimize.shannon_calibration import verify_pinned_calibration

        calibration_manifest = verify_pinned_calibration(
            inputs["calibration_corpus"]["path"],
            inputs["calibration_manifest"]["path"],
        )
        if int(calibration_manifest.get("seed", -1)) != int(recovery["seed"]):
            raise ValueError(
                "calibration manifest seed differs from the R2 contract"
            )
        if (
            canonical_sha256(calibration_manifest.get("model", {}))
            != model["base_identity_sha256"]
            or _identity_revision(calibration_manifest.get("model", {}))
            != revision
        ):
            raise ValueError(
                "calibration base-model identity/revision differs from contract"
            )
        protective_cache = load_protective_cache(
            inputs["protective_cache"]["path"]
        )
        validate_protective_cache(
            protective_cache,
            expected_model_identity=calibration_manifest.get("model"),
            expected_tokenizer_identity=calibration_manifest.get("tokenizer"),
        )
        protective_prompts = _load_protective_prompts(
            inputs["protective_prompts_jsonl"]["path"]
        )
        protective_hashes = [
            hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            for prompt in protective_prompts
        ]
        if protective_hashes != list(
            protective_cache.get("prompt_sha256", [])
        ):
            raise ValueError(
                "protective prompt JSONL does not exactly reproduce cache order"
            )
        from clr_optimize.hf_loader import load_tokenizer_like

        checkpoint_tokenizer = load_tokenizer_like(
            str(Path(checkpoint["path"]) / checkpoint_manifest["model_subdir"])
        )
        protective_cache_texts = decode_protective_cache_texts(
            protective_cache,
            checkpoint_tokenizer,
        )
        knowledge_rows = _load_knowledge_jsonl(
            inputs["knowledge_gate_jsonl"]["path"]
        )
        verify_grouped_three_way_split(
            split,
            knowledge_rows,
            source_sha256=inputs["knowledge_gate_jsonl"]["sha256"],
        )
        calibration_text = Path(
            inputs["calibration_corpus"]["path"]
        ).read_text(encoding="utf-8")
        verify_knowledge_isolation_receipt(
            isolation,
            knowledge_rows,
            split,
            calibration_text=calibration_text,
            protective_prompts=protective_prompts,
            protective_cache_texts=protective_cache_texts,
        )

        generic_manifest_path = Path(
            inputs["generic_eval_manifest"]["path"]
        )
        generic_manifest = _load_json_object(generic_manifest_path)
        if generic_manifest.get("schema_version") != "shannon-generic-eval-v1":
            raise ValueError("unknown generic-eval manifest schema")
        generic_text_path = Path(str(generic_manifest.get("text_path", "")))
        if not generic_text_path.is_absolute():
            generic_text_path = (
                generic_manifest_path.parent / generic_text_path
            )
        if not generic_text_path.is_file():
            raise FileNotFoundError(generic_text_path)
        if file_sha256(generic_text_path) != generic_manifest.get(
            "text_sha256"
        ):
            raise ValueError("generic-eval source text hash mismatch")
        if int(generic_manifest.get("seed", -1)) != int(recovery["seed"]):
            raise ValueError(
                "generic-eval manifest seed differs from the R2 contract"
            )
        if scope == R2_VERDICT_SCOPE and (
            int(generic_manifest.get("seq_len", 0)) != 128
            or int(generic_manifest.get("n_eval", 0)) != 64
        ):
            raise ValueError(
                "26B generic evaluation is frozen to exactly 128 x 64"
            )
        if (
            int(generic_manifest.get("seq_len", 0)) <= 1
            or int(generic_manifest.get("n_eval", 0)) <= 0
        ):
            raise ValueError("generic-eval manifest has invalid split settings")
    return value


# Preserve the R2.1/v3 implementations before the readable v1 prototype below.
_select_r21_basis_v3 = select_r2_basis
_validate_arm_result_r21_v3 = _validate_arm_result
_adjudicate_r21_v4 = adjudicate_r2


def _select_r2_basis_v1(
    contract: Mapping[str, Any],
    generic_result: Mapping[str, Any],
    protective_result: Mapping[str, Any],
) -> dict[str, Any]:
    """Choose a basis using repair-visible metrics only; held-out is forbidden."""

    validate_r2_contract(contract, verify_files=False)
    contract_sha = contract["contract_sha256"]
    for result, arm_id in (
        (generic_result, "generic-a"),
        (protective_result, "protective-residual"),
    ):
        if result.get("schema_version") != ARM_RESULT_SCHEMA:
            raise ValueError(f"{arm_id} result has unknown schema")
        if result.get("arm_id") != arm_id:
            raise ValueError(f"expected {arm_id}, got {result.get('arm_id')}")
        if result.get("contract_sha256") != contract_sha:
            raise ValueError(f"{arm_id} belongs to a different contract")
        if (
            result.get("checkpoint_manifest_sha256")
            != contract["checkpoint"]["manifest_sha256"]
        ):
            raise ValueError(f"{arm_id} used a different frozen checkpoint")
        if result.get("scope") != contract["scope"]:
            raise ValueError(f"{arm_id} result carries the wrong evidence scope")
        declared_result_sha = result.get("result_sha256")
        observed_result_sha = canonical_sha256(
            {
                key: value
                for key, value in result.items()
                if key != "result_sha256"
            }
        )
        if declared_result_sha != observed_result_sha:
            raise ValueError(f"{arm_id} result hash mismatch")
        if "heldout" in result.get("selection_metrics", {}):
            raise ValueError("basis selection may not consume held-out metrics")
    generic_score = float(
        generic_result["selection_metrics"]["sentinel_answer_nll_reduction"]
    )
    protective_score = float(
        protective_result["selection_metrics"]["sentinel_answer_nll_reduction"]
    )
    retention_gain = float(
        protective_result["selection_metrics"]["protective_retained_energy_mean"]
    ) - float(
        generic_result["selection_metrics"]["protective_retained_energy_mean"]
    )
    threshold = float(contract["thresholds"]["min_protective_retention_gain"])
    winner = (
        "protective-residual"
        if protective_score > generic_score and retention_gain >= threshold
        else "generic-a"
    )
    selection: dict[str, Any] = {
        "schema_version": SELECTION_SCHEMA,
        "contract_sha256": contract_sha,
        "winner_arm_id": winner,
        "winner_basis": (
            "protective-residual-union"
            if winner == "protective-residual"
            else "generic"
        ),
        "generic_sentinel_score": generic_score,
        "protective_sentinel_score": protective_score,
        "protective_retention_gain": retention_gain,
        "selection_uses_heldout": False,
    }
    selection["selection_sha256"] = canonical_sha256(selection)
    return selection


def _validate_arm_result_v1(
    result: Mapping[str, Any],
    *,
    arm_id: str,
    contract_sha256: str,
    checkpoint_manifest_sha256: str,
    scope: str,
) -> None:
    if result.get("schema_version") != ARM_RESULT_SCHEMA:
        raise ValueError(f"{arm_id} result has unknown schema")
    if result.get("arm_id") != arm_id:
        raise ValueError(f"expected arm {arm_id}, got {result.get('arm_id')}")
    if result.get("contract_sha256") != contract_sha256:
        raise ValueError(f"{arm_id} result belongs to a different R2 contract")
    if result.get("checkpoint_manifest_sha256") != checkpoint_manifest_sha256:
        raise ValueError(f"{arm_id} used a different frozen checkpoint")
    if result.get("scope") != scope:
        raise ValueError(f"{arm_id} result carries the wrong evidence scope")
    declared_result_sha = result.get("result_sha256")
    observed_result_sha = canonical_sha256(
        {
            key: value
            for key, value in result.items()
            if key != "result_sha256"
        }
    )
    if declared_result_sha != observed_result_sha:
        raise ValueError(f"{arm_id} result hash mismatch")
    receipt = result.get("export_tensor_receipt", {})
    if receipt.get("schema_version") != TENSOR_RECEIPT_SCHEMA:
        raise ValueError(f"{arm_id} has no canonical export tensor receipt")
    update = result.get("parameter_delta", {})
    if update.get("schema_version") != "shannon-parameter-delta-v1":
        raise ValueError(f"{arm_id} has no exact parameter-delta receipt")
    recovery = result.get("recovery", {})
    for name in (
        "loss_trajectory",
        "coherence_capital_trajectory",
        "phase_trajectory",
        "lambda2_trajectory",
    ):
        if name not in recovery:
            raise ValueError(f"{arm_id} recovery is missing {name}")
    if arm_id != "guarded":
        leaked = sorted(
            key
            for metrics_name in ("pre_recovery_metrics", "evaluation_metrics")
            for key in result.get(metrics_name, {})
            if "heldout" in key
        )
        if leaked:
            raise ValueError(
                f"{arm_id} measured held-out data before basis selection: {leaked}"
            )


def _adjudicate_r2_v1(
    contract: Mapping[str, Any],
    arm_results: Mapping[str, Mapping[str, Any]],
    selection: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply the duplicate-build, scope, generic, and knowledge gates."""

    validate_r2_contract(contract, verify_files=False)
    contract_sha = contract["contract_sha256"]
    if set(arm_results) != set(R2_ARM_IDS):
        raise ValueError(
            f"R2 requires exactly {list(R2_ARM_IDS)}, got {sorted(arm_results)}"
        )
    for arm_id in R2_ARM_IDS:
        _validate_arm_result(
            arm_results[arm_id],
            arm_id=arm_id,
            contract_sha256=contract_sha,
            checkpoint_manifest_sha256=contract["checkpoint"][
                "manifest_sha256"
            ],
            scope=contract["scope"],
        )
    if selection.get("schema_version") != SELECTION_SCHEMA:
        raise ValueError("unknown R2 basis-selection schema")
    selection_sha = selection.get("selection_sha256")
    if selection_sha != canonical_sha256(
        {key: value for key, value in selection.items() if key != "selection_sha256"}
    ):
        raise ValueError("R2 basis selection hash mismatch")
    if selection.get("contract_sha256") != contract_sha:
        raise ValueError("R2 basis selection belongs to a different contract")

    hashes = {
        arm_id: arm_results[arm_id]["export_tensor_receipt"]["aggregate_sha256"]
        for arm_id in R2_ARM_IDS
    }
    checkpoint_tensor_hashes = {
        arm_results[arm_id].get("checkpoint_tensor_sha256")
        for arm_id in R2_ARM_IDS
    }
    if len(checkpoint_tensor_hashes) != 1 or None in checkpoint_tensor_hashes:
        raise ValueError("R2 arms did not load one identical checkpoint tensor state")
    if arm_results["generic-a"].get("basis") != "generic":
        raise ValueError("generic-a did not use the generic basis")
    if arm_results["generic-b"].get("basis") != "generic":
        raise ValueError("generic-b did not use the generic basis")
    if (
        arm_results["protective-residual"].get("basis")
        != "protective-residual-union"
    ):
        raise ValueError("protective-residual used the wrong basis")
    duplicate_pass = hashes["generic-a"] == hashes["generic-b"]
    guarded = arm_results["guarded"]
    guarded_basis_pass = (
        guarded.get("basis") == selection.get("winner_basis")
        and guarded.get("selection_sha256") == selection_sha
    )

    pre_metrics = guarded["pre_recovery_metrics"]
    final_metrics = guarded["evaluation_metrics"]
    thresholds = contract["thresholds"]
    generic_ppl_pass = float(final_metrics["generic_ppl"]) <= float(
        pre_metrics["generic_ppl"]
    ) * (1.0 + float(thresholds["max_generic_ppl_relative_regression"]))
    recall_pass = float(final_metrics["heldout_generation_recall"]) >= float(
        pre_metrics["heldout_generation_recall"]
    ) + float(thresholds["min_heldout_recall_absolute_gain"])
    margin_pass = float(final_metrics["heldout_mean_correct_margin"]) >= float(
        pre_metrics["heldout_mean_correct_margin"]
    ) + float(thresholds["min_heldout_margin_gain"])
    nll_pass = float(final_metrics["heldout_answer_nll"]) <= float(
        pre_metrics["heldout_answer_nll"]
    ) + float(thresholds["max_heldout_nll_increase"])
    update_pass = (
        int(guarded["parameter_delta"]["changed_elements"]) > 0
        and math.isfinite(float(guarded["parameter_delta"]["global_delta_l2"]))
        and float(guarded["parameter_delta"]["global_delta_l2"]) > 0.0
    )
    gates = {
        "generic_duplicate_exact_tensor_hash": duplicate_pass,
        "guarded_uses_predeclared_winner": guarded_basis_pass,
        "generic_ppl_within_one_percent": generic_ppl_pass,
        "heldout_generation_recall_gain": recall_pass,
        "heldout_correct_margin_gain": margin_pass,
        "heldout_answer_nll_nonregression": nll_pass,
        "nonzero_finite_target_update": update_pass,
    }
    all_pass = all(gates.values())
    scope = contract["scope"]
    if scope == R2_HARNESS_SCOPE:
        verdict = (
            "HARNESS_PASS_NO_26B_CLAIM"
            if all_pass
            else "HARNESS_FAIL_NO_26B_CLAIM"
        )
    else:
        verdict = "SHANNON_R2_26B_PASS" if all_pass else "SHANNON_R2_26B_FAIL"
    report: dict[str, Any] = {
        "schema_version": ADJUDICATION_SCHEMA,
        "contract_sha256": contract_sha,
        "scope": scope,
        "verdict": verdict,
        "gates": gates,
        "export_tensor_sha256_by_arm": hashes,
        "winner_basis": selection["winner_basis"],
    }
    report["adjudication_sha256"] = canonical_sha256(report)
    return report


# The v1 prototype above is intentionally kept readable as design archaeology.
# The public names below are the fail-closed R2.1/v3 runner contract.


def _load_json_object(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain one JSON object")
    return value


def _load_knowledge_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            if not isinstance(raw, Mapping):
                raise ValueError(
                    f"knowledge JSONL row {line_number} must be an object"
                )
            try:
                row = _knowledge_row(raw)
            except ValueError as exc:
                raise ValueError(
                    f"invalid knowledge JSONL row {line_number}: {exc}"
                ) from exc
            rows.append({**dict(raw), **row})
    return rows


def _load_protective_prompts(path: str | Path) -> list[str]:
    prompts: list[str] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            if not isinstance(raw, Mapping) or not str(raw.get("prompt", "")):
                raise ValueError(
                    f"protective prompt row {line_number} requires prompt"
                )
            prompts.append(str(raw["prompt"]))
    if not prompts:
        raise ValueError("protective prompt JSONL is empty")
    if len({normalized_phrase(prompt) for prompt in prompts}) != len(prompts):
        raise ValueError("protective prompts must be unique after normalization")
    return prompts


def _identity_revision(identity: Mapping[str, Any]) -> str:
    config = identity.get("config", {})
    revision = (
        config.get("_commit_hash")
        or config.get("revision")
        or identity.get("revision")
    )
    return str(revision or "")


def _immutable_revision(value: Any) -> bool:
    revision = str(value).lower()
    return len(revision) in {40, 64} and set(revision) <= _HEX


def _validate_hashed_receipt(
    value: Mapping[str, Any],
    *,
    schema: str,
    hash_key: str,
    label: str,
) -> None:
    if value.get("schema_version") != schema:
        raise ValueError(f"unknown {label} schema")
    declared = value.get(hash_key)
    observed = canonical_sha256(
        {key: item for key, item in value.items() if key != hash_key}
    )
    if declared != observed:
        raise ValueError(f"{label} hash mismatch")


def materialize_r2_contract(
    value: Mapping[str, Any],
    *,
    source_root: str | Path,
    runner_path: str | Path,
) -> dict[str, Any]:
    """Resolve receipts that must be computed, never hand-declared."""

    contract = {
        key: item
        for key, item in dict(value).items()
        if key != "contract_sha256"
    }
    if contract.get("schema_version") != CONTRACT_SCHEMA:
        raise ValueError("contract draft must use the current R2 schema")
    checkpoint = contract.get("checkpoint", {})
    expected_manifest = checkpoint.get("manifest_sha256")
    if expected_manifest == "0" * 64:
        expected_manifest = None
    manifest = verify_frozen_checkpoint(
        checkpoint["path"],
        expected_manifest_sha256=expected_manifest,
    )
    checkpoint = {
        **dict(checkpoint),
        "path": str(Path(checkpoint["path"]).resolve()),
        "manifest_sha256": manifest["manifest_sha256"],
    }
    contract["checkpoint"] = checkpoint
    inputs = contract.get("inputs", {})
    for name, raw_entry in list(inputs.items()):
        if name == "evaluation_harness":
            continue
        entry = dict(raw_entry)
        path = Path(str(entry.get("path", ""))).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        inputs[name] = {
            "path": str(path),
            "sha256": file_sha256(path),
        }
    runner = Path(runner_path).resolve()
    inputs["evaluation_harness"] = {
        "path": str(runner),
        "sha256": file_sha256(runner),
    }
    contract["inputs"] = inputs

    calibration_manifest = _load_json_object(
        inputs["calibration_manifest"]["path"]
    )
    identity = calibration_manifest.get("model", {})
    revision = (
        manifest.get("provenance", {}).get("source_model_revision")
        or _identity_revision(identity)
    )
    contract["model"] = {
        **dict(contract.get("model", {})),
        "id": str(manifest.get("provenance", {}).get("source_model", "")),
        "revision": str(revision),
        "base_identity_sha256": canonical_sha256(identity),
        "parameter_count": int(
            manifest["tensor_receipt"]["total_elements"]
        ),
    }

    evaluation = contract.get("evaluation", {})
    knowledge_rows = _load_knowledge_jsonl(
        inputs["knowledge_gate_jsonl"]["path"]
    )
    split = grouped_three_way_split_receipt(
        knowledge_rows,
        seed=int(contract["recovery"]["seed"]),
        sentinel_fraction=float(evaluation["sentinel_fraction"]),
        guard_fraction=float(evaluation["guard_fraction"]),
        source_sha256=inputs["knowledge_gate_jsonl"]["sha256"],
    )
    calibration_text = Path(
        inputs["calibration_corpus"]["path"]
    ).read_text(encoding="utf-8")
    protective_prompts = _load_protective_prompts(
        inputs["protective_prompts_jsonl"]["path"]
    )
    from clr_optimize.hf_loader import load_tokenizer_like
    from clr_optimize.protective import (
        load_protective_cache,
        validate_protective_cache,
    )

    protective_cache = load_protective_cache(
        inputs["protective_cache"]["path"]
    )
    validate_protective_cache(
        protective_cache,
        expected_model_identity=calibration_manifest.get("model"),
        expected_tokenizer_identity=calibration_manifest.get("tokenizer"),
    )
    prompt_hashes = [
        hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        for prompt in protective_prompts
    ]
    if prompt_hashes != list(protective_cache.get("prompt_sha256", [])):
        raise ValueError(
            "protective prompt JSONL does not exactly reproduce cache order"
        )
    tokenizer = load_tokenizer_like(
        str(Path(checkpoint["path"]) / manifest["model_subdir"])
    )
    protective_cache_texts = decode_protective_cache_texts(
        protective_cache,
        tokenizer,
    )
    isolation = knowledge_isolation_receipt(
        knowledge_rows,
        split,
        calibration_text=calibration_text,
        protective_prompts=protective_prompts,
        protective_cache_texts=protective_cache_texts,
    )
    contract["knowledge_split"] = split
    contract["knowledge_isolation"] = isolation

    load = dict(contract.get("execution", {}).get("load", {}))
    if contract.get("scope") == R2_VERDICT_SCOPE:
        load["device_map"] = parse_explicit_device_map(
            manifest.get("provenance", {})
            .get("pipeline_arguments", {})
            .get("device_map")
        )
    contract["execution"] = r2_execution_receipt(
        source_root,
        runner,
        device=str(load.get("device", R2_VERDICT_EXECUTION["device"])),
        device_map=load.get("device_map"),
        torch_dtype=str(
            load.get("torch_dtype", R2_VERDICT_EXECUTION["torch_dtype"])
        ),
        seed=int(contract["recovery"]["seed"]),
        # A verdict contract binds the topology of the machine doing the
        # materialization; a stale/example topology in a draft can never
        # become evidence. Harness contracts may deliberately provide a
        # synthetic CPU topology (normally the empty list).
        device_topology=(
            None
            if contract.get("scope") == R2_VERDICT_SCOPE
            else load.get("device_topology")
        ),
    )
    return freeze_r2_contract(contract)


def freeze_r2_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    """Attach the strict canonical contract hash without inventing receipts."""

    contract = {
        key: item
        for key, item in dict(value).items()
        if key != "contract_sha256"
    }
    contract["contract_sha256"] = canonical_sha256(contract)
    return contract


# Export only the fail-closed R2.1/v3 eligibility/adjudication implementations.
select_r2_basis = _select_r21_basis_v3
_validate_arm_result = _validate_arm_result_r21_v3
adjudicate_r2 = _adjudicate_r21_v4
