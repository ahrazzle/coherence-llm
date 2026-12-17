"""Deterministic offline confirmatory runner for Living FoldKV Cold-Memory Radar."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
PINNED_LLM = ROOT / ".local" / "llm"
require_pinned = PINNED_LLM / "coherence_llm" / "memory" / "fold_cache.py"
if not require_pinned.exists():
    raise RuntimeError(f"missing pinned coherence_llm export: {require_pinned}")
if str(PINNED_LLM) not in sys.path:
    sys.path.insert(0, str(PINNED_LLM))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import coherence_llm.memory.fold_cache as _fc_mod
if Path(_fc_mod.__file__).resolve().parent.parent.parent != PINNED_LLM.resolve():
    raise RuntimeError(f"coherence_llm not loaded from pinned export: {_fc_mod.__file__}")

from panel import CONF_SEED, N_CONF_PAIRS, build_pairs, canonical_digest, require, tokenize_and_verify_pair
from radar import (
    ARMS,
    CLR_BETA,
    CLR_ETA,
    CLR_GAMMA,
    CLR_K0,
    CLR_KMAX,
    CLR_KMIN,
    CLR_R,
    EMA_ETA,
    EMA_RHO,
    FOLD_ARMS,
    GEN_TOKENS,
    K_UNFOLD,
    WF_TAU,
    cache_backing_bytes_per_lane,
    decode_pre_eos,
    eos_token_ids_of,
    prefill_prefix,
    prefill_prefix_batch,
    run_dense_batch,
    run_fold_arm,
    run_fold_lanes_batched,
)

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.manual_seed(0)
torch.use_deterministic_algorithms(True)
torch.set_grad_enabled(False)

MODEL_SPECS = {
    "smol135": {
        "name": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "dir": ".local/bridge/models/135",
        "manifest": "bridge/MODELS.sha256",
        "manifest_kind": "sha256_file",
        "prefix": "135/",
    },
    "smol360": {
        "name": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "dir": ".local/bridge/models/360",
        "manifest": "bridge/MODELS.sha256",
        "manifest_kind": "sha256_file",
        "prefix": "360/",
    },
    "qwen05": {
        "name": "Qwen/Qwen2.5-0.5B-Instruct",
        "dir": ".local/donors/qwen",
        "manifest": "donors/models.json",
        "manifest_kind": "donors_json",
        "key": "qwen",
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_lock() -> dict[str, str]:
    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", *args], cwd=ROOT)

    status = git("status", "--porcelain").decode("utf-8").strip()
    require(not status, f"dirty working tree before/after locked run:\n{status}")
    commit = git("rev-parse", "HEAD").decode("utf-8").strip()
    archive = git("archive", "HEAD", "living_radar")
    return {
        "commit": commit,
        "pre_run_bundle_sha256": sha256_bytes(archive),
    }


def verify_and_load_model(model_key: str) -> tuple[Any, Any, dict[str, str]]:
    require(model_key in MODEL_SPECS, f"unknown model key: {model_key}")
    spec = MODEL_SPECS[model_key]
    model_dir = ROOT / spec["dir"]
    verified_hashes: dict[str, str] = {}

    if spec["manifest_kind"] == "sha256_file":
        base = ROOT / ".local/bridge/models"
        for line in (ROOT / spec["manifest"]).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            digest, rel = line.split()
            if rel.startswith(spec["prefix"]):
                actual = sha256_file(base / rel)
                require(actual == digest, f"model hash mismatch: {rel}")
                verified_hashes[rel] = actual
    else:
        manifest = json.loads((ROOT / spec["manifest"]).read_text(encoding="utf-8"))
        for fname, digest in manifest[spec["key"]]["files"].items():
            actual = sha256_file(model_dir / fname)
            require(actual == digest, f"model hash mismatch: {fname}")
            verified_hashes[fname] = actual

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok, verified_hashes


def write_deterministic_json(path: Path, obj: dict[str, Any]) -> str:
    raw = (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(raw)
    digest = sha256_bytes(raw)
    sidecar = path.with_suffix(path.suffix + ".sha256")
    with sidecar.open("xb") as f:
        f.write(f"{digest}  {path.name}\n".encode("utf-8"))
    return digest


def run_model(
    out_dir: Path,
    model_key: str,
    n_pairs: int,
    seed: int,
    split: str,
    lock_info: dict[str, str],
) -> None:
    t_start = time.perf_counter()
    model, tok, model_hashes = verify_and_load_model(model_key)
    eos_ids = eos_token_ids_of(model, tok)
    pairs = build_pairs(n_pairs=n_pairs, seed=seed, split=split)
    panel_digest = canonical_digest(pairs)

    records: list[dict[str, Any]] = []
    prefill_times: list[float] = []
    dense_times: list[float] = []
    batched_fold_times: list[float] = []
    single_lane_arm_ms: dict[str, float] = {}

    for p_idx, pair in enumerate(pairs):
        tok_pair = tokenize_and_verify_pair(pair, tok)
        orig_h, swap_h = pair["orig"], pair["swap"]
        orig_t, swap_t = tok_pair["orig"], tok_pair["swap"]

        # 1. Batched B=2 prefix prefill for the counterfactual pair (exact identical length!).
        tp0 = time.perf_counter()
        pair_cache, pair_unpacked = prefill_prefix_batch(model, [orig_t["prefix_ids"], swap_t["prefix_ids"]])
        prefill_times.append(time.perf_counter() - tp0)
        cache_bytes = cache_backing_bytes_per_lane(pair_cache, n_lanes=2, unpacked_fp32_layers=pair_unpacked)

        # 2. Batched B=2 native dense reference.
        td0 = time.perf_counter()
        dense_outs = run_dense_batch(
            model,
            [orig_t["prefix_ids"], swap_t["prefix_ids"]],
            [orig_t["query_ids"], swap_t["query_ids"]],
            [orig_t["target_token_id"], swap_t["target_token_id"]],
            [orig_t["val_pos"], swap_t["val_pos"]],
        )
        dense_times.append(time.perf_counter() - td0)

        # 3. Single batched B=22 pass across all 11 FoldKV arms x 2 counterfactual variants!
        lane_specs: list[dict[str, Any]] = []
        for var_i, th in enumerate((orig_t, swap_t)):
            hist_seed = seed * 1000 + p_idx * 2 + var_i
            for arm in FOLD_ARMS:
                lane_specs.append({
                    "src_lane": var_i,
                    "arm": arm,
                    "target_token_id": th["target_token_id"],
                    "name_blk": th["name_blk"],
                    "val_blk": th["val_blk"],
                    "val_offset": th["val_offset_in_blk"],
                    "history_seed": hist_seed,
                })
        tf0 = time.perf_counter()
        fold_outs = run_fold_lanes_batched(
            model,
            pair_cache,
            pair_unpacked,
            lane_specs,
            len(orig_t["prefix_ids"]),
            orig_t["query_ids"],
        )
        batched_fold_times.append(time.perf_counter() - tf0)

        # On pair 0 only, measure honest single-lane (B=1) wall-clock ms per arm for timing report (not stored in evidence JSON).
        if p_idx == 0:
            c1, u1 = prefill_prefix(model, orig_t["prefix_ids"])
            for arm in FOLD_ARMS:
                r1 = run_fold_arm(
                    model, c1, u1, arm, len(orig_t["prefix_ids"]), orig_t["query_ids"],
                    orig_t["target_token_id"], orig_t["name_blk"], orig_t["val_blk"],
                    orig_t["val_offset_in_blk"], seed * 1000,
                )
                single_lane_arm_ms[arm] = round(1000.0 * r1["elapsed_s"], 2)

        for var_i, (h, th) in enumerate(((orig_h, orig_t), (swap_h, swap_t))):
            arm_results: dict[str, Any] = {}
            d_res = dict(dense_outs[var_i])
            d_res.pop("elapsed_s", None)
            d_res["gen_text"] = decode_pre_eos(tok, d_res["gen_token_ids"], eos_ids)
            arm_results["dense"] = d_res

            offset = var_i * len(FOLD_ARMS)
            for a_i, arm in enumerate(FOLD_ARMS):
                f_res = dict(fold_outs[offset + a_i])
                f_res.pop("elapsed_s", None)
                f_res["gen_text"] = decode_pre_eos(tok, f_res["gen_token_ids"], eos_ids)
                arm_results[arm] = f_res

            records.append({
                "history_id": h["history_id"],
                "pair_id": h["pair_id"],
                "variant": h["variant"],
                "template": h["template"],
                "target_slot": h["target_slot"],
                "swap_slot": h["swap_slot"],
                "target_name": h["target_name"],
                "target_item": h["target_item"],
                "counterfactual_item": h["counterfactual_item"],
                "prefix_len": len(th["prefix_ids"]),
                "query_len": len(th["query_ids"]),
                "name_blk": th["name_blk"],
                "val_blk": th["val_blk"],
                "swap_val_blk": th["swap_val_blk"],
                "val_offset_in_blk": th["val_offset_in_blk"],
                "n_archived_blocks": th["n_archived_blocks"],
                "straddled": th["straddled"],
                "cache_bytes": cache_bytes,
                "arms": arm_results,
            })

        if (p_idx + 1) % 8 == 0 or (p_idx + 1) == len(pairs):
            print(f"[{model_key}] completed {p_idx + 1}/{len(pairs)} pairs ({time.perf_counter() - t_start:.1f}s)", flush=True)

    require(git_lock() == lock_info, "git tree changed during inference")

    payload = {
        "schema": "living-foldkv-radar-v1",
        "lock": lock_info,
        "split": split,
        "seed": seed,
        "n_pairs": n_pairs,
        "panel_sha256": panel_digest,
        "model_key": model_key,
        "model_name": MODEL_SPECS[model_key]["name"],
        "eos_token_ids": eos_ids,
        "model_file_sha256": model_hashes,
        "config": {
            "k_unfold": K_UNFOLD,
            "gen_tokens": GEN_TOKENS,
            "clr_k0": CLR_K0,
            "clr_kmin": CLR_KMIN,
            "clr_kmax": CLR_KMAX,
            "clr_eta": CLR_ETA,
            "clr_gamma": CLR_GAMMA,
            "clr_r": CLR_R,
            "clr_beta": CLR_BETA,
            "wf_tau": WF_TAU,
            "ema_rho": EMA_RHO,
            "ema_eta": EMA_ETA,
            "arms": list(ARMS),
        },
        "records": records,
    }
    digest = write_deterministic_json(out_dir / f"{model_key}.json", payload)

    timing_path = out_dir / f"{model_key}.timing.json"
    timing_summary = {
        "model_key": model_key,
        "total_seconds": round(time.perf_counter() - t_start, 3),
        "mean_pair_prefill_ms": round(1000.0 * sum(prefill_times) / max(1, len(prefill_times)), 2),
        "mean_pair_dense_ms": round(1000.0 * sum(dense_times) / max(1, len(dense_times)), 2),
        "mean_pair_22lane_fold_ms": round(1000.0 * sum(batched_fold_times) / max(1, len(batched_fold_times)), 2),
        "single_lane_pair0_arm_ms": single_lane_arm_ms,
        "optimized_flag": bool(not __debug__),
    }
    timing_path.write_text(json.dumps(timing_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[{model_key}] saved {out_dir / f'{model_key}.json'} sha256={digest}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path, help="Output directory (must not overwrite existing files)")
    ap.add_argument("--models", nargs="+", default=["smol135", "smol360", "qwen05"])
    ap.add_argument("--n-pairs", type=int, default=N_CONF_PAIRS)
    ap.add_argument("--seed", type=int, default=CONF_SEED)
    ap.add_argument("--split", choices=["confirmatory", "dev"], default="confirmatory")
    args = ap.parse_args()

    lock_info = git_lock()
    for mk in args.models:
        run_model(args.out_dir, mk, args.n_pairs, args.seed, args.split, lock_info)


if __name__ == "__main__":
    main()
