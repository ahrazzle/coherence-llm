"""Deterministic offline confirmatory runner for Living Radar v2A (Anytime Awakening)."""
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
if not (PINNED_LLM / "coherence_llm" / "memory" / "fold_cache.py").exists():
    raise RuntimeError(f"missing pinned coherence_llm export: {PINNED_LLM}")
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
    prefill_prefix_batch,
    run_dense_batch,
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
    archive = git("archive", "HEAD", "living_radar_v2a")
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
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()
    return model, tok, verified_hashes


def write_deterministic_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    digest = sha256_bytes(raw)
    with path.open("xb") as f:
        f.write(raw)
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
    out_path = out_dir / f"{model_key}.json"
    require(not out_path.exists(), f"refusing to overwrite existing evidence: {out_path}")

    pairs = build_pairs(n_pairs=n_pairs, seed=seed, split=split)
    panel_sha = canonical_digest(pairs)
    model, tok, model_hashes = verify_and_load_model(model_key)
    eos_ids = eos_token_ids_of(model, tok)
    n_layers = len(model.model.layers)

    records: list[dict[str, Any]] = []
    prefill_times: list[float] = []
    dense_times: list[float] = []
    batched_fold_times: list[float] = []
    single_lane_arm_ms: dict[str, float] = {}

    for pi, pair in enumerate(pairs):
        tp = tokenize_and_verify_pair(pair, tok)
        po, ps = tp["orig"], tp["swap"]
        q_ids = tp["query_ids"]
        name_q_pos = int(tp["name_q_pos"])

        t_pf = time.perf_counter()
        base_cache, base_unpacked = prefill_prefix_batch(model, [po["prefix_ids"], ps["prefix_ids"]])
        prefill_times.append(time.perf_counter() - t_pf)
        cbytes = cache_backing_bytes_per_lane(base_cache, n_lanes=2, n_layers=n_layers, unpacked_fp32_layers=base_unpacked)

        t_dn = time.perf_counter()
        dense_res = run_dense_batch(
            model,
            [po["prefix_ids"], ps["prefix_ids"]],
            [q_ids, q_ids],
            [po["target_token_id"], ps["target_token_id"]],
            [po["val_pos"], ps["val_pos"]],
        )
        dense_times.append(time.perf_counter() - t_dn)

        # Single-lane timing sample on pair 0 orig (saved in timing.json only, never in deterministic JSON)
        pair_seed = seed + pair["pair_id"] * 100
        if pi == 0:
            for arm in FOLD_ARMS:
                t_s = time.perf_counter()
                run_fold_lanes_batched(
                    model,
                    base_cache,
                    base_unpacked,
                    [{
                        "src_lane": 0,
                        "arm": arm,
                        "target_token_id": po["target_token_id"],
                        "name_blk": po["name_blk"],
                        "val_blk": po["val_blk"],
                        "val_offset": po["val_offset_in_blk"],
                        "history_seed": pair_seed,
                    }],
                    prefix_len=po["prefix_len"],
                    query_ids=q_ids,
                    name_q_pos=name_q_pos,
                )
                single_lane_arm_ms[arm] = round(1000.0 * (time.perf_counter() - t_s), 2)

        lane_specs: list[dict[str, Any]] = []
        for vi, (vkey, tv) in enumerate((("orig", po), ("swap", ps))):
            for arm in FOLD_ARMS:
                lane_specs.append({
                    "src_lane": vi,
                    "arm": arm,
                    "target_token_id": tv["target_token_id"],
                    "name_blk": tv["name_blk"],
                    "val_blk": tv["val_blk"],
                    "val_offset": tv["val_offset_in_blk"],
                    "history_seed": pair_seed,
                })

        t_bf = time.perf_counter()
        fold_res = run_fold_lanes_batched(
            model,
            base_cache,
            base_unpacked,
            lane_specs,
            prefix_len=po["prefix_len"],
            query_ids=q_ids,
            name_q_pos=name_q_pos,
        )
        batched_fold_times.append(time.perf_counter() - t_bf)

        n_fold = len(FOLD_ARMS)
        for vi, (vkey, tv) in enumerate((("orig", po), ("swap", ps))):
            v_meta = pair[vkey]
            arms_out: dict[str, Any] = {}
            dn = dense_res[vi]
            arms_out["dense"] = {
                "gen_token_ids": dn["gen_token_ids"],
                "gen_text": decode_pre_eos(tok, dn["gen_token_ids"], eos_ids),
                "target_nll": dn["target_nll"],
                "val_attn_mass": dn["val_attn_mass"],
                "tlast_val_blk_hit_rate": dn["tlast_val_blk_hit_rate"],
                "tlast_name_blk_hit_rate": dn["tlast_name_blk_hit_rate"],
                "tname_l6_9_val_blk_hit_rate": dn["tname_l6_9_val_blk_hit_rate"],
                "tname_ge3_val_blk_hit_rate": dn["tname_ge3_val_blk_hit_rate"],
                "living_telemetry": None,
            }
            for ai, arm in enumerate(FOLD_ARMS):
                fr = fold_res[vi * n_fold + ai]
                arms_out[arm] = {
                    "gen_token_ids": fr["gen_token_ids"],
                    "gen_text": decode_pre_eos(tok, fr["gen_token_ids"], eos_ids),
                    "target_nll": fr["target_nll"],
                    "val_attn_mass": fr["val_attn_mass"],
                    "tlast_val_blk_hit_rate": fr["tlast_val_blk_hit_rate"],
                    "tlast_name_blk_hit_rate": fr["tlast_name_blk_hit_rate"],
                    "tname_l6_9_val_blk_hit_rate": fr["tname_l6_9_val_blk_hit_rate"],
                    "tname_ge3_val_blk_hit_rate": fr["tname_ge3_val_blk_hit_rate"],
                    "living_telemetry": fr["living_telemetry"],
                }

            records.append({
                "pair_id": int(pair["pair_id"]),
                "variant": vkey,
                "history_id": v_meta["history_id"],
                "template": pair["template"],
                "target_slot": int(pair["target_slot"]),
                "swap_slot": int(pair["swap_slot"]),
                "target_name": pair["target_name"],
                "target_item": v_meta["target_item"],
                "counterfactual_item": v_meta["counterfactual_item"],
                "prefix_len": int(tv["prefix_len"]),
                "query_len": int(tv["query_len"]),
                "name_q_pos": int(tv["name_q_pos"]),
                "n_archived_blocks": int(tv["n_archived_blocks"]),
                "name_blk": int(tv["name_blk"]),
                "val_blk": int(tv["val_blk"]),
                "val_offset_in_blk": int(tv["val_offset_in_blk"]),
                "swap_val_blk": int(tv["swap_val_blk"]),
                "straddled": bool(tv["straddled"]),
                "cache_bytes": cbytes,
                "arms": arms_out,
            })

        if (pi + 1) % 8 == 0 or (pi + 1) == n_pairs:
            print(f"[{model_key}] completed {pi + 1}/{n_pairs} pairs ({time.perf_counter() - t_start:.1f}s)", flush=True)

    # Confirm clean git state at completion too
    end_lock = git_lock()
    require(end_lock == lock_info, f"git lock mutated during run: {lock_info} -> {end_lock}")

    payload = {
        "schema": "living_radar_v2a.evidence.v1",
        "model_key": model_key,
        "model_name": MODEL_SPECS[model_key]["name"],
        "num_layers": n_layers,
        "split": split,
        "seed": seed,
        "n_pairs": n_pairs,
        "panel_sha256": panel_sha,
        "lock": lock_info,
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
            "preview_rule": "event_gated_unscaled_cumulative_single_commit",
            "arms": list(ARMS),
        },
        "records": records,
    }
    digest = write_deterministic_json(out_path, payload)

    timing_path = out_dir / f"{model_key}.timing.json"
    timing_summary = {
        "model_key": model_key,
        "total_seconds": round(time.perf_counter() - t_start, 3),
        "mean_pair_prefill_ms": round(1000.0 * sum(prefill_times) / max(1, len(prefill_times)), 2),
        "mean_pair_dense_ms": round(1000.0 * sum(dense_times) / max(1, len(dense_times)), 2),
        "mean_pair_26lane_fold_ms": round(1000.0 * sum(batched_fold_times) / max(1, len(batched_fold_times)), 2),
        "single_lane_pair0_arm_ms": single_lane_arm_ms,
        "optimized_flag": bool(not __debug__),
    }
    timing_path.write_text(json.dumps(timing_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[{model_key}] saved {out_path} sha256={digest}", flush=True)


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
