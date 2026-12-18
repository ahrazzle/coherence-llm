"""Deterministic offline confirmatory runner for Living Attention Suppression."""
from __future__ import annotations

import argparse
import collections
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

SUITE_DIR = Path(__file__).resolve().parent
ROOT = SUITE_DIR.parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from controller import (
    ACTIVE_MAX_THRESH,
    BASE_EMA_KEEP,
    BETA_SUPPRESS,
    CAP_LOG,
    CONDITION_ARMS,
    ENTROPY_MIN_TOT,
    EPS_ABS,
    EPS_REL,
    GAIN,
    GATE_MIN,
    GEN_TOKENS,
    R_COORD,
    RHO_BASE,
    register_attention,
    run_arm_batch,
)
from panel import (
    CONF_SEED,
    DEV_PARITY_SEED,
    N_SAFETY_PAIRS,
    N_STRESS_PAIRS,
    build_panel,
    canonical_digest,
    prepare_instance,
    require,
)

MODEL_SPECS: dict[str, dict[str, str]] = {
    "qwen05": {
        "name": "Qwen/Qwen2.5-0.5B-Instruct",
        "dir": ".local/donors/qwen",
        "manifest": "donors/models.json",
        "manifest_kind": "donors_json",
        "key": "qwen",
    },
    "smol360": {
        "name": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "dir": ".local/bridge/models/360",
        "manifest": "bridge/MODELS.sha256",
        "manifest_kind": "sha256_file",
        "prefix": "360/",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model_manifest(model_key: str) -> tuple[Path, dict[str, str]]:
    spec = MODEL_SPECS[model_key]
    model_dir = ROOT / spec["dir"]
    require(model_dir.exists(), f"missing offline model directory: {model_dir}")
    manifest_path = ROOT / spec["manifest"]
    require(manifest_path.exists(), f"missing manifest: {manifest_path}")
    verified: dict[str, str] = {}

    if spec["manifest_kind"] == "sha256_file":
        prefix = spec["prefix"]
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            digest, rel = line.split()
            if not rel.startswith(prefix):
                continue
            fname = rel[len(prefix) :]
            fpath = model_dir / fname
            require(fpath.exists(), f"missing model file: {fpath}")
            got = sha256_file(fpath)
            require(got == digest, f"SHA-256 mismatch for {fpath}: {got} != {digest}")
            verified[fname] = got
    elif spec["manifest_kind"] == "donors_json":
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))[spec["key"]]
        for fname, digest in meta["files"].items():
            fpath = model_dir / fname
            require(fpath.exists(), f"missing model file: {fpath}")
            got = sha256_file(fpath)
            require(got == digest, f"SHA-256 mismatch for {fpath}: {got} != {digest}")
            verified[fname] = got
    else:
        raise ValueError(f"unknown manifest_kind: {spec['manifest_kind']}")

    require(len(verified) >= 4, f"too few verified files for {model_key}: {verified}")
    return model_dir, verified


def group_batches_by_qlen(insts: list[dict[str, Any]], batch_size: int) -> list[list[int]]:
    """Group instance indices by exact question suffix length (len(ids) - prefill_end) before batching.

    Guarantees that inside every left-padded batch all rows share identical q_start_col == pre_cut,
    eliminating any block-span crossing of pre_cut under variable question lengths (closes R1 P0-1).
    """
    require(batch_size >= 1, f"invalid batch_size: {batch_size}")
    buckets: dict[int, list[int]] = collections.defaultdict(list)
    for idx, inst in enumerate(insts):
        q_len = len(inst["ids"]) - int(inst["prefill_end"])
        buckets[q_len].append(idx)
    batches: list[list[int]] = []
    for q_len in sorted(buckets):
        idxs = buckets[q_len]
        for b0 in range(0, len(idxs), batch_size):
            batches.append(idxs[b0 : b0 + batch_size])
    return batches


def git_provenance(allow_dirty: bool) -> dict[str, Any]:
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True
    ).strip()
    status = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip()
    dirty = bool(status)
    if dirty and not allow_dirty:
        raise RuntimeError(
            "refusing confirmatory run on a dirty Git worktree; commit locked suite first "
            "(or pass --exploratory --allow-dirty for non-confirmatory dev checks)"
        )
    archive_bytes = subprocess.check_output(
        ["git", "-C", str(ROOT), "archive", "--format=tar", "HEAD", "living_attention_reasoning"]
    )
    bundle_sha = hashlib.sha256(archive_bytes).hexdigest()
    return {
        "git_head": head,
        "git_branch": branch,
        "git_dirty": dirty,
        "pre_run_bundle_sha256": bundle_sha,
    }


def write_exclusive_json(path: Path, payload: Any) -> str:
    raw = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True).encode("utf-8") + b"\n"
    with path.open("xb") as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def run_model_suite(
    model_key: str,
    panels: dict[str, list[dict[str, Any]]],
    panel_sha: str,
    prov: dict[str, Any],
    device: str,
    batch_size: int,
    seed: int,
    exploratory: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    model_dir, verified_files = verify_model_manifest(model_key)
    dtype = torch.float32
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    t_load0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=dtype,
        attn_implementation="living_mid",
    ).to(device)
    model.eval()
    load_s = round(time.time() - t_load0, 3)

    # Startup parity guard on an isolated development-seed history (never touches confirmatory panel!)
    dev_parity_panel = build_panel(seed=DEV_PARITY_SEED, n_safety_pairs=1, n_stress_pairs=1)
    inst_dev = prepare_instance(tok, dev_parity_panel["misleading"][0])
    out_custom = run_arm_batch(model, tok, device, dtype, [inst_dev], [0], "dense", max_new=GEN_TOKENS)
    model.set_attn_implementation("eager")
    out_eager = run_arm_batch(model, tok, device, dtype, [inst_dev], [0], "dense", max_new=GEN_TOKENS)
    model.set_attn_implementation("living_mid")
    require(
        out_custom[0]["gen_ids"] == out_eager[0]["gen_ids"],
        f"eager parity failed on {model_key}: {out_custom[0]['text']!r} vs {out_eager[0]['text']!r}",
    )

    conditions_out: dict[str, Any] = {}
    timing_out: dict[str, Any] = {"load_s": load_s, "conditions": {}}
    t_model0 = time.time()

    for cond_name in ("clean", "neutral_pad", "misleading", "multi_rev"):
        items = panels[cond_name]
        insts = [prepare_instance(tok, it) for it in items]
        batches = group_batches_by_qlen(insts, batch_size)
        arms = CONDITION_ARMS[cond_name]
        cond_arms_out: dict[str, list[dict[str, Any]]] = {}
        cond_timing: dict[str, float] = {}

        print(
            f"[{model_key}] condition={cond_name} ({len(items)//2} pairs, {len(arms)} arms, {len(batches)} qlen-grouped batches)",
            flush=True,
        )
        for arm in arms:
            t_arm0 = time.time()
            ordered_rows: list[dict[str, Any] | None] = [None] * len(items)
            for idxs in batches:
                sub_inst = [insts[i] for i in idxs]
                sub_it = [items[i] for i in idxs]
                res_batch = run_arm_batch(
                    model, tok, device, dtype, sub_inst, [it["pair_id"] for it in sub_it], arm, max_new=GEN_TOKENS
                )
                for orig_i, it, inst, r in zip(idxs, sub_it, sub_inst, res_batch):
                    ordered_rows[orig_i] = {
                        "pair_id": it["pair_id"],
                        "order": it["order"],
                        "target_name": it["target_name"],
                        "target_slot": it["target_slot"],
                        "prompt_len": len(inst["ids"]),
                        "prefill_end": inst["prefill_end"],
                        "states": it["states"],
                        "answer": it["answer"],
                        **r,
                    }
            arm_rows = [r for r in ordered_rows if r is not None]
            require(len(arm_rows) == len(items), f"missing rows in {model_key}/{cond_name}/{arm}")
            wall_arm = round(time.time() - t_arm0, 3)
            cond_arms_out[arm] = arm_rows
            cond_timing[arm] = wall_arm
            print(f"  {model_key} | {cond_name:11s} | {arm:16s} | {len(arm_rows)} histories in {wall_arm:5.1f}s", flush=True)

        conditions_out[cond_name] = {
            "n_pairs": len(items) // 2,
            "n_histories": len(items),
            "arms": cond_arms_out,
        }
        timing_out["conditions"][cond_name] = cond_timing

    timing_out["total_wall_s"] = round(time.time() - t_model0, 3)

    L = int(model.config.num_hidden_layers)
    payload = {
        "schema_version": "living_attention_reasoning_v1",
        "mode": "exploratory" if exploratory else "confirmatory",
        "model_key": model_key,
        "model_name": MODEL_SPECS[model_key]["name"],
        "num_hidden_layers": L,
        "mid_layer_range": [L // 4, (3 * L) // 4],
        "device": device,
        "dtype": "float32",
        "batch_size": batch_size,
        "seed": seed,
        "panel_sha256": panel_sha,
        "eager_parity_verified": True,
        "eager_parity_seed": DEV_PARITY_SEED,
        "provenance": prov,
        "verified_model_files_sha256": verified_files,
        "controller_config": {
            "cap_log": round(CAP_LOG, 10),
            "beta_suppress": BETA_SUPPRESS,
            "gain": GAIN,
            "rho_base": RHO_BASE,
            "r_coord": R_COORD,
            "base_ema_keep": BASE_EMA_KEEP,
            "entropy_min_tot": ENTROPY_MIN_TOT,
            "gate_min": GATE_MIN,
            "active_max_thresh": ACTIVE_MAX_THRESH,
            "eps_rel": EPS_REL,
            "eps_abs": EPS_ABS,
            "gen_tokens": GEN_TOKENS,
        },
        "conditions": conditions_out,
    }

    del model
    if device == "mps":
        torch.mps.empty_cache()
    return payload, timing_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Living Attention Suppression confirmatory suite.")
    ap.add_argument("out_dir", help="Fresh output directory (refuses overwrite via exclusive xb writes)")
    ap.add_argument("--models", nargs="+", default=["qwen05", "smol360"], choices=list(MODEL_SPECS.keys()))
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=CONF_SEED)
    ap.add_argument("--n-safety-pairs", type=int, default=N_SAFETY_PAIRS)
    ap.add_argument("--n-stress-pairs", type=int, default=N_STRESS_PAIRS)
    ap.add_argument("--exploratory", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.exploratory:
        require(abs(args.seed) != CONF_SEED, f"exploratory mode cannot use reserved confirmatory seed={CONF_SEED} (or its negation)")
    else:
        require(args.seed == CONF_SEED, f"confirmatory mode requires seed={CONF_SEED}")
        require(args.n_safety_pairs == N_SAFETY_PAIRS, f"confirmatory mode requires n_safety_pairs={N_SAFETY_PAIRS}")
        require(args.n_stress_pairs == N_STRESS_PAIRS, f"confirmatory mode requires n_stress_pairs={N_STRESS_PAIRS}")
        require(not args.allow_dirty, "--allow-dirty requires --exploratory")

    device = args.device
    if device == "mps":
        require(torch.backends.mps.is_available(), "MPS requested but not available")
    else:
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    torch.set_grad_enabled(False)

    register_attention()
    prov = git_provenance(allow_dirty=args.allow_dirty)
    panels = build_panel(
        seed=args.seed,
        n_safety_pairs=args.n_safety_pairs,
        n_stress_pairs=args.n_stress_pairs,
    )
    panel_sha = canonical_digest(panels)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timing_all: dict[str, Any] = {
        "device": device,
        "dtype": "float32",
        "batch_size": args.batch_size,
        "python_optimize": sys.flags.optimize,
        "git_head": prov["git_head"],
        "models": {},
    }

    for mk in args.models:
        out_path = out_dir / f"{mk}.json"
        require(not out_path.exists(), f"refusing to overwrite existing output: {out_path}")
        payload, timing_m = run_model_suite(
            mk, panels, panel_sha, prov, device, args.batch_size, args.seed, args.exploratory
        )
        digest = write_exclusive_json(out_path, payload)
        timing_all["models"][mk] = timing_m
        print(f"[DONE] {out_path} sha256={digest}", flush=True)

    timing_path = out_dir / "timing.json"
    if not timing_path.exists():
        write_exclusive_json(timing_path, timing_all)


if __name__ == "__main__":
    main()
