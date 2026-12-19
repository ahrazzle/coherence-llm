"""Locked confirmatory runner for Dual-Band Coherence-Capital Living Attention Suppression v3.

Enforces:
  - Clean Git tree & pre-run bundle digest recording (confirmatory refuses dirty trees).
  - Pre-inference static vocabulary disjointness audit (audit_vocab.py).
  - Both models (qwen05 & smol360) in one confirmatory invocation, 1 <= batch_size <= 16.
  - Exact offline model SHA-256 manifest verification before loading weights.
  - Startup eager-attention parity AND zero-bias rq crop+replay identity assertion strictly on DEV_V3 (seed=202).
  - Runtime cross-arm verification of shared Q3 & Q2 listen traces, fused k_qend, unshuffled delta_qend,
    and P3 vs dual_frozen first-two-token identity.
  - Exclusive (xb) minified deterministic JSON output + separate timing.json outside receipts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SUITE_DIR = Path(__file__).resolve().parent
ROOT = SUITE_DIR.parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from audit_vocab import audit_vocabularies
from controller import (
    ACTIVE_MAX_THRESH,
    BASE_EMA_KEEP,
    CAP_LOG,
    ENTROPY_MIN_TOT,
    EPS_ABS,
    EPS_REL,
    GATE_MIN,
    GEN_TOKENS,
    TRACE_SCHEMA,
    V3_HYST_INJECT,
    V3_HYST_RHO,
    V3_Q2_C0,
    V3_Q2_INJECT,
    V3_Q2_RMAX,
    V3_Q2_SHARP_POW,
    V3_Q3_C0,
    V3_Q3_INJECT,
    V3_Q3_RMAX,
    register_attention,
    run_arm_batch,
    serialize_arm_configs,
)
from panel import (
    CONF_SEED,
    DEV_PARITY_SEED,
    MODEL_CONDITION_ARMS,
    N_ADV_PAIRS,
    N_MISLEADING_PAIRS,
    N_MULTIREV_PAIRS,
    N_PROBE_PAIRS,
    N_SAFETY_PAIRS,
    Q2_LISTEN_GROUP,
    Q3_LISTEN_GROUP,
    build_panel,
    canonical_digest,
    prepare_instance,
    require,
)

MODEL_SPECS: dict[str, dict[str, Any]] = {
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
    by_qlen: dict[int, list[int]] = {}
    for idx, inst in enumerate(insts):
        qlen = len(inst["ids"]) - inst["prefill_end"]
        by_qlen.setdefault(qlen, []).append(idx)
    batches: list[list[int]] = []
    for qlen in sorted(by_qlen):
        idxs = by_qlen[qlen]
        for s in range(0, len(idxs), batch_size):
            batches.append(idxs[s : s + batch_size])
    return batches


def git_provenance(allow_dirty: bool) -> dict[str, Any]:
    def _git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

    head = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    status = _git("status", "--porcelain")
    dirty = bool(status)
    if not allow_dirty:
        require(not dirty, f"confirmatory run requires clean git tree; dirty:\n{status}")
        tar_bytes = subprocess.check_output(["git", "-C", str(ROOT), "archive", "--format=tar", head, SUITE_DIR.name])
        bundle_sha = hashlib.sha256(tar_bytes).hexdigest()
    else:
        try:
            tar_bytes = subprocess.check_output(
                ["git", "-C", str(ROOT), "archive", "--format=tar", head, SUITE_DIR.name],
                stderr=subprocess.DEVNULL,
            )
            bundle_sha = hashlib.sha256(tar_bytes).hexdigest()
        except subprocess.CalledProcessError:
            bundle_sha = "UNCOMMITTED_EXPLORATORY"
    return {
        "git_head": head,
        "git_branch": branch,
        "git_dirty": dirty,
        "pre_run_bundle_sha256": bundle_sha,
    }


def write_exclusive_json(path: Path, obj: Any, minified: bool = False) -> str:
    if minified:
        raw = (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode("utf-8")
    else:
        raw = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    with path.open("xb") as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def run_model_suite(
    model_key: str,
    panels: dict[str, list[dict[str, Any]]],
    panel_sha: str,
    prov: dict[str, Any],
    vocab_audit: dict[str, int],
    device: str,
    batch_size: int,
    seed: int,
    exploratory: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    model_dir, verified_files = verify_model_manifest(model_key)
    dtype = torch.float32
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    t_load0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=dtype,
        attn_implementation="living_mid",
    ).to(device)
    model.eval()
    load_s = round(time.time() - t_load0, 3)

    # Startup guards strictly on DEV_V3 (mode="dev", seed=202 — never exposes CONF_V3!)
    dev_panel = build_panel(
        seed=DEV_PARITY_SEED,
        mode="dev",
        n_safety_pairs=1,
        n_misleading_pairs=1,
        n_multirev_pairs=1,
        n_probe_pairs=1,
        n_adv_pairs=1,
    )
    inst_dev = prepare_instance(tok, dev_panel["misleading"][0])

    out_custom = run_arm_batch(model, tok, device, dtype, [inst_dev], [0], "dense", max_new=GEN_TOKENS)
    model.set_attn_implementation("eager")
    out_eager = run_arm_batch(model, tok, device, dtype, [inst_dev], [0], "dense", max_new=GEN_TOKENS)
    model.set_attn_implementation("living_mid")
    require(
        out_custom[0]["gen_ids"] == out_eager[0]["gen_ids"],
        f"eager parity failed on {model_key}: {out_custom[0]['text']!r} vs {out_eager[0]['text']!r}",
    )

    out_zero_rq = run_arm_batch(
        model, tok, device, dtype, [inst_dev], [0], "rq_zero_check", max_new=GEN_TOKENS, verify_replay_invariants=True
    )
    require(
        out_zero_rq[0]["gen_ids"] == out_custom[0]["gen_ids"],
        f"zero-bias rq replay parity failed on {model_key}",
    )

    conditions_out: dict[str, Any] = {}
    timing_out: dict[str, Any] = {"load_s": load_s, "conditions": {}}
    t_model0 = time.time()

    cond_map = MODEL_CONDITION_ARMS[model_key]
    for cond_name, arms in cond_map.items():
        items = panels[cond_name]
        insts = [prepare_instance(tok, it) for it in items]

        # Verify static lexical identities algebraically
        lex_uniform = False
        lex_unique_target = False
        if cond_name in ("multi_rev", "wording_probe"):
            for inst in insts:
                require(len(set(inst["lex_scores"])) == 1, f"non-uniform lex_scores on {cond_name}: {inst['lex_scores']}")
            lex_uniform = True
        elif cond_name in ("misleading", "status_switch_probe"):
            for inst in insts:
                ts = inst["target_idx"]
                ls = inst["lex_scores"]
                others = [ls[i] for i in range(len(ls)) if i != ts]
                require(ls[ts] > max(others), f"target not unique lexical winner on {cond_name}: {ls}, ts={ts}")
            lex_unique_target = True

        batches = group_batches_by_qlen(insts, batch_size)
        cond_arms_out: dict[str, list[dict[str, Any]]] = {}
        listen_traces_out: dict[str, list[dict[str, Any]]] = {}
        cond_timing: dict[str, float] = {}

        print(
            f"[{model_key}] condition={cond_name} ({len(items)//2} pairs, {len(arms)} arms, {len(batches)} qlen-grouped batches)",
            flush=True,
        )
        for arm in arms:
            t_arm0 = time.time()
            ordered_rows: list[dict[str, Any] | None] = [None] * len(items)
            ordered_q3t: list[dict[str, Any] | None] = [None] * len(items)
            ordered_q2t: list[dict[str, Any] | None] = [None] * len(items)
            for bi, idxs in enumerate(batches):
                sub_inst = [insts[i] for i in idxs]
                sub_it = [items[i] for i in idxs]
                res_batch = run_arm_batch(
                    model,
                    tok,
                    device,
                    dtype,
                    sub_inst,
                    [it["pair_id"] for it in sub_it],
                    arm,
                    max_new=GEN_TOKENS,
                    verify_replay_invariants=(bi == 0),
                )
                for orig_i, it, inst, r in zip(idxs, sub_it, sub_inst, res_batch):
                    ordered_q3t[orig_i] = r.pop("_q3_trace", None)
                    ordered_q2t[orig_i] = r.pop("_q2_trace", None)
                    row: dict[str, Any] = {
                        "pair_id": it["pair_id"],
                        "order": it["order"],
                        "target_order": it["target_order"],
                        "target_name": it["target_name"],
                        "name_tok_len": inst["name_tok_len"],
                        "target_slot": it["target_slot"],
                        "states": it["states"],
                        "answer": it["answer"],
                        "prefill_end": inst["prefill_end"],
                        "prompt_len": len(inst["ids"]),
                        "gen_ids": r["gen_ids"],
                        "text": r["text"],
                        "focus": r["focus"],
                        "gen_summary": r["gen_summary"],
                    }
                    if r["gen_trace"] is not None:
                        row["gen_trace"] = r["gen_trace"]
                    if "approved_slot" in it:
                        row["approved_slot"] = it["approved_slot"]
                    if "cancelled_slot" in it:
                        row["cancelled_slot"] = it["cancelled_slot"]
                    ordered_rows[orig_i] = row

            final_rows = [r for r in ordered_rows if r is not None]
            require(len(final_rows) == len(items), f"missing rows for {model_key}/{cond_name}/{arm}")

            # Deduplicate and cross-verify shared Q3/Mid & Q2 listen traces!
            if len(insts[0]["block_spans"]) > 1:
                for grp_map, collected in ((Q3_LISTEN_GROUP, ordered_q3t), (Q2_LISTEN_GROUP, ordered_q2t)):
                    grp = grp_map[arm]
                    if grp is None:
                        continue
                    final_lt = [lt for lt in collected if lt is not None]
                    require(len(final_lt) == len(items), f"missing {grp} traces for {model_key}/{cond_name}/{arm}")
                    if grp not in listen_traces_out:
                        listen_traces_out[grp] = final_lt
                    else:
                        ref_lt = listen_traces_out[grp]
                        for hi in range(len(items)):
                            require(
                                final_lt[hi] == ref_lt[hi],
                                f"shared {grp} listen trace mismatch on {model_key}/{cond_name}/{arm} hist={hi}",
                            )

            cond_arms_out[arm] = final_rows
            elapsed = round(time.time() - t_arm0, 3)
            cond_timing[arm] = elapsed
            print(f"  {model_key:7s} | {cond_name:20s} | {arm:16s} | {len(items):3d} histories in {elapsed:5.1f}s", flush=True)

        # Cross-arm runtime invariants on core cells
        if "P3" in cond_arms_out and cond_name != "clean":
            p3_rows = cond_arms_out["P3"]
            for peer in ("dual_frozen", "dual_r1", "dual_shuffled"):
                if peer in cond_arms_out:
                    for hi, (rp, r2) in enumerate(zip(p3_rows, cond_arms_out[peer])):
                        require(rp["focus"]["k_qend"] == r2["focus"]["k_qend"], f"fused k_qend mismatch P3 vs {peer} hist={hi}")
                        if peer != "dual_shuffled":
                            require(rp["focus"]["delta_qend"] == r2["focus"]["delta_qend"], f"delta_qend mismatch P3 vs {peer} hist={hi}")
            if "dual_frozen" in cond_arms_out:
                for hi, (rp, rf) in enumerate(zip(p3_rows, cond_arms_out["dual_frozen"])):
                    require(rp["focus"]["first_gen_id"] == rf["focus"]["first_gen_id"], f"P3 vs dual_frozen first_gen_id mismatch hist={hi}")
                    n_chk = min(2, len(rp["gen_ids"]), len(rf["gen_ids"]))
                    require(rp["gen_ids"][:n_chk] == rf["gen_ids"][:n_chk], f"P3 vs dual_frozen first-2-token mismatch hist={hi}")

        conditions_out[cond_name] = {
            "n_pairs": len(items) // 2,
            "n_histories": len(items),
            "lexical_uniform_verified": lex_uniform,
            "lexical_unique_target_verified": lex_unique_target,
            "listen_traces": listen_traces_out,
            "arms": cond_arms_out,
        }
        timing_out["conditions"][cond_name] = cond_timing

    timing_out["total_wall_s"] = round(time.time() - t_model0, 3)
    L = int(model.config.num_hidden_layers)
    payload = {
        "schema_version": "living_attention_reasoning_v3",
        "mode": "exploratory" if exploratory else "confirmatory",
        "vocab_set": "DEV_V3" if exploratory else "CONF_V3",
        "vocab_audit": vocab_audit,
        "model_key": model_key,
        "model_name": MODEL_SPECS[model_key]["name"],
        "num_hidden_layers": L,
        "q2_layer_range": [L // 4, L // 2],
        "q3_layer_range": [L // 2, (3 * L) // 4],
        "mid_layer_range": [L // 4, (3 * L) // 4],
        "device": device,
        "dtype": "float32",
        "batch_size": batch_size,
        "seed": seed,
        "panel_sha256": panel_sha,
        "eager_parity_verified": True,
        "zero_bias_rq_parity_verified": True,
        "parity_seed": DEV_PARITY_SEED,
        "parity_vocab_set": "DEV_V3",
        "provenance": prov,
        "verified_model_files_sha256": verified_files,
        "controller_constants": {
            "cap_log": round(CAP_LOG, 10),
            "base_ema_keep": BASE_EMA_KEEP,
            "entropy_min_tot": ENTROPY_MIN_TOT,
            "gate_min": GATE_MIN,
            "active_max_thresh": ACTIVE_MAX_THRESH,
            "eps_rel": EPS_REL,
            "eps_abs": EPS_ABS,
            "gen_tokens": GEN_TOKENS,
            "v3_q2_c0": V3_Q2_C0,
            "v3_q2_sharp_pow": V3_Q2_SHARP_POW,
            "v3_q2_rmax": V3_Q2_RMAX,
            "v3_q2_inject": V3_Q2_INJECT,
            "v3_q3_c0": V3_Q3_C0,
            "v3_q3_rmax": V3_Q3_RMAX,
            "v3_q3_inject": V3_Q3_INJECT,
            "v3_hyst_rho": V3_HYST_RHO,
            "v3_hyst_inject": V3_HYST_INJECT,
        },
        "arm_configs": serialize_arm_configs(),
        "trace_schema": TRACE_SCHEMA,
        "conditions": conditions_out,
    }

    del model
    if device == "mps":
        torch.mps.empty_cache()
    return payload, timing_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Dual-Band Coherence-Capital Living Attention v3 suite.")
    ap.add_argument("out_dir", help="Fresh output directory (exclusive xb writes)")
    ap.add_argument("--models", nargs="+", default=["qwen05", "smol360"], choices=list(MODEL_SPECS.keys()))
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=CONF_SEED)
    ap.add_argument("--n-safety-pairs", type=int, default=N_SAFETY_PAIRS)
    ap.add_argument("--n-misleading-pairs", type=int, default=N_MISLEADING_PAIRS)
    ap.add_argument("--n-multirev-pairs", type=int, default=N_MULTIREV_PAIRS)
    ap.add_argument("--n-probe-pairs", type=int, default=N_PROBE_PAIRS)
    ap.add_argument("--n-adv-pairs", type=int, default=N_ADV_PAIRS)
    ap.add_argument("--exploratory", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.exploratory:
        require(abs(args.seed) != CONF_SEED, f"exploratory mode cannot use reserved confirmatory seed={CONF_SEED} (or its negation)")
    else:
        require(args.seed == CONF_SEED, f"confirmatory mode requires seed={CONF_SEED}")
        require(set(args.models) == set(MODEL_SPECS.keys()), f"confirmatory mode requires both models {sorted(MODEL_SPECS.keys())} in one invocation")
        require(1 <= args.batch_size <= 16, f"confirmatory mode requires 1 <= batch_size <= 16, got {args.batch_size}")
        require(args.n_safety_pairs == N_SAFETY_PAIRS, f"confirmatory mode requires n_safety_pairs={N_SAFETY_PAIRS}")
        require(args.n_misleading_pairs == N_MISLEADING_PAIRS, f"confirmatory mode requires n_misleading_pairs={N_MISLEADING_PAIRS}")
        require(args.n_multirev_pairs == N_MULTIREV_PAIRS, f"confirmatory mode requires n_multirev_pairs={N_MULTIREV_PAIRS}")
        require(args.n_probe_pairs == N_PROBE_PAIRS, f"confirmatory mode requires n_probe_pairs={N_PROBE_PAIRS}")
        require(args.n_adv_pairs == N_ADV_PAIRS, f"confirmatory mode requires n_adv_pairs={N_ADV_PAIRS}")
        require(not args.allow_dirty, "--allow-dirty requires --exploratory")

    vocab_audit = audit_vocabularies()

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
    panel_mode = "dev" if args.exploratory else "confirmatory"
    panels = build_panel(
        seed=args.seed,
        mode=panel_mode,
        n_safety_pairs=args.n_safety_pairs,
        n_misleading_pairs=args.n_misleading_pairs,
        n_multirev_pairs=args.n_multirev_pairs,
        n_probe_pairs=args.n_probe_pairs,
        n_adv_pairs=args.n_adv_pairs,
    )
    panel_sha = canonical_digest(panels)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timing_path = out_dir / "timing.json"
    require(not timing_path.exists(), f"refusing to reuse directory with existing timing.json: {timing_path}")
    for mk in args.models:
        require(not (out_dir / f"{mk}.json").exists(), f"refusing to overwrite existing output: {out_dir / f'{mk}.json'}")

    timing_all: dict[str, Any] = {
        "device": device,
        "dtype": "float32",
        "batch_size": args.batch_size,
        "python_optimize": sys.flags.optimize,
        "dont_write_bytecode": sys.flags.dont_write_bytecode,
        "git_head": prov["git_head"],
        "git_branch": prov["git_branch"],
        "models": {},
    }

    for mk in args.models:
        out_path = out_dir / f"{mk}.json"
        payload, timing_m = run_model_suite(
            mk,
            panels,
            panel_sha,
            prov,
            vocab_audit,
            device,
            args.batch_size,
            args.seed,
            args.exploratory,
        )
        digest = write_exclusive_json(out_path, payload, minified=True)
        timing_all["models"][mk] = timing_m
        print(f"[DONE] {out_path} sha256={digest}", flush=True)

    write_exclusive_json(timing_path, timing_all, minified=False)


if __name__ == "__main__":
    main()
