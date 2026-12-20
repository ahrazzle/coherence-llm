"""Deterministic Locked Runner for Living FoldCore Working Memory Frontier Suite v1 (Stage 1 Local Primary).

Stage 1 executes on Apple Silicon MPS (float32):
  - Qwen/Qwen2.5-0.5B-Instruct: F1 (16-note symbolic 2-hop), F2 (100% leak-free 3-hop blind-64 prose +
    balanced B=1 post-prefill physical timing), F3 (paired 2-order coupled cross-band resonance & safety).
  - LiquidAI/LFM2-350M: strictly untouched-listening middle-attention radar localization check.

Stage 2 Cloud GPU Cross-Scale Replication (Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct) is deferred to a
separately locked follow-on suite with zero interim credit here.

Strict provenance & determinism:
  - Confirmatory runs (`--mode conf`) require clean Git HEAD, exact CONF_SEED=20261223, PYTHONHASHSEED=0,
    available Apple Silicon MPS (no silent CPU fallback), passing audit_vocabularies(), passing startup
    5-way dev parity matrix, and exclusive-create canonical JSON shards.
  - Non-deterministic execution metadata (`run_meta.json`: sys.flags.optimize, pid, torch/transformers versions)
    and wall-clock physical timing (`timing_f2_qwen05.json`) live strictly outside deterministic shards.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import audit_vocab as AV
from . import engine as E
from . import panel as P

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent

LOCKED_BUNDLE_FILES: list[str] = [
    "__init__.py",
    "PROTOCOL.md",
    "audit_vocab.py",
    "conf_vocab.json",
    "engine.py",
    "historical_exclusions.json",
    "panel.py",
    "run.py",
    "score.py",
    "test_suite.py",
]

LOCAL_MODEL_PATHS: dict[str, str] = {
    "qwen05": ".local/donors/qwen",
    "lfm2": ".local/donors/liquid",
}

F1_PRIMARY_ARMS = ["living_phys", "dense", "frozen2", "random_cursor_yoked"]
F1_DIAG_ARMS = ["clean_dense", "frozen1", "shuffled_live", "oracle_all"]
F2_PRIMARY_ARMS = ["living_phys", "dense", "frozen2", "random_cursor_yoked"]
F2_DIAG_ARMS = ["clean_dense", "frozen1", "shuffled_live", "oracle_all", "oracle_k2"]
F2_ABL_ARMS = ["living_ref0", "living_ord_sharp"]

F3_CONDITION_ARMS: dict[str, list[str]] = {
    "clean": ["dense", "coupled_raw6"],
    "neutral_pad": ["dense", "P3_add", "coupled_raw6"],
    "status_switch": ["dense", "P3_add", "Q3_hyst", "coupled_raw6"],
    "multi_rev": ["dense", "P3_add", "Q3_hyst", "coupled_raw6"],
    "adv_negation": ["dense", "P3_add", "Q3_hyst", "coupled_raw6"],
    "misleading": ["dense", "P3_add", "Q3_hyst", "coupled_raw6"],
    "long_clean": ["dense", "P3_add", "Q3_hyst", "coupled_raw6"],
    "long_clutter": ["dense", "P3_add", "Q3_hyst", "coupled_raw6"],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_pre_run_bundle_sha256() -> str:
    h = hashlib.sha256()
    for rel in LOCKED_BUNDLE_FILES:
        fp = SUITE_DIR / rel
        if not fp.exists():
            raise RuntimeError(f"missing locked bundle file: {rel}")
        h.update(rel.encode("utf-8") + b"\0" + fp.read_bytes() + b"\0")
    return h.hexdigest()


def git_provenance() -> dict[str, Any]:
    head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    st = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True).strip()
    return {
        "git_head": head,
        "git_dirty": bool(st),
        "pre_run_bundle_sha256": compute_pre_run_bundle_sha256(),
    }


def hash_model_files(model_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not model_dir.exists():
        return out
    for fn in sorted(model_dir.iterdir()):
        if fn.is_file() and fn.suffix in (".json", ".safetensors", ".bin", ".txt", ".model"):
            out[fn.name] = sha256_file(fn)
    return out


def write_exclusive_canonical_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    with path.open("xb") as fh:
        fh.write(raw)
    digest = hashlib.sha256(raw).hexdigest()
    sidecar = path.with_name(path.name + ".sha256")
    with sidecar.open("x", encoding="utf-8") as sfh:
        sfh.write(f"{digest}  {path.name}\n")
    return digest


def configure_determinism(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def _tie_order(seed: int, mult: int, wi: int, tid: int, nb: int) -> list[int]:
    ord_l = list(range(nb))
    random.Random(seed * mult + wi * 7 + tid).shuffle(ord_l)
    return ord_l


def run_f1_family(
    model, tok, device: str, mode: str, seed: int, q2_layers: list[int],
    prov: dict[str, Any], parity: dict[str, Any], model_meta: dict[str, Any],
    vocab_audit: dict[str, Any], n_worlds: int | None = None,
) -> dict[str, Any]:
    panel = P.build_f1_symbolic_panel(mode, seed, n_worlds=n_worlds)
    nw = panel["n_worlds"]
    arms_out: dict[str, list[dict[str, Any]]] = {a: [] for a in F1_PRIMARY_ARMS + F1_DIAG_ARMS}

    for wi, w in enumerate(panel["worlds"]):
        for tid in (0, 1):
            it = w["twins"][tid]
            inst = E.prepare_instance(
                tok, it["blocks"], it["question"], P.SYS_F1_SYM, P.DEMO_F1_SYM,
                hop_indices=it["hops"], answer_substrings=it["answer_substrings"],
            )
            nb = len(inst["spans"])
            tie_ord = _tie_order(seed, 31, wi, tid, nb)

            # Run living_phys first so random_cursor_yoked receives its exact recorded schedule!
            lp_rec, _ = E.run_multihop_b1(
                model, tok, device, inst, it, "living_phys", q2_layers, max_new=18,
                page_neighbor_pad=0, use_physical=True, tie_order=tie_ord,
            )
            yoked_sched = E.make_yoked_schedule(
                lp_rec["anc_q"], lp_rec["cores_trace"], inst["spans"], inst["pre_cut"],
                0, seed * 97 + wi * 13 + tid,
            )
            lp_rec["cores_trace"] = []
            arms_out["living_phys"].append(lp_rec)

            for arm in ("dense", "frozen2", "random_cursor_yoked"):
                rec, _ = E.run_multihop_b1(
                    model, tok, device, inst, it, arm, q2_layers, max_new=18,
                    page_neighbor_pad=0, use_physical=(arm != "dense"),
                    yoked_schedule=(yoked_sched if arm == "random_cursor_yoked" else None),
                    tie_order=tie_ord,
                )
                arms_out[arm].append(rec)

            if tid == 0:
                c_inst = E.prepare_instance(
                    tok, it["clean_blocks"], it["question"], P.SYS_F1_SYM, P.DEMO_F1_SYM,
                    hop_indices=[0, 1], answer_substrings=it["answer_substrings"],
                )
                c_rec, _ = E.run_multihop_b1(model, tok, device, c_inst, it, "dense", q2_layers, max_new=18, page_neighbor_pad=0, use_physical=False)
                c_rec["arm"] = "clean_dense"
                arms_out["clean_dense"].append(c_rec)

                perm = E.make_derangement(nb, seed * 131 + wi)
                for darm in ("frozen1", "shuffled_live", "oracle_all"):
                    rec, _ = E.run_multihop_b1(
                        model, tok, device, inst, it, darm, q2_layers, max_new=18,
                        page_neighbor_pad=0, use_physical=True,
                        shuffle_perm=(perm if darm == "shuffled_live" else None),
                        tie_order=tie_ord,
                    )
                    arms_out[darm].append(rec)

        if (wi + 1) % 32 == 0 or (wi + 1) == nw:
            print(f"  [F1] completed {wi + 1}/{nw} worlds", flush=True)

    return {
        "schema_version": "living_foldcore_frontier_v1_f1",
        "mode": mode, "seed": seed, "vocab_set": panel["vocab_set"],
        "panel_sha256": panel["panel_sha256"], "n_worlds": nw,
        "provenance": prov, "model": model_meta, "dev_parity": parity,
        "vocab_audit": vocab_audit, "controller_constants": E.CONTROLLER_CONSTANTS,
        "arms": arms_out,
    }


def run_f2_family(
    model, tok, device: str, mode: str, seed: int, q2_layers: list[int],
    prov: dict[str, Any], parity: dict[str, Any], model_meta: dict[str, Any],
    vocab_audit: dict[str, Any], n_worlds: int | None = None, n_fillers: int = 42,
    run_timing: bool = True,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    panel = P.build_f2_prose_panel(mode, seed, n_worlds=n_worlds, n_fillers=n_fillers)
    nw = panel["n_worlds"]
    n_abl = min(nw, P.N_F2_ABL_WORLDS_CONF if mode == "conf" else min(nw, 8))
    arms_out: dict[str, list[dict[str, Any]]] = {a: [] for a in F2_PRIMARY_ARMS + F2_DIAG_ARMS + F2_ABL_ARMS}

    for wi, w in enumerate(panel["worlds"]):
        for tid in (0, 1):
            it = w["twins"][tid]
            inst = E.prepare_instance(
                tok, it["blocks"], it["question"], P.SYS_F2_PROSE, P.DEMO_F2_PROSE,
                blind_page_size=64, hop_indices=it["hops"], answer_substrings=it["answer_substrings"],
            )
            nb = len(inst["spans"])
            tie_ord = _tie_order(seed, 41, wi, tid, nb)

            lp_rec, _ = E.run_multihop_b1(
                model, tok, device, inst, it, "living_phys", q2_layers, max_new=26,
                page_neighbor_pad=1, use_physical=True, tie_order=tie_ord,
            )
            yoked_sched = E.make_yoked_schedule(
                lp_rec["anc_q"], lp_rec["cores_trace"], inst["spans"], inst["pre_cut"],
                1, seed * 107 + wi * 13 + tid,
            )
            lp_rec["cores_trace"] = []
            arms_out["living_phys"].append(lp_rec)

            for arm in ("dense", "frozen2", "random_cursor_yoked"):
                rec, _ = E.run_multihop_b1(
                    model, tok, device, inst, it, arm, q2_layers, max_new=26,
                    page_neighbor_pad=1, use_physical=(arm != "dense"),
                    yoked_schedule=(yoked_sched if arm == "random_cursor_yoked" else None),
                    tie_order=tie_ord,
                )
                arms_out[arm].append(rec)

            if tid == 0:
                c_inst = E.prepare_instance(
                    tok, it["clean_blocks"], it["question"], P.SYS_F2_PROSE, P.DEMO_F2_PROSE,
                    blind_page_size=None, hop_indices=[0, 1, 2], answer_substrings=it["answer_substrings"],
                )
                c_rec, _ = E.run_multihop_b1(model, tok, device, c_inst, it, "dense", q2_layers, max_new=26, page_neighbor_pad=0, use_physical=False)
                c_rec["arm"] = "clean_dense"
                arms_out["clean_dense"].append(c_rec)

                perm = E.make_derangement(nb, seed * 149 + wi)
                for darm in ("frozen1", "shuffled_live", "oracle_all", "oracle_k2"):
                    rec, _ = E.run_multihop_b1(
                        model, tok, device, inst, it, darm, q2_layers, max_new=26,
                        page_neighbor_pad=1, use_physical=True,
                        shuffle_perm=(perm if darm == "shuffled_live" else None),
                        tie_order=tie_ord,
                    )
                    arms_out[darm].append(rec)

                if wi < n_abl:
                    for aarm in F2_ABL_ARMS:
                        rec, _ = E.run_multihop_b1(
                            model, tok, device, inst, it, aarm, q2_layers, max_new=26,
                            page_neighbor_pad=1, use_physical=True, tie_order=tie_ord,
                        )
                        arms_out[aarm].append(rec)

        if (wi + 1) % 24 == 0 or (wi + 1) == nw:
            print(f"  [F2] completed {wi + 1}/{nw} worlds", flush=True)

    # Separate balanced B=1 post-prefill physical timing sub-protocol (NEVER mixed into deterministic shard!)
    timing_payload = None
    if run_timing:
        n_t = min(nw, P.N_F2_TIMING_WORLDS if mode == "conf" else min(nw, 4))
        step = max(1, nw // n_t)
        sel_ws = [i * step for i in range(n_t)]
        # 4 dev-only warmups before measuring
        dev_w = P.build_f2_prose_panel("dev", P.DEV_PARITY_SEED, n_worlds=2, n_fillers=n_fillers)
        for dw in dev_w["worlds"]:
            dit = dw["twins"][0]
            dinst = E.prepare_instance(tok, dit["blocks"], dit["question"], P.SYS_F2_PROSE, P.DEMO_F2_PROSE, blind_page_size=64)
            E.run_multihop_b1(model, tok, device, dinst, dit, "dense", q2_layers, 26, 1, use_physical=False, record_timing=True)
            E.run_multihop_b1(model, tok, device, dinst, dit, "living_phys", q2_layers, 26, 1, use_physical=True, record_timing=True)

        t_rows = []
        n_reps = 3 if mode == "conf" else 2
        for idx_k, wi in enumerate(sel_ws):
            it = panel["worlds"][wi]["twins"][0]
            inst = E.prepare_instance(
                tok, it["blocks"], it["question"], P.SYS_F2_PROSE, P.DEMO_F2_PROSE,
                blind_page_size=64, hop_indices=it["hops"], answer_substrings=it["answer_substrings"],
            )
            tie_ord = _tie_order(seed, 41, wi, 0, len(inst["spans"]))
            dense_reps, phys_reps = [], []
            for rep in range(n_reps):
                order_arms = ("dense", "living_phys") if ((idx_k + rep) % 2 == 0) else ("living_phys", "dense")
                for a in order_arms:
                    _, tm = E.run_multihop_b1(
                        model, tok, device, inst, it, a, q2_layers, 26, 1,
                        use_physical=(a == "living_phys"), tie_order=tie_ord, record_timing=True,
                    )
                    assert tm is not None
                    (dense_reps if a == "dense" else phys_reps).append(tm)
            t_rows.append({"world_id": wi, "dense": dense_reps, "living_phys": phys_reps})
        timing_payload = {
            "schema_version": "living_foldcore_frontier_v1_timing",
            "mode": mode, "seed": seed, "panel_sha256": panel["panel_sha256"],
            "model": model_meta, "n_timing_worlds": len(t_rows), "n_reps": n_reps,
            "interval_note": "post_prefill_e2e_ms covers question listen + replay + decode from fresh identical prefix; decode_ms covers generation steps only.",
            "rows": t_rows,
        }
        print(f"  [F2 TIMING] measured {len(t_rows)} worlds x {n_reps} balanced alternating reps", flush=True)

    det_payload = {
        "schema_version": "living_foldcore_frontier_v1_f2",
        "mode": mode, "seed": seed, "vocab_set": panel["vocab_set"],
        "panel_sha256": panel["panel_sha256"], "n_worlds": nw, "n_fillers": n_fillers,
        "n_ablation_worlds": n_abl, "leakage_audit": panel["leakage_audit"],
        "provenance": prov, "model": model_meta, "dev_parity": parity,
        "vocab_audit": vocab_audit, "controller_constants": E.CONTROLLER_CONSTANTS,
        "arms": arms_out,
    }
    return det_payload, timing_payload


def run_f3_family(
    model, tok, device: str, mode: str, seed: int, q2_layers: list[int], q3_layers: list[int],
    prov: dict[str, Any], parity: dict[str, Any], model_meta: dict[str, Any],
    vocab_audit: dict[str, Any], n_main: int | None = None, batch_size: int = 16,
) -> dict[str, Any]:
    panel = P.build_f3_panel(mode, seed, n_main=n_main)
    conds_out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for cond_name, arm_list in F3_CONDITION_ARMS.items():
        items = panel["conditions"][cond_name]
        insts = [E.prepare_instance(tok, it["blocks"], it["question"], P.SYS_F3_ARITH, P.DEMO_F3_ARITH) for it in items]
        conds_out[cond_name] = {}
        for arm in arm_list:
            recs = E.run_f3_condition_batched(
                model, tok, device, items, insts, arm, q2_layers, q3_layers,
                batch_size=batch_size, max_new=P.F3_MAX_NEW_TOKENS,
            )
            conds_out[cond_name][arm] = recs
        print(f"  [F3] completed {cond_name} ({len(items)} histories x {len(arm_list)} arms)", flush=True)

    return {
        "schema_version": "living_foldcore_frontier_v1_f3",
        "mode": mode, "seed": seed, "vocab_set": panel["vocab_set"],
        "panel_sha256": panel["panel_sha256"], "n_main_worlds": panel["n_main_worlds"],
        "batch_size": batch_size, "max_new_tokens": P.F3_MAX_NEW_TOKENS,
        "provenance": prov, "model": model_meta,
        "dev_parity": parity, "vocab_audit": vocab_audit,
        "controller_constants": E.CONTROLLER_CONSTANTS,
        "conditions": conds_out,
    }


def run_lfm2_family(
    device: str, mode: str, seed: int, prov: dict[str, Any], vocab_audit: dict[str, Any],
    n_worlds: int | None = None,
) -> dict[str, Any]:
    nw = n_worlds if n_worlds is not None else (P.N_LFM2_WORLDS_CONF if mode == "conf" else 16)
    f1 = P.build_f1_symbolic_panel(mode, seed, n_worlds=nw)
    items = [w["twins"][0] for w in f1["worlds"]]
    mdir = REPO_ROOT / LOCAL_MODEL_PATHS["lfm2"]
    tok = AutoTokenizer.from_pretrained(str(mdir))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.float32, attn_implementation="frontier_unified_sdpa").to(device)
    model.eval()
    mid_attn = [5, 8, 10]
    rows = E.run_lfm2_radar_only(model, tok, device, items, P.SYS_F1_SYM, P.DEMO_F1_SYM, mid_attn)
    del model; gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    print(f"  [LFM2] completed {len(rows)} untouched radar-only worlds", flush=True)
    return {
        "schema_version": "living_foldcore_frontier_v1_lfm2_radar",
        "mode": mode, "seed": seed, "vocab_set": f1["vocab_set"],
        "panel_sha256": f1["panel_sha256"], "n_worlds": len(rows),
        "mid_attn_layers": mid_attn,
        "scope_note": "Untouched question-listening radar localization only (cross-architecture observability, not adaptive routing).",
        "provenance": prov,
        "model": {
            "model_key": "lfm2", "model_name": "LiquidAI/LFM2-350M",
            "device": device, "dtype": "float32", "files_sha256": hash_model_files(mdir),
        },
        "vocab_audit": vocab_audit,
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Living FoldCore Working Memory Frontier Suite v1 Runner (Stage 1 Local)")
    ap.add_argument("--mode", choices=["dev", "conf"], default="dev")
    ap.add_argument("--seed", type=int, default=P.DEV_SEED)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--n-dev-worlds", type=int, default=8, help="World count override in --mode dev only")
    ap.add_argument("--skip-timing", action="store_true", help="Skip non-deterministic timing sidecar (e.g., Pass 2 replay)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.mode == "conf":
        if args.seed != P.CONF_SEED:
            raise SystemExit(f"ERROR: --mode conf requires --seed {P.CONF_SEED}")
        if os.environ.get("PYTHONHASHSEED") != "0":
            raise SystemExit("ERROR: --mode conf requires PYTHONHASHSEED=0")
        if not torch.backends.mps.is_available():
            raise SystemExit("ERROR: --mode conf requires Apple Silicon MPS (no silent CPU fallback)")
        prov = git_provenance()
        if prov["git_dirty"]:
            raise SystemExit("ERROR: --mode conf refuses dirty Git working tree!")
        device = "mps"
    else:
        if abs(args.seed) == P.CONF_SEED:
            raise SystemExit(f"ERROR: reserved seed +/-{P.CONF_SEED} forbidden in --mode dev!")
        prov = git_provenance()
        device = "mps" if torch.backends.mps.is_available() else "cpu"

    vocab_audit = AV.audit_vocabularies()
    print(f"[AUDIT] vocab_audit passed: {json.dumps(vocab_audit, sort_keys=True)}", flush=True)

    dtype = torch.float32
    configure_determinism(args.seed)
    mdir = REPO_ROOT / LOCAL_MODEL_PATHS["qwen05"]
    tok = AutoTokenizer.from_pretrained(str(mdir))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=dtype, attn_implementation="frontier_unified_sdpa").to(device)
    model.eval()
    L = int(model.config.num_hidden_layers)
    q2_l = list(range(L // 4, L // 2))
    q3_l = list(range(L // 2, (3 * L) // 4))
    model_meta = {
        "model_key": "qwen05", "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
        "device": device, "dtype": "float32", "num_hidden_layers": L,
        "q2_layers": [q2_l[0], q2_l[-1] + 1], "q3_layers": [q3_l[0], q3_l[-1] + 1],
        "files_sha256": hash_model_files(mdir),
    }

    print("[PARITY] Running startup dev-only 5-way parity matrix...", flush=True)
    parity = E.verify_dev_parity(model, tok, device, q2_l, q3_l)
    print(f"[PARITY] PASSED: {json.dumps(parity, sort_keys=True)}", flush=True)

    nw_dev = args.n_dev_worlds if args.mode == "dev" else None
    f1_pay = run_f1_family(model, tok, device, args.mode, args.seed, q2_l, prov, parity, model_meta, vocab_audit, n_worlds=nw_dev)
    d1 = write_exclusive_canonical_json(out_dir / "f1_qwen05.json", f1_pay)
    print(f"[SAVED] f1_qwen05.json sha256={d1}", flush=True)

    f2_pay, f2_tim = run_f2_family(
        model, tok, device, args.mode, args.seed, q2_l, prov, parity, model_meta, vocab_audit,
        n_worlds=nw_dev, n_fillers=42, run_timing=(not args.skip_timing),
    )
    d2 = write_exclusive_canonical_json(out_dir / "f2_qwen05.json", f2_pay)
    print(f"[SAVED] f2_qwen05.json sha256={d2}", flush=True)
    if f2_tim is not None:
        dt = write_exclusive_canonical_json(out_dir / "timing_f2_qwen05.json", f2_tim)
        print(f"[SAVED] timing_f2_qwen05.json sha256={dt}", flush=True)

    f3_pay = run_f3_family(
        model, tok, device, args.mode, args.seed, q2_l, q3_l, prov, parity, model_meta, vocab_audit,
        n_main=nw_dev, batch_size=16,
    )
    d3 = write_exclusive_canonical_json(out_dir / "f3_qwen05.json", f3_pay)
    print(f"[SAVED] f3_qwen05.json sha256={d3}", flush=True)

    del model; gc.collect()
    if device == "mps":
        torch.mps.empty_cache()

    lfm_pay = run_lfm2_family(device, args.mode, args.seed, prov, vocab_audit, n_worlds=nw_dev)
    d4 = write_exclusive_canonical_json(out_dir / "lfm2_radar.json", lfm_pay)
    print(f"[SAVED] lfm2_radar.json sha256={d4}", flush=True)

    manifest = {
        "schema_version": "living_foldcore_frontier_v1_manifest",
        "stage": "local_stage1", "mode": args.mode, "seed": args.seed,
        "provenance": prov,
        "deterministic_shards": {
            "f1_qwen05.json": d1,
            "f2_qwen05.json": d2,
            "f3_qwen05.json": d3,
            "lfm2_radar.json": d4,
        },
    }
    dm = write_exclusive_canonical_json(out_dir / "manifest.json", manifest)

    # Non-deterministic execution metadata sidecar (strictly outside canonical shards!)
    run_meta = {
        "schema_version": "living_foldcore_frontier_v1_run_meta",
        "mode": args.mode, "seed": args.seed,
        "sys_flags_optimize": int(sys.flags.optimize),
        "sys_flags_dont_write_bytecode": int(sys.flags.dont_write_bytecode),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", ""),
        "pid": os.getpid(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "device": device, "dtype": "float32",
        "manifest_sha256": dm,
    }
    write_exclusive_canonical_json(out_dir / "run_meta.json", run_meta)
    print(f"[DONE] Stage 1 local run complete (opt={sys.flags.optimize}). manifest sha256={dm}", flush=True)


if __name__ == "__main__":
    main()
