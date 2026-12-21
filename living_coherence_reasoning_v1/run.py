"""Deterministic Locked Runner for Living Coherence Reasoning Suite v1.

Executes on Apple Silicon MPS (float32) against frozen Qwen/Qwen2.5-0.5B-Instruct:
  1. `arith_primary.json`: Primary F1_UnicityHandoff + F2_PrefillDecontam panels
     (adv_negation 384w, status_switch 384w, multi_rev 512w, misleading 512w,
      long_clean 192w, long_clutter 224w, neutral_pad 192w, clean 64w).
  2. `arith_secondary.json`: 64-world Track-2 ablations (w2=0.5, K3_norm, cap_log16,
     U_frozen, U_orig_gen), 64-world selector controls (C from U/P3/Q3/rand), 64-world
     descriptive C transfer checks (multi_rev, long_clean, long_clutter), 48-world paired
     opposite-instruction unseen wording probe, and 32-world structural competition probe.
  3. `prose_decontam.json`: Secondary F3_BlindProseDecontam (64 leak-free 3-hop blind-64
     prose worlds: 6 arms on twin 0, 3 arms on twin 1).
  4. `timing.json`: Separate non-deterministic balanced B=1 full-component timing receipt
     (32 arithmetic histories + 32 prose worlds x 3 balanced cyclic reps, fresh prompts,
     zero shared prefill; skipped with `--skip-timing` on Pass 2).
  5. `manifest.json` + `run_meta.json` (plus `.sha256` sidecars on every file!).
"""
from __future__ import annotations

import argparse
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

LOCAL_QWEN_PATH = ".local/donors/qwen"

# Primary condition -> exact arm schedules (matching Astra Co-Design §7 + full status_switch diagnostics!)
PRIMARY_CONDITION_ARMS: dict[str, list[str]] = {
    "clean": ["dense", "U", "C"],
    "neutral_pad": ["dense", "U", "C"],
    "adv_negation": ["dense", "P3_add", "Q3_hyst", "U", "S", "F", "C"],
    "status_switch": ["dense", "P3_add", "Q3_hyst", "U", "S", "F", "C"],
    "multi_rev": ["U", "Q3_hyst"],
    "misleading": ["U", "P3_add"],
    "long_clean": ["U", "P3_add"],
    "long_clutter": ["U", "P3_add"],
}

ABLATION_ARMS: list[str] = ["U_w2_half", "U_k3_norm", "U_cap_log16", "U_frozen", "U_orig_gen"]
WORDING_ARMS: list[str] = ["dense", "P3_add", "Q3_hyst", "U", "C"]
COND_ID_MAP: dict[str, int] = {
    "clean": 1, "neutral_pad": 2, "adv_negation": 3, "status_switch": 4,
    "multi_rev": 5, "misleading": 6, "long_clean": 7, "long_clutter": 8,
    "unseen_wording": 9, "prose": 10,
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


def _det_tie_order(seed: int, cond_id: int, wi: int, sub_id: int, nb: int) -> list[int]:
    ord_l = list(range(nb))
    random.Random(seed * 10007 + cond_id * 1009 + wi * 17 + sub_id).shuffle(ord_l)
    return ord_l


def _det_rand_slots(seed: int, cond_id: int, items: list[dict[str, Any]]) -> list[int]:
    """Deterministic uniform random block selection strictly independent of model outputs & ground truth!"""
    out: list[int] = []
    for it in items:
        nb = len(it["blocks"])
        rr = random.Random(seed * 20011 + cond_id * 1013 + int(it["world_id"]) * 19 + int(it["order"]))
        out.append(rr.randrange(nb))
    return out


def run_arith_primary_shard(
    model, tok, device: str, mode: str, seed: int, q2_layers: list[int], q3_layers: list[int],
    prov: dict[str, Any], parity: dict[str, Any], model_meta: dict[str, Any], vocab_audit: dict[str, Any],
    n_dev_override: int | None = None, batch_size: int = 16,
) -> tuple[dict[str, Any], dict[str, Any]]:
    panel = P.build_arith_panel(mode, seed, n_override=n_dev_override)
    conds_out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for cname, arm_list in PRIMARY_CONDITION_ARMS.items():
        items = panel["conditions"][cname]
        insts = [E.prepare_instance(tok, it["blocks"], it["question"], P.SYS_ARITH, P.DEMO_ARITH) for it in items]
        t_ords = [_det_tie_order(seed, COND_ID_MAP[cname], int(it["world_id"]), int(it["order"]), len(it["blocks"])) for it in items]
        res = E.run_arith_arms_batched(
            model, tok, device, items, insts, arm_list, q2_layers, q3_layers,
            batch_size=batch_size, max_new=P.ARITH_MAX_NEW_TOKENS, tie_orders=t_ords,
        )
        conds_out[cname] = res
        print(f"  [ARITH-PRIMARY] completed {cname:13s} ({len(items)} histories x {len(arm_list)} arms)", flush=True)

    payload = {
        "schema_version": "living_coherence_reasoning_v1_arith_primary",
        "mode": mode, "seed": seed, "vocab_set": panel["vocab_set"],
        "panel_sha256": panel["panel_sha256"],
        "condition_world_counts": panel["condition_world_counts"],
        "eligible_tuple_population_size": panel["eligible_tuple_population_size"],
        "batch_size": batch_size, "max_new_tokens": P.ARITH_MAX_NEW_TOKENS,
        "provenance": prov, "model": model_meta, "dev_parity": parity,
        "vocab_audit": vocab_audit, "controller_constants": E.CONTROLLER_CONSTANTS,
        "conditions": conds_out,
    }
    return payload, panel


def run_arith_secondary_shard(
    model, tok, device: str, mode: str, seed: int, q2_layers: list[int], q3_layers: list[int],
    arith_panel: dict[str, Any], prov: dict[str, Any], parity: dict[str, Any],
    model_meta: dict[str, Any], vocab_audit: dict[str, Any],
    n_dev_override: int | None = None, batch_size: int = 16,
) -> dict[str, Any]:
    n_abl = P.N_ABLATION_WORLDS_CONF if mode == "conf" else min(n_dev_override or 8, 8)
    abl_out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    sel_out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    xfer_out: dict[str, list[dict[str, Any]]] = {}

    for cname in ("adv_negation", "misleading"):
        items = [it for it in arith_panel["conditions"][cname] if int(it["world_id"]) < n_abl]
        insts = [E.prepare_instance(tok, it["blocks"], it["question"], P.SYS_ARITH, P.DEMO_ARITH) for it in items]
        t_ords = [_det_tie_order(seed, COND_ID_MAP[cname], int(it["world_id"]), int(it["order"]), len(it["blocks"])) for it in items]
        rslots = _det_rand_slots(seed, COND_ID_MAP[cname], items)
        sel_arms = ["C_from_P3", "C_from_Q3", "C_from_rand"] if cname == "adv_negation" else ["C", "C_from_P3", "C_from_Q3", "C_from_rand"]
        all_arms = ABLATION_ARMS + sel_arms
        res = E.run_arith_arms_batched(
            model, tok, device, items, insts, all_arms, q2_layers, q3_layers,
            batch_size=batch_size, max_new=P.ARITH_MAX_NEW_TOKENS, rand_slots=rslots, tie_orders=t_ords,
        )
        abl_out[cname] = {a: res[a] for a in ABLATION_ARMS}
        sel_out[cname] = {a: res[a] for a in sel_arms}
        print(f"  [ARITH-SEC] completed ablations + selector controls on {cname} ({n_abl} worlds)", flush=True)

    for cname in ("multi_rev", "long_clean", "long_clutter"):
        items = [it for it in arith_panel["conditions"][cname] if int(it["world_id"]) < n_abl]
        insts = [E.prepare_instance(tok, it["blocks"], it["question"], P.SYS_ARITH, P.DEMO_ARITH) for it in items]
        t_ords = [_det_tie_order(seed, COND_ID_MAP[cname], int(it["world_id"]), int(it["order"]), len(it["blocks"])) for it in items]
        xfer_out[cname] = E.run_arith_arms_batched(
            model, tok, device, items, insts, ["C"], q2_layers, q3_layers,
            batch_size=batch_size, max_new=P.ARITH_MAX_NEW_TOKENS, tie_orders=t_ords,
        )["C"]
    print(f"  [ARITH-SEC] completed descriptive C transfer checks ({n_abl} worlds x 3 conds)", flush=True)

    # Paired Opposite-Instruction Unseen Wording Probe
    nw_w = P.N_WORDING_WORLDS_CONF if mode == "conf" else min(n_dev_override or 8, 8)
    w_panel = P.build_wording_panel(mode, seed, n_worlds=nw_w)
    w_items = w_panel["items"]
    w_insts = [E.prepare_instance(tok, it["blocks"], it["question"], P.SYS_ARITH, P.DEMO_ARITH) for it in w_items]
    w_tords = [_det_tie_order(seed, COND_ID_MAP["unseen_wording"], int(it["world_id"]), int(it["order"]) * 2 + (0 if it["direction"] == "approved" else 1), len(it["blocks"])) for it in w_items]
    w_res = E.run_arith_arms_batched(
        model, tok, device, w_items, w_insts, WORDING_ARMS, q2_layers, q3_layers,
        batch_size=batch_size, max_new=P.ARITH_MAX_NEW_TOKENS, tie_orders=w_tords,
    )
    print(f"  [ARITH-SEC] completed paired unseen-wording probe ({nw_w} worlds x 4 variants x {len(WORDING_ARMS)} arms)", flush=True)

    # Matched Structural Competition Probe (k_match in {1, 2, 3, 6} x 2 question modes)
    nw_cp = P.N_COMP_PROBE_WORLDS_CONF if mode == "conf" else min(n_dev_override or 8, 8)
    cp_panel = P.build_competition_probe_panel(mode, seed, n_worlds=nw_cp)
    cp_out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for qmode, by_k in cp_panel["by_qmode"].items():
        cp_out[qmode] = {}
        for k_str, k_items in sorted(by_k.items(), key=lambda kv: int(kv[0])):
            k_insts = [E.prepare_instance(tok, it["blocks"], it["question"], P.SYS_ARITH, P.DEMO_ARITH) for it in k_items]
            cp_out[qmode][k_str] = E.run_competition_probe_batched(model, tok, device, k_items, k_insts, q2_layers, q3_layers, batch_size=batch_size)
    print(f"  [ARITH-SEC] completed structural competition probe ({nw_cp} worlds x 2 qmodes x 4 k_match levels)", flush=True)

    return {
        "schema_version": "living_coherence_reasoning_v1_arith_secondary",
        "mode": mode, "seed": seed, "vocab_set": arith_panel["vocab_set"],
        "arith_panel_sha256": arith_panel["panel_sha256"],
        "n_ablation_worlds": n_abl,
        "provenance": prov, "model": model_meta, "dev_parity": parity,
        "vocab_audit": vocab_audit, "controller_constants": E.CONTROLLER_CONSTANTS,
        "ablations": abl_out,
        "selector_controls": sel_out,
        "transfer_C": xfer_out,
        "unseen_wording": {
            "n_worlds": nw_w, "panel_sha256": w_panel["panel_sha256"], "arms": w_res,
        },
        "competition_probe": {
            "n_worlds": nw_cp, "panel_sha256": cp_panel["panel_sha256"], "by_qmode": cp_out,
        },
    }


def run_prose_secondary_shard(
    model, tok, device: str, mode: str, seed: int, q2_layers: list[int],
    prov: dict[str, Any], parity: dict[str, Any], model_meta: dict[str, Any], vocab_audit: dict[str, Any],
    n_dev_override: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    nw = P.N_PROSE_WORLDS_CONF if mode == "conf" else min(n_dev_override or 4, 4)
    panel = P.build_prose_panel(mode, seed, n_worlds=nw, n_fillers=P.N_PROSE_FILLERS)
    t0_arms = ["dense", "living_phys", "stale_union_original", "fresh_union_original", "fresh_union_compact", "yoked_random_union_compact"]
    arms_out: dict[str, list[dict[str, Any]]] = {a: [] for a in t0_arms}

    for wi, w in enumerate(panel["worlds"]):
        for tid in (0, 1):
            it = w["twins"][tid]
            inst = E.prepare_instance(
                tok, it["blocks"], it["question"], P.SYS_PROSE, P.DEMO_PROSE,
                blind_page_size=int(E.CONTROLLER_CONSTANTS["prose_blind_page_size"]),
                hop_indices=it["hops"], answer_substrings=it["answer_substrings"],
            )
            tie_ord = _det_tie_order(seed, COND_ID_MAP["prose"], wi, tid, len(inst["spans"]))

            dn_rec = E.run_prose_scout_b1(model, tok, device, inst, it, "dense", q2_layers, max_new=P.PROSE_MAX_NEW_TOKENS, use_physical=False, tie_order=tie_ord)
            lp_rec = E.run_prose_scout_b1(model, tok, device, inst, it, "living_phys", q2_layers, max_new=P.PROSE_MAX_NEW_TOKENS, use_physical=True, tie_order=tie_ord)
            union_pages = list(lp_rec["union_pages"])
            fuc_rec = E.run_prose_union_stage2_b1(model, tok, device, inst, it, "fresh_union_compact", union_pages, max_new=P.PROSE_MAX_NEW_TOKENS)

            arms_out["dense"].append(dn_rec)
            arms_out["living_phys"].append(lp_rec)
            arms_out["fresh_union_compact"].append(fuc_rec)

            if tid == 0:
                suo_rec = E.run_prose_union_stage2_b1(model, tok, device, inst, it, "stale_union_original", union_pages, max_new=P.PROSE_MAX_NEW_TOKENS)
                fuo_rec = E.run_prose_union_stage2_b1(model, tok, device, inst, it, "fresh_union_original", union_pages, max_new=P.PROSE_MAX_NEW_TOKENS)
                r_pages = E.make_yoked_random_union(inst["spans"], inst["pre_cut"], union_pages, seed * 30013 + wi * 29 + tid)
                yrk_rec = E.run_prose_union_stage2_b1(model, tok, device, inst, it, "yoked_random_union_compact", r_pages, max_new=P.PROSE_MAX_NEW_TOKENS)
                arms_out["stale_union_original"].append(suo_rec)
                arms_out["fresh_union_original"].append(fuo_rec)
                arms_out["yoked_random_union_compact"].append(yrk_rec)

        if (wi + 1) % 8 == 0 or (wi + 1) == nw:
            print(f"  [PROSE-SEC] completed {wi + 1}/{nw} worlds", flush=True)

    payload = {
        "schema_version": "living_coherence_reasoning_v1_prose_decontam",
        "mode": mode, "seed": seed, "vocab_set": panel["vocab_set"],
        "panel_sha256": panel["panel_sha256"], "n_worlds": nw, "n_fillers": P.N_PROSE_FILLERS,
        "leakage_audit": panel["leakage_audit"],
        "provenance": prov, "model": model_meta, "dev_parity": parity,
        "vocab_audit": vocab_audit, "controller_constants": E.CONTROLLER_CONSTANTS,
        "arms": arms_out,
    }
    return payload, panel


def run_balanced_timing_shard(
    model, tok, device: str, mode: str, seed: int, q2_layers: list[int], q3_layers: list[int],
    arith_panel: dict[str, Any], prose_panel: dict[str, Any], model_meta: dict[str, Any],
) -> dict[str, Any]:
    """Balanced B=1 full-component timing (32 arith histories + 32 prose worlds x 3 cyclic reps,
    4 DEV warmups, zero shared prefill between arms; Astra §8)."""
    n_reps = 3 if mode == "conf" else 2

    # 4 DEV warmups (2 arithmetic + 2 prose)
    dev_a = P.build_arith_panel("dev", P.DEV_PARITY_SEED, n_override=2)["conditions"]["adv_negation"][:2]
    for it in dev_a:
        ins = E.prepare_instance(tok, it["blocks"], it["question"], P.SYS_ARITH, P.DEMO_ARITH)
        E.time_arith_b1(model, tok, device, ins, "dense", q2_layers, q3_layers, P.ARITH_MAX_NEW_TOKENS)
        E.time_arith_b1(model, tok, device, ins, "C", q2_layers, q3_layers, P.ARITH_MAX_NEW_TOKENS)
    dev_p = P.build_prose_panel("dev", P.DEV_PARITY_SEED, n_worlds=2, n_fillers=P.N_PROSE_FILLERS)["worlds"]
    for w in dev_p:
        it = w["twins"][0]
        ins = E.prepare_instance(tok, it["blocks"], it["question"], P.SYS_PROSE, P.DEMO_PROSE, blind_page_size=64)
        E.time_prose_b1(model, tok, device, ins, it, "dense", q2_layers, list(range(len(ins["spans"]))), P.PROSE_MAX_NEW_TOKENS)

    # 1. Arithmetic balanced timing: 32 histories balanced across adv_negation, status_switch, order=0/1
    n_a_tot = P.N_TIMING_ARITH_HIST if mode == "conf" else 4
    n_per = max(1, n_a_tot // 4)
    arith_sel: list[tuple[str, dict[str, Any]]] = []
    for cname in ("adv_negation", "status_switch"):
        rows_c = arith_panel["conditions"][cname]
        n_w = len(rows_c) // 2
        step = max(1, n_w // n_per)
        for o in (0, 1):
            for k in range(n_per):
                wi = (k * step) % n_w
                arith_sel.append((cname, rows_c[2 * wi + o]))

    a_arms_fwd = ("dense", "U", "C")
    a_rows = []
    for idx_k, (cname, it) in enumerate(arith_sel):
        ins = E.prepare_instance(tok, it["blocks"], it["question"], P.SYS_ARITH, P.DEMO_ARITH)
        base_ord = a_arms_fwd if (idx_k < len(arith_sel) // 2) else tuple(reversed(a_arms_fwd))
        rec_t: dict[str, list[dict[str, float]]] = {a: [] for a in a_arms_fwd}
        for rep in range(n_reps):
            cyc = base_ord[rep % 3 :] + base_ord[: rep % 3]
            for a in cyc:
                rec_t[a].append(E.time_arith_b1(model, tok, device, ins, a, q2_layers, q3_layers, P.ARITH_MAX_NEW_TOKENS))
        a_rows.append({"condition": cname, "world_id": it["world_id"], "order": it["order"], **rec_t})
    print(f"  [TIMING] completed {len(a_rows)} arithmetic histories x {n_reps} cyclic reps", flush=True)

    # 2. Prose balanced timing: 32 worlds uniformly spaced across 64 prose worlds
    n_p_tot = min(prose_panel["n_worlds"], P.N_TIMING_PROSE_WORLDS if mode == "conf" else 2)
    p_step = max(1, prose_panel["n_worlds"] // n_p_tot)
    p_arms_fwd = ("dense", "living_phys", "fresh_union_compact")
    p_rows = []
    for idx_k in range(n_p_tot):
        wi = idx_k * p_step
        it = prose_panel["worlds"][wi]["twins"][0]
        ins = E.prepare_instance(tok, it["blocks"], it["question"], P.SYS_PROSE, P.DEMO_PROSE, blind_page_size=64, hop_indices=it["hops"], answer_substrings=it["answer_substrings"])
        tord = _det_tie_order(seed, COND_ID_MAP["prose"], wi, 0, len(ins["spans"]))
        base_ord = p_arms_fwd if (idx_k < n_p_tot // 2) else tuple(reversed(p_arms_fwd))
        rec_t = {a: [] for a in p_arms_fwd}
        for rep in range(n_reps):
            cyc = base_ord[rep % 3 :] + base_ord[: rep % 3]
            for a in cyc:
                rec_t[a].append(E.time_prose_b1(model, tok, device, ins, it, a, q2_layers, tord, P.PROSE_MAX_NEW_TOKENS))
        p_rows.append({"world_id": wi, **rec_t})
    print(f"  [TIMING] completed {len(p_rows)} prose worlds x {n_reps} cyclic reps", flush=True)

    return {
        "schema_version": "living_coherence_reasoning_v1_timing",
        "mode": mode, "seed": seed, "model": model_meta, "n_reps": n_reps,
        "scope_note": "Descriptive B=1 full-component wall-clock timing from fresh prompts with zero shared prefill.",
        "arithmetic": a_rows,
        "prose": p_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Living Coherence Reasoning Suite v1 Locked Runner")
    ap.add_argument("--mode", choices=["dev", "conf"], default="dev")
    ap.add_argument("--seed", type=int, default=P.DEV_SEED)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--n-dev-worlds", type=int, default=4, help="World count override in --mode dev only")
    ap.add_argument("--skip-timing", action="store_true", help="Skip non-deterministic timing sidecar (e.g., Pass 2)")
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

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    mdir = REPO_ROOT / LOCAL_QWEN_PATH
    tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(mdir), dtype=torch.float32, attn_implementation="reasoning_unified_sdpa", local_files_only=True,
    ).to(device)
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

    print("[PARITY] Running startup DEV-only 6-way parity & negative-control matrix...", flush=True)
    parity = E.verify_dev_parity(model, tok, device, q2_l, q3_l)
    print(f"[PARITY] PASSED: {json.dumps(parity, sort_keys=True)}", flush=True)

    nw_dev = args.n_dev_worlds if args.mode == "dev" else None

    pri_pay, arith_panel = run_arith_primary_shard(
        model, tok, device, args.mode, args.seed, q2_l, q3_l, prov, parity, model_meta, vocab_audit,
        n_dev_override=nw_dev, batch_size=16,
    )
    d1 = write_exclusive_canonical_json(out_dir / "arith_primary.json", pri_pay)
    print(f"[SAVED] arith_primary.json sha256={d1}", flush=True)

    sec_pay = run_arith_secondary_shard(
        model, tok, device, args.mode, args.seed, q2_l, q3_l, arith_panel, prov, parity, model_meta, vocab_audit,
        n_dev_override=nw_dev, batch_size=16,
    )
    d2 = write_exclusive_canonical_json(out_dir / "arith_secondary.json", sec_pay)
    print(f"[SAVED] arith_secondary.json sha256={d2}", flush=True)

    prs_pay, prose_panel = run_prose_secondary_shard(
        model, tok, device, args.mode, args.seed, q2_l, prov, parity, model_meta, vocab_audit,
        n_dev_override=nw_dev,
    )
    d3 = write_exclusive_canonical_json(out_dir / "prose_decontam.json", prs_pay)
    print(f"[SAVED] prose_decontam.json sha256={d3}", flush=True)

    if not args.skip_timing:
        tim_pay = run_balanced_timing_shard(model, tok, device, args.mode, args.seed, q2_l, q3_l, arith_panel, prose_panel, model_meta)
        dt = write_exclusive_canonical_json(out_dir / "timing.json", tim_pay)
        print(f"[SAVED] timing.json sha256={dt}", flush=True)

    manifest = {
        "schema_version": "living_coherence_reasoning_v1_manifest",
        "mode": args.mode, "seed": args.seed, "provenance": prov,
        "deterministic_shards": {
            "arith_primary.json": d1,
            "arith_secondary.json": d2,
            "prose_decontam.json": d3,
        },
    }
    dm = write_exclusive_canonical_json(out_dir / "manifest.json", manifest)

    run_meta = {
        "schema_version": "living_coherence_reasoning_v1_run_meta",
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
    print(f"[DONE] Run complete (opt={sys.flags.optimize}). manifest sha256={dm}", flush=True)


if __name__ == "__main__":
    main()
