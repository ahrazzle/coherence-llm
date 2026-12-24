"""Closing Benchmark: In-Place Shortcut Patching on Live Contradictions + Post-Patch 5-Hop Composition.

Directly tests the exact final piece of the Read -> Deliberate -> Sleep-Consolidate -> Patch-on-Contradiction
lifecycle across all 5 cached local models (`0.5B`, `1.7B`, `3B`, `7B Qwen`, `7B OLMo-2`):
  - **Session 1:** Ingest 6 competing 3-hop chains + 18 fillers; run 3-hop Sink-Free Wavefront Relay;
    certainty-gated Sleep Consolidation writes verified shortcut `p_short_v1` and sleeps `[p1, p2, p3]`.
  - **Session 2 (Live Contradiction):** A superseding directive changes `Port -> OLD_CODE` to `NEW_CODE`.
    Compare 4 matched arms on `"What latest approved Audit Code applies to Project P?"`:
      1. `Dense_Full`: static full archive + revision (`dK/dt = 0`).
      2. `Unfold_RawWalk`: previous approach — cools `p_short_v1`, wakes `[p1, p2, p3]`, cools `p3`, runs 3-hop walk.
      3. `InPlace_Patch` (NEW!):
         - Wavefront finds colliding hot shortcut `p_short_v1` (zero regex!).
         - Path-2 Mirror-Symmetric Silent `Q3` Deliberation verifies incoming revision wins `[p_short_v1, p_rev]`.
         - Clean 2-card desk `[p_short_v1, p_rev]` synthesizes patched shortcut `p_short_v2` (unchanged
           Director & Port + updated `NEW_CODE`).
         - `patch_consolidation` promotes `p_short_v2` to `K_hot` and cools `p_short_v1` + `p_rev` into `cold_audit`!
         - Answers current query in **1 hop** (and preserves `OLD_CODE` 100% intact in `cold_audit`!).
      4. `Random_Patch_Null`: causal control — patches a random hot page instead of the wavefront-hit shortcut.
  - **Session 3 (Post-Patch 5-Hop Composition!):**
    New downstream memos arrive linking **BOTH** `OLD_CODE -> Old Vessel -> Old Locker` (distractor trap!)
    AND `NEW_CODE -> New Vessel -> New Locker`! Asking `"What Vault Locker currently applies to Project P?"`
    tests whether `InPlace_Patch` rides `p_short_v2` in 3 hops cleanly to `NEW_LOCKER` without getting
    trapped by `OLD_CODE`'s stale locker, beating `Dense_Full`, `ReadOnly_3Hop`, and `Unfold_RawWalk`!
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from living_scale_validation_v1.run_scale_validation import (
    DEMO_PROSE,
    P_CODES,
    P_DIRS,
    P_FILLS,
    P_PORTS,
    SCALE_NAMES,
    ST,
    SYS_PROSE,
    _decode_str,
    _empty_dev_cache,
    _greedy_decode,
    attach_sdpa,
    get_eos_ids,
    prepare_blocked,
)
from living_scale_validation_v1.run_scale_validation_v2 import discover_living_bands
from living_deliberation_v1.run_mirror_deliberation_v2 import _score_mirror_symmetric_q3
from living_readwrite_foldcore_v1.run_readwrite_sessions import (
    DEMO_SESS2,
    FoldPage,
    LivingReadWriteFoldCore,
    P_CODES_UPDATED,
    P_LOCKERS,
    P_VESSELS,
    SYS_SESS2,
    _wavefront_step_with_sharpness,
    clr_coupling_step,
    parse_s1_strict,
    run_dense_on_pages,
    run_wavefront_on_pages,
)

# Extra disjoint post-patch vessels & lockers so old vs updated downstream chains NEVER collide!
P_VESSELS_NEW = [
    "Mariner", "Nautilus", "Orion", "Pegasus", "Questor", "Resolute",
    "Sovereign", "Tempest", "Vanguard", "Wayfarer", "Zephyr", "Aegis",
]
P_LOCKERS_NEW = [
    "NEWL-115", "NEWL-226", "NEWL-337", "NEWL-448", "NEWL-559", "NEWL-661",
    "NEWL-772", "NEWL-883", "NEWL-994", "NEWL-147", "NEWL-258", "NEWL-369",
]

SYS_PATCH = (
    "You are updating a single consolidated archive record using a superseding directive. "
    "Keep the unchanged Director and Port, replace the superseded Audit Code with the new Audit Code, "
    "and output ONLY the exact one-line format shown in the example."
)
DEMO_PATCH = [
    (
        "Consolidated record for Project Alpha: Director: Beta | Port: Harbor | Code: ECHO-11.\n"
        "Superseding maritime directive (approved): effective immediately, every facility inside Port Harbor "
        "must file quarterly returns using Audit Code NOVA-99 instead of the superseded Audit Code ECHO-11.\n\n"
        "Write the updated consolidated record for Project Alpha.",
        "Director: Beta | Port: Harbor | Code: NOVA-99",
    ),
]


def patch_consolidation_in_place(
    fc: LivingReadWriteFoldCore,
    old_shortcut_pid: int,
    revision_pid: int,
    patched_text: str,
    session: int,
    certainty: float,
    *,
    tau_write: float = 0.25,
    sleep_revision: bool = True,
) -> int | None:
    if certainty < tau_write:
        return None
    old_pg = fc.pages[old_shortcut_pid]
    fc.cool_superseded_and_dependents({old_shortcut_pid}, session=session)
    lineage = tuple(dict.fromkeys([*old_pg.source_pages, old_shortcut_pid, revision_pid]))
    pid = len(fc.pages)
    k_new = clr_coupling_step(fc.k_hot, 1.0)
    fc.pages.append(
        FoldPage(
            page_id=pid,
            session=session,
            text=patched_text,
            K=k_new,
            kind="consolidated",
            source_pages=lineage,
            tier="hot",
            certainty=certainty,
        )
    )
    if sleep_revision and fc.pages[revision_pid].tier == "hot":
        k_val = fc.pages[revision_pid].K
        for _ in range(12):
            k_val = clr_coupling_step(k_val, 0.0, eta=1.0)
        fc.pages[revision_pid].K = k_val
        if fc.pages[revision_pid].K < fc.k_cold_threshold:
            fc.pages[revision_pid].tier = "cold_audit"
    return pid


def build_patch_worlds(seed: int, n_worlds: int = 4, n_chains: int = 6, n_fillers: int = 18) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    worlds = []
    for wi in range(n_worlds):
        projs = rng.sample(SCALE_NAMES, n_chains)
        dirs = rng.sample(P_DIRS, n_chains)
        ports = rng.sample(P_PORTS, n_chains)
        codes = rng.sample(P_CODES, n_chains)
        new_codes = rng.sample(P_CODES_UPDATED, n_chains)
        old_vessels = rng.sample(P_VESSELS, n_chains)
        old_lockers = rng.sample(P_LOCKERS, n_chains)
        new_vessels = rng.sample(P_VESSELS_NEW, n_chains)
        new_lockers = rng.sample(P_LOCKERS_NEW, n_chains)
        rng.shuffle(dirs); rng.shuffle(ports); rng.shuffle(codes); rng.shuffle(new_codes)
        rng.shuffle(old_vessels); rng.shuffle(old_lockers); rng.shuffle(new_vessels); rng.shuffle(new_lockers)

        s1_raw = []
        for k in range(n_chains):
            s1_raw.append((f"Following the reorganization, Project {projs[k]} was transferred to Division Director {dirs[k]} on Monday. Budget reviews now report through Division Director {dirs[k]}.", k, 0))
            s1_raw.append((f"After reviewing regional capacity, Division Director {dirs[k]} relocated the division headquarters to Port {ports[k]} for the cycle. Schedules now follow the Port {ports[k]} calendar.", k, 1))
            s1_raw.append((f"Under the updated maritime ordinance, every facility inside Port {ports[k]} must file quarterly returns using Audit Code {codes[k]}. Harbor records require this filing designation.", k, 2))
        for fi in range(n_fillers):
            s1_raw.append((P_FILLS[(wi * 5 + fi) % len(P_FILLS)], -1, -1))
        perm1 = list(range(len(s1_raw)))
        rng.shuffle(perm1)
        s1_shuf = [s1_raw[p] for p in perm1]

        # Session 3 downstream memos: BOTH old-code distractor traps AND new-code true destinations!
        s3_raw = []
        for k in range(n_chains):
            s3_raw.append((f"Shipping manifest update: filings stamped with Audit Code {codes[k]} are routed exclusively aboard Carrier Vessel {old_vessels[k]} for coastal transit.", k, 3))
            s3_raw.append((f"Customs clearance log: all sealed manifests offloaded from Carrier Vessel {old_vessels[k]} are deposited inside Vault Locker {old_lockers[k]} at South Pier.", k, 4))
            s3_raw.append((f"Shipping manifest update: filings stamped with Audit Code {new_codes[k]} are routed exclusively aboard Carrier Vessel {new_vessels[k]} for coastal transit.", k, 5))
            s3_raw.append((f"Customs clearance log: all sealed manifests offloaded from Carrier Vessel {new_vessels[k]} are deposited inside Vault Locker {new_lockers[k]} at North Pier.", k, 6))
        perm3 = list(range(len(s3_raw)))
        rng.shuffle(perm3)
        s3_shuf = [s3_raw[p] for p in perm3]

        targets = []
        for qi in (0, 1):
            targets.append({
                "proj": projs[qi],
                "dir": dirs[qi],
                "port": ports[qi],
                "code": codes[qi],
                "updated_code": new_codes[qi],
                "old_vessel": old_vessels[qi],
                "old_locker": old_lockers[qi],
                "new_vessel": new_vessels[qi],
                "new_locker": new_lockers[qi],
                "q_s1": f"\nWhat Audit Code applies to Project {projs[qi]}?",
                "rev_memo": (
                    f"Superseding maritime directive (approved): effective immediately, every facility inside Port {ports[qi]} "
                    f"must file quarterly returns using Audit Code {new_codes[qi]} instead of the superseded Audit Code {codes[qi]}."
                ),
                "q_s2_current": f"\nWhat latest approved Audit Code applies to Project {projs[qi]}?",
                "q_s3_postpatch_5hop": f"\nWhat Vault Locker applies to Project {projs[qi]}?",
            })
        worlds.append({
            "world_id": wi,
            "s1_blocks": [t for t, _, _ in s1_shuf],
            "s3_blocks": [t for t, _, _ in s3_shuf],
            "targets": targets,
        })
    return worlds


def parse_postpatch_5hop(txt: str, tgt: dict[str, Any]) -> tuple[bool, bool]:
    """Returns `(matched_new_locker, trapped_by_old_locker)`."""
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if not lines:
        return False, False
    m = re.search(r"Code:\s*([A-Za-z0-9\-]+)\s*\|\s*Vessel:\s*([A-Za-z]+)\s*\|\s*Locker:\s*([A-Za-z0-9\-]+)", lines[0])
    if not m:
        return False, False
    is_new = m.group(1) == tgt["updated_code"] and m.group(2) == tgt["new_vessel"] and m.group(3) == tgt["new_locker"]
    is_old = m.group(1) == tgt["code"] or m.group(3) == tgt["old_locker"]
    return is_new, is_old


@torch.no_grad()
def _synthesize_patched_shortcut(
    model, tok, eos_ids, old_page_text: str, rev_text: str, proj: str, dev: torch.device
) -> str:
    """Clean 2-card desk `[old_shortcut, new_revision]` -> updated consolidated line."""
    prep = prepare_blocked(
        tok,
        [old_page_text, rev_text],
        f"\nWrite the updated consolidated record for Project {proj}.",
        SYS_PATCH,
        DEMO_PATCH,
        sep="\n",
    )
    ST.reset()
    out = model(input_ids=torch.tensor([prep["ids"]], dtype=torch.long, device=dev), use_cache=True)
    gen, _ = _greedy_decode(model, eos_ids, out.logits, out.past_key_values, 32)
    return _decode_str(tok, eos_ids, gen).strip()


@torch.no_grad()
def run_model_patch(
    model_id: str, n_worlds: int, seed: int, device: str, local_override: str | None = None
) -> dict[str, Any]:
    print(f"\n==================== IN-PLACE SHORTCUT PATCHING: {model_id} ====================", flush=True)
    t0 = time.perf_counter()
    src = local_override if local_override else model_id
    tok = AutoTokenizer.from_pretrained(src, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        src, dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    model.eval()
    L = int(model.config.num_hidden_layers)
    eos_ids = get_eos_ids(model, tok)
    dev = next(model.parameters()).device

    worlds = build_patch_worlds(seed, n_worlds=n_worlds, n_chains=6, n_fillers=18)

    m = {
        "n_queries": 0,
        "s1_consolidated": 0,
        "s2_dense": 0,
        "s2_unfold_3hop": 0,
        "s2_inplace_patch_1hop": 0,
        "s2_random_patch_null": 0,
        "s2_cold_audit_preserved": 0,
        "s3_5hop_dense": 0,
        "s3_5hop_readonly_3hop": 0,
        "s3_5hop_unfold_3hop": 0,
        "s3_5hop_inplace_patch_3hop": 0,
        "s3_5hop_inplace_old_trap": 0,
        "s3_5hop_random_patch_null": 0,
    }
    hot_ro: list[int] = []
    hot_patch: list[int] = []

    with attach_sdpa(model):
        disc = discover_living_bands(model, tok, dev, k_q2=4, k_q3=6, head_agg="top2")
        q2_l, q3_l = disc["q2_layers"], disc["q3_layers"]
        print(f"  [DISCOVER {disc['discover_sec']}s] L={L} Auto Q2={q2_l} Auto Q3={q3_l}", flush=True)

        for wi, w in enumerate(worlds):
            fc_ro = LivingReadWriteFoldCore(k_init=1.6, k_hot=2.4, k_cold_threshold=0.35)
            fc_unfold = LivingReadWriteFoldCore(k_init=1.6, k_hot=2.4, k_cold_threshold=0.35)
            fc_patch = LivingReadWriteFoldCore(k_init=1.6, k_hot=2.4, k_cold_threshold=0.35)
            fc_rand = LivingReadWriteFoldCore(k_init=1.6, k_hot=2.4, k_cold_threshold=0.35)

            for blk in w["s1_blocks"]:
                for fc in (fc_ro, fc_unfold, fc_patch, fc_rand):
                    fc.ingest_page(blk, session=1, kind="raw")

            # --- SESSION 1: Sleep Consolidation ---
            for tgt in w["targets"]:
                m["n_queries"] += 1
                r1 = run_wavefront_on_pages(
                    model, tok, eos_ids, fc_patch.hot_pages(), tgt["q_s1"], SYS_PROSE, DEMO_PROSE,
                    q2_l, dev, n_hops=3, wave2_branch=1, use_k_weights=True,
                )
                txt_c = f"Consolidated record for Project {tgt['proj']}: {r1['text'].strip()}."
                pid_p = fc_patch.write_consolidation(
                    txt_c, session=1, source_pages=r1["selected_pids"],
                    certainty=r1["min_certainty"], tau_write=0.25, sleep_sources=True,
                )
                fc_unfold.write_consolidation(
                    txt_c, session=1, source_pages=r1["selected_pids"],
                    certainty=r1["min_certainty"], tau_write=0.25, sleep_sources=True,
                )
                fc_rand.write_consolidation(
                    txt_c, session=1, source_pages=r1["selected_pids"],
                    certainty=r1["min_certainty"], tau_write=0.25, sleep_sources=True,
                )
                if pid_p is not None and parse_s1_strict(r1["text"], tgt):
                    m["s1_consolidated"] += 1

            # --- SESSION 2: Live Superseding Contradictions ---
            rr = random.Random(seed + 8800 + wi)
            for ti, tgt in enumerate(w["targets"]):
                fc_ro.ingest_page(tgt["rev_memo"], session=2, kind="revision")

                # 2a. Dense on updated read-only archive
                d2 = run_dense_on_pages(model, tok, eos_ids, fc_ro.hot_pages(), tgt["q_s2_current"], SYS_PROSE, DEMO_PROSE, dev)
                m["s2_dense"] += int(parse_s1_strict(d2, tgt, use_updated_code=True))

                # 2b. Previous `Unfold_RawWalk` baseline
                hb_u = fc_unfold.hot_pages()
                prep_ru = prepare_blocked(tok, [p.text for p in hb_u], "\n" + tgt["rev_memo"], SYS_PROSE, [], sep="\n")
                fu_t = torch.tensor([prep_ru["ids"]], dtype=torch.long, device=dev)
                ST.reset()
                pu_doc = model(input_ids=fu_t[:, :prep_ru["pre_cut"]], use_cache=True).past_key_values
                c_u, _ = _wavefront_step_with_sharpness(model, pu_doc, fu_t[:, prep_ru["pre_cut"]:], prep_ru["spans"], prep_ru["pre_cut"], q2_l, set(), top_k=1)
                del pu_doc
                col_u = hb_u[c_u[0]]
                rev_u = fc_unfold.ingest_page(tgt["rev_memo"], session=2, kind="revision")
                prep_du = prepare_blocked(tok, [col_u.text, tgt["rev_memo"]], f"\nWhich single record gives the latest approved Audit Code for Port {tgt['port']}?", "Identify the latest approved record.", [], sep="\n")
                rk_u, _, _ = _score_mirror_symmetric_q3(model, prep_du, [0, 1], q3_l, dev)
                if rk_u[0] == 1:
                    if col_u.kind == "consolidated" and col_u.source_pages:
                        srcs = list(col_u.source_pages)
                        fc_unfold.cool_superseded_and_dependents({col_u.page_id}, session=2)
                        fc_unfold.wake_pages(srcs)
                        spgs = [fc_unfold.pages[pid] for pid in srcs]
                        ps_prep = prepare_blocked(tok, [p.text for p in spgs], "\n" + tgt["rev_memo"], SYS_PROSE, [], sep="\n")
                        fs_t = torch.tensor([ps_prep["ids"]], dtype=torch.long, device=dev)
                        ST.reset()
                        ps_doc = model(input_ids=fs_t[:, :ps_prep["pre_cut"]], use_cache=True).past_key_values
                        hs_u, _ = _wavefront_step_with_sharpness(model, ps_doc, fs_t[:, ps_prep["pre_cut"]:], ps_prep["spans"], ps_prep["pre_cut"], q2_l, set(), top_k=1)
                        del ps_doc
                        fc_unfold.cool_superseded_and_dependents({spgs[hs_u[0]].page_id}, session=2)
                    else:
                        fc_unfold.cool_superseded_and_dependents({col_u.page_id}, session=2)
                u2 = run_wavefront_on_pages(model, tok, eos_ids, fc_unfold.hot_pages(), tgt["q_s2_current"], SYS_PROSE, DEMO_PROSE, q2_l, dev, n_hops=3, use_k_weights=True)
                m["s2_unfold_3hop"] += int(parse_s1_strict(u2["text"], tgt, use_updated_code=True))

                # 2c. NEW `InPlace_Patch`!
                hb_p = fc_patch.hot_pages()
                prep_rp = prepare_blocked(tok, [p.text for p in hb_p], "\n" + tgt["rev_memo"], SYS_PROSE, [], sep="\n")
                fp_t = torch.tensor([prep_rp["ids"]], dtype=torch.long, device=dev)
                ST.reset()
                pp_doc = model(input_ids=fp_t[:, :prep_rp["pre_cut"]], use_cache=True).past_key_values
                c_p, sh_p = _wavefront_step_with_sharpness(model, pp_doc, fp_t[:, prep_rp["pre_cut"]:], prep_rp["spans"], prep_rp["pre_cut"], q2_l, set(), top_k=1)
                del pp_doc
                col_p = hb_p[c_p[0]]
                rev_p = fc_patch.ingest_page(tgt["rev_memo"], session=2, kind="revision")
                prep_dp = prepare_blocked(tok, [col_p.text, tgt["rev_memo"]], f"\nWhich single record gives the latest approved Audit Code for Port {tgt['port']}?", "Identify the latest approved record.", [], sep="\n")
                rk_p, _, margin_p = _score_mirror_symmetric_q3(model, prep_dp, [0, 1], q3_l, dev)
                if rk_p[0] == 1:
                    if col_p.kind == "consolidated":
                        patched_line = _synthesize_patched_shortcut(model, tok, eos_ids, col_p.text, tgt["rev_memo"], tgt["proj"], dev)
                        patch_consolidation_in_place(
                            fc_patch,
                            col_p.page_id,
                            rev_p,
                            f"Consolidated record for Project {tgt['proj']}: {patched_line}.",
                            session=2,
                            certainty=max(sh_p, margin_p),
                            tau_write=0.15,
                            sleep_revision=True,
                        )
                    else:
                        fc_patch.cool_superseded_and_dependents({col_p.page_id}, session=2)

                # Answer Session 2 in JUST 1 HOP on the patched shortcut (if consolidated, else 3 hops)!
                p2 = run_wavefront_on_pages(
                    model, tok, eos_ids, fc_patch.hot_pages(), tgt["q_s2_current"], SYS_PROSE, DEMO_PROSE,
                    q2_l, dev, n_hops=1 if col_p.kind == "consolidated" else 3, use_k_weights=True,
                )
                m["s2_inplace_patch_1hop"] += int(parse_s1_strict(p2["text"], tgt, use_updated_code=True))
                cold_str = " ".join(p.text for p in fc_patch.cold_audit_pages())
                m["s2_cold_audit_preserved"] += int(tgt["code"] in cold_str)

                # 2d. Causal Control: `Random_Patch_Null` (patches a random hot page instead of colliding shortcut!)
                hb_r = fc_rand.hot_pages()
                rand_pick = rr.choice(hb_r)
                rev_r = fc_rand.ingest_page(tgt["rev_memo"], session=2, kind="revision")
                rp_line = _synthesize_patched_shortcut(model, tok, eos_ids, rand_pick.text, tgt["rev_memo"], tgt["proj"], dev)
                patch_consolidation_in_place(
                    fc_rand, rand_pick.page_id, rev_r,
                    f"Consolidated record for Project {tgt['proj']}: {rp_line}.",
                    session=2, certainty=1.0, tau_write=0.0, sleep_revision=True,
                )
                rn2 = run_wavefront_on_pages(model, tok, eos_ids, fc_rand.hot_pages(), tgt["q_s2_current"], SYS_PROSE, DEMO_PROSE, q2_l, dev, n_hops=1, use_k_weights=True)
                m["s2_random_patch_null"] += int(parse_s1_strict(rn2["text"], tgt, use_updated_code=True))

            # --- SESSION 3: Post-Patch Downstream 5-Hop Composition (with Old-Code Distractor Traps!) ---
            for blk in w["s3_blocks"]:
                for fc in (fc_ro, fc_unfold, fc_patch, fc_rand):
                    fc.ingest_page(blk, session=3, kind="raw")
            hot_ro.append(len(fc_ro.hot_pages()))
            hot_patch.append(len(fc_patch.hot_pages()))

            for tgt in w["targets"]:
                d3 = run_dense_on_pages(model, tok, eos_ids, fc_ro.hot_pages(), tgt["q_s3_postpatch_5hop"], SYS_SESS2, DEMO_SESS2, dev)
                m["s3_5hop_dense"] += int(parse_postpatch_5hop(d3, tgt)[0])

                ro3 = run_wavefront_on_pages(model, tok, eos_ids, fc_ro.hot_pages(), tgt["q_s3_postpatch_5hop"], SYS_SESS2, DEMO_SESS2, q2_l, dev, n_hops=3, use_k_weights=False)
                m["s3_5hop_readonly_3hop"] += int(parse_postpatch_5hop(ro3["text"], tgt)[0])

                u3 = run_wavefront_on_pages(model, tok, eos_ids, fc_unfold.hot_pages(), tgt["q_s3_postpatch_5hop"], SYS_SESS2, DEMO_SESS2, q2_l, dev, n_hops=3, use_k_weights=True)
                m["s3_5hop_unfold_3hop"] += int(parse_postpatch_5hop(u3["text"], tgt)[0])

                p3 = run_wavefront_on_pages(model, tok, eos_ids, fc_patch.hot_pages(), tgt["q_s3_postpatch_5hop"], SYS_SESS2, DEMO_SESS2, q2_l, dev, n_hops=3, use_k_weights=True)
                ok_new, trap_old = parse_postpatch_5hop(p3["text"], tgt)
                m["s3_5hop_inplace_patch_3hop"] += int(ok_new)
                m["s3_5hop_inplace_old_trap"] += int(trap_old)

                rn3 = run_wavefront_on_pages(model, tok, eos_ids, fc_rand.hot_pages(), tgt["q_s3_postpatch_5hop"], SYS_SESS2, DEMO_SESS2, q2_l, dev, n_hops=3, use_k_weights=True)
                m["s3_5hop_random_patch_null"] += int(parse_postpatch_5hop(rn3["text"], tgt)[0])

    n = max(1, m["n_queries"])
    pct = {k: round(100.0 * v / n, 2) for k, v in m.items() if k != "n_queries"}
    pct["mean_hot_pages_readonly"] = round(float(np.mean(hot_ro)), 1)
    pct["mean_hot_pages_inplace_patch"] = round(float(np.mean(hot_patch)), 1)
    print(f"  [PATCH SUMMARY n={n}] {json.dumps(pct, indent=2)}", flush=True)

    del model
    _empty_dev_cache(device)
    return {
        "model_id": model_id,
        "num_layers": L,
        "discovery": disc,
        "n_queries": n,
        "counts": m,
        "pct": pct,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "Qwen/Qwen2.5-0.5B-Instruct",
            "HuggingFaceTB/SmolLM2-1.7B-Instruct",
            "Qwen/Qwen2.5-3B-Instruct",
            "Qwen/Qwen2.5-7B-Instruct",
            "allenai/OLMo-2-1124-7B-Instruct",
        ],
    )
    ap.add_argument("--n-worlds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261260)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", default="living_readwrite_foldcore_v1/evidence/inplace_patch_5models.json")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    local_05b = repo_root / ".local" / "donors" / "qwen"
    results = []
    for mid in args.models:
        ov = str(local_05b) if ("0.5B" in mid and local_05b.exists()) else None
        results.append(run_model_patch(mid, args.n_worlds, args.seed, args.device, local_override=ov))
        out_p = repo_root / args.out
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "schema_version": "living_inplace_patch_v1",
                    "device": "Apple Silicon (mps)" if args.device == "mps" else args.device,
                    "torch_version": torch.__version__,
                    "seed": args.seed,
                    "n_worlds": args.n_worlds,
                    "models": results,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(f"\n[DONE] In-place shortcut patching complete -> {repo_root / args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
