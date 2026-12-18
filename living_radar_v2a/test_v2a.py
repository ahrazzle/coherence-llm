"""Focused mathematical, causality, and panel-integrity tests for Living Radar v2A (python3 and python3 -O)."""
from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PINNED_LLM = ROOT / ".local" / "llm"
if str(PINNED_LLM) not in sys.path:
    sys.path.insert(0, str(PINNED_LLM))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from transformers import AutoTokenizer

from panel import (
    CONF_ITEMS_STRICT,
    CONF_NAMES,
    CONF_SEED,
    N_CONF_PAIRS,
    build_pairs,
    canonical_digest,
    require,
    tokenize_and_verify_pair,
    verify_disjointness,
)
from radar import (
    CLR_K0,
    FOLD_ARMS,
    _derange_blocks,
    decode_pre_eos,
    eos_token_ids_of,
    event_gated_preview,
    prefill_prefix_batch,
    run_fold_lanes_batched,
    wf_contrast,
)
from run import verify_and_load_model
from score import exact_two_sided_sign_test, holm_adjust, pair_clustered_ci95, score_complete_reply, score_folder


def test_panel_and_tokenizers() -> None:
    verify_disjointness()
    pairs = build_pairs(n_pairs=N_CONF_PAIRS, seed=CONF_SEED, split="confirmatory")
    require(len(pairs) == N_CONF_PAIRS, "pair count")
    # Exact 8 slots x 2 templates balance (8 pairs per cell)
    counts: dict[tuple[int, str], int] = {}
    for p in pairs:
        k = (p["target_slot"], p["template"])
        counts[k] = counts.get(k, 0) + 1
    require(len(counts) == 16 and all(v == N_CONF_PAIRS // 16 for v in counts.values()), f"imbalanced panel: {counts}")

    # Deterministic digest
    require(canonical_digest(pairs) == canonical_digest(build_pairs(N_CONF_PAIRS, CONF_SEED, "confirmatory")), "digest drift")

    dev_pairs = build_pairs(n_pairs=16, seed=101, split="dev")
    for mdir in (".local/bridge/models/135", ".local/donors/qwen"):
        tok = AutoTokenizer.from_pretrained(ROOT / mdir, local_files_only=True)
        for w in CONF_NAMES + CONF_ITEMS_STRICT:
            ids = tok.encode(" " + w, add_special_tokens=False)
            require(len(ids) == 1, f"{mdir}: {w!r} not single-token: {ids}")
        val_blks = set()
        offsets = set()
        for p in pairs:
            tp = tokenize_and_verify_pair(p, tok)
            val_blks.add(tp["orig"]["val_blk"])
            offsets.add(tp["orig"]["val_offset_in_blk"])
        require(len(val_blks) >= 10, f"{mdir}: too few distinct val_blks: {val_blks}")
        require(len(offsets) == 16, f"{mdir}: expected all 16 intra-block offsets, got {len(offsets)}")
        # Also verify every dev pair tokenizes cleanly on both tokenizers (no filler/item collisions!)
        for dp in dev_pairs:
            tokenize_and_verify_pair(dp, tok)
    print("PASS test_panel_and_tokenizers")


def test_event_gated_preview_invariants() -> None:
    # 1. Zero fixed points in derangement
    x = torch.arange(1, 18, dtype=torch.float32).unsqueeze(0)
    for sh in range(1, 40):
        d = _derange_blocks(x, shift=sh)
        require(bool((d != x).all().item()), f"derangement fixed point for shift={sh}")

    # 2. Scale invariance of Weber-Fechner contrast for large scale
    b = torch.tensor([[1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    d_quiet = torch.tensor([[1.2, 1.1, 2.1, 1.0, 1.0, 1.0, 1.0, 1.0]])
    d_spike = torch.tensor([[1.0, 1.0, 2.0, 1.0, 9.0, 1.0, 1.0, 1.0]])
    require(float(wf_contrast(d_quiet, b).max().item()) == 0.0, "quiet drive should not trigger")
    require(float(wf_contrast(d_spike, b)[0, 4].item()) > 0.5, "spike drive should trigger")

    # 3. Event-gated preview: when c == 0, S_preview === S_commit bit-for-bit (ZERO premature decay!)
    K_snap = torch.tensor([[1.8, 0.4, 0.5, 0.4, 0.4, 0.4, 0.4, 0.4]])
    K_orig = K_snap.clone()
    K_prev_quiet, c_q = event_gated_preview(K_snap, d_quiet, b, t_step=3, is_ema=False)
    require(torch.equal(K_prev_quiet, K_orig), "quiet preview mutated or decayed K_commit")
    require(float(c_q.max().item()) == 0.0, "expected zero contrast")

    # 4. Token-0 never previews
    K_prev_t0, _ = event_gated_preview(K_snap, d_spike, b, t_step=0, is_ema=False)
    require(torch.equal(K_prev_t0, K_orig), "t_step=0 must not preview")

    # 5. Active preview updates target without mutating K_snap in place!
    K_prev_act, c_a = event_gated_preview(K_snap, d_spike, b, t_step=3, is_ema=False)
    require(torch.equal(K_snap, K_orig), "event_gated_preview mutated S_commit in place")
    require(float(K_prev_act[0, 4].item()) > float(K_orig[0, 4].item()), "spiking block not boosted")
    require(float(K_prev_act[0, 0].item()) < float(K_orig[0, 0].item()), "stale block did not gently decay on active spike")
    print("PASS test_event_gated_preview_invariants")


def test_scorer_and_confirmatory_guard() -> None:
    # Exact delimiter rules & EOS handling
    require(score_complete_reply(" diamond.", "diamond")["exact"], "period delimiter")
    require(score_complete_reply("  diamond,\n", "diamond")["exact"], "comma delimiter")
    require(not score_complete_reply(" diamond!", "diamond")["exact"], "bang must be rejected")
    require(not score_complete_reply(" diamond?", "diamond")["exact"], "question mark must be rejected")
    require(not score_complete_reply(" the diamond.", "diamond")["exact"], "article rejected on exact")
    require(score_complete_reply(" the diamond.", "diamond")["article_tolerant"], "article accepted on secondary")
    require(not score_complete_reply(" diamondEntry", "diamond")["exact"], "fused word rejected")

    # Exact sign test & Holm check
    require(abs(exact_two_sided_sign_test(7, 0) - 0.015625) < 1e-12, "sign test 7/0")
    require(abs(exact_two_sided_sign_test(5, 5) - 1.0) < 1e-12, "sign test 5/5")
    adj = holm_adjust([0.01, 0.04, 0.03, 0.20])
    require(abs(adj[0] - 0.04) < 1e-12 and abs(adj[2] - 0.09) < 1e-12 and abs(adj[1] - 0.09) < 1e-12, f"holm mismatch: {adj}")
    lo, hi = pair_clustered_ci95([0.0, 0.5, 1.0, 1.0])
    require(0.0 <= lo < 0.625 < hi <= 1.0, f"bad clustered CI: {(lo, hi)}")

    # Pre-EOS truncation on both tokenizers
    for mdir, eos_list in ((".local/bridge/models/135", [2]), (".local/donors/qwen", [151643, 151645])):
        tok = AutoTokenizer.from_pretrained(ROOT / mdir, local_files_only=True)
        w_id = tok.encode(" diamond", add_special_tokens=False)[0]
        e_id = tok.encode(" Entry", add_special_tokens=False)[0]
        for eos_id in eos_list:
            require(decode_pre_eos(tok, [eos_id, w_id], eos_list) == "", "leading EOS must produce empty string")
            s_post = decode_pre_eos(tok, [w_id, eos_id, e_id], eos_list)
            require(score_complete_reply(s_post, "diamond")["exact"], f"post-EOS truncation failed: {s_post!r}")

    # Strict confirmatory guard rejects partial folder
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        dummy = {"schema": "living_radar_v2a.evidence.v1", "model_key": "smol135", "model_name": "x", "num_layers": 30, "split": "dev", "seed": 1, "n_pairs": 16, "panel_sha256": "0", "lock": {}, "records": []}
        raw = json.dumps(dummy).encode()
        (tdp / "smol135.json").write_bytes(raw)
        (tdp / "smol135.json.sha256").write_text(f"{hashlib.sha256(raw).hexdigest()}  smol135.json\n")
        failed_as_expected = False
        try:
            score_folder(tdp, exploratory=False)
        except RuntimeError:
            failed_as_expected = True
        require(failed_as_expected, "confirmatory mode must reject partial/dev folder")
    # Regression test: preview_accessibility_only_flags must NOT misclassify CF pass when ind guard or readout gate fails!
    from score import evaluate_verdicts, paired_diff_ci95_pp
    ci_lo, ci_hi = paired_diff_ci95_pp([1.0] * 12 + [0.0] * 116)
    require(0.0 < ci_lo < 9.375 < ci_hi < 20.0, f"bad paired diff CI: {(ci_lo, ci_hi)}")
    mock_models = {
        mk: {
            "arms": {
                "forced_all": {"ind_acc": 0.30},
                "static_oracle_z": {"ind_acc": 0.25},  # readout gate fails (<15pp)
                "anytime_clr": {"mean_tname_l6_9_val_blk_hit_rate": 0.50},
                "clr_end": {"mean_tname_l6_9_val_blk_hit_rate": 0.15},
            }
        }
        for mk in ("smol135", "smol360", "qwen05")
    }
    def mk_row(mk, l, r, d_cf, h_cf, d_ind, passed):
        return {"model": mk, "left": l, "right": r, "min_cf_pp": 8.0, "delta_cf_pp": d_cf, "holm_p_cf": h_cf, "raw_p_cf": h_cf, "delta_ind_pp": d_ind, "pass": passed}
    mock_fams = {
        "family1_primary_anytime_135m": [
            mk_row("smol135", "forced_L3", "forced_tlast", 10.0, 0.01, 6.0, True),
            mk_row("smol135", "anytime_clr", "clr_end", 9.375, 0.00293, 4.6875, False),  # CF passed, ind guard failed!
            mk_row("smol135", "anytime_clr", "anytime_skip_name", 10.0, 0.01, 6.0, True),
            mk_row("smol135", "anytime_clr", "anytime_clr_shuf", 10.0, 0.01, 6.0, True),
            mk_row("smol135", "anytime_clr", "static_oracle", 10.0, 0.01, 6.0, True),
            mk_row("smol135", "anytime_clr", "static_oracle_z", 10.0, 0.01, 6.0, True),
        ],
        "family2_ema_mirror_and_h2h": [
            mk_row("smol135", "anytime_ema", "ema_end", 10.0, 0.01, 6.0, True),
            mk_row("smol135", "anytime_ema", "static_oracle", 10.0, 0.01, 6.0, True),
            mk_row("smol135", "anytime_ema", "static_oracle_z", 10.0, 0.01, 6.0, True),
            mk_row("smol360", "anytime_ema", "ema_end", 10.0, 0.01, 6.0, True),
            mk_row("smol360", "anytime_ema", "static_oracle_z", 10.0, 0.01, 6.0, True),
            mk_row("smol135", "anytime_clr", "anytime_ema", 0.0, 1.0, 0.0, False),
            mk_row("smol360", "anytime_clr", "anytime_ema", 0.0, 1.0, 0.0, False),
            mk_row("qwen05", "anytime_clr", "anytime_ema", 0.0, 1.0, 0.0, False),
        ],
        "family3_replication_360m": [
            mk_row("smol360", "forced_L3", "forced_tlast", 0.0, 1.0, 0.0, False),
            mk_row("smol360", "anytime_clr", "clr_end", 2.0, 0.50, 2.0, False),  # CF actually failed
            mk_row("smol360", "anytime_clr", "anytime_skip_name", 0.0, 1.0, 0.0, False),
            mk_row("smol360", "anytime_clr", "anytime_clr_shuf", 0.0, 1.0, 0.0, False),
            mk_row("smol360", "anytime_clr", "static_oracle", 0.0, 1.0, 0.0, False),
            mk_row("smol360", "anytime_clr", "static_oracle_z", 0.0, 1.0, 0.0, False),
        ],
    }
    mock_port = {
        "clr": {"delta_cf_pp": 0.0, "raw_p_cf": 1.0, "portability_warning": False},
        "ema": {"delta_cf_pp": 0.0, "raw_p_cf": 1.0, "portability_warning": False},
    }
    mv = evaluate_verdicts(mock_models, mock_fams, mock_port)
    require(mv["preview_accessibility_only_flags"]["smol135"] is False, "must NOT mark CF-passing 135m accessibility-only")
    require(mv["preview_accessibility_only_flags"]["smol360"] is True, "must mark CF-failing 360m accessibility-only")
    require(mv["preview_accessibility_only_flags"]["qwen05"] is True, "must include qwen05 in accessibility-only dict")
    require(mv["timing_causality_135m_pass"] is False, "failed readout gate must still withhold superiority verdict")
    print("PASS test_scorer_and_confirmatory_guard")


def test_causality_disabled_preview_and_batch_parity() -> None:
    model, tok, _ = verify_and_load_model("smol135")
    eos_ids = eos_token_ids_of(model, tok)
    p = build_pairs(n_pairs=16, seed=101, split="dev")[0]
    tp = tokenize_and_verify_pair(p, tok)
    po, ps = tp["orig"], tp["swap"]
    bc, bu = prefill_prefix_batch(model, [po["prefix_ids"], ps["prefix_ids"]])

    # 1. Disabling preview on anytime_clr/anytime_ema must reproduce clr_end/ema_end BIT-FOR-BIT!
    specs_dis = [
        {"src_lane": 0, "arm": "clr_end", "target_token_id": po["target_token_id"], "name_blk": po["name_blk"], "val_blk": po["val_blk"], "val_offset": po["val_offset_in_blk"], "history_seed": 42},
        {"src_lane": 0, "arm": "anytime_clr", "target_token_id": po["target_token_id"], "name_blk": po["name_blk"], "val_blk": po["val_blk"], "val_offset": po["val_offset_in_blk"], "history_seed": 42},
        {"src_lane": 0, "arm": "ema_end", "target_token_id": po["target_token_id"], "name_blk": po["name_blk"], "val_blk": po["val_blk"], "val_offset": po["val_offset_in_blk"], "history_seed": 42},
        {"src_lane": 0, "arm": "anytime_ema", "target_token_id": po["target_token_id"], "name_blk": po["name_blk"], "val_blk": po["val_blk"], "val_offset": po["val_offset_in_blk"], "history_seed": 42},
    ]
    r_dis = run_fold_lanes_batched(model, bc, bu, specs_dis, po["prefix_len"], tp["query_ids"], tp["name_q_pos"], disable_preview_override=True)
    require(r_dis[0]["gen_token_ids"] == r_dis[1]["gen_token_ids"], "disabled anytime_clr token mismatch vs clr_end")
    require(abs(r_dis[0]["target_nll"] - r_dis[1]["target_nll"]) < 1e-6, f"disabled anytime_clr nll drift: {r_dis[0]['target_nll']} vs {r_dis[1]['target_nll']}")
    require(r_dis[2]["gen_token_ids"] == r_dis[3]["gen_token_ids"], "disabled anytime_ema token mismatch vs ema_end")
    require(abs(r_dis[2]["target_nll"] - r_dis[3]["target_nll"]) < 1e-6, "disabled anytime_ema nll drift")

    # 2. Full 26-lane batched vs single-lane & reversed-lane isolation parity (pair-shared seed across orig/swap!)
    full_specs = []
    for vi, tv in enumerate((po, ps)):
        for arm in FOLD_ARMS:
            full_specs.append({
                "src_lane": vi,
                "arm": arm,
                "target_token_id": tv["target_token_id"],
                "name_blk": tv["name_blk"],
                "val_blk": tv["val_blk"],
                "val_offset": tv["val_offset_in_blk"],
                "history_seed": 100,
            })
    r_fwd = run_fold_lanes_batched(model, bc, bu, full_specs, po["prefix_len"], tp["query_ids"], tp["name_q_pos"])
    r_rev = list(reversed(run_fold_lanes_batched(model, bc, bu, list(reversed(full_specs)), po["prefix_len"], tp["query_ids"], tp["name_q_pos"])))
    for i, (a, b) in enumerate(zip(r_fwd, r_rev)):
        require(a["gen_token_ids"] == b["gen_token_ids"], f"reversed-lane token drift on lane {i}")
        require(abs(a["target_nll"] - b["target_nll"]) < 1e-5, f"reversed-lane nll drift on lane {i}")

    for arm_chk in ("forced_L3", "anytime_clr", "anytime_ema", "anytime_clr_shuf"):
        idx = FOLD_ARMS.index(arm_chk)
        r_single = run_fold_lanes_batched(model, bc, bu, [full_specs[idx]], po["prefix_len"], tp["query_ids"], tp["name_q_pos"])[0]
        require(r_single["gen_token_ids"] == r_fwd[idx]["gen_token_ids"], f"single-vs-batched token mismatch on {arm_chk}")
        require(abs(r_single["target_nll"] - r_fwd[idx]["target_nll"]) < 5e-5, f"single-vs-batched nll drift on {arm_chk}: {r_single['target_nll']} vs {r_fwd[idx]['target_nll']}")
        require(abs(r_single["tname_l6_9_val_blk_hit_rate"] - r_fwd[idx]["tname_l6_9_val_blk_hit_rate"]) < 1e-9, f"tname_l6_9 hit mismatch on {arm_chk}")
        require(abs(r_single["val_attn_mass"] - r_fwd[idx]["val_attn_mass"]) < 5e-5, f"val_attn_mass drift on {arm_chk}")

    # 3. Mid-query archival boundary check: find a dev pair whose query crosses a 16-token archival boundary!
    crossed = False
    for p_alt in build_pairs(n_pairs=16, seed=101, split="dev"):
        tp_alt = tokenize_and_verify_pair(p_alt, tok)
        po_alt = tp_alt["orig"]
        rem = (po_alt["prefix_len"] - 4 - 24) % 16
        if rem + po_alt["query_len"] >= 16:
            bc_a, bu_a = prefill_prefix_batch(model, [po_alt["prefix_ids"]])
            sp_a = [
                {"src_lane": 0, "arm": "anytime_clr", "target_token_id": po_alt["target_token_id"], "name_blk": po_alt["name_blk"], "val_blk": po_alt["val_blk"], "val_offset": po_alt["val_offset_in_blk"], "history_seed": 7},
                {"src_lane": 0, "arm": "anytime_ema", "target_token_id": po_alt["target_token_id"], "name_blk": po_alt["name_blk"], "val_blk": po_alt["val_blk"], "val_offset": po_alt["val_offset_in_blk"], "history_seed": 7},
            ]
            out_a = run_fold_lanes_batched(model, bc_a, bu_a, sp_a, po_alt["prefix_len"], tp_alt["query_ids"], tp_alt["name_q_pos"])
            require(all(math.isfinite(x["target_nll"]) for x in out_a), "non-finite NLL across mid-query archival")
            crossed = True
            break
    require(crossed, "failed to test mid-query archival crossing")

    # Verify decode_pre_eos runs cleanly
    _ = decode_pre_eos(tok, r_fwd[0]["gen_token_ids"], eos_ids)
    print("PASS test_causality_disabled_preview_and_batch_parity")


def main() -> None:
    test_panel_and_tokenizers()
    test_event_gated_preview_invariants()
    test_scorer_and_confirmatory_guard()
    test_causality_disabled_preview_and_batch_parity()
    print("ALL LIVING RADAR V2A TESTS PASSED")


if __name__ == "__main__":
    main()
