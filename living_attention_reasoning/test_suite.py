"""Comprehensive unit, causality, anti-shortcut, batch-layout, statistical, and dev-model parity suite.

Uses `require(...)` instead of bare `assert` so EVERY check executes under both `python3 -B`
and `python3 -B -O`. All model-dependent tests run strictly on DEV_PARITY_SEED (202) — zero
model inference ever touches reserved CONF_SEED (20261220)!
"""
from __future__ import annotations

import collections
import itertools
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SUITE_DIR = Path(__file__).resolve().parent
ROOT = SUITE_DIR.parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from controller import (
    ALL_ARMS,
    CAP_LOG,
    CTRL,
    LivingAttentionController,
    bessel_i1_i0,
    make_derangement,
    register_attention,
    run_arm_batch,
)
from panel import (
    CONF_CASE_NAMES,
    CONF_NEUTRAL_NOTES,
    CONF_SEED,
    DEV_PARITY_SEED,
    N_SAFETY_PAIRS,
    N_STRESS_PAIRS,
    build_panel,
    canonical_digest,
    parse_relaxed_final,
    parse_strict_eq3,
    prepare_instance,
    require,
)
from run import group_batches_by_qlen, verify_model_manifest
from score import exact_mcnemar_two_sided, exact_pair_clustered_signflip_p, holm_adjust, score_folder

DEV_CASE_NAMES = {"Alpha", "Bravo", "Cedar", "Delta", "Ember", "Frost", "Grove", "Haven"}
DEV_NEUTRAL_NOTES = {
    "Note on weather: coastal fog forms overnight when cool ocean air drifts inland over valleys.",
    "Note on pottery: stoneware clay vitrifies at high kiln temperatures and resists water seepage.",
    "Note on bridges: suspension cables transfer deck loads vertically into tall reinforced towers.",
    "Note on orchards: late spring frosts require wind machines to mix warmer upper air downward.",
    "Note on harbors: tidal charts track semi-diurnal water levels for safe channel navigation.",
    "Note on timber: cedar heartwood naturally resists rot and insects in damp mountain climates.",
}


def test_panel_determinism_leakage_and_antishortcut() -> None:
    p1 = build_panel(CONF_SEED, N_SAFETY_PAIRS, N_STRESS_PAIRS)
    p2 = build_panel(CONF_SEED, N_SAFETY_PAIRS, N_STRESS_PAIRS)
    require(canonical_digest(p1) == canonical_digest(p2), "panel not deterministic")
    require(len(p1["clean"]) == 2 * N_SAFETY_PAIRS, "clean length mismatch")
    require(len(p1["neutral_pad"]) == 2 * N_SAFETY_PAIRS, "neutral_pad length mismatch")
    require(len(p1["misleading"]) == 2 * N_STRESS_PAIRS, "misleading length mismatch")
    require(len(p1["multi_rev"]) == 2 * N_STRESS_PAIRS, "multi_rev length mismatch")

    require(set(CONF_CASE_NAMES).isdisjoint(DEV_CASE_NAMES), "case names overlap dev")
    require(set(CONF_NEUTRAL_NOTES).isdisjoint(DEV_NEUTRAL_NOTES), "neutral notes overlap dev")
    require(len(CONF_NEUTRAL_NOTES) == 8, "expected 8 neutral notes")

    # Anti-shortcut verification (closes R1 P1-2):
    # Every stress history must have 3 balanced starting-value pairs, and blind position+start
    # selectors (e.g. second occurrence of block-0 start) must be near 1/6 = 16.7% chance!
    for cond in ("clean", "neutral_pad", "misleading", "multi_rev"):
        slots = set()
        second_occ_hits = 0
        first_occ_hits = 0
        n_pairs_c = len(p1[cond]) // 2
        for it in p1[cond]:
            slots.add(it["target_slot"])
            txt = "\n".join(b[0] for b in it["blocks"]) + it["q_tail"]
            require(it["answer"] not in set(re.findall(r"\d+", txt)), f"leak in {cond} pair {it['pair_id']}")
            if cond in ("misleading", "multi_rev") and it["order"] == 0:
                starts = [int(re.search(r"Start (\d+)", b[0]).group(1)) for b in it["blocks"]]
                counts = collections.Counter(starts)
                require(
                    len(counts) == 3 and sorted(counts.values()) == [2, 2, 2],
                    f"{cond} pair {it['pair_id']} unbalanced starting counts: {counts}",
                )
                # Blind rule 1: pick second occurrence of block 0's start value
                s0 = starts[0]
                sec_idx = next(i for i in range(1, 6) if starts[i] == s0)
                if sec_idx == it["target_slot"]:
                    second_occ_hits += 1
                if 0 == it["target_slot"]:
                    first_occ_hits += 1
        if cond != "clean":
            require(slots == {0, 1, 2, 3, 4, 5}, f"incomplete slot coverage on {cond}: {slots}")
        if cond in ("misleading", "multi_rev"):
            require(
                second_occ_hits / n_pairs_c < 0.30 and first_occ_hits / n_pairs_c < 0.30,
                f"{cond} shortcut leak: second_occ={second_occ_hits}/{n_pairs_c}, first_occ={first_occ_hits}/{n_pairs_c}",
            )
    print("[PASS] test_panel_determinism_leakage_and_antishortcut")


def test_parsers() -> None:
    st, fin = parse_strict_eq3("171 + 98 = 269 | 269 * 4 = 1076 | 1076 - 37 = 1039")
    require(st == ["269", "1076", "1039"] and fin == "1039", "valid 3-step failed strict parse")
    require(parse_relaxed_final("171 + 98 = 269 | 269 * 4 = 1076 | 1076 - 37 = 1039") == "1039", "relaxed failed")

    # R1 P1-4 regressions: trailing pipe, 4th partial segment, chained '=' inside segment MUST FAIL strict!
    malformed_cases = [
        ("324 + 129 = 453 | 453 * 3 = 1359 | 1359 - 97 = 1262 |", "1262"),
        ("324 + 129 = 453 | 453 * 3 = 1359 | 1359 - 97 = 1262 | 1262 - 1", "1262"),
        ("180 * 2 + 83 = 360 + 83 = 443 | 443 - 131 = 312 | 312 + 0 = 312", "312"),
        ("180 * 2 + 83 - 131 = 360 + 83 - 131 = 443 - 131 = 312", "312"),
    ]
    for bad_txt, exp_relax in malformed_cases:
        st_b, fin_b = parse_strict_eq3(bad_txt)
        require(st_b is None and fin_b is None, f"strict parser accepted malformed output: {bad_txt!r}")
        require(parse_relaxed_final(bad_txt) == exp_relax, f"relaxed parser mismatch on {bad_txt!r}")
    print("[PASS] test_parsers")


def test_controller_causality_and_frozen_qend_identity() -> None:
    c_clean = LivingAttentionController("living_ema", 1, 0, [1.0], 123)
    require(c_clean.current_delta() == [0.0], "clean single block must have zero bias")

    c_lex_tie = LivingAttentionController("lexical_cap16", 6, 3, [1.0] * 6, 123)
    require(c_lex_tie.current_delta() == [0.0] * 6, "tied lexical scores must produce zero bias")
    c_lex_win = LivingAttentionController("lexical_cap16", 6, 3, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0], 123)
    require(c_lex_win.current_delta()[3] == 0.0, "winning lexical block must have 0 bias")
    require(all(abs(c_lex_win.current_delta()[i] + CAP_LOG) < 1e-9 for i in range(6) if i != 3), "losing lexical bias wrong")

    for n in (2, 4, 6):
        p = make_derangement(n, 70042)
        require(sorted(p) == list(range(n)) and all(p[i] != i for i in range(n)), "invalid derangement")
        require(p == make_derangement(n, 70042), "derangement not deterministic")

    # R1 P1-1 regression: living_ema and frozen_qend MUST have bit-identical K and delta after EVERY question token!
    base_m = torch.full((4, 2, 6), 0.02)
    q_spikes = [
        base_m.clone(),
        base_m + torch.tensor([0.0, 0.01, 0.05, 0.0, 0.02, 0.0]).view(1, 1, 6),
        base_m + torch.tensor([0.01, 0.0, 0.07, 0.01, 0.0, 0.0]).view(1, 1, 6),
        base_m + torch.tensor([0.0, 0.0, 0.02, 0.0, 0.03, 0.0]).view(1, 1, 6),
    ]
    gen_spike = base_m + torch.tensor([0.0, 0.0, 0.0, 0.0, 0.09, 0.0]).view(1, 1, 6)

    c_live = LivingAttentionController("living_ema", 6, 2, [0.0] * 6, 70001)
    c_froz = LivingAttentionController("frozen_qend", 6, 2, [0.0] * 6, 70001)
    for m_q in q_spikes:
        require(c_live.K == c_froz.K and c_live.current_delta() == c_froz.current_delta(), "pre-update K/delta diverged")
        c_live.update(m_q, is_question_tok=True)
        c_froz.update(m_q, is_question_tok=True)
        require(c_live.K == c_froz.K, f"living_ema vs frozen_qend K diverged on question token: {c_live.K} vs {c_froz.K}")
        require(
            c_live.current_delta() == c_froz.current_delta(),
            f"living_ema vs frozen_qend delta diverged on question token",
        )
    # Once generation starts (is_question_tok=False), frozen_qend freezes while living_ema continues updating!
    k_qend = list(c_froz.K)
    d_qend = list(c_froz.current_delta())
    c_live.update(gen_spike, is_question_tok=False)
    c_froz.update(gen_spike, is_question_tok=False)
    require(c_froz.K == k_qend and c_froz.current_delta() == d_qend, "frozen_qend mutated during generation")
    require(c_live.K != k_qend, "living_ema failed to update during generation")

    # Stateless drops to 0 on silent token; shuffled deranges winner away from 0
    c_stat = LivingAttentionController("stateless", 6, 2, [0.0] * 6, 70001)
    c_shuf = LivingAttentionController("shuffled", 6, 2, [0.0] * 6, 70001)
    for m_q in q_spikes[:2]:
        c_stat.update(m_q, True)
        c_shuf.update(m_q, True)
    require(c_stat.current_delta()[2] == 0.0 and min(c_stat.current_delta()) < -0.5, "stateless did not fire on spike")
    require(c_shuf.current_delta()[2] < 0.0, "shuffled kept winning block un-suppressed")
    c_stat.update(base_m, False)
    require(c_stat.current_delta() == [0.0] * 6, "stateless persisted across silent token")

    # Bessel separation
    require(0.0 < bessel_i1_i0(1.0) < 1.0, "invalid Bessel ratio")
    c_clr = LivingAttentionController("living_clr", 6, 2, [0.0] * 6, 1)
    c_add = LivingAttentionController("living_addK", 6, 2, [0.0] * 6, 1)
    for m_q in q_spikes[:2]:
        c_clr.update(m_q, True)
        c_add.update(m_q, True)
    require(c_clr.K_clr[2] < c_add.K_clr[2], "Bessel I1/I0 should damp initial growth relative to addK")
    print("[PASS] test_controller_causality_and_frozen_qend_identity")


def test_full_confirmatory_panel_batch_layout_model_free() -> None:
    """Model-free tokenizer regression across EVERY confirmatory history on BOTH tokenizers (closes R1 P0-1)."""
    panels = build_panel(CONF_SEED, N_SAFETY_PAIRS, N_STRESS_PAIRS)
    for mk in ("qwen05", "smol360"):
        mdir, _ = verify_model_manifest(mk)
        tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
        for cond_name in ("clean", "neutral_pad", "misleading", "multi_rev"):
            items = panels[cond_name]
            insts = [prepare_instance(tok, it) for it in items]
            if cond_name == "multi_rev":
                for inst in insts:
                    require(len(set(inst["lex_scores"])) == 1, f"{mk} multi_rev lexical score not tied")
            batches = group_batches_by_qlen(insts, batch_size=16)
            seen_idxs = [i for b in batches for i in b]
            require(sorted(seen_idxs) == list(range(len(items))), f"{mk}/{cond_name} batching lost indices")
            for idxs in batches:
                sub = [insts[i] for i in idxs]
                max_in = max(len(x["ids"]) for x in sub)
                offs = [max_in - len(x["ids"]) for x in sub]
                q_starts = [offs[b] + sub[b]["prefill_end"] for b in range(len(sub))]
                require(len(set(q_starts)) == 1, f"{mk}/{cond_name} mismatched q_start inside grouped batch")
                pre_cut = min(q_starts)
                for b, inst in enumerate(sub):
                    for s, e in inst["block_spans"]:
                        require(e + offs[b] <= pre_cut, f"{mk}/{cond_name} block crosses pre_cut")
    print("[PASS] test_full_confirmatory_panel_batch_layout_model_free (640 histories x 2 tokenizers = 1,280 layouts)")


def test_statistical_exactness_gates_and_replay_guards() -> None:
    diffs = [2, 1, -1, 2, 0, 1, 2, -1, 1, 0, 1, 2]
    dp_p = exact_pair_clustered_signflip_p(diffs)
    nz = [abs(d) for d in diffs if d != 0]
    obs = abs(sum(diffs))
    extreme = sum(1 for signs in itertools.product((-1, 1), repeat=len(nz)) if abs(sum(s * v for s, v in zip(signs, nz))) >= obs)
    require(abs(dp_p - extreme / (2 ** len(nz))) < 1e-15, "DP sign-flip mismatch")
    require(abs(exact_mcnemar_two_sided(10, 0) - 2.0 / 1024.0) < 1e-15, "McNemar mismatch")
    require(holm_adjust([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06], "Holm mismatch")

    # 16-pair synthetic fixture (2^-15 = 3.05e-5 minimum p-value!) testing both gate_pass=True and gate_pass=False
    p_syn = build_panel(DEV_PARITY_SEED, n_safety_pairs=16, n_stress_pairs=16)

    def make_synth_dir(tdir: Path, oracle_restores: bool, py_opt: int) -> None:
        for mk in ("qwen05", "smol360"):
            conds = {}
            for cname in ("clean", "neutral_pad", "misleading", "multi_rev"):
                arms_d = {}
                for arm in ALL_ARMS:
                    if cname == "clean" and arm not in ("dense", "living_ema"):
                        continue
                    if cname == "neutral_pad" and arm not in ("dense", "causal_oracle", "causal_oracle_16", "living_ema", "living_clr", "living_addK"):
                        continue
                    rows = []
                    for it in p_syn[cname]:
                        if cname in ("clean", "neutral_pad"):
                            ok = True
                        elif arm == "living_ema":
                            ok = True
                        elif arm in ("causal_oracle", "causal_oracle_16"):
                            ok = oracle_restores
                        else:
                            ok = False
                        txt = (
                            f"1 + 1 = {it['states'][0]} | 1 * 2 = {it['states'][1]} | 1 - 1 = {it['states'][2]}"
                            if ok
                            else "1 + 1 = 0 | 0 * 2 = 0 | 0 - 1 = -1"
                        )
                        rows.append({
                            "pair_id": it["pair_id"], "order": it["order"],
                            "target_name": it["target_name"], "target_slot": it["target_slot"],
                            "prompt_len": 100, "prefill_end": 90,
                            "states": it["states"], "answer": it["answer"],
                            "gen_ids": [1], "text": txt,
                            "qend_hit": ok, "end_hit": ok,
                            "qend_loser_delta": 0.0, "qend_target_delta": 0.0,
                            "end_loser_delta": 0.0, "end_target_delta": 0.0, "mean_abs_dk": 0.0,
                        })
                    arms_d[arm] = rows
                conds[cname] = {"n_pairs": 16, "n_histories": 32, "arms": arms_d}
            rec = {
                "schema_version": "living_attention_reasoning_v1",
                "mode": "exploratory",
                "model_key": mk, "model_name": mk,
                "num_hidden_layers": 24, "mid_layer_range": [6, 18],
                "device": "cpu", "dtype": "float32", "batch_size": 16,
                "seed": DEV_PARITY_SEED, "panel_sha256": canonical_digest(p_syn),
                "eager_parity_verified": True,
                "provenance": {"git_head": "deadbeef", "git_branch": "test", "git_dirty": False, "pre_run_bundle_sha256": "abc"},
                "conditions": conds,
            }
            (tdir / f"{mk}.json").write_text(json.dumps(rec, sort_keys=True))
        (tdir / "timing.json").write_text(json.dumps({"python_optimize": py_opt}))

    with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2, tempfile.TemporaryDirectory() as td3:
        d_blocked, d_open, d_open_opt = Path(td1), Path(td2), Path(td3)
        make_synth_dir(d_blocked, oracle_restores=False, py_opt=0)
        make_synth_dir(d_open, oracle_restores=True, py_opt=0)
        make_synth_dir(d_open_opt, oracle_restores=True, py_opt=1)

        s_blk = score_folder(d_blocked, exploratory=True)
        for fk in ("family1_qwen_misleading", "family2_qwen_multi_rev", "family3_smol360_misleading"):
            require(s_blk["families"][fk]["gate_pass"] is False, f"{fk} should be blocked")
            require(s_blk["families"][fk]["n_passed"] == 0, f"{fk} bypassed ceiling gate")

        s_open = score_folder(d_open, replay_dir=d_open_opt, exploratory=True)
        require(s_open["replay_verified_byte_exact"] is True, "valid 2-pass replay failed")
        for fk in ("family1_qwen_misleading", "family2_qwen_multi_rev", "family3_smol360_misleading"):
            require(s_open["families"][fk]["all_passed"] is True, f"{fk} failed to pass with 100% signal")
        require(s_open["verdicts"]["retirement_criteria"]["retire_cross_model_suppression"] is False, "wrong retirement flag")
        require(s_open["verdicts"]["retirement_criteria"]["retire_anti_lexical_live_plasticity"] is False, "wrong retirement flag")

        # Same-directory replay and missing timing.json replay MUST fail!
        failed_same = False
        try:
            score_folder(d_open, replay_dir=d_open, exploratory=True)
        except RuntimeError:
            failed_same = True
        require(failed_same, "scorer accepted identical folder as its own replay")
        (d_open_opt / "timing.json").unlink()
        failed_no_timing = False
        try:
            score_folder(d_open, replay_dir=d_open_opt, exploratory=True)
        except RuntimeError:
            failed_no_timing = True
        require(failed_no_timing, "scorer accepted replay without timing.json")
    print("[PASS] test_statistical_exactness_gates_and_replay_guards")


def test_exploratory_seed_sign_guard() -> None:
    """Model-free CLI regression verifying --exploratory rejects both +CONF_SEED and -CONF_SEED."""
    with tempfile.TemporaryDirectory() as td:
        for bad_seed in (CONF_SEED, -CONF_SEED):
            proc = subprocess.run(
                [sys.executable, "-B", str(SUITE_DIR / "run.py"), str(Path(td) / f"out_{bad_seed}"),
                 "--exploratory", "--allow-dirty", "--seed", str(bad_seed)],
                capture_output=True, text=True,
            )
            require(proc.returncode != 0, f"--exploratory accepted reserved seed {bad_seed}")
    print("[PASS] test_exploratory_seed_sign_guard (+CONF_SEED and -CONF_SEED rejected)")


def test_dev_models_parity_and_prebias_invariance() -> None:
    """Runs strictly on DEV_PARITY_SEED (202) — ZERO model inference on CONF_SEED!"""
    register_attention()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32
    dev_panels = build_panel(DEV_PARITY_SEED, n_safety_pairs=2, n_stress_pairs=2)

    for mk in ("qwen05", "smol360"):
        mdir, verified = verify_model_manifest(mk)
        tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id

        model = AutoModelForCausalLM.from_pretrained(
            str(mdir), local_files_only=True, dtype=dtype, attn_implementation="living_mid"
        ).to(device)
        model.eval()
        inst0 = prepare_instance(tok, dev_panels["misleading"][0])

        r_custom = run_arm_batch(model, tok, device, dtype, [inst0], [0], "dense", max_new=16)
        model.set_attn_implementation("eager")
        r_eager = run_arm_batch(model, tok, device, dtype, [inst0], [0], "dense", max_new=16)
        model.set_attn_implementation("living_mid")
        require(r_custom[0]["gen_ids"] == r_eager[0]["gen_ids"], f"{mk} eager parity mismatch")

        # Same-layer pre-bias measurement invariance at layer 0
        ids_t = torch.tensor([inst0["ids"]], dtype=torch.long, device=device)
        pe = inst0["prefill_end"]
        with torch.no_grad():
            CTRL.active = False
            past_a = model(input_ids=ids_t[:, :pe], use_cache=True).past_key_values
            past_b = model(input_ids=ids_t[:, :pe], use_cache=True).past_key_values

            n_b = len(inst0["block_spans"])
            bmask = torch.zeros((1, n_b, pe), dtype=torch.float32, device=device)
            for bi, (s, e) in enumerate(inst0["block_spans"]):
                bmask[0, bi, s:e] = 1.0
            CTRL.active = True
            CTRL.layer_lo, CTRL.layer_hi = 0, 1
            CTRL.block_mask_zero = bmask
            CTRL.kv_pre_len = pe

            CTRL.reset_step()
            CTRL.bias_tensor = None
            out_a = model(input_ids=ids_t[:, pe : pe + 1], position_ids=torch.tensor([[pe]], device=device), past_key_values=past_a, use_cache=True)
            m_no_bias = CTRL.mid_max_mass[0].cpu()

            bias_big = torch.zeros((1, 1, 1, pe), dtype=dtype, device=device)
            for bi, (s, e) in enumerate(inst0["block_spans"]):
                if bi > 0:
                    bias_big[0, 0, 0, s:e] = -5.0
            CTRL.reset_step()
            CTRL.bias_tensor = bias_big
            out_b = model(input_ids=ids_t[:, pe : pe + 1], position_ids=torch.tensor([[pe]], device=device), past_key_values=past_b, use_cache=True)
            m_with_bias = CTRL.mid_max_mass[0].cpu()
            CTRL.active = False
            CTRL.bias_tensor = None
            CTRL.block_mask_zero = None

        diff_l0 = (m_no_bias - m_with_bias).abs().max().item()
        logit_diff = (out_a.logits - out_b.logits).abs().max().item()
        require(diff_l0 == 0.0, f"{mk} same-layer pre-bias leak: {diff_l0}")
        require(logit_diff > 1e-3, f"{mk} bias had no logit effect: {logit_diff}")

        del model
        if device == "mps":
            torch.mps.empty_cache()
        print(f"[PASS] test_dev_models_parity_and_prebias_invariance ({mk}, verified {len(verified)} files, dev seed={DEV_PARITY_SEED})")


def main() -> None:
    test_panel_determinism_leakage_and_antishortcut()
    test_parsers()
    test_controller_causality_and_frozen_qend_identity()
    test_full_confirmatory_panel_batch_layout_model_free()
    test_statistical_exactness_gates_and_replay_guards()
    test_exploratory_seed_sign_guard()
    test_dev_models_parity_and_prebias_invariance()
    print("\nALL LIVING_ATTENTION_REASONING TESTS PASSED!")


if __name__ == "__main__":
    main()
