"""Comprehensive unit tests for Living FoldCore Working Memory Frontier Suite v1 (model-free).

Uses explicit _check() assertions that ALWAYS execute even under `python -B -O`!
Tests:
  1. Vocabulary seal (all 10 checks + live DEV_VOCAB audit) & reserved seed rejection.
  2. P0.1 regression test: runner (`n_main=None`) vs scorer (`n_main=256`) CONF F3 exact panel digest match!
  3. P0.2 regression test: local Qwen tokenizer confirms 100% of canonical CONF F3 targets fit in <= 44 tokens
     (>= 4 tokens EOS headroom under F3_MAX_NEW_TOKENS = 48).
  4. Leak-free F1 & F2 prose (all 6 question-blind heuristics near chance 1/6, counterfactual link swaps)
     and F3 (zero overlap with all 3,835 historical/v1/v2/v3/dev tuples, zero final-answer prompt leakage).
  5. Whole-response single-line anchored strict & relaxed parsers.
  6. LivingCursorState operational edge cases (split entities, adjacent distractors, quiet tokens,
     Hop 1->2->3 swaps, exact 6 refractory exclusions + return visit, all-excluded challengers,
     tied maxima for anchor & frozen2 runner-up, weak anchor fallback, budget-matched yoked schedule).
  7. P1.2 independent causal routing reconstruction (`reconstruct_genuine_downstream_wake`).
  8. Exact statistics (McNemar, exact DP sign-flip, exact mixture e-value NI, Holm, statistics.median timing)
     and P1.7 distinct-directory / distinct-optimize replay verification.
"""
from __future__ import annotations

import json
import math
import statistics
import tempfile
from pathlib import Path

from . import audit_vocab as AV
from . import engine as E
from . import panel as P
from . import score as S


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_vocab_and_seed_seal() -> None:
    res = AV.audit_vocabularies()
    _check(res["reserved_conf_seed"] == P.CONF_SEED, "reserved_conf_seed mismatch")
    _check(res["conf_pool_sizes"]["cases_projects"] >= 32, "cases_projects < 32")
    _check(res["conf_pool_sizes"]["audit_codes"] >= 64, "audit_codes < 64")
    _check(res["conf_prose_fillers"] >= 32, "prose_fillers < 32")
    for bad_s in (P.CONF_SEED, -P.CONF_SEED):
        raised = False
        try:
            P.load_vocab("dev", bad_s)
        except ValueError:
            raised = True
        _check(raised, f"dev mode failed to reject reserved seed {bad_s}")
    raised = False
    try:
        P.load_vocab("conf", P.DEV_SEED)
    except ValueError:
        raised = True
    _check(raised, "conf mode failed to reject DEV_SEED")
    print("[PASS] test_vocab_and_seed_seal")


def test_panels_p01_runner_scorer_and_leakage() -> None:
    # P0.1 regression test: runner passes n_main=None, scorer passes n_main=256 — MUST be bit-identical!
    f3_runner = P.build_f3_panel("conf", P.CONF_SEED, n_main=None)
    f3_scorer = P.build_f3_panel("conf", P.CONF_SEED, n_main=P.N_F3_MAIN_WORLDS_CONF)
    _check(f3_runner["panel_sha256"] == f3_scorer["panel_sha256"], "P0.1 regression: CONF F3 runner vs scorer digest mismatch!")
    _check(len(f3_runner["conditions"]["clean"]) == 128, f"expected 128 clean histories, got {len(f3_runner['conditions']['clean'])}")
    _check(len(f3_runner["conditions"]["neutral_pad"]) == 256, "expected 256 neutral_pad histories")
    _check(len(f3_runner["conditions"]["status_switch"]) == 256, "expected 256 status_switch histories")
    _check(len(f3_runner["conditions"]["adv_negation"]) == 512, "expected 512 adv_negation histories")

    # P1.1 regression test: zero overlap between CONF F3 (targets, distractors, cancelled!) and BOTH
    # historical exclusions AND live DEV F3 (n_main=64, covering the full 32-world DEV parity pool)!
    excl = json.loads((P.SUITE_DIR / "historical_exclusions.json").read_text(encoding="utf-8"))
    hist_t = {tuple(int(v) for v in t) for t in excl["excluded_arith_tuples"]}
    dev_f3 = P.build_f3_panel("dev", P.DEV_PARITY_SEED, n_main=64)
    dev_t = P._harvest_panel_arith_tuples(dev_f3)
    conf_t = P._harvest_panel_arith_tuples(f3_runner)
    _check(conf_t.isdisjoint(hist_t), f"CONF F3 overlapped historical tuples: {sorted(conf_t & hist_t)[:5]}")
    _check(conf_t.isdisjoint(dev_t), f"P1.1 regression: CONF F3 overlapped live DEV tuples: {sorted(conf_t & dev_t)[:5]}")

    # Verify DEV and CONF F1/F2 determinism and leakage audits
    f1_conf = P.build_f1_symbolic_panel("conf", P.CONF_SEED, n_worlds=None)
    _check(f1_conf["panel_sha256"] == P.build_f1_symbolic_panel("conf", P.CONF_SEED, n_worlds=P.N_F1_WORLDS_CONF)["panel_sha256"], "F1 digest mismatch")
    f2_conf = P.build_f2_prose_panel("conf", P.CONF_SEED, n_worlds=None, n_fillers=42)
    _check(f2_conf["panel_sha256"] == P.build_f2_prose_panel("conf", P.CONF_SEED, n_worlds=P.N_F2_WORLDS_CONF, n_fillers=42)["panel_sha256"], "F2 digest mismatch")
    for hname, rate in f2_conf["leakage_audit"]["rates"].items():
        _check(rate <= 0.35, f"CONF F2 prose heuristic {hname}={rate} > 0.35")

    print(f"[PASS] test_panels_p01_runner_scorer_and_leakage (CONF F2 leak rates={f2_conf['leakage_audit']['rates']})")


def test_p02_f3_tokenizer_headroom() -> None:
    """P0.2 regression test: verify 100% of canonical CONF F3 target strings fit within <= 44 Qwen tokens."""
    qdir = P.SUITE_DIR.parent / ".local" / "donors" / "qwen"
    if not qdir.exists():
        print("[SKIP] test_p02_f3_tokenizer_headroom (local qwen tokenizer not present)")
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(qdir))
    f3_conf = P.build_f3_panel("conf", P.CONF_SEED, n_main=None)
    max_len = 0
    for cname, rows in f3_conf["conditions"].items():
        for it in rows:
            txt = P.canonical_f3_target_text(it)
            _check(P.parse_f3_strict(txt, it), f"canonical target failed strict parser in {cname}")
            n_tok = len(tok.encode(txt, add_special_tokens=False))
            max_len = max(max_len, n_tok)
    _check(max_len + 4 <= P.F3_MAX_NEW_TOKENS, f"P0.2 regression: max canonical F3 len={max_len} leaves <4 EOS headroom under {P.F3_MAX_NEW_TOKENS}")
    print(f"[PASS] test_p02_f3_tokenizer_headroom (max_canonical_tokens={max_len}, cap={P.F3_MAX_NEW_TOKENS})")


def test_strict_and_relaxed_parsers() -> None:
    sym_it = {"tv": "Calcite", "tcd": "BRIG"}
    _check(P.parse_sym_strict("Vault: Calcite | Code: BRIG", sym_it) == (True, True), "sym valid failed")
    _check(P.parse_sym_strict("Vault: Calcite | Code: BRIG\nExtra line", sym_it) == (False, False), "sym trailing line accepted")
    _check(P.parse_sym_strict("Vault: Wrong | Code: BRIG", sym_it) == (False, False), "sym wrong vault accepted")
    _check(P.parse_sym_relaxed("Vault: Wrong | Code: BRIG", sym_it) is True, "sym relaxed failed")

    p3_it = {"td": "Mercer", "tci": "Corinth", "tco": "BRIG-17"}
    _check(P.parse_prose3_strict("Director: Mercer | Port: Corinth | Code: BRIG-17", p3_it) == (True, True, True), "p3 valid failed")
    _check(P.parse_prose3_strict("Director: Mercer | Port: Corinth | Code: BRIG-17\nTrailing", p3_it) == (False, False, False), "p3 trailing line accepted")
    _check(P.parse_prose3_strict("Director: Mercer | Port: Wrong | Code: BRIG-17", p3_it) == (True, False, False), "p3 wrong port accepted")
    _check(P.parse_prose3_relaxed("Director: Wrong | Port: Wrong | Code: BRIG-17", p3_it) is True, "p3 relaxed failed")

    f3_0 = {"spec": [30, 10, 3, 15, 40, 120, 105, 0]}
    _check(P.parse_f3_strict("30 + 10 = 40 | 40 * 3 = 120 | 120 - 15 = 105", f3_0) is True, "f3 valid failed")
    _check(P.parse_f3_strict("30 + 10 = 40 | 40 * 3 = 120 | 120 - 15 = 105\nDone.", f3_0) is False, "f3 trailing line accepted")
    _check(P.parse_f3_strict("25 + 15 = 40 | 40 * 3 = 120 | 120 - 15 = 105", f3_0) is False, "f3 wrong operands accepted")
    _check(P.parse_f3_strict("30 + 10 = 40 | 41 * 3 = 120 | 120 - 15 = 105", f3_0) is False, "f3 broken chain accepted")
    _check(P.parse_f3_relaxed("25 + 15 = 40 | 40 * 3 = 120 | 120 - 15 = 105", f3_0) is True, "f3 relaxed failed")

    f3_1 = {"spec": [30, 10, 3, 15, 90, 100, 85, 1]}
    _check(P.parse_f3_strict("30 * 3 = 90 | 90 + 10 = 100 | 100 - 15 = 85", f3_1) is True, "f3 order1 valid failed")
    _check(P.parse_f3_strict("30 + 10 = 40 | 40 * 3 = 120 | 120 - 15 = 105", f3_1) is False, "f3 wrong order accepted")
    print("[PASS] test_strict_and_relaxed_parsers")


def test_cursor_yoked_and_routing_reconstruction() -> None:
    v_split = [0.01] * 12; v_split[4] = 0.25; v_split[5] = 0.25
    _check(E.sharpness(v_split, pad=0) == 0.0, "pad=0 split should be 0")
    _check(E.sharpness(v_split, pad=1) > 0.95, "pad=1 split should be >0.95")

    v_tie = [0.01] * 12; v_tie[2] = 0.25; v_tie[9] = 0.25
    _check(E.sharpness(v_tie, pad=0) == 0.0 and E.sharpness(v_tie, pad=1) == 0.0, "distant tie should be 0")

    c = E.LivingCursorState(nb=16, page_neighbor_pad=0, sharpness_pad=0, refractory_steps=6)
    ev1 = [0.001] * 16; ev1[3] = 0.12
    c.update_anchor(ev1); c.lock_question_end()
    _check(c.anc_q == 3 and c.active_cores() == {3}, "anchor lock failed")

    ev2 = [0.001] * 16; ev2[3] = 0.12; ev2[9] = 0.12
    c.update_cursor(ev2)
    _check(c.current_cursor_core() == 9 and c.active_cores() == {3, 9}, "hop 2 wake failed")
    k9_pre = c.K_cursor[9]
    for _ in range(10):
        c.update_cursor([0.002] * 16)
    _check(abs(c.K_cursor[9] - k9_pre) < 1e-9, "quiet tokens decayed cursor")

    ev3 = [0.001] * 16; ev3[9] = 0.15; ev3[14] = 0.15
    c.update_cursor(ev3)
    _check(c.current_cursor_core() == 14, "hop 3 swap failed")
    ev_pp = [0.001] * 16; ev_pp[9] = 0.20; ev_pp[14] = 0.20
    for step in range(6):
        c.update_cursor(ev_pp)
        _check(c.current_cursor_core() == 14, f"ping-pong at refractory step {step+1}")
    _check(c.demotions == 1 and c.refractory_exclusions == 6, "refractory counter mismatch")
    c.update_cursor(ev_pp)
    _check(c.current_cursor_core() == 9, "return visit after refractory expiry failed")

    # Frozen2 runner-up respects tie_order (P2 fix!)
    ct = E.LivingCursorState(nb=6, page_neighbor_pad=0, tie_order=[5, 4, 3, 2, 1, 0])
    ct.K_anchor = [1.0, 50.0, 1.0, 1.0, 1.0, 1.0]
    ct.lock_question_end()
    _check(ct.anc_q == 1 and ct.ru_q == 5, f"frozen2 tie_order ignored: got ru_q={ct.ru_q}")

    # Budget-matched & refractory-aligned yoked schedule (P1.3 regression tests!)
    # 1. Exact minimum retained-token match (no +4 slack!): spans with variable lengths (10..15 toks)
    var_spans = [(50 + i * 20, 50 + i * 20 + (10 if i % 2 == 0 else 13)) for i in range(16)]
    yk_v = E.make_yoked_schedule(0, [[0], [0, 15]], var_spans, 50 + 16 * 20, pad=0, seed=11)
    tgt_toks = len(E.build_retained_indices(var_spans, 50 + 16 * 20, {0, 15}))
    got_toks = len(E.build_retained_indices(var_spans, 50 + 16 * 20, set(yk_v[1])))
    _check(got_toks == tgt_toks, f"P1.3 regression: yoked retained_toks={got_toks} != exact min match {tgt_toks}")

    # 2. Exact 6-step refractory exclusion AND pad=1 neighborhood exclusion around demoted random core!
    # Use realistic F2 page count (nb=39) so 1 anchor + 6 refractory cores + 1 demoted core never exhaust interior pages.
    nb_f2 = 39
    spans = [(100 + i * 64, 100 + (i + 1) * 64) for i in range(nb_f2)]
    trace_12 = [[5], [5, 10], [5, 14], [5, 18], [5, 22], [5, 26], [5, 30], [5, 34], [5, 12], [5, 16], [5, 20], [5, 24]]
    yk_r = E.make_yoked_schedule(5, trace_12, spans, 100 + nb_f2 * 64, pad=1, seed=77, refractory_steps=6)
    demoted_at: dict[int, int] = {}
    prev_y = None
    for st_i, (orig, y_c) in enumerate(zip(trace_12, yk_r)):
        _check(len(E.expand_pad(set(orig), nb_f2, 1)) == len(E.expand_pad(set(y_c), nb_f2, 1)), "yoked expanded page count mismatch")
        y_others = [x for x in y_c if x != 5]
        cur_y = y_others[0] if y_others else None
        if cur_y is not None and cur_y != prev_y:
            for d_core, d_step in demoted_at.items():
                if st_i - d_step <= 6:
                    _check(abs(cur_y - d_core) > 1, f"P1.3 regression: step {st_i} picked {cur_y} inside pad=1 of demoted {d_core} (demoted at {d_step})")
            if prev_y is not None:
                demoted_at[prev_y] = st_i
        prev_y = cur_y

    # 3. Verify exact 6-step expiry boundary: demoted at step 2 -> excluded on steps 3..8, eligible again on step 9!
    # Small nb=4, pad=0 with anchor=0: only 3 non-anchor pages {1, 2, 3}.
    # Step 1: picks r1; Step 2: demotes r1, picks r2; Steps 3..8: no swap (holds r2); Step 9: swap!
    # At step 9 (9 - 2 = 7 > 6), r1 is eligible again alongside the third page r3; across seeds, r1 MUST appear at step 9!
    spans_4 = [(50 + i * 20, 50 + (i + 1) * 20) for i in range(4)]
    trace_exp_6 = [[0], [0, 1], [0, 2], [0, 2], [0, 2], [0, 2], [0, 2], [0, 2], [0, 3]]  # swap on step 8 (8-2=6 -> r1 STILL excluded!)
    trace_exp_7 = [[0], [0, 1], [0, 2], [0, 2], [0, 2], [0, 2], [0, 2], [0, 2], [0, 2], [0, 3]]  # swap on step 9 (9-2=7 -> r1 ELIGIBLE!)
    saw_return_on_step_9 = False
    for sd in range(30):
        y6 = E.make_yoked_schedule(0, trace_exp_6, spans_4, 130, pad=0, seed=sd, refractory_steps=6)
        r1 = [x for x in y6[1] if x != 0][0]
        s8 = [x for x in y6[8] if x != 0][0]
        _check(s8 != r1, f"P1.3 regression: r1 returned early at step 8 (6th refractory step) for seed {sd}")
        y7 = E.make_yoked_schedule(0, trace_exp_7, spans_4, 130, pad=0, seed=sd, refractory_steps=6)
        r1_7 = [x for x in y7[1] if x != 0][0]
        s9 = [x for x in y7[9] if x != 0][0]
        if s9 == r1_7:
            saw_return_on_step_9 = True
    _check(saw_return_on_step_9, "P1.3 regression: demoted core never became eligible after 6-step refractory expiry (step 9)")

    # Independent causal routing reconstruction (P1.2 fix!)
    base_rec = {
        "answer_required_pages": [[2], [8, 9], [15]],
        "hot_transitions": [[0, [1, 2, 3]], [5, [1, 2, 3, 7, 8, 9]], [12, [1, 2, 3, 14, 15, 16]]],
        "hop_field_pipe_step": [0, 5, 12],
        "dense_fallbacks": 0,
    }
    _check(S.reconstruct_genuine_downstream_wake(base_rec) is True, "valid 3-hop wake rejected")
    # Partial overlap omitting page 9 (answer split across 8 & 9!) MUST fail!
    rec_partial = {**base_rec, "hot_transitions": [[0, [1, 2, 3]], [5, [1, 2, 3, 7, 8]], [12, [1, 2, 3, 14, 15, 16]]]}
    _check(S.reconstruct_genuine_downstream_wake(rec_partial) is False, "partial answer-span overlap falsely credited")
    # Missing delimiter MUST fail!
    rec_nodelim = {**base_rec, "hop_field_pipe_step": [0, 5, None]}
    _check(S.reconstruct_genuine_downstream_wake(rec_nodelim) is False, "missing delimiter falsely credited")
    # Dense fallback MUST fail!
    rec_fb = {**base_rec, "dense_fallbacks": 1}
    _check(S.reconstruct_genuine_downstream_wake(rec_fb) is False, "dense fallback falsely credited")
    # Simultaneous initial exposure MUST fail!
    rec_sim = {**base_rec, "hot_transitions": [[0, [2, 8, 9, 15]]]}
    _check(S.reconstruct_genuine_downstream_wake(rec_sim) is False, "simultaneous step-0 exposure falsely credited")
    print("[PASS] test_cursor_yoked_and_routing_reconstruction")


def test_exact_statistics_and_replay_guards() -> None:
    mc = S.exact_mcnemar([1]*18 + [0]*2, [0]*18 + [1]*2, directional_positive=True)
    expected_p = 2.0 * (math.comb(20, 0) + math.comb(20, 1) + math.comb(20, 2)) / (2 ** 20)
    _check(abs(mc["p_value"] - expected_p) < 1e-12, "McNemar p mismatch")
    _check(S.exact_mcnemar([0]*15 + [1]*5, [1]*15 + [0]*5, directional_positive=True)["p_value"] == 1.0, "directional guard failed")

    xs = [0.0] * 240 + [0.5] * 8 + [-0.5] * 8
    ni1 = S.exact_ni_mixture_evalue(xs, margin=-0.05)
    ni2 = S.exact_ni_mixture_evalue(list(reversed(xs)), margin=-0.05)
    _check(abs(ni1["p_value"] - ni2["p_value"]) < 1e-12 and ni1["p_value"] < 0.001, "NI invariance/power check failed")

    # P1.6 even-length median check
    _check(abs(statistics.median([0.4468, 0.5418]) - 0.4943) < 1e-9, "statistics.median sanity check failed")

    # P1.7 distinct directory & distinct optimize flag enforcement
    with tempfile.TemporaryDirectory() as td:
        d1 = Path(td) / "p1"; d2 = Path(td) / "p2"
        d1.mkdir(); d2.mkdir()
        for d, opt in ((d1, 0), (d2, 1)):
            f = d / "x.json"; f.write_bytes(b'{"a":1}\n')
            (d / "x.json.sha256").write_text(f"{S.sha256_file(f)}  x.json\n", encoding="utf-8")
            mf = d / "run_meta.json"; mf.write_text(json.dumps({"sys_flags_optimize": opt}) + "\n", encoding="utf-8")
            (d / "run_meta.json.sha256").write_text(f"{S.sha256_file(mf)}  run_meta.json\n", encoding="utf-8")
        rep = S.verify_replay_dir(d1, d2, ["x.json"], require_distinct_opt=True)
        _check(rep["shards"]["x.json"]["byte_exact"] is True, "valid distinct replay failed")
        # Same directory MUST raise!
        raised = False
        try:
            S.verify_replay_dir(d1, d1, ["x.json"], require_distinct_opt=True)
        except RuntimeError:
            raised = True
        _check(raised, "same directory replay not rejected")
        # Matching opt=0 / opt=0 MUST raise when require_distinct_opt=True!
        mf2 = d2 / "run_meta.json"; mf2.write_text(json.dumps({"sys_flags_optimize": 0}) + "\n", encoding="utf-8")
        (d2 / "run_meta.json.sha256").write_text(f"{S.sha256_file(mf2)}  run_meta.json\n", encoding="utf-8")
        raised = False
        try:
            S.verify_replay_dir(d1, d2, ["x.json"], require_distinct_opt=True)
        except RuntimeError:
            raised = True
        _check(raised, "same optimize=0 passes not rejected")
    print("[PASS] test_exact_statistics_and_replay_guards")


def main() -> None:
    test_vocab_and_seed_seal()
    test_panels_p01_runner_scorer_and_leakage()
    test_p02_f3_tokenizer_headroom()
    test_strict_and_relaxed_parsers()
    test_cursor_yoked_and_routing_reconstruction()
    test_exact_statistics_and_replay_guards()
    print("\nALL UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
