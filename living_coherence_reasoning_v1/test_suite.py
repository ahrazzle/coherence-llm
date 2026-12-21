"""Comprehensive model-free unit & regression tests for Living Coherence Reasoning Suite v1.

Uses explicit _check() assertions that ALWAYS execute even under `python -B -O`!
Tests:
  1. Vocabulary, wording-template symmetry, excluded-paraphrase, and reserved-seed (+/-20261224) seal.
  2. Symmetric unambiguous-answer 6-tuple sampling (zero final-answer collisions across all 6 blocks
     in both orders, zero prompt leakage, zero overlap between CONF and BOTH historical + live DEV tuples).
  3. Exact runner-vs-scorer panel digest invariance for arith_primary, wording, competition_probe, and prose.
  4. Tokenizer EOS headroom (<= 44 tokens under ARITH_MAX_NEW_TOKENS = 48) + exact token-slice vs string
     reconstruction equivalence on DEV + handoff token ID 198 suffix check.
  5. Strict parser & mutually exclusive 7-category failure taxonomy (`correct`, `token_limit_trunc`,
     `early_eos`, `wrong_op_order`, `wrong_operand`, `arith_err`, `malformed`).
  6. Pure-Python controller kernels (`hill_gate`, `norm100`, `compute_unicity_fusion`,
     `delta_of_coupling` effective floor `-6.08144`, `gen_update_u_candidate` vs `gen_update_frontier_hyst`,
     `make_yoked_random_union` partial final-page matching).
  7. Exact statistics (`exact_bounded_mean_mixture_evalue` at both m=0.0 superiority and m=-0.05 NI,
     permutation invariance, exact algebraic paired decomposition, Holm-Bonferroni, distinct -B vs -B -O replay).
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

from . import audit_vocab as AV
from . import engine as E
from . import panel as P
from . import score as S


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_vocab_wording_and_seed_seal() -> None:
    res = AV.audit_vocabularies()
    _check(res["reserved_conf_seed"] == P.CONF_SEED, "reserved_conf_seed mismatch")
    _check(res["conf_pool_sizes"]["cases_projects"] >= 32, "cases_projects < 32")
    _check(res["conf_pool_sizes"]["audit_codes"] >= 64, "audit_codes < 64")
    _check(res["conf_prose_fillers"] >= 32, "prose_fillers < 32")
    _check(res["sealed_wording_templates"] == 8, "expected 8 sealed wording templates")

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

    raised = False
    try:
        P.build_arith_panel("conf", P.CONF_SEED, n_override=16)
    except ValueError:
        raised = True
    _check(raised, "conf mode failed to reject n_override")
    print("[PASS] test_vocab_wording_and_seed_seal")


def test_panels_symmetry_disjointness_and_digests() -> None:
    # Build CONF panels & verify exact digest determinism and locked sizes
    conf_a = P.build_arith_panel("conf", P.CONF_SEED)
    conf_a2 = P.build_arith_panel("conf", P.CONF_SEED)
    _check(conf_a["panel_sha256"] == conf_a2["panel_sha256"], "CONF arith panel digest non-deterministic")
    _check(len(conf_a["conditions"]["adv_negation"]) == 384 * 2, "adv_negation count != 768")
    _check(len(conf_a["conditions"]["status_switch"]) == 384 * 2, "status_switch count != 768")
    _check(len(conf_a["conditions"]["multi_rev"]) == 512 * 2, "multi_rev count != 1024")
    _check(len(conf_a["conditions"]["misleading"]) == 512 * 2, "misleading count != 1024")
    _check(len(conf_a["conditions"]["long_clean"]) == 192 * 2, "long_clean count != 384")
    _check(len(conf_a["conditions"]["long_clutter"]) == 224 * 2, "long_clutter count != 448")
    _check(len(conf_a["conditions"]["neutral_pad"]) == 192 * 2, "neutral_pad count != 384")
    _check(len(conf_a["conditions"]["clean"]) == 64 * 2, "clean count != 128")

    # Verify symmetric unambiguous final answers across ALL 6 blocks in adv_negation & status_switch!
    for it in conf_a["conditions"]["adv_negation"]:
        bs = it["block_specs"]
        _check(len(bs) == 6, "expected 6 block_specs")
        s3s = [s[6] for s in bs]
        _check(len(set(s3s)) == 6, f"duplicate final answers among 6 blocks in world {it['world_id']}: {s3s}")

    # Verify shared worlds 0..383 between adv_negation and status_switch have identical documents & flipped targets
    for i in range(384 * 2):
        an = conf_a["conditions"]["adv_negation"][i]
        ss = conf_a["conditions"]["status_switch"][i]
        _check(an["world_id"] == ss["world_id"] and an["order"] == ss["order"], "adv/ss world alignment mismatch")
        _check(an["blocks"] == ss["blocks"], "adv/ss document mismatch")
        _check(an["tgt"] == ss["can"] and an["can"] == ss["tgt"], "adv/ss target/can swap mismatch")
        _check(an["spec"][6] != ss["spec"][6], "adv/ss final answers collided")

    # Verify zero tuple overlap across CONF panels vs BOTH historical exclusions (including all scratch 3-op subsequences!) AND live DEV panels!
    excl = json.loads((P.SUITE_DIR / "historical_exclusions.json").read_text(encoding="utf-8"))
    hist_t = {tuple(int(v) for v in t) for t in excl["excluded_arith_tuples"]}
    scratch_t = {tuple(int(v) for v in t) for t in excl.get("excluded_scratch_3op_subsequences", [])}
    _check(len(scratch_t) >= 135, f"P0.1 regression: expected >=135 scratch 3-op subsequences, got {len(scratch_t)}")
    _check((28, 7, 2, 6) in scratch_t and (28, 7, 2, 6) in hist_t, "P0.1 regression: (28, 7, 2, 6) missing from exclusions!")
    _check(scratch_t.issubset(hist_t), "P0.1 regression: scratch 3-op subsequences not subset of excluded_arith_tuples!")
    dev_t = (
        P.harvest_arith_tuples(P.build_arith_panel("dev", P.DEV_PARITY_SEED, n_override=64))
        | P.harvest_arith_tuples(P.build_wording_panel("dev", P.DEV_PARITY_SEED, n_worlds=16))
        | P.harvest_arith_tuples(P.build_competition_probe_panel("dev", P.DEV_PARITY_SEED, n_worlds=16))
    )
    conf_w = P.build_wording_panel("conf", P.CONF_SEED)
    conf_cp = P.build_competition_probe_panel("conf", P.CONF_SEED)
    conf_t = P.harvest_arith_tuples(conf_a) | P.harvest_arith_tuples(conf_w) | P.harvest_arith_tuples(conf_cp)
    _check(conf_t.isdisjoint(hist_t), f"CONF overlapped historical tuples: {sorted(conf_t & hist_t)[:5]}")
    _check(conf_t.isdisjoint(dev_t), f"CONF overlapped live DEV tuples: {sorted(conf_t & dev_t)[:5]}")

    # P1.1 regression: verify S_6-exchangeable 6-tuple sampler has all 12 distinct answers & zero operand-answer overlap!
    for it in conf_a["conditions"]["adv_negation"][:64]:
        bs = it["block_specs"]
        t_ops = {int(v) for s in bs for v in s[:4]}
        t_ans = {P._eval_arith(s[0], s[1], s[2], s[3], o)[2] for s in bs for o in (0, 1)}
        _check(len(t_ans) == 12, f"P1.1 regression: expected 12 distinct answers across both orders, got {len(t_ans)}")
        _check(t_ops.isdisjoint(t_ans), f"P1.1 regression: operand-answer overlap {t_ops & t_ans}")

    # Verify wording panel paired opposite-direction invariance (48 worlds x 4 variants = 192 items)
    _check(len(conf_w["items"]) == 48 * 4, f"wording count != 192, got {len(conf_w['items'])}")
    by_wo = {}
    for it in conf_w["items"]:
        by_wo.setdefault((it["world_id"], it["order"]), {})[it["direction"]] = it
    for (wi, o), pair in by_wo.items():
        _check(pair["approved"]["blocks"] == pair["cancelled"]["blocks"], f"wording blocks differ w={wi} o={o}")
        _check(pair["approved"]["tgt"] == pair["cancelled"]["can"], f"wording tgt/can mismatch w={wi} o={o}")
        _check(pair["approved"]["wording_family"] == pair["cancelled"]["wording_family"], "wording family mismatch")
        _check(pair["approved"]["clause_order"] == pair["cancelled"]["clause_order"], "clause order mismatch")

    # Verify competition probe holds target slot, operands, and question fixed across k_match in {1,2,3,6}
    for qmode in ("valid_only", "adv_negation"):
        for i in range(32 * 2):
            r1 = conf_cp["by_qmode"][qmode]["1"][i]
            for k_str in ("2", "3", "6"):
                rk = conf_cp["by_qmode"][qmode][k_str][i]
                _check(r1["tgt"] == rk["tgt"] and r1["spec"] == rk["spec"] and r1["question"] == rk["question"], "comp probe invariant broke")
                cnt_match = sum(1 for b in rk["blocks"] if f"Case {rk['tname']} " in b)
                _check(cnt_match == int(k_str), f"comp probe {qmode} k={k_str} got {cnt_match} name matches")

    # Verify prose panel leakage audit & determinism
    conf_p = P.build_prose_panel("conf", P.CONF_SEED)
    _check(conf_p["panel_sha256"] == P.build_prose_panel("conf", P.CONF_SEED)["panel_sha256"], "prose digest mismatch")
    for hname, rate in conf_p["leakage_audit"]["rates"].items():
        _check(rate <= 0.35, f"CONF prose leakage heuristic {hname}={rate} > 0.35")
    print(f"[PASS] test_panels_symmetry_disjointness_and_digests (CONF prose leak={conf_p['leakage_audit']['rates']})")


def test_tokenizer_headroom_and_slicing() -> None:
    qdir = P.SUITE_DIR.parent / ".local" / "donors" / "qwen"
    if not qdir.exists():
        print("[SKIP] test_tokenizer_headroom_and_slicing (local qwen tokenizer not present)")
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(qdir), local_files_only=True)
    conf_a = P.build_arith_panel("conf", P.CONF_SEED)
    max_len = 0
    for cname, rows in conf_a["conditions"].items():
        for it in rows:
            txt = P.canonical_arith_target_text(it)
            _check(P.parse_arith_strict(txt, it), f"canonical target failed strict parser in {cname}")
            max_len = max(max_len, len(tok.encode(txt, add_special_tokens=False)))
    _check(max_len + 4 <= P.ARITH_MAX_NEW_TOKENS, f"max canonical len={max_len} leaves <4 EOS headroom")

    # Verify handoff token ID 198 & exact token-slice vs string reconstruction on DEV
    dev_an = P.build_arith_panel("dev", P.DEV_PARITY_SEED, n_override=8)["conditions"]["adv_negation"]
    for it in dev_an:
        ins = E.prepare_instance(tok, it["blocks"], it["question"], P.SYS_ARITH, P.DEMO_ARITH)
        _check(ins["handoff_token_id"] == 198, f"unexpected handoff_token_id={ins['handoff_token_id']}")
        _check(ins["handoff_suffix_ids"] == E.CONTROLLER_CONSTANTS["handoff_suffix_ids"], "handoff suffix mismatch")
        for bi in range(len(it["blocks"])):
            cids, _ = E.compact_token_ids(ins, {bi})
            sins = E.prepare_instance(tok, [it["blocks"][bi]], it["question"], P.SYS_ARITH, P.DEMO_ARITH)
            _check(cids == sins["ids"], f"token-slice vs string mismatch for block {bi}")
    print(f"[PASS] test_tokenizer_headroom_and_slicing (max_canonical_toks={max_len}, cap={P.ARITH_MAX_NEW_TOKENS})")


def test_parsers_and_failure_taxonomy() -> None:
    it0 = {"spec": [30, 10, 3, 15, 40, 120, 105, 0]}
    _check(P.classify_arith_outcome("30 + 10 = 40 | 40 * 3 = 120 | 120 - 15 = 105", True, it0) == "correct", "correct failed")
    _check(P.classify_arith_outcome("30 + 10 = 40 | 40 * 3 = 120 | 120 - 15 = 105", False, it0) == "token_limit_trunc", "trunc failed")
    _check(P.classify_arith_outcome("30 + 10 = 40 | 40 * 3 = 120", True, it0) == "early_eos", "early_eos failed")
    _check(P.classify_arith_outcome("30 + 10 = 40 | 40 *", True, it0) == "early_eos", "partial pipe early_eos failed")
    _check(P.classify_arith_outcome("30 + 10 = 40, then 40 * 3 = 120, then 120 - 15 = 105", True, it0) == "malformed", "P2.2 regression: alt-format classified as early_eos")
    _check(P.classify_arith_outcome("The final answer is 105.", True, it0) == "malformed", "P2.2 regression: prose classified as early_eos")
    _check(P.classify_arith_outcome("", True, it0) == "early_eos", "empty early_eos failed")
    _check(P.classify_arith_outcome("30 * 3 = 90 | 90 + 10 = 100 | 100 - 15 = 85", True, it0) == "wrong_op_order", "wrong_op_order failed")
    _check(P.classify_arith_outcome("25 + 10 = 35 | 35 * 3 = 105 | 105 - 15 = 90", True, it0) == "wrong_operand", "wrong_operand failed")
    _check(P.classify_arith_outcome("30 + 10 = 41 | 41 * 3 = 123 | 123 - 15 = 108", True, it0) == "arith_err", "arith_err failed")
    _check(P.classify_arith_outcome("30 + 10 = 40 | 40 * 3 = 120 | 120 - 15 = 105\nDone.", True, it0) == "malformed", "trailing line not malformed")

    p3 = {"td": "Ainsworth", "tci": "Aberdeen", "tco": "APSE-11"}
    _check(P.parse_prose3_strict("Director: Ainsworth | Port: Aberdeen | Code: APSE-11", p3) == (True, True, True), "prose valid failed")
    _check(P.parse_prose3_strict("Director: Ainsworth | Port: Wrong | Code: APSE-11", p3) == (True, False, False), "prose hop2 failed")
    print("[PASS] test_parsers_and_failure_taxonomy")


def test_controller_kernels_and_yoked_union() -> None:
    # Effective deep floor verification (-6.08144, nonbinding cap_log=8.0)
    ds = E.delta_of_coupling([100.0, 0.0], cap_log=8.0)
    _check(abs(ds[0]) < 1e-12, "max block bias != 0")
    _check(abs(ds[1] - 2.0 * math.log(5.02 / 105.02)) < 1e-12, f"unexpected deep floor: {ds[1]}")
    _check(abs(round(ds[1], 6) - E.CONTROLLER_CONSTANTS["effective_deep_bias_floor"]) < 1e-9, "constant floor mismatch")

    # Hill unicity fusion: high u2 -> K2 dominates; low u2 -> ho3_norm dominates
    k_hi, u_hi, w_hi, _ = E.compute_unicity_fusion([100.0, 0.0], [0.0, 100.0], [1.0, 0.05], [0.01, 0.20], "U")
    _check(u_hi > 0.90 and w_hi > 0.95 and k_hi[0] > k_hi[1], "high unicity failed to trust K2")
    k_lo, u_lo, w_lo, _ = E.compute_unicity_fusion([100.0, 0.0], [0.0, 100.0], [0.50, 0.45], [0.01, 0.20], "U")
    _check(u_lo < 0.15 and w_lo < 0.01 and k_lo[1] > k_lo[0], "low unicity failed to trust H3")

    # Generation update U candidate vs Frontier hysteresis
    nk_u, d_u = E.gen_update_u_candidate([50.0, 40.0], [0.20, 0.01])
    _check(d_u > 0.0 and nk_u[0] > 50.0, "U candidate gen update inactive above threshold")
    nk_z, d_z = E.gen_update_u_candidate([50.0, 40.0], [0.02, 0.01])
    _check(d_z == 0.0 and nk_z == [50.0, 40.0], "U candidate gen update fired below margin_of 0.05 floor")

    # Partial final-page exact token-budget match for yoked random union
    spans = [(100 + i * 64, 100 + (i + 1) * 64) for i in range(38)] + [(100 + 38 * 64, 100 + 38 * 64 + 19)]
    pre_cut = spans[-1][1]
    for tgt_u in ([0, 5, 12, 38], [2, 9, 14, 20]):
        ry = E.make_yoked_random_union(spans, pre_cut, tgt_u, seed=99)
        _check(len(ry) == len(tgt_u), "yoked union page count mismatch")
        t_tok = len(E.build_retained_indices(spans, pre_cut, set(tgt_u)))
        r_tok = len(E.build_retained_indices(spans, pre_cut, set(ry)))
        _check(t_tok == r_tok, f"yoked union token count mismatch: {r_tok} != {t_tok}")
    print("[PASS] test_controller_kernels_and_yoked_union")


def test_exact_statistics_and_replay_guards() -> None:
    # Superiority (m=0.0) & NI (m=-0.05) permutation invariance and exact power
    xs_sup = [0.5] * 60 + [0.0] * 314 + [-0.5] * 10
    r1 = S.exact_bounded_mean_mixture_evalue(xs_sup, margin=0.0)
    r2 = S.exact_bounded_mean_mixture_evalue(list(reversed(xs_sup)), margin=0.0)
    _check(abs(r1["p_value"] - r2["p_value"]) < 1e-12 and r1["p_value"] < 1e-6, "sup e-value invariance/power failed")

    xs_ni = [0.0] * 450 + [0.5] * 32 + [-0.5] * 30
    ni = S.exact_bounded_mean_mixture_evalue(xs_ni, margin=-0.05)
    _check(ni["p_value"] < 0.005 and ni["lcb_95"] > -0.05, f"NI e-value check failed: {ni}")

    # Extreme -1.0 value at m=0.0 must not crash (u=1.0 factor is 0.0 -> dead term omitted, /100 preserved!)
    r_ext = S.exact_bounded_mean_mixture_evalue([1.0] * 40 + [-1.0] * 5, margin=0.0)
    _check(0.0 < r_ext["p_value"] < 1e-4, f"extreme -1.0 at m=0 failed: {r_ext}")

    # Holm-Bonferroni 2-family check
    hb = S.holm_bonferroni({"F1": 0.001, "F2": 0.03})
    _check(abs(hb["F1"] - 0.002) < 1e-12 and abs(hb["F2"] - 0.03) < 1e-12, f"Holm mismatch: {hb}")

    # P1.2 regression: mechanistic_interpretation MUST NEVER say CONFIRMED when family fails guards or Holm!
    fake_f2_pass_comp = {
        "safety_and_causal_guards": {"passed": True},
        "primary_components": {
            "C_gt_U_adv_negation": {"mean_diff": 0.20, "p_value": 0.001},
            "C_gt_U_status_switch": {"mean_diff": 0.30, "p_value": 0.001},
            "F_gt_S_pooled_mixture": {"mean_diff": 0.20, "p_value": 0.03},
        },
    }
    mi_fail = S.classify_f2_mechanistic_interpretation(fake_f2_pass_comp, f2_family_passed=False)
    _check(mi_fail.startswith("UNCONFIRMED_FAMILY_FAILED"), f"P1.2 regression: {mi_fail}")
    mi_ok = S.classify_f2_mechanistic_interpretation(fake_f2_pass_comp, f2_family_passed=True)
    _check(mi_ok.startswith("CONFIRMED_PRIMARY"), f"P1.2 valid pass failed: {mi_ok}")
    fake_f2_bad_guard = {**fake_f2_pass_comp, "safety_and_causal_guards": {"passed": False}}
    _check(S.classify_f2_mechanistic_interpretation(fake_f2_bad_guard, f2_family_passed=False) == "UNCONFIRMED_FAMILY_FAILED_GUARD_BREACH", "P1.2 guard breach failed")

    # Distinct -B vs -B -O replay verification (P2.5: also enforces dont_write_bytecode == 1!)
    with tempfile.TemporaryDirectory() as td:
        d1 = Path(td) / "p1"; d2 = Path(td) / "p2"
        d1.mkdir(); d2.mkdir()
        for d, opt in ((d1, 0), (d2, 1)):
            f = d / "x.json"; f.write_bytes(b'{"a":1}\n')
            (d / "x.json.sha256").write_text(f"{S.sha256_file(f)}  x.json\n", encoding="utf-8")
            mf = d / "run_meta.json"; mf.write_text(json.dumps({"sys_flags_optimize": opt, "sys_flags_dont_write_bytecode": 1}) + "\n", encoding="utf-8")
            (d / "run_meta.json.sha256").write_text(f"{S.sha256_file(mf)}  run_meta.json\n", encoding="utf-8")
        rep = S.verify_replay_dir(d1, d2, ["x.json"], require_distinct_opt=True)
        _check(rep["shards"]["x.json"]["byte_exact"] is True, "valid replay failed")
        raised = False
        try:
            S.verify_replay_dir(d1, d1, ["x.json"], require_distinct_opt=True)
        except RuntimeError:
            raised = True
        _check(raised, "same-dir replay not rejected")
        # P2.5 regression: dont_write_bytecode == 0 MUST fail under require_distinct_opt=True!
        mf2 = d2 / "run_meta.json"; mf2.write_text(json.dumps({"sys_flags_optimize": 1, "sys_flags_dont_write_bytecode": 0}) + "\n", encoding="utf-8")
        (d2 / "run_meta.json.sha256").write_text(f"{S.sha256_file(mf2)}  run_meta.json\n", encoding="utf-8")
        raised = False
        try:
            S.verify_replay_dir(d1, d2, ["x.json"], require_distinct_opt=True)
        except RuntimeError:
            raised = True
        _check(raised, "P2.5 regression: missing -B flag not rejected")
    print("[PASS] test_exact_statistics_and_replay_guards")


def main() -> None:
    test_vocab_wording_and_seed_seal()
    test_panels_symmetry_disjointness_and_digests()
    test_tokenizer_headroom_and_slicing()
    test_parsers_and_failure_taxonomy()
    test_controller_kernels_and_yoked_union()
    test_exact_statistics_and_replay_guards()
    print("\nALL UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
