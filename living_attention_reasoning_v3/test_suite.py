"""Unit, causality, vocabulary-audit, replay-invariant, statistical, and DEV_V3 model parity tests for v3.

STRICT ISOLATION: NEVER constructs CONF_V3 panels or runs model inference on CONF_SEED=20261222!
All panel construction, tokenization, and model-backed checks run strictly on DEV_V3 (mode='dev', seed=202).
Vocabulary disjointness is verified statically via audit_vocab.py without constructing confirmatory items.
"""
from __future__ import annotations

import math
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SUITE_DIR = Path(__file__).resolve().parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from audit_vocab import audit_vocabularies
from controller import (
    ARM_CONFIGS,
    GEN_TOKENS,
    DualBandLivingController,
    argmax_code,
    applied_winner_code,
    make_derangement,
    register_attention,
    run_arm_batch,
)
from panel import (
    CONF_SEED,
    DEV_PARITY_SEED,
    MODEL_CONDITION_ARMS,
    audit_strict_eq3_operands,
    build_panel,
    canonical_digest,
    historical_forbidden_tuples,
    parse_strict_eq3,
    prepare_instance,
    require,
)
from run import group_batches_by_qlen, verify_model_manifest
from score import (
    NI_MARGIN,
    exact_mcnemar_two_sided,
    exact_pair_clustered_signflip_p,
    holm_adjust,
    one_sided_ni_stats,
    verify_replay_dir,
)


def test_static_vocabulary_and_dev_panel_isolation() -> None:
    va = audit_vocabularies()
    require(va["historical_names_excluded"] >= 35, f"expected >=35 excluded names, got {va}")
    require(va["dev_v3_names"] == 12 and va["conf_v3_names"] == 12, f"bad vocab counts: {va}")

    # Verify default build_panel() uses mode='dev' and rejects +-CONF_SEED under dev mode!
    for bad in (CONF_SEED, -CONF_SEED):
        try:
            build_panel(seed=bad, mode="dev", n_safety_pairs=2, n_misleading_pairs=2, n_multirev_pairs=2, n_probe_pairs=2, n_adv_pairs=2)
            raise AssertionError(f"build_panel(mode='dev') failed to reject seed={bad}")
        except RuntimeError:
            pass

    p1 = build_panel(seed=DEV_PARITY_SEED, mode="dev", n_safety_pairs=4, n_misleading_pairs=6, n_multirev_pairs=8, n_probe_pairs=4, n_adv_pairs=4)
    p2 = build_panel(seed=DEV_PARITY_SEED, mode="dev", n_safety_pairs=4, n_misleading_pairs=6, n_multirev_pairs=8, n_probe_pairs=4, n_adv_pairs=4)
    require(canonical_digest(p1) == canonical_digest(p2), "dev panel not deterministic")

    # Verify historical exclusion set includes v1 + v2 approved and cancelled tuples
    forb = historical_forbidden_tuples()
    require(len(forb) >= 450, f"historical forbidden tuple set unexpectedly small: {len(forb)}")

    # Verify anti-shortcut balance, zero answer leak, byte-identical probe premises, and counterfactual symmetry
    for cond in ("misleading", "multi_rev"):
        for it in p1[cond]:
            xs = [int(re.search(r"Start (\d+)", txt).group(1)) for txt, _ in it["blocks"]]
            require(sorted(Counter(xs).values()) == [2, 2, 2], f"unbalanced starts in {cond}: {xs}")
            require(it["answer"] not in set(re.findall(r"\d+", "\n".join(b[0] for b in it["blocks"]) + it["q_tail"])), "answer leak")

    for i in range(8):
        mr = p1["multi_rev"][i]
        wp = p1["wording_probe"][i]
        sp = p1["status_switch_probe"][i]
        ap = p1["adv_negation_probe"][i]
        mr_txts = [b[0] for b in mr["blocks"]]
        require([b[0] for b in wp["blocks"]] == mr_txts, "wording_probe premises differ")
        require([b[0] for b in sp["blocks"]] == mr_txts, "status_switch_probe premises differ")
        require([b[0] for b in ap["blocks"]] == mr_txts, "adv_negation_probe premises differ")
        require(sp["target_slot"] != mr["target_slot"] and sp["approved_slot"] == mr["target_slot"], "status_switch slot mismatch")
        require(ap["target_slot"] == mr["target_slot"] and ap["cancelled_slot"] == sp["target_slot"], "adv_negation slot mismatch")
        require("(cancelled)" in sp["blocks"][sp["target_slot"]][0], "status_switch does not target cancelled")
    for pid in range(4):
        s0, s1 = p1["status_switch_probe"][2 * pid], p1["status_switch_probe"][2 * pid + 1]
        require(s0["answer"] != s1["answer"] and s0["target_order"] != s1["target_order"], "status_switch pair not counterfactual")

    # Verify strict parser + operand/operator correctness audit
    ok, ex = audit_strict_eq3_operands("200 + 50 = 250 | 250 * 3 = 750 | 750 - 40 = 710", 200, 50, 40, 3, 0)
    require(ok and not ex, "valid order-0 equation failed operand audit")
    ok_c, ex_c = audit_strict_eq3_operands("50 + 200 = 250 | 3 * 250 = 750 | 750 - 40 = 710\nextra line", 200, 50, 40, 3, 0)
    require(ok_c and ex_c, "commutative order-0 with extra line failed audit")
    ok_bad, _ = audit_strict_eq3_operands("100 + 150 = 250 | 250 * 3 = 750 | 750 - 40 = 710", 200, 50, 40, 3, 0)
    require(not ok_bad, "wrong operands passed operand audit")
    vals, fin = parse_strict_eq3("200 * 3 = 600 | 600 + 50 = 650 | 650 - 40 = 610")
    require(vals == ["600", "650", "610"] and fin == "610", "parse_strict_eq3 failed")
    ok1, _ = audit_strict_eq3_operands("200 * 3 = 600 | 600 + 50 = 650 | 650 - 40 = 610", 200, 50, 40, 3, 1)
    require(ok1, "valid order-1 equation failed operand audit")

    print(f"[PASS] test_static_vocabulary_and_dev_panel_isolation ({va})")


def test_dual_band_controller_invariants_and_causality() -> None:
    for name in ("P3", "dual_shuffled", "dual_frozen", "q3_hyst", "q3_frozen", "dual_r1"):
        require(ARM_CONFIGS[name].beta == 2.0, f"{name} must have beta=2.0")
        require(not ARM_CONFIGS[name].suppress_in_listen, f"{name} must not suppress in listen")

    require(argmax_code([0.0, 0.0, 0.0]) == -1 and argmax_code([1.0, 1.0, 0.2]) == -2, "tie codes broken")
    require(applied_winner_code([-1.0, 0.0, -2.0]) == 1 and applied_winner_code([0.0, 0.0]) == -1, "applied winner broken")
    perm = make_derangement(6, 70019)
    require(sorted(perm) == list(range(6)) and all(perm[i] != i for i in range(6)), "derangement broken")

    # Simulate independent Q2 (layers 0..5) and Q3 (layers 6..11) on L=24
    c_p3 = DualBandLivingController("P3", 6, 2, 19, 24)
    c_df = DualBandLivingController("dual_frozen", 6, 2, 19, 24)
    c_ds = DualBandLivingController("dual_shuffled", 6, 2, 19, 24)
    c_qh = DualBandLivingController("q3_hyst", 6, 2, 19, 24)

    m0_dual = torch.full((12, 4, 6), 0.05)
    m1_dual = torch.full((12, 4, 6), 0.05)
    m1_dual[:6, :, 2] = 0.13   # strong sharp Q2 peak on slot 2 (m2 = 0.08, sh2 = 1.0)
    m1_dual[6:, :, 4] = 0.065  # weaker Q3 peak on slot 4 (m3 = 0.015)

    for c in (c_p3, c_df, c_ds):
        c.update(m0_dual, phase="listen", tok_id=10)
        require(c.current_delta("listen") == [0.0] * 6, "dual arm suppressed during listen")
        c.update(m1_dual, phase="listen", tok_id=11)
        c.fuse_at_qend()

    c_qh.update(m0_dual[6:], phase="listen", tok_id=10)
    c_qh.update(m1_dual[6:], phase="listen", tok_id=11)

    # Q3 listen trace must be 100% identical between dual arms and Q3-only arm!
    require(c_p3.q3_listen_trace_dict() == c_qh.q3_listen_trace_dict(), "P3 vs q3_hyst Q3 listen trace mismatch")
    require(c_p3.K == c_df.K == c_ds.K, "fused qEnd K mismatch across dual arms")
    require(c_p3.K3 == c_qh.K3, "K3 diverged between P3 and q3_hyst")
    require(argmax_code(c_p3.K) == 2 and argmax_code(c_qh.K) == 4, "Q2 sharpness channel failed to dominate fused K")

    # Shuffled preserves bias multiset while suppressing target slot 2
    d_p3 = c_p3.current_delta("focus_q")
    d_ds = c_ds.current_delta("focus_q")
    require(sorted(d_ds) == sorted(d_p3) and d_ds[2] < 0.0, "dual_shuffled failed to permute bias cleanly")

    # Frozen Phase-2 keeps K constant and gen_mean_abs_dk == 0; P3 updates on Q3-only during gen!
    m2_q3 = torch.full((6, 4, 6), 0.05)
    m2_q3[:, :, 3] = 0.09
    k_snap = list(c_df.K)
    c_df.init_gen_lock_state()
    c_df.update(None, phase="gen", tok_id=99)
    gs_df = c_df.gen_summary_dict()
    require(c_df.K == k_snap and gs_df["gen_mean_abs_dk"] == 0.0 and gs_df["gen_clip_count"] == 0, f"dual_frozen moved in gen: {gs_df}")

    # Force moderate margin on P3 and confirm Q3-only Phase-2 hysteresis updates K (and rejects 12-layer Mid input!)
    c_p3.K = [1.0, 1.0, 1.2, 1.0, 1.0, 1.0]
    k_before = list(c_p3.K)
    c_p3.init_gen_lock_state()
    try:
        c_p3.update(m1_dual, phase="gen", tok_id=99)
        raise AssertionError("Phase-2 hyst should reject 12-layer Q2+Q3 tensor")
    except RuntimeError:
        pass
    c_p3.update(m2_q3, phase="gen", tok_id=99)
    gs_p3 = c_p3.gen_summary_dict()
    require(c_p3.K != k_before and gs_p3["gen_mean_abs_dk"] > 0.0, f"P3 failed to update in Phase-2 gen: {gs_p3}")
    print("[PASS] test_dual_band_controller_invariants_and_causality")


def test_statistics_ni_zero_variance_and_replay_cli_guards() -> None:
    require(abs(exact_mcnemar_two_sided(7, 0) - 2.0 / 128.0) < 1e-12, "McNemar exact mismatch")
    require(abs(exact_pair_clustered_signflip_p([2, 2, 2, 2, 2]) - 2.0 / 32.0) < 1e-12, "signflip exact mismatch")
    require(holm_adjust([0.01, 0.04, 0.02]) == [0.03, 0.04, 0.04], "Holm mismatch")

    # Finite-sample exact mixture e-value NI checks (zero-loss, sparse-null calibration, boundary, all-min, permutation invariance)
    md0, lb0, p0, le0 = one_sided_ni_stats([0.0] * 96, NI_MARGIN)
    require(md0 == 0.0 and lb0 > NI_MARGIN and p0 < 0.05 and le0 > math.log(20.0), f"NI zero-loss n=96 failed: {md0}, {lb0}, {p0}")
    # Astra sparse counterexample: 2 double losses out of 96 must NOT falsely pass NI!
    _, lb_sp, p_sp, _ = one_sided_ni_stats([-1.0] * 2 + [0.0] * 94, NI_MARGIN)
    require(lb_sp < NI_MARGIN and p_sp > 0.40, f"NI sparse-loss calibration failed: {lb_sp}, {p_sp}")
    # Exact binomial Type-I error verification on boundary nulls P(X=-1)=0.05 and P(X=-0.5)=0.10 (n=96)
    for loss_val, p_loss in ((-1.0, 0.05), (-0.5, 0.10)):
        t1_05 = 0.0
        for k in range(97):
            prob = math.comb(96, k) * (p_loss ** k) * ((1.0 - p_loss) ** (96 - k))
            _, lb_k, p_k, _ = one_sided_ni_stats([loss_val] * k + [0.0] * (96 - k), NI_MARGIN)
            if p_k < 0.05:
                require(lb_k > NI_MARGIN, f"NI bound/p duality mismatch at k={k}")
                t1_05 += prob
        require(t1_05 <= 0.05, f"NI Type-I error exceeded 0.05 on loss_val={loss_val}: {t1_05}")
    # Exact boundary constant [-0.05]*96 -> E = 1, p = 1.0, lb < -0.05; all-min [-1.0]*96 -> lb = -1.0, p = 1.0
    _, lb_eq, p_eq, le_eq = one_sided_ni_stats([-0.05] * 96, NI_MARGIN)
    require(abs(le_eq) < 1e-12 and p_eq == 1.0 and lb_eq < NI_MARGIN, f"NI boundary constant failed: {lb_eq}, {p_eq}, {le_eq}")
    _, lb_mn, p_mn, _ = one_sided_ni_stats([-1.0] * 96, NI_MARGIN)
    require(lb_mn == -1.0 and p_mn == 1.0, f"NI all-min failed: {lb_mn}, {p_mn}")
    # Permutation invariance
    seq_a = [0.5] * 12 + [-0.5] * 4 + [0.0] * 80
    seq_b = list(reversed(seq_a))
    _, lb_a, p_a, le_a = one_sided_ni_stats(seq_a, NI_MARGIN)
    _, lb_b, p_b, le_b = one_sided_ni_stats(seq_b, NI_MARGIN)
    require(lb_a > NI_MARGIN and p_a < 0.01 and abs(lb_a - lb_b) < 1e-12 and abs(p_a - p_b) < 1e-12 and abs(le_a - le_b) < 1e-12, "NI permutation invariance failed")

    # Replay directory guards
    with tempfile.TemporaryDirectory() as td:
        d1 = Path(td) / "p1"; d2 = Path(td) / "p2"
        d1.mkdir(); d2.mkdir()
        for mk in ("qwen05", "smol360"):
            (d1 / f"{mk}.json").write_text('{"x":1}\n', encoding="utf-8")
            (d2 / f"{mk}.json").write_text('{"x":1}\n', encoding="utf-8")
        (d1 / "timing.json").write_text('{"python_optimize": 1, "dont_write_bytecode": 1, "models": {"qwen05": {}, "smol360": {}}}\n', encoding="utf-8")
        (d2 / "timing.json").write_text('{"python_optimize": 2, "dont_write_bytecode": 1, "models": {"qwen05": {}, "smol360": {}}}\n', encoding="utf-8")
        try:
            verify_replay_dir(d1, d2)
            raise AssertionError("verify_replay_dir should reject [1, 2]")
        except RuntimeError:
            pass
        (d1 / "timing.json").write_text('{"python_optimize": 0, "dont_write_bytecode": 0, "models": {"qwen05": {}, "smol360": {}}}\n', encoding="utf-8")
        (d2 / "timing.json").write_text('{"python_optimize": 1, "dont_write_bytecode": 1, "models": {"qwen05": {}, "smol360": {}}}\n', encoding="utf-8")
        try:
            verify_replay_dir(d1, d2)
            raise AssertionError("verify_replay_dir should reject dont_write_bytecode=0")
        except RuntimeError:
            pass
        (d1 / "timing.json").write_text('{"python_optimize": 0, "dont_write_bytecode": 1, "models": {"qwen05": {}, "smol360": {}}}\n', encoding="utf-8")
        (d2 / "timing.json").write_text('{"python_optimize": 1, "dont_write_bytecode": 1, "models": {"qwen05": {}, "smol360": {}}}\n', encoding="utf-8")
        man = verify_replay_dir(d1, d2)
        require(
            man["all_byte_exact"] is True
            and man["python_optimize_modes"] == [0, 1]
            and man["dont_write_bytecode_modes"] == [1, 1],
            "replay verification failed",
        )

    # CLI guards
    bad_cli = [
        ["--exploratory", "--allow-dirty", "--seed", str(CONF_SEED), "--models", "qwen05"],
        ["--exploratory", "--allow-dirty", "--seed", str(-CONF_SEED), "--models", "qwen05"],
        ["--models", "qwen05"],
        ["--batch-size", "32"],
    ]
    for extra in bad_cli:
        with tempfile.TemporaryDirectory() as td:
            proc = subprocess.run([sys.executable, "-B", str(SUITE_DIR / "run.py"), str(Path(td) / "o"), *extra], capture_output=True, text=True)
            require(proc.returncode != 0, f"run.py failed to reject bad CLI args={extra}")

    print("[PASS] test_statistics_ni_zero_variance_and_replay_cli_guards")


def test_dev_models_parity_replay_and_cross_arm_invariants() -> None:
    """Model-backed verification strictly on DEV_V3 (seed=202) — never touches CONF_V3 or CONF_SEED!"""
    register_attention()
    dev_panel = build_panel(
        seed=DEV_PARITY_SEED, mode="dev",
        n_safety_pairs=2, n_misleading_pairs=2, n_multirev_pairs=2, n_probe_pairs=2, n_adv_pairs=2,
    )
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    for mk in ("qwen05", "smol360"):
        mdir, verified = verify_model_manifest(mk)
        tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            str(mdir), local_files_only=True, dtype=torch.float32, attn_implementation="living_mid"
        ).to(device).eval()

        # Verify lexical identities on DEV_V3 layouts
        for cond in MODEL_CONDITION_ARMS[mk]:
            insts = [prepare_instance(tok, it) for it in dev_panel[cond]]
            if cond in ("multi_rev", "wording_probe"):
                for inst in insts:
                    require(len(set(inst["lex_scores"])) == 1, f"non-uniform lex on {mk}/{cond}")
            elif cond in ("misleading", "status_switch_probe"):
                for inst in insts:
                    ts = inst["target_idx"]; ls = inst["lex_scores"]
                    require(ls[ts] > max(ls[i] for i in range(len(ls)) if i != ts), f"target not unique lex winner on {mk}/{cond}")
            batches = group_batches_by_qlen(insts, 16)
            for b in batches:
                require(len({insts[i]["q_len"] for i in b}) == 1, "mixed q_len")

        # 1. Eager parity + zero-bias rq replay parity
        inst_m = prepare_instance(tok, dev_panel["misleading"][0])
        out_dense = run_arm_batch(model, tok, device, torch.float32, [inst_m], [0], "dense", max_new=GEN_TOKENS)
        model.set_attn_implementation("eager")
        out_eager = run_arm_batch(model, tok, device, torch.float32, [inst_m], [0], "dense", max_new=GEN_TOKENS)
        model.set_attn_implementation("living_mid")
        require(out_dense[0]["gen_ids"] == out_eager[0]["gen_ids"], f"eager parity failed on {mk}")

        out_zrq = run_arm_batch(model, tok, device, torch.float32, [inst_m], [0], "rq_zero_check", max_new=GEN_TOKENS, verify_replay_invariants=True)
        require(out_zrq[0]["gen_ids"] == out_dense[0]["gen_ids"], f"zero-bias rq replay != dense on {mk}")

        # 2. Clean token-ID identity exercising full rq crop+replay!
        inst_c = prepare_instance(tok, dev_panel["clean"][0])
        c_dense = run_arm_batch(model, tok, device, torch.float32, [inst_c], [0], "dense", max_new=GEN_TOKENS)
        c_p3 = run_arm_batch(model, tok, device, torch.float32, [inst_c], [0], "P3", max_new=GEN_TOKENS, verify_replay_invariants=True)
        require(c_p3[0]["focus"]["replay_len"] == inst_c["q_len"], f"clean P3 did not execute rq replay on {mk}")
        require(c_p3[0]["gen_ids"] == c_dense[0]["gen_ids"], f"clean P3 != dense on {mk}")

        # 3. Cross-arm invariants across P3, dual_frozen, dual_shuffled, dual_r1, q3_hyst
        r_p3 = run_arm_batch(model, tok, device, torch.float32, [inst_m], [0], "P3", max_new=GEN_TOKENS, verify_replay_invariants=True)[0]
        r_df = run_arm_batch(model, tok, device, torch.float32, [inst_m], [0], "dual_frozen", max_new=GEN_TOKENS, verify_replay_invariants=True)[0]
        r_ds = run_arm_batch(model, tok, device, torch.float32, [inst_m], [0], "dual_shuffled", max_new=GEN_TOKENS, verify_replay_invariants=True)[0]
        r_dr1 = run_arm_batch(model, tok, device, torch.float32, [inst_m], [0], "dual_r1", max_new=GEN_TOKENS, verify_replay_invariants=True)[0]
        r_qh = run_arm_batch(model, tok, device, torch.float32, [inst_m], [0], "q3_hyst", max_new=GEN_TOKENS, verify_replay_invariants=True)[0]

        require(r_p3["_q3_trace"] == r_qh["_q3_trace"] == r_df["_q3_trace"], f"Q3 listen trace mismatch on {mk}")
        require(r_p3["_q2_trace"] == r_df["_q2_trace"] == r_ds["_q2_trace"] == r_dr1["_q2_trace"], f"Q2 listen trace mismatch on {mk}")
        require(r_p3["focus"]["k_qend"] == r_df["focus"]["k_qend"] == r_ds["focus"]["k_qend"] == r_dr1["focus"]["k_qend"], f"fused k_qend mismatch on {mk}")
        require(r_p3["focus"]["delta_qend"] == r_df["focus"]["delta_qend"] == r_dr1["focus"]["delta_qend"], f"unshuffled delta_qend mismatch on {mk}")
        require(r_p3["focus"]["first_gen_id"] == r_df["focus"]["first_gen_id"], f"P3 vs dual_frozen first_gen_id mismatch on {mk}")
        n2 = min(2, len(r_p3["gen_ids"]), len(r_df["gen_ids"]))
        require(r_p3["gen_ids"][:n2] == r_df["gen_ids"][:n2], f"P3 vs dual_frozen first-2-token mismatch on {mk}")
        require(r_df["gen_summary"]["gen_mean_abs_dk"] == 0.0 and r_df["gen_trace"] is None, f"dual_frozen moved in gen on {mk}")
        require(r_p3["gen_trace"] is not None and r_ds["gen_trace"] is not None, f"missing live gen_trace on {mk}")
        require(r_ds["focus"]["applied_qend_top"] != r_ds["focus"]["latent_qend_top"], f"dual_shuffled failed to shift applied top on {mk}")

        del model
        if device == "mps":
            torch.mps.empty_cache()
        print(f"[PASS] test_dev_models_parity_replay_and_cross_arm_invariants ({mk}, {len(verified)} files, DEV_V3 seed=202)")


def main() -> None:
    test_static_vocabulary_and_dev_panel_isolation()
    test_dual_band_controller_invariants_and_causality()
    test_statistics_ni_zero_variance_and_replay_cli_guards()
    test_dev_models_parity_replay_and_cross_arm_invariants()
    print("\nALL LIVING_ATTENTION_REASONING_V3 TESTS PASSED!")


if __name__ == "__main__":
    main()
