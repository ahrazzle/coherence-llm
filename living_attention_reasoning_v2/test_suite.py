"""Unit, causality, replay-invariant, statistical, and dev-model parity tests for Living Attention v2.

STRICT ISOLATION: Model-backed tests run ONLY on DEV_PARITY_SEED=202 (never touching CONF_SEED=20261221).
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SUITE_DIR = Path(__file__).resolve().parent
ROOT = SUITE_DIR.parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from controller import (
    ARM_CONFIGS,
    CAP_LOG,
    GEN_TOKENS,
    LivingAttentionV2Controller,
    argmax_code,
    applied_winner_code,
    make_derangement,
    register_attention,
    run_arm_batch,
)
from panel import (
    CONF_CASE_NAMES,
    CONF_NEUTRAL_NOTES,
    CONF_SEED,
    DEV_PARITY_SEED,
    MODEL_CONDITION_ARMS,
    N_MISLEADING_PAIRS,
    N_MULTIREV_PAIRS,
    N_PROBE_PAIRS,
    N_SAFETY_PAIRS,
    N_SMOL_MULTIREV_PAIRS,
    build_panel,
    canonical_digest,
    historical_forbidden_tuples,
    parse_relaxed_final,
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
    one_sided_lower_95,
    score_folder,
    verify_replay_dir,
)


def test_panel_disjointness_antishortcut_and_probes() -> None:
    p1 = build_panel(seed=CONF_SEED)
    p2 = build_panel(seed=CONF_SEED)
    require(canonical_digest(p1) == canonical_digest(p2), "panel generation not deterministic")

    require(len(p1["clean"]) == 2 * N_SAFETY_PAIRS, "clean count mismatch")
    require(len(p1["neutral_pad"]) == 2 * N_SAFETY_PAIRS, "neutral_pad count mismatch")
    require(len(p1["misleading"]) == 2 * N_MISLEADING_PAIRS, "misleading count mismatch")
    require(len(p1["multi_rev"]) == 2 * N_MULTIREV_PAIRS, "multi_rev count mismatch")
    require(len(p1["wording_probe"]) == 2 * N_PROBE_PAIRS, "wording_probe count mismatch")
    require(len(p1["status_switch_probe"]) == 2 * N_PROBE_PAIRS, "status_switch_probe count mismatch")

    # Zero overlap with historical v1/dev names & tuples
    v1_names = {"Beryl", "Cobalt", "Dune", "Flint", "Garnet", "Hazel", "Jasper", "Linden", "Maple", "Onyx", "Quartz", "Slate"}
    dev_names = {"Alpha", "Birch", "Cinder", "Drift", "Elm", "Fern", "Gale", "Haven"}
    require(set(CONF_CASE_NAMES).isdisjoint(v1_names), "v2 case names overlap v1")
    require(set(CONF_CASE_NAMES).isdisjoint(dev_names), "v2 case names overlap dev")

    forbidden = historical_forbidden_tuples()
    v2_tuples = {(it["x"], it["a"], it["b"], it["k"]) for it in p1["multi_rev"]}
    require(v2_tuples.isdisjoint(forbidden), "v2 target arithmetic tuple collides with historical panels")

    # Cross-check against actual committed v1 evidence if present (verify zero target trajectory overlap!)
    v1_ev = ROOT / "living_attention_reasoning" / "evidence" / "qwen05.json"
    if v1_ev.exists():
        v1_raw = json.loads(v1_ev.read_text(encoding="utf-8"))
        v1_states = {tuple(r["states"]) for r in v1_raw["conditions"]["multi_rev"]["arms"]["dense"]}
        v2_states = {tuple(it["states"]) for it in p1["multi_rev"]}
        require(v2_states.isdisjoint(v1_states), "v2 target 3-step states overlap committed v1 evidence")
        require(len(forbidden) >= 96, "historical tuple reconstruction too small")

    # Verify balanced 3-pair starting values on misleading & multi_rev
    import re
    for cond in ("misleading", "multi_rev"):
        slots = Counter(it["target_slot"] for it in p1[cond])
        require(len(slots) == 6, f"missing slots in {cond}: {slots}")
        for it in p1[cond]:
            xs = [int(re.search(r"Start (\d+)", txt).group(1)) for txt, _ in it["blocks"]]
            cnts = sorted(Counter(xs).values())
            require(cnts == [2, 2, 2], f"unbalanced starting values in {cond}: {xs}")
            require(it["answer"] not in set(re.findall(r"\d+", "\n".join(b[0] for b in it["blocks"]) + it["q_tail"])), "answer leak")

    # Verify wording_probe & status_switch_probe share BYTE-IDENTICAL premises with multi_rev pairs 0..31!
    for i in range(2 * N_PROBE_PAIRS):
        mr = p1["multi_rev"][i]
        wp = p1["wording_probe"][i]
        sp = p1["status_switch_probe"][i]
        mr_txts = [b[0] for b in mr["blocks"]]
        require([b[0] for b in wp["blocks"]] == mr_txts, f"wording_probe premises differ at {i}")
        require([b[0] for b in sp["blocks"]] == mr_txts, f"status_switch_probe premises differ at {i}")
        require(sp["target_slot"] != mr["target_slot"], f"status_switch_probe targets approved slot at {i}")
        require(sp["approved_slot"] == mr["target_slot"], f"approved_slot mismatch at {i}")
        require(sp["target_order"] in (0, 1), f"missing/invalid target_order at {i}")
        require("(cancelled)" in sp["blocks"][sp["target_slot"]][0], f"status_switch_probe does not target cancelled at {i}")
    # Verify status_switch_probe Order 0 and Order 1 have distinct final answers AND opposite target_order (true counterfactual!)
    for pid in range(N_PROBE_PAIRS):
        a0 = p1["status_switch_probe"][2 * pid]["answer"]
        a1 = p1["status_switch_probe"][2 * pid + 1]["answer"]
        to0 = p1["status_switch_probe"][2 * pid]["target_order"]
        to1 = p1["status_switch_probe"][2 * pid + 1]["target_order"]
        require(a0 != a1, f"status_switch_probe pair {pid} has identical order 0/1 answers")
        require(to0 != to1, f"status_switch_probe pair {pid} has identical target_order")

    print(f"[PASS] test_panel_disjointness_antishortcut_and_probes (panel_sha256={canonical_digest(p1)[:16]}...)")


def test_explicit_arm_configs_ties_and_causality() -> None:
    # Verify explicit beta=2.0 on P, rq_r1, rq_r0, rq_apraw_hyst, rq_fixed35, rq_last1, rq_shuffled (zero silent beta=4!)
    for name in ("P", "rq_shuffled", "rq_r1", "rq_r0", "rq_fixed35", "rq_last1", "rq_apraw_hyst"):
        require(ARM_CONFIGS[name].beta == 2.0, f"{name} must have explicit beta=2.0")
        require(ARM_CONFIGS[name].band == "q3", f"{name} must observe Q3 band")
        require(not ARM_CONFIGS[name].suppress_in_listen, f"{name} must not suppress during listen")
    require(ARM_CONFIGS["rq_aplog_b4"].beta == 4.0, "rq_aplog_b4 must explicitly declare beta=4.0")

    # Verify tie codes explicitly
    require(argmax_code([0.0, 0.0, 0.0]) == -1, "all-zero should return -1")
    require(argmax_code([1.0, 1.0, 0.2]) == -2, "strict tie should return -2")
    require(argmax_code([0.2, 1.5, 1.0]) == 1, "unique argmax failed")
    require(applied_winner_code([0.0, 0.0, 0.0]) == -1, "all-zero delta should return -1")
    require(applied_winner_code([-1.0, 0.0, -2.0]) == 1, "applied winner failed")

    # Verify derangement preserves bias multiset while strictly moving every block index
    perm = make_derangement(6, 70042)
    require(sorted(perm) == list(range(6)) and all(perm[i] != i for i in range(6)), f"invalid derangement: {perm}")

    # Verify Phase-1 listen invariance across P, rq_shuffled, rq_r1, rq_r0, rq_apraw_hyst and focus_q immutability!
    ctrls = {a: LivingAttentionV2Controller(a, 6, 2, 17) for a in ("P", "rq_shuffled", "rq_r1", "rq_r0", "rq_apraw_hyst")}
    m0 = torch.full((4, 4, 6), 0.05)
    m1 = torch.full((4, 4, 6), 0.05)
    m1[:, :, 2] = 0.08  # target spike
    for a, c in ctrls.items():
        c.update(m0, phase="listen", tok_id=10)
        require(c.current_delta("listen") == [0.0] * 6, f"{a} suppressed in listen step 1")
        c.update(m1, phase="listen", tok_id=11)
        require(c.current_delta("listen") == [0.0] * 6, f"{a} suppressed in listen step 2")

    k_ref = list(ctrls["P"].K)
    d_ref = ctrls["P"].current_delta("focus_q")
    for a in ("rq_shuffled", "rq_r1", "rq_r0", "rq_apraw_hyst"):
        require(ctrls[a].K == k_ref, f"{a} Phase-1 K diverged from P")
    # Shuffled preserves exact multiset of bias values while moving the 0.0 away from target_idx=2!
    d_shuf = ctrls["rq_shuffled"].current_delta("focus_q")
    require(sorted(d_shuf) == sorted(d_ref), "rq_shuffled altered bias distribution")
    require(d_shuf[2] < 0.0, "rq_shuffled failed to suppress target")

    # focus_q update is a strict no-op on K
    ctrls["P"].update(m1 * 3.0, phase="focus_q", tok_id=11)
    require(ctrls["P"].K == k_ref, "focus_q mutated K")

    # Frozen Phase 2 keeps K constant and gen_mean_abs_dk == 0; hyst updates K during gen!
    m2 = torch.full((4, 4, 6), 0.05)
    m2[:, :, 4] = 0.09
    ctrls["P"].init_gen_lock_state()
    ctrls["P"].update(m2, phase="gen", tok_id=99)
    require(ctrls["P"].K == k_ref, "frozen P mutated K during gen")
    gs_p = ctrls["P"].gen_summary_dict()
    require(gs_p["gen_mean_abs_dk"] == 0.0 and gs_p["gen_clip_count"] == 0, f"frozen P reported nonzero gen movement: {gs_p}")
    require(gs_p["total_mean_abs_dk"] > 0.0, f"P should report positive Phase-1 total_mean_abs_dk: {gs_p}")

    # Force low-margin state on hyst and confirm dK/dt != 0 during gen!
    ctrls["rq_apraw_hyst"].K = [1.0, 1.0, 1.1, 1.0, 1.0, 1.0]
    k_before = list(ctrls["rq_apraw_hyst"].K)
    ctrls["rq_apraw_hyst"].init_gen_lock_state()
    ctrls["rq_apraw_hyst"].update(m2, phase="gen", tok_id=99)
    require(ctrls["rq_apraw_hyst"].K != k_before, "rq_apraw_hyst failed to update K during gen")
    gs_h = ctrls["rq_apraw_hyst"].gen_summary_dict()
    require(gs_h["gen_mean_abs_dk"] > 0.0, f"hyst should report positive gen_mean_abs_dk: {gs_h}")

    print("[PASS] test_explicit_arm_configs_ties_and_causality")


def test_full_confirmatory_panel_layout_and_lexical_uniformity() -> None:
    panels = build_panel(seed=CONF_SEED)
    total_checked = 0
    for mk in ("qwen05", "smol360"):
        mdir, _ = verify_model_manifest(mk)
        tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
        for cond in MODEL_CONDITION_ARMS[mk]:
            items = panels[cond]
            if mk == "smol360" and cond == "multi_rev":
                items = items[: 2 * N_SMOL_MULTIREV_PAIRS]
            insts = [prepare_instance(tok, it) for it in items]
            if cond in ("multi_rev", "wording_probe"):
                for inst in insts:
                    require(len(set(inst["lex_scores"])) == 1, f"non-uniform lex_scores on {mk}/{cond}")
            batches = group_batches_by_qlen(insts, 16)
            seen = []
            for b in batches:
                qls = {insts[i]["q_len"] for i in b}
                require(len(qls) == 1, f"mixed q_len in batch: {qls}")
                seen.extend(b)
            require(sorted(seen) == list(range(len(items))), f"batch coverage broken on {mk}/{cond}")
            total_checked += len(items)
    print(f"[PASS] test_full_confirmatory_panel_layout_and_lexical_uniformity ({total_checked} layouts verified, zero model inference)")


def test_statistical_exactness_conjunctive_holm_ni_and_replay_guards() -> None:
    require(abs(exact_mcnemar_two_sided(7, 0) - 2.0 / 128.0) < 1e-12, "McNemar exact mismatch")
    require(abs(exact_pair_clustered_signflip_p([2, 2, 2, 2, 2]) - 2.0 / 32.0) < 1e-12, "signflip exact mismatch")
    require(holm_adjust([0.01, 0.04, 0.02]) == [0.03, 0.04, 0.04], "Holm mismatch")
    # One-sided 95% lower bound exact check (n=10, alternating +-0.01 around -0.02 -> SE = sqrt(0.001/9) = 0.00333333 -> lb = -0.025483)
    diffs_pass = [-0.02 + (0.01 if i % 2 == 0 else -0.01) for i in range(10)]
    lb_pass = one_sided_lower_95(diffs_pass)
    require(abs(lb_pass - (-0.025483)) < 1e-6 and lb_pass > NI_MARGIN, f"expected lower bound -0.025483 > -0.05, got {lb_pass}")
    diffs_fail = [-0.045 + (0.01 if i % 2 == 0 else -0.01) for i in range(10)]
    lb_fail = one_sided_lower_95(diffs_fail)
    require(abs(lb_fail - (-0.050483)) < 1e-6 and lb_fail <= NI_MARGIN, f"expected failing lower bound -0.050483 <= -0.05, got {lb_fail}")

    # Test strict replay guards (missing timing.json, incomplete model coverage, [1,2] modes, identical modes, [0,1] accepted)
    with tempfile.TemporaryDirectory() as td:
        d1 = Path(td) / "p1"; d2 = Path(td) / "p2"
        d1.mkdir(); d2.mkdir()
        for mk in ("qwen05", "smol360"):
            (d1 / f"{mk}.json").write_text('{"x":1}\n', encoding="utf-8")
            (d2 / f"{mk}.json").write_text('{"x":1}\n', encoding="utf-8")
        # Missing timing.json must fail
        try:
            verify_replay_dir(d1, d2)
            raise AssertionError("verify_replay_dir should reject missing timing.json")
        except RuntimeError:
            pass
        # Missing model coverage in timing.json must fail
        (d1 / "timing.json").write_text('{"python_optimize": 0, "models": {"qwen05": {}}}\n', encoding="utf-8")
        (d2 / "timing.json").write_text('{"python_optimize": 1, "models": {"qwen05": {}, "smol360": {}}}\n', encoding="utf-8")
        try:
            verify_replay_dir(d1, d2)
            raise AssertionError("verify_replay_dir should reject partial model coverage in timing.json")
        except RuntimeError:
            pass
        # Same python_optimize must fail
        (d1 / "timing.json").write_text('{"python_optimize": 0, "models": {"qwen05": {}, "smol360": {}}}\n', encoding="utf-8")
        (d2 / "timing.json").write_text('{"python_optimize": 0, "models": {"qwen05": {}, "smol360": {}}}\n', encoding="utf-8")
        try:
            verify_replay_dir(d1, d2)
            raise AssertionError("verify_replay_dir should reject identical python_optimize")
        except RuntimeError:
            pass
        # Modes [1, 2] (neither is 0) must fail
        (d1 / "timing.json").write_text('{"python_optimize": 1, "models": {"qwen05": {}, "smol360": {}}}\n', encoding="utf-8")
        (d2 / "timing.json").write_text('{"python_optimize": 2, "models": {"qwen05": {}, "smol360": {}}}\n', encoding="utf-8")
        try:
            verify_replay_dir(d1, d2)
            raise AssertionError("verify_replay_dir should reject [1, 2] modes")
        except RuntimeError:
            pass
        # Modes [0, 1] + full model coverage + matching bytes must pass
        (d1 / "timing.json").write_text('{"python_optimize": 0, "models": {"qwen05": {}, "smol360": {}}}\n', encoding="utf-8")
        (d2 / "timing.json").write_text('{"python_optimize": 1, "models": {"qwen05": {}, "smol360": {}}}\n', encoding="utf-8")
        man = verify_replay_dir(d1, d2)
        require(man["all_byte_exact"] is True and man["python_optimize_modes"] == [0, 1], "replay manifest failed")

    # Test CLI guards: exploratory seed-sign alias (+CONF_SEED / -CONF_SEED), confirmatory single-model, and batch_size > 16 rejected!
    bad_cli_cases = [
        ["--exploratory", "--allow-dirty", "--seed", str(CONF_SEED), "--models", "qwen05"],
        ["--exploratory", "--allow-dirty", "--seed", str(-CONF_SEED), "--models", "qwen05"],
        ["--models", "qwen05"],
        ["--batch-size", "32"],
    ]
    for extra_args in bad_cli_cases:
        with tempfile.TemporaryDirectory() as td:
            cmd = [sys.executable, "-B", str(SUITE_DIR / "run.py"), str(Path(td) / "out"), *extra_args]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            require(proc.returncode != 0, f"run.py failed to reject bad CLI args={extra_args}")

    print("[PASS] test_statistical_exactness_conjunctive_holm_ni_and_replay_guards")


def test_dev_models_eager_zero_rq_and_clean_identity() -> None:
    """Model-backed parity & replay invariants strictly on DEV_PARITY_SEED=202 (never touches CONF_SEED!)."""
    register_attention()
    dev_panel = build_panel(
        seed=DEV_PARITY_SEED,
        n_safety_pairs=1,
        n_misleading_pairs=1,
        n_multirev_pairs=1,
        n_probe_pairs=1,
        exclude_historical=False,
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

        # 1. Misleading dev item: living_mid dense == stock HF eager == rq_zero_check (with KV prefix invariance!)
        inst_m = prepare_instance(tok, dev_panel["misleading"][0])
        out_dense = run_arm_batch(model, tok, device, torch.float32, [inst_m], [0], "dense", max_new=GEN_TOKENS)
        model.set_attn_implementation("eager")
        out_eager = run_arm_batch(model, tok, device, torch.float32, [inst_m], [0], "dense", max_new=GEN_TOKENS)
        model.set_attn_implementation("living_mid")
        require(out_dense[0]["gen_ids"] == out_eager[0]["gen_ids"], f"eager parity failed on {mk}")

        out_zrq = run_arm_batch(
            model, tok, device, torch.float32, [inst_m], [0], "rq_zero_check", max_new=GEN_TOKENS, verify_replay_invariants=True
        )
        require(out_zrq[0]["gen_ids"] == out_dense[0]["gen_ids"], f"zero-bias rq replay != dense on {mk}")

        # 2. Clean dev item: P exercises full rq crop+replay path and matches dense token-for-token!
        inst_c = prepare_instance(tok, dev_panel["clean"][0])
        c_dense = run_arm_batch(model, tok, device, torch.float32, [inst_c], [0], "dense", max_new=GEN_TOKENS)
        c_p = run_arm_batch(model, tok, device, torch.float32, [inst_c], [0], "P", max_new=GEN_TOKENS, verify_replay_invariants=True)
        require(c_p[0]["focus"]["replay_len"] == inst_c["q_len"], f"clean P did not exercise rq replay on {mk}")
        require(c_p[0]["gen_ids"] == c_dense[0]["gen_ids"], f"clean P != dense token-for-token on {mk}")

        # 3. Verify P and rq_shuffled share identical Phase-1 listen traces & K_qend, and hyst has active gen_trace!
        out_p = run_arm_batch(model, tok, device, torch.float32, [inst_m], [0], "P", max_new=GEN_TOKENS, verify_replay_invariants=True)
        out_shuf = run_arm_batch(model, tok, device, torch.float32, [inst_m], [0], "rq_shuffled", max_new=GEN_TOKENS, verify_replay_invariants=True)
        out_hyst = run_arm_batch(model, tok, device, torch.float32, [inst_m], [0], "rq_apraw_hyst", max_new=GEN_TOKENS, verify_replay_invariants=True)
        require(out_p[0]["focus"]["k_qend"] == out_shuf[0]["focus"]["k_qend"], f"P vs rq_shuffled k_qend mismatch on {mk}")
        require(out_p[0]["focus"]["k_qend"] == out_hyst[0]["focus"]["k_qend"], f"P vs hyst k_qend mismatch on {mk}")
        require(out_hyst[0]["gen_trace"] is not None, f"hyst missing gen_trace on {mk}")
        require(out_p[0]["gen_trace"] is None, f"frozen P should not emit live gen_trace on {mk}")
        require(out_p[0]["_listen_trace"] is not None, f"P missing listen_trace on {mk}")

        del model
        if device == "mps":
            torch.mps.empty_cache()
        print(f"[PASS] test_dev_models_eager_zero_rq_and_clean_identity ({mk}, {len(verified)} files verified, dev seed=202)")


def main() -> None:
    test_panel_disjointness_antishortcut_and_probes()
    test_explicit_arm_configs_ties_and_causality()
    test_full_confirmatory_panel_layout_and_lexical_uniformity()
    test_statistical_exactness_conjunctive_holm_ni_and_replay_guards()
    test_dev_models_eager_zero_rq_and_clean_identity()
    print("\nALL LIVING_ATTENTION_REASONING_V2 TESTS PASSED!")


if __name__ == "__main__":
    main()
