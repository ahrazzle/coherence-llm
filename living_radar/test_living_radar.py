"""Focused mathematical, causality, and panel-integrity tests (python3 and python3 -O)."""
from __future__ import annotations

import math
import sys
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
    CONF_ITEMS,
    CONF_NAMES,
    CONF_SEED,
    N_CONF_PAIRS,
    build_pairs,
    canonical_digest,
    require,
    tokenize_and_verify_pair,
    verify_disjointness,
)
from radar import FOLD_ARMS, GEN_TOKENS, _derange_blocks, decode_pre_eos, eos_token_ids_of, prefill_prefix, prefill_prefix_batch, run_fold_arm, run_fold_lanes_batched
from run import verify_and_load_model
from score import exact_two_sided_sign_test, holm_adjust, pair_clustered_ci95, score_complete_reply, score_folder


def test_panel_and_tokenizers() -> None:
    verify_disjointness()
    pairs = build_pairs(n_pairs=N_CONF_PAIRS, seed=CONF_SEED, split="confirmatory")
    require(len(pairs) == N_CONF_PAIRS, "pair count")
    # Exact balance across 8 slots x 2 templates
    counts: dict[tuple[int, str], int] = {}
    for p in pairs:
        k = (p["target_slot"], p["template"])
        counts[k] = counts.get(k, 0) + 1
    require(len(counts) == 16 and all(v == N_CONF_PAIRS // 16 for v in counts.values()), f"imbalanced panel: {counts}")

    # Verify all 64 pairs tokenize cleanly & satisfy strict cold-placement invariants on BOTH tokenizers!
    for mdir in (".local/bridge/models/135", ".local/donors/qwen"):
        tok = AutoTokenizer.from_pretrained(ROOT / mdir, local_files_only=True)
        for w in CONF_NAMES + CONF_ITEMS:
            ids = tok.encode(" " + w, add_special_tokens=False)
            require(len(ids) == 1, f"{mdir}: {w!r} is not single-token: {ids}")
        val_blks = set()
        offsets = set()
        straddled = 0
        for p in pairs:
            tp = tokenize_and_verify_pair(p, tok)
            val_blks.add(tp["orig"]["val_blk"])
            offsets.add(tp["orig"]["val_offset_in_blk"])
            straddled += int(tp["orig"]["straddled"])
        # Confirm randomized placement across many blocks and offsets!
        require(len(val_blks) >= 8, f"{mdir}: too few distinct val_blks: {val_blks}")
        require(len(offsets) >= 8, f"{mdir}: too few distinct intra-block offsets: {offsets}")
        require(straddled > 0 and straddled < N_CONF_PAIRS, f"{mdir}: straddled count degenerate: {straddled}")
    # Determinism check
    require(canonical_digest(pairs) == canonical_digest(build_pairs(n_pairs=N_CONF_PAIRS, seed=CONF_SEED, split="confirmatory")), "non-deterministic panel")
    print("PASS test_panel_and_tokenizers")


def test_derangement_and_weber_fechner_invariance() -> None:
    c = torch.tensor([[0.1, 2.5, 0.0, 0.3, 1.1, 0.0, 0.7]])
    for shift in range(25):
        d = _derange_blocks(c, shift)
        # Verify exact multiset preservation and zero fixed points (using unique index probe)
        idx = torch.arange(c.shape[-1]).unsqueeze(0)
        p = _derange_blocks(idx, shift)[0]
        require(bool((p != idx[0]).all().item()), f"fixed point at shift={shift}")
        require(torch.allclose(d.sort().values, c.sort().values), "multiset broken")

    # Weber-Fechner scale invariance: multiplying (D, B) by lambda > 0 with median-scaled eps is exact!
    D = torch.tensor([[1.0, 2.0, 25.0, 1.5, 3.0, 100.0]])
    B = torch.tensor([[1.0, 2.0, 2.5, 1.5, 3.0, 95.0]])
    def wf_excess(d_v, b_v):
        eps = b_v.median(dim=-1, keepdim=True).values
        lr = torch.log((d_v + eps) / (b_v + eps))
        return (lr - lr.median(dim=-1, keepdim=True).values).clamp_min(0.0)
    e1 = wf_excess(D, B)
    e2 = wf_excess(17.5 * D, 17.5 * B)
    require(float((e1 - e2).abs().max().item()) < 1e-6, "Weber-Fechner scale invariance failed")
    # Also verify sink block (95 -> 100) loses decisively to real surge (2.5 -> 25)!
    require(int(e1.argmax().item()) == 2, f"Weber-Fechner failed to suppress sink: argmax={int(e1.argmax().item())}")
    print("PASS test_derangement_and_weber_fechner_invariance")


def test_scorer_math() -> None:
    require(score_complete_reply(" anchor.\nNext", "anchor")["exact"], "exact period")
    require(score_complete_reply(" anchor", "anchor")["exact"], "exact eos")
    require(not score_complete_reply(" anchor!", "anchor")["exact"], "unregistered ! delimiter rejected")
    require(not score_complete_reply(" anchor?", "anchor")["exact"], "unregistered ? delimiter rejected")
    require(not score_complete_reply(" a anchor.", "anchor")["exact"], "article rejected in primary")
    require(score_complete_reply(" a anchor.", "anchor")["article_tolerant"], "article accepted in secondary")
    require(not score_complete_reply(" anchors.", "anchor")["exact"], "prefix fragment rejected")

    # EOS truncation regression tests on real tokenizers
    for mdir in (".local/bridge/models/135", ".local/donors/qwen"):
        tok = AutoTokenizer.from_pretrained(ROOT / mdir, local_files_only=True)
        eos_id = int(tok.eos_token_id)
        anc_id = tok.encode(" anchor", add_special_tokens=False)[0]
        ent_id = tok.encode("Entry", add_special_tokens=False)[0]
        dot_id = tok.encode(".", add_special_tokens=False)[0]
        # EOS + anchor. -> empty string (must be rejected!)
        s1 = decode_pre_eos(tok, [eos_id, anc_id, dot_id], {eos_id})
        require(s1 == "" and not score_complete_reply(s1, "anchor")["exact"], f"EOS-first not rejected on {mdir}")
        # anchor + EOS + Entry -> " anchor" (must be accepted!)
        s2 = decode_pre_eos(tok, [anc_id, eos_id, ent_id], {eos_id})
        require(score_complete_reply(s2, "anchor")["exact"], f"anchor+EOS+Entry failed on {mdir}: {s2!r}")

    # Exact two-sided binomial sign test: 10 wins, 0 losses -> 2 * (1/1024) = 1/512
    require(abs(exact_two_sided_sign_test(10, 0) - 1.0 / 512.0) < 1e-12, "sign test 10/0")
    require(exact_two_sided_sign_test(0, 0) == 1.0, "sign test 0/0")
    adj = holm_adjust([0.01, 0.04, 0.03, 0.005])
    require([round(x, 6) for x in adj] == [0.03, 0.06, 0.06, 0.02], f"holm bad: {adj}")
    lo, hi = pair_clustered_ci95([2, 2, 0, 1])
    require(0.0 <= lo < hi <= 1.0, "pair clustered CI out of bounds")
    # Confirm confirmatory mode rejects empty/partial directory cleanly
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        rejected = False
        try:
            score_folder(Path(td), exploratory=False)
        except RuntimeError:
            rejected = True
        require(rejected, "empty folder was not rejected")
    print("PASS test_scorer_math")


def test_frozen_identity_and_strict_causality() -> None:
    """Verify (1) frozen_clr (eta=0) === static_oracle_z and (2) future token edits cannot affect past K."""
    model, tok, _ = verify_and_load_model("smol135")
    dev_pair = build_pairs(n_pairs=16, seed=909101, split="dev")[0]
    tp = tokenize_and_verify_pair(dev_pair, tok)["orig"]
    base_cache, base_unpacked = prefill_prefix(model, tp["prefix_ids"])

    res_z = run_fold_arm(
        model, base_cache, base_unpacked, "static_oracle_z",
        len(tp["prefix_ids"]), tp["query_ids"], tp["target_token_id"],
        tp["name_blk"], tp["val_blk"], tp["val_offset_in_blk"], 12345,
    )
    res_frozen = run_fold_arm(
        model, base_cache, base_unpacked, "living_clr",
        len(tp["prefix_ids"]), tp["query_ids"], tp["target_token_id"],
        tp["name_blk"], tp["val_blk"], tp["val_offset_in_blk"], 12345,
        clr_eta=0.0,
    )
    require(res_z["gen_token_ids"] == res_frozen["gen_token_ids"], "frozen_clr != static_oracle_z tokens")
    require(abs(res_z["target_nll"] - res_frozen["target_nll"]) < 1e-6, "frozen_clr != static_oracle_z NLL")
    require(abs(res_z["val_attn_mass"] - res_frozen["val_attn_mass"]) < 1e-6, "frozen_clr != static_oracle_z attn")
    require(res_frozen["living_telemetry"]["max_abs_dk"] == 0.0, "frozen_clr had nonzero dK")

    # Strict causality: alter the LAST query token and check that lock_at_query_end (computed before last token update)
    # is 100% bit-identical!
    q_alt = list(tp["query_ids"])
    q_alt[-1] = tp["target_token_id"]  # perturb final query token
    res_a = run_fold_arm(
        model, base_cache, base_unpacked, "living_clr",
        len(tp["prefix_ids"]), tp["query_ids"], tp["target_token_id"],
        tp["name_blk"], tp["val_blk"], tp["val_offset_in_blk"], 12345,
    )
    res_b = run_fold_arm(
        model, base_cache, base_unpacked, "living_clr",
        len(tp["prefix_ids"]), q_alt, tp["target_token_id"],
        tp["name_blk"], tp["val_blk"], tp["val_offset_in_blk"], 12345,
    )
    la, lb = res_a["living_telemetry"], res_b["living_telemetry"]
    require(la["top1_blk"] == lb["top1_blk"] and la["max_state"] == lb["max_state"], "causality breach!")
    require(la["pr_k_trace"][:-GEN_TOKENS] == lb["pr_k_trace"][:-GEN_TOKENS], "past PR trace changed by future token!")

    # Verify nohab_clr matches living_clr token-0 schedule (zero initial dK and identical PR(K) at t=0!)
    res_nohab = run_fold_arm(
        model, base_cache, base_unpacked, "nohab_clr",
        len(tp["prefix_ids"]), tp["query_ids"], tp["target_token_id"],
        tp["name_blk"], tp["val_blk"], tp["val_offset_in_blk"], 12345,
    )
    require(
        res_nohab["living_telemetry"]["pr_k_trace"][0] == res_a["living_telemetry"]["pr_k_trace"][0],
        f"nohab_clr token-0 PR mismatch: {res_nohab['living_telemetry']['pr_k_trace'][0]} vs {res_a['living_telemetry']['pr_k_trace'][0]}",
    )

    # Verify pinned coherence_llm path!
    import coherence_llm.memory.fold_cache as fc_mod
    require(Path(fc_mod.__file__).resolve().parent.parent.parent == PINNED_LLM.resolve(), "not using pinned .local/llm")

    # Batched B=22 parity check against B=1 single-lane execution on living_clr, living_ema, centroid, random, nohab_clr
    tp_pair = tokenize_and_verify_pair(dev_pair, tok)
    c2, u2 = prefill_prefix_batch(model, [tp_pair["orig"]["prefix_ids"], tp_pair["swap"]["prefix_ids"]])
    check_arms = ("centroid", "random", "static_oracle_z", "nohab_clr", "living_ema", "living_clr")
    specs = [
        {
            "src_lane": 0, "arm": a,
            "target_token_id": tp_pair["orig"]["target_token_id"],
            "name_blk": tp_pair["orig"]["name_blk"],
            "val_blk": tp_pair["orig"]["val_blk"],
            "val_offset": tp_pair["orig"]["val_offset_in_blk"],
            "history_seed": 777,
        }
        for a in check_arms
    ]
    batched = run_fold_lanes_batched(model, c2, u2, specs, len(tp_pair["orig"]["prefix_ids"]), tp_pair["orig"]["query_ids"])
    for a, rb in zip(check_arms, batched):
        rs = run_fold_arm(
            model, base_cache, base_unpacked, a,
            len(tp["prefix_ids"]), tp["query_ids"], tp["target_token_id"],
            tp["name_blk"], tp["val_blk"], tp["val_offset_in_blk"], 777,
        )
        require(rb["gen_token_ids"] == rs["gen_token_ids"], f"batch vs single tokens differ on {a}")
        require(abs(rb["target_nll"] - rs["target_nll"]) < 1e-4, f"batch vs single NLL differ on {a}")
        require(abs(rb["val_attn_mass"] - rs["val_attn_mass"]) < 1e-4, f"batch vs single attn differ on {a}")
        if rs["living_telemetry"] is not None:
            require(rb["living_telemetry"]["top1_blk"] == rs["living_telemetry"]["top1_blk"], f"batch vs single lock differ on {a}")
    print("PASS test_frozen_identity_and_strict_causality")


if __name__ == "__main__":
    test_panel_and_tokenizers()
    test_derangement_and_weber_fechner_invariance()
    test_scorer_math()
    test_frozen_identity_and_strict_causality()
    print("ALL LIVING RADAR TESTS PASSED")
