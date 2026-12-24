"""Unit, native-kernel parity, and HuggingFace runtime tests for coherence_llm.living."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import coherence_llm
from coherence_llm.living import (
    BandDiscoveryReport,
    CLR_K0,
    CLR_R,
    LivingCursorState,
    LivingFoldPage,
    LivingReadWriteFoldCore,
    LivingReasoningConfig,
    LivingReasoningController,
    MirrorDeliberationResult,
    attach_living_reasoning,
    bessel_i0_i1_ratio,
    build_prefill_isolation_4d_mask,
    build_retained_indices_with_seam,
    clr_step,
    combine_mirror_scores,
    compact_prompt_ids,
    compute_unicity_fusion,
    deliberate_mirror_clean_desk,
    delta_of_coupling,
    discover_living_bands,
    gen_update_u_candidate,
    hill_gate,
    layer_sinkfree_energy,
    native_kernel_available,
    phase1_scan,
    phase1_scan_python,
    run_wavefront_clean_desk,
    sharpness,
    wavefront_relay_step,
)


class _DummyTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(x) for x in ids)


def _tiny_qwen(seed: int = 123) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


def test_lazy_public_exports() -> None:
    assert hasattr(coherence_llm, "living")
    assert coherence_llm.LivingReasoningController is LivingReasoningController
    assert coherence_llm.LivingReasoningConfig is LivingReasoningConfig
    assert coherence_llm.attach_living_reasoning is attach_living_reasoning


def test_config_from_num_layers() -> None:
    c24 = LivingReasoningConfig.from_num_layers(24)
    assert c24.q2_layers == (6, 7, 8, 9, 10, 11)
    assert c24.q3_layers == (12, 13, 14, 15, 16, 17)
    c28 = LivingReasoningConfig.from_num_layers(28)
    assert c28.q2_layers == (7, 8, 9, 10, 11, 12, 13)
    assert c28.q3_layers == (14, 15, 16, 17, 18, 19, 20)
    c32 = LivingReasoningConfig.from_num_layers(32)
    assert c32.q2_layers == (8, 9, 10, 11, 12, 13, 14, 15)
    assert c32.q3_layers == (16, 17, 18, 19, 20, 21, 22, 23)


def test_native_cpp_vs_python_phase1_scan_parity() -> None:
    rng = np.random.default_rng(2026)
    obs_q2 = rng.uniform(0.0, 0.3, size=(6, 3, 4, 29, 8)).astype(np.float32)
    obs_q3 = rng.uniform(0.0, 0.3, size=(6, 3, 4, 29, 8)).astype(np.float32)
    # Inject strong structural spike on block 3 in item 0 and semantic handoff spike on block 5 in item 1
    obs_q2[:, 0, :, 5:15, 3] += 0.6
    obs_q3[:, 1, :, -1, 5] += 0.7

    py = phase1_scan_python(obs_q2, obs_q3)
    nat = phase1_scan(obs_q2, obs_q3, use_native=True)

    if native_kernel_available():
        assert nat["backend"] == "native_cpp"
    for key in ("k2", "k3", "q2_acc", "ho3_ev", "ho3_norm", "k_fused", "u2", "w2"):
        np.testing.assert_allclose(np.asarray(nat[key]), np.asarray(py[key]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(nat["b3_end"], py["b3_end"], rtol=1e-5, atol=1e-5)


def test_clr_bessel_and_step_laws() -> None:
    assert bessel_i0_i1_ratio(0.0) == 0.0
    assert 0.44 < bessel_i0_i1_ratio(1.0) < 0.45  # I1(1)/I0(1) = 0.44638996...
    # Above onset c = 1.0 > 4/r = 0.578 -> K grows from living vacuum seed K0 = 2/pi
    k_grow = clr_step([CLR_K0], [1.0], eta=1.0, r=CLR_R)[0]
    assert k_grow > CLR_K0
    # Below onset c = 0.2 < 4/r -> K decays toward 0
    k_decay = clr_step([CLR_K0], [0.2], eta=1.0, r=CLR_R)[0]
    assert k_decay < CLR_K0


def test_unicity_fusion_and_delta_properties() -> None:
    assert sharpness([0.1, 0.9, 0.1]) > 0.85
    assert math.isclose(hill_gate(0.55, tau=0.55, p=6.0), 0.5, rel_tol=1e-9)
    # Uniform K yields exact 0 bias
    assert delta_of_coupling([10.0, 10.0, 10.0]) == [0.0, 0.0, 0.0]
    # Deep floor nonbinding under cap=8.0
    d = delta_of_coupling([100.0, 0.0, 0.0], cap_log=8.0)
    assert d[0] == 0.0
    assert math.isclose(d[1], 2.0 * math.log(5.02 / 105.02), rel_tol=1e-6)
    k_new, disp = gen_update_u_candidate([50.0, 10.0, 10.0], [0.02, 0.30, 0.01])
    assert disp > 0.0 and k_new[1] > 10.0


def test_cursor_refractory_and_lock() -> None:
    cs = LivingCursorState(nb=8, page_neighbor_pad=1, sharpness_pad=1, refractory_steps=3)
    for _ in range(5):
        cs.update_anchor([0.01, 0.01, 0.45, 0.01, 0.01, 0.01, 0.01, 0.01])
    cs.lock_question_end()
    assert cs.anc_q == 2
    assert 2 in cs.active_cores()


def test_tiny_qwen_single_block_bypass_and_b0_identity() -> None:
    model = _tiny_qwen(seed=77)
    tok = _DummyTokenizer()
    ctrl = LivingReasoningController(model, tok)

    # 1. Single-block clean bypass MUST match dense identically!
    ids_1 = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    spans_1 = [(2, 8)]
    pre_cut_1 = 8
    r_dense = ctrl.generate(ids_1, spans_1, pre_cut_1, mode="dense", max_new_tokens=6)
    r_living = ctrl.generate(ids_1, spans_1, pre_cut_1, mode="living", max_new_tokens=6)
    r_compact = ctrl.generate(ids_1, spans_1, pre_cut_1, mode="compact", max_new_tokens=6)
    assert r_living.generated_ids == r_dense.generated_ids
    assert r_compact.generated_ids == r_dense.generated_ids

    # 2. Multi-block b* == 0 negative control: stale (S) == isolated (F) identically!
    ids_m = list(range(5, 45))
    spans_m = [(4, 12), (12, 20), (20, 28)]
    pre_cut_m = 28
    r_s = ctrl.generate(ids_m, spans_m, pre_cut_m, mode="stale", max_new_tokens=6, force_block=0)
    r_f = ctrl.generate(ids_m, spans_m, pre_cut_m, mode="isolated", max_new_tokens=6, force_block=0)
    assert r_s.generated_ids == r_f.generated_ids
    assert r_s.selected_block == 0 and r_f.selected_block == 0

    # 3. Multi-block compact (C) and living (U) execute cleanly and restore attention impl!
    prev_impl = getattr(model.config, "_attn_implementation", None)
    r_u = ctrl.generate(ids_m, spans_m, pre_cut_m, mode="living", max_new_tokens=6, measure_timing=True)
    r_c = ctrl.generate(ids_m, spans_m, pre_cut_m, mode="compact", max_new_tokens=6, measure_timing=True)
    assert getattr(model.config, "_attn_implementation", None) == prev_impl
    assert len(r_u.generated_ids) >= 1 and len(r_c.generated_ids) >= 1
    assert r_c.retained_token_count < pre_cut_m
    assert r_u.timings_ms["e2e_ms"] >= 0.0 and r_c.timings_ms["e2e_ms"] >= 0.0


def test_single_pass_radar_matches_token_by_token_listening() -> None:
    """Verify whole-prompt single-pass suffix radar reproduces token-by-token listening exactly."""
    model = _tiny_qwen(seed=99)
    tok = _DummyTokenizer()
    ctrl = LivingReasoningController(model, tok)

    ids = list(range(10, 50))
    spans = [(4, 12), (12, 20), (20, 28)]
    pre_cut = 28
    full_ids = torch.tensor([ids], dtype=torch.long)

    with attach_living_reasoning(model):
        _, logits_sp, scan_sp = ctrl._run_phase1_single_pass(full_ids, spans, pre_cut)

        # Reference token-by-token listening
        from coherence_llm.living.sdpa import LIVING_SDPA_STATE, reset_living_sdpa_state

        reset_living_sdpa_state()
        out_p = model(input_ids=full_ids[:, :pre_cut], use_cache=True)
        past = out_p.past_key_values
        t2b = torch.zeros((1, pre_cut), dtype=torch.long)
        for bi, (s, e) in enumerate(spans):
            t2b[0, s:e] = bi + 1
        st = LIVING_SDPA_STATE
        st.active = True
        st.kv_pre_len = pre_cut
        st.num_blocks = len(spans)
        st.tok_to_block = t2b
        st.radar_q_offset = 0
        st.radar_layers = set(ctrl.q2_layers) | set(ctrl.q3_layers)

        obs_seq: dict[int, list[torch.Tensor]] = {l: [] for l in st.radar_layers}
        last_logits = None
        for col in range(pre_cut, len(ids)):
            st.radar_obs = {}
            out = model(input_ids=full_ids[:, col : col + 1], past_key_values=past, use_cache=True)
            past = out.past_key_values
            last_logits = out.logits
            for l in st.radar_layers:
                obs_seq[l].append(st.radar_obs[l])
        reset_living_sdpa_state()

    obs_q2_ref = torch.stack([torch.cat(obs_seq[l], dim=2) for l in ctrl.q2_layers], dim=0).numpy()
    obs_q3_ref = torch.stack([torch.cat(obs_seq[l], dim=2) for l in ctrl.q3_layers], dim=0).numpy()
    scan_ref = phase1_scan(obs_q2_ref, obs_q3_ref, use_native=True)

    torch.testing.assert_close(logits_sp[:, -1, :], last_logits[:, -1, :], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(scan_sp["k_fused"], scan_ref["k_fused"], rtol=1e-3, atol=1e-3)
    assert np.argmax(scan_sp["k_fused"][0]) == np.argmax(scan_ref["k_fused"][0])


def test_prefill_isolation_4d_mask_and_compaction() -> None:
    spans = [(2, 5), (5, 9), (9, 12)]
    p4 = build_prefill_isolation_4d_mask([spans], [{1}], 12, "cpu")
    # Retained query inside block 1 (pos 7) cannot see evicted block 0 (pos 3)
    assert p4[0, 0, 7, 3].item() == float("-inf")
    # Retained query inside block 1 (pos 7) CAN see scaffold (pos 1) and block 1 (pos 5)
    assert p4[0, 0, 7, 1].item() == 0.0
    assert p4[0, 0, 7, 5].item() == 0.0
    # Compact prompt keeps scaffold [0,1] + block 1 [5..8] + question suffix [12..]
    c_ids, ret = compact_prompt_ids(list(range(16)), spans, 12, {1})
    assert ret == [0, 1, 5, 6, 7, 8]
    assert c_ids == [0, 1, 5, 6, 7, 8, 12, 13, 14, 15]
    # Clean-desk-only seam overlap stays clamped to [doc_start, pre_cut] and deduplicates
    ret_seam = build_retained_indices_with_seam(spans, doc_start=2, pre_cut=12, hot_set={1}, seam_overlap=2)
    assert ret_seam == [0, 1, 3, 4, 5, 6, 7, 8, 9, 10]
    c_seam, r_seam = compact_prompt_ids(list(range(16)), spans, 12, {1}, doc_start=2, seam_overlap=2)
    assert r_seam == ret_seam
    assert c_seam == [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15]


def test_temporal_q75_sink_neutralization_and_top2_heads() -> None:
    """A persistent end-of-doc attention sink constant across query tokens must be neutralized
    by temporal-q75 background subtraction while a transient sparse-head entity spike locks cleanly."""
    H, Lp, nb = 8, 16, 10
    obs = np.full((H, Lp, nb), 0.01, dtype=np.float32)
    # Massive persistent attention sink on the last block (nb - 1) across ALL query tokens & heads
    obs[:, :, nb - 1] = 0.85
    # Transient entity lock on block 4 in just 2 sparse retrieval heads at query positions 6..7
    obs[0:2, 6:8, 4] = 0.45

    e_top2 = layer_sinkfree_energy(obs, head_agg="top2")
    assert int(np.argmax(e_top2)) == 4
    assert e_top2[4] > 0.0
    assert e_top2[nb - 1] == 0.0

    # Excluded segment must receive exact 0 energy
    e_excl = layer_sinkfree_energy(obs, excluded={4}, head_agg="top2")
    assert e_excl[4] == 0.0


def test_discover_living_bands_and_wavefront_relay_on_tiny_qwen() -> None:
    model = _tiny_qwen(seed=2026)
    tok = _DummyTokenizer()
    prev_impl = getattr(model.config, "_attn_implementation", None)

    report = discover_living_bands(model, tok, k_q2=2, k_q3=2, head_agg="top2")
    assert isinstance(report, BandDiscoveryReport)
    assert report.num_layers == 8
    assert len(report.q2_layers) >= 1 and all(0 <= l < 8 for l in report.q2_layers)
    assert len(report.q3_layers) >= 1 and all(4 <= l < 8 for l in report.q3_layers)
    assert getattr(model.config, "_attn_implementation", None) == prev_impl

    cfg = LivingReasoningConfig.discover(model, tok, k_q2=2, k_q3=2)
    assert cfg.q2_layers == report.q2_layers
    assert cfg.q3_layers == report.q3_layers

    # Verify wavefront_relay_step crops past_doc back to exact pre_cut (zero KV mutation)
    ids = list(range(10, 60))
    spans = [(4, 14), (14, 24), (24, 34), (34, 44)]
    pre_cut = 44
    full_t = torch.tensor([ids], dtype=torch.long)
    with attach_living_reasoning(model):
        past_doc = model(input_ids=full_t[:, :pre_cut], use_cache=True).past_key_values
        cands1, _ = wavefront_relay_step(
            model, past_doc, full_t[:, pre_cut:], spans, pre_cut, cfg.q2_layers, excluded=set(), top_k=1
        )
        assert len(cands1) == 1
        assert int(past_doc.layers[0].keys.shape[2]) == pre_cut
        cands2, _ = wavefront_relay_step(
            model, past_doc, full_t[:, 4:14], spans, pre_cut, cfg.q2_layers, excluded={cands1[0]}, top_k=2
        )
        assert cands1[0] not in cands2
        assert int(past_doc.layers[0].keys.shape[2]) == pre_cut

    # Verify end-to-end clean-desk wavefront relay with seam_overlap=0 vs seam_overlap=3
    r0 = run_wavefront_clean_desk(
        model, tok, ids, spans, doc_start=4, pre_cut=pre_cut, q2_layers=cfg.q2_layers,
        n_hops=2, wave2_branch=1, seam_overlap=0, max_new_tokens=4,
    )
    r3 = run_wavefront_clean_desk(
        model, tok, ids, spans, doc_start=4, pre_cut=pre_cut, q2_layers=cfg.q2_layers,
        n_hops=2, wave2_branch=1, seam_overlap=3, max_new_tokens=4,
    )
    assert r0["selected_segments"] == r3["selected_segments"]
    assert r3["retained_doc_tokens"] >= r0["retained_doc_tokens"]
    assert getattr(model.config, "_attn_implementation", None) == prev_impl
    assert coherence_llm.discover_living_bands is discover_living_bands
    assert coherence_llm.run_wavefront_clean_desk is run_wavefront_clean_desk


def test_mirror_symmetric_sink_cancellation_and_deliberation_on_tiny_qwen() -> None:
    # Slot-0 primacy sink beats true block 2 in forward order, but flips to slot-last under reversal!
    # Forward:  [slot0_sink=0.50, b1=0.05, true_b2=0.35, b3=0.05]
    # Reversed (aligned back to block IDs): [b0=0.05, b1=0.05, true_b2=0.35, slot0_in_rev_b3=0.50]
    g, margin = combine_mirror_scores([0.50, 0.05, 0.35, 0.05], [0.05, 0.05, 0.35, 0.50])
    assert int(np.argmax(g)) == 2
    assert margin > 0.55

    model = _tiny_qwen(seed=303)
    prev_impl = getattr(model.config, "_attn_implementation", None)
    ids = list(range(5, 85))
    spans = [(4 + 8 * i, 12 + 8 * i) for i in range(8)]
    pre_cut = spans[-1][1]

    r_fast = deliberate_mirror_clean_desk(
        model, ids, spans, doc_start=4, pre_cut=pre_cut, q3_layers=(4, 5, 6, 7),
        bracket_size=4, tau_fast=0.0, force_bracket=False,
    )
    assert isinstance(r_fast, MirrorDeliberationResult)
    assert 0 <= r_fast.winner < 8
    assert not r_fast.escalated_to_bracket
    assert r_fast.silent_passes == 2

    r_br = deliberate_mirror_clean_desk(
        model, ids, spans, doc_start=4, pre_cut=pre_cut, q3_layers=(4, 5, 6, 7),
        bracket_size=3, force_bracket=True,
    )
    assert r_br.escalated_to_bracket
    assert 0 <= r_br.winner < 8
    assert r_br.silent_passes >= 4
    assert getattr(model.config, "_attn_implementation", None) == prev_impl
    assert coherence_llm.deliberate_mirror_clean_desk is deliberate_mirror_clean_desk


def test_living_readwrite_foldcore_certainty_gate_and_provenance_cooling() -> None:
    fc = LivingReadWriteFoldCore(k_init=1.6, k_hot=2.4, k_cold_threshold=0.35)
    p0 = fc.ingest_page("Project A -> Director B", session=1)
    p1 = fc.ingest_page("Director B -> Port C", session=1)
    p2 = fc.ingest_page("Port C -> Code OLD-1", session=1)

    # Low-certainty guess MUST be rejected by the physical write gate
    rej = fc.write_consolidation("Bad guess", session=1, source_pages=(p0, p1, p2), certainty=0.10, tau_write=0.25)
    assert rej is None
    assert len(fc.hot_pages()) == 3

    # High-certainty clean-desk Sleep Consolidation accepts shortcut AND sleeps raw sources [p0,p1,p2]!
    p_short = fc.write_consolidation(
        "Consolidated: Project A -> Code OLD-1",
        session=1,
        source_pages=(p0, p1, p2),
        certainty=0.80,
        tau_write=0.25,
        sleep_sources=True,
    )
    assert p_short == 3
    assert fc.pages[p_short].K > fc.k_init
    assert {p.page_id for p in fc.hot_pages()} == {p_short}
    assert {p.page_id for p in fc.cold_audit_pages()} == {p0, p1, p2}

    # Transitive 2nd-level consolidation built on top of `p_short` (keep sources hot to test cascade)
    p_s2 = fc.ingest_page("Code OLD-1 -> Locker L9", session=2)
    p_deep = fc.write_consolidation(
        "Consolidated: Project A -> Locker L9",
        session=2,
        source_pages=(p_short, p_s2),
        certainty=0.90,
        tau_write=0.25,
        sleep_sources=False,
    )
    assert p_deep == 5

    # Provenance Unfold: wake [p0, p1, p2] cleanly back into hot memory when a contradiction hits!
    woken = fc.wake_pages([p0, p1, p2])
    assert woken == [p0, p1, p2]
    assert {p.page_id for p in fc.hot_pages()} == {p0, p1, p2, p_short, p_s2, p_deep}

    # Session 3 superseding revision cools `p2` AND transitively cools `p_short` and `p_deep`,
    # WITHOUT touching unrelated `p0`, `p1`, `p_s2`, and NEVER deletes cooled pages!
    cooled = fc.cool_superseded_and_dependents({p2}, session=3)
    assert cooled == [p2, p_short, p_deep]
    assert {p.page_id for p in fc.cold_audit_pages()} == {p2, p_short, p_deep}
    assert {p.page_id for p in fc.hot_pages()} == {p0, p1, p_s2}
    assert all(p.K < fc.k_cold_threshold for p in fc.cold_audit_pages())

    # Lossless JSON round-trip preserves every page, K coupling, provenance tuple, and tier
    fc2 = LivingReadWriteFoldCore.from_dict(fc.to_dict())
    assert len(fc2.pages) == len(fc.pages)
    assert [p.tier for p in fc2.pages] == [p.tier for p in fc.pages]
    assert fc2.pages[p_deep].source_pages == (p_short, p_s2)
    assert coherence_llm.LivingReadWriteFoldCore is LivingReadWriteFoldCore
    assert coherence_llm.LivingFoldPage is LivingFoldPage

    # In-place shortcut patching on live contradiction: promotes v2, cools v1 + revision, keeps cold audit!
    fc_p = LivingReadWriteFoldCore(k_init=1.6, k_hot=2.4, k_cold_threshold=0.35)
    a0 = fc_p.ingest_page("Project A -> Director B", session=1)
    a1 = fc_p.ingest_page("Director B -> Port C", session=1)
    a2 = fc_p.ingest_page("Port C -> Code OLD-1", session=1)
    s1 = fc_p.write_consolidation(
        "Consolidated Project A: Director B | Port C | Code OLD-1",
        session=1, source_pages=(a0, a1, a2), certainty=0.85, sleep_sources=True,
    )
    assert s1 is not None
    rev = fc_p.ingest_page("Superseding directive: Port C -> Code NEW-2", session=2, kind="revision")
    # Low-certainty patch must be rejected without touching s1
    assert fc_p.patch_consolidation(s1, rev, "bad patch", session=2, certainty=0.10, tau_write=0.25) is None
    assert fc_p.pages[s1].tier == "hot"
    # High-certainty patch promotes s2 to hot, cools s1 + rev into cold_audit, preserves lineage!
    s2 = fc_p.patch_consolidation(
        s1, rev, "Consolidated Project A: Director B | Port C | Code NEW-2",
        session=2, certainty=0.90, tau_write=0.25, sleep_revision=True,
    )
    assert s2 is not None
    assert {p.page_id for p in fc_p.hot_pages()} == {s2}
    assert {p.page_id for p in fc_p.cold_audit_pages()} == {a0, a1, a2, s1, rev}
    assert s1 in fc_p.pages[s2].source_pages and rev in fc_p.pages[s2].source_pages
    assert "OLD-1" in " ".join(p.text for p in fc_p.cold_audit_pages())
