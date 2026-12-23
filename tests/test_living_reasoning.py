"""Unit, native-kernel parity, and HuggingFace runtime tests for coherence_llm.living."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import coherence_llm
from coherence_llm.living import (
    CLR_K0,
    CLR_R,
    LivingCursorState,
    LivingReasoningConfig,
    LivingReasoningController,
    attach_living_reasoning,
    bessel_i0_i1_ratio,
    build_prefill_isolation_4d_mask,
    clr_step,
    compact_prompt_ids,
    compute_unicity_fusion,
    delta_of_coupling,
    gen_update_u_candidate,
    hill_gate,
    native_kernel_available,
    phase1_scan,
    phase1_scan_python,
    sharpness,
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
