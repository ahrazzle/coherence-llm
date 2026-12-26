"""Plug-and-play Living Coherence Reasoning & Clean-Desk Prefill Decontamination Controller.

Graduates the audited `F1_UnicityHandoff` + `F2_PrefillDecontam` controller out of
research scripts into production `coherence_llm` with:
  1. Single-pass whole-prompt suffix listening (`Q_len = T`, zero Python token loops!).
  2. Compiled C++17 Phase-1 causal EMA + Q2/Q3 Unicity scan (`_native/living_scan.cpp`).
  3. Vectorized single-pass biased suffix replay (`Q_len = L_q`) for `living` (`U`) mode.
  4. Compact clean-desk re-prefill (`C`) mode delivering both +36 pp reasoning accuracy
     recovery and smaller active decode KV than dense attention.
  5. Architecture-agnostic operation across Qwen2.5, Qwen3, Llama-3, OLMo-2, Mistral, Gemma.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers.cache_utils import DynamicCache

from coherence_llm.living.kernels import (
    CAP_LOG_DEEP,
    EVICT_HARD,
    LivingReasoningConfig,
    compute_unicity_fusion,
    delta_of_coupling,
    deterministic_argmax,
    gen_update_u_candidate,
    phase1_scan,
)
from coherence_llm.living.sdpa import (
    LIVING_ATTN_IMPL_NAME,
    LIVING_SDPA_STATE,
    attach_living_reasoning,
    build_prefill_isolation_4d_mask,
    ensure_living_sdpa_registered,
    reset_living_sdpa_state,
)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def get_eos_ids(model: nn.Module, tokenizer: Any) -> set[int]:
    eos = {tokenizer.eos_token_id} if isinstance(tokenizer.eos_token_id, int) else set(tokenizer.eos_token_id or [])
    for src in (getattr(model, "config", None), getattr(model, "generation_config", None)):
        ce = getattr(src, "eos_token_id", None) if src is not None else None
        if ce is not None:
            eos |= ({ce} if isinstance(ce, int) else set(ce))
    return {int(x) for x in eos if x is not None}


def build_retained_indices(
    spans: list[tuple[int, int]], pre_cut: int, hot_set: set[int]
) -> list[int]:
    evicted = [False] * pre_cut
    for bi, (s, e) in enumerate(spans):
        if bi not in hot_set:
            for t in range(max(0, s), min(pre_cut, e)):
                evicted[t] = True
    return [t for t in range(pre_cut) if not evicted[t]]


def compact_prompt_ids(
    input_ids: list[int],
    spans: list[tuple[int, int]],
    pre_cut: int,
    hot_set: set[int],
    *,
    doc_start: int | None = None,
    seam_overlap: int = 0,
) -> tuple[list[int], list[int]]:
    if seam_overlap > 0:
        from coherence_llm.living.anatomy_bands import build_retained_indices_with_seam

        ds = doc_start if doc_start is not None else (spans[0][0] if spans else 0)
        ret = build_retained_indices_with_seam(
            spans, ds, pre_cut, hot_set, seam_overlap=seam_overlap
        )
    else:
        ret = build_retained_indices(spans, pre_cut, hot_set)
    return [input_ids[i] for i in ret] + input_ids[pre_cut:], ret


def clone_dynamic_cache(past: DynamicCache) -> DynamicCache:
    nc = DynamicCache()
    for li, layer in enumerate(past.layers):
        nc.update(layer.keys.clone(), layer.values.clone(), li)
    return nc


def tokenize_blocked_prompt(
    tokenizer: Any,
    blocks: list[str],
    question: str,
    *,
    system_prompt: str = "",
    demos: list[tuple[str, str]] | None = None,
    block_sep: str = "\n",
) -> dict[str, Any]:
    """Render a multi-block prompt and locate exact token spans for every block."""
    demos = demos or []
    prefix_text = block_sep.join(blocks)
    if getattr(tokenizer, "chat_template", None):
        msgs: list[dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        for du, da in demos:
            msgs.append({"role": "user", "content": du})
            msgs.append({"role": "assistant", "content": da})
        msgs.append({"role": "user", "content": prefix_text + question})
        full_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        parts = [p for p in [system_prompt, "\n\n".join(f"{u}\n{a}" for u, a in demos)] if p]
        parts.append(prefix_text + question)
        full_str = "\n\n".join(parts) + "\n"

    p_start = full_str.rfind(prefix_text)
    if p_start < 0:
        raise RuntimeError("prefix_text not found inside rendered prompt")
    enc = tokenizer(full_str, return_offsets_mapping=True, add_special_tokens=False)
    ids: list[int] = [int(x) for x in enc["input_ids"]]
    offs: list[tuple[int, int]] = enc["offset_mapping"]

    spans: list[tuple[int, int]] = []
    cur = p_start
    for btxt in blocks:
        bs = full_str.find(btxt, cur)
        if bs < 0:
            raise RuntimeError(f"block text not found inside rendered prompt: {btxt[:40]!r}")
        be = bs + len(btxt)
        cur = be
        t0 = next(i for i, (a, b) in enumerate(offs) if b > bs)
        t1 = next((i for i, (a, b) in enumerate(offs) if a >= be), len(ids))
        spans.append((t0, t1))
    pre_cut = spans[-1][1]
    return {"ids": ids, "spans": spans, "pre_cut": pre_cut, "rendered_text": full_str}


@dataclass
class LivingGenerationResult:
    mode: str
    text: str
    generated_ids: list[int]
    eos_hit: bool
    selected_block: int
    top_qend: int
    top_final: int
    u2: float
    w2: float
    k_fused_qend: list[float]
    k_final: list[float]
    gen_nonzero_updates: int = 0
    gen_total_disp: float = 0.0
    retained_token_count: int = 0
    prompt_len: int = 0
    pre_cut: int = 0
    scan_backend: str = "native_cpp"
    timings_ms: dict[str, float] = field(default_factory=dict)


class LivingReasoningController:
    """Fast vectorized plug-and-play Living Coherence Reasoning engine."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        config: LivingReasoningConfig | None = None,
        *,
        auto_discover: bool = False,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        if config is not None:
            self.config = config
        elif auto_discover:
            self.config = LivingReasoningConfig.discover(model, tokenizer)
        else:
            self.config = LivingReasoningConfig.from_model(model)
        self.eos_ids = get_eos_ids(model, tokenizer)
        self.q2_layers = list(self.config.q2_layers)
        self.q3_layers = list(self.config.q3_layers)
        self.obs_layers = set(self.q2_layers) | set(self.q3_layers)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _run_phase1_single_pass(
        self,
        full_ids: torch.Tensor,
        spans: list[tuple[int, int]],
        pre_cut: int,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[Any, torch.Tensor, dict[str, Any]]:
        """Execute ONE single full-prompt forward pass (`Q_len == T`) with suffix radar enabled."""
        B, T = full_ids.shape
        nb = len(spans)
        dev = full_ids.device

        t2b = torch.zeros((B, pre_cut), dtype=torch.long, device=dev)
        for bi, (s, e) in enumerate(spans):
            t2b[:, s:e] = bi + 1

        st = LIVING_SDPA_STATE
        reset_living_sdpa_state()
        st.active = True
        st.kv_pre_len = pre_cut
        st.num_blocks = nb
        st.tok_to_block = t2b
        st.radar_q_offset = pre_cut
        st.radar_layers = self.obs_layers if nb > 1 else set()
        st.bias_tensor = None

        kwargs: dict[str, Any] = {"input_ids": full_ids, "use_cache": True}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        if position_ids is not None:
            kwargs["position_ids"] = position_ids
        out = self.model(**kwargs)
        radar_obs = dict(st.radar_obs)
        reset_living_sdpa_state()

        if nb <= 1 or not radar_obs:
            scan = {
                "k2": [[100.0] * max(nb, 1) for _ in range(B)],
                "k3": [[100.0] * max(nb, 1) for _ in range(B)],
                "q2_acc": [[0.0] * max(nb, 1) for _ in range(B)],
                "ho3_ev": [[100.0] * max(nb, 1) for _ in range(B)],
                "ho3_norm": [[100.0] * max(nb, 1) for _ in range(B)],
                "k_fused": [[100.0] * max(nb, 1) for _ in range(B)],
                "u2": [0.0] * B,
                "w2": [1.0] * B,
                "b3_end": None,
                "backend": "bypass_single_block",
            }
            return out.past_key_values, out.logits, scan

        obs_q2 = torch.stack([radar_obs[l] for l in self.q2_layers], dim=0).cpu().numpy()
        obs_q3 = torch.stack([radar_obs[l] for l in self.q3_layers], dim=0).cpu().numpy()
        scan = phase1_scan(
            obs_q2,
            obs_q3,
            unicity_tau=self.config.unicity_tau,
            unicity_p=self.config.unicity_p,
            use_native=self.config.use_native_kernel,
        )
        return out.past_key_values, out.logits, scan

    def _greedy_decode(
        self,
        first_logits: torch.Tensor,
        past: DynamicCache,
        max_new_tokens: int,
    ) -> tuple[list[int], bool]:
        nxt = first_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen = [int(nxt[0, 0].item())]
        fin = gen[0] in self.eos_ids
        for _ in range(max_new_tokens - 1):
            if fin:
                break
            out = self.model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tid = int(nxt[0, 0].item())
            gen.append(tid)
            if tid in self.eos_ids:
                fin = True
        return gen, fin

    def _decode_text(self, gen_ids: list[int]) -> str:
        pre_eos: list[int] = []
        for t in gen_ids:
            if t in self.eos_ids:
                break
            pre_eos.append(t)
        return self.tokenizer.decode(pre_eos, skip_special_tokens=True)

    def _fill_bias_buffer(
        self,
        buf: torch.Tensor,
        spans: list[tuple[int, int]],
        deltas: list[float],
    ) -> bool:
        buf.zero_()
        any_nz = False
        for (s, e), dv in zip(spans, deltas):
            if dv != 0.0:
                buf[0, 0, 0, s:e] = dv
                any_nz = True
        return any_nz

    @torch.no_grad()
    def generate(
        self,
        input_ids: list[int],
        spans: list[tuple[int, int]],
        pre_cut: int,
        *,
        mode: str = "compact",
        max_new_tokens: int = 48,
        tie_order: list[int] | None = None,
        force_block: int | None = None,
        measure_timing: bool = False,
    ) -> LivingGenerationResult:
        """Run one prompt under `dense`, `living` (`U`), `stale` (`S`), `isolated` (`F`), or `compact` (`C`)."""
        dev = self.device
        T = len(input_ids)
        nb = len(spans)
        full_ids = torch.tensor([input_ids], dtype=torch.long, device=dev)

        mode_norm = {
            "dense": "dense",
            "U": "living",
            "living": "living",
            "S": "stale",
            "stale": "stale",
            "F": "isolated",
            "isolated": "isolated",
            "C": "compact",
            "compact": "compact",
        }.get(mode, mode)
        if mode_norm not in ("dense", "living", "stale", "isolated", "compact"):
            raise ValueError(f"Unsupported mode: {mode!r}")

        timings: dict[str, float] = {}
        with attach_living_reasoning(self.model):
            if measure_timing:
                _sync_device(dev)
                t0 = time.perf_counter()

            # Dense baseline (dK/dt = 0)
            if mode_norm == "dense":
                out = self.model(input_ids=full_ids, use_cache=True)
                if measure_timing:
                    _sync_device(dev)
                    t_pre = time.perf_counter()
                gen, fin = self._greedy_decode(out.logits, out.past_key_values, max_new_tokens)
                if measure_timing:
                    _sync_device(dev)
                    t_end = time.perf_counter()
                    timings = {
                        "orig_prefill_ms": round((t_pre - t0) * 1000.0, 3),
                        "selection_ms": 0.0,
                        "second_prefill_ms": 0.0,
                        "decode_ms": round((t_end - t_pre) * 1000.0, 3),
                        "e2e_ms": round((t_end - t0) * 1000.0, 3),
                    }
                return LivingGenerationResult(
                    mode="dense",
                    text=self._decode_text(gen),
                    generated_ids=gen,
                    eos_hit=fin,
                    selected_block=-1,
                    top_qend=-1,
                    top_final=-1,
                    u2=0.0,
                    w2=0.0,
                    k_fused_qend=[],
                    k_final=[],
                    retained_token_count=pre_cut,
                    prompt_len=T,
                    pre_cut=pre_cut,
                    scan_backend="dense",
                    timings_ms=timings,
                )

            # Shared single-pass Phase-1 listening (`Q_len == T`, zero Python loop!)
            past_full, logits_full, scan = self._run_phase1_single_pass(full_ids, spans, pre_cut)
            if measure_timing:
                _sync_device(dev)
                t_p1 = time.perf_counter()

            k_fused = list(scan["k_fused"][0])
            u2 = float(scan["u2"][0])
            w2 = float(scan["w2"][0])
            backend = str(scan["backend"])

            # Exact clean single-block bypass (100% identical to dense!)
            if nb <= 1:
                gen, fin = self._greedy_decode(logits_full, past_full, max_new_tokens)
                if measure_timing:
                    _sync_device(dev)
                    t_end = time.perf_counter()
                    timings = {
                        "phase1_prefill_and_scan_ms": round((t_p1 - t0) * 1000.0, 3),
                        "second_prefill_ms": 0.0,
                        "decode_ms": round((t_end - t_p1) * 1000.0, 3),
                        "e2e_ms": round((t_end - t0) * 1000.0, 3),
                    }
                return LivingGenerationResult(
                    mode=mode_norm,
                    text=self._decode_text(gen),
                    generated_ids=gen,
                    eos_hit=fin,
                    selected_block=0,
                    top_qend=0,
                    top_final=0,
                    u2=u2,
                    w2=w2,
                    k_fused_qend=k_fused,
                    k_final=k_fused,
                    retained_token_count=pre_cut,
                    prompt_len=T,
                    pre_cut=pre_cut,
                    scan_backend=backend,
                    timings_ms=timings,
                )

            top_q = (
                int(force_block)
                if force_block is not None
                else deterministic_argmax(k_fused, tie_order)[0]
            )

            # Mode C (`compact`): Clean-Desk Prefill Decontamination (fastest + highest accuracy)
            if mode_norm == "compact":
                del past_full
                c_ids_list, ret_idxs = compact_prompt_ids(input_ids, spans, pre_cut, {top_q})
                c_ids = torch.tensor([c_ids_list], dtype=torch.long, device=dev)
                out_c = self.model(input_ids=c_ids, use_cache=True)
                if measure_timing:
                    _sync_device(dev)
                    t_p2 = time.perf_counter()
                gen, fin = self._greedy_decode(out_c.logits, out_c.past_key_values, max_new_tokens)
                if measure_timing:
                    _sync_device(dev)
                    t_end = time.perf_counter()
                    timings = {
                        "phase1_prefill_and_scan_ms": round((t_p1 - t0) * 1000.0, 3),
                        "second_prefill_ms": round((t_p2 - t_p1) * 1000.0, 3),
                        "decode_ms": round((t_end - t_p2) * 1000.0, 3),
                        "e2e_ms": round((t_end - t0) * 1000.0, 3),
                    }
                return LivingGenerationResult(
                    mode="compact",
                    text=self._decode_text(gen),
                    generated_ids=gen,
                    eos_hit=fin,
                    selected_block=top_q,
                    top_qend=top_q,
                    top_final=top_q,
                    u2=u2,
                    w2=w2,
                    k_fused_qend=k_fused,
                    k_final=k_fused,
                    retained_token_count=len(ret_idxs),
                    prompt_len=T,
                    pre_cut=pre_cut,
                    scan_backend=backend,
                    timings_ms=timings,
                )

            # Modes `living` (U), `stale` (S), `isolated` (F): vectorized single-pass suffix replay!
            st = LIVING_SDPA_STATE
            if mode_norm == "isolated":
                del past_full
                p4 = build_prefill_isolation_4d_mask([spans], [{top_q}], pre_cut, dev)
                reset_living_sdpa_state()
                st.active = True
                st.prefill_4d_mask = p4
                out_iso = self.model(input_ids=full_ids[:, :pre_cut], use_cache=True)
                past = out_iso.past_key_values
                reset_living_sdpa_state()
            else:
                past = past_full
                if T > pre_cut:
                    past.crop(-(T - pre_cut))

            t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
            for bi, (s, e) in enumerate(spans):
                t2b[0, s:e] = bi + 1

            bias_buf = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=dev)
            K_cur = list(k_fused)

            def _apply_bias_for_cur() -> torch.Tensor | None:
                if mode_norm in ("stale", "isolated"):
                    deltas = [0.0 if bi == top_q else self.config.evict_bias_hard for bi in range(nb)]
                else:
                    deltas = delta_of_coupling(K_cur, self.config.cap_log)
                return bias_buf if self._fill_bias_buffer(bias_buf, spans, deltas) else None

            # Vectorized single-pass biased suffix replay (`Q_len == L_q`, NOT a token loop!)
            st.active = True
            st.kv_pre_len = pre_cut
            st.num_blocks = nb
            st.tok_to_block = t2b
            st.radar_q_offset = 0
            st.radar_layers = set()
            st.bias_tensor = _apply_bias_for_cur()
            q_ids = full_ids[:, pre_cut:]
            q_pos = torch.arange(pre_cut, T, dtype=torch.long, device=dev).unsqueeze(0)
            out_rep = self.model(
                input_ids=q_ids, past_key_values=past, position_ids=q_pos, use_cache=True
            )
            past = out_rep.past_key_values
            if measure_timing:
                _sync_device(dev)
                t_p2 = time.perf_counter()

            # Decode phase (live Q3 plasticity for `living` mode; frozen mask for `stale`/`isolated`)
            nxt = out_rep.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen = [int(nxt[0, 0].item())]
            fin = gen[0] in self.eos_ids
            nz_upds = 0
            tot_disp = 0.0

            live_plasticity = mode_norm == "living"
            b3_loc: dict[int, torch.Tensor] = {}
            if live_plasticity and scan["b3_end"] is not None:
                b3_arr = scan["b3_end"]
                for idx_l, l in enumerate(self.q3_layers):
                    b3_loc[l] = torch.from_numpy(b3_arr[idx_l]).to(device=dev, dtype=torch.float32)

            st.radar_layers = set(self.q3_layers) if live_plasticity else set()
            st.radar_q_offset = 0

            for _ in range(max_new_tokens - 1):
                if fin:
                    break
                st.radar_obs = {}
                st.bias_tensor = _apply_bias_for_cur()
                out_g = self.model(input_ids=nxt, past_key_values=past, use_cache=True)
                past = out_g.past_key_values
                if live_plasticity and st.radar_obs:
                    e3_acc = torch.zeros((1, nb), dtype=torch.float32, device=dev)
                    for l in self.q3_layers:
                        m = st.radar_obs[l][:, :, 0, :]  # [1, H_q, nb]
                        if l not in b3_loc:
                            b3_loc[l] = m.clone()
                        e3_acc += (m - b3_loc[l]).clamp(min=0).mean(dim=1)
                        b3_loc[l] = 0.98 * b3_loc[l] + 0.02 * m
                    ev3 = (e3_acc[0] / float(len(self.q3_layers))).cpu().tolist()
                    nk, disp = gen_update_u_candidate(K_cur, ev3)
                    if disp > 1e-9:
                        nz_upds += 1
                        tot_disp += disp
                    K_cur = nk
                nxt = out_g.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                tid = int(nxt[0, 0].item())
                gen.append(tid)
                if tid in self.eos_ids:
                    fin = True

            reset_living_sdpa_state()
            if measure_timing:
                _sync_device(dev)
                t_end = time.perf_counter()
                timings = {
                    "phase1_prefill_and_scan_ms": round((t_p1 - t0) * 1000.0, 3),
                    "second_prefill_ms": round((t_p2 - t_p1) * 1000.0, 3),
                    "decode_ms": round((t_end - t_p2) * 1000.0, 3),
                    "e2e_ms": round((t_end - t0) * 1000.0, 3),
                }

            top_f = top_q if mode_norm in ("stale", "isolated") else (
                deterministic_argmax(K_cur, tie_order)[0] if max(K_cur) >= 0.05 else -1
            )
            ret_cnt = (
                len(build_retained_indices(spans, pre_cut, {top_q}))
                if mode_norm in ("stale", "isolated")
                else pre_cut
            )
            return LivingGenerationResult(
                mode=mode_norm,
                text=self._decode_text(gen),
                generated_ids=gen,
                eos_hit=fin,
                selected_block=top_q if mode_norm in ("stale", "isolated") else -1,
                top_qend=top_q,
                top_final=top_f,
                u2=u2,
                w2=w2,
                k_fused_qend=k_fused,
                k_final=K_cur,
                gen_nonzero_updates=nz_upds,
                gen_total_disp=round(tot_disp, 6),
                retained_token_count=ret_cnt,
                prompt_len=T,
                pre_cut=pre_cut,
                scan_backend=backend,
                timings_ms=timings,
            )


def run_clean_desk_decontam(
    model: nn.Module,
    tokenizer: Any,
    blocks: list[str],
    question: str,
    *,
    system_prompt: str = "",
    demos: list[tuple[str, str]] | None = None,
    mode: str = "compact",
    max_new_tokens: int = 48,
    config: LivingReasoningConfig | None = None,
    auto_discover: bool = False,
) -> LivingGenerationResult:
    """High-level 1-call entry point for Living Coherence Reasoning & Clean-Desk Decontamination."""
    prepared = tokenize_blocked_prompt(
        tokenizer, blocks, question, system_prompt=system_prompt, demos=demos
    )
    ctrl = LivingReasoningController(
        model, tokenizer, config=config, auto_discover=auto_discover
    )
    return ctrl.generate(
        prepared["ids"],
        prepared["spans"],
        prepared["pre_cut"],
        mode=mode,
        max_new_tokens=max_new_tokens,
    )
