"""Head-to-Head RULER Multi-Hop Variable Tracking (VT): Single-Pass KV vs. Blind Sink-Free Wavefront Relay.

Evaluates 4-hop Variable Tracking (`VAR X1 = N; VAR X2 = X1; VAR X3 = X2; VAR X4 = X3`)
buried inside 4,096 tokens of real PG-19 books (seed=2026 so trials 0..2 match
`bench_ruler_honest.py` bit-identically, plus unseen trials 3..7 -> n=8 total).

CRITICAL SCIENTIFIC INTEGRITY:
  - Wavefront Relay receives ZERO oracle span boundaries: the 4,096-token document is sliced
    into 100% BLIND uniform fixed blocks (B=32 and B=64), identically to FoldKVCache / Quest.
  - Entity-lock Q2 layers are discovered automatically once via task-disjoint synthetic
    `discover_living_bands(model, tokenizer)` (zero domain overlap, zero training).
  - Clean-desk compaction applies `seam_overlap=8` ONLY after blind routing completes.

Compares 6 arms on identical prompts:
  1. exact_full_kv               : Uncompressed 4,096-token BF16 attention
  2. window_only_k0              : Sinks + sliding window W=256 only (zero-leakage floor)
  3. quest_fp16_k8               : Published unquantized FP16 Quest (512 B/head/blk, k=8)
  4. foldkv_v04_adaptive_k16     : Single-pass v0.4 depth-adaptive Pre-RoPE IR + halo (73.3 B/blk, k=16)
  5. wavefront_clean_desk_b32    : Blind B=32 blocks + 4-hop Wavefront Relay + Clean-Desk (seam=±8)
  6. wavefront_clean_desk_b64    : Blind B=64 blocks + 4-hop Wavefront Relay + Clean-Desk (seam=±8)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from coherence_llm.living import discover_living_bands, run_wavefront_clean_desk
from coherence_llm.memory.hooks import _apply_norm_tensor
from coherence_llm.memory.quant import pack_kivi_groupwise, quantize_4bit_clean, quantize_nbit_clean, unpack_kivi_groupwise
from coherence_llm.memory.rope import apply_rope, invert_rope, rope_cos_sin
from coherence_llm.model_adapter import compute_rope_ir_mask, extract_inv_freq, get_attention_module, get_transformer_layers
from gates.bench_ruler_honest import (
    _dedup_halo_scores,
    _fallback_filler_text,
    _load_model,
    _pick_device,
    _score_recall,
    build_ruler_tasks,
)


def _find_hop_positions(tok: Any, hist_ids: list[int], targets: list[str]) -> list[int]:
    """Locate approximate token index of each VAR target inside hist_ids for diagnostic hit-rate accounting only."""
    found: list[int] = []
    for name in targets:
        needle_ids = tok.encode(f"VAR {name}", add_special_tokens=False)
        pos = -1
        for i in range(len(hist_ids) - len(needle_ids) + 1):
            if hist_ids[i : i + len(needle_ids)] == needle_ids:
                pos = i
                break
        if pos < 0:
            # Fallback to bare variable token match
            sub = tok.encode(f" {name}", add_special_tokens=False)
            for i in range(len(hist_ids) - len(sub) + 1):
                if hist_ids[i : i + len(sub)] == sub:
                    pos = i
                    break
        found.append(pos)
    return found


def main() -> int:
    p = argparse.ArgumentParser(description="RULER VT 4-Hop Wavefront Relay vs Single-Pass KV Benchmark")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B")
    p.add_argument("--corpus", default="", help="Optional path to real text corpus (e.g. PG-19); falls back to built-in prose if omitted")
    p.add_argument("--hist-len", type=int, default=4096)
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--n-trials", type=int, default=8)
    p.add_argument("--cold-bits", type=int, default=3)
    p.add_argument("--output", default="results/ruler_vt_wavefront_qwen25_7b_apple_silicon.json")
    args = p.parse_args()

    device = _pick_device("auto")
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    corpus_text = Path(args.corpus).read_text(errors="ignore") if (args.corpus and Path(args.corpus).exists()) else _fallback_filler_text()

    t0 = time.perf_counter()
    print(f"=== RULER 4-Hop Variable Tracking: Wavefront Relay vs Single-Pass KV ({args.model}, n={args.n_trials}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = _load_model(args.model, device, dtype)

    # 1. Task-disjoint one-time geometric band discovery (zero domain overlap!)
    band_report = discover_living_bands(model, tok, k_q2=4, k_q3=4, head_agg="top2")
    print(
        f"  [Band Discovery] Q2 entity-lock layers={band_report.q2_layers} "
        f"(hits={band_report.q2_hits}) in {band_report.discover_sec:.2f}s",
        flush=True,
    )

    # 2. Build bit-exact seed=2026 RULER vt_multihop trials (trials 0..2 identical to bench_ruler_honest.py)
    all_tasks = build_ruler_tasks(
        tok, corpus_text,
        hist_len=args.hist_len, window_size=args.window_size, sink_tokens=4, n_per_task=args.n_trials, seed=2026,
    )
    vt_items = all_tasks["vt_multihop"]

    layers = get_transformer_layers(model)
    n_layers = len(layers)
    cfg = model.config
    n_q = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_q))
    n_groups = n_q // n_kv
    d_h = int(getattr(cfg, "head_dim", cfg.hidden_size // n_q))
    inv_freq = extract_inv_freq(model).to(device=device, dtype=torch.float32)
    block_size = 32
    sink_tokens = 4
    ir_mask = compute_rope_ir_mask(inv_freq, d_h, block_size=block_size).to(device=device)
    env_cut = math.ceil(n_layers / 3)

    sp_arms = [
        ("exact_full_kv", "exact", 0),
        ("window_only_k0", "window", 0),
        ("quest_fp16_k8", "quest_fp16", 8),
        ("foldkv_v04_adaptive_k16", "adaptive_halo", 16),
    ]
    wf_arms = [
        ("wavefront_clean_desk_b32", 32, 8),
        ("wavefront_clean_desk_b64", 64, 8),
    ]
    all_arm_names = [a[0] for a in sp_arms] + [a[0] for a in wf_arms]

    recalls: dict[str, list[float]] = {a: [] for a in all_arm_names}
    outputs: dict[str, list[str]] = {a: [] for a in all_arm_names}
    wf_chain_diag: dict[str, list[dict[str, Any]]] = {a[0]: [] for a in wf_arms}

    for item in vt_items:
        hist_ids_list = item["hist_ids"]
        q_ids_list = item["q_ids"]
        targets = item["targets"]
        max_new = int(item["max_new_tokens"])
        L_hist = len(hist_ids_list)
        L_q = len(q_ids_list)
        hop_positions = _find_hop_positions(tok, hist_ids_list, targets)

        # --- Single-pass KV arms ---
        hist_t = torch.tensor([hist_ids_list], device=device, dtype=torch.long)
        q_t = torch.tensor([q_ids_list], device=device, dtype=torch.long)
        with torch.inference_mode():
            out_h = model(input_ids=hist_t, use_cache=True)
            pkv = out_h.past_key_values
            hist_k = [pkv.layers[l].keys[:, :, :L_hist, :].detach().clone() for l in range(n_layers)]
            hist_v = [pkv.layers[l].values[:, :, :L_hist, :].detach().clone() for l in range(n_layers)]
            del out_h, pkv

            n_arch = ((L_hist - sink_tokens - args.window_size) // block_size) * block_size
            arch_end = sink_tokens + n_arch
            win_start = arch_end
            n_blk = n_arch // block_size

            pos_arch = torch.arange(sink_tokens, arch_end, device=device, dtype=torch.float32)
            cos_a, sin_a = rope_cos_sin(inv_freq, pos_arch)
            cos_a = cos_a.view(1, 1, n_arch, d_h)
            sin_a = sin_a.view(1, 1, n_arch, d_h)
            mean_pos = pos_arch.view(n_blk, block_size).mean(dim=1)
            cos_b, sin_b = rope_cos_sin(inv_freq, mean_pos)
            cos_b = cos_b.view(1, 1, n_blk, d_h)
            sin_b = sin_b.view(1, 1, n_blk, d_h)

            layer_state: list[dict[str, Any]] = []
            for l in range(n_layers):
                k_all, v_all = hist_k[l], hist_v[l]
                k_sw = torch.cat([k_all[:, :, :sink_tokens, :], k_all[:, :, win_start:, :]], dim=2)
                v_sw = torch.cat([v_all[:, :, :sink_tokens, :], v_all[:, :, win_start:, :]], dim=2)
                k_arch = k_all[:, :, sink_tokens:arch_end, :]
                v_arch = v_all[:, :, sink_tokens:arch_end, :]

                packed = pack_kivi_groupwise(k_arch, v_arch, n_bits=args.cold_bits, group_size=64, offload_to_cpu=False)
                k_cold_flat, v_cold_flat = unpack_kivi_groupwise(packed, device=device, dtype=k_all.dtype)
                k_cold = k_cold_flat.view(1, n_kv, n_blk, block_size, d_h)
                v_cold = v_cold_flat.view(1, n_kv, n_blk, block_size, d_h)

                k_lab_blk = k_arch.float().view(1, n_kv, n_blk, block_size, d_h)
                q_min = k_lab_blk.amin(dim=3).to(torch.float16).float()
                q_max = k_lab_blk.amax(dim=3).to(torch.float16).float()

                k_pre = invert_rope(k_arch.float(), cos_a, sin_a).view(1, n_kv, n_blk, block_size, d_h)
                k_pre_ir = torch.where(ir_mask.view(1, 1, 1, 1, d_h), k_pre, torch.zeros_like(k_pre))
                norms = k_pre_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                c_pre = (k_pre_ir / norms).mean(dim=3) * norms.mean(dim=3)
                c_lab = apply_rope(c_pre, cos_b, sin_b)
                c_ir_4b = quantize_4bit_clean(c_lab, mask=ir_mask, mode="nearest").float()

                st_l: dict[str, Any] = {
                    "k_full": k_all, "v_full": v_all,
                    "k_sw": k_sw, "v_sw": v_sw,
                    "k_cold": k_cold, "v_cold": v_cold,
                    "k_cold_flat": k_cold_flat, "v_cold_flat": v_cold_flat,
                    "q_min": q_min, "q_max": q_max,
                    "c_ir_4b": c_ir_4b,
                }
                if l < env_cut:
                    k_ir_mp = apply_rope(k_pre_ir, cos_b.unsqueeze(3), sin_b.unsqueeze(3))
                    st_l["env_min"] = quantize_nbit_clean(k_ir_mp.amin(dim=3), mask=ir_mask, n_bits=4, mode="floor").float()
                    st_l["env_max"] = quantize_nbit_clean(k_ir_mp.amax(dim=3), mask=ir_mask, n_bits=4, mode="ceil").float()
                layer_state.append(st_l)
            del hist_k, hist_v

            for arm_name, selector, k_unfold in sp_arms:
                dyn_k: list[torch.Tensor | None] = [None] * n_layers
                dyn_v: list[torch.Tensor | None] = [None] * n_layers

                def _make_fwd(layer_idx: int, attn_mod: Any, st: dict[str, Any]):
                    scaling = getattr(attn_mod, "scaling", 1.0 / math.sqrt(d_h))

                    def _fwd(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, cache_position=None, **kw):
                        B_sz, L_cur, _ = hidden_states.shape
                        q = attn_mod.q_proj(hidden_states).view(B_sz, L_cur, n_q, d_h).transpose(1, 2)
                        k_new = attn_mod.k_proj(hidden_states).view(B_sz, L_cur, n_kv, d_h).transpose(1, 2)
                        v_new = attn_mod.v_proj(hidden_states).view(B_sz, L_cur, n_kv, d_h).transpose(1, 2)
                        if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
                            q = _apply_norm_tensor(attn_mod.q_norm, q)
                        if hasattr(attn_mod, "k_norm") and attn_mod.k_norm is not None:
                            k_new = _apply_norm_tensor(attn_mod.k_norm, k_new)
                        if position_embeddings is not None:
                            cos_c, sin_c = position_embeddings
                            cos_c = cos_c.unsqueeze(1).to(dtype=q.dtype)
                            sin_c = sin_c.unsqueeze(1).to(dtype=q.dtype)
                        else:
                            pos_c = cache_position.to(device=device, dtype=torch.float32)
                            cos_c, sin_c = rope_cos_sin(inv_freq, pos_c)
                            cos_c = cos_c.view(1, 1, L_cur, d_h).to(dtype=q.dtype)
                            sin_c = sin_c.view(1, 1, L_cur, d_h).to(dtype=q.dtype)
                        q_lab = apply_rope(q, cos_c, sin_c)
                        k_lab_new = apply_rope(k_new, cos_c, sin_c)
                        if dyn_k[layer_idx] is None:
                            dyn_k[layer_idx], dyn_v[layer_idx] = k_lab_new, v_new
                        else:
                            dyn_k[layer_idx] = torch.cat([dyn_k[layer_idx], k_lab_new], dim=2)
                            dyn_v[layer_idx] = torch.cat([dyn_v[layer_idx], v_new], dim=2)
                        k_suf, v_suf = dyn_k[layer_idx], dyn_v[layer_idx]
                        assert k_suf is not None and v_suf is not None

                        if selector == "exact":
                            k_cat = torch.cat([st["k_full"], k_suf], dim=2)
                            v_cat = torch.cat([st["v_full"], v_suf], dim=2)
                            k_exp = k_cat.repeat_interleave(n_groups, dim=1) if n_groups > 1 else k_cat
                            v_exp = v_cat.repeat_interleave(n_groups, dim=1) if n_groups > 1 else v_cat
                            sc = torch.matmul(q_lab.float(), k_exp.float().transpose(-2, -1)) * scaling
                            if L_cur > 1:
                                n_pre = k_cat.shape[2] - L_cur
                                cm = torch.triu(torch.ones(L_cur, L_cur, device=device, dtype=torch.bool), diagonal=1)
                                sc[:, :, :, n_pre:].masked_fill_(cm.view(1, 1, L_cur, L_cur), -1e9)
                            probs = F.softmax(sc, dim=-1).to(dtype=v_exp.dtype)
                            out = torch.matmul(probs, v_exp).transpose(1, 2).contiguous().view(B_sz, L_cur, n_q * d_h)
                            return attn_mod.o_proj(out), None

                        k_base = torch.cat([st["k_sw"], k_suf], dim=2)
                        v_base = torch.cat([st["v_sw"], v_suf], dim=2)
                        k_b_exp = k_base.repeat_interleave(n_groups, dim=1) if n_groups > 1 else k_base
                        v_b_exp = v_base.repeat_interleave(n_groups, dim=1) if n_groups > 1 else v_base
                        sc_base = torch.matmul(q_lab.float(), k_b_exp.float().transpose(-2, -1)) * scaling
                        if L_cur > 1:
                            n_pre = k_base.shape[2] - L_cur
                            cm = torch.triu(torch.ones(L_cur, L_cur, device=device, dtype=torch.bool), diagonal=1)
                            sc_base[:, :, :, n_pre:].masked_fill_(cm.view(1, 1, L_cur, L_cur), -1e9)
                        if selector == "window":
                            probs = F.softmax(sc_base, dim=-1).to(dtype=v_b_exp.dtype)
                            out = torch.matmul(probs, v_b_exp).transpose(1, 2).contiguous().view(B_sz, L_cur, n_q * d_h)
                            return attn_mod.o_proj(out), None

                        k_eff = min(k_unfold, n_blk)
                        q_g = q_lab.float().view(B_sz, n_kv, n_groups, L_cur, d_h)
                        if selector == "quest_fp16":
                            qp = F.relu(q_g); qn = q_g - qp
                            sc_blk = (torch.einsum("bhgld,bhnd->bhgln", qp, st["q_max"]) + torch.einsum("bhgld,bhnd->bhgln", qn, st["q_min"])) * scaling
                        elif layer_idx < env_cut:
                            qp = F.relu(q_g); qn = q_g - qp
                            sc_blk = (torch.einsum("bhgld,bhnd->bhgln", qp, st["env_max"]) + torch.einsum("bhgld,bhnd->bhgln", qn, st["env_min"])) * scaling
                        else:
                            sc_blk = torch.einsum("bhgld,bhnd->bhgln", q_g, st["c_ir_4b"]) * scaling
                        top_idx = torch.topk(sc_blk.amax(dim=2), k=k_eff, dim=-1).indices
                        if selector == "adaptive_halo":
                            sc_u, v_u_exp = _dedup_halo_scores(
                                st["k_cold_flat"], st["v_cold_flat"], top_idx,
                                block_size=block_size, halo=8, n_arch=n_arch,
                                q_lab=q_lab, n_groups=n_groups, scaling=scaling,
                            )
                        else:
                            h_idx = torch.arange(n_kv, device=device).view(n_kv, 1, 1)
                            k_u = st["k_cold"][0][h_idx, top_idx[0]].view(1, n_kv, L_cur, k_eff * block_size, d_h)
                            v_u = st["v_cold"][0][h_idx, top_idx[0]].view(1, n_kv, L_cur, k_eff * block_size, d_h)
                            k_u_exp = k_u.repeat_interleave(n_groups, dim=1) if n_groups > 1 else k_u
                            v_u_exp = v_u.repeat_interleave(n_groups, dim=1) if n_groups > 1 else v_u
                            sc_u = torch.einsum("bhld,bhlud->bhlu", q_lab.float(), k_u_exp.float()) * scaling
                        probs = F.softmax(torch.cat([sc_base, sc_u], dim=-1), dim=-1).to(dtype=v_b_exp.dtype)
                        n_b = k_base.shape[2]
                        out = (torch.matmul(probs[..., :n_b], v_b_exp) + torch.einsum("bhlu,bhlud->bhld", probs[..., n_b:], v_u_exp))
                        out = out.transpose(1, 2).contiguous().view(B_sz, L_cur, n_q * d_h)
                        return attn_mod.o_proj(out), None

                    return _fwd

                orig_fwds = []
                for l in range(n_layers):
                    attn = get_attention_module(layers[l])
                    orig_fwds.append((attn, attn.forward))
                    attn.forward = _make_fwd(l, attn, layer_state[l])
                try:
                    q_pos = torch.arange(L_hist, L_hist + L_q, device=device, dtype=torch.long).unsqueeze(0)
                    out_q = model(input_ids=q_t, position_ids=q_pos, cache_position=q_pos[0], use_cache=False)
                    nxt = int(out_q.logits[0, -1].argmax().item())
                    gen_ids = [nxt]
                    cur_pos = L_hist + L_q
                    eos_id = getattr(tok, "eos_token_id", None)
                    for step_i in range(max_new - 1):
                        if eos_id is not None and nxt == eos_id:
                            break
                        if step_i >= 4 and "\n" in tok.decode([nxt], skip_special_tokens=True):
                            break
                        inp = torch.tensor([[nxt]], device=device, dtype=torch.long)
                        p_t = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
                        out_g = model(input_ids=inp, position_ids=p_t, cache_position=p_t[0], use_cache=False)
                        nxt = int(out_g.logits[0, -1].argmax().item())
                        gen_ids.append(nxt)
                        cur_pos += 1
                finally:
                    for attn, ofwd in orig_fwds:
                        attn.forward = ofwd
                txt = tok.decode(gen_ids, skip_special_tokens=True)
                recalls[arm_name].append(_score_recall(txt, targets))
                outputs[arm_name].append(txt[:100].replace("\n", " "))
            del layer_state

        # --- Blind Wavefront Clean-Desk arms (100% uniform fixed blind blocks, ZERO oracle spans!) ---
        full_prompt_ids = hist_ids_list + q_ids_list
        for wf_name, wf_b, wf_seam in wf_arms:
            # Uniform blind segmentation across [sink_tokens, L_hist)
            spans = [(s, min(s + wf_b, L_hist)) for s in range(sink_tokens, L_hist, wf_b)]
            res_wf = run_wavefront_clean_desk(
                model, tok, full_prompt_ids, spans,
                doc_start=sink_tokens, pre_cut=L_hist,
                q2_layers=band_report.q2_layers,
                n_hops=4, wave2_branch=2, seam_overlap=wf_seam,
                head_agg="top2", max_new_tokens=max_new,
            )
            eos_id = getattr(tok, "eos_token_id", None)
            wf_gen: list[int] = []
            for step_i, tid in enumerate(res_wf["generated_ids"]):
                wf_gen.append(tid)
                if eos_id is not None and tid == eos_id:
                    break
                if step_i >= 4 and "\n" in tok.decode([tid], skip_special_tokens=True):
                    break
            txt = tok.decode(wf_gen, skip_special_tokens=True)
            recalls[wf_name].append(_score_recall(txt, targets))
            outputs[wf_name].append(txt[:100].replace("\n", " "))
            # Check how many of the 4 true VAR hop positions landed inside retained clean-desk tokens!
            ret_set = set(res_wf["retained_token_indices"])
            hops_covered = sum(1 for p in hop_positions if p >= 0 and p in ret_set)
            wf_chain_diag[wf_name].append({
                "trial": item["idx"],
                "targets": targets,
                "hops_covered_of_4": hops_covered,
                "retained_doc_tokens": res_wf["retained_doc_tokens"],
                "compression_ratio": round(L_hist / max(1, res_wf["retained_doc_tokens"]), 2),
                "n_selected_blocks": len(res_wf["selected_segments"]),
                "recall": recalls[wf_name][-1],
            })

        if device.type == "mps":
            torch.mps.empty_cache()

        print(
            f"  [Trial {item['idx']}] targets={targets} | "
            + " | ".join(f"{a}={recalls[a][-1]*100:4.0f}%" for a in all_arm_names),
            flush=True,
        )

    summary = {
        "benchmark": "ruler_vt_4hop_wavefront_vs_singlepass",
        "model": args.model,
        "device": str(device),
        "dtype": str(dtype),
        "hist_len": args.hist_len,
        "window_size": args.window_size,
        "n_trials": args.n_trials,
        "cold_bits": args.cold_bits,
        "band_discovery": {
            "q2_layers": list(band_report.q2_layers),
            "q3_layers": list(band_report.q3_layers),
            "q2_hits": list(band_report.q2_hits),
            "discover_sec": round(band_report.discover_sec, 2),
        },
        "arms": {},
        "wavefront_chain_diagnostics": wf_chain_diag,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    print("\n=== FINAL RULER 4-HOP VARIABLE TRACKING SUMMARY ===", flush=True)
    for a in all_arm_names:
        vals = recalls[a]
        mean_r = round(sum(vals) / max(1, len(vals)), 4)
        exact_all = sum(1 for v in vals if v >= 0.9999)
        entry: dict[str, Any] = {
            "mean_recall": mean_r,
            "exact_4of4_trials": exact_all,
            "n_trials": len(vals),
            "per_trial_recall": vals,
            "sample_outputs_t0_t2": outputs[a][:3],
        }
        if a in wf_chain_diag:
            ds = wf_chain_diag[a]
            entry["mean_hops_discovered_of_4"] = round(sum(d["hops_covered_of_4"] for d in ds) / max(1, len(ds)), 2)
            entry["all_4_hops_discovered_trials"] = sum(1 for d in ds if d["hops_covered_of_4"] == 4)
            entry["mean_retained_doc_tokens"] = round(sum(d["retained_doc_tokens"] for d in ds) / max(1, len(ds)), 1)
            entry["mean_clean_desk_compression"] = round(sum(d["compression_ratio"] for d in ds) / max(1, len(ds)), 2)
        summary["arms"][a] = entry
        extra = ""
        if "mean_hops_discovered_of_4" in entry:
            extra = (
                f" | hops_found={entry['mean_hops_discovered_of_4']}/4 "
                f"(4/4 in {entry['all_4_hops_discovered_trials']}/{len(vals)}) "
                f"| kept={entry['mean_retained_doc_tokens']:.0f}/{args.hist_len} tok ({entry['mean_clean_desk_compression']:.1f}x)"
            )
        print(f"  {a:28s}: recall={mean_r*100:5.1f}% (exact 4/4: {exact_all}/{len(vals)}){extra}", flush=True)

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"Saved -> {out_p} in {summary['elapsed_s']}s", flush=True)

    del model
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
