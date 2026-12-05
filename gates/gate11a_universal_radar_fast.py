#!/usr/bin/env python3
"""
Gate 11A (Fast Cross-Family Universal Radar Verification @ 16K):
Compares 5 geometric block radars head-to-head at k=4 (and k=8 for content_ir_only_box)
at 16K context (T_hist=16,388, F=16,128) on BOTH Qwen3-8B (QK-Norm) AND Llama-3.1-8B (NO QK-Norm):
  1. quest_lab_full_box  : standard Quest lab-frame [k_min, k_max] on ALL 128 dims
  2. lab_ir_only_box     : lab-frame [k_min, k_max] on IR dims ONLY (UV dropped)
  3. content_ir_only_box : EXACT block-centered content-frame [k_rel_min, k_rel_max] on IR dims ONLY
  4. ir_centroid_norm    : unit-norm-normalized key centroid on IR dims only
  5. ir_centroid_raw     : Gate 8 raw IR centroid baseline

Evaluates on 10 Single-Needles + 12 Multi-Needle queries (4x 3-needle) + 8 Adversarial 10-Decoy Needles + 6 WikiText-16K passages.
Usage: python gate11a_universal_radar_fast.py [llama|qwen3]
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama import modeling_llama
from transformers.models.qwen3 import modeling_qwen3


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (rotate_half(x) * sin)


def rope_cos_sin(inv_freq: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = pos.unsqueeze(-1) * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def fake_quant_kivi_4bit(k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    kf = k.float()
    kmin, kmax = kf.amin(dim=-2, keepdim=True), kf.amax(dim=-2, keepdim=True)
    ksc = (kmax - kmin).clamp_min(1e-8) / 15.0
    kq = torch.round((kf - kmin) / ksc).clamp(0.0, 15.0) * ksc + kmin
    vf = v.float()
    vmin, vmax = vf.amin(dim=-1, keepdim=True), vf.amax(dim=-1, keepdim=True)
    vsc = (vmax - vmin).clamp_min(1e-8) / 15.0
    vq = torch.round((vf - vmin) / vsc).clamp(0.0, 15.0) * vsc + vmin
    return kq.to(k.dtype), vq.to(v.dtype)


def fake_quant_4bit_lastdim(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    xmin, xmax = xf.amin(dim=-1, keepdim=True), xf.amax(dim=-1, keepdim=True)
    sc = (xmax - xmin).clamp_min(1e-8) / 15.0
    return (torch.round((xf - xmin) / sc).clamp(0.0, 15.0) * sc + xmin).to(x.dtype)


def load_wikitext_passages(tokenizer: Any, n_passages: int, seq_len: int) -> list[torch.Tensor]:
    ds_te = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    raw = "\n".join(t for t in ds_te["text"] if len(t.strip()) > 0)
    ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
    if len(ids) < n_passages * seq_len:
        ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
        raw += "\n" + "\n".join(t for t in ds_va["text"] if len(t.strip()) > 0)
        ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
    return [torch.tensor(ids[i * seq_len : (i + 1) * seq_len], dtype=torch.long) for i in range(n_passages)]


def compute_radar_stats(S: int, F_len: int, W: int, d_h: int, radar: str, k_unf: int, n_ir: int, B: int = 32) -> dict[str, float]:
    T_hist = S + F_len + W
    N_b = F_len // B
    native_bytes = T_hist * 2 * d_h * 2
    sw_bytes = (S + W) * 2 * d_h * 2
    unf_bytes = k_unf * B * (2 * d_h * 0.5)
    if radar in ("ir_centroid_raw", "ir_centroid_norm"):
        r_bytes = N_b * (n_ir * 0.5 + 4)
    elif radar in ("lab_ir_only_box", "content_ir_only_box"):
        r_bytes = N_b * (2 * n_ir * 0.5 + 8)
    else:
        r_bytes = N_b * (2 * d_h * 0.5 + 8)
    return dict(
        hot_vram_x=round(native_bytes / max(sw_bytes + r_bytes + unf_bytes, 1.0), 2),
        active_tok_x=round(T_hist / max(S + W + k_unf * B, 1), 2),
        radar_bytes_per_block=round(r_bytes / N_b, 1),
    )


def make_universal_radar_fwd(
    arch: str, radar: str, k_unf: int, inv_freq_gpu: torch.Tensor,
    S: int, F_len: int, W: int, n_kv: int, n_q: int, n_groups: int, d_h: int, pos_fold: torch.Tensor, B: int = 32,
):
    T_hist = S + F_len + W
    N_b = F_len // B
    rope_fn = modeling_qwen3.apply_rotary_pos_emb if arch == "qwen3" else modeling_llama.apply_rotary_pos_emb
    is_ir = (inv_freq_gpu * float(B - 1)) < (math.pi / 2.0)
    ir_mask = torch.cat([is_ir, is_ir], dim=0)

    pos_blk = pos_fold.reshape(N_b, B)
    pos_bar = pos_blk.mean(dim=1)
    cos_rel, sin_rel = rope_cos_sin(inv_freq_gpu, pos_blk - pos_bar.unsqueeze(1))
    cos_neg_bar, sin_neg_bar = rope_cos_sin(inv_freq_gpu, -pos_bar)
    cos_bar, sin_bar = rope_cos_sin(inv_freq_gpu, pos_bar)

    def fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        if arch == "qwen3":
            q_pre = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            k_pre = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        else:
            q_pre = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            k_pre = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        v_raw = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q_lab, k_lab = rope_fn(q_pre, k_pre, cos, sin)

        k_exp = k_lab.repeat_interleave(self.num_key_value_groups, dim=1)
        v_exp = v_raw.repeat_interleave(self.num_key_value_groups, dim=1)
        out_prefix = F.scaled_dot_product_attention(
            q_lab[:, :, : T_hist - 1, :], k_exp[:, :, : T_hist - 1, :], v_exp[:, :, : T_hist - 1, :], is_causal=True
        )

        q_dec = q_lab[:, :, T_hist - 1 :, :]
        L_dec = q_dec.shape[2]
        k_sink, v_sink = k_lab[:, :, :S, :], v_raw[:, :, :S, :]
        k_win, v_win = k_lab[:, :, S + F_len :, :], v_raw[:, :, S + F_len :, :]
        k_f_raw = k_lab[0, :, S : S + F_len]
        k_f_pre = k_pre[0, :, S : S + F_len]
        v_f_raw = v_raw[0, :, S : S + F_len]

        k_cold, v_cold = fake_quant_kivi_4bit(k_f_raw, v_f_raw)
        q_dec_g = q_dec[0].reshape(n_kv, n_groups, L_dec, d_h).float()

        if radar == "quest_lab_full_box":
            k_bf = k_f_raw.float().reshape(n_kv, N_b, B, d_h)
            k_min = fake_quant_4bit_lastdim(k_bf.amin(dim=2)).float()
            k_max = fake_quant_4bit_lastdim(k_bf.amax(dim=2)).float()
            qp = F.relu(q_dec_g); qn = q_dec_g - qp
            blk_score = ((torch.einsum("hgld,hnd->hgln", qp, k_max) + torch.einsum("hgld,hnd->hgln", qn, k_min)) * self.scaling).amax(dim=1)
        elif radar == "lab_ir_only_box":
            k_bf = torch.where(ir_mask.view(1, 1, 1, d_h), k_f_raw.float().reshape(n_kv, N_b, B, d_h), torch.zeros(1, device=q_dec.device))
            k_min = fake_quant_4bit_lastdim(k_bf.amin(dim=2)).float()
            k_max = fake_quant_4bit_lastdim(k_bf.amax(dim=2)).float()
            qp = F.relu(q_dec_g); qn = q_dec_g - qp
            blk_score = ((torch.einsum("hgld,hnd->hgln", qp, k_max) + torch.einsum("hgld,hnd->hgln", qn, k_min)) * self.scaling).amax(dim=1)
        elif radar == "content_ir_only_box":
            kp_bf = k_f_pre.float().reshape(n_kv, N_b, B, d_h)
            k_rel = apply_rope(kp_bf, cos_rel.unsqueeze(0), sin_rel.unsqueeze(0))
            k_rel_ir = torch.where(ir_mask.view(1, 1, 1, d_h), k_rel, torch.zeros_like(k_rel))
            k_min = fake_quant_4bit_lastdim(k_rel_ir.amin(dim=2)).float()
            k_max = fake_quant_4bit_lastdim(k_rel_ir.amax(dim=2)).float()
            scores_l = []
            c_nb = cos_neg_bar.view(1, 1, 1, N_b, d_h)
            s_nb = sin_neg_bar.view(1, 1, 1, N_b, d_h)
            kmin_e = k_min.view(n_kv, 1, 1, N_b, d_h)
            kmax_e = k_max.view(n_kv, 1, 1, N_b, d_h)
            for ls in range(0, L_dec, 8):
                le = min(L_dec, ls + 8)
                qc = q_dec_g[:, :, ls:le, :].unsqueeze(3)
                qc_rot = (qc * c_nb) + (rotate_half(qc) * s_nb)
                qp = F.relu(qc_rot); qn = qc_rot - qp
                ub = ((qp * kmax_e) + (qn * kmin_e)).sum(dim=-1) * self.scaling
                scores_l.append(ub.amax(dim=1))
            blk_score = torch.cat(scores_l, dim=1)
        elif radar in ("ir_centroid_raw", "ir_centroid_norm"):
            kp_bf = k_f_pre.float().reshape(n_kv, N_b, B, d_h)
            if radar == "ir_centroid_norm":
                kp_ir = torch.where(ir_mask.view(1, 1, 1, d_h), kp_bf, torch.zeros_like(kp_bf))
                norms = kp_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                kc_bar = (kp_ir / norms).mean(dim=2) * norms.mean(dim=2)
            else:
                kc_bar = kp_bf.mean(dim=2)
            k_ir = apply_rope(kc_bar, cos_bar.unsqueeze(0), sin_bar.unsqueeze(0))
            k_ir = torch.where(ir_mask.view(1, 1, d_h), k_ir, torch.zeros_like(k_ir))
            k_ir_q = fake_quant_4bit_lastdim(k_ir).float()
            blk_score = (torch.einsum("hgld,hnd->hgln", q_dec_g, k_ir_q) * self.scaling).amax(dim=1)
        else:
            raise ValueError(radar)

        top_blk = torch.topk(blk_score, k=k_unf, dim=-1).indices
        h_idx = torch.arange(n_kv, device=q_dec.device).view(n_kv, 1, 1)
        k_unf_t = k_cold.reshape(n_kv, N_b, B, d_h)[h_idx, top_blk].reshape(n_kv, L_dec, k_unf * B, d_h)
        v_unf_t = v_cold.reshape(n_kv, N_b, B, d_h)[h_idx, top_blk].reshape(n_kv, L_dec, k_unf * B, d_h)

        k_sw = torch.cat([k_sink, k_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
        v_sw = torch.cat([v_sink, v_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
        L_sw = k_sw.shape[2]
        sc_sw = torch.matmul(q_dec.float(), k_sw.float().transpose(-2, -1)) * self.scaling
        dec_start_sw = S + (W - 1)
        sc_sw[0, :, :, dec_start_sw : dec_start_sw + L_dec] += torch.triu(torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device), diagonal=1)
        sc_unf = (torch.einsum("hgld,hlud->hglu", q_dec_g, k_unf_t.float()) * self.scaling).reshape(1, n_q, L_dec, k_unf * B)
        probs = F.softmax(torch.cat([sc_sw, sc_unf], dim=-1), dim=-1).to(v_sw.dtype)
        out_sw = torch.matmul(probs[:, :, :, :L_sw], v_sw)
        out_unf = torch.einsum("hglu,hlud->hgld", probs[:, :, :, L_sw:].reshape(n_kv, n_groups, L_dec, k_unf * B).float(), v_unf_t.float()).to(v_sw.dtype).reshape(1, n_q, L_dec, d_h)
        out_all = torch.cat([out_prefix, out_sw + out_unf], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(out_all), None

    return fwd


def run_one_model(tag: str, device: torch.device) -> dict[str, Any]:
    t0 = time.time()
    if tag == "llama":
        model_id, arch = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "llama"
    else:
        model_id, arch = "Qwen/Qwen3-8B", "qwen3"

    S, F_len, W, T_eval = 4, 16128, 256, 64
    T_hist = S + F_len + W
    print(f"=== GATE 11A FAST UNIVERSAL RADAR ({model_id}, T_hist={T_hist}) ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()

    cfg = model.config
    n_kv, n_q = cfg.num_key_value_heads, cfg.num_attention_heads
    n_groups = n_q // n_kv
    d_h = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    inv_freq = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)
    n_ir = int(((inv_freq * 31.0) < (math.pi / 2.0)).sum().item()) * 2

    passages = load_wikitext_passages(tokenizer, n_passages=6, seq_len=T_hist + T_eval)
    rng = np.random.default_rng(137)

    single_p = []
    for i in range(10):
        code = str(int(rng.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        hist = passages[i % len(passages)].tolist()[:T_hist]
        ins = S + int((0.05 + 0.90 * i / 9.0) * (F_len - len(n_ids) - 128))
        hist = hist[:ins] + n_ids + hist[ins + len(n_ids) :]
        hist = hist[: T_hist - len(q_ids)] + q_ids
        single_p.append((torch.tensor(hist + a_ids, dtype=torch.long), len(a_ids)))

    multi_p = []
    for i in range(4):
        cs = [str(int(rng.integers(1000, 9999))) for _ in range(3)]
        hist_b = passages[i % len(passages)].tolist()[:T_hist]
        for depth, nm, c in zip([0.20, 0.50, 0.80], ["Alpha", "Beta", "Gamma"], cs):
            n_ids = tokenizer(f"\nVault record {nm.upper()}: passcode for {nm} is {c}.\n", add_special_tokens=False)["input_ids"]
            ins = S + int(depth * (F_len - len(n_ids) - 128))
            hist_b = hist_b[:ins] + n_ids + hist_b[ins + len(n_ids) :]
        for nm, c in zip(["Alpha", "Beta", "Gamma"], cs):
            q_ids = tokenizer(f"\nQuestion: What is the passcode for {nm}?\nThe passcode for {nm} is ", add_special_tokens=False)["input_ids"]
            a_ids = tokenizer(c, add_special_tokens=False)["input_ids"]
            hist = hist_b[: T_hist - len(q_ids)] + q_ids
            multi_p.append((torch.tensor(hist + a_ids, dtype=torch.long), len(a_ids)))

    decoy_p = []
    for i in range(8):
        true_code = str(int(rng.integers(10000, 99999)))
        hist_b = passages[i % len(passages)].tolist()[:T_hist]
        ts = i % 10
        for slot in range(10):
            depth = 0.06 + 0.86 * (slot / 9.0)
            txt = f"\nSecurity log entry: the FINAL verified authorization code is {true_code}.\n" if slot == ts else f"\nSecurity log entry: obsolete draft code #{slot+1} was {int(rng.integers(10000, 99999))} (revoked).\n"
            n_ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
            ins = S + int(depth * (F_len - len(n_ids) - 128))
            hist_b = hist_b[:ins] + n_ids + hist_b[ins + len(n_ids) :]
        q_ids = tokenizer("\nQuestion: Ignore revoked draft codes. What is the FINAL verified authorization code?\nThe FINAL verified authorization code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(true_code, add_special_tokens=False)["input_ids"]
        hist = hist_b[: T_hist - len(q_ids)] + q_ids
        decoy_p.append((torch.tensor(hist + a_ids, dtype=torch.long), len(a_ids)))

    exact_wt = []
    for tok in passages:
        with torch.inference_mode():
            l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
        tgt = tok[T_hist : T_hist + T_eval].cpu()
        exact_wt.append((F.softmax(l, dim=-1), F.log_softmax(l, dim=-1), tgt, float(F.cross_entropy(l, tgt).item())))

    def eval_probes(plist):
        hits = []
        for tok, al in plist:
            with torch.inference_mode():
                l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
            tgt = tok[T_hist : T_hist + al].cpu()
            hits.append(1.0 if bool((l.argmax(-1) == tgt).all().item()) else 0.0)
        return float(np.mean(hits))

    e1, e3, edec = eval_probes(single_p), eval_probes(multi_p), eval_probes(decoy_p)
    print(f"  EXACT BASELINE: 1N={100*e1:5.1f}% | 3N={100*e3:5.1f}% | 10-DECOY={100*edec:5.1f}% | WT_NLL={np.mean([x[3] for x in exact_wt]):.4f}", flush=True)

    attn_cls = modeling_qwen3.Qwen3Attention if arch == "qwen3" else modeling_llama.LlamaAttention
    configs = [
        ("quest_lab_full_box", 4),
        ("lab_ir_only_box", 4),
        ("content_ir_only_box", 4),
        ("content_ir_only_box", 8),
        ("ir_centroid_norm", 4),
        ("ir_centroid_raw", 4),
    ]
    arms_out = dict(exact_full_kv=dict(one_needle=e1, three_needle=e3, decoy10_needle=edec, wt_delta_nll=0.0, wt_kl=0.0))
    for radar, k_u in configs:
        ta = time.time()
        st = compute_radar_stats(S, F_len, W, d_h, radar, k_u, n_ir)
        fwd = make_universal_radar_fwd(arch, radar, k_u, inv_freq, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold)
        with patch.object(attn_cls, "forward", fwd):
            a1, a3, ad = eval_probes(single_p), eval_probes(multi_p), eval_probes(decoy_p)
            dnlls, kls = [], []
            for pi, tok in enumerate(passages):
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
                ep, elp, tgt, enll = exact_wt[pi]
                dnlls.append(float(F.cross_entropy(l, tgt).item()) - enll)
                kls.append(float((ep * (elp - F.log_softmax(l, dim=-1))).sum(dim=-1).mean().item()))
        key = f"{radar}_k{k_u}"
        arms_out[key] = dict(
            **st,
            one_needle=round(a1, 4), three_needle=round(a3, 4), decoy10_needle=round(ad, 4),
            wt_delta_nll=round(float(np.mean(dnlls)), 5), wt_kl=round(float(np.mean(kls)), 5),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  {key:26s} | hot={st['hot_vram_x']:5.1f}x ({st['radar_bytes_per_block']:5.1f}B/blk) | "
            f"1N={100*a1:5.1f}% | 3N={100*a3:5.1f}% | 10-DECOY={100*ad:5.1f}% | "
            f"WT ΔNLL={np.mean(dnlls):+.4f} KL={np.mean(kls):.4f} ({time.time()-ta:.1f}s)",
            flush=True,
        )
    del model; gc.collect(); torch.cuda.empty_cache()
    out = dict(model_id=model_id, arch=arch, T_hist=T_hist, ir_dims=n_ir, elapsed_sec=round(time.time() - t0, 1), arms=arms_out)
    out_p = Path(f"/content/gate11a_universal_radar_{tag}.json")
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_target = os.environ.get("GATE11A_MODEL", "").strip().lower()
    if env_target in ("llama", "qwen3", "both"):
        target = env_target
    elif len(sys.argv) > 1 and sys.argv[1] in ("llama", "qwen3", "both"):
        target = sys.argv[1]
    else:
        target = "llama"
    print(f"[Gate 11A] Selected target={target!r} (env={env_target!r}, argv={sys.argv})", flush=True)
    if target == "both":
        run_one_model("llama", device)
        run_one_model("qwen3", device)
    else:
        run_one_model(target, device)


if __name__ == "__main__":
    main()
