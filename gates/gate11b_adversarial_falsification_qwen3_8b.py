#!/usr/bin/env python3
"""
Gate 11B: Ruthless Adversarial Falsification of Gate 9 (UV-only QK SVD) & Gate 10 (40% MLP Core)
on Qwen/Qwen3-8B.

Explicitly attempts to BREAK our own headline findings with non-extractive & generative benchmarks:
  1. Non-extractive Open-Book Yes/No Reasoning: 250 `google/boolq` validation items
     (answer is strictly Yes/No — CANNOT be copied verbatim from the passage!).
  2. Generative GSM8K Exact-Match Math: 50 official GSM8K test problems, greedy-decoded
     chain-of-thought (`max_new_tokens=192`) with exact final numerical answer verification!
  3. 16 Buried 8K Passkey Needles WITH BOTH Exact Full-KV AND our new Pre-RoPE Content-Frame
     IR-Only Bounding Box Radar (`content_ir_only_box`, k=4 -> ~23x hot GPU shrink!).

Compares 4 arms on Qwen/Qwen3-8B (ZERO backpropagation!):
  - pristine
  - uv_only_qk_svd_keep100_ir             (85% of UV singular modes cut, 100% IR KEPT EXACT!)
  - reason_mlp_40pct                      (40% reasoning-ranked MLP carved, 100% attention intact!)
  - reason_mlp_40pct_plus_uvqk_keep100_ir (40% MLP + UV-only QK SVD w/ 100% IR exact -> ~64% weights!)
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3 import modeling_qwen3

MODEL_ID = "Qwen/Qwen3-8B"
OUT_PATH = Path("/content/gate11b_adversarial_falsification_qwen3_8b.json")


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


def make_content_ir_box_fwd(inv_freq: torch.Tensor, S: int, F_len: int, W: int, n_kv: int, n_q: int, n_groups: int, d_h: int, k_unf: int = 4, B: int = 32):
    T_hist = S + F_len + W
    N_b = F_len // B
    pos_fold = torch.arange(S, S + F_len, device=inv_freq.device, dtype=torch.float32)
    is_ir = (inv_freq * float(B - 1)) < (math.pi / 2.0)
    ir_mask = torch.cat([is_ir, is_ir], dim=0)
    pos_blk = pos_fold.reshape(N_b, B)
    pos_bar = pos_blk.mean(dim=1)
    cos_rel, sin_rel = rope_cos_sin(inv_freq, pos_blk - pos_bar.unsqueeze(1))
    cos_nb, sin_nb = rope_cos_sin(inv_freq, -pos_bar)

    def fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q_pre = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        k_pre = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        v_raw = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q_lab, k_lab = modeling_qwen3.apply_rotary_pos_emb(q_pre, k_pre, cos, sin)

        k_exp = k_lab.repeat_interleave(self.num_key_value_groups, dim=1)
        v_exp = v_raw.repeat_interleave(self.num_key_value_groups, dim=1)
        out_prefix = F.scaled_dot_product_attention(q_lab[:, :, : T_hist - 1, :], k_exp[:, :, : T_hist - 1, :], v_exp[:, :, : T_hist - 1, :], is_causal=True)

        q_dec = q_lab[:, :, T_hist - 1 :, :]
        L_dec = q_dec.shape[2]
        k_sink, v_sink = k_lab[:, :, :S, :], v_raw[:, :, :S, :]
        k_win, v_win = k_lab[:, :, S + F_len :, :], v_raw[:, :, S + F_len :, :]
        k_cold, v_cold = fake_quant_kivi_4bit(k_lab[0, :, S : S + F_len], v_raw[0, :, S : S + F_len])
        q_dec_g = q_dec[0].reshape(n_kv, n_groups, L_dec, d_h).float()

        kp_bf = k_pre[0, :, S : S + F_len].float().reshape(n_kv, N_b, B, d_h)
        k_rel = apply_rope(kp_bf, cos_rel.unsqueeze(0), sin_rel.unsqueeze(0))
        k_rel_ir = torch.where(ir_mask.view(1, 1, 1, d_h), k_rel, torch.zeros_like(k_rel))
        k_min = fake_quant_4bit_lastdim(k_rel_ir.amin(dim=2)).float()
        k_max = fake_quant_4bit_lastdim(k_rel_ir.amax(dim=2)).float()

        c_nb = cos_nb.view(1, 1, 1, N_b, d_h)
        s_nb = sin_nb.view(1, 1, 1, N_b, d_h)
        kmin_e = k_min.view(n_kv, 1, 1, N_b, d_h)
        kmax_e = k_max.view(n_kv, 1, 1, N_b, d_h)
        qc = q_dec_g.unsqueeze(3)
        qc_rot = (qc * c_nb) + (rotate_half(qc) * s_nb)
        qp = F.relu(qc_rot); qn = qc_rot - qp
        blk_score = (((qp * kmax_e) + (qn * kmin_e)).sum(dim=-1) * self.scaling).amax(dim=1)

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


def extract_gsm8k_num(text: str) -> str | None:
    m = re.search(r"####\s*(-?[\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else None


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== GATE 11B: Adversarial Falsification on {MODEL_ID} ({gpu_name}) ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    layers = list(model.model.layers)
    n_layers = len(layers)
    n_q, n_kv = model.config.num_attention_heads, model.config.num_key_value_heads
    d_h = getattr(model.config, "head_dim", model.config.hidden_size // n_q)
    inv_freq = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)

    # 1) 250 non-extractive BoolQ validation items
    bq = load_dataset("google/boolq", split="validation")
    yes_id = tokenizer(" Yes", add_special_tokens=False)["input_ids"][0]
    no_id = tokenizer(" No", add_special_tokens=False)["input_ids"][0]
    boolq_items = []
    for r in bq:
        ids = tokenizer(f"Passage: {r['passage'][:1400]}\nQuestion: {r['question']}?\nAnswer with Yes or No:", add_special_tokens=False)["input_ids"][:384]
        boolq_items.append((ids, bool(r["answer"])))
        if len(boolq_items) >= 250:
            break

    # 2) 50 GSM8K test problems for ACTUAL greedy-generated CoT exact match!
    gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    few_shot = (
        "Question: There are 15 trees in the grove. Grove workers will plant trees today. After they are done, there will be 21 trees. How many trees did they plant?\n"
        "Answer: There are 15 trees originally. Then there were 21 trees. So 21 - 15 = 6. #### 6\n\n"
        "Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
        "Answer: Originally, Leah had 32 chocolates and her sister had 42. Total = 32 + 42 = 74. After eating 35, 74 - 35 = 39. #### 39\n\n"
    )
    gsm_probs = []
    for r in gsm_te:
        gold = extract_gsm8k_num(r["answer"])
        if gold is not None:
            gsm_probs.append((few_shot + f"Question: {r['question']}\nAnswer:", gold))
        if len(gsm_probs) >= 50:
            break

    # 3) Calibration for reasoning-ranked MLP (SciQ train open-book + GSM8K train, ZERO BoolQ/GSM-test!)
    sciq_tr = load_dataset("allenai/sciq", split="train")
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    ob_txt = "\n\n".join(f"Context: {r['support']}\nQuestion: {r['question']}\nAnswer: {r['correct_answer']}" for r in list(sciq_tr)[:200] if r.get("support"))
    gsm_txt = "\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in list(gsm_tr)[:200])
    cal_reason = torch.cat([
        torch.tensor(tokenizer(ob_txt, add_special_tokens=False)["input_ids"][: 12 * 128]).view(12, 128),
        torch.tensor(tokenizer(gsm_txt, add_special_tokens=False)["input_ids"][: 12 * 128]).view(12, 128),
    ], dim=0)

    # 4) 16 8K Passkey Needles
    S, F_len, W = 4, 7936, 256
    T_hist = S + F_len + W
    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_ids = tokenizer("\n".join(t for t in wt_te["text"] if len(t.strip()) > 0), add_special_tokens=False)["input_ids"]
    rng = np.random.default_rng(137)
    needles_8k = []
    for i in range(16):
        code = str(int(rng.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        st = (i * T_hist) % max(1, len(wt_ids) - T_hist - 10)
        hist = list(wt_ids[st : st + T_hist])
        ins = S + int((0.10 + 0.80 * i / 15.0) * (F_len - len(n_ids) - 128))
        hist = hist[:ins] + n_ids + hist[ins + len(n_ids) :]
        hist = hist[: T_hist - len(q_ids)] + q_ids
        needles_8k.append((torch.tensor(hist + a_ids, dtype=torch.long), len(a_ids)))

    # Measure MLP channel energies on cal_reason
    sum_p2: dict[int, torch.Tensor] = {}
    hs = []
    for li, layer in enumerate(layers):
        def mk(l_i):
            def hk(_m, inp):
                p2 = inp[0].detach().float().reshape(-1, inp[0].shape[-1]).pow(2).sum(dim=0).cpu()
                sum_p2[l_i] = p2 if l_i not in sum_p2 else sum_p2[l_i] + p2
            return hk
        hs.append(layer.mlp.down_proj.register_forward_pre_hook(mk(li)))
    with torch.inference_mode():
        for i in range(0, cal_reason.shape[0], 4):
            model(input_ids=cal_reason[i : i + 4].to(device), use_cache=False)
    for hk in hs:
        hk.remove()
    mlp_e = {li: sum_p2[li] * layers[li].mlp.down_proj.weight.detach().float().pow(2).sum(dim=0).cpu() for li in range(n_layers)}

    snap = {}
    for li, layer in enumerate(layers):
        snap[(li, "q")] = layer.self_attn.q_proj.weight.detach().cpu().clone()
        snap[(li, "k")] = layer.self_attn.k_proj.weight.detach().cpu().clone()
        snap[(li, "m")] = layer.mlp.down_proj.weight.detach().cpu().clone()

    # STRICT UV-only SVD: 100% IR KEPT EXACT, 85% of UV singular modes cut -> 42.5% total QK rank cut!
    uv_dims = list(range(0, 32)) + list(range(64, 96))
    qk_uv_strict = {}
    for li in range(n_layers):
        for tag, n_h in [("q", n_q), ("k", n_kv)]:
            W_w = snap[(li, tag)].float().to(device).view(n_h, d_h, -1)
            d_in = W_w.shape[-1]
            W_new = W_w.clone()
            M = W_w[:, uv_dims, :].reshape(n_h * len(uv_dims), d_in)
            U, S_v, Vh = torch.linalg.svd(M, full_matrices=False)
            r = max(1, int(round(0.15 * len(S_v))))
            W_new[:, uv_dims, :] = ((U[:, :r] * S_v[:r]) @ Vh[:r, :]).reshape(n_h, len(uv_dims), d_in)
            qk_uv_strict[(li, tag)] = W_new.reshape(n_h * d_h, d_in).to(torch.bfloat16).cpu()

    def restore():
        with torch.no_grad():
            for li, layer in enumerate(layers):
                layer.self_attn.q_proj.weight.copy_(snap[(li, "q")].to(device))
                layer.self_attn.k_proj.weight.copy_(snap[(li, "k")].to(device))
                layer.mlp.down_proj.weight.copy_(snap[(li, "m")].to(device))

    def eval_boolq():
        arr = []
        with torch.inference_mode():
            for i in range(0, len(boolq_items), 8):
                ch = boolq_items[i : i + 8]
                ml = max(len(x[0]) for x in ch)
                b = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                am = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                for bi, (ids, _) in enumerate(ch):
                    b[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    am[bi, : len(ids)] = 1
                logits = model(input_ids=b, attention_mask=am, use_cache=False).logits.float()
                for bi, (ids, ans) in enumerate(ch):
                    pred = bool(logits[bi, len(ids) - 1, yes_id].item() > logits[bi, len(ids) - 1, no_id].item())
                    arr.append(1.0 if pred == ans else 0.0)
        return np.array(arr, dtype=np.float64)

    def eval_gsm8k_gen():
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        arr = []
        with torch.inference_mode():
            for i in range(0, len(gsm_probs), 5):
                ch = gsm_probs[i : i + 5]
                enc = tokenizer([x[0] for x in ch], return_tensors="pt", padding=True).to(device)
                in_len = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=192, do_sample=False, pad_token_id=tokenizer.pad_token_id)
                for bi, (_, gold) in enumerate(ch):
                    gen_txt = tokenizer.decode(out[bi, in_len:], skip_special_tokens=True).split("\nQuestion:")[0]
                    pred = extract_gsm8k_num(gen_txt)
                    ok = False
                    try:
                        if pred is not None and abs(float(pred) - float(gold)) < 1e-4:
                            ok = True
                    except ValueError:
                        pass
                    arr.append(1.0 if ok else 0.0)
        tokenizer.padding_side = "right"
        return np.array(arr, dtype=np.float64)

    def eval_8k_needles(use_box: bool):
        ctx = patch.object(modeling_qwen3.Qwen3Attention, "forward", make_content_ir_box_fwd(inv_freq, S, F_len, W, n_kv, n_q, n_q // n_kv, d_h, 4)) if use_box else patch.object(modeling_qwen3.Qwen3Attention, "forward", modeling_qwen3.Qwen3Attention.forward)
        hits = []
        with ctx:
            for tok, al in needles_8k:
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
                tgt = tok[T_hist : T_hist + al].cpu()
                hits.append(1.0 if bool((l.argmax(-1) == tgt).all().item()) else 0.0)
        return float(np.mean(hits))

    arms_out = {}
    prist_bq, prist_gsm = None, None
    for arm_name, mlp_cut, use_uv_qk in [
        ("pristine", 0.0, False),
        ("uv_only_qk_svd_keep100_ir", 0.0, True),
        ("reason_mlp_30pct", 0.30, False),
        ("reason_mlp_40pct", 0.40, False),
        ("reason_mlp_40pct_plus_uvqk_keep100_ir", 0.40, True),
    ]:
        ta = time.time()
        restore()
        with torch.no_grad():
            if mlp_cut > 0:
                for li, layer in enumerate(layers):
                    e = mlp_e[li]
                    drop_c = torch.topk(e, k=int(round(mlp_cut * len(e))), largest=False).indices
                    mm = torch.ones((1, len(e)), device=device, dtype=torch.bfloat16)
                    mm[0, drop_c.to(device)] = 0.0
                    layer.mlp.down_proj.weight.mul_(mm)
            if use_uv_qk:
                for li, layer in enumerate(layers):
                    layer.self_attn.q_proj.weight.copy_(qk_uv_strict[(li, "q")].to(device))
                    layer.self_attn.k_proj.weight.copy_(qk_uv_strict[(li, "k")].to(device))

        bq_arr = eval_boolq()
        gsm_arr = eval_gsm8k_gen()
        n8k_full = eval_8k_needles(False)
        n8k_box = eval_8k_needles(True)

        if arm_name == "pristine":
            prist_bq, prist_gsm = bq_arr, gsm_arr
            bq_d, gsm_d = None, None
        else:
            bm, blo, bhi = bootstrap_ci(bq_arr - prist_bq)
            gm, glo, ghi = bootstrap_ci(gsm_arr - prist_gsm)
            bq_d = dict(diff_pp=round(100 * bm, 2), ci95_pp=[round(100 * blo, 2), round(100 * bhi, 2)])
            gsm_d = dict(diff_pp=round(100 * gm, 2), ci95_pp=[round(100 * glo, 2), round(100 * ghi, 2)])

        arms_out[arm_name] = dict(
            boolq_250_acc=round(float(bq_arr.mean()), 4), boolq_diff_vs_prist=bq_d,
            gsm8k_50_gen_em=round(float(gsm_arr.mean()), 4), gsm8k_diff_vs_prist=gsm_d,
            needle_8k_full_kv=round(n8k_full, 4), needle_8k_content_ir_box_k4=round(n8k_box, 4),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  [{arm_name:38s}] BoolQ={100*bq_arr.mean():5.1f}% | GSM8K-Gen-EM={100*gsm_arr.mean():5.1f}% | "
            f"8K-Needle(full)={100*n8k_full:5.1f}% | 8K-Needle(IR-Box-k4)={100*n8k_box:5.1f}% ({time.time()-ta:.1f}s)",
            flush=True,
        )

    OUT_PATH.write_text(json.dumps(dict(model_id=MODEL_ID, gpu=gpu_name, elapsed_sec=round(time.time() - t0, 1), arms=arms_out), indent=2))
    print(f"\nSaved Gate 11B to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
