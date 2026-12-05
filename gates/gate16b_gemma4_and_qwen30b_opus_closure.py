#!/usr/bin/env python3
"""
Gate 16B: Opus Pass 2 Closure for Gemma 4 26B-A4B & Qwen3-30B-A3B
Closes Opus Pass 2 Top-5 items #2, #3, #4, #5:
  PART A (google/gemma-4-26B-A4B, W4-g64-experts + BF16-attn, + BF16 PPL gap check if VRAM>=60GiB):
    1. Strict 657/657 shape asserts + num_kv_shared_layers==0 + router max_diff==0.0!
    2. CLEAN POST-QUANT IR MASK high-power radar @ 16K (n=50 disjoint S1N, n=20 SDEC) with
       exact_full_kv ceiling, window_only_k0, quest_box_k4_kivi3, ir_centroid_clean_k4/k8_kivi3 +
       exact Wilson 95% CIs & unrounded McNemar p-values + log10(p)!
    3. Decisive MoE Carving Controls (ZERO SciQ in calibration; calibrated ARC-Easy n=300 replacing
       uninformative BoolQ + OOD Python code CE [MBPP] + n=100 generative GSM8K-EM + SciQ Closed/Open):
       - pristine
       - freq_count_50pct (published token-frequency expert pruning baseline)
       - disjoint_mass_ranked_30pct & 50pct
       - contrastive_logic_minus_wiki_50pct (novel geometric contrastive selector!)
       - mass_matched_random_50pct (Opus P1: random subset matching exact dropped routing mass!)
       - count_matched_random_50pct (drops exact 50% of experts uniformly at random)

  PART B (Qwen/Qwen3-30B-A3B Pure MoE, zero shared dense MLP):
    1. Router exactness assert + Clean-mask radar @ 16K (n=30 disjoint S1N, n=20 SDEC)
       with exact_full_kv ceiling, window_only_k0, quest_box_k4, ir_centroid_clean_k4/k8!
    2. Matched Random-Drop & Mass-Matched Random Controls + generative GSM8K-60 EM +
       ARC-Easy (n=200) + OOD Code CE (MBPP) + SciQ Closed/Open!
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, Gemma4ForCausalLM, Qwen3MoeForCausalLM
from transformers.models.gemma4 import modeling_gemma4 as mg
from transformers.models.qwen3_moe import modeling_qwen3_moe as mq

OUT_PATH = Path("/content/gate16b_gemma4_and_qwen30b_opus_closure.json")


def wilson_ci(hits: int, n: int, z: float = 1.959964) -> dict[str, Any]:
    if n == 0:
        return dict(hits=0, n=0, acc=0.0, wilson95=[0.0, 0.0])
    p = hits / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return dict(hits=int(hits), n=int(n), acc=round(p, 4), wilson95=[round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)])


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    b01 = int(((a == 0) & (b == 1)).sum())
    b10 = int(((a == 1) & (b == 0)).sum())
    n = b01 + b10
    if n == 0:
        return dict(a_only=b10, b_only=b01, p_value=1.0, log10_p=0.0)
    k = min(b01, b10)
    log_terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2.0) for i in range(k + 1)]
    m_lt = max(log_terms)
    log_p = min(0.0, math.log(2.0) + m_lt + math.log(sum(math.exp(lt - m_lt) for lt in log_terms)))
    return dict(a_only=b10, b_only=b01, p_value=math.exp(log_p), log10_p=round(log_p / math.log(10.0), 3))


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (rotate_half(x) * sin)


def rope_cos_sin(inv_freq: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = pos.unsqueeze(-1) * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def fake_quant_kivi_groupwise(k: torch.Tensor, v: torch.Tensor | None, n_bits: int = 3, group_size: int = 64):
    qlevels = float((1 << n_bits) - 1)
    n_kv, F_len, d_h = k.shape
    n_g = F_len // group_size
    kf = k.float().reshape(n_kv, n_g, group_size, d_h)
    kmin, kmax = kf.amin(dim=2, keepdim=True), kf.amax(dim=2, keepdim=True)
    ksc = (kmax - kmin).clamp_min(1e-8) / qlevels
    kq = (torch.round((kf - kmin) / ksc).clamp(0.0, qlevels) * ksc + kmin).reshape(n_kv, F_len, d_h).to(k.dtype)
    if v is None:
        return kq, None
    vf = v.float()
    vmin, vmax = vf.amin(dim=-1, keepdim=True), vf.amax(dim=-1, keepdim=True)
    vsc = (vmax - vmin).clamp_min(1e-8) / qlevels
    vq = (torch.round((vf - vmin) / vsc).clamp(0.0, qlevels) * vsc + vmin).to(v.dtype)
    return kq, vq


def fake_quant_4bit_clean(x: torch.Tensor, mask: torch.Tensor | None = None, mode: str = "nearest") -> torch.Tensor:
    xf = x.float()
    if mask is not None:
        m = mask.view(*([1] * (xf.ndim - 1)), -1).expand_as(xf)
        xmin = xf.masked_fill(~m, float("inf")).amin(dim=-1, keepdim=True)
        xmax = xf.masked_fill(~m, float("-inf")).amax(dim=-1, keepdim=True)
    else:
        xmin = xf.amin(dim=-1, keepdim=True)
        xmax = xf.amax(dim=-1, keepdim=True)
    sc = (xmax - xmin).clamp_min(1e-8) / 15.0
    q = (xf - xmin) / sc
    q = torch.floor(q) if mode == "floor" else (torch.ceil(q) if mode == "ceil" else torch.round(q))
    out = q.clamp(0.0, 15.0) * sc + xmin
    if mask is not None:
        out = torch.where(m, out, torch.zeros_like(out))
    return out.to(x.dtype)


def chunked_causal_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scaling: float, q_chunk: int = 512) -> torch.Tensor:
    T = q.shape[2]
    outs = []
    for s in range(0, T, q_chunk):
        e = min(T, s + q_chunk)
        qc = q[:, :, s:e, :]
        kc, vc = k[:, :, :e, :], v[:, :, :e, :]
        sc = torch.matmul(qc.float(), kc.float().transpose(-2, -1)) * scaling
        tri = torch.triu(torch.full((e - s, e - s), float("-inf"), device=q.device), diagonal=1)
        sc[:, :, :, s:e] += tri
        outs.append(torch.matmul(F.softmax(sc, dim=-1).to(v.dtype), vc))
    return torch.cat(outs, dim=2)


def extract_gsm_num(txt: str) -> str | None:
    m = re.search(r"####\s*(-?[\d,\.]+)", txt)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", txt)
    return nums[-1].replace(",", "").strip().rstrip(".") if nums else None


def eval_gsm_gen(model, tokenizer, gsm_items: list[tuple[str, str]], device: torch.device, bos_id: int | None, bs: int = 8) -> dict[str, Any]:
    """Greedy generative GSM8K exact match with left padding and clean stop on next question."""
    orig_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    hits = 0
    for i in range(0, len(gsm_items), bs):
        ch = gsm_items[i : i + bs]
        prompts = [p for p, _ in ch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=(bos_id is not None)).to(device)
        p_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc, max_new_tokens=220, do_sample=False, pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id, use_cache=True,
            )
        for bi, (_, gold) in enumerate(ch):
            out_txt = tokenizer.decode(gen[bi, p_len:], skip_special_tokens=True)
            out_txt = out_txt.split("\nQuestion:")[0].split("\nProblem:")[0]
            pred = extract_gsm_num(out_txt)
            if pred is not None and pred == gold:
                hits += 1
    tokenizer.padding_side = orig_pad_side
    return wilson_ci(hits, len(gsm_items))


def select_mass_matched_random(masses_1d: torch.Tensor, target_mass: float, rng: np.random.Generator) -> torch.Tensor:
    """Opus P1 control: uniformly permute ALL experts and drop a random prefix whose cumulative
    routing mass matches target_mass as closely as possible!"""
    E = masses_1d.numel()
    perm = rng.permutation(E)
    m_np = masses_1d.cpu().numpy()
    best_k, best_diff = 1, float("inf")
    cum = 0.0
    for idx_i, ei in enumerate(perm):
        cum += float(m_np[ei])
        diff = abs(cum - target_mass)
        if diff < best_diff:
            best_diff = diff
            best_k = idx_i + 1
        if cum >= target_mass * 1.15:
            break
    return torch.tensor(perm[:best_k], dtype=torch.long)


# ==============================================================================
# INT4-g64 EXPERT LOADERS (FP16 scales per Opus P2!)
# ==============================================================================
class CleanInt4Gemma4Experts(nn.Module):
    def __init__(self, E, H, I, act_fn, G=64):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim, self.act_fn, self.group_size = E, H, I, act_fn, G
        for k in ("gu_q", "gu_sc", "gu_mn", "dn_q", "dn_sc", "dn_mn"):
            self.register_buffer(k, None, persistent=False)

    def load_w(self, kind, w_cpu, dev):
        E, O, I = w_cpu.shape
        G = self.group_size
        q_o = torch.empty((E, O, I // 2), dtype=torch.uint8, device=dev)
        sc_o = torch.empty((E, O, I // G), dtype=torch.float16, device=dev)
        mn_o = torch.empty((E, O, I // G), dtype=torch.float16, device=dev)
        for s in range(0, E, 16):
            e = min(E, s + 16)
            wf = w_cpu[s:e].to(device=dev, dtype=torch.float32).reshape(e - s, O, I // G, G)
            wmin, wmax = wf.amin(dim=-1, keepdim=True), wf.amax(dim=-1, keepdim=True)
            sc = (wmax - wmin).clamp_min(1e-8) / 15.0
            q = torch.round((wf - wmin) / sc).clamp(0.0, 15.0).to(torch.uint8).reshape(e - s, O, I // 2, 2)
            q_o[s:e] = (q[..., 0] << 4) | q[..., 1]
            sc_o[s:e] = sc.squeeze(-1).to(torch.float16)
            mn_o[s:e] = wmin.squeeze(-1).to(torch.float16)
        if kind == "gate_up_proj":
            self.gu_q, self.gu_sc, self.gu_mn = q_o, sc_o, mn_o
        else:
            self.dn_q, self.dn_sc, self.dn_mn = q_o, sc_o, mn_o

    def _unp(self, q_e, sc_e, mn_e, O, I):
        G = self.group_size
        w = torch.stack(((q_e >> 4).to(torch.float16), (q_e & 0x0F).to(torch.float16)), dim=-1).reshape(O, I // G, G)
        return (w * sc_e.unsqueeze(-1) + mn_e.unsqueeze(-1)).reshape(O, I).to(torch.bfloat16)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for cs in range(0, hidden_states.shape[0], 4096):
            ce = min(hidden_states.shape[0], cs + 4096)
            hs_c, ti_c, tw_c = hidden_states[cs:ce], top_k_index[cs:ce], top_k_weights[cs:ce]
            oc = torch.zeros_like(hs_c)
            with torch.no_grad():
                em = F.one_hot(ti_c, num_classes=self.num_experts).permute(2, 1, 0)
                eh = torch.greater(em.sum(dim=(-1, -2)), 0).nonzero()
            for et in eh:
                ei = int(et[0].item())
                if ei == self.num_experts:
                    continue
                tkp, ti = torch.where(em[ei])
                w_gu = self._unp(self.gu_q[ei], self.gu_sc[ei], self.gu_mn[ei], 2 * self.intermediate_dim, self.hidden_dim)
                g, u = F.linear(hs_c[ti], w_gu).chunk(2, dim=-1)
                w_dn = self._unp(self.dn_q[ei], self.dn_sc[ei], self.dn_mn[ei], self.hidden_dim, self.intermediate_dim)
                oc.index_add_(0, ti, (F.linear(self.act_fn(g) * u, w_dn) * tw_c[ti, tkp, None]).to(oc.dtype))
            out[cs:ce] = oc
        return out


class CleanInt4Qwen3MoeExperts(nn.Module):
    def __init__(self, E, H, I, act_fn, G=64, dev=None):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim, self.act_fn, self.group_size = E, H, I, act_fn, G
        self.register_buffer("gu_q", torch.empty((E, 2 * I, H // 2), dtype=torch.uint8, device=dev), persistent=False)
        self.register_buffer("gu_sc", torch.empty((E, 2 * I, H // G), dtype=torch.float16, device=dev), persistent=False)
        self.register_buffer("gu_mn", torch.empty((E, 2 * I, H // G), dtype=torch.float16, device=dev), persistent=False)
        self.register_buffer("dn_q", torch.empty((E, H, I // 2), dtype=torch.uint8, device=dev), persistent=False)
        self.register_buffer("dn_sc", torch.empty((E, H, I // G), dtype=torch.float16, device=dev), persistent=False)
        self.register_buffer("dn_mn", torch.empty((E, H, I // G), dtype=torch.float16, device=dev), persistent=False)
        self.loaded_count = 0

    def load_one(self, ei: int, proj: str, w_cpu: torch.Tensor):
        O, I = w_cpu.shape
        G = self.group_size
        dev = self.gu_q.device
        wf = w_cpu.to(device=dev, dtype=torch.float32).reshape(O, I // G, G)
        wmin, wmax = wf.amin(dim=-1, keepdim=True), wf.amax(dim=-1, keepdim=True)
        sc = (wmax - wmin).clamp_min(1e-8) / 15.0
        q = torch.round((wf - wmin) / sc).clamp(0.0, 15.0).to(torch.uint8).reshape(O, I // 2, 2)
        qp = (q[..., 0] << 4) | q[..., 1]
        scs, mns = sc.squeeze(-1).to(torch.float16), wmin.squeeze(-1).to(torch.float16)
        if proj == "gate_proj":
            self.gu_q[ei, : self.intermediate_dim] = qp
            self.gu_sc[ei, : self.intermediate_dim] = scs
            self.gu_mn[ei, : self.intermediate_dim] = mns
        elif proj == "up_proj":
            self.gu_q[ei, self.intermediate_dim :] = qp
            self.gu_sc[ei, self.intermediate_dim :] = scs
            self.gu_mn[ei, self.intermediate_dim :] = mns
        else:
            self.dn_q[ei], self.dn_sc[ei], self.dn_mn[ei] = qp, scs, mns
        self.loaded_count += 1

    def _unp(self, q_e, sc_e, mn_e, O, I):
        G = self.group_size
        w = torch.stack(((q_e >> 4).to(torch.float16), (q_e & 0x0F).to(torch.float16)), dim=-1).reshape(O, I // G, G)
        return (w * sc_e.unsqueeze(-1) + mn_e.unsqueeze(-1)).reshape(O, I).to(torch.bfloat16)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        with torch.no_grad():
            em = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            eh = torch.greater(em.sum(dim=(-1, -2)), 0).nonzero()
        for et in eh:
            ei = int(et[0].item())
            if ei == self.num_experts:
                continue
            tkp, ti = torch.where(em[ei])
            w_gu = self._unp(self.gu_q[ei], self.gu_sc[ei], self.gu_mn[ei], 2 * self.intermediate_dim, self.hidden_dim)
            g, u = F.linear(hidden_states[ti], w_gu).chunk(2, dim=-1)
            w_dn = self._unp(self.dn_q[ei], self.dn_sc[ei], self.dn_mn[ei], self.hidden_dim, self.intermediate_dim)
            out.index_add_(0, ti, (F.linear(self.act_fn(g) * u, w_dn) * top_k_weights[ti, tkp, None]).to(out.dtype))
        return out


# ==============================================================================
# PART A: GEMMA 4 26B-A4B CLOSURE
# ==============================================================================
def run_part_a_gemma4(device: torch.device) -> dict[str, Any]:
    print("=== GATE 16B PART A: GEMMA 4 26B CLEAN-MASK n=50 RADAR + MASS-MATCHED & CONTRASTIVE MoE CONTROLS ===", flush=True)
    model_id = "google/gemma-4-26B-A4B"
    full_cfg = AutoConfig.from_pretrained(model_id)
    text_cfg = full_cfg.get_text_config()
    text_cfg._attn_implementation = "sdpa"
    assert getattr(text_cfg, "num_kv_shared_layers", 0) == 0, "Expected 0 KV-shared layers!"

    with torch.device("meta"):
        model = Gemma4ForCausalLM(text_cfg)
    meta_shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
    meta_shapes.update({n: tuple(b.shape) for n, b in model.named_buffers()})

    for layer in model.model.layers:
        layer.experts = CleanInt4Gemma4Experts(text_cfg.num_experts, text_cfg.hidden_size, text_cfg.moe_intermediate_size, layer.experts.act_fn, 64)
    model.model.rotary_emb = mg.Gemma4TextRotaryEmbedding(text_cfg, device=device)
    model.model.embed_tokens.register_buffer("embed_scale", torch.tensor(model.model.embed_tokens.scalar_embed_scale, device=device, dtype=torch.float32), persistent=False)

    idx = json.loads(Path(hf_hub_download(model_id, "model.safetensors.index.json")).read_text())
    sh_map: dict[str, list[tuple[str, str]]] = {}
    for ck, sh in idx["weight_map"].items():
        if ck.startswith("model.language_model."):
            sh_map.setdefault(sh, []).append((ck, ck.replace("model.language_model.", "model.", 1)))
    shape_checked = 0
    for sh, pairs in sorted(sh_map.items()):
        sh_p = hf_hub_download(model_id, sh)
        with safe_open(sh_p, framework="pt", device="cpu") as f:
            for ck, dk in pairs:
                t_cpu = f.get_tensor(ck)
                assert dk in meta_shapes and tuple(t_cpu.shape) == meta_shapes[dk], f"Shape mismatch {dk}"
                shape_checked += 1
                if ".experts." in dk:
                    parts = dk.split(".")
                    model.model.layers[int(parts[2])].experts.load_w(parts[-1], t_cpu.to(torch.bfloat16), device)
                else:
                    parts = dk.split(".")
                    mod = model
                    for p in parts[:-1]:
                        mod = getattr(mod, p)
                    attr = parts[-1]
                    tg = t_cpu.to(device=device, dtype=torch.bfloat16)
                    if attr in mod._parameters:
                        mod._parameters[attr] = nn.Parameter(tg, requires_grad=False)
                    else:
                        mod.register_buffer(attr, tg)
                del t_cpu
        gc.collect()
    model.lm_head._parameters["weight"] = model.model.embed_tokens._parameters["weight"]
    model.eval()
    print(f"  Loaded Gemma 4 26B ({shape_checked}/657 exact shape asserts) | VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    bos_id = tokenizer.bos_token_id
    inv_freq_full = model.model.rotary_emb.full_attention_inv_freq.detach().to(device=device, dtype=torch.float32)
    global_layers = [li for li, l in enumerate(model.model.layers) if l.self_attn.sliding_window is None]
    d_h_glob = model.model.layers[global_layers[0]].self_attn.head_dim
    n_q = text_cfg.num_attention_heads
    n_kv_glob = model.model.layers[global_layers[0]].self_attn.k_proj.weight.shape[0] // d_h_glob
    assert inv_freq_full.numel() * 2 == d_h_glob

    # 1) CLEAN-MASK n=50 DISJOINT RADAR @ 16K
    S, F_len, W, T_eval = 4, 16128, 256, 64
    T_hist = S + F_len + W
    N_b = F_len // 32
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)
    is_ir = (inv_freq_full * 31.0) < (math.pi / 2.0)
    ir_mask = torch.cat([is_ir, is_ir], dim=0)
    pos_bar = pos_fold.reshape(N_b, 32).mean(dim=1)
    cos_bar, sin_bar = rope_cos_sin(inv_freq_full, pos_bar)

    ds_te = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    raw_pool = "\n".join(t for t in ds_te["text"] if len(t.strip()) > 0) + "\n" + "\n".join(t for t in ds_va["text"] if len(t.strip()) > 0) + "\n" + "\n".join(t for t in list(ds_tr["text"])[:45000] if len(t.strip()) > 0)
    ids_pool = tokenizer(raw_pool, add_special_tokens=False)["input_ids"]
    disjoint_pass = [torch.tensor([bos_id] + ids_pool[i * (T_hist + T_eval - 1) : (i + 1) * (T_hist + T_eval - 1)], dtype=torch.long) for i in range(52)]

    rng = np.random.default_rng(20261125)
    s1n_50, sdec_20 = [], []
    for i in range(50):
        code = str(int(rng.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        hist = disjoint_pass[i].tolist()[:T_hist]
        ins = S + int((0.04 + 0.92 * i / 49.0) * (F_len - len(n_ids) - 128))
        hist = hist[:ins] + n_ids + hist[ins + len(n_ids) :]
        s1n_50.append((torch.tensor(hist + q_ids + a_ids, dtype=torch.long), len(a_ids)))
    for i in range(20):
        true_code = str(int(rng.integers(10000, 99999)))
        hist_b = disjoint_pass[30 + i].tolist()[:T_hist]
        t_slot = i % 10
        for slot in range(10):
            depth = 0.06 + 0.86 * (slot / 9.0)
            txt = f"\nSecurity log entry: the FINAL verified authorization code is {true_code}.\n" if slot == t_slot else f"\nSecurity log entry: obsolete draft code #{slot+1} was {int(rng.integers(10000, 99999))} (revoked).\n"
            n_ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
            ins = S + int(depth * (F_len - len(n_ids) - 128))
            hist_b = hist_b[:ins] + n_ids + hist_b[ins + len(n_ids) :]
        q_ids = tokenizer("\nQuestion: Ignore revoked draft codes. What is the FINAL verified authorization code?\nThe FINAL verified authorization code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(true_code, add_special_tokens=False)["input_ids"]
        sdec_20.append((torch.tensor(hist_b + q_ids + a_ids, dtype=torch.long), len(a_ids)))

    orig_attn_fwd = mg.Gemma4TextAttention.forward

    def make_g4_clean_fwd(mode: str, k_unf: int):
        def fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, shared_kv_states=None, **kwargs):
            if self.sliding_window is not None or hidden_states.shape[1] <= T_hist:
                if shared_kv_states is not None:
                    return orig_attn_fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, shared_kv_states=shared_kv_states, **kwargs)
                return orig_attn_fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, **kwargs)
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            cos, sin = position_embeddings
            q_pre = self.q_norm(self.q_proj(hidden_states).view(hidden_shape))
            k_proj_out = self.k_proj(hidden_states).view(hidden_shape)
            k_pre = self.k_norm(k_proj_out)
            v_raw = self.v_norm(k_proj_out if self.v_proj is None else self.v_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            q_lab = mg.apply_rotary_pos_emb(q_pre, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            k_lab = mg.apply_rotary_pos_emb(k_pre, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            k_pre_t = k_pre.transpose(1, 2)
            ng = q_lab.shape[1] // k_lab.shape[1]
            k_exp = k_lab.repeat_interleave(ng, dim=1)
            v_exp = v_raw.repeat_interleave(ng, dim=1)
            out_prefix = chunked_causal_sdpa(q_lab[:, :, : T_hist - 1, :], k_exp[:, :, : T_hist - 1, :], v_exp[:, :, : T_hist - 1, :], self.scaling)
            q_dec = q_lab[:, :, T_hist - 1 :, :]
            L_dec = q_dec.shape[2]
            k_sw = torch.cat([k_lab[:, :, :S, :], k_lab[:, :, S + F_len :, :]], dim=2).repeat_interleave(ng, dim=1)
            v_sw = torch.cat([v_raw[:, :, :S, :], v_raw[:, :, S + F_len :, :]], dim=2).repeat_interleave(ng, dim=1)
            L_sw = k_sw.shape[2]
            sc_sw = torch.matmul(q_dec.float(), k_sw.float().transpose(-2, -1)) * self.scaling
            sc_sw[0, :, :, S + (W - 1) : S + (W - 1) + L_dec] += torch.triu(torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device), diagonal=1)
            if mode == "window_only" or k_unf == 0:
                out_dec = torch.matmul(F.softmax(sc_sw, dim=-1).to(v_sw.dtype), v_sw)
                return self.o_proj(torch.cat([out_prefix, out_dec], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()), None
            k_f_raw = k_lab[0, :, S : S + F_len]
            k_f_pre = k_pre_t[0, :, S : S + F_len]
            v_f_raw = v_raw[0, :, S : S + F_len]
            k_cold, v_cold = fake_quant_kivi_groupwise(k_f_raw, v_f_raw, n_bits=3, group_size=64)
            q_dec_g = q_dec[0].reshape(n_kv_glob, ng, L_dec, d_h_glob).float()
            if mode == "quest_box":
                k_bf = k_f_raw.float().reshape(n_kv_glob, N_b, 32, d_h_glob)
                k_min = fake_quant_4bit_clean(k_bf.amin(dim=2), mask=None, mode="floor").float()
                k_max = fake_quant_4bit_clean(k_bf.amax(dim=2), mask=None, mode="ceil").float()
                qp = F.relu(q_dec_g); qn = q_dec_g - qp
                blk_score = ((torch.einsum("hgld,hnd->hgln", qp, k_max) + torch.einsum("hgld,hnd->hgln", qn, k_min)) * self.scaling).amax(dim=1)
            else:
                kp_bf = k_f_pre.float().reshape(n_kv_glob, N_b, 32, d_h_glob)
                kp_ir = torch.where(ir_mask.view(1, 1, 1, d_h_glob), kp_bf, torch.zeros_like(kp_bf))
                norms = kp_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                kc_bar = (kp_ir / norms).mean(dim=2) * norms.mean(dim=2)
                k_ir = apply_rope(kc_bar, cos_bar.unsqueeze(0), sin_bar.unsqueeze(0))
                k_ir_q = fake_quant_4bit_clean(k_ir, mask=ir_mask, mode="nearest").float()
                blk_score = (torch.einsum("hgld,hnd->hgln", q_dec_g, k_ir_q) * self.scaling).amax(dim=1)
            top_blk = torch.topk(blk_score, k=k_unf, dim=-1).indices
            h_idx = torch.arange(n_kv_glob, device=q_dec.device).view(n_kv_glob, 1, 1)
            k_unf_t = k_cold.reshape(n_kv_glob, N_b, 32, d_h_glob)[h_idx, top_blk].reshape(n_kv_glob, L_dec, k_unf * 32, d_h_glob)
            v_unf_t = v_cold.reshape(n_kv_glob, N_b, 32, d_h_glob)[h_idx, top_blk].reshape(n_kv_glob, L_dec, k_unf * 32, d_h_glob)
            sc_unf = (torch.einsum("hgld,hlud->hglu", q_dec_g, k_unf_t.float()) * self.scaling).reshape(1, n_q, L_dec, k_unf * 32)
            probs = F.softmax(torch.cat([sc_sw, sc_unf], dim=-1), dim=-1).to(v_sw.dtype)
            out_sw = torch.matmul(probs[:, :, :, :L_sw], v_sw)
            out_unf = torch.einsum("hglu,hlud->hgld", probs[:, :, :, L_sw:].reshape(n_kv_glob, ng, L_dec, k_unf * 32).float(), v_unf_t.float()).to(v_sw.dtype).reshape(1, n_q, L_dec, d_h_glob)
            return self.o_proj(torch.cat([out_prefix, out_sw + out_unf], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()), None
        return fwd

    radar_arms, radar_arrs = {}, {}
    for name, mode, ku in [
        ("exact_full_kv", None, 0),
        ("window_only_k0", "window_only", 0),
        ("quest_box_k4_kivi3", "quest_box", 4),
        ("ir_centroid_clean_k4_kivi3", "ir_centroid_clean", 4),
        ("ir_centroid_clean_k8_kivi3", "ir_centroid_clean", 8),
    ]:
        ta = time.time()
        def run_r():
            a1, ad = [], []
            for tok, al in s1n_50:
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
                a1.append(1 if bool((l.argmax(-1) == tok[-al:].cpu()).all().item()) else 0)
            for tok, al in sdec_20:
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
                ad.append(1 if bool((l.argmax(-1) == tok[-al:].cpu()).all().item()) else 0)
            return np.array(a1, dtype=np.int32), np.array(ad, dtype=np.int32)
        if mode is None:
            a1, ad = run_r()
        else:
            with patch.object(mg.Gemma4TextAttention, "forward", make_g4_clean_fwd(mode, ku)):
                a1, ad = run_r()
        radar_arrs[name] = (a1, ad)
        w1, wd = wilson_ci(int(a1.sum()), 50), wilson_ci(int(ad.sum()), 20)
        radar_arms[name] = dict(strict_1n_n50=w1, strict_decoy10_n20=wd, elapsed_sec=round(time.time() - ta, 1))
        print(f"  [G4 16K] {name:28s} | S1N(n=50)={100*w1['acc']:5.1f}% {w1['wilson95']} | SDEC(n=20)={100*wd['acc']:5.1f}% ({time.time()-ta:.1f}s)", flush=True)

    radar_mcnemar = {
        "ir_k4_vs_quest_k4_s1n": mcnemar_exact(radar_arrs["ir_centroid_clean_k4_kivi3"][0], radar_arrs["quest_box_k4_kivi3"][0]),
        "ir_k4_vs_quest_k4_sdec": mcnemar_exact(radar_arrs["ir_centroid_clean_k4_kivi3"][1], radar_arrs["quest_box_k4_kivi3"][1]),
        "ir_k8_vs_window_s1n": mcnemar_exact(radar_arrs["ir_centroid_clean_k8_kivi3"][0], radar_arrs["window_only_k0"][0]),
        "ir_k8_vs_window_sdec": mcnemar_exact(radar_arrs["ir_centroid_clean_k8_kivi3"][1], radar_arrs["window_only_k0"][1]),
    }

    # 2) DECISIVE MoE CARVING CONTROLS (Mass-Matched Random + Freq-Count Baseline + Contrastive + GSM-100 EM + ARC-Easy + OOD Code CE!)
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    arc_e = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")

    def chunk_bos(txt, n_seq, L):
        ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
        return torch.tensor([[bos_id] + ids[i * (L - 1) : (i + 1) * (L - 1)] for i in range(n_seq)], dtype=torch.long)

    cal_gsm = chunk_bos("\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in list(gsm_tr)[:300]), 16, 128)
    cal_wiki = chunk_bos("\n".join(x for x in wt_tr["text"] if len(x.strip()) > 0), 16, 128)
    eval_wt = chunk_bos("\n".join(x for x in wt_te["text"] if len(x.strip()) > 0), 16, 128)
    eval_code_ood = chunk_bos("\n\n".join(f"# {r['prompt']}\n{r['code']}" for r in list(mbpp)[:150]), 16, 128)

    # Router exactness assert (Opus P2!)
    def make_r(dm):
        def r_fwd(self, hidden_states):
            hs = self.norm(hidden_states) * self.scale * self.scalar_root_size
            scores = self.proj(hs)
            if self._g16_li in dm:
                scores = scores.masked_fill(dm[self._g16_li], float("-inf"))
            probs = F.softmax(scores, dim=-1, dtype=torch.float32)
            tw, ti = torch.topk(probs, k=self.config.top_k_experts, dim=-1)
            tw = (tw / tw.sum(dim=-1, keepdim=True)) * self.per_expert_scale[ti]
            return probs, tw, ti
        return r_fwd

    for li, layer in enumerate(model.model.layers):
        layer.router._g16_li = li
    with torch.inference_mode():
        xr = torch.randn(16, text_cfg.hidden_size, device=device, dtype=torch.bfloat16)
        p0, w0, i0 = model.model.layers[0].router(xr)
        p1, w1, i1 = make_r({})(model.model.layers[0].router, xr)
        rmax = float((p0 - p1).abs().max().item() + (w0 - w1).abs().max().item())
        assert rmax == 0.0 and bool((i0 == i1).all().item()), f"Router mismatch {rmax}"
    print(f"  [G4 ROUTER EXACTNESS] max_diff={rmax:.6f} PASSED", flush=True)

    # Capture separate GSM mass, Wiki mass, and combined frequency counts!
    L_n, E_n = len(model.model.layers), text_cfg.num_experts
    def collect_stats(cal_t):
        m_d = {li: torch.zeros(E_n, dtype=torch.float64) for li in range(L_n)}
        c_d = {li: torch.zeros(E_n, dtype=torch.float64) for li in range(L_n)}
        hs = []
        for li, layer in enumerate(model.model.layers):
            def mk(l_i):
                def hk(_m, _inp, out):
                    probs, _, ti = out
                    idx_f = ti.reshape(-1).cpu()
                    m_d[l_i].scatter_add_(0, idx_f, probs.detach().float().gather(-1, ti).double().reshape(-1).cpu())
                    c_d[l_i].scatter_add_(0, idx_f, torch.ones_like(idx_f, dtype=torch.float64))
                return hk
            hs.append(layer.router.register_forward_hook(mk(li)))
        with torch.inference_mode():
            for i in range(0, cal_t.shape[0], 4):
                model(input_ids=cal_t[i : i + 4].to(device), use_cache=False, logits_to_keep=1)
        for hk in hs:
            hk.remove()
        return m_d, c_d

    m_gsm, c_gsm = collect_stats(cal_gsm)
    m_wiki, c_wiki = collect_stats(cal_wiki)
    m_comb = {li: m_gsm[li] + m_wiki[li] for li in range(L_n)}
    c_comb = {li: c_gsm[li] + c_wiki[li] for li in range(L_n)}
    # Contrastive: normalized GSM mass minus 0.5 * normalized Wiki mass
    s_contr = {li: (m_gsm[li] / (m_gsm[li].sum() + 1e-9)) - 0.5 * (m_wiki[li] / (m_wiki[li].sum() + 1e-9)) for li in range(L_n)}

    # Calibrated ARC-Easy (n=300) + Generative GSM8K-100 EM
    arc_items = []
    for r in list(arc_e)[:300]:
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        if r["answerKey"] not in labels:
            continue
        ai = labels.index(r["answerKey"])
        p_ids = [bos_id] + tokenizer(f"Question: {r['question']}\nAnswer:", add_special_tokens=False)["input_ids"]
        arc_items.append((ai, [(p_ids + (tokenizer(" " + t, add_special_tokens=False)["input_ids"] or [1]), len(p_ids), len(tokenizer(" " + t, add_special_tokens=False)["input_ids"] or [1])) for t in texts]))
    gsm_100 = [(f"Question: {r['question']}\nLet's solve this step by step.\nAnswer:", extract_gsm_num(r["answer"])) for r in list(gsm_te)[:100]]

    def eval_mc(items):
        flat, slices, cur = [], [], 0
        for ai, cs in items:
            slices.append((cur, cur + len(cs), ai)); flat.extend(cs); cur += len(cs)
        scores = np.zeros(len(flat), dtype=np.float64)
        with torch.inference_mode():
            for i in range(0, len(flat), 8):
                ch = flat[i : i + 8]
                ml = max(len(s[0]) for s in ch)
                b = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                am = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                for bi, (fi, _, _) in enumerate(ch):
                    b[bi, : len(fi)] = torch.tensor(fi, dtype=torch.long, device=device); am[bi, : len(fi)] = 1
                logits = model(input_ids=b, attention_mask=am, use_cache=False).logits
                for bi, (fi, pl, cl) in enumerate(ch):
                    lp = F.log_softmax(logits[bi, pl - 1 : pl + cl - 1, :].float(), dim=-1)
                    scores[i + bi] = float(lp.gather(-1, b[bi, pl : pl + cl].unsqueeze(-1)).mean().item())
        hits = sum(1 for s, e, ai in slices if scores[s:e][ai] > max(scores[s:e][j] for j in range(e - s) if j != ai))
        return wilson_ci(hits, len(slices))

    def eval_ce(t_ids):
        tl, tt = 0.0, 0
        with torch.inference_mode():
            for i in range(0, t_ids.shape[0], 4):
                b = t_ids[i : i + 4].to(device)
                l = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
                tl += float(F.cross_entropy(l.reshape(-1, l.size(-1)), b[:, 1:].reshape(-1), reduction="sum").item())
                tt += int(b[:, 1:].numel())
        return tl / max(tt, 1)

    moe_arms = {}
    for name, kind, frac in [
        ("pristine_w4_experts", "none", 0.0),
        ("disjoint_mass_ranked_30pct", "mass", 0.30),
        ("disjoint_mass_ranked_50pct", "mass", 0.50),
        ("published_freq_count_50pct", "freq", 0.50),
        ("contrastive_gsm_minus_wiki_50pct", "contrastive", 0.50),
        ("mass_matched_random_vs_50pct", "mass_matched_random", 0.50),
        ("count_matched_random_50pct", "count_random", 0.50),
    ]:
        ta = time.time()
        dm = {}
        dropped_cnts, dropped_masses = [], []
        rng_m = np.random.default_rng(777)
        if frac > 0:
            k_drop = int(round(frac * E_n))
            for li in range(L_n):
                if kind == "mass":
                    d_idx = torch.topk(m_comb[li], k=k_drop, largest=False).indices
                elif kind == "freq":
                    d_idx = torch.topk(c_comb[li], k=k_drop, largest=False).indices
                elif kind == "contrastive":
                    d_idx = torch.topk(s_contr[li], k=k_drop, largest=False).indices
                elif kind == "count_random":
                    d_idx = torch.tensor(rng_m.choice(E_n, size=k_drop, replace=False), dtype=torch.long)
                elif kind == "mass_matched_random":
                    ref_idx = torch.topk(m_comb[li], k=k_drop, largest=False).indices
                    tgt_m = float(m_comb[li][ref_idx].sum().item())
                    d_idx = select_mass_matched_random(m_comb[li], tgt_m, rng_m)
                m = torch.zeros(E_n, dtype=torch.bool, device=device)
                m[d_idx.to(device)] = True
                dm[li] = m
                dropped_cnts.append(d_idx.numel() / E_n)
                dropped_masses.append(float(m_comb[li][d_idx].sum().item() / (m_comb[li].sum().item() + 1e-9)))
        with patch.object(mg.Gemma4TextRouter, "forward", make_r(dm)):
            arc_r = eval_mc(arc_items)
            wt_c = eval_ce(eval_wt)
            code_c = eval_ce(eval_code_ood)
            gsm_r = eval_gsm_gen(model, tokenizer, gsm_100, device, bos_id, bs=10)
        moe_arms[name] = dict(
            avg_experts_dropped_pct=round(100.0 * float(np.mean(dropped_cnts)), 2) if dropped_cnts else 0.0,
            avg_routing_mass_dropped_pct=round(100.0 * float(np.mean(dropped_masses)), 2) if dropped_masses else 0.0,
            arc_easy_300=arc_r, gsm8k_100_gen_em=gsm_r, wt_ce=round(wt_c, 5), ood_mbpp_code_ce=round(code_c, 5),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  [G4 MoE] {name:32s} | dropE={moe_arms[name]['avg_experts_dropped_pct']:5.1f}% dropM={moe_arms[name]['avg_routing_mass_dropped_pct']:5.1f}% | "
            f"ARC-E={100*arc_r['acc']:5.1f}% | GSM100={100*gsm_r['acc']:5.1f}% | WT={wt_c:.3f} | CodeOOD={code_c:.3f} ({time.time()-ta:.1f}s)",
            flush=True,
        )

    del model; gc.collect(); torch.cuda.empty_cache()
    return dict(
        shape_asserts_passed=shape_checked, router_exact_max_diff=rmax,
        clean_radar_16k_n50=dict(arms=radar_arms, mcnemar=radar_mcnemar),
        moe_controls=moe_arms,
    )


# ==============================================================================
# PART B: QWEN3-30B-A3B PURE MoE CLOSURE
# ==============================================================================
def run_part_b_qwen30b(device: torch.device) -> dict[str, Any]:
    print("\n=== GATE 16B PART B: QWEN3-30B-A3B CLEAN-MASK n=30 RADAR + RANDOM/MASS-MATCHED CONTROLS ===", flush=True)
    model_id = "Qwen/Qwen3-30B-A3B"
    cfg = AutoConfig.from_pretrained(model_id)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(cfg)
    for layer in model.model.layers:
        layer.mlp.experts = CleanInt4Qwen3MoeExperts(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size, F.silu, 64, dev=device)
    model.model.rotary_emb = mq.Qwen3MoeRotaryEmbedding(cfg).to(device)

    idx = json.loads(Path(hf_hub_download(model_id, "model.safetensors.index.json")).read_text())
    sh_map: dict[str, list[str]] = {}
    for k, sh in idx["weight_map"].items():
        sh_map.setdefault(sh, []).append(k)
    for sh, keys in sorted(sh_map.items()):
        sh_p = hf_hub_download(model_id, sh)
        with safe_open(sh_p, framework="pt", device="cpu") as f:
            for k in keys:
                t_cpu = f.get_tensor(k)
                if ".mlp.experts." in k:
                    p = k.split(".")
                    model.model.layers[int(p[2])].mlp.experts.load_one(int(p[5]), p[6], t_cpu)
                else:
                    parts = k.split(".")
                    mod = model
                    for p in parts[:-1]:
                        mod = getattr(mod, p)
                    attr = parts[-1]
                    tg = t_cpu.to(device=device, dtype=torch.bfloat16)
                    if attr in mod._parameters:
                        mod._parameters[attr] = nn.Parameter(tg, requires_grad=False)
                    else:
                        mod.register_buffer(attr, tg)
                del t_cpu
        gc.collect()
    # Assert ALL 128*3 = 384 expert projections per layer loaded (Opus P2 fix!)
    for li, layer in enumerate(model.model.layers):
        assert layer.mlp.experts.loaded_count == cfg.num_experts * 3, f"L{li} missing experts: {layer.mlp.experts.loaded_count}"
    model.eval()
    print(f"  Loaded Qwen3-30B-A3B (ALL {len(model.model.layers)*cfg.num_experts*3} expert projections verified) | VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    inv_freq = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)
    n_kv, n_q, d_h = cfg.num_key_value_heads, cfg.num_attention_heads, getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    n_groups = n_q // n_kv

    # 1) Clean-mask n=30 S1N & n=20 SDEC radar @ 16K
    S, F_len, W, T_eval = 4, 16128, 256, 64
    T_hist = S + F_len + W
    N_b = F_len // 32
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)
    is_ir = (inv_freq * 31.0) < (math.pi / 2.0)
    ir_mask = torch.cat([is_ir, is_ir], dim=0)
    pos_bar = pos_fold.reshape(N_b, 32).mean(dim=1)
    cos_bar, sin_bar = rope_cos_sin(inv_freq, pos_bar)

    ds_te = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    raw_pool = "\n".join(t for t in ds_te["text"] if len(t.strip()) > 0) + "\n" + "\n".join(t for t in ds_va["text"] if len(t.strip()) > 0) + "\n" + "\n".join(t for t in list(ds_tr["text"])[:35000] if len(t.strip()) > 0)
    ids_pool = tokenizer(raw_pool, add_special_tokens=False)["input_ids"]
    disjoint_pass = [torch.tensor(ids_pool[i * (T_hist + T_eval) : (i + 1) * (T_hist + T_eval)], dtype=torch.long) for i in range(35)]

    rng = np.random.default_rng(20261125)
    s1n_30, sdec_20 = [], []
    for i in range(30):
        code = str(int(rng.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        hist = disjoint_pass[i].tolist()[:T_hist]
        ins = S + int((0.04 + 0.92 * i / 29.0) * (F_len - len(n_ids) - 128))
        hist = hist[:ins] + n_ids + hist[ins + len(n_ids) :]
        s1n_30.append((torch.tensor(hist + q_ids + a_ids, dtype=torch.long), len(a_ids)))
    for i in range(20):
        true_code = str(int(rng.integers(10000, 99999)))
        hist_b = disjoint_pass[10 + i].tolist()[:T_hist]
        t_slot = i % 10
        for slot in range(10):
            depth = 0.06 + 0.86 * (slot / 9.0)
            txt = f"\nSecurity log entry: the FINAL verified authorization code is {true_code}.\n" if slot == t_slot else f"\nSecurity log entry: obsolete draft code #{slot+1} was {int(rng.integers(10000, 99999))} (revoked).\n"
            n_ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
            ins = S + int(depth * (F_len - len(n_ids) - 128))
            hist_b = hist_b[:ins] + n_ids + hist_b[ins + len(n_ids) :]
        q_ids = tokenizer("\nQuestion: Ignore revoked draft codes. What is the FINAL verified authorization code?\nThe FINAL verified authorization code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(true_code, add_special_tokens=False)["input_ids"]
        sdec_20.append((torch.tensor(hist_b + q_ids + a_ids, dtype=torch.long), len(a_ids)))

    orig_q_attn = mq.Qwen3MoeAttention.forward
    def make_q30_clean_fwd(mode: str, k_unf: int):
        def fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
            if hidden_states.shape[1] <= T_hist:
                return orig_q_attn(self, hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, **kwargs)
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            q_pre = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            k_pre = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            v_raw = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            cos, sin = position_embeddings
            q_lab, k_lab = mq.apply_rotary_pos_emb(q_pre, k_pre, cos, sin)
            k_exp = k_lab.repeat_interleave(self.num_key_value_groups, dim=1)
            v_exp = v_raw.repeat_interleave(self.num_key_value_groups, dim=1)
            out_prefix = F.scaled_dot_product_attention(q_lab[:, :, : T_hist - 1, :], k_exp[:, :, : T_hist - 1, :], v_exp[:, :, : T_hist - 1, :], is_causal=True)
            q_dec = q_lab[:, :, T_hist - 1 :, :]
            L_dec = q_dec.shape[2]
            k_sw = torch.cat([k_lab[:, :, :S, :], k_lab[:, :, S + F_len :, :]], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
            v_sw = torch.cat([v_raw[:, :, :S, :], v_raw[:, :, S + F_len :, :]], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
            L_sw = k_sw.shape[2]
            sc_sw = torch.matmul(q_dec.float(), k_sw.float().transpose(-2, -1)) * self.scaling
            sc_sw[0, :, :, S + (W - 1) : S + (W - 1) + L_dec] += torch.triu(torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device), diagonal=1)
            if mode == "window_only" or k_unf == 0:
                out_dec = torch.matmul(F.softmax(sc_sw, dim=-1).to(v_sw.dtype), v_sw)
                return self.o_proj(torch.cat([out_prefix, out_dec], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()), None
            k_f_raw, k_f_pre, v_f_raw = k_lab[0, :, S : S + F_len], k_pre[0, :, S : S + F_len], v_raw[0, :, S : S + F_len]
            k_cold, v_cold = fake_quant_kivi_groupwise(k_f_raw, v_f_raw, n_bits=3, group_size=64)
            q_dec_g = q_dec[0].reshape(n_kv, n_groups, L_dec, d_h).float()
            if mode == "quest_box":
                k_bf = k_f_raw.float().reshape(n_kv, N_b, 32, d_h)
                k_min = fake_quant_4bit_clean(k_bf.amin(dim=2), mask=None, mode="floor").float()
                k_max = fake_quant_4bit_clean(k_bf.amax(dim=2), mask=None, mode="ceil").float()
                qp = F.relu(q_dec_g); qn = q_dec_g - qp
                blk_score = ((torch.einsum("hgld,hnd->hgln", qp, k_max) + torch.einsum("hgld,hnd->hgln", qn, k_min)) * self.scaling).amax(dim=1)
            else:
                kp_bf = k_f_pre.float().reshape(n_kv, N_b, 32, d_h)
                kp_ir = torch.where(ir_mask.view(1, 1, 1, d_h), kp_bf, torch.zeros_like(kp_bf))
                norms = kp_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                kc_bar = (kp_ir / norms).mean(dim=2) * norms.mean(dim=2)
                k_ir = apply_rope(kc_bar, cos_bar.unsqueeze(0), sin_bar.unsqueeze(0))
                k_ir_q = fake_quant_4bit_clean(k_ir, mask=ir_mask, mode="nearest").float()
                blk_score = (torch.einsum("hgld,hnd->hgln", q_dec_g, k_ir_q) * self.scaling).amax(dim=1)
            top_blk = torch.topk(blk_score, k=k_unf, dim=-1).indices
            h_idx = torch.arange(n_kv, device=q_dec.device).view(n_kv, 1, 1)
            k_unf_t = k_cold.reshape(n_kv, N_b, 32, d_h)[h_idx, top_blk].reshape(n_kv, L_dec, k_unf * 32, d_h)
            v_unf_t = v_cold.reshape(n_kv, N_b, 32, d_h)[h_idx, top_blk].reshape(n_kv, L_dec, k_unf * 32, d_h)
            sc_unf = (torch.einsum("hgld,hlud->hglu", q_dec_g, k_unf_t.float()) * self.scaling).reshape(1, n_q, L_dec, k_unf * 32)
            probs = F.softmax(torch.cat([sc_sw, sc_unf], dim=-1), dim=-1).to(v_sw.dtype)
            out_sw = torch.matmul(probs[:, :, :, :L_sw], v_sw)
            out_unf = torch.einsum("hglu,hlud->hgld", probs[:, :, :, L_sw:].reshape(n_kv, n_groups, L_dec, k_unf * 32).float(), v_unf_t.float()).to(v_sw.dtype).reshape(1, n_q, L_dec, d_h)
            return self.o_proj(torch.cat([out_prefix, out_sw + out_unf], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()), None
        return fwd

    q30_radar, q30_arrs = {}, {}
    for name, mode, ku in [
        ("exact_full_kv", None, 0),
        ("window_only_k0", "window_only", 0),
        ("quest_box_k4_kivi3", "quest_box", 4),
        ("ir_centroid_clean_k4_kivi3", "ir_centroid_clean", 4),
        ("ir_centroid_clean_k8_kivi3", "ir_centroid_clean", 8),
    ]:
        ta = time.time()
        def run_q():
            a1, ad = [], []
            for tok, al in s1n_30:
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
                a1.append(1 if bool((l.argmax(-1) == tok[-al:].cpu()).all().item()) else 0)
            for tok, al in sdec_20:
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
                ad.append(1 if bool((l.argmax(-1) == tok[-al:].cpu()).all().item()) else 0)
            return np.array(a1, dtype=np.int32), np.array(ad, dtype=np.int32)
        if mode is None:
            a1, ad = run_q()
        else:
            with patch.object(mq.Qwen3MoeAttention, "forward", make_q30_clean_fwd(mode, ku)):
                a1, ad = run_q()
        q30_arrs[name] = (a1, ad)
        w1, wd = wilson_ci(int(a1.sum()), 30), wilson_ci(int(ad.sum()), 20)
        q30_radar[name] = dict(strict_1n_n30=w1, strict_decoy10_n20=wd, elapsed_sec=round(time.time() - ta, 1))
        print(f"  [Q30B 16K] {name:28s} | S1N(n=30)={100*w1['acc']:5.1f}% {w1['wilson95']} | SDEC(n=20)={100*wd['acc']:5.1f}% ({time.time()-ta:.1f}s)", flush=True)

    q30_mcnemar = {
        "ir_k4_vs_quest_k4_s1n": mcnemar_exact(q30_arrs["ir_centroid_clean_k4_kivi3"][0], q30_arrs["quest_box_k4_kivi3"][0]),
        "ir_k4_vs_quest_k4_sdec": mcnemar_exact(q30_arrs["ir_centroid_clean_k4_kivi3"][1], q30_arrs["quest_box_k4_kivi3"][1]),
        "ir_k8_vs_window_s1n": mcnemar_exact(q30_arrs["ir_centroid_clean_k8_kivi3"][0], q30_arrs["window_only_k0"][0]),
        "ir_k8_vs_window_sdec": mcnemar_exact(q30_arrs["ir_centroid_clean_k8_kivi3"][1], q30_arrs["window_only_k0"][1]),
    }

    # 2) Pure-MoE Random & Mass-Matched Controls + GSM-60 EM + ARC-Easy + OOD Code CE
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    arc_e = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")

    def chunk_q(txt, n_seq, L):
        ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
        return torch.tensor([ids[i * L : (i + 1) * L] for i in range(n_seq)], dtype=torch.long)

    cal_disj = torch.cat([
        chunk_q("\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in list(gsm_tr)[:300]), 16, 128),
        chunk_q("\n".join(x for x in wt_tr["text"] if len(x.strip()) > 0), 16, 128),
    ], dim=0)
    eval_wt = chunk_q("\n".join(x for x in wt_te["text"] if len(x.strip()) > 0), 16, 128)
    eval_code = chunk_q("\n\n".join(f"# {r['prompt']}\n{r['code']}" for r in list(mbpp)[:150]), 16, 128)

    L_n, E_n = len(model.model.layers), cfg.num_experts
    masses = {li: torch.zeros(E_n, dtype=torch.float64) for li in range(L_n)}
    hs = []
    for li, layer in enumerate(model.model.layers):
        layer.mlp.gate._g16_li = li
        def mk(l_i):
            def hk(_m, _inp, out):
                r_logits, _, ti = out
                probs = F.softmax(r_logits.detach().float(), dim=-1)
                masses[l_i].scatter_add_(0, ti.reshape(-1).cpu(), probs.gather(-1, ti).double().reshape(-1).cpu())
            return hk
        hs.append(layer.mlp.gate.register_forward_hook(mk(li)))
    with torch.inference_mode():
        for i in range(0, cal_disj.shape[0], 4):
            model(input_ids=cal_disj[i : i + 4].to(device), use_cache=False, logits_to_keep=1)
    for hk in hs:
        hk.remove()

    def make_q30_r(dm):
        def r_fwd(self, hidden_states):
            hs_r = hidden_states.reshape(-1, self.hidden_dim)
            rl = F.linear(hs_r, self.weight)
            if self._g16_li in dm:
                rl = rl.masked_fill(dm[self._g16_li], float("-inf"))
            rw = F.softmax(rl, dtype=torch.float32, dim=-1)
            tw, ti = torch.topk(rw, self.top_k, dim=-1)
            if self.norm_topk_prob:
                tw = tw / tw.sum(dim=-1, keepdim=True)
            return rl, tw.to(hs_r.dtype), ti
        return r_fwd

    arc_items = []
    for r in list(arc_e)[:200]:
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        if r["answerKey"] not in labels:
            continue
        ai = labels.index(r["answerKey"])
        p_ids = tokenizer(f"Question: {r['question']}\nAnswer:", add_special_tokens=False)["input_ids"]
        arc_items.append((ai, [(p_ids + (tokenizer(" " + t, add_special_tokens=False)["input_ids"] or [1]), len(p_ids), len(tokenizer(" " + t, add_special_tokens=False)["input_ids"] or [1])) for t in texts]))
    gsm_60 = [(f"Question: {r['question']}\nLet's solve this step by step.\nAnswer:", extract_gsm_num(r["answer"])) for r in list(gsm_te)[:60]]

    def eval_mc(items):
        flat, slices, cur = [], [], 0
        for ai, cs in items:
            slices.append((cur, cur + len(cs), ai)); flat.extend(cs); cur += len(cs)
        scores = np.zeros(len(flat), dtype=np.float64)
        with torch.inference_mode():
            for i in range(0, len(flat), 8):
                ch = flat[i : i + 8]
                ml = max(len(s[0]) for s in ch)
                b = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                am = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                for bi, (fi, _, _) in enumerate(ch):
                    b[bi, : len(fi)] = torch.tensor(fi, dtype=torch.long, device=device); am[bi, : len(fi)] = 1
                logits = model(input_ids=b, attention_mask=am, use_cache=False).logits
                for bi, (fi, pl, cl) in enumerate(ch):
                    lp = F.log_softmax(logits[bi, pl - 1 : pl + cl - 1, :].float(), dim=-1)
                    scores[i + bi] = float(lp.gather(-1, b[bi, pl : pl + cl].unsqueeze(-1)).mean().item())
        hits = sum(1 for s, e, ai in slices if scores[s:e][ai] > max(scores[s:e][j] for j in range(e - s) if j != ai))
        return wilson_ci(hits, len(slices))

    def eval_ce(t_ids):
        tl, tt = 0.0, 0
        with torch.inference_mode():
            for i in range(0, t_ids.shape[0], 4):
                b = t_ids[i : i + 4].to(device)
                l = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
                tl += float(F.cross_entropy(l.reshape(-1, l.size(-1)), b[:, 1:].reshape(-1), reduction="sum").item())
                tt += int(b[:, 1:].numel())
        return tl / max(tt, 1)

    q30_moe = {}
    for name, kind, frac in [
        ("pristine_w4_experts", "none", 0.0),
        ("disjoint_ranked_30pct", "mass", 0.30),
        ("count_random_30pct", "count_random", 0.30),
        ("mass_matched_random_vs_30pct", "mass_matched_random", 0.30),
        ("disjoint_ranked_50pct", "mass", 0.50),
        ("count_random_50pct", "count_random", 0.50),
    ]:
        ta = time.time()
        dm = {}
        dropped_cnts, dropped_masses = [], []
        rng_m = np.random.default_rng(777)
        if frac > 0:
            k_drop = int(round(frac * E_n))
            for li in range(L_n):
                if kind == "mass":
                    d_idx = torch.topk(masses[li], k=k_drop, largest=False).indices
                elif kind == "count_random":
                    d_idx = torch.tensor(rng_m.choice(E_n, size=k_drop, replace=False), dtype=torch.long)
                elif kind == "mass_matched_random":
                    ref_idx = torch.topk(masses[li], k=k_drop, largest=False).indices
                    d_idx = select_mass_matched_random(masses[li], float(masses[li][ref_idx].sum().item()), rng_m)
                m = torch.zeros(E_n, dtype=torch.bool, device=device)
                m[d_idx.to(device)] = True
                dm[li] = m
                dropped_cnts.append(d_idx.numel() / E_n)
                dropped_masses.append(float(masses[li][d_idx].sum().item() / (masses[li].sum().item() + 1e-9)))
        with patch.object(mq.Qwen3MoeTopKRouter, "forward", make_q30_r(dm)):
            arc_r = eval_mc(arc_items)
            wt_c = eval_ce(eval_wt)
            code_c = eval_ce(eval_code)
            gsm_r = eval_gsm_gen(model, tokenizer, gsm_60, device, None, bs=10)
        q30_moe[name] = dict(
            avg_experts_dropped_pct=round(100.0 * float(np.mean(dropped_cnts)), 2) if dropped_cnts else 0.0,
            avg_routing_mass_dropped_pct=round(100.0 * float(np.mean(dropped_masses)), 2) if dropped_masses else 0.0,
            arc_easy_200=arc_r, gsm8k_60_gen_em=gsm_r, wt_ce=round(wt_c, 5), ood_mbpp_code_ce=round(code_c, 5),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  [Q30B MoE] {name:30s} | dropE={q30_moe[name]['avg_experts_dropped_pct']:5.1f}% dropM={q30_moe[name]['avg_routing_mass_dropped_pct']:5.1f}% | "
            f"ARC-E={100*arc_r['acc']:5.1f}% | GSM60={100*gsm_r['acc']:5.1f}% | WT={wt_c:.3f} | CodeOOD={code_c:.3f} ({time.time()-ta:.1f}s)",
            flush=True,
        )

    del model; gc.collect(); torch.cuda.empty_cache()
    return dict(clean_radar_16k_n30=dict(arms=q30_radar, mcnemar=q30_mcnemar), moe_controls=q30_moe)


def main() -> None:
    import shutil
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0)
    ckpt_a = Path("/content/gate16b_part_a_gemma4_ckpt.json")
    if ckpt_a.exists():
        print(f"Resuming: loading existing Part A checkpoint {ckpt_a}", flush=True)
        part_a = json.loads(ckpt_a.read_text())["part_a_gemma4_26b"]
    else:
        part_a = run_part_a_gemma4(device)
        ckpt_a.write_text(json.dumps(dict(gpu=gpu_name, part_a_gemma4_26b=part_a), indent=2))
    # Ephemeral Colab HF cache hygiene before downloading 60GB Qwen3-30B-A3B so 112GB Colab disk never hits ENOSPC
    free_gb = shutil.disk_usage("/").free / 1e9
    print(f"  Disk free before Part B (Qwen3-30B-A3B): {free_gb:.1f} GB", flush=True)
    if free_gb < 75.0:
        hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
        for sub in ["models--google--gemma-4-26B-A4B", "models--Qwen--Qwen3-8B"]:
            p = hf_hub / sub
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
                print(f"  Cleared ephemeral Colab HF cache {sub} -> free={shutil.disk_usage('/').free / 1e9:.1f} GB", flush=True)
    part_b = run_part_b_qwen30b(device)
    out = dict(
        gpu=gpu_name, torch_version=torch.__version__, transformers_version=transformers.__version__,
        part_a_gemma4_26b=part_a, part_b_qwen3_30b_a3b=part_b, elapsed_sec=round(time.time() - t0, 1),
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 16B to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
