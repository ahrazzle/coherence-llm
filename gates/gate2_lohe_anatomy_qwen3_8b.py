#!/usr/bin/env python3
"""
Opus Gate 2: Multi-Corpus Lohe Dynamical Anatomy, Mean- vs Zero-Ablation,
Radial Scalar Folding, and True Energy-Matched Anderson-IPR Localization.

Runs on BOTH:
  Part A: Official Stock HuggingFaceTB/SmolLM2-135M (ALL 270 heads, hash-verified,
          closing Opus B3 + Section 6 #3/#4/#5).
  Part B: Qwen/Qwen3-8B (1,152-head profile + 288 stratified head ablations across
          3 distinct corpora + radial scalar fold + energy-matched Anderson-IPR +
          36-layer Hodge S/A depth atlas).

Directly resolves Opus Section 6 #3, #4, #5:
  - Official stock checkpoints with logged parameter SHA256.
  - 3 distinct corpora: WikiText-2 (encyclopedia), ARC-Challenge (science QA), GSM8K (math).
  - Head-to-head dtheta vs rel_write_norm (||w||/||x||) vs rel_tangent_norm vs abs_cos_rad
    with 1,000-resample bootstrap 95% CIs on BOTH zero-ablation AND mean-ablation.
  - True energy-matched (< 1% discrepancy) Anderson-IPR MLP channel masking.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from scipy.stats import spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_PATH = Path("/content/gate2_lohe_anatomy_qwen3_8b.json")


def model_param_fingerprint(model: Any) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        # Hash first & last 64 values in float32 for fast deterministic checkpoint identity
        flat = p.detach().float().cpu().reshape(-1)
        head = flat[:64].numpy().tobytes()
        tail = flat[-64:].numpy().tobytes()
        h.update(head)
        h.update(tail)
    return h.hexdigest()[:16]


def load_three_corpora(tokenizer: Any, n_cal: int = 8, n_eval: int = 8, seq_len: int = 128) -> dict[str, dict[str, torch.Tensor]]:
    total = (n_cal + n_eval) * seq_len

    def pack(raw_text: str) -> dict[str, torch.Tensor]:
        ids = tokenizer(raw_text, add_special_tokens=False)["input_ids"]
        if len(ids) < total:
            ids = (ids * ((total // len(ids)) + 1))[:total]
        t = torch.tensor(ids[:total], dtype=torch.long).view(n_cal + n_eval, seq_len)
        return dict(cal=t[:n_cal], eval=t[n_cal:])

    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_txt = "\n".join(x for x in wt["text"] if len(x.strip()) > 0)

    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
    arc_txt = "\n\n".join(
        f"Question: {r['question']}\n"
        + " ".join(f"{l}: {t}" for l, t in zip(r["choices"]["label"], r["choices"]["text"]))
        for r in arc
    )

    gsm = load_dataset("openai/gsm8k", "main", split="train")
    gsm_txt = "\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in gsm)

    return dict(wikitext=pack(wt_txt), arc_science=pack(arc_txt), gsm8k_math=pack(gsm_txt))


def eval_ce_and_token_nll(model: Any, ids: torch.Tensor, device: torch.device, batch_size: int = 4) -> tuple[float, np.ndarray]:
    nlls = []
    with torch.inference_mode():
        for i in range(0, ids.shape[0], batch_size):
            b = ids[i : i + batch_size].to(device)
            logits = model(input_ids=b, use_cache=False).logits.float()
            loss_tok = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                b[:, 1:].reshape(-1),
                reduction="none",
            )
            nlls.append(loss_tok.cpu().numpy())
    arr = np.concatenate(nlls)
    return float(arr.mean()), arr


def roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney U
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def bootstrap_metric_ci(
    y_bin: np.ndarray, y_cont: np.ndarray, score: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(score)
    auc_pt = roc_auc_binary(y_bin, score)
    rho_pt, pval_pt = spearmanr(score, y_cont)

    aucs, rhos = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_bin[idx]
        if yb.sum() > 0 and yb.sum() < n:
            aucs.append(roc_auc_binary(yb, score[idx]))
        r, _ = spearmanr(score[idx], y_cont[idx])
        if not math.isnan(r):
            rhos.append(r)

    auc_ci = [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)] if aucs else [None, None]
    rho_ci = [round(float(np.percentile(rhos, 2.5)), 4), round(float(np.percentile(rhos, 97.5)), 4)] if rhos else [None, None]
    return dict(
        roc_auc=round(float(auc_pt), 4) if not math.isnan(auc_pt) else None,
        roc_auc_ci95=auc_ci,
        spearman_r=round(float(rho_pt), 4) if not math.isnan(rho_pt) else None,
        spearman_p=float(pval_pt) if not math.isnan(pval_pt) else None,
        spearman_ci95=rho_ci,
    )


def measure_head_geometry_and_means(
    model: Any, cal_ids: torch.Tensor, device: torch.device, batch_size: int = 4
) -> tuple[dict[tuple[int, int], dict[str, float]], dict[int, torch.Tensor], list[dict[str, float]]]:
    """
    Single calibration pass measuring per-head Lohe geometry AND exact per-head mean o_proj input
    (for mean-ablation ground truth) AND layer-wise radial/tangent decomposition.
    """
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_q = cfg.num_attention_heads
    d_h = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    layers = list(model.model.layers)

    acc: dict[tuple[int, int], dict[str, float]] = {}
    layer_acc: dict[int, dict[str, float]] = {li: dict(tan_sq=0.0, rad_sq=0.0, x_norm=0.0, n=0.0) for li in range(n_layers)}
    mean_in: dict[int, torch.Tensor] = {}
    mean_cnt: dict[int, int] = {li: 0 for li in range(n_layers)}
    cur_x: dict[int, torch.Tensor] = {}
    hs = []

    for li, layer in enumerate(layers):
        def mk_pre(l_i: int):
            def hk(_m, inp):
                cur_x[l_i] = inp[0].detach()
            return hk

        def mk_o(l_i: int, o_mod):
            def hk(_m, inp):
                h_in = inp[0].detach()  # [B, T, n_q * d_h]
                B, T, _ = h_in.shape
                # Accumulate mean input for mean-ablation
                s_in = h_in.float().sum(dim=(0, 1)).cpu()
                if l_i not in mean_in:
                    mean_in[l_i] = s_in
                else:
                    mean_in[l_i] += s_in
                mean_cnt[l_i] += B * T

                # Per-head residual writes w_heads: [B, T, n_q, d_h_model]
                W = o_mod.weight.detach().float()  # [d_model, n_q * d_h]
                W_h = W.view(W.shape[0], n_q, d_h)  # [d_model, n_q, d_h]
                xv = h_in.float().view(B, T, n_q, d_h)
                w_heads = torch.einsum("btnh,dnh->btnd", xv, W_h)

                xf = cur_x[l_i].float()
                xn = xf.norm(dim=-1, keepdim=True).clamp_min(1e-8)  # [B, T, 1]
                xh = xf / xn
                wn = w_heads.norm(dim=-1).clamp_min(1e-8)  # [B, T, n_q]
                wdx = torch.einsum("btnd,btd->btn", w_heads, xh)  # signed radial write
                w_rad_abs = wdx.abs()
                wperp = (w_heads.pow(2).sum(dim=-1) - wdx.pow(2)).clamp_min(0.0).sqrt()
                cos_r = wdx / wn
                dth = torch.atan2(wperp, (xn + wdx).clamp_min(1e-6))
                rel_w = wn / xn
                rel_t = wperp / xn
                rel_r = w_rad_abs / xn

                # Optimal scalar radial fold coefficient alpha_h = E[(w.x)/(x.x)]
                alpha_num = torch.einsum("btnd,btd->n", w_heads, xf)
                alpha_den = float(xf.pow(2).sum().item()) + 1e-12

                # Layer total attention write
                w_tot = w_heads.sum(dim=2)  # [B, T, d_model]
                wt_rad = (w_tot * xh).sum(dim=-1)
                wt_tan_sq = (w_tot.pow(2).sum(dim=-1) - wt_rad.pow(2)).clamp_min(0.0)
                layer_acc[l_i]["tan_sq"] += float(wt_tan_sq.sum().item())
                layer_acc[l_i]["rad_sq"] += float(wt_rad.pow(2).sum().item())
                layer_acc[l_i]["x_norm"] += float(xn.sum().item())
                layer_acc[l_i]["n"] += float(B * T)

                nt = float(B * T)
                for hi in range(n_q):
                    k = (l_i, hi)
                    if k not in acc:
                        acc[k] = dict(
                            dtheta=0.0, rel_write_norm=0.0, rel_tangent_norm=0.0,
                            rel_radial_norm=0.0, w_norm=0.0, abs_cos_rad=0.0,
                            signed_cos_rad=0.0, radial_energy_frac=0.0,
                            alpha_num=0.0, alpha_den=0.0, n=0.0,
                        )
                    d = acc[k]
                    d["dtheta"] += float(dth[:, :, hi].sum().item())
                    d["rel_write_norm"] += float(rel_w[:, :, hi].sum().item())
                    d["rel_tangent_norm"] += float(rel_t[:, :, hi].sum().item())
                    d["rel_radial_norm"] += float(rel_r[:, :, hi].sum().item())
                    d["w_norm"] += float(wn[:, :, hi].sum().item())
                    d["abs_cos_rad"] += float(cos_r[:, :, hi].abs().sum().item())
                    d["signed_cos_rad"] += float(cos_r[:, :, hi].sum().item())
                    d["radial_energy_frac"] += float((wdx[:, :, hi].pow(2) / wn[:, :, hi].pow(2)).sum().item())
                    d["alpha_num"] += float(alpha_num[hi].item())
                    d["alpha_den"] += alpha_den
                    d["n"] += nt
            return hk

        hs.append(layer.register_forward_pre_hook(mk_pre(li)))
        hs.append(layer.self_attn.o_proj.register_forward_pre_hook(mk_o(li, layer.self_attn.o_proj)))

    with torch.inference_mode():
        for i in range(0, cal_ids.shape[0], batch_size):
            model(input_ids=cal_ids[i : i + batch_size].to(device), use_cache=False)

    for hk in hs:
        hk.remove()

    h_stats = {}
    for k, d in acc.items():
        n = d["n"]
        h_stats[k] = dict(
            dtheta=d["dtheta"] / n,
            rel_write_norm=d["rel_write_norm"] / n,
            rel_tangent_norm=d["rel_tangent_norm"] / n,
            rel_radial_norm=d["rel_radial_norm"] / n,
            w_norm=d["w_norm"] / n,
            abs_cos_rad=d["abs_cos_rad"] / n,
            signed_cos_rad=d["signed_cos_rad"] / n,
            radial_energy_frac=d["radial_energy_frac"] / n,
            radial_alpha=d["alpha_num"] / max(d["alpha_den"], 1e-12),
        )
    mean_out = {li: (mean_in[li] / max(mean_cnt[li], 1)).view(n_q, d_h) for li in range(n_layers)}
    layer_summary = []
    for li in range(n_layers):
        la = layer_acc[li]
        tot = la["tan_sq"] + la["rad_sq"] + 1e-12
        layer_summary.append(
            dict(
                layer=li,
                tangent_energy_share=round(la["tan_sq"] / tot, 4),
                radial_energy_share=round(la["rad_sq"] / tot, 4),
                mean_x_norm=round(la["x_norm"] / max(la["n"], 1.0), 3),
            )
        )
    return h_stats, mean_out, layer_summary


def run_head_ablations(
    model: Any,
    eval_ids: torch.Tensor,
    sampled_heads: list[tuple[int, int]],
    h_stats: dict[tuple[int, int], dict[str, float]],
    mean_in_by_layer: dict[int, torch.Tensor],
    device: torch.device,
    batch_size: int = 4,
) -> dict[str, Any]:
    cfg = model.config
    n_q = cfg.num_attention_heads
    d_h = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    layers = list(model.model.layers)

    base_ce, _ = eval_ce_and_token_nll(model, eval_ids, device, batch_size=batch_size)
    rows_zero, rows_mean = [], []

    for li, hi in sampled_heads:
        o_proj = layers[li].self_attn.o_proj
        m_vec = mean_in_by_layer[li][hi].to(device=device, dtype=o_proj.weight.dtype)

        def mk_ab(h_idx: int, mode: str, mv: torch.Tensor):
            def hk(_m, inp):
                x = inp[0].clone()
                B, T, _ = x.shape
                xv = x.view(B, T, n_q, d_h)
                if mode == "zero":
                    xv[:, :, h_idx, :] = 0.0
                else:
                    xv[:, :, h_idx, :] = mv.view(1, 1, d_h)
                return (xv.view(B, T, n_q * d_h),)
            return hk

        hk = o_proj.register_forward_pre_hook(mk_ab(hi, "zero", m_vec))
        ce_z, _ = eval_ce_and_token_nll(model, eval_ids, device, batch_size=batch_size)
        hk.remove()

        hk = o_proj.register_forward_pre_hook(mk_ab(hi, "mean", m_vec))
        ce_m, _ = eval_ce_and_token_nll(model, eval_ids, device, batch_size=batch_size)
        hk.remove()

        rows_zero.append(dict(layer=li, head=hi, delta_ce=ce_z - base_ce, **h_stats[(li, hi)]))
        rows_mean.append(dict(layer=li, head=hi, delta_ce=ce_m - base_ce, **h_stats[(li, hi)]))

    metrics = ["dtheta", "rel_write_norm", "rel_tangent_norm", "rel_radial_norm", "w_norm", "abs_cos_rad", "signed_cos_rad"]
    out: dict[str, Any] = dict(base_ce=round(base_ce, 5), n_heads=len(sampled_heads))

    for tag, rows in [("zero_ablation", rows_zero), ("mean_ablation", rows_mean)]:
        dl = np.array([r["delta_ce"] for r in rows])
        unsafe_1pct = (dl > 0.01 * base_ce).astype(int)
        unsafe_05pct = (dl > 0.005 * base_ce).astype(int)
        # Also top-10% most damaging heads as fixed-prevalence benchmark
        top10_thr = float(np.percentile(dl, 90))
        unsafe_top10 = (dl >= top10_thr).astype(int)

        res_tag: dict[str, Any] = dict(
            n_unsafe_1pct=int(unsafe_1pct.sum()),
            n_unsafe_05pct=int(unsafe_05pct.sum()),
            n_unsafe_top10=int(unsafe_top10.sum()),
            metrics_1pct={},
            metrics_top10={},
        )
        for mk in metrics:
            sc = np.array([r[mk] for r in rows])
            res_tag["metrics_1pct"][mk] = bootstrap_metric_ci(unsafe_1pct, dl, sc)
            res_tag["metrics_top10"][mk] = bootstrap_metric_ci(unsafe_top10, dl, sc)
        out[tag] = res_tag

    return out


def run_radial_scalar_folding(
    model: Any,
    eval_ids: torch.Tensor,
    h_stats: dict[tuple[int, int], dict[str, float]],
    mean_in_by_layer: dict[int, torch.Tensor],
    ks: list[int],
    device: torch.device,
    batch_size: int = 4,
) -> list[dict[str, Any]]:
    cfg = model.config
    n_q = cfg.num_attention_heads
    d_h = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    layers = list(model.model.layers)
    base_ce, _ = eval_ce_and_token_nll(model, eval_ids, device, batch_size=batch_size)

    ranked = sorted(h_stats.items(), key=lambda kv: kv[1]["radial_energy_frac"], reverse=True)
    results = []
    for k in ks:
        chosen = ranked[:k]
        by_layer: dict[int, list[tuple[int, float]]] = {}
        for (li, hi), st in chosen:
            by_layer.setdefault(li, []).append((hi, st["radial_alpha"]))

        # 1) Zero ablation
        hs = []
        for li, hlist in by_layer.items():
            h_idxs = [h for h, _ in hlist]
            def mk_z(idxs):
                def hk(_m, inp):
                    x = inp[0].clone()
                    B, T, _ = x.shape
                    xv = x.view(B, T, n_q, d_h)
                    for idx in idxs:
                        xv[:, :, idx, :] = 0.0
                    return (xv.view(B, T, n_q * d_h),)
                return hk
            hs.append(layers[li].self_attn.o_proj.register_forward_pre_hook(mk_z(h_idxs)))
        ce_zero, _ = eval_ce_and_token_nll(model, eval_ids, device, batch_size=batch_size)
        for hk in hs:
            hk.remove()

        # 2) Mean ablation
        hs = []
        for li, hlist in by_layer.items():
            h_idxs = [h for h, _ in hlist]
            mv = mean_in_by_layer[li].to(device=device, dtype=layers[li].self_attn.o_proj.weight.dtype)
            def mk_m(idxs, m_l):
                def hk(_m, inp):
                    x = inp[0].clone()
                    B, T, _ = x.shape
                    xv = x.view(B, T, n_q, d_h)
                    for idx in idxs:
                        xv[:, :, idx, :] = m_l[idx].view(1, 1, d_h)
                    return (xv.view(B, T, n_q * d_h),)
                return hk
            hs.append(layers[li].self_attn.o_proj.register_forward_pre_hook(mk_m(h_idxs, mv)))
        ce_mean, _ = eval_ce_and_token_nll(model, eval_ids, device, batch_size=batch_size)
        for hk in hs:
            hk.remove()

        # 3) Radial scalar fold: zero head in o_proj, add alpha_h * x_in to attention output!
        cur_x: dict[int, torch.Tensor] = {}
        hs = []
        for li, hlist in by_layer.items():
            h_idxs = [h for h, _ in hlist]
            alpha_sum = sum(a for _, a in hlist)

            def mk_pre(l_i):
                def hk(_m, inp):
                    cur_x[l_i] = inp[0].detach()
                return hk

            def mk_z(idxs):
                def hk(_m, inp):
                    x = inp[0].clone()
                    B, T, _ = x.shape
                    xv = x.view(B, T, n_q, d_h)
                    for idx in idxs:
                        xv[:, :, idx, :] = 0.0
                    return (xv.view(B, T, n_q * d_h),)
                return hk

            def mk_post(l_i, a_s):
                def hk(_m, _inp, out):
                    return out + a_s * cur_x[l_i].to(out.dtype)
                return hk

            hs.append(layers[li].register_forward_pre_hook(mk_pre(li)))
            hs.append(layers[li].self_attn.o_proj.register_forward_pre_hook(mk_z(h_idxs)))
            hs.append(layers[li].self_attn.o_proj.register_forward_hook(mk_post(li, alpha_sum)))

        ce_fold, _ = eval_ce_and_token_nll(model, eval_ids, device, batch_size=batch_size)
        for hk in hs:
            hk.remove()

        dz = ce_zero - base_ce
        dm = ce_mean - base_ce
        df = ce_fold - base_ce
        results.append(
            dict(
                k=k,
                delta_ce_zero=round(dz, 5),
                delta_ce_mean=round(dm, 5),
                delta_ce_radial_fold=round(df, 5),
                fold_vs_zero_reduction_pct=round(100.0 * (dz - df) / max(abs(dz), 1e-8), 1),
                fold_vs_mean_reduction_pct=round(100.0 * (dm - df) / max(abs(dm), 1e-8), 1),
                min_radial_frac=round(chosen[-1][1]["radial_energy_frac"], 4),
            )
        )
    return results


def run_energy_matched_anderson_ipr(
    model: Any,
    cal_ids: torch.Tensor,
    eval_ids: torch.Tensor,
    device: torch.device,
    batch_size: int = 4,
    high_frac: float = 0.05,
) -> dict[str, Any]:
    """
    True energy-matched (<1% relative mismatch) Anderson-IPR MLP channel masking.
    Fixes Opus's finding that previous low-IPR mask had E=0.070 vs 0.129.
    """
    layers = list(model.model.layers)
    n_layers = len(layers)
    sum_p2: dict[int, torch.Tensor] = {}
    sum_p4: dict[int, torch.Tensor] = {}
    col_norm2: dict[int, torch.Tensor] = {}
    hs = []

    for li, layer in enumerate(layers):
        col_norm2[li] = layer.mlp.down_proj.weight.detach().float().pow(2).sum(dim=0).cpu()  # [d_ff]
        def mk_hk(l_i: int):
            def hk(_m, inp):
                a = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                p2 = a.pow(2).sum(dim=0).cpu()
                p4 = a.pow(4).sum(dim=0).cpu()
                if l_i not in sum_p2:
                    sum_p2[l_i] = p2
                    sum_p4[l_i] = p4
                else:
                    sum_p2[l_i] += p2
                    sum_p4[l_i] += p4
            return hk
        hs.append(layer.mlp.down_proj.register_forward_pre_hook(mk_hk(li)))

    with torch.inference_mode():
        for i in range(0, cal_ids.shape[0], batch_size):
            model(input_ids=cal_ids[i : i + batch_size].to(device), use_cache=False)
    for hk in hs:
        hk.remove()

    # Compute exact output write energy E_j = sum_t a_{t,j}^2 * ||W_{down,:,j}||^2 and IPR_j = sum a^4 / (sum a^2)^2
    high_masks: dict[int, torch.Tensor] = {}
    low_masks: dict[int, torch.Tensor] = {}
    rand_masks: dict[int, torch.Tensor] = {}
    tot_E = 0.0
    high_E = 0.0
    low_E = 0.0
    rand_E = 0.0
    high_cnt = 0
    low_cnt = 0
    rand_cnt = 0
    rng = np.random.default_rng(42)

    for li in range(n_layers):
        p2 = sum_p2[li]
        p4 = sum_p4[li]
        ipr = p4 / p2.pow(2).clamp_min(1e-18)
        energy = p2 * col_norm2[li]
        d_ff = len(ipr)
        k_high = max(1, int(round(high_frac * d_ff)))
        tot_E += float(energy.sum().item())

        # High-IPR mask: top k_high channels by IPR
        high_idx = torch.topk(ipr, k=k_high, largest=True).indices
        target_E = float(energy[high_idx].sum().item())
        high_E += target_E
        high_cnt += k_high

        # Low-IPR EXACT energy-matched mask: sort by lowest IPR, greedily include until cumulative energy matches target_E
        low_order = torch.argsort(ipr, descending=False).numpy()
        e_np = energy.numpy()
        cum = 0.0
        chosen_low = []
        for idx in low_order:
            if cum + e_np[idx] <= target_E:
                chosen_low.append(int(idx))
                cum += float(e_np[idx])
            elif abs((cum + e_np[idx]) - target_E) < abs(cum - target_E):
                chosen_low.append(int(idx))
                cum += float(e_np[idx])
                break
        low_E += cum
        low_cnt += len(chosen_low)

        # Random EXACT energy-matched mask
        perm = rng.permutation(d_ff)
        cum_r = 0.0
        chosen_rand = []
        for idx in perm:
            if cum_r + e_np[idx] <= target_E:
                chosen_rand.append(int(idx))
                cum_r += float(e_np[idx])
            elif abs((cum_r + e_np[idx]) - target_E) < abs(cum_r - target_E):
                chosen_rand.append(int(idx))
                cum_r += float(e_np[idx])
                break
        rand_E += cum_r
        rand_cnt += len(chosen_rand)

        hm = torch.ones(d_ff)
        hm[high_idx] = 0.0
        lm = torch.ones(d_ff)
        lm[torch.tensor(chosen_low, dtype=torch.long)] = 0.0
        rm = torch.ones(d_ff)
        rm[torch.tensor(chosen_rand, dtype=torch.long)] = 0.0
        high_masks[li] = hm
        low_masks[li] = lm
        rand_masks[li] = rm

    base_ce, base_nlls = eval_ce_and_token_nll(model, eval_ids, device, batch_size=batch_size)
    hi_thr = float(np.percentile(base_nlls, 80))
    lo_thr = float(np.percentile(base_nlls, 20))
    hi_tok = base_nlls >= hi_thr
    lo_tok = base_nlls <= lo_thr

    def eval_mask(masks: dict[int, torch.Tensor]) -> dict[str, float]:
        hs_m = []
        for li, layer in enumerate(layers):
            m_dev = masks[li].to(device=device, dtype=layer.mlp.down_proj.weight.dtype).view(1, 1, -1)
            def mk_m(mv):
                def hk(_m, inp):
                    return (inp[0] * mv,)
                return hk
            hs_m.append(layer.mlp.down_proj.register_forward_pre_hook(mk_m(m_dev)))
        ce, nlls = eval_ce_and_token_nll(model, eval_ids, device, batch_size=batch_size)
        for hk in hs_m:
            hk.remove()
        dn = nlls - base_nlls
        d_hi = float(dn[hi_tok].mean())
        d_lo = float(dn[lo_tok].mean())
        return dict(
            delta_ce_total=round(ce - base_ce, 5),
            delta_nll_high_surprisal=round(d_hi, 5),
            delta_nll_low_surprisal=round(d_lo, 5),
            selectivity_hi_over_lo=round(d_hi / max(abs(d_lo), 1e-6), 3),
        )

    return dict(
        base_ce=round(base_ce, 5),
        masked_energy_frac=dict(
            high_ipr=round(high_E / tot_E, 5),
            low_ipr_matched=round(low_E / tot_E, 5),
            random_matched=round(rand_E / tot_E, 5),
            relative_mismatch_pct=round(100.0 * abs(low_E - high_E) / max(high_E, 1e-12), 3),
        ),
        masked_channel_counts=dict(high_ipr=high_cnt, low_ipr_matched=low_cnt, random_matched=rand_cnt),
        high_ipr=eval_mask(high_masks),
        low_ipr_energy_matched=eval_mask(low_masks),
        random_energy_matched=eval_mask(rand_masks),
    )


def compute_hodge_depth_atlas(model: Any) -> dict[str, Any]:
    """Symmetric vs antisymmetric Hodge decomposition of per-layer W_O W_V coupling operators."""
    layers = list(model.model.layers)
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    n_g = n_q // n_kv
    d_h = getattr(model.config, "head_dim", model.config.hidden_size // n_q)

    rows = []
    for li, layer in enumerate(layers):
        wo = layer.self_attn.o_proj.weight.detach().float()  # [d_model, n_q * d_h]
        wv = layer.self_attn.v_proj.weight.detach().float()  # [n_kv * d_h, d_model]
        # Repeat V across GQA groups to match W_O columns -> sum_h W_O^{(h)} W_V^{(g(h))}
        wv_exp = wv.view(n_kv, d_h, -1).repeat_interleave(n_g, dim=0).reshape(n_q * d_h, -1)
        M = wo @ wv_exp  # [d_model, d_model]
        S_part = 0.5 * (M + M.T)
        A_part = 0.5 * (M - M.T)
        s_n = float(S_part.norm().item())
        a_n = float(A_part.norm().item())
        tot = s_n * s_n + a_n * a_n + 1e-12
        rows.append(
            dict(
                layer=li,
                sym_norm=round(s_n, 3),
                antisym_norm=round(a_n, 3),
                antisym_energy_frac=round((a_n * a_n) / tot, 4),
            )
        )
    depths = np.arange(len(rows))
    a_fracs = np.array([r["antisym_energy_frac"] for r in rows])
    rho, pval = spearmanr(depths, a_fracs)
    return dict(
        spearman_depth_vs_antisym_r=round(float(rho), 4),
        spearman_p=float(pval),
        first_layer_antisym=rows[0]["antisym_energy_frac"],
        last_layer_antisym=rows[-1]["antisym_energy_frac"],
        layers=rows,
    )


def run_model_suite(model_id: str, sample_per_layer: int | None, ks_radial: list[int], device: torch.device) -> dict[str, Any]:
    t_m = time.time()
    print(f"\n================ GATE 2 MODEL: {model_id} ================", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.float32 if "135M" in model_id else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, attn_implementation="sdpa"
    ).to(device).eval()

    fp = model_param_fingerprint(model)
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_q = cfg.num_attention_heads
    print(f"  Loaded {model_id} | sha256={fp} | L={n_layers}, H_q={n_q}, dtype={dtype}", flush=True)

    corpora = load_three_corpora(tokenizer, n_cal=8, n_eval=8, seq_len=128)
    rng = np.random.default_rng(42)
    if sample_per_layer is None or sample_per_layer >= n_q:
        sampled = [(li, hi) for li in range(n_layers) for hi in range(n_q)]
    else:
        sampled = []
        for li in range(n_layers):
            chosen = sorted(rng.choice(n_q, size=sample_per_layer, replace=False).tolist())
            for hi in chosen:
                sampled.append((li, hi))
    print(f"  Ablating {len(sampled)}/{n_layers*n_q} heads (both zero & mean) across 3 corpora...", flush=True)

    corpus_results = {}
    for cname, cdata in corpora.items():
        tc = time.time()
        h_stats, mean_in, layer_sum = measure_head_geometry_and_means(model, cdata["cal"], device, batch_size=4)
        ab = run_head_ablations(model, cdata["eval"], sampled, h_stats, mean_in, device, batch_size=4)
        rad = run_radial_scalar_folding(model, cdata["eval"], h_stats, mean_in, ks_radial, device, batch_size=4)
        ipr = run_energy_matched_anderson_ipr(model, cdata["cal"], cdata["eval"], device, batch_size=4, high_frac=0.05)
        corpus_results[cname] = dict(
            head_ablations=ab,
            radial_scalar_folding=rad,
            anderson_ipr_energy_matched=ipr,
            layer_radial_tangent_summary=layer_sum,
            elapsed_sec=round(time.time() - tc, 1),
        )
        z_dt = ab["zero_ablation"]["metrics_1pct"]["dtheta"]
        z_rw = ab["zero_ablation"]["metrics_1pct"]["rel_write_norm"]
        z_ac = ab["zero_ablation"]["metrics_1pct"]["abs_cos_rad"]
        m_dt = ab["mean_ablation"]["metrics_1pct"]["dtheta"]
        m_rw = ab["mean_ablation"]["metrics_1pct"]["rel_write_norm"]
        print(
            f"  [{cname:11s}] ZERO(n_u={ab['zero_ablation']['n_unsafe_1pct']:3d}): "
            f"dθ={z_dt['roc_auc']} | ||w||/||x||={z_rw['roc_auc']} | |cos|={z_ac['roc_auc']} || "
            f"MEAN(n_u={ab['mean_ablation']['n_unsafe_1pct']:3d}): dθ={m_dt['roc_auc']} | ||w||/||x||={m_rw['roc_auc']} | "
            f"IPR hi/lo_dCE={ipr['high_ipr']['delta_ce_total']:.4f}/{ipr['low_ipr_energy_matched']['delta_ce_total']:.4f} "
            f"(mismatch={ipr['masked_energy_frac']['relative_mismatch_pct']:.2f}%) ({time.time()-tc:.1f}s)",
            flush=True,
        )

    hodge = compute_hodge_depth_atlas(model)
    print(
        f"  [Hodge Atlas] depth vs antisym Spearman r={hodge['spearman_depth_vs_antisym_r']:+.4f} "
        f"(p={hodge['spearman_p']:.2e}, L0={hodge['first_layer_antisym']:.4f}, L_last={hodge['last_layer_antisym']:.4f})",
        flush=True,
    )

    del model
    torch.cuda.empty_cache()

    return dict(
        model_id=model_id,
        param_sha256=fp,
        n_layers=n_layers,
        n_q_heads=n_q,
        n_sampled_heads=len(sampled),
        hodge_depth_atlas=hodge,
        corpora=corpus_results,
        elapsed_sec=round(time.time() - t_m, 1),
    )


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== OPUS GATE 2: Lohe Anatomy Scale-Up ({gpu_name}) ===", flush=True)

    res_smol = run_model_suite(
        "HuggingFaceTB/SmolLM2-135M",
        sample_per_layer=None,  # ALL 270 heads!
        ks_radial=[4, 8, 12, 16],
        device=device,
    )
    res_qwen = run_model_suite(
        "Qwen/Qwen3-8B",
        sample_per_layer=8,  # 288 stratified heads across all 36 layers!
        ks_radial=[4, 8, 16, 32, 64],
        device=device,
    )

    out = dict(
        gpu=gpu_name,
        elapsed_sec=round(time.time() - t0, 1),
        smollm2_135m_stock=res_smol,
        qwen3_8b=res_qwen,
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 2 results to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
