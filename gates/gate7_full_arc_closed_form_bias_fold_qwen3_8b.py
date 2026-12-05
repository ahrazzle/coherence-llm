#!/usr/bin/env python3
"""
Gate 7: Full 1,172-Item ARC-Challenge OOD Verification of Pure-Geometry Pruning +
Constant Mean-Vector Bias Folding + Closed-Form Linear-Algebra Tuning Fork on Qwen/Qwen3-8B.

Resolves Gate 4's statistical power limit (150 -> ALL 1,172 ARC-Challenge test items,
shrinking bootstrap CI widths by ~2.8x!) and tests our complete zero-backprop geometric
compression pipeline head-to-head:
  1. Pruning policy comparison (same 20% MLP + 12.5% head cut across 18 strided layers):
     - naive_wnorm_pruned         : prune lowest Frobenius weight-norm heads (Gate 4 baseline)
     - lohe_relkick_pruned        : prune lowest relative residual kick ||w_h||/||x|| (Gate 2 winner!)
     - lohe_relkick_plus_meanbias : same Lohe pruning + constant mean-vector bias folding
                                    (zero runtime KV/attention cost for pruned heads!)
  2. Pure Closed-Form Linear Algebra Tuning Fork (ZERO backpropagation!):
     - naive_plus_closed_form          : Gate 4 baseline + closed-form (N=8,192 cal tokens, ZERO ARC!)
     - lohe_plus_closed_form           : Lohe rel-kick pruning + closed-form (bias-free, exact GGUF!)
     - lohe_meanbias_plus_closed_form  : Lohe rel-kick + mean-bias fold + closed-form!
     - lohe_meanbias_cf_plus_chord_kl  : + Top-64 Full-Chord KL polish!

Evaluates EVERY arm on:
  - ALL 1,172 official ARC-Challenge TEST questions (strictly zero-shot OOD, paired bootstrap 95% CIs!)
  - WikiText-2 TEST prose CE + KL to pristine
  - GSM8K TEST math CE + KL to pristine
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
OUT_PATH = Path("/content/gate7_full_arc_closed_form_bias_fold_qwen3_8b.json")


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def build_datasets(tokenizer: Any, seq_len: int = 128) -> dict[str, Any]:
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    arc_te = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")

    def pack(raw: str, n_seq: int, offset_seq: int = 0) -> torch.Tensor:
        ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
        s = offset_seq * seq_len
        e = (offset_seq + n_seq) * seq_len
        assert len(ids) >= e
        return torch.tensor(ids[s:e], dtype=torch.long).view(n_seq, seq_len)

    wt_tr_txt = "\n".join(x for x in wt_tr["text"] if len(x.strip()) > 0)
    wt_va_txt = "\n".join(x for x in wt_va["text"] if len(x.strip()) > 0)
    wt_te_txt = "\n".join(x for x in wt_te["text"] if len(x.strip()) > 0)
    gsm_tr_txt = "\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in gsm_tr)
    gsm_te_txt = "\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in gsm_te)

    # Richer calibration mix: 64 seqs = 8,192 tokens (40 WT train + 24 GSM8K train, ZERO ARC!)
    cal_mix = torch.cat([pack(wt_tr_txt, 40, 0), pack(gsm_tr_txt, 24, 0)], dim=0)
    val_gate = pack(wt_va_txt, 8, 0)
    eval_wt = pack(wt_te_txt, 16, 0)
    eval_gsm = pack(gsm_te_txt, 16, 0)

    # ALL official ARC-Challenge test items (~1,172)
    arc_items = []
    for r in arc_te:
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        ans = r["answerKey"]
        if ans not in labels or len(labels) < 2:
            continue
        arc_items.append(dict(id=r["id"], question=r["question"], choices=texts, ans_idx=labels.index(ans)))

    # Pre-tokenize and group for fast batched evaluation on Blackwell!
    arc_tok = []
    for it in arc_items:
        prompt = f"Question: {it['question']}\nAnswer:"
        p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        choice_seqs = []
        for ch in it["choices"]:
            c_ids = tokenizer(" " + ch, add_special_tokens=False)["input_ids"]
            if len(c_ids) == 0:
                c_ids = [tokenizer.eos_token_id or 0]
            choice_seqs.append((p_ids + c_ids, len(p_ids), len(c_ids)))
        arc_tok.append(dict(ans_idx=it["ans_idx"], choice_seqs=choice_seqs))

    hashes = dict(
        cal_mix=hashlib.sha256(cal_mix.numpy().tobytes()).hexdigest()[:16],
        arc_all_test=hashlib.sha256("\n".join(x["id"] for x in arc_items).encode()).hexdigest()[:16],
        n_arc_items=len(arc_items),
    )
    return dict(cal_mix=cal_mix, val_gate=val_gate, eval_wt=eval_wt, eval_gsm=eval_gsm, arc_tok=arc_tok, hashes=hashes)


def capture_top_k_chord(model: Any, ids: torch.Tensor, device: torch.device, top_k: int = 64) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx_l, p_l, tail_l = [], [], []
    with torch.inference_mode():
        for i in range(0, ids.shape[0], 4):
            b = ids[i : i + 4].to(device)
            logits = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
            probs = F.softmax(logits, dim=-1)
            tp, ti = torch.topk(probs, k=top_k, dim=-1)
            tail = (1.0 - tp.sum(dim=-1)).clamp_min(1e-12)
            idx_l.append(ti.cpu())
            p_l.append(tp.cpu())
            tail_l.append(tail.cpu())
    return torch.cat(idx_l, dim=0), torch.cat(p_l, dim=0), torch.cat(tail_l, dim=0)


def eval_ce_kl(model: Any, ids: torch.Tensor, chord: tuple[torch.Tensor, torch.Tensor, torch.Tensor], device: torch.device) -> tuple[float, float]:
    tot_l, tot_kl, tot_t = 0.0, 0.0, 0
    with torch.inference_mode():
        for i in range(0, ids.shape[0], 4):
            b = ids[i : i + 4].to(device)
            logits = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
            tgt = b[:, 1:]
            tot_l += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum").item())
            tot_t += int(tgt.numel())

            ti = chord[0][i : i + 4].to(device)
            tp = chord[1][i : i + 4].to(device)
            tail_p = chord[2][i : i + 4].to(device)
            log_q = F.log_softmax(logits, dim=-1)
            q_top_log = log_q.gather(-1, ti)
            q_tail = (1.0 - q_top_log.exp().sum(dim=-1)).clamp_min(1e-12)
            kl = (tp * (tp.clamp_min(1e-12).log() - q_top_log)).sum(dim=-1) + tail_p * (tail_p.clamp_min(1e-12).log() - q_tail.log())
            tot_kl += float(kl.clamp_min(0.0).sum().item())
    return tot_l / max(tot_t, 1), tot_kl / max(tot_t, 1)


def eval_arc_batched(model: Any, tok_items: list[dict[str, Any]], device: torch.device, batch_choices: int = 32) -> dict[str, Any]:
    """Fast batched evaluation across all 1,172 ARC-Challenge test items (~4,680 choice seqs in ~12s on Blackwell!)."""
    flat_seqs = []
    item_slices = []
    cur = 0
    for it in tok_items:
        n_c = len(it["choice_seqs"])
        item_slices.append((cur, cur + n_c, it["ans_idx"]))
        flat_seqs.extend(it["choice_seqs"])
        cur += n_c

    all_scores = np.zeros(len(flat_seqs), dtype=np.float64)
    with torch.inference_mode():
        for i in range(0, len(flat_seqs), batch_choices):
            chunk = flat_seqs[i : i + batch_choices]
            max_l = max(len(s[0]) for s in chunk)
            batch = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
            for bi, (f_ids, _, _) in enumerate(chunk):
                L = len(f_ids)
                batch[bi, :L] = torch.tensor(f_ids, dtype=torch.long, device=device)
                attn_mask[bi, :L] = 1
            logits = model(input_ids=batch, attention_mask=attn_mask, use_cache=False).logits.float()
            log_probs = F.log_softmax(logits, dim=-1)
            for bi, (f_ids, p_len, c_len) in enumerate(chunk):
                tgt = batch[bi, p_len : p_len + c_len]
                lp = log_probs[bi, p_len - 1 : p_len + c_len - 1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                all_scores[i + bi] = float(lp.mean().item())

    margins = np.zeros(len(tok_items), dtype=np.float64)
    corrects = np.zeros(len(tok_items), dtype=np.float64)
    for idx, (s, e, ans_idx) in enumerate(item_slices):
        sc = all_scores[s:e]
        gold = sc[ans_idx]
        best_wrong = max(sc[j] for j in range(len(sc)) if j != ans_idx)
        margins[idx] = gold - best_wrong
        corrects[idx] = 1.0 if gold > best_wrong else 0.0

    return dict(
        accuracy=round(float(corrects.mean()), 4),
        mean_margin=round(float(margins.mean()), 5),
        per_item_margin=margins,
        per_item_correct=corrects,
    )


def measure_lohe_anatomy_and_pristine_targets(
    model: Any, cal_ids: torch.Tensor, target_layers: list[int], device: torch.device
) -> dict[str, Any]:
    """
    Single calibration pass measuring:
      - Per-head relative residual kick ||w_h|| / ||x|| (Gate 2 winner!)
      - Per-head exact mean residual write vector mean(w_h) in R^{d_model} (for constant mean-bias folding!)
      - Per-MLP-channel write energy E_j
      - Pristine exact layer outputs Y_o and Y_m [N_tok, d_model] in float16 CPU for closed-form solve!
    """
    layers = list(model.model.layers)
    n_q = model.config.num_attention_heads
    d_h = getattr(model.config, "head_dim", model.config.hidden_size // n_q)

    cur_x: dict[int, torch.Tensor] = {}
    rel_kick_sum: dict[int, torch.Tensor] = {li: torch.zeros(n_q) for li in target_layers}
    mean_write_sum: dict[int, torch.Tensor] = {li: torch.zeros((n_q, model.config.hidden_size)) for li in target_layers}
    tok_cnt = 0

    sum_p2: dict[int, torch.Tensor] = {}
    y_o: dict[int, list[torch.Tensor]] = {li: [] for li in target_layers}
    y_m: dict[int, list[torch.Tensor]] = {li: [] for li in target_layers}

    hs = []
    for li in target_layers:
        layer = layers[li]
        def mk_pre(l_i: int):
            def hk(_m, inp):
                cur_x[l_i] = inp[0].detach()
            return hk

        def mk_o(l_i: int, o_mod):
            def hk(_m, inp, out):
                nonlocal tok_cnt
                y_o[l_i].append(out.detach().reshape(-1, out.shape[-1]).to(torch.float16).cpu())
                h_in = inp[0].detach().float()
                B, T, _ = h_in.shape
                if l_i == target_layers[0]:
                    tok_cnt += B * T
                W_h = o_mod.weight.detach().float().view(o_mod.weight.shape[0], n_q, d_h)
                w_heads = torch.einsum("btnh,dnh->btnd", h_in.view(B, T, n_q, d_h), W_h)
                xn = cur_x[l_i].float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
                rk = (w_heads.norm(dim=-1) / xn).sum(dim=(0, 1)).cpu()  # [n_q]
                rel_kick_sum[l_i] += rk
                mean_write_sum[l_i] += w_heads.sum(dim=(0, 1)).cpu()     # [n_q, d_model]
            return hk

        def mk_m(l_i: int):
            def hk(_m, inp, out):
                y_m[l_i].append(out.detach().reshape(-1, out.shape[-1]).to(torch.float16).cpu())
                a = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                p2 = a.pow(2).sum(dim=0).cpu()
                sum_p2[l_i] = p2 if l_i not in sum_p2 else sum_p2[l_i] + p2
            return hk

        hs.append(layer.register_forward_pre_hook(mk_pre(li)))
        hs.append(layer.self_attn.o_proj.register_forward_hook(mk_o(li, layer.self_attn.o_proj)))
        hs.append(layer.mlp.down_proj.register_forward_hook(mk_m(li)))

    with torch.inference_mode():
        for i in range(0, cal_ids.shape[0], 4):
            model(input_ids=cal_ids[i : i + 4].to(device), use_cache=False)
    for hk in hs:
        hk.remove()

    mlp_energy = {
        li: sum_p2[li] * layers[li].mlp.down_proj.weight.detach().float().pow(2).sum(dim=0).cpu()
        for li in target_layers
    }
    return dict(
        rel_kick={li: rel_kick_sum[li] / max(tok_cnt, 1) for li in target_layers},
        mean_head_write={li: mean_write_sum[li] / max(tok_cnt, 1) for li in target_layers},
        mlp_energy=mlp_energy,
        y_o={li: torch.cat(y_o[li], dim=0) for li in target_layers},
        y_m={li: torch.cat(y_m[li], dim=0) for li in target_layers},
    )


def apply_pruning_policy(
    model: Any,
    anatomy: dict[str, Any],
    target_layers: list[int],
    head_policy: str,  # "wnorm" | "lohe_relkick"
    mlp_prune_frac: float = 0.20,
    head_prune_per_layer: int = 4,
) -> tuple[dict[str, torch.Tensor], dict[int, torch.Tensor]]:
    """
    Prunes MLP + attention heads and returns:
      - prune_masks: binary CPU masks
      - pruned_head_mean_bias: per-layer sum of mean_head_write over the pruned heads (for constant bias folding!)
    """
    layers = list(model.model.layers)
    n_q = model.config.num_attention_heads
    d_h = getattr(model.config, "head_dim", model.config.hidden_size // n_q)
    masks: dict[str, torch.Tensor] = {}
    mean_biases: dict[int, torch.Tensor] = {}

    with torch.no_grad():
        for li in target_layers:
            layer = layers[li]
            e = anatomy["mlp_energy"][li]
            d_ff = len(e)
            drop_ch = torch.topk(e, k=max(1, int(round(mlp_prune_frac * d_ff))), largest=False).indices
            m_down = torch.ones((1, d_ff), dtype=torch.float32)
            m_down[0, drop_ch] = 0.0
            layer.mlp.down_proj.weight.mul_(m_down.to(device=layer.mlp.down_proj.weight.device, dtype=layer.mlp.down_proj.weight.dtype))
            masks[f"model.layers.{li}.mlp.down_proj.weight"] = m_down

            wo = layer.self_attn.o_proj.weight
            if head_policy == "wnorm":
                scores = wo.detach().float().view(wo.shape[0], n_q, d_h).norm(dim=(0, 2)).cpu()
            elif head_policy == "lohe_relkick":
                scores = anatomy["rel_kick"][li]
            else:
                raise ValueError(head_policy)
            drop_h = torch.topk(scores, k=head_prune_per_layer, largest=False).indices
            m_o = torch.ones((1, n_q, d_h), dtype=torch.float32)
            bias_sum = torch.zeros(wo.shape[0], dtype=torch.float32)
            for hi in drop_h.tolist():
                m_o[0, hi, :] = 0.0
                bias_sum += anatomy["mean_head_write"][li][hi]
            m_o = m_o.reshape(1, n_q * d_h)
            wo.mul_(m_o.to(device=wo.device, dtype=wo.dtype))
            masks[f"model.layers.{li}.self_attn.o_proj.weight"] = m_o
            mean_biases[li] = bias_sum
    return masks, mean_biases


def attach_static_bias_hooks(model: Any, bias_by_layer: dict[int, torch.Tensor], device: torch.device) -> list[Any]:
    """Adds static zero-compute constant bias vector to o_proj output for pruned heads."""
    hs = []
    layers = list(model.model.layers)
    for li, b_cpu in bias_by_layer.items():
        b_dev = b_cpu.to(device=device, dtype=layers[li].self_attn.o_proj.weight.dtype).view(1, 1, -1)
        def mk(bv):
            def hk(_m, _inp, out):
                return out + bv
            return hk
        hs.append(layers[li].self_attn.o_proj.register_forward_hook(mk(b_dev)))
    return hs


def run_closed_form_tuning_fork(
    model: Any,
    cal_ids: torch.Tensor,
    target_layers: list[int],
    prune_masks: dict[str, torch.Tensor],
    pristine_y_o: dict[int, torch.Tensor],
    pristine_y_m: dict[int, torch.Tensor],
    o_static_bias: dict[int, torch.Tensor] | None,
    device: torch.device,
    ridge_alpha: float = 0.05,
) -> dict[str, Any]:
    """Sequential closed-form linear-algebra tuning fork (ZERO gradient descent!)."""
    t0 = time.time()
    layers = list(model.model.layers)
    bo_l, ao_l, bm_l, am_l = [], [], [], []

    def solve_proj(
        mod: torch.nn.Linear,
        X_list: list[torch.Tensor],
        Y_target_cpu: torch.Tensor,
        mask_cpu: torch.Tensor,
        static_b_cpu: torch.Tensor | None = None,
    ) -> tuple[float, float]:
        X = torch.cat(X_list, dim=0).to(device=device, dtype=torch.float32)
        Y = Y_target_cpu.to(device=device, dtype=torch.float32)
        if static_b_cpu is not None:
            Y = Y - static_b_cpu.to(device=device, dtype=torch.float32).unsqueeze(0)
        W = mod.weight.detach().float()
        alive = torch.nonzero(mask_cpu[0] > 0.5, as_tuple=False).squeeze(1).to(device)
        X_s = X[:, alive]
        W_s = W[:, alive]
        R = Y - (X_s @ W_s.T)
        yn = Y.norm().clamp_min(1e-8)
        eb = float(R.norm().item() / yn.item())

        G = X_s.T @ X_s
        lam = ridge_alpha * (torch.trace(G) / float(G.shape[0])).clamp_min(1e-6)
        G.diagonal().add_(lam)
        dW_s_T = torch.linalg.solve(G, X_s.T @ R)

        with torch.no_grad():
            W_new = W.clone()
            W_new[:, alive] = W_s + dW_s_T.T
            W_new.mul_(mask_cpu.to(device=device, dtype=torch.float32))
            mod.weight.copy_(W_new.to(mod.weight.dtype))
        ea = float((Y - (X_s @ (W_s + dW_s_T.T).T)).norm().item() / yn.item())
        return eb, ea

    for li in target_layers:
        layer = layers[li]
        x_o_buf: list[torch.Tensor] = []
        hk = layer.self_attn.o_proj.register_forward_pre_hook(
            lambda _m, inp: x_o_buf.append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu())
        )
        with torch.inference_mode():
            for i in range(0, cal_ids.shape[0], 4):
                model(input_ids=cal_ids[i : i + 4].to(device), use_cache=False)
        hk.remove()
        sb = o_static_bias[li] if o_static_bias is not None else None
        bo, ao = solve_proj(layer.self_attn.o_proj, x_o_buf, pristine_y_o[li], prune_masks[f"model.layers.{li}.self_attn.o_proj.weight"], sb)
        bo_l.append(bo); ao_l.append(ao)

        x_m_buf: list[torch.Tensor] = []
        hk = layer.mlp.down_proj.register_forward_pre_hook(
            lambda _m, inp: x_m_buf.append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu())
        )
        with torch.inference_mode():
            for i in range(0, cal_ids.shape[0], 4):
                model(input_ids=cal_ids[i : i + 4].to(device), use_cache=False)
        hk.remove()
        bm, am = solve_proj(layer.mlp.down_proj, x_m_buf, pristine_y_m[li], prune_masks[f"model.layers.{li}.mlp.down_proj.weight"], None)
        bm_l.append(bm); am_l.append(am)

    return dict(
        elapsed_sec=round(time.time() - t0, 2),
        o_err_before=round(float(np.mean(bo_l)), 4),
        o_err_after=round(float(np.mean(ao_l)), 4),
        m_err_before=round(float(np.mean(bm_l)), 4),
        m_err_after=round(float(np.mean(am_l)), 4),
    )


def run_chord_kl_polish(
    model: Any, trainable_names: list[str], prune_masks: dict[str, torch.Tensor],
    train_ids: torch.Tensor, val_ids: torch.Tensor,
    chord_train: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    chord_val: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device, n_steps: int = 40, lr: float = 1.5e-5,
) -> dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    name_set = set(trainable_names)
    trainable = []
    for name, p in model.named_parameters():
        if name in name_set:
            p.requires_grad_(True)
            trainable.append((name, p))
        else:
            p.requires_grad_(False)
    masters = [p.detach().float().clone().requires_grad_(True) for _, p in trainable]
    opt = torch.optim.AdamW(masters, lr=lr, weight_decay=0.0)
    pm_dev = {k: v.to(device=device, dtype=torch.float32) for k, v in prune_masks.items()}

    last_good = [m.detach().cpu().clone() for m in masters]
    model.eval()
    _, best_val = eval_ce_kl(model, val_ids, chord_val, device)
    rollbacks = 0
    order = rng.permutation(train_ids.shape[0])

    for step in range(n_steps):
        model.train()
        opt.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        idx0 = (step * 2) % train_ids.shape[0]
        b_idxs = [order[(idx0 + j) % train_ids.shape[0]] for j in range(2)]
        batch = train_ids[b_idxs].to(device)
        logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
        ti = chord_train[0][b_idxs].to(device)
        tp = chord_train[1][b_idxs].to(device)
        tail_p = chord_train[2][b_idxs].to(device)
        log_q = F.log_softmax(logits, dim=-1)
        q_top_log = log_q.gather(-1, ti)
        q_tail = (1.0 - q_top_log.exp().sum(dim=-1)).clamp_min(1e-12)
        loss = ((tp * (tp.clamp_min(1e-12).log() - q_top_log)).sum(dim=-1) + tail_p * (tail_p.clamp_min(1e-12).log() - q_tail.log())).mean()
        loss.backward()
        with torch.no_grad():
            for (name, p), m in zip(trainable, masters):
                if p.grad is None:
                    continue
                g = p.grad.float()
                if name in pm_dev:
                    g.mul_(pm_dev[name])
                m.grad = g
            torch.nn.utils.clip_grad_norm_(masters, 1.0)
        opt.step()
        with torch.no_grad():
            for (name, p), m in zip(trainable, masters):
                if name in pm_dev:
                    m.mul_(pm_dev[name])
                p.copy_(m.to(p.dtype))
        if (step + 1) % 10 == 0:
            model.eval()
            _, cv = eval_ce_kl(model, val_ids, chord_val, device)
            if cv <= best_val + 0.005:
                best_val = min(best_val, cv)
                last_good = [m.detach().cpu().clone() for m in masters]
            else:
                rollbacks += 1
                with torch.no_grad():
                    for (_, p), m, lg in zip(trainable, masters, last_good):
                        m.copy_(lg.to(device))
                        p.copy_(m.to(p.dtype))
                for pg in opt.param_groups:
                    pg["lr"] *= 0.5
    with torch.no_grad():
        for (_, p), m, lg in zip(trainable, masters, last_good):
            m.copy_(lg.to(device))
            p.copy_(m.to(p.dtype))
    del opt, masters, last_good
    torch.cuda.empty_cache()
    return dict(elapsed_sec=round(time.time() - t0, 2), rollbacks=rollbacks, best_val_kl=round(best_val, 5))


def restore_snap(model: Any, snap: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in snap:
                p.copy_(snap[name].to(device=p.device, dtype=p.dtype))


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== GATE 7: Full 1,172-Item ARC + Lohe Pruning + Mean-Bias Fold + Closed-Form on {MODEL_ID} ({gpu_name}) ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()

    data = build_datasets(tokenizer, seq_len=128)
    print(f"  Datasets loaded: {data['hashes']}", flush=True)

    target_layers = list(range(0, model.config.num_hidden_layers, 2))  # 18 strided layers
    target_set = set(target_layers)
    trainable_names = [
        name for name, _ in model.named_parameters()
        if any(s in name for s in (".self_attn.q_proj.weight", ".self_attn.o_proj.weight", ".mlp.down_proj.weight"))
        and int(name.split(".")[2]) in target_set
    ]
    pristine_snap = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if name in set(trainable_names)}

    print("  Capturing pristine top-64 chords & Lohe anatomy + layer targets (8,192 cal tokens, ZERO ARC)...", flush=True)
    chord_cal = capture_top_k_chord(model, data["cal_mix"], device, top_k=64)
    chord_val = capture_top_k_chord(model, data["val_gate"], device, top_k=64)
    chord_wt = capture_top_k_chord(model, data["eval_wt"], device, top_k=64)
    chord_gsm = capture_top_k_chord(model, data["eval_gsm"], device, top_k=64)
    anatomy = measure_lohe_anatomy_and_pristine_targets(model, data["cal_mix"], target_layers, device)

    results: dict[str, Any] = {}

    def full_eval(tag: str) -> dict[str, Any]:
        model.eval()
        wt_ce, wt_kl = eval_ce_kl(model, data["eval_wt"], chord_wt, device)
        gsm_ce, gsm_kl = eval_ce_kl(model, data["eval_gsm"], chord_gsm, device)
        arc = eval_arc_batched(model, data["arc_tok"], device, batch_choices=32)
        print(
            f"  [{tag:34s}] WT={wt_ce:.4f} (KL={wt_kl:.4f}) | GSM={gsm_ce:.4f} (KL={gsm_kl:.4f}) | "
            f"ARC({len(data['arc_tok'])})={100*arc['accuracy']:5.2f}% margin={arc['mean_margin']:+.4f}",
            flush=True,
        )
        return dict(
            wt_ce=round(wt_ce, 5), wt_kl=round(wt_kl, 5),
            gsm_ce=round(gsm_ce, 5), gsm_kl=round(gsm_kl, 5),
            arc_acc=arc["accuracy"], arc_margin=arc["mean_margin"],
            _arc_margin=arc["per_item_margin"], _arc_correct=arc["per_item_correct"],
        )

    results["pristine"] = full_eval("pristine")

    # 1) Naive weight-norm head pruning (Gate 4 baseline)
    restore_snap(model, pristine_snap)
    masks_naive, _ = apply_pruning_policy(model, anatomy, target_layers, head_policy="wnorm")
    results["naive_wnorm_pruned"] = full_eval("naive_wnorm_pruned")

    # 2) Naive + Pure Closed-Form Tuning Fork (alpha=0.08, 8,192 cal tokens, ZERO backprop!)
    meta_ncf = run_closed_form_tuning_fork(
        model, data["cal_mix"], target_layers, masks_naive, anatomy["y_o"], anatomy["y_m"], None, device, ridge_alpha=0.08
    )
    results["naive_plus_closed_form"] = dict(**full_eval("naive_plus_closed_form"), meta=meta_ncf)

    # 3) Lohe relative-kick ||w_h||/||x|| head pruning (ZERO bias yet)
    restore_snap(model, pristine_snap)
    masks_lohe, mean_biases_lohe = apply_pruning_policy(model, anatomy, target_layers, head_policy="lohe_relkick")
    lohe_pruned_snap = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if name in set(trainable_names)}
    results["lohe_relkick_pruned"] = full_eval("lohe_relkick_pruned")

    # 4) Lohe relative-kick + Constant Mean-Vector Bias Folding (ZERO runtime KV/compute!)
    bh = attach_static_bias_hooks(model, mean_biases_lohe, device)
    results["lohe_relkick_plus_meanbias"] = full_eval("lohe_relkick_plus_meanbias")
    for hk in bh:
        hk.remove()

    # 5) Lohe relative-kick + Pure Closed-Form Tuning Fork (bias-free, exact GGUF!)
    restore_snap(model, lohe_pruned_snap)
    meta_lcf = run_closed_form_tuning_fork(
        model, data["cal_mix"], target_layers, masks_lohe, anatomy["y_o"], anatomy["y_m"], None, device, ridge_alpha=0.08
    )
    results["lohe_plus_closed_form"] = dict(**full_eval("lohe_plus_closed_form"), meta=meta_lcf)

    # 6) FULL PURE-GEOMETRY PIPELINE: Lohe Rel-Kick + Static Mean-Bias Fold + Closed-Form Tuning Fork (ZERO backprop!)
    restore_snap(model, lohe_pruned_snap)
    bh = attach_static_bias_hooks(model, mean_biases_lohe, device)
    meta_lmcf = run_closed_form_tuning_fork(
        model, data["cal_mix"], target_layers, masks_lohe, anatomy["y_o"], anatomy["y_m"], mean_biases_lohe, device, ridge_alpha=0.08
    )
    results["lohe_meanbias_plus_closed_form"] = dict(**full_eval("lohe_meanbias_plus_closed_form"), meta=meta_lmcf)

    # 7) Full Pure-Geometry + Top-64 Full-Chord KL Polish!
    meta_kl = run_chord_kl_polish(
        model, trainable_names, masks_lohe, data["cal_mix"], data["val_gate"], chord_cal, chord_val, device, n_steps=40, lr=1.5e-5
    )
    results["lohe_meanbias_cf_plus_chord_kl"] = dict(**full_eval("lohe_meanbias_cf_plus_chord_kl"), meta=meta_kl)
    for hk in bh:
        hk.remove()

    # Paired bootstrap 95% CIs across ALL 1,172 ARC-Challenge test items!
    paired = {}
    for a, b in [
        ("lohe_relkick_pruned", "naive_wnorm_pruned"),
        ("lohe_relkick_plus_meanbias", "lohe_relkick_pruned"),
        ("naive_plus_closed_form", "naive_wnorm_pruned"),
        ("lohe_plus_closed_form", "lohe_relkick_pruned"),
        ("lohe_meanbias_plus_closed_form", "naive_wnorm_pruned"),
        ("lohe_meanbias_plus_closed_form", "lohe_relkick_pruned"),
        ("lohe_meanbias_plus_closed_form", "pristine"),
        ("lohe_meanbias_cf_plus_chord_kl", "lohe_meanbias_plus_closed_form"),
        ("lohe_meanbias_cf_plus_chord_kl", "pristine"),
    ]:
        dm = results[a]["_arc_margin"] - results[b]["_arc_margin"]
        dc = results[a]["_arc_correct"] - results[b]["_arc_correct"]
        mm, mlo, mhi = bootstrap_ci(dm)
        cm, clo, chi = bootstrap_ci(dc)
        paired[f"{a}__minus__{b}"] = dict(
            margin_diff=round(mm, 5), margin_ci95=[round(mlo, 5), round(mhi, 5)],
            acc_diff_pp=round(100.0 * cm, 2), acc_ci95_pp=[round(100.0 * clo, 2), round(100.0 * chi, 2)],
        )

    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in results.items()}
    out = dict(
        model_id=MODEL_ID,
        gpu=gpu_name,
        elapsed_sec=round(time.time() - t0, 1),
        hashes=data["hashes"],
        target_layers=target_layers,
        arms=clean,
        paired_bootstrap_arc_all_1172=paired,
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 7 results to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
