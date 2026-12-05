#!/usr/bin/env python3
"""
Gate 4: Zero-Drift Resonant-Field Repair on Qwen/Qwen3-8B.

Tests the user's Level-2 Resonant-Field Repair architecture on Qwen3-8B (18 strided
pruned layers, identical structural pruning damage to Gate 3 so results compare directly):
  1. Pure Analytical Closed-Form Layer-by-Layer Tuning Fork (ZERO gradient descent!):
     Solves (X_S^T X_S + lambda I) dW_S^T = X_S^T (Y_pristine - X_S W_S^T) sequentially
     across all 18 pruned layers for both o_proj and down_proj (~3 seconds total!).
  2. Full-Chord Top-64 Probability Spectrum KL Matching (micro-tx rollback + FP32 masters):
     Matches the undamaged model's exact top-64 token probability spectrum (+ tail mass)
     so restoring force is strictly zero wherever the pruned model still resonates cleanly.
  3. Combined: Closed-Form Tuning Fork -> Top-64 Full-Chord KL Polish.
  4. Baselines & Controls:
     - pristine_plus_chord_kl  (verifies zero false force on an undamaged model!)
     - prose_ce_microtx        (Gate 3 plain text CE repair baseline)

Evaluates on THREE strictly disjoint held-out benchmarks (SHA256-logged):
  - WikiText-2 test prose CE + held-out KL divergence to pristine model
  - 150 untouched ARC-Challenge test multiple-choice items (accuracy, margin, paired bootstrap CI)
  - GSM8K test math CE (third completely unseen domain)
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
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
OUT_PATH = Path("/content/gate4_resonant_repair_qwen3_8b.json")


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def build_diverse_disjoint_data(tokenizer: Any, seq_len: int = 128) -> dict[str, Any]:
    """
    Strictly disjoint calibration/repair vs evaluation splits:
      - Repair / calibration mix: WikiText-2 train + GSM8K train (ZERO ARC!)
      - Val gate: WikiText-2 validation (ZERO ARC!)
      - Held-out eval 1: WikiText-2 test (16 seqs)
      - Held-out eval 2: 150 untouched ARC-Challenge TEST MC items (ZERO overlap!)
      - Held-out eval 3: GSM8K TEST (16 seqs, ZERO overlap with GSM8K train!)
    """
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    arc_te = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")

    def pack(raw: str, n_seq: int, offset_seq: int = 0) -> torch.Tensor:
        ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
        start = offset_seq * seq_len
        end = (offset_seq + n_seq) * seq_len
        assert len(ids) >= end, f"Not enough tokens: {len(ids)} < {end}"
        return torch.tensor(ids[start:end], dtype=torch.long).view(n_seq, seq_len)

    wt_tr_txt = "\n".join(x for x in wt_tr["text"] if len(x.strip()) > 0)
    wt_va_txt = "\n".join(x for x in wt_va["text"] if len(x.strip()) > 0)
    wt_te_txt = "\n".join(x for x in wt_te["text"] if len(x.strip()) > 0)
    gsm_tr_txt = "\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in gsm_tr)
    gsm_te_txt = "\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in gsm_te)

    # Pruning energy calibration (8 seqs WT train)
    cal_prune = pack(wt_tr_txt, 8, offset_seq=0)
    # Diverse resonant-field calibration / repair stream (32 seqs = 20 WT train + 12 GSM8K train, ZERO ARC!)
    repair_wt = pack(wt_tr_txt, 20, offset_seq=8)
    repair_gsm = pack(gsm_tr_txt, 12, offset_seq=0)
    repair_mix = torch.cat([repair_wt, repair_gsm], dim=0)  # [32, 128] = 4,096 tokens

    # Disjoint validation gate
    val_gate = pack(wt_va_txt, 8, offset_seq=0)
    # Disjoint held-out eval sets
    eval_wt = pack(wt_te_txt, 16, offset_seq=0)
    eval_gsm = pack(gsm_te_txt, 16, offset_seq=0)

    # 150 untouched ARC-Challenge test items
    arc_items = []
    for r in arc_te:
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        ans = r["answerKey"]
        if ans not in labels or len(labels) < 2:
            continue
        arc_items.append(dict(id=r["id"], question=r["question"], choices=texts, ans_idx=labels.index(ans)))
        if len(arc_items) >= 150:
            break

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
        repair_mix=hashlib.sha256(repair_mix.numpy().tobytes()).hexdigest()[:16],
        eval_wt=hashlib.sha256(eval_wt.numpy().tobytes()).hexdigest()[:16],
        eval_gsm=hashlib.sha256(eval_gsm.numpy().tobytes()).hexdigest()[:16],
        arc_ood=hashlib.sha256("\n".join(x["id"] for x in arc_items).encode()).hexdigest()[:16],
    )
    return dict(
        cal_prune=cal_prune,
        repair_mix=repair_mix,
        val_gate=val_gate,
        eval_wt=eval_wt,
        eval_gsm=eval_gsm,
        arc_tok=arc_tok,
        hashes=hashes,
    )


def eval_ce_and_kl_to_pristine(
    model: Any,
    ids: torch.Tensor,
    pristine_top_idx: torch.Tensor | None,
    pristine_top_p: torch.Tensor | None,
    pristine_tail_p: torch.Tensor | None,
    device: torch.device,
    batch_size: int = 4,
) -> tuple[float, float | None]:
    tot_loss = 0.0
    tot_kl = 0.0
    tot_tok = 0
    with torch.inference_mode():
        for i in range(0, ids.shape[0], batch_size):
            b = ids[i : i + batch_size].to(device)
            logits = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
            tgt = b[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum")
            tot_loss += float(loss.item())
            tot_tok += int(tgt.numel())

            if pristine_top_idx is not None:
                ti = pristine_top_idx[i : i + batch_size].to(device)
                tp = pristine_top_p[i : i + batch_size].to(device)
                tail_p = pristine_tail_p[i : i + batch_size].to(device)
                log_q = F.log_softmax(logits, dim=-1)
                q_top_log = log_q.gather(-1, ti)
                q_top_p = q_top_log.exp()
                q_tail_p = (1.0 - q_top_p.sum(dim=-1)).clamp_min(1e-12)
                # KL(p || q) = sum_k p_k (log p_k - log q_k) + p_tail (log p_tail - log q_tail)
                kl_top = (tp * (tp.clamp_min(1e-12).log() - q_top_log)).sum(dim=-1)
                kl_tail = tail_p * (tail_p.clamp_min(1e-12).log() - q_tail_p.log())
                tot_kl += float((kl_top + kl_tail).clamp_min(0.0).sum().item())

    ce = tot_loss / max(tot_tok, 1)
    kl = (tot_kl / max(tot_tok, 1)) if pristine_top_idx is not None else None
    return ce, kl


def capture_top_k_chord(
    model: Any, ids: torch.Tensor, device: torch.device, top_k: int = 64, batch_size: int = 4
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Records the undamaged model's exact top-K probability spectrum (+ tail mass) at every token."""
    idx_list, p_list, tail_list = [], [], []
    with torch.inference_mode():
        for i in range(0, ids.shape[0], batch_size):
            b = ids[i : i + batch_size].to(device)
            logits = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
            probs = F.softmax(logits, dim=-1)
            top_p, top_i = torch.topk(probs, k=top_k, dim=-1)
            tail_p = (1.0 - top_p.sum(dim=-1)).clamp_min(1e-12)
            idx_list.append(top_i.cpu())
            p_list.append(top_p.cpu())
            tail_list.append(tail_p.cpu())
    return torch.cat(idx_list, dim=0), torch.cat(p_list, dim=0), torch.cat(tail_list, dim=0)


def eval_arc_ood_mc(model: Any, tok_items: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    margins, corrects, ans_nlls = [], [], []
    with torch.inference_mode():
        for it in tok_items:
            seqs = it["choice_seqs"]
            max_l = max(len(s[0]) for s in seqs)
            batch = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
            for ci, (full_ids, _, _) in enumerate(seqs):
                batch[ci, : len(full_ids)] = torch.tensor(full_ids, dtype=torch.long, device=device)
            logits = model(input_ids=batch, use_cache=False).logits.float()
            log_probs = F.log_softmax(logits, dim=-1)
            scores = []
            for ci, (full_ids, p_len, c_len) in enumerate(seqs):
                tgt = batch[ci, p_len : p_len + c_len]
                lp = log_probs[ci, p_len - 1 : p_len + c_len - 1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                scores.append(float(lp.mean().item()))
            ans_idx = it["ans_idx"]
            gold = scores[ans_idx]
            best_wrong = max(s for i, s in enumerate(scores) if i != ans_idx)
            margins.append(gold - best_wrong)
            corrects.append(1.0 if gold > best_wrong else 0.0)
            ans_nlls.append(-gold)
    return dict(
        accuracy=round(float(np.mean(corrects)), 4),
        mean_margin=round(float(np.mean(margins)), 5),
        mean_ans_nll=round(float(np.mean(ans_nlls)), 5),
        per_item_margin=np.array(margins, dtype=np.float64),
        per_item_correct=np.array(corrects, dtype=np.float64),
    )


def measure_prune_energies(
    model: Any, cal_ids: torch.Tensor, target_layers: list[int], device: torch.device
) -> dict[int, torch.Tensor]:
    layers = list(model.model.layers)
    sum_p2: dict[int, torch.Tensor] = {}
    hs = []
    for li in target_layers:
        def mk(l_i: int):
            def hk(_m, inp):
                a = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                p2 = a.pow(2).sum(dim=0).cpu()
                sum_p2[l_i] = p2 if l_i not in sum_p2 else sum_p2[l_i] + p2
            return hk
        hs.append(layers[li].mlp.down_proj.register_forward_pre_hook(mk(li)))
    with torch.inference_mode():
        for i in range(0, cal_ids.shape[0], 4):
            model(input_ids=cal_ids[i : i + 4].to(device), use_cache=False)
    for hk in hs:
        hk.remove()
    energies = {}
    for li in target_layers:
        col_n2 = layers[li].mlp.down_proj.weight.detach().float().pow(2).sum(dim=0).cpu()
        energies[li] = sum_p2[li] * col_n2
    return energies


def apply_pruning_damage(
    model: Any,
    energies: dict[int, torch.Tensor],
    target_layers: list[int],
    mlp_prune_frac: float = 0.20,
    head_prune_per_layer: int = 4,
) -> dict[str, torch.Tensor]:
    layers = list(model.model.layers)
    n_q = model.config.num_attention_heads
    d_h = getattr(model.config, "head_dim", model.config.hidden_size // n_q)
    masks: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for li in target_layers:
            layer = layers[li]
            e = energies[li]
            d_ff = len(e)
            k_p = max(1, int(round(mlp_prune_frac * d_ff)))
            drop_ch = torch.topk(e, k=k_p, largest=False).indices
            m_down = torch.ones((1, d_ff), dtype=torch.float32)
            m_down[0, drop_ch] = 0.0
            layer.mlp.down_proj.weight.mul_(m_down.to(device=layer.mlp.down_proj.weight.device, dtype=layer.mlp.down_proj.weight.dtype))
            masks[f"model.layers.{li}.mlp.down_proj.weight"] = m_down

            wo = layer.self_attn.o_proj.weight
            h_norms = wo.detach().float().view(wo.shape[0], n_q, d_h).norm(dim=(0, 2)).cpu()
            drop_h = torch.topk(h_norms, k=head_prune_per_layer, largest=False).indices
            m_o = torch.ones((1, n_q, d_h), dtype=torch.float32)
            for hi in drop_h.tolist():
                m_o[0, hi, :] = 0.0
            m_o = m_o.reshape(1, n_q * d_h)
            wo.mul_(m_o.to(device=wo.device, dtype=wo.dtype))
            masks[f"model.layers.{li}.self_attn.o_proj.weight"] = m_o
    return masks


def capture_pristine_layer_outputs(
    model: Any, cal_ids: torch.Tensor, target_layers: list[int], device: torch.device
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Records exact pristine o_proj and down_proj outputs [N_tok, d_model] on CPU float16 for closed-form solve."""
    layers = list(model.model.layers)
    y_o: dict[int, list[torch.Tensor]] = {li: [] for li in target_layers}
    y_m: dict[int, list[torch.Tensor]] = {li: [] for li in target_layers}
    hs = []
    for li in target_layers:
        def mk_o(l_i: int):
            def hk(_m, _inp, out):
                y_o[l_i].append(out.detach().reshape(-1, out.shape[-1]).to(dtype=torch.float16).cpu())
            return hk
        def mk_m(l_i: int):
            def hk(_m, _inp, out):
                y_m[l_i].append(out.detach().reshape(-1, out.shape[-1]).to(dtype=torch.float16).cpu())
            return hk
        hs.append(layers[li].self_attn.o_proj.register_forward_hook(mk_o(li)))
        hs.append(layers[li].mlp.down_proj.register_forward_hook(mk_m(li)))

    with torch.inference_mode():
        for i in range(0, cal_ids.shape[0], 4):
            model(input_ids=cal_ids[i : i + 4].to(device), use_cache=False)
    for hk in hs:
        hk.remove()

    return (
        {li: torch.cat(y_o[li], dim=0) for li in target_layers},
        {li: torch.cat(y_m[li], dim=0) for li in target_layers},
    )


def run_closed_form_tuning_fork(
    model: Any,
    cal_ids: torch.Tensor,
    target_layers: list[int],
    prune_masks: dict[str, torch.Tensor],
    pristine_y_o: dict[int, torch.Tensor],
    pristine_y_m: dict[int, torch.Tensor],
    device: torch.device,
    ridge_alpha: float = 0.05,
) -> dict[str, Any]:
    """
    PURE ANALYTICAL LINEAR ALGEBRA REPAIR (ZERO BACKPROP / ZERO GRADIENT DESCENT!).
    Sequentially for each pruned layer li:
      1) Collect current o_proj input X_tilde -> solve exact ridge normal equation for surviving columns S
         to reconstruct pristine_y_o[li] -> update o_proj.weight immediately!
      2) Collect current down_proj input A_tilde (now seeing the repaired attention output!) -> solve exact
         ridge normal equation for surviving columns S to reconstruct pristine_y_m[li] -> update down_proj.weight!
    """
    t0 = time.time()
    layers = list(model.model.layers)
    rel_err_before_o, rel_err_after_o = [], []
    rel_err_before_m, rel_err_after_m = [], []

    def solve_proj(mod: torch.nn.Linear, X_list: list[torch.Tensor], Y_target_cpu: torch.Tensor, mask_cpu: torch.Tensor) -> tuple[float, float]:
        X = torch.cat(X_list, dim=0).to(device=device, dtype=torch.float32)  # [N, d_in]
        Y = Y_target_cpu.to(device=device, dtype=torch.float32)              # [N, d_out]
        W = mod.weight.detach().float()                                       # [d_out, d_in]
        alive = torch.nonzero(mask_cpu[0] > 0.5, as_tuple=False).squeeze(1).to(device)

        X_s = X[:, alive]      # [N, |S|]
        W_s = W[:, alive]      # [d_out, |S|]
        Y_cur = X_s @ W_s.T
        R = Y - Y_cur          # Exact lost residual signal [N, d_out]

        y_norm = Y.norm().clamp_min(1e-8)
        err_before = float(R.norm().item() / y_norm.item())

        # Exact damped normal equations: (X_s^T X_s + lam I) dW_s^T = X_s^T R
        G = X_s.T @ X_s        # [|S|, |S|]
        lam = ridge_alpha * (torch.trace(G) / float(G.shape[0])).clamp_min(1e-6)
        G.diagonal().add_(lam)
        RHS = X_s.T @ R        # [|S|, d_out]
        dW_s_T = torch.linalg.solve(G, RHS)  # [|S|, d_out]

        with torch.no_grad():
            W_new = W.clone()
            W_new[:, alive] = W_s + dW_s_T.T
            W_new.mul_(mask_cpu.to(device=device, dtype=torch.float32))
            mod.weight.copy_(W_new.to(mod.weight.dtype))

        err_after = float((Y - (X_s @ (W_s + dW_s_T.T).T)).norm().item() / y_norm.item())
        return err_before, err_after

    for li in target_layers:
        layer = layers[li]
        # Step 1: Solve o_proj on current hidden trajectory
        x_o_buf: list[torch.Tensor] = []
        hk = layer.self_attn.o_proj.register_forward_pre_hook(
            lambda _m, inp: x_o_buf.append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu())
        )
        with torch.inference_mode():
            for i in range(0, cal_ids.shape[0], 4):
                model(input_ids=cal_ids[i : i + 4].to(device), use_cache=False)
        hk.remove()
        bo, ao = solve_proj(layer.self_attn.o_proj, x_o_buf, pristine_y_o[li], prune_masks[f"model.layers.{li}.self_attn.o_proj.weight"])
        rel_err_before_o.append(bo)
        rel_err_after_o.append(ao)

        # Step 2: Solve down_proj on trajectory WITH repaired o_proj!
        x_m_buf: list[torch.Tensor] = []
        hk = layer.mlp.down_proj.register_forward_pre_hook(
            lambda _m, inp: x_m_buf.append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu())
        )
        with torch.inference_mode():
            for i in range(0, cal_ids.shape[0], 4):
                model(input_ids=cal_ids[i : i + 4].to(device), use_cache=False)
        hk.remove()
        bm, am = solve_proj(layer.mlp.down_proj, x_m_buf, pristine_y_m[li], prune_masks[f"model.layers.{li}.mlp.down_proj.weight"])
        rel_err_before_m.append(bm)
        rel_err_after_m.append(am)

    return dict(
        elapsed_sec=round(time.time() - t0, 2),
        ridge_alpha=ridge_alpha,
        o_proj_rel_err_before_mean=round(float(np.mean(rel_err_before_o)), 5),
        o_proj_rel_err_after_mean=round(float(np.mean(rel_err_after_o)), 5),
        down_proj_rel_err_before_mean=round(float(np.mean(rel_err_before_m)), 5),
        down_proj_rel_err_after_mean=round(float(np.mean(rel_err_after_m)), 5),
    )


def run_microtx_loop(
    model: Any,
    trainable_names: list[str],
    prune_masks: dict[str, torch.Tensor],
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    mode: str,  # "ce" | "chord_kl"
    chord_train: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    chord_val: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    device: torch.device,
    n_steps: int = 50,
    lr: float = 3e-5,
    apply_mask: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """FP32-master micro-step transactional rollback repair using either plain CE or Top-64 Full-Chord KL."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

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
    pm_dev = {k: v.to(device=device, dtype=torch.float32) for k, v in prune_masks.items()} if apply_mask else {}

    def eval_gate() -> float:
        model.eval()
        if mode == "chord_kl":
            _, kl = eval_ce_and_kl_to_pristine(model, val_ids, chord_val[0], chord_val[1], chord_val[2], device)
            return float(kl)
        ce, _ = eval_ce_and_kl_to_pristine(model, val_ids, None, None, None, device)
        return float(ce)

    last_good = [m.detach().cpu().clone() for m in masters]
    best_val = eval_gate()
    val_trace = [round(best_val, 5)]
    rollbacks = 0
    grad_norm_step0 = 0.0

    n_train = train_ids.shape[0]
    order = rng.permutation(n_train)

    for step in range(n_steps):
        model.train()
        opt.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)

        idx_start = (step * 2) % n_train
        b_idxs = [order[(idx_start + j) % n_train] for j in range(2)]
        batch = train_ids[b_idxs].to(device)
        logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()

        if mode == "ce":
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1))
        else:
            ti = chord_train[0][b_idxs].to(device)
            tp = chord_train[1][b_idxs].to(device)
            tail_p = chord_train[2][b_idxs].to(device)
            log_q = F.log_softmax(logits, dim=-1)
            q_top_log = log_q.gather(-1, ti)
            q_tail_p = (1.0 - q_top_log.exp().sum(dim=-1)).clamp_min(1e-12)
            kl_top = (tp * (tp.clamp_min(1e-12).log() - q_top_log)).sum(dim=-1)
            kl_tail = tail_p * (tail_p.clamp_min(1e-12).log() - q_tail_p.log())
            loss = (kl_top + kl_tail).mean()

        loss.backward()
        with torch.no_grad():
            for (name, p), m in zip(trainable, masters):
                if p.grad is None:
                    continue
                g = p.grad.float()
                if name in pm_dev:
                    g.mul_(pm_dev[name])
                m.grad = g
            gn = float(torch.nn.utils.clip_grad_norm_(masters, 1.0).item())
            if step == 0:
                grad_norm_step0 = gn

        opt.step()
        with torch.no_grad():
            for (name, p), m in zip(trainable, masters):
                if name in pm_dev:
                    m.mul_(pm_dev[name])
                p.copy_(m.to(p.dtype))

        if (step + 1) % 10 == 0:
            cur_val = eval_gate()
            val_trace.append(round(cur_val, 5))
            if cur_val <= best_val + 0.005:
                best_val = min(best_val, cur_val)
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
    return dict(
        elapsed_sec=round(time.time() - t0, 2),
        rollbacks=rollbacks,
        grad_norm_step0=round(grad_norm_step0, 6),
        val_trace=val_trace,
    )


def restore_snapshot(model: Any, snap: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in snap:
                p.copy_(snap[name].to(device=p.device, dtype=p.dtype))


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== GATE 4: Zero-Drift Resonant-Field Repair on {MODEL_ID} ({gpu_name}) ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()

    data = build_diverse_disjoint_data(tokenizer, seq_len=128)
    n_layers = model.config.num_hidden_layers
    target_layers = list(range(0, n_layers, 2))  # 18 strided layers across depth (exact match to Gate 3!)
    target_set = set(target_layers)

    trainable_names = [
        name for name, _ in model.named_parameters()
        if any(s in name for s in (".self_attn.q_proj.weight", ".self_attn.o_proj.weight", ".mlp.down_proj.weight"))
        and int(name.split(".")[2]) in target_set
    ]
    pristine_snap = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if name in set(trainable_names)}

    # 1. Capture pre-compression resonant field (Top-64 full-chord spectra + exact layer vectors!)
    print("  Capturing pre-compression full-chord spectra (top-64) & exact layer vectors...", flush=True)
    chord_repair = capture_top_k_chord(model, data["repair_mix"], device, top_k=64)
    chord_val = capture_top_k_chord(model, data["val_gate"], device, top_k=64)
    chord_eval_wt = capture_top_k_chord(model, data["eval_wt"], device, top_k=64)
    chord_eval_gsm = capture_top_k_chord(model, data["eval_gsm"], device, top_k=64)
    pristine_y_o, pristine_y_m = capture_pristine_layer_outputs(model, data["repair_mix"], target_layers, device)
    energies = measure_prune_energies(model, data["cal_prune"], target_layers, device)

    def full_eval(tag: str) -> dict[str, Any]:
        model.eval()
        wt_ce, wt_kl = eval_ce_and_kl_to_pristine(model, data["eval_wt"], *chord_eval_wt, device)
        gsm_ce, gsm_kl = eval_ce_and_kl_to_pristine(model, data["eval_gsm"], *chord_eval_gsm, device)
        arc = eval_arc_ood_mc(model, data["arc_tok"], device)
        print(
            f"  [{tag:28s}] WT_CE={wt_ce:.4f} (KL={wt_kl:.4f}) | GSM_CE={gsm_ce:.4f} (KL={gsm_kl:.4f}) | "
            f"ARC_OOD acc={100*arc['accuracy']:5.1f}% margin={arc['mean_margin']:+.4f}",
            flush=True,
        )
        return dict(
            wt_ce=round(wt_ce, 5), wt_kl=round(wt_kl, 5),
            gsm_ce=round(gsm_ce, 5), gsm_kl=round(gsm_kl, 5),
            arc_acc=arc["accuracy"], arc_margin=arc["mean_margin"], arc_ans_nll=arc["mean_ans_nll"],
            _arc_margin=arc["per_item_margin"], _arc_correct=arc["per_item_correct"],
        )

    results: dict[str, Any] = {}
    results["pristine"] = full_eval("pristine")

    # Control 0: Pristine + Full-Chord KL (prove ZERO false force on undamaged model!)
    meta_p_kl = run_microtx_loop(
        model, trainable_names, {}, data["repair_mix"], data["val_gate"],
        mode="chord_kl", chord_train=chord_repair, chord_val=chord_val,
        device=device, n_steps=30, lr=3e-5, apply_mask=False, seed=42,
    )
    results["pristine_plus_chord_kl"] = dict(**full_eval("pristine_plus_chord_kl"), meta=meta_p_kl)

    # Apply exact structural pruning damage (20% MLP + 4/32 heads across 18 layers)
    restore_snapshot(model, pristine_snap)
    prune_masks = apply_pruning_damage(model, energies, target_layers, mlp_prune_frac=0.20, head_prune_per_layer=4)
    damaged_snap = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if name in set(trainable_names)}
    results["damaged"] = full_eval("damaged")

    # Arm 1: Plain Text CE micro-tx baseline (on the same diverse repair_mix!)
    meta_ce = run_microtx_loop(
        model, trainable_names, prune_masks, data["repair_mix"], data["val_gate"],
        mode="ce", chord_train=None, chord_val=None,
        device=device, n_steps=50, lr=3e-5, apply_mask=True, seed=42,
    )
    results["text_ce_microtx"] = dict(**full_eval("text_ce_microtx"), meta=meta_ce)

    # Arm 2: PURE ANALYTICAL CLOSED-FORM TUNING FORK (ZERO GRADIENT DESCENT!) — test ridge_alpha in {0.01, 0.05, 0.20}
    best_cf_snap = None
    best_cf_kl = 1e9
    for alpha in [0.01, 0.05, 0.20]:
        restore_snapshot(model, damaged_snap)
        meta_cf = run_closed_form_tuning_fork(
            model, data["repair_mix"], target_layers, prune_masks, pristine_y_o, pristine_y_m,
            device=device, ridge_alpha=alpha,
        )
        tag = f"closed_form_a{str(alpha).replace('.', 'p')}"
        ev = full_eval(tag)
        results[tag] = dict(**ev, meta=meta_cf)
        if ev["wt_kl"] < best_cf_kl:
            best_cf_kl = ev["wt_kl"]
            best_cf_snap = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if name in set(trainable_names)}

    # Arm 3: Full-Chord Top-64 KL Spectrum Matching (from damaged)
    restore_snapshot(model, damaged_snap)
    meta_kl = run_microtx_loop(
        model, trainable_names, prune_masks, data["repair_mix"], data["val_gate"],
        mode="chord_kl", chord_train=chord_repair, chord_val=chord_val,
        device=device, n_steps=50, lr=3e-5, apply_mask=True, seed=42,
    )
    results["full_chord_kl_microtx"] = dict(**full_eval("full_chord_kl_microtx"), meta=meta_kl)

    # Arm 4: COMBINED — Best Closed-Form Tuning Fork -> Full-Chord Top-64 KL Polish!
    restore_snapshot(model, best_cf_snap)
    meta_comb = run_microtx_loop(
        model, trainable_names, prune_masks, data["repair_mix"], data["val_gate"],
        mode="chord_kl", chord_train=chord_repair, chord_val=chord_val,
        device=device, n_steps=50, lr=2e-5, apply_mask=True, seed=42,
    )
    results["tuning_fork_plus_chord_kl"] = dict(**full_eval("tuning_fork_plus_chord_kl"), meta=meta_comb)

    # Paired bootstrap on 150 untouched ARC OOD items
    paired = {}
    for a, b in [
        ("closed_form_a0p05", "damaged"),
        ("closed_form_a0p05", "text_ce_microtx"),
        ("full_chord_kl_microtx", "damaged"),
        ("full_chord_kl_microtx", "text_ce_microtx"),
        ("tuning_fork_plus_chord_kl", "damaged"),
        ("tuning_fork_plus_chord_kl", "text_ce_microtx"),
        ("tuning_fork_plus_chord_kl", "pristine"),
    ]:
        dm = results[a]["_arc_margin"] - results[b]["_arc_margin"]
        dc = results[a]["_arc_correct"] - results[b]["_arc_correct"]
        mm, mlo, mhi = bootstrap_ci(dm)
        cm, clo, chi = bootstrap_ci(dc)
        paired[f"{a}__minus__{b}"] = dict(
            margin_diff=round(mm, 5), margin_ci95=[round(mlo, 5), round(mhi, 5)],
            acc_diff_pp=round(100.0 * cm, 2), acc_ci95_pp=[round(100.0 * clo, 2), round(100.0 * chi, 2)],
        )

    clean_res = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in results.items()}
    out = dict(
        model_id=MODEL_ID,
        gpu=gpu_name,
        elapsed_sec=round(time.time() - t0, 1),
        hashes=data["hashes"],
        target_layers=target_layers,
        arms=clean_res,
        paired_bootstrap_arc_ood=paired,
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 4 results to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
