#!/usr/bin/env python3
"""
Opus Gate 3: Multi-Seed Anderson-IPR Locked Geometric CLR Repair & OOD Factual Retention.

Directly resolves every Opus Section 6 #7 critique:
  1. Official stock checkpoints (HuggingFaceTB/SmolLM2-135M x 5 seeds, Qwen/Qwen3-8B x 3 seeds).
  2. Hashed, strictly disjoint splits:
     - Repair stream: pure WikiText-2 encyclopedia prose (zero QA overlap).
     - OOD Factual Retention: 200 untouched ARC-Challenge test multiple-choice items,
       scored by BOTH exact MC accuracy & log-prob margin (log P(correct) - max_{wrong} log P(wrong))
       AND answer-only NLL.
  3. All 5 Opus-required arms per seed:
     - pristine_same_steps           (undamaged model + same micro-tx prose steps)
     - plain_adam_fixed_lr           (damaged + plain AdamW, no micro-tx, no lock)
     - microtx_unlocked              (damaged + micro-tx rollback + LR halving, NO Casimir, NO lock)
     - clr_random_energy_matched     (damaged + micro-tx + Casimir + energy-matched random 15% MLP lock)
     - clr_ipr_locked                (damaged + micro-tx + Casimir + top-15% Anderson-IPR MLP lock)
  4. Paired bootstrap 95% CIs (2,000 resamples across the 200 OOD items) and fixed recovery_pct guard.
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

OUT_PATH = Path("/content/gate3_ipr_clr_ood_qwen3_8b.json")


def safe_recovery_pct(pristine: float, damaged: float, repaired: float) -> float | None:
    dmg = damaged - pristine
    if dmg <= 1e-4:
        return None
    return round(100.0 * (damaged - repaired) / dmg, 2)


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def build_disjoint_wikitext_splits(tokenizer: Any, seq_len: int = 128) -> tuple[dict[str, torch.Tensor], str]:
    tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")

    tr_ids = tokenizer("\n".join(x for x in tr["text"] if len(x.strip()) > 0), add_special_tokens=False)["input_ids"]
    va_ids = tokenizer("\n".join(x for x in va["text"] if len(x.strip()) > 0), add_special_tokens=False)["input_ids"]
    te_ids = tokenizer("\n".join(x for x in te["text"] if len(x.strip()) > 0), add_special_tokens=False)["input_ids"]

    # Non-overlapping: cal (8 seqs from train[0:8]), train (32 seqs from train[8:40]), val (8 seqs from val), eval (16 seqs from test)
    cal = torch.tensor(tr_ids[: 8 * seq_len], dtype=torch.long).view(8, seq_len)
    train = torch.tensor(tr_ids[8 * seq_len : 40 * seq_len], dtype=torch.long).view(32, seq_len)
    val = torch.tensor(va_ids[: 8 * seq_len], dtype=torch.long).view(8, seq_len)
    ev = torch.tensor(te_ids[: 16 * seq_len], dtype=torch.long).view(16, seq_len)

    h = hashlib.sha256(
        cal.numpy().tobytes() + train.numpy().tobytes() + val.numpy().tobytes() + ev.numpy().tobytes()
    ).hexdigest()[:16]
    return dict(cal=cal, train=train, val=val, eval=ev), h


def load_disjoint_arc_ood(n_items: int = 200) -> tuple[list[dict[str, Any]], str]:
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for r in ds:
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        ans = r["answerKey"]
        if ans not in labels or len(labels) < 2:
            continue
        ans_idx = labels.index(ans)
        items.append(dict(id=r["id"], question=r["question"], choices=texts, ans_idx=ans_idx))
        if len(items) >= n_items:
            break
    h = hashlib.sha256("\n".join(x["id"] for x in items).encode()).hexdigest()[:16]
    return items, h


def eval_ce(model: Any, ids: torch.Tensor, device: torch.device, batch_size: int = 4) -> float:
    tot_loss = 0.0
    tot_tok = 0
    with torch.inference_mode():
        for i in range(0, ids.shape[0], batch_size):
            b = ids[i : i + batch_size].to(device)
            logits = model(input_ids=b, use_cache=False).logits.float()
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), b[:, 1:].reshape(-1), reduction="sum")
            tot_loss += float(loss.item())
            tot_tok += int(b[:, 1:].numel())
    return tot_loss / max(tot_tok, 1)


def pretokenize_arc_items(tokenizer: Any, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tok_items = []
    for it in items:
        prompt = f"Question: {it['question']}\nAnswer:"
        p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        choice_seqs = []
        for ch in it["choices"]:
            c_ids = tokenizer(" " + ch, add_special_tokens=False)["input_ids"]
            if len(c_ids) == 0:
                c_ids = [tokenizer.eos_token_id or 0]
            choice_seqs.append((p_ids + c_ids, len(p_ids), len(c_ids)))
        tok_items.append(dict(ans_idx=it["ans_idx"], choice_seqs=choice_seqs))
    return tok_items


def eval_arc_ood_mc(model: Any, tok_items: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    """
    Evaluates length-normalized multiple-choice log-likelihood margin and exact accuracy,
    plus answer-only NLL for every item (returning per-item arrays for paired bootstrap!).
    """
    margins = []
    corrects = []
    ans_nlls = []
    with torch.inference_mode():
        for it in tok_items:
            # Batch all choices of this question together with right-padding
            seqs = it["choice_seqs"]
            max_l = max(len(s[0]) for s in seqs)
            pad_id = 0
            batch = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
            for ci, (full_ids, _, _) in enumerate(seqs):
                batch[ci, : len(full_ids)] = torch.tensor(full_ids, dtype=torch.long, device=device)
            logits = model(input_ids=batch, use_cache=False).logits.float()  # [C, L, V]
            log_probs = F.log_softmax(logits, dim=-1)

            scores = []
            for ci, (full_ids, p_len, c_len) in enumerate(seqs):
                # Predict tokens full_ids[p_len : p_len + c_len] from positions p_len - 1 .. p_len + c_len - 2
                tgt = batch[ci, p_len : p_len + c_len]
                lp = log_probs[ci, p_len - 1 : p_len + c_len - 1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                scores.append(float(lp.mean().item()))  # length-normalized log-prob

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


def measure_mlp_ipr_energy_and_casimir(
    model: Any, cal_ids: torch.Tensor, device: torch.device, casimir_rank: int = 64, batch_size: int = 4
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Measures per-layer MLP IPR, output write energy E_j, and top-r Casimir residual basis U_l."""
    layers = list(model.model.layers)
    n_layers = len(layers)
    sum_p2: dict[int, torch.Tensor] = {}
    sum_p4: dict[int, torch.Tensor] = {}
    res_cov: dict[int, torch.Tensor] = {}
    hs = []

    for li, layer in enumerate(layers):
        def mk_mlp(l_i: int):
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

        def mk_res(l_i: int):
            def hk(_m, _inp, out):
                x = out[0] if isinstance(out, tuple) else out
                xf = x.detach().float().reshape(-1, x.shape[-1])
                c = (xf.T @ xf).cpu()
                if l_i not in res_cov:
                    res_cov[l_i] = c
                else:
                    res_cov[l_i] += c
            return hk

        hs.append(layer.mlp.down_proj.register_forward_pre_hook(mk_mlp(li)))
        hs.append(layer.register_forward_hook(mk_res(li)))

    with torch.inference_mode():
        for i in range(0, cal_ids.shape[0], batch_size):
            model(input_ids=cal_ids[i : i + batch_size].to(device), use_cache=False)
    for hk in hs:
        hk.remove()

    ipr_by_l, energy_by_l, casimir_by_l = {}, {}, {}
    for li, layer in enumerate(layers):
        p2 = sum_p2[li]
        p4 = sum_p4[li]
        col_n2 = layer.mlp.down_proj.weight.detach().float().pow(2).sum(dim=0).cpu()
        ipr_by_l[li] = p4 / p2.pow(2).clamp_min(1e-18)
        energy_by_l[li] = p2 * col_n2
        # Top-r eigenvectors of residual covariance
        _, evecs = torch.linalg.eigh(res_cov[li])
        r = min(casimir_rank, evecs.shape[1])
        casimir_by_l[li] = evecs[:, -r:].contiguous()

    return ipr_by_l, energy_by_l, casimir_by_l


def apply_structural_pruning_damage(
    model: Any,
    energy_by_l: dict[int, torch.Tensor],
    mlp_prune_frac: float = 0.20,
    head_prune_per_layer: int = 1,
    target_layers: list[int] | None = None,
) -> dict[str, torch.Tensor]:
    """
    Prunes lowest-energy MLP channels + lowest-norm attention heads in target_layers,
    returning binary CPU masks for every pruned parameter.
    """
    layers = list(model.model.layers)
    n_q = model.config.num_attention_heads
    d_h = getattr(model.config, "head_dim", model.config.hidden_size // n_q)
    if target_layers is None:
        target_layers = list(range(len(layers)))

    masks: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for li in target_layers:
            layer = layers[li]
            # 1) Prune lowest-energy MLP channels
            e = energy_by_l[li]
            d_ff = len(e)
            k_p = max(1, int(round(mlp_prune_frac * d_ff)))
            drop_ch = torch.topk(e, k=k_p, largest=False).indices
            m_down = torch.ones((1, d_ff), dtype=torch.float32)
            m_down[0, drop_ch] = 0.0
            pname_down = f"model.layers.{li}.mlp.down_proj.weight"
            layer.mlp.down_proj.weight.mul_(m_down.to(device=layer.mlp.down_proj.weight.device, dtype=layer.mlp.down_proj.weight.dtype))
            masks[pname_down] = m_down

            # 2) Prune lowest-Frobenius-norm attention heads in o_proj
            wo = layer.self_attn.o_proj.weight  # [d_model, n_q * d_h]
            h_norms = wo.detach().float().view(wo.shape[0], n_q, d_h).norm(dim=(0, 2)).cpu()
            drop_h = torch.topk(h_norms, k=head_prune_per_layer, largest=False).indices
            m_o = torch.ones((1, n_q, d_h), dtype=torch.float32)
            for hi in drop_h.tolist():
                m_o[0, hi, :] = 0.0
            m_o = m_o.view(1, n_q * d_h)
            pname_o = f"model.layers.{li}.self_attn.o_proj.weight"
            wo.mul_(m_o.to(device=wo.device, dtype=wo.dtype))
            masks[pname_o] = m_o

    return masks


def run_single_arm(
    arm_name: str,
    init_trainable_cpu: dict[str, torch.Tensor],
    model: Any,
    target_layers: list[int],
    prune_masks: dict[str, torch.Tensor],
    casimir_by_l: dict[int, torch.Tensor],
    ipr_by_l: dict[int, torch.Tensor],
    energy_by_l: dict[int, torch.Tensor],
    splits: dict[str, torch.Tensor],
    arc_tok_items: list[dict[str, Any]],
    device: torch.device,
    n_steps: int,
    lr: float,
    lock_frac: float,
    seed: int,
    batch_size: int = 2,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Restore exact initial weights (pristine for pristine_same_steps, damaged for all other arms)
    trainable = []
    target_set = set(target_layers)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in init_trainable_cpu:
                p.copy_(init_trainable_cpu[name].to(device=p.device, dtype=p.dtype))
                p.requires_grad_(True)
                trainable.append((name, p))
            else:
                p.requires_grad_(False)

    # Maintain FP32 master copies for BF16 precision (so small LR updates don't underflow in BF16!)
    is_bf16 = trainable[0][1].dtype == torch.bfloat16
    if is_bf16:
        masters = [p.detach().float().clone().requires_grad_(True) for _, p in trainable]
        opt = torch.optim.AdamW(masters, lr=lr, weight_decay=0.0)
    else:
        masters = [p for _, p in trainable]
        opt = torch.optim.AdamW(masters, lr=lr, weight_decay=0.0)

    # Build channel locks on alive MLP down_proj channels
    grad_locks: dict[str, torch.Tensor] = {}
    rng = np.random.default_rng(seed + 1009)
    ipr_energy_tot = 0.0
    lock_energy_tot = 0.0

    for li in target_layers:
        pname = f"model.layers.{li}.mlp.down_proj.weight"
        d_ff = len(ipr_by_l[li])
        alive_mask = (prune_masks[pname][0] > 0.5) if pname in prune_masks else torch.ones(d_ff, dtype=torch.bool)
        alive_idx = torch.nonzero(alive_mask, as_tuple=False).squeeze(1)
        k_lock = max(1, int(round(lock_frac * len(alive_idx))))

        # IPR top-k among alive channels
        ipr_alive = ipr_by_l[li].clone()
        ipr_alive[~alive_mask] = -1.0
        ipr_top = torch.topk(ipr_alive, k=k_lock, largest=True).indices
        target_e = float(energy_by_l[li][ipr_top].sum().item())
        ipr_energy_tot += target_e

        if arm_name == "clr_ipr_locked":
            gm = torch.ones((1, d_ff), device=device, dtype=torch.float32)
            gm[0, ipr_top.to(device)] = 0.0
            grad_locks[pname] = gm
            lock_energy_tot += target_e
        elif arm_name == "clr_random_energy_matched":
            # Random alive channels greedily matched to exact same total write energy as ipr_top!
            perm = rng.permutation(alive_idx.numpy())
            e_np = energy_by_l[li].numpy()
            cum = 0.0
            chosen = []
            for idx in perm:
                if cum + e_np[idx] <= target_e:
                    chosen.append(int(idx))
                    cum += float(e_np[idx])
                elif abs((cum + e_np[idx]) - target_e) < abs(cum - target_e):
                    chosen.append(int(idx))
                    cum += float(e_np[idx])
                    break
            gm = torch.ones((1, d_ff), device=device, dtype=torch.float32)
            gm[0, torch.tensor(chosen, dtype=torch.long, device=device)] = 0.0
            grad_locks[pname] = gm
            lock_energy_tot += cum

    use_microtx = arm_name != "plain_adam_fixed_lr"
    use_casimir = arm_name in ("clr_ipr_locked", "clr_random_energy_matched")
    apply_prune_mask = arm_name != "pristine_same_steps"

    pm_dev = {k: v.to(device=device, dtype=torch.float32) for k, v in prune_masks.items()} if apply_prune_mask else {}
    bases_dev = {li: casimir_by_l[li].to(device=device, dtype=torch.float32) for li in target_layers} if use_casimir else {}

    last_good = [m.detach().cpu().clone() for m in masters]
    model.eval()
    best_val = eval_ce(model, splits["val"], device, batch_size=4)
    val_trace = [round(best_val, 5)]
    rollbacks = 0

    train_ids = splits["train"]
    n_train = train_ids.shape[0]
    order = rng.permutation(n_train)

    for step in range(n_steps):
        model.train()
        opt.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)

        idx_start = (step * batch_size) % n_train
        b_idxs = [order[(idx_start + j) % n_train] for j in range(batch_size)]
        batch = train_ids[b_idxs].to(device)
        logits = model(input_ids=batch, use_cache=False).logits.float()
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1))
        loss.backward()

        with torch.no_grad():
            for (name, p), m in zip(trainable, masters):
                if p.grad is None:
                    continue
                g = p.grad.float()
                if name in pm_dev:
                    g.mul_(pm_dev[name])
                if name in grad_locks:
                    g.mul_(grad_locks[name])
                if use_casimir and (".o_proj.weight" in name or ".down_proj.weight" in name):
                    li = int(name.split(".")[2])
                    U = bases_dev[li]
                    g = U @ (U.T @ g)
                    if name in pm_dev:
                        g.mul_(pm_dev[name])
                    if name in grad_locks:
                        g.mul_(grad_locks[name])
                m.grad = g
            torch.nn.utils.clip_grad_norm_(masters, 1.0)

        opt.step()
        with torch.no_grad():
            for (name, p), m in zip(trainable, masters):
                if name in pm_dev:
                    m.mul_(pm_dev[name])
                if is_bf16:
                    p.copy_(m.to(p.dtype))

        if (step + 1) % 10 == 0:
            model.eval()
            cur_val = eval_ce(model, splits["val"], device, batch_size=4)
            val_trace.append(round(cur_val, 5))
            if use_microtx:
                if cur_val <= best_val + 0.01:
                    best_val = min(best_val, cur_val)
                    last_good = [m.detach().cpu().clone() for m in masters]
                else:
                    rollbacks += 1
                    with torch.no_grad():
                        for (_, p), m, lg in zip(trainable, masters, last_good):
                            m.copy_(lg.to(device))
                            if is_bf16:
                                p.copy_(m.to(p.dtype))
                    for pg in opt.param_groups:
                        pg["lr"] *= 0.5

    if use_microtx:
        with torch.no_grad():
            for (_, p), m, lg in zip(trainable, masters, last_good):
                m.copy_(lg.to(device))
                if is_bf16:
                    p.copy_(m.to(p.dtype))

    model.eval()
    eval_prose = eval_ce(model, splits["eval"], device, batch_size=4)
    ood = eval_arc_ood_mc(model, arc_tok_items, device)

    del opt, masters, last_good
    torch.cuda.empty_cache()

    return dict(
        arm=arm_name,
        seed=seed,
        rollbacks=rollbacks,
        val_trace=val_trace,
        eval_prose_ce=round(eval_prose, 5),
        ood_accuracy=ood["accuracy"],
        ood_margin=ood["mean_margin"],
        ood_ans_nll=ood["mean_ans_nll"],
        lock_energy_ratio_vs_ipr=round(lock_energy_tot / max(ipr_energy_tot, 1e-12), 4) if arm_name.startswith("clr_") else None,
        _per_item_margin=ood["per_item_margin"],
        _per_item_correct=ood["per_item_correct"],
    )


def run_model_gate3(
    model_id: str,
    seeds: list[int],
    n_arc_items: int,
    n_steps: int,
    lr: float,
    device: torch.device,
) -> dict[str, Any]:
    t_m = time.time()
    print(f"\n================ GATE 3 MODEL: {model_id} (seeds={seeds}) ================", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    is_large = "8B" in model_id
    dtype = torch.bfloat16 if is_large else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, attn_implementation="sdpa"
    ).to(device).eval()

    n_layers = model.config.num_hidden_layers
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    if is_large:
        if vram_gb >= 60.0:
            target_layers = list(range(0, n_layers, 2))  # 18 layers across depth
            trainable_suffixes = (".self_attn.q_proj.weight", ".self_attn.o_proj.weight", ".mlp.down_proj.weight")
            head_prune = 4
            mlp_prune = 0.20
            step_bs = 2
        elif vram_gb >= 35.0:
            target_layers = [2, 7, 12, 17, 22, 27, 32]  # 7 layers
            trainable_suffixes = (".self_attn.o_proj.weight", ".mlp.down_proj.weight")
            head_prune = 6
            mlp_prune = 0.25
            step_bs = 2
        else:
            # 22 GiB L4: 4 strided layers across full depth + o_proj/down_proj (~3.2 GiB FP32+Adam -> ~18.5 GiB peak)
            target_layers = [6, 14, 22, 30]
            trainable_suffixes = (".self_attn.o_proj.weight", ".mlp.down_proj.weight")
            head_prune = 8  # 25% of heads in damaged layers
            mlp_prune = 0.30
            step_bs = 1
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
    else:
        target_layers = list(range(n_layers))  # all 30 layers
        trainable_suffixes = (".self_attn.q_proj.weight", ".self_attn.o_proj.weight", ".mlp.down_proj.weight")
        head_prune = 1  # 1/9 = 11.1% heads
        mlp_prune = 0.20
        step_bs = 2

    splits, wt_hash = build_disjoint_wikitext_splits(tokenizer, seq_len=128)
    arc_items, arc_hash = load_disjoint_arc_ood(n_items=n_arc_items)
    arc_tok = pretokenize_arc_items(tokenizer, arc_items)
    print(f"  Disjoint hashes: wikitext={wt_hash} | arc_ood({len(arc_items)})={arc_hash} | target_layers={target_layers} (VRAM={vram_gb:.1f} GiB)", flush=True)

    # Save pristine trainable snapshot
    target_set = set(target_layers)
    pristine_trainable = {}
    for name, p in model.named_parameters():
        if any(s in name for s in trainable_suffixes):
            li = int(name.split(".")[2])
            if li in target_set:
                pristine_trainable[name] = p.detach().cpu().clone()

    p_prose = eval_ce(model, splits["eval"], device, batch_size=4)
    p_ood = eval_arc_ood_mc(model, arc_tok, device)
    print(f"  PRISTINE: prose_CE={p_prose:.4f} | ARC OOD acc={100*p_ood['accuracy']:.1f}% margin={p_ood['mean_margin']:+.4f} ans_NLL={p_ood['mean_ans_nll']:.4f}", flush=True)

    ipr_by_l, energy_by_l, casimir_by_l = measure_mlp_ipr_energy_and_casimir(
        model, splits["cal"], device, casimir_rank=64, batch_size=4
    )
    prune_masks = apply_structural_pruning_damage(
        model, energy_by_l, mlp_prune_frac=mlp_prune, head_prune_per_layer=head_prune, target_layers=target_layers
    )
    damaged_trainable = {name: dict(model.named_parameters())[name].detach().cpu().clone() for name in pristine_trainable}

    d_prose = eval_ce(model, splits["eval"], device, batch_size=4)
    d_ood = eval_arc_ood_mc(model, arc_tok, device)
    print(
        f"  DAMAGED : prose_CE={d_prose:.4f} (Δ={d_prose-p_prose:+.4f}) | "
        f"ARC OOD acc={100*d_ood['accuracy']:.1f}% (Δ={100*(d_ood['accuracy']-p_ood['accuracy']):+.1f}pp) "
        f"margin={d_ood['mean_margin']:+.4f} (Δ={d_ood['mean_margin']-p_ood['mean_margin']:+.4f})",
        flush=True,
    )

    arm_names = [
        "pristine_same_steps",
        "plain_adam_fixed_lr",
        "microtx_unlocked",
        "clr_random_energy_matched",
        "clr_ipr_locked",
    ]
    all_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_names}

    for seed in seeds:
        print(f"  --- Seed {seed} ---", flush=True)
        for aname in arm_names:
            init_snap = pristine_trainable if aname == "pristine_same_steps" else damaged_trainable
            res = run_single_arm(
                arm_name=aname,
                init_trainable_cpu=init_snap,
                model=model,
                target_layers=target_layers,
                prune_masks=prune_masks,
                casimir_by_l=casimir_by_l,
                ipr_by_l=ipr_by_l,
                energy_by_l=energy_by_l,
                splits=splits,
                arc_tok_items=arc_tok,
                device=device,
                n_steps=n_steps,
                lr=lr,
                lock_frac=0.15,
                seed=seed,
                batch_size=step_bs,
            )
            res["prose_recovery_pct"] = safe_recovery_pct(p_prose, d_prose, res["eval_prose_ce"])
            res["ood_margin_delta_vs_pristine"] = round(res["ood_margin"] - p_ood["mean_margin"], 5)
            res["ood_margin_delta_vs_damaged"] = round(res["ood_margin"] - d_ood["mean_margin"], 5)
            res["ood_acc_delta_vs_pristine_pp"] = round(100.0 * (res["ood_accuracy"] - p_ood["accuracy"]), 2)
            all_runs[aname].append(res)
            print(
                f"    {aname:26s}: prose={res['eval_prose_ce']:.4f} (rec={res['prose_recovery_pct']}) | "
                f"OOD acc={100*res['ood_accuracy']:5.1f}% margin={res['ood_margin']:+.4f} "
                f"(Δ_prist={res['ood_margin_delta_vs_pristine']:+.4f}) rb={res['rollbacks']}",
                flush=True,
            )

    # Aggregate across seeds + paired item-level bootstrap (averaging item margin across seeds first)
    summary_by_arm = {}
    mean_item_margin: dict[str, np.ndarray] = {}
    mean_item_correct: dict[str, np.ndarray] = {}
    for aname in arm_names:
        runs = all_runs[aname]
        m_items = np.mean([r["_per_item_margin"] for r in runs], axis=0)
        c_items = np.mean([r["_per_item_correct"] for r in runs], axis=0)
        mean_item_margin[aname] = m_items
        mean_item_correct[aname] = c_items

        recs = [r["prose_recovery_pct"] for r in runs if r["prose_recovery_pct"] is not None]
        summary_by_arm[aname] = dict(
            prose_ce_mean=round(float(np.mean([r["eval_prose_ce"] for r in runs])), 5),
            prose_ce_std=round(float(np.std([r["eval_prose_ce"] for r in runs])), 5),
            prose_recovery_pct_mean=round(float(np.mean(recs)), 2) if recs else None,
            ood_acc_mean=round(float(np.mean([r["ood_accuracy"] for r in runs])), 4),
            ood_acc_std=round(float(np.std([r["ood_accuracy"] for r in runs])), 4),
            ood_margin_mean=round(float(np.mean([r["ood_margin"] for r in runs])), 5),
            ood_margin_std=round(float(np.std([r["ood_margin"] for r in runs])), 5),
            rollbacks_mean=round(float(np.mean([r["rollbacks"] for r in runs])), 2),
            per_seed=[{k: v for k, v in r.items() if not k.startswith("_")} for r in runs],
        )

    paired_ood = {}
    for a, b in [
        ("clr_ipr_locked", "clr_random_energy_matched"),
        ("clr_ipr_locked", "microtx_unlocked"),
        ("clr_ipr_locked", "plain_adam_fixed_lr"),
        ("microtx_unlocked", "plain_adam_fixed_lr"),
        ("clr_ipr_locked", "pristine_same_steps"),
    ]:
        dm = mean_item_margin[a] - mean_item_margin[b]
        dc = mean_item_correct[a] - mean_item_correct[b]
        mm, mlo, mhi = bootstrap_ci(dm)
        cm, clo, chi = bootstrap_ci(dc)
        paired_ood[f"{a}__minus__{b}"] = dict(
            margin_diff_mean=round(mm, 5),
            margin_diff_ci95=[round(mlo, 5), round(mhi, 5)],
            acc_diff_mean_pp=round(100.0 * cm, 2),
            acc_diff_ci95_pp=[round(100.0 * clo, 2), round(100.0 * chi, 2)],
        )

    del model
    torch.cuda.empty_cache()

    return dict(
        model_id=model_id,
        seeds=seeds,
        wikitext_sha256=wt_hash,
        arc_ood_sha256=arc_hash,
        n_arc_ood_items=len(arc_items),
        target_layers=target_layers,
        pristine=dict(
            prose_ce=round(p_prose, 5),
            ood_accuracy=p_ood["accuracy"],
            ood_margin=p_ood["mean_margin"],
            ood_ans_nll=p_ood["mean_ans_nll"],
        ),
        damaged=dict(
            prose_ce=round(d_prose, 5),
            ood_accuracy=d_ood["accuracy"],
            ood_margin=d_ood["mean_margin"],
            ood_ans_nll=d_ood["mean_ans_nll"],
        ),
        arms_summary=summary_by_arm,
        paired_bootstrap_ood=paired_ood,
        elapsed_sec=round(time.time() - t_m, 1),
    )


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== OPUS GATE 3: Multi-Seed IPR-Locked CLR & OOD Retention ({gpu_name}) ===", flush=True)

    res_smol = run_model_gate3(
        "HuggingFaceTB/SmolLM2-135M",
        seeds=[42, 137, 256, 512, 1024],
        n_arc_items=200,
        n_steps=60,
        lr=1.5e-4,
        device=device,
    )
    res_qwen = run_model_gate3(
        "Qwen/Qwen3-8B",
        seeds=[42, 137, 256],
        n_arc_items=150,
        n_steps=50,
        lr=3e-5,
        device=device,
    )

    out = dict(
        gpu=gpu_name,
        elapsed_sec=round(time.time() - t0, 1),
        smollm2_135m_stock_5seeds=res_smol,
        qwen3_8b_3seeds=res_qwen,
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 3 results to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
