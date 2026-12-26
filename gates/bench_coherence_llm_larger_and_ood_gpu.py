"""Larger-Model & Beyond-Trained-Context OOD GPU Benchmark for coherence-llm.

Runs two focused, leak-free experiments on a CUDA GPU (e.g. Blackwell G4 95 GiB):
  1. Beyond-Trained-Context Collapse Rescue on NousResearch/Meta-Llama-3-8B-Instruct
     (native max_position_embeddings = 8,192) at T = 4,096 (in-context), 16,384 (2x native),
     and 32,768 (4x native):
       - Native Full BF16 KV (expected to collapse past 8K!)
       - FoldKVCache (rebase_positions=False)
       - FoldKVCache (rebase_positions=True: Gate 17D content-frame re-basing, RoPE pos < 2K)
  2. Larger-Model Radical-Honesty Demo on Qwen/Qwen3-8B across T = 2,048 -> 8,192 -> 16,384 -> 32,768:
       - Native Full BF16 KV vs MonoidFold Lossy (W+O(log T)) vs FoldKVCache Reversible Unfold
       - Always reports BOTH Hot Active KV and Whole-Cache bytes (including 3-bit KIVI cold archive).

Saves incremental JSON to /content/coherence_llm_larger_and_ood_gpu.json.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

if Path("/content/coherence-llm/coherence_llm").is_dir() and "/content/coherence-llm" not in sys.path:
    sys.path.insert(0, "/content/coherence-llm")

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from coherence_llm import anatomy, attach_fold_memory, attach_monoid_fold, heal, optimize
from coherence_llm.model_adapter import inspect_model


OUT_JSON = Path("/content/coherence_llm_larger_and_ood_gpu.json")

DISTRACTORS = [
    (
        "The municipal coastal archive records tide gauges, harbor barometric readings, "
        "and seasonal dredging schedules along the northern breakwater. Surveyors calibrate "
        "brass plumb weights every spring before submitting ledgers to the maritime board."
    ),
    (
        "Botanical field notebooks from the upland glasshouse catalog fern spores, "
        "soil moisture gradients, and cedar trellis repairs across four terraced beds. "
        "Catalog numbers follow the regional herbarium index introduced in 1984."
    ),
    (
        "Regional rail dispatch bulletins document ballast inspection intervals, "
        "switch-heater wattage logs, and winter timetable adjustments between freight "
        "sidings and river bridges throughout the central valley corridor."
    ),
    (
        "Acoustic laboratory logs measure reverberation decay across spruce soundboards, "
        "maple bridges, and brass tuning pegs inside temperature-stabilized chambers "
        "maintained at forty-five percent relative humidity."
    ),
]


def _save(data: dict[str, Any]) -> None:
    OUT_JSON.write_text(json.dumps(data, indent=2) + "\n")


def _load_bf16(model_id: str, device: torch.device) -> torch.nn.Module:
    major = int(transformers.__version__.split(".")[0])
    dtype_kw = {"dtype": torch.bfloat16} if major >= 5 else {"torch_dtype": torch.bfloat16}
    return AutoModelForCausalLM.from_pretrained(model_id, attn_implementation="sdpa", **dtype_kw).to(device).eval()


def _build_passkey_prompt(tokenizer: Any, target_tokens: int, passkey: str, depth_frac: float = 0.25) -> tuple[torch.Tensor, int, int]:
    header = (
        "Read the following archival notes carefully. One note contains a secret six-digit "
        "vault passkey. Remember it exactly.\n\n"
    )
    needle = f"\nIMPORTANT ARCHIVE RECORD: The secret vault passkey is {passkey}. Remember {passkey}.\n\n"
    question = (
        "\nBased strictly on the archival notes above, what is the exact six-digit secret "
        "vault passkey? Reply with ONLY the six digits.\nPasskey:"
    )
    h_ids = tokenizer.encode(header, add_special_tokens=True)
    n_ids = tokenizer.encode(needle, add_special_tokens=False)
    q_ids = tokenizer.encode(question, add_special_tokens=False)

    budget = max(64, target_tokens - len(h_ids) - len(n_ids) - len(q_ids))
    pre_b = max(32, int(budget * depth_frac))
    post_b = max(32, budget - pre_b)
    p_toks = [tokenizer.encode(p + "\n\n", add_special_tokens=False) for p in DISTRACTORS]

    def _fill(n: int, idx0: int) -> tuple[list[int], int]:
        out: list[int] = []
        i = idx0
        while len(out) < n:
            out.extend(p_toks[i % len(p_toks)])
            i += 1
        return out[:n], i

    pre, nxt = _fill(pre_b, 0)
    post, _ = _fill(post_b, nxt)
    ids = h_ids + pre + n_ids + post + q_ids
    return torch.tensor([ids], dtype=torch.long), len(h_ids) + len(pre), len(ids)


@torch.inference_mode()
def _greedy_gen(
    model: Any,
    input_ids: torch.Tensor,
    *,
    past_key_values: Any = None,
    max_new_tokens: int = 12,
    prefill_chunk: int = 1024,
    device: torch.device,
) -> tuple[list[int], float, float]:
    L = int(input_ids.shape[1])
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    kv = past_key_values
    logits = None
    for off in range(0, L, prefill_chunk):
        end = min(off + prefill_chunk, L)
        cpos = torch.arange(off, end, device=device, dtype=torch.long)
        out = model(input_ids=input_ids[:, off:end], past_key_values=kv, cache_position=cpos, use_cache=True)
        kv = out.past_key_values
        logits = out.logits[:, -1:, :]
    torch.cuda.synchronize(device)
    t_pre = time.perf_counter() - t0
    assert logits is not None

    gen = [int(logits[:, -1, :].argmax(dim=-1).item())]
    nxt = torch.tensor([[gen[0]]], device=device, dtype=torch.long)
    t_d0 = time.perf_counter()
    pos = L
    for _ in range(max_new_tokens - 1):
        cpos = torch.tensor([pos], device=device, dtype=torch.long)
        out = model(input_ids=nxt, past_key_values=kv, cache_position=cpos, use_cache=True)
        kv = out.past_key_values
        tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
        gen.append(tok)
        nxt = torch.tensor([[tok]], device=device, dtype=torch.long)
        pos += 1
    torch.cuda.synchronize(device)
    t_dec = max(time.perf_counter() - t_d0, 1e-6)
    return gen, t_pre, (max_new_tokens - 1) / t_dec


def _run_llama3_ood_rescue(device: torch.device, receipt: dict[str, Any]) -> None:
    model_id = "NousResearch/Meta-Llama-3-8B-Instruct"
    print(f"\n================ EXP C: BEYOND-CONTEXT COLLAPSE RESCUE ({model_id}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = _load_bf16(model_id, device)
    spec = inspect_model(model, block_size=32)
    native_max_pos = int(getattr(model.config, "max_position_embeddings", 8192))
    print(f"Loaded {model_id}: native_max_pos={native_max_pos}, layers={spec.num_layers}, kv_heads={spec.num_key_value_heads}", flush=True)

    section: dict[str, Any] = {
        "model": model_id,
        "native_max_position_embeddings": native_max_pos,
        "rows": [],
    }
    receipt["llama3_8k_beyond_context_rescue"] = section
    _save(receipt)

    passkeys = ["749281", "385194", "612847", "904523"]
    depths = [0.20, 0.35, 0.50]

    for idx, length in enumerate([4096, 16384, 32768]):
        nat_hits = 0
        noreb_hits = 0
        reb_hits = 0
        trials: list[dict[str, Any]] = []

        for d_i, depth in enumerate(depths):
            pk = passkeys[(idx + d_i) % len(passkeys)]
            ids_cpu, npos, actual_len = _build_passkey_prompt(tok, length, pk, depth_frac=depth)
            ids = ids_cpu.to(device)

            # Native
            gc.collect()
            torch.cuda.empty_cache()
            try:
                g_nat, pre_n, _ = _greedy_gen(model, ids, device=device)
                txt_nat = tok.decode(g_nat, skip_special_tokens=True).strip()
                hit_nat = pk in txt_nat
            except Exception as exc:
                txt_nat = f"ERR:{exc}"
                hit_nat = False
                pre_n = -1.0
            nat_hits += int(hit_nat)

            # FoldKV rebase=False
            gc.collect()
            torch.cuda.empty_cache()
            with attach_fold_memory(
                model, sink_tokens=4, window_size=256, block_size=32, k_unfold=8,
                cold_bits=3, index_mode="ivf", rebase_positions=False, offload_cold_to_cpu=True,
            ) as fc_nr:
                g_nr, pre_nr, _ = _greedy_gen(model, ids, past_key_values=fc_nr, device=device)
                st_nr = fc_nr.memory_stats()
            txt_nr = tok.decode(g_nr, skip_special_tokens=True).strip()
            hit_nr = pk in txt_nr
            noreb_hits += int(hit_nr)

            # FoldKV rebase=True (Gate 17D content-frame position re-basing!)
            gc.collect()
            torch.cuda.empty_cache()
            with attach_fold_memory(
                model, sink_tokens=4, window_size=256, block_size=32, k_unfold=8,
                cold_bits=3, index_mode="ivf", rebase_positions=True, offload_cold_to_cpu=True,
            ) as fc_r:
                g_r, pre_r, _ = _greedy_gen(model, ids, past_key_values=fc_r, device=device)
                st_r = fc_r.memory_stats()
            txt_r = tok.decode(g_r, skip_special_tokens=True).strip()
            hit_r = pk in txt_r
            reb_hits += int(hit_r)

            trials.append({
                "depth": depth,
                "needle_pos": npos,
                "passkey": pk,
                "native_hit": hit_nat,
                "native_preview": txt_nat[:32],
                "fold_norebase_hit": hit_nr,
                "fold_norebase_preview": txt_nr[:32],
                "fold_rebased_hit": hit_r,
                "fold_rebased_preview": txt_r[:32],
                "fold_hot_mib": round(float(st_r["hot_total_mib"]), 2),
                "fold_whole_mib": round(float(st_r["hot_total_mib"] + st_r["cold_packed_mib"]), 2),
                "fold_hot_ratio": round(float(st_r["hot_compression_ratio"]), 2),
                "fold_whole_ratio": round(float(st_r["whole_cache_compression_ratio"]), 2),
            })

        row = {
            "target_length": length,
            "multiple_of_native_ctx": round(length / native_max_pos, 2),
            "n_trials": len(depths),
            "native_hits": nat_hits,
            "fold_norebase_hits": noreb_hits,
            "fold_rebased_hits": reb_hits,
            "trials": trials,
        }
        section["rows"].append(row)
        _save(receipt)
        print(
            f"  Llama-3-8B T={length:,} ({row['multiple_of_native_ctx']}x native 8K): "
            f"Native={nat_hits}/{len(depths)} | Fold(no-rebase)={noreb_hits}/{len(depths)} | "
            f"Fold(rebase=True)={reb_hits}/{len(depths)}",
            flush=True,
        )

    # Experiment E: Full Stacked Compression + Reversible Folding on the SAME live Qwen3-8B
    # (Lohe Anatomy -> Physical GQA Compaction -> SplitUV Q/K Factoring -> Zero-Backprop Tuning Fork -> FoldKV @ 16K & 32K)
    print(f"\n================ EXP E: FULL STACKED COMPRESSION + FOLD-KV ({model_id}) ================", flush=True)
    cal_texts = [DISTRACTORS[i % len(DISTRACTORS)] * 4 for i in range(8)]
    cal_enc = [tok.encode(t, add_special_tokens=True)[:256] for t in cal_texts]
    min_len = min(len(x) for x in cal_enc)
    cal_ids = torch.tensor([x[:min_len] for x in cal_enc], dtype=torch.long)

    params_before = sum(p.numel() for p in model.parameters())
    anat_rep = anatomy.scan(model, cal_ids, block_size=32, batch_size=1, device=device)
    pristine = heal.capture_pristine_targets(model, cal_ids, batch_size=1, device=device)

    compact_layers = list(range(16, 24))
    comp_rep = optimize.fold_kv_groups_mean_bias(
        model, anat_rep, groups_per_layer=1, layers=compact_layers, compact=True
    )
    uv_rep = optimize.apply_split_uv_factoring(model, cut_ratio=0.25, block_size=32)
    tf_rep = heal.heal_closed_form_tuning_fork(model, cal_ids, pristine, batch_size=1, device=device)
    params_after = sum(p.numel() for p in model.parameters())

    stacked_rows: list[dict[str, Any]] = []
    for idx, length in enumerate([16384, 32768]):
        pk = ["518293", "847362"][idx]
        ids_cpu, npos, actual_len = _build_passkey_prompt(tok, length, pk, depth_frac=0.22)
        ids = ids_cpu.to(device)
        gc.collect()
        torch.cuda.empty_cache()
        with attach_fold_memory(
            model, sink_tokens=4, window_size=256, block_size=32, k_unfold=8,
            cold_bits=3, index_mode="ivf", rebase_positions=False, offload_cold_to_cpu=True,
        ) as fcache_s:
            g_s, pre_s, dec_s = _greedy_gen(model, ids, past_key_values=fcache_s, device=device)
            fstats_s = fcache_s.memory_stats()
        txt_s = tok.decode(g_s, skip_special_tokens=True).strip()
        whole_s = float(fstats_s["hot_total_mib"] + fstats_s["cold_packed_mib"])
        stacked_rows.append({
            "actual_prompt_tokens": actual_len,
            "needle_pos": npos,
            "passkey": pk,
            "hit": pk in txt_s,
            "preview": txt_s[:32],
            "hot_total_mib": round(float(fstats_s["hot_total_mib"]), 2),
            "whole_cache_mib": round(whole_s, 2),
            "hot_compression_ratio": round(float(fstats_s["hot_compression_ratio"]), 2),
            "whole_cache_compression_ratio": round(float(fstats_s["whole_cache_compression_ratio"]), 2),
            "prefill_s": round(pre_s, 2),
            "decode_tok_s": round(dec_s, 2),
        })
        print(
            f"  STACKED Qwen3-8B T={actual_len:,}: hit={pk in txt_s} | "
            f"hot={fstats_s['hot_total_mib']:.1f} MiB ({fstats_s['hot_compression_ratio']:.1f}x) | "
            f"whole={whole_s:.1f} MiB ({fstats_s['whole_cache_compression_ratio']:.2f}x)",
            flush=True,
        )

    receipt["qwen3_8b_full_stacked_compression_plus_fold"] = {
        "model": model_id,
        "params_before": params_before,
        "params_after": params_after,
        "param_reduction_pct": round(100.0 * (1.0 - params_after / params_before), 2),
        "gqa_compact_layers": compact_layers,
        "gqa_kv_head_reduction_frac": round(float(comp_rep.kv_head_reduction_frac), 4),
        "split_uv_qk_reduction_frac": round(float(uv_rep.actual_reduction_frac), 4),
        "tuning_fork_o_proj_err_before": round(float(tf_rep.mean_o_proj_err_before), 4),
        "tuning_fork_o_proj_err_after": round(float(tf_rep.mean_o_proj_err_after), 4),
        "fold_kv_rows": stacked_rows,
    }
    _save(receipt)

    del model
    gc.collect()
    torch.cuda.empty_cache()


def _run_qwen3_8b_sweep(device: torch.device, receipt: dict[str, Any]) -> None:
    model_id = "Qwen/Qwen3-8B"
    print(f"\n================ EXP D: LARGER MODEL SWEEP ({model_id}, 2K -> 32K) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = _load_bf16(model_id, device)
    spec = inspect_model(model, block_size=32)
    bpt = spec.num_layers * spec.num_key_value_heads * spec.head_dim * 2 * 2

    section: dict[str, Any] = {
        "model": model_id,
        "geometry": {
            "num_layers": spec.num_layers,
            "num_key_value_heads": spec.num_key_value_heads,
            "head_dim": spec.head_dim,
            "ir_dim_count": spec.ir_dim_count,
        },
        "rows": [],
    }
    receipt["qwen3_8b_32k_sweep"] = section
    _save(receipt)

    passkeys = ["749281", "385194", "612847", "904523"]
    for idx, length in enumerate([2048, 8192, 16384, 32768]):
        pk = passkeys[idx % len(passkeys)]
        ids_cpu, npos, actual_len = _build_passkey_prompt(tok, length, pk, depth_frac=0.22)
        ids = ids_cpu.to(device)

        # Native
        gc.collect()
        torch.cuda.empty_cache()
        try:
            g_nat, pre_nat, dec_nat = _greedy_gen(model, ids, device=device)
            txt_nat = tok.decode(g_nat, skip_special_tokens=True).strip()
            nat_hit = pk in txt_nat
        except Exception as exc:
            txt_nat = f"OOM_OR_ERR:{type(exc).__name__}"
            pre_nat, dec_nat = -1.0, 0.0
            nat_hit = False
        nat_mib = (actual_len + 11) * bpt / (1024.0**2)

        # MonoidFold lossy
        gc.collect()
        torch.cuda.empty_cache()
        with attach_monoid_fold(
            model, sink_tokens=4, exact_window=256, rung="floor", retain_evicted=False, auto_unfold_k=0
        ) as mcache:
            g_mon, pre_mon, dec_mon = _greedy_gen(model, ids, past_key_values=mcache, device=device)
            mstats = mcache.memory_stats()
        txt_mon = tok.decode(g_mon, skip_special_tokens=True).strip()

        # FoldKV reversible
        gc.collect()
        torch.cuda.empty_cache()
        with attach_fold_memory(
            model, sink_tokens=4, window_size=256, block_size=32, k_unfold=8,
            cold_bits=3, index_mode="ivf", rebase_positions=False, offload_cold_to_cpu=True,
        ) as fcache:
            g_fld, pre_fld, dec_fld = _greedy_gen(model, ids, past_key_values=fcache, device=device)
            fstats = fcache.memory_stats()
        txt_fld = tok.decode(g_fld, skip_special_tokens=True).strip()
        whole_mib = float(fstats["hot_total_mib"] + fstats["cold_packed_mib"])

        row = {
            "actual_prompt_tokens": actual_len,
            "needle_pos": npos,
            "passkey": pk,
            "native": {
                "hit": nat_hit,
                "kv_mib": round(nat_mib, 2),
                "prefill_s": round(pre_nat, 2),
                "decode_tok_s": round(dec_nat, 2),
                "preview": txt_nat[:32],
            },
            "monoid_lossy": {
                "hit": pk in txt_mon,
                "n_live_entries": int(mstats["n_live_entries"]),
                "n_live_bins": int(mstats["n_live_bins"]),
                "slot_compression_ratio": round(float(mstats["slot_compression_ratio"]), 2),
                "prefill_s": round(pre_mon, 2),
                "decode_tok_s": round(dec_mon, 2),
                "preview": txt_mon[:32],
            },
            "fold_reversible": {
                "hit": pk in txt_fld,
                "hot_total_mib": round(float(fstats["hot_total_mib"]), 2),
                "radar_index_mib": round(float(fstats["radar_index_mib"]), 2),
                "cold_packed_mib": round(float(fstats["cold_packed_mib"]), 2),
                "whole_cache_mib": round(whole_mib, 2),
                "hot_compression_ratio": round(float(fstats["hot_compression_ratio"]), 2),
                "whole_cache_compression_ratio": round(float(fstats["whole_cache_compression_ratio"]), 2),
                "prefill_s": round(pre_fld, 2),
                "decode_tok_s": round(dec_fld, 2),
                "preview": txt_fld[:32],
            },
        }
        section["rows"].append(row)
        _save(receipt)
        print(
            f"  Qwen3-8B T={actual_len:,}: Nat={'HIT' if row['native']['hit'] else 'MISS'} ({nat_mib:.1f} MiB) | "
            f"Monoid={'HIT' if row['monoid_lossy']['hit'] else 'MISS'} ({row['monoid_lossy']['n_live_entries']} slots, {row['monoid_lossy']['n_live_bins']}b) | "
            f"FoldKV={'HIT' if row['fold_reversible']['hit'] else 'MISS'} "
            f"(hot {row['fold_reversible']['hot_total_mib']:.1f} MiB [{row['fold_reversible']['hot_compression_ratio']:.1f}x], "
            f"whole {whole_mib:.1f} MiB [{row['fold_reversible']['whole_cache_compression_ratio']:.2f}x])",
            flush=True,
        )

    # Experiment E: Full Stacked Compression + Reversible Folding on the SAME live Qwen3-8B
    # (Lohe Anatomy -> Physical GQA Compaction -> SplitUV Q/K Factoring -> Zero-Backprop Tuning Fork -> FoldKV @ 16K & 32K)
    print(f"\n================ EXP E: FULL STACKED COMPRESSION + FOLD-KV ({model_id}) ================", flush=True)
    cal_texts = [DISTRACTORS[i % len(DISTRACTORS)] * 4 for i in range(8)]
    cal_enc = [tok.encode(t, add_special_tokens=True)[:256] for t in cal_texts]
    min_len = min(len(x) for x in cal_enc)
    cal_ids = torch.tensor([x[:min_len] for x in cal_enc], dtype=torch.long)

    params_before = sum(p.numel() for p in model.parameters())
    anat_rep = anatomy.scan(model, cal_ids, block_size=32, batch_size=1, device=device)
    pristine = heal.capture_pristine_targets(model, cal_ids, batch_size=1, device=device)

    compact_layers = list(range(16, 24))
    comp_rep = optimize.fold_kv_groups_mean_bias(
        model, anat_rep, groups_per_layer=1, layers=compact_layers, compact=True
    )
    uv_rep = optimize.apply_split_uv_factoring(model, cut_ratio=0.25, block_size=32)
    tf_rep = heal.heal_closed_form_tuning_fork(model, cal_ids, pristine, batch_size=1, device=device)
    params_after = sum(p.numel() for p in model.parameters())

    stacked_rows: list[dict[str, Any]] = []
    for idx, length in enumerate([16384, 32768]):
        pk = ["518293", "847362"][idx]
        ids_cpu, npos, actual_len = _build_passkey_prompt(tok, length, pk, depth_frac=0.22)
        ids = ids_cpu.to(device)
        gc.collect()
        torch.cuda.empty_cache()
        with attach_fold_memory(
            model, sink_tokens=4, window_size=256, block_size=32, k_unfold=8,
            cold_bits=3, index_mode="ivf", rebase_positions=False, offload_cold_to_cpu=True,
        ) as fcache_s:
            g_s, pre_s, dec_s = _greedy_gen(model, ids, past_key_values=fcache_s, device=device)
            fstats_s = fcache_s.memory_stats()
        txt_s = tok.decode(g_s, skip_special_tokens=True).strip()
        whole_s = float(fstats_s["hot_total_mib"] + fstats_s["cold_packed_mib"])
        stacked_rows.append({
            "actual_prompt_tokens": actual_len,
            "needle_pos": npos,
            "passkey": pk,
            "hit": pk in txt_s,
            "preview": txt_s[:32],
            "hot_total_mib": round(float(fstats_s["hot_total_mib"]), 2),
            "whole_cache_mib": round(whole_s, 2),
            "hot_compression_ratio": round(float(fstats_s["hot_compression_ratio"]), 2),
            "whole_cache_compression_ratio": round(float(fstats_s["whole_cache_compression_ratio"]), 2),
            "prefill_s": round(pre_s, 2),
            "decode_tok_s": round(dec_s, 2),
        })
        print(
            f"  STACKED Qwen3-8B T={actual_len:,}: hit={pk in txt_s} | "
            f"hot={fstats_s['hot_total_mib']:.1f} MiB ({fstats_s['hot_compression_ratio']:.1f}x) | "
            f"whole={whole_s:.1f} MiB ({fstats_s['whole_cache_compression_ratio']:.2f}x)",
            flush=True,
        )

    receipt["qwen3_8b_full_stacked_compression_plus_fold"] = {
        "model": model_id,
        "params_before": params_before,
        "params_after": params_after,
        "param_reduction_pct": round(100.0 * (1.0 - params_after / params_before), 2),
        "gqa_compact_layers": compact_layers,
        "gqa_kv_head_reduction_frac": round(float(comp_rep.kv_head_reduction_frac), 4),
        "split_uv_qk_reduction_frac": round(float(uv_rep.actual_reduction_frac), 4),
        "tuning_fork_o_proj_err_before": round(float(tf_rep.mean_o_proj_err_before), 4),
        "tuning_fork_o_proj_err_after": round(float(tf_rep.mean_o_proj_err_after), 4),
        "fold_kv_rows": stacked_rows,
    }
    _save(receipt)

    del model
    gc.collect()
    torch.cuda.empty_cache()


def main() -> int:
    device = torch.device("cuda")
    t0 = time.perf_counter()
    receipt: dict[str, Any] = {
        "benchmark": "coherence_llm_larger_and_ood_gpu",
        "gpu": torch.cuda.get_device_name(0),
        "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    _save(receipt)
    _run_llama3_ood_rescue(device, receipt)
    _run_qwen3_8b_sweep(device, receipt)
    receipt["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    _save(receipt)
    print(f"\nALL COHERENCE-LLM LARGER + OOD BENCHMARKS COMPLETE in {receipt['total_elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
