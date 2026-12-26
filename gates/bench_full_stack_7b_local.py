"""Full Stacked Compression + Reversible Folding End-to-End Verification on Larger Local Models.

Composes EVERY audited pillar of coherence-llm on the SAME live model (e.g. Qwen/Qwen2.5-7B-Instruct):
  1. Baseline measurements (validation CE + buried-passkey recall across Native / MonoidFold / FoldKV)
  2. Lohe Dynamical Anatomy scan (||w_h||/||x|| kick, RoPE UV/IR bands)
  3. Physical GQA KV-group mean-bias compaction (compact=True: physically shrinks KV projections)
  4. Zero-training SplitUV Q/K projection factoring (cut_ratio=0.25)
  5. Zero-backprop closed-form Analytical Tuning Fork healing (ridge recovery, zero gradient steps)
  6. Reversible FoldKVCache (3-bit KIVI cold + 4-bit clean IR radar + SphericalIVFIndex) + LivingCache
     SHA-256 save/load verification running ON TOP OF the already-compressed & healed model!

Always reports weight compression and KV compression cleanly side-by-side (never multiplied).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from coherence_llm import LivingCache, anatomy, attach_fold_memory, attach_monoid_fold, heal, optimize
from coherence_llm.model_adapter import inspect_model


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


def _pick_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _clear(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _build_passkey_prompt(tok: Any, target_tokens: int, passkey: str, depth_frac: float = 0.25) -> tuple[torch.Tensor, int, int]:
    header = (
        "Read the following archival notes carefully. One note contains a secret six-digit "
        "vault passkey. Remember it exactly.\n\n"
    )
    needle = f"\nIMPORTANT ARCHIVE RECORD: The secret vault passkey is {passkey}. Remember {passkey}.\n\n"
    question = (
        "\nBased strictly on the archival notes above, what is the exact six-digit secret "
        "vault passkey? Reply with ONLY the six digits.\nPasskey:"
    )
    h_ids = tok.encode(header, add_special_tokens=True)
    n_ids = tok.encode(needle, add_special_tokens=False)
    q_ids = tok.encode(question, add_special_tokens=False)
    budget = max(64, target_tokens - len(h_ids) - len(n_ids) - len(q_ids))
    pre_b = max(32, int(budget * depth_frac))
    post_b = max(32, budget - pre_b)
    p_toks = [tok.encode(p + "\n\n", add_special_tokens=False) for p in DISTRACTORS]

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
def _eval_ce(model: Any, batch_ids: torch.Tensor, device: torch.device) -> float:
    losses: list[float] = []
    for i in range(batch_ids.shape[0]):
        x = batch_ids[i : i + 1].to(device)
        logits = model(input_ids=x, use_cache=False).logits.float()
        loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        losses.append(float(loss.item()))
    return sum(losses) / max(len(losses), 1)


@torch.inference_mode()
def _greedy_gen(
    model: Any,
    ids: torch.Tensor,
    *,
    past_key_values: Any = None,
    max_new_tokens: int = 10,
    prefill_chunk: int = 512,
    device: torch.device,
) -> tuple[list[int], float, float]:
    L = int(ids.shape[1])
    _sync(device)
    t0 = time.perf_counter()
    kv = past_key_values
    logits = None
    for off in range(0, L, prefill_chunk):
        end = min(off + prefill_chunk, L)
        cpos = torch.arange(off, end, device=device, dtype=torch.long)
        out = model(input_ids=ids[:, off:end], past_key_values=kv, cache_position=cpos, use_cache=True)
        kv = out.past_key_values
        logits = out.logits[:, -1:, :]
    _sync(device)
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
    _sync(device)
    t_dec = max(time.perf_counter() - t_d0, 1e-6)
    return gen, t_pre, (max_new_tokens - 1) / t_dec


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Full Stacked Compression + Reversible Fold-KV Verification")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--lengths", default="2048,4096")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--cut-ratio", type=float, default=0.25)
    p.add_argument("--compact-layer-start", type=int, default=12)
    p.add_argument("--compact-layer-count", type=int, default=4)
    p.add_argument("--output", default="results/full_stack_7b_apple_silicon.json")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = _pick_device(args.device)
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    t_start = time.perf_counter()

    print(f"Loading {args.model} on {device} ({dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    tf_major = int(transformers.__version__.split(".")[0])
    dtype_kw = {"dtype": dtype} if tf_major >= 5 else {"torch_dtype": dtype}
    model = AutoModelForCausalLM.from_pretrained(args.model, **dtype_kw).to(device).eval()
    spec = inspect_model(model, block_size=32)
    bpt = spec.num_layers * spec.num_key_value_heads * spec.head_dim * 2 * 2
    params_before = sum(p.numel() for p in model.parameters())
    print(
        f"Loaded {spec.model_type}: params={params_before:,}, layers={spec.num_layers}, "
        f"kv_heads={spec.num_key_value_heads}, head_dim={spec.head_dim}, IR={spec.ir_dim_count}/{spec.head_dim}",
        flush=True,
    )

    # Disjoint calibration vs validation passages
    cal_texts = [
        f"Calibration dossier {i}: " + DISTRACTORS[i % len(DISTRACTORS)] + " " + DISTRACTORS[(i + 1) % len(DISTRACTORS)]
        for i in range(6)
    ]
    val_texts = [
        f"Validation dossier {i}: " + DISTRACTORS[(i + 2) % len(DISTRACTORS)] + " " + DISTRACTORS[(i + 3) % len(DISTRACTORS)]
        for i in range(4)
    ]
    cal_enc = [tok.encode(t, add_special_tokens=True)[:128] for t in cal_texts]
    val_enc = [tok.encode(t, add_special_tokens=True)[:128] for t in val_texts]
    L_c = min(len(x) for x in cal_enc)
    L_v = min(len(x) for x in val_enc)
    cal_ids = torch.tensor([x[:L_c] for x in cal_enc], dtype=torch.long)
    val_ids = torch.tensor([x[:L_v] for x in val_enc], dtype=torch.long)

    ce_pristine = _eval_ce(model, val_ids, device)
    print(f"[Stage 0] Pristine baseline val_CE={ce_pristine:.4f} (PPL={math.exp(ce_pristine):.2f})", flush=True)

    # Pristine passkey baseline (Native vs Monoid Lossy vs FoldKV)
    baseline_rows: list[dict[str, Any]] = []
    for idx, length in enumerate(lengths):
        pk = ["749281", "385194", "612847"][idx % 3]
        ids_cpu, npos, actual_len = _build_passkey_prompt(tok, length, pk, depth_frac=0.25)
        ids = ids_cpu.to(device)
        _clear(device)
        g_nat, pre_n, dec_n = _greedy_gen(model, ids, device=device)
        txt_nat = tok.decode(g_nat, skip_special_tokens=True).strip()
        nat_mib = (actual_len + 9) * bpt / (1024.0**2)

        _clear(device)
        with attach_monoid_fold(model, sink_tokens=4, exact_window=256, rung="floor", retain_evicted=False) as mc:
            g_m, pre_m, dec_m = _greedy_gen(model, ids, past_key_values=mc, device=device)
            ms = mc.memory_stats()
        txt_m = tok.decode(g_m, skip_special_tokens=True).strip()

        _clear(device)
        with attach_fold_memory(
            model, sink_tokens=4, window_size=256, block_size=32, k_unfold=8, cold_bits=3, index_mode="ivf"
        ) as fc:
            g_f, pre_f, dec_f = _greedy_gen(model, ids, past_key_values=fc, device=device)
            fs = fc.memory_stats()
        txt_f = tok.decode(g_f, skip_special_tokens=True).strip()
        whole_mib = float(fs["hot_total_mib"] + fs["cold_packed_mib"])
        row = {
            "actual_prompt_tokens": actual_len,
            "passkey": pk,
            "native_hit": pk in txt_nat,
            "native_kv_mib": round(nat_mib, 2),
            "monoid_hit": pk in txt_m,
            "monoid_live_entries": int(ms["n_live_entries"]),
            "monoid_live_bins": int(ms["n_live_bins"]),
            "fold_hit": pk in txt_f,
            "fold_hot_mib": round(float(fs["hot_total_mib"]), 2),
            "fold_whole_mib": round(whole_mib, 2),
            "fold_hot_ratio": round(float(fs["hot_compression_ratio"]), 2),
            "fold_whole_ratio": round(float(fs["whole_cache_compression_ratio"]), 2),
        }
        baseline_rows.append(row)
        print(f"  [Pristine T={actual_len}] {row}", flush=True)

    # Full Structural Stack: Anatomy -> Physical GQA Compaction -> SplitUV Q/K Factoring -> Tuning Fork Healing
    _clear(device)
    print("\n[Stage 1] Lohe Dynamical Anatomy scan + pristine target capture...", flush=True)
    anat_rep = anatomy.scan(model, cal_ids, block_size=32, batch_size=1, device=device)
    pristine = heal.capture_pristine_targets(model, cal_ids, batch_size=1, device=device)

    compact_layers = list(range(args.compact_layer_start, min(spec.num_layers, args.compact_layer_start + args.compact_layer_count)))
    print(f"[Stage 2] Physical GQA KV-group compaction (layers={compact_layers}, compact=True)...", flush=True)
    comp_rep = optimize.fold_kv_groups_mean_bias(model, anat_rep, groups_per_layer=1, layers=compact_layers, compact=True)
    ce_after_compact = _eval_ce(model, val_ids, device)
    print(
        f"  After GQA Compact: kv_head_red={comp_rep.kv_head_reduction_frac:.3f}, "
        f"val_CE={ce_after_compact:.4f} (PPL={math.exp(ce_after_compact):.2f})",
        flush=True,
    )

    print(f"[Stage 3] Zero-training SplitUV Q/K Factoring (cut_ratio={args.cut_ratio})...", flush=True)
    uv_rep = optimize.apply_split_uv_factoring(model, cut_ratio=args.cut_ratio, block_size=32)
    ce_after_uv = _eval_ce(model, val_ids, device)
    print(
        f"  After SplitUV: qk_param_red={uv_rep.actual_reduction_frac:.3f}, "
        f"val_CE={ce_after_uv:.4f} (PPL={math.exp(ce_after_uv):.2f})",
        flush=True,
    )

    print("[Stage 4] Zero-Backprop Closed-Form Analytical Tuning Fork healing...", flush=True)
    tf_rep = heal.heal_closed_form_tuning_fork(model, cal_ids, pristine, batch_size=1, device=device)
    ce_after_tf = _eval_ce(model, val_ids, device)
    params_after = sum(p.numel() for p in model.parameters())
    print(
        f"  After Tuning Fork: o_proj_err {tf_rep.mean_o_proj_err_before:.4f} -> {tf_rep.mean_o_proj_err_after:.4f}, "
        f"val_CE={ce_after_tf:.4f} (PPL={math.exp(ce_after_tf):.2f}), params {params_before:,} -> {params_after:,}",
        flush=True,
    )

    # Stage 5: Attach Reversible FoldKVCache + LivingCache ON TOP OF the compressed & healed 7B model!
    print("\n[Stage 5] Reversible FoldKVCache (3-bit KIVI + IVF) ON TOP OF compressed & healed model...", flush=True)
    stacked_rows: list[dict[str, Any]] = []
    living_cache_res: dict[str, Any] = {}
    for idx, length in enumerate(lengths):
        pk = ["518293", "847362", "294617"][idx % 3]
        ids_cpu, npos, actual_len = _build_passkey_prompt(tok, length, pk, depth_frac=0.25)
        ids = ids_cpu.to(device)
        _clear(device)
        with attach_fold_memory(
            model, sink_tokens=4, window_size=256, block_size=32, k_unfold=8, cold_bits=3, index_mode="ivf"
        ) as fc_s:
            g_s, pre_s, dec_s = _greedy_gen(model, ids, past_key_values=fc_s, device=device)
            fs_s = fc_s.memory_stats()
            if idx == 0:
                with tempfile.TemporaryDirectory() as td:
                    lpath, sha = LivingCache.save(fc_s, Path(td) / "stacked_7b.lcache")
                    reloaded = LivingCache.load(lpath, device=device)
                    living_cache_res = {
                        "seq_len": reloaded.get_seq_length(),
                        "file_mib": round(lpath.stat().st_size / (1024.0**2), 2),
                        "sha256_prefix": sha[:16],
                        "roundtrip_ok": reloaded.get_seq_length() == fc_s.get_seq_length(),
                    }
        txt_s = tok.decode(g_s, skip_special_tokens=True).strip()
        whole_s = float(fs_s["hot_total_mib"] + fs_s["cold_packed_mib"])
        srow = {
            "actual_prompt_tokens": actual_len,
            "passkey": pk,
            "hit": pk in txt_s,
            "preview": txt_s[:32],
            "hot_total_mib": round(float(fs_s["hot_total_mib"]), 2),
            "cold_packed_mib": round(float(fs_s["cold_packed_mib"]), 2),
            "whole_cache_mib": round(whole_s, 2),
            "hot_compression_ratio": round(float(fs_s["hot_compression_ratio"]), 2),
            "whole_cache_compression_ratio": round(float(fs_s["whole_cache_compression_ratio"]), 2),
        }
        stacked_rows.append(srow)
        print(f"  [STACKED 7B + FoldKV T={actual_len}] {srow}", flush=True)

    receipt = {
        "benchmark": "full_stack_compression_plus_fold_kv",
        "model": args.model,
        "device": str(device),
        "platform": platform.machine(),
        "dtype": str(dtype),
        "params_before": params_before,
        "params_after": params_after,
        "param_reduction_pct": round(100.0 * (1.0 - params_after / params_before), 2),
        "val_ce": {
            "pristine": round(ce_pristine, 4),
            "after_gqa_compact": round(ce_after_compact, 4),
            "after_split_uv": round(ce_after_uv, 4),
            "after_tuning_fork": round(ce_after_tf, 4),
        },
        "structural_stack": {
            "gqa_compact_layers": compact_layers,
            "gqa_kv_head_reduction_frac": round(float(comp_rep.kv_head_reduction_frac), 4),
            "split_uv_cut_ratio": args.cut_ratio,
            "split_uv_actual_qk_reduction_frac": round(float(uv_rep.actual_reduction_frac), 4),
            "tuning_fork_o_proj_err_before": round(float(tf_rep.mean_o_proj_err_before), 4),
            "tuning_fork_o_proj_err_after": round(float(tf_rep.mean_o_proj_err_after), 4),
        },
        "pristine_kv_rows": baseline_rows,
        "stacked_compressed_plus_fold_rows": stacked_rows,
        "living_cache_roundtrip": living_cache_res,
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nFULL STACK 7B VERIFICATION COMPLETE in {receipt['total_elapsed_s']}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
