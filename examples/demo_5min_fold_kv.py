"""5-Minute Local Real-Model Demo: Radical-Honesty KV Compression & Reversible Unfold.

Compares three arms on the exact same buried-passkey prompts across growing context lengths:
  1. Native Full BF16 KV Cache (exact baseline; linear O(T) GPU memory)
  2. MonoidFoldCache (lossy-only W + O(log T) binary-counter summary, retain_evicted=False)
     -> demonstrates flat O(W + log T) active slots AND proves the Knife-Edge Law live:
        lossy summaries alone cannot recover arbitrary buried passkeys.
  3. FoldKVCache (M7+M8 Reversible Virtual Memory: hot S+W + 4-bit clean IR radar +
     3-bit KIVI cold archive, k_unfold=8)
     -> keeps hot active KV bounded, reports BOTH Hot Active KV and Whole-Cache bytes
        (Hot + Radar + 3-bit Cold Archive) with zero hidden storage, and recovers
        buried passkeys via query-triggered reversible unfold.

Usage:
  python examples/demo_5min_fold_kv.py
  python examples/demo_5min_fold_kv.py --model Qwen/Qwen2.5-3B-Instruct --lengths 1024,2048,4096
  python examples/demo_5min_fold_kv.py --lengths 2048,4096,8192,16384 --output results/demo_gpu.json
  python examples/demo_5min_fold_kv.py --dry-run-tiny   # <2s CPU self-test (no downloads)
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import time
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM

from coherence_llm import attach_fold_memory, attach_monoid_fold
from coherence_llm.model_adapter import inspect_model


DISTRACTOR_PARAGRAPHS = [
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


def _pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _clear_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _build_passkey_prompt(
    tokenizer: Any,
    target_tokens: int,
    passkey: str,
    depth_fraction: float = 0.22,
) -> tuple[torch.Tensor, int, int]:
    """Construct a buried-passkey prompt of approximately ``target_tokens`` tokens."""
    header = (
        "Read the following archival notes carefully. One note contains a secret six-digit "
        "vault passkey. Remember it exactly.\n\n"
    )
    needle = f"\nIMPORTANT ARCHIVE RECORD: The secret vault passkey is {passkey}. Remember {passkey}.\n\n"
    question = (
        "\nBased strictly on the archival notes above, what is the exact six-digit secret "
        "vault passkey? Reply with ONLY the six digits.\nPasskey:"
    )

    header_ids = tokenizer.encode(header, add_special_tokens=True)
    needle_ids = tokenizer.encode(needle, add_special_tokens=False)
    question_ids = tokenizer.encode(question, add_special_tokens=False)

    filler_budget = max(64, target_tokens - len(header_ids) - len(needle_ids) - len(question_ids))
    pre_budget = max(32, int(filler_budget * depth_fraction))
    post_budget = max(32, filler_budget - pre_budget)

    para_tokens = [tokenizer.encode(p + "\n\n", add_special_tokens=False) for p in DISTRACTOR_PARAGRAPHS]

    def _fill(budget: int, start_idx: int) -> tuple[list[int], int]:
        out: list[int] = []
        idx = start_idx
        while len(out) < budget:
            chunk = para_tokens[idx % len(para_tokens)]
            out.extend(chunk)
            idx += 1
        return out[:budget], idx

    pre_ids, next_idx = _fill(pre_budget, 0)
    post_ids, _ = _fill(post_budget, next_idx)

    full_ids = header_ids + pre_ids + needle_ids + post_ids + question_ids
    needle_pos = len(header_ids) + len(pre_ids)
    return torch.tensor([full_ids], dtype=torch.long), needle_pos, len(full_ids)


@torch.inference_mode()
def _greedy_generate(
    model: Any,
    input_ids: torch.Tensor,
    *,
    past_key_values: Any = None,
    max_new_tokens: int = 12,
    prefill_chunk_size: int = 512,
    device: torch.device,
) -> tuple[list[int], float, float]:
    """Deterministic greedy prefill + decode returning (new_token_ids, prefill_s, decode_tok_s)."""
    seq_len = int(input_ids.shape[1])
    _sync_device(device)
    t0 = time.perf_counter()

    logits = None
    kv = past_key_values
    pos = 0
    while pos < seq_len:
        end = min(pos + prefill_chunk_size, seq_len)
        chunk = input_ids[:, pos:end]
        cache_pos = torch.arange(pos, end, device=device, dtype=torch.long)
        out = model(
            input_ids=chunk,
            past_key_values=kv,
            cache_position=cache_pos,
            use_cache=True,
        )
        kv = out.past_key_values
        logits = out.logits[:, -1:, :]
        pos = end

    _sync_device(device)
    t_prefill = time.perf_counter() - t0

    assert logits is not None
    generated: list[int] = []
    next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    generated.append(int(next_tok.item()))

    t_dec0 = time.perf_counter()
    cur_pos = seq_len
    for _ in range(max_new_tokens - 1):
        cache_pos = torch.tensor([cur_pos], device=device, dtype=torch.long)
        out = model(
            input_ids=next_tok,
            past_key_values=kv,
            cache_position=cache_pos,
            use_cache=True,
        )
        kv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(int(next_tok.item()))
        cur_pos += 1
    _sync_device(device)
    t_decode = max(time.perf_counter() - t_dec0, 1e-6)
    decode_tok_s = (max_new_tokens - 1) / t_decode if max_new_tokens > 1 else 0.0
    return generated, t_prefill, decode_tok_s


def _run_length(
    model: Any,
    tokenizer: Any,
    spec: Any,
    *,
    target_len: int,
    passkey: str,
    exact_window: int,
    sink_tokens: int,
    block_size: int,
    k_unfold: int,
    cold_bits: int,
    rebase_positions: bool,
    max_new_tokens: int,
    prefill_chunk_size: int,
    device: torch.device,
) -> dict[str, Any]:
    input_ids_cpu, needle_pos, actual_len = _build_passkey_prompt(tokenizer, target_len, passkey)
    input_ids = input_ids_cpu.to(device)
    native_bytes_per_token = spec.num_layers * spec.num_key_value_heads * spec.head_dim * 2 * 2  # K+V BF16

    # Arm 1: Native Full BF16 KV
    _clear_memory(device)
    nat_ids, nat_prefill_s, nat_dec_tps = _greedy_generate(
        model,
        input_ids,
        past_key_values=None,
        max_new_tokens=max_new_tokens,
        prefill_chunk_size=prefill_chunk_size,
        device=device,
    )
    nat_text = tokenizer.decode(nat_ids, skip_special_tokens=True).strip()
    nat_hit = passkey in nat_text
    nat_kv_mib = (actual_len + max_new_tokens - 1) * native_bytes_per_token / (1024.0**2)

    # Arm 2: MonoidFoldCache (Lossy-only W + O(log T), retain_evicted=False)
    _clear_memory(device)
    with attach_monoid_fold(
        model,
        sink_tokens=sink_tokens,
        exact_window=exact_window,
        rung="floor",
        retain_evicted=False,
        auto_unfold_k=0,
    ) as mcache:
        mon_ids, mon_prefill_s, mon_dec_tps = _greedy_generate(
            model,
            input_ids,
            past_key_values=mcache,
            max_new_tokens=max_new_tokens,
            prefill_chunk_size=prefill_chunk_size,
            device=device,
        )
        mstats = mcache.memory_stats()
    mon_text = tokenizer.decode(mon_ids, skip_special_tokens=True).strip()
    mon_hit = passkey in mon_text
    mon_active_mib = mstats["n_live_entries"] * native_bytes_per_token / (1024.0**2)

    # Arm 3: FoldKVCache (M7+M8 Reversible Virtual Memory + 3-bit KIVI Cold + 4-bit IR Radar)
    _clear_memory(device)
    with attach_fold_memory(
        model,
        sink_tokens=sink_tokens,
        window_size=exact_window,
        block_size=block_size,
        k_unfold=k_unfold,
        cold_bits=cold_bits,
        index_mode="ivf",
        rebase_positions=rebase_positions,
        offload_cold_to_cpu=True,
    ) as fcache:
        fold_ids, fold_prefill_s, fold_dec_tps = _greedy_generate(
            model,
            input_ids,
            past_key_values=fcache,
            max_new_tokens=max_new_tokens,
            prefill_chunk_size=prefill_chunk_size,
            device=device,
        )
        fstats = fcache.memory_stats()
    fold_text = tokenizer.decode(fold_ids, skip_special_tokens=True).strip()
    fold_hit = passkey in fold_text

    unfold_working_mib = min(k_unfold, fstats["archived_blocks_per_layer"]) * block_size * native_bytes_per_token / (1024.0**2)
    whole_mib = fstats["hot_total_mib"] + fstats["cold_packed_mib"]

    return {
        "target_length": target_len,
        "actual_prompt_tokens": actual_len,
        "needle_position": needle_pos,
        "passkey": passkey,
        "native": {
            "hit": nat_hit,
            "output_preview": nat_text[:40],
            "kv_mib": round(nat_kv_mib, 2),
            "prefill_s": round(nat_prefill_s, 2),
            "decode_tok_s": round(nat_dec_tps, 2),
        },
        "monoid_lossy": {
            "hit": mon_hit,
            "output_preview": mon_text[:40],
            "n_live_entries": int(mstats["n_live_entries"]),
            "n_live_bins": int(mstats["n_live_bins"]),
            "active_kv_mib": round(mon_active_mib, 2),
            "slot_compression_ratio": round(float(mstats["slot_compression_ratio"]), 2),
            "prefill_s": round(mon_prefill_s, 2),
            "decode_tok_s": round(mon_dec_tps, 2),
        },
        "fold_reversible": {
            "hit": fold_hit,
            "output_preview": fold_text[:40],
            "archived_blocks_per_layer": int(fstats["archived_blocks_per_layer"]),
            "hot_total_mib": round(float(fstats["hot_total_mib"]), 2),
            "unfold_working_mib": round(unfold_working_mib, 2),
            "radar_index_mib": round(float(fstats["radar_index_mib"]), 2),
            "cold_packed_mib": round(float(fstats["cold_packed_mib"]), 2),
            "whole_cache_mib": round(whole_mib, 2),
            "hot_compression_ratio": round(float(fstats["hot_compression_ratio"]), 2),
            "whole_cache_compression_ratio": round(float(fstats["whole_cache_compression_ratio"]), 2),
            "prefill_s": round(fold_prefill_s, 2),
            "decode_tok_s": round(fold_dec_tps, 2),
        },
    }


def _print_table(rows: list[dict[str, Any]], model_id: str, device: torch.device, exact_window: int, cold_bits: int) -> None:
    print()
    print("=" * 116)
    print(f"  COHERENCE-LLM — RADICAL-HONESTY KV COMPRESSION & REVERSIBLE UNFOLD DEMO")
    print(f"  Model: {model_id} | Device: {device} | Hot Window W={exact_window} | Cold Archive: {cold_bits}-bit KIVI")
    print("=" * 116)
    header = (
        f"{'Prompt T':>8} | {'Native KV':>10} | {'Monoid Lossy (W+logT)':>21} | "
        f"{'FoldKV Hot+Radar':>18} | {'FoldKV Whole (incl Cold)':>24} | {'Passkey (Nat/Lossy/Unfold)':>26}"
    )
    print(header)
    print("-" * 116)
    for r in rows:
        t = r["actual_prompt_tokens"]
        nat_mib = r["native"]["kv_mib"]
        m_ent = r["monoid_lossy"]["n_live_entries"]
        m_bins = r["monoid_lossy"]["n_live_bins"]
        m_rat = r["monoid_lossy"]["slot_compression_ratio"]
        f_hot = r["fold_reversible"]["hot_total_mib"]
        f_hrat = r["fold_reversible"]["hot_compression_ratio"]
        f_whl = r["fold_reversible"]["whole_cache_mib"]
        f_wrat = r["fold_reversible"]["whole_cache_compression_ratio"]
        rec = (
            f"{'HIT' if r['native']['hit'] else 'MISS'} / "
            f"{'HIT' if r['monoid_lossy']['hit'] else 'MISS'} / "
            f"{'HIT' if r['fold_reversible']['hit'] else 'MISS'}"
        )
        print(
            f"{t:>8,d} | {nat_mib:>6.2f} MiB | {m_ent:>4d} slots ({m_bins}b, {m_rat:>5.1f}x) | "
            f"{f_hot:>5.2f} MiB ({f_hrat:>5.1f}x) | {f_whl:>6.2f} MiB ({f_wrat:>5.2f}x whole) | {rec:>26}"
        )
    print("=" * 116)
    print("Honest Accounting Notes:")
    print("  1. Why NOT 'O(1) general KV cache': MonoidFold active slots grow only as W + O(log T), proving flat hot")
    print("     capacity — yet lossy summaries drop arbitrary buried passkeys (Knife-Edge Law: papers/knife_edge/).")
    print("  2. FoldKVCache keeps Hot Active KV bounded on-accelerator while storing a 3-bit KIVI cold shadow")
    print("     (linear O(T) in host RAM, ~3-5x whole-cache compression) and unfolding top-k blocks on demand.")
    print("  3. This Python script is the pure-PyTorch reference implementation. For compiled flat C++/Metal/CUDA")
    print("     decode speed (44.5-46 tok/s flat from 2K -> 524K on Gemma 4 26B hybrid), see project-89/llama.cpp-fold.")
    print("=" * 116)
    print()


def _run_dry_run_tiny() -> int:
    """Fast (<2s) zero-download CPU sanity check verifying all three arms execute cleanly."""
    torch.manual_seed(7)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = LlamaForCausalLM(cfg).eval()
    device = torch.device("cpu")
    input_ids = torch.randint(0, cfg.vocab_size, (1, 160), dtype=torch.long)

    _, _, _ = _greedy_generate(model, input_ids, max_new_tokens=4, prefill_chunk_size=64, device=device)
    with attach_monoid_fold(model, sink_tokens=4, exact_window=32, rung="floor", retain_evicted=False) as mcache:
        _, _, _ = _greedy_generate(model, input_ids, past_key_values=mcache, max_new_tokens=4, prefill_chunk_size=64, device=device)
        mstats = mcache.memory_stats()
    with attach_fold_memory(
        model, sink_tokens=4, window_size=32, block_size=16, k_unfold=2, cold_bits=3, index_mode="ivf"
    ) as fcache:
        _, _, _ = _greedy_generate(model, input_ids, past_key_values=fcache, max_new_tokens=4, prefill_chunk_size=64, device=device)
        fstats = fcache.memory_stats()

    assert mstats["n_live_entries"] < mstats["seq_len"]
    assert fstats["hot_compression_ratio"] > 1.0
    assert fstats["whole_cache_compression_ratio"] > 1.0
    print(
        f"DRY_RUN_OK seq_len={fstats['seq_len']} monoid_live_entries={mstats['n_live_entries']} "
        f"fold_hot_ratio={fstats['hot_compression_ratio']:.2f}x "
        f"fold_whole_ratio={fstats['whole_cache_compression_ratio']:.2f}x"
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5-Minute Local Radical-Honesty Fold-KV Demo")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct", help="HuggingFace CausalLM repo id")
    p.add_argument("--lengths", default="1024,2048,4096", help="Comma-separated target prompt lengths")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--exact-window", type=int, default=256)
    p.add_argument("--sink-tokens", type=int, default=4)
    p.add_argument("--block-size", type=int, default=32)
    p.add_argument("--k-unfold", type=int, default=8)
    p.add_argument("--cold-bits", type=int, default=3)
    p.add_argument("--rebase-positions", action="store_true", help="Enable Gate 17D 64K content-frame re-basing")
    p.add_argument("--max-new-tokens", type=int, default=10)
    p.add_argument("--prefill-chunk-size", type=int, default=512)
    p.add_argument("--output", default="", help="Optional path to save clean JSON receipt")
    p.add_argument("--dry-run-tiny", action="store_true", help="Run <2s tiny synthetic CPU check (no downloads)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run_tiny:
        return _run_dry_run_tiny()

    device = _pick_device(args.device)
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    passkeys = ["749281", "385194", "612847", "904523", "271638", "538912"]

    t_start = time.perf_counter()
    print(f"Loading {args.model} on {device} ({dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tf_major = int(transformers.__version__.split(".")[0])
    dtype_kw = {"dtype": dtype} if tf_major >= 5 else {"torch_dtype": dtype}
    model = AutoModelForCausalLM.from_pretrained(args.model, **dtype_kw).to(device).eval()
    spec = inspect_model(model, block_size=args.block_size)
    print(
        f"Loaded {spec.model_type}: layers={spec.num_layers}, kv_heads={spec.num_key_value_heads}, "
        f"head_dim={spec.head_dim}, IR_dims={spec.ir_dim_count}/{spec.head_dim}",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    for idx, length in enumerate(lengths):
        pk = passkeys[idx % len(passkeys)]
        print(f"Running T~{length} (passkey={pk}) across Native / MonoidFold Lossy / FoldKV Reversible...", flush=True)
        row = _run_length(
            model,
            tokenizer,
            spec,
            target_len=length,
            passkey=pk,
            exact_window=args.exact_window,
            sink_tokens=args.sink_tokens,
            block_size=args.block_size,
            k_unfold=args.k_unfold,
            cold_bits=args.cold_bits,
            rebase_positions=args.rebase_positions,
            max_new_tokens=args.max_new_tokens,
            prefill_chunk_size=args.prefill_chunk_size,
            device=device,
        )
        rows.append(row)
        print(
            f"  done T={row['actual_prompt_tokens']}: "
            f"Nat={'HIT' if row['native']['hit'] else 'MISS'} | "
            f"Monoid={'HIT' if row['monoid_lossy']['hit'] else 'MISS'} ({row['monoid_lossy']['n_live_entries']} slots) | "
            f"FoldKV={'HIT' if row['fold_reversible']['hit'] else 'MISS'} "
            f"(hot {row['fold_reversible']['hot_compression_ratio']:.1f}x, "
            f"whole {row['fold_reversible']['whole_cache_compression_ratio']:.2f}x)",
            flush=True,
        )

    total_s = time.perf_counter() - t_start
    _print_table(rows, args.model, device, args.exact_window, args.cold_bits)
    print(f"Total elapsed wall-clock time: {total_s:.1f}s")

    if args.output:
        receipt = {
            "benchmark": "demo_5min_fold_kv",
            "model": args.model,
            "device": str(device),
            "platform": platform.machine(),
            "dtype": str(dtype),
            "config": {
                "exact_window": args.exact_window,
                "sink_tokens": args.sink_tokens,
                "block_size": args.block_size,
                "k_unfold": args.k_unfold,
                "cold_bits": args.cold_bits,
                "rebase_positions": args.rebase_positions,
                "max_new_tokens": args.max_new_tokens,
            },
            "model_geometry": {
                "model_type": spec.model_type,
                "num_layers": spec.num_layers,
                "num_kv_heads": spec.num_key_value_heads,
                "head_dim": spec.head_dim,
                "ir_dim_count": spec.ir_dim_count,
            },
            "total_elapsed_s": round(total_s, 2),
            "rows": rows,
        }
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"Saved receipt to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
