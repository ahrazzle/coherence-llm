"""Stress Test #1: Real PG-19 Book Perplexity (NLL/PPL) & Non-Collapse Audit up to 1,048,576 (1M) Tokens.

Closes the #1 critique against flat-inference throughput claims:
  - Evaluates exact teacher-forced cross-entropy (NLL, PPL, top-1 accuracy, finite-logits count)
    over 256 held-out continuation tokens of real PG-19 books right after T = 2K, 16K, 64K,
    262K (Gemma 4 native horizon), 524K (2x native), and 1,048,576 (4x native, 1M) tokens.
  - Compares Stock llama.cpp (2K, 16K, 64K) vs --fold-kv (2K -> 1M) on identical PG-19 books.
  - Also runs 64-token greedy continuation after each fold milestone logging distinct-4gram ratio,
    nonfinite count, and verbatim text preview so collapse/repetition cannot hide behind tok/s.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import time
from pathlib import Path
from typing import Any


def _hw_summary() -> dict[str, Any]:
    info: dict[str, Any] = {"os": platform.system(), "arch": platform.machine()}
    if platform.system() == "Darwin":
        try:
            info["chip"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            mem_b = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
            info["unified_ram_gib"] = round(mem_b / (1024.0**3), 1)
        except Exception:
            pass
    return info


def _run(cmd: list[str], timeout_s: int) -> tuple[int, float, str, str]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_s)
        return proc.returncode, round(time.perf_counter() - t0, 2), proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        err = exc.stderr if isinstance(exc.stderr, str) else ""
        return -9, round(time.perf_counter() - t0, 2), out, err


def _parse_tf(stdout: str, stderr: str) -> dict[str, Any]:
    res: dict[str, Any] = {}
    m_pre = re.search(r"prefill (\d+) tokens in ([0-9.]+) s \(([0-9.]+) t/s\)", stdout)
    if m_pre:
        res["prefill_tokens"] = int(m_pre.group(1))
        res["prefill_s"] = float(m_pre.group(2))
        res["prefill_tps"] = float(m_pre.group(3))
    m_tf = re.search(
        r'teacher-forced (\d+) steps done nll=([0-9.]+) ppl=([0-9.eE+\-]+) top1=([0-9.]+) finite=(\d+)/(\d+) post_tps=([0-9.]+) distinct4=([0-9.]+) nonfinite=(\d+) peak_rss_mib=([0-9.\-]+) preview="(.*)"',
        stdout,
    )
    if m_tf:
        res["tf_steps"] = int(m_tf.group(1))
        res["tf_nll"] = float(m_tf.group(2))
        res["tf_ppl"] = float(m_tf.group(3))
        res["tf_top1"] = float(m_tf.group(4))
        res["tf_finite"] = f"{m_tf.group(5)}/{m_tf.group(6)}"
        res["post_decode_tps"] = float(m_tf.group(7))
        res["distinct4"] = float(m_tf.group(8))
        res["nonfinite"] = int(m_tf.group(9))
        res["peak_rss_mib"] = float(m_tf.group(10))
        res["preview"] = m_tf.group(11)
    m_bins = re.findall(r"bins = (\d+) \(folded = (\d+), popcount ok:(\d)\)", stderr)
    if m_bins:
        b, f, ok = m_bins[-1]
        res["final_bins"] = int(b)
        res["folded_tokens"] = int(f)
        res["popcount_ok"] = bool(int(ok))
    return res


def _parse_decode(stdout: str) -> dict[str, Any]:
    res: dict[str, Any] = {}
    m_dec = re.search(
        r'decode (\d+) tokens @ ctx (\d+)\.\.(\d+): ([0-9.]+) s \(([0-9.]+) t/s\) peak_rss_mib=([0-9.\-]+) distinct4=([0-9.]+) nonfinite=(\d+) preview="(.*)"',
        stdout,
    )
    if m_dec:
        res["decode_tokens"] = int(m_dec.group(1))
        res["decode_tps"] = float(m_dec.group(5))
        res["peak_rss_mib"] = float(m_dec.group(6))
        res["distinct4"] = float(m_dec.group(7))
        res["nonfinite"] = int(m_dec.group(8))
        res["preview"] = m_dec.group(9)
    return res


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PG-19 Real-Book Perplexity & Non-Collapse Audit up to 1M Tokens")
    p.add_argument("--bench-bin", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--model-label", default="ggml-org/gemma-4-26B-A4B-it-GGUF (Q4_0)")
    p.add_argument("--corpus", required=True, help="Path to real PG-19 validation text file (>1.2M tokens)")
    p.add_argument("--lengths", default="2048,16384,65536,262144,524288,1048576")
    p.add_argument("--stock-lengths", default="2048,16384,65536")
    p.add_argument("--tf-steps", type=int, default=256)
    p.add_argument("--greedy-lengths", default="")
    p.add_argument("--greedy-tokens", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--exact-window", type=int, default=256)
    p.add_argument("--timeout-s", type=int, default=3600)
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    stock_lengths = {int(x) for x in args.stock_lengths.split(",") if x.strip()}
    greedy_lengths = {int(x) for x in args.greedy_lengths.split(",") if x.strip()}

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    receipt: dict[str, Any] = {
        "benchmark": "llamacpp_fold_pg19_ppl_noncollapse_1m",
        "hardware": _hw_summary(),
        "model": args.model_label,
        "native_n_ctx_train": 262144,
        "corpus": "PG-19 validation books (real full-length English novels)",
        "config": {
            "exact_window": args.exact_window,
            "batch_size": args.batch_size,
            "tf_steps": args.tf_steps,
            "greedy_tokens": args.greedy_tokens,
        },
        "ppl_sweep": [],
        "greedy_coherence_sweep": [],
    }
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")

    for length in lengths:
        n_ctx = length + args.tf_steps + 4096
        print(f"\n=== [FOLD-KV PG-19 PPL] T={length:,} (tf={args.tf_steps}, -b {args.batch_size}) ===", flush=True)
        cmd = [
            args.bench_bin,
            "-m", args.model,
            "-f", args.corpus,
            "--prefill", str(length),
            "--tf", str(args.tf_steps),
            "-b", str(args.batch_size),
            "-c", str(n_ctx),
            "--fold-kv",
            "--fold-exact-window", str(args.exact_window),
        ]
        rc, el, out, err = _run(cmd, args.timeout_s)
        parsed = _parse_tf(out, err)
        entry = {"arm": "fold_kv", "length": length, "multiple_of_native_256k": round(length / 262144.0, 3), "returncode": rc, "elapsed_s": el, **parsed}
        if rc != 0:
            entry["error_tail"] = "\n".join(err.splitlines()[-10:])
        receipt["ppl_sweep"].append(entry)
        out_path.write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"  FOLD-KV PPL T={length:,}: {entry}", flush=True)

        if length in stock_lengths:
            print(f"=== [STOCK   PG-19 PPL] T={length:,} (tf={args.tf_steps}, -b {args.batch_size}) ===", flush=True)
            cmd_s = [
                args.bench_bin,
                "-m", args.model,
                "-f", args.corpus,
                "--prefill", str(length),
                "--tf", str(args.tf_steps),
                "-b", str(args.batch_size),
                "-c", str(n_ctx),
            ]
            rc_s, el_s, out_s, err_s = _run(cmd_s, args.timeout_s)
            parsed_s = _parse_tf(out_s, err_s)
            entry_s = {"arm": "stock", "length": length, "multiple_of_native_256k": round(length / 262144.0, 3), "returncode": rc_s, "elapsed_s": el_s, **parsed_s}
            if rc_s != 0:
                entry_s["error_tail"] = "\n".join(err_s.splitlines()[-10:])
            receipt["ppl_sweep"].append(entry_s)
            out_path.write_text(json.dumps(receipt, indent=2) + "\n")
            print(f"  STOCK   PPL T={length:,}: {entry_s}", flush=True)

    # Greedy generation previews & distinct-4gram repetition audit at key horizons
    for length in sorted(greedy_lengths):
        n_ctx = length + args.greedy_tokens + 4096
        print(f"\n=== [FOLD-KV GREEDY TEXT] T={length:,} (-n {args.greedy_tokens}) ===", flush=True)
        cmd_g = [
            args.bench_bin,
            "-m", args.model,
            "-f", args.corpus,
            "--prefill", str(length),
            "-n", str(args.greedy_tokens),
            "-b", str(args.batch_size),
            "-c", str(n_ctx),
            "--fold-kv",
            "--fold-exact-window", str(args.exact_window),
        ]
        rc_g, el_g, out_g, err_g = _run(cmd_g, args.timeout_s)
        parsed_g = _parse_decode(out_g)
        entry_g = {"arm": "fold_kv", "length": length, "returncode": rc_g, "elapsed_s": el_g, **parsed_g}
        if rc_g != 0:
            entry_g["error_tail"] = "\n".join(err_g.splitlines()[-10:])
        receipt["greedy_coherence_sweep"].append(entry_g)
        out_path.write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"  FOLD-KV GREEDY T={length:,}: {entry_g}", flush=True)

    receipt["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nPG-19 NON-COLLAPSE AUDIT COMPLETE in {receipt['total_elapsed_s']}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
