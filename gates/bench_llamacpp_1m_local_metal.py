"""Local Apple Silicon (Metal) / CUDA benchmark for project-89/llama.cpp-fold up to 1M tokens.

Sweeps streaming flat-inference throughput, peak RSS, and binary-counter bin count across
T = 2,048 -> 16,384 -> 65,536 -> 262,144 -> 524,288 -> 1,048,576 (1M) tokens for
--fold-kv vs stock llama.cpp, plus streaming buried-needle recall (--fold-unfold vs lossy).

Zero hardcoded personal paths; pass --bench-bin, --model, and --haystack via CLI.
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


def _generate_haystack(path: Path, target_chars: int = 6_800_000) -> None:
    if path.exists() and path.stat().st_size >= target_chars:
        return
    topics = [
        "maritime tide telemetry along the northern granite breakwater",
        "botanical glasshouse humidity logs across the terraced fern beds",
        "regional freight dispatch bulletins and winter rail ballast reports",
        "acoustic chamber decay measurements on seasoned spruce soundboards",
        "astronomical observatory dome shutter logs and barometric charts",
        "geological core samples retrieved from the basaltic river gorge",
        "hydroelectric turbine governor calibrations during spring snowmelt",
        "cartographic triangulation notes from the alpine survey ridge",
    ]
    lines: list[str] = []
    total = 0
    idx = 0
    while total < target_chars:
        topic = topics[idx % len(topics)]
        sec = (idx // 8) + 1
        line = (
            f"Archive Section {sec:05d}-{idx % 8}: Field ledger entry regarding {topic}. "
            f"Inspectors recorded nominal instrument reading {(idx * 37 + 19) % 997:03d} "
            f"during watch shift {(idx % 4) + 1} with steady weather and clear visibility.\n"
        )
        lines.append(line)
        total += len(line)
        idx += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines))
    print(f"Generated haystack ({path.stat().st_size / (1024**2):.2f} MiB, {idx} lines)", flush=True)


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


def _parse_throughput(stdout: str, stderr: str) -> dict[str, Any]:
    res: dict[str, Any] = {}
    m_pre = re.search(r"prefill (\d+) tokens in ([0-9.]+) s \(([0-9.]+) t/s\)", stdout)
    if m_pre:
        res["prefill_tokens"] = int(m_pre.group(1))
        res["prefill_s"] = float(m_pre.group(2))
        res["prefill_tps"] = float(m_pre.group(3))
    m_dec = re.search(
        r"decode (\d+) tokens @ ctx (\d+)\.\.(\d+): ([0-9.]+) s \(([0-9.]+) t/s\) peak_rss_mib=([0-9.\-]+)",
        stdout,
    )
    if m_dec:
        res["decode_tokens"] = int(m_dec.group(1))
        res["ctx_start"] = int(m_dec.group(2))
        res["ctx_end"] = int(m_dec.group(3))
        res["decode_s"] = float(m_dec.group(4))
        res["decode_tps"] = float(m_dec.group(5))
        res["peak_rss_mib"] = float(m_dec.group(6))
    m_bins = re.findall(r"bins = (\d+) \(folded = (\d+), popcount ok:(\d)\)", stderr)
    if m_bins:
        b, f, ok = m_bins[-1]
        res["final_bins"] = int(b)
        res["folded_tokens"] = int(f)
        res["popcount_ok"] = bool(int(ok))
    m_cells = re.search(r"creating non-SWA \(fold\) KV cache, size = (\d+) cells", stderr)
    if m_cells:
        res["fold_kv_cells"] = int(m_cells.group(1))
    m_stock_cells = re.search(r"creating non-SWA KV cache, size = (\d+) cells", stderr)
    if m_stock_cells:
        res["stock_kv_cells"] = int(m_stock_cells.group(1))
    return res


def _parse_needle(stdout: str) -> dict[str, Any]:
    m = re.search(
        r'NEEDLE dist=(\d+) arm=(\w+): exact=(\d) first=(\d) prefill_s=([0-9.]+) peak_rss_mib=([0-9.\-]+) answer="(.*)"',
        stdout,
        re.S,
    )
    if not m:
        return {"parsed": False}
    return {
        "parsed": True,
        "dist": int(m.group(1)),
        "arm": m.group(2),
        "exact": bool(int(m.group(3))),
        "first": bool(int(m.group(4))),
        "prefill_s": float(m.group(5)),
        "peak_rss_mib": float(m.group(6)),
        "answer_preview": m.group(7).replace("\n", " ")[:64],
    }


def _run(cmd: list[str], timeout_s: int) -> tuple[int, float, str, str]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_s)
        return proc.returncode, round(time.perf_counter() - t0, 2), proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        err = exc.stderr if isinstance(exc.stderr, str) else ""
        return -9, round(time.perf_counter() - t0, 2), out, err


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local 1M-Token llama.cpp-fold Benchmark")
    p.add_argument("--bench-bin", required=True, help="Path to compiled llama-fold-bench binary")
    p.add_argument("--model", required=True, help="Path to Gemma 4 GGUF model file")
    p.add_argument("--model-label", default="ggml-org/gemma-4-26B-A4B-it-GGUF (Q4_0)")
    p.add_argument("--haystack", required=True, help="Path for synthetic >1.2M token haystack text")
    p.add_argument("--lengths", default="2048,16384,65536,262144,524288,1048576")
    p.add_argument("--stock-lengths", default="2048,16384,65536")
    p.add_argument("--needle-dists", default="16384,65536,131072")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--decode-tokens", type=int, default=256)
    p.add_argument("--exact-window", type=int, default=256)
    p.add_argument("--unfold-tau", type=float, default=0.35)
    p.add_argument("--unfold-span", type=int, default=24)
    p.add_argument("--timeout-s", type=int, default=3600)
    p.add_argument("--output", required=True, help="Output JSON receipt path (stored without personal paths)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    haystack = Path(args.haystack)
    _generate_haystack(haystack)

    fold_lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    stock_lengths = {int(x) for x in args.stock_lengths.split(",") if x.strip()}
    needle_dists = [int(x) for x in args.needle_dists.split(",") if x.strip()]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    receipt: dict[str, Any] = {
        "benchmark": "llamacpp_fold_1m_local",
        "hardware": _hw_summary(),
        "model": args.model_label,
        "config": {
            "exact_window": args.exact_window,
            "batch_size": args.batch_size,
            "decode_tokens": args.decode_tokens,
            "unfold_tau": args.unfold_tau,
            "unfold_span": args.unfold_span,
        },
        "throughput_sweep": [],
        "needle_sweep": [],
    }
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")

    for length in fold_lengths:
        n_ctx = length + 4096
        print(f"\n=== [FOLD-KV] T={length:,} (n_ctx={n_ctx:,}, -b {args.batch_size}, -n {args.decode_tokens}) ===", flush=True)
        cmd = [
            args.bench_bin,
            "-m", args.model,
            "-f", str(haystack),
            "--prefill", str(length),
            "-b", str(args.batch_size),
            "-n", str(args.decode_tokens),
            "-c", str(n_ctx),
            "--fold-kv",
            "--fold-exact-window", str(args.exact_window),
        ]
        rc, elapsed_s, out, err = _run(cmd, args.timeout_s)
        parsed = _parse_throughput(out, err)
        entry: dict[str, Any] = {"arm": "fold_kv", "length": length, "returncode": rc, "elapsed_s": elapsed_s, **parsed}
        if rc != 0:
            entry["error_tail"] = "\n".join(err.splitlines()[-10:])
        receipt["throughput_sweep"].append(entry)
        out_path.write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"  FOLD-KV T={length:,}: {entry}", flush=True)

        if length in stock_lengths:
            print(f"=== [STOCK]   T={length:,} (n_ctx={n_ctx:,}, -b {args.batch_size}, -n {args.decode_tokens}) ===", flush=True)
            cmd_s = [
                args.bench_bin,
                "-m", args.model,
                "-f", str(haystack),
                "--prefill", str(length),
                "-b", str(args.batch_size),
                "-n", str(args.decode_tokens),
                "-c", str(n_ctx),
            ]
            rc_s, el_s, out_s, err_s = _run(cmd_s, args.timeout_s)
            parsed_s = _parse_throughput(out_s, err_s)
            entry_s: dict[str, Any] = {"arm": "stock", "length": length, "returncode": rc_s, "elapsed_s": el_s, **parsed_s}
            if rc_s != 0:
                entry_s["error_tail"] = "\n".join(err_s.splitlines()[-10:])
            receipt["throughput_sweep"].append(entry_s)
            out_path.write_text(json.dumps(receipt, indent=2) + "\n")
            print(f"  STOCK   T={length:,}: {entry_s}", flush=True)

    for dist in needle_dists:
        for arm_name, extra in [
            ("fold_lossy", ["--fold-kv", "--fold-exact-window", str(args.exact_window)]),
            (
                "fold_unfold",
                [
                    "--fold-kv",
                    "--fold-exact-window", str(args.exact_window),
                    "--fold-unfold",
                    "--fold-unfold-tau", str(args.unfold_tau),
                    "--fold-unfold-span", str(args.unfold_span),
                ],
            ),
        ]:
            print(f"\n=== [NEEDLE {arm_name}] dist={dist:,} (-b {args.batch_size}) ===", flush=True)
            cmd_n = [
                args.bench_bin,
                "-m", args.model,
                "-f", str(haystack),
                "--needle",
                "--needle-dist", str(dist),
                "--needle-pre", "256",
                "--needle-decode", "16",
                "-b", str(args.batch_size),
                *extra,
            ]
            rc_n, el_n, out_n, err_n = _run(cmd_n, args.timeout_s)
            parsed_n = _parse_needle(out_n)
            entry_n: dict[str, Any] = {"arm_label": arm_name, "dist": dist, "returncode": rc_n, "elapsed_s": el_n, **parsed_n}
            if rc_n != 0 or not parsed_n.get("parsed"):
                entry_n["error_tail"] = "\n".join(err_n.splitlines()[-10:])
            receipt["needle_sweep"].append(entry_n)
            out_path.write_text(json.dumps(receipt, indent=2) + "\n")
            print(f"  NEEDLE {arm_name} dist={dist:,}: {entry_n}", flush=True)

    receipt["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nALL LOCAL 1M BENCHMARKS COMPLETE in {receipt['total_elapsed_s']}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
