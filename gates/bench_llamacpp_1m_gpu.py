"""Compiled CUDA benchmark for project-89/llama.cpp-fold up to 1,048,576 (1M) tokens.

Executes inside a CUDA GPU environment (e.g., NVIDIA RTX PRO 6000 Blackwell G4 95 GiB):
  1. Unpacks /content/llama_cpp_fold.tar.gz and builds with -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=ON.
  2. Runs ctest -R "test-fold" (test-fold-state + test-fold-runtime-hazards) and logs results.
  3. Downloads ggml-org/gemma-4-26B-A4B-it-GGUF (gemma-4-26B-A4B-it-Q4_0.gguf, 13.61 GiB).
  4. Sweeps streaming flat-inference throughput & GPU VRAM / host RSS across
     T = 2,048 -> 16,384 -> 65,536 -> 262,144 -> 524,288 -> 1,048,576 (1M) tokens
     for --fold-kv vs stock llama.cpp (up to stock VRAM/latency limit).
  5. Sweeps buried-needle recall (--needle --fold-kv --fold-unfold vs --fold-kv lossy)
     across 16,384 -> 65,536 -> 131,072 -> 262,144 -> 524,288 -> 1,048,576 (memory-gated).

Saves incremental JSON after every milestone to /content/llamacpp_fold_1m_gpu.json.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


OUT_JSON = Path("/content/llamacpp_fold_1m_gpu.json")
SRC_DIR = Path("/content/llama-cpp-fold")
BUILD_DIR = SRC_DIR / "build"
HAYSTACK_TXT = Path("/content/haystack_1m.txt")


def _save(receipt: dict[str, Any]) -> None:
    OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n")


def _get_gpu_info() -> dict[str, Any]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    parts = [p.strip() for p in out.split(",")]
    mem_avail_gb = 0.0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            mem_avail_gb = int(line.split()[1]) / (1024.0**2)
            break
    return {
        "gpu_name": parts[0],
        "gpu_vram_mib": float(parts[1]),
        "driver_version": parts[2] if len(parts) > 2 else "",
        "host_ram_gib": round(mem_avail_gb, 1),
    }


def _run_with_vram_monitor(cmd: list[str], *, timeout_s: int = 1800) -> dict[str, Any]:
    """Run subprocess while polling nvidia-smi for peak GPU VRAM usage."""
    peak_vram_mib = 0.0
    stop_evt = threading.Event()

    def _poll() -> None:
        nonlocal peak_vram_mib
        while not stop_evt.is_set():
            try:
                val = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=5,
                ).strip().splitlines()[0]
                peak_vram_mib = max(peak_vram_mib, float(val))
            except Exception:
                pass
            stop_evt.wait(0.5)

    t0 = time.perf_counter()
    mon = threading.Thread(target=_poll, daemon=True)
    mon.start()
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
        )
        rc = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as exc:
        rc = -9
        stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
    finally:
        stop_evt.set()
        mon.join(timeout=2.0)

    elapsed_s = time.perf_counter() - t0
    return {
        "returncode": rc,
        "elapsed_s": round(elapsed_s, 2),
        "peak_gpu_vram_mib": round(peak_vram_mib, 1),
        "stdout": stdout,
        "stderr_tail": "\n".join(stderr.splitlines()[-25:]),
    }


def _generate_haystack(path: Path, target_chars: int = 6_800_000) -> None:
    """Create a varied, deterministic >1.2M-token English archival corpus on disk."""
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
    path.write_text("".join(lines))
    print(f"Generated haystack {path} ({path.stat().st_size / (1024**2):.2f} MiB, {idx} lines)", flush=True)


def _parse_throughput(stdout: str, stderr_tail: str) -> dict[str, Any]:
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
    m_bins = re.findall(r"bins = (\d+) \(folded = (\d+), popcount ok:(\d)\)", stderr_tail)
    if m_bins:
        b, f, ok = m_bins[-1]
        res["final_bins"] = int(b)
        res["folded_tokens"] = int(f)
        res["popcount_ok"] = bool(int(ok))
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


def main() -> int:
    t_all = time.perf_counter()
    hw = _get_gpu_info()
    print(f"HW: {hw}", flush=True)

    receipt: dict[str, Any] = {
        "benchmark": "llamacpp_fold_1m_cuda",
        "hardware": hw,
        "model_repo": "ggml-org/gemma-4-26B-A4B-it-GGUF",
        "model_file": "gemma-4-26B-A4B-it-Q4_0.gguf",
        "ctest": {},
        "throughput_sweep": [],
        "needle_sweep": [],
    }
    _save(receipt)

    # 1. Unpack & build llama.cpp-fold with CUDA + tests
    if not (BUILD_DIR / "bin" / "llama-fold-bench").exists():
        if SRC_DIR.exists():
            shutil.rmtree(SRC_DIR)
        SRC_DIR.mkdir(parents=True)
        subprocess.check_call(["tar", "-xzf", "/content/llama_cpp_fold.tar.gz", "-C", str(SRC_DIR)])
        print("Configuring CMake (-DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=ON)...", flush=True)
        cmake_cmd = [
            "cmake",
            "-B",
            str(BUILD_DIR),
            "-S",
            str(SRC_DIR),
            "-DGGML_CUDA=ON",
            "-DLLAMA_BUILD_TESTS=ON",
            "-DCMAKE_CUDA_ARCHITECTURES=native",
            "-DLLAMA_CURL=OFF",
        ]
        if shutil.which("ninja"):
            cmake_cmd.extend(["-G", "Ninja"])
        subprocess.check_call(cmake_cmd)
        print("Building llama-fold-bench, test-fold-state, test-fold-runtime-hazards...", flush=True)
        n_jobs = str(max(1, min(os.cpu_count() or 8, 16)))
        subprocess.check_call(
            [
                "cmake",
                "--build",
                str(BUILD_DIR),
                "--config",
                "Release",
                "-j",
                n_jobs,
                "--target",
                "llama-fold-bench",
                "test-fold-state",
                "test-fold-runtime-hazards",
            ]
        )

    # 2. Run C++ Fold-KV unit & hazard regression tests
    print("Running ctest -R 'test-fold'...", flush=True)
    ct = subprocess.run(
        ["ctest", "--test-dir", str(BUILD_DIR), "-R", "test-fold", "--output-on-failure"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(ct.stdout, flush=True)
    receipt["ctest"] = {"returncode": ct.returncode, "output": ct.stdout}
    _save(receipt)
    if ct.returncode != 0:
        print("ERROR: ctest failed!", flush=True)
        return 1

    # 3. Download Gemma 4 26B-A4B Q4_0 GGUF
    from huggingface_hub import hf_hub_download

    print("Downloading ggml-org/gemma-4-26B-A4B-it-GGUF (gemma-4-26B-A4B-it-Q4_0.gguf)...", flush=True)
    model_path = hf_hub_download(
        repo_id="ggml-org/gemma-4-26B-A4B-it-GGUF",
        filename="gemma-4-26B-A4B-it-Q4_0.gguf",
    )
    print(f"Model ready: {model_path}", flush=True)

    _generate_haystack(HAYSTACK_TXT)
    bench_bin = str(BUILD_DIR / "bin" / "llama-fold-bench")

    # 4. Experiment A: Streaming Flat-Inference Sweep up to 1,048,576 (1M!) tokens
    # Compare Stock llama.cpp (where feasible) vs --fold-kv (W=256, -b 2048, -n 256)
    stock_lengths = [2048, 16384, 65536, 131072, 262144]
    fold_lengths = [2048, 16384, 65536, 262144, 524288, 1048576]

    for length in fold_lengths:
        n_ctx = length + 4096
        print(f"\n=== [FOLD-KV] Streaming T={length:,} (n_ctx={n_ctx:,}, -b 2048, -n 256) ===", flush=True)
        cmd = [
            bench_bin,
            "-m",
            model_path,
            "-f",
            str(HAYSTACK_TXT),
            "--prefill",
            str(length),
            "-b",
            "2048",
            "-n",
            "256",
            "-c",
            str(n_ctx),
            "--fold-kv",
            "--fold-exact-window",
            "256",
        ]
        run_res = _run_with_vram_monitor(cmd, timeout_s=1800)
        parsed = _parse_throughput(run_res["stdout"], run_res["stderr_tail"])
        entry = {
            "arm": "fold_kv",
            "length": length,
            "returncode": run_res["returncode"],
            "elapsed_s": run_res["elapsed_s"],
            "peak_gpu_vram_mib": run_res["peak_gpu_vram_mib"],
            **parsed,
        }
        if run_res["returncode"] != 0:
            entry["stderr_tail"] = run_res["stderr_tail"]
        receipt["throughput_sweep"].append(entry)
        _save(receipt)
        print(f"  FOLD-KV T={length:,}: {entry}", flush=True)

        if length in stock_lengths:
            print(f"=== [STOCK] Streaming T={length:,} (n_ctx={n_ctx:,}, -b 2048, -n 256) ===", flush=True)
            cmd_stock = [
                bench_bin,
                "-m",
                model_path,
                "-f",
                str(HAYSTACK_TXT),
                "--prefill",
                str(length),
                "-b",
                "2048",
                "-n",
                "256",
                "-c",
                str(n_ctx),
            ]
            s_res = _run_with_vram_monitor(cmd_stock, timeout_s=900)
            s_parsed = _parse_throughput(s_res["stdout"], s_res["stderr_tail"])
            s_entry = {
                "arm": "stock",
                "length": length,
                "returncode": s_res["returncode"],
                "elapsed_s": s_res["elapsed_s"],
                "peak_gpu_vram_mib": s_res["peak_gpu_vram_mib"],
                **s_parsed,
            }
            if s_res["returncode"] != 0:
                s_entry["stderr_tail"] = s_res["stderr_tail"]
            receipt["throughput_sweep"].append(s_entry)
            _save(receipt)
            print(f"  STOCK   T={length:,}: {s_entry}", flush=True)

    # 5. Experiment B: Buried-Needle Recall (--needle, lossy fold vs reversible unfold)
    # Gate larger distances on available host RAM (~45 KiB/tok host retention + cosine index)
    host_ram_gib = hw["host_ram_gib"]
    needle_dists = [16384, 65536, 131072, 262144]
    if host_ram_gib >= 60.0:
        needle_dists.append(524288)
    if host_ram_gib >= 100.0:
        needle_dists.append(1048576)

    for dist in needle_dists:
        for arm_name, extra in [
            ("fold_lossy", ["--fold-kv", "--fold-exact-window", "256"]),
            (
                "fold_unfold",
                [
                    "--fold-kv",
                    "--fold-exact-window",
                    "256",
                    "--fold-unfold",
                    "--fold-unfold-tau",
                    "0.35",
                    "--fold-unfold-span",
                    "24",
                ],
            ),
        ]:
            print(f"\n=== [NEEDLE {arm_name}] dist={dist:,} (-b 2048) ===", flush=True)
            cmd = [
                bench_bin,
                "-m",
                model_path,
                "-f",
                str(HAYSTACK_TXT),
                "--needle",
                "--needle-dist",
                str(dist),
                "--needle-pre",
                "256",
                "--needle-decode",
                "16",
                "-b",
                "2048",
                *extra,
            ]
            n_res = _run_with_vram_monitor(cmd, timeout_s=1800)
            n_parsed = _parse_needle(n_res["stdout"])
            n_entry = {
                "arm_label": arm_name,
                "dist": dist,
                "returncode": n_res["returncode"],
                "elapsed_s": n_res["elapsed_s"],
                "peak_gpu_vram_mib": n_res["peak_gpu_vram_mib"],
                **n_parsed,
            }
            if n_res["returncode"] != 0 or not n_parsed.get("parsed"):
                n_entry["stderr_tail"] = n_res["stderr_tail"]
                n_entry["stdout_tail"] = "\n".join(n_res["stdout"].splitlines()[-10:])
            receipt["needle_sweep"].append(n_entry)
            _save(receipt)
            print(f"  NEEDLE {arm_name} dist={dist:,}: {n_entry}", flush=True)

    receipt["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    _save(receipt)
    print(f"\nALL LLAMA.CPP-FOLD 1M BENCHMARKS COMPLETE in {receipt['total_elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
