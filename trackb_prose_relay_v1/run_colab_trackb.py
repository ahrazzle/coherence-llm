"""Colab GPU launcher for Track B (24 worlds x 2 twins = 48 instances, Qwen2.5-0.5B float32)."""
from __future__ import annotations

import os
import subprocess
import sys
import tarfile
from pathlib import Path

work = Path("/content/trackb_work")
work.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/trackb_bundle.tar.gz", "r:gz") as tf:
    tf.extractall(work)

env = os.environ.copy()
env["PYTHONPATH"] = str(work)
cmd = [
    sys.executable, "-m", "trackb_prose_relay_v1.run_trackb",
    "--model-path", "Qwen/Qwen2.5-0.5B-Instruct",
    "--device", "cuda",
    "--dtype", "float32",
    "--n-worlds", "24",
    "--hs-window", "8",
    "--out-dir", "/content/trackb_out",
]
print("Running:", " ".join(cmd), flush=True)
proc = subprocess.run(cmd, cwd=str(work), env=env)
raise SystemExit(proc.returncode)
