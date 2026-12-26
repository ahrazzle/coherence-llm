"""Verification tests for the local radical-honesty Fold-KV demos and committed Apple Silicon receipts."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_PATH = REPO_ROOT / "examples" / "demo_5min_fold_kv.py"
RECEIPT_3B_PATH = REPO_ROOT / "results" / "demo_5min_local_qwen25_3b.json"
RECEIPT_1M_PATH = REPO_ROOT / "results" / "llamacpp_fold_1m_apple_silicon.json"
RECEIPT_7B_PATH = REPO_ROOT / "results" / "full_stack_7b_apple_silicon.json"


def _load_demo_module():
    spec = importlib.util.spec_from_file_location("demo_5min_fold_kv", DEMO_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_demo_5min_dry_run_tiny_passes() -> None:
    mod = _load_demo_module()
    assert mod.main(["--dry-run-tiny"]) == 0


def test_demo_5min_committed_receipt_integrity() -> None:
    assert RECEIPT_3B_PATH.exists(), f"Missing committed local demo receipt: {RECEIPT_3B_PATH}"
    data = json.loads(RECEIPT_3B_PATH.read_text())
    rows = data["rows"]
    assert len(rows) == 3

    bins = []
    for row in rows:
        assert row["native"]["hit"] is True
        assert row["monoid_lossy"]["hit"] is False
        assert row["fold_reversible"]["hit"] is True

        f = row["fold_reversible"]
        assert abs(f["whole_cache_mib"] - (f["hot_total_mib"] + f["cold_packed_mib"])) <= 0.02
        assert f["hot_compression_ratio"] > f["whole_cache_compression_ratio"] > 1.0
        bins.append(row["monoid_lossy"]["n_live_bins"])

    assert bins == [4, 5, 6]


def test_llamacpp_1m_and_full_stack_7b_receipts_integrity() -> None:
    assert RECEIPT_1M_PATH.exists(), f"Missing 1M receipt: {RECEIPT_1M_PATH}"
    d1m = json.loads(RECEIPT_1M_PATH.read_text())
    fold_rows = [r for r in d1m["throughput_sweep"] if r["arm"] == "fold_kv"]
    assert fold_rows[-1]["length"] == 1048576
    assert fold_rows[-1]["returncode"] == 0
    assert fold_rows[-1]["popcount_ok"] is True
    assert fold_rows[-1]["final_bins"] == 12
    assert fold_rows[-1]["fold_kv_cells"] == 3072

    needles = d1m["needle_sweep"]
    lossy = [n for n in needles if n["arm_label"] == "fold_lossy"]
    unfold = [n for n in needles if n["arm_label"] == "fold_unfold"]
    assert len(lossy) == 3 and all(not n["exact"] for n in lossy)
    assert len(unfold) == 3 and all(n["exact"] for n in unfold)
    assert unfold[-1]["dist"] == 131072

    assert RECEIPT_7B_PATH.exists(), f"Missing 7B full-stack receipt: {RECEIPT_7B_PATH}"
    d7 = json.loads(RECEIPT_7B_PATH.read_text())
    assert d7["params_after"] < d7["params_before"]
    assert d7["structural_stack"]["tuning_fork_o_proj_err_after"] < d7["structural_stack"]["tuning_fork_o_proj_err_before"]
    assert d7["living_cache_roundtrip"]["roundtrip_ok"] is True
