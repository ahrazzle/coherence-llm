"""Verification tests for the local radical-honesty Fold-KV demo and its committed receipt."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_PATH = REPO_ROOT / "examples" / "demo_5min_fold_kv.py"
RECEIPT_PATH = REPO_ROOT / "results" / "demo_5min_local_qwen25_3b.json"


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
    assert RECEIPT_PATH.exists(), f"Missing committed local demo receipt: {RECEIPT_PATH}"
    data = json.loads(RECEIPT_PATH.read_text())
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
