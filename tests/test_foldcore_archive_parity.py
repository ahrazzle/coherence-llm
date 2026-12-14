"""Portable, exact fixtures from coherence-compression 34386168c2 without sibling dependencies."""
import hashlib
import json
from pathlib import Path

import numpy as np

from coherence_llm.foldcore_archive import FoldCoreArchive, FoldCoreArchiveConfig


def test_frozen_legacy_bytes_and_selection():
    archive = FoldCoreArchive(FoldCoreArchiveConfig(dim=4, radar_mode="mean_pool"))
    for v in np.eye(4):
        archive.fold_episode_page(np.array([v]), np.array([-v]), content_frame_pos=17)
    _, raw = archive.export_portable_vault(np.eye(4))
    if hashlib.sha256(raw).hexdigest() != "5ca5cdc453ecbe1009efdd113ee1bc389b3ab7b44aa986b21c6d6c127d7bfe61":
        raise AssertionError("legacy PLTVLT01 bytes changed")
    if [p.page_id for p in archive.radar_select_pages(np.eye(4)[1])] != [1]:
        raise AssertionError("legacy radar changed")


def test_mirrored_receipts():
    results = Path(__file__).resolve().parents[1] / "results"
    reference = json.loads((results / "foldcore_parity.json").read_text())
    if len(reference["receipts"]) != 4:
        raise AssertionError("missing historical receipts")
    for name, expected in reference["receipts"].items():
        if hashlib.sha256((results / name).read_bytes()).hexdigest() != expected:
            raise AssertionError(name)
