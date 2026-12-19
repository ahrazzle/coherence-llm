"""Static pre-lock vocabulary disjointness auditor for Living Attention Suppression v3 (pure stdlib).

AST-parses actual historical source declarations in v1 & v2 repositories and verifies:
  1. Zero case-insensitive Case-name overlap across historical, DEV_V3, and CONF_V3.
  2. Zero duplicate neutral notes, zero duplicate topic headings, and zero shared alphabetic
     words in neutral-note bodies (excluding the fixed 'Note on <topic>:' prefix) across
     historical, DEV_V3, and CONF_V3.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
ROOT = SUITE_DIR.parent


def _extract_literal_assigns(py_path: Path, target_names: set[str]) -> dict[str, list[str]]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    found: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in target_names:
                    val = ast.literal_eval(node.value)
                    found[tgt.id] = list(val)
    return found


def _topic_and_body_words(note: str) -> tuple[str, set[str]]:
    m = re.match(r"^Note on ([^:]+):(.*)$", note.strip())
    if not m:
        raise RuntimeError(f"unexpected neutral note format: {note!r}")
    topic = m.group(1).strip().lower()
    body_words = set(re.findall(r"[a-z]+", m.group(2).lower()))
    return topic, body_words


def audit_vocabularies() -> dict[str, int]:
    v1_ts = ROOT / "living_attention_reasoning" / "test_suite.py"
    v1_pn = ROOT / "living_attention_reasoning" / "panel.py"
    v2_pn = ROOT / "living_attention_reasoning_v2" / "panel.py"
    v2_ts = ROOT / "living_attention_reasoning_v2" / "test_suite.py"
    v3_pn = SUITE_DIR / "panel.py"
    v3_cv = SUITE_DIR / "conf_vocab.json"

    hist_names: set[str] = set()
    hist_notes: list[str] = []

    a1 = _extract_literal_assigns(v1_ts, {"DEV_CASE_NAMES", "DEV_NEUTRAL_NOTES"})
    hist_names |= {x.lower() for x in a1["DEV_CASE_NAMES"]}
    hist_notes.extend(a1["DEV_NEUTRAL_NOTES"])

    a2 = _extract_literal_assigns(v1_pn, {"CONF_CASE_NAMES", "CONF_NEUTRAL_NOTES"})
    hist_names |= {x.lower() for x in a2["CONF_CASE_NAMES"]}
    hist_notes.extend(a2["CONF_NEUTRAL_NOTES"])

    a3 = _extract_literal_assigns(v2_pn, {"CONF_CASE_NAMES", "CONF_NEUTRAL_NOTES"})
    hist_names |= {x.lower() for x in a3["CONF_CASE_NAMES"]}
    hist_notes.extend(a3["CONF_NEUTRAL_NOTES"])

    # Also exclude v2 test_suite.py's erroneous dev_names set so zero ambiguity exists
    a4 = _extract_literal_assigns(v2_ts, {"dev_names", "v1_names"})
    for v in a4.values():
        hist_names |= {x.lower() for x in v}

    v3_dev = _extract_literal_assigns(v3_pn, {"DEV_V3_CASE_NAMES", "DEV_V3_NEUTRAL_NOTES"})
    dev_names = list(v3_dev["DEV_V3_CASE_NAMES"])
    dev_notes = list(v3_dev["DEV_V3_NEUTRAL_NOTES"])

    conf_data = json.loads(v3_cv.read_text(encoding="utf-8"))
    conf_names = list(conf_data["case_names"])
    conf_notes = list(conf_data["neutral_notes"])

    if len(dev_names) != 12 or len(set(x.lower() for x in dev_names)) != 12:
        raise RuntimeError(f"DEV_V3_CASE_NAMES must have 12 distinct names: {dev_names}")
    if len(conf_names) != 12 or len(set(x.lower() for x in conf_names)) != 12:
        raise RuntimeError(f"CONF_V3 case_names must have 12 distinct names: {conf_names}")
    if len(dev_notes) != 8 or len(conf_notes) != 8:
        raise RuntimeError("expected 8 DEV_V3 and 8 CONF_V3 neutral notes")

    dev_nl = {x.lower() for x in dev_names}
    conf_nl = {x.lower() for x in conf_names}
    if not dev_nl.isdisjoint(hist_names):
        raise RuntimeError(f"DEV_V3 names overlap historical: {sorted(dev_nl & hist_names)}")
    if not conf_nl.isdisjoint(hist_names):
        raise RuntimeError(f"CONF_V3 names overlap historical: {sorted(conf_nl & hist_names)}")
    if not dev_nl.isdisjoint(conf_nl):
        raise RuntimeError(f"DEV_V3 names overlap CONF_V3: {sorted(dev_nl & conf_nl)}")

    hist_topics: set[str] = set()
    hist_words: set[str] = set()
    for n in hist_notes:
        t, w = _topic_and_body_words(n)
        hist_topics.add(t)
        hist_words |= w

    dev_topics: set[str] = set()
    dev_words: set[str] = set()
    for n in dev_notes:
        t, w = _topic_and_body_words(n)
        if t in dev_topics:
            raise RuntimeError(f"duplicate DEV_V3 topic: {t}")
        dev_topics.add(t)
        dev_words |= w

    conf_topics: set[str] = set()
    conf_words: set[str] = set()
    for n in conf_notes:
        t, w = _topic_and_body_words(n)
        if t in conf_topics:
            raise RuntimeError(f"duplicate CONF_V3 topic: {t}")
        conf_topics.add(t)
        conf_words |= w

    for label, s_a, s_b in [
        ("DEV_V3 vs hist topics", dev_topics, hist_topics),
        ("CONF_V3 vs hist topics", conf_topics, hist_topics),
        ("DEV_V3 vs CONF_V3 topics", dev_topics, conf_topics),
        ("DEV_V3 vs hist body words", dev_words, hist_words),
        ("CONF_V3 vs hist body words", conf_words, hist_words),
        ("DEV_V3 vs CONF_V3 body words", dev_words, conf_words),
    ]:
        ov = s_a & s_b
        if ov:
            raise RuntimeError(f"vocabulary overlap in {label}: {sorted(ov)}")

    return {
        "historical_names_excluded": len(hist_names),
        "historical_notes_excluded": len(set(hist_notes)),
        "dev_v3_names": len(dev_names),
        "conf_v3_names": len(conf_names),
        "dev_v3_notes": len(dev_notes),
        "conf_v3_notes": len(conf_notes),
    }


if __name__ == "__main__":
    res = audit_vocabularies()
    print(f"[PASS] audit_vocabularies: {json.dumps(res, sort_keys=True)}")
