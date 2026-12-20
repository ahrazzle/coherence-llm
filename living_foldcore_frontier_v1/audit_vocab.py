"""Portable AST-verified vocabulary & leakage seal auditor for Living FoldCore Frontier v1 (pure stdlib).

Verifies all 10 preregistered vocabulary disjointness checks against:
  1. Live historical source declarations in v1, v2, and v3 repositories.
  2. The committed portable `historical_exclusions.json` snapshot (covering v1, v2, v3,
     all development scripts, and demonstration identifiers — zero workstation paths!).
  3. `conf_vocab.json` (`CONF_FRONTIER_V1`) internal uniqueness, pairwise cross-pool
     disjointness, stem/value disjointness, filler content-word disjointness, and zero
     entity leakage inside filler prose.
"""
from __future__ import annotations

import ast
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

SUITE_DIR = Path(__file__).resolve().parent
ROOT = SUITE_DIR.parent
RESERVED_CONF_SEED = 20261223
ASCII_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9\-]{1,23}$")


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s).strip().casefold()


def _extract_literal_lists(py_path: Path, target_names: set[str]) -> dict[str, list[str]]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    found: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in target_names:
                    found[tgt.id] = list(ast.literal_eval(node.value))
    return found


def _content_words(text: str, func_words: set[str]) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", _norm(text)) if w not in func_words and len(w) >= 3}


def audit_vocabularies() -> dict[str, Any]:
    excl_path = SUITE_DIR / "historical_exclusions.json"
    conf_path = SUITE_DIR / "conf_vocab.json"
    excl = json.loads(excl_path.read_text(encoding="utf-8"))
    conf = json.loads(conf_path.read_text(encoding="utf-8"))

    if int(excl.get("reserved_conf_seed", -1)) != RESERVED_CONF_SEED:
        raise RuntimeError(f"reserved_conf_seed mismatch in {excl_path.name}")
    if int(conf.get("reserved_conf_seed", -1)) != RESERVED_CONF_SEED:
        raise RuntimeError(f"reserved_conf_seed mismatch in {conf_path.name}")
    if RESERVED_CONF_SEED in excl.get("excluded_dev_seeds", []) or (-RESERVED_CONF_SEED) in excl.get("excluded_dev_seeds", []):
        raise RuntimeError("reserved_conf_seed collides with excluded_dev_seeds")

    func_words = {_norm(w) for w in excl["function_words"]}
    hist_entities = {_norm(x) for x in excl["excluded_entities"]}
    hist_filler_sents = {_norm(x) for x in excl["excluded_filler_sentences"]}
    hist_filler_words = {_norm(x) for x in excl["excluded_filler_content_words"]}

    # Live re-verification against tracked v1, v2, v3 files in this repository
    live_checks = [
        (ROOT / "living_attention_reasoning" / "panel.py", {"CONF_CASE_NAMES", "CONF_NEUTRAL_NOTES"}),
        (ROOT / "living_attention_reasoning" / "test_suite.py", {"DEV_CASE_NAMES", "DEV_NEUTRAL_NOTES"}),
        (ROOT / "living_attention_reasoning_v2" / "panel.py", {"CONF_CASE_NAMES", "CONF_NEUTRAL_NOTES"}),
        (ROOT / "living_attention_reasoning_v2" / "test_suite.py", {"dev_names", "v1_names"}),
        (ROOT / "living_attention_reasoning_v3" / "panel.py", {"DEV_V3_CASE_NAMES", "DEV_V3_NEUTRAL_NOTES"}),
    ]
    for p, names in live_checks:
        if p.exists():
            parsed = _extract_literal_lists(p, names)
            for k, vals in parsed.items():
                if "NOTE" in k.upper():
                    for n in vals:
                        hist_filler_sents.add(_norm(n))
                        hist_filler_words |= _content_words(n, func_words)
                else:
                    for v in vals:
                        hist_entities.add(_norm(v))
    v3_cv = ROOT / "living_attention_reasoning_v3" / "conf_vocab.json"
    if v3_cv.exists():
        v3d = json.loads(v3_cv.read_text(encoding="utf-8"))
        for v in v3d.get("case_names", []):
            hist_entities.add(_norm(v))
        for n in v3d.get("neutral_notes", []):
            hist_filler_sents.add(_norm(n))
            hist_filler_words |= _content_words(n, func_words)

    # Also live-audit DEV_VOCAB directly from current panel.py so DEV vs CONF collisions are impossible!
    cur_panel = SUITE_DIR / "panel.py"
    if cur_panel.exists():
        ptree = ast.parse(cur_panel.read_text(encoding="utf-8"), filename=str(cur_panel))
        for node in ast.walk(ptree):
            val_node = None
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "DEV_VOCAB":
                        val_node = node.value
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "DEV_VOCAB":
                val_node = node.value
            if val_node is not None:
                dev_vocab = ast.literal_eval(val_node)
                for dk, dvals in dev_vocab.items():
                    if "filler" in dk or "note" in dk:
                        for n in dvals:
                            hist_filler_sents.add(_norm(n))
                            hist_filler_words |= _content_words(n, func_words)
                    else:
                        for v in dvals:
                            nv = _norm(v)
                            hist_entities.add(nv)
                            if "-" in nv:
                                hist_entities.add(nv.split("-", 1)[0])

    # Check required minimum pool sizes & ASCII grammar & internal uniqueness
    pool_mins = {
        "cases_projects": 32,
        "rules_vaults": 32,
        "ledgers": 24,
        "directors": 24,
        "ports": 24,
        "audit_code_stems": 32,
        "audit_codes": 64,
    }
    pool_norms: dict[str, set[str]] = {}
    all_conf_entities: set[str] = set()
    for pname, min_n in pool_mins.items():
        vals = list(conf.get(pname, []))
        if len(vals) < min_n:
            raise RuntimeError(f"pool {pname} has {len(vals)} < {min_n}")
        seen: set[str] = set()
        for v in vals:
            if not ASCII_IDENT_RE.match(v):
                raise RuntimeError(f"pool {pname} invalid ASCII identifier: {v!r}")
            nv = _norm(v)
            if nv in seen:
                raise RuntimeError(f"duplicate in {pname}: {v!r}")
            seen.add(nv)
        pool_norms[pname] = seen

    # Validate audit_codes stems match audit_code_stems cleanly and are distinct from all other pools
    stem_set = pool_norms["audit_code_stems"]
    code_stems_seen: set[str] = set()
    for cv in conf["audit_codes"]:
        if "-" not in cv:
            raise RuntimeError(f"audit_code missing hyphen: {cv!r}")
        st, num = cv.split("-", 1)
        if not num.isdigit():
            raise RuntimeError(f"audit_code suffix not numeric: {cv!r}")
        nst = _norm(st)
        if nst not in stem_set:
            raise RuntimeError(f"audit_code stem {st!r} not in audit_code_stems")
        code_stems_seen.add(nst)
    if code_stems_seen != stem_set:
        raise RuntimeError("not all audit_code_stems are used by audit_codes")

    # Pairwise cross-pool disjointness (audit_codes checked separately against all non-stem pools)
    entity_pools = ["cases_projects", "rules_vaults", "ledgers", "directors", "ports", "audit_code_stems"]
    for i in range(len(entity_pools)):
        for j in range(i + 1, len(entity_pools)):
            a, b = entity_pools[i], entity_pools[j]
            ov = pool_norms[a] & pool_norms[b]
            if ov:
                raise RuntimeError(f"cross-pool overlap between {a} and {b}: {sorted(ov)}")
    for pname in entity_pools + ["audit_codes"]:
        ov = pool_norms[pname] & hist_entities
        if ov:
            raise RuntimeError(f"historical/dev entity collision in {pname}: {sorted(ov)}")
        all_conf_entities |= pool_norms[pname]

    # Check prose fillers & F3 neutral notes!
    prose_fillers = list(conf.get("prose_fillers", []))
    f3_notes = list(conf.get("f3_neutral_notes", []))
    if len(prose_fillers) < 32:
        raise RuntimeError(f"prose_fillers has {len(prose_fillers)} < 32")
    if len(f3_notes) < 12:
        raise RuntimeError(f"f3_neutral_notes has {len(f3_notes)} < 12")

    conf_filler_sents: set[str] = set()
    conf_filler_words: set[str] = set()
    f3_topics: set[str] = set()

    for pf in prose_fillers:
        npf = _norm(pf)
        if npf in conf_filler_sents or npf in hist_filler_sents:
            raise RuntimeError(f"duplicate prose filler: {pf!r}")
        conf_filler_sents.add(npf)
        ws = _content_words(pf, func_words)
        ov_h = ws & hist_filler_words
        if ov_h:
            raise RuntimeError(f"prose_filler overlaps historical filler content words {sorted(ov_h)}: {pf!r}")
        all_alpha = set(re.findall(r"[a-z]+", npf))
        ov_e = all_alpha & all_conf_entities
        if ov_e:
            raise RuntimeError(f"prose_filler leaks CONF entity words {sorted(ov_e)}: {pf!r}")
        conf_filler_words |= ws

    for nn in f3_notes:
        m = re.match(r"^Note on ([^:]+):(.*)$", nn.strip())
        if not m:
            raise RuntimeError(f"f3_neutral_notes invalid format: {nn!r}")
        topic = _norm(m.group(1))
        if topic in f3_topics:
            raise RuntimeError(f"duplicate F3 note topic: {topic!r}")
        f3_topics.add(topic)
        nnn = _norm(nn)
        if nnn in conf_filler_sents or nnn in hist_filler_sents:
            raise RuntimeError(f"duplicate F3 note: {nn!r}")
        conf_filler_sents.add(nnn)
        ws = _content_words(m.group(2), func_words) | _content_words(topic, func_words)
        ov_h = ws & hist_filler_words
        if ov_h:
            raise RuntimeError(f"f3_neutral_note overlaps historical filler content words {sorted(ov_h)}: {nn!r}")
        all_alpha = set(re.findall(r"[a-z]+", nnn))
        ov_e = all_alpha & all_conf_entities
        if ov_e:
            raise RuntimeError(f"f3_neutral_note leaks CONF entity words {sorted(ov_e)}: {nn!r}")

    return {
        "reserved_conf_seed": RESERVED_CONF_SEED,
        "historical_entities_excluded": len(hist_entities),
        "historical_filler_words_excluded": len(hist_filler_words),
        "historical_arith_tuples_excluded": len(excl.get("excluded_arith_tuples", [])),
        "conf_pool_sizes": {k: len(conf[k]) for k in pool_mins},
        "conf_prose_fillers": len(prose_fillers),
        "conf_f3_neutral_notes": len(f3_notes),
        "conf_filler_unique_content_words": len(conf_filler_words),
    }


if __name__ == "__main__":
    summary = audit_vocabularies()
    print(f"[PASS] audit_vocabularies: {json.dumps(summary, sort_keys=True)}")
