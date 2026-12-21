"""Portable AST-verified vocabulary, wording-template, and leakage seal auditor for
Living Coherence Reasoning Suite v1 (pure stdlib).

Verifies strict NFKC case-folded disjointness of CONF_REASONING_V1 (`conf_vocab.json`,
reserved seed 20261224) against:
  1. Live historical source declarations in v1, v2, v3, and Frontier v1 (CONF + DEV).
  2. Live DEV_VOCAB inside current `panel.py`.
  3. Committed portable `historical_exclusions.json` (covering v1, v2, v3, Frontier v1,
     all DEV scripts, demonstrations, and DEV-exposed paraphrase vocabulary).
  4. Internal uniqueness, pairwise cross-pool disjointness, stem/code consistency,
     filler content-word disjointness, zero CONF entity leakage in fillers/notes, and
     paired opposite-instruction wording template symmetry + zero exposed-paraphrase overlap.
"""
from __future__ import annotations

import ast
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

SUITE_DIR = Path(__file__).resolve().parent
ROOT = SUITE_DIR.parent
RESERVED_CONF_SEED = 20261224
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


def _extract_dict_vocab(py_path: Path, var_name: str) -> dict[str, Any] | None:
    if not py_path.exists():
        return None
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    for node in ast.walk(tree):
        val_node = None
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == var_name:
                    val_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == var_name:
            val_node = node.value
        if val_node is not None:
            return dict(ast.literal_eval(val_node))
    return None


def _content_words(text: str, func_words: set[str]) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", _norm(text)) if w not in func_words and len(w) >= 3}


def _absorb_vocab_dict(
    vdict: dict[str, Any],
    func_words: set[str],
    hist_entities: set[str],
    hist_filler_sents: set[str],
    hist_filler_words: set[str],
) -> None:
    for dk, dvals in vdict.items():
        if not isinstance(dvals, list):
            continue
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


def audit_vocabularies() -> dict[str, Any]:
    excl_path = SUITE_DIR / "historical_exclusions.json"
    conf_path = SUITE_DIR / "conf_vocab.json"
    excl = json.loads(excl_path.read_text(encoding="utf-8"))
    conf = json.loads(conf_path.read_text(encoding="utf-8"))

    if int(excl.get("reserved_conf_seed", -1)) != RESERVED_CONF_SEED:
        raise RuntimeError(f"reserved_conf_seed mismatch in {excl_path.name}")
    if int(conf.get("reserved_conf_seed", -1)) != RESERVED_CONF_SEED:
        raise RuntimeError(f"reserved_conf_seed mismatch in {conf_path.name}")
    excl_seeds = {int(s) for s in excl.get("excluded_dev_seeds", [])}
    if RESERVED_CONF_SEED in excl_seeds or (-RESERVED_CONF_SEED) in excl_seeds:
        raise RuntimeError("reserved_conf_seed collides with excluded_dev_seeds")

    func_words = {_norm(w) for w in excl["function_words"]}
    hist_entities = {_norm(x) for x in excl["excluded_entities"]}
    hist_filler_sents = {_norm(x) for x in excl["excluded_filler_sentences"]}
    hist_filler_words = {_norm(x) for x in excl["excluded_filler_content_words"]}
    excl_paraphrase_words = {_norm(x) for x in excl["excluded_paraphrase_words"]}

    # Live re-verification against v1, v2, v3, Frontier v1, and current panel DEV_VOCAB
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

    fv1_cv = ROOT / "living_foldcore_frontier_v1" / "conf_vocab.json"
    if fv1_cv.exists():
        _absorb_vocab_dict(json.loads(fv1_cv.read_text(encoding="utf-8")), func_words, hist_entities, hist_filler_sents, hist_filler_words)
    for pv in (ROOT / "living_foldcore_frontier_v1" / "panel.py", SUITE_DIR / "panel.py"):
        dv = _extract_dict_vocab(pv, "DEV_VOCAB")
        if dv is not None:
            _absorb_vocab_dict(dv, func_words, hist_entities, hist_filler_sents, hist_filler_words)
            if pv == SUITE_DIR / "panel.py" and "sealed_wording_templates" in dv:
                dev_wt_strs = {
                    _norm(t)
                    for cd in dv["sealed_wording_templates"].values()
                    for dd in cd.values()
                    for t in dd.values()
                }
                conf_wt_strs = {
                    _norm(t)
                    for cd in conf.get("sealed_wording_templates", {}).values()
                    for dd in cd.values()
                    for t in dd.values()
                }
                if dev_wt_strs & conf_wt_strs:
                    raise RuntimeError(f"DEV vs CONF wording template collision: {sorted(dev_wt_strs & conf_wt_strs)}")

    pool_mins = {
        "cases_projects": 32,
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

    entity_pools = ["cases_projects", "directors", "ports", "audit_code_stems"]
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

    # Audit sealed paired opposite-instruction wording templates!
    swt = conf.get("sealed_wording_templates", {})
    if len(swt) < 2:
        raise RuntimeError("sealed_wording_templates must define at least 2 phrasing families")
    n_templates = 0
    for fam, cdict in swt.items():
        if set(cdict.keys()) != {"clause_0", "clause_1"}:
            raise RuntimeError(f"wording family {fam!r} must define exact keys clause_0 and clause_1")
        for cl, ddict in cdict.items():
            if set(ddict.keys()) != {"approved", "cancelled"}:
                raise RuntimeError(f"wording {fam}/{cl} must define exact keys approved and cancelled")
            t_app = str(ddict["approved"])
            t_can = str(ddict["cancelled"])
            if "{X}" not in t_app or "{X}" not in t_can:
                raise RuntimeError(f"wording {fam}/{cl} missing '{{X}}' placeholder")
            if t_app == t_can:
                raise RuntimeError(f"wording {fam}/{cl} approved and cancelled templates are identical")
            # Exact word-bag symmetry between opposite directions!
            b_app = Counter(re.findall(r"[a-z]+", _norm(t_app.replace("{X}", ""))))
            b_can = Counter(re.findall(r"[a-z]+", _norm(t_can.replace("{X}", ""))))
            if b_app != b_can:
                raise RuntimeError(f"wording {fam}/{cl} asymmetric word bags: {b_app} != {b_can}")
            ov_p = set(b_app.keys()) & excl_paraphrase_words
            if ov_p:
                raise RuntimeError(f"wording {fam}/{cl} collides with DEV-exposed paraphrase words: {sorted(ov_p)}")
            n_templates += 2

    return {
        "reserved_conf_seed": RESERVED_CONF_SEED,
        "historical_entities_excluded": len(hist_entities),
        "historical_filler_words_excluded": len(hist_filler_words),
        "historical_arith_tuples_excluded": len(excl.get("excluded_arith_tuples", [])),
        "excluded_paraphrase_words": sorted(excl_paraphrase_words),
        "conf_pool_sizes": {k: len(conf[k]) for k in pool_mins},
        "conf_prose_fillers": len(prose_fillers),
        "conf_f3_neutral_notes": len(f3_notes),
        "conf_filler_unique_content_words": len(conf_filler_words),
        "sealed_wording_families": sorted(swt.keys()),
        "sealed_wording_templates": n_templates,
    }


if __name__ == "__main__":
    summary = audit_vocabularies()
    print(f"[PASS] audit_vocabularies: {json.dumps(summary, sort_keys=True)}")
