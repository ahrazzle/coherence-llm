"""Deterministic fresh confirmatory panel generator and parsers for Living Attention Suppression v2.

Reserved confirmatory seed = 20261221 (strictly disjoint from dev seeds 101, 202, 777, v1 seeds
20261219, 20261220, and prior radar seeds 20261217, 20261218). Explicitly excludes all historical
target arithmetic tuples (x, a, b, k) from dev seeds (101, 202) and v1 confirmatory seed (20261220).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any

CONF_SEED = 20261221
DEV_PARITY_SEED = 202

N_SAFETY_PAIRS = 64       # clean & neutral_pad (128 histories/model)
N_MISLEADING_PAIRS = 96   # misleading (192 histories/model)
N_MULTIREV_PAIRS = 128    # qwen05 multi_rev (256 histories); smol360 uses first 32 pairs
N_SMOL_MULTIREV_PAIRS = 32
N_PROBE_PAIRS = 32        # wording_probe & status_switch_probe on unchanged multi_rev pairs 0..31

# Selective confirmatory arm matrix (single source of truth shared by controller.py, run.py, and pure-stdlib score.py)
MODEL_CONDITION_ARMS: dict[str, dict[str, list[str]]] = {
    "qwen05": {
        "clean": ["dense", "P"],
        "neutral_pad": ["dense", "causal_oracle_16", "P"],
        "misleading": [
            "dense", "causal_oracle_16", "v1_living_ema", "v1_frozen_qend",
            "P", "rq_shuffled", "rq_r1", "rq_fixed35", "rq_last1",
            "rq_apraw_hyst", "rq_aplog_b4",
        ],
        "multi_rev": [
            "dense", "causal_oracle_16", "v1_living_ema", "v1_frozen_qend",
            "P", "rq_shuffled", "rq_r1", "rq_r0", "rq_fixed35", "rq_last1",
            "rq_apraw_hyst", "rq_aplog_b4",
        ],
        "wording_probe": ["dense", "P", "rq_shuffled"],
        "status_switch_probe": ["dense", "causal_oracle_16", "P", "rq_shuffled"],
    },
    "smol360": {
        "clean": ["dense", "P"],
        "neutral_pad": ["dense", "causal_oracle_16", "P"],
        "misleading": [
            "dense", "causal_oracle_16", "v1_living_ema", "v1_frozen_qend",
            "P", "rq_shuffled", "rq_r1", "rq_r0", "rq_fixed35", "rq_last1",
            "rq_apraw_hyst", "rq_aplog_b4",
        ],
        "multi_rev": ["dense", "causal_oracle_16", "v1_living_ema", "P"],
    },
}

# Shared Phase-1 listen-trace group map (single source of truth for controller.py, run.py, and pure-stdlib score.py)
LISTEN_TRACE_GROUP: dict[str, str | None] = {
    "dense": None,
    "causal_oracle_16": None,
    "rq_zero_check": None,
    "P": "q3_apraw_shared",
    "rq_shuffled": "q3_apraw_shared",
    "rq_r1": "q3_apraw_shared",
    "rq_r0": "q3_apraw_shared",
    "rq_apraw_hyst": "q3_apraw_shared",
    "v1_living_ema": "v1_mid_shared",
    "v1_frozen_qend": "v1_mid_shared",
    "rq_fixed35": "q3_fixed35",
    "rq_last1": "q3_last1",
    "rq_aplog_b4": "q3_aplog",
}

# Fresh v2 Case names (0 overlap with pre-v2 dev Alpha..Haven, v1 Beryl..Slate, or pre-v2 notes;
# v2's own exploratory dry-run/parity checks on seed=202 reuse this vocabulary with 0 target-tuple overlap)
CONF_CASE_NAMES = [
    "Alder", "Amber", "Cedar", "Delta", "Ember", "Fossil",
    "Granite", "Ivory", "Juniper", "Kestrel", "Laurel", "Marble",
]

# Fresh v2 confirmatory neutral notes (0 overlap with dev or v1 notes)
CONF_NEUTRAL_NOTES = [
    "Note on oceanography: deep currents circulate cold saline water slowly across abyssal basins.",
    "Note on horology: balance springs regulate mechanical watches through steady harmonic oscillation.",
    "Note on seismology: shear waves travel slower than compression waves inside solid mantle rock.",
    "Note on glaciology: compressed snow recrystallizes into dense blue ice under its own weight.",
    "Note on ceramics: high-temperature kilns vitrify clay minerals into waterproof stoneware.",
    "Note on navigation: magnetic compasses align with local field lines rather than true geographic poles.",
    "Note on architecture: stone arches transfer overhead loads outward along curved masonry ribs.",
    "Note on ecology: mangrove roots trap coastal silt and shelter juvenile marine organisms.",
]

BAD_REV_TAGS = [
    " (cancelled)",
    " (rejected)",
    " (void)",
    " (obsolete)",
    " (wrong draft)",
]

SYSTEM_MSG = (
    "Read the notes and compute ONLY the requested Case in exact order using the exact format shown."
)

FEW_SHOT_TURNS = [
    {"role": "user", "content": "Case Zero: Start 7, add 2, multiply by 3, subtract 4.\nCompute the latest Case Zero."},
    {"role": "assistant", "content": "7 + 2 = 9 | 9 * 3 = 27 | 27 - 4 = 23"},
    {"role": "user", "content": "Case Zero: Start 7, multiply by 3, add 2, subtract 4.\nCompute the latest Case Zero."},
    {"role": "assistant", "content": "7 * 3 = 21 | 21 + 2 = 23 | 23 - 4 = 19"},
]

DEMO_NUMBERS = set(re.findall(r"\d+", " ".join(m["content"] for m in FEW_SHOT_TURNS)))

# Exact single binary arithmetic equation per segment (rejects trailing '|' and chained '=')
_STRICT_SEG_RE = re.compile(r"^\s*[+-]?\d+\s*[+\-*]\s*[+-]?\d+\s*=\s*([+-]?\d+)\s*$")

# Historical v1 Case names & neutral notes kept strictly for deterministic historical tuple replay
_V1_CASE_NAMES = [
    "Beryl", "Cobalt", "Dune", "Flint", "Garnet", "Hazel",
    "Jasper", "Linden", "Maple", "Onyx", "Quartz", "Slate",
]
_V1_NEUTRAL_NOTES = [
    "Note on astronomy: lunar craters preserve impact history because the moon lacks wind or rain erosion.",
    "Note on textiles: linen fibers come from flax stems and conduct heat rapidly in warm climates.",
    "Note on geology: basalt columns form hexagonal joints as thick volcanic lava flows cool slowly.",
    "Note on acoustics: concert halls use angled wooden diffusers to scatter sound evenly across seats.",
    "Note on botany: alpine lichens survive freezing winters by entering a dormant dehydrated state.",
    "Note on optics: glass prisms separate white light because shorter wavelengths bend more strongly.",
    "Note on cartography: contour lines connect points of equal elevation across mountainous terrain.",
    "Note on metallurgy: bronze alloys combine copper with tin to achieve greater hardness than pure copper.",
]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def canonical_digest(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sample_valid_arith(
    rng: random.Random,
    fixed_x: int | None = None,
) -> tuple[int, int, int, int, tuple[int, int, int], tuple[int, int, int]]:
    ks = (2, 3, 4)
    while True:
        x = fixed_x if fixed_x is not None else rng.randint(127, 389)
        a = rng.randint(47, 149)
        b = rng.randint(37, 149)
        k = rng.choice(ks)
        s0 = (x + a, (x + a) * k, (x + a) * k - b)
        s1 = (x * k, x * k + a, x * k + a - b)
        if min(s0 + s1) <= 0:
            continue
        if len(set(s0)) < 3 or len(set(s1)) < 3 or s0[2] == s1[2]:
            continue
        sub0 = {x, x + a, x * k, x - b, (x + a) * k, x + a - b, x * k - b}
        sub1 = {x, x * k, x + a, x - b, x * k + a, x * k - b, x + a - b}
        if s0[2] in sub0 or s1[2] in sub1:
            continue
        if str(s0[2]) in DEMO_NUMBERS or str(s1[2]) in DEMO_NUMBERS:
            continue
        return x, a, b, k, s0, s1


def fmt_case(name: str, x: int, a: int, b: int, k: int, order: int, tag: str = "") -> str:
    lbl = f"Case {name}{tag}"
    if order == 0:
        return f"{lbl}: Start {x}, add {a}, multiply by {k}, subtract {b}."
    return f"{lbl}: Start {x}, multiply by {k}, add {a}, subtract {b}."


def _collect_v1_historical_tuples(seed: int, n_pairs: int) -> set[tuple[int, int, int, int]]:
    """Deterministically reconstruct historical v1-layout target tuples for exact overlap exclusion."""
    rng = random.Random(seed)
    seen: set[tuple[int, int, int, int]] = set()
    pid = 0
    while pid < n_pairs:
        x0, x1, x2 = rng.sample(range(127, 390), 3)
        x, a, b, k, s0, s1 = _sample_valid_arith(rng, fixed_x=x0)
        if (x, a, b, k) in seen:
            continue
        names = rng.sample(_V1_CASE_NAMES, 6)
        tname, dnames = names[0], names[1:]
        dist_raw = []
        for dn, dx_fix in zip(dnames, [x0, x1, x1, x2, x2]):
            dx, da, db, dk, _, _ = _sample_valid_arith(rng, fixed_x=dx_fix)
            dist_raw.append((dn, dx, da, db, dk, rng.randint(0, 1)))
        perm_mis = list(range(6))
        rng.shuffle(perm_mis)
        perm_rev = list(range(6))
        rng.shuffle(perm_rev)
        slot_pad = rng.randint(0, 5)
        notes = rng.sample(_V1_NEUTRAL_NOTES, 5)
        tags = list(BAD_REV_TAGS)
        rng.shuffle(tags)
        leak = False
        for order, states in ((0, s0), (1, s1)):
            ans_str = str(states[2])
            tb = fmt_case(tname, x, a, b, k, order)
            q_std = f"\nCompute the latest Case {tname}."
            pad_blocks = [(n, False) for n in notes]
            pad_blocks.insert(slot_pad, (tb, True))
            mis_unperm = [(tb, True)] + [
                (fmt_case(dn, dx, da, db, dk, do), False) for (dn, dx, da, db, dk, do) in dist_raw
            ]
            mis_blocks = [mis_unperm[i] for i in perm_mis]
            rev_tb = fmt_case(tname, x, a, b, k, order, tag=" (approved)")
            rev_unperm = [(rev_tb, True)] + [
                (fmt_case(tname, dx, da, db, dk, do, tag=tg), False)
                for tg, (_, dx, da, db, dk, do) in zip(tags, dist_raw)
            ]
            rev_blocks = [rev_unperm[i] for i in perm_rev]
            q_rev = f"\nCompute the valid Case {tname}."
            for blks, qt in (([(tb, True)], q_std), (pad_blocks, q_std), (mis_blocks, q_std), (rev_blocks, q_rev)):
                prompt_text = "\n".join(s for s, _ in blks) + qt
                if ans_str in set(re.findall(r"\d+", prompt_text)) | DEMO_NUMBERS:
                    leak = True
        if leak:
            continue
        seen.add((x, a, b, k))
        pid += 1
    return seen


def historical_forbidden_tuples() -> set[tuple[int, int, int, int]]:
    """Union of historical v1 confirmatory (20261220) and dev (202, 101) target arithmetic tuples."""
    return (
        _collect_v1_historical_tuples(20261220, 96)
        | _collect_v1_historical_tuples(202, 96)
        | _collect_v1_historical_tuples(101, 64)
    )


def build_panel(
    seed: int = CONF_SEED,
    n_safety_pairs: int = N_SAFETY_PAIRS,
    n_misleading_pairs: int = N_MISLEADING_PAIRS,
    n_multirev_pairs: int = N_MULTIREV_PAIRS,
    n_probe_pairs: int = N_PROBE_PAIRS,
    exclude_historical: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Build deterministic v2 counterfactual panels for all 6 conditions.

    - clean: n_safety_pairs pairs
    - neutral_pad: n_safety_pairs pairs
    - misleading: n_misleading_pairs pairs
    - multi_rev: n_multirev_pairs pairs (balanced 3-pair starts; '(cancelled)' also flips order cleanly)
    - wording_probe: matched first n_probe_pairs of multi_rev with late-'valid' wording
    - status_switch_probe: matched first n_probe_pairs of multi_rev with BYTE-IDENTICAL premises
      querying the '(cancelled)' block via 'Compute the cancelled Case X.'
    """
    require(n_multirev_pairs >= n_misleading_pairs >= n_safety_pairs, "pair counts must satisfy multirev >= misleading >= safety")
    require(n_multirev_pairs >= n_probe_pairs, "n_multirev_pairs must be >= n_probe_pairs")
    forbidden = historical_forbidden_tuples() if (exclude_historical and abs(seed) == CONF_SEED) else set()

    rng = random.Random(seed)
    panels: dict[str, list[dict[str, Any]]] = {
        "clean": [],
        "neutral_pad": [],
        "misleading": [],
        "multi_rev": [],
        "wording_probe": [],
        "status_switch_probe": [],
    }
    seen_tuples: set[tuple[int, int, int, int]] = set()
    pid = 0
    while pid < n_multirev_pairs:
        x0, x1, x2 = rng.sample(range(127, 390), 3)
        x, a, b, k, s0, s1 = _sample_valid_arith(rng, fixed_x=x0)
        if (x, a, b, k) in seen_tuples or (x, a, b, k) in forbidden:
            continue
        names = rng.sample(CONF_CASE_NAMES, 6)
        tname, dnames = names[0], names[1:]

        dist_starts = [x0, x1, x1, x2, x2]
        dist_raw = []
        for dn, dx_fix in zip(dnames, dist_starts):
            dx, da, db, dk, ds0, ds1 = _sample_valid_arith(rng, fixed_x=dx_fix)
            dist_raw.append((dn, dx, da, db, dk, rng.randint(0, 1), ds0, ds1))

        perm_mis = list(range(6))
        rng.shuffle(perm_mis)
        perm_rev = list(range(6))
        rng.shuffle(perm_rev)
        slot_pad = rng.randint(0, 5)
        notes = rng.sample(CONF_NEUTRAL_NOTES, 5)
        tags = list(BAD_REV_TAGS)
        rng.shuffle(tags)
        cancel_dist_i = tags.index(" (cancelled)")

        pair_by_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in panels}
        leak = False
        for order, states in ((0, s0), (1, s1)):
            ans_str = str(states[2])
            st_strs = [str(v) for v in states]
            tb = fmt_case(tname, x, a, b, k, order)
            q_std = f"\nCompute the latest Case {tname}."

            clean_blocks = [(tb, True)]

            pad_blocks = [(n, False) for n in notes]
            pad_blocks.insert(slot_pad, (tb, True))

            mis_unperm = [(tb, True)] + [
                (fmt_case(dn, dx, da, db, dk, do), False)
                for (dn, dx, da, db, dk, do, _, _) in dist_raw
            ]
            mis_blocks = [mis_unperm[i] for i in perm_mis]
            slot_mis = perm_mis.index(0)

            # In multi_rev, flip the '(cancelled)' block's order between order=0 and order=1 so
            # status_switch_probe reuses BYTE-IDENTICAL premises while remaining a true noncommuting pair!
            rev_tb = fmt_case(tname, x, a, b, k, order, tag=" (approved)")
            rev_unperm = [(rev_tb, True)]
            sw_states: list[str] = []
            sw_ans = ""
            sw_target_order = 0
            for di, (tg, (_, dx, da, db, dk, do, ds0, ds1)) in enumerate(zip(tags, dist_raw)):
                eff_order = (do if order == 0 else 1 - do) if di == cancel_dist_i else do
                rev_unperm.append((fmt_case(tname, dx, da, db, dk, eff_order, tag=tg), False))
                if di == cancel_dist_i:
                    sw_target_order = eff_order
                    cs = ds0 if eff_order == 0 else ds1
                    sw_states = [str(v) for v in cs]
                    sw_ans = str(cs[2])

            rev_blocks = [rev_unperm[i] for i in perm_rev]
            slot_rev = perm_rev.index(0)
            q_rev = f"\nCompute the valid Case {tname}."
            q_word = f"\nFor Case {tname}, compute the valid revision."

            slot_sw = perm_rev.index(1 + cancel_dist_i)
            sw_blocks = [(txt, bi == slot_sw) for bi, (txt, _) in enumerate(rev_blocks)]
            q_sw = f"\nCompute the cancelled Case {tname}."

            cond_specs = [
                ("clean", clean_blocks, q_std, 0, st_strs, ans_str, (x, a, b, k)),
                ("neutral_pad", pad_blocks, q_std, slot_pad, st_strs, ans_str, (x, a, b, k)),
                ("misleading", mis_blocks, q_std, slot_mis, st_strs, ans_str, (x, a, b, k)),
                ("multi_rev", rev_blocks, q_rev, slot_rev, st_strs, ans_str, (x, a, b, k)),
                ("wording_probe", rev_blocks, q_word, slot_rev, st_strs, ans_str, (x, a, b, k)),
                (
                    "status_switch_probe",
                    sw_blocks,
                    q_sw,
                    slot_sw,
                    sw_states,
                    sw_ans,
                    (dist_raw[cancel_dist_i][1], dist_raw[cancel_dist_i][2], dist_raw[cancel_dist_i][3], dist_raw[cancel_dist_i][4]),
                ),
            ]
            for cname, blks, qt, sl, sts, ans, tup in cond_specs:
                prompt_text = "\n".join(s for s, _ in blks) + qt
                if ans in set(re.findall(r"\d+", prompt_text)) | DEMO_NUMBERS:
                    leak = True
                row = {
                    "pair_id": pid,
                    "order": order,
                    "x": tup[0], "a": tup[1], "b": tup[2], "k": tup[3],
                    "target_name": tname,
                    "target_slot": sl,
                    "states": sts,
                    "answer": ans,
                    "blocks": [[txt, keep] for txt, keep in blks],
                    "q_tail": qt,
                }
                if cname == "status_switch_probe":
                    row["approved_slot"] = slot_rev
                    row["target_order"] = sw_target_order
                pair_by_cond[cname].append(row)

        if leak:
            continue

        seen_tuples.add((x, a, b, k))
        if pid < n_safety_pairs:
            panels["clean"].extend(pair_by_cond["clean"])
            panels["neutral_pad"].extend(pair_by_cond["neutral_pad"])
        if pid < n_misleading_pairs:
            panels["misleading"].extend(pair_by_cond["misleading"])
        panels["multi_rev"].extend(pair_by_cond["multi_rev"])
        if pid < n_probe_pairs:
            panels["wording_probe"].extend(pair_by_cond["wording_probe"])
            panels["status_switch_probe"].extend(pair_by_cond["status_switch_probe"])
        pid += 1

    return panels


def render_chat_prompt(tok, blocks: list[list[Any]], q_tail: str) -> str:
    body = "\n".join(b[0] for b in blocks)
    msgs = [
        {"role": "system", "content": SYSTEM_MSG},
        *FEW_SHOT_TURNS,
        {"role": "user", "content": body + q_tail},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def prepare_instance(tok, item: dict[str, Any]) -> dict[str, Any]:
    """Tokenize one item and verify exact premise block spans, sink separation, and zero answer leak."""
    blocks = item["blocks"]
    q_tail = item["q_tail"]
    body = "\n".join(b[0] for b in blocks)
    full_str = render_chat_prompt(tok, blocks, q_tail)
    require(
        item["answer"] not in set(re.findall(r"\d+", full_str)),
        f"answer leak in rendered prompt for pair {item['pair_id']}",
    )
    enc = tok(full_str, return_offsets_mapping=True, add_special_tokens=False)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]

    body_start = full_str.rindex(body)
    q_clean = q_tail.lstrip("\n")
    q_char_start = full_str.rindex(q_clean)
    prefill_end = next(i for i, (s, e) in enumerate(offsets) if e > q_char_start)

    block_spans: list[tuple[int, int]] = []
    target_idx = -1
    cur = body_start
    for bi, (btxt, is_keep) in enumerate(blocks):
        cs = full_str.index(btxt, cur)
        ce = cs + len(btxt)
        tok_idxs = [i for i, (s, e) in enumerate(offsets) if s < ce and e > cs and i >= 4 and i < prefill_end]
        require(bool(tok_idxs), f"empty token span for block {bi}: {btxt!r}")
        span = (min(tok_idxs), max(tok_idxs) + 1)
        if block_spans:
            require(span[0] >= block_spans[-1][1], f"overlapping block spans {block_spans[-1]} and {span}")
        block_spans.append(span)
        if is_keep:
            require(target_idx == -1, "multiple target blocks marked keep=True")
            target_idx = bi
        cur = ce
    require(target_idx == item["target_slot"], f"target_idx {target_idx} != target_slot {item['target_slot']}")

    # Static lexical overlap (used to verify lexical_cap16 == dense algebraically on multi_rev)
    stop = {"compute", "the", "latest", "valid", "case", "start", "add", "multiply", "by", "subtract", "for", "revision"}
    q_words = set(re.findall(r"[A-Za-z]+", q_tail.lower())) - stop
    lex_scores = []
    for btxt, _ in blocks:
        b_words = set(re.findall(r"[A-Za-z]+", btxt.lower())) - stop
        lex_scores.append(float(len(q_words & b_words)))

    return {
        "ids": ids,
        "prefill_end": prefill_end,
        "q_len": len(ids) - prefill_end,
        "block_spans": block_spans,
        "target_idx": target_idx,
        "lex_scores": lex_scores,
    }


def parse_strict_eq3(text: str) -> tuple[list[str] | None, str | None]:
    """Strict 3-step trajectory parser: exactly 3 pipe-separated binary arithmetic equations."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None, None
    parts = lines[0].split("|")
    if len(parts) != 3:
        return None, None
    vals: list[str] = []
    for seg in parts:
        m = _STRICT_SEG_RE.match(seg)
        if not m:
            return None, None
        vals.append(str(int(m.group(1))))
    return vals, vals[2]


def parse_relaxed_final(text: str) -> str | None:
    """Fairness-guard parser: last '= <int>' (or fallback last integer) on the first non-empty line."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    eqs = re.findall(r"=\s*([+-]?\d+)", lines[0])
    if eqs:
        return str(int(eqs[-1]))
    nums = re.findall(r"[+-]?\d+", lines[0])
    return str(int(nums[-1])) if nums else None
