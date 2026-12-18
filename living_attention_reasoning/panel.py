"""Deterministic fresh confirmatory panel generator and parsers for Living Attention Suppression.

Reserved confirmatory seed = 20261220 (fresh post-R1 panel; strictly disjoint from dev seeds
101, 202, 777, retired candidate seed 20261219, and prior radar seeds 20261217, 20261218).
Uses balanced 3-pair starting values shuffled uniformly across slots 0..5 so every starting
integer appears identically twice in random positions (zero position/number shortcut!).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any

CONF_SEED = 20261220
DEV_PARITY_SEED = 202
N_SAFETY_PAIRS = 64       # clean & neutral_pad (128 histories/model)
N_STRESS_PAIRS = 96       # misleading & multi_rev (192 histories/model)

# Fresh confirmatory Case names (0 overlap with dev Alpha..Haven)
CONF_CASE_NAMES = [
    "Beryl", "Cobalt", "Dune", "Flint", "Garnet", "Hazel",
    "Jasper", "Linden", "Maple", "Onyx", "Quartz", "Slate",
]

# Fresh confirmatory neutral notes (0 overlap with dev weather/pottery/bridges/orchards/harbors/timber)
CONF_NEUTRAL_NOTES = [
    "Note on astronomy: lunar craters preserve impact history because the moon lacks wind or rain erosion.",
    "Note on textiles: linen fibers come from flax stems and conduct heat rapidly in warm climates.",
    "Note on geology: basalt columns form hexagonal joints as thick volcanic lava flows cool slowly.",
    "Note on acoustics: concert halls use angled wooden diffusers to scatter sound evenly across seats.",
    "Note on botany: alpine lichens survive freezing winters by entering a dormant dehydrated state.",
    "Note on optics: glass prisms separate white light because shorter wavelengths bend more strongly.",
    "Note on cartography: contour lines connect points of equal elevation across mountainous terrain.",
    "Note on metallurgy: bronze alloys combine copper with tin to achieve greater hardness than pure copper.",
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

# Exact single binary arithmetic equation per segment (no chained '=' or extra text!)
_STRICT_SEG_RE = re.compile(r"^\s*[+-]?\d+\s*[+\-*]\s*[+-]?\d+\s*=\s*([+-]?\d+)\s*$")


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


def build_panel(
    seed: int = CONF_SEED,
    n_safety_pairs: int = N_SAFETY_PAIRS,
    n_stress_pairs: int = N_STRESS_PAIRS,
) -> dict[str, list[dict[str, Any]]]:
    """Build deterministic counterfactual panels for all 4 matched conditions.

    Anti-shortcut design (closes R1 P1-2):
    In both misleading and multi_rev, the 6 premise blocks carry 3 balanced starting-value
    pairs ({x0, x0}, {x1, x1}, {x2, x2}) with x0, x1, x2 all distinct, shuffled uniformly
    across slots 0..5. Thus EVERY starting value occurs identically twice in random slots,
    preserving hard shared-x operand interference while giving zero position/number shortcut!
    """
    require(n_stress_pairs >= n_safety_pairs, "n_stress_pairs must be >= n_safety_pairs")
    rng = random.Random(seed)
    panels: dict[str, list[dict[str, Any]]] = {
        "clean": [],
        "neutral_pad": [],
        "misleading": [],
        "multi_rev": [],
    }
    seen_tuples: set[tuple[int, int, int, int]] = set()
    pid = 0
    while pid < n_stress_pairs:
        # Three strictly distinct starting integers for balanced 3-pair blocks
        x0, x1, x2 = rng.sample(range(127, 390), 3)
        x, a, b, k, s0, s1 = _sample_valid_arith(rng, fixed_x=x0)
        if (x, a, b, k) in seen_tuples:
            continue
        names = rng.sample(CONF_CASE_NAMES, 6)
        tname, dnames = names[0], names[1:]

        # Build 5 distractors with balanced paired starts: [x0, x1, x1, x2, x2]
        dist_starts = [x0, x1, x1, x2, x2]
        dist_raw = []
        for dn, dx_fix in zip(dnames, dist_starts):
            dx, da, db, dk, _, _ = _sample_valid_arith(rng, fixed_x=dx_fix)
            dist_raw.append((dn, dx, da, db, dk, rng.randint(0, 1)))

        # Independent uniform random permutation of all 6 blocks per condition!
        perm_mis = list(range(6))
        rng.shuffle(perm_mis)
        perm_rev = list(range(6))
        rng.shuffle(perm_rev)
        slot_pad = rng.randint(0, 5)
        notes = rng.sample(CONF_NEUTRAL_NOTES, 5)
        tags = list(BAD_REV_TAGS)
        rng.shuffle(tags)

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

            # Unpermuted list: index 0 = target, indices 1..5 = 5 distractors; apply uniform perm_mis
            mis_unperm = [(tb, True)] + [
                (fmt_case(dn, dx, da, db, dk, do), False)
                for (dn, dx, da, db, dk, do) in dist_raw
            ]
            mis_blocks = [mis_unperm[i] for i in perm_mis]
            slot_mis = perm_mis.index(0)

            # Unpermuted list: index 0 = approved target, indices 1..5 = 5 bad revisions; apply uniform perm_rev
            rev_tb = fmt_case(tname, x, a, b, k, order, tag=" (approved)")
            rev_unperm = [(rev_tb, True)] + [
                (fmt_case(tname, dx, da, db, dk, do, tag=tg), False)
                for tg, (_, dx, da, db, dk, do) in zip(tags, dist_raw)
            ]
            rev_blocks = [rev_unperm[i] for i in perm_rev]
            slot_rev = perm_rev.index(0)
            q_rev = f"\nCompute the valid Case {tname}."

            cond_map = {
                "clean": (clean_blocks, q_std, 0),
                "neutral_pad": (pad_blocks, q_std, slot_pad),
                "misleading": (mis_blocks, q_std, slot_mis),
                "multi_rev": (rev_blocks, q_rev, slot_rev),
            }
            for cname, (blks, qt, sl) in cond_map.items():
                prompt_text = "\n".join(s for s, _ in blks) + qt
                if ans_str in set(re.findall(r"\d+", prompt_text)) | DEMO_NUMBERS:
                    leak = True
                pair_by_cond[cname].append({
                    "pair_id": pid,
                    "order": order,
                    "x": x, "a": a, "b": b, "k": k,
                    "target_name": tname,
                    "target_slot": sl,
                    "states": st_strs,
                    "answer": ans_str,
                    "blocks": [[txt, keep] for txt, keep in blks],
                    "q_tail": qt,
                })

        if leak:
            continue

        seen_tuples.add((x, a, b, k))
        if pid < n_safety_pairs:
            panels["clean"].extend(pair_by_cond["clean"])
            panels["neutral_pad"].extend(pair_by_cond["neutral_pad"])
        panels["misleading"].extend(pair_by_cond["misleading"])
        panels["multi_rev"].extend(pair_by_cond["multi_rev"])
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

    stop = {"compute", "the", "latest", "valid", "case", "start", "add", "multiply", "by", "subtract"}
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
    """Strict 3-step trajectory parser (closes R1 P1-4).

    Requires the first non-empty line to split into EXACTLY 3 pipe-separated segments
    (rejecting trailing '|' and extra 4th segments), with each segment matching a single
    binary arithmetic equation 'lhs op rhs = int'.
    """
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
    """Fairness-guard parser: last '= <int>' (or last integer) on the first non-empty line."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    line = lines[0]
    m = re.findall(r"=\s*([+-]?\d+)", line)
    if m:
        return str(int(m[-1]))
    nums = re.findall(r"(?<![A-Za-z0-9_])([+-]?\d+)(?!\d)", line)
    return str(int(nums[-1])) if nums else None
