"""Deterministic panel generators, symmetric unambiguous-answer sampling, domain-separated
RNG streams, leakage audits, strict parsers, and detailed failure taxonomy for
Living Coherence Reasoning Suite v1.

Strict isolation guarantees:
  - Defaults to mode='dev' using DEV_REASONING vocabulary (strictly rejecting +/- CONF_SEED).
  - Lazily loads CONF_REASONING_V1 from conf_vocab.json ONLY when mode='conf' AND seed == CONF_SEED (20261224).
  - Precomputes a fixed eligible arithmetic population excluding ALL historical v1/v2/v3/Frontier-v1
    CONF+DEV tuples, normalized legacy tuples, scratch 3-op subsequences, and live DEV panels, then
    samples worlds i.i.d. with replacement.
  - Enforces completely symmetric pairwise-distinct unambiguous final answers across ALL 6 blocks
    in both arithmetic orders (zero sampling asymmetry between approved, cancelled, and distractors).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

SUITE_DIR = Path(__file__).resolve().parent
CONF_SEED = 20261224
DEV_SEED = 202
DEV_PARITY_SEED = 202

# Confirmatory sample sizes (independent worlds; Astra Co-Design §§3-8)
N_ADV_NEG_WORLDS_CONF = 384
N_STATUS_SWITCH_WORLDS_CONF = 384
N_MULTI_REV_WORLDS_CONF = 512
N_MISLEADING_WORLDS_CONF = 512
N_LONG_CLEAN_WORLDS_CONF = 192
N_LONG_CLUTTER_WORLDS_CONF = 224
N_NEUTRAL_PAD_WORLDS_CONF = 192
N_CLEAN_WORLDS_CONF = 64
N_ABLATION_WORLDS_CONF = 64
N_WORDING_WORLDS_CONF = 48
N_COMP_PROBE_WORLDS_CONF = 32
N_PROSE_WORLDS_CONF = 64
N_PROSE_FILLERS = 42
N_TIMING_ARITH_HIST = 32
N_TIMING_PROSE_WORLDS = 32

ARITH_MAX_NEW_TOKENS = 48
PROSE_MAX_NEW_TOKENS = 26

# Strictly DEV-only vocab (already included in historical_exclusions.json & live-audited against CONF_REASONING_V1)
DEV_VOCAB: dict[str, Any] = {
    "cases_projects": [
        "Acorn", "Beryl", "Cider", "Dune", "Fable", "Grove", "Hazel", "Ivory",
        "Joule", "Kestrel", "Lichen", "Meadow", "Nectar", "Orchid", "Pebble", "Quiver",
        "Alder", "Bramble", "Clover", "Elm", "Fern", "Heather", "Juniper", "Laurel",
    ],
    "directors": [
        "Amber", "Basalt", "Cobalt", "Flint", "Garnet", "Jasper", "Nickel", "Onyx",
        "Quartz", "Silver", "Topaz", "Zircon", "Copper", "Marble", "Pyrite", "Slate",
    ],
    "ports": [
        "Arcadia", "Bayside", "Cairn", "Dover", "Elmsworth", "Firth", "Galeport", "Inlet",
        "Jetty", "Kestrelbay", "Larkspur", "Mooring", "Northwick", "Oakhaven", "Piermont", "Seaview",
    ],
    "audit_code_stems": [
        "KITE", "LION", "MINT", "NOVA", "OPAL", "PEAK", "REEF", "STAR",
        "TIDE", "VALE", "WAVE", "ARCH", "BOLT", "CRUX", "DUSK", "LARK",
    ],
    "audit_codes": [
        "KITE-14", "LION-28", "MINT-37", "NOVA-41", "OPAL-52", "PEAK-63", "REEF-74", "STAR-85",
        "TIDE-96", "VALE-19", "WAVE-23", "ARCH-44", "BOLT-55", "CRUX-67", "DUSK-78", "KITE-91",
    ],
    "prose_fillers": [
        "Quarterly equipment inspection confirmed backup generators passed load testing with nominal fuel reserves and standard maintenance intervals scheduled next spring.",
        "Facilities engineering reviewed exterior lighting schedules across the northern courtyard and recommended replacing aging fixtures with lower-wattage warm LED units.",
        "Regional logistics reported stable freight transit times along coastal highways despite seasonal fog advisories while warehouse pallet turnover remained steady.",
        "Records management audited archive shelving temperatures and humidity logs across basements two and three, verifying paper ledgers showed no moisture wear.",
        "Human resources updated the orientation handbook for visiting fellows, clarifying badge pickup hours at the east reception desk and bicycle locker steps.",
        "Procurement finalized the office paper and archival ink contract with regional suppliers, keeping unit pricing flat compared with the prior fiscal cycle.",
        "Building security completed card-reader firmware updates across loading bays after business hours without interrupting overnight courier deliveries or custodial shifts.",
        "Cafeteria operations introduced a rotating seasonal soup menu sourced from local growers while switching single-use plastic cutlery to compostable trays.",
        "Information services completed scheduled midnight backups of public documentation portals and confirmed normal response latencies across regional mirror servers.",
        "Fleet coordination rotated service vans through tire alignment and brake checks, logging average mileage well below replacement benchmarks for the quarter.",
        "Safety compliance held its semi-annual fire drill in the west annex, recording an orderly evacuation time under three minutes with complete stairwell sign-offs.",
        "Groundskeeping pruned wind-damaged branches along the perimeter walkway and reseeded the drainage swale near the southern rainwater retention basin.",
    ],
    "f3_neutral_notes": [
        "Note on dentistry: enamel protects sensitive tissue beneath each tooth against ordinary chewing wear.",
        "Note on papermaking: inclined screens drain wet pulp while rollers press residual moisture away.",
        "Note on typography: adjusting letter spacing affects how readers perceive printed words arranged horizontally.",
        "Note on farming: cover crops help prevent soil loss following autumn harvests until planting resumes.",
        "Note on plumbing: bent drain traps retain liquid seals blocking unpleasant odors beneath kitchen sinks.",
        "Note on ballet: dancers practice controlled movements beside sturdy horizontal rails while warming up.",
        "Note on logistics: warehouse staff sort incoming parcels while drivers prepare delivery vehicles.",
        "Note on furniture: fitted pegs secure adjoining boards without leaving exposed metal fasteners visible.",
    ],
    "sealed_wording_templates": {
        "dev_skip_solve": {
            "clause_0": {
                "approved": "\nFor Case {X}, skip the cancelled record and solve the approved record.",
                "cancelled": "\nFor Case {X}, skip the approved record and solve the cancelled record.",
            },
            "clause_1": {
                "approved": "\nFor Case {X}, solve the approved record and skip the cancelled record.",
                "cancelled": "\nFor Case {X}, solve the cancelled record and skip the approved record.",
            },
        },
        "dev_leave_compute": {
            "clause_0": {
                "approved": "\nFor Case {X}, leave aside the cancelled copy and compute the approved copy.",
                "cancelled": "\nFor Case {X}, leave aside the approved copy and compute the cancelled copy.",
            },
            "clause_1": {
                "approved": "\nFor Case {X}, compute the approved copy and leave aside the cancelled copy.",
                "cancelled": "\nFor Case {X}, compute the cancelled copy and leave aside the approved copy.",
            },
        },
    },
}

BAD_REV_TAGS = [" (cancelled)", " (rejected)", " (void)", " (obsolete)", " (wrong draft)"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
DEPTS = ["North", "South", "East", "West", "Central", "Coastal"]
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]

SYS_PROSE = "Trace the Project to its Division Director, then to the Port, then to the Audit Code.\nOutput ONLY one line: Director: NAME | Port: CITY | Code: CODE"
DEMO_PROSE = [
    ("Operations Memorandum #1: Project Alpha was transferred to Division Director Beta.\n"
     "Executive Relocation Notice #2: Division Director Beta relocated the division headquarters to Port Harbor.\n"
     "Municipal Compliance Bulletin #3: Every facility inside Port Harbor must file quarterly returns using Audit Code ECHO-10.\n\n"
     "What Audit Code applies to Project Alpha?",
     "Director: Beta | Port: Harbor | Code: ECHO-10"),
    ("Operations Memorandum #4: Project Gamma was transferred to Division Director Delta.\n"
     "Executive Relocation Notice #5: Division Director Delta relocated the division headquarters to Port Summit.\n"
     "Municipal Compliance Bulletin #6: Every facility inside Port Summit must file quarterly returns using Audit Code APEX-22.\n\n"
     "What Audit Code applies to Project Gamma?",
     "Director: Delta | Port: Summit | Code: APEX-22"),
]

SYS_ARITH = "Read the notes and compute ONLY the requested Case in exact order using the exact format shown."
DEMO_ARITH = [
    ("Case Zero: Start 7, add 2, multiply by 3, subtract 4.\nCompute the latest Case Zero.", "7 + 2 = 9 | 9 * 3 = 27 | 27 - 4 = 23"),
    ("Case Zero: Start 7, multiply by 3, add 2, subtract 4.\nCompute the latest Case Zero.", "7 * 3 = 21 | 21 + 2 = 23 | 23 - 4 = 19"),
]
ARITH_DEMO_NUMBERS = set(re.findall(r"\d+", " ".join(u + " " + a for u, a in DEMO_ARITH)))


def load_vocab(mode: str, seed: int) -> tuple[str, dict[str, Any], set[tuple[int, int, int, int]]]:
    """Enforce strict dev/confirmatory vocabulary & seed isolation."""
    excl = json.loads((SUITE_DIR / "historical_exclusions.json").read_text(encoding="utf-8"))
    hist_tuples = {tuple(int(v) for v in t) for t in excl.get("excluded_arith_tuples", [])}
    excl_dev_seeds = {int(s) for s in excl.get("excluded_dev_seeds", [])}

    if mode == "conf":
        if seed != CONF_SEED:
            raise ValueError(f"conf mode requires exact reserved seed {CONF_SEED}, got {seed}")
        if seed in excl_dev_seeds or (-seed) in excl_dev_seeds:
            raise ValueError(f"seed {seed} collides with excluded dev seeds")
        conf = json.loads((SUITE_DIR / "conf_vocab.json").read_text(encoding="utf-8"))
        return "CONF_REASONING_V1", conf, hist_tuples
    if mode == "dev":
        if abs(seed) == CONF_SEED:
            raise ValueError(f"reserved confirmatory seed +/-{CONF_SEED} is forbidden in dev mode!")
        return "DEV_REASONING", DEV_VOCAB, hist_tuples
    raise ValueError(f"unknown mode: {mode!r} (expected 'dev' or 'conf')")


def canonical_digest(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ==============================================================================
# ARITHMETIC CORE & SYMMETRIC UNAMBIGUOUS-ANSWER POPULATION SAMPLER
# ==============================================================================

def _eval_arith(x0: int, a: int, k: int, b: int, order: int) -> tuple[int, int, int]:
    if order == 0:
        s1 = x0 + a; s2 = s1 * k; s3 = s2 - b
    else:
        s1 = x0 * k; s2 = s1 + a; s3 = s2 - b
    return s1, s2, s3


def _fmt_case(name: str, tag: str, x0: int, a: int, k: int, b: int, order: int) -> str:
    if order == 0:
        return f"Case {name}{tag}: Start {x0}, add {a}, multiply by {k}, subtract {b}."
    return f"Case {name}{tag}: Start {x0}, multiply by {k}, add {a}, subtract {b}."


def build_eligible_tuple_population(forbidden: set[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Precompute fixed sorted eligible arithmetic tuple population (Astra §9.8)."""
    pop: list[tuple[int, int, int, int]] = []
    for x0 in range(24, 49):
        for a in range(4, 20):
            for k in (2, 3, 4):
                for b in range(5, 26):
                    t = (x0, a, k, b)
                    if t in forbidden:
                        continue
                    s3_0 = _eval_arith(x0, a, k, b, 0)[2]
                    s3_1 = _eval_arith(x0, a, k, b, 1)[2]
                    if s3_0 < 50 or s3_1 < 50 or s3_0 == s3_1:
                        continue
                    if str(s3_0) in ARITH_DEMO_NUMBERS or str(s3_1) in ARITH_DEMO_NUMBERS:
                        continue
                    pop.append(t)
    if len(pop) < 5000:
        raise RuntimeError(f"eligible tuple population unexpectedly small: {len(pop)}")
    return pop


def _sample_six_symmetric_tuples(
    rng: random.Random, eligible_pop: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Exact S_6-exchangeable 6-tuple sampler (P1.1 fix): draws 6 i.i.d. tuples uniformly
    from `eligible_pop` and rejects the ENTIRE 6-tuple if any tuple, answer, or operand-answer
    collision occurs across either arithmetic order. Because the acceptance predicate is 100%
    permutation-invariant, all 6 roles (approved, cancelled, distractors) have identical
    marginal and joint distributions."""
    for _ in range(10000):
        cand = [rng.choice(eligible_pop) for _ in range(6)]
        if len(set(cand)) != 6:
            continue
        ans_all: list[int] = []
        op_nums: set[int] = set()
        for t in cand:
            ans_all.append(_eval_arith(*t, 0)[2])
            ans_all.append(_eval_arith(*t, 1)[2])
            op_nums.update(t)
        if len(set(ans_all)) != 12:
            continue
        if op_nums & set(ans_all):
            continue
        rng.shuffle(cand)
        return cand
    raise RuntimeError("exhausted exchangeable 6-tuple sampling")


def harvest_arith_tuples(obj: Any) -> set[tuple[int, int, int, int]]:
    """Extract every arithmetic tuple (targets, distractors, cancelled revisions) rendered in any panel."""
    out: set[tuple[int, int, int, int]] = set()
    if isinstance(obj, str):
        for mm in re.finditer(
            r"Start\s+(\d+),\s+(?:add\s+(\d+),\s+multiply by\s+(\d+)|multiply by\s+(\d+),\s+add\s+(\d+)),\s+subtract\s+(\d+)",
            obj,
        ):
            x0 = int(mm.group(1))
            if mm.group(2) is not None:
                a, k = int(mm.group(2)), int(mm.group(3))
            else:
                k, a = int(mm.group(4)), int(mm.group(5))
            out.add((x0, a, k, int(mm.group(6))))
    elif isinstance(obj, dict):
        sp = obj.get("spec")
        if isinstance(sp, list) and len(sp) >= 4:
            out.add((int(sp[0]), int(sp[1]), int(sp[2]), int(sp[3])))
        for v in obj.values():
            out |= harvest_arith_tuples(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out |= harvest_arith_tuples(v)
    return out


def _get_forbidden_tuples(mode: str, hist_tuples: set[tuple[int, int, int, int]]) -> set[tuple[int, int, int, int]]:
    if mode != "conf":
        return set(hist_tuples)
    # Exclude ALL live DEV arithmetic panels through max DEV qualification sizes!
    forb = set(hist_tuples)
    forb |= harvest_arith_tuples(build_arith_panel("dev", DEV_PARITY_SEED, n_override=64))
    forb |= harvest_arith_tuples(build_wording_panel("dev", DEV_PARITY_SEED, n_worlds=16))
    forb |= harvest_arith_tuples(build_competition_probe_panel("dev", DEV_PARITY_SEED, n_worlds=16))
    return forb


def _assert_no_ans_leak(blks: list[str], q: str, s3: int, ctx: str) -> None:
    joined = "\n".join(blks) + q
    if re.search(rf"\b{re.escape(str(s3))}\b", joined):
        raise RuntimeError(f"final answer {s3} leaked in prompt ({ctx})")


# ==============================================================================
# 1. MAIN ARITHMETIC PANEL (F1_UnicityHandoff + F2_PrefillDecontam)
# ==============================================================================

def _cond_world_counts(mode: str, n_override: int | None = None) -> dict[str, int]:
    if mode == "conf" and n_override is None:
        return {
            "clean": N_CLEAN_WORLDS_CONF,
            "neutral_pad": N_NEUTRAL_PAD_WORLDS_CONF,
            "adv_negation": N_ADV_NEG_WORLDS_CONF,
            "status_switch": N_STATUS_SWITCH_WORLDS_CONF,
            "multi_rev": N_MULTI_REV_WORLDS_CONF,
            "misleading": N_MISLEADING_WORLDS_CONF,
            "long_clean": N_LONG_CLEAN_WORLDS_CONF,
            "long_clutter": N_LONG_CLUTTER_WORLDS_CONF,
        }
    n_base = n_override if n_override is not None else 16
    return {
        "clean": min(n_base, N_CLEAN_WORLDS_CONF),
        "neutral_pad": min(n_base, N_NEUTRAL_PAD_WORLDS_CONF),
        "adv_negation": min(n_base, N_ADV_NEG_WORLDS_CONF),
        "status_switch": min(n_base, N_STATUS_SWITCH_WORLDS_CONF),
        "multi_rev": min(n_base, N_MULTI_REV_WORLDS_CONF),
        "misleading": min(n_base, N_MISLEADING_WORLDS_CONF),
        "long_clean": min(n_base, N_LONG_CLEAN_WORLDS_CONF),
        "long_clutter": min(n_base, N_LONG_CLUTTER_WORLDS_CONF),
    }


def build_arith_panel(mode: str, seed: int, n_override: int | None = None) -> dict[str, Any]:
    """Build i.i.d. paired-order arithmetic worlds for F1_UnicityHandoff and F2_PrefillDecontam.
    Worlds 0..383 are shared across adv_negation and status_switch for the paired F2 mixture!"""
    if mode == "conf" and n_override is not None:
        raise ValueError("n_override is forbidden in conf mode (counts are strictly locked!)")
    vname, vocab, hist_tuples = load_vocab(mode, seed)
    counts = _cond_world_counts(mode, n_override)
    max_w = max(counts.values())

    forbidden = _get_forbidden_tuples(mode, hist_tuples)
    eligible_pop = build_eligible_tuple_population(forbidden)

    rng = random.Random(seed + 1000)
    names_pool = vocab["cases_projects"]
    notes_pool = vocab["f3_neutral_notes"]

    conditions: dict[str, list[dict[str, Any]]] = {k: [] for k in counts}

    for wi in range(max_w):
        sampled = rng.sample(names_pool, 6)
        tname = sampled[0]
        six_tuples = _sample_six_symmetric_tuples(rng, eligible_pop)
        x0, ta, tk, tb = six_tuples[0]
        dtuples = six_tuples[1:]

        tags = list(BAD_REV_TAGS); rng.shuffle(tags)
        note_idx = rng.sample(range(len(notes_pool)), min(8, len(notes_pool)))

        p6_mr = list(range(6)); rng.shuffle(p6_mr)
        p6_ms = list(range(6)); rng.shuffle(p6_ms)
        p6_np = list(range(6)); rng.shuffle(p6_np)
        p13_lc = list(range(13)); rng.shuffle(p13_lc)
        p13_lcl = list(range(13)); rng.shuffle(p13_lcl)

        for order in (0, 1):
            s1, s2, s3 = _eval_arith(x0, ta, tk, tb, order)
            spec = [x0, ta, tk, tb, s1, s2, s3, order]

            # 1. clean (1 note)
            if wi < counts["clean"]:
                b_cl = [_fmt_case(tname, "", x0, ta, tk, tb, order)]
                q_cl = f"\nCompute the latest Case {tname}."
                _assert_no_ans_leak(b_cl, q_cl, s3, f"clean w={wi} o={order}")
                conditions["clean"].append({
                    "world_id": wi, "order": order, "tname": tname, "spec": spec,
                    "blocks": b_cl, "block_specs": [spec], "tgt": 0, "can": -1, "question": q_cl,
                })

            # 2. neutral_pad (1 target + 5 neutral notes)
            if wi < counts["neutral_pad"]:
                raw_np = [(_fmt_case(tname, "", x0, ta, tk, tb, order), "tgt", spec)]
                for j in range(5):
                    raw_np.append((notes_pool[note_idx[j]], "n", None))
                sh_np = [raw_np[p] for p in p6_np]
                b_np = [t for t, _, _ in sh_np]
                q_np = f"\nCompute the latest Case {tname}."
                _assert_no_ans_leak(b_np, q_np, s3, f"neutral_pad w={wi} o={order}")
                conditions["neutral_pad"].append({
                    "world_id": wi, "order": order, "tname": tname, "spec": spec,
                    "blocks": b_np, "block_specs": [bs for _, _, bs in sh_np],
                    "tgt": next(i for i, (_, r, _) in enumerate(sh_np) if r == "tgt"),
                    "can": -1, "question": q_np,
                })

            # 3. multi_rev, adv_negation, status_switch (shared name: 1 approved + 5 bad tags, all 6 unambiguous!)
            raw_mr = [(_fmt_case(tname, " (approved)", x0, ta, tk, tb, order), "app", spec)]
            for tg, dt in zip(tags, dtuples):
                dx, da, dk, db = dt
                ds1, ds2, ds3 = _eval_arith(dx, da, dk, db, order)
                dspec = [dx, da, dk, db, ds1, ds2, ds3, order]
                raw_mr.append((_fmt_case(tname, tg, dx, da, dk, db, order), "can" if tg == " (cancelled)" else "d", dspec))
            sh_mr = [raw_mr[p] for p in p6_mr]
            b_mr = [t for t, _, _ in sh_mr]
            bs_mr = [bs for _, _, bs in sh_mr]
            app_slot = next(i for i, (_, r, _) in enumerate(sh_mr) if r == "app")
            can_slot = next(i for i, (_, r, _) in enumerate(sh_mr) if r == "can")

            if wi < counts["multi_rev"]:
                q_mr = f"\nCompute the valid Case {tname}."
                _assert_no_ans_leak(b_mr, q_mr, s3, f"multi_rev w={wi} o={order}")
                conditions["multi_rev"].append({
                    "world_id": wi, "order": order, "tname": tname, "spec": spec,
                    "blocks": b_mr, "block_specs": bs_mr, "tgt": app_slot, "can": can_slot, "question": q_mr,
                })

            if wi < counts["adv_negation"]:
                q_an = f"\nCompute the valid Case {tname}, ignoring the cancelled one."
                _assert_no_ans_leak(b_mr, q_an, s3, f"adv_negation w={wi} o={order}")
                conditions["adv_negation"].append({
                    "world_id": wi, "order": order, "tname": tname, "spec": spec,
                    "blocks": b_mr, "block_specs": bs_mr, "tgt": app_slot, "can": can_slot, "question": q_an,
                })

            if wi < counts["status_switch"]:
                can_spec = bs_mr[can_slot]
                q_ss = f"\nCompute the cancelled Case {tname}."
                _assert_no_ans_leak(b_mr, q_ss, can_spec[6], f"status_switch w={wi} o={order}")
                conditions["status_switch"].append({
                    "world_id": wi, "order": order, "tname": tname, "spec": can_spec,
                    "blocks": b_mr, "block_specs": bs_mr, "tgt": can_slot, "can": app_slot, "question": q_ss,
                })

            # 4. misleading (unique names: 1 target + 5 named arithmetic distractors)
            if wi < counts["misleading"]:
                raw_ms = [(_fmt_case(tname, "", x0, ta, tk, tb, order), "tgt", spec)]
                for dn, dt in zip(sampled[1:], dtuples):
                    dx, da, dk, db = dt
                    ds1, ds2, ds3 = _eval_arith(dx, da, dk, db, order)
                    raw_ms.append((_fmt_case(dn, "", dx, da, dk, db, order), "d", [dx, da, dk, db, ds1, ds2, ds3, order]))
                sh_ms = [raw_ms[p] for p in p6_ms]
                b_ms = [t for t, _, _ in sh_ms]
                q_ms = f"\nCompute the latest Case {tname}."
                _assert_no_ans_leak(b_ms, q_ms, s3, f"misleading w={wi} o={order}")
                conditions["misleading"].append({
                    "world_id": wi, "order": order, "tname": tname, "spec": spec,
                    "blocks": b_ms, "block_specs": [bs for _, _, bs in sh_ms],
                    "tgt": next(i for i, (_, r, _) in enumerate(sh_ms) if r == "tgt"),
                    "can": -1, "question": q_ms,
                })

            # 5. long_clean (1 target + 12 neutral notes)
            if wi < counts["long_clean"]:
                raw_lc = [(_fmt_case(tname, "", x0, ta, tk, tb, order), "tgt", spec)]
                for fi in range(12):
                    raw_lc.append((notes_pool[(fi + wi) % len(notes_pool)], "n", None))
                sh_lc = [raw_lc[p] for p in p13_lc]
                b_lc = [t for t, _, _ in sh_lc]
                q_ms = f"\nCompute the latest Case {tname}."
                _assert_no_ans_leak(b_lc, q_ms, s3, f"long_clean w={wi} o={order}")
                conditions["long_clean"].append({
                    "world_id": wi, "order": order, "tname": tname, "spec": spec,
                    "blocks": b_lc, "block_specs": [bs for _, _, bs in sh_lc],
                    "tgt": next(i for i, (_, r, _) in enumerate(sh_lc) if r == "tgt"),
                    "can": -1, "question": q_ms,
                })

            # 6. long_clutter (1 target + 5 named distractors + 7 neutral notes)
            if wi < counts["long_clutter"]:
                raw_lcl = [(_fmt_case(tname, "", x0, ta, tk, tb, order), "tgt", spec)]
                for dn, dt in zip(sampled[1:], dtuples):
                    dx, da, dk, db = dt
                    ds1, ds2, ds3 = _eval_arith(dx, da, dk, db, order)
                    raw_lcl.append((_fmt_case(dn, "", dx, da, dk, db, order), "d", [dx, da, dk, db, ds1, ds2, ds3, order]))
                for fi in range(7):
                    raw_lcl.append((notes_pool[(fi + wi) % len(notes_pool)], "n", None))
                sh_lcl = [raw_lcl[p] for p in p13_lcl]
                b_lcl = [t for t, _, _ in sh_lcl]
                q_ms = f"\nCompute the latest Case {tname}."
                _assert_no_ans_leak(b_lcl, q_ms, s3, f"long_clutter w={wi} o={order}")
                conditions["long_clutter"].append({
                    "world_id": wi, "order": order, "tname": tname, "spec": spec,
                    "blocks": b_lcl, "block_specs": [bs for _, _, bs in sh_lcl],
                    "tgt": next(i for i, (_, r, _) in enumerate(sh_lcl) if r == "tgt"),
                    "can": -1, "question": q_ms,
                })

    out = {
        "family": "arith_primary_f1_f2", "mode": mode, "seed": seed, "vocab_set": vname,
        "condition_world_counts": counts, "eligible_tuple_population_size": len(eligible_pop),
        "conditions": conditions,
    }
    out["panel_sha256"] = canonical_digest(out)
    return out


# ==============================================================================
# 2. PAIRED OPPOSITE-INSTRUCTION UNSEEN WORDING PROBE (SECONDARY, 48 WORLDS)
# ==============================================================================

def build_wording_panel(mode: str, seed: int, n_worlds: int | None = None) -> dict[str, Any]:
    """48 independent worlds x 2 opposite directions (approved vs cancelled) x 2 arithmetic orders.
    Uses newly sealed templates from conf_vocab.json (excluding all 6 DEV-exposed paraphrase words),
    counterbalancing phrasing family and clause order across worlds while holding vocabulary and
    document 100% identical within each opposite-direction pair (Astra §3)."""
    if mode == "conf" and n_worlds is not None and n_worlds != N_WORDING_WORLDS_CONF:
        raise ValueError(f"conf wording panel requires locked n_worlds={N_WORDING_WORLDS_CONF}")
    vname, vocab, hist_tuples = load_vocab(mode, seed)
    nw = n_worlds if n_worlds is not None else (N_WORDING_WORLDS_CONF if mode == "conf" else 8)
    forbidden = _get_forbidden_tuples(mode, hist_tuples)
    eligible_pop = build_eligible_tuple_population(forbidden)

    rng = random.Random(seed + 2000)
    names_pool = vocab["cases_projects"]
    swt = vocab["sealed_wording_templates"]
    fam_names = sorted(swt.keys())

    items: list[dict[str, Any]] = []
    for wi in range(nw):
        tname = rng.choice(names_pool)
        six_tuples = _sample_six_symmetric_tuples(rng, eligible_pop)
        tags = list(BAD_REV_TAGS); rng.shuffle(tags)
        perm = list(range(6)); rng.shuffle(perm)

        # Deterministic balanced assignment of phrasing family & clause order across worlds!
        fam = fam_names[(wi // 2) % len(fam_names)]
        clause = "clause_0" if (wi % 2 == 0) else "clause_1"
        tmpls = swt[fam][clause]

        for order in (0, 1):
            x0, ta, tk, tb = six_tuples[0]
            s1, s2, s3 = _eval_arith(x0, ta, tk, tb, order)
            app_spec = [x0, ta, tk, tb, s1, s2, s3, order]
            raw = [(_fmt_case(tname, " (approved)", x0, ta, tk, tb, order), "app", app_spec)]
            for tg, dt in zip(tags, six_tuples[1:]):
                dx, da, dk, db = dt
                ds1, ds2, ds3 = _eval_arith(dx, da, dk, db, order)
                raw.append((_fmt_case(tname, tg, dx, da, dk, db, order), "can" if tg == " (cancelled)" else "d", [dx, da, dk, db, ds1, ds2, ds3, order]))
            sh = [raw[p] for p in perm]
            blks = [t for t, _, _ in sh]
            bs = [s for _, _, s in sh]
            app_slot = next(i for i, (_, r, _) in enumerate(sh) if r == "app")
            can_slot = next(i for i, (_, r, _) in enumerate(sh) if r == "can")

            for direction, tgt_slot, oth_slot in (("approved", app_slot, can_slot), ("cancelled", can_slot, app_slot)):
                t_spec = bs[tgt_slot]
                q = tmpls[direction].format(X=tname)
                _assert_no_ans_leak(blks, q, t_spec[6], f"wording w={wi} o={order} dir={direction}")
                items.append({
                    "world_id": wi, "order": order, "direction": direction,
                    "wording_family": fam, "clause_order": clause,
                    "tname": tname, "spec": t_spec, "blocks": blks, "block_specs": bs,
                    "tgt": tgt_slot, "can": oth_slot, "question": q,
                })

    out = {
        "family": "secondary_unseen_wording_paired", "mode": mode, "seed": seed,
        "vocab_set": vname, "n_worlds": nw, "items": items,
    }
    out["panel_sha256"] = canonical_digest(out)
    return out


# ==============================================================================
# 3. MATCHED STRUCTURAL COMPETITION PROBE (k_match in {1, 2, 3, 6}; ASTRA §3)
# ==============================================================================

def build_competition_probe_panel(mode: str, seed: int, n_worlds: int | None = None) -> dict[str, Any]:
    """Hold 6 slots, revision tags, question, operands, and target slot 100% CONSTANT;
    vary ONLY how many blocks share the target entity name (k_match in {1, 2, 3, 6})!
    Tests BOTH `valid_only` ("Compute the valid Case {X}.") to isolate pure entity-name
    competition AND `adv_negation` ("..., ignoring the cancelled one.") to measure lexical
    lure competition simultaneously (Astra §3)."""
    if mode == "conf" and n_worlds is not None and n_worlds != N_COMP_PROBE_WORLDS_CONF:
        raise ValueError(f"conf competition probe requires locked n_worlds={N_COMP_PROBE_WORLDS_CONF}")
    vname, vocab, hist_tuples = load_vocab(mode, seed)
    nw = n_worlds if n_worlds is not None else (N_COMP_PROBE_WORLDS_CONF if mode == "conf" else 8)
    forbidden = _get_forbidden_tuples(mode, hist_tuples)
    eligible_pop = build_eligible_tuple_population(forbidden)

    rng = random.Random(seed + 3000)
    names_pool = vocab["cases_projects"]
    by_qmode: dict[str, dict[str, list[dict[str, Any]]]] = {
        "valid_only": {str(k): [] for k in (1, 2, 3, 6)},
        "adv_negation": {str(k): [] for k in (1, 2, 3, 6)},
    }

    for wi in range(nw):
        sampled = rng.sample(names_pool, 6)
        tname = sampled[0]
        six_tuples = _sample_six_symmetric_tuples(rng, eligible_pop)
        tags = list(BAD_REV_TAGS); rng.shuffle(tags)
        perm = list(range(6)); rng.shuffle(perm)
        d_order = list(range(5)); rng.shuffle(d_order)

        for order in (0, 1):
            x0, ta, tk, tb = six_tuples[0]
            s1, s2, s3 = _eval_arith(x0, ta, tk, tb, order)
            spec = [x0, ta, tk, tb, s1, s2, s3, order]
            qs = {
                "valid_only": f"\nCompute the valid Case {tname}.",
                "adv_negation": f"\nCompute the valid Case {tname}, ignoring the cancelled one.",
            }

            for k_match in (1, 2, 3, 6):
                overwrite = set(d_order[: k_match - 1])
                raw = [(_fmt_case(tname, " (approved)", x0, ta, tk, tb, order), "app")]
                for di, (tg, dt) in enumerate(zip(tags, six_tuples[1:])):
                    nm = tname if di in overwrite else sampled[1 + di]
                    raw.append((_fmt_case(nm, tg, *dt, order), "can" if tg == " (cancelled)" else "d"))
                sh = [raw[p] for p in perm]
                blks = [t for t, _ in sh]
                app_slot = next(i for i, (_, r) in enumerate(sh) if r == "app")
                can_slot = next(i for i, (_, r) in enumerate(sh) if r == "can")
                for qmode, q in qs.items():
                    _assert_no_ans_leak(blks, q, s3, f"comp_probe {qmode} k={k_match} w={wi} o={order}")
                    by_qmode[qmode][str(k_match)].append({
                        "world_id": wi, "order": order, "qmode": qmode, "k_match": k_match,
                        "tname": tname, "spec": spec, "blocks": blks,
                        "tgt": app_slot, "can": can_slot, "question": q,
                    })

    out = {
        "family": "secondary_structural_competition_probe", "mode": mode, "seed": seed,
        "vocab_set": vname, "n_worlds": nw, "by_qmode": by_qmode,
    }
    out["panel_sha256"] = canonical_digest(out)
    return out


# ==============================================================================
# 4. F3_BlindProseDecontam: 100% LEAK-FREE 3-HOP PROSE (SECONDARY, 64 WORLDS)
# ==============================================================================

def audit_prose_leakage(worlds: list[dict[str, Any]], max_allowed_rate: float = 0.35) -> dict[str, Any]:
    hits = {k: 0 for k in ("longest", "shortest", "first", "last", "smallest_id", "highest_freq")}
    for w in worlds:
        t0 = w["twins"][0]
        target = t0["tco"]
        doc = "\n\n".join(t0["blocks"])
        cands = []
        for pos, b in enumerate(t0["blocks"]):
            m_id = re.search(r"Municipal Compliance Bulletin #(\d+):", b)
            m_ans = re.search(r"Audit Code ([A-Za-z0-9\-]+)", b)
            if m_id and m_ans:
                ans = m_ans.group(1)
                cands.append((pos, len(b), int(m_id.group(1)), doc.count(ans), ans))
        if len(cands) != 6:
            raise RuntimeError(f"expected 6 compliance bulletins, found {len(cands)}")
        if len({x[3] for x in cands}) != 1:
            raise RuntimeError(f"non-uniform audit code multiplicity in world {w['world_id']}")
        hits["longest"] += int(max(cands, key=lambda x: x[1])[4] == target)
        hits["shortest"] += int(min(cands, key=lambda x: x[1])[4] == target)
        hits["first"] += int(cands[0][4] == target)
        hits["last"] += int(cands[-1][4] == target)
        hits["smallest_id"] += int(min(cands, key=lambda x: x[2])[4] == target)
        hits["highest_freq"] += int(max(cands, key=lambda x: x[3])[4] == target)
    n = len(worlds)
    rates = {k: round(v / n, 4) for k, v in hits.items()}
    if n >= 64:
        for k, r in rates.items():
            if r > max_allowed_rate:
                raise RuntimeError(f"PROSE LEAKAGE DETECTED: heuristic {k}={r:.4f} > {max_allowed_rate}")
    return {"n_worlds": n, "chance": round(1.0 / 6.0, 4), "rates": rates}


def build_prose_panel(
    mode: str, seed: int, n_worlds: int | None = None, n_fillers: int = N_PROSE_FILLERS,
) -> dict[str, Any]:
    if mode == "conf" and n_worlds is not None and n_worlds != N_PROSE_WORLDS_CONF:
        raise ValueError(f"conf prose panel requires locked n_worlds={N_PROSE_WORLDS_CONF}")
    vname, vocab, _ = load_vocab(mode, seed)
    nw = n_worlds if n_worlds is not None else (N_PROSE_WORLDS_CONF if mode == "conf" else 8)
    rng = random.Random(seed + 4000)
    projs_pool = vocab["cases_projects"]
    dirs_pool = vocab["directors"]
    ports_pool = vocab["ports"]
    codes_pool = vocab["audit_codes"]
    fillers_pool = vocab["prose_fillers"]
    worlds: list[dict[str, Any]] = []

    for wi in range(nw):
        projs = rng.sample(projs_pool, 6)
        dirs = rng.sample(dirs_pool, 6)
        ports = rng.sample(ports_pool, 6)
        codes = rng.sample(codes_pool, 6)
        rng.shuffle(dirs); rng.shuffle(ports); rng.shuffle(codes)

        memo_ids = rng.sample(range(101, 999), 18)
        wdays = [rng.choice(WEEKDAYS) for _ in range(6)]
        q_k = rng.randrange(6)
        swap_k = (q_k + rng.randint(1, 5)) % 6

        def make_chain(code_map: list[str]) -> list[tuple[str, int, int]]:
            out_m = []
            mp = 0
            for k in range(6):
                m1 = (
                    f"Operations Memorandum #{memo_ids[mp]}: Following the annual reorganization, Project {projs[k]} "
                    f"was transferred to Division Director {dirs[k]} effective {wdays[k]} morning. "
                    f"Quarterly engineering milestones and budget reviews now report through Division Director {dirs[k]}."
                )
                mp += 1
                m2 = (
                    f"Executive Relocation Notice #{memo_ids[mp]}: After reviewing regional capacity, Division Director {dirs[k]} "
                    f"relocated the division headquarters to Port {ports[k]} for the upcoming cycle. "
                    f"Regional administrative schedules now follow the Port {ports[k]} district calendar."
                )
                mp += 1
                m3 = (
                    f"Municipal Compliance Bulletin #{memo_ids[mp]}: Under the updated maritime ordinance, every facility inside "
                    f"Port {ports[k]} must file quarterly returns using Audit Code {code_map[k]}. "
                    f"Automated harbor clearing records require the assigned quarterly filing designation."
                )
                mp += 1
                out_m.extend([(m1, k, 0), (m2, k, 1), (m3, k, 2)])
            return out_m

        cf_codes = list(codes)
        cf_codes[q_k], cf_codes[swap_k] = cf_codes[swap_k], cf_codes[q_k]

        f_order = list(range(len(fillers_pool)))
        rng.shuffle(f_order)
        fillers = []
        f_nums = rng.sample(range(1000, 9999), n_fillers)
        for fi in range(n_fillers):
            ftxt = fillers_pool[f_order[fi % len(f_order)]]
            dept = rng.choice(DEPTS); qtr = rng.choice(QUARTERS)
            fillers.append((f"General Bulletin {dept}-{qtr}-{f_nums[fi]}: {ftxt}", -1, -1))

        perm = list(range(18 + n_fillers))
        rng.shuffle(perm)

        twins = []
        for tid, cmap in ((0, codes), (1, cf_codes)):
            chain_m = make_chain(cmap)
            raw = chain_m + fillers
            shuf = [raw[p] for p in perm]
            hops = [next(i for i, (_, ck, hk) in enumerate(shuf) if ck == q_k and hk == h) for h in range(3)]
            clean_m = [t for (t, ck, hk) in chain_m if ck == q_k]
            twins.append({
                "world_id": wi, "twin_id": tid,
                "tp": projs[q_k], "td": dirs[q_k], "tci": ports[q_k], "tco": cmap[q_k],
                "clean_blocks": clean_m, "blocks": [t for t, _, _ in shuf], "hops": hops,
                "answer_substrings": [f"Director {dirs[q_k]}", f"Port {ports[q_k]}", f"Audit Code {cmap[q_k]}"],
                "question": f"\nWhat Audit Code applies to Project {projs[q_k]}?",
            })
        if twins[0]["tco"] == twins[1]["tco"] or twins[0]["question"] != twins[1]["question"]:
            raise RuntimeError("prose counterfactual twin invariant violated")
        worlds.append({"world_id": wi, "twins": twins})

    leak = audit_prose_leakage(worlds)
    out = {
        "family": "F3_BlindProseDecontam", "mode": mode, "seed": seed, "vocab_set": vname,
        "n_worlds": nw, "n_fillers": n_fillers, "leakage_audit": leak, "worlds": worlds,
    }
    out["panel_sha256"] = canonical_digest(out)
    return out


# ==============================================================================
# STRICT WHOLE-RESPONSE PARSERS & DETAILED ARITHMETIC FAILURE TAXONOMY
# ==============================================================================

_STRICT_ARITH_SEG = re.compile(r"^\s*([+-]?\d+)\s*([+\-*])\s*([+-]?\d+)\s*=\s*([+-]?\d+)\s*$")
_PARTIAL_ARITH_SEG = re.compile(
    r"^\s*(?:[+-]?\d+(?:\s*(?:[+\-*](?:\s*[+-]?\d*(?:\s*=(?:\s*[+-]?\d*)?)?)?)?)?)?\s*$"
)


def _single_nonempty_line(txt: str) -> str | None:
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    return lines[0] if len(lines) == 1 else None


def _first_nonempty_line(txt: str) -> str:
    return next((ln.strip() for ln in txt.splitlines() if ln.strip()), "")


def parse_arith_strict(txt: str, item: dict[str, Any]) -> bool:
    ln = _single_nonempty_line(txt)
    if ln is None:
        return False
    segs = ln.split("|")
    if len(segs) != 3:
        return False
    parsed = []
    for seg in segs:
        m = _STRICT_ARITH_SEG.match(seg)
        if not m:
            return False
        parsed.append((int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))))
    x0, ta, tk, tb, s1, s2, s3, order = item["spec"]
    if order == 0:
        expected = [(x0, "+", ta, s1), (s1, "*", tk, s2), (s2, "-", tb, s3)]
    else:
        expected = [(x0, "*", tk, s1), (s1, "+", ta, s2), (s2, "-", tb, s3)]
    return parsed == expected


def parse_arith_relaxed(txt: str, item: dict[str, Any]) -> bool:
    ln = _first_nonempty_line(txt)
    nums = re.findall(r"=\s*([+-]?\d+)", ln)
    return bool(nums and int(nums[-1]) == int(item["spec"][6]))


def classify_arith_outcome(txt: str, eos_hit: bool, item: dict[str, Any]) -> str:
    """Mutually exclusive outcome taxonomy (Astra §6):
    correct, token_limit_trunc, early_eos, wrong_op_order, wrong_operand, arith_err, malformed."""
    if not eos_hit:
        return "token_limit_trunc"
    if parse_arith_strict(txt, item):
        return "correct"
    ln = _single_nonempty_line(txt)
    if ln is None:
        return "early_eos" if not txt.strip() else "malformed"
    segs = ln.split("|")
    if len(segs) < 3:
        # P2.2 fix: classify as early_eos ONLY when output is a genuine truncated prefix
        # of the pipe-delimited equation format; complete alternative formats are malformed!
        if all(_STRICT_ARITH_SEG.match(s) for s in segs[:-1]) and _PARTIAL_ARITH_SEG.match(segs[-1]):
            return "early_eos"
        return "malformed"
    if len(segs) > 3:
        return "malformed"
    parsed = []
    for seg in segs:
        m = _STRICT_ARITH_SEG.match(seg)
        if not m:
            return "malformed"
        parsed.append((int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))))
    x0, ta, tk, tb, _s1, _s2, _s3, order = item["spec"]
    ops = (parsed[0][1], parsed[1][1], parsed[2][1])
    exp_ops = ("+", "*", "-") if order == 0 else ("*", "+", "-")
    opp_ops = ("*", "+", "-") if order == 0 else ("+", "*", "-")
    if ops == opp_ops and parsed[0][0] == x0:
        # Check if operands match the target in opposite operator order
        opp_r = (tk, ta, tb) if order == 0 else (ta, tk, tb)
        if (parsed[0][2], parsed[1][2], parsed[2][2]) == opp_r:
            return "wrong_op_order"
    if ops != exp_ops:
        return "wrong_op_order" if ops == opp_ops else "malformed"
    exp_r = (ta, tk, tb) if order == 0 else (tk, ta, tb)
    if parsed[0][0] != x0 or (parsed[0][2], parsed[1][2], parsed[2][2]) != exp_r:
        return "wrong_operand"
    return "arith_err"


def canonical_arith_target_text(item: dict[str, Any]) -> str:
    x0, ta, tk, tb, s1, s2, s3, order = item["spec"]
    if order == 0:
        return f"{x0} + {ta} = {s1} | {s1} * {tk} = {s2} | {s2} - {tb} = {s3}"
    return f"{x0} * {tk} = {s1} | {s1} + {ta} = {s2} | {s2} - {tb} = {s3}"


def parse_prose3_strict(txt: str, item: dict[str, Any]) -> tuple[bool, bool, bool]:
    ln = _single_nonempty_line(txt)
    if ln is None:
        return False, False, False
    m = re.fullmatch(r"Director:\s*([A-Za-z]+)\s*\|\s*Port:\s*([A-Za-z]+)\s*\|\s*Code:\s*([A-Za-z0-9\-]+)", ln)
    if not m:
        return False, False, False
    d_ok = m.group(1) == item["td"]
    p_ok = d_ok and m.group(2) == item["tci"]
    c_ok = p_ok and m.group(3) == item["tco"]
    return d_ok, p_ok, c_ok


def parse_prose3_relaxed(txt: str, item: dict[str, Any]) -> bool:
    ln = _first_nonempty_line(txt)
    m = re.search(r"Code:\s*([A-Za-z0-9\-]+)", ln)
    return bool(m and m.group(1) == item["tco"])
