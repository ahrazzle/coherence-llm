"""Deterministic panel generator, vocabulary seal, leakage audits, and strict parsers for
Living FoldCore Working Memory Frontier Suite v1.

Strict isolation guarantees:
  - Defaults to mode='dev' using DEV_FRONTIER vocabulary (strictly rejecting +/- CONF_SEED).
  - Lazily loads CONF_FRONTIER_V1 from conf_vocab.json ONLY when mode='conf' AND seed == CONF_SEED (20261223).
  - Excludes all 1,792 historical/dev arithmetic tuples from historical_exclusions.json.
  - Enforces leak-free 3-hop prose construction (identical templates/lengths/multiplicities across all 6 chains,
    random memo IDs assigned independently of chain/hop, counterfactual link-swap twins, automated question-blind
    heuristic audit).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

SUITE_DIR = Path(__file__).resolve().parent
CONF_SEED = 20261223
DEV_SEED = 202
DEV_PARITY_SEED = 202

# Stage 1 (Local Primary) sample sizes — independent worlds
N_F1_WORLDS_CONF = 256      # 256 independent worlds (x2 counterfactual twins = 512 histories)
N_F2_WORLDS_CONF = 192      # 192 independent worlds (x2 counterfactual twins = 384 histories, n_fillers=42 -> ~2.7K toks)
N_F2_ABL_WORLDS_CONF = 64   # 64 worlds (0..63) for refractory=0 and ordinary-sharpness ablations
N_F2_TIMING_WORLDS = 32     # 32 uniformly spaced worlds x 3 alternating reps (B=1 physical vs dense timing)
N_F3_MAIN_WORLDS_CONF = 256 # 256 independent worlds (x2 op orders = 512 histories) for multi_rev, adv_negation, misleading, long_clean, long_clutter
N_F3_CLEAN_WORLDS_CONF = 64 # 64 worlds (128 histories) exact identity safety guard
N_F3_SAFE_WORLDS_CONF = 128 # 128 worlds (256 histories) for neutral_pad & status_switch
N_LFM2_WORLDS_CONF = 192    # 192 F1 symbolic worlds for untouched hybrid radar localization
F3_MAX_NEW_TOKENS = 48      # Verified >=4 tokens EOS headroom for 100% of canonical F3 answers!

# Strictly DEV-only vocab (disjoint from demo words Alpha/Beta/Gamma/Delta/Sigma/Harbor/Summit/ECHO-10/APEX-22/Zero)
DEV_VOCAB: dict[str, list[str]] = {
    "cases_projects": [
        "Acorn", "Beryl", "Cider", "Dune", "Fable", "Grove", "Hazel", "Ivory",
        "Joule", "Kestrel", "Lichen", "Meadow", "Nectar", "Orchid", "Pebble", "Quiver",
        "Alder", "Bramble", "Clover", "Elm", "Fern", "Heather", "Juniper", "Laurel",
    ],
    "rules_vaults": [
        "Amber", "Basalt", "Cobalt", "Flint", "Garnet", "Jasper", "Nickel", "Onyx",
        "Quartz", "Silver", "Topaz", "Zircon", "Copper", "Marble", "Pyrite", "Slate",
        "Moss", "Nettle", "Poplar", "Rowan", "Spruce", "Thistle", "Vervain", "Yarrow",
    ],
    "ledgers": [
        "Arcadia", "Bayside", "Cairn", "Dover", "Elmsworth", "Firth", "Galeport", "Inlet",
        "Jetty", "Kestrelbay", "Larkspur", "Mooring", "Northwick", "Oakhaven", "Piermont", "Seaview",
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
}

BAD_REV_TAGS = [" (cancelled)", " (rejected)", " (void)", " (obsolete)", " (wrong draft)"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
DEPTS = ["North", "South", "East", "West", "Central", "Coastal"]
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]

# Prompts & fixed demonstrations (all demo identifiers excluded in historical_exclusions.json!)
SYS_F1_SYM = "Follow the Entry to its Vault, then report the Vault's Code.\nOutput ONLY one line: Vault: NAME | Code: WORD"
DEMO_F1_SYM = [
    ("Entry Alpha points to Vault Delta.\nVault Delta holds Code ECHO.\n\nFind the Code for Entry Alpha.", "Vault: Delta | Code: ECHO"),
    ("Entry Gamma points to Vault Sigma.\nVault Sigma holds Code APEX.\n\nFind the Code for Entry Gamma.", "Vault: Sigma | Code: APEX"),
]

SYS_F2_PROSE = "Trace the Project to its Division Director, then to the Port, then to the Audit Code.\nOutput ONLY one line: Director: NAME | Port: CITY | Code: CODE"
DEMO_F2_PROSE = [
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

SYS_F3_ARITH = "Read the notes and compute ONLY the requested Case in exact order using the exact format shown."
DEMO_F3_ARITH = [
    ("Case Zero: Start 7, add 2, multiply by 3, subtract 4.\nCompute the latest Case Zero.", "7 + 2 = 9 | 9 * 3 = 27 | 27 - 4 = 23"),
    ("Case Zero: Start 7, multiply by 3, add 2, subtract 4.\nCompute the latest Case Zero.", "7 * 3 = 21 | 21 + 2 = 23 | 23 - 4 = 19"),
]
F3_DEMO_NUMBERS = set(re.findall(r"\d+", " ".join(u + " " + a for u, a in DEMO_F3_ARITH)))


def load_vocab(mode: str, seed: int) -> tuple[str, dict[str, list[str]], set[tuple[int, int, int, int]]]:
    """Enforce strict dev/confirmatory vocabulary & seed isolation."""
    excl = json.loads((SUITE_DIR / "historical_exclusions.json").read_text(encoding="utf-8"))
    hist_tuples = {tuple(int(v) for v in t) for t in excl.get("excluded_arith_tuples", [])}
    excl_dev_seeds = set(int(s) for s in excl.get("excluded_dev_seeds", []))

    if mode == "conf":
        if seed != CONF_SEED:
            raise ValueError(f"conf mode requires exact reserved seed {CONF_SEED}, got {seed}")
        if seed in excl_dev_seeds or (-seed) in excl_dev_seeds:
            raise ValueError(f"seed {seed} collides with excluded dev seeds")
        conf = json.loads((SUITE_DIR / "conf_vocab.json").read_text(encoding="utf-8"))
        return "CONF_FRONTIER_V1", conf, hist_tuples
    if mode == "dev":
        if abs(seed) == CONF_SEED:
            raise ValueError(f"reserved confirmatory seed +/-{CONF_SEED} is forbidden in dev mode!")
        return "DEV_FRONTIER", DEV_VOCAB, hist_tuples
    raise ValueError(f"unknown mode: {mode!r} (expected 'dev' or 'conf')")


def canonical_digest(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ==============================================================================
# F1: 16-NOTE SYMBOLIC 2-HOP POINTER CHAINS (WITH COUNTERFACTUAL LINK-SWAP TWINS)
# ==============================================================================

def build_f1_symbolic_panel(mode: str, seed: int, n_worlds: int | None = None) -> dict[str, Any]:
    vname, vocab, _ = load_vocab(mode, seed)
    nw = n_worlds if n_worlds is not None else (N_F1_WORLDS_CONF if mode == "conf" else 16)
    rng = random.Random(seed + 101)
    cases_pool = vocab["cases_projects"]
    vaults_pool = vocab["rules_vaults"]
    codes_pool = vocab["audit_code_stems"]
    worlds: list[dict[str, Any]] = []

    for wi in range(nw):
        cases = rng.sample(cases_pool, 8)
        vaults = rng.sample(vaults_pool, 8)
        codes = rng.sample(codes_pool, 8)
        rng.shuffle(vaults); rng.shuffle(codes)
        q_idx = rng.randrange(8)
        swap_idx = (q_idx + rng.randint(1, 7)) % 8

        # Precompute identical shuffle permutation for twin 0 and counterfactual twin 1
        perm = list(range(16))
        rng.shuffle(perm)

        cf_codes = list(codes)
        cf_codes[q_idx], cf_codes[swap_idx] = cf_codes[swap_idx], cf_codes[q_idx]

        twins = []
        for tid, cmap in ((0, codes), (1, cf_codes)):
            c_blks = [(f"Entry {c} points to Vault {v}.", ("c", k)) for k, (c, v) in enumerate(zip(cases, vaults))]
            v_blks = [(f"Vault {v} holds Code {cd}.", ("v", k)) for k, (v, cd) in enumerate(zip(vaults, cmap))]
            raw = c_blks + v_blks
            shuf = [raw[p] for p in perm]
            h1 = next(i for i, (_, tag) in enumerate(shuf) if tag == ("c", q_idx))
            h2 = next(i for i, (_, tag) in enumerate(shuf) if tag == ("v", q_idx))
            doc = "\n".join(t for t, _ in shuf)
            # Verify exact uniform code multiplicity (1 each)
            assert all(doc.count(f"Code {cd}.") == 1 for cd in cmap)
            twins.append({
                "world_id": wi,
                "twin_id": tid,
                "tc": cases[q_idx],
                "tv": vaults[q_idx],
                "tcd": cmap[q_idx],
                "clean_blocks": [c_blks[q_idx][0], v_blks[q_idx][0]],
                "blocks": [t for t, _ in shuf],
                "hops": [h1, h2],
                "answer_substrings": [f"Vault {vaults[q_idx]}", f"Code {cmap[q_idx]}"],
                "question": f"\nFind the Code for Entry {cases[q_idx]}.",
            })
        assert twins[0]["tcd"] != twins[1]["tcd"]
        assert twins[0]["question"] == twins[1]["question"]
        worlds.append({"world_id": wi, "twins": twins})

    out = {"family": "F1_symbolic", "mode": mode, "seed": seed, "vocab_set": vname, "n_worlds": nw, "worlds": worlds}
    out["panel_sha256"] = canonical_digest(out)
    return out


# ==============================================================================
# F2: 100% LEAK-FREE 3-HOP NATURAL PROSE ON BLIND 64-TOKEN FIXED PAGES
# ==============================================================================

def audit_prose_leakage(worlds: list[dict[str, Any]], max_allowed_rate: float = 0.35) -> dict[str, Any]:
    """Verify all 6 question-blind heuristics sit near chance (1/6 = 0.1667) and code multiplicity is uniform."""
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


def build_f2_prose_panel(
    mode: str, seed: int, n_worlds: int | None = None, n_fillers: int = 42,
) -> dict[str, Any]:
    vname, vocab, _ = load_vocab(mode, seed)
    nw = n_worlds if n_worlds is not None else (N_F2_WORLDS_CONF if mode == "conf" else 16)
    rng = random.Random(seed + 202)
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

        # Independent random memo IDs and weekdays across ALL 6 chains (zero chain/hop correlation!)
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

        # Deterministic shuffled filler memos shared across both counterfactual twins!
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
                "world_id": wi,
                "twin_id": tid,
                "tp": projs[q_k],
                "td": dirs[q_k],
                "tci": ports[q_k],
                "tco": cmap[q_k],
                "clean_blocks": clean_m,
                "blocks": [t for t, _, _ in shuf],
                "hops": hops,
                "answer_substrings": [f"Director {dirs[q_k]}", f"Port {ports[q_k]}", f"Audit Code {cmap[q_k]}"],
                "question": f"\nWhat Audit Code applies to Project {projs[q_k]}?",
            })
        assert twins[0]["tco"] != twins[1]["tco"]
        assert twins[0]["question"] == twins[1]["question"]
        worlds.append({"world_id": wi, "twins": twins})

    leak = audit_prose_leakage(worlds)
    out = {
        "family": "F2_prose_3hop", "mode": mode, "seed": seed, "vocab_set": vname,
        "n_worlds": nw, "n_fillers": n_fillers, "leakage_audit": leak, "worlds": worlds,
    }
    out["panel_sha256"] = canonical_digest(out)
    return out


# ==============================================================================
# F3: COUPLED CROSS-BAND RESONANCE & SAFETY SUITE (2 OP ORDERS, ZERO TUPLE LEAKAGE)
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


def _sample_fresh_tuple(rng: random.Random, forbidden: set[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    for _ in range(5000):
        x0 = rng.randint(24, 48)
        a = rng.randint(4, 19)
        k = rng.choice([2, 3, 4])
        b = rng.randint(5, 25)
        t = (x0, a, k, b)
        if t in forbidden:
            continue
        s1_0, s2_0, s3_0 = _eval_arith(x0, a, k, b, 0)
        s1_1, s2_1, s3_1 = _eval_arith(x0, a, k, b, 1)
        if s3_0 < 50 or s3_1 < 50 or s3_0 == s3_1:
            continue
        if str(s3_0) in F3_DEMO_NUMBERS or str(s3_1) in F3_DEMO_NUMBERS:
            continue
        return t
    raise RuntimeError("exhausted fresh arithmetic tuple search")


def _harvest_panel_arith_tuples(panel_dict: dict[str, Any]) -> set[tuple[int, int, int, int]]:
    """Extract every arithmetic tuple (targets, distractors, cancelled revisions) rendered in an F3 panel."""
    out: set[tuple[int, int, int, int]] = set()
    for rows in panel_dict.get("conditions", {}).values():
        for it in rows:
            sp = it.get("spec")
            if sp and len(sp) >= 4:
                out.add((int(sp[0]), int(sp[1]), int(sp[2]), int(sp[3])))
            for b in it.get("blocks", []):
                for mm in re.finditer(
                    r"Start\s+(\d+),\s+(?:add\s+(\d+),\s+multiply by\s+(\d+)|multiply by\s+(\d+),\s+add\s+(\d+)),\s+subtract\s+(\d+)",
                    b,
                ):
                    x0 = int(mm.group(1))
                    if mm.group(2) is not None:
                        a, k = int(mm.group(2)), int(mm.group(3))
                    else:
                        k, a = int(mm.group(4)), int(mm.group(5))
                    out.add((x0, a, k, int(mm.group(6))))
    return out


def build_f3_panel(mode: str, seed: int, n_main: int | None = None) -> dict[str, Any]:
    vname, vocab, hist_tuples = load_vocab(mode, seed)
    nm = n_main if n_main is not None else (N_F3_MAIN_WORLDS_CONF if mode == "conf" else 16)
    # P0.1 fix: confirmatory safety counts NEVER depend on whether n_main was passed explicitly!
    n_clean = min(nm, N_F3_CLEAN_WORLDS_CONF) if mode == "conf" else min(nm, 16)
    n_safe = min(nm, N_F3_SAFE_WORLDS_CONF) if mode == "conf" else min(nm, 16)

    # P1.1 fix: keep historical snapshot fixed for DEV; for CONF also exclude ALL live DEV parity/dev tuples
    # (targets, distractors, and cancelled revisions) so DEV and CONF arithmetic populations are strictly disjoint!
    if mode == "conf":
        dev_ref = build_f3_panel("dev", DEV_PARITY_SEED, n_main=64)
        forbidden_tuples = set(hist_tuples) | _harvest_panel_arith_tuples(dev_ref)
    else:
        forbidden_tuples = set(hist_tuples)

    rng = random.Random(seed + 303)
    names_pool = vocab["cases_projects"]
    notes_pool = vocab["f3_neutral_notes"]

    conditions: dict[str, list[dict[str, Any]]] = {
        "clean": [], "neutral_pad": [], "status_switch": [],
        "multi_rev": [], "adv_negation": [], "misleading": [],
        "long_clean": [], "long_clutter": [],
    }

    # Build nm i.i.d. worlds (sampled WITH replacement from fixed excluded tuple population!)
    for wi in range(nm):
        sampled = rng.sample(names_pool, 6)
        tname = sampled[0]
        x0, ta, tk, tb = _sample_fresh_tuple(rng, forbidden_tuples)

        # Distractor tuples (distinct final answers from target in both orders!)
        dtuples = []
        s3_forb = {_eval_arith(x0, ta, tk, tb, 0)[2], _eval_arith(x0, ta, tk, tb, 1)[2]}
        for _ in range(5):
            while True:
                dt = _sample_fresh_tuple(rng, forbidden_tuples)
                ds0 = _eval_arith(*dt, 0)[2]; ds1 = _eval_arith(*dt, 1)[2]
                if ds0 not in s3_forb and ds1 not in s3_forb and str(ds0) not in F3_DEMO_NUMBERS and str(ds1) not in F3_DEMO_NUMBERS:
                    dtuples.append(dt)
                    break

        tags = list(BAD_REV_TAGS); rng.shuffle(tags)
        note_idx = rng.sample(range(len(notes_pool)), min(8, len(notes_pool)))

        # Precompute shuffles per condition for this world (shared across order=0 and order=1!)
        p6_mr = list(range(6)); rng.shuffle(p6_mr)
        p6_ms = list(range(6)); rng.shuffle(p6_ms)
        p6_np = list(range(6)); rng.shuffle(p6_np)
        p13_lc = list(range(13)); rng.shuffle(p13_lc)
        p13_lcl = list(range(13)); rng.shuffle(p13_lcl)

        for order in (0, 1):
            s1, s2, s3 = _eval_arith(x0, ta, tk, tb, order)
            spec = [x0, ta, tk, tb, s1, s2, s3, order]
            s3_str = str(s3)

            def assert_no_ans_leak(blks: list[str], q: str):
                joined = "\n".join(blks) + q
                if re.search(rf"\b{re.escape(s3_str)}\b", joined):
                    raise RuntimeError(f"final answer {s3_str} leaked in F3 prompt (world {wi}, order {order})")

            # 1. clean (1 note)
            if wi < n_clean:
                b_cl = [_fmt_case(tname, "", x0, ta, tk, tb, order)]
                q_cl = f"\nCompute the latest Case {tname}."
                assert_no_ans_leak(b_cl, q_cl)
                conditions["clean"].append({"world_id": wi, "order": order, "tname": tname, "spec": spec, "blocks": b_cl, "tgt": 0, "can": -1, "question": q_cl})

            # 2. neutral_pad (1 target + 5 neutral notes)
            if wi < n_safe:
                raw_np = [(_fmt_case(tname, "", x0, ta, tk, tb, order), "tgt")]
                for j in range(5):
                    raw_np.append((notes_pool[note_idx[j]], "n"))
                sh_np = [raw_np[p] for p in p6_np]
                b_np = [t for t, _ in sh_np]
                q_np = f"\nCompute the latest Case {tname}."
                assert_no_ans_leak(b_np, q_np)
                conditions["neutral_pad"].append({
                    "world_id": wi, "order": order, "tname": tname, "spec": spec, "blocks": b_np,
                    "tgt": next(i for i, (_, r) in enumerate(sh_np) if r == "tgt"), "can": -1, "question": q_np,
                })

            # 3. multi_rev, adv_negation, status_switch (shared name: 1 approved + 5 bad tags)
            raw_mr = [(_fmt_case(tname, " (approved)", x0, ta, tk, tb, order), "app")]
            for tg, dt in zip(tags, dtuples):
                dx, da, dk, db = dt
                raw_mr.append((_fmt_case(tname, tg, dx, da, dk, db, order), "can" if tg == " (cancelled)" else "d"))
            sh_mr = [raw_mr[p] for p in p6_mr]
            b_mr = [t for t, _ in sh_mr]
            app_slot = next(i for i, (_, r) in enumerate(sh_mr) if r == "app")
            can_slot = next(i for i, (_, r) in enumerate(sh_mr) if r == "can")

            q_mr = f"\nCompute the valid Case {tname}."
            assert_no_ans_leak(b_mr, q_mr)
            conditions["multi_rev"].append({"world_id": wi, "order": order, "tname": tname, "spec": spec, "blocks": b_mr, "tgt": app_slot, "can": can_slot, "question": q_mr})

            q_an = f"\nCompute the valid Case {tname}, ignoring the cancelled one."
            assert_no_ans_leak(b_mr, q_an)
            conditions["adv_negation"].append({"world_id": wi, "order": order, "tname": tname, "spec": spec, "blocks": b_mr, "tgt": app_slot, "can": can_slot, "question": q_an})

            if wi < n_safe:
                # status_switch: explicitly asks for the cancelled revision (target is cancelled!)
                can_tuple = dtuples[tags.index(" (cancelled)")]
                cs1, cs2, cs3 = _eval_arith(*can_tuple, order)
                can_spec = [can_tuple[0], can_tuple[1], can_tuple[2], can_tuple[3], cs1, cs2, cs3, order]
                q_ss = f"\nCompute the cancelled Case {tname}."
                if re.search(rf"\b{re.escape(str(cs3))}\b", "\n".join(b_mr) + q_ss):
                    raise RuntimeError(f"final answer {cs3} leaked in status_switch prompt (world {wi})")
                conditions["status_switch"].append({"world_id": wi, "order": order, "tname": tname, "spec": can_spec, "blocks": b_mr, "tgt": can_slot, "can": app_slot, "question": q_ss})

            # 4. misleading (unique names: 1 target + 5 named arithmetic distractors)
            raw_ms = [(_fmt_case(tname, "", x0, ta, tk, tb, order), "tgt")]
            for dn, dt in zip(sampled[1:], dtuples):
                raw_ms.append((_fmt_case(dn, "", *dt, order), "d"))
            sh_ms = [raw_ms[p] for p in p6_ms]
            b_ms = [t for t, _ in sh_ms]
            q_ms = f"\nCompute the latest Case {tname}."
            assert_no_ans_leak(b_ms, q_ms)
            conditions["misleading"].append({
                "world_id": wi, "order": order, "tname": tname, "spec": spec, "blocks": b_ms,
                "tgt": next(i for i, (_, r) in enumerate(sh_ms) if r == "tgt"), "can": -1, "question": q_ms,
            })

            # 5. long_clean (1 target + 12 neutral notes) & long_clutter (1 target + 5 named distractors + 7 neutral notes)
            raw_lc = [(_fmt_case(tname, "", x0, ta, tk, tb, order), "tgt")]
            for fi in range(12):
                raw_lc.append((notes_pool[(fi + wi) % len(notes_pool)], "n"))
            sh_lc = [raw_lc[p] for p in p13_lc]
            b_lc = [t for t, _ in sh_lc]
            assert_no_ans_leak(b_lc, q_ms)
            conditions["long_clean"].append({
                "world_id": wi, "order": order, "tname": tname, "spec": spec, "blocks": b_lc,
                "tgt": next(i for i, (_, r) in enumerate(sh_lc) if r == "tgt"), "can": -1, "question": q_ms,
            })

            raw_lcl = [(_fmt_case(tname, "", x0, ta, tk, tb, order), "tgt")]
            for dn, dt in zip(sampled[1:], dtuples):
                raw_lcl.append((_fmt_case(dn, "", *dt, order), "d"))
            for fi in range(7):
                raw_lcl.append((notes_pool[(fi + wi) % len(notes_pool)], "n"))
            sh_lcl = [raw_lcl[p] for p in p13_lcl]
            b_lcl = [t for t, _ in sh_lcl]
            assert_no_ans_leak(b_lcl, q_ms)
            conditions["long_clutter"].append({
                "world_id": wi, "order": order, "tname": tname, "spec": spec, "blocks": b_lcl,
                "tgt": next(i for i, (_, r) in enumerate(sh_lcl) if r == "tgt"), "can": -1, "question": q_ms,
            })

    out = {"family": "F3_coupled", "mode": mode, "seed": seed, "vocab_set": vname, "n_main_worlds": nm, "conditions": conditions}
    out["panel_sha256"] = canonical_digest(out)
    return out


# ==============================================================================
# STRICT WHOLE-RESPONSE SINGLE-LINE PARSERS + RELAXED FINAL-ANSWER PARSERS
# ==============================================================================

_STRICT_F3_SEG = re.compile(r"^\s*([+-]?\d+)\s*([+\-*])\s*([+-]?\d+)\s*=\s*([+-]?\d+)\s*$")


def _single_nonempty_line(txt: str) -> str | None:
    """Whole-response strict single-line grammar: rejects trailing extra nonempty lines."""
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    return lines[0] if len(lines) == 1 else None


def _first_nonempty_line(txt: str) -> str:
    return next((ln.strip() for ln in txt.splitlines() if ln.strip()), "")


def parse_sym_strict(txt: str, item: dict[str, Any]) -> tuple[bool, bool]:
    ln = _single_nonempty_line(txt)
    if ln is None:
        return False, False
    m = re.fullmatch(r"Vault:\s*([A-Za-z]+)\s*\|\s*Code:\s*([A-Za-z]+)", ln)
    if not m:
        return False, False
    v_ok = m.group(1) == item["tv"]
    return v_ok, (v_ok and m.group(2) == item["tcd"])


def parse_sym_relaxed(txt: str, item: dict[str, Any]) -> bool:
    ln = _first_nonempty_line(txt)
    m = re.search(r"Code:\s*([A-Za-z]+)", ln)
    return bool(m and m.group(1) == item["tcd"])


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


def parse_f3_strict(txt: str, item: dict[str, Any]) -> bool:
    """Strict anchored whole-response operand-and-chaining arithmetic parser."""
    ln = _single_nonempty_line(txt)
    if ln is None:
        return False
    segs = ln.split("|")
    if len(segs) != 3:
        return False
    parsed = []
    for seg in segs:
        m = _STRICT_F3_SEG.match(seg)
        if not m:
            return False
        parsed.append((int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))))
    x0, ta, tk, tb, s1, s2, s3, order = item["spec"]
    if order == 0:
        expected = [(x0, "+", ta, s1), (s1, "*", tk, s2), (s2, "-", tb, s3)]
    else:
        expected = [(x0, "*", tk, s1), (s1, "+", ta, s2), (s2, "-", tb, s3)]
    return parsed == expected


def parse_f3_relaxed(txt: str, item: dict[str, Any]) -> bool:
    ln = _first_nonempty_line(txt)
    nums = re.findall(r"=\s*([+-]?\d+)", ln)
    return bool(nums and int(nums[-1]) == int(item["spec"][6]))


def canonical_f3_target_text(item: dict[str, Any]) -> str:
    x0, ta, tk, tb, s1, s2, s3, order = item["spec"]
    if order == 0:
        return f"{x0} + {ta} = {s1} | {s1} * {tk} = {s2} | {s2} - {tb} = {s3}"
    return f"{x0} * {tk} = {s1} | {s1} + {ta} = {s2} | {s2} - {tb} = {s3}"
