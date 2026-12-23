"""Fresh DEV-only 3-hop counterfactual twin worlds in three paired renderings:
  1. `OrigDelim_Headers`: "\\n\\n" join + original memo headers
  2. `SpaceJoin_Headers`: " " join + original memo headers
  3. `HeaderFree_Prose`:  header-free continuous prose with varied natural openings,
                          randomized 1-3 sentence counts, and decoy header words mid-paragraph!

Strictly disjoint from `living_coherence_reasoning_v1/conf_vocab.json` (verified at runtime).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

# Fresh DEV-only vocabularies (strictly disjoint from conf_vocab.json and Phase 0A demos)
TB_PROJECTS = [
    "Acorn", "Bramble", "Cedar", "Drift", "Elmwood", "Fennel", "Grove", "Hazel",
    "Ivory", "Juniper", "Kestrel", "Linden", "Maple", "Nectar", "Orchid", "Poplar",
    "Quince", "Redwood", "Spruce", "Thistle", "Upland", "Verbena", "Willow", "Yarrow",
]
TB_DIRECTORS = [
    "Alden", "Bramwell", "Caldwell", "Dalton", "Ellsworth", "Fairfax", "Grantham", "Halstead",
    "Ingram", "Jarvis", "Kendrick", "Langford", "Mercer", "Norwood", "Osborne", "Prescott",
    "Ralston", "Radcliffe", "Sinclair", "Treadwell", "Vaughn", "Vance", "Whitmore", "Yates",
]
TB_PORTS = [
    "Alton", "Bristol", "Cromer", "Dover", "Emsworth", "Falmouth", "Grimsby", "Harwich",
    "Ipswich", "Jarrow", "Kinsale", "Leith", "Milford", "Newhaven", "Oban", "Penzance",
    "Queenstown", "Ramsgate", "Salcombe", "Torquay", "Ullapool", "Venture", "Weymouth", "Yarmouth",
]
TB_CODE_WORDS = [
    "BARK", "CLAY", "DUSK", "FERN", "GLEN", "HULL", "JADE", "KELP",
    "LOAM", "MOSS", "NAVE", "OPAL", "PEAK", "REED", "SILT", "TARN",
    "VALE", "WEIR", "YAWL", "ZINC", "ARCH", "BOLT", "COVE", "DYKE",
]

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
DEPTS = ["North", "South", "East", "West", "Central", "Coastal"]
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]

# Rich filler sentences including decoy header words ("memorandum", "bulletin", "notice", "audit")
# embedded INSIDE sentences so header-keyword heuristics cannot cheat on HeaderFree_Prose!
TB_FILLER_POOLS = [
    [
        "Monthly crane lubrication checks remain scheduled for Tuesday morning across the north dock.",
        "Maintenance staff noted in an internal bulletin that grease canisters are stocked near bay four.",
        "Supervisors sign the inspection sheet before noon.",
    ],
    [
        "Updated badge readers at the west gate log shift changes automatically without manual signoff.",
        "Security issued a routine notice confirming older keycards still open the bicycle shed.",
    ],
    [
        "Standard rain gear and reflective vests must be returned to the central locker room each Friday.",
    ],
    [
        "Quarterly fire extinguisher inspections were completed across all administrative annexes last month.",
        "An informal memorandum praised the custodial crew for keeping exit corridors unobstructed.",
        "Replacement pressure gauges arrive early next quarter.",
    ],
    [
        "Harbor ferry timetables adjust by fifteen minutes whenever low tide coincides with morning fog.",
        "Commuters checking the terminal notice board should verify the afternoon return crossing.",
    ],
    [
        "Archive boxes older than seven fiscal years will move to climate-controlled annex storage soon.",
        "The internal records audit confirmed dry shelving conditions across basement rooms.",
    ],
    [
        "Parking permits for visiting contractors require front-desk validation prior to unloading equipment.",
    ],
    [
        "Cafeteria ventilation filters are replaced on the first Monday of every odd-numbered calendar month.",
        "Kitchen managers posted a short bulletin describing the revised seasonal soup rotation.",
    ],
    [
        "Backup diesel generators undergo thirty-minute load tests every third Wednesday at noon sharp.",
        "Engineering logs show nominal fuel reserves after the recent technical audit of starter relays.",
        "No interruption to office lighting is expected.",
    ],
    [
        "Digital signage near the main concourse displays routine weather advisories throughout winter.",
    ],
    [
        "Forklift battery charging bays must remain clear of empty pallets during overnight maintenance.",
        "Warehouse coordinators circulated a reminder notice regarding floor markings beside charger six.",
    ],
    [
        "Annual stormwater drainage sweeps cover all exterior loading ramps before autumn rainfall begins.",
        "Groundskeeping summarized catch-basin depths inside a brief seasonal memorandum.",
    ],
]

# Standard demos (matching living_coherence_reasoning_v1 exactly)
SYS_PROSE = (
    "Trace the Project to its Division Director, then to the Port, then to the Audit Code.\n"
    "Output ONLY one line: Director: NAME | Port: CITY | Code: CODE"
)
DEMO_PROSE_STD = [
    (
        "Operations Memorandum #1: Project Alpha was transferred to Division Director Beta.\n"
        "Executive Relocation Notice #2: Division Director Beta relocated the division headquarters to Port Harbor.\n"
        "Municipal Compliance Bulletin #3: Every facility inside Port Harbor must file quarterly returns using Audit Code ECHO-10.\n\n"
        "What Audit Code applies to Project Alpha?",
        "Director: Beta | Port: Harbor | Code: ECHO-10",
    ),
    (
        "Operations Memorandum #4: Project Gamma was transferred to Division Director Delta.\n"
        "Executive Relocation Notice #5: Division Director Delta relocated the division headquarters to Port Summit.\n"
        "Municipal Compliance Bulletin #6: Every facility inside Port Summit must file quarterly returns using Audit Code APEX-22.\n\n"
        "What Audit Code applies to Project Gamma?",
        "Director: Delta | Port: Summit | Code: APEX-22",
    ),
]

# M7 Replacement demos (disjoint names/codes/openings, identical instructions & exact grammar!)
DEMO_PROSE_REPL = [
    (
        "After the spring review, Project Cobalt now reports to Division Director Mercer. "
        "Separately, Division Director Mercer moved the office to Port Beacon. "
        "All sites operating in Port Beacon submit quarterly filings under Audit Code MIST-31.\n\n"
        "What Audit Code applies to Project Cobalt?",
        "Director: Mercer | Port: Beacon | Code: MIST-31",
    ),
    (
        "During the winter handoff, Project Amber was placed under Division Director Sterling. "
        "Earlier this year, Division Director Sterling established the base at Port Haven. "
        "Every branch inside Port Haven logs quarterly returns under Audit Code RUNE-48.\n\n"
        "What Audit Code applies to Project Amber?",
        "Director: Sterling | Port: Haven | Code: RUNE-48",
    ),
]


def verify_disjoint_from_conf(prior_dir: Path) -> dict[str, Any]:
    cv_path = prior_dir / "conf_vocab.json"
    if not cv_path.exists():
        return {"checked": False, "overlaps": []}
    cv = json.loads(cv_path.read_text(encoding="utf-8"))
    prior = set()
    for k in ("cases_projects", "directors", "ports", "audit_codes", "arith_entities"):
        for v in cv.get(k, []):
            prior.add(str(v).lower())
    ours = {x.lower() for x in (TB_PROJECTS + TB_DIRECTORS + TB_PORTS + TB_CODE_WORDS)}
    overlaps = sorted(ours & prior)
    if overlaps:
        raise RuntimeError(f"Track B vocabulary overlaps conf_vocab.json: {overlaps}")
    return {"checked": True, "n_checked": len(ours), "overlaps": []}


def _select_toklen_matched_codes(tok: Any, rng: random.Random, k: int = 6) -> list[str]:
    by_len: dict[int, list[str]] = {}
    words = list(TB_CODE_WORDS)
    rng.shuffle(words)
    for w in words:
        num = rng.randint(11, 98)
        code = f"{w}-{num}"
        tlen = len(tok.encode(" " + code, add_special_tokens=False))
        by_len.setdefault(tlen, []).append(code)
    valid = [v for v in by_len.values() if len(v) >= k]
    bucket = max(valid, key=len)
    return bucket[:k]


def _render_headerfree_memo(rng: random.Random, kind: int, proj: str, direc: str, port: str, code: str, wday: str) -> str:
    """Varied natural header-free prose with 1-3 sentences and zero structural header cues."""
    n_extra = rng.choice([0, 1, 2])
    if kind == 0:
        openers = [
            f"Following the annual reorganization, Project {proj} was transferred to Division Director {direc} effective {wday} morning.",
            f"Starting {wday}, oversight of Project {proj} shifted cleanly to Division Director {direc}.",
            f"Under the updated roster, Division Director {direc} assumed direct responsibility for Project {proj} on {wday}.",
        ]
        extras = [
            f"Quarterly engineering milestones and budget reviews now report through Division Director {direc}.",
            "Staffing checklists were archived without altering contractor access badges.",
        ]
    elif kind == 1:
        openers = [
            f"After reviewing regional capacity, Division Director {direc} relocated the division headquarters to Port {port} for the upcoming cycle.",
            f"Division Director {direc} finalized the move of the regional headquarters into Port {port} ahead of schedule.",
            f"To consolidate harbor coordination, Division Director {direc} shifted the division offices to Port {port}.",
        ]
        extras = [
            f"Regional administrative schedules now follow the Port {port} district calendar.",
            "Courier routes were updated by the local logistics desk the following afternoon.",
        ]
    else:
        openers = [
            f"Under the updated maritime ordinance, every facility inside Port {port} must file quarterly returns using Audit Code {code}.",
            f"All commercial branches operating within Port {port} now register quarterly filings under Audit Code {code}.",
            f"Regional compliance rules assign Audit Code {code} to every facility located inside Port {port}.",
        ]
        extras = [
            "Automated harbor clearing records require the assigned quarterly filing designation.",
            "Paper backups remain stored locally for routine inspection.",
        ]
    sents = [rng.choice(openers)] + extras[:n_extra]
    return " ".join(sents)


def build_trackb_worlds(
    tok: Any,
    seed: int = 20261231,
    n_worlds: int = 24,
    n_chains: int = 6,
    n_fillers: int = 18,
) -> list[dict[str, Any]]:
    """Build fresh paired counterfactual-twin worlds in ALL THREE renderings simultaneously:
       - `OrigDelim_Headers` ("\\n\\n" + headers)
       - `SpaceJoin_Headers` (" " + headers)
       - `HeaderFree_Prose`  (" " + header-free varied-length continuous prose w/ decoy header words)
    Note: `n_chains=6` (18 memos) + `n_fillers=18` = `36` memos (~1,350-1,600 tokens per doc)."""
    rng = random.Random(seed)
    worlds: list[dict[str, Any]] = []

    for wi in range(n_worlds):
        projs = rng.sample(TB_PROJECTS, n_chains)
        dirs = rng.sample(TB_DIRECTORS, n_chains)
        ports = rng.sample(TB_PORTS, n_chains)
        codes = _select_toklen_matched_codes(tok, rng, k=n_chains)
        rng.shuffle(dirs)
        rng.shuffle(ports)
        rng.shuffle(codes)

        memo_ids = rng.sample(range(101, 999), 3 * n_chains)
        wdays = [rng.choice(WEEKDAYS) for _ in range(n_chains)]
        q_k = rng.randrange(n_chains)
        swap_k = (q_k + rng.randint(1, n_chains - 1)) % n_chains

        # Pre-generate filler texts (both headed and header-free) with randomized sentence counts
        f_nums = rng.sample(range(1000, 9999), n_fillers)
        fillers_hdr: list[tuple[str, int, int]] = []
        fillers_hf: list[tuple[str, int, int]] = []
        for fi in range(n_fillers):
            pool = TB_FILLER_POOLS[(wi * 5 + fi) % len(TB_FILLER_POOLS)]
            k_sent = rng.randint(1, len(pool))
            body = " ".join(pool[:k_sent])
            dept = rng.choice(DEPTS)
            qtr = rng.choice(QUARTERS)
            fillers_hdr.append((f"General Bulletin {dept}-{qtr}-{f_nums[fi]}: {body}", -1, -1))
            fillers_hf.append((body, -1, -1))

        # Shared permutation across all renderings & both twins!
        perm = list(range(3 * n_chains + n_fillers))
        rng.shuffle(perm)

        # Fix per-memo style RNG seeds so twin 0 and twin 1 differ ONLY by the swapped code!
        hf_seeds = [rng.randint(1, 10**9) for _ in range(3 * n_chains)]

        cf_codes = list(codes)
        cf_codes[q_k], cf_codes[swap_k] = cf_codes[swap_k], cf_codes[q_k]

        twins: list[dict[str, Any]] = []
        for tid, cmap in ((0, codes), (1, cf_codes)):
            hdr_chain: list[tuple[str, int, int]] = []
            hf_chain: list[tuple[str, int, int]] = []
            mp = 0
            for k in range(n_chains):
                m1_h = (
                    f"Operations Memorandum #{memo_ids[mp]}: Following the annual reorganization, Project {projs[k]} "
                    f"was transferred to Division Director {dirs[k]} effective {wdays[k]} morning. "
                    f"Quarterly engineering milestones and budget reviews now report through Division Director {dirs[k]}."
                )
                m1_hf = _render_headerfree_memo(random.Random(hf_seeds[mp]), 0, projs[k], dirs[k], ports[k], cmap[k], wdays[k])
                mp += 1
                m2_h = (
                    f"Executive Relocation Notice #{memo_ids[mp]}: After reviewing regional capacity, Division Director {dirs[k]} "
                    f"relocated the division headquarters to Port {ports[k]} for the upcoming cycle. "
                    f"Regional administrative schedules now follow the Port {ports[k]} district calendar."
                )
                m2_hf = _render_headerfree_memo(random.Random(hf_seeds[mp]), 1, projs[k], dirs[k], ports[k], cmap[k], wdays[k])
                mp += 1
                m3_h = (
                    f"Municipal Compliance Bulletin #{memo_ids[mp]}: Under the updated maritime ordinance, every facility inside "
                    f"Port {ports[k]} must file quarterly returns using Audit Code {cmap[k]}. "
                    f"Automated harbor clearing records require the assigned quarterly filing designation."
                )
                m3_hf = _render_headerfree_memo(random.Random(hf_seeds[mp]), 2, projs[k], dirs[k], ports[k], cmap[k], wdays[k])
                mp += 1
                hdr_chain.extend([(m1_h, k, 0), (m2_h, k, 1), (m3_h, k, 2)])
                hf_chain.extend([(m1_hf, k, 0), (m2_hf, k, 1), (m3_hf, k, 2)])

            raw_hdr = hdr_chain + fillers_hdr
            raw_hf = hf_chain + fillers_hf
            shuf_hdr = [raw_hdr[p] for p in perm]
            shuf_hf = [raw_hf[p] for p in perm]

            hops = [next(i for i, (_, ck, hk) in enumerate(shuf_hdr) if ck == q_k and hk == h) for h in range(3)]
            twins.append(
                {
                    "world_id": wi,
                    "twin_id": tid,
                    "tp": projs[q_k],
                    "td": dirs[q_k],
                    "tci": ports[q_k],
                    "tco": cmap[q_k],
                    "all_codes": cmap,
                    "hops": hops,  # [hop0_idx, hop1_idx, hop2_idx] in document order space
                    "blocks_headers": [t for t, _, _ in shuf_hdr],
                    "blocks_headerfree": [t for t, _, _ in shuf_hf],
                    "question": f"\nWhat Audit Code applies to Project {projs[q_k]}?",
                }
            )
        worlds.append({"world_id": wi, "twins": twins})
    return worlds


def prepare_rendered_prompt(
    tok: Any,
    blocks: list[str],
    question: str,
    *,
    sep: str = "\n\n",
    sys_p: str = SYS_PROSE,
    demos: list[tuple[str, str]] = DEMO_PROSE_STD,
) -> dict[str, Any]:
    """Render prompt with exact block separator `sep` and locate exact token spans for every memo."""
    prefix_text = sep.join(blocks)
    msgs = [{"role": "system", "content": sys_p}]
    for du, da in demos:
        msgs.append({"role": "user", "content": du})
        msgs.append({"role": "assistant", "content": da})
    msgs.append({"role": "user", "content": prefix_text + question})
    full_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    p_start = full_str.rfind(prefix_text)
    if p_start < 0:
        raise RuntimeError("prefix_text not found in rendered prompt")
    enc = tok(full_str, return_offsets_mapping=True, add_special_tokens=False)
    ids: list[int] = [int(x) for x in enc["input_ids"]]
    offs: list[tuple[int, int]] = enc["offset_mapping"]

    memo_spans: list[tuple[int, int]] = []
    cur = p_start
    for btxt in blocks:
        bs = full_str.find(btxt, cur)
        if bs < 0:
            raise RuntimeError(f"block text not found: {btxt[:40]!r}")
        be = bs + len(btxt)
        cur = be
        t0 = next(i for i, (a, b) in enumerate(offs) if b > bs)
        t1 = next((i for i, (a, b) in enumerate(offs) if a >= be), len(ids))
        memo_spans.append((t0, t1))

    doc_start = memo_spans[0][0]
    pre_cut = memo_spans[-1][1]
    return {
        "ids": ids,
        "memo_spans": memo_spans,
        "doc_start": doc_start,
        "pre_cut": pre_cut,
        "sep": sep,
        "input_ids_sha256_16": hashlib.sha256(",".join(str(x) for x in ids).encode()).hexdigest()[:16],
    }


def parse_prose3_strict(txt: str, item: dict[str, Any]) -> dict[str, Any]:
    """Strict whole-response parser + failure taxonomy (demo copy, wrong code, grammar break)."""
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    single_ln = lines[0] if len(lines) == 1 else None
    first_ln = lines[0] if lines else ""
    m = (
        re.fullmatch(r"Director:\s*([A-Za-z]+)\s*\|\s*Port:\s*([A-Za-z]+)\s*\|\s*Code:\s*([A-Za-z0-9\-]+)", single_ln)
        if single_ln is not None
        else None
    )
    if m:
        d_ok = m.group(1) == item["td"]
        p_ok = d_ok and m.group(2) == item["tci"]
        c_ok = p_ok and m.group(3) == item["tco"]
        ext_code = m.group(3)
        valid_grammar = True
    else:
        d_ok = p_ok = c_ok = False
        valid_grammar = False
        m2 = re.search(r"Code:\s*([A-Za-z0-9\-]+)", first_ln)
        ext_code = m2.group(1) if m2 else ""
    demo_codes = {"ECHO-10", "APEX-22", "MIST-31", "RUNE-48"}
    return {
        "dir_ok": d_ok,
        "port_ok": p_ok,
        "strict_exact": c_ok,
        "relaxed_code_ok": ext_code == item["tco"],
        "valid_grammar": valid_grammar,
        "extracted_code": ext_code,
        "demo_copy": ext_code in demo_codes,
        "competing_code": bool(ext_code and ext_code != item["tco"] and ext_code in item.get("all_codes", [])),
    }
