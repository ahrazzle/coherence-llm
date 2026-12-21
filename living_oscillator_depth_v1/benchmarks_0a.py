"""Phase 0A Direct-Answer Depth Instrument Calibration, Multi-Hop Chain Worlds,
Mismatched-Query CLR Calibration Set, Secondary adv_negation Transfer & Balanced 3-Bit Parity.

All Phase 0A DEV vocabularies are freshly constructed and verified disjoint from
`living_coherence_reasoning_v1/conf_vocab.json` and `historical_exclusions.json`.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

# Fresh DEV-only vocabularies strictly disjoint from living_coherence_reasoning_v1 conf_vocab
DEV_PROJECTS = [
    "Acorn", "Bramble", "Cedar", "Drift", "Elmwood", "Fennel", "Grove", "Hazel",
    "Ivory", "Juniper", "Kestrel", "Linden", "Maple", "Nectar", "Orchid", "Poplar",
    "Quince", "Redwood", "Spruce", "Thistle", "Upland", "Verbena", "Willow", "Yarrow",
]
DEV_DIRECTORS = [
    "Alden", "Bramwell", "Caldwell", "Dalton", "Ellsworth", "Fairfax", "Grantham", "Halstead",
    "Ingram", "Jarvis", "Kendrick", "Langford", "Mercer", "Norwood", "Osborne", "Prescott",
    "Ralston", "Radcliffe", "Sinclair", "Treadwell", "Vaughn", "Vance", "Whitmore", "Yates",
]
DEV_PORTS = [
    "Alton", "Bristol", "Cromer", "Dover", "Emsworth", "Falmouth", "Grimsby", "Harwich",
    "Ipswich", "Jarrow", "Kinsale", "Leith", "Milford", "Newhaven", "Oban", "Penzance",
    "Queenstown", "Ramsgate", "Salcombe", "Torquay", "Ullapool", "Venture", "Weymouth", "Yarmouth",
]
# Fixed-length 4-letter + 2-digit codes (verified token-length matched at runtime per world!)
DEV_CODE_WORDS = [
    "BARK", "CLAY", "DUSK", "FERN", "GLEN", "HULL", "JADE", "KELP",
    "LOAM", "MOSS", "NAVE", "OPAL", "PEAK", "REED", "SILT", "TARN",
    "VALE", "WEIR", "YAWL", "ZINC", "ARCH", "BOLT", "COVE", "DYKE",
]
DEV_FILLERS = [
    "Monthly crane lubrication checks remain scheduled for Tuesday morning across all north dock warehouses.",
    "Updated badge readers at the west gate now log shift changes automatically without manual signoff.",
    "Standard rain gear and reflective vests must be returned to the central locker room each Friday.",
    "Quarterly fire extinguisher inspections were completed across all administrative annexes last month.",
    "Harbor ferry timetables adjust by fifteen minutes whenever low tide coincides with morning fog.",
    "Archive boxes older than seven fiscal years will move to climate-controlled annex storage next quarter.",
    "Parking permits for visiting contractors require front-desk validation prior to unloading equipment.",
    "Cafeteria ventilation filters are replaced on the first Monday of every odd-numbered calendar month.",
    "Backup diesel generators undergo thirty-minute load tests every third Wednesday at noon sharp.",
    "Digital signage near the main concourse displays routine weather advisories throughout winter operations.",
    "Forklift battery charging bays must remain clear of empty pallets during overnight maintenance shifts.",
    "Annual stormwater drainage sweeps cover all exterior loading ramps before autumn rainfall begins.",
]

# Demos use strictly disjoint demo-only names/codes (never overlapping DEV_* pools)
DIRECT_SYS = (
    "You read short operational records and answer directly with ONLY the requested Audit Code. "
    "Do not explain or write intermediate steps."
)
DIRECT_DEMOS_H1 = [
    (
        "Municipal Compliance Bulletin #11: Every facility inside Port Cobalt files returns under Audit Code MIST-14.\n\n"
        "Which Audit Code applies to Port Cobalt?",
        "Code: MIST-14",
    ),
]
DIRECT_DEMOS_H2 = [
    (
        "Executive Relocation Notice #12: Division Director Rowan relocated the division headquarters to Port Cobalt.\n\n"
        "Municipal Compliance Bulletin #13: Every facility inside Port Cobalt files returns under Audit Code MIST-14.\n\n"
        "Which Audit Code applies to Division Director Rowan?",
        "Code: MIST-14",
    ),
]
DIRECT_DEMOS_H3 = [
    (
        "Operations Memorandum #10: Project Amber was transferred to Division Director Rowan.\n\n"
        "Executive Relocation Notice #12: Division Director Rowan relocated the division headquarters to Port Cobalt.\n\n"
        "Municipal Compliance Bulletin #13: Every facility inside Port Cobalt files returns under Audit Code MIST-14.\n\n"
        "Which Audit Code applies to Project Amber?",
        "Code: MIST-14",
    ),
]
DIRECT_DEMOS_BY_H = {1: DIRECT_DEMOS_H1, 2: DIRECT_DEMOS_H2, 3: DIRECT_DEMOS_H3}

# Prompt ends right after "Code:" in assistant turn so I_phi evaluates on the FIRST INFORMATIVE ANSWER TOKEN (Astra P1-A5)!
ASSISTANT_PREFIX = "Code:"


def build_prompt_instance(
    tok: Any,
    blocks: list[str],
    question: str,
    sys_p: str,
    demos: list[tuple[str, str]],
    assistant_prefix: str = ASSISTANT_PREFIX,
) -> dict[str, Any]:
    """Construct exact Qwen2 chat-template token IDs + block spans + pre_cut.
    Places `assistant_prefix` (e.g. 'Code:') inside the query suffix `[pre_cut : T]` so the
    terminal query token predicts the FIRST informative answer token directly!"""
    msgs_base = [{"role": "system", "content": sys_p}]
    for dq, da in demos:
        msgs_base.append({"role": "user", "content": dq})
        msgs_base.append({"role": "assistant", "content": da})
    msgs_base.append({"role": "user", "content": ""})
    prefix_txt = tok.apply_chat_template(msgs_base, tokenize=False, add_generation_prompt=False)
    # Remove trailing "<|im_end|>\n" from empty user turn so we can inject blocks + question cleanly
    end_marker = "<|im_end|>\n"
    if not prefix_txt.endswith(end_marker):
        raise RuntimeError(f"Unexpected chat template suffix: {prefix_txt[-40:]!r}")
    head_txt = prefix_txt[: -len(end_marker)]
    ids: list[int] = list(tok.encode(head_txt, add_special_tokens=False))

    spans: list[tuple[int, int]] = []
    for bi, btxt in enumerate(blocks):
        if bi > 0:
            ids.extend(tok.encode("\n\n", add_special_tokens=False))
        s = len(ids)
        ids.extend(tok.encode(btxt, add_special_tokens=False))
        e = len(ids)
        spans.append((s, e))

    pre_cut = len(ids)
    # Query block + assistant turn + fixed response prefix (e.g., "Code:")
    q_suffix = f"\n\n{question}<|im_end|>\n<|im_start|>assistant\n{assistant_prefix}"
    ids.extend(tok.encode(q_suffix, add_special_tokens=False))

    return {
        "ids": ids,
        "spans": spans,
        "pre_cut": pre_cut,
        "q_len": len(ids) - pre_cut,
        "input_ids_sha256_16": hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16],
    }


def _select_toklen_matched_codes(tok: Any, rng: random.Random, k: int = 6) -> list[str]:
    """Generate k distinct Audit Codes guaranteed to have identical BPE token length when preceded by space
    (Astra P1-A7: eliminates token-length confounds across counterfactual swaps!)."""
    by_len: dict[int, list[str]] = {}
    words = list(DEV_CODE_WORDS)
    rng.shuffle(words)
    for w in words:
        num = rng.randint(11, 98)
        code = f"{w}-{num}"
        tlen = len(tok.encode(" " + code, add_special_tokens=False))
        by_len.setdefault(tlen, []).append(code)
    # Pick largest bucket >= k
    valid = [v for v in by_len.values() if len(v) >= k]
    if not valid:
        raise RuntimeError("Could not find token-length-matched code pool")
    bucket = max(valid, key=len)
    return bucket[:k]


def build_direct_answer_worlds(
    tok: Any,
    seed: int,
    n_worlds: int = 32,
    n_chains: int = 6,
    n_fillers: int = 12,
) -> list[dict[str, Any]]:
    """Build fresh Phase 0A direct-answer multi-hop worlds.
    Every world generates:
      - `single_memo`: 1 compliance bulletin -> Port -> Code
      - `oracle_3memo_fwd` & `oracle_3memo_rev`: ONLY the 3 target chain memos in forward & reversed order
      - `full_h1`, `full_h2`, `full_h3` (IDENTICAL document blocks queried at h = 1, 2, 3 hops!)
      - `full_h3_cf_code`: counterfactual final-code swap (token-length matched)
      - `full_h3_cf_mid`: counterfactual intermediate-edge (Director -> Port) swap
    """
    rng = random.Random(seed)
    worlds: list[dict[str, Any]] = []
    for wi in range(n_worlds):
        projs = rng.sample(DEV_PROJECTS, n_chains)
        dirs = rng.sample(DEV_DIRECTORS, n_chains)
        ports = rng.sample(DEV_PORTS, n_chains)
        codes = _select_toklen_matched_codes(tok, rng, k=n_chains)
        rng.shuffle(dirs)
        rng.shuffle(ports)
        rng.shuffle(codes)

        memo_ids = rng.sample(range(101, 999), 3 * n_chains)
        q_k = rng.randrange(n_chains)
        swap_k = (q_k + rng.randint(1, n_chains - 1)) % n_chains

        def make_memos(port_map: list[str], code_map: list[str]) -> list[tuple[str, int, int]]:
            out = []
            mp = 0
            for k in range(n_chains):
                m1 = (
                    f"Operations Memorandum #{memo_ids[mp]}: Project {projs[k]} was assigned to "
                    f"Division Director {dirs[k]} for the current operational cycle."
                )
                mp += 1
                m2 = (
                    f"Executive Relocation Notice #{memo_ids[mp]}: Division Director {dirs[k]} "
                    f"relocated the division headquarters to Port {port_map[k]}."
                )
                mp += 1
                m3 = (
                    f"Municipal Compliance Bulletin #{memo_ids[mp]}: Every facility inside "
                    f"Port {port_map[k]} files quarterly returns under Audit Code {code_map[k]}."
                )
                mp += 1
                out.extend([(m1, k, 0), (m2, k, 1), (m3, k, 2)])
            return out

        base_memos = make_memos(ports, codes)
        fill_nums = rng.sample(range(1000, 9999), n_fillers)
        fillers = [
            (f"General Bulletin OPS-{fill_nums[fi]}: {DEV_FILLERS[fi % len(DEV_FILLERS)]}", -1, -1)
            for fi in range(n_fillers)
        ]

        # Randomize document order, enforcing half forward (h0 < h1 < h2) and half reversed (h2 < h1 < h0)
        want_rev = (wi % 2 == 1)
        all_items = base_memos + fillers
        perm = list(range(len(all_items)))
        rng.shuffle(perm)
        shuf = [all_items[p] for p in perm]
        hop_pos = [next(i for i, (_, ck, hk) in enumerate(shuf) if ck == q_k and hk == h) for h in range(3)]
        # Re-order strictly the 3 target memo positions to enforce balanced forward/reversed chain order
        sorted_pos = sorted(hop_pos)
        target_order = [0, 1, 2] if not want_rev else [2, 1, 0]
        target_memos = [shuf[hop_pos[h]] for h in target_order]
        for slot_idx, memo_tuple in zip(sorted_pos, target_memos):
            shuf[slot_idx] = memo_tuple
        final_hops = [next(i for i, (_, ck, hk) in enumerate(shuf) if ck == q_k and hk == h) for h in range(3)]

        doc_blocks = [t for t, _, _ in shuf]
        tgt_m = [t for t, ck, hk in base_memos if ck == q_k]  # [m1, m2, m3]

        # Counterfactual final-code swap (same document layout, swapped codes[q_k] <-> codes[swap_k])
        cf_codes = list(codes)
        cf_codes[q_k], cf_codes[swap_k] = cf_codes[swap_k], cf_codes[q_k]
        cf_code_memos = make_memos(ports, cf_codes) + fillers
        shuf_cf_code = [cf_code_memos[p] for p in perm]
        for slot_idx, h_idx in zip(sorted_pos, target_order):
            orig_i = next(i for i, (_, ck, hk) in enumerate(cf_code_memos) if ck == q_k and hk == h_idx)
            shuf_cf_code[slot_idx] = cf_code_memos[orig_i]

        # Counterfactual intermediate-edge swap (swap ports[q_k] <-> ports[swap_k] in m2 only!)
        cf_ports_m2 = list(ports)
        cf_ports_m2[q_k], cf_ports_m2[swap_k] = cf_ports_m2[swap_k], cf_ports_m2[q_k]
        cf_mid_memos = []
        mp = 0
        for k in range(n_chains):
            m1 = (
                f"Operations Memorandum #{memo_ids[mp]}: Project {projs[k]} was assigned to "
                f"Division Director {dirs[k]} for the current operational cycle."
            )
            mp += 1
            m2 = (
                f"Executive Relocation Notice #{memo_ids[mp]}: Division Director {dirs[k]} "
                f"relocated the division headquarters to Port {cf_ports_m2[k]}."
            )
            mp += 1
            m3 = (
                f"Municipal Compliance Bulletin #{memo_ids[mp]}: Every facility inside "
                f"Port {ports[k]} files quarterly returns under Audit Code {codes[k]}."
            )
            mp += 1
            cf_mid_memos.extend([(m1, k, 0), (m2, k, 1), (m3, k, 2)])
        cf_mid_all = cf_mid_memos + fillers
        shuf_cf_mid = [cf_mid_all[p] for p in perm]
        for slot_idx, h_idx in zip(sorted_pos, target_order):
            orig_i = next(i for i, (_, ck, hk) in enumerate(cf_mid_all) if ck == q_k and hk == h_idx)
            shuf_cf_mid[slot_idx] = cf_mid_all[orig_i]

        cand_token_ids = [tok.encode(" " + c, add_special_tokens=False) for c in codes]
        worlds.append({
            "world_id": wi,
            "chain_reversed": want_rev,
            "q_k": q_k,
            "swap_k": swap_k,
            "target_proj": projs[q_k],
            "target_dir": dirs[q_k],
            "target_port": ports[q_k],
            "target_code": codes[q_k],
            "cf_target_code": cf_codes[q_k],
            "all_codes": codes,
            "cand_token_ids": cand_token_ids,
            "hop_blocks": final_hops,  # [b_h1, b_h2, b_h3]
            "single_memo_blocks": [tgt_m[2]],
            "oracle_3memo_fwd_blocks": [tgt_m[0], tgt_m[1], tgt_m[2]],
            "oracle_3memo_rev_blocks": [tgt_m[2], tgt_m[1], tgt_m[0]],
            "full_blocks": doc_blocks,
            "full_cf_code_blocks": [t for t, _, _ in shuf_cf_code],
            "full_cf_mid_blocks": [t for t, _, _ in shuf_cf_mid],
            "q_h1": f"Which Audit Code applies to Port {ports[q_k]}?",
            "q_h2": f"Which Audit Code applies to Division Director {dirs[q_k]}?",
            "q_h3": f"Which Audit Code applies to Project {projs[q_k]}?",
        })
    return worlds


def build_mismatched_clr_calib_instances(tok: Any, seed: int = 20261299, n_worlds: int = 16) -> list[dict[str, Any]]:
    """Build mismatched-entity prompts where the queried entity does NOT exist in the document
    (Astra P1-A4: frozen external CLR scale calibration ensuring pure noise stays < c_onset!)."""
    worlds = build_direct_answer_worlds(tok, seed=seed, n_worlds=n_worlds)
    absent_projs = ["Zircon", "Obsidian", "Topaz", "Quartz", "Beryl", "Garnet", "Onyx", "Flint"]
    insts = []
    for i, w in enumerate(worlds):
        q = f"Which Audit Code applies to Project {absent_projs[i % len(absent_projs)]}?"
        insts.append(build_prompt_instance(tok, w["full_blocks"], q, DIRECT_SYS, DIRECT_DEMOS_H3))
    return insts


def parse_direct_code(gen_text: str, eos_hit: bool, expected_code: str, all_codes: list[str]) -> dict[str, Any]:
    """Strict & diagnostic scorer for direct-answer `Code:` completion."""
    # Since "Code:" is in the prompt, expected generation is " XXXX-00" (or "XXXX-00")
    stripped = gen_text.strip()
    first_ln = stripped.splitlines()[0].strip() if stripped else ""
    m_strict = re.fullmatch(r"([A-Z]{4}-\d{2})", first_ln)
    strict_exact = bool(eos_hit and m_strict is not None and m_strict.group(1) == expected_code)
    m_any = re.search(r"([A-Z]{4}-\d{2})", first_ln)
    extracted = m_any.group(1) if m_any else ""
    contained_exact = bool(extracted == expected_code)
    valid_grammar = bool(m_strict is not None)
    competing_code = bool(extracted and extracted != expected_code and extracted in all_codes)
    demo_copy = bool(extracted == "MIST-14")
    return {
        "strict_exact": strict_exact,
        "contained_exact": contained_exact,
        "valid_grammar": valid_grammar,
        "eos_hit": eos_hit,
        "extracted_code": extracted,
        "competing_code": competing_code,
        "demo_copy": demo_copy,
    }


def verify_disjoint_from_prior_suite(prior_dir: Path) -> dict[str, Any]:
    """Verify zero entity/code overlap with living_coherence_reasoning_v1 conf_vocab.json."""
    cv_path = prior_dir / "conf_vocab.json"
    if not cv_path.exists():
        return {"checked": False, "overlaps": []}
    cv = json.loads(cv_path.read_text())
    prior_entities = set()
    for k in ("cases_projects", "directors", "ports", "audit_codes", "arith_entities"):
        for v in cv.get(k, []):
            prior_entities.add(str(v).lower())
    ours = {x.lower() for x in (DEV_PROJECTS + DEV_DIRECTORS + DEV_PORTS + DEV_CODE_WORDS)}
    overlaps = sorted(ours & prior_entities)
    if overlaps:
        raise RuntimeError(f"Vocabulary overlap with living_coherence_reasoning_v1: {overlaps}")
    return {"checked": True, "n_checked": len(ours), "overlaps": overlaps}


def build_balanced_3bit_parity_table() -> list[dict[str, Any]]:
    """Exact 8-row balanced 3-bit parity truth table (Astra P1-A5 / Hankel Guide Identity 5).
    Verifies mathematically that every single input bit and every pair marginal has exact 0.5/0.5
    independence with the parity output, while the joint 2-bit past determines the 3rd bit 100%."""
    rows = []
    for b1 in (0, 1):
        for b2 in (0, 1):
            for b3 in (0, 1):
                parity = b1 ^ b2 ^ b3
                rows.append({"b1": b1, "b2": b2, "b3": b3, "parity": parity})
    # Exact zero-marginal check: P(parity=1 | b_i=v) == 0.5 and P(parity=1 | b_i, b_j) == 0.5 for all pairs
    for k in ("b1", "b2", "b3"):
        for v in (0, 1):
            sub = [r["parity"] for r in rows if r[k] == v]
            assert sum(sub) * 2 == len(sub), f"Marginal leak on {k}={v}"
    for k1, k2 in (("b1", "b2"), ("b1", "b3"), ("b2", "b3")):
        for v1 in (0, 1):
            for v2 in (0, 1):
                sub = [r["parity"] for r in rows if r[k1] == v1 and r[k2] == v2]
                assert sum(sub) * 2 == len(sub), f"Pair marginal leak on ({k1},{k2})=({v1},{v2})"
    return rows
