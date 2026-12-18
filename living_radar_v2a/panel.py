"""Fresh balanced counterfactual panel generator for Living Radar v2A (seed=20261218, N=128).

Self-contained with zero cross-directory code dependencies; preserves strict whole-word
separation from development names, items, and filler words, and enforces cold-block
placement + unique name_q_pos inside query_ids on both SmolLM2 and Qwen2.5 tokenizers.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any

# Frozen development vocabulary (never used in confirmatory splits; identical to v1)
DEV_NAMES = frozenset({"Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry"})
DEV_ITEMS = frozenset({
    "apple", "bridge", "castle", "dragon", "engine", "forest", "guitar", "harbor",
    "island", "jacket", "kettle", "lantern", "mirror", "needle", "orange", "palace",
})
DEV_FILLERS = (
    "The morning mist drifted quietly across the valley floor while the river curved past smooth stones.",
    "Old clockwork gears turned steadily behind the brass panel, keeping time through long winter nights.",
    "Distant beacons flickered along the wooden pier as cool breezes carried salt over the marina wall.",
    "Several notebooks rested neatly on the oak desk beside a copper compass and a folded paper map.",
    "Soft rain tapped against the glass roof while shadows stretched slowly across the tiled corridor.",
    "A narrow gravel path wound upward through tall pines toward an empty stone lookout on the ridge.",
)

# 24 fresh single-token names verified across both SmolLM2 and Qwen2.5 tokenizers.
CONF_NAMES = (
    "Anna", "Brian", "Claire", "Daniel", "Felix", "Hannah", "Isaac", "Julia",
    "Kevin", "Laura", "Marcus", "Owen", "Simon", "Victor", "Wendy", "Peter",
    "Rachel", "Samuel", "Thomas", "Arthur", "Clara", "Martin", "Oliver", "Sarah",
)

# 32 fresh single-token concrete items verified across both SmolLM2 and Qwen2.5 tokenizers.
# Strictly disjoint at whole-word level from ALL dev names, dev items, and dev filler text.
CONF_ITEMS_STRICT = (
    "anchor", "basket", "bottle", "button", "camera", "candle", "carpet", "circle",
    "blanket", "crown", "feather", "hammer", "helmet", "ivory", "jewel", "ladder",
    "marble", "medal", "ribbon", "saddle", "shield", "silver", "statue", "ticket",
    "trophy", "velvet", "violin", "wallet", "window", "diamond", "crystal", "journal",
)

# 12 fresh prose filler sentences strictly disjoint from dev fillers.
CONF_FILLERS = (
    "Cedar planks lined the quiet workshop beside a tall stone chimney and neatly arranged iron chisels.",
    "Heavy canvas sails flapped slowly above the wooden dock while seagulls circled over the quiet estuary.",
    "Worn leather ledgers filled the upper alcove behind a narrow spiral staircase of polished dark slate.",
    "Early sunlight filtered through tall cedar branches onto damp moss covering the broken garden arch.",
    "Brass pendulums swung steadily inside the tall hallway cabinet throughout the calm autumn afternoon.",
    "Small glass vials rested in neat wooden trays near a curved brass microscope on the laboratory bench.",
    "Cool mountain air drifted past the stone terrace where dry pine needles gathered along the low parapet.",
    "Freshly milled flour dusted the wide oak table while warm steam rose from the brick oven nearby.",
    "Painted wooden shutters creaked softly in the evening breeze overlooking the cobbled courtyard below.",
    "Stacked clay tiles waited beside the timber scaffold while sparrows nested beneath the wide eaves.",
    "Clear spring water trickled along the stone trough past rows of terracotta pots in the courtyard.",
    "Quiet footsteps echoed across the vaulted gallery where framed sketches hung beneath tall frosted glass.",
)

LEAD_PAD_WORDS = (
    "along", "beside", "beyond", "under", "across", "near", "past", "around",
    "through", "within", "above", "below", "quiet", "calm", "soft", "warm",
    "cool", "still", "slow", "plain", "stone", "wood", "glass", "iron",
)
TEMPLATES = ("entry", "key")

SINK_TOKENS = 4
WINDOW_SIZE = 24
BLOCK_SIZE = 16

CONF_SEED = 20261218
N_CONF_PAIRS = 128


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _words(texts: tuple[str, ...] | list[str]) -> set[str]:
    out: set[str] = set()
    for t in texts:
        out.update(re.findall(r"[A-Za-z]+", t.lower()))
    return out


def verify_disjointness() -> None:
    require(len(CONF_NAMES) == 24, f"expected 24 conf names, got {len(CONF_NAMES)}")
    require(len(CONF_ITEMS_STRICT) == 32, f"expected 32 strict conf items, got {len(CONF_ITEMS_STRICT)}")
    cn = {w.lower() for w in CONF_NAMES}
    ci = {w.lower() for w in CONF_ITEMS_STRICT}
    dn = {w.lower() for w in DEV_NAMES}
    di = {w.lower() for w in DEV_ITEMS}
    df = _words(DEV_FILLERS)
    cf = _words(CONF_FILLERS)
    lp = {w.lower() for w in LEAD_PAD_WORDS}
    require(cn.isdisjoint(dn), f"name overlap with dev: {cn & dn}")
    require(ci.isdisjoint(di), f"item overlap with dev: {ci & di}")
    require(cn.isdisjoint(ci), f"name/item overlap: {cn & ci}")
    require(cn.isdisjoint(df) and cn.isdisjoint(cf) and cn.isdisjoint(lp), "conf name in filler/pad")
    require(ci.isdisjoint(df) and ci.isdisjoint(cf) and ci.isdisjoint(lp), f"conf item in filler/pad: {ci & (df | cf | lp)}")
    require(set(DEV_FILLERS).isdisjoint(set(CONF_FILLERS)), "filler sentence overlap")


def format_entry(template: str, name: str, item: str) -> str:
    if template == "entry":
        return f"Entry: {name} -> {item}.\n"
    if template == "key":
        return f"Key: {name} = {item}.\n"
    raise RuntimeError(f"unknown template: {template}")


def format_query(template: str, name: str) -> str:
    if template == "entry":
        return f"Answer: Entry: {name} ->"
    if template == "key":
        return f"Answer: Key: {name} ="
    raise RuntimeError(f"unknown template: {template}")


def build_pairs(n_pairs: int = N_CONF_PAIRS, seed: int = CONF_SEED, split: str = "confirmatory") -> list[dict[str, Any]]:
    verify_disjointness()
    require(split in ("confirmatory", "dev"), f"invalid split: {split}")
    require(n_pairs % 16 == 0, f"n_pairs must be divisible by 16 for exact 8x2 balance, got {n_pairs}")
    rng = random.Random(seed)

    if split == "confirmatory":
        name_pool = list(CONF_NAMES)
        item_pool = list(CONF_ITEMS_STRICT)
        filler_pool = list(CONF_FILLERS)
    else:
        name_pool = sorted(DEV_NAMES)
        item_pool = sorted(DEV_ITEMS)
        filler_pool = list(DEV_FILLERS)

    cells = [(slot, tmpl) for slot in range(8) for tmpl in TEMPLATES] * (n_pairs // 16)
    rng.shuffle(cells)

    pairs: list[dict[str, Any]] = []
    for pid, (target_slot, tmpl) in enumerate(cells):
        names = rng.sample(name_pool, 8)
        items_orig = rng.sample(item_pool, 8)
        cand_swaps = [s for s in range(8) if abs(s - target_slot) >= 2]
        swap_slot = rng.choice(cand_swaps)
        items_swap = list(items_orig)
        items_swap[target_slot], items_swap[swap_slot] = items_swap[swap_slot], items_swap[target_slot]

        # 4..18 leading neutral words ensure even slot 0's marker sits strictly past SINK_TOKENS=4
        # and randomize slot 0 across early cold blocks 0 and 1.
        pad_len = rng.randint(4, 18)
        lead_pad = " ".join(rng.sample(LEAD_PAD_WORDS, pad_len)) + ".\n"

        inter_fillers = [rng.choice(filler_pool) for _ in range(8)]
        extra_pos = rng.randint(0, 7)
        extra_sent = rng.choice(filler_pool)
        n_trail = rng.choice((3, 4))
        trail_fillers = rng.sample(filler_pool, n_trail)

        def make_prefix(item_list: list[str]) -> str:
            parts: list[str] = []
            for j in range(8):
                parts.append(format_entry(tmpl, names[j], item_list[j]))
                parts.append(inter_fillers[j] + "\n")
                if j == extra_pos:
                    parts.append(extra_sent + "\n")
            parts.extend([s + "\n" for s in trail_fillers])
            return lead_pad + "".join(parts)

        target_name = names[target_slot]
        query = format_query(tmpl, target_name)

        pairs.append({
            "pair_id": pid,
            "split": split,
            "template": tmpl,
            "target_slot": target_slot,
            "swap_slot": swap_slot,
            "target_name": target_name,
            "names": names,
            "query": query,
            "orig": {
                "history_id": f"p{pid:03d}_orig",
                "prefix": make_prefix(items_orig),
                "items": items_orig,
                "target_item": items_orig[target_slot],
                "counterfactual_item": items_swap[target_slot],
            },
            "swap": {
                "history_id": f"p{pid:03d}_swap",
                "prefix": make_prefix(items_swap),
                "items": items_swap,
                "target_item": items_swap[target_slot],
                "counterfactual_item": items_orig[target_slot],
            },
        })
    return pairs


def canonical_digest(pairs: list[dict[str, Any]]) -> str:
    blob = json.dumps(pairs, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def tokenize_and_verify_pair(pair: dict[str, Any], tok: Any) -> dict[str, Any]:
    """Tokenize pair and assert all cold-placement, swap-alignment, and unique name_q_pos invariants."""
    q_ids = tok.encode(pair["query"], add_special_tokens=False)
    t_name_ids = tok.encode(" " + pair["target_name"], add_special_tokens=False)
    require(len(t_name_ids) == 1, f"target name not single-token: {pair['target_name']}")
    name_tid = int(t_name_ids[0])
    name_q_hits = [i for i, tid in enumerate(q_ids) if int(tid) == name_tid]
    require(len(name_q_hits) == 1, f"target name must occur uniquely in query_ids, found {name_q_hits}")
    name_q_pos = int(name_q_hits[0])
    require(1 <= name_q_pos < len(q_ids) - 1, f"name_q_pos must sit strictly inside (0, len(q)-1): {name_q_pos}/{len(q_ids)}")

    out: dict[str, Any] = {"query_ids": [int(x) for x in q_ids], "name_q_pos": name_q_pos}
    for vkey in ("orig", "swap"):
        v = pair[vkey]
        p_ids = [int(x) for x in tok.encode(v["prefix"], add_special_tokens=False)]
        L_p = len(p_ids)
        n_cold_tokens = L_p - SINK_TOKENS - WINDOW_SIZE
        n_blks = n_cold_tokens // BLOCK_SIZE
        require(n_blks >= 8, f"too few cold blocks: {n_blks}")
        cold_end = SINK_TOKENS + n_blks * BLOCK_SIZE

        all_name_pos: list[int] = []
        all_val_pos: list[int] = []
        for nm, it in zip(pair["names"], v["items"]):
            n_ids = tok.encode(" " + nm, add_special_tokens=False)
            i_ids = tok.encode(" " + it, add_special_tokens=False)
            require(len(n_ids) == 1 and len(i_ids) == 1, f"non-single token ({nm}, {it})")
            n_hits = [idx for idx, x in enumerate(p_ids) if x == int(n_ids[0])]
            v_hits = [idx for idx, x in enumerate(p_ids) if x == int(i_ids[0])]
            require(len(n_hits) == 1 and len(v_hits) == 1, f"non-unique occurrence in prefix ({nm}:{n_hits}, {it}:{v_hits})")
            np_i, vp_i = n_hits[0], v_hits[0]
            require(SINK_TOKENS <= np_i < cold_end, f"name not cold: {nm} at {np_i} (cold [{SINK_TOKENS},{cold_end}))")
            require(SINK_TOKENS <= vp_i < cold_end, f"item not cold: {it} at {vp_i} (cold [{SINK_TOKENS},{cold_end}))")
            all_name_pos.append(np_i)
            all_val_pos.append(vp_i)

        ts = int(pair["target_slot"])
        ss = int(pair["swap_slot"])
        n_pos = all_name_pos[ts]
        v_pos = all_val_pos[ts]
        sv_pos = all_val_pos[ss]
        name_blk = (n_pos - SINK_TOKENS) // BLOCK_SIZE
        val_blk = (v_pos - SINK_TOKENS) // BLOCK_SIZE
        val_offset = (v_pos - SINK_TOKENS) % BLOCK_SIZE
        swap_val_blk = (sv_pos - SINK_TOKENS) // BLOCK_SIZE

        require(val_blk < n_blks - 2, f"val_blk={val_blk} inside newest2 of {n_blks}")
        require(swap_val_blk < n_blks - 2, f"swap_val_blk={swap_val_blk} inside newest2 of {n_blks}")
        require(val_blk != swap_val_blk, f"swap shares cold block {val_blk}")

        out[vkey] = {
            "prefix_ids": p_ids,
            "query_ids": out["query_ids"],
            "name_q_pos": name_q_pos,
            "prefix_len": L_p,
            "query_len": len(q_ids),
            "n_archived_blocks": n_blks,
            "name_pos": n_pos,
            "val_pos": v_pos,
            "name_blk": name_blk,
            "val_blk": val_blk,
            "val_offset_in_blk": val_offset,
            "swap_val_blk": swap_val_blk,
            "straddled": bool(name_blk != val_blk),
            "target_token_id": int(p_ids[v_pos]),
        }

    po = out["orig"]["prefix_ids"]
    ps = out["swap"]["prefix_ids"]
    require(len(po) == len(ps), f"orig/swap prefix length mismatch: {len(po)} vs {len(ps)}")
    diffs = [i for i, (a, b) in enumerate(zip(po, ps)) if a != b]
    require(len(diffs) == 2, f"expected exactly 2 swapped token diffs, got {len(diffs)}: {diffs}")
    require(out["orig"]["name_blk"] == out["swap"]["name_blk"], "name_blk shifted on swap")
    require(out["orig"]["val_blk"] == out["swap"]["val_blk"], "val_blk shifted on swap")
    require(out["orig"]["val_offset_in_blk"] == out["swap"]["val_offset_in_blk"], "val_offset shifted on swap")
    return out
