"""Fresh, disjoint, randomized counterfactual-swap panel for Living FoldKV radar."""
from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any

# Strictly disjoint from dev vocabularies (Alice..Henry, apple..palace, dev fillers).
DEV_NAMES = frozenset({"Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry"})
DEV_ITEMS = frozenset({
    "apple", "bridge", "castle", "dragon", "engine", "forest", "guitar", "harbor",
    "island", "jacket", "kettle", "lantern", "mirror", "needle", "orange", "palace",
})
DEV_FILLERS = frozenset({
    "The morning mist drifted quietly across the valley floor while the river curved past smooth stones.",
    "Old clockwork gears turned steadily behind the brass panel, keeping time through long winter nights.",
    "Distant lanterns flickered along the wooden pier as cool breezes carried salt over the harbor wall.",
    "Several notebooks rested neatly on the oak desk beside a copper compass and a folded paper map.",
    "Soft rain tapped against the glass roof while shadows stretched slowly across the tiled corridor.",
    "A narrow gravel path wound upward through tall pines toward an empty stone lookout on the ridge.",
})

# 24 fresh single-token names verified across both SmolLM2 and Qwen2.5 tokenizers.
CONF_NAMES = (
    "Anna", "Brian", "Claire", "Daniel", "Felix", "Hannah", "Isaac", "Julia",
    "Kevin", "Laura", "Marcus", "Owen", "Simon", "Victor", "Wendy", "Peter",
    "Rachel", "Samuel", "Thomas", "Arthur", "Clara", "Martin", "Oliver", "Sarah",
)

# 32 fresh single-token concrete items verified across both SmolLM2 and Qwen2.5 tokenizers.
# Strictly disjoint at whole-word level from ALL dev names, dev items, and dev filler text.
CONF_ITEMS = (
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

# Extra padding words (neutral single-token words disjoint from all names/items) to equalize batch lengths cleanly.
PAD_WORDS = (
    "along", "beside", "beyond", "under", "across", "near", "past", "around",
    "through", "within", "above", "below", "quiet", "calm", "soft", "warm",
    "cool", "still", "slow", "plain", "stone", "wood", "glass", "iron",
)

TEMPLATES = {
    "entry": ("Entry: {n} -> {v}.\n", "Answer: Entry: {n} ->"),
    "key": ("Key: {n} = {v}.\n", "Answer: Key: {n} ="),
}

CONF_SEED = 20261217
DEV_SEED = 909101
N_ENTITIES = 8
N_CONF_PAIRS = 64
BLOCK_SIZE = 16
SINK_TOKENS = 4
WINDOW_SIZE = 24


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def canonical_digest(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_disjointness() -> None:
    dev_filler_words = {w.lower() for s in DEV_FILLERS for w in re.findall(r"[A-Za-z]+", s)}
    conf_filler_words = {w.lower() for s in CONF_FILLERS for w in re.findall(r"[A-Za-z]+", s)}
    conf_names_l = {w.lower() for w in CONF_NAMES}
    conf_items_l = {w.lower() for w in CONF_ITEMS}
    dev_names_l = {w.lower() for w in DEV_NAMES}
    dev_items_l = {w.lower() for w in DEV_ITEMS}
    pad_l = {w.lower() for w in PAD_WORDS}

    require(not conf_names_l.intersection(dev_names_l), "confirmatory names overlap dev names")
    require(not conf_items_l.intersection(dev_items_l), "confirmatory items overlap dev items")
    require(not set(CONF_FILLERS).intersection(DEV_FILLERS), "confirmatory fillers overlap dev fillers")
    require(not conf_names_l.intersection(dev_filler_words), "confirmatory names appear in dev fillers")
    require(not conf_items_l.intersection(dev_filler_words), "confirmatory items appear in dev fillers")
    require(not conf_names_l.intersection(conf_filler_words), "confirmatory names appear in conf fillers")
    require(not conf_items_l.intersection(conf_filler_words), "confirmatory items appear in conf fillers")
    require(not conf_names_l.intersection(conf_items_l), "names overlap items")
    require(not pad_l.intersection(conf_names_l), "pad words overlap names")
    require(not pad_l.intersection(conf_items_l), "pad words overlap items")
    require(len(set(CONF_NAMES)) == len(CONF_NAMES) == 24, "duplicate names")
    require(len(set(CONF_ITEMS)) == len(CONF_ITEMS) == 32, "duplicate items")
    require(len(set(CONF_FILLERS)) == len(CONF_FILLERS) == 12, "duplicate fillers")


def _pick_non_alliterative_items(rng: random.Random, pool: tuple[str, ...], k: int) -> list[str]:
    """Sample k distinct items avoiding long runs of identical starting letters."""
    for _ in range(200):
        cand = rng.sample(pool, k)
        # Ensure no two adjacent items share an initial letter
        if all(cand[i][0] != cand[i + 1][0] for i in range(k - 1)):
            return cand
    return rng.sample(pool, k)


def build_pairs(n_pairs: int = N_CONF_PAIRS, seed: int = CONF_SEED, split: str = "confirmatory") -> list[dict[str, Any]]:
    """Build deterministic, randomized counterfactual-swap pairs."""
    verify_disjointness()
    require(split in ("confirmatory", "dev"), "invalid split")
    require(n_pairs % 16 == 0, "n_pairs must be a multiple of 16 for exact slot x template balance")
    names_pool = CONF_NAMES if split == "confirmatory" else tuple(sorted(DEV_NAMES))
    items_pool = CONF_ITEMS if split == "confirmatory" else tuple(sorted(DEV_ITEMS))
    fillers_pool = CONF_FILLERS if split == "confirmatory" else tuple(sorted(DEV_FILLERS))

    rng = random.Random(seed)
    template_keys = tuple(TEMPLATES.keys())  # ("entry", "key")
    # Balanced schedule over (slot 0..7, template 0..1), then shuffled deterministically.
    schedule = [(slot, template_keys[t_i]) for _ in range(n_pairs // 16) for slot in range(N_ENTITIES) for t_i in range(2)]
    rng.shuffle(schedule)

    pairs: list[dict[str, Any]] = []
    for pair_id, (tidx, tmpl_name) in enumerate(schedule):
        names = rng.sample(names_pool, N_ENTITIES)
        items = _pick_non_alliterative_items(rng, items_pool, N_ENTITIES)
        # Swap target with an entity at least 2 slots away (guaranteed distinct cold block!).
        other_candidates = [j for j in range(N_ENTITIES) if abs(j - tidx) >= 2]
        other_idx = rng.choice(other_candidates)

        # Randomized leading padding (0..10 words -> randomizes intra-block token offset 0..15).
        lead_len = rng.randint(0, 10)
        lead_words = " ".join(rng.sample(PAD_WORDS, lead_len)) if lead_len > 0 else ""

        # Randomized inter-entry fillers (1 or 2 sentences after each entry, varied across pairs).
        f_perm = rng.sample(fillers_pool, len(fillers_pool))
        inter_fillers = []
        extra_slot = rng.randint(0, N_ENTITIES - 1)
        for i in range(N_ENTITIES):
            f1 = f_perm[i % len(f_perm)]
            if i == extra_slot:
                f2 = f_perm[(i + 4) % len(f_perm)]
                inter_fillers.append(f1 + " " + f2)
            else:
                inter_fillers.append(f1)

        # Randomized trailing delay (3 distinct filler sentences so ALL 8 entries are strictly cold!).
        trail_n = 3 if (pair_id % 2 == 0) else 4
        trail_sentences = [f_perm[(N_ENTITIES + j) % len(f_perm)] for j in range(trail_n)]
        trailing = " ".join(trail_sentences)

        line_tmpl, q_tmpl = TEMPLATES[tmpl_name]
        name_pfx = "Entry:" if tmpl_name == "entry" else "Key:"
        val_pfx_t = "Entry: {n} ->" if tmpl_name == "entry" else "Key: {n} ="

        histories = []
        for variant_idx, swapped in enumerate((False, True)):
            v_use = list(items)
            if swapped:
                v_use[tidx], v_use[other_idx] = v_use[other_idx], v_use[tidx]
            header = f"Record log. {lead_words}\n" if lead_words else "Record log.\n"
            chunks = [header]
            entry_spans = []
            for i, (n, v) in enumerate(zip(names, v_use)):
                start_char = sum(len(c) for c in chunks)
                line = line_tmpl.format(n=n, v=v)
                n_char = start_char + len(name_pfx)
                v_char = start_char + len(val_pfx_t.format(n=n))
                chunks.append(line)
                end_char = sum(len(c) for c in chunks)
                entry_spans.append({
                    "slot": i,
                    "name": n,
                    "item": v,
                    "name_char": n_char,
                    "val_char": v_char,
                    "end_char": end_char,
                })
                chunks.append(inter_fillers[i] + "\n")
            chunks.append(trailing + "\n")
            prefix = "".join(chunks)
            query = q_tmpl.format(n=names[tidx])
            histories.append({
                "history_id": f"{split}-p{pair_id:03d}-v{variant_idx}",
                "pair_id": pair_id,
                "variant": "swap" if swapped else "orig",
                "template": tmpl_name,
                "target_slot": tidx,
                "swap_slot": other_idx,
                "target_name": names[tidx],
                "target_item": v_use[tidx],
                "counterfactual_item": v_use[other_idx],
                "prefix": prefix,
                "query": query,
                "entry_spans": entry_spans,
            })

        pairs.append({
            "pair_id": pair_id,
            "template": tmpl_name,
            "target_slot": tidx,
            "swap_slot": other_idx,
            "target_name": names[tidx],
            "orig_item": items[tidx],
            "swap_item": items[other_idx],
            "orig": histories[0],
            "swap": histories[1],
        })

    return pairs


def tokenize_and_verify_pair(pair: dict[str, Any], tok: Any) -> dict[str, Any]:
    """Tokenize a counterfactual pair and enforce strict cold-placement and single-token invariants."""
    out = {}
    for key in ("orig", "swap"):
        h = pair[key]
        p_ids = tok.encode(h["prefix"], add_special_tokens=False)
        q_ids = tok.encode(h["query"], add_special_tokens=False)
        t_item_ids = tok.encode(" " + h["target_item"], add_special_tokens=False)
        cf_item_ids = tok.encode(" " + h["counterfactual_item"], add_special_tokens=False)
        require(len(t_item_ids) == 1, f"target item not single token: {h['target_item']}")
        require(len(cf_item_ids) == 1, f"cf item not single token: {h['counterfactual_item']}")
        require(t_item_ids[0] != cf_item_ids[0], "target and cf item tokens collide")

        # Exact token positions for target and swap entries.
        t_span = h["entry_spans"][h["target_slot"]]
        s_span = h["entry_spans"][h["swap_slot"]]
        last_span = h["entry_spans"][-1]

        n_pos = len(tok.encode(h["prefix"][:t_span["name_char"]], add_special_tokens=False))
        v_pos = len(tok.encode(h["prefix"][:t_span["val_char"]], add_special_tokens=False))
        s_v_pos = len(tok.encode(h["prefix"][:s_span["val_char"]], add_special_tokens=False))
        last_end_pos = len(tok.encode(h["prefix"][:last_span["end_char"]], add_special_tokens=False))

        # Verify target item token matches exact encoded token at v_pos.
        require(p_ids[v_pos] == t_item_ids[0], f"v_pos token mismatch at {h['history_id']}")
        # Verify ALL 8 entries are strictly inside cold archived blocks after prefill!
        # Archived tokens after prefill = ((L_p - SINK_TOKENS - WINDOW_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        n_archived_blocks = max(0, (len(p_ids) - SINK_TOKENS - WINDOW_SIZE) // BLOCK_SIZE)
        cold_end_pos = SINK_TOKENS + n_archived_blocks * BLOCK_SIZE
        require(n_pos >= SINK_TOKENS and v_pos >= SINK_TOKENS, "target inside sinks")
        require(last_end_pos < cold_end_pos, f"last entry not strictly cold: {last_end_pos} >= {cold_end_pos}")

        n_blk = (n_pos - SINK_TOKENS) // BLOCK_SIZE
        v_blk = (v_pos - SINK_TOKENS) // BLOCK_SIZE
        s_v_blk = (s_v_pos - SINK_TOKENS) // BLOCK_SIZE
        require(v_blk != s_v_blk, f"swap item in same cold block as target: {v_blk} == {s_v_blk}")
        require(v_blk < n_archived_blocks - 2, f"target block inside newest-2 recency window: {v_blk} vs {n_archived_blocks}")

        out[key] = {
            "history_id": h["history_id"],
            "prefix_ids": p_ids,
            "query_ids": q_ids,
            "target_token_id": t_item_ids[0],
            "cf_token_id": cf_item_ids[0],
            "name_pos": n_pos,
            "val_pos": v_pos,
            "name_blk": n_blk,
            "val_blk": v_blk,
            "swap_val_blk": s_v_blk,
            "val_offset_in_blk": (v_pos - SINK_TOKENS) % BLOCK_SIZE,
            "n_archived_blocks": n_archived_blocks,
            "straddled": n_blk != v_blk,
        }

    # Exact counterfactual alignment invariant: identical token length, query IDs, and block positions!
    require(len(out["orig"]["prefix_ids"]) == len(out["swap"]["prefix_ids"]), "orig/swap prefix length mismatch")
    require(out["orig"]["query_ids"] == out["swap"]["query_ids"], "orig/swap query mismatch")
    require(out["orig"]["val_pos"] == out["swap"]["val_pos"], "orig/swap val_pos mismatch")
    require(out["orig"]["val_blk"] == out["swap"]["val_blk"], "orig/swap val_blk mismatch")
    return out
