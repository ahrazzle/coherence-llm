"""Diagnostic Multi-Key Seam Ablation on Qwen/Qwen2.5-7B (RULER NIAH-MultiKey, 8 decoy keys).

Investigates root causes of any NIAH-MultiKey misses under 4-bit clean lab-frame IR FoldKV
vs exact full KV and unquantized FP16 Quest, testing whether clean-desk overlapping prose seams
(boundary halo unfolding and 50%-overlapping stride-16 blocks) resolve seam-split failures.

Evaluates 6 arms on identical prompts and identical 3-bit KIVI cold archives (seed=2026 so
trials 0..2 match `bench_ruler_honest.py` bit-identically):
  1. exact_full_kv              : Uncompressed BF16 attention ceiling (must be 8/8)
  2. window_only_k0             : Sinks + sliding window W=256 only (zero-leakage floor, must be 0/8)
  3. foldkv_ir4bit_k8_baseline  : Non-overlapping B=32, 4-bit lab-frame IR centroid, k=8 (54 B/head/blk)
  4. foldkv_ir4bit_k8_seam_halo : Same 54 B/head/blk index; unfolds +-halo boundary tokens per
                                  selected block, deduplicated in document order before softmax
  5. foldkv_ir4bit_k8_stride16  : 50%-overlapping stride-16 blocks of width 32 (every <=16-tok span
                                  is strictly interior to at least one block), deduplicated before softmax
  6. quest_fp16_k8              : Exact published unquantized FP16 Quest (512 B/head/blk, k=8)

Logs end-to-end exact recall, per-trial seam geometry, per-layer target key/value/both hit rates,
target block score ranks, exact deduplicated hot unfolded tokens per query, and index byte accounting.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from coherence_llm.memory.hooks import _apply_norm_tensor
from coherence_llm.memory.quant import pack_kivi_groupwise, quantize_4bit_clean, unpack_kivi_groupwise
from coherence_llm.memory.rope import apply_rope, invert_rope, rope_cos_sin
from coherence_llm.model_adapter import compute_rope_ir_mask, extract_inv_freq, get_attention_module, get_transformer_layers


_WORD_POOL = [
    "amber", "anchor", "anvil", "apple", "arbor", "arrow", "aspen", "atlas", "badge", "baker",
    "banjo", "baron", "basin", "beacon", "beech", "berry", "bison", "blade", "bloom", "board",
    "bough", "boxer", "braid", "brass", "briar", "brick", "bride", "brook", "brush", "bugle",
    "cabin", "cable", "cairn", "camel", "canal", "canoe", "caper", "cargo", "carol", "cedar",
    "chalk", "charm", "chase", "chess", "chime", "cider", "cigar", "clamp", "clash", "clasp",
    "cliff", "cloak", "clock", "cloth", "cloud", "clove", "clown", "coach", "coast", "cobra",
    "comet", "coral", "couch", "court", "craft", "crane", "crate", "creek", "crest", "crisp",
    "crown", "crumb", "crust", "cubic", "curry", "curve", "cycle", "daisy", "dance", "delta",
    "depot", "derby", "devil", "diner", "dingo", "diver", "dodge", "donor", "dough", "drake",
    "drape", "drift", "drill", "drink", "drone", "drove", "dryer", "eagle", "earth", "easel",
    "ebony", "egret", "elder", "ember", "entry", "epoch", "fable", "facet", "ferry", "fiber",
    "field", "fiend", "finch", "fjord", "flame", "flank", "flare", "flask", "flesh", "flint",
    "flock", "flood", "floor", "flora", "floss", "flour", "fluke", "flute", "focus", "forge",
    "forum", "foyer", "frame", "frank", "fraud", "frock", "frost", "froth", "fruit", "fudge",
    "gable", "gavel", "gecko", "genie", "genre", "ghost", "giant", "girth", "glade", "gland",
    "glare", "glass", "glaze", "gleam", "glide", "glint", "globe", "gloom", "glory", "gloss",
    "glove", "gnome", "goose", "gorge", "gouge", "gourd", "grace", "grade", "graft", "grain",
    "grand", "grant", "grape", "graph", "grasp", "grass", "grate", "grave", "gravy", "graze",
    "grebe", "greed", "green", "greet", "grief", "grill", "grime", "grind", "gripe", "groan",
    "groin", "groom", "grope", "gross", "group", "grout", "grove", "growl", "gruel", "grunt",
    "guard", "guava", "guest", "guide", "guild", "guile", "guilt", "guise", "gulch", "gully",
    "gumbo", "gummy", "guppy", "gusto", "habit", "haiku", "halve", "handy", "harpy", "haste",
    "hatch", "hater", "haunt", "haven", "havoc", "hazel", "heave", "heavy", "hedge", "hefty",
    "heist", "helix", "hello", "hence", "heron", "hilly", "hinge", "hippo", "hitch", "hoard",
    "hobby", "hoist", "holly", "homer", "honey", "honor", "horde", "horny", "horse", "hotel",
    "hound", "house", "hovel", "hover", "howdy", "human", "humid", "humor", "humph", "humus",
    "hunch", "hunky", "hurry", "husky", "hussy", "hutch", "hydro", "hyena", "hymen", "hyper",
]

_QA_DOCS = [
    ("Meridian Observatory", "Dr. Helena Vance", "Valparaiso", "1984", "infrared spectrometer"),
    ("Kestrel Tidal Station", "Prof. Marcus Thorne", "Reykjavik", "1991", "acoustic current profiler"),
    ("Boreal Seed Vault", "Dr. Ingrid Solberg", "Tromso", "2008", "cryogenic humidity monitor"),
    ("Solstice Glassworks", "Arturo Castellanos", "Toledo", "1977", "borosilicate annealing kiln"),
    ("Albatross Cartography", "Capt. Evelyn Mercer", "Halifax", "1963", "bathymetric sonar array"),
    ("Cinnabar Botanicals", "Dr. Kenji Takahashi", "Sapporo", "2012", "alkaloid chromatography lab"),
    ("Cobalt Acoustic Guild", "Nadia Kowalski", "Gdansk", "1989", "anechoic resonance chamber"),
    ("Saffron Textile Mill", "Rohan Deshmukh", "Jaipur", "1956", "jacquard loom regulator"),
    ("Osprey Alpine Survey", "Lukas Lindner", "Innsbruck", "1999", "barometric altimeter ring"),
    ("Vesper Chronometry", "Claire Beaumont", "Besancon", "1972", "quartz oscillator furnace"),
    ("Basalt Core Archive", "Dr. Tomas Herrera", "Punta Arenas", "2003", "ice-core mass spectrometer"),
    ("Linden Paper Foundry", "Henrik Lindholm", "Uppsala", "1968", "cotton-rag cylinder press"),
]


def _pick_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_model(model_id: str, device: torch.device, dtype: torch.dtype):
    tf_major = int(transformers.__version__.split(".")[0])
    kw = {"dtype": dtype} if tf_major >= 5 else {"torch_dtype": dtype}
    return AutoModelForCausalLM.from_pretrained(model_id, **kw).to(device).eval()


def _fallback_filler_text() -> str:
    base = (
        "The harbor ledger recorded calm tides along the eastern breakwater while coastal vessels "
        "unloaded timber, salt, wool, copper wire, and lantern oil before evening fog settled over "
        "the stone pier and customs warehouse. Clerks tallied weights and manifests carefully. "
    )
    return base * 800


def _inject_spans_with_positions(
    tok: Any,
    filler_ids: list[int],
    spans: list[str],
    *,
    hist_len: int,
    sink_tokens: int,
    window_size: int,
    rng: random.Random,
    offset: int,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Exact RNG-identical span injection returning `(hist_ids, [(start, end), ...])`."""
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    span_toks = [tok.encode(s, add_special_tokens=False) for s in spans]
    total_span = sum(len(t) for t in span_toks)
    archived_lo = sink_tokens + 16
    archived_hi = hist_len - window_size - 32
    assert archived_hi - archived_lo > total_span + 16

    n = len(spans)
    usable = archived_hi - archived_lo - total_span
    gap = max(8, usable // (n + 1))
    cursor = offset % max(1, len(filler_ids) - hist_len - 256)

    out: list[int] = list(bos)
    lead = max(0, archived_lo - len(out) + gap // 2)
    out.extend(filler_ids[cursor : cursor + lead])
    cursor += lead
    positions: list[tuple[int, int]] = []
    for idx, st in enumerate(span_toks):
        s_pos = len(out)
        out.extend(st)
        positions.append((s_pos, len(out)))
        if idx < n - 1:
            jitter = min(8, gap // 4)
            seg = max(4, gap + (rng.randint(-jitter, jitter) if jitter > 0 else 0))
            out.extend(filler_ids[cursor : cursor + seg])
            cursor += seg
    rem = hist_len - len(out)
    assert rem >= window_size
    out.extend(filler_ids[cursor : cursor + rem])
    return out[:hist_len], positions


def _locate_key_and_val_tokens(
    tok: Any,
    hist_ids: list[int],
    span_start: int,
    span_end: int,
    key_w: str,
    val_s: str,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Locate exact token ranges `[start, end)` for `key_w` and `val_s` inside the needle span."""
    span_ids = hist_ids[span_start:span_end]
    pieces = [tok.decode([tid], skip_special_tokens=False) for tid in span_ids]
    cum = ""
    char_bounds: list[tuple[int, int]] = []
    for p in pieces:
        c0 = len(cum)
        cum += p
        char_bounds.append((c0, len(cum)))

    needle_prefix = f"for {key_w} is: {val_s}"
    idx_np = cum.find(needle_prefix)
    if idx_np >= 0:
        kc0 = idx_np + len("for ")
        kc1 = kc0 + len(key_w)
        vc0 = kc1 + len(" is: ")
        vc1 = vc0 + len(val_s)
        k_toks = [i for i, (a, b) in enumerate(char_bounds) if b > kc0 and a < kc1]
        v_toks = [i for i, (a, b) in enumerate(char_bounds) if b > vc0 and a < vc1]
        if k_toks and v_toks:
            return (span_start + k_toks[0], span_start + k_toks[-1] + 1), (
                span_start + v_toks[0],
                span_start + v_toks[-1] + 1,
            )

    # Fallback for synthetic tokenizers (e.g., dry-run whitespace tokenizer)
    pre_key = tok.encode("\nOne of the special magic numbers for", add_special_tokens=False)
    pre_key_w = tok.encode(f"\nOne of the special magic numbers for {key_w}", add_special_tokens=False)
    pre_val = tok.encode(f"\nOne of the special magic numbers for {key_w} is:", add_special_tokens=False)
    pre_val_w = tok.encode(f"\nOne of the special magic numbers for {key_w} is: {val_s}", add_special_tokens=False)
    k0 = min(span_end - 1, span_start + len(pre_key))
    k1 = max(k0 + 1, min(span_end, span_start + len(pre_key_w)))
    v0 = min(span_end - 1, span_start + len(pre_val))
    v1 = max(v0 + 1, min(span_end, span_start + len(pre_val_w)))
    return (k0, k1), (v0, v1)


def build_multikey_trials_exact_rng(
    tok: Any,
    corpus_text: str,
    *,
    hist_len: int,
    window_size: int,
    sink_tokens: int,
    block_size: int,
    n_trials: int,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Reproduce the exact `seed=2026` RNG stream of `bench_ruler_honest.build_ruler_tasks`."""
    rng = random.Random(seed)
    filler_ids = tok.encode(corpus_text[:350_000], add_special_tokens=False)
    if len(filler_ids) < hist_len + 2048:
        filler_ids = filler_ids * ((hist_len + 2048) // max(1, len(filler_ids)) + 2)

    trials: list[dict[str, Any]] = []
    for i in range(n_trials):
        offset = (i * 5171 + 137) % max(1, len(filler_ids) - hist_len - 512)

        # 1a. Advance RNG identically to niah_single
        key_s = _WORD_POOL[(i * 7 + 3) % len(_WORD_POOL)]
        val_s = f"{rng.randint(1000000, 9999999)}"
        _inject_spans_with_positions(
            tok, filler_ids,
            [f"\nOne of the special magic numbers for {key_s} is: {val_s}.\n"],
            hist_len=hist_len, sink_tokens=sink_tokens, window_size=window_size, rng=rng, offset=offset,
        )

        # 1b. NIAH-MultiKey (8 decoy keys, query 1)
        keys_mk = rng.sample(_WORD_POOL, 8)
        vals_mk = [f"{rng.randint(1000000, 9999999)}" for _ in range(8)]
        target_idx = i % 8
        spans_mk = [f"\nOne of the special magic numbers for {k} is: {v}.\n" for k, v in zip(keys_mk, vals_mk)]
        hist_mk, span_positions = _inject_spans_with_positions(
            tok, filler_ids, spans_mk,
            hist_len=hist_len, sink_tokens=sink_tokens, window_size=window_size, rng=rng, offset=offset + 311,
        )
        tk, tv = keys_mk[target_idx], vals_mk[target_idx]
        q_mk = (
            f"\nQuestion: What is the special magic number for {tk} mentioned in the provided text?\n"
            f"Answer: The special magic number for {tk} mentioned in the provided text is "
        )
        s0, s1 = span_positions[target_idx]
        (k0, k1), (v0, v1) = _locate_key_and_val_tokens(tok, hist_mk, s0, s1, tk, tv)

        blk_span = [(s0 - sink_tokens) // block_size, (s1 - 1 - sink_tokens) // block_size]
        blk_key = [(k0 - sink_tokens) // block_size, (k1 - 1 - sink_tokens) // block_size]
        blk_val = [(v0 - sink_tokens) // block_size, (v1 - 1 - sink_tokens) // block_size]

        decoy_blocks = sorted({
            (p - sink_tokens) // block_size
            for j, (ds0, ds1) in enumerate(span_positions)
            if j != target_idx
            for p in range(ds0, ds1)
        })

        trials.append({
            "idx": i,
            "hist_ids": hist_mk,
            "q_ids": tok.encode(q_mk, add_special_tokens=False),
            "targets": [tv],
            "max_new_tokens": 10,
            "key_word": tk,
            "target_val": tv,
            "target_slot": target_idx,
            "all_keys": keys_mk,
            "geometry": {
                "span_pos": [s0, s1],
                "span_len": s1 - s0,
                "key_pos": [k0, k1],
                "key_subword_len": k1 - k0,
                "val_pos": [v0, v1],
                "val_len": v1 - v0,
                "span_blocks_b32": blk_span,
                "key_blocks_b32": blk_key,
                "val_blocks_b32": blk_val,
                "span_in_blk_offsets": [(s0 - sink_tokens) % block_size, (s1 - 1 - sink_tokens) % block_size],
                "key_in_blk_offsets": [(k0 - sink_tokens) % block_size, (k1 - 1 - sink_tokens) % block_size],
                "val_in_blk_offsets": [(v0 - sink_tokens) % block_size, (v1 - 1 - sink_tokens) % block_size],
                "straddles_span_seam": blk_span[0] != blk_span[1],
                "straddles_key_to_val_seam": blk_key[0] != blk_val[1],
                "straddles_val_seam": blk_val[0] != blk_val[1],
                "key_val_disjoint_blocks": blk_key[1] < blk_val[0],
                "decoy_blocks_b32": decoy_blocks,
            },
        })

        # 1c..4. Advance RNG identically to remaining tasks so trial i+1 matches bench_ruler_honest.py
        key_mv = _WORD_POOL[(i * 11 + 19) % len(_WORD_POOL)]
        vals_mv = [f"{rng.randint(1000000, 9999999)}" for _ in range(4)]
        spans_mv = [f"\nOne of the special magic numbers for {key_mv} is: {v}.\n" for v in vals_mv]
        _inject_spans_with_positions(
            tok, filler_ids, spans_mv,
            hist_len=hist_len, sink_tokens=sink_tokens, window_size=window_size, rng=rng, offset=offset + 617,
        )

        vnames = rng.sample(
            ["ALPHA", "BRAVO", "CINDER", "DELTA", "ECHO", "FLINT", "GRANITE", "HARBOR", "IVORY", "JASPER", "KELP", "LOTUS"],
            4,
        )
        vnum = f"{rng.randint(10000, 99999)}"
        spans_vt = [
            f"\nVAR {vnames[0]} = {vnum}\n",
            f"\nVAR {vnames[1]} = {vnames[0]}\n",
            f"\nVAR {vnames[2]} = {vnames[1]}\n",
            f"\nVAR {vnames[3]} = {vnames[2]}\n",
        ]
        _inject_spans_with_positions(
            tok, filler_ids, spans_vt,
            hist_len=hist_len, sink_tokens=sink_tokens, window_size=window_size, rng=rng, offset=offset + 911,
        )

        chosen = rng.sample(_WORD_POOL, 180)
        common_words = chosen[:10]
        uncommon_words = chosen[10:]
        bag: list[str] = []
        for w in common_words:
            bag.extend([w] * 15)
        for w in uncommon_words:
            bag.extend([w] * rng.choice([1, 2]))
        rng.shuffle(bag)

        docs = rng.sample(_QA_DOCS, 8)
        spans_qa = [
            f"\nDocument [{org}]: Founded in {yr} in {city}, {org} is directed by {lead} and operates a specialized {inst}.\n"
            for (org, lead, city, yr, inst) in docs
        ]
        _inject_spans_with_positions(
            tok, filler_ids, spans_qa,
            hist_len=hist_len, sink_tokens=sink_tokens, window_size=window_size, rng=rng, offset=offset + 1231,
        )

    return trials


def _build_block_token_table(
    n_arch_tok: int,
    block_size: int,
    stride: int,
    halo: int,
    device: torch.device,
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Precompute `[n_blocks, block_size + 2*halo]` archived token indices (invalid padded with `n_arch_tok`)."""
    starts = list(range(0, n_arch_tok - block_size + 1, stride))
    span_w = block_size + 2 * halo
    table = torch.full((len(starts), span_w), n_arch_tok, dtype=torch.long)
    ranges: list[tuple[int, int]] = []
    for bi, s in enumerate(starts):
        lo = s - halo
        hi = s + block_size + halo
        ranges.append((s, s + block_size))
        for j, t in enumerate(range(lo, hi)):
            if 0 <= t < n_arch_tok:
                table[bi, j] = t
    return table.to(device=device), ranges


def _compute_ir_centroids(
    k_pre_flat: torch.Tensor,
    pos_arch: torch.Tensor,
    inv_freq: torch.Tensor,
    ir_mask: torch.Tensor,
    block_size: int,
    stride: int,
) -> torch.Tensor:
    """Compute exact FoldKVLayer clean 4-bit lab-frame spherical IR centroids for arbitrary stride."""
    # k_pre_flat: [1, n_kv, n_arch_tok, d_h] float32
    d_h = k_pre_flat.shape[-1]
    k_win = k_pre_flat.unfold(dimension=2, size=block_size, step=stride).transpose(-2, -1).contiguous()
    # k_win: [1, n_kv, n_blk, block_size, d_h]
    k_ir = torch.where(ir_mask.view(1, 1, 1, 1, d_h), k_win, torch.zeros_like(k_win))
    norms = k_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    c_pre = (k_ir / norms).mean(dim=3) * norms.mean(dim=3)  # [1, n_kv, n_blk, d_h]

    pos_win = pos_arch.unfold(dimension=0, size=block_size, step=stride)  # [n_blk, block_size]
    mean_pos = pos_win.mean(dim=1)
    cos_b, sin_b = rope_cos_sin(inv_freq, mean_pos)
    cos_b = cos_b.view(1, 1, mean_pos.shape[0], d_h)
    sin_b = sin_b.view(1, 1, mean_pos.shape[0], d_h)
    c_lab = apply_rope(c_pre, cos_b, sin_b)
    return quantize_4bit_clean(c_lab, mask=ir_mask, mode="nearest").float()


def _deduplicated_unfold_indices(
    top_idx: torch.Tensor,
    blk_tok_table: torch.Tensor,
    n_arch_tok: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map selected blocks `[n_kv, L_cur, k]` to deduplicated ascending token indices `[n_kv, L_cur, U_max]`.

    Returns `(safe_idx, keep_mask)` where `keep_mask` is True for each unique valid archived token
    and False for duplicates / out-of-range halo padding (which are masked to -1e9 before softmax).
    """
    n_kv, L_cur, k_eff = top_idx.shape
    span_w = blk_tok_table.shape[1]
    raw = blk_tok_table[top_idx].reshape(n_kv, L_cur, k_eff * span_w)
    sorted_idx, _ = raw.sort(dim=-1)
    valid = sorted_idx < n_arch_tok
    is_first = torch.ones_like(valid)
    if sorted_idx.shape[-1] > 1:
        is_first[..., 1:] = sorted_idx[..., 1:] != sorted_idx[..., :-1]
    keep = valid & is_first
    safe_idx = sorted_idx.clamp(max=n_arch_tok - 1)
    return safe_idx, keep


def _coverage_flags(
    safe_idx: torch.Tensor,
    keep: torch.Tensor,
    target_toks: torch.Tensor,
) -> torch.Tensor:
    """Return `[n_kv, L_cur]` bool indicating whether ALL `target_toks` are in the unfolded set."""
    eff = torch.where(keep, safe_idx, torch.full_like(safe_idx, -1))
    # [n_kv, L_cur, U_max, 1] == [1, 1, 1, T_tgt] -> any over U_max -> all over T_tgt
    hits = (eff.unsqueeze(-1) == target_toks.view(1, 1, 1, -1)).any(dim=2).all(dim=-1)
    return hits


def _rank_1based(scores_h_n: torch.Tensor, cand_blks: list[int]) -> int | None:
    """Best (smallest) 1-based rank across KV heads and candidate blocks from `[n_kv, n_blk]` scores."""
    if not cand_blks:
        return None
    best: int | None = None
    for b in cand_blks:
        tgt_sc = scores_h_n[:, b : b + 1]
        # Number of blocks strictly higher + 1
        ranks = (scores_h_n > tgt_sc).sum(dim=-1) + 1
        r_min = int(ranks.min().item())
        if best is None or r_min < best:
            best = r_min
    return best


def run_ablation(
    model: Any,
    tok: Any,
    trials: list[dict[str, Any]],
    *,
    device: torch.device,
    block_size: int = 32,
    stride_overlap: int = 16,
    halo_tokens: int = 8,
    sink_tokens: int = 4,
    window_size: int = 256,
    cold_bits: int = 3,
    k_unfold: int = 8,
) -> dict[str, Any]:
    layers = get_transformer_layers(model)
    n_layers = len(layers)
    cfg = model.config
    n_q = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_q))
    n_groups = n_q // n_kv
    d_h = int(getattr(cfg, "head_dim", cfg.hidden_size // n_q))
    inv_freq = extract_inv_freq(model).to(device=device, dtype=torch.float32)
    ir_mask = compute_rope_ir_mask(inv_freq, d_h, block_size=block_size).to(device=device)

    ir_dims = int(ir_mask.sum().item())
    ir_bytes_per_blk = (ir_dims + 1) // 2 + 4
    quest_bytes_per_blk = d_h * 4

    L_hist0 = len(trials[0]["hist_ids"])
    n_arch_tok0 = ((L_hist0 - sink_tokens - window_size) // block_size) * block_size
    n_blk_b32 = n_arch_tok0 // block_size
    n_blk_s16 = (n_arch_tok0 - block_size) // stride_overlap + 1

    # Arm definitions: (name, mode, k, stride, halo)
    arm_specs: list[tuple[str, str, int, int, int]] = [
        ("exact_full_kv", "exact", 0, block_size, 0),
        ("window_only_k0", "window", 0, block_size, 0),
        ("foldkv_ir4bit_k8_baseline", "ir_4bit", k_unfold, block_size, 0),
        ("foldkv_ir4bit_k8_seam_halo", "ir_4bit", k_unfold, block_size, halo_tokens),
        ("foldkv_ir4bit_k8_stride16", "ir_4bit", k_unfold, stride_overlap, 0),
        ("quest_fp16_k8", "quest_fp16", k_unfold, block_size, 0),
    ]

    index_accounting = {
        "d_h": d_h,
        "n_layers": n_layers,
        "n_q_heads": n_q,
        "n_kv_heads": n_kv,
        "ir_active_dims": ir_dims,
        "n_archived_tokens": n_arch_tok0,
        "n_blocks_b32": n_blk_b32,
        "n_blocks_stride16": n_blk_s16,
        "arms": {
            "foldkv_ir4bit_k8_baseline": {
                "bytes_per_head_block": ir_bytes_per_blk,
                "blocks_for_arch": n_blk_b32,
                "total_index_bytes_per_head": n_blk_b32 * ir_bytes_per_blk,
                "index_bytes_per_head_token": round((n_blk_b32 * ir_bytes_per_blk) / n_arch_tok0, 4),
                "asymptotic_bytes_per_head_token": round(ir_bytes_per_blk / block_size, 4),
                "ratio_vs_baseline_index": 1.0,
                "ratio_vs_quest_index": round((n_blk_b32 * ir_bytes_per_blk) / (n_blk_b32 * quest_bytes_per_blk), 4),
                "max_unfolded_tokens_per_query": k_unfold * block_size,
            },
            "foldkv_ir4bit_k8_seam_halo": {
                "bytes_per_head_block": ir_bytes_per_blk,
                "blocks_for_arch": n_blk_b32,
                "total_index_bytes_per_head": n_blk_b32 * ir_bytes_per_blk,
                "index_bytes_per_head_token": round((n_blk_b32 * ir_bytes_per_blk) / n_arch_tok0, 4),
                "asymptotic_bytes_per_head_token": round(ir_bytes_per_blk / block_size, 4),
                "ratio_vs_baseline_index": 1.0,
                "ratio_vs_quest_index": round((n_blk_b32 * ir_bytes_per_blk) / (n_blk_b32 * quest_bytes_per_blk), 4),
                "halo_each_side_tokens": halo_tokens,
                "max_unfolded_tokens_per_query": k_unfold * (block_size + 2 * halo_tokens),
            },
            "foldkv_ir4bit_k8_stride16": {
                "bytes_per_head_block": ir_bytes_per_blk,
                "blocks_for_arch": n_blk_s16,
                "total_index_bytes_per_head": n_blk_s16 * ir_bytes_per_blk,
                "index_bytes_per_head_token": round((n_blk_s16 * ir_bytes_per_blk) / n_arch_tok0, 4),
                "asymptotic_bytes_per_head_token": round(ir_bytes_per_blk / stride_overlap, 4),
                "ratio_vs_baseline_index": round((n_blk_s16 * ir_bytes_per_blk) / (n_blk_b32 * ir_bytes_per_blk), 4),
                "ratio_vs_quest_index": round((n_blk_s16 * ir_bytes_per_blk) / (n_blk_b32 * quest_bytes_per_blk), 4),
                "max_unfolded_tokens_per_query": k_unfold * block_size,
            },
            "quest_fp16_k8": {
                "bytes_per_head_block": quest_bytes_per_blk,
                "blocks_for_arch": n_blk_b32,
                "total_index_bytes_per_head": n_blk_b32 * quest_bytes_per_blk,
                "index_bytes_per_head_token": round((n_blk_b32 * quest_bytes_per_blk) / n_arch_tok0, 4),
                "asymptotic_bytes_per_head_token": round(quest_bytes_per_blk / block_size, 4),
                "ratio_vs_baseline_index": round((n_blk_b32 * quest_bytes_per_blk) / (n_blk_b32 * ir_bytes_per_blk), 4),
                "ratio_vs_quest_index": 1.0,
                "max_unfolded_tokens_per_query": k_unfold * block_size,
            },
        },
    }

    per_arm_trial_records: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _, _, _ in arm_specs}
    # Aggregate per-layer stats over readout queries across all trials
    per_arm_layer_agg: dict[str, list[dict[str, float]]] = {}
    for arm_name, mode, _, _, _ in arm_specs:
        if mode in ("ir_4bit", "quest_fp16"):
            per_arm_layer_agg[arm_name] = [
                {
                    "readout_steps": 0.0,
                    "key_hit_any": 0.0,
                    "val_hit_any": 0.0,
                    "both_hit_any": 0.0,
                    "span_hit_any": 0.0,
                    "both_hit_mean_head": 0.0,
                    "unfolded_tok_sum": 0.0,
                    "unfolded_tok_cnt": 0.0,
                }
                for _ in range(n_layers)
            ]

    for item in trials:
        t_trial = time.perf_counter()
        trial_idx = int(item["idx"])
        geom = item["geometry"]
        hist_ids = torch.tensor([item["hist_ids"]], device=device, dtype=torch.long)
        q_ids = torch.tensor([item["q_ids"]], device=device, dtype=torch.long)
        L_hist = hist_ids.shape[1]
        L_q = q_ids.shape[1]
        max_new = int(item["max_new_tokens"])

        n_arch_tok = ((L_hist - sink_tokens - window_size) // block_size) * block_size
        arch_end = sink_tokens + n_arch_tok
        win_start = arch_end
        n_blk = n_arch_tok // block_size

        # Target token archived offsets (0..n_arch_tok-1)
        s0, s1 = geom["span_pos"]
        k0, k1 = geom["key_pos"]
        v0, v1 = geom["val_pos"]
        assert sink_tokens <= s0 and s1 <= arch_end, f"Trial {trial_idx} needle outside archived region"
        key_arch_t = torch.arange(k0 - sink_tokens, k1 - sink_tokens, device=device, dtype=torch.long)
        val_arch_t = torch.arange(v0 - sink_tokens, v1 - sink_tokens, device=device, dtype=torch.long)
        span_arch_t = torch.arange(s0 - sink_tokens, s1 - sink_tokens, device=device, dtype=torch.long)

        # Precompute block->token tables for this L_hist
        tbl_b32_h0, ranges_b32 = _build_block_token_table(n_arch_tok, block_size, block_size, 0, device)
        tbl_b32_halo, _ = _build_block_token_table(n_arch_tok, block_size, block_size, halo_tokens, device)
        tbl_s16_h0, ranges_s16 = _build_block_token_table(n_arch_tok, block_size, stride_overlap, 0, device)

        # Candidate block indices covering key / value / both for rank telemetry
        def _cands(ranges: list[tuple[int, int]], lo: int, hi: int) -> list[int]:
            # Blocks containing the entire [lo, hi) or overlapping it if split across blocks
            exact = [bi for bi, (a, b) in enumerate(ranges) if a <= lo and hi <= b]
            if exact:
                return exact
            return [bi for bi, (a, b) in enumerate(ranges) if b > lo and a < hi]

        b32_key_blks = _cands(ranges_b32, k0 - sink_tokens, k1 - sink_tokens)
        b32_val_blks = _cands(ranges_b32, v0 - sink_tokens, v1 - sink_tokens)
        s16_both_blks = [
            bi for bi, (a, b) in enumerate(ranges_s16)
            if a <= (k0 - sink_tokens) and (v1 - sink_tokens) <= b
        ]
        s16_key_blks = _cands(ranges_s16, k0 - sink_tokens, k1 - sink_tokens)
        s16_val_blks = _cands(ranges_s16, v0 - sink_tokens, v1 - sink_tokens)

        with torch.inference_mode():
            out_h = model(input_ids=hist_ids, use_cache=True)
            pkv = out_h.past_key_values
            hist_k = [pkv.layers[l].keys[:, :, :L_hist, :].detach().clone() for l in range(n_layers)]
            hist_v = [pkv.layers[l].values[:, :, :L_hist, :].detach().clone() for l in range(n_layers)]
            del out_h, pkv

            pos_arch = torch.arange(sink_tokens, arch_end, device=device, dtype=torch.float32)
            cos_a, sin_a = rope_cos_sin(inv_freq, pos_arch)
            cos_a = cos_a.view(1, 1, n_arch_tok, d_h)
            sin_a = sin_a.view(1, 1, n_arch_tok, d_h)

            layer_state: list[dict[str, Any]] = []
            for l in range(n_layers):
                k_all, v_all = hist_k[l], hist_v[l]
                k_sw = torch.cat([k_all[:, :, :sink_tokens, :], k_all[:, :, win_start:, :]], dim=2)
                v_sw = torch.cat([v_all[:, :, :sink_tokens, :], v_all[:, :, win_start:, :]], dim=2)
                k_arch = k_all[:, :, sink_tokens:arch_end, :]
                v_arch = v_all[:, :, sink_tokens:arch_end, :]

                if cold_bits in (2, 3, 4):
                    packed = pack_kivi_groupwise(k_arch, v_arch, n_bits=cold_bits, group_size=64, offload_to_cpu=False)
                    k_cold_flat, v_cold_flat = unpack_kivi_groupwise(packed, device=device, dtype=k_all.dtype)
                else:
                    k_cold_flat, v_cold_flat = k_arch, v_arch

                k_pre_flat = invert_rope(k_arch.float(), cos_a, sin_a)
                c_ir_b32 = _compute_ir_centroids(k_pre_flat, pos_arch, inv_freq, ir_mask, block_size, block_size)
                c_ir_s16 = _compute_ir_centroids(k_pre_flat, pos_arch, inv_freq, ir_mask, block_size, stride_overlap)

                k_lab_blk = k_arch.float().view(1, n_kv, n_blk, block_size, d_h)
                q_min = k_lab_blk.amin(dim=3).to(torch.float16).float()
                q_max = k_lab_blk.amax(dim=3).to(torch.float16).float()

                layer_state.append({
                    "k_full": k_all,
                    "v_full": v_all,
                    "k_sw": k_sw,
                    "v_sw": v_sw,
                    "k_cold_flat": k_cold_flat,  # [1, n_kv, n_arch_tok, d_h]
                    "v_cold_flat": v_cold_flat,
                    "c_ir_b32": c_ir_b32,
                    "c_ir_s16": c_ir_s16,
                    "q_min": q_min,
                    "q_max": q_max,
                })
            del hist_k, hist_v

            for arm_name, mode, k_arm, stride_arm, halo_arm in arm_specs:
                dyn_k: list[torch.Tensor | None] = [None] * n_layers
                dyn_v: list[torch.Tensor | None] = [None] * n_layers

                if mode in ("ir_4bit", "quest_fp16"):
                    if stride_arm == stride_overlap:
                        blk_table = tbl_s16_h0
                    elif halo_arm > 0:
                        blk_table = tbl_b32_halo
                    else:
                        blk_table = tbl_b32_h0
                else:
                    blk_table = tbl_b32_h0

                # Per-trial per-layer telemetry
                tr_layer_stats = [
                    {
                        "readout_steps": 0,
                        "key_hit_any": 0,
                        "val_hit_any": 0,
                        "both_hit_any": 0,
                        "span_hit_any": 0,
                        "both_hit_mean_head_sum": 0.0,
                        "unfolded_tok_sum": 0.0,
                        "unfolded_tok_cnt": 0,
                        "q_last_rank_key": None,
                        "q_last_rank_val": None,
                        "q_last_rank_both": None,
                    }
                    for _ in range(n_layers)
                ]
                is_prefill_flag = [True]

                def _make_fwd(layer_idx: int, attn_mod: Any, st: dict[str, Any]):
                    scaling = getattr(attn_mod, "scaling", 1.0 / math.sqrt(d_h))

                    def _fwd(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, cache_position=None, **kw):
                        B_sz, L_cur, _ = hidden_states.shape
                        q = attn_mod.q_proj(hidden_states).view(B_sz, L_cur, n_q, d_h).transpose(1, 2)
                        k_new = attn_mod.k_proj(hidden_states).view(B_sz, L_cur, n_kv, d_h).transpose(1, 2)
                        v_new = attn_mod.v_proj(hidden_states).view(B_sz, L_cur, n_kv, d_h).transpose(1, 2)
                        if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
                            q = _apply_norm_tensor(attn_mod.q_norm, q)
                        if hasattr(attn_mod, "k_norm") and attn_mod.k_norm is not None:
                            k_new = _apply_norm_tensor(attn_mod.k_norm, k_new)

                        pos_c = cache_position.to(device=device, dtype=torch.float32)
                        if position_embeddings is not None:
                            cos_c, sin_c = position_embeddings
                            cos_c = cos_c.unsqueeze(1).to(dtype=q.dtype)
                            sin_c = sin_c.unsqueeze(1).to(dtype=q.dtype)
                        else:
                            cos_c, sin_c = rope_cos_sin(inv_freq, pos_c)
                            cos_c = cos_c.view(1, 1, L_cur, d_h).to(dtype=q.dtype)
                            sin_c = sin_c.view(1, 1, L_cur, d_h).to(dtype=q.dtype)

                        q_lab = apply_rope(q, cos_c, sin_c)
                        k_lab_new = apply_rope(k_new, cos_c, sin_c)

                        if dyn_k[layer_idx] is None:
                            dyn_k[layer_idx] = k_lab_new
                            dyn_v[layer_idx] = v_new
                        else:
                            dyn_k[layer_idx] = torch.cat([dyn_k[layer_idx], k_lab_new], dim=2)
                            dyn_v[layer_idx] = torch.cat([dyn_v[layer_idx], v_new], dim=2)

                        k_suf = dyn_k[layer_idx]
                        v_suf = dyn_v[layer_idx]
                        assert k_suf is not None and v_suf is not None

                        if mode == "exact":
                            k_cat = torch.cat([st["k_full"], k_suf], dim=2)
                            v_cat = torch.cat([st["v_full"], v_suf], dim=2)
                            k_exp = k_cat.repeat_interleave(n_groups, dim=1) if n_groups > 1 else k_cat
                            v_exp = v_cat.repeat_interleave(n_groups, dim=1) if n_groups > 1 else v_cat
                            scores = torch.matmul(q_lab.float(), k_exp.float().transpose(-2, -1)) * scaling
                            if L_cur > 1:
                                n_pre_tot = k_cat.shape[2] - L_cur
                                cm = torch.triu(torch.ones(L_cur, L_cur, device=device, dtype=torch.bool), diagonal=1)
                                scores[:, :, :, n_pre_tot:].masked_fill_(cm.view(1, 1, L_cur, L_cur), -1e9)
                            probs = F.softmax(scores, dim=-1).to(dtype=v_exp.dtype)
                            out = torch.matmul(probs, v_exp)
                            out = out.transpose(1, 2).contiguous().view(B_sz, L_cur, n_q * d_h)
                            return attn_mod.o_proj(out), None

                        k_base = torch.cat([st["k_sw"], k_suf], dim=2)
                        v_base = torch.cat([st["v_sw"], v_suf], dim=2)
                        k_b_exp = k_base.repeat_interleave(n_groups, dim=1) if n_groups > 1 else k_base
                        v_b_exp = v_base.repeat_interleave(n_groups, dim=1) if n_groups > 1 else v_base
                        sc_base = torch.matmul(q_lab.float(), k_b_exp.float().transpose(-2, -1)) * scaling
                        if L_cur > 1:
                            n_pre_b = k_base.shape[2] - L_cur
                            cm = torch.triu(torch.ones(L_cur, L_cur, device=device, dtype=torch.bool), diagonal=1)
                            sc_base[:, :, :, n_pre_b:].masked_fill_(cm.view(1, 1, L_cur, L_cur), -1e9)

                        if mode == "window" or k_arm <= 0:
                            probs = F.softmax(sc_base, dim=-1).to(dtype=v_b_exp.dtype)
                            out = torch.matmul(probs, v_b_exp)
                            out = out.transpose(1, 2).contiguous().view(B_sz, L_cur, n_q * d_h)
                            return attn_mod.o_proj(out), None

                        q_g = q_lab.float().view(B_sz, n_kv, n_groups, L_cur, d_h)
                        if mode == "quest_fp16":
                            qp = F.relu(q_g)
                            qn = q_g - qp
                            sc_blk = (
                                torch.einsum("bhgld,bhnd->bhgln", qp, st["q_max"])
                                + torch.einsum("bhgld,bhnd->bhgln", qn, st["q_min"])
                            ) * scaling
                        elif stride_arm == stride_overlap:
                            sc_blk = torch.einsum("bhgld,bhnd->bhgln", q_g, st["c_ir_s16"]) * scaling
                        else:
                            sc_blk = torch.einsum("bhgld,bhnd->bhgln", q_g, st["c_ir_b32"]) * scaling

                        sc_kv = sc_blk.amax(dim=2)[0]  # [n_kv, L_cur, n_blk_arm]
                        k_eff = min(k_arm, sc_kv.shape[-1])
                        top_idx = torch.topk(sc_kv, k=k_eff, dim=-1).indices  # [n_kv, L_cur, k_eff]

                        # Exact deduplicated token unfold in ascending document order
                        safe_idx, keep = _deduplicated_unfold_indices(top_idx, blk_table, n_arch_tok)
                        h_idx = torch.arange(n_kv, device=device).view(n_kv, 1, 1)
                        k_u = st["k_cold_flat"][0][h_idx, safe_idx].unsqueeze(0)  # [1, n_kv, L_cur, U_max, d_h]
                        v_u = st["v_cold_flat"][0][h_idx, safe_idx].unsqueeze(0)

                        k_u_exp = k_u.repeat_interleave(n_groups, dim=1) if n_groups > 1 else k_u
                        v_u_exp = v_u.repeat_interleave(n_groups, dim=1) if n_groups > 1 else v_u
                        keep_exp = keep.unsqueeze(0).repeat_interleave(n_groups, dim=1) if n_groups > 1 else keep.unsqueeze(0)

                        sc_u = torch.einsum("bhld,bhlud->bhlu", q_lab.float(), k_u_exp.float()) * scaling
                        sc_u = sc_u.masked_fill(~keep_exp, -1e9)

                        probs = F.softmax(torch.cat([sc_base, sc_u], dim=-1), dim=-1).to(dtype=v_b_exp.dtype)
                        n_b = k_base.shape[2]
                        out_b = torch.matmul(probs[..., :n_b], v_b_exp)
                        out_u = torch.einsum("bhlu,bhlud->bhld", probs[..., n_b:], v_u_exp)
                        out = (out_b + out_u).transpose(1, 2).contiguous().view(B_sz, L_cur, n_q * d_h)

                        # Telemetry on readout positions (last prompt token + every decode token)
                        readout_pos = slice(L_cur - 1, L_cur) if is_prefill_flag[0] else slice(0, L_cur)
                        s_ro = safe_idx[:, readout_pos, :]
                        k_ro = keep[:, readout_pos, :]
                        kh = _coverage_flags(s_ro, k_ro, key_arch_t)   # [n_kv, 1]
                        vh = _coverage_flags(s_ro, k_ro, val_arch_t)
                        bh = kh & vh
                        sh = _coverage_flags(s_ro, k_ro, span_arch_t)

                        ls = tr_layer_stats[layer_idx]
                        agg = per_arm_layer_agg[arm_name][layer_idx]
                        ls["readout_steps"] += 1
                        agg["readout_steps"] += 1.0
                        k_any = int(kh.any().item())
                        v_any = int(vh.any().item())
                        b_any = int(bh.any().item())
                        s_any = int(sh.any().item())
                        b_mh = float(bh.float().mean().item())
                        ls["key_hit_any"] += k_any
                        ls["val_hit_any"] += v_any
                        ls["both_hit_any"] += b_any
                        ls["span_hit_any"] += s_any
                        ls["both_hit_mean_head_sum"] += b_mh
                        agg["key_hit_any"] += k_any
                        agg["val_hit_any"] += v_any
                        agg["both_hit_any"] += b_any
                        agg["span_hit_any"] += s_any
                        agg["both_hit_mean_head"] += b_mh

                        # Exact unique unfolded tokens per (kv_head, query_pos) across all queries
                        u_cnts = keep.sum(dim=-1).float()
                        ls["unfolded_tok_sum"] += float(u_cnts.sum().item())
                        ls["unfolded_tok_cnt"] += int(u_cnts.numel())
                        agg["unfolded_tok_sum"] += float(u_cnts.sum().item())
                        agg["unfolded_tok_cnt"] += float(u_cnts.numel())

                        # Record exact 1-based block score ranks at the final prompt readout query
                        if is_prefill_flag[0]:
                            sc_last = sc_kv[:, L_cur - 1, :]
                            if stride_arm == stride_overlap:
                                ls["q_last_rank_key"] = _rank_1based(sc_last, s16_key_blks)
                                ls["q_last_rank_val"] = _rank_1based(sc_last, s16_val_blks)
                                ls["q_last_rank_both"] = _rank_1based(sc_last, s16_both_blks)
                            else:
                                ls["q_last_rank_key"] = _rank_1based(sc_last, b32_key_blks)
                                ls["q_last_rank_val"] = _rank_1based(sc_last, b32_val_blks)
                                ls["q_last_rank_both"] = (
                                    max(ls["q_last_rank_key"], ls["q_last_rank_val"])
                                    if (ls["q_last_rank_key"] is not None and ls["q_last_rank_val"] is not None)
                                    else None
                                )

                        return attn_mod.o_proj(out), None

                    return _fwd

                orig_fwds = []
                for l in range(n_layers):
                    attn = get_attention_module(layers[l])
                    orig_fwds.append((attn, attn.forward))
                    attn.forward = _make_fwd(l, attn, layer_state[l])

                try:
                    q_pos = torch.arange(L_hist, L_hist + L_q, device=device, dtype=torch.long).unsqueeze(0)
                    is_prefill_flag[0] = True
                    out_q = model(input_ids=q_ids, position_ids=q_pos, cache_position=q_pos[0], use_cache=False)
                    next_tok = int(out_q.logits[0, -1].argmax().item())
                    gen_ids = [next_tok]
                    cur_pos = L_hist + L_q
                    eos_id = getattr(tok, "eos_token_id", None)

                    is_prefill_flag[0] = False
                    for step_i in range(max_new - 1):
                        if eos_id is not None and next_tok == eos_id:
                            break
                        if step_i >= 4 and "\n" in tok.decode([next_tok], skip_special_tokens=True):
                            break
                        inp = torch.tensor([[next_tok]], device=device, dtype=torch.long)
                        p_t = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
                        out_g = model(input_ids=inp, position_ids=p_t, cache_position=p_t[0], use_cache=False)
                        next_tok = int(out_g.logits[0, -1].argmax().item())
                        gen_ids.append(next_tok)
                        cur_pos += 1
                finally:
                    for attn, ofwd in orig_fwds:
                        attn.forward = ofwd

                gen_text = tok.decode(gen_ids, skip_special_tokens=True)
                hit = item["target_val"].lower() in gen_text.lower()

                rec: dict[str, Any] = {
                    "trial_idx": trial_idx,
                    "key_word": item["key_word"],
                    "target_val": item["target_val"],
                    "hit": bool(hit),
                    "generated": gen_text[:120].replace("\n", " "),
                    "straddles_span_seam": geom["straddles_span_seam"],
                    "straddles_key_to_val_seam": geom["straddles_key_to_val_seam"],
                    "straddles_val_seam": geom["straddles_val_seam"],
                }
                if mode in ("ir_4bit", "quest_fp16"):
                    layer_key_rates = [round(ls["key_hit_any"] / max(1, ls["readout_steps"]), 4) for ls in tr_layer_stats]
                    layer_val_rates = [round(ls["val_hit_any"] / max(1, ls["readout_steps"]), 4) for ls in tr_layer_stats]
                    layer_both_rates = [round(ls["both_hit_any"] / max(1, ls["readout_steps"]), 4) for ls in tr_layer_stats]
                    layer_span_rates = [round(ls["span_hit_any"] / max(1, ls["readout_steps"]), 4) for ls in tr_layer_stats]
                    u_sum = sum(ls["unfolded_tok_sum"] for ls in tr_layer_stats)
                    u_cnt = sum(ls["unfolded_tok_cnt"] for ls in tr_layer_stats)
                    rec["mean_unfolded_tokens_per_query"] = round(u_sum / max(1, u_cnt), 2)
                    rec["mean_layer_key_hit_rate"] = round(sum(layer_key_rates) / n_layers, 4)
                    rec["mean_layer_val_hit_rate"] = round(sum(layer_val_rates) / n_layers, 4)
                    rec["mean_layer_both_hit_rate"] = round(sum(layer_both_rates) / n_layers, 4)
                    rec["mean_layer_span_hit_rate"] = round(sum(layer_span_rates) / n_layers, 4)
                    rec["layers_with_any_both_hit"] = [l for l, r in enumerate(layer_both_rates) if r > 0.0]
                    rec["per_layer_key_hit_rate"] = layer_key_rates
                    rec["per_layer_val_hit_rate"] = layer_val_rates
                    rec["per_layer_both_hit_rate"] = layer_both_rates
                    rec["q_last_rank_key_by_layer"] = [ls["q_last_rank_key"] for ls in tr_layer_stats]
                    rec["q_last_rank_val_by_layer"] = [ls["q_last_rank_val"] for ls in tr_layer_stats]
                    rec["q_last_rank_both_by_layer"] = [ls["q_last_rank_both"] for ls in tr_layer_stats]
                per_arm_trial_records[arm_name].append(rec)

            del layer_state
            if device.type == "mps":
                torch.mps.empty_cache()
            elif device.type == "cuda":
                torch.cuda.empty_cache()

        dt = time.perf_counter() - t_trial
        row_str = " | ".join(
            f"{a}={('HIT' if per_arm_trial_records[a][-1]['hit'] else 'MISS')}"
            for a, _, _, _, _ in arm_specs
        )
        seam_tag = (
            "KV_SPLIT" if geom["straddles_key_to_val_seam"]
            else ("PREFIX_SPLIT" if geom["straddles_span_seam"] else "INTERIOR")
        )
        print(
            f"  [Trial {trial_idx} {item['key_word']:6s} {seam_tag:12s} {dt:5.1f}s] {row_str}",
            flush=True,
        )

    # Summarize per-arm overall, trials 0..2 subset, and seam-split vs non-split breakdowns
    arm_summaries: dict[str, Any] = {}
    for arm_name, mode, _, _, _ in arm_specs:
        recs = per_arm_trial_records[arm_name]
        n_tot = len(recs)
        hits_all = sum(1 for r in recs if r["hit"])
        recs_02 = [r for r in recs if r["trial_idx"] < 3]
        recs_kv_split = [r for r in recs if r["straddles_key_to_val_seam"]]
        recs_kv_intact = [r for r in recs if not r["straddles_key_to_val_seam"]]
        recs_span_split = [r for r in recs if r["straddles_span_seam"]]
        recs_span_intact = [r for r in recs if not r["straddles_span_seam"]]

        s_entry: dict[str, Any] = {
            "exact_hits": hits_all,
            "n_trials": n_tot,
            "recall": round(hits_all / max(1, n_tot), 4),
            "trials_0_to_2_hits": sum(1 for r in recs_02 if r["hit"]),
            "trials_0_to_2_n": len(recs_02),
            "kv_seam_split_hits": sum(1 for r in recs_kv_split if r["hit"]),
            "kv_seam_split_n": len(recs_kv_split),
            "kv_intact_hits": sum(1 for r in recs_kv_intact if r["hit"]),
            "kv_intact_n": len(recs_kv_intact),
            "span_seam_split_hits": sum(1 for r in recs_span_split if r["hit"]),
            "span_seam_split_n": len(recs_span_split),
            "span_interior_hits": sum(1 for r in recs_span_intact if r["hit"]),
            "span_interior_n": len(recs_span_intact),
            "per_trial_hits": [r["hit"] for r in recs],
        }
        if mode in ("ir_4bit", "quest_fp16"):
            aggs = per_arm_layer_agg[arm_name]
            u_sum = sum(a["unfolded_tok_sum"] for a in aggs)
            u_cnt = sum(a["unfolded_tok_cnt"] for a in aggs)
            s_entry["mean_unfolded_tokens_per_query"] = round(u_sum / max(1.0, u_cnt), 2)
            s_entry["per_layer_readout_hit_rate"] = {
                "key_any_head": [round(a["key_hit_any"] / max(1.0, a["readout_steps"]), 4) for a in aggs],
                "val_any_head": [round(a["val_hit_any"] / max(1.0, a["readout_steps"]), 4) for a in aggs],
                "both_any_head": [round(a["both_hit_any"] / max(1.0, a["readout_steps"]), 4) for a in aggs],
                "span_any_head": [round(a["span_hit_any"] / max(1.0, a["readout_steps"]), 4) for a in aggs],
                "both_mean_head": [round(a["both_hit_mean_head"] / max(1.0, a["readout_steps"]), 4) for a in aggs],
            }
            s_entry["mean_across_layers_key_hit"] = round(
                sum(s_entry["per_layer_readout_hit_rate"]["key_any_head"]) / n_layers, 4
            )
            s_entry["mean_across_layers_val_hit"] = round(
                sum(s_entry["per_layer_readout_hit_rate"]["val_any_head"]) / n_layers, 4
            )
            s_entry["mean_across_layers_both_hit"] = round(
                sum(s_entry["per_layer_readout_hit_rate"]["both_any_head"]) / n_layers, 4
            )
        arm_summaries[arm_name] = s_entry

    return {
        "index_accounting": index_accounting,
        "trial_geometries": [
            {
                "trial_idx": t["idx"],
                "key_word": t["key_word"],
                "target_val": t["target_val"],
                "target_slot": t["target_slot"],
                **t["geometry"],
            }
            for t in trials
        ],
        "arm_summaries": arm_summaries,
        "per_arm_trials": per_arm_trial_records,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Multi-Key Seam Ablation Diagnostic")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B")
    p.add_argument("--corpus", default="")
    p.add_argument("--hist-len", type=int, default=4096)
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--sink-tokens", type=int, default=4)
    p.add_argument("--block-size", type=int, default=32)
    p.add_argument("--stride-overlap", type=int, default=16)
    p.add_argument("--halo-tokens", type=int, default=8)
    p.add_argument("--k-unfold", type=int, default=8)
    p.add_argument("--cold-bits", type=int, default=3)
    p.add_argument("--n-trials", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="auto")
    p.add_argument("--dry-run-tiny", action="store_true")
    p.add_argument("--output", default="")
    args = p.parse_args(argv)

    if args.dry_run_tiny:
        from transformers import LlamaConfig, LlamaForCausalLM

        class _TinyTok:
            bos_token_id = 1
            eos_token_id = 2

            def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
                return [3 + (abs(hash(w)) % 120) for w in s.split()] or [3]

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return " ".join(str(i) for i in ids)

        cfg = LlamaConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=1024,
        )
        model = LlamaForCausalLM(cfg).eval()
        tok = _TinyTok()
        trials = build_multikey_trials_exact_rng(
            tok, _fallback_filler_text(),
            hist_len=512, window_size=64, sink_tokens=4, block_size=16, n_trials=2, seed=2026,
        )
        res = run_ablation(
            model, tok, trials,
            device=torch.device("cpu"), block_size=16, stride_overlap=8, halo_tokens=4,
            sink_tokens=4, window_size=64, cold_bits=3, k_unfold=4,
        )
        assert len(res["arm_summaries"]) == 6
        print("DRY_RUN_SEAM_DIAG_OK", list(res["arm_summaries"].keys()), flush=True)
        return 0

    device = _pick_device(args.device)
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    corpus_path = Path(args.corpus) if args.corpus else None
    corpus_text = (
        corpus_path.read_text(errors="ignore")
        if (corpus_path is not None and corpus_path.exists())
        else _fallback_filler_text()
    )
    corpus_label = corpus_path.name if (corpus_path is not None and corpus_path.exists()) else "fallback_synthetic"

    t0 = time.perf_counter()
    print(
        f"=== Multi-Key Seam Ablation on {args.model} ({device}, {dtype}, "
        f"hist={args.hist_len}, W={args.window_size}, B={args.block_size}, "
        f"halo={args.halo_tokens}, stride={args.stride_overlap}, n={args.n_trials}, seed={args.seed}) ===",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model)
    model = _load_model(args.model, device, dtype)
    trials = build_multikey_trials_exact_rng(
        tok, corpus_text,
        hist_len=args.hist_len, window_size=args.window_size, sink_tokens=args.sink_tokens,
        block_size=args.block_size, n_trials=args.n_trials, seed=args.seed,
    )
    res = run_ablation(
        model, tok, trials,
        device=device,
        block_size=args.block_size,
        stride_overlap=args.stride_overlap,
        halo_tokens=args.halo_tokens,
        sink_tokens=args.sink_tokens,
        window_size=args.window_size,
        cold_bits=args.cold_bits,
        k_unfold=args.k_unfold,
    )

    payload = {
        "diagnostic": "niah_multikey_seam_ablation",
        "model": args.model,
        "corpus": corpus_label,
        "device": str(device),
        "dtype": str(dtype),
        "hist_len": args.hist_len,
        "window_size": args.window_size,
        "sink_tokens": args.sink_tokens,
        "block_size": args.block_size,
        "stride_overlap": args.stride_overlap,
        "halo_tokens": args.halo_tokens,
        "k_unfold": args.k_unfold,
        "cold_bits": args.cold_bits,
        "n_trials": args.n_trials,
        "seed": args.seed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        **res,
    }

    print("\n=== SUMMARY ===", flush=True)
    for arm, st in res["arm_summaries"].items():
        u_str = (
            f" | hot_unfold={st['mean_unfolded_tokens_per_query']:6.1f}"
            f" | avg_L_key={st['mean_across_layers_key_hit']*100:4.1f}%"
            f" | avg_L_val={st['mean_across_layers_val_hit']*100:4.1f}%"
            f" | avg_L_both={st['mean_across_layers_both_hit']*100:4.1f}%"
            if "mean_unfolded_tokens_per_query" in st
            else ""
        )
        print(
            f"  {arm:28s}: {st['exact_hits']}/{st['n_trials']} ({st['recall']*100:5.1f}%) "
            f"| t0..2={st['trials_0_to_2_hits']}/{st['trials_0_to_2_n']} "
            f"| kv_split={st['kv_seam_split_hits']}/{st['kv_seam_split_n']} "
            f"| kv_intact={st['kv_intact_hits']}/{st['kv_intact_n']}{u_str}",
            flush=True,
        )

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Saved receipt -> {out_p.name}", flush=True)

    del model
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
