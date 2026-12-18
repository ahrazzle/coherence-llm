"""Event-Gated Continuous Anytime Within-Token Awakening engine inside native FoldKVCache."""
from __future__ import annotations

import copy
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PINNED_LLM = ROOT / ".local" / "llm"
if str(PINNED_LLM) not in sys.path:
    sys.path.insert(0, str(PINNED_LLM))

import torch
import torch.nn.functional as F

import coherence_llm.memory.fold_cache as _fc_mod
if Path(_fc_mod.__file__).resolve().parent.parent.parent != PINNED_LLM.resolve():
    raise RuntimeError(f"coherence_llm not loaded from pinned export: {_fc_mod.__file__}")

from coherence_llm.memory import FoldKVCache, FoldKVConfig, attach_fold_memory
from coherence_llm.memory.quant import unpack_kivi_groupwise
from coherence_llm.memory.rope import apply_rope, rope_cos_sin

from panel import BLOCK_SIZE, SINK_TOKENS, WINDOW_SIZE, require

# Locked FoldKV & living-controller parameters (identical to v1; zero per-model retuning)
K_UNFOLD = 2
COLD_BITS = 3
KIVI_GROUP_SIZE = 16
GEN_TOKENS = 3

CLR_K0 = 0.5
CLR_KMIN = 0.4
CLR_KMAX = 20.0
CLR_ETA = 1.5
CLR_GAMMA = 4.0
CLR_R = 20.0
CLR_BETA = 5.0
WF_TAU = math.log(2.0)

EMA_RHO = 1.0 - 2.0 * CLR_ETA / CLR_R  # 0.85 exact passive decay match
EMA_ETA = CLR_ETA                       # 1.5

FOLD_ARMS = (
    "forced_all",
    "forced_L0",
    "forced_L3",
    "forced_L10",
    "forced_tlast",
    "static_oracle",
    "static_oracle_z",
    "clr_end",
    "ema_end",
    "anytime_clr",
    "anytime_ema",
    "anytime_clr_shuf",
    "anytime_skip_name",
)
ARMS = ("dense",) + FOLD_ARMS

LIVING_ARMS = frozenset({
    "clr_end", "ema_end", "anytime_clr", "anytime_ema", "anytime_clr_shuf", "anytime_skip_name",
})
ANYTIME_ARMS = frozenset({
    "anytime_clr", "anytime_ema", "anytime_clr_shuf", "anytime_skip_name",
})
FORCED_ONSET_LAYER = {
    "forced_L0": 0,
    "forced_L3": 3,
    "forced_L10": 10,
}


def head_dim_of(model: Any) -> int:
    hd = getattr(model.config, "head_dim", None)
    if hd is not None:
        return int(hd)
    return int(model.config.hidden_size) // int(model.config.num_attention_heads)


def eos_token_ids_of(model: Any, tok: Any) -> list[int]:
    ids: set[int] = set()
    for src in (
        getattr(tok, "eos_token_id", None),
        getattr(model.config, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ):
        if src is None:
            continue
        if isinstance(src, (list, tuple, set)):
            for x in src:
                if x is not None:
                    ids.add(int(x))
        else:
            ids.add(int(src))
    require(len(ids) >= 1, "could not resolve any model eos_token_id")
    return sorted(ids)


def decode_pre_eos(tok: Any, token_ids: list[int], eos_ids: list[int]) -> str:
    eos_set = set(eos_ids)
    kept: list[int] = []
    for tid in token_ids:
        if int(tid) in eos_set:
            break
        kept.append(int(tid))
    if not kept:
        return ""
    return tok.decode(kept, skip_special_tokens=False)


def cache_backing_bytes_per_lane(
    cache: FoldKVCache,
    n_lanes: int,
    n_layers: int,
    unpacked_fp32_layers: list[torch.Tensor] | None = None,
) -> dict[str, int]:
    """Honest unique tensor backing-storage accounting normalized per history lane."""
    seen_all: dict[int, int] = {}
    seen_radar: dict[int, int] = {}
    seen_cold: dict[int, int] = {}

    def record(t: Any, bucket: dict[int, int]) -> None:
        if torch.is_tensor(t):
            buf = t.untyped_storage()
            ptr = buf.data_ptr()
            nbytes = buf.nbytes()
            seen_all[ptr] = nbytes
            bucket[ptr] = nbytes

    for layer in cache.layers:
        for attr in ("k_sink", "v_sink", "k_sink_pre", "k_window", "v_window", "k_window_pre"):
            t = getattr(layer, attr, None)
            if torch.is_tensor(t):
                seen_all[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        for attr in ("radar_centroids_pre", "radar_centroids_lab", "radar_box_min", "radar_box_max"):
            for t in getattr(layer, attr, []):
                record(t, seen_radar)
        for attr in ("cold_blocks", "cold_blocks_pre"):
            for blk in getattr(layer, attr, []):
                for t in vars(blk).values():
                    record(t, seen_cold)

    unpacked_bytes = 0
    if unpacked_fp32_layers is not None:
        unpacked_bytes = sum(t.untyped_storage().nbytes() for t in unpacked_fp32_layers) // n_lanes
    n_b = cache.layers[0].num_archived_blocks if cache.layers else 0
    return {
        "total_bytes": sum(seen_all.values()) // n_lanes,
        "cold_bytes": sum(seen_cold.values()) // n_lanes,
        "radar_meta_bytes": sum(seen_radar.values()) // n_lanes,
        "research_fp32_scan_cache_bytes": unpacked_bytes,
        "eot_living_state_bytes": n_b * 8,
        "anytime_state_bytes": n_b * (1 + n_layers) * 4,
    }


def branch_cache(cache: FoldKVCache, lane_indices: list[int], radar_mode: str = "content_ir_box") -> FoldKVCache:
    """Fork a FoldKVCache along batch dim using explicit lane_indices (zero shared mutable lists)."""
    idx = torch.tensor(lane_indices, dtype=torch.long)

    def pick(t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None:
            return None
        return t.index_select(0, idx).contiguous()

    def pick_block(blk: Any) -> Any:
        nb = copy.copy(blk)
        for k, v in vars(blk).items():
            if torch.is_tensor(v):
                setattr(nb, k, v.index_select(0, idx).contiguous())
        return nb

    child = copy.copy(cache)
    child.layers = []
    for old in cache.layers:
        new = copy.copy(old)
        for attr in ("k_sink", "v_sink", "k_sink_pre", "k_window", "v_window", "k_window_pre"):
            setattr(new, attr, pick(getattr(old, attr)))
        if old.window_positions is not None:
            new.window_positions = old.window_positions.clone()
        new.cold_blocks = [pick_block(b) for b in old.cold_blocks]
        new.cold_blocks_pre = [pick_block(b) for b in old.cold_blocks_pre]
        for attr in ("radar_centroids_pre", "radar_centroids_lab", "radar_box_min", "radar_box_max"):
            setattr(new, attr, [t.index_select(0, idx).contiguous() for t in getattr(old, attr)])
        new.block_mean_pos = list(old.block_mean_pos)
        new.radar_mode = radar_mode
        child.layers.append(new)
    return child


def _sharpness_drive(z_h: torch.Tensor) -> torch.Tensor:
    """Blind cross-head selectivity-weighted resonance D_l: [B, n_kv, n_g, n_b] -> [B, n_b]."""
    top2 = z_h.topk(min(2, z_h.shape[-1]), dim=-1).values
    gap = (top2[..., 0] - top2[..., 1]).clamp_min(0.0) if top2.shape[-1] >= 2 else top2[..., 0].clamp_min(0.0)
    w = gap * gap
    p = torch.softmax(3.0 * z_h, dim=-1)
    return (w.unsqueeze(-1) * p).sum(dim=(1, 2))


def _derange_blocks(x: torch.Tensor, shift: int) -> torch.Tensor:
    """Deterministic zero-fixed-point cyclic derangement along last dim."""
    n_b = int(x.shape[-1])
    if n_b <= 1:
        return x.clone()
    s = (abs(int(shift)) % (n_b - 1)) + 1
    return torch.roll(x, shifts=s, dims=-1)


def wf_contrast(D_vec: torch.Tensor, B_ref: torch.Tensor, shuf_shift: int | None = None) -> torch.Tensor:
    """Weber–Fechner scale-invariant 2x doubling contrast (pure, side-effect free)."""
    eps = B_ref.median(dim=-1, keepdim=True).values.clamp_min(0.5)
    log_r = torch.log((D_vec + eps) / (B_ref + eps))
    med_r = log_r.median(dim=-1, keepdim=True).values
    c_b = ((log_r - med_r).clamp_min(0.0) - WF_TAU).clamp_min(0.0)
    if shuf_shift is not None:
        c_b = _derange_blocks(c_b, shift=shuf_shift)
    return c_b


def single_step_update(S_cur: torch.Tensor, c_b: torch.Tensor, is_ema: bool) -> torch.Tensor:
    """Single canonical CLR or matched linear EMA transition (pure, does not mutate S_cur)."""
    if is_ema:
        return EMA_RHO * S_cur + EMA_ETA * c_b
    bess = torch.special.i1(S_cur) / torch.special.i0(S_cur).clamp_min(1e-12)
    dk = CLR_ETA * (CLR_GAMMA * c_b * bess - 2.0 * S_cur / CLR_R)
    return (S_cur + dk).clamp(CLR_KMIN, CLR_KMAX)


def event_gated_preview(
    S_commit: torch.Tensor,
    C_prev: torch.Tensor,
    B_prev: torch.Tensor | None,
    t_step: int,
    is_ema: bool,
    shuf_shift: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Event-gated transient preview: applies U(S_commit, c) iff max_b c_b > 0, else returns S_commit identically."""
    if t_step == 0 or B_prev is None:
        return S_commit, torch.zeros_like(S_commit)
    c_b = wf_contrast(C_prev, B_prev, shuf_shift=shuf_shift)
    if float(c_b.max().item()) <= 0.0:
        return S_commit, c_b
    return single_step_update(S_commit, c_b, is_ema=is_ema), c_b


def _compute_rebased_val_attention_mass_batch(
    layer: Any,
    q_pre: torch.Tensor,
    top_blk: torch.Tensor,
    k_pre_cur: torch.Tensor,
    scaling: float,
    val_blks: list[int],
    val_offsets: list[int],
) -> list[float]:
    """Exact post-softmax attention mass on the answer-bearing token under Gate 17D re-basing."""
    dev = q_pre.device
    B_b, n_q, _, d_h = q_pre.shape
    n_kv = int(top_blk.shape[1])
    n_groups = max(1, n_q // n_kv)
    B_blk = int(layer.config.block_size)

    k_unf_pre, _ = layer.unfold_blocks(top_blk, device=dev, dtype=torch.float32, content_frame=True)
    U_len = int(k_unf_pre.shape[3])

    S_len = 0 if layer.k_sink is None else int(layer.k_sink.shape[2])
    W_len = 0 if layer.k_window_pre is None else int(layer.k_window_pre.shape[2])
    k_w_parts = []
    if layer.k_window_pre is not None:
        k_w_parts.append(layer.k_window_pre.float())
    k_w_parts.append(k_pre_cur.float())
    k_win_all = torch.cat(k_w_parts, dim=2)
    L_win = int(k_win_all.shape[2])

    inv_f = layer.inv_freq.to(device=dev)
    pos_u = torch.arange(S_len, S_len + U_len, device=dev, dtype=torch.float32)
    cos_u, sin_u = rope_cos_sin(inv_f, pos_u)
    rot_d = int(cos_u.shape[-1])
    k_unf_rot = apply_rope(
        k_unf_pre,
        cos_u.view(1, 1, 1, U_len, rot_d),
        sin_u.view(1, 1, 1, U_len, rot_d),
    )

    pos_w = torch.arange(S_len + U_len, S_len + U_len + L_win, device=dev, dtype=torch.float32)
    cos_w, sin_w = rope_cos_sin(inv_f, pos_w)
    k_win_rot = apply_rope(
        k_win_all,
        cos_w.view(1, 1, L_win, rot_d),
        sin_w.view(1, 1, L_win, rot_d),
    )

    pos_q = torch.tensor([float(S_len + U_len + W_len)], device=dev, dtype=torch.float32)
    cos_q, sin_q = rope_cos_sin(inv_f, pos_q)
    q_rot = apply_rope(q_pre.float(), cos_q.view(1, 1, 1, rot_d), sin_q.view(1, 1, 1, rot_d))

    k_sw = torch.cat([layer.k_sink.float(), k_win_rot], dim=2) if layer.k_sink is not None else k_win_rot
    k_sw_e = k_sw.repeat_interleave(n_groups, dim=1)
    sc_sw = torch.matmul(q_rot, k_sw_e.transpose(-2, -1)) * scaling

    q_g = q_rot.reshape(B_b, n_kv, n_groups, 1, d_h)
    sc_unf = (torch.einsum("bhgld,bhlud->bhglu", q_g, k_unf_rot) * scaling).reshape(B_b, n_q, 1, U_len)
    probs = F.softmax(torch.cat([sc_sw, sc_unf], dim=-1), dim=-1)
    probs_unf = probs[:, :, 0, sc_sw.shape[-1]:].reshape(B_b, n_kv, n_groups, -1, B_blk)

    masses: list[float] = []
    for bi in range(B_b):
        vb = val_blks[bi]
        vo = val_offsets[bi]
        mass = 0.0
        for h in range(n_kv):
            blks = top_blk[bi, h, 0].tolist()
            for slot_i, bid in enumerate(blks):
                if bid == vb:
                    mass += float(probs_unf[bi, h, :, slot_i, vo].sum().item())
        masses.append(mass / float(n_q))
    return masses


def prefill_prefix_batch(model: Any, prefix_ids_list: list[list[int]]) -> tuple[FoldKVCache, list[torch.Tensor]]:
    """Build ONE shared FoldKVCache prefix for a same-length batch + pre-stacked 3-bit cold keys."""
    L_p = len(prefix_ids_list[0])
    require(all(len(p) == L_p for p in prefix_ids_list), "prefix lengths must match in batch")
    hd = head_dim_of(model)
    cfg = FoldKVConfig(
        block_size=BLOCK_SIZE,
        sink_tokens=SINK_TOKENS,
        window_size=WINDOW_SIZE,
        k_unfold=K_UNFOLD,
        cold_bits=COLD_BITS,
        kivi_group_size=KIVI_GROUP_SIZE,
        radar_mode="content_ir_box",
        rebase_positions=True,
        index_mode="flat",
    )
    cache = FoldKVCache(
        num_layers=len(model.model.layers),
        head_dim=hd,
        config=cfg,
        inv_freq=model.model.rotary_emb.inv_freq,
    )
    px = torch.tensor(prefix_ids_list, dtype=torch.long)
    with torch.no_grad(), attach_fold_memory(model, cache=cache):
        model.model(px, cache=cache, use_cache=True, position_ids=torch.arange(0, L_p)[None, :])

    unpacked: list[torch.Tensor] = []
    for layer in cache.layers:
        k_list = [unpack_kivi_groupwise(blk, device=torch.device("cpu"), dtype=torch.float32)[0] for blk in layer.cold_blocks_pre]
        unpacked.append(torch.stack(k_list, dim=2))
    return cache, unpacked


def run_dense_batch(
    model: Any,
    prefix_ids_list: list[list[int]],
    query_ids_list: list[list[int]],
    target_token_ids: list[int],
    val_positions: list[int],
) -> list[dict[str, Any]]:
    """Untouched native full-attention reference (batched across same-length histories)."""
    t0 = time.perf_counter()
    B_b = len(prefix_ids_list)
    full = [p + q for p, q in zip(prefix_ids_list, query_ids_list)]
    L_full = len(full[0])
    require(all(len(f) == L_full for f in full), "dense batch length mismatch")
    x = torch.tensor(full, dtype=torch.long)
    with torch.no_grad():
        out = model(x, use_cache=True, output_attentions=True)

    logits0 = out.logits[:, -1].float()
    log_probs0 = F.log_softmax(logits0, dim=-1)
    target_nlls = [float(-log_probs0[bi, target_token_ids[bi]].item()) for bi in range(B_b)]

    val_masses = [0.0] * B_b
    for att in out.attentions:
        for bi in range(B_b):
            val_masses[bi] += float(att[bi, :, -1, val_positions[bi]].mean().item())
    val_masses = [v / float(len(out.attentions)) for v in val_masses]

    gen_cols = [logits0.argmax(dim=-1)]
    pkv = out.past_key_values
    cur_pos = L_full
    for _ in range(GEN_TOKENS - 1):
        nxt = gen_cols[-1].unsqueeze(1)
        with torch.no_grad():
            step_out = model(nxt, cache=pkv, use_cache=True, position_ids=torch.tensor([[cur_pos]], dtype=torch.long))
        gen_cols.append(step_out.logits[:, -1].argmax(dim=-1))
        pkv = step_out.past_key_values
        cur_pos += 1

    elapsed = (time.perf_counter() - t0) / float(B_b)
    gen_mat = torch.stack(gen_cols, dim=1).tolist()
    return [
        {
            "gen_token_ids": [int(t) for t in gen_mat[bi]],
            "target_nll": target_nlls[bi],
            "val_attn_mass": val_masses[bi],
            "tlast_val_blk_hit_rate": 1.0,
            "tlast_name_blk_hit_rate": 1.0,
            "tname_l6_9_val_blk_hit_rate": 1.0,
            "tname_ge3_val_blk_hit_rate": 1.0,
            "elapsed_s": elapsed,
            "living_telemetry": None,
        }
        for bi in range(B_b)
    ]


def run_fold_lanes_batched(
    model: Any,
    base_cache: FoldKVCache,
    base_unpacked: list[torch.Tensor],
    lane_specs: list[dict[str, Any]],
    prefix_len: int,
    query_ids: list[int],
    name_q_pos: int,
    disable_preview_override: bool = False,
) -> list[dict[str, Any]]:
    """Run multiple strictly isolated FoldKV lanes (variants x arms) in one batched pass.

    Zero cross-lane interaction; supports `disable_preview_override=True` for unit-test
    verification that disabling anytime previews reproduces end-of-token arms bit-for-bit.
    """
    t0 = time.perf_counter()
    L_n = len(lane_specs)
    require(L_n >= 1, "empty lane_specs")
    src_indices = [int(s["src_lane"]) for s in lane_specs]
    arms = [str(s["arm"]) for s in lane_specs]
    for a in arms:
        require(a in FOLD_ARMS, f"invalid fold arm: {a}")

    c = branch_cache(base_cache, src_indices, radar_mode="content_ir_box")
    n_layers = len(c.layers)
    n_b_init = c.layers[0].num_archived_blocks
    n_kv = int(c.layers[0].v_window.shape[1])
    q_len = len(query_ids)

    idx_t = torch.tensor(src_indices, dtype=torch.long)
    ks_layers = [k.index_select(0, idx_t).contiguous() for k in base_unpacked]

    name_blks = [int(s["name_blk"]) for s in lane_specs]
    val_blks = [int(s["val_blk"]) for s in lane_specs]
    val_offsets = [int(s["val_offset"]) for s in lane_specs]
    hist_seeds = [int(s["history_seed"]) for s in lane_specs]
    is_living = [a in LIVING_ARMS for a in arms]
    is_anytime = [a in ANYTIME_ARMS for a in arms]
    is_ema_lane = [a in ("ema_end", "anytime_ema") for a in arms]

    S_commit = torch.zeros((L_n, n_b_init), dtype=torch.float32)
    for bi in range(L_n):
        if is_living[bi] and not is_ema_lane[bi]:
            S_commit[bi].fill_(CLR_K0)

    D_cum = torch.zeros((L_n, n_b_init), dtype=torch.float32)
    # Per-depth running baseline B_depth[bi][li] for cumulative drive after layer li (0..L-1)
    B_depth: list[list[torch.Tensor | None]] = [[None] * n_layers for _ in range(L_n)]
    D_snap: list[list[torch.Tensor | None]] = [[None] * n_layers for _ in range(L_n)]
    n_seen = [0] * L_n

    step_idx = [0]
    is_last_query = [False]
    tlast_val_hits = [0] * L_n
    tlast_val_tot = [0] * L_n
    tlast_name_hits = [0] * L_n
    tlast_name_tot = [0] * L_n
    tname_l6_9_hits = [0] * L_n
    tname_l6_9_tot = [0] * L_n
    tname_ge3_hits = [0] * L_n
    tname_ge3_tot = [0] * L_n
    val_attn_sums = [0.0] * L_n
    val_attn_cnt = [0] * L_n

    first_wake_layer_on_name: list[int | None] = [None] * L_n
    any_preview_fired_on_name = [False] * L_n
    dk_abs_traces: list[list[float]] = [[] for _ in range(L_n)]
    lock_at_query_end: list[dict[str, Any]] = [{} for _ in range(L_n)]

    last_k_pre: dict[int, torch.Tensor] = {}
    k_hooks = []
    hd = head_dim_of(model)
    for li, layer_mod in enumerate(model.model.layers):
        def make_khook(_li=li):
            def khook(mod, inp, out):
                if is_last_query[0]:
                    last_k_pre[_li] = out.detach().view(L_n, 1, -1, hd).transpose(1, 2)
            return khook
        k_hooks.append(layer_mod.self_attn.k_proj.register_forward_hook(make_khook()))

    def sync_block_count(n_b_now: int) -> None:
        nonlocal S_commit, D_cum
        cur = int(S_commit.shape[-1])
        if n_b_now > cur:
            extra = n_b_now - cur
            pad_s = torch.zeros((L_n, extra), dtype=torch.float32)
            for bi in range(L_n):
                if is_living[bi] and not is_ema_lane[bi]:
                    pad_s[bi].fill_(CLR_K0)
            S_commit = torch.cat([S_commit, pad_s], dim=-1)
            D_cum = torch.cat([D_cum, torch.zeros((L_n, extra), dtype=torch.float32)], dim=-1)
            for bi in range(L_n):
                for l_i in range(n_layers):
                    if B_depth[bi][l_i] is not None:
                        med = B_depth[bi][l_i].median(dim=-1, keepdim=True).values.expand(1, extra)
                        B_depth[bi][l_i] = torch.cat([B_depth[bi][l_i], med], dim=-1)
                    if D_snap[bi][l_i] is not None:
                        D_snap[bi][l_i] = torch.cat([D_snap[bi][l_i], torch.zeros((1, extra), dtype=torch.float32)], dim=-1)

    for li, layer in enumerate(c.layers):
        def make_sel(_li=li, _layer=layer):
            def sel(q_lab, *, q_pre=None, scaling=1.0, k_unfold=None):
                B_b, n_q, L_q, d_h = q_lab.shape
                require(B_b == L_n and L_q == 1, "expected batched L_q=1 step")
                n_b = _layer.num_archived_blocks
                sync_block_count(n_b)
                while int(ks_layers[_li].shape[2]) < n_b:
                    bi_new = int(ks_layers[_li].shape[2])
                    kb, _ = unpack_kivi_groupwise(_layer.cold_blocks_pre[bi_new], device=torch.device("cpu"), dtype=torch.float32)
                    ks_layers[_li] = torch.cat([ks_layers[_li], kb.unsqueeze(2)], dim=2)

                t_now = step_idx[0]
                n_g = n_q // n_kv
                q_g = q_pre.float().reshape(L_n, n_kv, n_g, d_h)
                # Vectorized 3-bit pre-RoPE scan & per-head standardization across all lanes!
                sc_all = (torch.einsum("bhgd,bhntd->bhgnt", q_g, ks_layers[_li]) * scaling).amax(-1)  # [L_n, n_kv, n_g, n_b]
                z_all = (sc_all - sc_all.mean(dim=-1, keepdim=True)) / (sc_all.std(dim=-1, keepdim=True) + 1e-6)
                loc_z_all = z_all.amax(dim=2)  # [L_n, n_kv, n_b]
                drv_all = _sharpness_drive(z_all)  # [L_n, n_b]

                top_blk = torch.empty((L_n, n_kv, 1, K_UNFOLD), dtype=torch.long)

                for bi, arm in enumerate(arms):
                    if arm == "static_oracle":
                        top_blk[bi] = sc_all[bi : bi + 1].amax(dim=2).topk(K_UNFOLD, dim=-1).indices[0].unsqueeze(1).sort(-1).values
                        continue

                    loc_z = loc_z_all[bi : bi + 1]
                    use_forced = False
                    if arm == "forced_all":
                        use_forced = True
                    elif arm == "forced_tlast":
                        use_forced = (t_now >= q_len - 1)
                    elif arm in FORCED_ONSET_LAYER:
                        cut = FORCED_ONSET_LAYER[arm]
                        use_forced = (t_now > name_q_pos) or (t_now == name_q_pos and _li >= cut)

                    if use_forced:
                        # Matched z-GQA companion rule across the entire forced timing ladder
                        idx_f = loc_z.topk(K_UNFOLD, dim=-1).indices[0].clone()
                        nb_i, vb_i = name_blks[bi], val_blks[bi]
                        if nb_i != vb_i:
                            idx_f[:, 0] = nb_i
                            idx_f[:, 1] = vb_i
                        else:
                            for h in range(n_kv):
                                if vb_i not in idx_f[h].tolist():
                                    idx_f[h, 1] = vb_i
                        top_blk[bi] = idx_f.unsqueeze(1).sort(-1).values
                    elif arm == "static_oracle_z" or arm in FORCED_ONSET_LAYER or arm == "forced_tlast":
                        top_blk[bi] = loc_z.topk(K_UNFOLD, dim=-1).indices[0].unsqueeze(1).sort(-1).values
                    else:
                        use_preview = (
                            is_anytime[bi]
                            and not disable_preview_override
                            and _li >= 1
                            and t_now >= 1
                            and not (arm == "anytime_skip_name" and t_now == name_q_pos)
                        )
                        if use_preview:
                            shuf = (hist_seeds[bi] * 1009 + t_now * 31 + _li) if arm == "anytime_clr_shuf" else None
                            S_use, c_prev = event_gated_preview(
                                S_commit[bi : bi + 1],
                                D_cum[bi : bi + 1],
                                B_depth[bi][_li - 1],
                                t_now,
                                is_ema=is_ema_lane[bi],
                                shuf_shift=shuf,
                            )
                            if t_now == name_q_pos and float(c_prev.max().item()) > 0.0:
                                any_preview_fired_on_name[bi] = True
                                if first_wake_layer_on_name[bi] is None and float(c_prev[0, val_blks[bi]].item()) > 0.0:
                                    first_wake_layer_on_name[bi] = int(_li)
                        else:
                            S_use = S_commit[bi : bi + 1]

                        if is_ema_lane[bi]:
                            bias = (CLR_BETA * S_use).unsqueeze(1)
                        else:
                            bias = (CLR_BETA * torch.log(S_use / CLR_K0)).unsqueeze(1)
                        top_blk[bi] = (loc_z + bias).topk(K_UNFOLD, dim=-1).indices[0].unsqueeze(1).sort(-1).values
                        D_cum[bi : bi + 1].add_(drv_all[bi : bi + 1])
                        D_snap[bi][_li] = D_cum[bi : bi + 1].clone()

                # Exact timing telemetry at t_name and t_last
                if t_now == name_q_pos:
                    for bi in range(L_n):
                        vb_hits = int((top_blk[bi, :, 0, :] == val_blks[bi]).any(-1).sum().item())
                        if 6 <= _li <= 9:
                            tname_l6_9_hits[bi] += vb_hits
                            tname_l6_9_tot[bi] += n_kv
                        if _li >= 3:
                            tname_ge3_hits[bi] += vb_hits
                            tname_ge3_tot[bi] += n_kv
                if is_last_query[0]:
                    for bi in range(L_n):
                        tlast_val_hits[bi] += int((top_blk[bi, :, 0, :] == val_blks[bi]).any(-1).sum().item())
                        tlast_val_tot[bi] += n_kv
                        tlast_name_hits[bi] += int((top_blk[bi, :, 0, :] == name_blks[bi]).any(-1).sum().item())
                        tlast_name_tot[bi] += n_kv
                    if _li in last_k_pre:
                        masses = _compute_rebased_val_attention_mass_batch(
                            _layer, q_pre, top_blk, last_k_pre[_li], scaling, val_blks, val_offsets
                        )
                        for bi, mv in enumerate(masses):
                            val_attn_sums[bi] += mv
                            val_attn_cnt[bi] += 1
                return top_blk
            return sel
        layer.select_blocks = make_sel()

    def commit_end_of_token(t_step: int) -> None:
        for bi in range(L_n):
            if not is_living[bi]:
                continue
            d_full = D_snap[bi][n_layers - 1]
            require(d_full is not None, "missing full-token cumulative drive")
            if t_step == 0 or B_depth[bi][n_layers - 1] is None:
                n_seen[bi] = 1
                for l_i in range(n_layers):
                    if D_snap[bi][l_i] is not None:
                        B_depth[bi][l_i] = D_snap[bi][l_i].clone()
                dk_abs_traces[bi].append(0.0)
                continue

            b_full = B_depth[bi][n_layers - 1]
            require(b_full is not None, "missing full baseline")
            c_full = wf_contrast(d_full, b_full)
            prev_s = S_commit[bi : bi + 1].clone()
            next_s = single_step_update(prev_s, c_full, is_ema=is_ema_lane[bi])
            S_commit[bi : bi + 1].copy_(next_s)
            dk_abs_traces[bi].append(float((next_s - prev_s).abs().mean().item()))

            n_seen[bi] += 1
            al = 1.0 / float(n_seen[bi])
            for l_i in range(n_layers):
                if D_snap[bi][l_i] is not None and B_depth[bi][l_i] is not None:
                    B_depth[bi][l_i] = (1.0 - al) * B_depth[bi][l_i] + al * D_snap[bi][l_i]

    def snapshot_lock() -> None:
        for bi in range(L_n):
            if not is_living[bi]:
                continue
            vec = S_commit[bi]
            top2_vals, top2_idx = vec.topk(min(2, int(vec.shape[0])))
            top1_b = int(top2_idx[0].item())
            strict_unique = bool(top2_vals.shape[0] < 2 or float((top2_vals[0] - top2_vals[1]).item()) > 1e-6)
            lock_at_query_end[bi] = {
                "top1_blk": top1_b,
                "top2_blks": [int(x) for x in top2_idx.tolist()],
                "top1_matches_val_blk": bool(top1_b == val_blks[bi]),
                "top1_strict_matches_val_blk": bool(top1_b == val_blks[bi] and strict_unique),
                "top2_contains_val_blk": bool(val_blks[bi] in top2_idx.tolist()),
                "max_state": float(vec.max().item()),
                "min_state": float(vec.min().item()),
                "first_wake_layer_on_name": first_wake_layer_on_name[bi],
                "any_preview_fired_on_name": bool(any_preview_fired_on_name[bi]),
                "mean_abs_dk": float(sum(dk_abs_traces[bi]) / max(1, len(dk_abs_traces[bi]))),
            }

    try:
        cur_pos = prefix_len
        logits_last = None
        with torch.no_grad(), attach_fold_memory(model, cache=c):
            for qi, tid in enumerate(query_ids):
                step_idx[0] = qi
                is_last_query[0] = (qi == q_len - 1)
                if is_last_query[0]:
                    snapshot_lock()
                D_cum.zero_()
                for bi in range(L_n):
                    for l_i in range(n_layers):
                        D_snap[bi][l_i] = None
                last_k_pre.clear()
                inp = torch.full((L_n, 1), tid, dtype=torch.long)
                out = model(inp, cache=c, use_cache=True, position_ids=torch.tensor([[cur_pos]], dtype=torch.long))
                logits_last = out.logits[:, -1].float()
                cur_pos += 1
                commit_end_of_token(qi)

            require(logits_last is not None, "empty query_ids")
            log_probs0 = F.log_softmax(logits_last, dim=-1)
            target_nlls = [float(-log_probs0[bi, int(lane_specs[bi]["target_token_id"])].item()) for bi in range(L_n)]

            gen_cols = [logits_last.argmax(dim=-1)]
            is_last_query[0] = False
            for gi in range(GEN_TOKENS - 1):
                step_idx[0] = q_len + gi
                D_cum.zero_()
                for bi in range(L_n):
                    for l_i in range(n_layers):
                        D_snap[bi][l_i] = None
                nxt = gen_cols[-1].unsqueeze(1)
                out = model(nxt, cache=c, use_cache=True, position_ids=torch.tensor([[cur_pos]], dtype=torch.long))
                gen_cols.append(out.logits[:, -1].argmax(dim=-1))
                cur_pos += 1
                commit_end_of_token(q_len + gi)
    finally:
        for h in k_hooks:
            h.remove()

    elapsed = (time.perf_counter() - t0) / float(L_n)
    gen_mat = torch.stack(gen_cols, dim=1).tolist()
    results: list[dict[str, Any]] = []
    for bi in range(L_n):
        results.append({
            "gen_token_ids": [int(t) for t in gen_mat[bi]],
            "target_nll": target_nlls[bi],
            "val_attn_mass": val_attn_sums[bi] / max(1, val_attn_cnt[bi]),
            "tlast_val_blk_hit_rate": tlast_val_hits[bi] / max(1, tlast_val_tot[bi]),
            "tlast_name_blk_hit_rate": tlast_name_hits[bi] / max(1, tlast_name_tot[bi]),
            "tname_l6_9_val_blk_hit_rate": tname_l6_9_hits[bi] / max(1, tname_l6_9_tot[bi]),
            "tname_ge3_val_blk_hit_rate": tname_ge3_hits[bi] / max(1, tname_ge3_tot[bi]),
            "elapsed_s": elapsed,
            "living_telemetry": lock_at_query_end[bi] if is_living[bi] else None,
        })
    return results
