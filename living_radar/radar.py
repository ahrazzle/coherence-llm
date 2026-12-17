"""Living FoldKV cold-memory radar arms, causal dynamics, and telemetry."""
from __future__ import annotations

import copy
import math
import time
from typing import Any

import torch
import torch.nn.functional as F

from coherence_llm.memory import FoldKVCache, FoldKVConfig, attach_fold_memory
from coherence_llm.memory.quant import unpack_kivi_groupwise
from coherence_llm.memory.rope import apply_rope, rope_cos_sin

from panel import BLOCK_SIZE, SINK_TOKENS, WINDOW_SIZE, require

# Locked global hyperparameters (identical across all models & templates; zero per-model tuning).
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
WF_TAU = math.log(2.0)  # Dimensionless Weber-Fechner 2x doubling surge gate.
EMA_RHO = 1.0 - (2.0 * CLR_ETA / CLR_R)  # Exact matched passive decay (= 0.85).
EMA_ETA = CLR_ETA

FOLD_ARMS = (
    "forced_span",
    "centroid",
    "box",
    "random",
    "newest2",
    "static_oracle",
    "static_oracle_z",
    "shuffled_clr",
    "nohab_clr",
    "living_ema",
    "living_clr",
)

ARMS = ("dense",) + FOLD_ARMS


def head_dim_of(model: Any) -> int:
    return int(getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads))


def branch_cache(cache: FoldKVCache, lane_indices: list[int], radar_mode: str = "ir_centroid_clean") -> FoldKVCache:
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


def eos_token_ids_of(model: Any, tok: Any) -> list[int]:
    """Collect all model- and tokenizer-defined EOS token IDs."""
    ids: set[int] = set()
    for val in (
        getattr(tok, "eos_token_id", None),
        getattr(model.config, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ):
        if isinstance(val, int):
            ids.add(int(val))
        elif isinstance(val, (list, tuple)):
            for x in val:
                if isinstance(x, int):
                    ids.add(int(x))
    require(bool(ids), "model/tokenizer has no EOS token id")
    return sorted(ids)


def decode_pre_eos(tok: Any, token_ids: list[int], eos_ids: set[int] | list[int]) -> str:
    """Truncate generated token IDs at the first model-defined EOS before decoding."""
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
    n_lanes: int = 1,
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
    living_state_bytes = 2 * 4 * n_b  # K_b + B_b float32 per cold block

    return {
        "total_bytes": sum(seen_all.values()) // n_lanes,
        "cold_bytes": sum(seen_cold.values()) // n_lanes,
        "radar_meta_bytes": sum(seen_radar.values()) // n_lanes,
        "research_fp32_scan_cache_bytes": unpacked_bytes,
        "living_state_bytes": living_state_bytes,
    }


def _sharpness_drive(z_h: torch.Tensor) -> torch.Tensor:
    """Blind selectivity-weighted per-layer block drive: [B, n_kv, n_g, n_b] -> [B, n_b]."""
    top2 = z_h.topk(2, dim=-1).values
    margin = (top2[..., 0] - top2[..., 1]).clamp_min(0.0)
    p_h = torch.softmax(3.0 * z_h, dim=-1)
    return ((margin ** 2).unsqueeze(-1) * p_h).sum(dim=(1, 2))


def _derange_blocks(c_b: torch.Tensor, shift: int) -> torch.Tensor:
    """Fixed-point-free cyclic permutation of block drives (preserves exact multiset/entropy)."""
    n_b = int(c_b.shape[-1])
    require(n_b >= 2, "need >=2 blocks for derangement")
    eff = 1 + (shift % (n_b - 1))
    return torch.roll(c_b, shifts=eff, dims=-1)


def _compute_rebased_val_attention_mass_batch(
    layer: Any,
    q_pre: torch.Tensor,
    top_blk: torch.Tensor,
    k_pre_cur: torch.Tensor,
    scaling: float,
    val_blks: list[int],
    val_offsets: list[int],
) -> list[float]:
    """Exact read-only reproduction of Gate 17D attention mass on the answer-bearing cold token.

    Matches coherence_llm.memory.hooks._step_chunk_attention (L_c = 1, arbitrary batch B).
    """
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
    sc_sw = torch.matmul(q_rot, k_sw_e.transpose(-2, -1)) * scaling  # [B, n_q, 1, L_sw]

    q_g = q_rot.reshape(B_b, n_kv, n_groups, 1, d_h)
    sc_unf = (torch.einsum("bhgld,bhlud->bhglu", q_g, k_unf_rot) * scaling).reshape(B_b, n_q, 1, U_len)
    probs = F.softmax(torch.cat([sc_sw, sc_unf], dim=-1), dim=-1)
    probs_unf = probs[:, :, 0, sc_sw.shape[-1]:].reshape(B_b, n_kv, n_groups, -1, B_blk)

    masses = []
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

    # Pre-stack unpacked 3-bit KIVI pre-RoPE cold keys per layer: [B, n_kv, n_b, 16, d_h]
    unpacked_layers: list[torch.Tensor] = []
    for layer in cache.layers:
        layer_ks = torch.stack(
            [
                unpack_kivi_groupwise(blk, device=torch.device("cpu"), dtype=torch.float32)[0]
                for blk in layer.cold_blocks_pre
            ],
            dim=2,
        )
        unpacked_layers.append(layer_ks)
    return cache, unpacked_layers


def prefill_prefix(model: Any, prefix_ids: list[int]) -> tuple[FoldKVCache, list[torch.Tensor]]:
    return prefill_prefix_batch(model, [prefix_ids])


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

    logits0 = out.logits[:, -1].float()  # [B, V]
    log_probs0 = F.log_softmax(logits0, dim=-1)
    target_nlls = [float(-log_probs0[bi, target_token_ids[bi]].item()) for bi in range(B_b)]

    val_masses = [0.0] * B_b
    for att in out.attentions:
        for bi in range(B_b):
            val_masses[bi] += float(att[bi, :, -1, val_positions[bi]].mean().item())
    val_masses = [v / float(len(out.attentions)) for v in val_masses]

    gen_cols = [logits0.argmax(dim=-1)]  # list of [B]
    pkv = out.past_key_values
    cur_pos = L_full
    for _ in range(GEN_TOKENS - 1):
        nxt = gen_cols[-1].unsqueeze(1)
        with torch.no_grad():
            step_out = model(
                nxt,
                cache=pkv,
                use_cache=True,
                position_ids=torch.tensor([[cur_pos]], dtype=torch.long),
            )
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
            "target_blk_hit_rate": 1.0,
            "name_blk_hit_rate": 1.0,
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
) -> list[dict[str, Any]]:
    """Run multiple independent FoldKV lanes (variants x arms) in a single batched forward pass.

    Each lane in `lane_specs` specifies:
      - `src_lane`: index into `base_cache` batch dim
      - `arm`: one of FOLD_ARMS
      - `target_token_id`, `name_blk`, `val_blk`, `val_offset`, `history_seed`
      - optional overrides `clr_eta`, `clr_gamma`, `clr_r`, `clr_beta`
    Zero cross-lane interaction: every lane's state, random generator, and attention are strictly isolated.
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

    # Pre-indexed 3-bit cold keys [L_n, n_kv, n_b, 16, d_h] per layer
    idx_t = torch.tensor(src_indices, dtype=torch.long)
    ks_layers = [k.index_select(0, idx_t).contiguous() for k in base_unpacked]

    # Per-lane metadata & living states
    clr_etas = [float(s.get("clr_eta", CLR_ETA)) for s in lane_specs]
    clr_gammas = [float(s.get("clr_gamma", CLR_GAMMA)) for s in lane_specs]
    clr_rs = [float(s.get("clr_r", CLR_R)) for s in lane_specs]
    clr_betas = [float(s.get("clr_beta", CLR_BETA)) for s in lane_specs]
    name_blks = [int(s["name_blk"]) for s in lane_specs]
    val_blks = [int(s["val_blk"]) for s in lane_specs]
    val_offsets = [int(s["val_offset"]) for s in lane_specs]
    hist_seeds = [int(s["history_seed"]) for s in lane_specs]

    is_living = [a in ("living_clr", "living_ema", "shuffled_clr", "nohab_clr") for a in arms]
    K_state = torch.full((L_n, n_b_init), CLR_K0, dtype=torch.float32)
    M_state = torch.zeros((L_n, n_b_init), dtype=torch.float32)
    base_drive: list[torch.Tensor | None] = [None] * L_n
    n_seen = [0] * L_n
    D_accum = torch.zeros((L_n, n_b_init), dtype=torch.float32)

    is_last_query = [False]
    step_idx = [0]
    val_blk_hits = [0] * L_n
    val_blk_tot = [0] * L_n
    name_blk_hits = [0] * L_n
    name_blk_tot = [0] * L_n
    val_attn_sums = [0.0] * L_n
    val_attn_cnt = [0] * L_n
    dk_abs_traces: list[list[float]] = [[] for _ in range(L_n)]
    pr_k_traces: list[list[float]] = [[] for _ in range(L_n)]
    lock_at_query_end: list[dict[str, Any]] = [{} for _ in range(L_n)]

    last_k_pre: dict[int, torch.Tensor] = {}
    k_hooks = []
    for li, layer_mod in enumerate(model.model.layers):
        def make_khook(_li=li):
            def khook(mod, inp, out):
                if is_last_query[0]:
                    hd = head_dim_of(model)
                    last_k_pre[_li] = out.detach().view(L_n, 1, -1, hd).transpose(1, 2)
            return khook
        k_hooks.append(layer_mod.self_attn.k_proj.register_forward_hook(make_khook()))

    def sync_block_count(n_b_now: int) -> None:
        nonlocal K_state, M_state, D_accum
        cur = int(K_state.shape[-1])
        if n_b_now > cur:
            extra = n_b_now - cur
            K_state = torch.cat([K_state, torch.full((L_n, extra), CLR_K0, dtype=torch.float32)], dim=-1)
            M_state = torch.cat([M_state, torch.zeros((L_n, extra), dtype=torch.float32)], dim=-1)
            D_accum = torch.cat([D_accum, torch.zeros((L_n, extra), dtype=torch.float32)], dim=-1)
            for bi in range(L_n):
                if base_drive[bi] is not None:
                    med = base_drive[bi].median(dim=-1, keepdim=True).values.expand(1, extra)
                    base_drive[bi] = torch.cat([base_drive[bi], med], dim=-1)

    # Pre-group lanes by arm kind for fast vectorized scoring per layer
    need_ks_lanes = [bi for bi, a in enumerate(arms) if a not in ("centroid", "box", "newest2", "random")]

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

                n_g = n_q // n_kv
                q_g = q_pre.float().reshape(L_n, n_kv, n_g, d_h)
                top_blk = torch.empty((L_n, n_kv, 1, K_UNFOLD), dtype=torch.long)

                # Vectorized 3-bit pre-RoPE key scan for all lanes that need it (single einsum!)
                sc_head_map: dict[int, torch.Tensor] = {}
                if need_ks_lanes:
                    l_idx = torch.tensor(need_ks_lanes, dtype=torch.long)
                    q_sub = q_g.index_select(0, l_idx)
                    k_sub = ks_layers[_li].index_select(0, l_idx)
                    sc_sub = (torch.einsum("bhgd,bhntd->bhgnt", q_sub, k_sub) * scaling).amax(-1)
                    for pos_i, lane_i in enumerate(need_ks_lanes):
                        sc_head_map[lane_i] = sc_sub[pos_i : pos_i + 1]

                # Lazy cat of radar metadata only if needed
                rad_cent = torch.cat(_layer.radar_centroids_pre, dim=2) if "centroid" in arms else None
                rad_bmin = torch.cat(_layer.radar_box_min, dim=2) if "box" in arms else None
                rad_bmax = torch.cat(_layer.radar_box_max, dim=2) if "box" in arms else None

                for bi, arm in enumerate(arms):
                    if arm == "centroid":
                        require(rad_cent is not None, "missing centroid metadata")
                        sc = (torch.einsum("bhgd,bhnd->bhgn", q_g[bi : bi + 1], rad_cent[bi : bi + 1]) * scaling).amax(dim=2)
                        top_blk[bi] = sc.topk(K_UNFOLD, dim=-1).indices[0].unsqueeze(1).sort(-1).values
                    elif arm == "box":
                        require(rad_bmin is not None and rad_bmax is not None, "missing box metadata")
                        q1 = q_g[bi : bi + 1]
                        qp = torch.relu(q1)
                        qn = q1 - qp
                        sc = (
                            (
                                torch.einsum("bhgd,bhnd->bhgn", qp, rad_bmax[bi : bi + 1])
                                + torch.einsum("bhgd,bhnd->bhgn", qn, rad_bmin[bi : bi + 1])
                            )
                            * scaling
                        ).amax(dim=2)
                        top_blk[bi] = sc.topk(K_UNFOLD, dim=-1).indices[0].unsqueeze(1).sort(-1).values
                    elif arm == "newest2":
                        top_blk[bi, :, 0, 0] = n_b - 2
                        top_blk[bi, :, 0, 1] = n_b - 1
                    elif arm == "random":
                        g = torch.Generator()
                        g.manual_seed((hist_seeds[bi] * 100003 + step_idx[0] * 1009 + _li * 31) & 0x7FFFFFFF)
                        for h in range(n_kv):
                            top_blk[bi, h, 0] = torch.randperm(n_b, generator=g)[:K_UNFOLD].sort().values
                    else:
                        sc_h = sc_head_map[bi]  # [1, n_kv, n_g, n_b]
                        if arm == "static_oracle":
                            top_blk[bi] = sc_h.amax(dim=2).topk(K_UNFOLD, dim=-1).indices[0].unsqueeze(1).sort(-1).values
                        elif arm == "forced_span":
                            # Keep strongest non-target oracle candidate in slot 0 when same-block target is absent.
                            idx_f = sc_h.amax(dim=2).topk(K_UNFOLD, dim=-1).indices[0].clone()
                            nb_i, vb_i = name_blks[bi], val_blks[bi]
                            if nb_i != vb_i:
                                idx_f[:, 0] = nb_i
                                idx_f[:, 1] = vb_i
                            else:
                                for h in range(n_kv):
                                    if vb_i not in idx_f[h].tolist():
                                        idx_f[h, 1] = vb_i
                            top_blk[bi] = idx_f.unsqueeze(1).sort(-1).values
                        else:
                            z_h = (sc_h - sc_h.mean(dim=-1, keepdim=True)) / (sc_h.std(dim=-1, keepdim=True) + 1e-6)
                            loc_z = z_h.amax(dim=2)  # [1, n_kv, n_b]
                            if arm == "static_oracle_z":
                                top_blk[bi] = loc_z.topk(K_UNFOLD, dim=-1).indices[0].unsqueeze(1).sort(-1).values
                            else:
                                beta_i = clr_betas[bi]
                                if arm == "living_ema":
                                    bias = (beta_i * M_state[bi : bi + 1]).unsqueeze(1)
                                else:
                                    bias = (beta_i * torch.log(K_state[bi : bi + 1] / CLR_K0)).unsqueeze(1)
                                top_blk[bi] = (loc_z + bias).topk(K_UNFOLD, dim=-1).indices[0].unsqueeze(1).sort(-1).values
                                D_accum[bi : bi + 1].add_(_sharpness_drive(z_h))

                if is_last_query[0]:
                    for bi in range(L_n):
                        val_blk_hits[bi] += int((top_blk[bi, :, 0, :] == val_blks[bi]).any(-1).sum().item())
                        val_blk_tot[bi] += n_kv
                        name_blk_hits[bi] += int((top_blk[bi, :, 0, :] == name_blks[bi]).any(-1).sum().item())
                        name_blk_tot[bi] += n_kv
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

    def update_living_states(t_step: int) -> None:
        for bi, arm in enumerate(arms):
            if not is_living[bi]:
                continue
            d_i = D_accum[bi : bi + 1]
            if arm == "nohab_clr":
                # Match token-0 schedule with living_clr/living_ema (no update on t_step == 0).
                if t_step == 0:
                    dk_abs_traces[bi].append(0.0)
                    w = K_state[bi]
                    p = w / w.sum().clamp_min(1e-12)
                    pr_k_traces[bi].append(float(1.0 / (p * p).sum().clamp_min(1e-12).item()))
                    continue
                med = d_i.median(dim=-1, keepdim=True).values.clamp_min(0.5)
                log_r = torch.log((d_i + med) / (2.0 * med))
                c_b = (log_r - WF_TAU).clamp_min(0.0)
            else:
                if base_drive[bi] is None:
                    base_drive[bi] = d_i.clone()
                    n_seen[bi] = 1
                    dk_abs_traces[bi].append(0.0)
                    w = K_state[bi] if arm != "living_ema" else (M_state[bi] + 1e-6)
                    p = w / w.sum().clamp_min(1e-12)
                    pr_k_traces[bi].append(float(1.0 / (p * p).sum().clamp_min(1e-12).item()))
                    continue
                b_i = base_drive[bi]
                require(b_i is not None, "missing baseline drive")
                eps = b_i.median(dim=-1, keepdim=True).values.clamp_min(0.5)
                log_r = torch.log((d_i + eps) / (b_i + eps))
                med_r = log_r.median(dim=-1, keepdim=True).values
                excess = (log_r - med_r).clamp_min(0.0)
                c_b = (excess - WF_TAU).clamp_min(0.0)
                n_seen[bi] += 1
                a = 1.0 / float(n_seen[bi])
                base_drive[bi] = (1.0 - a) * b_i + a * d_i

            if arm == "shuffled_clr":
                c_b = _derange_blocks(c_b, shift=hist_seeds[bi] + t_step)

            if arm == "living_ema":
                prev = M_state[bi : bi + 1].clone()
                M_state[bi : bi + 1].copy_(EMA_RHO * prev + EMA_ETA * c_b)
                dk_abs_traces[bi].append(float((M_state[bi : bi + 1] - prev).abs().mean().item()))
                w = M_state[bi] + 1e-6
            else:
                prev = K_state[bi : bi + 1].clone()
                R_K = torch.special.i1e(prev) / torch.special.i0e(prev).clamp_min(1e-12)
                dK = clr_etas[bi] * (clr_gammas[bi] * c_b * R_K - 2.0 * prev / clr_rs[bi])
                K_state[bi : bi + 1].copy_((prev + dK).clamp(min=CLR_KMIN, max=CLR_KMAX))
                dk_abs_traces[bi].append(float((K_state[bi : bi + 1] - prev).abs().mean().item()))
                w = K_state[bi]

            p = w / w.sum().clamp_min(1e-12)
            pr_k_traces[bi].append(float(1.0 / (p * p).sum().clamp_min(1e-12).item()))

    try:
        gen_cols: list[list[int]] = [[] for _ in range(L_n)]
        target_nlls = [0.0] * L_n
        cur_pos = prefix_len
        with torch.no_grad(), attach_fold_memory(model, cache=c):
            for t_i, tok_id in enumerate(query_ids):
                step_idx[0] = t_i
                is_last_query[0] = (t_i == len(query_ids) - 1)
                last_k_pre.clear()
                D_accum.zero_()
                x_t = torch.full((L_n, 1), tok_id, dtype=torch.long)
                out = model(x_t, cache=c, use_cache=True,
                            position_ids=torch.tensor([[cur_pos]], dtype=torch.long))
                cur_pos += 1
                if is_last_query[0]:
                    logits0 = out.logits[:, -1].float()  # [L_n, V]
                    log_probs0 = F.log_softmax(logits0, dim=-1)
                    preds0 = logits0.argmax(dim=-1).tolist()
                    for bi in range(L_n):
                        target_nlls[bi] = float(-log_probs0[bi, int(lane_specs[bi]["target_token_id"])].item())
                        gen_cols[bi].append(int(preds0[bi]))
                        if is_living[bi]:
                            st = M_state[bi] if arms[bi] == "living_ema" else K_state[bi]
                            top2_b = st.topk(min(2, len(st))).indices.tolist()
                            lock_at_query_end[bi] = {
                                "top1_blk": int(top2_b[0]),
                                "top2_blks": [int(b) for b in top2_b],
                                "top1_matches_name_blk": int(top2_b[0]) == name_blks[bi],
                                "top1_matches_val_blk": int(top2_b[0]) == val_blks[bi],
                                "top2_contains_val_blk": val_blks[bi] in top2_b,
                                "max_state": float(st.max().item()),
                                "min_state": float(st.min().item()),
                            }
                update_living_states(t_i)

            is_last_query[0] = False
            for g_i in range(GEN_TOKENS - 1):
                step_idx[0] = len(query_ids) + g_i
                D_accum.zero_()
                x_t = torch.tensor([[gen_cols[bi][-1]] for bi in range(L_n)], dtype=torch.long)
                out = model(x_t, cache=c, use_cache=True,
                            position_ids=torch.tensor([[cur_pos]], dtype=torch.long))
                cur_pos += 1
                preds = out.logits[:, -1].argmax(dim=-1).tolist()
                for bi in range(L_n):
                    gen_cols[bi].append(int(preds[bi]))
                update_living_states(len(query_ids) + g_i)
    finally:
        for h in k_hooks:
            h.remove()
        for layer in c.layers:
            if "select_blocks" in layer.__dict__:
                del layer.select_blocks

    elapsed_per_lane = (time.perf_counter() - t0) / float(L_n)
    results: list[dict[str, Any]] = []
    for bi in range(L_n):
        living_tel = None
        if is_living[bi]:
            tr_dk = dk_abs_traces[bi]
            tr_pr = pr_k_traces[bi]
            living_tel = {
                **lock_at_query_end[bi],
                "mean_abs_dk": float(sum(tr_dk) / max(1, len(tr_dk))),
                "max_abs_dk": float(max(tr_dk) if tr_dk else 0.0),
                "pr_k_trace": [round(v, 4) for v in tr_pr],
                "final_pr_k": float(tr_pr[-1]) if tr_pr else 0.0,
            }
        results.append({
            "gen_token_ids": gen_cols[bi],
            "target_nll": target_nlls[bi],
            "val_attn_mass": float(val_attn_sums[bi] / max(1, val_attn_cnt[bi])),
            "target_blk_hit_rate": float(val_blk_hits[bi] / max(1, val_blk_tot[bi])),
            "name_blk_hit_rate": float(name_blk_hits[bi] / max(1, name_blk_tot[bi])),
            "elapsed_s": elapsed_per_lane,
            "living_telemetry": living_tel,
        })
    return results


def run_fold_arm(
    model: Any,
    base_cache: FoldKVCache,
    base_unpacked: list[torch.Tensor],
    arm: str,
    prefix_len: int,
    query_ids: list[int],
    target_token_id: int,
    name_blk: int,
    val_blk: int,
    val_offset: int,
    history_seed: int,
    *,
    clr_eta: float = CLR_ETA,
    clr_gamma: float = CLR_GAMMA,
    clr_r: float = CLR_R,
    clr_beta: float = CLR_BETA,
) -> dict[str, Any]:
    """Single-lane wrapper around run_fold_lanes_batched for unit tests & parity checks."""
    return run_fold_lanes_batched(
        model,
        base_cache,
        base_unpacked,
        [
            {
                "src_lane": 0,
                "arm": arm,
                "target_token_id": target_token_id,
                "name_blk": name_blk,
                "val_blk": val_blk,
                "val_offset": val_offset,
                "history_seed": history_seed,
                "clr_eta": clr_eta,
                "clr_gamma": clr_gamma,
                "clr_r": clr_r,
                "clr_beta": clr_beta,
            }
        ],
        prefix_len,
        query_ids,
    )[0]
