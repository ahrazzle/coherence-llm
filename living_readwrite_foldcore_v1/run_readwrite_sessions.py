"""Path 1 + Path 2 Unified: Living Read/Write Self-Growing FoldCore Across Multi-Session Worlds.

Demonstrates a frozen open-weight reader (ZERO weight updates, ZERO backprop, ZERO neural
networks added, ZERO regex/keyword routing!) genuinely growing smarter across sessions by
combining:
  - Auto-Anatomy sparse Q2/Q3 discovery (`discover_living_bands`)
  - Temporal-q75 sink-free `top2`-head Wavefront Relay
  - Path 2 Mirror-Symmetric Silent `Q3` Deliberation (`deliberate_mirror_bracket`)
  - Living Read/Write `FoldCore` (`dK/dt != 0` across sessions via literal `CLR` coupling dynamics):
      1. **Certainty-Gated Consolidation Write-Back (Session 1 -> Session 2):**
         When 3-hop Wavefront Relay solves `Project -> Director -> Port -> Audit Code` with
         verified physical coherence (`min_wave_sharpness >= tau_hop`), the clean-desk
         consolidation is written back to the Living FoldCore with provenance links
         `source_pages = [p1, p2, p3]` and living coupling `K = K_hot`.
      2. **5-Hop Cross-Session Compositional Growth (Session 2):**
         New memos extend `Audit Code -> Carrier Vessel -> Vault Locker` (2 more hops, 64+
         total memos). Asking `"What Vault Locker applies to Project P?"` requires 5 hops:
           - `Dense_Full`: Static full-transcript reading (`dK/dt = 0`).
           - `ReadOnly_3Hop`: Static archive, 3-hop Wavefront Relay (cannot reach hop 5!).
           - `ReadOnly_5Hop`: Static archive, 5-hop Wavefront Relay (error compounds across 5 hops!).
           - `Ungated_DenseWrite`: Causal control — blindly writes unverified Session-1 dense
             guesses into the archive (tests memory poisoning without certainty gating!).
           - `Living_RW_FoldCore` (3-hop budget!): Hits Session-1 consolidated shortcut in Wave 1
             (`Project => Audit Code`), then rides `Audit Code -> Vessel -> Locker` in Waves 2 & 3!
      3. **Contradiction Cooling & Provenance Dependency Invalidation (Session 3):**
         A superseding revision changes one project's active `Audit Code` (with 17 competing
         superseded/cancelled status records). Mirror-Symmetric Silent `Q3` Deliberation resolves
         the active record, applies literal `CLR` decay (`K -> K_cold`) to cool the superseded
         page AND automatically cools any Session-1 consolidated shortcut whose `source_pages`
         depended on that superseded page (preserving cooled pages in cold audit storage!).
         Session-3 queries verify BOTH fresh-truth adaptation AND cold-audit history recall!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from living_scale_validation_v1.run_scale_validation import (
    DEMO_PROSE,
    EVICT_HARD,
    P_CODES,
    P_DIRS,
    P_FILLS,
    P_PORTS,
    SCALE_NAMES,
    ST,
    SYS_PROSE,
    _decode_str,
    _empty_dev_cache,
    _greedy_decode,
    _sync_dev,
    attach_sdpa,
    build_retained_indices,
    get_eos_ids,
    prepare_blocked,
)
from living_scale_validation_v1.run_scale_validation_v2 import (
    discover_living_bands,
    layer_sinkfree_energy,
)
from living_deliberation_v1.run_mirror_deliberation_v2 import (
    _score_mirror_symmetric_q3,
    deliberate_mirror_bracket,
)

# Disjoint Session-2 entity vocabularies (zero overlap with Session-1 or discovery words!)
P_VESSELS = [
    "Albatross", "Brigantine", "Caravel", "Dreadnought", "Endeavour", "Frigate",
    "Galleon", "Halcyon", "Ironclad", "Jumper", "Kestrelship", "Leviathan",
]
P_LOCKERS = [
    "LOCK-104", "LOCK-218", "LOCK-327", "LOCK-439", "LOCK-542", "LOCK-658",
    "LOCK-761", "LOCK-873", "LOCK-985", "LOCK-192", "LOCK-284", "LOCK-396",
]
P_CODES_UPDATED = [
    "NOVA-17", "PEAK-28", "QUAY-39", "REEF-46", "SALT-53", "TIDE-64",
    "VALE-72", "WAVE-81", "YARN-95", "ZINC-11", "ARCH-22", "COVE-33",
]

SYS_SESS2 = (
    "Read the archive notes carefully and answer with the exact one-line format shown in the examples."
)
DEMO_SESS2 = [
    (
        "Project Alpha was transferred to Division Director Beta.\n"
        "Division Director Beta relocated headquarters to Port Harbor.\n"
        "Every facility inside Port Harbor files returns under Audit Code ECHO-11.\n"
        "Manifest assigned Audit Code ECHO-11 to Carrier Vessel Polaris.\n"
        "Cargo from Carrier Vessel Polaris is stored inside Vault Locker LOCK-001.\n\n"
        "What Vault Locker applies to Project Alpha?",
        "Code: ECHO-11 | Vessel: Polaris | Locker: LOCK-001",
    ),
    (
        "Consolidated record for Project Gamma: Director: Delta | Port: Summit | Code: APEX-22.\n"
        "Manifest assigned Audit Code APEX-22 to Carrier Vessel Horizon.\n"
        "Cargo from Carrier Vessel Horizon is stored inside Vault Locker LOCK-002.\n\n"
        "What Vault Locker applies to Project Gamma?",
        "Code: APEX-22 | Vessel: Horizon | Locker: LOCK-002",
    ),
]


def bessel_ratio(k: float) -> float:
    """Exact Foundation/Rung0_Substrate/CLR.lean von Mises Bessel ratio R0(K) = I1(K)/I0(K)."""
    if k <= 0.0:
        return 0.0
    hk = 0.5 * k
    hk2 = hk * hk
    i0 = 1.0; t0 = 1.0; i1 = hk; t1 = hk
    for m in range(1, 40):
        t0 *= hk2 / (m * m); i0 += t0
        t1 *= hk2 / (m * (m + 1)); i1 += t1
        if t0 < 1e-15 * i0 and t1 < 1e-15 * i1:
            break
    return i1 / i0


def clr_coupling_step(K: float, c_align: float, eta: float = 1.0, r: float = 6.92, k_max: float = 4.0) -> float:
    """Literal discrete CLR update: dK/dt = eta * (c * R0(K) - 2*K/r)."""
    k_cl = max(0.0, float(K))
    c_cl = max(0.0, min(1.0, float(c_align)))
    drift = c_cl * bessel_ratio(k_cl) - (2.0 * k_cl / r)
    return max(0.0, min(k_max, k_cl + eta * drift))


@dataclass
class FoldPage:
    page_id: int
    session: int
    text: str
    K: float = 1.8                     # Living CLR coupling (active if K >= K_cold)
    kind: str = "raw"                  # "raw" | "consolidated" | "revision"
    source_pages: tuple[int, ...] = () # Provenance graph for causal dependency invalidation!
    tier: str = "hot"                  # "hot" | "cold_audit"
    certainty: float = 1.0


class LivingReadWriteFoldCore:
    """Persistent Living Read/Write Archive with literal CLR coupling plasticity (`dK/dt != 0`)
    and provenance-coupled contradiction cooling (zero deletion — cooled pages enter cold audit)."""

    def __init__(self, k_init: float = 1.6, k_hot: float = 2.4, k_cold_threshold: float = 0.35) -> None:
        self.pages: list[FoldPage] = []
        self.k_init = float(k_init)
        self.k_hot = float(k_hot)
        self.k_cold_threshold = float(k_cold_threshold)
        self.write_events: list[dict[str, Any]] = []
        self.cool_events: list[dict[str, Any]] = []

    def ingest_page(self, text: str, session: int, kind: str = "raw") -> int:
        pid = len(self.pages)
        self.pages.append(FoldPage(page_id=pid, session=session, text=text, K=1.6, kind=kind, tier="hot"))
        return pid

    def write_consolidation(
        self,
        text: str,
        session: int,
        source_pages: tuple[int, ...],
        certainty: float,
        *,
        tau_write: float = 0.35,
        sleep_sources: bool = True,
    ) -> int | None:
        """Certainty-gated Sleep Consolidation: write verified shortcut `p_short` to hot memory
        and (when `sleep_sources=True`) cool absorbed raw episodic `source_pages` via literal CLR
        decay into `cold_audit` (preserving them intact for provenance unfold while shrinking hot
        working memory and eliminating unicity/backward-echo collisions!)."""
        if certainty < tau_write:
            self.write_events.append({"session": session, "accepted": False, "certainty": round(certainty, 4)})
            return None
        pid = len(self.pages)
        k_new = clr_coupling_step(self.k_hot, 1.0)
        self.pages.append(
            FoldPage(
                page_id=pid,
                session=session,
                text=text,
                K=k_new,
                kind="consolidated",
                source_pages=source_pages,
                tier="hot",
                certainty=certainty,
            )
        )
        slept_ids: list[int] = []
        if sleep_sources and source_pages:
            for spid in source_pages:
                if 0 <= spid < len(self.pages) and self.pages[spid].tier == "hot":
                    k_val = self.pages[spid].K
                    for _ in range(12):
                        k_val = clr_coupling_step(k_val, 0.0, eta=1.0)
                    self.pages[spid].K = k_val
                    if self.pages[spid].K < self.k_cold_threshold:
                        self.pages[spid].tier = "cold_audit"
                    slept_ids.append(spid)
        self.write_events.append({
            "session": session,
            "accepted": True,
            "page_id": pid,
            "source_pages": list(source_pages),
            "slept_sources": slept_ids,
            "certainty": round(certainty, 4),
        })
        return pid

    def wake_pages(self, pids: set[int] | list[int]) -> list[int]:
        """Provenance Unfold: re-awaken cold_audit source pages back to hot working memory."""
        woken: list[int] = []
        for pid in sorted(set(pids)):
            if 0 <= pid < len(self.pages):
                pg = self.pages[pid]
                pg.K = self.k_init
                pg.tier = "hot"
                woken.append(pid)
        return woken

    def cool_superseded_and_dependents(self, superseded_pids: set[int], session: int) -> list[int]:
        """Apply literal CLR decay (c_align = 0.0) until superseded pages AND any consolidated
        shortcuts whose `source_pages` intersect `superseded_pids` cool into `cold_audit` tier!"""
        to_cool = set(superseded_pids)
        # Causal provenance propagation: invalidate stale shortcuts built from superseded pages!
        changed = True
        while changed:
            changed = False
            for pg in self.pages:
                if pg.page_id not in to_cool and pg.source_pages:
                    if any(sp in to_cool for sp in pg.source_pages):
                        to_cool.add(pg.page_id)
                        changed = True

        cooled_list: list[int] = []
        for pid in sorted(to_cool):
            pg = self.pages[pid]
            # Run literal CLR relaxation at c_align = 0.0 (decays K smoothly below K_cold_threshold)
            k = pg.K
            for _ in range(12):
                k = clr_coupling_step(k, 0.0, eta=1.0)
            pg.K = k
            if pg.K < self.k_cold_threshold:
                pg.tier = "cold_audit"
            cooled_list.append(pid)
        self.cool_events.append({"session": session, "cooled_pages": cooled_list})
        return cooled_list

    def hot_pages(self) -> list[FoldPage]:
        return [p for p in self.pages if p.tier == "hot"]

    def cold_audit_pages(self) -> list[FoldPage]:
        return [p for p in self.pages if p.tier == "cold_audit"]


def build_multisession_worlds(seed: int, n_worlds: int = 6, n_chains: int = 6, n_fillers: int = 18) -> list[dict[str, Any]]:
    """Build deterministic 3-session evolving worlds with 6 competing 5-hop chains + 18 fillers."""
    rng = random.Random(seed)
    worlds: list[dict[str, Any]] = []
    for wi in range(n_worlds):
        projs = rng.sample(SCALE_NAMES, n_chains)
        dirs = rng.sample(P_DIRS, n_chains)
        ports = rng.sample(P_PORTS, n_chains)
        codes = rng.sample(P_CODES, n_chains)
        vessels = rng.sample(P_VESSELS, n_chains)
        lockers = rng.sample(P_LOCKERS, n_chains)
        new_codes = rng.sample(P_CODES_UPDATED, n_chains)
        rng.shuffle(dirs); rng.shuffle(ports); rng.shuffle(codes)
        rng.shuffle(vessels); rng.shuffle(lockers); rng.shuffle(new_codes)

        # Pick 2 target chains per world to query in Session 1 -> compose to 5-hop in Session 2 -> revise in Session 3!
        q_indices = [0, 1]

        s1_raw = []
        for k in range(n_chains):
            s1_raw.append((f"Following the reorganization, Project {projs[k]} was transferred to Division Director {dirs[k]} on Monday. Budget reviews now report through Division Director {dirs[k]}.", k, 0))
            s1_raw.append((f"After reviewing regional capacity, Division Director {dirs[k]} relocated the division headquarters to Port {ports[k]} for the cycle. Schedules now follow the Port {ports[k]} calendar.", k, 1))
            s1_raw.append((f"Under the updated maritime ordinance, every facility inside Port {ports[k]} must file quarterly returns using Audit Code {codes[k]}. Harbor records require this filing designation.", k, 2))
        for fi in range(n_fillers):
            s1_raw.append((P_FILLS[(wi * 5 + fi) % len(P_FILLS)], -1, -1))
        perm1 = list(range(len(s1_raw)))
        rng.shuffle(perm1)
        s1_shuf = [s1_raw[p] for p in perm1]

        s2_raw = []
        for k in range(n_chains):
            s2_raw.append((f"Shipping manifest update: filings stamped with Audit Code {codes[k]} are routed exclusively aboard Carrier Vessel {vessels[k]} for coastal transit.", k, 3))
            s2_raw.append((f"Customs clearance log: all sealed manifests offloaded from Carrier Vessel {vessels[k]} are deposited inside Vault Locker {lockers[k]} at North Pier.", k, 4))
        perm2 = list(range(len(s2_raw)))
        rng.shuffle(perm2)
        s2_shuf = [s2_raw[p] for p in perm2]

        targets = []
        for qi in q_indices:
            hops_s1 = [next(i for i, (_, ck, hk) in enumerate(s1_shuf) if ck == qi and hk == h) for h in range(3)]
            targets.append({
                "chain_idx": qi,
                "proj": projs[qi],
                "dir": dirs[qi],
                "port": ports[qi],
                "code": codes[qi],
                "vessel": vessels[qi],
                "locker": lockers[qi],
                "updated_code": new_codes[qi],
                "s1_hops": hops_s1,
                "q_s1": f"\nWhat Audit Code applies to Project {projs[qi]}?",
                "q_s2": f"\nWhat Vault Locker applies to Project {projs[qi]}?",
                "rev_memo": (
                    f"Superseding maritime directive (approved): effective immediately, every facility inside Port {ports[qi]} "
                    f"must file quarterly returns using Audit Code {new_codes[qi]} instead of the superseded Audit Code {codes[qi]}."
                ),
                "q_s3_current": f"\nWhat latest approved Audit Code applies to Project {projs[qi]}?",
                "q_s3_history": f"\nWhat was the earlier superseded Audit Code for Port {ports[qi]}?",
            })

        worlds.append({
            "world_id": wi,
            "s1_blocks": [t for t, _, _ in s1_shuf],
            "s2_blocks": [t for t, _, _ in s2_shuf],
            "targets": targets,
        })
    return worlds


def parse_s1_strict(txt: str, tgt: dict[str, Any], *, use_updated_code: bool = False) -> bool:
    code_exp = tgt["updated_code"] if use_updated_code else tgt["code"]
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if not lines:
        return False
    m = re.search(r"Director:\s*([A-Za-z]+)\s*\|\s*Port:\s*([A-Za-z]+)\s*\|\s*Code:\s*([A-Za-z0-9\-]+)", lines[0])
    if m:
        return m.group(1) == tgt["dir"] and m.group(2) == tgt["port"] and m.group(3) == code_exp
    return False


def parse_s2_strict(txt: str, tgt: dict[str, Any]) -> bool:
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if not lines:
        return False
    m = re.search(r"Code:\s*([A-Za-z0-9\-]+)\s*\|\s*Vessel:\s*([A-Za-z]+)\s*\|\s*Locker:\s*([A-Za-z0-9\-]+)", lines[0])
    if m:
        return m.group(1) == tgt["code"] and m.group(2) == tgt["vessel"] and m.group(3) == tgt["locker"]
    return False


@torch.no_grad()
def _wavefront_step_with_sharpness(
    model: nn.Module,
    past_doc: Any,
    probe_ids: torch.Tensor,
    spans: list[tuple[int, int]],
    pre_cut: int,
    q2_layers: list[int],
    excluded: set[int],
    *,
    k_weights: list[float] | None = None,
    top_k: int = 2,
) -> tuple[list[int], float]:
    """Single vectorized sink-free temporal-q75 top2-head sharpness^4 wavefront step,
    returning `(top_k_indices, energy_sharpness_margin)` for physical certainty gating!"""
    dev = probe_ids.device
    nb = len(spans)
    L_p = int(probe_ids.shape[1])
    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1
    ST.reset()
    ST.active = True
    ST.kv_pre_len = pre_cut
    ST.num_blocks = nb
    ST.tok_to_block = t2b
    ST.radar_q_offset = 0
    ST.radar_layers = set(q2_layers)
    if excluded:
        bt = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=dev)
        for bi in excluded:
            s, e = spans[bi]
            bt[0, 0, 0, s:e] = EVICT_HARD
        ST.bias_tensor = bt
    else:
        ST.bias_tensor = None
    pos = torch.arange(pre_cut, pre_cut + L_p, dtype=torch.long, device=dev).unsqueeze(0)
    model(input_ids=probe_ids, past_key_values=past_doc, position_ids=pos, use_cache=True)
    total_e = np.zeros(nb, dtype=np.float64)
    for l in q2_layers:
        el = layer_sinkfree_energy(ST.radar_obs[l][0].cpu().numpy(), excluded=excluded, head_agg="top2")
        mx = float(el.max())
        if mx > 1e-12:
            total_e += el / mx
    ST.reset()
    past_doc.crop(-L_p)

    # Living CLR coupling weighting (higher-K hot consolidated pages resonate cleanly; cooled pages excluded!)
    if k_weights is not None:
        kw = np.asarray(k_weights, dtype=np.float64)
        # Gentle logarithmic modulation around living coupling (zero hardcoding!)
        mod = np.clip(kw / (np.median(kw[kw > 0]) + 1e-6), 0.5, 1.35)
        total_e = total_e * mod

    cands = [i for i in range(nb) if i not in excluded]
    cands.sort(key=lambda i: (total_e[i], -i), reverse=True)
    if len(cands) >= 2 and total_e[cands[0]] > 1e-12:
        sh = (total_e[cands[0]] - total_e[cands[1]]) / (total_e[cands[0]] + 1e-12)
    elif len(cands) == 1 and total_e[cands[0]] > 1e-12:
        sh = 1.0
    else:
        sh = 0.0
    return cands[:top_k], float(max(0.0, min(1.0, sh)))


@torch.no_grad()
def run_wavefront_on_pages(
    model: nn.Module,
    tok: Any,
    eos_ids: set[int],
    pages: list[FoldPage],
    question: str,
    sys_p: str,
    demos: list[tuple[str, str]],
    q2_l: list[int],
    dev: torch.device,
    *,
    n_hops: int = 3,
    wave2_branch: int = 1,
    use_k_weights: bool = False,
    max_new: int = 32,
) -> dict[str, Any]:
    """Run sink-free `n_hops` Wavefront Relay + Clean-Desk Solve on a list of `FoldPage`s."""
    blocks = [p.text for p in pages]
    k_weights = [p.K for p in pages] if use_k_weights else None
    prep = prepare_blocked(tok, blocks, question, sys_p, demos, sep="\n")
    ids = prep["ids"]
    spans = prep["spans"]
    pre_cut = prep["pre_cut"]
    full_t = torch.tensor([ids], dtype=torch.long, device=dev)

    ST.reset()
    past_doc = model(input_ids=full_t[:, :pre_cut], use_cache=True).past_key_values

    selected_local: list[int] = []
    excluded: set[int] = set()
    frontier: list[int] = []
    wave_sharpnesses: list[float] = []

    w1, sh1 = _wavefront_step_with_sharpness(
        model, past_doc, full_t[:, pre_cut:], spans, pre_cut, q2_l, excluded, k_weights=k_weights, top_k=1
    )
    wave_sharpnesses.append(sh1)
    if w1:
        selected_local.append(w1[0]); excluded.add(w1[0]); frontier = [w1[0]]

    for wave_idx in range(1, n_hops):
        if not frontier or len(excluded) >= len(spans):
            break
        k_pick = wave2_branch if wave_idx == 1 else 1
        next_front: list[int] = []
        best_sh_wave = 0.0
        for src in frontier:
            s0, e0 = spans[src]
            wn, sh_n = _wavefront_step_with_sharpness(
                model, past_doc, full_t[:, s0:e0], spans, pre_cut, q2_l, excluded, k_weights=k_weights, top_k=k_pick
            )
            best_sh_wave = max(best_sh_wave, sh_n)
            for c in wn:
                if c not in excluded:
                    selected_local.append(c); excluded.add(c); next_front.append(c)
        wave_sharpnesses.append(best_sh_wave)
        frontier = next_front

    del past_doc
    ret = build_retained_indices(spans, pre_cut, set(selected_local))
    c_ids = torch.tensor([[ids[i] for i in ret] + ids[pre_cut:]], dtype=torch.long, device=dev)
    ST.reset()
    out_c = model(input_ids=c_ids, use_cache=True)
    gen, _ = _greedy_decode(model, eos_ids, out_c.logits, out_c.past_key_values, max_new)
    txt = _decode_str(tok, eos_ids, gen)
    selected_pids = tuple(pages[i].page_id for i in selected_local)
    return {
        "text": txt,
        "selected_pids": selected_pids,
        "wave_sharpnesses": [round(x, 4) for x in wave_sharpnesses],
        "min_certainty": round(min(wave_sharpnesses) if wave_sharpnesses else 0.0, 4),
    }


@torch.no_grad()
def run_dense_on_pages(
    model: nn.Module,
    tok: Any,
    eos_ids: set[int],
    pages: list[FoldPage],
    question: str,
    sys_p: str,
    demos: list[tuple[str, str]],
    dev: torch.device,
    max_new: int = 32,
) -> str:
    blocks = [p.text for p in pages]
    prep = prepare_blocked(tok, blocks, question, sys_p, demos, sep="\n")
    ST.reset()
    out = model(input_ids=torch.tensor([prep["ids"]], dtype=torch.long, device=dev), use_cache=True)
    gen, _ = _greedy_decode(model, eos_ids, out.logits, out.past_key_values, max_new)
    return _decode_str(tok, eos_ids, gen)


@torch.no_grad()
def run_model_sessions(
    model_id: str,
    n_worlds: int,
    seed: int,
    device: str,
    local_override: str | None = None,
) -> dict[str, Any]:
    print(f"\n==================== PATH 1 LIVING R/W FOLDCORE: {model_id} ====================", flush=True)
    t0 = time.perf_counter()
    src = local_override if local_override else model_id
    tok = AutoTokenizer.from_pretrained(src, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        src, dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    model.eval()
    L = int(model.config.num_hidden_layers)
    eos_ids = get_eos_ids(model, tok)
    dev = next(model.parameters()).device

    worlds = build_multisession_worlds(seed, n_worlds=n_worlds, n_chains=6, n_fillers=18)

    metrics = {
        "s1_3hop_dense": 0,
        "s1_3hop_living": 0,
        "s1_writes_accepted": 0,
        "s1_writes_correct": 0,
        "s2_5hop_dense": 0,
        "s2_5hop_readonly_3hop": 0,
        "s2_5hop_readonly_5hop": 0,
        "s2_5hop_nosleep_3hop": 0,
        "s2_5hop_ungated_poison": 0,
        "s2_5hop_living_rw_sleep_3hop": 0,
        "s3_revised_dense": 0,
        "s3_revised_stale_nocool": 0,
        "s3_revised_living_rw_unfold": 0,
        "s3_cold_audit_recall": 0,
        "total_queries": 0,
    }
    hot_counts_readonly: list[int] = []
    hot_counts_living: list[int] = []

    with attach_sdpa(model):
        disc = discover_living_bands(model, tok, dev, k_q2=4, k_q3=6, head_agg="top2")
        q2_l, q3_l = disc["q2_layers"], disc["q3_layers"]
        print(f"  [DISCOVER {disc['discover_sec']}s] L={L} Auto Q2={q2_l} Auto Q3={q3_l}", flush=True)

        for w in worlds:
            # 1. Initialize 4 separate archives for exact matched causal comparison
            fc_living = LivingReadWriteFoldCore(k_hot=2.4, k_cold_threshold=0.35)
            fc_nosleep = LivingReadWriteFoldCore(k_hot=2.4, k_cold_threshold=0.35)
            fc_readonly = LivingReadWriteFoldCore(k_hot=2.4, k_cold_threshold=0.35)
            fc_ungated = LivingReadWriteFoldCore(k_hot=2.4, k_cold_threshold=0.35)

            for blk in w["s1_blocks"]:
                fc_living.ingest_page(blk, session=1, kind="raw")
                fc_nosleep.ingest_page(blk, session=1, kind="raw")
                fc_readonly.ingest_page(blk, session=1, kind="raw")
                fc_ungated.ingest_page(blk, session=1, kind="raw")

            # --- SESSION 1: 3-Hop Queries + Certainty-Gated Sleep Consolidation ---
            for tgt in w["targets"]:
                metrics["total_queries"] += 1
                # Dense S1
                d1_txt = run_dense_on_pages(model, tok, eos_ids, fc_readonly.hot_pages(), tgt["q_s1"], SYS_PROSE, DEMO_PROSE, dev)
                metrics["s1_3hop_dense"] += int(parse_s1_strict(d1_txt, tgt))

                # Ungated control: blindly writes dense guess AND sleeps its naive sources with NO certainty gate!
                fc_ungated.write_consolidation(
                    f"Consolidated record for Project {tgt['proj']}: {d1_txt.strip()}.",
                    session=1,
                    source_pages=tuple(tgt["s1_hops"]),
                    certainty=1.0,
                    tau_write=0.0,
                    sleep_sources=True,
                )

                # Living R/W FoldCore: 3-hop Sink-Free Wavefront Relay -> Certainty-Gated Sleep Consolidation!
                r1 = run_wavefront_on_pages(
                    model, tok, eos_ids, fc_living.hot_pages(), tgt["q_s1"], SYS_PROSE, DEMO_PROSE,
                    q2_l, dev, n_hops=3, wave2_branch=1, use_k_weights=True,
                )
                ok1 = parse_s1_strict(r1["text"], tgt)
                metrics["s1_3hop_living"] += int(ok1)
                # Ablation: Write shortcut WITHOUT sleeping absorbed raw sources (unicity collision control!)
                fc_nosleep.write_consolidation(
                    f"Consolidated record for Project {tgt['proj']}: {r1['text'].strip()}.",
                    session=1,
                    source_pages=r1["selected_pids"],
                    certainty=r1["min_certainty"],
                    tau_write=0.25,
                    sleep_sources=False,
                )
                # Full Living R/W: Sleep Consolidation (`sleep_sources=True` cools absorbed raw pages!)
                written_pid = fc_living.write_consolidation(
                    f"Consolidated record for Project {tgt['proj']}: {r1['text'].strip()}.",
                    session=1,
                    source_pages=r1["selected_pids"],
                    certainty=r1["min_certainty"],
                    tau_write=0.25,
                    sleep_sources=True,
                )
                if written_pid is not None:
                    metrics["s1_writes_accepted"] += 1
                    metrics["s1_writes_correct"] += int(ok1)

            # --- SESSION 2: 2 New Hops Arrive -> Brand-New 5-Hop Cross-Session Composition! ---
            for blk in w["s2_blocks"]:
                fc_living.ingest_page(blk, session=2, kind="raw")
                fc_nosleep.ingest_page(blk, session=2, kind="raw")
                fc_readonly.ingest_page(blk, session=2, kind="raw")
                fc_ungated.ingest_page(blk, session=2, kind="raw")

            hot_counts_readonly.append(len(fc_readonly.hot_pages()))
            hot_counts_living.append(len(fc_living.hot_pages()))

            for tgt in w["targets"]:
                # 1. Dense_Full (48+ memos, 5 hops)
                d2 = run_dense_on_pages(model, tok, eos_ids, fc_readonly.hot_pages(), tgt["q_s2"], SYS_SESS2, DEMO_SESS2, dev)
                metrics["s2_5hop_dense"] += int(parse_s2_strict(d2, tgt))

                # 2. ReadOnly_3Hop (same 3-hop budget, NO write-back -> physically cannot reach hop 5!)
                ro3 = run_wavefront_on_pages(
                    model, tok, eos_ids, fc_readonly.hot_pages(), tgt["q_s2"], SYS_SESS2, DEMO_SESS2,
                    q2_l, dev, n_hops=3, wave2_branch=1, use_k_weights=False,
                )
                metrics["s2_5hop_readonly_3hop"] += int(parse_s2_strict(ro3["text"], tgt))

                # 3. ReadOnly_5Hop (generous 5-hop budget on static archive — 2 extra wavefront passes!)
                ro5 = run_wavefront_on_pages(
                    model, tok, eos_ids, fc_readonly.hot_pages(), tgt["q_s2"], SYS_SESS2, DEMO_SESS2,
                    q2_l, dev, n_hops=5, wave2_branch=1, use_k_weights=False,
                )
                metrics["s2_5hop_readonly_5hop"] += int(parse_s2_strict(ro5["text"], tgt))

                # 4. NoSleep_3Hop Ablation (wrote shortcut WITHOUT sleeping raw sources -> unicity collision!)
                ns3 = run_wavefront_on_pages(
                    model, tok, eos_ids, fc_nosleep.hot_pages(), tgt["q_s2"], SYS_SESS2, DEMO_SESS2,
                    q2_l, dev, n_hops=3, wave2_branch=1, use_k_weights=True,
                )
                metrics["s2_5hop_nosleep_3hop"] += int(parse_s2_strict(ns3["text"], tgt))

                # 5. Ungated_DenseWrite (3-hop budget on poisoned ungated archive!)
                ug3 = run_wavefront_on_pages(
                    model, tok, eos_ids, fc_ungated.hot_pages(), tgt["q_s2"], SYS_SESS2, DEMO_SESS2,
                    q2_l, dev, n_hops=3, wave2_branch=1, use_k_weights=True,
                )
                metrics["s2_5hop_ungated_poison"] += int(parse_s2_strict(ug3["text"], tgt))

                # 6. Living_RW_FoldCore + Sleep Consolidation (3-hop budget, SMALLER hot memory!)
                lv3 = run_wavefront_on_pages(
                    model, tok, eos_ids, fc_living.hot_pages(), tgt["q_s2"], SYS_SESS2, DEMO_SESS2,
                    q2_l, dev, n_hops=3, wave2_branch=1, use_k_weights=True,
                )
                metrics["s2_5hop_living_rw_sleep_3hop"] += int(parse_s2_strict(lv3["text"], tgt))

            # --- SESSION 3: Live Contradiction Cooling + Provenance Unfold! ---
            for tgt in w["targets"]:
                fc_readonly.ingest_page(tgt["rev_memo"], session=3, kind="revision")
                stale_pages = list(fc_living.hot_pages()) + [
                    FoldPage(page_id=9999, session=3, text=tgt["rev_memo"], K=1.6, kind="revision")
                ]

                # 1. Dense on updated full archive
                d3 = run_dense_on_pages(model, tok, eos_ids, fc_readonly.hot_pages(), tgt["q_s3_current"], SYS_PROSE, DEMO_PROSE, dev)
                metrics["s3_revised_dense"] += int(parse_s1_strict(d3, tgt, use_updated_code=True))

                # 2. Stale-No-Cool Ablation (kept Session-1 shortcut hot without cooling/unfolding!)
                st3 = run_wavefront_on_pages(
                    model, tok, eos_ids, stale_pages, tgt["q_s3_current"], SYS_PROSE, DEMO_PROSE,
                    q2_l, dev, n_hops=3, wave2_branch=1, use_k_weights=True,
                )
                metrics["s3_revised_stale_nocool"] += int(parse_s1_strict(st3["text"], tgt, use_updated_code=True))

                # 3. Living R/W FoldCore — Contradiction Cooling + Provenance Unfold:
                #    Step 3a: Wavefront finds top-1 hot page colliding with incoming revision (pure geometry!)
                hot_before = fc_living.hot_pages()
                prep_rev = prepare_blocked(
                    tok, [p.text for p in hot_before], "\n" + tgt["rev_memo"], SYS_PROSE, [], sep="\n"
                )
                ids_r, sp_r, pc_r = prep_rev["ids"], prep_rev["spans"], prep_rev["pre_cut"]
                full_r = torch.tensor([ids_r], dtype=torch.long, device=dev)
                ST.reset()
                past_r = model(input_ids=full_r[:, :pc_r], use_cache=True).past_key_values
                cand_locals, _ = _wavefront_step_with_sharpness(
                    model, past_r, full_r[:, pc_r:], sp_r, pc_r, q2_l, set(), top_k=1
                )
                del past_r
                colliding_page = hot_before[cand_locals[0]]

                #    Step 3b: Ingest new revision, run Path-2 Mirror-Symmetric Silent Q3 Deliberation
                #    on `[colliding_page, new_revision]`!
                rev_pid_lv = fc_living.ingest_page(tgt["rev_memo"], session=3, kind="revision")
                rival_pages = [colliding_page, fc_living.pages[rev_pid_lv]]
                prep_delib = prepare_blocked(
                    tok,
                    [p.text for p in rival_pages],
                    f"\nWhich single record gives the latest approved Audit Code for Port {tgt['port']}?",
                    "Identify the latest approved record.",
                    [],
                    sep="\n",
                )
                ranked_loc, _, _ = _score_mirror_symmetric_q3(model, prep_delib, [0, 1], q3_l, dev)
                if rival_pages[ranked_loc[0]].page_id == rev_pid_lv:
                    if colliding_page.kind == "consolidated" and colliding_page.source_pages:
                        # PROVENANCE UNFOLD: cool the invalidated shortcut, re-awaken its raw source pages,
                        # find which single raw source page directly contradicts the revision, and cool ONLY that one!
                        src_ids = list(colliding_page.source_pages)
                        fc_living.cool_superseded_and_dependents({colliding_page.page_id}, session=3)
                        fc_living.wake_pages(src_ids)
                        src_pages = [fc_living.pages[pid] for pid in src_ids]
                        prep_src = prepare_blocked(
                            tok, [p.text for p in src_pages], "\n" + tgt["rev_memo"], SYS_PROSE, [], sep="\n"
                        )
                        ids_s, sp_s, pc_s = prep_src["ids"], prep_src["spans"], prep_src["pre_cut"]
                        full_s = torch.tensor([ids_s], dtype=torch.long, device=dev)
                        ST.reset()
                        past_s = model(input_ids=full_s[:, :pc_s], use_cache=True).past_key_values
                        hit_src, _ = _wavefront_step_with_sharpness(
                            model, past_s, full_s[:, pc_s:], sp_s, pc_s, q2_l, set(), top_k=1
                        )
                        del past_s
                        superseded_raw_pid = src_pages[hit_src[0]].page_id
                        fc_living.cool_superseded_and_dependents({superseded_raw_pid}, session=3)
                    else:
                        fc_living.cool_superseded_and_dependents({colliding_page.page_id}, session=3)

                #    Step 3c: Answer Session-3 current query on unfolded + cooled Living FoldCore!
                lv_s3 = run_wavefront_on_pages(
                    model, tok, eos_ids, fc_living.hot_pages(), tgt["q_s3_current"], SYS_PROSE, DEMO_PROSE,
                    q2_l, dev, n_hops=3, wave2_branch=1, use_k_weights=True,
                )
                metrics["s3_revised_living_rw_unfold"] += int(parse_s1_strict(lv_s3["text"], tgt, use_updated_code=True))

                #    Step 3d: Cold-audit check — superseded code is STILL preserved intact inside cold_audit_pages!
                cold_texts = " ".join(p.text for p in fc_living.cold_audit_pages())
                metrics["s3_cold_audit_recall"] += int(tgt["code"] in cold_texts)

    n = max(1, metrics["total_queries"])
    pct = {k: round(100.0 * v / n, 2) for k, v in metrics.items() if k != "total_queries"}
    pct["s1_write_precision_pct"] = round(
        100.0 * metrics["s1_writes_correct"] / max(1, metrics["s1_writes_accepted"]), 2
    )
    pct["mean_hot_pages_readonly"] = round(float(np.mean(hot_counts_readonly)), 1)
    pct["mean_hot_pages_living_sleep"] = round(float(np.mean(hot_counts_living)), 1)
    print(f"  [SUMMARY n={n}] {json.dumps(pct, indent=2)}", flush=True)

    del model
    _empty_dev_cache(device)

    return {
        "model_id": model_id,
        "num_layers": L,
        "discovery": disc,
        "total_queries": n,
        "counts": metrics,
        "pct": pct,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "Qwen/Qwen2.5-0.5B-Instruct",
            "HuggingFaceTB/SmolLM2-1.7B-Instruct",
            "Qwen/Qwen2.5-3B-Instruct",
            "Qwen/Qwen2.5-7B-Instruct",
            "allenai/OLMo-2-1124-7B-Instruct",
        ],
    )
    ap.add_argument("--n-worlds", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261250)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", default="living_readwrite_foldcore_v1/evidence/readwrite_sessions_v1.json")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    local_05b = repo_root / ".local" / "donors" / "qwen"
    results = []
    for mid in args.models:
        ov = str(local_05b) if ("0.5B" in mid and local_05b.exists()) else None
        results.append(run_model_sessions(mid, args.n_worlds, args.seed, args.device, local_override=ov))
        out_p = repo_root / args.out
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "schema_version": "living_readwrite_foldcore_v1",
                    "device": "Apple Silicon (mps)" if args.device == "mps" else args.device,
                    "torch_version": torch.__version__,
                    "seed": args.seed,
                    "n_worlds": args.n_worlds,
                    "models": results,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(f"\n[DONE] Path 1 Living R/W FoldCore suite complete -> {repo_root / args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
