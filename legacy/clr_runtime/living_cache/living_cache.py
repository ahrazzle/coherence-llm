"""LivingCache — fold/unfold KV as persistent agent memory.

Composes (imports; never modifies) the fold_kv machinery:
  * ChunkedFoldedRunner (gemma_fold)  — constant-cost folded decode + retained store
  * UnfoldController      (unfold)     — index-triggered exact recall path
  * a SAVE/LOAD layer                  — session persistence (this file)

State that IS the memory (serialized on save):
  * per owner cache: exact window (ex_*), O(log T) monoid bins, retained evicted store
  * the stock DynamicCache `_past` of the sliding-window layers (bounded)
  * absolute position counters (total_tokens) so appended sessions position correctly
  * the raw token-id history (the PORTABLE text layer — recall decodes spans from it)

Design doc: docs/LIVING_CACHE_DESIGN_2026-07-17.md.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import torch

from clr_runtime.fold_kv.gemma_fold import ChunkedFoldedRunner
from clr_runtime.fold_kv.fold_cache import FoldingLayerCache, _Bin, rope_cos_sin, apply_rope
from clr_runtime.fold_kv.unfold import UnfoldController


def _cpu(t):
    return None if t is None else t.detach().to("cpu")


def _bin_state(b: _Bin) -> dict:
    return dict(
        level=b.level, mass=b.mass, sum_pos=b.sum_pos,
        pos_lo=b.pos_lo, pos_hi=b.pos_hi,
        sum_k=_cpu(b.sum_k), sum_v=_cpu(b.sum_v),
        sum_k2=_cpu(b.sum_k2), sum_kv=_cpu(b.sum_kv), sum_kkT=_cpu(b.sum_kkT),
    )


def _bin_from_state(s: dict, device, dtype) -> _Bin:
    def mv(t):
        return None if t is None else t.to(device, dtype)
    return _Bin(
        level=s["level"], mass=s["mass"], sum_pos=s["sum_pos"],
        pos_lo=s["pos_lo"], pos_hi=s["pos_hi"],
        sum_k=mv(s["sum_k"]), sum_v=mv(s["sum_v"]),
        sum_k2=mv(s["sum_k2"]), sum_kv=mv(s["sum_kv"]), sum_kkT=mv(s["sum_kkT"]),
    )


def _cache_state(c: FoldingLayerCache) -> dict:
    """Everything needed to reconstruct a FoldingLayerCache except inv_freq (model-derived)."""
    return dict(
        n_kv=c.n_kv, head_dim=c.head_dim, exact_window=c.exact_window,
        rung=c.rung, value_corr=c.value_corr, retain_evicted=c.retain_evicted,
        laplace_gate=c.laplace_gate, gate_mass_thresh=c.gate_mass_thresh,
        gate_mag_thresh=c.gate_mag_thresh, total_tokens=c.total_tokens,
        ex_k=_cpu(c.ex_k), ex_v=_cpu(c.ex_v), ex_pos=_cpu(c.ex_pos),
        bins=[_bin_state(b) for b in c.bins],
        ret_chunks=c._ret_chunks,  # already CPU f16
        unfold_cap=c.unfold_cap, unfold_ttl=c.unfold_ttl,
    )


def _cache_from_state(s: dict, inv_freq, device, dtype) -> FoldingLayerCache:
    c = FoldingLayerCache(
        n_kv=s["n_kv"], head_dim=s["head_dim"], inv_freq=inv_freq,
        exact_window=s["exact_window"], device=device, dtype=dtype,
        rung=s["rung"], value_corr=s["value_corr"],
        retain_evicted=s["retain_evicted"], laplace_gate=s["laplace_gate"],
        gate_mass_thresh=s["gate_mass_thresh"], gate_mag_thresh=s["gate_mag_thresh"],
    )
    c.total_tokens = s["total_tokens"]
    c.ex_k = None if s["ex_k"] is None else s["ex_k"].to(device, dtype)
    c.ex_v = None if s["ex_v"] is None else s["ex_v"].to(device, dtype)
    c.ex_pos = None if s["ex_pos"] is None else s["ex_pos"].to(device, dtype)
    c.bins = [_bin_from_state(b, device, dtype) for b in s["bins"]]
    c._ret_chunks = s["ret_chunks"]
    c._ret_cat = None
    c.unfold_cap = s["unfold_cap"]
    c.unfold_ttl = s["unfold_ttl"]
    return c


def _move_past(past, device):
    """Move a DynamicCache's per-layer K/V tensors to `device`, in place. Returns it."""
    if past is None:
        return None
    layers = getattr(past, "layers", None)
    if layers is not None:
        for l in layers:
            if getattr(l, "keys", None) is not None:
                l.keys = l.keys.to(device)
            if getattr(l, "values", None) is not None:
                l.values = l.values.to(device)
    return past


class LivingCache:
    """Session-spanning fold memory over one frozen model.

    Usage:
        mem = LivingCache(model, tok, exact_window=256, rung="floor")
        mem.ingest(long_text)                 # session 1 cold prefill
        mem.save("agent.pt")
        ...
        mem = LivingCache.load("agent.pt", model, tok)   # cold rehydrate, no re-prefill
        text = mem.generate("what was today about?")     # gist in context
        spans = mem.recall("the account code")           # exact spans on demand
    """

    def __init__(self, model, tok, exact_window: int = 256, rung: str = "floor",
                 tau: float = 0.52, span: int = 16, match_space: str = "rope",
                 arm_recall: bool = True):
        self.model = model
        self.tok = tok
        self.exact_window = exact_window
        self.rung = rung
        self.tau = tau
        self.span = span
        self.match_space = match_space
        self.device = next(model.parameters()).device
        self.runner = ChunkedFoldedRunner(model, exact_window=exact_window,
                                          rung=rung, retain_evicted=True)
        self.ctl: UnfoldController | None = None
        self.arm_recall = arm_recall
        self.token_ids: list[int] = []   # portable text layer (whole history)

    # ---- lifecycle --------------------------------------------------------
    def _arm_controller(self):
        self.ctl = UnfoldController(self.runner, tau=self.tau, span=self.span,
                                    match_space=self.match_space)
        self.runner.unfold_ctl = self.ctl

    @torch.no_grad()
    def ingest(self, text: str) -> None:
        """Cold-start ingest of a long transcript (session 1): chunked exact prefill,
        then fold. Populates the retained store. Only valid on a FRESH cache."""
        ids = self.tok(text, return_tensors="pt").input_ids.to(self.device)
        self.token_ids = ids[0].tolist()
        self.runner.prefill(ids)
        if self.arm_recall:
            self._arm_controller()

    @torch.no_grad()
    def append_tokens(self, ids: list[int]) -> torch.Tensor:
        """Feed tokens as decode steps (they attend over the folded history).
        Returns the last-position logits. Use for continuing a loaded session."""
        logits = None
        for t in ids:
            logits = self.runner.decode_step(int(t))
            self.token_ids.append(int(t))
        return logits

    @torch.no_grad()
    def generate(self, prompt: str, max_new: int = 24, add_special: bool = False) -> str:
        """Greedy decode `prompt` continuation with the unfold controller armed
        (auto-recall fires during decode). Returns the generated text."""
        if self.ctl is None and self.arm_recall:
            self._arm_controller()
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=add_special).input_ids[0].tolist()
        logits = self.append_tokens(ids)
        out_ids = []
        for _ in range(max_new):
            nxt = int(torch.argmax(logits).item())
            if nxt == self.tok.eos_token_id:
                break
            out_ids.append(nxt)
            logits = self.runner.decode_step(nxt)
            self.token_ids.append(nxt)
        return self.tok.decode(out_ids)

    @torch.no_grad()
    def recall(self, query: str, top_k: int = 1) -> list[dict]:
        """Explicit unfold-by-query. Feeds the query through the model (arming the
        auto-trigger), then returns the fired spans decoded from the token log.
        The fired rows stay armed as exact KV, so a following generate() is exact."""
        if self.ctl is None:
            self._arm_controller()
        n_fires_before = len(self.ctl.fires)
        ids = self.tok(query, return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()
        self.append_tokens(ids)
        new_fires = self.ctl.fires[n_fires_before:]
        spans = []
        for f in new_fires[-top_k:] if top_k else new_fires:
            lo, hi = f["span"]
            # span indices are into the retained (== position) order; map to token ids
            text = self.tok.decode(self.token_ids[lo:hi]) if hi <= len(self.token_ids) else ""
            spans.append({"row_pos": f["row_pos"], "span": [lo, hi],
                          "score": f["score"], "text": text})
        return spans

    # ---- persistence ------------------------------------------------------
    def save(self, path: str) -> dict:
        """Serialize the whole memory (fold caches + sliding KV + counters + token log).
        Returns a small stats dict (bytes written per component)."""
        fold_states = {i: _cache_state(c) for i, c in self.runner.fold_caches.items()}
        # The sliding-window layers' stock cache is a BOUNDED (w=512) DynamicCache —
        # persisting it is O(1), not the interesting O(log T) part. Pickle a CPU copy
        # of the object directly (robust within the same environment; cross-version
        # portability of the pickled cache object is not guaranteed — a named limit).
        past = self.runner._past
        _move_past(past, "cpu")
        try:
            blob = dict(
                format="living_cache/1",
                config=dict(exact_window=self.exact_window, rung=self.rung,
                            tau=self.tau, span=self.span, match_space=self.match_space),
                fold_states=fold_states,
                owner_layers=self.runner.owner_layers,
                full_layers=self.runner.full_layers,
                past=past,
                total_tokens=self.runner.total_tokens,
                token_ids=self.token_ids,
            )
            torch.save(blob, path)
        finally:
            _move_past(past, self.device)  # restore live object to device
        return dict(path=path, n_owner=len(fold_states), total_tokens=self.runner.total_tokens)

    @classmethod
    @torch.no_grad()
    def load(cls, path: str, model, tok) -> "LivingCache":
        """Cold rehydrate — reconstruct the runner state; NO history re-prefill."""
        blob = torch.load(path, weights_only=False)
        cfg = blob["config"]
        self = cls(model, tok, exact_window=cfg["exact_window"], rung=cfg["rung"],
                   tau=cfg["tau"], span=cfg["span"], match_space=cfg["match_space"])
        device = self.device
        inv_freq = self.runner.inv_freq
        # rebuild fold caches
        self.runner.fold_caches = {
            i: _cache_from_state(s, inv_freq, device, torch.float32)
            for i, s in blob["fold_states"].items()
        }
        self.runner.total_tokens = blob["total_tokens"]
        self.token_ids = blob["token_ids"]
        # rehydrate the bounded sliding-layer stock DynamicCache (pickled object)
        self.runner._past = _move_past(blob["past"], device)
        self.runner._patch(True)  # re-install folded-attn forwards on full layers
        if self.arm_recall:
            self._arm_controller()
        return self
