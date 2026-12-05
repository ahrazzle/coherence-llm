"""Wire the FoldingLayerCache into Gemma4-E2B's decode loop (the HYBRID test).

Gemma4-E2B (google/gemma-4-E2B-it) is the small sibling of the compressed 26B:
35 layers, 28 sliding-window (w=512, cache already constant in T) and 7
full-attention layers [4,9,14,19,24,29,34]. KV sharing (num_kv_shared_layers=20)
means full layers 19/24/29/34 reuse layer 14's KV — so only THREE fold caches
(layers 4, 9, 14) govern the model's entire growth component.

Design (differs from qwen_fold, which patches every layer and re-runs prefill):

  * PREFILL IS FULLY STOCK (use_cache=True): exact, and HF's own shared-layer
    machinery populates everything. Afterwards we harvest the three owner
    layers' cached keys, UNROPE them back to the content frame (RoPE inverse is
    the conjugate rotation), feed them through FoldingLayerCache.append (which
    folds all but the exact window into bins), and truncate those layers'
    stock cache entries to free the O(T) storage.
  * DECODE patches only the 7 full-attention layers' forward: owner layers
    append content-frame k/v to their fold cache; shared layers skip k/v
    entirely and attend against their owner's cache. Sliding layers stay
    completely stock (bounded cache, stock mask/rope).

The 'proportional' full-attention RoPE already folds the partial-rotary factor
into inv_freq (len 256 -> cos/sin cover all 512 dims, attention_scaling 1.0),
verified against Gemma4TextRotaryEmbedding, so fold_cache's rope helpers apply
unmodified.
"""

from __future__ import annotations

import copy
import types

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .fold_cache import FoldingLayerCache, rope_cos_sin, apply_rope
from .semantic_unfold import SemanticUnfoldController, UNFOLD_ROW_CAP

MODEL_ID = "google/gemma-4-E2B-it"
MODEL_REVISION = "3e22461f65e89153144f8adb70e3b8c2cc9845a7"
TOKENIZER_EXTRA_SPECIAL_TOKENS = {"video_token": "<|video|>"}


def load_model(
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    revision: str | None = MODEL_REVISION,
):
    tok = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=revision,
        # Snapshot 3e224 stores this as a one-item list; Transformers 4.57
        # requires the equivalent named mapping. The token id stays 258884.
        extra_special_tokens=TOKENIZER_EXTRA_SPECIAL_TOKENS,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        revision=revision,
    )
    model.to(device).eval()
    return tok, model


def text_model(model):
    """The Gemma4 text stack (handles the multimodal wrapper)."""
    for path in ("model.language_model", "model", "language_model"):
        obj = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and hasattr(obj, "layers"):
            return obj
    raise AttributeError("could not locate text stack with .layers")


def _clone_past_structure(past):
    """Clone mutable cache containers while sharing immutable base tensors.

    Transformers 5.5 dynamic cache layers update by assigning freshly
    concatenated tensors, not by mutating the existing K/V bytes. Rebuilding
    only the cache/layer containers therefore gives each question an isolated
    decode branch without copying the whole MPS prefill cache.
    """
    if past is None:
        return None
    layers = getattr(past, "layers", None)
    if layers is None:
        return copy.deepcopy(past)
    cloned = copy.copy(past)
    cloned.layers = [copy.copy(layer) for layer in layers]
    if hasattr(past, "shared_layers"):
        cloned.shared_layers = dict(past.shared_layers)
    return cloned


def unrope(x_roped: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Exact RoPE inverse (conjugate rotation). x: [..., N, d]; cos/sin: [N, d]."""
    return apply_rope(x_roped, cos, -sin)


def _folding_full_attn_forward(self, hidden_states, position_embeddings, attention_mask=None,
                               past_key_values=None, **kwargs):
    """Decode-only replacement for a full-attention Gemma4TextAttention.

    Assumes single-sequence, single-token decode (m == 1); prefill must run
    stock (the FoldedRunner guarantees both).
    """
    bsz, m, _ = hidden_states.shape
    assert bsz == 1 and m == 1, "folded full-attn forward is decode-only (m=1)"
    d = self.head_dim
    cos, sin = position_embeddings  # [1, 1, d] — stock, absolute position

    q = self.q_proj(hidden_states).view(1, 1, -1, d)
    q = self.q_norm(q)
    q_r = (q * cos.unsqueeze(2) + _rotate_half(q) * sin.unsqueeze(2))  # [1,1,H,d]
    q_r = q_r[0, 0].float()  # [H, d]

    runner = self._fold_runner
    if self.is_kv_shared_layer:
        owner = self.kv_shared_layer_index
        cache: FoldingLayerCache = runner.fold_caches[owner]
    else:
        owner = self.layer_idx
        cache = runner.fold_caches[owner]
        k = self.k_norm(self.k_proj(hidden_states).view(1, 1, -1, d))  # content frame
        v = self.v_norm(self.v_proj(hidden_states).view(1, 1, -1, d))
        pos = torch.tensor([float(runner.total_tokens)], device=hidden_states.device)
        cache.append(k[0].transpose(0, 1).float(), v[0].transpose(0, 1).float(), pos)

    semantic_ctl = getattr(runner, "semantic_ctl", None)
    if (
        semantic_ctl is not None
        and semantic_ctl.query_active
        and not self.is_kv_shared_layer
    ):
        semantic_ctl.observe_query(
            owner,
            q_pre=q[0, 0].float(),
            n_kv_groups=self.num_key_value_groups,
        )

    ctl = getattr(runner, "unfold_ctl", None)
    if ctl is not None:
        ctl.on_query(owner, cache, q_pre=q[0, 0].float(), q_roped=q_r,
                     q_pos=float(runner.total_tokens),
                     n_kv_groups=self.num_key_value_groups)
    out = cache.attend(q_r, float(runner.total_tokens), self.scaling, self.num_key_value_groups)
    out = out.reshape(1, 1, -1).to(hidden_states.dtype)
    return self.o_proj(out), None


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class FoldedRunner:
    """Hybrid folded decode: stock prefill, folded full-attention decode."""

    def __init__(self, model, exact_window=256, rung="floor", value_corr=False,
                 retain_evicted=False, laplace_gate="none",
                 gate_mass_thresh=0.01, gate_mag_thresh=0.0,
                 semantic_unfold=False):
        self.rung = rung
        self.value_corr = value_corr
        self.laplace_gate = laplace_gate
        self.gate_mass_thresh = gate_mass_thresh
        self.gate_mag_thresh = gate_mag_thresh
        self.retain_evicted = retain_evicted
        self.unfold_ctl = None  # optional UnfoldController (see unfold.py)
        self.model = model
        self.tm = text_model(model)
        self.device = next(model.parameters()).device
        cfg = self.tm.config if hasattr(self.tm, "config") else model.config
        self.exact_window = exact_window
        self.full_layers = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
        self.owner_layers = [i for i in self.full_layers
                             if not self.tm.layers[i].self_attn.is_kv_shared_layer]
        self.semantic_ctl = (
            SemanticUnfoldController(owner_layers=tuple(self.owner_layers))
            if semantic_unfold
            else None
        )
        self.inv_freq = self.tm.rotary_emb.full_attention_inv_freq.float().to(self.device)
        self.fold_caches: dict[int, FoldingLayerCache] = {}
        self.total_tokens = 0
        self._past = None
        self._orig = {}
        for i in self.full_layers:
            attn = self.tm.layers[i].self_attn
            self._orig[i] = attn.forward
            attn._fold_runner = self

    def _patch(self, on: bool):
        for i in self.full_layers:
            attn = self.tm.layers[i].self_attn
            attn.forward = (types.MethodType(_folding_full_attn_forward, attn)
                            if on else self._orig[i])

    def restore(self):
        self._patch(False)
        for i in self.full_layers:
            attn = self.tm.layers[i].self_attn
            if getattr(attn, "_fold_runner", None) is self:
                delattr(attn, "_fold_runner")

    def entries_per_layer(self) -> int:
        c = self.fold_caches[self.owner_layers[-1]]
        return c.n_entries

    def _attach_semantic_eviction_observers(self) -> None:
        if self.semantic_ctl is None:
            return
        for owner, cache in self.fold_caches.items():
            cache.eviction_observer = (
                lambda k, v, pos, owner=owner:
                self.semantic_ctl.ingest_evicted_row(owner, k, v, pos)
            )

    def _ingest_semantic_prefill(
        self,
        keys_by_owner: dict[int, torch.Tensor] | None,
        values_by_owner: dict[int, torch.Tensor] | None,
        positions: torch.Tensor,
    ) -> None:
        if (
            self.semantic_ctl is None
            or keys_by_owner is None
            or values_by_owner is None
        ):
            return
        positions_by_owner = {
            owner: positions
            for owner in self.owner_layers
        }
        self.semantic_ctl.ingest_prefill(
            keys_by_owner,
            values_by_owner,
            positions_by_owner,
        )
        self._attach_semantic_eviction_observers()

    def begin_semantic_query(self) -> None:
        if self.semantic_ctl is None:
            raise RuntimeError("semantic unfold is disabled on this runner")
        self.semantic_ctl.begin_semantic_query()

    def finish_semantic_query_and_unfold(
        self,
        score_mode: str = "native-query-contrast",
        selected_payload_digests: list[str] | tuple[str, ...] | None = None,
    ):
        if self.semantic_ctl is None:
            raise RuntimeError("semantic unfold is disabled on this runner")
        return self.semantic_ctl.finish_semantic_query_and_unfold(
            self.fold_caches,
            q_pos=float(self.total_tokens),
            score_mode=score_mode,
            selected_payload_digests=selected_payload_digests,
        )

    def refold_semantic_query(self) -> int:
        if self.semantic_ctl is None:
            raise RuntimeError("semantic unfold is disabled on this runner")
        return self.semantic_ctl.refold_semantic_query(self.fold_caches)

    def begin_owner_eviction_barrier(self) -> None:
        """Match strict-surgery answer-window eviction semantics on controls."""
        opened = []
        try:
            for owner in self.owner_layers:
                self.fold_caches[owner].begin_eviction_barrier()
                opened.append(owner)
        except Exception:
            for owner in reversed(opened):
                self.fold_caches[owner].end_eviction_barrier()
            raise

    def end_owner_eviction_barrier(self) -> None:
        for owner in self.owner_layers:
            cache = self.fold_caches[owner]
            if cache._strict_surgery_journal is not None:
                raise RuntimeError(
                    "cannot close owner eviction barrier during strict surgery"
                )
            if cache._eviction_barrier_depth <= 0:
                raise RuntimeError("owner eviction barrier is not active")
        for owner in self.owner_layers:
            self.fold_caches[owner].end_eviction_barrier()

    def snapshot_decode_state(self) -> dict:
        """Clone mutable decode state for repeatable question batteries.

        The semantic bank is sealed first and shared across snapshots. Its
        payload tensors/cells are immutable after sealing; copying tens of
        megabytes of identical host rows for every question changes no model
        state and needlessly dominates the battery.
        """
        semantic_snapshot = None
        if self.semantic_ctl is not None:
            self.semantic_ctl.seal_bank()
            semantic_snapshot = copy.deepcopy(
                self.semantic_ctl,
                memo={id(self.semantic_ctl.bank): self.semantic_ctl.bank},
            )
        return {
            "fold_caches": copy.deepcopy(self.fold_caches),
            "past": _clone_past_structure(self._past),
            "total_tokens": self.total_tokens,
            "semantic_ctl": semantic_snapshot,
        }

    def restore_decode_state(self, snapshot: dict) -> None:
        """Restore a state made by :meth:`snapshot_decode_state` exactly."""
        self.fold_caches = copy.deepcopy(snapshot["fold_caches"])
        self._past = _clone_past_structure(snapshot["past"])
        self.total_tokens = int(snapshot["total_tokens"])
        semantic_snapshot = snapshot["semantic_ctl"]
        self.semantic_ctl = (
            None
            if semantic_snapshot is None
            else copy.deepcopy(
                semantic_snapshot,
                memo={
                    id(semantic_snapshot.bank): semantic_snapshot.bank,
                },
            )
        )
        self._attach_semantic_eviction_observers()

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Stock exact prefill; then harvest + fold the owner layers' caches."""
        self._patch(False)
        out = self.model(input_ids=input_ids, use_cache=True)
        self._past = out.past_key_values
        L = input_ids.shape[1]
        self.total_tokens = L
        positions = torch.arange(L, device=self.device, dtype=torch.float32)
        cos, sin = rope_cos_sin(positions, self.inv_freq)  # [L, d]
        layers = getattr(self._past, "layers", None)
        folded_stop = max(0, L - self.exact_window)
        semantic_keys = {} if self.semantic_ctl is not None else None
        semantic_values = {} if self.semantic_ctl is not None else None
        for i in self.owner_layers:
            k_roped = layers[i].keys[0].float()   # [n_kv, L, d] (post-norm, roped)
            v = layers[i].values[0].float()       # [n_kv, L, d] (post-norm)
            k_content = unrope(k_roped, cos, sin)
            if semantic_keys is not None and semantic_values is not None:
                semantic_keys[i] = k_content[:, :folded_stop, :]
                semantic_values[i] = v[:, :folded_stop, :]
            cache = FoldingLayerCache(
                n_kv=k_roped.shape[0], head_dim=k_roped.shape[2], inv_freq=self.inv_freq,
                exact_window=self.exact_window, device=self.device, dtype=torch.float32,
                rung=self.rung, value_corr=self.value_corr,
                retain_evicted=self.retain_evicted,
                laplace_gate=self.laplace_gate,
                gate_mass_thresh=self.gate_mass_thresh,
                gate_mag_thresh=self.gate_mag_thresh,
            )
            cache.append(k_content, v, positions)
            if self.semantic_ctl is not None:
                cache.unfold_cap = UNFOLD_ROW_CAP
            self.fold_caches[i] = cache
            # free the O(T) stock storage for this layer
            layers[i].keys = layers[i].keys[:, :, :0, :]
            layers[i].values = layers[i].values[:, :, :0, :]
        if hasattr(self._past, "shared_layers"):
            self._past.shared_layers = {}
        self._ingest_semantic_prefill(
            semantic_keys,
            semantic_values,
            positions[:folded_stop],
        )
        self._patch(True)
        return out.logits[0, -1]

    @torch.no_grad()
    def decode_step(self, token_id: int) -> torch.Tensor:
        inp = torch.tensor([[token_id]], device=self.device)
        cache_position = torch.tensor([self.total_tokens], device=self.device)
        out = self.model(input_ids=inp, use_cache=True, past_key_values=self._past,
                         cache_position=cache_position)
        self.total_tokens += 1
        return out.logits[0, -1]


class ChunkedFoldedRunner(FoldedRunner):
    """FoldedRunner with CHUNKED stock prefill — bounds the O(chunk x T) attention
    transient that trips the memory watchdog on >6k single-shot prefills.
    Semantically identical exact prefill (promoted here from
    scripts/analysis/unfold_trigger_probe.py)."""

    PREFILL_CHUNK = 1024

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        self._patch(False)
        L = input_ids.shape[1]
        past = None
        for s in range(0, L, self.PREFILL_CHUNK):
            chunk = input_ids[:, s: s + self.PREFILL_CHUNK]
            cache_position = torch.arange(s, s + chunk.shape[1], device=self.device)
            out = self.model(input_ids=chunk, use_cache=True, past_key_values=past,
                             cache_position=cache_position)
            past = out.past_key_values
            if self.device.type == "mps":
                torch.mps.synchronize(); torch.mps.empty_cache()
        self._past = past
        self.total_tokens = L
        positions = torch.arange(L, device=self.device, dtype=torch.float32)
        cos, sin = rope_cos_sin(positions, self.inv_freq)
        layers = getattr(self._past, "layers", None)
        folded_stop = max(0, L - self.exact_window)
        semantic_keys = {} if self.semantic_ctl is not None else None
        semantic_values = {} if self.semantic_ctl is not None else None
        for i in self.owner_layers:
            k_roped = layers[i].keys[0].float()
            v = layers[i].values[0].float()
            k_content = unrope(k_roped, cos, sin)
            if semantic_keys is not None and semantic_values is not None:
                semantic_keys[i] = k_content[:, :folded_stop, :]
                semantic_values[i] = v[:, :folded_stop, :]
            cache = FoldingLayerCache(
                n_kv=k_roped.shape[0], head_dim=k_roped.shape[2], inv_freq=self.inv_freq,
                exact_window=self.exact_window, device=self.device, dtype=torch.float32,
                rung=self.rung, value_corr=self.value_corr,
                retain_evicted=self.retain_evicted,
                laplace_gate=self.laplace_gate,
                gate_mass_thresh=self.gate_mass_thresh,
                gate_mag_thresh=self.gate_mag_thresh,
            )
            cache.append(k_content, v, positions)
            if self.semantic_ctl is not None:
                cache.unfold_cap = UNFOLD_ROW_CAP
            self.fold_caches[i] = cache
            layers[i].keys = layers[i].keys[:, :, :0, :]
            layers[i].values = layers[i].values[:, :, :0, :]
        if hasattr(self._past, "shared_layers"):
            self._past.shared_layers = {}
        self._ingest_semantic_prefill(
            semantic_keys,
            semantic_values,
            positions[:folded_stop],
        )
        self._patch(True)
        return out.logits[0, -1]


class ChunkedFullKVRunner:
    """Stock decode with chunked prefill (memory-bounded, exact)."""

    PREFILL_CHUNK = 1024

    def __init__(self, model):
        self.model = model
        self.device = next(model.parameters()).device
        self._past = None
        self.total_tokens = 0

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        L = input_ids.shape[1]
        past = None
        for s in range(0, L, self.PREFILL_CHUNK):
            chunk = input_ids[:, s: s + self.PREFILL_CHUNK]
            cache_position = torch.arange(s, s + chunk.shape[1], device=self.device)
            out = self.model(input_ids=chunk, use_cache=True, past_key_values=past,
                             cache_position=cache_position)
            past = out.past_key_values
            if self.device.type == "mps":
                torch.mps.synchronize(); torch.mps.empty_cache()
        self._past = past
        self.total_tokens = L
        return out.logits[0, -1]

    @torch.no_grad()
    def decode_step(self, token_id: int) -> torch.Tensor:
        inp = torch.tensor([[token_id]], device=self.device)
        cache_position = torch.tensor([self.total_tokens], device=self.device)
        out = self.model(input_ids=inp, use_cache=True, past_key_values=self._past,
                         cache_position=cache_position)
        self.total_tokens += 1
        return out.logits[0, -1]

    def snapshot_decode_state(self) -> dict:
        return {
            "past": _clone_past_structure(self._past),
            "total_tokens": self.total_tokens,
        }

    def restore_decode_state(self, snapshot: dict) -> None:
        self._past = _clone_past_structure(snapshot["past"])
        self.total_tokens = int(snapshot["total_tokens"])


class FullKVRunner:
    """Stock decode with the model's own cache (baseline)."""

    def __init__(self, model):
        self.model = model
        self.device = next(model.parameters()).device
        self._past = None
        self.total_tokens = 0

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=input_ids, use_cache=True)
        self._past = out.past_key_values
        self.total_tokens = input_ids.shape[1]
        return out.logits[0, -1]

    @torch.no_grad()
    def decode_step(self, token_id: int) -> torch.Tensor:
        inp = torch.tensor([[token_id]], device=self.device)
        cache_position = torch.tensor([self.total_tokens], device=self.device)
        out = self.model(input_ids=inp, use_cache=True, past_key_values=self._past,
                         cache_position=cache_position)
        self.total_tokens += 1
        return out.logits[0, -1]

    def snapshot_decode_state(self) -> dict:
        return {
            "past": _clone_past_structure(self._past),
            "total_tokens": self.total_tokens,
        }

    def restore_decode_state(self, snapshot: dict) -> None:
        self._past = _clone_past_structure(snapshot["past"])
        self.total_tokens = int(snapshot["total_tokens"])
