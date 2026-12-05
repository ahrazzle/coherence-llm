"""Wire the FoldingLayerCache into Qwen3-0.6B's decode loop.

Two runners over the SAME weights:
  * `FullKVRunner`   -- stock transformers DynamicCache decode (baseline).
  * `FoldedRunner`   -- patches every Qwen3Attention to a folding forward:
        - prefill (m>1 tokens): exact causal attention (== baseline) and the
          content-frame K/V are appended to each layer's fold cache;
        - decode (1 token): folded attention over exact-window + O(log T) bins.

Positions are derived from each cache's running token count (we always feed
contiguous tokens starting at 0), so no position_id plumbing is needed and the
prefill roping is guaranteed consistent with the stored bin positions.
"""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .fold_cache import FoldingLayerCache, rope_cos_sin, apply_rope

MODEL_ID = "Qwen/Qwen3-0.6B"


def load_model(device: torch.device, dtype: torch.dtype = torch.float32):
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
    model.to(device).eval()
    return tok, model


def _inv_freq(head_dim: int, theta: float, device, dtype=torch.float32) -> torch.Tensor:
    idx = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    return (1.0 / (theta ** (idx / head_dim))).to(dtype)


def _folding_attn_forward(self, hidden_states, position_embeddings, attention_mask=None,
                          past_key_values=None, **kwargs):
    """Bound replacement for Qwen3Attention.forward using self._fold_cache."""
    bsz, m, _ = hidden_states.shape
    assert bsz == 1, "folding runner is single-sequence"
    d = self.head_dim
    hidden_shape = (bsz, m, -1, d)

    q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)  # [1,H,m,d]
    k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)  # [1,Kv,m,d]
    v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)               # [1,Kv,m,d]

    cache: FoldingLayerCache = self._fold_cache
    inv_freq = cache.inv_freq
    start = cache.total_tokens
    positions = torch.arange(start, start + m, device=hidden_states.device, dtype=torch.float32)
    ngrp = self.num_key_value_groups
    scaling = self.scaling

    if m > 1:
        # PREFILL: exact causal attention; populate fold cache with content K/V.
        cos, sin = rope_cos_sin(positions, inv_freq)  # [m,d]
        q_r = apply_rope(q[0], cos, sin)[None]  # [1,H,m,d]
        k_r = apply_rope(k[0], cos, sin)[None]  # [1,Kv,m,d]
        k_rep = k_r.repeat_interleave(ngrp, dim=1)
        v_rep = v.repeat_interleave(ngrp, dim=1)
        out = F.scaled_dot_product_attention(q_r, k_rep, v_rep, is_causal=True, scale=scaling)
        out = out.transpose(1, 2).reshape(bsz, m, -1)
        out = self.o_proj(out)
        cache.append(k[0], v[0], positions)  # content frame
        return (out, None)

    # DECODE: append the new token, attend over folded cache.
    cache.append(k[0], v[0], positions)
    cos_q, sin_q = rope_cos_sin(positions, inv_freq)  # [1,d]
    q_r = apply_rope(q[0, :, 0, :], cos_q[0], sin_q[0])  # [H,d]
    attn = cache.attend(q_r, float(positions[0].item()), scaling, ngrp)  # [H,d]
    out = attn.reshape(1, 1, -1)
    out = self.o_proj(out)
    return (out, None)


class FoldedRunner:
    def __init__(self, model, exact_window=256, dtype=torch.float32, rung="floor", value_corr=False):
        self.model = model
        self.exact_window = exact_window
        self.dtype = dtype
        self.rung = rung
        self.value_corr = value_corr
        self.device = next(model.parameters()).device
        cfg = model.config
        self.n_kv = cfg.num_key_value_heads
        head_dim = model.model.layers[0].self_attn.head_dim
        theta = cfg.rope_parameters["rope_theta"]
        self.inv_freq = _inv_freq(head_dim, theta, self.device)
        self._orig = {}
        self._reset_caches()
        for layer in model.model.layers:
            attn = layer.self_attn
            self._orig[id(attn)] = attn.forward
            attn.forward = types.MethodType(_folding_attn_forward, attn)

    def _reset_caches(self):
        for layer in self.model.model.layers:
            attn = layer.self_attn
            attn._fold_cache = FoldingLayerCache(
                n_kv=self.n_kv, head_dim=attn.head_dim, inv_freq=self.inv_freq,
                exact_window=self.exact_window, device=self.device, dtype=self.dtype,
                rung=self.rung, value_corr=self.value_corr,
            )

    def restore(self):
        for layer in self.model.model.layers:
            attn = layer.self_attn
            attn.forward = self._orig[id(attn)]

    def entries_per_layer(self) -> int:
        return self.model.model.layers[0].self_attn._fold_cache.n_entries

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """input_ids [1,L]. Returns logits of last position [vocab]."""
        self._reset_caches()
        out = self.model(input_ids=input_ids, use_cache=False)
        return out.logits[0, -1]

    @torch.no_grad()
    def decode_step(self, token_id: int) -> torch.Tensor:
        inp = torch.tensor([[token_id]], device=self.device)
        out = self.model(input_ids=inp, use_cache=False)
        return out.logits[0, -1]


class FullKVRunner:
    """Stock transformers decode with DynamicCache (baseline)."""

    def __init__(self, model):
        self.model = model
        self.device = next(model.parameters()).device
        self._past = None

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=input_ids, use_cache=True)
        self._past = out.past_key_values
        return out.logits[0, -1]

    @torch.no_grad()
    def decode_step(self, token_id: int) -> torch.Tensor:
        inp = torch.tensor([[token_id]], device=self.device)
        out = self.model(input_ids=inp, use_cache=True, past_key_values=self._past)
        self._past = out.past_key_values
        return out.logits[0, -1]
