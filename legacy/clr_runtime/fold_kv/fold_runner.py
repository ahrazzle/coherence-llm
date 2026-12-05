"""Model-family-agnostic folding KV runner for DENSE full-attention transformers.

Generalizes ``qwen_fold.FoldedRunner`` so one runner drives Qwen3, Qwen2, Llama
(SmolLM2), Phi-3, Mistral, … — any ``*ForCausalLM`` whose decoder layers expose
``self_attn`` with ``{q,k,v,o}_proj``, ``head_dim``, ``scaling`` and
``num_key_value_groups``, and whose text stack has a ``rotary_emb`` with
``inv_freq``.

The ONLY per-architecture facts the fold needs are enumerated in ``ArchSpec``
(extracted by ``describe``):

  * ``n_kv``            — number of KV heads (GQA group count = q_heads / n_kv)
  * ``head_dim``        — per-head dim (tied hidden/heads OR explicit config)
  * ``inv_freq``        — RoPE frequency table (read straight off ``rotary_emb``,
                          so rope_theta / rope_type / partial-rotary are already
                          baked in — no per-family theta plumbing)
  * ``has_qk_norm``     — Qwen3-style per-head RMSNorm on q/k before RoPE
  * ``attention_scaling`` — RoPE long-context scaling (1.0 for all default rope)

Everything else (bias on projections, hidden size, layer count) needs no
special-casing: the folding forward calls the module's own projections and reads
``self.head_dim / self.scaling / self.num_key_value_groups`` at runtime.

This runner patches EVERY layer and re-runs an exact prefill (like qwen_fold);
it is for models where all layers are full attention. Hybrid sliding/full models
(Gemma) use ``gemma_fold`` instead.
"""

from __future__ import annotations

import types
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .fold_cache import FoldingLayerCache, rope_cos_sin, apply_rope


# --------------------------------------------------------------------------- #
#  Architecture description (the enumerable per-family adjustment list)
# --------------------------------------------------------------------------- #
@dataclass
class ArchSpec:
    model_type: str
    n_layers: int
    n_heads: int
    n_kv: int
    gqa_groups: int
    head_dim: int
    has_qk_norm: bool
    attention_scaling: float
    rope_inv_freq_len: int


def _text_stack(model):
    """Locate the decoder stack that holds ``.layers`` and ``.rotary_emb``."""
    for path in ("model", "model.language_model", "language_model", "transformer"):
        obj = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and hasattr(obj, "layers"):
            return obj
    raise AttributeError("could not locate decoder stack with .layers")


def _rotary(stack):
    if hasattr(stack, "rotary_emb") and hasattr(stack.rotary_emb, "inv_freq"):
        return stack.rotary_emb
    # some stacks put rotary on the layers; fall back to layer 0
    r = getattr(stack.layers[0].self_attn, "rotary_emb", None)
    if r is not None and hasattr(r, "inv_freq"):
        return r
    raise AttributeError("no rotary_emb with inv_freq found")


def describe(model) -> ArchSpec:
    stack = _text_stack(model)
    cfg = model.config
    # unwrap nested text config (multimodal wrappers)
    tcfg = getattr(cfg, "text_config", cfg)
    attn0 = stack.layers[0].self_attn
    rot = _rotary(stack)
    n_heads = getattr(tcfg, "num_attention_heads", getattr(attn0, "num_heads", 0))
    n_kv = getattr(tcfg, "num_key_value_heads", n_heads)
    head_dim = int(attn0.head_dim)
    groups = int(getattr(attn0, "num_key_value_groups", max(1, n_heads // max(n_kv, 1))))
    return ArchSpec(
        model_type=getattr(tcfg, "model_type", getattr(cfg, "model_type", "?")),
        n_layers=len(stack.layers),
        n_heads=int(n_heads),
        n_kv=int(n_kv),
        gqa_groups=groups,
        head_dim=head_dim,
        has_qk_norm=hasattr(attn0, "q_norm") and attn0.q_norm is not None,
        attention_scaling=float(getattr(rot, "attention_scaling", 1.0)),
        rope_inv_freq_len=int(rot.inv_freq.numel()),
    )


# --------------------------------------------------------------------------- #
#  Generic folding attention forward
# --------------------------------------------------------------------------- #
def _folding_attn_forward(self, hidden_states, position_embeddings=None,
                          attention_mask=None, past_key_values=None, **kwargs):
    """Bound replacement for a dense RoPE Attention.forward using self._fold_cache.

    Positions come from the fold cache's running token count (we always feed
    contiguous tokens from 0), so RoPE here is consistent with stored bin
    positions without any position_id plumbing.
    """
    bsz, m, _ = hidden_states.shape
    assert bsz == 1, "folding runner is single-sequence"
    d = self.head_dim
    hidden_shape = (bsz, m, -1, d)

    if hasattr(self, "q_proj"):
        q_flat = self.q_proj(hidden_states)
        k_flat = self.k_proj(hidden_states)
        v_flat = self.v_proj(hidden_states)
    else:
        # fused qkv_proj (Phi-3): split [n_heads*d | n_kv*d | n_kv*d]
        nq, nkv = self._fold_nq_dim, self._fold_nkv_dim
        qkv = self.qkv_proj(hidden_states)
        q_flat, k_flat, v_flat = qkv.split([nq, nkv, nkv], dim=-1)
    q = q_flat.view(hidden_shape)
    k = k_flat.view(hidden_shape)
    if getattr(self, "_fold_has_qk_norm", False):
        q = self.q_norm(q)
        k = self.k_norm(k)
    q = q.transpose(1, 2)  # [1,H,m,d]
    k = k.transpose(1, 2)  # [1,Kv,m,d]
    v = v_flat.view(hidden_shape).transpose(1, 2)  # [1,Kv,m,d]

    cache: FoldingLayerCache = self._fold_cache
    inv_freq = cache.inv_freq
    start = cache.total_tokens
    positions = torch.arange(start, start + m, device=hidden_states.device, dtype=torch.float32)
    ngrp = self.num_key_value_groups
    scaling = self.scaling

    if m > 1:
        # PREFILL: exact causal attention; populate fold cache with content K/V.
        cos, sin = rope_cos_sin(positions, inv_freq)
        q_r = apply_rope(q[0], cos, sin)[None]
        k_r = apply_rope(k[0], cos, sin)[None]
        k_rep = k_r.repeat_interleave(ngrp, dim=1)
        v_rep = v.repeat_interleave(ngrp, dim=1)
        out = F.scaled_dot_product_attention(q_r, k_rep, v_rep, is_causal=True, scale=scaling)
        out = out.transpose(1, 2).reshape(bsz, m, -1)
        out = self.o_proj(out)
        cache.append(k[0], v[0], positions)
        return (out, None)

    # DECODE: append the new token, attend over folded cache.
    cache.append(k[0], v[0], positions)
    cos_q, sin_q = rope_cos_sin(positions, inv_freq)
    q_r = apply_rope(q[0, :, 0, :], cos_q[0], sin_q[0])  # [H,d]
    attn = cache.attend(q_r, float(positions[0].item()), scaling, ngrp)
    out = attn.reshape(1, 1, -1)
    out = self.o_proj(out)
    return (out, None)


class FoldedRunner:
    """Dense-transformer folding decode. Patches every layer's self_attn."""

    def __init__(self, model, exact_window=256, dtype=torch.float32,
                 rung="floor", value_corr=False, laplace_gate="none",
                 gate_mass_thresh=0.01, gate_mag_thresh=0.0):
        self.model = model
        self.stack = _text_stack(model)
        self.spec = describe(model)
        self.exact_window = exact_window
        self.dtype = dtype
        self.rung = rung
        self.value_corr = value_corr
        self.laplace_gate = laplace_gate
        self.gate_mass_thresh = gate_mass_thresh
        self.gate_mag_thresh = gate_mag_thresh
        self.device = next(model.parameters()).device
        self.n_kv = self.spec.n_kv
        rot = _rotary(self.stack)
        # inv_freq straight off the model — theta/scaling/partial-rotary baked in
        self.inv_freq = rot.inv_freq.detach().float().to(self.device)
        self._orig = {}
        self._reset_caches()
        nq_dim = self.spec.n_heads * self.spec.head_dim
        nkv_dim = self.spec.n_kv * self.spec.head_dim
        for layer in self.stack.layers:
            attn = layer.self_attn
            attn._fold_has_qk_norm = self.spec.has_qk_norm
            attn._fold_nq_dim = nq_dim
            attn._fold_nkv_dim = nkv_dim
            self._orig[id(attn)] = attn.forward
            attn.forward = types.MethodType(_folding_attn_forward, attn)

    def _reset_caches(self):
        for layer in self.stack.layers:
            attn = layer.self_attn
            attn._fold_cache = FoldingLayerCache(
                n_kv=self.n_kv, head_dim=int(attn.head_dim), inv_freq=self.inv_freq,
                exact_window=self.exact_window, device=self.device, dtype=self.dtype,
                rung=self.rung, value_corr=self.value_corr,
                laplace_gate=self.laplace_gate,
                gate_mass_thresh=self.gate_mass_thresh,
                gate_mag_thresh=self.gate_mag_thresh,
            )

    def restore(self):
        for layer in self.stack.layers:
            attn = layer.self_attn
            attn.forward = self._orig[id(attn)]

    def entries_per_layer(self) -> int:
        return self.stack.layers[0].self_attn._fold_cache.n_entries

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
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
