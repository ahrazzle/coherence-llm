"""Architecture-agnostic model introspection for any HuggingFace causal LM."""

from __future__ import annotations
import math
import torch.nn as nn

from clr_optimize._constants import tau_from_d
from clr_optimize.hf_loader import load_hf_text_model, resolve_text_config


class ModelInfo:
    """Extract architecture info from any HuggingFace causal LM.

    Supports LLaMA-family (model.layers), GPT-2-family (transformer.h),
    and auto-detects GQA, fused QKV, Conv1D, etc.
    """

    def __init__(self, model: nn.Module):
        self.config = model.config
        self.text_config = resolve_text_config(model.config)
        self.model = model

        # Dimensions
        self.d_model: int = self._get("hidden_size", "n_embd")
        self.n_layers: int = self._get("num_hidden_layers", "n_layer")
        self.n_heads: int = self._get("num_attention_heads", "n_head")
        self.n_kv_heads: int = self._get("num_key_value_heads", default=self.n_heads)
        # head_dim: prefer explicit config value (MoE models may override d_model/n_heads)
        self.head_dim: int = self._get("head_dim", default=self.d_model // self.n_heads)
        self.d_ff: int = self._get("intermediate_size", default=self.d_model * 4)

        # Death threshold from BKT criticality on S^{d-1}
        self.tau: float = tau_from_d(self.d_model)

        # Architecture detection
        if (
            hasattr(model, "model")
            and hasattr(model.model, "language_model")
            and hasattr(model.model.language_model, "layers")
        ):
            self.arch = "gemma4"
            self.layer_list = model.model.language_model.layers
        elif hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
            self.arch = "gemma4"
            self.layer_list = model.language_model.layers
        elif hasattr(model, "model") and hasattr(model.model, "layers"):
            self.arch = "llama"
            self.layer_list = model.model.layers
        elif hasattr(model, "layers"):
            self.arch = getattr(self.text_config, "model_type", "decoder")
            self.layer_list = model.layers
        elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
            self.arch = "gpt2"
            self.layer_list = model.transformer.h
        else:
            self.arch = "unknown"
            self.layer_list = None

        # GQA detection
        self.is_gqa: bool = self.n_kv_heads < self.n_heads

    # ---- classmethod for convenience ----

    @classmethod
    def from_pretrained(cls, model_name: str, **kwargs) -> "ModelInfo":
        """Load a HuggingFace model and return its ModelInfo."""
        model = load_hf_text_model(model_name, load_kwargs=kwargs)
        return cls(model)

    # ---- internal helpers ----

    def _get(self, *attrs, default=None) -> int:
        configs = [self.text_config]
        if self.text_config is not self.config:
            configs.append(self.config)
        for cfg in configs:
            for a in attrs:
                if hasattr(cfg, a):
                    value = getattr(cfg, a)
                    if value is not None:
                        return int(value)
        return default

    def _get_attn(self, layer):
        """Find the attention module regardless of naming."""
        for name in ("self_attn", "attention", "linear_attn", "attn"):
            if hasattr(layer, name):
                return getattr(layer, name)
        return None

    def get_head_dim(self, layer) -> int:
        """Return the effective per-layer head dim when available."""
        attn = self._get_attn(layer)
        if attn is not None and hasattr(attn, "head_dim"):
            return int(attn.head_dim)
        return self.head_dim

    def get_num_heads(self, layer) -> int:
        """Return the effective query-head count for a layer."""
        attn = self._get_attn(layer)
        if attn is not None and hasattr(attn, "q_proj") and hasattr(attn.q_proj, "weight"):
            hd = self.get_head_dim(layer)
            out_dim = int(attn.q_proj.weight.shape[0])
            if hd > 0 and out_dim % hd == 0:
                return out_dim // hd
        return self.n_heads

    def get_num_kv_heads(self, layer) -> int:
        """Return the effective KV-head count for a layer."""
        attn = self._get_attn(layer)
        if attn is not None and hasattr(attn, "k_proj") and hasattr(attn.k_proj, "weight"):
            hd = self.get_head_dim(layer)
            out_dim = int(attn.k_proj.weight.shape[0])
            if hd > 0 and out_dim % hd == 0:
                return out_dim // hd
        return self.n_kv_heads

    def get_o_proj(self, layer) -> nn.Module | None:
        attn = self._get_attn(layer)
        if attn is None:
            return None
        for name in ("o_proj", "out_proj", "c_proj"):
            if hasattr(attn, name):
                return getattr(attn, name)
        return None

    def get_kv_projs(self, layer) -> list[nn.Module]:
        attn = self._get_attn(layer)
        if attn is None:
            return []
        projs = []
        for name in ("k_proj", "v_proj"):
            if hasattr(attn, name):
                mod = getattr(attn, name)
                if mod is not None:
                    projs.append(mod)
        return projs

    def get_fused_qkv_proj(self, layer) -> nn.Module | None:
        """Return the fused QKV projection module or None."""
        attn = self._get_attn(layer)
        if attn is None:
            return None
        if hasattr(attn, "in_proj_qkv"):
            return attn.in_proj_qkv
        return None

    def is_moe_layer(self, layer) -> bool:
        """Check if this layer uses Mixture of Experts.

        Handles both layouts:
          - OLMoE/Qwen3MoE/Mixtral: experts at layer.mlp.experts
          - Gemma 4: experts at layer.experts (parallel to dense mlp)
        """
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "experts"):
            return True
        if hasattr(layer, "experts"):
            return True
        return False

    def _get_experts_holder(self, layer) -> nn.Module | None:
        """Return the experts container for known MoE layouts."""
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "experts"):
            return layer.mlp.experts
        if hasattr(layer, "experts"):
            return layer.experts
        return None

    def get_experts(self, layer) -> list[nn.Module]:
        """Get expert MLP modules from a layer.

        For MoE: returns the fused experts module (Qwen3MoeExperts or ModuleList).
        For standard: returns [layer.mlp] if it has gate_proj.
        """
        if self.is_moe_layer(layer):
            experts = self._get_experts_holder(layer)
            if experts is None:
                return []
            # Some MoE implementations use ModuleList (iterable)
            if hasattr(experts, "__iter__") and hasattr(experts, "__len__"):
                try:
                    return list(experts)
                except TypeError:
                    pass
            # Fused experts (Qwen3MoeExperts) — return as single module
            return [experts]
        elif hasattr(layer, "mlp"):
            return [layer.mlp]
        return []

    def get_moe_fused_experts(self, layer) -> nn.Module | None:
        """Get the fused experts module if this is a fused MoE layer.

        Fused experts (e.g. Qwen3MoeExperts) have gate_up_proj and down_proj
        as single tensors containing all experts packed together.
        """
        if not self.is_moe_layer(layer):
            return None
        experts = self._get_experts_holder(layer)
        if experts is None:
            return None
        if hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
            return experts  # fused
        return None

    def get_attn_projs(self, layer) -> list[nn.Module]:
        """Get attention projection modules (Q, K, V, O)."""
        attn = self._get_attn(layer)
        if attn is None:
            return []
        projs = []
        for name in ("q_proj", "k_proj", "v_proj", "o_proj",
                      "out_proj", "c_proj", "c_attn",
                      "query", "key", "value"):
            if hasattr(attn, name):
                mod = getattr(attn, name)
                if mod is not None and hasattr(mod, "weight") and mod.weight.dim() == 2:
                    projs.append(mod)
        return projs

    def get_ffn_read_projs(self, layer) -> list[nn.Module]:
        """Get FFN read projections (gate, up) — tolerant of WHT compression."""
        if not hasattr(layer, "mlp"):
            return []
        mlp = layer.mlp
        projs = []
        for name in ("gate_proj", "up_proj", "c_fc", "c_fc1", "c_fc2",
                      "w1", "w3", "gate_up_proj"):
            if hasattr(mlp, name):
                mod = getattr(mlp, name)
                if hasattr(mod, "weight") and mod.weight.dim() == 2:
                    projs.append(mod)
        return projs

    def get_ffn_write_projs(self, layer) -> list[nn.Module]:
        """Get FFN write-back projections (down) — quality-critical."""
        if not hasattr(layer, "mlp"):
            return []
        mlp = layer.mlp
        projs = []
        for name in ("down_proj", "c_proj", "w2"):
            if hasattr(mlp, name):
                mod = getattr(mlp, name)
                if hasattr(mod, "weight") and mod.weight.dim() == 2:
                    projs.append(mod)
        return projs

    def classify_weight_module(self, layer, mod: nn.Module) -> str:
        """Classify a weight module's role: 'attn', 'ffn_read', 'ffn_write', or 'other'.

        Tensor role determines optimal compression strategy (Turney 2026):
        - attn: tolerates WHT-rotated compression well
        - ffn_read (gate/up): tolerates WHT-rotated compression
        - ffn_write (down): quality-critical, errors compound through residual stream

        Nested modules (e.g. FactoredLinear.down inside q_proj) inherit the
        classification of their ancestor projection.
        """
        attn_projs = self.get_attn_projs(layer)
        ffn_read_projs = self.get_ffn_read_projs(layer)
        ffn_write_projs = self.get_ffn_write_projs(layer)

        if mod in attn_projs:
            return "attn"
        if mod in ffn_read_projs:
            return "ffn_read"
        if mod in ffn_write_projs:
            return "ffn_write"

        # Nested match: mod is a sub-module of a canonical projection
        # (e.g. FactoredLinear.down inside q_proj). Walk each projection
        # subtree and return the parent's role if mod is found inside.
        def _contains(parent: nn.Module, target: nn.Module) -> bool:
            for child in parent.modules():
                if child is target and child is not parent:
                    return True
            return False

        for p in attn_projs:
            if _contains(p, mod):
                return "attn"
        for p in ffn_read_projs:
            if _contains(p, mod):
                return "ffn_read"
        for p in ffn_write_projs:
            if _contains(p, mod):
                return "ffn_write"

        return "other"

    def get_all_weight_modules(self, layer) -> list[nn.Module]:
        """Get all modules with 2D PARAMETER weight matrices (Linear and Conv1D).

        Excludes wrappers like FactoredLinear whose `.weight` is a computed
        property (the product of two sub-matrices) rather than an actual
        nn.Parameter. For those wrappers, `named_modules()` already recurses
        into the real sub-Linear children, so dropping the wrapper from this
        list still exposes its quantizable sub-matrices.
        """
        mods = []
        attn = self._get_attn(layer)
        if attn:
            for _name, mod in attn.named_modules():
                if (hasattr(mod, "weight")
                        and isinstance(mod.weight, nn.Parameter)
                        and mod.weight.dim() == 2
                        and mod.weight.shape[0] > 1):
                    mods.append(mod)
        if hasattr(layer, "mlp"):
            for _name, mod in layer.mlp.named_modules():
                if (hasattr(mod, "weight")
                        and isinstance(mod.weight, nn.Parameter)
                        and mod.weight.dim() == 2
                        and mod.weight.shape[0] > 1):
                    mods.append(mod)
        return mods

    def summary(self) -> str:
        n_experts = self._get("num_experts", default=0)
        moe_tag = f" | MoE {n_experts}e" if n_experts > 0 else ""
        return (
            f"{self.arch} | {self.n_layers}L x {self.n_heads}H "
            f"(kv={self.n_kv_heads}) | d={self.d_model} hd={self.head_dim} "
            f"ff={self.d_ff} | tau={self.tau:.6f}"
            f"{' | GQA' if self.is_gqa else ''}"
            f"{moe_tag}"
        )
