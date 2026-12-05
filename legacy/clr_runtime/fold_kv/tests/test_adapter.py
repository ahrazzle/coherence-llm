"""The ArchSpec adapter must extract correct dims from >=2 model configs.

Uses tiny random-init models built from real config classes (no downloads), so
the adapter's structural extraction (head_dim tie/untie, GQA groups, q/k-norm
presence, rotary inv_freq) is exercised for Qwen3 (q/k-norm, untied head_dim),
Llama (no norm, tied head_dim, MHA), and Qwen2 (no norm, GQA).
"""
import pytest
import torch

from clr_runtime.fold_kv.fold_runner import describe, FoldedRunner


def _tiny(config_cls, model_cls, **kw):
    cfg = config_cls(
        hidden_size=kw.get("hidden_size", 64),
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=kw["num_attention_heads"],
        num_key_value_heads=kw["num_key_value_heads"],
        vocab_size=256,
        max_position_embeddings=128,
        rope_theta=kw.get("rope_theta", 10000.0),
        **{k: v for k, v in kw.items() if k in ("head_dim",)},
    )
    torch.manual_seed(0)
    return model_cls(cfg).eval()


def test_qwen3_adapter():
    from transformers.models.qwen3 import Qwen3Config, Qwen3ForCausalLM
    # Qwen3: explicit head_dim (untied), per-head q/k RMSNorm, GQA
    m = _tiny(Qwen3Config, Qwen3ForCausalLM, num_attention_heads=8,
              num_key_value_heads=4, head_dim=32, hidden_size=64)
    s = describe(m)
    assert s.model_type == "qwen3"
    assert s.n_kv == 4 and s.gqa_groups == 2
    assert s.head_dim == 32          # untied: NOT hidden/heads=8
    assert s.has_qk_norm is True
    assert s.rope_inv_freq_len == 16  # head_dim/2


def test_llama_adapter_mha():
    from transformers.models.llama import LlamaConfig, LlamaForCausalLM
    # Llama MHA: no q/k-norm, tied head_dim = hidden/heads, groups=1
    m = _tiny(LlamaConfig, LlamaForCausalLM, num_attention_heads=8,
              num_key_value_heads=8, hidden_size=64)
    s = describe(m)
    assert s.model_type == "llama"
    assert s.n_kv == 8 and s.gqa_groups == 1
    assert s.head_dim == 8            # tied: hidden/heads
    assert s.has_qk_norm is False


def test_qwen2_adapter_gqa():
    from transformers.models.qwen2 import Qwen2Config, Qwen2ForCausalLM
    m = _tiny(Qwen2Config, Qwen2ForCausalLM, num_attention_heads=8,
              num_key_value_heads=2, hidden_size=64)
    s = describe(m)
    assert s.model_type == "qwen2"
    assert s.n_kv == 2 and s.gqa_groups == 4
    assert s.has_qk_norm is False


def test_adapter_drives_short_context_exact():
    """T <= exact_window: generic FoldedRunner logits ~ full-KV (adapter wired ok)."""
    from transformers.models.llama import LlamaConfig, LlamaForCausalLM
    from clr_runtime.fold_kv.fold_runner import FullKVRunner
    m = _tiny(LlamaConfig, LlamaForCausalLM, num_attention_heads=8,
              num_key_value_heads=8, hidden_size=64)
    ids = torch.randint(0, 256, (1, 12))
    fr = FoldedRunner(m, exact_window=64)
    full = FullKVRunner(m)
    lf = fr.prefill(ids)
    lg = full.prefill(ids)
    assert torch.allclose(lf, lg, atol=1e-4), (lf - lg).abs().max()
    fr.restore()
