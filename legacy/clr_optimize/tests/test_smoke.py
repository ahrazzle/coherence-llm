"""Offline pure-CPU smoke tests for clr_optimize (zero network downloads)."""
import math
import torch
from transformers import GPT2Config, GPT2LMHeadModel


def _tiny_gpt2() -> GPT2LMHeadModel:
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=256, n_positions=64, n_embd=64, n_layer=2, n_head=4)
    return GPT2LMHeadModel(cfg).eval()


def test_model_info_gpt2_offline():
    from clr_optimize.model_info import ModelInfo
    info = ModelInfo(_tiny_gpt2())
    assert info.arch == "gpt2"
    assert info.n_layers == 2 and info.n_heads == 4 and info.d_model == 64 and info.head_dim == 16


def test_anatomy_scan_offline():
    from clr_optimize.anatomy import scan as anatomy_scan
    from clr_optimize.model_info import ModelInfo
    model = _tiny_gpt2()
    info = ModelInfo(model)
    cal = [torch.randint(0, 256, (1, 32)) for _ in range(3)]
    anatomy = anatomy_scan(model, info, cal, "cpu")
    assert len(anatomy.profile) == info.n_layers
    assert all("elig" in p and "rate" in p for p in anatomy.profile)


def test_tau_scaling_helper():
    from clr_optimize._constants import tau_from_d
    assert tau_from_d(256) > tau_from_d(512) > tau_from_d(1024)
    assert abs(tau_from_d(768) - 0.96 / math.sqrt(768)) < 1e-6
