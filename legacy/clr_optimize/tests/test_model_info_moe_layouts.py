from types import SimpleNamespace

from torch import nn

from clr_optimize.model_info import ModelInfo


class DummyFusedExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.ParameterList()
        self.down_proj = nn.ParameterList()


def _bare_info():
    info = object.__new__(ModelInfo)
    info.config = SimpleNamespace()
    info.text_config = info.config
    return info


def test_model_info_finds_layer_level_experts():
    info = _bare_info()
    layer = nn.Module()
    layer.experts = DummyFusedExperts()

    assert info.is_moe_layer(layer)
    assert info.get_experts(layer) == [layer.experts]
    assert info.get_moe_fused_experts(layer) is layer.experts


def test_model_info_finds_mlp_nested_experts():
    info = _bare_info()
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.experts = DummyFusedExperts()

    assert info.is_moe_layer(layer)
    assert info.get_experts(layer) == [layer.mlp.experts]
    assert info.get_moe_fused_experts(layer) is layer.mlp.experts
