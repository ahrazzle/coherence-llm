import torch
from torch import nn

from clr_optimize.asvd import FactoredLinear
from clr_optimize.export import _fuse_factored_linears


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = FactoredLinear(4, 2, 3, bias=True)
        self.o_proj = FactoredLinear(3, 2, 4, bias=False)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([TinyBlock()])


def test_fuse_factored_linears_visits_registered_children():
    model = TinyModel()

    q_before = model.layers[0].q_proj.weight.detach().clone()
    q_bias_before = model.layers[0].q_proj.bias.detach().clone()
    o_before = model.layers[0].o_proj.weight.detach().clone()

    n_fused = _fuse_factored_linears(model)

    assert n_fused == 2
    assert isinstance(model.layers[0].q_proj, nn.Linear)
    assert isinstance(model.layers[0].o_proj, nn.Linear)
    assert torch.allclose(model.layers[0].q_proj.weight, q_before)
    assert torch.allclose(model.layers[0].q_proj.bias, q_bias_before)
    assert torch.allclose(model.layers[0].o_proj.weight, o_before)
    assert not any(isinstance(m, FactoredLinear) for m in model.modules())
