import unittest

import torch.nn as nn

from clr_optimize.hf_loader import resolve_text_config
from clr_optimize.model_info import ModelInfo


class DummyTextConfig:
    hidden_size = 5376
    num_hidden_layers = 2
    num_attention_heads = 32
    num_key_value_heads = 16
    head_dim = 256
    intermediate_size = 21504
    model_type = "gemma4_text"


class DummyTopConfig:
    model_type = "gemma4"
    text_config = DummyTextConfig()


class DummyAttention(nn.Module):
    def __init__(self, q_out: int, k_out: int, o_in: int, head_dim: int, with_v: bool = True):
        super().__init__()
        self.head_dim = head_dim
        self.q_proj = nn.Linear(5376, q_out, bias=False)
        self.k_proj = nn.Linear(5376, k_out, bias=False)
        self.v_proj = nn.Linear(5376, k_out, bias=False) if with_v else None
        self.o_proj = nn.Linear(o_in, 5376, bias=False)


class DummyLayer(nn.Module):
    def __init__(self, attn: nn.Module):
        super().__init__()
        self.self_attn = attn
        self.mlp = nn.Module()


class DummyLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                DummyLayer(DummyAttention(q_out=32 * 256, k_out=16 * 256, o_in=32 * 256, head_dim=256, with_v=True)),
                DummyLayer(DummyAttention(q_out=32 * 512, k_out=4 * 512, o_in=32 * 512, head_dim=512, with_v=False)),
            ]
        )


class DummyGemmaContainer(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = DummyLanguageModel()


class DummyGemmaModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = DummyTopConfig()
        self.model = DummyGemmaContainer()


class Gemma4CompatTests(unittest.TestCase):
    def test_resolve_text_config_prefers_nested_text_config(self):
        cfg = resolve_text_config(DummyTopConfig())
        self.assertEqual(cfg.hidden_size, 5376)
        self.assertEqual(cfg.model_type, "gemma4_text")

    def test_model_info_handles_gemma4_nested_config_and_layer_shapes(self):
        model = DummyGemmaModel()
        info = ModelInfo(model)

        self.assertEqual(info.arch, "gemma4")
        self.assertEqual(info.d_model, 5376)
        self.assertEqual(info.n_layers, 2)
        self.assertEqual(info.n_heads, 32)
        self.assertEqual(info.n_kv_heads, 16)

        layers = list(info.layer_list)
        self.assertEqual(info.get_head_dim(layers[0]), 256)
        self.assertEqual(info.get_num_heads(layers[0]), 32)
        self.assertEqual(info.get_num_kv_heads(layers[0]), 16)

        self.assertEqual(info.get_head_dim(layers[1]), 512)
        self.assertEqual(info.get_num_heads(layers[1]), 32)
        self.assertEqual(info.get_num_kv_heads(layers[1]), 4)
        self.assertEqual(len(info.get_kv_projs(layers[1])), 1)


if __name__ == "__main__":
    unittest.main()
