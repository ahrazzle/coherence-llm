from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from clr_optimize.protective import (
    PROTECTIVE_CACHE_SCHEMA,
    _coarse_topk_other_kl,
    build_protective_cache,
    validate_protective_cache,
)


class _TinyProtectiveModel(nn.Module):
    def __init__(self, vocab_size: int = 16, hidden_size: int = 6):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.register_buffer("rope_scale", torch.tensor([1.0]))
        self.config = SimpleNamespace(
            _name_or_path="tiny-protective-model",
            model_type="tiny",
            _commit_hash="model-revision-a",
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=1,
            num_attention_heads=2,
        )

    def forward(self, input_ids):
        return SimpleNamespace(
            logits=self.lm_head(self.embed(input_ids))
        )

    def generate(
        self,
        input_ids,
        *,
        max_new_tokens,
        do_sample,
        pad_token_id,
    ):
        del pad_token_id
        assert do_sample is False
        generated = input_ids
        for offset in range(max_new_tokens):
            next_token = (
                generated[:, -1:] + offset + 1
            ) % self.config.vocab_size
            generated = torch.cat((generated, next_token), dim=1)
        return generated


class _TinyProtectiveTokenizer:
    def __init__(
        self,
        *,
        name_or_path: str = "tiny-protective-tokenizer",
        chat_template: str = "tiny-template-a",
        broken_template: bool = False,
    ):
        self.name_or_path = name_or_path
        self.init_kwargs = {
            "name_or_path": name_or_path,
            "revision": "tokenizer-revision-a",
        }
        self.chat_template = chat_template
        self.broken_template = broken_template
        self.vocab_size = 16
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.unk_token_id = 3

    def __len__(self):
        return self.vocab_size

    def get_vocab(self):
        return {
            f"token-{token_id}": token_id
            for token_id in range(self.vocab_size)
        }

    def _encode(self, text: str):
        payload = [
            4 + (byte % (self.vocab_size - 4))
            for byte in text.encode("utf-8")
        ]
        return torch.tensor(
            [[self.bos_token_id, *payload]],
            dtype=torch.long,
        )

    def __call__(self, text, *, return_tensors):
        assert return_tensors == "pt"
        return SimpleNamespace(input_ids=self._encode(text))

    def apply_chat_template(
        self,
        messages,
        *,
        return_tensors,
        add_generation_prompt,
    ):
        assert return_tensors == "pt"
        assert add_generation_prompt is True
        if self.broken_template:
            raise ValueError("synthetic broken template")
        rendered = "".join(
            f"<{message['role']}>{message['content']}"
            for message in messages
        )
        return SimpleNamespace(input_ids=self._encode(rendered))


def _build_cache():
    torch.manual_seed(17)
    model = _TinyProtectiveModel()
    tokenizer = _TinyProtectiveTokenizer()
    cache = build_protective_cache(
        model,
        tokenizer,
        ["Who mapped the tiny stars?", "Where is the small archive?"],
        device=torch.device("cpu"),
        gen_tokens=3,
        topk=4,
        max_len=96,
        verbose=False,
    )
    return model, tokenizer, cache


def test_v2_cache_builds_and_validates_against_exact_sources():
    model, tokenizer, cache = _build_cache()

    manifest = validate_protective_cache(
        cache,
        model=model,
        tokenizer=tokenizer,
        expected_gen_tokens=3,
        expected_topk=4,
    )

    assert cache["schema_version"] == PROTECTIVE_CACHE_SCHEMA
    assert manifest["content_sha256"] == cache["content_sha256"]
    assert manifest["generation"]["rendering_by_prompt"] == [
        "chat-template-v1",
        "chat-template-v1",
    ]


def test_tensor_tamper_is_rejected_by_content_digest():
    model, tokenizer, cache = _build_cache()
    tampered = copy.deepcopy(cache)
    tampered["base_lp"][0, 0, 0] += torch.tensor(
        0.5,
        dtype=tampered["base_lp"].dtype,
    )

    with pytest.raises(ValueError, match="content digest mismatch"):
        validate_protective_cache(
            tampered,
            model=model,
            tokenizer=tokenizer,
        )


def test_wrong_model_weight_state_is_rejected():
    model, tokenizer, cache = _build_cache()
    wrong_model = copy.deepcopy(model)
    with torch.no_grad():
        wrong_model.embed.weight[0, 0].add_(1.0)

    with pytest.raises(ValueError, match="different model or weight state"):
        validate_protective_cache(
            cache,
            model=wrong_model,
            tokenizer=tokenizer,
        )


def test_unsampled_weight_mutation_is_rejected_by_exact_hash():
    model, tokenizer, cache = _build_cache()
    wrong_model = copy.deepcopy(model)
    with torch.no_grad():
        wrong_model.embed.weight.reshape(-1)[1].add_(0.25)

    with pytest.raises(ValueError, match="different model or weight state"):
        validate_protective_cache(
            cache,
            model=wrong_model,
            tokenizer=tokenizer,
        )


@pytest.mark.parametrize("mutation", ["buffer", "config"])
def test_buffer_and_full_config_mutations_are_rejected(mutation):
    model, tokenizer, cache = _build_cache()
    wrong_model = copy.deepcopy(model)
    if mutation == "buffer":
        wrong_model.rope_scale.add_(0.5)
    else:
        wrong_model.config.rope_theta = 12345.0

    with pytest.raises(ValueError, match="different model or weight state"):
        validate_protective_cache(
            cache,
            model=wrong_model,
            tokenizer=tokenizer,
        )


def test_other_bucket_detects_new_wrong_token_probability_mass():
    base_prob = torch.tensor([[[0.4, 0.3, 0.2, 0.1]]])
    base_lp = base_prob[..., :2].log()
    base_idx = torch.tensor([[[0, 1]]])
    unchanged_lp = base_prob.log()
    confabulated_lp = torch.log_softmax(
        torch.tensor([[[0.0, torch.log(torch.tensor(0.75)).item(), 12.0, -2.0]]]),
        dim=-1,
    )

    unchanged = _coarse_topk_other_kl(
        base_lp,
        unchanged_lp,
        base_idx,
    )
    confabulated = _coarse_topk_other_kl(
        base_lp,
        confabulated_lp,
        base_idx,
    )
    assert float(unchanged) < 1e-6
    assert float(confabulated) > 1.0


@pytest.mark.parametrize(
    "identity_mutation",
    ["name_or_path", "chat_template", "normalizer_config"],
)
def test_wrong_tokenizer_or_template_is_rejected(identity_mutation):
    model, tokenizer, cache = _build_cache()
    if identity_mutation == "name_or_path":
        tokenizer.name_or_path = "some-other-tokenizer"
    elif identity_mutation == "normalizer_config":
        tokenizer.init_kwargs["normalizer"] = {
            "type": "NFKC",
            "lowercase": True,
        }
    else:
        tokenizer.chat_template = "tiny-template-b"

    with pytest.raises(
        ValueError,
        match="different tokenizer/template",
    ):
        validate_protective_cache(
            cache,
            model=model,
            tokenizer=tokenizer,
        )


def test_declared_broken_chat_template_fails_closed():
    model = _TinyProtectiveModel()
    tokenizer = _TinyProtectiveTokenizer(broken_template=True)

    with pytest.raises(RuntimeError, match="rendering failed"):
        build_protective_cache(
            model,
            tokenizer,
            ["This prompt must not fall back to raw tokenization."],
            device=torch.device("cpu"),
            gen_tokens=2,
            topk=4,
            max_len=64,
            verbose=False,
        )


@pytest.mark.parametrize("schema_version", [None, "protective-cache-v1"])
def test_unversioned_and_old_cache_are_rejected(schema_version):
    model, tokenizer, cache = _build_cache()
    stale = dict(cache)
    if schema_version is None:
        stale.pop("schema_version")
    else:
        stale["schema_version"] = schema_version

    with pytest.raises(ValueError, match="schema is missing or obsolete"):
        validate_protective_cache(
            stale,
            model=model,
            tokenizer=tokenizer,
        )
