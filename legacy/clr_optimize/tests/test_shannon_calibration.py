import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from clr_optimize.shannon_calibration import (
    GeneratedCalibrationSample,
    KnowledgeExample,
    augment_basis_with_protective_residual,
    bind_calibration_corpus_manifest,
    build_calibration_manifest,
    compose_protected_gradient,
    derive_sample_seed,
    deterministic_knowledge_split,
    evaluate_knowledge_gate,
    farthest_first_kcenter,
    isolated_rng,
    retained_gradient_energy,
    selection_diagnostics,
    subspace_similarity,
    teacher_forced_batches,
    verify_pinned_calibration,
    write_pinned_calibration,
)


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 3, bias=False)
        self.config = type(
            "Config",
            (),
            {"_name_or_path": "tiny", "model_type": "tiny"},
        )()


class _GateModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(8, 4)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids, attention_mask=None):
        del attention_mask
        logits = torch.zeros(
            (*input_ids.shape, self.embed.num_embeddings),
            device=input_ids.device,
        )
        return SimpleNamespace(logits=logits)


class _ChatTokenizer:
    bos_token_id = 101
    chat_template = "declared-test-template"

    def apply_chat_template(self, messages, **kwargs):
        assert messages == [{"role": "user", "content": "Where?"}]
        assert kwargs["add_generation_prompt"] is True
        return "<bos><user>Where?</user><assistant>"

    def __call__(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        table = {
            "<bos><user>Where?</user><assistant>":
                [101, 11, 12, 102],
            "<bos><user>Where?</user><assistant>There":
                [101, 11, 12, 102, 21, 22],
        }
        return {"input_ids": table[text]}


class _FallbackTokenizer:
    bos_token_id = 101
    chat_template = None

    def __call__(self, text, *, add_special_tokens):
        assert add_special_tokens is True
        table = {
            "Question: Where?\nAnswer: ": [101, 31, 32],
            "Question: Where?\nAnswer: There": [101, 31, 32, 41],
        }
        return {"input_ids": table[text]}


class _BrokenDeclaredChatTokenizer(_FallbackTokenizer):
    chat_template = "broken-template"

    def apply_chat_template(self, _messages, **_kwargs):
        raise RuntimeError("template parser exploded")


class _MergedBoundaryTokenizer:
    bos_token_id = None
    chat_template = "declared-test-template"

    def apply_chat_template(self, _messages, **_kwargs):
        return "prefix x"

    def __call__(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        table = {
            "prefix x": [1, 20],
            "prefix xy": [1, 21, 22],
        }
        return {"input_ids": table[text]}


class ShannonCalibrationTests(unittest.TestCase):
    def test_per_sample_seed_is_stable_and_prompt_addressed(self):
        a = derive_sample_seed(42, 3, "alpha")
        b = derive_sample_seed(42, 3, "alpha")
        c = derive_sample_seed(42, 3, "beta")
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_isolated_rng_is_repeatable_and_restores_ambient_state(self):
        torch.manual_seed(99)
        before = torch.random.get_rng_state().clone()
        with isolated_rng(123):
            first = torch.rand(5)
        after = torch.random.get_rng_state()
        self.assertTrue(torch.equal(before, after))
        with isolated_rng(123):
            second = torch.rand(5)
        self.assertTrue(torch.equal(first, second))

    def test_manifest_hashes_the_exact_selected_corpus(self):
        model = _TinyModel()
        tokenizer = _ChatTokenizer()
        samples = [
            GeneratedCalibrationSample(
                index=i,
                prompt_index=i,
                occurrence=0,
                sample_seed=i + 1,
                prompt_sha256=f"prompt-{i}",
                text_sha256=f"text-{i}",
                token_count=2,
                text=f"sample {i}",
            )
            for i in range(3)
        ]
        corpus, manifest = build_calibration_manifest(
            model,
            samples,
            [2, 0],
            seed=42,
            generation_config={"temperature": 0.7},
            selection={"method": "test"},
            tokenizer=tokenizer,
        )
        self.assertEqual(corpus, "sample 2\nsample 0")
        with tempfile.TemporaryDirectory() as tmp:
            corpus_path = Path(tmp) / "cal.txt"
            manifest_path = Path(tmp) / "cal.manifest.json"
            write_pinned_calibration(
                corpus,
                manifest,
                corpus_path=corpus_path,
                manifest_path=manifest_path,
            )
            verified = verify_pinned_calibration(
                corpus_path,
                manifest_path,
                model=model,
                tokenizer=tokenizer,
            )
            self.assertEqual(verified["corpus_sha256"], manifest["corpus_sha256"])
            wrong_model = _TinyModel()
            with torch.no_grad():
                wrong_model.proj.weight.add_(1.0)
            with self.assertRaisesRegex(ValueError, "different model"):
                verify_pinned_calibration(
                    corpus_path,
                    manifest_path,
                    model=wrong_model,
                    tokenizer=tokenizer,
                )
            mutated = dict(manifest)
            mutated["seed"] = 999
            manifest_path.write_text(
                json.dumps(mutated),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                verify_pinned_calibration(corpus_path, manifest_path)
            manifest_path.write_text(
                json.dumps(manifest),
                encoding="utf-8",
            )
            corpus_path.write_text(corpus + " mutation", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_pinned_calibration(corpus_path, manifest_path)

    def test_kcenter_covers_separated_clusters_deterministically(self):
        embeddings = torch.tensor(
            [
                [1.0, 0.0],
                [0.99, 0.01],
                [-1.0, 0.0],
                [-0.99, -0.01],
                [0.0, 1.0],
                [0.01, 0.99],
            ]
        )
        selected_a = farthest_first_kcenter(embeddings, 3, seed=7)
        selected_b = farthest_first_kcenter(embeddings, 3, seed=7)
        self.assertEqual(selected_a, selected_b)
        report = selection_diagnostics(embeddings, selected_a)
        first_three = selection_diagnostics(embeddings, [0, 1, 2])
        self.assertLess(report["coverage_radius"], first_three["coverage_radius"])

    def test_pipeline_consumed_manifest_round_trips_through_verifier(self):
        model = _TinyModel()
        tokenizer = _ChatTokenizer()
        from clr_optimize.protective import (
            protective_model_identity,
            protective_tokenizer_identity,
        )
        model_identity = protective_model_identity(model)
        tokenizer_identity = protective_tokenizer_identity(tokenizer)
        corpus = "a pinned corpus with a snowman \N{SNOWMAN}"
        manifest = bind_calibration_corpus_manifest(
            corpus,
            seed=89,
            model_identity=model_identity,
            tokenizer_identity=tokenizer_identity,
            source={"kind": "file", "path": "/tmp/calibration.txt"},
        )
        with tempfile.TemporaryDirectory() as tmp:
            corpus_path = Path(tmp) / "cal.txt"
            manifest_path = Path(tmp) / "cal.manifest.json"
            write_pinned_calibration(
                corpus,
                manifest,
                corpus_path=corpus_path,
                manifest_path=manifest_path,
            )
            observed = verify_pinned_calibration(
                corpus_path,
                manifest_path,
                expected_model_identity=model_identity,
                expected_tokenizer_identity=tokenizer_identity,
            )
        self.assertEqual(
            observed["manifest_sha256"],
            manifest["manifest_sha256"],
        )

    def test_knowledge_split_is_disjoint_and_stable(self):
        examples = [
            KnowledgeExample(str(i), f"prompt {i}", f"answer {i}")
            for i in range(10)
        ]
        sentinel_a, heldout_a = deterministic_knowledge_split(examples, seed=11)
        sentinel_b, heldout_b = deterministic_knowledge_split(examples, seed=11)
        self.assertEqual([x.id for x in sentinel_a], [x.id for x in sentinel_b])
        self.assertEqual([x.id for x in heldout_a], [x.id for x in heldout_b])
        self.assertTrue(set(x.id for x in sentinel_a).isdisjoint(x.id for x in heldout_a))
        with self.assertRaises(ValueError):
            deterministic_knowledge_split(examples[:1], seed=11)
        with self.assertRaisesRegex(ValueError, "prompts must be unique"):
            deterministic_knowledge_split(
                [
                    KnowledgeExample("a", "same prompt", "first"),
                    KnowledgeExample("b", "same prompt", "second"),
                ],
                seed=11,
            )

    def test_teacher_forced_gate_uses_assistant_turn_prefix(self):
        batches = teacher_forced_batches(
            _ChatTokenizer(),
            [KnowledgeExample("place", "Where?", "There")],
        )
        self.assertEqual(
            batches[0]["input_ids"].tolist(),
            [[101, 11, 12, 102, 21, 22]],
        )
        self.assertEqual(
            batches[0]["labels"].tolist(),
            [[-100, -100, -100, -100, 21, 22]],
        )

    def test_teacher_forced_gate_records_no_template_fallback(self):
        batches = teacher_forced_batches(
            _FallbackTokenizer(),
            [KnowledgeExample("place", "Where?", "There")],
        )
        self.assertEqual(
            batches[0]["rendering"],
            "question-answer-fallback-v1",
        )
        self.assertEqual(batches[0]["labels"].tolist(), [[-100, -100, -100, 41]])

    def test_teacher_forced_gate_refuses_broken_declared_template(self):
        with self.assertRaisesRegex(RuntimeError, "declares a chat template"):
            teacher_forced_batches(
                _BrokenDeclaredChatTokenizer(),
                [KnowledgeExample("place", "Where?", "There")],
            )

    def test_teacher_forced_gate_handles_merged_bpe_boundary(self):
        batches = teacher_forced_batches(
            _MergedBoundaryTokenizer(),
            [KnowledgeExample("merged", "Where?", "y")],
        )
        self.assertEqual(batches[0]["input_ids"].tolist(), [[1, 21, 22]])
        self.assertEqual(batches[0]["labels"].tolist(), [[-100, 21, 22]])

    def test_knowledge_gate_rejects_one_unscored_fact_among_valid_facts(self):
        valid = {
            "example_id": "valid",
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.ones((1, 2), dtype=torch.long),
            "labels": torch.tensor([[-100, 2]]),
        }
        unscored = {
            "example_id": "vanishing-fact",
            "input_ids": torch.tensor([[3, 4]]),
            "attention_mask": torch.ones((1, 2), dtype=torch.long),
            "labels": torch.full((1, 2), -100, dtype=torch.long),
        }
        with self.assertRaisesRegex(ValueError, "vanishing-fact"):
            evaluate_knowledge_gate(_GateModel(), [valid, unscored])

    def test_subspace_and_retained_energy_expose_tail_erasure(self):
        bulk = torch.tensor([[1.0], [0.0]])
        same = subspace_similarity(bulk, bulk)
        orthogonal = subspace_similarity(bulk, torch.tensor([[0.0], [1.0]]))
        self.assertAlmostEqual(same["mean_squared_overlap"], 1.0, places=6)
        self.assertAlmostEqual(orthogonal["mean_squared_overlap"], 0.0, places=6)

        generic_grad = torch.tensor([[2.0, 0.0]])
        tail_grad = torch.tensor([[0.0, 3.0]])
        self.assertAlmostEqual(retained_gradient_energy(generic_grad, bulk), 1.0)
        self.assertAlmostEqual(retained_gradient_energy(tail_grad, bulk), 0.0)

    def test_union_basis_recovers_protective_only_mode(self):
        bulk = torch.tensor([[1.0], [0.0]])
        tail_activations = torch.tensor([[0.0, 1.0], [0.0, 2.0]])
        augmented = augment_basis_with_protective_residual(
            bulk,
            tail_activations,
            max_extra_rank=1,
        )
        self.assertEqual(augmented.added_rank, 1)
        tail_grad = torch.tensor([[0.0, 3.0]])
        self.assertAlmostEqual(
            retained_gradient_energy(tail_grad, augmented.basis),
            1.0,
            places=5,
        )

    def test_protected_residual_survives_with_declared_cap(self):
        basis = torch.tensor([[1.0], [0.0]])
        generic = torch.tensor([[2.0, 0.0]])
        protective = torch.tensor([[0.0, 4.0]])
        result = compose_protected_gradient(
            generic,
            protective,
            basis,
            protective_lambda=1.0,
            residual_cap_ratio=0.25,
        )
        self.assertAlmostEqual(result.protective_retained_energy, 0.0)
        # In-basis norm is 2; cap is 0.5, so off-basis component must be 0.5.
        self.assertTrue(torch.allclose(result.gradient, torch.tensor([[2.0, 0.5]])))
        self.assertAlmostEqual(result.protective_residual_scale, 0.125)


if __name__ == "__main__":
    unittest.main()
