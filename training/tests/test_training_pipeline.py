import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import torch

from training.build_corpus import build, load_manifest, validate_record
from training.model import DEXLanguageModel
from training.train import get_balanced_batch, split_tokens, verify_approval_bundle


def valid_record(language: str, source_id: str, revision: str):
    words = (
        "Informasi ini menjelaskan sejarah pendidikan budaya masyarakat dan perkembangan ilmu pengetahuan. "
        "Penjelasan disusun menggunakan kalimat yang lengkap agar mudah dipahami oleh pembaca."
    )
    return {
        "language": language,
        "text": words,
        "dataset_source": "example/approved-corpus",
        "dataset_config": "default",
        "dataset_split": "train",
        "source_id": source_id,
        "source_record_id": f"{source_id}-{language}-001",
        "source_url": "https://example.org/source/001",
        "dataset_revision": revision,
        "license": "Apache 2.0",
        "rights_basis": "dataset_card",
        "rights_review_status": "approved",
        "manual_rights_review_required": False,
    }


class ApprovedCorpusTests(unittest.TestCase):
    def make_manifest(self):
        return {
            "training_approved": True,
            "reviewer": "Project owner",
            "reviewed_at": "2026-12-15T00:00:00Z",
            "rights_policy": "sharealike",
            "sources": [
                {"source_id": "approved-id", "dataset_revision": "a" * 40, "rights_review_status": "approved", "licenses": ["Apache 2.0"]},
                {"source_id": "approved-en", "dataset_revision": "b" * 40, "rights_review_status": "approved", "licenses": ["Apache 2.0"]},
            ],
        }

    def test_manifest_must_be_explicitly_approved(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            manifest = self.make_manifest()
            manifest["training_approved"] = False
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_manifest(path)

    def test_valid_bilingual_records_create_separate_corpora(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(self.make_manifest()), encoding="utf-8")
            rows = [
                valid_record("id", "approved-id", "a" * 40),
                valid_record("en", "approved-en", "b" * 40),
            ]
            input_path = root / "approved.jsonl"
            input_path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            summary = build(input_path, manifest_path, root / "out")
            self.assertTrue(summary["corpus_written"])
            self.assertTrue(summary["training_approved"])
            self.assertEqual(summary["approved_records_by_language"], {"id": 1, "en": 1})
            self.assertTrue((root / "out" / "corpus_id.txt").exists())
            self.assertTrue((root / "out" / "corpus_en.txt").exists())
            approval = verify_approval_bundle(
                root / "out" / "corpus_id.txt",
                root / "out" / "corpus_en.txt",
                root / "out" / "corpus_build_summary.json",
                manifest_path,
            )
            self.assertEqual(approval["reviewer"], "Project owner")

    def test_trainer_rejects_changed_corpus_after_approval(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(self.make_manifest()), encoding="utf-8")
            rows = [
                valid_record("id", "approved-id", "a" * 40),
                valid_record("en", "approved-en", "b" * 40),
            ]
            input_path = root / "approved.jsonl"
            input_path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            out = root / "out"
            build(input_path, manifest_path, out)
            with (out / "corpus_id.txt").open("a", encoding="utf-8") as stream:
                stream.write("tampered")
            with self.assertRaises(ValueError):
                verify_approval_bundle(
                    out / "corpus_id.txt", out / "corpus_en.txt",
                    out / "corpus_build_summary.json", manifest_path
                )

    def test_trainer_rejects_manifest_changed_after_build(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(self.make_manifest()), encoding="utf-8")
            rows = [
                valid_record("id", "approved-id", "a" * 40),
                valid_record("en", "approved-en", "b" * 40),
            ]
            input_path = root / "approved.jsonl"
            input_path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            out = root / "out"
            build(input_path, manifest_path, out)
            manifest = self.make_manifest()
            manifest["reviewer"] = "Different reviewer"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_approval_bundle(
                    out / "corpus_id.txt", out / "corpus_en.txt",
                    out / "corpus_build_summary.json", manifest_path
                )

    def test_any_unapproved_record_fails_closed_without_corpus_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(self.make_manifest()), encoding="utf-8")
            row = valid_record("id", "approved-id", "a" * 40)
            row["manual_rights_review_required"] = True
            input_path = root / "approved.jsonl"
            input_path.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaises(ValueError):
                build(input_path, manifest_path, root / "out")
            self.assertFalse((root / "out" / "corpus.txt").exists())

    def test_shared_quality_gate_rejection_prevents_corpus_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(self.make_manifest()), encoding="utf-8")
            row = valid_record("id", "approved-id", "a" * 40)
            input_path = root / "approved.jsonl"
            input_path.write_text(json.dumps(row), encoding="utf-8")
            with unittest.mock.patch(
                "training.build_corpus.inspect_row",
                return_value=(row["text"], ["shared_policy_rejection"]),
            ):
                with self.assertRaises(ValueError):
                    build(input_path, manifest_path, root / "out")
            self.assertFalse((root / "out" / "corpus.txt").exists())

    def test_license_not_listed_in_manifest_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(self.make_manifest()), encoding="utf-8")
            row = valid_record("id", "approved-id", "a" * 40)
            row["license"] = "CC BY 4.0"
            input_path = root / "approved.jsonl"
            input_path.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaises(ValueError):
                build(input_path, manifest_path, root / "out")
            self.assertFalse((root / "out" / "corpus.txt").exists())

    def test_manifest_requires_exact_license_list_and_unique_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            manifest = self.make_manifest()
            manifest["sources"][0].pop("licenses")
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_manifest(path)

    def test_manifest_rejects_duplicate_source_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            manifest = self.make_manifest()
            manifest["sources"].append(dict(manifest["sources"][0]))
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_manifest(path)

    def test_revision_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(self.make_manifest()), encoding="utf-8")
            row = valid_record("id", "approved-id", "c" * 40)
            input_path = root / "approved.jsonl"
            input_path.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaises(ValueError):
                build(input_path, manifest_path, root / "out")


class ModelAndSamplingTests(unittest.TestCase):
    def test_model_forward_loss_and_gradient(self):
        model = DEXLanguageModel(vocab_size=64, block_size=16, n_embd=32, n_head=4, n_layer=2)
        tokens = torch.randint(0, 64, (2, 16))
        logits, loss = model(tokens, tokens)
        self.assertEqual(tuple(logits.shape), (2, 16, 64))
        self.assertIsNotNone(loss)
        loss.backward()
        self.assertIsNotNone(model.token_embedding.weight.grad)

    def test_model_rejects_invalid_dimensions_and_context(self):
        with self.assertRaises(ValueError):
            DEXLanguageModel(vocab_size=10, n_embd=30, n_head=4)
        model = DEXLanguageModel(vocab_size=32, block_size=8, n_embd=16, n_head=4, n_layer=1)
        with self.assertRaises(ValueError):
            model(torch.zeros((1, 9), dtype=torch.long))

    def test_generate_restores_training_mode(self):
        model = DEXLanguageModel(vocab_size=32, block_size=8, n_embd=16, n_head=4, n_layer=1)
        model.train()
        output = model.generate(torch.tensor([[1, 2]]), max_new_tokens=3, top_k=5)
        self.assertEqual(tuple(output.shape), (1, 5))
        self.assertTrue(model.training)

    def test_token_split_preserves_validation_and_train(self):
        tokens = torch.arange(4000)
        train, validation = split_tokens(tokens, 0.1, block_size=128)
        self.assertEqual(len(train), 3600)
        self.assertEqual(len(validation), 400)

    def test_token_split_rejects_too_small_validation_context(self):
        tokens = torch.arange(1000)
        with self.assertRaises(ValueError):
            split_tokens(tokens, 0.1, block_size=128)

    def test_balanced_batch_has_both_languages(self):
        id_data = torch.arange(500, dtype=torch.long)
        en_data = torch.arange(600, dtype=torch.long)
        x, y = get_balanced_batch(id_data, en_data, 8, 16, torch.device("cpu"))
        self.assertEqual(tuple(x.shape), (8, 16))
        self.assertEqual(tuple(y.shape), (8, 16))

    def test_balanced_batch_rejects_batch_smaller_than_two(self):
        data = torch.arange(500, dtype=torch.long)
        with self.assertRaises(ValueError):
            get_balanced_batch(data, data, 1, 16, torch.device("cpu"))

    def test_estimate_loss_restores_previous_model_mode(self):
        from training.train import estimate_loss

        data = torch.arange(600, dtype=torch.long)
        model = DEXLanguageModel(vocab_size=700, block_size=16, n_embd=16, n_head=4, n_layer=1)
        model.eval()
        estimate_loss(model, data, data, data, data, 2, 16, 1, torch.device("cpu"))
        self.assertFalse(model.training)
        model.train()
        estimate_loss(model, data, data, data, data, 2, 16, 1, torch.device("cpu"))
        self.assertTrue(model.training)


if __name__ == "__main__":
    unittest.main()
