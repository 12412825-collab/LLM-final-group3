"""Regression checks for the strong SFT input and budget gates."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
SPEC = importlib.util.spec_from_file_location("sc_train", REPO / "scripts" / "sc_train.py")
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


class SFTGateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write_splits(self, train, dev):
        splits = {}
        for name, row in (("train", train), ("dev", dev)):
            path = self.root / f"{name}.jsonl"
            path.write_bytes((json.dumps(row) + "\n").encode())
            splits[name] = {"rows": 1, "sha256": runner.sha(path)}
        runner.write_object(self.root / "manifest.json", {"schema_version": 1, "scope": runner.TOY,
                                                           "source_sha256": "1" * 64, "splits": splits})

    def rows(self):
        train = {"id": "test-a", "source_doc_id": "doc-a", "cluster_id": "a" * 64,
                 "question": "Synthetic question A?", "answer": "None"}
        dev = {"id": "test-b", "source_doc_id": "doc-b", "cluster_id": "b" * 64,
               "question": "Synthetic question B?", "answer": "2"}
        return train, dev

    def test_internal_dev_preserves_outputs_and_counts_explicit_false_refusal(self):
        torch, transformers, model, tokenizer = (MagicMock() for _ in range(4))
        model.generation_config.eos_token_id = [10]
        tokenizer.convert_tokens_to_ids.return_value = 10
        rows = [self.rows()[1]]
        raw = [{"row": 0, "completion": "Insufficient information"}]
        with patch.object(runner, "generate_batches", return_value=iter(raw)):
            path = self.root / "dev_predictions.jsonl"
            score = runner.dev_metrics(torch, transformers, model, tokenizer, "", rows,
                                       {"dev_max_new_tokens": 16, "micro_batch_size": 1}, path)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), raw[0])
        self.assertEqual(score["predictions_sha256"], runner.sha(path))
        self.assertEqual(score["ordered_dev_ids_sha256"], runner.stable_hash([rows[0]["id"]]))
        self.assertEqual(score["false_refusal_rate"], 1.0)

    def test_literal_none_is_text_and_toy_cannot_start_formal_loader(self):
        self.write_splits(*self.rows())
        splits, _ = runner.load_splits(self.root, toy=True)
        self.assertEqual(splits["train"][0]["answer"], "None")
        with self.assertRaisesRegex(ValueError, "DATA_PROVENANCE_PENDING"):
            runner.load_splits(self.root)

    def test_rejects_answer_leakage_fields_even_if_file_matches_manifest(self):
        train, dev = self.rows()
        train["reference_answer"] = "synthetic marker"
        self.write_splits(train, dev)
        with self.assertRaisesRegex(ValueError, "unexpected row fields"):
            runner.load_splits(self.root, toy=True)

    def test_blocks_source_and_cluster_overlap(self):
        for key in ("source_doc_id", "cluster_id", "question"):
            with self.subTest(key=key):
                train, dev = self.rows()
                dev[key] = train[key]
                path = self.root / "manifest.json"
                path.unlink(missing_ok=True)
                self.write_splits(train, dev)
                with self.assertRaisesRegex(ValueError, key):
                    runner.load_splits(self.root, toy=True)

    def test_rejects_modified_split_under_original_hash(self):
        self.write_splits(*self.rows())
        path = self.root / "train.jsonl"
        path.write_bytes(path.read_bytes().replace(b"None", b"42"))
        with self.assertRaisesRegex(ValueError, "does not match"):
            runner.load_splits(self.root, toy=True)

    def test_course_approval_accepts_uppercase_digest_but_binds_actual_approval_bytes(self):
        self.write_splits(*self.rows())
        asset_approval = self.root / "approval.json"
        runner.write_object(asset_approval, {"status": "COURSE_SOURCE_VERIFIED", "archive_sha256": "A" * 64,
                                             "course_reference": "synthetic test", "records_member": "train.jsonl"})
        manifest_path = self.root / "manifest.json"
        manifest = runner.read_object(manifest_path)
        manifest_path.unlink()
        runner.write_object(manifest_path, {**manifest, "scope": "COURSE_SOURCE_VERIFIED",
                                            "status": "DATA_PROVENANCE_VERIFIED", "archive_sha256": "a" * 64,
                                            "approval_sha256": runner.sha(asset_approval)})
        runner.load_splits(self.root, course_approval=asset_approval)
        asset_approval.write_bytes(asset_approval.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "does not match approved archive"):
            runner.load_splits(self.root, course_approval=asset_approval)

    def test_refuses_unrecognized_weights_before_model_load(self):
        model = self.root / "candidate_model"
        model.mkdir()
        files = {}
        for filename in runner.REQUIRED_MODEL_FILES:
            path = model / filename
            path.write_bytes(b"synthetic stand-in")
            files[filename] = runner.sha(path)
        template = self.root / "toy_template.jinja"
        template.write_bytes(b"synthetic")
        approval = self.root / "approval.json"
        runner.write_object(approval, {"schema_version": 1, "status": "COURSE_ASSETS_VERIFIED",
                                       "model_id": runner.BASE_ID, "model_revision": "a" * 40,
                                       "course_reference": "synthetic unit test", "files": files,
                                       "template_sha256": runner.sha(template)})
        with self.assertRaisesRegex(ValueError, "weights identity"):
            runner.verify_base(model, template, approval)

    def test_budget_is_exact_or_rejected_without_cutting_supervision(self):
        example = runner.Example((10, 11, 12), (-100, 11, 12), (10,), 2)
        shared = {"assistant_token_budget": 10, "micro_batch_size": 1, "gradient_accumulation": 2,
                  "budget_tolerance_fraction": 0.01}
        steps, assistant_tokens = runner.plan_batches([example], shared, seed=42, profile=False)
        self.assertEqual(steps, [((0,), (0,)), ((0,), (0,)), ((0,),)])
        self.assertEqual(assistant_tokens, 10)
        shared["assistant_token_budget"] = 11
        with self.assertRaisesRegex(ValueError, "without truncating"):
            runner.plan_batches([example], shared, seed=42, profile=False)


if __name__ == "__main__":
    unittest.main()
