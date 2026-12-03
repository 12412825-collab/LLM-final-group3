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


class SFTObjectiveTests(unittest.TestCase):
    @staticmethod
    def weighted_examples():
        first = runner.Example((0, 1, 2), (-100, 1, 2), (0,), 2,
                               (runner.MASK, runner.REASONING, runner.ANSWER))
        second = runner.Example((0, 3, 4), (-100, 3, 4), (0,), 2,
                                (runner.MASK, runner.REASONING, runner.REASONING))
        return first, second

    def test_reasoning_weight_denominator_consumes_one_generator_across_microbatches(self):
        ratio = runner.parse_reasoning_weight("89/1697")
        denominator = runner.effective_weight_ticks((row for row in self.weighted_examples()), ratio)
        self.assertEqual(denominator, 3 * 89 + 1697)

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "optional PyTorch autograd check")
    def test_weighted_autograd_uses_the_same_denominator_for_both_microbatches(self):
        import torch

        ratio = runner.parse_reasoning_weight("89/1697")
        x = torch.tensor([2., 3., 5., 7.], requires_grad=True)
        first, second = self.weighted_examples()
        denominator = runner.effective_weight_ticks(iter((first, second)), ratio)
        first_loss = runner.weighted_objective_sum(x[:2], torch.tensor(first.target_kinds[1:]), ratio)
        second_loss = runner.weighted_objective_sum(x[2:], torch.tensor(second.target_kinds[1:]), ratio)
        (first_loss / denominator).backward()
        (second_loss / denominator).backward()
        expected = torch.tensor([89, 1697, 89, 89]) / denominator
        torch.testing.assert_close(x.grad, expected)
        self.assertAlmostEqual((first_loss + second_loss).item() / denominator,
                               (x.detach() * expected).sum().item(), places=6)

    def test_one_pass_does_not_repeat_and_keeps_final_partial_accumulation(self):
        examples = [runner.Example((0, 1), (-100, 1), (0,), 1)] * 5
        shared = {"assistant_token_budget": 8, "micro_batch_size": 1, "gradient_accumulation": 2,
                  "budget_tolerance_fraction": 0.1, "profile_steps": 1}
        steps, tokens = runner.plan_batches(examples, shared, 42, False, one_pass=True)
        self.assertEqual(tokens, 5)
        self.assertEqual(sorted(index for step in steps for batch in step for index in batch), list(range(5)))
        self.assertEqual([len(step) for step in steps], [2, 2, 1])
        with self.assertRaisesRegex(ValueError, "ceiling"):
            runner.plan_batches(examples, {**shared, "assistant_token_budget": 4}, 42, False, one_pass=True)

    def test_reasoning_weight_matches_the_pinned_c5_denominator(self):
        counts = ((216, 17), (535, 17), (337, 19), (368, 19), (241, 17))
        ratio = runner.parse_reasoning_weight("89/1697")
        ticks = []
        from types import SimpleNamespace

        for reasoning, other in counts:
            sample = SimpleNamespace(assistant_tokens=reasoning + other,
                                     target_kinds=(runner.REASONING,) * reasoning + (runner.ANSWER,) * other)
            ticks.append(runner.effective_weight_ticks(iter((sample,)), ratio))
        self.assertEqual(sum(reasoning for reasoning, _ in counts), 1697)
        self.assertEqual(sum(other for _, other in counts), 89)
        self.assertEqual(ticks, [48073, 76464, 62236, 64995, 50298])
        self.assertEqual(sum(ticks), 178 * ratio.denominator)
        self.assertTrue(all(x > 0 for x in ticks))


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

    def test_continuation_verifies_same_base_and_exact_independently_reloaded_parent(self):
        artifact = self.root / runner.MODEL_NAME
        artifact.mkdir()
        template = artifact / "chat_template.jinja"
        weights = artifact / "model.safetensors"
        template.write_bytes(b"synthetic course template")
        weights.write_bytes(b"synthetic weight bytes")
        base = {"base_id": runner.BASE_ID, "template_sha256": runner.sha(template)}
        course = {"archive_sha256": "a" * 64}
        manifest_path = self.root / "run_manifest.json"
        runner.write_object(manifest_path, {
            "status": "PASS", "scope": "LOCAL_METRIC", "experiment_id": "SC-S1-clean", "model": base,
            "data": {**course, "status": "DATA_PROVENANCE_VERIFIED", "prepared_manifest_sha256": "b" * 64},
            "export": {
                "independent_process": True, "cpu_reload": True,
                "artifact_files": {f"{runner.MODEL_NAME}/{p.name}": runner.sha(p) for p in (weights, template)},
            },
        })
        manifest_hash = runner.sha(manifest_path)
        path, evidence = runner.verify_initial_checkpoint(self.root, manifest_hash, base, course)
        self.assertEqual((path, evidence["weights_sha256"]), (artifact, runner.sha(weights)))
        with self.assertRaisesRegex(ValueError, "same-course"):
            runner.verify_initial_checkpoint(self.root, manifest_hash, base, {"archive_sha256": "c" * 64})
        # The original paired control records the training examples and native labels separately.
        legacy = runner.read_object(manifest_path)
        del legacy["data"]["prepared_manifest_sha256"]
        legacy["data"].update(paired_n1=True, old_arm_deterministic_replay_sha256="d" * 64)
        legacy.update(training_examples_sha256="e" * 64, termination_targets={"identity_sha256": "f" * 64},
                      rationale_review={"arm": "control"})
        manifest_path.write_text(json.dumps(legacy), encoding="utf8")
        manifest_hash = runner.sha(manifest_path)
        _, legacy_evidence = runner.verify_initial_checkpoint(self.root, manifest_hash, base, course)
        self.assertEqual(legacy_evidence["encoded_labels_sha256"], "f" * 64)
        self.assertNotIn("prepared_manifest_sha256", legacy_evidence)
        legacy["rationale_review"]["arm"] = "replacement"
        manifest_path.write_text(json.dumps(legacy), encoding="utf8")
        manifest_hash = runner.sha(manifest_path)
        with self.assertRaisesRegex(ValueError, "training-data identity"):
            runner.verify_initial_checkpoint(self.root, manifest_hash, base, course)
        weights.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "files differ"):
            runner.verify_initial_checkpoint(self.root, manifest_hash, base, course)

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
