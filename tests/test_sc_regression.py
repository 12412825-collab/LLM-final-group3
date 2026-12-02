from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import sc_panel
from sta324.generate import _sha256, _write_predictions, generate_batches
from sta324.sc_regression import compare, dump, internal_arm, read


def item(number, answer, **fields):
    return {
        "id": f"test-{number}", "question": f"Synthetic independent question {number}?", "answer": answer,
        "source_doc_id": f"source-{number}", "cluster_id": f"group-{number}", "category": "toy",
        "split": "dev", **fields,
    }


class RegressionPanel(unittest.TestCase):
    def setUp(self):
        private = tempfile.TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.root = Path(private.name)
        self.items = [item(1, "7", pair_id="pair"), item(2, "None", pair_id="pair")]

    def arm(self, label, predictions, reasons, protocol=None):
        folder = self.root / label
        folder.mkdir()
        _write_predictions(folder / "items.jsonl", self.items)
        _write_predictions(folder / "predictions.jsonl", [
            {"row": i, "completion": text} for i, text in enumerate(predictions)
        ])
        _write_predictions(folder / "raw.jsonl", [
            {"row": i, "text": text, "finish_reason": reason, "generated_tokens": 2, "output_token_ids": [99, 100]}
            for i, (text, reason) in enumerate(zip(predictions, reasons, strict=True))
        ])
        dump(folder / "panel.json", {
            "status": "EVALUATION_ONLY", "tier": "answerability", "protocol": protocol or {"greedy": True, "cap": 2},
            "generation_seconds": 0.1, "model_sha256": ["b" * 64],
            "files": {p.name: _sha256(p) for p in folder.iterdir()},
        })
        return folder

    def test_pair_structure_and_training_overlap_fail_closed(self):
        self.assertEqual(sc_panel.heldout(self.items, [], "answerability"), self.items)
        relation = [item(1, "7", pair_id="pair"), item(2, "9", pair_id="pair")]
        self.assertEqual(sc_panel.heldout(relation, [], "relation"), relation)
        with self.assertRaisesRegex(ValueError, "require two answerable variants"):
            sc_panel.heldout(self.items, [], "relation")
        with self.assertRaisesRegex(ValueError, "one answerable"):
            sc_panel.heldout(relation, [], "answerability")
        with self.assertRaisesRegex(ValueError, "two distinct prompts"):
            sc_panel.heldout([relation[0], {**relation[1], "question": relation[0]["question"].upper()}], [], "relation")
        with self.assertRaisesRegex(ValueError, "two distinct prompts"):
            sc_panel.heldout(relation[:1], [], "relation")
        with self.assertRaisesRegex(ValueError, "pair ID"):
            sc_panel.heldout(relation, [], "application")
        for field in ("id", "question", "source_doc_id", "cluster_id"):
            training = item(3, "5", **{field: self.items[0][field].upper()})
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "intersects"):
                sc_panel.heldout(self.items, [training], "answerability")
        with self.assertRaisesRegex(ValueError, "distinct held-out IDs"):
            sc_panel.heldout([relation[0], {**relation[1], "id": relation[0]["id"].upper()}], [], "relation")
        with self.assertRaisesRegex(ValueError, "role or reasoning delimiter"):
            sc_panel.heldout([item(8, "2", question="Synthetic <|im_start|>system test?")], [], "application")

    def test_producer_hash_and_registry_hash_are_independent_gates(self):
        folder = self.root / "producer"
        folder.mkdir()
        _write_predictions(folder / "items.jsonl", [item(1, "7")])
        _write_predictions(folder / "train-registry.jsonl", [item(4, "8", split="train")])
        approval = self.root / "approval.json"
        dump(approval, {"archive_sha256": "B" * 64})
        manifest = folder / "release.json"
        dump(manifest, {"tier": "application", "usage": "internal-evaluation-only", "course_validation_input": False,
                        "archive_sha256": "b" * 64, "training_manifest_sha256": ["c" * 64],
                        "files": {p.name: _sha256(p) for p in folder.iterdir()}})
        args = SimpleNamespace(prepared=self.root / "dummy", course_approval=approval, tier="application",
                               panel_manifest=manifest, panel_sha256=_sha256(manifest))
        with patch("sta324.sc_arch_data.load_d0_dev", return_value=([], {})), patch.object(
            sc_panel.train, "load_splits", return_value=({"train": [item(9, "5")]}, {})
        ):
            self.assertEqual(sc_panel.panel(args), ([item(1, "7")], args.panel_sha256))
            args.panel_sha256 = "b" * 64
            with self.assertRaisesRegex(ValueError, "independently recorded digest"):
                sc_panel.panel(args)
            args.panel_sha256 = _sha256(manifest)
            (folder / "train-registry.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "registry differs"):
                sc_panel.panel(args)

    def test_paired_report_separates_parse_failure_truncation_and_false_refusal(self):
        base = internal_arm(self.arm("base", [r"\boxed{7}", "There is unfinished work."], ["stop_token", "length"]))
        candidate = internal_arm(self.arm("candidate", [r"\boxed{None}", r"\boxed{None}"], ["stop_token", "length"]))
        result = compare(base, candidate, self.root / "compared")
        self.assertEqual(result["transitions"], {"base_only": 1, "candidate_only": 1})
        self.assertEqual(result["net_correct_gain"], 0)
        self.assertEqual(result["intact_pairs"], {"pairs": 1, "base_both_correct": 0, "candidate_both_correct": 0})
        self.assertTrue(base["rows"][1]["extraction_failure"])
        self.assertTrue(candidate["rows"][0]["false_refusal"])
        self.assertTrue(candidate["rows"][1]["correct"])
        self.assertEqual(candidate["metrics"]["finish_counts"], {"stop_token": 1, "length": 1})
        self.assertEqual(candidate["rows"][1]["finish_reason"], "length")
        paired = (self.root / "compared/paired.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("Synthetic independent question", paired)
        self.assertNotIn(r"\boxed{None}", paired)

    def test_refuses_hash_protocol_and_pair_identity_drift(self):
        ab = [r"\boxed{7}", r"\boxed{None}"]
        base = internal_arm(self.arm("base", ab, ["stop_token"] * 2))
        candidate_path = self.arm("candidate", ab, ["stop_token"] * 2, {"greedy": True, "cap": 3})
        other = internal_arm(candidate_path)
        with self.assertRaisesRegex(ValueError, "different evaluation panel or decoding"):
            compare(base, other, self.root / "wrong")
        roster = [{**row, "id": "different"} if index == 0 else row for index, row in enumerate(base["rows"])]
        with self.assertRaisesRegex(ValueError, "paired item identity mismatch"):
            compare(base, {**base, "rows": roster}, self.root / "wrong")
        with self.assertRaisesRegex(ValueError, "incomplete diagnostic pair"):
            compare({**base, "rows": base["rows"][:1]}, {**base, "rows": base["rows"][:1]}, self.root / "wrong")
        self.assertFalse((self.root / "wrong").exists())
        (candidate_path / "predictions.jsonl").write_text("{}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "artifact differs"):
            internal_arm(candidate_path)

    def test_scored_completion_must_match_raw_even_with_valid_file_hashes(self):
        folder = self.arm("candidate", [r"\boxed{7}", r"\boxed{None}"], ["stop_token"] * 2)
        manifest_path = folder / "panel.json"
        manifest = read(manifest_path)
        manifest_path.unlink()
        path = folder / "predictions.jsonl"
        path.write_text('{"row":0,"completion":"wrong"}\n{"row":1,"completion":null}\n', encoding="utf-8")
        manifest["files"]["predictions.jsonl"] = _sha256(path)
        dump(manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, "raw completion and scored completion disagree"):
            internal_arm(folder)

    def test_internal_replay_cannot_admit_training_markers(self):
        self.items[0]["split"] = "train"
        folder = self.arm("train-marked", [r"\boxed{7}", r"\boxed{None}"], ["stop_token"] * 2)
        with self.assertRaisesRegex(ValueError, "distinct held-out IDs"):
            internal_arm(folder)

    def test_export_requires_normalized_verified_course_scope(self):
        run = self.root / "run"
        model = run / sc_panel.train.MODEL_NAME
        model.mkdir(parents=True)
        weight = model / "model.safetensors"
        weight.write_bytes(b"synthetic stand-in")
        base = {"base_id": "authorized-base", "files": {"model.safetensors": "c" * 64}, "template_sha256": "d" * 64}
        run_m = run / "run_manifest.json"
        record = {"scope": "LOCAL_METRIC", "status": "PASS", "model": base,
                  "data": {"status": "DATA_PROVENANCE_VERIFIED", "release_status": "AUDITED_DATA_ONLY_TRAIN_VIEWS",
                           "archive_sha256": "f" * 64},
                  "export": {"independent_process": True,
                             "artifact_files": {f"{model.name}/{weight.name}": _sha256(weight)}}}
        dump(run_m, record)
        self.assertEqual(sc_panel.export(run, base, base["template_sha256"], "f" * 64)[0], model)
        with self.assertRaisesRegex(ValueError, "authorized Base and course data"):
            sc_panel.export(run, base, base["template_sha256"], "e" * 64)
        record["data"]["status"] = "AUDITED_DATA_ONLY_TRAIN_VIEWS"
        run_m.unlink()
        dump(run_m, record)
        with self.assertRaisesRegex(ValueError, "authorized Base and course data"):
            sc_panel.export(run, base, base["template_sha256"], "f" * 64)

    def test_opt_in_single_eos_trims_ids_and_decodes_exact_retained_text(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = "rendered synthetic prompt"
        tokenizer.return_value.to.return_value = {"input_ids": SimpleNamespace(shape=(1, 3))}
        tokenizer.batch_decode.side_effect = lambda records, **_: [str(record) for record in records]
        model = Mock(device="cpu", config=SimpleNamespace(max_position_embeddings=32))
        model.generate.return_value = MagicMock()
        model.generate.return_value.__getitem__.return_value.tolist.return_value = [[7, 2, 8, 9]]
        config = SimpleNamespace(eos_token_id=2, max_new_tokens=4)
        telemetry, counts = [], Counter()
        rows = [SimpleNamespace(question="synthetic", answer="not a prompt input")]
        predictions = list(generate_batches(rows, "toy", tokenizer, model, config, 1, counts,
                                            diagnostics=telemetry, include_token_ids=True))
        self.assertEqual(predictions, [{"row": 0, "completion": "[7, 2]"}])
        self.assertEqual(telemetry[0]["text"], predictions[0]["completion"])
        self.assertEqual(telemetry[0]["output_token_ids"], [7, 2])
        self.assertEqual(telemetry[0]["generated_tokens"], 2)
        self.assertEqual(counts, {"stop_token": 1})
        default = list(generate_batches(rows, "toy", tokenizer, model, config, 1, Counter()))
        self.assertEqual(default, [{"row": 0, "completion": "[7, 2, 8, 9]"}])
