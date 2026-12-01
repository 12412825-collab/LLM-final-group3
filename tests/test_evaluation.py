"""TOY / NOT OFFICIAL. Only synthetic fixtures are constructed here."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.sta324.benchmark import main
from src.sta324.benchmark_config import load_config
from src.sta324.evaluation import (
    ValidationRow,
    extract_final_answer,
    load_legacy_predictions,
    load_predictions,
    load_validation,
    match_answer,
    score_predictions,
)


CONFIG = Path(__file__).resolve().parents[1] / "config" / "benchmark.example.json"
TOY_ROW = {
    "question": "TOY prompt. What is one plus one?",
    "answer": "2",
    "perturbation_type": "toy_addition",
    "split": "valid",
}


class AnswerTests(unittest.TestCase):
    def test_boxes_honor_the_last_answer_section_and_balanced_braces(self):
        text = "\n".join((r"Thinking: maybe \boxed{8}.", r"Answer: \boxed{5}, revised to \boxed{\frac{1}{2}}."))
        self.assertEqual(extract_final_answer(text), r"\frac{1}{2}")
        self.assertEqual(extract_final_answer(r"\boxed{\{a,b\}}"), r"\{a,b\}")
        self.assertEqual(extract_final_answer(r"\boxed{a + \boxed{b}}"), r"a + \boxed{b}")

    def test_explicit_answer_and_standalone_number_without_box(self):
        self.assertEqual(extract_final_answer("**Final answer:** the toy label"), "the toy label")
        self.assertEqual(extract_final_answer("Answer:\nThe toy label"), "The toy label")
        self.assertEqual(extract_final_answer("Toy calculation.\n−0.5"), "−0.5")
        self.assertEqual(extract_final_answer("Therefore, the answer is $0.5$."), "$0.5$.")

    def test_no_fallback_to_stale_or_thinking_answer(self):
        for text in (r"Answer: \boxed{4}, new result \boxed{", r"Thinking: \boxed{8}", r"<think>\boxed{8}"):
            with self.subTest(text=text):
                self.assertIsNone(extract_final_answer(text))
        self.assertIsNone(extract_final_answer("A guess is 8 in a sentence."))
        self.assertEqual(extract_final_answer(r"<think>\boxed{8}</think>Answer: \boxed{2}"), "2")

    def test_exact_rational_and_normalized_text(self):
        for prediction, reference in (
            (r"\frac{2}{4}", "$0.5$"),
            ("$0.5$.", "1/2"),
            (r"-\tfrac{6}{8}", "−.75"),
            ("1,250", "1.25e3"),
            ("x  + y", r"\(x + y\)"),
            ("0.5", r"\boxed{\frac{1}{2}}"),
        ):
            with self.subTest(prediction=prediction):
                self.assertTrue(match_answer(prediction, reference))
        self.assertFalse(match_answer("X", "x"))
        self.assertFalse(match_answer("0.333333", "1/3"))
        self.assertFalse(match_answer("2 liters", "2"))
        self.assertFalse(match_answer("1/0", "0"))
        self.assertFalse(match_answer("1,2", "12"))
        self.assertFalse(match_answer(None, "2"))

    def test_literal_none_is_a_scored_unanswerable_outcome(self):
        for completion in (
            r"Answer: \boxed{None}",
            r"Answer: \boxed{\text{Insufficient information.}}",
            "The toy reasoning is above.\nNone",
            "Answer:\nThere is not enough information to determine a unique answer.",
            "Final answer: This question doesn't have a unique answer.",
            "The answer cannot be determined from the given information.",
            "无法确定。",
        ):
            with self.subTest(completion=completion):
                self.assertTrue(match_answer(extract_final_answer(completion), "None"))
        for completion in (
            "Answer: none of the above", "Answer: I don't know", "Answer: not enough time",
            "Answer: may be unanswerable", "Answer: none, but the answer is 2",
            r"Thinking: it cannot be answered \boxed{None}", "Answer: 0", "",
        ):
            with self.subTest(completion=completion):
                self.assertFalse(match_answer(extract_final_answer(completion), "None"))
        self.assertFalse(match_answer("None", "2"))

    def test_metrics_distinguish_all_four_outcomes_and_reference_subsets(self):
        rows = [ValidationRow("TOY prompt", answer, group) for answer, group in
                [("0.5", "arithmetic"), ("12", "arithmetic"), ("4", "arithmetic"),
                 ("None", "explanation"), ("None", "explanation"), ("None", "explanation")]]
        report = score_predictions(rows, [r"Answer: \boxed{\frac{1}{2}}", None, "  ",
                                          "Insufficient information.", "Answer: 2", "I am not sure."])
        self.assertEqual(report["overall"], {
            "total": 6, "correct": 2, "generation_failure": 2, "extraction_failure": 1,
            "incorrect_answer": 1, "extracted": 3, "accuracy": 1 / 3, "answer_extraction_rate": 0.5,
        })
        self.assertEqual(report["non_none_reference"], report["by_perturbation_type"]["arithmetic"])
        self.assertEqual(report["none_reference"], report["by_perturbation_type"]["explanation"])
        self.assertIsNone(score_predictions(rows[:1], ["Answer: 0.5"])["none_reference"]["accuracy"])
        with self.assertRaisesRegex(ValueError, "prediction count"):
            score_predictions(rows, ["2"])


class InputTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def jsonl(self, name, records):
        path = self.root / name
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8-sig")
        return path

    def test_validation_accepts_utf8_bom_course_extra_fields_and_none_reference(self):
        path = self.jsonl("toy.jsonl", [dict(TOY_ROW, source_index=12), dict(TOY_ROW, answer="None")])
        rows = load_validation(path, expected_rows=2)
        self.assertEqual([row.answer for row in rows], ["2", "None"])

    def test_validation_allows_absent_split_and_rejects_other_splits(self):
        path = self.jsonl("toy.jsonl", [{field: value for field, value in TOY_ROW.items() if field != "split"}])
        self.assertEqual(len(load_validation(path)), 1)
        path = self.jsonl("toy.jsonl", [dict(TOY_ROW, split="train")])
        with self.assertRaisesRegex(ValueError, "split must be valid"):
            load_validation(path)

    def test_validation_rejects_nonobjects_wrong_fields_and_counts(self):
        for record, message in (([], "expected an object"), (dict(TOY_ROW, answer=2), "answer must"),
                                (dict(TOY_ROW, question=" "), "question must"),
                                (dict(TOY_ROW, perturbation_type="x\ny"), "printable label")):
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, message):
                load_validation(self.jsonl("toy.jsonl", [record]))
        with self.assertRaisesRegex(ValueError, "expected 2"):
            load_validation(self.jsonl("toy.jsonl", [TOY_ROW]), expected_rows=2)

    def test_bad_input_errors_do_not_echo_paths_or_contents(self):
        path = self.root / "private-asset.jsonl"
        for content, error in (
            (b'{"question":"sensitive-value","question":"duplicate"}\n', "line 1: invalid JSON"),
            (b'{"question":"sensitive-value"\n', "line 1: invalid JSON"),
            (b'{"question":"sensitive-value","extra":NaN}\n', "line 1: invalid JSON"),
            (b"\xff", "must be valid UTF-8"),
            (b"\n", "line 1: invalid JSON"),
        ):
            path.write_bytes(content)
            with self.subTest(content=content), self.assertRaisesRegex(ValueError, error) as raised:
                load_validation(path)
            self.assertNotIn("sensitive-value", str(raised.exception))
            self.assertNotIn("private-asset", str(raised.exception))
        with self.assertRaisesRegex(ValueError, "^validation file could not be read$"):
            load_validation(self.root / "private-missing.jsonl")

    def test_prediction_validation_checks_order_and_guards_raw_fields(self):
        path = self.jsonl("toy-predictions.jsonl", [{"row": 0, "completion": "Answer: 2"}, {"completion": None}])
        self.assertEqual(load_predictions(path), ["Answer: 2", None])
        for record, error in (
            ({"row": 1, "completion": "toy"}, "zero-based line index"),
            ({"row": False, "completion": "toy"}, "zero-based line index"),
            ({"completion": 2}, "completion must be a string"),
            ({"completion": "toy", "reference": "never echoed"}, "expected only completion"),
        ):
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, error):
                load_predictions(self.jsonl("toy-predictions.jsonl", [record]))

    def test_legacy_batches_check_validation_identity_and_keep_raw_data_private(self):
        validation = self.jsonl("toy.jsonl", [TOY_ROW, dict(TOY_ROW, answer="None")])
        first = {"row": 0, "reference": "2", "perturbation_type": "toy_addition", "completion": "Answer: 2"}
        second = dict(first, row=1, reference="None", completion="Partial TOY output.", finish_reason="abort")
        (self.root / "batch_0001.json").write_text(json.dumps([second]), encoding="utf-8")
        (self.root / "batch_0000.json").write_text(json.dumps([first]), encoding="utf-8")
        config = self.root / "config.json"
        config.write_text(json.dumps({"validation_sha256": sha256(validation.read_bytes()).hexdigest()}),
                          encoding="utf-8")
        rows = load_validation(validation)
        self.assertEqual(load_legacy_predictions(self.root, rows, validation), ["Answer: 2", None])
        stdout = StringIO()
        with redirect_stdout(stdout):
            main(["score", "--config", str(CONFIG), "--validation", str(validation),
                  "--legacy-batches", str(self.root), "--toy"])
        output = stdout.getvalue()
        report = json.loads(output)
        self.assertEqual(report["status"], "TOY / NOT OFFICIAL")
        self.assertEqual(report["overall"]["generation_failure"], 1)
        self.assertNotIn("Answer: 2", output)
        self.assertNotIn("Partial TOY output", output)
        config.write_text(json.dumps({"validation_sha256": "0" * 64}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA-256 does not match"):
            load_legacy_predictions(self.root, rows, validation)

    def test_legacy_batches_reject_bad_indices_shape_and_alignment(self):
        validation = self.jsonl("toy.jsonl", [TOY_ROW])
        rows = load_validation(validation)
        batch = self.root / "batch_0000.json"
        record = {"row": 0, "reference": "2", "perturbation_type": "toy_addition", "completion": "Answer: 2"}
        for records, error in (
            ([], "nonempty array"),
            ([dict(record, row=1)], "validation order"),
            ([dict(record, reference="private-reference-fixture")], "reference or category"),
            ([dict(record, completion=2)], "string or null"),
        ):
            batch.write_text(json.dumps(records), encoding="utf-8")
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error) as raised:
                load_legacy_predictions(self.root, rows, validation)
            self.assertNotIn("private-reference-fixture", str(raised.exception))

    def test_cli_toy_scores_aggregate_only(self):
        rows = self.jsonl("toy.jsonl", [TOY_ROW])
        preds = self.jsonl("toy-predictions.jsonl", [{"row": 0, "completion": "Answer: 2"}])
        stdout = StringIO()
        with redirect_stdout(stdout):
            main(["score", "--config", str(CONFIG), "--validation", str(rows), "--predictions", str(preds), "--toy"])
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["status"], "TOY / NOT OFFICIAL")
        self.assertEqual(report["overall"]["correct"], 1)
        self.assertNotIn("TOY prompt", stdout.getvalue())
        self.assertNotIn("Answer: 2", stdout.getvalue())

    def test_full_size_synthetic_summary_redacts_unknown_categories(self):
        custom = dict(TOY_ROW, perturbation_type="private-category-fixture")
        known = dict(TOY_ROW, perturbation_type="critical thinking", answer="None")
        rows = self.jsonl("toy-full-size.jsonl", [custom] * 999 + [known])
        preds = self.jsonl("toy-predictions.jsonl", [{"completion": "Answer: 2"}] * 1000)
        stdout = StringIO()
        with redirect_stdout(stdout):
            main(["score", "--config", str(CONFIG), "--validation", str(rows), "--predictions", str(preds)])
        output = stdout.getvalue()
        report = json.loads(output)
        self.assertEqual(report["status"], "LOCAL_METRIC")
        self.assertEqual(report["scoring_version"], 2)
        self.assertNotIn("private-category-fixture", output)
        self.assertEqual(report["by_perturbation_type"]["(other)"]["total"], 999)
        self.assertEqual(report["by_perturbation_type"]["critical thinking"]["incorrect_answer"], 1)
        self.assertEqual(report["non_none_reference"]["total"], 999)
        self.assertEqual(report["none_reference"]["total"], 1)
        self.assertEqual(report["overall"]["accuracy"], 999 / 1000)

    def test_cli_enforces_toy_explicit_path_and_formal_count(self):
        rows = self.jsonl("toy.jsonl", [TOY_ROW])
        with patch.dict(os.environ, STA324_VALIDATION_JSONL=str(rows)):
            for flags, message in ((["--toy"], "explicit synthetic --validation"), ([], "expected 1000")):
                stderr = StringIO()
                with self.subTest(flags=flags), redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                    main(["validate", "--config", str(CONFIG), *flags])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(message, stderr.getvalue())


class ConfigTests(unittest.TestCase):
    def test_example_uses_fixed_base_config_and_resolves_path_from_env(self):
        config = load_config(CONFIG)
        self.assertEqual(config.model_name, "Qwen3-0.6B-Base")
        self.assertEqual(config.experiment_id, "E000")
        self.assertEqual(config.decoding.max_new_tokens, 9012)
        self.assertEqual(config.decoding.num_return_sequences, 1)
        self.assertFalse(config.decoding.do_sample)
        with patch.dict(os.environ, STA324_VALIDATION_JSONL="toy-validation.jsonl"):
            self.assertEqual(config.assets.validation(), Path("toy-validation.jsonl"))
        with patch.dict(os.environ, clear=True), self.assertRaisesRegex(ValueError, "STA324_VALIDATION_JSONL"):
            config.assets.validation()

    def test_rejects_noncompliant_or_malformed_values(self):
        changes = (
            ("model_name", "ToyOtherName", "model_name"),
            ("schema_version", 1, "schema_version"),
            ("expected_validation_rows", 999, "expected_validation_rows"),
            ("decoding.max_new_tokens", 9013, "max_new_tokens"),
            ("decoding.num_beams", True, "num_beams"),
            ("decoding.num_return_sequences", 2, "num_return_sequences"),
            ("decoding.do_sample", 0, "do_sample"),
            ("assets.model_dir_env", ["wrong-type"], "environment variables"),
            ("scoring.answer_matching", "different", "configuration scoring"),
            ("scoring.unanswerable_matching", "exclude_none", "configuration scoring"),
        )
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "toy-config.json"
            for field, value, message in changes:
                contents = json.loads(CONFIG.read_text(encoding="utf-8"))
                section, _, name = field.partition(".")
                if name:
                    contents[section][name] = value
                else:
                    contents[section] = value
                source.write_text(json.dumps(contents), encoding="utf-8")
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                    load_config(source)
            source.write_text('{"private-key": "private-value", "private-key": "duplicate"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "^benchmark configuration could not be read as a JSON object$"):
                load_config(source)


if __name__ == "__main__":
    unittest.main()
