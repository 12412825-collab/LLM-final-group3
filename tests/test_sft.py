import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sta324.sft import COURSE_ROWS, PENDING, TOY, build_recipes, prepare


class SFTTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.config = REPO / "config" / "sft.phase1.json"

    def test_recipes_copy_source_steps_and_deduplicate_questions(self):
        rows = [
            {"question": "Synthetic A?", "answer": 17},
            {"question": "Synthetic  A?", "answer": "17", "solution": ["Use the first synthetic step."]},
            {"question": "Synthetic A?", "answer": "18", "solution": "Conflicting synthetic step."},
            {"text": "## Question\nSynthetic B?\n## Solution\nUse the second synthetic step.\n## Answer\n15"},
            {"question": "Synthetic C?", "answer": "<|im_end|>"},
            {"text": "Unstructured synthetic input"},
        ]
        recipes, counts = build_recipes(rows)
        self.assertEqual([row["source_row"] for row in recipes["direct_qa"]], [1, 4])
        self.assertEqual([row["source_row"] for row in recipes["source_steps"]], [2, 4])
        self.assertEqual(recipes["direct_qa"][0]["messages"][1]["content"], "17")
        self.assertEqual(recipes["source_steps"][1]["messages"][1]["content"],
                         "Use the second synthetic step.\n\nAnswer: 15")
        self.assertEqual(counts["duplicate_direct_qa"], 1)
        self.assertEqual(counts["conflicting_answers"], 1)
        self.assertEqual(counts["unusable_qa"], 2)

    def test_non_training_records_are_rejected_without_printing_content(self):
        for marker in ({"split": "validation"}, {"split": "test"}, {"perturbation_type": "synthetic"}):
            with self.subTest(marker=marker), self.assertRaisesRegex(ValueError, "^non-training record at source row 1$"):
                build_recipes([{**marker, "question": "Do not print this synthetic question", "answer": "17"}])

    def _fixture_archive(self, row_count, member="train.jsonl"):
        archive = self.directory / "synthetic.zip"
        data = json.dumps({"question": "Synthetic A?", "answer": "17", "solution": "Synthetic steps."}) + "\n"
        with ZipFile(archive, "w") as bundle:
            bundle.writestr(member, data * row_count)
        approval = self.directory / "synthetic-approval.local.json"
        approval.write_text(json.dumps({
            "status": "COURSE_SOURCE_VERIFIED", "course_reference": "synthetic test fixture only",
            "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "records_member": member,
        }), encoding="utf-8")
        return archive, approval

    def test_pending_gate_precedes_reading_archive_or_writing_outputs(self):
        with self.assertRaisesRegex(ValueError, PENDING):
            prepare(self.directory / "nonexistent.zip", None, self.config, self.directory / "output")
        self.assertFalse((self.directory / "output").exists())

    def test_hash_mismatch_and_evaluation_member_are_blocked(self):
        archive, approval = self._fixture_archive(1)
        archive.write_bytes(b"not the approved bytes")
        with self.assertRaisesRegex(ValueError, PENDING):
            prepare(archive, approval, self.config, self.directory / "output")
        archive, approval = self._fixture_archive(1, "valid_1000.jsonl")
        with self.assertRaisesRegex(ValueError, "validation or test"):
            prepare(archive, approval, self.config, self.directory / "output")
        self.assertFalse((self.directory / "output").exists())

    def test_preparation_audits_exact_record_count_on_synthetic_archive(self):
        output = self.directory / "output"
        archive, approval = self._fixture_archive(2)
        with self.assertRaisesRegex(ValueError, "exactly 100000"):
            prepare(archive, approval, self.config, output)
        self.assertFalse(output.exists())
        archive, approval = self._fixture_archive(COURSE_ROWS)
        audit = prepare(archive, approval, self.config, output)
        self.assertEqual(audit["counts"]["source_rows"], COURSE_ROWS)
        self.assertEqual(audit["recipe_sizes"], {"direct_qa": 1, "source_steps": 1})
        self.assertEqual(json.loads((output / "audit.json").read_text(encoding="utf-8")), audit)

    def _run_cli(self, *args):
        return subprocess.run([sys.executable, "-m", "sta324.sft", *map(str, args)], cwd=REPO,
                              env={**os.environ, "PYTHONPATH": str(REPO / "src")},
                              capture_output=True, encoding="utf-8")

    def test_smoke_saves_and_reloads_a_toy_checkpoint_in_separate_process(self):
        output = self.directory / "smoke output"
        run = self._run_cli("smoke", "--output", output)
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(report["scope"], TOY)
        self.assertTrue(report["independent_process_reload"])
        self.assertEqual(report["recipe_sizes"], {"direct_qa": 2, "source_steps": 2})
        checkpoint = output / "checkpoint.json"
        reload = self._run_cli("reload-smoke", "--checkpoint", checkpoint)
        self.assertEqual(reload.returncode, 0, reload.stderr)
        self.assertEqual(json.loads(reload.stdout), report["reload"])
        checkpoint.write_text("{}\n", encoding="utf-8")
        self.assertNotEqual(self._run_cli("reload-smoke", "--checkpoint", checkpoint).returncode, 0)
