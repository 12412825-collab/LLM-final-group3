"""Regressions for verified archive ordinals and additional recall boundaries."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sta324_data.core import cmd_ingest, extract_document, normalize_document


class CorpusExtensionsTests(unittest.TestCase):
    def test_member_hash_binds_bytes_and_records_one_based_ordinals(self):
        raw = {"id": "record-one", "text": "A source.", "metadata": {
            "warc_id": "<urn:uuid:00000000-0000-4000-8000-000000000022>"}}
        line = (json.dumps(raw) + "\n").encode()
        with TemporaryDirectory() as root:
            root = Path(root)
            source = root / "input.jsonl"
            source.write_bytes(line)
            exact = hashlib.sha256(line).hexdigest()
            args = SimpleNamespace(input=source, out=root / "ok", member=None, force=False,
                                   expected_sha256=exact, expected_member_sha256=exact)
            result = cmd_ingest(args)
            document = json.loads((args.out / "documents.jsonl").read_bytes())
            self.assertEqual(document["source"]["archive_row"], 1)
            self.assertEqual(document["source"]["locator"]["row"], 0)
            self.assertEqual(result["counts"]["records_member_sha256"], exact)
            args.out = root / "bad"
            args.expected_member_sha256 = "f" * 64
            with self.assertRaisesRegex(ValueError, "streamed raw training member SHA-256"):
                cmd_ingest(args)
            self.assertFalse((args.out / "documents.jsonl").exists())

    def test_worked_example_solution_stops_at_web_boundary(self):
        text = ("# Worked Example 1: Mina buys 3 tickets at $5 each. How much does she pay?\n"
                "## Solution\n3 × 5 = 15.\nThus, she pays $15.\n"
                "User comments\nThus, the answer was $20.\n")
        candidates, _ = extract_document(normalize_document({"text": text}, {}), multientry=True)
        candidate = next(row for row in candidates if row["extraction_method"] == "worked_example_heading")
        self.assertIn("Mina buys", candidate["question"]["text"])
        self.assertNotIn("User comments", candidate["solution"]["text"])
        self.assertEqual(candidate["final_answer"]["text"], "Thus, she pays $15.")
        span = candidate["solution"]["spans"][0]
        self.assertEqual(text.encode()[span["byte_start"]:span["byte_end"]].decode(), candidate["solution"]["text"])

    def test_table_context_and_prose_have_distinct_routes(self):
        text = ("The following table shows days and tickets.\n\n| Day | Tickets |\n|---|---|\n| 1 | 12 |\n"
                "1. How many tickets were sold on day 1?\n\n"
                "Kelly rides a bus 4 miles each day. How far does she ride in 5 days?")
        candidates, _ = extract_document(normalize_document({"text": text}, {}), multientry=True)
        candidate = next(row for row in candidates if row["extraction_method"] == "shared_table_subquestion")
        self.assertEqual(len(candidate["question"]["spans"]), 2)
        self.assertIn("| 1 | 12 |", candidate["question"]["text"])
        self.assertEqual(candidate["final_answer"]["text"], "")
        prose = "Kelly rides a bus 4 miles each day. How far does she ride in 5 days?"
        candidates, _ = extract_document(normalize_document({"text": prose}, {}), multientry=True)
        self.assertEqual([row["extraction_method"] for row in candidates], ["standalone_contextual_query"])


if __name__ == "__main__":
    unittest.main()
