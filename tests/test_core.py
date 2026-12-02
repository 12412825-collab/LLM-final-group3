"""Meaningful regression tests for previously observed data-loss/labeling risks.

Synthetic inputs only. No human annotation or private course text is embedded.
"""
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sta324_data.core import (
    atomic_jsonl, canonical_json, check_zip, cmd_audit, cmd_ingest,
    extract_document, field_from_spans, group_candidates, normalize_document,
    sha_text, span, stream_raw_jsonl,
)


def document(text, warc="urn:uuid:test", raw_id="test"):
    return normalize_document({"id": raw_id, "text": text, "metadata": {"warc_id": warc}}, {"row": 0})


class CoreRegressionTests(unittest.TestCase):
    def test_nested_warc_wins_and_disagreement_is_retained(self):
        d = normalize_document({"text": "abc", "warc_id": "legacy-wrong", "metadata": {"warc_id": "<urn:uuid:correct>"}}, {"row": 4})
        self.assertEqual(d["source"]["warc_id"], "urn:uuid:correct")
        self.assertIn("SOURCE_IDENTITY_DISAGREEMENT", d["flags"])
        self.assertEqual(d["source"]["warc_id_observations"]["warc_id"], "legacy-wrong")

    def test_unicode_span_roundtrips_exact_utf8(self):
        text = "题目🌱：3 + 4 = 7。"
        a, b = 3, 12
        s = span(text, a, b)
        self.assertEqual(text.encode()[s["byte_start"]:s["byte_end"]].decode(), text[a:b])
        self.assertEqual(s["sha256"], sha_text(text[a:b]))
        self.assertNotEqual(s["byte_start"], a)

    def test_comments_and_next_problem_are_not_solution(self):
        text = "## Question\nA crate has 6 red and 5 blue balls. How many balls?\n## Answer\n11\n### Explanation\n6+5=11.\n### Comments\nWrong forum answer 999.\n## Question 2\nWhat is 4+8?\n## Answer\n12\n"
        rows, _ = extract_document(document(text))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["answer"]["text"], "11")
        self.assertNotIn("999", rows[0]["solution"]["text"])
        self.assertNotIn("4+8", rows[0]["question"]["text"])
        self.assertFalse(rows[0]["automatic_review"]["training_eligible"])

    def test_answer_section_worked_solution_and_final_conclusion(self):
        text = "## Problem\nA device consumes 0.4 kW for 10 hours. Find its energy.\n**Asked by:** someone\n## Answer\nWe calculate energy from power and elapsed time. The unit conversion is already complete and the time interval is expressed in hours.\n\nThe product is E = 0.4 * 10 = 4 kWh. We keep the original units throughout this calculation.\n\nTherefore, the energy consumed is 4 kWh.\n## Related Topics\nSome other exercise.\n"
        rows, _ = extract_document(document(text))
        first = rows[0]
        self.assertNotIn("Asked by", first["question"]["text"])
        self.assertIn("E = 0.4 * 10 = 4", first["solution"]["text"])
        self.assertEqual(first["final_answer"]["text"], "Therefore, the energy consumed is 4 kWh.")
        self.assertNotIn("other exercise", first["solution"]["text"])

    def test_source_seed_hash_mismatch_does_not_create_seed(self):
        d = document("Some context. Find 2+3. Explanation: 2+3=5.")
        d["source_seed_cases"] = [{"seed_id": "seed", "question_spans": [{"start": 14, "end": 23, "sha256": "incorrect"}], "solution_span": None}]
        rows, diag = extract_document(d)
        self.assertFalse(any(r["extraction_method"] == "source_span_seed" for r in rows))
        self.assertIn("SEED_SPAN_HASH_OR_RANGE_INVALID", diag["flags"])

    def test_missing_answer_stays_missing_not_contradictory(self):
        rows, _ = extract_document(document("## Question\nA train travels for an unknown time. How far does it travel?\n"))
        self.assertEqual(rows[0]["answer_type"], "MISSING")
        self.assertIn("NO_EXPLICIT_FINAL_ANSWER_ANCHOR", rows[0]["flags"])
        self.assertNotIn("CONTRADICTORY_OR_AMBIGUOUS", canonical_json(rows))

    def test_different_tail_text_is_not_numeric_conflict(self):
        a, _ = extract_document(document("## Question\nExplain why this variable grows linearly.\n## Answer\nIt is proportional to the input.\n\nAn additional paragraph.\n", "a"))
        b, _ = extract_document(document("## Question\nExplain why this variable grows linearly.\n## Answer\nIt is proportional to the input.\n\nA different additional paragraph.\n", "b"))
        _, _, summary = group_candidates(a+b)
        kinds = [c["kind"] for c in summary["conflicts"]]
        self.assertIn("ANSWER_TEXT_DIFFERENCE_UNRESOLVED", kinds)
        self.assertNotIn("POTENTIAL_EXACT_QUESTION_NUMERIC_ANSWER_CONFLICT", kinds)

    def test_same_question_different_numeric_answers_are_flagged(self):
        a, _ = extract_document(document("## Question\nHow many objects are in three pairs?\n## Answer\n6\n", "a"))
        b, _ = extract_document(document("## Question\nHow many objects are in three pairs?\n## Answer\n7\n", "b"))
        _, _, summary = group_candidates(a+b)
        self.assertEqual(summary["conflicts"][0]["kind"], "POTENTIAL_EXACT_QUESTION_NUMERIC_ANSWER_CONFLICT")

    def test_same_source_subquestions_share_split_without_answer_conflict(self):
        a, _ = extract_document(document("## Question 1\nWhat is 2+2?\n## Answer\n4\n## Question 2\nWhat is 2+3?\n## Answer\n5\n"))
        grouped, edges, summary = group_candidates(a)
        self.assertEqual(grouped[0]["grouping"]["group_id"], grouped[1]["grouping"]["group_id"])
        self.assertEqual(grouped[0]["grouping"]["proposed_split"], grouped[1]["grouping"]["proposed_split"])
        self.assertEqual(summary["conflicts"], [])

    def test_group_ids_and_split_are_input_order_invariant(self):
        rows = []
        for i in range(8):
            r, _ = extract_document(document(f"## Question\nA box has {i+2} objects. Count the objects in the box.\n## Answer\n{i+2}\n", str(i)))
            rows.extend(r)
        x, _, _ = group_candidates(rows)
        y, _, _ = group_candidates(list(reversed(rows)))
        self.assertEqual([(r["candidate_id"], r["grouping"]) for r in x], [(r["candidate_id"], r["grouping"]) for r in y])

    def test_zip_path_traversal_is_rejected_without_extraction(self):
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z: z.writestr("../../outside.jsonl", "{}")
        b.seek(0)
        with zipfile.ZipFile(b) as z:
            with self.assertRaises(ValueError): check_zip(z)

    def test_invalid_json_and_blank_rows_are_accounted_for(self):
        rows = list(stream_raw_jsonl([b'{"text":"ok","metadata":{"warc_id":"a"}}\n', b'\n', b'bad\xff\n'], {"input": "synthetic"}))
        self.assertEqual(len(rows), 3)
        self.assertIn("BLANK_JSONL_RECORD", rows[1]["flags"])
        self.assertIn("INVALID_JSON_RECORD", rows[2]["flags"])
        self.assertTrue(rows[2]["raw_record_base64"])

    def test_stage_reuse_verifies_output_hash_and_input_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); p = root/"raw.jsonl"; out = root/"out"
            p.write_text('{"text":"source","metadata":{"warc_id":"a"}}\n', encoding="utf-8")
            args = SimpleNamespace(input=str(p), out=str(out), member=None, expected_sha256=None, force=False)
            self.assertEqual(cmd_ingest(args)["status"], "COMPLETED")
            self.assertEqual(cmd_ingest(args)["status"], "REUSED_HASH_VERIFIED_STAGE")
            (out/"documents.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError): cmd_ingest(args)

    def test_source_integrity_audit_catches_mutated_extracted_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = document("## Question\nWhat is 4+5?\n## Answer\n9\n")
            rows, _ = extract_document(doc)
            rows[0]["answer"]["text"] = "10"
            atomic_jsonl(root/"documents.jsonl", [doc]); atomic_jsonl(root/"candidates.jsonl", rows)
            args = SimpleNamespace(documents=str(root/"documents.jsonl"), candidates=str(root/"candidates.jsonl"), out=str(root/"audit"), force=False)
            result = cmd_audit(args)
            self.assertEqual(result["status"], "SOURCE_INTEGRITY_FAILURE")
            self.assertGreater(result["counts"]["source_integrity_failures"], 0)


if __name__ == "__main__":
    unittest.main()
