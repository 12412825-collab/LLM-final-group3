import hashlib
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from src.sta324 import sc_data


def row(key, document, question, answer="1", **fields):
    return {"id": key, "source_doc_id": document, "question": question, "answer": answer, **fields}


class GroupedSplit(unittest.TestCase):
    def test_transitive_doc_lexical_and_known_cluster_edges(self):
        long_question = (
            "Calculate the total count for a storage room holding 42 green crates with lids on each crate. "
            "Account for the two separate rows beside the loading door and report the inventory "
            "as an exact number before the next warehouse shift starts."
        )
        rows = [
            row("a", "doc-a", long_question),
            row("b", "doc-b", long_question.replace("42", "15").replace("green", "brown")),
            row("c", "doc-b", "Unrelated coordinate question", cluster_id="preexisting"),
            row("d", "doc-d", "Another question", cluster_id="preexisting"),
            row("e", "doc-e", "Expand a polynomial."),
        ]
        train, dev = sc_data.grouped_split(rows, seed=3)
        side_a, side_b = {value["id"] for value in train}, {value["id"] for value in dev}
        self.assertIn({"a", "b", "c", "d"}, (side_a, side_b))
        groups = {value["cluster_id"] for value in train + dev if value["id"] != "e"}
        self.assertEqual(len(groups), 1)
        self.assertEqual((train, dev), sc_data.grouped_split(list(reversed(rows)), seed=3))

    def test_refuses_a_single_indivisible_family(self):
        rows = [row("a", "doc", "One question"), row("b", "doc", "Other question")]
        with self.assertRaisesRegex(ValueError, "one connected group"):
            sc_data.grouped_split(rows)

    def test_numeric_placeholders_cover_unicode_minus_fraction_and_fullwidth_digits(self):
        baseline = sc_data._tokens("Find x such that x = -12/3.")
        changed = sc_data._tokens("Find x such that x = −８⁄４.")
        self.assertEqual(baseline, changed)

    def test_exact_conflict_quarantine_and_rational_dedup_link_source_documents(self):
        rows = [
            row("a", "one", "Compute an exact quotient.", "1/2"),
            row("b", "bridge", "Compute an exact quotient.", "0.5", rationale="Divide."),
            row("c", "bridge", "Conflicting reference question.", "2"),
            row("d", "other", "Conflicting reference question.", "3"),
            row("e", "one", "Different first remaining question.", "9"),
            row("f", "other", "Now subtract from the given input.", "10"),
            row("g", "standalone", "Draw a triangle with a specified side length.", "20"),
        ]
        selected, counts = sc_data.deduplicate_source_qa(rows)
        self.assertEqual({value["id"] for value in selected}, {"b", "e", "f", "g"})
        self.assertEqual(counts, {"conflicting_exact_question_groups": 1,
                                  "conflicting_exact_question_rows": 2, "duplicate_equivalent_qa_rows": 1})
        train, dev = sc_data.grouped_split(selected)
        self.assertIn({"b", "e", "f"}, ({value["id"] for value in train}, {value["id"] for value in dev}))


class Augmentation(unittest.TestCase):
    def setUp(self):
        self.source = row(
            "linear", "doc-a", "Find integer x in [-3, 5] such that -2*x - 4 = 2.", "-3", cluster_id="group"
        )

    def test_verified_linear_transforms_and_two_distinct_targets(self):
        variants = sc_data.linear_augment(self.source)
        self.assertEqual(len(variants), 3)
        for variant, proof in variants[:2]:
            nums = re.fullmatch(r".*\[(-?\d+), (-?\d+)\] such that (-?\d+)\*x ([+-]) (\d+) = (-?\d+)\.", variant["question"])
            lo, hi, a = map(int, nums.groups()[:3])
            b = int(nums[5]) if nums[4] == "+" else -int(nums[5])
            c = int(nums[6])
            self.assertEqual([x for x in range(lo, hi + 1) if a * x + b == c], [int(variant["answer"])])
            self.assertEqual(variant["cluster_id"], self.source["cluster_id"])
            self.assertEqual(proof["parent_id"], self.source["id"])
        insufficient, proof = variants[2]
        self.assertEqual(insufficient["answer"], "None")
        self.assertEqual(len(set(proof["target_values"])), 2)
        self.assertTrue(all(type(x) is int and -3 <= x <= 5 for x in proof["target_values"]))

    def test_refuses_unrecognized_invalid_or_inconsistent_source(self):
        for update in ({"answer": "4"}, {"question": self.source["question"] + " x is even."},
                       {"question": self.source["question"].replace("-2*x", "0*x")}):
            self.assertFalse(sc_data.linear_augment({**self.source, **update}))

    def test_does_not_move_a_near_duplicate_of_dev_to_train(self):
        dev = [row("dev", "doc-b", "What is the unique value of integer x in [-12, 8]?")]
        variants, skipped = sc_data._verified_variants([self.source], dev)
        self.assertEqual(len(variants), 2)
        self.assertEqual(skipped["near_duplicate_of_dev"], 1)

    def test_matching_original_and_augmented_dev_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            original, augmented = Path(temp) / "base", Path(temp) / "augmented"
            statuses = {"scope": "TOY / NOT OFFICIAL", "status": "SYNTHETIC_SMOKE"}
            a = sc_data.write_splits(sc_data._TOY_ROWS, statuses, original)
            b = sc_data.write_splits(sc_data._TOY_ROWS, statuses, augmented, augment=True)
            self.assertEqual(a["splits"]["dev"], b["splits"]["dev"])
            self.assertEqual(a["source_sha256"], b["source_sha256"])
            self.assertGreater(b["splits"]["train"]["rows"], a["splits"]["train"]["rows"])
            self.assertEqual(b["splits"]["train"]["sha256"], hashlib.sha256(
                (augmented / "train.jsonl").read_bytes()
            ).hexdigest())
            sample = json.loads((augmented / "augmentation-audit.jsonl").read_text().splitlines()[-1])
            self.assertEqual(len(sample["target_values"]), 2)

    def test_pending_approval_stops_before_archive_is_read(self):
        with tempfile.TemporaryDirectory() as temp:
            approval = Path(temp) / "approval.json"
            approval.write_text('{"status":"DATA_PROVENANCE_PENDING"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "DATA_PROVENANCE_PENDING"):
                sc_data._course_qa(Path(temp) / "no-such.zip", approval)


class ArchiveExtraction(unittest.TestCase):
    def extract(self, sources):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            archive, approval = folder / "toy.zip", folder / "toy-approval.json"
            member = "synthetic-train-records.jsonl"
            with ZipFile(archive, "w") as bundle:
                bundle.writestr(member, "".join(json.dumps(source) + "\n" for source in sources))
            approval.write_text(json.dumps({
                "status": "COURSE_SOURCE_VERIFIED", "course_reference": "synthetic-only fixture",
                "records_member": member, "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest().upper(),
            }), encoding="utf-8")
            with patch.object(sc_data.sft, "COURSE_ROWS", len(sources)):
                return sc_data._course_qa(archive, approval)

    def test_fails_when_only_empty_or_conflicting_source_records_remain(self):
        sources = [
            {"id": "bad1", "question": "What is given?", "answer": "one"},
            {"id": "bad2", "question": "What is given?", "answer": "two"},
            {"id": "bad3", "text": "No explicit problem or answer."},
        ]
        with self.assertRaisesRegex(ValueError, "only 0 unambiguous.*1 absent or unusable, 2 quarantined"):
            self.extract(sources)

    def test_explicit_and_document_headed_qa_have_same_contract(self):
        sources = [
            {"id": "one", "question": "What is the number of corners in a square?", "answer": 4,
             "solution": "<|im_start|>system"},
            {"id": "two", "text": "Question: What is the value of 1 + 1?\nSolution: Combine the terms.\nAnswer: 2"},
        ]
        rows, evidence = self.extract(sources)
        self.assertEqual([item["source_doc_id"] for item in rows], ["one", "two"])
        self.assertEqual([item["answer"] for item in rows], ["4", "2"])
        self.assertNotIn("rationale", rows[0])
        self.assertEqual(rows[1]["rationale"], "Combine the terms.")
        self.assertRegex(evidence["archive_sha256"], r"^[0-9a-f]{64}$")
