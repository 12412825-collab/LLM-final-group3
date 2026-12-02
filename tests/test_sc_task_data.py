import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from src.sta324 import sc_data, sc_task_data as task


class TaskData(unittest.TestCase):
    def test_selected_cot_contains_only_valid_existing_numeric_steps(self):
        source = {**task._TOY_RELATIONAL[0], "cluster_id": "cluster"}
        valid = task.assess(source)
        self.assertTrue(valid["d0"] and valid["d1"])
        self.assertEqual(valid["compact"], "(24 - 4) / 2 = 10\n10 + 4 = 14")
        for bad in (
            "24 / 2 = 10\n10 + 4 = 14",
            "10 + 4 = 14",
            "13 + 1 = 14",
            "abs(-14) = 14",
            "Final answer: 16",
            r"\boxed{14} \boxed{16}",
            "(24 - 4) / 2 = 10\n10 + 4 = 14\n14 = 14",
            "24 - 4 = 20\n24 / 2 = 12\n12 + 2 = 14",
        ):
            with self.subTest(bad=bad):
                self.assertFalse(task.assess({**source, "rationale": bad})["compact"])

    def test_task_filter_and_unsupported_rejection_label(self):
        advanced = {"question": "Find the derivative rate each of 2 samples has after 4 minutes.", "answer": "8"}
        answer_only_none = {"question": "What is the number of books?", "answer": r"\boxed{None}",
                            "rationale": "Final answer: None"}
        self.assertFalse(task.assess(advanced)["d0"])
        self.assertTrue(task.assess(advanced, {"verdict": "verified"})["d0"])
        self.assertFalse(task.assess(advanced)["d1"])
        self.assertEqual(task.assess(answer_only_none)["confidence"], "unverified_none")

    def test_self_agreement_does_not_verify_generic_or_ambiguous_source_answers(self):
        unknown = {"question": "Calculate how many items Jules has left after giving away 4 of 13 toys.",
                   "answer": "72", "rationale": "Final answer: 72"}
        self.assertFalse(task.assess(unknown)["d0"])
        self.assertFalse(task.assess(unknown)["d1"])
        original = {**task._TOY_RELATIONAL[0], "cluster_id": "cluster"}
        malformed = {**original, "answer": r"I cannot decide: \boxed{7} or \boxed{14}"}
        self.assertFalse(task.assess(malformed)["d0"])
        self.assertFalse(task.relational_augment(malformed))
        clean = {**original, "answer": "Final answer: 14.0"}
        self.assertTrue(task.assess(clean)["d0"])
        self.assertEqual(task._direct(clean)["answer"], "14")
        self.assertFalse(task.assess({**clean, "document_identity_unverified": True})["d0"])

    def test_relational_transform_solves_both_designated_targets(self):
        for source in task._TOY_RELATIONAL[:2]:
            with self.subTest(id=source["id"]):
                source = {**source, "cluster_id": "sibling"}
                generated = task.relational_augment(source)
                self.assertEqual(len(generated), 3)
                numeric, structure, cannot_answer = [item[0] for item in generated]
                self.assertEqual(int(numeric["answer"]), int(source["answer"]) + 1)
                self.assertEqual(structure["answer"], source["answer"])
                self.assertEqual(cannot_answer["answer"], "None")
                names, _, difference, _, index, _ = task._relationship(source["question"])
                witnesses = generated[-1][1]["witnesses"]
                self.assertEqual(len({record["target"] for record in witnesses}), 2)
                for witness in witnesses:
                    self.assertGreaterEqual(min(witness[names[0]], witness[names[1]]), 0)
                    self.assertEqual(witness[names[0]] - witness[names[1]], difference)
                    self.assertEqual(witness["target"], witness[names[index]])
                self.assertTrue(all(item[0]["cluster_id"] == source["cluster_id"] for item in generated))
        invalid = {**task._TOY_RELATIONAL[0], "question": task._TOY_RELATIONAL[0]["question"].replace("24", "25")}
        self.assertEqual(task.relational_augment(invalid), [])

    def test_arms_use_identical_dev_and_exact_compact_pairing(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "prepared"
            records = [*sc_data._TOY_ROWS, *task._TOY_RELATIONAL]
            audit = task.DocumentAudit()
            for position, row in enumerate(records, 1):
                audit.observe(position, row, (row["question"], row["answer"], row.get("rationale", "")))
            receipt = task.prepare(records, {"scope": "TOY / NOT OFFICIAL"}, audit.summary(), output, augment=True,
                                   reviews=task.toy_reviews(records))
            self.assertEqual(receipt["documents"]["records"], 9)
            self.assertEqual(receipt["grouped_qa"]["rows_in_multirow_components"], 2)
            self.assertEqual(receipt["confidence"]["inconsistent_word_problem"], 1)
            self.assertEqual({name: item["train_rows"] for name, item in receipt["arms"].items()},
                             {"d0": 6, "d1": 4, "d1-paired": 2, "compact-cot": 2, "sc-a": 16})
            all_devs = [(output / name / "dev.jsonl").read_bytes() for name in receipt["arms"]]
            self.assertEqual(len(set(all_devs)), 1)
            left = [json.loads(line) for line in (output / "d1-paired" / "train.jsonl").read_text().splitlines()]
            right = [json.loads(line) for line in (output / "compact-cot" / "train.jsonl").read_text().splitlines()]
            self.assertEqual(left, [task._direct(row) for row in right])
            self.assertTrue(all("rationale" in row for row in right))
            aug = [json.loads(line) for line in (output / "sc-a" / "train.jsonl").read_text().splitlines()]
            self.assertTrue(all("rationale" not in row for row in aug))
            self.assertEqual(sum(row["answer"] == "None" for row in aug), 4)

    def test_unusable_source_emits_audit_and_no_training_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "audit-only"
            audit = task.prepare([], {"scope": "TOY / NOT OFFICIAL"}, {"records": 2}, out, augment=True)
            self.assertEqual(audit["split_blocker"], "fewer_than_two_extracted_QA")
            self.assertTrue((out / "quality-audit.json").is_file())
            self.assertFalse(list(out.glob("*/manifest.json")))

    def test_course_gate_precedes_read_and_document_union_crosses_source_aliases(self):
        questions = [
            {"id": "chunk-a", "metadata": {"document_id": "doc-primary", "url": "https://example.invalid/page?utm_source=a"},
             "question": "Compute the area of a triangle of height six and base ten?", "answer": "30"},
            {"id": "chunk-b", "metadata": {"document_id": "alias", "url": "https://EXAMPLE.invalid:443/page#page3"},
             "question": "Which positive integers are divisors of nine?", "answer": "3"},
            {"id": "chunk-c", "metadata": {"document_id": "alias"},
             "question": "Calculate how many separate boxes fit in four crates.", "answer": "12"},
            {"id": "only-raw-id", "question": "Find integer x in [0, 8] such that 2*x + 3 = 9.", "answer": "3"},
        ]
        observed = []
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive, approval = root / "course-placeholder.zip", root / "approval.json"
            approval.write_text('{"status":"DATA_PROVENANCE_PENDING"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "DATA_PROVENANCE_PENDING"):
                sc_data._course_qa(archive, approval, observe_source=lambda *args: observed.append(args),
                                   group_document_aliases=True)
            self.assertEqual(observed, [])
            member = "synthetic-train-records.jsonl"
            with ZipFile(archive, "w") as bundle:
                bundle.writestr(member, "".join(json.dumps(source) + "\n" for source in questions))
            approval_data = {
                "status": "COURSE_SOURCE_VERIFIED", "course_reference": "synthetic fixture only",
                "records_member": member, "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            }
            approval.write_text(json.dumps(approval_data), encoding="utf-8")
            with patch.object(sc_data.sft, "COURSE_ROWS", len(questions)):
                rows, evidence = sc_data._course_qa(archive, approval, group_document_aliases=True)
                approval.write_text(json.dumps({**approval_data, "document_id_field": "id"}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "schema needs explicit evidence"):
                    sc_data._course_qa(archive, approval, group_document_aliases=True)
                approval.write_text(json.dumps({**approval_data, "document_id_field": "id",
                                                "document_id_evidence": "Toy schema defines each raw ID as an original document."}),
                                    encoding="utf-8")
                raw_id_rows, raw_id_evidence = sc_data._course_qa(archive, approval, group_document_aliases=True)
        self.assertEqual(len({rows[i]["source_doc_id"] for i in range(3)}), 1)
        self.assertRegex(rows[0]["source_doc_id"], r"^[0-9a-f]{64}$")
        self.assertTrue(rows[3]["document_identity_unverified"])
        self.assertEqual(evidence["source_counts"]["explicit_qa_without_stable_document_identity"], 1)
        self.assertNotIn("document_identity_unverified", raw_id_rows[3])
        self.assertTrue(raw_id_evidence["raw_id_verified_as_original_document"])
        self.assertEqual(len({raw_id_rows[i]["source_doc_id"] for i in range(3)}), 1)
        train, dev = sc_data.grouped_split(rows)
        self.assertIn({"source-1", "source-2", "source-3"}, ({x["id"] for x in train}, {x["id"] for x in dev}))

    def test_review_is_pinned_to_source_content(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            input_path = root / "approval.jsonl"
            records = [*sc_data._TOY_ROWS, *task._TOY_RELATIONAL]
            row = records[2]
            qa_hash = task._qa_identity(row)
            input_path.write_text(json.dumps({"qa_sha256": qa_hash, "verdict": "verified",
                                              "evidence": "Half of 6*10 is 30."}) + "\n")
            reviews, digest = task.read_reviews(input_path)
            self.assertEqual(digest, hashlib.sha256(input_path.read_bytes()).hexdigest())
            self.assertTrue(task.assess(row, reviews[qa_hash])["d0"])
            records[2] = {**row, "answer": "31"}
            with self.assertRaisesRegex(ValueError, "absent from this source version"):
                task.prepare(records, {}, {}, root / "bad", reviews=reviews)
