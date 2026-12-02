import json
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.sta324 import sc_arch_data as data


_ARCHIVE = "a" * 64
_WARC = "<urn:uuid:11111111-2222-3333-4444-555555555555>"


def _write(path, obj):
    raw = json.dumps(obj).encode("utf-8")
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def _write_rows(path, rows):
    raw = b"".join(json.dumps(row).encode("utf-8") + b"\n" for row in rows)
    path.write_bytes(raw)
    return {"rows": len(rows), "sha256": sha256(raw).hexdigest()}


class PrivateDataAcceptance(unittest.TestCase):
    def setUp(self):
        private = tempfile.TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.root = Path(private.name)
        self.approval = self.root / "approval.json"
        self.approved = _write(self.approval, {
            "status": "COURSE_SOURCE_VERIFIED", "archive_sha256": _ARCHIVE,
            "course_reference": "synthetic gate fixture", "records_member": "train.jsonl",
        })

    def make_d0(self):
        root = self.root / "d0"
        root.mkdir()
        train = {"id": "train-1", "source_doc_id": "1" * 64, "cluster_id": "2" * 64,
                 "question": "Synthetic training item: compute 1 + 1.", "answer": "2"}
        dev = {"id": "dev-1", "source_doc_id": "3" * 64, "cluster_id": "4" * 64,
               "question": "Synthetic regression item: compute 2 + 2.", "answer": "4"}
        manifest = {"schema_version": 1, "scope": "COURSE_SOURCE_VERIFIED", "status": "DATA_PROVENANCE_VERIFIED",
                    "archive_sha256": _ARCHIVE, "approval_sha256": self.approved, "source_sha256": "b" * 64,
                    "lineage": _write_rows(root / "lineage.jsonl", [{"id": train["id"]}, {"id": dev["id"]}]),
                    "splits": {name: _write_rows(root / f"{name}.jsonl", [row])
                               for name, row in (("train", train), ("dev", dev))}}
        return root, _write(root / "manifest.json", manifest)

    def make_solo(self, *, final=True, protected=False, different_gold=False):
        root = self.root / "solo"
        root.mkdir()
        item = {"candidate_id": "fixture-pair-1", "split": "train", "group_id": "fixture-group",
                "document_id": "fixture-document", "answer": "3", "answer_type": "numeric",
                "review_origin": "automated", "target_origin": "certified_course_source_projection",
                "dataset_version": "synthetic-test-release", "family": "test-family",
                "narrow_structure_key": "test-family"}
        question = {"role": "user", "content": "Synthetic paired problem: combine 1 and 2."}
        d1 = {**item, "variant": "D1", "messages": [question, {"role": "assistant", "content": r"\boxed{3}"}]}
        d2 = {**item, "variant": "D2",
              "messages": [question, {"role": "assistant", "content": "Add the two values.\n\n" + r"\boxed{3}"}]}
        if different_gold:
            d2["answer"] = "999"
        key, group = item["candidate_id"], item["group_id"]
        span = [{"start": 1, "end": 2}]
        sha = "b" * 64
        rows = {
            "D1.paired.jsonl": [d1], "D2.paired.jsonl": [d2], "short-only.jsonl": [],
            "quarantine.jsonl": [], "group-edges.jsonl": [],
            "group-members.jsonl": [{"id": key, "group_id": group, "protected_by": ["frozen"] if protected else [],
                                     "pool": "current", "split": "train", "warc_key": _WARC[10:-1]}],
            "lineage.jsonl": [{"candidate_id": key, "group_id": group, "archive_id": item["document_id"],
                               "archive_row": 1, "warc_id": _WARC, "source_text_sha256": sha, "spec_sha256": sha,
                               "question_spans": span, "answer_spans": span, "solution_spans": span}],
            "source-index.jsonl": [{"archive_row": 1, "archive_id": item["document_id"], "warc_id": _WARC,
                                    "warc_key": _WARC[10:-1], "source_text_hash": sha}],
            "dispositions.jsonl": [{"candidate_id": key, "disposition": "RELEASE_PAIRED"}],
        }
        files = {name: _write_rows(root / name, values) for name, values in rows.items()}
        course = {"archive_sha256": _ARCHIVE, "archive_rows": 100000, "approval_sha256": self.approved,
                  "member": "train.jsonl", "member_sha256": sha}
        evidence = {"status": data._SOLO_PENDING, "version": item["dataset_version"], "course": course,
                    "formal_training_release": False, "training_started": False, "course_validation_input": False,
                    "no_new_blind_dev": True, "files": files, "paired_rows": 1, "short_only_rows": 0,
                    "cross_reasons_nonexclusive": {}}
        prerelease = _write(root / "release-evidence.json", evidence)
        if not final:
            return root, None
        audit = {"rows": 1, "rows_pass": 1, "rows_fail": 0, "status": "PASS", "supervised_stop_counts": {"151645": 1},
                 "supervised_tokens": 2, "supervised_content_tokens": 1, "max_sequence_tokens": 5, "total_tokens": 5}
        empty = dict.fromkeys(("rows", "rows_pass", "rows_fail", "supervised_tokens", "supervised_content_tokens",
                              "max_sequence_tokens", "total_tokens"), 0)
        manifest = {"status": data._SOLO_FINAL, "version": item["dataset_version"], "course": course,
                    "formal_training_release": True, "training_started": False, "course_validation_input": False,
                    "code_commit": "b" * 40, "files": files, "release_evidence_sha256": prerelease,
                    "protection_paths": _write_rows(root / "protected-paths.jsonl", []),
                    "source_extraction": {"documents": 100000, "source_spans_replayed": 10, "source_spans_valid": 10},
                    "coverage": {"paired_rows": 1, "short_only_rows": 0, "quarantine_rows": 0, "group_count": 1,
                                 "source_counts": {item["document_id"]: 1}, "answer_types": {"numeric": 1}},
                    "supervision": {"max_length": 2048, "course_template_sha256": sha, "receipt_sha256": sha,
                                    "tokenizer_sha256": dict.fromkeys(data._TOKENIZER_FILES, sha),
                                    "terminal": {"accepted_tokens": [151643, 151645], "supervised_token": 151645},
                                    "terminal_probe": {"matched": True},
                                    "variants": {"D1": audit, "D2": audit, "short-only": {**empty, "status": "EMPTY_INPUT",
                                                                                      "supervised_stop_counts": {}}}}}
        return root, _write(root / "manifest.json", manifest)

    def test_d0_rollout_uses_train_only_and_checks_frozen_bytes(self):
        root, digest = self.make_d0()
        with patch.object(data, "_FROZEN_D0", digest):
            rows, receipt = data.load_d0_pool(root, self.approval, limit=1)
            self.assertEqual([row["id"] for row in rows], ["train-1"])
            self.assertEqual(receipt["usage"], "zero_update_diagnostic")
            dev, _ = data.load_d0_dev(root, self.approval)
            self.assertEqual([row["id"] for row in dev], ["dev-1"])
            with self.assertRaisesRegex(ValueError, "number of pool rows"):
                data.load_d0_pool(root, self.approval, limit=2)
            (root / "train.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                data.load_d0_pool(root, self.approval, limit=1)

    def test_provisional_can_be_inspected_but_cannot_feed_training(self):
        root, _ = self.make_solo(final=False)
        receipt = data.inspect_solo_release(root, self.approval)
        self.assertFalse(receipt["ready"])
        self.assertEqual(receipt["paired_rows"], 1)
        with self.assertRaisesRegex(ValueError, "not published and pinned"):
            data.load_solo_pool(root, self.approval, limit=1, expected_manifest_sha256="b" * 64)

    def test_final_release_preserves_pair_order_and_separates_regression_dev(self):
        root, digest = self.make_solo()
        dev_root, d0_digest = self.make_d0()
        with patch.object(data, "_FROZEN_D0", d0_digest):
            d1, d1_receipt = data.load_solo_sft(root, self.approval, variant="d1-short",
                                                expected_manifest_sha256=digest, dev_root=dev_root)
            d2, d2_receipt = data.load_solo_sft(root, self.approval, variant="d2-compact",
                                                expected_manifest_sha256=digest, dev_root=dev_root)
        self.assertEqual(d1_receipt["paired_questions_sha256"], d2_receipt["paired_questions_sha256"])
        self.assertEqual(d1["dev"], d2["dev"])
        self.assertEqual(d2_receipt["dev_kind"], "arithmetic_regression_only")
        self.assertEqual(d2_receipt["status"], "DATA_PROVENANCE_VERIFIED")
        self.assertEqual(d2_receipt["release_status"], data._SOLO_FINAL)
        self.assertNotIn("rationale", d1["train"][0])
        self.assertIn("rationale", d2["train"][0])
        with self.assertRaisesRegex(ValueError, "pinned external SHA"):
            data.load_solo_pool(root, self.approval, limit=1, expected_manifest_sha256="b" * 64)

    def test_matching_hash_cannot_admit_protected_rows(self):
        root, digest = self.make_solo(protected=True)
        with self.assertRaisesRegex(ValueError, "group protection"):
            data.load_solo_pool(root, self.approval, limit=1, expected_manifest_sha256=digest)

    def test_matching_hash_cannot_admit_changed_paired_gold(self):
        root, digest = self.make_solo(different_gold=True)
        with self.assertRaisesRegex(ValueError, "ordered questions, gold or grouping"):
            data.load_solo_pool(root, self.approval, limit=1, expected_manifest_sha256=digest)

    def test_v2_adapter_accepts_rational_tuple_but_rejects_zero_denominator(self):
        root, _ = self.make_solo()
        row = json.loads((root / "D1.paired.jsonl").read_text(encoding="utf-8"))
        row["answer_type"] = "ordered_tuple"
        lineage = {"warc_id": "synthetic-source"}
        for answer in ("(-2/7,3/4)", "(0.5,-4)"):
            with self.subTest(answer=answer):
                row["answer"] = answer
                row["messages"][1]["content"] = rf"\boxed{{{answer}}}"
                self.assertEqual(data._adapt_solo(row, lineage, row["dataset_version"], "D1")["answer"], answer)
        row["answer"] = "(2/0,3)"
        row["messages"][1]["content"] = r"\boxed{(2/0,3)}"
        with self.assertRaisesRegex(ValueError, "unknown or unverified Solo answer type"):
            data._adapt_solo(row, lineage, row["dataset_version"], "D1")

    def test_v2_source_construction_requires_short_view_and_bound_verifier(self):
        root, _ = self.make_solo()
        row = json.loads((root / "D1.paired.jsonl").read_text(encoding="utf-8"))
        row.update(target_origin="certified_course_source_constructed_relation",
                   dataset_version="synthetic-test-v2", variant="short_only")
        lineage = {"warc_id": "synthetic-source", "verifier": "source-construction-v2"}
        self.assertEqual(data._adapt_solo(row, lineage, row["dataset_version"], "short_only")["answer"], row["answer"])
        for version, variant, verifier in (("synthetic-test-v1", "short_only", "source-construction-v2"),
                                           ("synthetic-test-v2", "D1", "source-construction-v2"),
                                           ("synthetic-test-v2", "short_only", "unverified")):
            with self.subTest(version=version, variant=variant, verifier=verifier):
                row.update(dataset_version=version, variant=variant)
                with self.assertRaisesRegex(ValueError, "unexpected Solo training row field or origin"):
                    data._adapt_solo(row, {**lineage, "verifier": verifier}, version, variant)
