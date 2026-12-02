import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from src.sta324 import sc_data


WARC = "urn:uuid:A3CC8452-7A29-4F87-B016-5D9F9AC83496"
OTHER_WARC = "urn:uuid:934CA80A-CC9E-4229-9466-868959DA4279"


class WarcDocumentIdentity(unittest.TestCase):
    def test_strict_warc_uuid_accepts_case_and_balanced_angle_wrappers(self):
        nested = " <" + WARC + "> "
        self.assertEqual(sc_data._warc_record_key(nested), WARC[9:].lower())
        self.assertEqual(sc_data.get_warc_id({"warc_id": WARC, "metadata": {"warc_id": nested}}), nested)
        self.assertEqual(sc_data.get_warc_id({"warc_id": WARC, "metadata": None}), WARC)
        for invalid in ("<" + WARC, WARC + ">", "<" + WARC + ">??", "", "archive-ordinal-123", 123):
            self.assertFalse(sc_data._warc_record_key(invalid))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            sc_data.get_warc_id({"warc_id": WARC, "metadata": {"warc_id": OTHER_WARC}})

    def test_nested_warc_stabilizes_records_without_using_warc_filename(self):
        records = [
            {"id": "chunk-a", "metadata": {"warc_id": "<" + WARC + ">"}, "question": "Compute x.", "answer": "4"},
            {"id": "chunk-b", "metadata": {"warc_id": WARC.lower()}, "question": "Find y.", "answer": "7"},
            {"id": "chunk-c", "metadata": {"warc_id": OTHER_WARC}, "question": "Solve z.", "answer": "10"},
            {"id": "chunk-unknown", "metadata": {"warc_id": "unverified"}, "question": "Find v.", "answer": "19"},
        ]
        for record in records:
            record["metadata"]["warc_filename"] = "same-many-records.warc.gz"
        observed = {}

        def capture_group(lookup):
            for ordinal, source in enumerate(records, 1):
                observed[ordinal] = lookup(source["id"], ordinal)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, approval = root / "synthetic.zip", root / "approval.json"
            member = "synthetic-train-records.jsonl"
            with ZipFile(archive, "w") as bundle:
                bundle.writestr(member, "".join(json.dumps(record) + "\n" for record in records))
            approval.write_text(json.dumps({
                "status": "COURSE_SOURCE_VERIFIED", "course_reference": "synthetic",
                "records_member": member, "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            }), encoding="utf-8")
            with patch.object(sc_data.sft, "COURSE_ROWS", len(records)):
                rows, evidence = sc_data._course_qa(archive, approval, group_document_aliases=True,
                                                   observe_document_groups=capture_group)
        self.assertEqual(rows[0]["source_doc_id"], rows[1]["source_doc_id"])
        self.assertNotEqual(rows[0]["source_doc_id"], rows[2]["source_doc_id"])
        self.assertNotEqual(rows[0]["source_doc_id"], rows[3]["source_doc_id"])
        self.assertFalse(evidence["raw_id_verified_as_original_document"])
        self.assertEqual(evidence["source_counts"]["stable_document_components"], 2)
        self.assertEqual(evidence["source_counts"]["explicit_qa_without_stable_document_identity"], 1)
        self.assertTrue(rows[3]["document_identity_unverified"])
        self.assertEqual(observed[1], (rows[0]["source_doc_id"], True))
        self.assertEqual(observed[4], (rows[3]["source_doc_id"], False))
