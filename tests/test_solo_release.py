"""Regressions for source identity, protected components, and ledger supersession."""

import copy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sta324_data.core import normalize_document
from sta324_release.release import sha_file, sha_text
from sta324_release.solo_release import cases_by_id, core_candidate, graph


class SoloReleaseTests(unittest.TestCase):
    def test_internal_document_id_is_bound_to_original_archive_id(self):
        raw = {"id": "synthetic-id", "text": "A complete synthetic problem.",
               "metadata": {"warc_id": "<urn:uuid:00000000-0000-4000-8000-000000000001>"}}
        document = normalize_document(raw, {})
        source = {"archive_id": raw["id"], "warc_id": raw["metadata"]["warc_id"],
                  "warc_key": "00000000-0000-4000-8000-000000000001",
                  "source_text_hash": sha_text(raw["text"]), "source_text": raw["text"]}
        case = {"candidate_id": "test-candidate", "document_id": document["document_id"],
                "source": document["source"], "source_original_text": raw["text"],
                "source_text_hash": source["source_text_hash"], "question": {"text": raw["text"]},
                "verification_spec": {"kind": "fixture"}}
        self.assertEqual(core_candidate(case, source)["id"], "test-candidate")
        case["source"]["archive_id"] = "different-id"
        with self.assertRaises(ValueError):
            core_candidate(case, source)

    def test_a_frozen_dev_edge_protects_transitive_structure_matches(self):
        old = {"id": "old", "pool": "old-pool", "split": "dev", "question": "Holdout question", "warc_key": "shared", "protected": True}
        first = {"id": "first", "live": True, "question": "An unrelated mathematical wording", "warc_key": "shared", "structure": "same-rule"}
        second = {"id": "second", "live": True, "question": "A distinct phrasing of the count", "warc_key": "other", "structure": "same-rule"}
        groups, edges, _ = graph([old, first, second])
        self.assertEqual(groups["second"]["protected_by"], ["old-pool/dev"])
        self.assertEqual({edge["kind"] for edge in edges}, {"same_warc", "fine_structure"})

    def test_only_hash_bound_same_source_reaudit_replaces_a_prior_disposition(self):
        base = {"candidate_id": "candidate", "disposition": "UNSUPPORTED",
                "source_text_hash": "doc-hash", "source": {"archive_id": "synthetic"}}
        with TemporaryDirectory() as work:
            old = Path(work) / "old.jsonl"
            new = Path(work) / "new.jsonl"
            old.write_text(json.dumps(base), encoding="utf-8")
            update = {**base, "disposition": "AUTO_VERIFIED", "supersedes_prior_disposition": "UNSUPPORTED",
                      "supersedes_ledger_sha256": sha_file(old)}
            new.write_text(json.dumps(update), encoding="utf-8")
            self.assertEqual(cases_by_id([old, new], allow_reaudit=True)["candidate"], update)
            other = copy.deepcopy(update)
            other["source"]["archive_id"] = "mismatched-id"
            new.write_text(json.dumps(other), encoding="utf-8")
            with self.assertRaises(ValueError):
                cases_by_id([old, new], allow_reaudit=True)


if __name__ == "__main__":
    unittest.main()
