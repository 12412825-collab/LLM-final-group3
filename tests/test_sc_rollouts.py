import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import sc_rollouts
from sc_rollouts import raw_hash, review


class HumanReviewTest(unittest.TestCase):
    def test_continuation_passes_only_reviewed_training_text_and_preserves_dev(self):
        args = SimpleNamespace(run=Path("parent"), config=Path("config"), experiment="SC-RA",
                               collection=Path("collection"), decisions=Path("decisions"), output=Path("trial"))
        row = {"id": "p", "question": "toy", "answer": "4", "source_doc_id": "doc", "cluster_id": "cluster"}
        splits = {"train": [row], "dev": [{"id": "held-out"}]}
        prepared = {"splits": {"train": {"rows": 1, "sha256": "source"}, "dev": {"rows": 1, "sha256": "dev"}}}
        raw = "Two and two give four.\nFinal answer: 4"
        selected = [{"parent_id": "p", "completion": raw, "completion_sha256": raw_hash(raw)}]
        parent = {"candidate": {"method": "full", "learning_rate": 1e-5}, "model": {}}
        checked = ({"mode": "SC-RA", "training_run_sha256": "parent", "generated_tokens": 40}, selected, {"kept": 1})
        with patch.object(sc_rollouts, "verified_checkpoint", return_value=Path("checkpoint")), \
                patch.object(sc_rollouts, "sha", return_value="parent"), \
                patch.object(sc_rollouts, "load_config", return_value=({"candidates": {}}, {})), \
                patch.object(sc_rollouts, "read_object", return_value=parent), \
                patch.object(sc_rollouts, "reviewed_collection", return_value=checked), \
                patch.object(sc_rollouts, "run_candidate") as train:
            sc_rollouts.continue_sft(args, splits, prepared)
            actual = train.call_args.args[4]
            self.assertEqual(actual["train"][0]["completion"], raw)
            self.assertEqual(actual["train"][0]["answer"], "4")
            self.assertEqual(actual["dev"], splits["dev"])
            self.assertEqual(train.call_args.args[6]["continuation"]["all_attempt_tokens"], 40)
            args.experiment = "SC-RU"
            with self.assertRaisesRegex(ValueError, "sampling arm"):
                sc_rollouts.continue_sft(args, splits, prepared)

    def test_hash_bound_review_never_repairs_a_wrong_final(self):
        source = {"id": "test-item", "answer": "4", "cluster_id": "cluster", "source_doc_id": "doc"}
        correct = "Twice two gives four.\nFinal answer: 4"
        incorrect = "Choose seven.\nFinal answer: 7"
        attempts = [{"question_id": source["id"], "raw": {"completion": text, "tokens": 10, "finish_reason": "stop"}}
                    for text in [correct, correct, incorrect]]
        decisions = {(source["id"], raw_hash(text)): "addition" for text in [correct, incorrect]}
        kept, outcomes = review([source], attempts, decisions, 4)
        self.assertEqual([x["completion"] for x in kept], [correct])
        self.assertEqual(outcomes, {"kept": 1, "duplicate_reasoning": 1, "wrong_answer": 1})
        with self.assertRaisesRegex(ValueError, "unknown"):
            review([source], attempts, {(source["id"], raw_hash("edited output")): "other"}, 4)
