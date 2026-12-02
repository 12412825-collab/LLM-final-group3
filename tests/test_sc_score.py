import json
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.sta324.evaluation import ValidationRow
from src.sta324.generate_vllm import matches_config_digest, output_lengths, run
from src.sta324.sc_score import audit, diagnose


class SprintMetricsTest(unittest.TestCase):
    def test_windows_checkout_accepts_only_line_ending_difference(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_bytes(b'{"seed": 42}\r\n')
            self.assertTrue(matches_config_digest(path, hashlib.sha256(b'{"seed": 42}\n').hexdigest()))
            self.assertFalse(matches_config_digest(path, hashlib.sha256(b'{"seed": 43}\n').hexdigest()))

    def test_refusals_are_distinct_from_empty_or_unparseable_answers(self):
        rows = [ValidationRow("toy", x, "toy") for x in ["0.5", "None", "2", "3", "7", "8"]]
        result = diagnose(rows, ["1/2", "None", "Insufficient information", None, "<think>unfinished", "9"])
        self.assertEqual(result["overall"]["correct"], 2)
        self.assertEqual(result["overall"]["incorrect_answer"], 2)
        self.assertEqual(result["overall"]["generation_failure"], 1)
        self.assertEqual(result["overall"]["extraction_failure"], 1)
        self.assertEqual(result["false_refusal_rate"], 1 / 5)
        self.assertEqual(result["generation_failure_rate"], 1 / 6)

    def test_nearest_rank_token_quantiles_include_zero_length_candidates(self):
        self.assertEqual(output_lengths(range(20)),
                         {"count": 20, "total": 190, "p50": 9, "p95": 18, "max": 19})
        self.assertIsNone(output_lengths([])["p50"])

    def test_candidate_and_base_share_tokenizer_decoding_and_validation(self):
        config = Path(__file__).resolve().parents[1] / "config/benchmark.example.json"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, candidate = root / "Qwen3-0.6B-Base", root / "toy-candidate"
            for path in (base, candidate):
                path.mkdir()
                (path / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
                (path / "model.safetensors").write_bytes(path.name.encode())
            (base / "generation_config.json").write_text('{"eos_token_id":3}', encoding="utf-8")
            template = root / "template.jinja"
            template.write_text("synthetic template", encoding="utf-8")
            validation = root / "val.jsonl"
            row = {"question": "toy", "answer": "4", "perturbation_type": "test"}
            validation.write_text((json.dumps(row) + "\n") * 1000, encoding="utf-8")
            env = {"STA324_MODEL_DIR": str(base), "STA324_CHAT_TEMPLATE": str(template),
                   "STA324_VALIDATION_JSONL": str(validation)}
            tokenizer = Mock(eos_token_id=3, unk_token_id=4)
            tokenizer.convert_tokens_to_ids.return_value = 5
            tokenizer.encode.return_value = [1, 2]
            tokenizer_class = Mock()
            tokenizer_class.from_pretrained.return_value = tokenizer
            cuda = Mock()
            cuda.get_device_name.return_value = "mock"
            engine_class = Mock()
            reply = SimpleNamespace(outputs=[SimpleNamespace(finish_reason="length", text="4", token_ids=[2])])
            engine_class.return_value.generate.side_effect = lambda prompts, *args, **kwargs: [reply] * len(prompts)
            mock_modules = {"vllm": SimpleNamespace(__version__="mock", LLM=engine_class, SamplingParams=Mock(
                                return_value=SimpleNamespace(temperature=0.0, ignore_eos=False, min_tokens=0, stop=[]))),
                            "torch": SimpleNamespace(__version__="mock", cuda=cuda),
                            "transformers": SimpleNamespace(__version__="mock", AutoTokenizer=tokenizer_class)}
            with patch.dict(os.environ, env), patch.dict(sys.modules, mock_modules):
                run(config, root / "base.jsonl")
                digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
                training = {"scope": "LOCAL_METRIC", "status": "PASS", "experiment_id": "SC-F-a",
                            "data": {"status": "DATA_PROVENANCE_VERIFIED"},
                            "model": {"base_id": "Qwen/Qwen3-0.6B-Base", "template_sha256": digest(template),
                                      "files": {"model.safetensors": digest(base / "model.safetensors")}},
                            "export": {"independent_process": True, "artifact_files": {
                                x.relative_to(root).as_posix(): digest(x) for x in candidate.iterdir()}}}
                (root / "run_manifest.json").write_text(json.dumps(training), encoding="utf-8")
                run(config, root / "candidate.jsonl", checkpoint=candidate, experiment_id="SC-F-a",
                    reference_manifest=root / "base.generation.json")
                result = audit(config, validation, root / "candidate.jsonl", root / "candidate.generation.json")
                self.assertEqual(result["length_truncations"], 1000)
                self.assertEqual(result["output_tokens"]["total"], 1000)
                self.assertEqual(result["overall"]["correct"], 1000)
                self.assertEqual(engine_class.call_args.kwargs["model"], str(candidate))
                self.assertEqual(engine_class.call_args.kwargs["tokenizer"], str(base))
                engine_class.return_value.generate.reset_mock()
                pilot, raw = root / "pilot.jsonl", root / "pilot.raw.jsonl"
                run(config, pilot, checkpoint=candidate, experiment_id="SC-F-a",
                    reference_manifest=root / "base.generation.json", audit_output=raw, pilot_first_eight=True)
                report = json.loads(pilot.with_suffix(".generation.json").read_text(encoding="utf-8"))
                rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(report["status"], "DIAGNOSTIC_PILOT_ONLY")
                self.assertEqual(report["rows"], 8)
                self.assertEqual(report["backend"]["max_model_len"], 9014)
                self.assertEqual(report["audit_output_sha256"], digest(raw))
                self.assertEqual([row["id"] for row in rows], list(range(8)))
                self.assertTrue(all(row["output_token_ids"] == [2] for row in rows))
                engine_class.return_value.generate.assert_called_once()
                template.write_text("different template", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "differs"):
                    run(config, root / "mismatch.jsonl", checkpoint=candidate, experiment_id="SC-F-b",
                        reference_manifest=root / "base.generation.json")
