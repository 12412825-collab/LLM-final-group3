from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sta324.generate import GenerationInputError, _write_predictions, generate_batches


class GenerationTests(unittest.TestCase):
    def test_template_input_suffix_and_finish_counts(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.side_effect = ["rendered A", "rendered B"]
        tokenizer.return_value.to.return_value = {"input_ids": SimpleNamespace(shape=(2, 3))}
        tokenizer.batch_decode.return_value = ["answer A", "answer B"]
        model = Mock(device="stub device", config=SimpleNamespace(max_position_embeddings=16))
        model.generate.return_value = MagicMock()
        suffix = model.generate.return_value.__getitem__.return_value
        suffix.tolist.return_value = [[7, 2], [7, 8]]
        settings = SimpleNamespace(eos_token_id=[2], max_new_tokens=2)
        rows = [SimpleNamespace(question="toy A", answer="reference A"),
                SimpleNamespace(question="toy B", answer="reference B")]
        counts = Counter()

        records = list(generate_batches(rows, "toy template", tokenizer, model, settings, 4, counts))

        self.assertEqual(records, [{"row": 0, "completion": "answer A"}, {"row": 1, "completion": "answer B"}])
        self.assertEqual(counts, {"stop_token": 1, "length": 1})
        tokenizer.apply_chat_template.assert_any_call(
            [{"role": "user", "content": "toy A"}], chat_template="toy template",
            tokenize=False, add_generation_prompt=True,
        )
        tokenizer.assert_called_once_with(["rendered A", "rendered B"], padding=True,
                                          add_special_tokens=False, return_tensors="pt")
        model.generate.return_value.__getitem__.assert_called_once_with((slice(None), slice(3, None)))
        self.assertEqual(model.generate.call_count, 1)

    def test_context_overflow_prevents_generation(self):
        tokenizer = Mock()
        tokenizer.return_value.to.return_value = {"input_ids": SimpleNamespace(shape=(1, 12))}
        model = Mock(config=SimpleNamespace(max_position_embeddings=15))
        rows = [SimpleNamespace(question="synthetic question")]
        settings = SimpleNamespace(eos_token_id=[2], max_new_tokens=4)
        with self.assertRaisesRegex(GenerationInputError, "exceed"):
            list(generate_batches(rows, "toy template", tokenizer, model, settings, 4, Counter()))
        model.generate.assert_not_called()

    def test_failing_run_leaves_no_partial_or_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            output = parent / "predictions.jsonl"
            row = {"row": 0, "completion": "synthetic"}

            def interrupted():
                yield row
                raise RuntimeError("synthetic interruption")

            with self.assertRaises(RuntimeError):
                _write_predictions(output, interrupted())
            self.assertEqual(list(parent.iterdir()), [])
            _write_predictions(output, [row])
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), row)
            with self.assertRaises(GenerationInputError):
                _write_predictions(output, [])
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), row)
