"""Regression coverage for SFT supervision and stop diagnostics."""
import importlib.util
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
from unittest import mock


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
_SPEC = importlib.util.spec_from_file_location("sc_train_arch", REPO / "scripts" / "sc_train.py")
runner = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = runner
_SPEC.loader.exec_module(runner)

from sta324.sc_sft_diagnostics import (ANSWER, DOCUMENT_END, MASK, REASONING, TURN_END, LossAudit,
                                      first_box_close, isolated_probe_mode, parameter_delta, probe_stops,
                                      shifted_objective, snapshot_parameters, trajectory_metrics)


class CharacterTokenizer:
    is_fast = True
    pad_token_id = 0
    unk_token_id = 1
    eos_token_id = 2
    stops = {"<|im_end|>": 2, "<|endoftext|>": 3}

    def apply_chat_template(self, messages, *, chat_template, tokenize, add_generation_prompt):
        question = messages[0]["content"]
        user = f"Question:\n{question}\n"
        if len(messages) == 1:
            return user + ("Answer:\n" if add_generation_prompt else "")
        return user + "Answer:\n" + messages[-1]["content"] + "<|im_end|>\n"

    def convert_tokens_to_ids(self, literal):
        return self.stops.get(literal, self.unk_token_id)

    def convert_ids_to_tokens(self, value):
        return {part: literal for literal, part in self.stops.items()}.get(value, "<unknown>")

    def __call__(self, value, *, add_special_tokens, return_offsets_mapping=False):
        pieces = []
        offsets = []
        offset = 0
        while offset < len(value):
            marker = next((token for token in self.stops if value.startswith(token, offset)), None)
            width = len(marker) if marker is not None else 1
            pieces.append(self.stops[marker] if marker is not None else ord(value[offset]) + 4)
            offsets.append((offset, offset + width))
            offset += width
        return {"input_ids": pieces, **({"offset_mapping": offsets} if return_offsets_mapping else {})}

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces=False):
        parts = {part: literal for literal, part in self.stops.items()}
        return "".join(("" if skip_special_tokens else parts[token]) if token in parts else chr(token - 4)
                       for token in ids)


class ArchitectureSftTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer()
        self.row = {"id": "test-q", "question": "Three plus four?", "answer": "7", "rationale": "3 + 4 = 7."}

    def test_dual_stop_does_not_change_any_inputs_or_labels(self):
        original = runner.encode_row(self.row, self.tokenizer, "")
        dual = runner.encode_row(self.row, self.tokenizer, "", "dual-stop")
        position = original.target_kinds.index(TURN_END)
        self.assertEqual(original, dual)
        self.assertEqual(dual.labels[position], 2)
        self.assertEqual(dual.labels[position + 1], -100)
        self.assertNotIn(DOCUMENT_END, dual.target_kinds)
        self.assertIn(REASONING, original.target_kinds)
        self.assertIn(ANSWER, original.target_kinds)
        self.assertTrue(all(kind == MASK for kind in dual.target_kinds[:len(dual.prompt_ids)]))

    def test_short_preserves_ids_and_frozen_dev(self):
        splits = {"train": [self.row], "dev": [{"id": "same-dev"}]}
        short, counts = runner.select_answer_style(splits, "short")
        self.assertEqual(counts, {"short": 1})
        self.assertNotIn("rationale", short["train"][0])
        self.assertEqual(short["train"][0]["id"], self.row["id"])
        self.assertIs(short["dev"], splits["dev"])
        self.assertIn("rationale", splits["train"][0])
        with self.assertRaisesRegex(ValueError, "both verified styles"):
            runner.select_answer_style(splits, "mix")
        with self.assertRaisesRegex(ValueError, "a verified rationale"):
            runner.select_answer_style(short, "cot")

    def test_dual_stop_does_not_modify_selected_raw_continuation(self):
        row = {**self.row, "completion": r"\boxed{5}"}
        with self.assertRaisesRegex(ValueError, "cannot use modified stop targets"):
            runner.encode_row(row, self.tokenizer, "", "dual-stop")

    def test_first_box_handles_nested_rational_answer(self):
        self.assertEqual(first_box_close(r"X \boxed{\frac{2}{3}} tail"), len(r"X \boxed{\frac{2}{3}}"))
        self.assertIsNone(first_box_close(r"\boxed{4"))

    def test_solo_provenance_requires_verified_release_and_actual_matching_tokenizer(self):
        names = ("config.json", "generation_config.json", "merges.txt", "tokenizer.json",
                 "tokenizer_config.json", "vocab.json")
        files = {name: "a" * 64 for name in names}
        data = {"status": "DATA_PROVENANCE_VERIFIED", "release_status": "AUDITED_DATA_ONLY_TRAIN_VIEWS",
                "ready": True, "scope": "COURSE_SOURCE_VERIFIED", "usage": "training", "variant": "d2-compact",
                "archive_sha256": "b" * 64, "prepared_manifest_sha256": "c" * 64,
                "tokenizer_sha256": files, "course_template_sha256": "d" * 64}
        model = {"files": {**files}, "template_sha256": "d" * 64}
        released = runner.solo_release_binding(data, model, "cot", plan_only=False)
        self.assertEqual(released["status"], "DATA_PROVENANCE_VERIFIED")
        self.assertEqual(released["release_status"], "AUDITED_DATA_ONLY_TRAIN_VIEWS")
        with self.assertRaisesRegex(ValueError, "preserve the published"):
            runner.solo_release_binding(data, model, "short", plan_only=False)
        model["files"]["tokenizer_config.json"] = "e" * 64
        plan = runner.solo_release_binding(data, model, "cot", plan_only=True)
        self.assertEqual(plan["status"], "AUDITED_DATA_ONLY_TRAIN_VIEWS")
        self.assertEqual(plan["release_tokenizer_mismatch_files"], ["tokenizer_config.json"])
        with self.assertRaisesRegex(ValueError, "exact release tokenizer"):
            runner.solo_release_binding(data, model, "cot", plan_only=False)

    def test_source_pack_identity_is_available_without_git(self):
        expected = {"commit": "a" * 40, "branch": "reviewed", "dirty": False}
        source = SimpleNamespace(archive_identity=lambda path: expected if path == runner.REPO else None)
        with mock.patch.object(runner.subprocess, "run", side_effect=FileNotFoundError), \
             mock.patch.dict(sys.modules, {"sta324.sc_source": source}):
            self.assertEqual(runner.git_identity(), expected)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for tensor-level diagnostics")
class TensorDiagnosticsTests(unittest.TestCase):
    def test_category_losses_match_causal_mean_and_preserve_padding(self):
        import torch
        import torch.nn.functional as F

        examples = [runner.Example((1, 4, 2), (-100, 4, 2), (1,), 2, (MASK, ANSWER, TURN_END)),
                    runner.Example((1, 5), (-100, 5), (1,), 1, (MASK, REASONING))]
        tensors = runner.batch_tensors(torch, examples, pad_id=0, device="cpu")
        logits = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).repeat(1, 1, 2) / 5
        audit = LossAudit()
        audit.update(shifted_objective(torch, logits, examples, tensors, (2, 3)), examples, tensors)
        result = audit.summary()
        groups = result["supervised_by_kind"]
        self.assertEqual(result["masked_by_kind"]["padding"], 1)
        self.assertEqual(sum(group["tokens"] for group in groups.values()), 3)
        observed = sum((group["native_mean_nll"] or 0) * group["tokens"] for group in groups.values()) / 3
        expected = F.cross_entropy(logits[:, :-1].reshape(-1, 8), tensors["labels"][:, 1:].reshape(-1)).item()
        self.assertAlmostEqual(observed, expected, places=6)
        self.assertAlmostEqual(result["objective_mean_nll"], expected, places=6)

    def test_marginal_stop_loss_and_full_logit_gradient_match_closed_form(self):
        import torch

        sample = runner.Example((1, 4, 2), (-100, 4, 2), (1,), 2, (MASK, ANSWER, TURN_END))
        tensors = runner.batch_tensors(torch, [sample], pad_id=0, device="cpu")
        logits = torch.tensor([[[0., 1., 2., 3., 4.], [6., 1., 0., 3., 2.], [1., 1., 1., 1., 1.]]],
                              requires_grad=True)
        native, objective, _, stop_mass = shifted_objective(torch, logits, [sample], tensors, (2, 3), marginal=True)
        probs = logits.detach()[0].softmax(-1)
        mass = probs[1, 2:4].sum()
        self.assertAlmostEqual(native[0].item(), objective[0].item())
        self.assertAlmostEqual(stop_mass.item(), mass.item(), places=7)
        self.assertAlmostEqual(objective[1].item(), -mass.log().item(), places=6)
        self.assertAlmostEqual(native[1].item(), -probs[1, 2].log().item(), places=6)
        objective.mean().backward()
        gradient = torch.zeros_like(logits)
        gradient[0, :2] = probs[:2]
        gradient[0, 0, 4] -= 1
        gradient[0, 1, 2:4] -= probs[1, 2:4] / mass
        torch.testing.assert_close(logits.grad, gradient / 2, atol=1e-7, rtol=1e-6)

    def test_exact_delta_tracks_measured_parameter_change(self):
        import torch

        parameters = [torch.nn.Parameter(torch.tensor([3.0, 4.0, 0.0]))]
        initial = snapshot_parameters(parameters)
        with torch.no_grad():
            parameters[0].add_(torch.tensor([0.0, 0.0, 2.0]))
        change = parameter_delta(torch, parameters, initial)
        self.assertEqual(change["parameter_l2_before"], 5.0)
        self.assertEqual(change["update_l2"], 2.0)
        self.assertEqual(change["changed_values"], 1)

    def test_isolated_probe_restores_exact_module_modes_and_all_cpu_rngs_on_failure(self):
        import numpy as np
        import torch

        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(0.5))
        model.train()
        model[1].eval()
        random.seed(79)
        np.random.seed(79)
        torch.manual_seed(79)
        expected = (random.random(), float(np.random.rand()), float(torch.rand(()).item()))
        random.seed(79)
        np.random.seed(79)
        torch.manual_seed(79)
        with self.assertRaisesRegex(RuntimeError, "probe failed"):
            with isolated_probe_mode(torch, model):
                self.assertFalse(any(module.training for module in model.modules()))
                random.random()
                np.random.rand()
                torch.rand(4)
                raise RuntimeError("probe failed")
        actual = (random.random(), float(np.random.rand()), float(torch.rand(()).item()))
        self.assertEqual(actual, expected)
        self.assertTrue(model.training)
        self.assertTrue(model[0].training)
        self.assertFalse(model[1].training)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "Transformers is required for a generation config")
    def test_greedy_natural_trace_uses_generated_tokens_and_teacher_trace_is_separate(self):
        import torch
        import transformers

        tokenizer = CharacterTokenizer()
        row = {"id": "question", "question": "Separate gold from generation?", "answer": "7"}
        answer = runner.encode_row(row, tokenizer, "", "dual-stop")
        sample = tuple(tokenizer(r"\boxed{5}", add_special_tokens=False)["input_ids"])
        tail = tuple(tokenizer(" other", add_special_tokens=False)["input_ids"])

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.parameter = torch.nn.Parameter(torch.tensor(1.0))
                self.prefixes = []

            def generate(self, *, input_ids, attention_mask, generation_config):
                if input_ids.tolist() != [list(answer.prompt_ids)]:
                    raise RuntimeError("natural generation received more than the question")
                return torch.cat((input_ids, torch.tensor([sample + tail + (2,)])), dim=1)

            def forward(self, *, input_ids, attention_mask, use_cache):
                self.prefixes.append(tuple(input_ids[0].tolist()))
                values = torch.zeros((1, input_ids.shape[1], 300))
                values[:, :, 2] = 4
                return type("Output", (), {"logits": values})()

        model = Model()
        [record] = probe_stops(torch, transformers, model, tokenizer, [row], [answer], {2, 3}, 1, 16)
        self.assertEqual(model.prefixes[0], answer.prompt_ids + sample)
        self.assertNotIn(2, model.prefixes[1])
        self.assertEqual(len(record["teacher_forced_reference_end"]), 1)
        self.assertEqual(record["teacher_forced_reference_end"][0]["target_kind"], "turn_end")
        self.assertEqual(record["natural_generated_box_end"]["box_end_token"], len(sample))
        self.assertEqual(record["finish_reason"], "stop_token")
        metrics = trajectory_metrics([row], [record])
        self.assertEqual(metrics["first_box"]["visible_continuation_rows"], 1)
        self.assertEqual(metrics["first_box"]["post_box_visible_characters_median"], 5)
        self.assertEqual(metrics["first_box"]["post_box_content_tokens_median"], len(tail))
        self.assertEqual(metrics["stop_token_counts"], {"2": 1})
        self.assertEqual(metrics["score"]["overall"]["incorrect_answer"], 1)
        self.assertEqual(metrics["score"]["overall"]["extracted"], 1)
        self.assertEqual(metrics["cost"]["generated_tokens"], len(sample) + len(tail) + 1)

    def test_trajectory_metrics_preserve_e000_false_refusal_denominator(self):
        rows = [{"id": "known", "question": "How many?", "answer": "3"},
                {"id": "unknown", "question": "How many?", "answer": "None"}]
        traces = [{"id": row["id"], "scoring_completion": r"\boxed{None}", "finish_reason": "length",
                   "post_first_box_visible_characters": 0, "post_first_box_content_tokens": 0,
                   "natural_generated_box_end": None, "teacher_forced_reference_end": [],
                   "prompt_token_ids": [1], "generated_token_ids": [2, 3], "stop_token_id": None,
                   "generation_seconds": 0.1, "probability_probe_seconds": 0.2} for row in rows]
        metrics = trajectory_metrics(rows, traces)
        self.assertEqual(metrics["score"]["answerable_questions"], 1)
        self.assertEqual(metrics["score"]["explicit_false_refusals"], 1)
        self.assertEqual(metrics["score"]["false_refusal_rate"], 1)
        self.assertEqual(metrics["finish_counts"], {"length": 2})
        with self.assertRaisesRegex(ValueError, "fixed internal subset"):
            trajectory_metrics(rows, list(reversed(traces)))


if __name__ == "__main__":
    unittest.main()
