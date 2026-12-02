import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import sc_posttrain
import sc_panel
from sta324.sc_arch_rollouts import (Generated, RolloutStore, audit, bounded_training_plan, collect, completion_record,
                                    extract_statement, group_accounting, offline_reward, reviewed_training_rows, settings,
                                    terminal_box, text_hash)
from sta324.sc_question_identity import IDENTITY_VERSION, canonical_question_id, canonical_representatives


ROWS = [{"id": "p1", "question": "Synthetic question one", "answer": "4"},
        {"id": "p2", "question": "Synthetic question two", "answer": "7"}]
EOS = [3, 5]
RIGHT = "Twice two gives four.\n" + r"\boxed{4}"
WRONG = "Twice two gives six.\n" + r"\boxed{6}"


def sample(question, ids, text):
    return Generated(f"User: {question}\nAnswer:\n", [2], ids, text, text + "<synthetic-eos>")


def contract(attempts=3, tokens=4, budget=24):
    return {"eos_ids": EOS, **settings(seed=42, attempts=attempts, max_tokens=tokens,
                                       token_budget=budget, temperature=0.7, top_p=0.95)}


class RolloutLedgerTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "rollouts.sqlite3"

    def test_interrupted_attempt_remains_charged_and_is_not_resubmitted(self):
        delivery = contract(attempts=2, budget=8)
        with RolloutStore(self.db, delivery) as store:
            self.assertEqual(store.reserve("p1", 1)[0], "reserved")
        called_questions = []

        def good(question, *_):
            called_questions.append(question)
            return sample(question, [1, 3], RIGHT)

        with RolloutStore(self.db, delivery) as recovered:
            collect(ROWS, recovered, good)
            collect(ROWS, recovered, good)
        with RolloutStore(self.db, delivery, readonly=True) as recovered:
            report, _ = audit(ROWS, recovered)
        self.assertEqual(called_questions, [ROWS[1]["question"]])
        self.assertEqual(report["generated_tokens"], 2)
        self.assertEqual(report["charged_tokens"], 6)
        self.assertEqual(report["states"], {"reserved": 1, "complete": 1})
        with self.assertRaisesRegex(ValueError, "different source"):
            RolloutStore(self.db, {**delivery, "seed": 7})

    def test_backend_contract_failure_charges_the_reserved_attempt(self):
        with RolloutStore(self.db, contract(budget=4)) as store:
            with self.assertRaisesRegex(ValueError, "after the first EOS"):
                collect(ROWS, store, lambda question, *_: sample(question, [1, 3, 1], RIGHT))
            report, _ = audit(ROWS, store)
        self.assertEqual(report["states"], {"failed": 1})
        self.assertEqual(report["charged_tokens"], 4)
        self.assertEqual(report["generated_tokens"], 0)

    def test_replay_audit_rejects_foreign_question_and_tampered_token_count(self):
        with RolloutStore(self.db, contract()) as store:
            collect(ROWS[:1], store, lambda question, *_: sample(question, [1, 5], RIGHT))
            with self.assertRaisesRegex(ValueError, "unauthorized row"):
                audit(ROWS[1:], store)
            with self.assertRaisesRegex(ValueError, "token decode"):
                audit(ROWS, store, verify_raw=lambda question, generated: False)
            with store.conn:
                store.conn.execute("UPDATE attempts SET charge=charge+1 WHERE round=1")
            with self.assertRaisesRegex(ValueError, "recorded charge"):
                audit(ROWS, store)

    def test_mixed_groups_exclude_format_only_failures_and_duplicates(self):
        trajectory = iter([([1, 3], RIGHT), ([1, 5], r"\boxed{7}"),
                           ([1, 3], WRONG), ([1, 1, 1, 1], RIGHT),
                           ([1, 3], "no explicit final"), ([1, 3], r"\boxed{7}" + "  ")])
        with RolloutStore(self.db, contract()) as store:
            collect(ROWS, store, lambda question, *_: sample(question, *next(trajectory)))
            report, reviewable = audit(ROWS, store)
        self.assertEqual(report["math_group_outcomes"], {"mixed": 1, "all_correct": 1})
        self.assertNotIn(("p2", text_hash(RIGHT)), reviewable)
        self.assertEqual(report["outcomes"]["truncated"], 1)
        self.assertEqual(report["outcomes"]["duplicate_completion"], 1)
        self.assertEqual(report["fully_scored_groups"], 0)
        self.assertEqual(report["fully_scored_mixed_groups"], 0)

    def test_redacted_math_check_failure_and_truncated_correct_answer(self):
        record = completion_record([1, 5], RIGHT, EOS, 4)
        with patch("sta324.sc_arch_rollouts._number", side_effect=ValueError("private content")):
            checked = offline_reward(ROWS[0], record)
        self.assertEqual((checked.value, checked.outcome), (None, "checker_failed"))
        truncated = completion_record([1] * 4, RIGHT, EOS, 4)
        self.assertIsNone(offline_reward(ROWS[0], truncated).value)
        orphan_thinking = completion_record([1, 5], "</think>\n" + RIGHT, EOS, 4)
        self.assertEqual(offline_reward(ROWS[0], orphan_thinking).outcome, "unfinished_thinking")

    def test_numeric_literal_none_unknown_empty_and_conflicts_are_distinct(self):
        def verify(text, gold):
            return offline_reward({"answer": gold}, {"text": text, "finish": "eos"})

        for completion, reference, value, reason in (
            (r"\boxed{\frac{3}{2}}", "1.5", 1, "correct"),
            ("3/4", "0.75", 1, "correct"),
            ("42", "42", 1, "correct"),
            ("None", "None", 1, "correct_literal_none"),
            (r"\boxed{7}", "8", 0, "wrong_answer"),
            (r"\boxed{None}", "None", 1, "correct_literal_none"),
            (r"\boxed{None}", "8", 0, "false_explicit_none"),
            (r"\boxed{3}", "None", 0, "numeric_for_none"),
            (r"\boxed{cat}", "cat", None, "unverifiable_prediction"),
            (r"\boxed{3}", "cat", None, "unverifiable_reference"),
            (r"\boxed{3}", None, None, "missing_reference"),
            (r"\boxed{3}", "", None, "missing_reference"),
            (None, "None", None, "missing_completion"),
            ("", "None", None, "empty_output"),
            ("not a parsed final", "8", None, "missing_explicit_final"),
            ("Answer: 5\n42", "42", None, "conflicting_finals"),
            ("Answer: 42\n42", "42", 1, "correct"),
            (r"After dividing, the answer is \(\boxed{\frac{3}{2}}\).", "1.5", 1, "correct"),
            (r"The result is $\boxed{42}$. More words follow", "42", None, "trailing_text_after_box"),
            (r"The result is $\boxed{\frac{3}{2}$.", "1.5", None, "missing_explicit_final"),
            (r"The result is \boxed{5} and \boxed{6}.", "6", None, "conflicting_finals"),
            (r"The equivalents are \boxed{1.5} and \boxed{\frac{3}{2}}.", "1.5", 1, "correct"),
            ("Answer: 5\n" + r"The result is $\boxed{6}$.", "6", None, "conflicting_finals"),
            (r"\boxed{4}" + "\n" + r"\boxed{6}", "4", None, "conflicting_finals"),
        ):
            with self.subTest(completion=completion, reference=reference):
                reward = verify(completion, reference)
                self.assertEqual((reward.value, reward.outcome), (value, reason))
        self.assertEqual(terminal_box(r"Wrap $\boxed{\{4\}}$."), (True, r"\{4\}", "Wrap $", None))
        self.assertFalse(terminal_box(r"Escaped \\boxed{4}.")[0])

    def test_exact_scalars_and_sentence_level_final_claims(self):
        for text, gold, value, reason in (
            ("The counters are combined. Therefore, the final answer is 812.", "812", 1, "correct"),
            ("The result of the expression (23 + 4) / 10 is 2.7.", "27/10", 1, "correct"),
            ("The result is -2.5e-1.", r"-25\%", 1, "correct"),
            ("The result of the calculation 2 × 30 is 61.", "60", 0, "wrong_answer"),
            ("We found the length to be 112.", "112", None, "missing_explicit_final"),
            ("The answer is 23. Present the result as its own sentence.", "23", None, "text_after_final_claim"),
            ("Answer: 17 kg.", "17", None, "unverifiable_prediction"),
            ("Answer: 7/0.", "7", None, "unverifiable_prediction"),
            ("Final answer: approximately 9/5.", "1.8", None, "inexact_or_conditional_final"),
            (r"The answer is approximately \boxed{1.8}.", "1.8", None, "inexact_or_conditional_final"),
            (r"If the counters repeat, the result is \boxed{8}.", "8", None, "inexact_or_conditional_final"),
        ):
            with self.subTest(text=text):
                result = offline_reward({"answer": gold}, {"text": text, "finish": "eos"})
                self.assertEqual((result.value, result.outcome), (value, reason))

    def test_ordered_pairs_exact_components_and_no_type_coercion(self):
        for text, gold, value, reason in (
            (r"Answer: $\left(\frac{3}{2}, -0.75\right)$.", "(1.5,-3/4)", 1, "correct"),
            (r"\boxed{(-0.75,1.5)}", "(1.5,-3/4)", 0, "wrong_answer"),
            (r"\boxed{(1.5,-3/4)}", "1.5", None, "answer_type_mismatch"),
            (r"Answer: \{1.5,-3/4\}.", "(1.5,-3/4)", None, "unverifiable_prediction"),
            ("Answer: (1,2,3).", "(1,2)", None, "unverifiable_prediction"),
            ("Answer: (1, 2/0).", "(1,2)", None, "unverifiable_prediction"),
            ("Answer: 1,234.", "1234", 1, "correct"),
            ("Answer: (1,234).", "(1,234)", 1, "correct"),
        ):
            with self.subTest(text=text):
                result = offline_reward({"answer": gold}, {"text": text, "finish": "eos"})
                self.assertEqual((result.value, result.outcome), (value, reason))

    def test_conflicts_and_unreliable_references_are_isolated(self):
        for text, gold, reason in (
            (r"Answer: 21. Thus, the conclusion is \boxed{18}.", "18", "conflicting_finals"),
            (r"Answer: 21 or $\boxed{18}$.", "18", "conflicting_finals"),
            ("Answer: 21. Actually, the answer is 18.", "18", "conflicting_finals"),
            ("Final answer: either (2, 1) or (1, 2).", "(1,2)", "conflicting_finals"),
            ("9 or 10", "9", "conflicting_finals"),
            ("Answer: 7; Final answer: 9.", "9", "conflicting_finals"),
            ("Answer: 19.", r"\boxed{3} \boxed{19}", "unverifiable_reference"),
            ("Answer: 19.", " ", "missing_reference"),
        ):
            with self.subTest(text=text):
                result = offline_reward({"answer": gold}, {"text": text, "finish": "eos"})
                self.assertIsNone(result.value)
                self.assertEqual(result.outcome, reason)

    def test_reference_independent_span_unit_and_exact_comparison(self):
        completion = "I calculated the total. The turbine produces 3,750 Wh of energy."
        statement, _, error, _ = extract_statement(completion)
        self.assertIsNone(error)
        start, end = statement.span
        self.assertEqual(statement.raw, completion[start:end])
        self.assertEqual(statement.evidence()['raw_sha256'], text_hash(completion[start:end]))
        def verify(gold, unit):
            return offline_reward({'answer': gold, 'answer_unit': unit,
                                   'question': 'How many watt-hours does the turbine produce?'},
                                  {'text': completion, 'finish': 'eos'})
        good = verify('3.75', 'kWh')
        self.assertEqual((good.value, good.calculation['candidate']), (1, ['energy', [[3750, 1]]]))
        wrong = verify('3.75', 'kW')
        self.assertEqual((wrong.value, wrong.outcome), (0, 'wrong_unit_dimension'))
        self.assertEqual(good.declaration, wrong.declaration)
        unbound = offline_reward({'answer': '3.75'}, {'text': 'Answer: 3750 Wh.', 'finish': 'eos'})
        self.assertEqual(unbound.outcome, 'reference_unit_or_scope_unknown')

    def test_options_explicit_task_failure_and_quantity_scope(self):
        question = 'How many kilowatt-hours does it deliver over 3 days?\n\n- A. 1.25 kWh\n- B. 2.5 kWh'
        row = {'question': question, 'answer': '1.25'}
        for text, value, reason in (
            ('The correct answer is A. 1250 Wh.', 1, 'correct'),
            ('The correct answer is B. 1250 Wh.', None, 'conflicting_option_amount'),
            ('Answer: 1.25 kWh over 4 days.', 0, 'wrong_quantity_time_scope'),
            ('Answer: I cannot determine the result from these details.', 0, 'explicit_task_failure'),
            ('There are several ways to calculate this.', None, 'missing_explicit_final'),
        ):
            with self.subTest(text=text):
                result = offline_reward(row, {'text': text, 'finish': 'eos'})
                self.assertEqual((result.value, result.outcome), (value, reason))

    def test_multiline_probability_footer_and_competing_claims(self):
        completion = ('Therefore, the probability of drawing a striped card is:\n' + '\\[\n\\frac{5}{13}\n\\]\n'
                      'The final reply should be presented clearly.')
        row = {'answer': '5/13', 'question': 'What is the probability of drawing a striped card?'}
        good = offline_reward(row, {'text': completion, 'finish': 'eos'})
        self.assertEqual(good.value, 1)
        self.assertEqual(good.declaration['start'], 0)
        competing = offline_reward(row, {'text': 'The probability of drawing a striped card is 4/13. ' + completion,
                                         'finish': 'eos'})
        self.assertEqual((competing.value, competing.outcome), (None, 'conflicting_finals'))
        self.assertEqual(len(competing.declaration['candidates']), 2)

    def test_property_binding_rejects_unrelated_or_opposite_targets_with_same_number(self):
        for question, completion, answer in (
            ('What is the distance from Cedar to Ash?', 'The chance is 17.', '17'),
            ('What is the probability of event Z?', 'The probability of event V is 3/7.', '3/7'),
            ('What is the chance of recovering?', 'The chance of not recovering is 7/11.', '7/11'),
            ('What is the chance of event Z from the set {2,5}?',
             'The chance of event Z from the set {2,9} is 3/7.', '3/7'),
            ('What is the cost of the glass case?', 'The cost of the metal case is 89.', '89'),
            ('What is the cost of the case?', r'Final answer: the distance is \boxed{89}.', '89'),
        ):
            with self.subTest(question=question):
                result = offline_reward({'question': question, 'answer': answer}, {'text': completion, 'finish': 'eos'})
                self.assertEqual((result.value, result.outcome), (None, 'target_property_unbound'))
                generic = offline_reward({'question': question, 'answer': answer},
                                         {'text': f'The final answer is {answer}.', 'finish': 'eos'})
                self.assertEqual(generic.value, 1)

    def test_payment_period_is_bound_to_the_requested_quantity(self):
        cases = (
            ('The bond is paid semiannually. What is the annual total payment?', 'Answer: $71 every six months.',
             0, 'wrong_payment_period'),
            ('The bond is paid annually. What is the quarterly payment?', 'Answer: $71 every three months.', 1, 'correct'),
            ('What are the periodic payments for a deposit paid quarterly?', 'Answer: $71 every three months.', 1, 'correct'),
            ('The bond is paid semiannually. What is the principal amount?', 'Answer: $71 every six months.',
             None, 'reference_unit_or_scope_unknown'),
        )
        for question, text, value, reason in cases:
            with self.subTest(question=question):
                row = {'question': question, 'answer': '71', 'answer_unit': 'usd'}
                result = offline_reward(row, {'text': text, 'finish': 'eos'})
                self.assertEqual((result.value, result.outcome), (value, reason))

    def test_capability_refusal_is_distinct_from_explicit_underdetermination(self):
        for answer, text, trusted, value, reason in (
            ('None', 'I cannot solve it.', True, None, 'capability_refusal_not_unanswerability'),
            ('None', 'The problem is underdetermined.', True, 1, 'correct_explicit_underdetermination'),
            ('None', 'None', True, 1, 'correct_literal_none'),
            ('37', 'I cannot solve it.', True, 0, 'explicit_task_failure'),
            ('37', 'I cannot solve it.', False, None, 'unverifiable_reference'),
        ):
            with self.subTest(answer=answer, text=text):
                result = offline_reward({'answer': answer, 'reference_trusted': trusted}, {'text': text, 'finish': 'eos'})
                self.assertEqual((result.value, result.outcome), (value, reason))

    def test_canonical_identity_and_legacy_group_cost(self):
        stem = 'How much power at 6 mW is requested?'
        a = {'id': 'a', 'question': stem, 'answer': '3', 'source_doc_id': 'doc', 'cluster_id': 'cluster'}
        b = {**a, 'id': 'b', 'question': stem + '\n\n**Options:**\n- A. 1\n- B. 3'}
        self.assertEqual(canonical_question_id(a), canonical_question_id(b))
        self.assertNotEqual(canonical_question_id(a), canonical_question_id({**a, 'source_doc_id': 'other-doc'}))
        self.assertNotEqual(canonical_question_id(a), canonical_question_id({**a, 'question': stem.replace('mW', 'MW')}))
        table = {**a, 'question': 'Read the table:\r\n2 5  \r\n9 ?'}
        relaid = {**table, 'question': 'Read the table:\n2\n5 9 ?'}
        self.assertNotEqual(canonical_question_id(table), canonical_question_id(relaid))
        self.assertEqual(canonical_question_id(table), canonical_question_id({**table,
                         'question': 'Read the table:\n2 5\n9 ?'}))
        c = {**a, 'question': 'Which of the following is closest?'}
        d = {**c, 'id': 'd', 'question': c['question'] + '\n\nOptions:\nA. 1\nB. 3'}
        self.assertNotEqual(canonical_question_id(c), canonical_question_id(d))
        self.assertEqual(canonical_representatives([b, a], int), [a])
        with self.assertRaisesRegex(ValueError, 'inconsistent mathematical references'):
            canonical_representatives([b, {**a, 'answer': '5'}], int)
        record = {'canonical_question_id': canonical_question_id(a), 'generation_state': 'complete',
                  'charged_completion_tokens': 3, 'completion_tokens': 3, 'prompt_tokens': 5}
        entries = [{**record, 'question_id': key, 'attempt': index, 'reward': reward}
                   for key in ('a', 'b') for index, reward in enumerate((1, 0), 1)]
        old = group_accounting(entries, 2, 'question_id')
        new = group_accounting(entries, 2, 'canonical_question_id')
        self.assertEqual(old['fully_scored_mixed_groups'], 2)
        self.assertEqual(new['group_status_counts'], {'alias_exposure_overflow': 1})
        self.assertEqual(new['fully_scored_mixed_groups'], 0)
        self.assertEqual(old['totals'], new['totals'])
        partial = [entries[0], {**entries[2], 'reward': 0}]
        merged = group_accounting(partial, 2, 'canonical_question_id')
        self.assertEqual(merged['group_status_counts'], {'alias_exposure': 1})
        self.assertEqual(merged['fully_scored_mixed_groups'], 0)
        self.assertEqual(merged['observed_mixed_scored_subsets'], 1)
        repeated = [entries[0], {**entries[1], 'attempt': 1}]
        self.assertEqual(group_accounting(repeated, 2, 'question_id')['group_status_counts'],
                         {'invalid_attempt_sequence': 1})
        with RolloutStore(self.db, {**contract(attempts=1), 'question_identity': IDENTITY_VERSION}) as store:
            collect([a, b], store, lambda q, *_: sample(q, [1, 3], '3'))
            self.assertEqual(list(store.rows())[0][0], canonical_question_id(a))
            self.assertEqual(len(list(store.rows())), 1)

    def test_solo_pool_selects_canonical_identity_before_limiting_while_legacy_remains_replayable(self):
        from sta324 import sc_arch_data

        first = {'id': 'a', 'question': 'How many square tiles fit?', 'answer': '11',
                 'source_doc_id': 'doc', 'cluster_id': 'cluster'}
        alias = {**first, 'id': 'b', 'question': first['question'] + '\nOptions:\nA. 6\nB. 11'}
        second = {**first, 'id': 'c', 'question': 'How many round tiles fit?', 'answer': '13'}
        with patch.object(sc_arch_data, '_solo', return_value=({'D1': [first, alias, second]}, {'ready': True})):
            old, legacy = sc_arch_data.load_solo_pool(None, None, limit=3, expected_manifest_sha256='fixture')
            now, canonical = sc_arch_data.load_solo_pool(None, None, limit=2, expected_manifest_sha256='fixture',
                                                         canonical=True)
            self.assertEqual({row['id'] for row in old}, {'a', 'b', 'c'})
            self.assertNotIn('question_identity', legacy)
            self.assertEqual({row['id'] for row in now}, {'a', 'c'})
            self.assertEqual(canonical['question_identity'], IDENTITY_VERSION)
            with self.assertRaisesRegex(ValueError, 'wrong number'):
                sc_arch_data.load_solo_pool(None, None, limit=3, expected_manifest_sha256='fixture', canonical=True)

    def test_online_hook_authorizes_each_trajectory_once_and_refuses_foreign_prompt(self):
        with RolloutStore(self.db, contract(attempts=2, budget=8)) as store:
            trajectory = iter([([1, 3], RIGHT), ([1, 5], WRONG)])
            args = SimpleNamespace(generations=2, max_tokens=4, max_updates=1)
            trainer = SimpleNamespace(state=SimpleNamespace(global_step=0))
            hook = sc_posttrain.grpo_rollout_hook(ROWS[:1], store,
                                                lambda _: lambda question, *_: sample(question, *next(trajectory)),
                                                lambda _: [2], EOS, args)
            with self.assertRaisesRegex(ValueError, "unexpected TRL prompt"):
                hook(["held-out", "held-out"], trainer)
            self.assertEqual(hook([ROWS[0]["question"]] * 2, trainer)["completion_ids"], [[1, 3], [1, 5]])
            with self.assertRaisesRegex(ValueError, "repeat a question"):
                hook([ROWS[0]["question"]] * 2, trainer)
            report, _ = audit(ROWS[:1], store)
        self.assertEqual(report["attempts"], 2)
        self.assertEqual(report["charged_tokens"], 4)
        self.assertEqual(report["mixed_math_groups"], 1)
        self.assertEqual(report["fully_scored_groups"], 1)
        self.assertEqual(report["fully_scored_mixed_groups"], 1)

    def test_grpo_admission_rejects_partial_mixed_or_mismatched_sampling(self):
        args = SimpleNamespace(seed=42, generations=4, max_tokens=128, temperature=0.7, top_p=0.95,
                               min_mixed_groups=1)
        report = {"sampling": {"seed": 42, "attempts_per_question": 4, "max_tokens": 128,
                               "temperature": 0.7, "top_p": 0.95, "eos_ids": [151643, 151645]},
                  "mixed_math_groups": 1, "fully_scored_mixed_groups": 0, 'question_identity': IDENTITY_VERSION}
        with self.assertRaisesRegex(ValueError, "fully scored"):
            sc_posttrain.verify_grpo_admission(args, report)
        report["fully_scored_mixed_groups"] = 1
        sc_posttrain.verify_grpo_admission(args, report)
        with self.assertRaisesRegex(ValueError, 'legacy or development'):
            sc_posttrain.verify_grpo_admission(args, {**report, 'question_identity': 'legacy-row-id'})
        for field, value in (("generations", 2), ("max_tokens", 127), ("temperature", 0.8), ("top_p", 1.0), ("seed", 1)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "same group size and token cap"):
                sc_posttrain.verify_grpo_admission(SimpleNamespace(**{**vars(args), field: value}), report)

    def test_grpo_selection_uses_only_bound_mixed_groups_after_update_and_budget_caps(self):
        old_ids = [text_hash(canonical_question_id(row)) for row in ROWS]
        report = {'canonical_question_groups': {'groups': [
            {'identity_sha256': old_ids[0], 'status': 'complete_all_wrong'},
            {'identity_sha256': old_ids[1], 'status': 'complete_mixed'},
        ]}}
        args = SimpleNamespace(max_updates=1, min_mixed_groups=1, generations=4, max_tokens=8, token_budget=32)
        self.assertEqual(sc_posttrain.select_grpo_questions(args, ROWS, report), ROWS[1:])
        args.token_budget = 31
        with self.assertRaisesRegex(ValueError, 'token budget'):
            sc_posttrain.select_grpo_questions(args, ROWS, report)
        args.token_budget, args.min_mixed_groups = 32, 2
        with self.assertRaisesRegex(ValueError, 'minimum number'):
            sc_posttrain.select_grpo_questions(args, ROWS, report)

    def test_online_hook_refuses_whole_partially_unscoreable_group(self):
        with RolloutStore(self.db, contract(attempts=2, budget=8)) as store:
            trajectory = iter([([1, 3], RIGHT), ([1, 1, 1, 1], WRONG)])
            args = SimpleNamespace(generations=2, max_tokens=4, max_updates=1)
            trainer = SimpleNamespace(state=SimpleNamespace(global_step=0))
            hook = sc_posttrain.grpo_rollout_hook(ROWS[:1], store,
                                                lambda _: lambda question, *_: sample(question, *next(trajectory)),
                                                lambda _: [2], EOS, args)
            with self.assertRaisesRegex(ValueError, "1 unscoreable completion"):
                hook([ROWS[0]["question"]] * 2, trainer)
            report, _ = audit(ROWS[:1], store)
        self.assertEqual(report["states"], {"complete": 2})
        self.assertEqual(report["optimizer_updates"], 0)
        self.assertEqual(trainer.state.global_step, 0)

    def test_private_export_keeps_reserved_rows_and_legacy_scoring_separate(self):
        row = {**ROWS[0], "source_doc_id": "doc", "cluster_id": "cluster"}
        delivery = {**contract(attempts=2, budget=8), "checkpoint": {"manifest_sha256": "known"}}
        exported = []
        with RolloutStore(self.db, delivery) as store:
            store.reserve(row["id"], 1)
            collect([row], store, lambda q, *_: sample(q, [1] * 4, RIGHT))
            audit([row], store, on_reward=exported.append, render_missing=lambda q: (q, [9]))
        interrupted, truncated = exported
        self.assertEqual((interrupted["source_doc_id"], interrupted["cluster_id"]), ("doc", "cluster"))
        self.assertEqual(interrupted["prompt_evidence"], "reconstructed_plan")
        self.assertIsNone(interrupted["completion_ids"])
        self.assertEqual(interrupted["charged_completion_tokens"], 4)
        self.assertEqual(truncated["checkpoint_sha256"], "known")
        self.assertTrue(truncated["legacy_local_scorer"]["correct"])
        self.assertIsNone(truncated["reward"])
        self.assertEqual(truncated["raw_completion"], RIGHT + "<synthetic-eos>")
        self.assertEqual(truncated["total_tokens"], 5)


class ReviewedTrainingTest(unittest.TestCase):
    def test_review_uses_exact_trajectory_and_deduplicates_reasoning(self):
        a = completion_record([1, 3], RIGHT, EOS, 4)
        modified = RIGHT + "  "
        b = completion_record([1, 5], modified, EOS, 4)
        originals = {("p1", a["text_sha256"]): (a, "same"), ("p1", b["text_sha256"]): (b, "same")}
        approval = {"question_id": "p1", "decision": "approve", "reviewer": "reviewer-a", "strategy": "add"}
        decisions = [{**approval, "completion_sha256": record["text_sha256"]} for record in (a, b)]
        trial = reviewed_training_rows(ROWS, originals, decisions)
        self.assertEqual([row["completion"] for row in trial], [RIGHT])
        with self.assertRaisesRegex(ValueError, "unique verifiable"):
            reviewed_training_rows(ROWS, originals, [{**decisions[0], "completion_sha256": text_hash("substituted")}])

    def test_training_plan_enforces_20_updates_and_exact_supervised_token_budget(self):
        samples = [SimpleNamespace(assistant_tokens=n) for n in [8, 4, 5, 6, 3]]
        plan, tokens = bounded_training_plan(samples, max_updates=1, token_budget=9, accumulation=2)
        self.assertEqual((plan, tokens), ([[[0]]], 8))
        with self.assertRaisesRegex(ValueError, "budget"):
            bounded_training_plan(samples, max_updates=21, token_budget=99, accumulation=2)

    def test_continued_sft_substitutes_verified_original_view_with_same_exposure_id(self):
        row = {**ROWS[0], "source_doc_id": "doc", "cluster_id": "cluster"}
        reviewed = {**row, "id": "p1:tracehash", "completion": RIGHT}
        original = {**row, "rationale": "synthetic original derivation"}
        comparison = list(sc_posttrain.paired_sources([row], [original], [reviewed]))
        self.assertEqual(comparison, [(reviewed, {**original, "id": reviewed["id"]})])
        with self.assertRaisesRegex(ValueError, "differ"):
            list(sc_posttrain.paired_sources([row], [{**original, "answer": "8"}], [reviewed]))

    def test_paired_cli_arms_use_same_plan_and_report_actual_supervised_token_delta(self):
        row = {**ROWS[0], "source_doc_id": "doc", "cluster_id": "cluster"}
        generated = completion_record([1, 3], RIGHT, EOS, 4)
        key = (row["id"], generated["text_sha256"])
        decision = {"question_id": key[0], "completion_sha256": key[1], "decision": "approve",
                    "reviewer": "toy reviewer", "strategy": "arithmetic"}
        tokenizer = SimpleNamespace(chat_template="synthetic template")
        model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=32))
        parent = {"variant": "d2-compact"}

        def encode(example, *_):
            count = 6 if "completion" in example else 4
            return SimpleNamespace(assistant_tokens=count, input_ids=tuple(range(count)))

        def train(_torch, _model, examples, plan, *_):
            return {"optimizer_steps": len(plan), "assistant_loss_tokens": sum(
                examples[index].assistant_tokens for step in plan for batch in step for index in batch)}

        with TemporaryDirectory() as output, \
                patch.object(sc_posttrain, "load_decisions", return_value=("synthetic-hash", [decision])), \
                patch.object(sc_posttrain, "original_solo_view", return_value=[row]) as original, \
                patch.object(sc_posttrain, "open_training_checkpoint", return_value=(None, "cpu", model, tokenizer, EOS, [])), \
                patch.object(sc_posttrain, "encode_row", side_effect=encode), \
                patch.object(sc_posttrain, "train_model", side_effect=train) as runner, \
                patch.object(sc_posttrain, "prompt_tokens", return_value=[2]), \
                patch.object(sc_posttrain, "fingerprint"), patch.object(sc_posttrain, "export_candidate"):
            results = []
            for action in ("rft", "continue-sft"):
                args = SimpleNamespace(action=action, decisions=Path("toy"), training_token_budget=6,
                                       continuation_view=None, seed=42, max_updates=20, learning_rate=1e-5,
                                       output=Path(output) / action)
                results.append(sc_posttrain.supervised_continuation(
                    args, [row], parent, Path("model"), Path("template"), {key: (generated, "reasoning")}))
        self.assertEqual(original.call_args.args[1], "d2-compact")
        self.assertEqual([call.args[3] for call in runner.call_args_list], [[[[0]]], [[[0]]]])
        self.assertEqual([result["training"]["assistant_loss_tokens"] for result in results], [6, 4])
        self.assertEqual(results[0]["training_examples_sha256"], results[1]["training_examples_sha256"])
        self.assertEqual(results[0]["paired_budget"], results[1]["paired_budget"])
        self.assertEqual(results[0]["paired_budget"]["rft_minus_continued_sft_supervised_tokens"], 2)

    def test_frozen_d0_never_reaches_a_model_on_training_actions(self):
        common = ["--source", "d0", "--prepared", "prep", "--approval", "approved", "--questions", "2",
                  "--checkpoint-kind", "d0", "--run", "checkpoint", "--rollouts", "rollouts", "--output", "new"]
        for action, extra in (("rft", ["--decisions", "reviews", "--training-token-budget", "32"]),
                              ("continue-sft", ["--decisions", "reviews", "--training-token-budget", "32"]),
                              ("grpo", ["--loss-type", "grpo", "--max-tokens", "8", "--token-budget", "64"])):
            with self.subTest(action=action), patch.object(sc_posttrain, "pool", return_value=(ROWS, {
                "usage": "zero_update_diagnostic"
            })), patch.object(sc_posttrain, "checkpoint") as private_checkpoint, \
                    patch.object(sc_posttrain.argparse.ArgumentParser, "error", side_effect=ValueError("blocked")):
                with self.assertRaisesRegex(ValueError, "blocked"):
                    sc_posttrain.cli([action, *common, *extra])
                private_checkpoint.assert_not_called()

    def test_solo_sft_requires_the_same_release_and_exact_export_hash(self):
        with TemporaryDirectory() as output:
            run = Path(output)
            model = run / sc_posttrain.MODEL_NAME
            model.mkdir()
            weights = model / "model.safetensors"
            weights.write_bytes(b"not a model")
            template = model / "chat_template.jinja"
            template.write_bytes(b"template")
            manifest = run / "run_manifest.json"
            manifest.write_text(json.dumps({
                "status": "PASS", "scope": "LOCAL_METRIC", "architecture": {"answer_style": "cot"},
                "model": {"base_id": sc_posttrain.BASE_ID, "files": {"model.safetensors": sc_posttrain.BASE_WEIGHTS_SHA256},
                          "template_sha256": sc_posttrain.sha(template)},
                "data": {"archive_sha256": "same-archive", "prepared_manifest_sha256": "solo-release",
                         "status": "DATA_PROVENANCE_VERIFIED"},
                "export": {"independent_process": True, "cpu_reload": True,
                           "artifact_files": {item.relative_to(run).as_posix(): sc_posttrain.sha(item)
                                              for item in (weights, template)}}
            }), encoding="utf-8")
            args = SimpleNamespace(run=run, parent_prepared=None, parent_manifest_sha256=sc_posttrain.sha(manifest))
            source = {"source_kind": "solo_data_v1", "archive_sha256": "same-archive", "status": "SOLO_DATA_V1_VERIFIED",
                      "prepared_manifest_sha256": "solo-release"}
            self.assertEqual(sc_posttrain.solo_checkpoint(args, source)[2]["answer_style"], "cot")
            with self.assertRaisesRegex(ValueError, "matching Base provenance"):
                sc_posttrain.solo_checkpoint(args, {**source, "prepared_manifest_sha256": "different"})
            weights.write_bytes(b"different file")
            with self.assertRaisesRegex(ValueError, "artifact"):
                sc_posttrain.solo_checkpoint(args, source)

    def test_candidate_uses_the_real_panel_manifest_and_directory_contract(self):
        with TemporaryDirectory() as output:
            run = Path(output)
            artifact = run / sc_posttrain.MODEL_NAME
            artifact.mkdir()
            weights = artifact / "model.safetensors"
            weights.write_bytes(b"synthetic artifact descriptor")
            base = {"base_id": sc_posttrain.BASE_ID, "files": {"model.safetensors": sc_posttrain.BASE_WEIGHTS_SHA256},
                    "template_sha256": "template"}
            manifest = {"status": "PASS", "scope": "LOCAL_METRIC", "experiment_id": "SC-GRPO",
                        "model": base, "data": {"status": "DATA_PROVENANCE_VERIFIED"},
                        "export": {"independent_process": True,
                                   "artifact_files": {weights.relative_to(run).as_posix(): sc_posttrain.sha(weights)}}}
            (run / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(sc_panel.export(run, base, "template")[0], artifact)
            weights.write_bytes(b"different bytes")
            with self.assertRaisesRegex(ValueError, "differ"):
                sc_panel.export(run, base, "template")


if __name__ == "__main__":
    unittest.main()
