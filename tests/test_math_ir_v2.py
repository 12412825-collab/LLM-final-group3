"""Synthetic checks for composable math and original-text provenance."""

import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from sta324_checks.math_ir_v2 import model, prove_ir


class MathIrTests(unittest.TestCase):
    def test_exact_unit_conversion_and_span_replay(self):
        question = 'A bus moves at 84 km/h for 30 minutes. Find the distance traveled?'
        answer = model(question)
        self.assertEqual((answer['computed'], answer['output_units']), ('42', 'kilometers'))
        self.assertEqual(answer['target_units'], ['km'])
        for span in (*answer['parameter_spans'].values(), answer['target_span'], *answer['constraint_spans']):
            self.assertEqual(question[span['start']:span['end']], span['text'])
        mismatch = copy.deepcopy(answer)
        mismatch['target_units'] = ['min']
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            prove_ir(mismatch)

    def test_linear_system_requires_unique_solution_and_obeys_domain(self):
        question = ('A rectangle has a length that is twice its width. '
                    'If the perimeter of the rectangle is 42 meters, find its dimensions.')
        answer = model(question)
        self.assertEqual(answer['computed'], ['14', '7'])
        self.assertEqual(len(answer['verification_evidence']['evaluated_equations']), 2)
        insufficient = copy.deepcopy(answer)
        insufficient['equations'].pop()
        with self.assertRaisesRegex(ValueError, 'unique'):
            prove_ir(insufficient)
        bad_domain = copy.deepcopy(answer)
        bad_domain['domains']['width']['min'] = '8'
        with self.assertRaisesRegex(ValueError, 'domain'):
            prove_ir(bad_domain)

    def test_implicit_context_or_unsupported_measurement_is_not_guessed(self):
        prompts = (
            'A bus moves at 84 km/h for 30 minutes and then stops for half an hour. Find its average speed?',
            'Two traders borrow $10,000. What is the rate of interest?',
            'A sound wave travels at a speed of 1350 m/s. What is the frequency of the wave?',
            'As shown below, how far does the boat go in 10 minutes?',
        )
        for question in prompts:
            with self.subTest(question=question):
                self.assertEqual(model(question)['status'], 'UNSUPPORTED')

    def test_contingency_margins_and_conditional_direction(self):
        table = ('| Group | Accounting | Other | Total |\n'
                 '|-------|------------|-------|-------|\n'
                 '| Male | 6 | 9 | 15 |\n'
                 '| Female | 4 | 1 | 5 |\n'
                 '| Total | 10 | 10 | 20 |\n\n'
                 'What is the probability of selecting an accounting major, given that the person selected is male?')
        result = model(table)
        self.assertEqual((result['computed'], result['output_units']), ('2/5', 'probability'))
        corrupt = table.replace('| Male | 6 | 9 | 15 |', '| Male | 6 | 9 | 14 |')
        self.assertEqual(model(corrupt)['status'], 'ASSUMPTION_UNRESOLVED')


if __name__ == '__main__':
    unittest.main()
