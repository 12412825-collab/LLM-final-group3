import unittest

import reward_expansion as policy


class RewardExpansionTest(unittest.TestCase):
    def test_ref_blind_declaration_and_late_correction(self):
        for ref, expected in [('2/3', 1.), ('3/2', 0.)]:
            for sample in [r'\boxed{\frac{2}{3}} and thus \boxed{2/3}.',
                           r'\boxed{2/3}. The final answer is 2/3.',
                           r'\boxed{2/3}。', r'\boxed{2/3}. Thank you.']:
                self.assertEqual(policy.outcome(sample, ref, 'stop')[1], expected)
        for ambiguous in [r'\boxed{2/3}. The final answer is 3/2.',
                          r'\boxed{2/3}. Divide instead by 2.',
                          r'\boxed{2/3} or \boxed{3/2}', r'\boxed{2/3}?',
                          r'\boxed{\sqrt{4}}', r'\boxed{2} \boxed{2x}']:
            self.assertIsNone(policy.outcome(ambiguous, '2/3', 'stop')[1])

    def test_single_response_contract(self):
        prefix = r'\boxed{5}'
        self.assertEqual(policy.outcome(prefix+'\nUser: explain\nAssistant: Sure', '5', 'stop'),
                         ('contract_failure_new_conversation', 0.))
        self.assertIsNone(policy.outcome('User: Could you evaluate five?', '5', 'stop')[1])
        self.assertIsNone(policy.outcome('User: explain\n> derived\nAssistant: yes', '5', 'stop')[1])
        self.assertIsNone(policy.outcome(prefix+'\n> User: explain', '5', 'stop')[1])
        self.assertIsNone(policy.outcome(prefix, 'bad', 'stop')[1])
        self.assertIsNone(policy.outcome(prefix, '5', 'error')[1])
        self.assertEqual(policy.outcome(prefix+'。', '5', 'length'), ('truncated_correct', 1.))


if __name__ == '__main__':
    unittest.main()
