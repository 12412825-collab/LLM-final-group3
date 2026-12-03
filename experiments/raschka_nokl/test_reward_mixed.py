import unittest

from reward_mixed import outcome


class MixedOutcomeTest(unittest.TestCase):
    def test_contract_for_verified_nonunique_target(self):
        self.assertEqual(outcome('Two legal values differ.\n'+r'\boxed{None}', 'None','stop')[1],1.)
        self.assertIsNone(outcome(r'Two legal values differ. \boxed{None}', 'None','stop')[1])
        self.assertEqual(outcome(r'\boxed{3/2}', 'None','stop')[1],0.)
        self.assertEqual(outcome(r'\boxed{None}', '2','stop')[1],0.)
        self.assertEqual(outcome(r'\boxed{2.0}', '2','stop')[1],1.)

    def test_unknowns_do_not_supply_signal(self):
        for text,finish in [(r'\boxed{None}', 'length'), ('None', 'stop'),(r'\boxed{\sqrt{2}}','stop'),
                            (r'\boxed{None} then \boxed{3}','stop'),(r'\boxed{None} maybe','stop'),
                            ('user: '+r'\boxed{None}','stop'),(r'\boxed{None}','failed'),
                            (r'The answer is not \boxed{None}.','stop'),
                            (r'The final answer is 7. Or perhaps \boxed{None}.','stop'),
                            (r'The final answer is 7. Thus \boxed{None}.','stop'),
                            (r'The final answer is None. Thus \boxed{4}.','stop'),
                            (r'Suppose the price doubles. Thus \boxed{None}.','stop'),
                            (r'**User**: A new problem. \boxed{None}.','stop')]:
            with self.subTest(text=text,finish=finish):
                self.assertIsNone(outcome(text,'None',finish)[1])
