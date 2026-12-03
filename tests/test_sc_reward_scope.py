import unittest

from sta324.sc_arch_rollouts import (GUARDED_REWARD_VERSION, RECOVERED_REWARD_VERSION,
                                    offline_reward, text_hash)


class RewardScopeTest(unittest.TestCase):
    def scores(self, question, answer, completion, expected_v7, expected_v8, finish='eos'):
        row = {'question':question, 'answer':answer}
        record = {'finish':finish, 'text':completion}
        old=offline_reward(row,record,reward_version=RECOVERED_REWARD_VERSION)
        new=offline_reward(row,record,reward_version=GUARDED_REWARD_VERSION)
        self.assertEqual((old.value,new.value),(expected_v7,expected_v8),(old,new))
        return new

    def test_plain_role_reentry_and_markdown_forms(self):
        for header in ('Assistant:', '> **Assistant:**', '[User]', '  SYSTEM：', '### Developer:'):
            response=f'Compute the sum. Answer: 3.\n\n{header} The result stays the same.\nAnswer: 3.'
            examined=self.scores('Find 1 + 2.','3',response,1,None)
            marker=examined.declaration['role_header']
            self.assertEqual(marker['raw_sha256'],text_hash(response[marker['start']:marker['end']]))
            self.assertEqual(examined.outcome,'generated_role_replay')
        self.scores('Find 1 + 2.','3','A system of equations is unnecessary. Answer: 3.',1,1)
        self.scores('Find 1 + 2.','3','Assistant: Answer: 3.',None,None,finish='length')

    def test_unbound_substitution_cannot_reward_or_penalize_original_task(self):
        trial='Let x denote the other value.\nSuppose x = 35 for illustration.\nThe example gives 5.\nAnswer: 5.'
        self.assertEqual(self.scores('Only one of two integers is given. Find their gcd.','None',trial,0,None).outcome,
                         'unbound_hypothetical_final')
        self.scores('Find the gcd of 25 and 140.','5',trial,1,None)
        still_wrong='Under its actual data I claim a unique gcd. Answer: 5.'
        self.scores('Only one of two integers is given. Find their gcd.','None',still_wrong,0,0)

    def test_source_condition_symbolic_unknown_and_discharged_contradiction(self):
        self.scores('If x = 5, find x + 4.','9','Assume x = 5 as stated. Then add 4. Answer: 9.',1,1)
        self.scores('The speed is 5. Find the distance after 2 hours.','10',
                    'Assume the speed is 5 as stated. Answer: 10.',1,1)
        self.scores('Find the positive value that meets the equation.','3',
                    'Suppose x = 0. This contradicts the stated positivity. Answer: 3.',1,1)
        self.scores('Find x so that x + 2 = 7.','5','Suppose x is the unknown. Subtract 2. Answer: 5.',1,1)
        self.scores('Find the other integer from only one value.','None',
                    'Suppose x = 4. Another example can also occur. Answer: None.',1,1)
