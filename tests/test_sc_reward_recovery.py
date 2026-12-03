from pathlib import Path
import tempfile
import unittest

from sta324.sc_arch_rollouts import (Generated, RECOVERED_REWARD_VERSION, REWARD_VERSION, RolloutStore, audit,
                                    generation_record, offline_reward, settings)
from sta324.sc_reward_recovery import extract_claim


class RewardRecoveryTest(unittest.TestCase):
    def score(self, question, answer, text, value, *, unit=None, finish='eos'):
        row = {'id':'synthetic','question':question,'answer':answer}
        if unit is not None:
            row['answer_unit'] = unit
        result = offline_reward(row, {'finish':finish,'text':text}, reward_version=RECOVERED_REWARD_VERSION)
        self.assertEqual(result.value,value,(question,text,result))
        return result

    def test_quantity_prose_boxes_options_and_exact_unit_conversion(self):
        self.score('What is the perimeter of the yard?', '7', 'Thus, the perimeter of the yard is 700 cm.',
                   1, unit='m')
        self.score('What is the frequency of the note?', '300 Hz',
                   r'Therefore, the frequency of the note is \boxed{300 \, \mathrm{Hz}}.',1)
        self.score('What is its speed?\n\nA) 1 m/s\nB) 2 m/s', '2 m/s',
                   'Therefore, the correct answer is:\n\nB) 2 m/s',1)
        self.score('What is its speed?\n\nA) 1 m/s\nB) 2 m/s', '2 m/s','A) 2 m/s',None)
        self.score('What is the area of the table?', '3 m^2','Therefore, the area is 1 * 3 = 3 square meters.',1)
        self.score('How many minutes did the walk take?', '20','Therefore, the duration is \\boxed{20} minutes.',1)
        self.score('What is the width of the board?', '7 m','The width of the board is 8 meters.',0)

    def test_scope_guards_and_modifier_binding(self):
        self.score('What is the distance traveled by the truck in 2 hours?', '20 km',
                   'The distance traveled by the truck in 5 hours is 20 km.',None)
        self.score('A truck drives at constant speed. How far will it travel in 2 hours?', '20 km',
                   'The truck will travel 20 kilometers in 2 hours.',1)
        self.score('What is the length of Box A, given Box B?', '3 m','The length of Box B is 3 m.',None)
        self.score('How many pages does Ruth use given Bob uses five pages?', '5 pages',
                   'Bob uses 5 pages.',None)
        self.score('On how many pages does Ruth put decals?', '5 pages','Ruth puts decals on 5 pages.',1)
        self.score('Ruth has decals. She pastes some on each page. On how many pages does she put decals?',
                   '5 pages','Ruth puts decals on 5 pages.',1)
        self.score('Ruth and Maya paste decals. On how many pages does she put decals?',
                   '5 pages','Ruth puts decals on 5 pages.',None)
        self.score('What is the distance traveled?', '3 m','The probability is 3.',None)
        self.score('What is the chance of success?', '0.4','The chance of failure is 0.4.',None)
        self.score('What is the total price?', '5 dollars','The price before tax is 5 dollars.',None)

    def test_rounding_only_from_explicit_task_precision(self):
        self.score('What is the length of the wire? Round to two decimal places.', '5/3 m',
                   'The length of the wire is about 1.67 meters.', 1)
        result = self.score('What is the length of the wire? Round to 2 decimal places.', '5/3 m',
                            'The length of the wire is about 1.67 meters.', 1)
        self.assertEqual(result.calculation['relation'],'explicit_rounding')
        self.score('What is the length of the wire? Round to the nearest integer.', '5/2 m',
                   'The length of the wire is about 3 meters.',1)
        self.score('What is the percent increase? Round to the nearest percent.', '33 percent',
                   'Rounding to the nearest percent, the percent increase is 33%.',1)
        self.score('What is the percent increase?', '33 percent',
                   'The percent increase is roughly 33%.',None)
        self.score('What is the length of the wire?', '5/3 m', 'The length of the wire is 1.67 meters.',0)

    def test_explicit_failures_cap_and_competing_finals(self):
        self.score('What is the distance?', '2 m', 'I cannot solve this problem.', 0)
        self.score('What is the distance?', None, 'I cannot solve this problem.', None)
        self.score('What is the result?', '2', 'I cannot solve this problem.', 0)
        self.score('What is the result?', 'None', 'I cannot solve this problem.', None)
        self.score('What is the result?', 'None', 'Not enough information to answer the question.', 1)
        self.score('What is the distance?', '2 m', 'The distance is 2 meters.', None, finish='length')
        self.score('What is the distance?', '2 m',
                   'The distance is 2 meters. The final answer should be presented with a box.',None)
        self.score('What is the distance?', '2 m', 'Answer: 3.\nThe distance is 2 meters.',None)
        self.score('What is the distance?', '2 m', r'\boxed{3 m} then \boxed{2 m}',None)
        self.score('What is the distance?', '2 m', 'The distance is 2 meters but it may be wrong.',None)

    def test_extraction_never_reads_gold_and_equation_recovery_is_question_bound(self):
        text = 'Work. Therefore, the width of the desk is 2 meters.'
        claim, _ = extract_claim(text)
        self.assertEqual(text[claim.start:claim.end],'Therefore, the width of the desk is 2 meters.')
        self.score('What is the width of the desk?', '2 m', text, 1)
        self.score('What is the width of the desk?', '3 m', text, 0)
        self.score('Calculate 11 + 4.', '15','11+4=15',1)
        self.score('Calculate 6 + 9.', '15','11+4=15',None)

    def test_v7_ledger_replay_remains_distinct_from_v6_and_groups(self):
        rows=[{'id':'test','question':'What is the width of the frame?', 'answer':'2','answer_unit':'m'}]
        contract={**settings(seed=42,attempts=2,max_tokens=4,token_budget=8,temperature=.7,top_p=.95),
                  'eos_ids':[9]}
        with tempfile.TemporaryDirectory() as root, RolloutStore(Path(root)/'rollouts.sqlite3', contract) as store:
            for index,value in enumerate((2,3),1):
                self.assertEqual(store.reserve('test',index)[0], 'reserved')
                text=f'The width of the frame is {value} meters.'
                sample=Generated(rows[0]['question'],[4],[5,9],text,text+'<EOS>')
                store.settle('test',index,generation_record(sample,[9],4))
            detailed=[]
            legacy,_=audit(rows,store)
            newer,_=audit(rows,store,reward_version=RECOVERED_REWARD_VERSION,on_reward=detailed.append)
        self.assertEqual(legacy['reward_version'],REWARD_VERSION)
        self.assertEqual(legacy['fully_scored_mixed_groups'],0)
        self.assertEqual(newer['fully_scored_mixed_groups'],1)
        self.assertEqual(newer['charged_tokens'],legacy['charged_tokens'])
        self.assertEqual([row['reward'] for row in detailed],[1,0])
        self.assertEqual([row['offline_scorer'] for row in detailed],[RECOVERED_REWARD_VERSION]*2)
        self.assertEqual(len(newer['reward_implementation_sha256']),64)
