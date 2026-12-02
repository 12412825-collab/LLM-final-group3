"""Synthetic cases for strict source anchoring and independent proof replay."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

from sta324_checks.verifiers import make_span
from sta324_checks.v2_source_review import numeric_trace, project, scalar, select_proof, select_reference, sentence_value


class SourceReviewTests(unittest.TestCase):
    def fixture(self, statements, *, computed='9'):
        question = 'A notebook has stickers distributed equally. How many pages?'
        source = '\n'.join([question,*statements])
        bounds = [make_span(source,source.index(line),source.index(line)+len(line)) for line in statements]
        projection = {'question':project(source,[make_span(source,0,len(question))]),'answer_spans':bounds[:1],
                      'inline_answer_spans':[],'answer_section_spans':[],'solution_spans':bounds[1:]}
        model = {'family':'equal_groups_count','target_span':{'text':'How many pages?'},'output_units':'pages',
                 'computed':computed,'quantities':{'items':{'value':'54','unit':'1'},'per_page':{'value':'6','unit':'1'}},
                 'target_expression':[['div','items','per_page']]}
        return source,projection,model

    def test_reference_does_not_select_the_computed_number(self):
        source,projection,model = self.fixture(['Answer: 8 pages','Therefore, there are 9 pages.'])
        found = select_reference(source,projection,model)
        self.assertEqual(found['status'],'CONFLICTING_SAME_TARGET_SOURCE_VALUES')
        self.assertEqual({match['value'] for match in found['matches']},{'8','9'})
        model['computed'] = '8'
        self.assertEqual(select_reference(source,projection,model),found)

    def test_incomplete_or_wrong_proof_never_promoted_by_a_correct_answer(self):
        source,projection,model = self.fixture(['Answer: 9 pages',r'\(54 \div 7 = 9\)'])
        self.assertEqual(select_reference(source,projection,model)['reference']['value'],'9')
        self.assertEqual(select_proof(source,projection,model)['status'],'SOURCE_COT_UNSUPPORTED')
        source,projection,model = self.fixture(['Answer: 9 pages',r'\(54 \div 6 = 9\)'])
        proof = select_proof(source,projection,model)
        self.assertEqual(proof['status'],'SOURCE_COT_SUPPORTED_BOUNDED')
        self.assertEqual(project(source,proof['spans'])['text'],r'\(54 \div 6 = 9\)')

    def test_scalar_units_are_not_interchangeable(self):
        self.assertEqual(scalar(r'11 \frac{1}{2} feet','ft'),('23/2','feet'))
        self.assertIsNone(scalar('11 meters','ft'))
        self.assertEqual(scalar('$18 per share','dollars per share'),('18','dollars per share'))

    def test_decimal_source_equation_uses_exact_lexeme(self):
        value,_ = numeric_trace('0.10000000000000001 + 0.1')
        self.assertEqual(str(value),'20000000000000001/100000000000000000')

    def test_percentage_decrease_magnitude_is_distinct_from_signed_change(self):
        source = 'Therefore, the percentage decrease is 38%.'
        self.assertEqual(sentence_value(source,'percent',{'decrease'}),('38','%'))
        self.assertEqual(sentence_value(source,'percent',{'change'},signed_percentage=True),('-38','%'))

    def test_changed_byte_offset_rejected(self):
        source='一个+二'
        given = dict(make_span(source,2,3),byte_start=2,byte_end=3)
        with self.assertRaises(ValueError):
            project(source,[given])


if __name__=='__main__':
    unittest.main()
