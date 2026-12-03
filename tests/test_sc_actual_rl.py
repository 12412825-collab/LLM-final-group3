import json
from fractions import Fraction
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))

from sc_posttrain import (ACTUAL_POOL_SCOPE, actual_pool, arithmetic_tree, certify_rationale,
                          pinned_review_file, rft_terminal_targets, sha, source_scoped_box_final,
                          source_unit_after_box)
from sc_train import Example
from sta324.sc_sft_diagnostics import DOCUMENT_END, MASK, RAW_BODY, TURN_END


class ActualRLPreflightTest(unittest.TestCase):
    def test_rft_marginal_stop_uses_only_the_shifted_existing_native_end(self):
        tokenizer = SimpleNamespace(unk_token_id=-1, convert_tokens_to_ids={
            '<|im_end|>': 151645, '<|endoftext|>': 151643}.get)
        example = Example((3, 5, 151645), (-100, 5, 151645), (3,), 2, (MASK, RAW_BODY, TURN_END))
        proof = rft_terminal_targets([example], tokenizer)
        self.assertEqual(proof['stop_ids'], [151645, 151643])
        self.assertEqual(proof['positions'], [{'label_index':2,'predicting_logit_index':1,'label_id':151645,
                                               'assistant_labels':2,'prompt_labels_masked':1}])
        document = Example((3, 5, 151643), (-100, 5, 151643), (3,), 2, (MASK, RAW_BODY, DOCUMENT_END))
        with self.assertRaisesRegex(ValueError, 'existing shifted final native turn-end'):
            rft_terminal_targets([document], tokenizer)
        interior = Example((3, 151645, 5), (-100, 151645, 5), (3,), 2, (MASK, TURN_END, RAW_BODY))
        with self.assertRaisesRegex(ValueError, 'existing shifted final native turn-end'):
            rft_terminal_targets([interior], tokenizer)

    def test_independent_unit_exception_requires_one_correct_answer_and_explicit_target(self):
        question = 'A trip lasts half an hour. How many minutes long is the trip?'
        expected = ('numeric', Fraction(30))
        exact = r'The trip lasts \(\boxed{30}\) minutes.'
        self.assertTrue(source_unit_after_box(exact, question, expected))
        self.assertFalse(source_unit_after_box(exact.replace('minutes', 'seconds'), question, expected))
        self.assertFalse(source_unit_after_box(exact.replace('{30}', '{45}'), question, expected))
        self.assertFalse(source_unit_after_box(r'Answer: \boxed{45}.' + '\n' + exact, question, expected))
        self.assertFalse(source_unit_after_box(exact + ' Check again.', question, expected))
        self.assertFalse(source_unit_after_box(exact, 'How many seconds long is the trip?', expected))

    def test_independent_approval_pin_rejects_modified_file(self):
        with TemporaryDirectory() as dirpath:
            path = Path(dirpath) / 'review.jsonl'
            path.write_bytes(b'{}\n')
            pinned = (path, sha(path))
            self.assertEqual(pinned_review_file(pinned), b'{}\n')
            path.write_bytes(b'{"changed":true}\n')
            with self.assertRaisesRegex(ValueError, 'pinned SHA-256'):
                pinned_review_file(pinned)

    def test_scoped_intermediate_cannot_mask_another_terminal_claim(self):
        declarations = {'candidates': [{'type': 'numeric'}]}
        expected = ('numeric', Fraction(7))
        exact = 'The smaller container holds 3 units. The final answer is:\n\n' + r'\boxed{7}'
        self.assertTrue(source_scoped_box_final(exact, declarations, expected))
        self.assertFalse(source_scoped_box_final('Answer: 3.\n' + exact, declarations, expected))
        self.assertFalse(source_scoped_box_final('Answer is 3.\n' + exact, declarations, expected))
        self.assertFalse(source_scoped_box_final(r'\boxed{3}' + '\n' + exact, declarations, expected))
        self.assertFalse(source_scoped_box_final(exact, {'candidates': [{}, {}]}, expected))
        self.assertFalse(source_scoped_box_final(exact.replace('7', '8'), declarations, expected))

    def test_exact_displayed_chain_and_source_binding(self):
        attempts = (
            ('First 2 * 3 = 6. Then 6 + 1 = 7. Final answer: 7.', '2*3+1', 7, 'source_arithmetic_attested'),
            (r'Use \(\frac{3}{2} * 4 = 6\). Then \boxed{6}.', '3/2*4', 6, 'source_arithmetic_attested'),
            ('Use 9 - 4 = 5. Final answer: 5.', '2+3', 5, 'no_source_bound_root_equation'),
            ('Use 2+3=5. Also 8=9. Final answer: 5.', '2+3', 5, 'false_displayed_equality'),
            ('The final answer is 5.', '2+3', 5, 'missing_or_unparsed_asserted_equations'),
        )
        for completion, proof, outcome, status in attempts:
            with self.subTest(completion=completion):
                result, evidence = certify_rationale(completion, proof, Fraction(outcome))
                self.assertEqual(result, status)
                if status == 'source_arithmetic_attested':
                    self.assertTrue(evidence)
        with self.assertRaises(ValueError):
            arithmetic_tree('other_function(8)')

    def test_train_only_pool_requires_pinned_protection_and_no_true_duplicates(self):
        with TemporaryDirectory() as dirpath:
            lifecycle = Path(dirpath)
            approval = lifecycle / 'approved.json'
            approval.write_text(json.dumps({'status':'COURSE_SOURCE_VERIFIED','archive_sha256':'a'*64}), encoding='utf-8')
            pool = lifecycle / 'pool.jsonl'
            item = {'id':'toy-row','source_doc_id':'doc','cluster_id':'e'*64,'question':'What is 2 + 5?','answer':'7'}
            alias = {**item, 'id':'other-id','question':item['question'] + '\nOptions:\nA. 1\nB. 7'}
            pool.write_text('\n'.join(json.dumps(row) for row in (item,alias))+'\n', encoding='utf-8')
            manifest = lifecycle / 'manifest.json'
            record = {'schema_version':1,'status':ACTUAL_POOL_SCOPE,'archive_sha256':'a'*64,
                      'approval_sha256':sha(approval),'source_release_sha256':'c'*64,
                      'exclusion':{'ordinary_dev_excluded':True,'source_families_disjoint':True,
                                   'protected_manifest_sha256':'b'*64},
                      'files':{'pool.jsonl':{'rows':2,'sha256':sha(pool)}}}
            manifest.write_text(json.dumps(record), encoding='utf-8')
            args = SimpleNamespace(prepared=lifecycle, approval=approval, pool_manifest_sha256=sha(manifest),
                                   questions=1, seed=42)
            rows, receipt = actual_pool(args)
            self.assertEqual((rows, receipt['canonical_eligible_rows']), ([item], 1))
            args.questions = 2
            with self.assertRaisesRegex(ValueError, 'canonical questions'):
                actual_pool(args)
            record['exclusion']['ordinary_dev_excluded'] = 'true'
            manifest.write_text(json.dumps(record), encoding='utf-8')
            args.questions, args.pool_manifest_sha256 = 1, sha(manifest)
            with self.assertRaisesRegex(ValueError, 'holdout exclusion'):
                actual_pool(args)
