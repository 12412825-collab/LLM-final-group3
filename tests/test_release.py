import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sta324_checks.verifiers import make_span, source_hash, verify
from sta324_release.release import build_labels, validate_case, compact_source_solution


class ToyTokenizer:
    """Only a boundary/label fixture; never represents the course tokenizer."""
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        prefix = "User:" + messages[0]["content"] + "\nAnswer:"
        return prefix if add_generation_prompt else prefix + messages[-1]["content"] + "\x03\n"

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


def bound_fixture():
    text = "One unit is 2 meters. Convert 3 units. 3 times 2 is 6 meters."
    q=make_span(text,0,37);s=make_span(text,38,len(text));a=make_span(text,text.index("6 meters"),text.index("6 meters")+1)
    spec={"kind":"unit_scale","parameters":{"quantity":3,"factor":2},"source_reference_value":"6",
          "binding":{"document_sha256":source_hash(text),"question_span_sha256":[q['sha256']],"condition_spans":[q],
                     "condition_mapping_reviewed_by_automated_analyst":True},"assumptions":[],"absolute_tolerance":"0"}
    record={"candidate_id":"fixture","source_original_text":text,"source_text_hash":source_hash(text),
            "question":{"text":q['text'],"spans":[q]},"solution":{"text":s['text'],"spans":[s]},
            "source_answer":{"text":a['text'],"spans":[a],"normalized_value":"6"},
            "verification_spec":spec,"verification":verify(spec,text,[q]),"automated_review":{"is_human":False},
            "usage":{"development_only":True,"exportable_demo_pair":True}}
    return record


class ReleaseGateTests(unittest.TestCase):
    def test_correct_bound_fixture_is_exportable(self):
        self.assertEqual(validate_case(bound_fixture(),"demo"),[])

    def test_stale_pass_does_not_override_changed_math_spec(self):
        r=bound_fixture();r['verification_spec']['parameters']['factor']=7
        self.assertIn("INDEPENDENT_VERIFIER_REPLAY_FAILED",validate_case(r,"demo"))

    def test_hallucinated_cot_fails_projection(self):
        r=bound_fixture();r['solution']['text'] += " Invented independent step."
        self.assertIn("SOLUTION:PROJECTION_CHANGES_CONTENT",validate_case(r,"demo"))

    def test_answer_swap_fails_export_even_with_old_status(self):
        r=bound_fixture();r['source_answer']['normalized_value']='999'
        self.assertIn("EXPORTED_ANSWER_DIFFERS_FROM_VERIFIED_SOURCE_REFERENCE",validate_case(r,"demo"))

    def test_old_dev_is_protected_also_from_demo_pairs(self):
        r=bound_fixture();r['usage']['must_not_enter_train']=True
        self.assertIn("PROTECTED_PRIOR_DEV_SOURCE",validate_case(r,"demo"))

    def test_no_human_signature_required_but_origin_required(self):
        r=bound_fixture();r['automated_review']={}
        self.assertIn("AUTOMATION_ORIGIN_MISSING",validate_case(r,"demo"))

    def test_missing_release_ledger_not_silently_approved(self):
        self.assertIn("FINAL_GROUP_SPLIT_MISSING",validate_case(bound_fixture(),"release"))

    def test_control_probe_cannot_enter_sft_export(self):
        r=bound_fixture();r['data_role']='CONTROL_ONLY'
        self.assertIn('DIAGNOSTIC_CONTROL_NOT_TRAINING_DATA',validate_case(r,'demo'))


class SupervisionBoundaryTests(unittest.TestCase):
    def test_prompt_mask_eos_supervision_and_template_newline(self):
        r=build_labels(ToyTokenizer(),[{"role":"user","content":"3*2?"},{"role":"assistant","content":"\\boxed{6}"}],{3},100)
        self.assertTrue(all(x==-100 for x in r['labels'][:r['prompt_tokens']]))
        self.assertEqual(r['labels'][r['end_position']],3)
        self.assertEqual(r['labels'][-1],-100)
        self.assertEqual(r['masked_template_suffix_tokens'],1)

    def test_target_never_silently_truncated(self):
        with self.assertRaisesRegex(ValueError,"WOULD_TRUNCATE"):
            build_labels(ToyTokenizer(),[{"role":"user","content":"3*2?"},{"role":"assistant","content":"\\boxed{6}"}],{3},5)

    def test_missing_answer_box_is_not_filled(self):
        with self.assertRaisesRegex(ValueError,"FINAL_ANSWER_BOX_MISSING"):
            build_labels(ToyTokenizer(),[{"role":"user","content":"3*2?"},{"role":"assistant","content":"I am unsure"}],{3},100)

    def test_unrecognized_stop_is_failure(self):
        with self.assertRaisesRegex(ValueError,"NO_ACCEPTED_TERMINATOR"):
            build_labels(ToyTokenizer(),[{"role":"user","content":"3*2?"},{"role":"assistant","content":"\\boxed{6}"}],{4},100)


class SourceFormattingTests(unittest.TestCase):
    def test_answer_header_removed_but_math_and_audit_retained(self):
        raw='**Answer:** C. 27\n\n**Solution:**\n36 * 14 / 8 = 63.\n63 - 36 = 27.\n---\n'
        out,changes=compact_source_solution(raw)
        self.assertIn('36 * 14 / 8 = 63.',out)
        self.assertNotIn('**Answer:**',out)
        self.assertEqual(len(changes),3)
        self.assertTrue(all(x['original']==raw[x['start']:x['end']] for x in changes))

    def test_unmatched_delimiter_fixed_without_changing_expression(self):
        out,changes=compact_source_solution('The value is \\(2/7$.\n')
        self.assertEqual(out,'The value is \\(2/7\\).')
        self.assertEqual(changes[0]['operation'],'repair_inline_math_closing_delimiter')

    def test_money_text_not_treated_as_latex(self):
        raw='Cost is $50 and the answer follows from 25 + 25.\n'
        out,changes=compact_source_solution(raw)
        self.assertEqual(out,raw.strip());self.assertEqual(changes,[])


if __name__ == '__main__':
    unittest.main()
