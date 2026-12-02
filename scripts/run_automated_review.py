"""Execute a source-bound automated review batch using isolated question-only input."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from sta324_checks import question_models
from sta324_checks import source_model_audit as math_audit
from sta324_checks.verifiers import make_span, source_hash, verify


POLICY = 'sta324-automatic-evidence-review-v1'
BOUNDARY = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+)?(?:\*{1,2})?(?:the[ \t]+)?(?P<label>correct answer(?: is)?|final answer|"
    r"answer|worked solution|solution|notes to students|comments?|related topics|recommended videos)"
    r"(?:\*{1,2})?[ \t]*(?::|$)", re.M | re.I,
)
EXPLICIT_TARGET = re.compile(r"\?|\b(?:calculate|find|determine|convert|prove|evaluate|solve|show|graph|give|expand|list|write|simplify|identify|divide|multiply|add|express|compute|factor|greatest|least|sum|difference|product)\b", re.I)
CONTEXT = re.compile(r"\b(?:in (?:the )?figure given|(?:the following|the provided|the given) (?:figures?|(?:Venn )?diagram)|the diagram above|the graph above|problem statement here|in the diagram below|the table above)\b", re.I)
UNSAFE_QUESTION = re.compile(r"<\|[^<>\n]*\|>|</?think>|\[\s*[xX]\s*\]", re.I)
EMBEDDED_WORK = re.compile(r"\b(?:the correct answer is|the answer is|step-by-step solution|solving for.{0,35}we get)\b|(?:^|\n)\s*(?:-\s*)?\*\*query by|(?:^|\n)\s*to verify the parametric solution",re.I|re.S)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_rows(path):
    with path.open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream]


def write_rows(path, data):
    with path.open('wb') as stream:
        for row in data:
            stream.write((json.dumps(row, ensure_ascii=False, sort_keys=True)+'\n').encode('utf-8'))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2)+'\n', encoding='utf-8')


def check_part(source, original):
    spans = []
    for given in original['spans']:
        left, right = given['start'], given['end']
        span = make_span(source, left, right)
        if (span['sha256'] != given['sha256'] or given.get('byte_start') != len(source[:left].encode())
                or given.get('byte_end') != len(source[:right].encode())):
            raise ValueError('Candidate source span SHA/UTF-8 offsets disagree')
        spans.append(span)
    if '\n\n'.join(span['text'] for span in spans) != original['text']:
        raise ValueError('Candidate projection differs from original spans')
    return spans


def boundary(candidate, doc):
    source = doc['text']
    info = candidate['source']
    if doc['document_id'] != candidate['document_id'] or source_hash(source) != info['source_text_sha256']:
        raise ValueError(f"Candidate document provenance differs for {candidate['candidate_id']}")
    parts = {key: check_part(source, candidate[key]) for key in ('question', 'solution', 'answer', 'final_answer')}
    clean = []
    stripped = []
    inline_answer = []
    for part in parts['question']:
        marker = BOUNDARY.search(part['text'])
        if marker is not None:
            at = part['start'] + marker.start()
            stripped.append(make_span(source, at, part['end']))
            tail = part['text'][marker.end():]
            if re.search(r'answer', marker['label'], re.I) and tail.strip():
                m = re.match(r'\s*(\S[^\n]*?)\s*(?:\n|\Z)', tail)
                if m:
                    inline_answer.append(make_span(source, part['start']+marker.end()+m.start(1), part['start']+marker.end()+m.end(1)))
            root = source[part['start']:at].rstrip()
            if root:
                clean.append(make_span(source, part['start'], part['start']+len(root)))
            break
        clean.append(part)
    question = '\n\n'.join(span['text'] for span in clean)
    bad = []
    if not question or not EXPLICIT_TARGET.search(question):
        bad.append('NO_EXPLICIT_QUESTION_TARGET')
    if CONTEXT.search(question):
        bad.append('EXTERNAL_FIGURE_OR_LINK_DEPENDENCY')
    if UNSAFE_QUESTION.search(question) or EMBEDDED_WORK.search(question):
        bad.append('ANSWER_OR_CONTROL_MARKER_REMAINS_IN_QUESTION')
    if any(max(q['start'], answer['start']) < min(q['end'], answer['end']) for q in clean for answer in parts['final_answer']):
        bad.append('EXTRACTED_FINAL_SPAN_OVERLAPS_QUESTION')
    return {
        'status': 'BOUNDARY_SCREEN_PASSED' if not bad else 'BOUNDARY_SCREEN_BLOCKED',
        'question': question, 'question_spans': clean, 'solution_spans': parts['solution'],
        'answer_section_spans': parts['answer'], 'answer_spans': parts['final_answer'],
        'inline_answer_spans': inline_answer, 'removed_question_tail_spans': stripped,
        'reason_codes': bad, 'hash_offsets_checked': sum(map(len,parts.values())),
        'source_identity_status': info.get('identity_status'),
    }


def isolated_process(rows, out):
    input_path = out/'question-only-input.jsonl'
    write_rows(input_path, rows)
    isolated_env = {key:os.environ[key] for key in ('SYSTEMROOT','WINDIR') if key in os.environ}
    executable = Path(question_models.__file__).resolve()
    with TemporaryDirectory() as workdir:
        execution = subprocess.run([sys.executable,'-I',str(executable)], input=input_path.read_bytes(),
                                   check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   cwd=workdir, env=isolated_env)
    output_path = out/'question-only-output.jsonl'
    output_path.write_bytes(execution.stdout)
    results = read_rows(output_path)
    if len(results) != len(rows) or [item['job_id'] for item in rows] != [item['job_id'] for item in results]:
        raise ValueError('Isolated worker output did not match submitted jobs')
    write_json(out/'question-only-execution.json', {
        'mode':'fresh deterministic process, isolated Python environment and empty working directory',
        'paths_shared_with_worker':['worker source code only'], 'input_fields':['job_id','question'],
        'provided_reference_answers':False, 'provided_source_documents':False,
        'statistical_independence_or_external_model_claimed':False, 'exit_code':execution.returncode,
        'worker_id':question_models.VERSION,'worker_sha256':sha(executable),
        'input_sha256':sha(input_path),'output_sha256':sha(output_path),'jobs':len(rows),
        'statuses':dict(Counter(result['model']['status'] for result in results)),
    })
    return results


def prepare(task_dir, out):
    jobs = read_rows(task_dir/'review_jobs.jsonl')
    original_prompts = {item['job_id']:item['question'] for item in read_rows(task_dir/'question_only_solver_jobs.jsonl')}
    if len(jobs)!=len(original_prompts) or len({job['job_id'] for job in jobs}) != len(jobs):
        raise ValueError('Jobs manifest and question-only queue differ or contain duplicates')
    projections = []
    for job in jobs:
        candidate = job['candidate']
        if original_prompts[job['job_id']] != candidate['question']['text']:
            raise ValueError('Supplied worker question differs from source review question')
        source_path = (task_dir/job['source_file']).resolve()
        if source_path.parent != (task_dir/'sources').resolve():
            raise ValueError('Source file is outside the task source directory')
        doc = json.loads(source_path.read_text(encoding='utf-8'))
        projection = boundary(candidate, doc)
        projections.append({'job_id':job['job_id'],'candidate_id':candidate['candidate_id'],
                            'source_file':job['source_file'],'source_file_sha256':sha(source_path),
                            'source_text_hash':candidate['source']['source_text_sha256'], **projection})
    write_rows(out/'source-boundary-audit.jsonl', projections)
    eligible = [{'job_id':row['job_id'],'question':row['question']} for row in projections if row['status']=='BOUNDARY_SCREEN_PASSED']
    isolated_process(eligible, out)


def as_part(source, spans):
    return {'text':'\n\n'.join(source[span['start']:span['end']] for span in spans),'spans':spans,
            'projection':'verbatim_source_segments_joined_by_blank_lines'}


def adjudicate(task_dir, out, protocol, supplemental_path=None):
    boundaries = {row['job_id']:row for row in read_rows(out/'source-boundary-audit.jsonl')}
    models = {row['job_id']:row['model'] for row in read_rows(out/'question-only-output.jsonl')}
    job_file = task_dir/'review_jobs.jsonl'
    ledgers, exports = [], []
    protocol_sha = sha(protocol)
    supplemental = {r['job_id']:r for r in read_rows(supplemental_path)} if supplemental_path else {}
    for job in read_rows(job_file):
        cand = job['candidate']
        job_id = job['job_id']
        project = boundaries[job_id]
        blind = models.get(job_id,{'status':'NOT_DISPATCHED_SOURCE_BOUNDARY_BLOCKED'})
        source_file = (task_dir/job['source_file']).resolve()
        if sha(source_file) != project['source_file_sha256']:
            raise ValueError('Source file changed between independent stages')
        source = json.loads(source_file.read_text(encoding='utf-8'))['text']
        case = {'schema_version':'sta324.automated.review.v1','job_id':job_id,'candidate_id':cand['candidate_id'],
                'source_text_hash':project['source_text_hash'],'document_id':cand['document_id'],
                'source':cand['source'],'review_origin':'automated','is_human':False,
                'protocol_sha256':protocol_sha,'worker_id':question_models.VERSION,'checker_version':math_audit.VERSION,
                'source_projection':project,'question_only_model':blind,'verification':None,
                'short_target_supported':False,'source_cot_supported':False,'protected_split_checked':False,
                'confidence_probability':None,'training_target_contains_review_text':False,
                'seen_development_case':True,'eligible_for_new_blind_dev':False}
        reasons = list(project['reason_codes'])
        if blind['status']=='ASSUMPTION_UNRESOLVED':
            case['disposition'] = 'ASSUMPTION_UNRESOLVED'
            reasons.append(blind['reason'])
        elif blind['status']!='MODELED':
            case['disposition'] = 'ASSUMPTION_UNRESOLVED' if 'EXTERNAL_FIGURE_OR_LINK_DEPENDENCY' in reasons else 'UNSUPPORTED'
            if not reasons:
                reasons.append(blind.get('reason','MODEL_NOT_DISPATCHED'))
        else:
            references = math_audit.select_reference(source,project,blind)
            case['source_reference_replay'] = references
            if references['status']!='BOUND_EXPLICIT_SOURCE_TARGET':
                case['disposition']='UNSUPPORTED'
                reasons.append(references['status'])
                if blind['family']=='equal_stamps':
                    reasons.append('SOURCE_ANSWER_EVALUATES_DATA_SUFFICIENCY_RATHER_THAN_NUMERIC_TARGET')
            else:
                q_spans = project['question_spans']
                bound = math_audit.math_bindings(source,q_spans,blind)
                assumptions = [{'kind':'standard_convention','name':name} for name in blind['conventions']]
                spec = {'kind':'question_only_typed','question_model':blind,'math_bindings':bound,
                        'source_reference_value':references['normalized_value'],
                        'source_reference_spans':[references['answer_span']],
                        'absolute_tolerance':math_audit.tolerance_for(blind['family']),'assumptions':assumptions,
                        'binding':{'document_sha256':project['source_text_hash'],
                                   'question_span_sha256':[span['sha256'] for span in q_spans],
                                   'condition_spans':bound['constraints'],
                                   'condition_mapping_reviewed_by_automated_analyst':True}}
                result = verify(spec, source, q_spans)
                if result['decision']=='BINDING_REJECT':
                    raise ValueError(f"Confirmed source/model binding could not replay for {job_id}: {result.get('reason')}")
                case['verification_spec'] = spec
                case['verification'] = result
                case['disposition'] = result['decision']
                if result['decision']=='AUTO_VERIFIED':
                    proof_spans, edits = math_audit.project_compact_proof(source,references['solution_spans'],blind)
                    proof = as_part(source,proof_spans)
                    cot = math_audit.check_proof(blind,proof['text'])
                    cot['source_projection_edits'] = edits
                    source_cot_ok = cot['status']=='SOURCE_COT_SUPPORTED_BOUNDED'
                    case['short_target_supported'] = True
                    case['source_cot_supported'] = source_cot_ok
                    case['source_cot_audit'] = cot
                    if not source_cot_ok:
                        reasons.append('SHORT_ONLY_SOURCE_PROOF_UNSUPPORTED')
                    exports.append({
                        'schema_version':'sta324.real-casebook.v1','candidate_id':cand['candidate_id'],
                        'review_id':job_id,'document_id':cand['document_id'],'source_text_hash':project['source_text_hash'],
                        'source_original_text':source,'source':cand['source'],'question':as_part(source,q_spans),
                        'solution':proof if source_cot_ok else as_part(source,[]),
                        'source_answer':{**as_part(source,[references['answer_span']]),'normalized_value':references['normalized_value'],
                                         'normalization_origin':'deterministic_same_target_source_anchor'},
                        'verification_spec':spec,'verification':result,'source_cot_audit':cot,
                        'automated_review':{'review_origin':'automated','is_human':False,'math_review':result['decision'],
                                            'source_projection_review':'verbatim_spans_hash_verified','task_fit':'numeric_word_problem',
                                            'relation_family':blind['family'],'checker_version':math_audit.VERSION},
                        'usage':{'development_only':True,'eligible_for_new_dev':False,'exportable_demo_pair':source_cot_ok,
                                 'short_target_supported':True,'source_cot_supported':source_cot_ok,'formal_training_release':False},
                    })
                elif result['decision']=='SOURCE_ERROR_REJECT':
                    reasons.append('SOURCE_TARGET_DISAGREES_WITH_BOUND_MODEL')
        if extra := supplemental.pop(job_id, None):
            if (extra['candidate_id']!=cand['candidate_id'] or extra['source_text_sha256']!=project['source_text_hash']
                    or extra['archive_id']!=cand['source']['archive_id'] or extra['review_origin']!='automated_not_human'
                    or extra['decision'] not in {'SOURCE_ERROR_REJECT','ASSUMPTION_UNRESOLVED','UNSUPPORTED'}
                    or case['disposition']=='AUTO_VERIFIED'):
                raise ValueError(f'Supplemental reviewer evidence is not compatible with {job_id}')
            for key, spans in extra.items():
                if key.endswith('_spans'):
                    for part in spans:
                        if make_span(source,part['start'],part['end'])['sha256']!=part['sha256']:
                            raise ValueError(f'Supplemental source span does not replay for {job_id}')
            case['supplemental_automated_receipt'] = extra
            case['disposition'] = extra['decision']
            reasons.append(extra['reason'])
        case['reasons_nonexclusive'] = reasons
        if case['disposition']=='AUTO_VERIFIED':
            primary = 'MATCHED_PAIR_CANDIDATE' if case['source_cot_supported'] else 'SHORT_ONLY_CANDIDATE'
        elif case['disposition']=='SOURCE_ERROR_REJECT':
            primary = 'DEMONSTRATED_SOURCE_ERROR'
        elif case['disposition']=='ASSUMPTION_UNRESOLVED':
            primary = 'UNRESOLVED_SEMANTIC_OR_CONTEXT_CONDITION'
        elif blind['status']=='NOT_DISPATCHED_SOURCE_BOUNDARY_BLOCKED':
            primary = 'SOURCE_BOUNDARY_SCREEN_BLOCKED'
        elif blind['status']!='MODELED':
            primary = 'QUESTION_MODEL_UNSUPPORTED'
        else:
            primary = 'NO_REPLAYABLE_SAME_TARGET_SOURCE_VALUE'
        case['primary_outcome'] = primary
        ledgers.append(case)
    if supplemental:
        raise ValueError('Supplemental evidence contains jobs outside the audited batch')
    write_rows(out/'review-ledger.jsonl',ledgers)
    write_rows(out/'accepted-casebook.jsonl',exports)
    summary = {
        'state':'AUTOMATED_REVIEW_EXECUTED','policy_id':POLICY,'review_origin':'automated','is_human':False,
        'input_job_sha256':sha(job_file),'review_protocol_sha256':protocol_sha,
        'jobs_processed':len(ledgers),'distinct_documents':len({row['document_id'] for row in ledgers}),
        'source_boundary_counts':dict(Counter(row['source_projection']['status'] for row in ledgers)),
        'source_spans_replayed':sum(row['source_projection']['hash_offsets_checked'] for row in ledgers),
        'question_only_worker_jobs':len(models),'question_only_model_counts':dict(Counter(m['status'] for m in models.values())),
        'primary_outcomes_exclusive':dict(Counter(row['primary_outcome'] for row in ledgers)),
        'dispositions':dict(Counter(row['disposition'] for row in ledgers)),
        'reasons_nonexclusive':dict(Counter(reason for row in ledgers for reason in row['reasons_nonexclusive'])),
        'matched_pair_candidates_before_protection':sum(row['source_cot_supported'] for row in ledgers),
        'short_only_candidates_before_protection':sum(row['short_target_supported'] and not row['source_cot_supported'] for row in ledgers),
        'accepted_families_before_protection':dict(Counter(row['automated_review']['relation_family'] for row in exports)),
        'full_protection_replay_is_later_gate':True,'release_rows_emitted_here':0,
        'supplemental_evidence_sha256':sha(supplemental_path) if supplemental_path else None,
    }
    assert sum(summary['primary_outcomes_exclusive'].values())==len(ledgers)
    summary['output_sha256'] = {name:sha(out/name) for name in (
        'source-boundary-audit.jsonl','question-only-input.jsonl','question-only-output.jsonl',
        'question-only-execution.json','review-ledger.jsonl','accepted-casebook.jsonl')}
    write_json(out/'summary.json',summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=Path(__file__).resolve().parents[1]/'prompts'/'AUTOMATED_REVIEW_PROTOCOL.md')
    parser.add_argument('--supplemental-evidence', type=Path)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise ValueError('Preserve earlier review receipts; use a new output directory')
    args.out.mkdir(parents=True)
    prepare(args.jobs, args.out)
    summary = adjudicate(args.jobs, args.out, args.protocol,args.supplemental_evidence)
    print(json.dumps(summary,ensure_ascii=True,indent=2))


if __name__ == '__main__':
    main()
