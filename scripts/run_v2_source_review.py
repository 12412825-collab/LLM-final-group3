"""Run v2 route A on private candidate batches with a question-only worker."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
POLICY = 'sta324-automatic-evidence-review-v2'
QUESTION_TAIL = re.compile(r"(?im)^\s*(?:(?:#{1,6}\s*)|(?:\*\*)?)(?:correct answer|final answer|the answer|worked solution|solution|best responses?|view solution|comments?|recommended videos?)\s*(?:\*\*)?\s*(?::|$)")
INLINE_UNSAFE = re.compile(r"(?i)\b(?:the correct answer is|the answer is|the solution is|we (?:get|obtain)\b.{0,30}=)|<\|[^<>\n]*\|>|\[\s*[xX]\s*\]")
SOURCE_FIELDS = ('answer_spans','inline_answer_spans','answer_section_spans','solution_spans')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_rows(path):
    with path.open(encoding='utf-8-sig') as stream:
        yield from (json.loads(line) for line in stream)


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True)+'\n').encode('utf-8')


def write_rows(path, data):
    with path.open('xb') as stream:
        for value in data:
            stream.write(json_bytes(value))


def write_object(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2)+'\n', encoding='utf-8')


def activate_code(baseline_worktree=None):
    sys.path.insert(0, str(ROOT/'src'))
    if baseline_worktree:
        sys.path.append(str(baseline_worktree/'src'))
        sys.path.append(str(baseline_worktree/'scripts'))
        import sta324_checks

        sta324_checks.__path__.insert(0, str(ROOT/'src'/'sta324_checks'))


def question_worker():
    """The process receives IDs and cleaned questions on stdin, plus public code."""
    activate_code()
    from sta324_checks.math_ir_v2 import model

    for line in sys.stdin.buffer:
        item = json.loads(line)
        if set(item)!= {'job_id','question'}:
            raise ValueError('question-only worker received fields outside its evidence boundary')
        result = model(item['question'])
        sys.stdout.buffer.write(json_bytes({'job_id':item['job_id'],'model':result}))


def isolated_process(given, out):
    from sta324_checks import math_ir_v2

    worker = Path(__file__).resolve()
    q_file = out/'question-only-input.jsonl'
    result_file = out/'question-only-output.jsonl'
    write_rows(q_file, given)
    env = {key:os.environ[key] for key in ('SYSTEMROOT','WINDIR') if key in os.environ}
    with TemporaryDirectory() as workdir:
        translation = subprocess.run([sys.executable,'-I',str(worker),'--worker'], input=q_file.read_bytes(),
                                     capture_output=True, env=env, cwd=workdir)
    if translation.returncode:
        raise ValueError('isolated question worker failed: '+translation.stderr.decode('utf-8',errors='replace')[-2000:])
    result_file.write_bytes(translation.stdout)
    results = list(read_rows(result_file))
    if [row['job_id'] for row in given] != [row['job_id'] for row in results]:
        raise ValueError('isolated questions and responses disagree')
    receipt = {'input_fields':['job_id','question'],'code_sha256':sha(worker),
               'model_code_sha256':sha(Path(math_ir_v2.__file__)),'inputs_sha256':sha(q_file),'outputs_sha256':sha(result_file),
               'jobs':len(given),'exit_code':translation.returncode,
               'reference_answers_visible':False,'source_documents_visible':False,
               'external_model_used':False,'new_process_and_empty_working_directory':True}
    write_object(out/'question-only-execution.json',receipt)
    return {item['job_id']:item['model'] for item in results},receipt


def source_position(source):
    return source.get('archive_row') or source.get('source_row')


def archive_assets(archive, approval_file, requested):
    """Revalidate all raw member bytes and load only requested private documents."""
    from sta324 import sft

    approval = sft._approval(approval_file)
    archive_hash = sha(archive)
    if archive_hash != approval['archive_sha256']:
        raise ValueError('course archive checksum differs from certification')
    requested = set(requested)
    if not all(type(ordinal) is int and ordinal>0 for ordinal in requested):
        raise ValueError('record has no valid physical one-based archive ordinal')
    docs, member_hash, count = {}, hashlib.sha256(), 0
    member = approval['records_member']
    with ZipFile(archive) as package, package.open(member) as stream:
        if package.namelist().count(member)!=1:
            raise ValueError('certified training member is not unique')
        for count, line in enumerate(stream,1):
            member_hash.update(line)
            if count not in requested:
                continue
            data = json.loads(line, object_pairs_hook=sft._unique_keys, parse_constant=sft._reject_constant)
            if data.get('split') not in (None,'train','training') or sft.EVALUATION_MARKERS.intersection(data):
                raise ValueError(f'not a course training source at row {count}')
            docs[count] = data
    member_digest = member_hash.hexdigest()
    if count!=approval['records_count'] or member_digest!=approval['records_sha256'] or requested!=set(docs):
        raise ValueError('certified archive member count or digest differs')
    return docs, {'archive_sha256':archive_hash,'member_sha256':member_digest,'archive_rows':count,'sources_replayed':len(docs)}


def read_task_jobs(task_path):
    review_file = task_path/'review_jobs.jsonl'
    solver_file = task_path/'question_only_solver_jobs.jsonl'
    jobs = list(read_rows(review_file))
    solver_prompts = {item['job_id']:item['question'] for item in read_rows(solver_file)}
    if len(jobs)!=len(solver_prompts) or len({job['job_id'] for job in jobs}) != len(jobs):
        raise ValueError('frozen review and question-only lists differ or duplicate IDs')
    for item in jobs:
        candidate = item['candidate']
        if candidate['question']['text']!=solver_prompts[item['job_id']]:
            raise ValueError('queue question differs from frozen source projection')
        item['source'] = candidate['source']
        item['candidate_id'] = candidate['candidate_id']
        item['document_id'] = candidate['document_id']
        item['source_dir'] = task_path
    return jobs, {'frozen_tasks_sha256':sha(review_file),'frozen_questions_sha256':sha(solver_file)}


def read_unsupported(path, casebook_path):
    casebook = {item['candidate_id']:item for item in read_rows(casebook_path)} if casebook_path else {}
    jobs = []
    for entry in read_rows(path):
        if entry['disposition']!='QUARANTINE_UNSUPPORTED':
            continue
        item = entry['review']
        previous = item.get('source_projection')
        original = casebook.get(item['candidate_id'])
        if previous is None and original:
            previous = {'question_spans':original['question']['spans'],'solution_spans':original['solution']['spans'],
                        'answer_spans':original['source_answer']['spans'],'inline_answer_spans':[],
                        'answer_section_spans':[],'reason_codes':[]}
        jobs.append({'job_id':item.get('job_id',item['candidate_id']),'candidate_id':item['candidate_id'],
                     'document_id':item.get('document_id') or item['source'].get('archive_id') or (original or {}).get('document_id'),'source':item['source'],
                     'previous_projection':previous,'source_text_hash':item['source_text_hash']})
    return jobs, {'prior_quarantine_sha256':sha(path),'prior_casebook_sha256':sha(casebook_path) if casebook_path else None}


def check_archived_source(job, raw):
    from sta324 import sc_data
    from sta324_checks.verifiers import source_hash

    expected = job['source']
    doc_id = expected.get('archive_id') or job['document_id']
    warc = sc_data.get_warc_id(raw)
    original_hash = source_hash(raw['text'])
    supplied_hash = expected.get('source_text_sha256') or job.get('source_text_hash')
    if (doc_id!=raw['id'] or not warc or sc_data._warc_record_key(warc)!=sc_data._warc_record_key(expected.get('warc_id'))
            or not supplied_hash or supplied_hash!=original_hash):
        raise ValueError(f"supplied source identity or text differs from certified archive at {job['candidate_id']}")
    return original_hash


def clip_question(projected, text):
    from sta324_checks.verifiers import make_span
    from sta324_checks.v2_source_review import project

    spans = []
    questions = project(text, projected['question_spans'])
    for span in questions['spans']:
        if marker:=QUESTION_TAIL.search(span['text']):
            kept = span['text'][:marker.start()].rstrip()
            if kept:
                spans.append(make_span(text,span['start'],span['start']+len(kept)))
            break
        spans.append(span)
    return project(text,spans)


def prepare(job, raw):
    from sta324_checks.v2_source_review import project

    source_hash = check_archived_source(job, raw)
    original = raw['text']
    if 'candidate' in job:
        from run_automated_review import boundary

        source_file = (job['source_dir']/job['source_file']).resolve()
        if source_file.parent != (job['source_dir']/'sources').resolve():
            raise ValueError('frozen source file falls outside its sources directory')
        doc = json.loads(source_file.read_text(encoding='utf-8'))
        if doc['text']!=original:
            raise ValueError('frozen source document differs from certified training archive')
        previous = boundary(job['candidate'], doc)
    else:
        previous = job['previous_projection']
    if not previous:
        return {'source_text_hash':source_hash,'source_projection':None,'reason_codes':['NO_SOURCE_BOUND_PROJECTION']}
    question = clip_question(previous, original)
    projection = {field:project(original,previous.get(field,[]))['spans'] for field in SOURCE_FIELDS}
    projection['question'] = question
    reasons = list(previous.get('reason_codes',[]))
    target_text = question['text']
    if not target_text:
        reasons.append('NO_CLEAN_QUESTION_STEM')
    elif INLINE_UNSAFE.search(target_text):
        reasons.append('SOURCE_SOLUTION_CUE_REMAINS_IN_QUESTION')
    if any(max(q['start'],a['start'])<min(q['end'],a['end']) for q in question['spans'] for role in SOURCE_FIELDS for a in projection[role]):
        reasons.append('QUESTION_AND_ANSWER_OR_REASONING_OVERLAP')
    if any(not question['spans'] or span['start'] < question['spans'][0]['start'] for field in ('answer_spans','inline_answer_spans') for span in projection[field]):
        reasons.append('ANSWER_ANCHOR_PRECEDES_QUESTION')
    return {'source_text_hash':source_hash,'source_projection':projection,'reason_codes':sorted(set(reasons))}


def adjudicate(job, raw, projected, blind, cohort):
    from sta324_checks.v2_source_review import VERSION, project, select_proof, verification

    independent = cohort=='independent'
    record = {'schema_version':'sta324.automated.review.v2','job_id':job['job_id'],'candidate_id':job['candidate_id'],
              'document_id':job['document_id'],'source':job['source'],'source_text_hash':projected['source_text_hash'],
              'source_projection':projected['source_projection'],'reasons_nonexclusive':[*projected['reason_codes']],
              'question_only_model':blind,'review_origin':'automated','is_human':False,'cohort':cohort,
              'seen_development_case':cohort=='development','eligible_for_new_blind_dev':independent,
              'short_target_supported':False,'source_cot_supported':False,'disposition':'UNSUPPORTED','primary_outcome':'QUESTION_MODEL_UNSUPPORTED'}
    reasons = record['reasons_nonexclusive']
    if projected['reason_codes']:
        record['primary_outcome']='SOURCE_BOUNDARY_SCREEN_BLOCKED'
    if blind.get('status')=='ASSUMPTION_UNRESOLVED':
        record.update(disposition='ASSUMPTION_UNRESOLVED',primary_outcome='UNRESOLVED_CONDITION')
    if blind.get('status')!='MODELED':
        if not reasons:
            reasons.append(blind.get('reason','NO_MODEL_RESULT'))
        return record,None
    source = raw['text']
    try:
        spec, verdict = verification(source, projected['source_projection'], blind)
    except (ValueError,TypeError,ZeroDivisionError) as error:
        record['primary_outcome']='SOURCE_OR_MODEL_BINDING_FAILED'
        reasons.append(type(error).__name__+': '+str(error))
        return record,None
    reference = spec['reference']
    record.update(verification=verdict,source_reference_replay=reference,disposition=verdict['decision'])
    if verdict['decision']=='UNSUPPORTED':
        record['primary_outcome']='NO_REPLAYABLE_SAME_TARGET_SOURCE_VALUE'
        reasons.append(verdict.get('precision_policy') or reference['status'])
        return record,None
    if verdict['decision']=='SOURCE_ERROR_REJECT':
        record['primary_outcome']='DEMONSTRATED_SOURCE_ERROR'
        reasons.append('BOUND_SOURCE_VALUE_DIFFERS_FROM_EXACT_MODEL')
        return record,None
    if blind.get('data_scope')!='APPLICATION':
        record['primary_outcome']='MATHEMATICAL_CONTROL_ONLY'
        reasons.append('OUTSIDE_APPLICATION_TRAINING_SCOPE')
        return record,None
    proof = select_proof(source,projected['source_projection'],blind)
    cot_ok = proof['status']=='SOURCE_COT_SUPPORTED_BOUNDED'
    record.update(short_target_supported=True,source_cot_supported=cot_ok,source_cot_audit=proof,
                  primary_outcome='MATCHED_PAIR_CANDIDATE' if cot_ok else 'SHORT_ONLY_CANDIDATE')
    if not cot_ok:
        reasons.append('SHORT_ONLY_SOURCE_PROOF_UNSUPPORTED')
    accepted = {**{field:record[field] for field in ('candidate_id','document_id','source','source_text_hash')},
                'schema_version':'sta324.real-casebook.v1','review_id':job['job_id'],'source_original_text':source,
                'question':projected['source_projection']['question'],'solution':project(source,proof['spans']),
                'source_answer':{**project(source,spec['source_reference_spans']),'normalized_value':verdict['source_reference_value'],
                                 'normalization_origin':'independent_source_answer_projection_v2'},
                'verification_spec':spec,'verification':verdict,'source_cot_audit':proof,
                'automated_review':{'review_origin':'automated','is_human':False,'math_review':'AUTO_VERIFIED',
                                    'task_fit':'numeric_word_problem','relation_family':blind['family'],'checker_version':VERSION},
                'usage':{'development_only':cohort=='development','eligible_for_new_dev':independent,
                         'structure_pressure_only':cohort=='pressure','short_target_supported':True,'source_cot_supported':cot_ok,
                         'formal_training_release':False},'cohort':cohort}
    return record,accepted


def run(args):
    from sta324_checks import v2_source_review

    if args.jobs:
        jobs, inputs = read_task_jobs(args.jobs)
    else:
        jobs, inputs = read_unsupported(args.prior_quarantine,args.legacy_casebook)
    if len({item['candidate_id'] for item in jobs})!=len(jobs) or len({item['job_id'] for item in jobs})!=len(jobs):
        raise ValueError('duplicate candidate or job IDs in review cohort')
    docs, archive_receipt = archive_assets(args.archive,args.approval,(source_position(job['source']) for job in jobs))
    args.out.mkdir(parents=True,exist_ok=False)
    projections = [prepare(job,docs[source_position(job['source'])]) for job in jobs]
    prompts = [{'job_id':job['job_id'],'question':projection['source_projection']['question']['text']}
               for job,projection in zip(jobs,projections) if not projection['reason_codes']]
    levels, worker_receipt = isolated_process(prompts,args.out)
    ledger, accepted = [],[]
    for job,projected in zip(jobs,projections):
        record, exported = adjudicate(job,docs[source_position(job['source'])],projected,
                                      levels.get(job['job_id'],{'status':'NOT_DISPATCHED_SOURCE_BOUNDARY_BLOCKED'}),args.cohort)
        ledger.append(record)
        if exported:
            accepted.append(exported)
    write_rows(args.out/'review-ledger.jsonl',ledger)
    write_rows(args.out/'accepted-casebook.jsonl',accepted)
    modeled = [record for record in ledger if record['question_only_model'].get('status')=='MODELED']
    bound = [record for record in modeled if record.get('source_reference_replay',{}).get('status')=='BOUND_EXPLICIT_SOURCE_TARGET']
    summary = {'cohort':args.cohort,'released':0,'reviewed':len(ledger),'review_origin':'automated','policy_id':POLICY,
               'distinct_sources':archive_receipt['sources_replayed'],'archive':archive_receipt,'input':inputs,
               'questions_isolated':worker_receipt['jobs'],'rule_modeled':len(modeled),
               'source_verifier_sha256':sha(Path(v2_source_review.__file__)),
               'question_parameter_condition_target_binding_pass':sum(bool(row.get('verification',{}).get('binding_valid')) for row in modeled),
               'independently_executable':sum(bool(row['question_only_model'].get('verification_evidence')) for row in modeled),
               'independent_source_target_bound':len(bound),
               'source_value_agree':sum(row['verification']['source_value_matches'] for row in bound),
               'paired_application_candidates':sum(row['source_cot_supported'] for row in ledger),
               'short_only_application_candidates':sum(row['short_target_supported'] and not row['source_cot_supported'] for row in ledger),
               'modeled_families':dict(Counter(row['question_only_model']['family'] for row in modeled)),
               'approved_families':dict(Counter(row['automated_review']['relation_family'] for row in accepted)),
               'dispositions':dict(Counter(row['disposition'] for row in ledger)),
               'primary_outcomes_exclusive':dict(Counter(row['primary_outcome'] for row in ledger)),
               'reasons_nonexclusive':dict(Counter(reason for row in ledger for reason in row['reasons_nonexclusive'])),
               'approval_scope':'application candidates before protection; no training claims',
               'outputs_sha256':{name:sha(args.out/name) for name in ('review-ledger.jsonl','accepted-casebook.jsonl','question-only-execution.json')}}
    write_object(args.out/'summary.json',summary)
    return summary


def main(argv=None):
    if (argv if argv is not None else sys.argv[1:])==['--worker']:
        question_worker()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--jobs',type=Path)
    group.add_argument('--prior-quarantine',type=Path)
    parser.add_argument('--legacy-casebook',type=Path)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--approval',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--baseline-worktree',type=Path)
    parser.add_argument('--cohort',choices=('development','independent','pressure'),required=True)
    args = parser.parse_args(argv)
    activate_code(args.baseline_worktree)
    print(json.dumps(run(args),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
