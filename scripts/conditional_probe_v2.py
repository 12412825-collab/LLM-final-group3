"""Probe source-disjoint v2 model-conditioned cohorts after the independent check."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from run_v2_source_review import INLINE_UNSAFE, activate_code, clip_question, isolated_process


PARTITION_SALT = 'sta324-v2-conditional-source-v1:'
TARGET = re.compile(r"\?|\b(?:determine|find|calculate|compute|evaluate|solve|convert)\b", re.I)
NUMBER = re.compile(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|half)\b", re.I)


def build(args):
    activate_code(args.baseline_worktree)
    from run_automated_review import boundary
    from sta324_data.core import atomic_json, atomic_jsonl, load_jsonl, normalized_question, sha_file
    from sta324_release.review_jobs import build_jobs

    if args.out.exists():
        raise ValueError('use a fresh private probe output')
    v1 = args.v1
    candidates = v1/'corpus/extract/candidates.jsonl'
    documents = v1/'corpus/ingest/documents.jsonl'
    prior = v1/'review-full-targeted-selection/question-only-input.jsonl'
    known_questions = {normalized_question(row['question']) for row in load_jsonl(prior)}
    reviewed_ids = {row['job_id'] for row in load_jsonl(prior)}
    excluded_files = [v1/'release/source-index.jsonl', v1/'demo-replay/ingest/documents.jsonl',
                      v1/'review-full-pilot/selected-candidates.jsonl', args.legacy_ledger, *args.frozen_sources]
    excluded = {source['archive_id'] for path in excluded_files for row in load_jsonl(path)
                if (source := row.get('source',row)).get('archive_id')}
    old_classes = set()
    for row in load_jsonl(candidates):
        if row['candidate_id'] in reviewed_ids:
            excluded.add(row['source']['archive_id'])
            old_classes.add(row['candidate_id'])
    if reviewed_ids != old_classes:
        raise ValueError('cannot reconstruct whole prior corpus review exposure')

    args.out.mkdir(parents=True)
    documents_by_row = iter(load_jsonl(documents))
    current = next(documents_by_row,None)
    prepared = {}
    prompts, counts, reasons = [], Counter(), Counter()
    for candidate in load_jsonl(candidates):
        src = candidate['source']
        aid, cid = src['archive_id'], candidate['candidate_id']
        if aid in excluded:
            counts['outside_due_to_existing_source_exposure_or_protection'] += 1
            continue
        if int(sha256((PARTITION_SALT+aid).encode()).hexdigest(),16)%5 != 0:
            continue
        counts['new_holdout_source_partition_intervals'] += 1
        question = candidate['question']['text']
        if not (20 <= len(question) <= 1650 and TARGET.search(question) and NUMBER.search(question)):
            counts['outside_basic_question_prefilter'] += 1
            continue
        if normalized_question(question) in known_questions:
            counts['outside_exact_prior_question'] += 1
            continue
        ordinal = src['archive_row']
        while current and current['source']['archive_row']<ordinal:
            current = next(documents_by_row,None)
        if not current or current['source']['archive_row']!=ordinal or current['source']['archive_id']!=aid:
            raise ValueError('archive candidate/document ordinals or IDs disagree')
        evidence = boundary(candidate,current)
        clean = clip_question(evidence,current['text'])
        counts['question_and_source_boundary_audits'] += 1
        if evidence['reason_codes'] or not clean['text'] or INLINE_UNSAFE.search(clean['text']):
            counts['boundary_blocked'] += 1
            reasons.update(evidence['reason_codes'] or ['UNSAFE_OR_EMPTY_PROJECTION'])
            continue
        anchor = bool(evidence['answer_spans'] or evidence['inline_answer_spans'] or evidence['solution_spans'] or evidence['answer_section_spans'])
        prompts.append({'job_id':cid,'question':clean['text']})
        prepared[cid] = (candidate,anchor)
    if len(prompts) != len(prepared):
        raise ValueError('repeated candidate IDs in new source corpus partition')
    models, isolated = isolated_process(prompts,args.out)
    by_view = defaultdict(list)
    for cid, model in models.items():
        if model['status'] != 'MODELED' or model['data_scope'] != 'APPLICATION':
            continue
        candidate,anchor = prepared[cid]
        aid = candidate['source']['archive_id']
        structural = len(model['constraints'])>=2 or len(model['variables'])>=2 or len(model['verification_evidence'].get('intermediates',{}))>=2
        view = 'pressure' if structural else 'independent'
        rank = sha256(f"{PARTITION_SALT}{args.seed}:{view}:{model['family']}:{aid}:{cid}".encode()).hexdigest()
        by_view[view].append((not anchor,rank,aid,cid,candidate,model['family']))
    selected_sources, selected_questions = set(), set()
    selected_by_view = {}
    for view in ('pressure','independent'):
        folder = args.out/view
        folder.mkdir()
        picked, receipt = [], []
        for missing,rank,aid,cid,candidate,family in sorted(by_view[view]):
            normalized = normalized_question(candidate['question']['text'])
            if aid in selected_sources or normalized in selected_questions:
                continue
            selected_sources.add(aid)
            selected_questions.add(normalized)
            picked.append(candidate)
            receipt.append({'archive_id':aid,'candidate_id':cid,'family':family,'rank':rank,'any_source_evidence_candidate':not missing})
            if len(picked)>=args.limit:
                break
        atomic_jsonl(folder/'selected-candidates.jsonl',picked)
        atomic_jsonl(folder/'frozen-ids.jsonl',receipt)
        jobs = build_jobs(folder/'selected-candidates.jsonl',documents,folder,max(1,len(picked)))
        if jobs['jobs'] != len(picked) or jobs['unique_source_documents'] != len(picked):
            raise ValueError('selected new sources do not replay one-to-one')
        selected_by_view[view] = {'selected':len(picked),'source_evidence_candidates':sum(item['any_source_evidence_candidate'] for item in receipt),
                                  'family_counts':dict(Counter(item['family'] for item in receipt)),
                                  'frozen_ids_sha256':sha_file(folder/'frozen-ids.jsonl')}
    summary = {'status':'MODEL_CONDITIONED_HELDOUT_REVIEW_POOLS','source_partition':f'SHA256({PARTITION_SALT} + archive_id) mod 5 == 0',
               'selection_seed':args.seed,'input_candidates_sha256':sha_file(candidates),'previous_question_only_sha256':sha_file(prior),
               'input_exclusions_sha256':{path.parent.name+'/'+path.name:sha_file(path) for path in excluded_files},
               'question_only_worker_receipt':isolated,'excluded_prior_source_ids':len(excluded),'selection_counts':dict(counts),
               'boundary_block_reasons_nonexclusive':dict(reasons),'model_statuses':dict(Counter(item['status'] for item in models.values())),
               'modeled_before_source_review':{view:len(rows) for view,rows in by_view.items()},'selected_sets':selected_by_view,
               'independent_64_and_pressure_24_are_unchanged':True,'data_scope':'model-conditioned candidates, not independent coverage or source correctness'}
    atomic_json(args.out/'conditional-heldout-receipt.json',summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('v1','legacy-ledger','baseline-worktree','out'):
        parser.add_argument('--'+name,required=True,type=lambda p:Path(p).resolve())
    parser.add_argument('--frozen-source',dest='frozen_sources',type=lambda p:Path(p).resolve(),action='append',required=True)
    parser.add_argument('--limit',type=int,default=32)
    parser.add_argument('--seed',type=int,default=2026120202)
    args = parser.parse_args(argv)
    if not 1<=args.limit<=64:
        parser.error('source adjudication bounded to 64 per partition')
    print(json.dumps(build(args),indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()
