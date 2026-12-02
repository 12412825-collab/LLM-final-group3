"""Recover source-grounded v2 candidates in development-only corpus buckets."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

import run_v2_source_review as v2


POLICY = 'sta324-v2-conditional-source-v1'
RELEVANCE = re.compile(r"\b(?:area|perimeter|rectangle|probability|random|interest|cost|price|work|speed|distance|"
                       r"frequency|ratio|percent|percentage|scale|depth|larger|smaller|water|salt|age|each|total)\b", re.I)


def source_keys(source):
    keys = set()
    if source.get('archive_id'):
        keys.add(('archive_id', source['archive_id']))
    if source.get('warc_id'):
        warc = source['warc_id'].strip().lower().strip('<>')
        if warc:
            keys.add(('warc_id', warc))
    if digest := source.get('source_text_sha256') or source.get('source_text_hash'):
        keys.add(('source_hash', digest))
    return keys


def source_in_row(row):
    return row.get('source') or row.get('candidate', {}).get('source') or row.get('review', {}).get('source') or row


def source_bucket(source):
    return int(sha256(f"{POLICY}:{source['archive_id']}".encode()).hexdigest(),16)%5


def rank(identifier, seed):
    return sha256(f'{POLICY}:{seed}:{identifier}'.encode()).digest()


def recover(args):
    from run_automated_review import boundary
    from sta324_data.core import load_jsonl, normalized_question
    from sta324_release.review_jobs import build_jobs

    if args.selection.exists() or args.out.exists():
        raise ValueError('use new private output directories')
    excluded = set()
    for path in args.exclude_sources:
        for row in load_jsonl(path):
            excluded.update(source_keys(source_in_row(row)))
    counts = Counter()
    failures = Counter()
    prompts = []
    available = {}
    doc_iter = iter(load_jsonl(args.documents))
    document = next(doc_iter, None)
    for candidate in load_jsonl(args.candidates):
        counts['scanned_candidates'] += 1
        source = candidate['source']
        if source_keys(source) & excluded or source_bucket(source)==0:
            counts['reserved_or_previously_seen_source'] += 1
            continue
        question = candidate['question']['text']
        if not (20 <= len(question) <= 1500 and re.search(r'\d',question) and RELEVANCE.search(question)):
            counts['outside_lexical_screen'] += 1
            continue
        if not any(candidate[role]['spans'] for role in ('final_answer','answer','solution')):
            counts['no_candidate_source_answer_or_solution_span'] += 1
            continue
        ordinal = source['archive_row']
        while document and document['source']['archive_row'] < ordinal:
            document = next(doc_iter, None)
        if not document or document['source']['archive_row'] != ordinal or document['source']['archive_id'] != source['archive_id']:
            raise ValueError(f'candidate-source archive join failed at row {ordinal}')
        projected = boundary(candidate,document)
        counts['source_boundary_checked'] += 1
        counts['original_spans_checked'] += projected['hash_offsets_checked']
        if projected['status']!='BOUNDARY_SCREEN_PASSED':
            counts['source_boundary_blocked'] += 1
            failures.update(projected['reason_codes'])
            continue
        identifier = candidate['candidate_id']
        if identifier in available:
            raise ValueError('duplicate candidate ID')
        available[identifier] = candidate
        prompts.append({'job_id':identifier,'question':projected['question']})
    args.selection.mkdir(parents=True,exist_ok=False)
    results, worker_receipt = v2.isolated_process(prompts,args.selection)

    buckets = defaultdict(list)
    solved_status = Counter(item['status'] for item in results.values())
    for identifier, result in results.items():
        if result['status']=='MODELED' and result['data_scope']=='APPLICATION':
            buckets[result['family']].append(identifier)
    for names in buckets.values():
        names.sort(key=lambda identifier: rank(identifier,args.seed),reverse=True)
    picked, used_sources, used_questions = [], set(), set()
    while buckets and len(picked)<args.limit:
        for family in sorted(tuple(buckets)):
            while buckets[family] and len(picked)<args.limit:
                candidate = available[buckets[family].pop()]
                identities = source_keys(candidate['source'])
                key = normalized_question(candidate['question']['text'])
                if key in used_questions or identities & used_sources:
                    continue
                picked.append(candidate)
                used_questions.add(key)
                used_sources.update(identities)
                break
            if not buckets[family]:
                del buckets[family]
    selected_file = args.selection/'selected-candidates.jsonl'
    v2.write_rows(selected_file,picked)
    summary = {
        'policy':POLICY,'review_origin':'automated','selection_scope':'conditioned on v2 supported source evidence; development only',
        'source_bucket_rule':'SHA-256 of policy plus archive ID, development buckets 1–4, reserved supplemental validation bucket 0',
        'counts':dict(counts),'question_only_statuses':dict(solved_status),'boundary_cross_reasons':dict(failures),
        'application_model_matches':dict(Counter(result['family'] for result in results.values() if result['status']=='MODELED' and result['data_scope']=='APPLICATION')),
        'selected':len(picked),'question_only_receipt':worker_receipt,'candidate_file_sha256':v2.sha(args.candidates),
        'documents_sha256':v2.sha(args.documents),'excluded_files_sha256':[v2.sha(path) for path in args.exclude_sources],
        'selected_candidates_sha256':v2.sha(selected_file),'selection_code_sha256':v2.sha(Path(__file__)),
    }
    v2.write_object(args.selection/'selection-summary.json',summary)
    build_jobs(selected_file,args.documents,args.selection,max(1,len(picked)))
    args.jobs = args.selection
    args.cohort = 'development'
    return summary,v2.run(args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('baseline-worktree','archive','approval','candidates','documents','selection','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--exclude-sources',type=Path,action='append',required=True)
    parser.add_argument('--seed',type=int,default=3241202)
    parser.add_argument('--limit',type=int,default=128,choices=range(1,129))
    args = parser.parse_args(argv)
    v2.activate_code(args.baseline_worktree.resolve())
    summary, review = recover(args)
    print(json.dumps({'selection':summary,'audit':review},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
