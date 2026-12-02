"""Run the new question-only math IR on the exact old unsupported census."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

from sta324_data.core import atomic_json, atomic_jsonl, load_jsonl, sha_file
from sta324_release.review_jobs import build_jobs


WORKER = """
import pathlib, sys
base, staged = sys.argv[1:]
sys.path.insert(0, base)
import sta324_checks
sta324_checks.__path__.insert(0, str(pathlib.Path(staged) / 'sta324_checks'))
from sta324_checks.math_ir_v2 import main
main()
"""
VERSION = "sta324-targeted-replay-v2"


def build(v1, selection, base_src, staged_src, holdout_lists, limit, family_limit, seed):
    if selection.exists():
        raise ValueError("preserve prior targeted replay by selecting a new output directory")
    selection.mkdir(parents=True)
    prior = v1 / "review-full-targeted-selection"
    prior_input = prior / "question-only-input.jsonl"
    prior_output = prior / "question-only-output.jsonl"
    wanted = {row["job_id"] for row in load_jsonl(prior_output) if row["model"]["status"] == "UNSUPPORTED"}
    jobs = [{"job_id":row["job_id"],"question":row["question"]} for row in load_jsonl(prior_input) if row["job_id"] in wanted]
    if len(jobs) != 17713 or {row["job_id"] for row in jobs} != wanted:
        raise ValueError("expected exactly 17,713 intact v1 unsupported inputs")
    module_dir = staged_src / "sta324_checks"
    modules = [module_dir / name for name in ("math_ir_v2.py", "math_probability_v2.py") if (module_dir/name).is_file()]
    initial_code = {path.name: sha_file(path) for path in modules}
    input_path, output_path = selection / "question-only-input.jsonl", selection / "question-only-output.jsonl"
    atomic_jsonl(input_path, jobs)
    with input_path.open("rb") as incoming, output_path.open("xb") as outgoing:
        command = [sys.executable, "-I", "-c", WORKER, str(base_src.resolve()), str(staged_src.resolve())]
        run = subprocess.run(command, stdin=incoming, stdout=outgoing, capture_output=False, check=True)
    if initial_code != {path.name: sha_file(path) for path in modules}:
        raise ValueError("model code changed during targeted replay; use a fixed code snapshot")
    models = {row["job_id"]:row["question_model"] for row in load_jsonl(output_path)}
    if models.keys() != wanted:
        raise ValueError("worker receipts do not reconcile with the prior unsupported denominator")
    exclusions = [v1 / "release/source-index.jsonl", *holdout_lists]
    blocked_sources = {row["archive_id"] for path in exclusions for row in load_jsonl(path)}
    supported = {cid for cid, ir in models.items() if ir["status"] == "MODELED" and ir["data_scope"] == "APPLICATION"}
    bindings = {}
    counts = Counter()
    by_family = defaultdict(list)
    candidates = v1 / "corpus/extract/candidates.jsonl"
    documents = v1 / "corpus/ingest/documents.jsonl"
    for row in load_jsonl(candidates):
        cid = row["candidate_id"]
        if cid not in supported:
            continue
        source_id = row["source"]["archive_id"]
        if cid in bindings:
            raise ValueError("source candidate ID repeated")
        bindings[cid] = source_id
        family = models[cid]["family"]
        if source_id in blocked_sources:
            counts["known_protected_or_frozen_source"] += 1
            continue
        rank = sha256(f"{VERSION}:{seed}:{family}:{source_id}:{cid}".encode()).hexdigest()
        by_family[family].append((rank, row))
    if bindings.keys() != supported:
        raise ValueError("modeled candidates do not fully map to certified source WARC records")
    queues = {family: sorted(items, key=lambda x:x[0], reverse=True) for family,items in by_family.items()}
    chosen, chosen_sources, chosen_questions = [], set(), set()
    chosen_families = Counter()
    while queues and len(chosen)<limit:
        for family in tuple(sorted(queues)):
            queue = queues[family]
            while queue:
                _, row = queue.pop()
                source_id = row["source"]["archive_id"]
                question = re.sub(r"\s+", " ", row["question"]["text"].strip().casefold())
                if source_id in chosen_sources or question in chosen_questions:
                    counts["duplicate_source_or_prompt"] += 1
                    continue
                chosen.append(row)
                chosen_sources.add(source_id)
                chosen_questions.add(question)
                chosen_families[family] += 1
                break
            if not queue or chosen_families[family] >= family_limit:
                del queues[family]
            if len(chosen) >= limit:
                break
    output = selection / "selected-candidates.jsonl"
    atomic_jsonl(output, chosen)
    actual = build_jobs(output, documents, selection, max(1,len(chosen)))
    if actual["jobs"] != len(chosen) or actual["unique_source_documents"] != len(chosen):
        raise ValueError("deduplicated candidates do not all resolve to frozen source packs")
    summary = {"policy":VERSION,"question_only_worker_exit":run.returncode,"question_only_inputs":len(jobs),
               "question_only_statuses":dict(Counter(ir["status"] for ir in models.values())),
               "modeled_family_counts":dict(Counter(ir["family"] for ir in models.values() if ir["status"] == "MODELED")),
               "modeled_application_candidate_count":len(supported),"modeled_application_sources":len(set(bindings.values())),
               "protected_or_frozen_source_exclusions":counts["known_protected_or_frozen_source"],
               "selected_for_source_review":len(chosen),"selected_by_family":dict(chosen_families),"selection_reasons_nonexclusive":dict(counts),
               "input_files_sha256":{"old_model_inputs":sha_file(prior_input),"old_model_outputs":sha_file(prior_output),
                                     "excluded_source_files":[sha_file(path) for path in exclusions],"certified_candidates":sha_file(candidates)},
               "review_outputs_sha256":{path.name:sha_file(path) for path in (input_path,output_path,output,selection/"review_jobs.jsonl")},
               "isolated_worker_code_sha256":initial_code,"tool_sha256":sha_file(Path(__file__)),
               "scope":"exact old development prompts with old UNSUPPORTED outcomes, fresh v2 IR only; selected source review jobs are not adjudications"}
    atomic_json(selection / "targeted-v2-summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("v1", "out", "base-src", "staged-src"):
        parser.add_argument("--"+option,type=Path,required=True)
    parser.add_argument("--holdout",type=Path,action="append",required=True)
    parser.add_argument("--limit",type=int,default=128)
    parser.add_argument("--family-limit",type=int,default=36)
    parser.add_argument("--seed",type=int,default=2026120202)
    args = parser.parse_args(argv)
    if not 1 <= args.family_limit <= args.limit <= 256:
        parser.error("Require 1 <= family-limit <= limit <= 256")
    print(json.dumps(build(args.v1,args.out,args.base_src,args.staged_src,args.holdout,args.limit,args.family_limit,args.seed),
                     indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()
