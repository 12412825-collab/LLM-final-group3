"""Create offline, source-linked review jobs for a coding agent, never human labels.

No model call is made. Each job requires the agent to read the full linked source,
produce evidence separately from training targets, and run supported checks.
"""
from __future__ import annotations

import argparse
import heapq
import json
from collections import Counter
from pathlib import Path

from .release import rows, sha_file, sha_text, write_json, write_rows


def build_jobs(candidates: Path, documents: Path, out: Path, limit: int = 128):
    # Candidate blocks are much smaller than source documents. Materialize only selected sources.
    selected = []
    reservoir_cap = max(limit * 32, limit)
    for candidate in rows(candidates):
        solution = candidate.get("solution", {}).get("text", "")
        question = candidate.get("question", {}).get("text", "")
        if not question.strip():
            continue
        priority = (bool(solution.strip()), bool(candidate.get("final_answer", {}).get("text", "")), -len(question))
        item=(priority,candidate['candidate_id'],candidate)
        if len(selected)<reservoir_cap:
            heapq.heappush(selected,item)
        elif item[:2]>selected[0][:2]:
            heapq.heapreplace(selected,item)
    selected.sort(key=lambda x:(x[0],x[1]),reverse=True)
    chosen=[];per_source=Counter()
    for _,_,candidate in selected:
        if per_source[candidate['document_id']]>=4:
            continue
        chosen.append(candidate);per_source[candidate['document_id']]+=1
        if len(chosen)>=limit:break
    wanted = {r["document_id"] for r in chosen}
    lookup = {}
    for doc in rows(documents):
        if doc.get("document_id") in wanted:
            lookup[doc["document_id"]] = doc
    tasks=[];missing=[]
    for r in chosen:
        doc=lookup.get(r["document_id"])
        if doc is None:
            missing.append(r["candidate_id"]);continue
        # Do not silently crop long source documents. Keep them once and link each task.
        rel="sources/"+sha_text(r["document_id"])+".json"
        write_json(out/rel,doc)
        tasks.append({
            "job_id":"review-"+r["candidate_id"],"candidate":r,"source_file":rel,
            "status":"PENDING_AUTOMATED_REVIEW","review_origin":"automated_not_human",
            "reference_answer_visibility":"extractor/source auditor may see source; blind solver receives question only",
            "required_roles":["source_boundary_auditor","question_only_modeler","executable_checker","disagreement_adjudicator"],
            "output_contract":"prompts/AUTOMATED_REVIEW_PROTOCOL.md",
            "must_not_use_course_validation":True,
            "must_not_copy_review_text_into_training_target":True,
        })
    write_rows(out/"review_jobs.jsonl",tasks)
    # Separate physical input for a fresh question-only worker. Do not send review_jobs
    # or the source files to that worker. This creates jobs; it does not claim execution.
    write_rows(out/"question_only_solver_jobs.jsonl",[
        {"job_id":t['job_id'],"question":t['candidate']['question']['text'],
         "task":"Derive quantities, units, constraints, target and explicit assumptions. No reference answer supplied.",
         "status":"PENDING_QUESTION_ONLY_REVIEW","review_origin":"automated_not_human",
         "boundary_audit_required_before_solving":True}
        for t in tasks
    ])
    summary={"jobs":len(tasks),"unique_source_documents":len(lookup),"missing_source_candidates":missing,
             "selection":"structural priority for development; not random and not a quality prevalence estimate",
             "max_jobs_per_source":4,"bounded_priority_pool":reservoir_cap,
             "input_candidates_sha256":sha_file(candidates),"input_documents_sha256":sha_file(documents),
             "automated_review_completed":False,"human_review_required":False,
             "question_only_worker_input":"question_only_solver_jobs.jsonl",
             "reference_answer_blind_execution_performed":False,
             "instructions":"Codex executes these jobs and deterministic checks; creation of jobs is not execution."}
    write_json(out/"review_jobs_summary.json",summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates",type=Path,required=True);p.add_argument("--documents",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--limit",type=int,default=128)
    a=p.parse_args()
    if a.limit<1: p.error("limit must be positive")
    print(json.dumps(build_jobs(a.candidates,a.documents,a.out,a.limit),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
