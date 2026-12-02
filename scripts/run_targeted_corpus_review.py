"""Screen attested corpus anchors with the existing isolated question-only catalogue."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import run_automated_review as automated
from sta324_data.core import atomic_json, atomic_jsonl, load_jsonl, normalized_question, sha_file
from sta324_release.corpus_pilot import identity_keys, rank
from sta324_release.review_jobs import build_jobs


def build(candidates, documents, excludes, selection, output, seed, limit):
    if selection.exists() or output.exists():
        raise ValueError("Preserve prior runs by using new selection and review directories")
    excluded = set()
    for path in excludes:
        for row in load_jsonl(path):
            excluded.update(identity_keys(row["source"]))
    doc_iter = iter(load_jsonl(documents))
    doc = next(doc_iter, None)
    prompts = []
    gate = Counter()
    counts = Counter()
    prior_ordinal = 0
    for row in load_jsonl(candidates):
        counts["all_candidate_intervals"] += 1
        if not row["final_answer"]["spans"]:
            continue
        counts["with_source_final_anchor"] += 1
        src = row["source"]
        ordinal = src["archive_row"]
        if ordinal < prior_ordinal:
            raise ValueError("Input candidates are no longer in source archive order")
        prior_ordinal = ordinal
        if identity_keys(src) & excluded:
            counts["excluded_known_source_anchors"] += 1
            continue
        while doc and doc["source"]["archive_row"] < ordinal:
            doc = next(doc_iter, None)
        if not doc or doc["source"]["archive_row"] != ordinal or doc["source"]["archive_id"] != src["archive_id"]:
            raise ValueError(f"Candidate-source join failed for archive row {ordinal}")
        projection = automated.boundary(row, doc)
        counts["boundary_checked_after_source_exclusions"] += 1
        counts["spans_checked_before_modeling"] += projection["hash_offsets_checked"]
        if projection["status"] != "BOUNDARY_SCREEN_PASSED":
            counts["boundary_blocked"] += 1
            gate.update(projection["reason_codes"])
            continue
        prompts.append({"job_id":row["candidate_id"],"question":projection["question"]})
    selection.mkdir(parents=True)
    results = automated.isolated_process(prompts, selection)
    by_id = {row["job_id"]: row["model"] for row in results}
    if len(by_id) != len(prompts):
        raise ValueError("Repeated candidate ID in the catalogue screen")
    supported = {row["job_id"] for row in results if row["model"]["status"] == "MODELED"}
    screened = []
    if supported:
        for row in load_jsonl(candidates):
            if row["candidate_id"] in supported:
                screened.append(row)
    if len(screened) != len(supported):
        raise ValueError("Supported catalogue results did not resolve back to source candidates")
    used_sources, used_questions, picked = set(), set(), []
    for row in sorted(screened, key=lambda x: rank(seed, "targeted_catalogue", x["candidate_id"])):
        identities = identity_keys(row["source"])
        question_key = normalized_question(row["question"]["text"])
        if identities & used_sources or question_key in used_questions:
            continue
        picked.append(row)
        used_sources.update(identities)
        used_questions.add(question_key)
        if len(picked) >= limit:
            break
    selected_file = selection / "selected-candidates.jsonl"
    atomic_jsonl(selected_file, picked)
    result = {"policy":"sta324-targeted-catalogue-v1", "counts":dict(counts), "seed":seed,
              "exclusive_question_only_statuses":dict(Counter(row["model"]["status"] for row in results)),
              "boundary_block_reasons_nonexclusive":dict(gate), "supported_families":dict(Counter(by_id[cid]["family"] for cid in supported)),
              "source_review_selected":len(picked), "limit":limit, "audit_origin":"automated",
              "scope":"conditioned on this pinned question-only grammar and a source final-anchor gate; no prevalence claim",
              "catalogue_worker_receipt_sha256":sha_file(selection/"question-only-execution.json"),
              "boundary_tool_sha256":sha_file(Path(automated.__file__)), "selection_tool_sha256":sha_file(Path(__file__)),
              "candidates_sha256":sha_file(candidates), "documents_sha256":sha_file(documents),
              "excluded_sources_hashes":[sha_file(path) for path in excludes], "selected_candidates_sha256":sha_file(selected_file)}
    atomic_json(selection/"targeted-selection-summary.json", result)
    build_jobs(selected_file, documents, selection, max(1,len(picked)))
    automated.main(["--jobs", str(selection), "--out", str(output)])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidates", "documents", "selection", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--exclude-documents", type=Path, action="append", required=True)
    parser.add_argument("--seed", type=int, default=3241202)
    parser.add_argument("--limit", type=int, default=128)
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 128:
        parser.error("--limit must lie between 1 and 128")
    print(json.dumps(build(args.candidates, args.documents, args.exclude_documents, args.selection, args.out,
                           args.seed, args.limit), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
