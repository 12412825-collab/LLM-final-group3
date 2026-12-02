"""Classify prior unsupported prompts and freeze disjoint private review samples."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import heapq
import json
from pathlib import Path
import re

from sta324_data.core import atomic_json, atomic_jsonl, load_jsonl, sha_file
from sta324_release.review_jobs import build_jobs


VERSION = "sta324-v2-census-v1"
RELATIONS = {
    "proof_or_symbolic_theory": r"\b(?:prove that|show that|theorem|lemma|asymptotic|differential equation|eigen(?:value|vector)|differentia(?:te|tion)|integrat(?:e|ion)|derivative|limit of|convex function|kernel|collinear)\b",
    "probability_and_counting": r"\b(?:probability|chance|at random|permutations?|combinations?|how many (?:ways|choices|outcomes)|sample space|standard deck|dice|fair coin|lottery)\b",
    "statistics_and_table": r"\b(?:median|arithmetic mean|mean of|standard deviation|frequency distribution|weighted average|variance|average value|quartiles?|percentile|histogram)\b|\btable\b",
    "finance_and_percent": r"\b(?:interest|principal|commission|discount|profit|loss|invest(?:ment|ed)?|annual return|sales tax|percentage|percent|depreciat\w*|annuity|payment)\b|\d\s*\\?%",
    "work_motion_and_rates": r"\b(?:speed|velocity|acceleration|mph|km/h|catch up|work together|fill(?:s)?(?: up)? (?:the|a) (?:tank|pool)|(?:per|every) (?:second|minute|hour|day)|unit rate|average speed)\b",
    "geometry_and_measures": r"\b(?:perimeter|area|circumference|volume|surface area|height|radius|diameter|angle|triangle|rectangle|square feet|centimeters?|meters?|inches|feet|gallons?|kilograms?|milliliters?|liters?)\b",
    "ratio_fraction_and_units": r"\b(?:ratio|proportion(?:al)?|fractions?|mixed number|reciprocal|decimal|convert|for every|times as (?:much|many)|in the ratio)\b",
    "algebra_and_number_structure": r"\b(?:equation|expression|integer|divisib\w*|inequality|sequence|remainder|prime|consecutive|polynomial|quadratic|solve for|multiples?|given that)\b|[a-z]\s*[=<>]\s*[-+]?\d",
    "quantity_and_unit_cost": r"\b(?:total|remaining|remainder|combined|each|altogether|how many|cost|bought|tickets?|sold|left|marbles?|students?|gives?|received|spent)\b",
}
RULES = {label: re.compile(pattern, re.I) for label, pattern in RELATIONS.items()}
TARGET = re.compile(r"\?|\b(?:determine|find|calculate|compute|evaluate|solve|prove|show that|convert|which)\b", re.I)
WORD = re.compile(r"[A-Za-z]{2,}")
FORMULAS = re.compile(r"\\(?:\[|\(|frac\b|sqrt\b|begin\b)|[$=]|[a-z]\^[0-9]", re.I)
OPTIONS = re.compile(r"(?im)^\s*(?:[-*]\s+)?(?:[A-E][.):]|\([A-E]\))\s*")
TABLE = re.compile(r"(?m)^\s*\|.*\|\s*$|\\begin\{(?:tabular|array)\}")
NUMBER = re.compile(r"(?<!\w)\d+(?:[,.]\d+)?")
MISSING_CONTEXT = re.compile(r"\b(?:above|figure|diagram|shaded|shown|see below|following graph|following table|previous (?:page|problem|question))\b", re.I)
FRAGMENT = re.compile(r"^\s*(?:#{1,6}\s*)?(?:answer|solution|discussion|related|comments)\b|\b(?:recommended videos|related topics)\b", re.I)


def classify(question, anchor, extraction, reasons):
    q = question or ""
    cues = [label for label, rule in RULES.items() if rule.search(q)]
    primary = cues[0] if cues else "unclassified_relation"
    shapes = []
    if TABLE.search(q):
        shapes.append("table_or_array")
    if len(OPTIONS.findall(q)) >= 2:
        shapes.append("multiple_choice")
    if FORMULAS.search(q):
        shapes.append("formula_or_latex")
    if re.search(r"(?m)^\s*(?:\d+[.)]|\([a-z]\))\s+", q):
        shapes.append("numbered_or_multisection")
    if MISSING_CONTEXT.search(q):
        shapes.append("context_reference_cue")
    if not shapes:
        shapes.append("plain_prose")

    if not q.strip() or not TARGET.search(q) or FRAGMENT.search(q):
        diagnosis = "no_standalone_target_or_fragment_cue"
    elif any(reason in {"ANSWER_OR_CONTROL_MARKER_REMAINS_IN_QUESTION", "EXTERNAL_FIGURE_OR_LINK_DEPENDENCY"} for reason in reasons):
        diagnosis = "recorded_answer_leak_or_external_context_gate"
    elif primary == "proof_or_symbolic_theory":
        diagnosis = "proof_or_symbolic_task_cue"
    elif "table_or_array" in shapes or "multiple_choice" in shapes:
        diagnosis = "needs_table_or_choice_operand_handling"
    elif len(NUMBER.findall(q)) < 2 and primary != "unclassified_relation":
        diagnosis = "few_explicit_numbers_check_symbolic_or_context"
    elif primary != "unclassified_relation" and anchor:
        diagnosis = "relation_cue_plus_source_anchor_needs_model"
    elif primary != "unclassified_relation":
        diagnosis = "relation_cue_needs_model_and_source_anchor"
    else:
        diagnosis = "no_covered_lexical_relation_cue"
    return {"relation_primary_cue": primary, "relation_cues_nonexclusive": cues, "formats_nonexclusive": shapes,
            "extraction_route": extraction, "source_final_anchor": bool(anchor),
            "visible_number_count": len(NUMBER.findall(q)), "actionable_diagnostic": diagnosis}


def census_rows(v1, output):
    old_target = v1 / "review-full-targeted-selection"
    old_input = old_target / "question-only-input.jsonl"
    old_output = old_target / "question-only-output.jsonl"
    old_prompts = {row["job_id"]: row["question"] for row in load_jsonl(old_input)}
    old_status = {row["job_id"]: row["model"]["status"] for row in load_jsonl(old_output)}
    if old_prompts.keys() != old_status.keys() or Counter(old_status.values()) != {"UNSUPPORTED": 17713, "ASSUMPTION_UNRESOLVED": 14}:
        raise ValueError("Pinned question-only input and output no longer reconcile")
    quarantine_path = v1 / "release/quarantine.jsonl"
    unsupported = {row["candidate_id"]: row for row in load_jsonl(quarantine_path)
                   if row["disposition"] == "QUARANTINE_UNSUPPORTED"}
    legacy = {row["candidate_id"]: row for row in load_jsonl(v1 / "demo-replay/casebook/real_casebook.jsonl")}
    original_jobs = {job["candidate"]["candidate_id"]: job["candidate"]
                     for job in load_jsonl(v1 / "demo-replay/next_reviews/review_jobs.jsonl")}
    pilot = {row["candidate_id"]: row for row in load_jsonl(v1 / "review-full-pilot/selected-candidates.jsonl")}
    routes = {cid: row["extraction_method"] for cid, row in (original_jobs | pilot).items()}
    old_source = {}
    for row in load_jsonl(v1 / "corpus/extract/candidates.jsonl"):
        cid = row["candidate_id"]
        if cid in old_status:
            old_source[cid] = (row["source"]["archive_id"], row["extraction_method"], row["source"]["archive_row"])
    if len(unsupported) != 222 or old_source.keys() != old_status.keys():
        raise ValueError("Historical cohorts do not have the expected file-bound denominators")

    detail222, detail17713 = [], []
    for cid, row in unsupported.items():
        evidence = row["review"]
        source = evidence["source"]
        if cid in legacy:
            question = legacy[cid]["question"]["text"]
            anchor = bool(evidence.get("source_final", {}).get("spans"))
        else:
            projection = evidence["source_projection"]
            question = projection["question"]
            anchor = bool(projection["answer_spans"] or projection["inline_answer_spans"])
        fields = classify(question, anchor, routes.get(cid, "legacy_development_case"), row["cross_reasons"])
        detail222.append({"candidate_id": cid, "archive_id": source.get("archive_id"), "source_row": source.get("archive_row"),
                          "question": question, "recorded_review_primary": evidence.get("primary_outcome", "LEGACY_CASEBOOK_RECHECK"),
                          "recorded_cross_reasons": row["cross_reasons"], **fields})
    for cid, question in old_prompts.items():
        if old_status[cid] == "UNSUPPORTED":
            archive_id, route, ordinal = old_source[cid]
            detail17713.append({"candidate_id": cid, "archive_id": archive_id, "source_row": ordinal,
                                **classify(question, True, route, [])})
    for name, detail in (("unsupported-222", detail222), ("targeted-unsupported-17713", detail17713)):
        atomic_jsonl(output / (name + ".jsonl"), detail)

    def tally(detail):
        return {"rows": len(detail), "source_rows_distinct": len({d["source_row"] for d in detail}),
                **{field: dict(Counter(d[field] for d in detail)) for field in ("relation_primary_cue", "extraction_route", "actionable_diagnostic", "source_final_anchor")},
                **{field: dict(Counter(value for d in detail for value in d[field]))
                   for field in ("formats_nonexclusive", "relation_cues_nonexclusive")}}

    result = {"policy": VERSION, "review_origin": "automated", "scope": "lexical topic and source-form coding, not a proof or population prevalence estimate",
              "unsupported_222": tally(detail222), "targeted_unsupported_17713": tally(detail17713),
              "recorded_222_old_review_primary": dict(Counter(d["recorded_review_primary"] for d in detail222)),
              "inputs_sha256": {path.name: sha_file(path) for path in (quarantine_path, old_input, old_output)},
              "tool_sha256": sha_file(Path(__file__)), "targeted_prior_status": dict(Counter(old_status.values()))}
    atomic_json(output / "census-summary.json", result)
    return result


def qkey(question):
    text = re.sub(r"\s+", " ", question.strip().casefold())
    return sha256(text.encode()).hexdigest()


def freeze(v1, output, legacy_ledger, seed):
    candidate_path = v1 / "corpus/extract/candidates.jsonl"
    documents_path = v1 / "corpus/ingest/documents.jsonl"
    older_qpath = v1 / "review-full-targeted-selection/question-only-input.jsonl"
    earlier = list(load_jsonl(older_qpath))
    previously_seen_ids = {row["job_id"] for row in earlier}
    known_questions = {qkey(row["question"]) for row in earlier}
    source_files = [v1 / "demo-replay/ingest/documents.jsonl", v1 / "review-full-pilot/selected-candidates.jsonl",
                    v1 / "release/source-index.jsonl", legacy_ledger]
    excluded = set()
    for path in source_files:
        for row in load_jsonl(path):
            source = row.get("source", row)
            if source.get("archive_id"):
                excluded.add(source["archive_id"])
    seen_non_census = set(excluded)
    candidate_flags = Counter()
    moved = {}
    for row in load_jsonl(candidate_path):
        candidate_flags["candidate_intervals_scanned"] += 1
        if row["candidate_id"] in previously_seen_ids:
            moved[row["candidate_id"]] = row["source"]["archive_id"]
    if len(moved) != len(previously_seen_ids):
        raise ValueError("Could not bind all previous isolated questions to whole source identities")
    excluded.update(moved.values())

    # Strata apply independently of any v2 solver and ignore source answer values.
    quotas = {"independent": {family: 8 for family in RELATIONS if family != "proof_or_symbolic_theory"},
              "pressure": {"table_context": 8, "multi_condition_rate": 8, "multiple_choice_symbolic": 8}}
    pools = defaultdict(list)
    count_by_stratum = Counter()
    for row in load_jsonl(candidate_path):
        if row["source"]["archive_id"] in excluded:
            candidate_flags["excluded_by_prior_source"] += 1
            continue
        text = row["question"]["text"]
        if not (45 <= len(text) <= 1200 and len(WORD.findall(text)) >= 10 and TARGET.search(text) and len(NUMBER.findall(text)) >= 2):
            continue
        if FRAGMENT.search(text) or qkey(text) in known_questions:
            continue
        classification = classify(text, row["final_answer"]["spans"], row["extraction_method"], [])
        relation = classification["relation_primary_cue"]
        formats = classification["formats_nonexclusive"]
        strata = []
        if relation in quotas["independent"]:
            strata.append(("independent", relation))
        if "table_or_array" in formats:
            strata.append(("pressure", "table_context"))
        if relation == "work_motion_and_rates" and len(NUMBER.findall(text)) >= 3:
            strata.append(("pressure", "multi_condition_rate"))
        if "multiple_choice" in formats and ("formula_or_latex" in formats or relation == "algebra_and_number_structure"):
            strata.append(("pressure", "multiple_choice_symbolic"))
        for partition, bucket in strata:
            count_by_stratum[(partition, bucket)] += 1
            identity = row["source"]["archive_id"]
            rank = sha256(f"{VERSION}:{seed}:{partition}:{bucket}:{identity}:{row['candidate_id']}".encode()).hexdigest()
            # Keep source anchor slots and missing-anchor slots separable at selection time.
            anchor = bool(row["final_answer"]["spans"])
            pool = pools[(partition, bucket, anchor)]
            entry = (-int(rank, 16), row["candidate_id"], row)
            if len(pool) < 160:
                heapq.heappush(pool, entry)
            elif entry[0] > pool[0][0]:
                heapq.heapreplace(pool, entry)

    selected_sources, selected_questions = set(), set()
    selected, receipts = defaultdict(list), defaultdict(list)
    for partition, groups in quotas.items():
        for bucket, wanted in groups.items():
            for anchored, target in ((True, wanted // 2), (False, wanted)):
                for rank, cid, row in sorted(pools[(partition, bucket, anchored)], reverse=True):
                    if sum(r["stratum"] == bucket for r in receipts[partition]) >= target:
                        break
                    identity = row["source"]["archive_id"]
                    normalized = qkey(row["question"]["text"])
                    if identity in selected_sources or normalized in selected_questions:
                        continue
                    selected_sources.add(identity)
                    selected_questions.add(normalized)
                    selected[partition].append(row)
                    receipts[partition].append({"candidate_id": cid, "archive_id": identity, "stratum": bucket,
                                                "source_anchor_present_before_modeling": anchored, "rank": f"{-rank:064x}"})
    if sum(map(len, selected.values())) != len(selected_sources) or selected_sources & excluded:
        raise ValueError("Frozen source isolation failed")
    for partition, items in selected.items():
        folder = output / partition
        folder.mkdir(parents=True)
        selected_path = folder / "selected-candidates.jsonl"
        atomic_jsonl(selected_path, items)
        atomic_jsonl(folder / "frozen-ids.jsonl", receipts[partition])
        actual = build_jobs(selected_path, documents_path, folder, len(items))
        if actual["jobs"] != len(items) or actual["unique_source_documents"] != len(items):
            raise ValueError("Frozen candidate pack failed one-to-one source-join checks")
    summary = {"policy": VERSION, "selection_seed": seed, "selection_scope": "new source identities and exact prior prompt text excluded, stage-v2 no candidate inspected for design",
               "old_target_prompts": len(previously_seen_ids), "old_target_prompt_sources": len(set(moved.values())),
               "other_seen_sources": len(seen_non_census), "all_excluded_sources": len(excluded),
               "selected": {partition: len(items) for partition, items in selected.items()},
               "selected_with_source_anchor": {partition: sum(r["source_anchor_present_before_modeling"] for r in items) for partition, items in receipts.items()},
               "selected_by_stratum": {partition: dict(Counter(r["stratum"] for r in items)) for partition, items in receipts.items()},
               "available_by_stratum": {f"{partition}/{bucket}": num for (partition, bucket), num in count_by_stratum.items()},
               "intended_by_stratum": quotas, "scan_counts": dict(candidate_flags),
               "input_sha256": {"corpus_candidates": sha_file(candidate_path), "prior_question_only_prompts": sha_file(older_qpath),
                                **{path.parent.name + "/" + path.name: sha_file(path) for path in source_files}},
               "partition_files_sha256": {f"{partition}/{name}": sha_file(output / partition / name) for partition in selected
                                          for name in ("selected-candidates.jsonl", "frozen-ids.jsonl", "review_jobs.jsonl", "question_only_solver_jobs.jsonl")},
               "tool_sha256": sha_file(Path(__file__)),
               "status": "FROZEN_REVIEW_CANDIDATES_ONLY_PENDING_MATH_AND_PROTECTED_GROUP_CHECKS"}
    atomic_json(output / "frozen-sample-receipt.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--legacy-ledger", type=Path)
    parser.add_argument("--seed", type=int, default=2026120202)
    parser.add_argument("mode", choices=("census", "freeze"))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "census":
        result = census_rows(args.v1, args.out)
    else:
        if not args.legacy_ledger:
            parser.error("--legacy-ledger is required to exclude previous legacy sources")
        result = freeze(args.v1, args.out, args.legacy_ledger, args.seed)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
