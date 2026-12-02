"""Freeze a SHA-ranked full-corpus review pilot outside earlier development sources."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import heapq
import json
from pathlib import Path
import re

from sta324_data.core import atomic_json, atomic_jsonl, load_jsonl, sha_file
from .review_jobs import build_jobs


PILOT_VERSION = "sta324-corpus-pilot-v1"
ROUTE_QUOTAS = {
    "control_shared_table_subquestion": 6,
    "control_standalone_contextual_query": 6,
    "control_numbered_question_conservative": 4,
    "worked_example_heading": 12,
    "numbered_question_with_local_boundaries": 16,
}
RELATION_QUOTAS = {
    "ratio": 12, "rate_work_motion": 12, "measurement_geometry": 12, "finance_percent": 12,
    "probability_counting": 12, "statistics_table": 8, "numeric_relationship": 8, "quantity_accounting": 8,
}
RELATION_CUES = {
    "rate_work_motion": r"\b(?:per (?:hour|minute|second|day)|speed|catch up|together.*(?:work|complete)|work.*(?:hours?|days?)|km/h|mph)\b",
    "probability_counting": r"\b(?:probability|chance|at random|permutations?|combinations?|how many ways|independent trials?)\b",
    "statistics_table": r"\b(?:mean|median|mode|frequency|standard deviation|sample size|weighted|table|distribution)\b",
    "finance_percent": r"\b(?:percent|discount|profit|compound interest|simple interest|annuity|sales tax|principal)\b|\d\s*%",
    "measurement_geometry": r"\b(?:area|volume|perimeter|converted?|height|width|meters?|centimeters?|feet|inches|liters?|gallons?)\b",
    "ratio": r"\b(?:ratio|proportion|proportional|for every|shares?|fractions?)\b",
    "numeric_relationship": r"\b(?:more than|less than|times as|exceeds|consecutive|twice|sum of|difference between)\b",
    "quantity_accounting": r"\b(?:total|remaining|each|cost|bought|tickets?|sold|left|marbles?|students?)\b",
}
RELATION_RULES = {label: re.compile(pattern, re.I) for label, pattern in RELATION_CUES.items()}
_DEMAND = re.compile(r"\b(?:find|determine|what|how many|how much|how far|calculate|compute)\b", re.I)
_WORDS = re.compile(r"[A-Za-z]{2,}")
_DIGIT = re.compile(r"[0-9]")


def identity_keys(src):
    return {(key, src[key]) for key in ("archive_id", "warc_id", "source_text_sha256") if src.get(key)}


def rank(seed, bucket, cid):
    return sha256(f"{PILOT_VERSION}:{seed}:{bucket}:{cid}".encode()).hexdigest()


def selection_bucket(candidate):
    method = candidate["extraction_method"]
    question = candidate["question"]["text"]
    if not 35 <= len(question) <= 1500 or not _DEMAND.search(question) or not _DIGIT.search(question):
        return None
    if not candidate["final_answer"]["text"].strip():
        control = "control_" + method
        return control if control in ROUTE_QUOTAS else None
    if len(_WORDS.findall(question)) < 9:
        return None
    cue = next((name for name, rule in RELATION_RULES.items() if rule.search(question)), None)
    if cue is None:
        return None
    return method if method in ROUTE_QUOTAS else f"relation:{cue}"


def offer(pool, seed, bucket, candidate, limit=384):
    cid = candidate["candidate_id"]
    value = -int(rank(seed, bucket, cid), 16)
    entry = (value, cid, candidate)
    if len(pool) < limit:
        heapq.heappush(pool, entry)
    elif value > pool[0][0]:
        heapq.heapreplace(pool, entry)


def build(candidates, documents, excluded_docs, output, seed):
    if output.exists():
        raise ValueError("Use a new private pilot output directory")
    exclusion_sources = list(load_jsonl(excluded_docs))
    excluded = set().union(*(identity_keys(d["source"]) for d in exclusion_sources))
    quotas = {**ROUTE_QUOTAS, **{f"relation:{key}": count for key, count in RELATION_QUOTAS.items()}}
    total = sum(quotas.values())
    pools = defaultdict(list)
    scanned = 0
    eligible = Counter()
    excluded_candidates = 0
    for row in load_jsonl(candidates):
        scanned += 1
        if identity_keys(row["source"]) & excluded:
            excluded_candidates += 1
            continue
        bucket = selection_bucket(row)
        if bucket:
            eligible[bucket] += 1
            offer(pools[bucket], seed, bucket, row)
    seen_sources = set()
    chosen = []
    chosen_candidates = set()
    counts = Counter()

    def select(bucket, row):
        ids = identity_keys(row["source"])
        candidate_id = row["candidate_id"]
        if ids & seen_sources or candidate_id in chosen_candidates:
            return False
        seen_sources.update(ids)
        chosen_candidates.add(candidate_id)
        chosen.append((bucket, row))
        counts[bucket] += 1
        return True

    for bucket, quota in quotas.items():
        for _, _, row in sorted(pools[bucket], reverse=True):
            select(bucket, row)
            if counts[bucket] >= quota:
                break
    if len(chosen) < total:
        # Backfill same anchor/control class with the lowest fixed rank from unused reservoirs.
        for control in (True, False):
            target = sum(count for key, count in quotas.items() if key.startswith("control_") == control)
            have = sum(count for key, count in counts.items() if key.startswith("control_") == control)
            remaining = [(rank(seed, "backfill", row["candidate_id"]), bucket, row)
                         for bucket in quotas if bucket.startswith("control_") == control for _, _, row in pools[bucket]]
            for _, bucket, row in sorted(remaining, key=lambda x: x[0]):
                if have >= target:
                    break
                have += select(bucket, row)
    if len(chosen) != total:
        raise ValueError(f"Unique stratified source pool supplied {len(chosen)} of {total} intended jobs")
    output.mkdir(parents=True)
    selected_file = output / "selected-candidates.jsonl"
    atomic_jsonl(selected_file, (row for _, row in chosen))
    policy_path = output / "pilot-selection.json"
    policy = {"policy_id": PILOT_VERSION, "scanned_candidates": scanned, "excluded_development_documents": len(exclusion_sources),
              "candidates_removed_by_previously_seen_source": excluded_candidates, "eligible_by_bucket": dict(eligible),
              "seed": seed, "quotas": quotas, "actual_selection_by_bucket": dict(counts), "selected_candidates": total,
              "reserved_one_candidate_per_source": True, "selection_is_model_blind": True,
              "evaluation_status": "DEVELOPMENT_PILOT_NOT_BLIND_DEV_OR_PREVALENCE_ESTIMATE",
              "selection_basis": "fixed SHA-256 rank within predeclared question cue and extraction-route strata",
              "source_exclusion_keys": ["archive_id", "warc_id", "source_text_sha256"],
              "input_candidates_sha256": sha_file(candidates), "excluded_documents_sha256": sha_file(excluded_docs),
              "selected_candidates_sha256": sha_file(selected_file), "tool_sha256": sha_file(Path(__file__)),
              "selection": [{"candidate_id": row["candidate_id"], "stratum": bucket, "rank": rank(seed, bucket, row["candidate_id"])}
                            for bucket, row in chosen]}
    atomic_json(policy_path, policy)
    package_summary = build_jobs(selected_file, documents, output, total)
    if package_summary["jobs"] != total or package_summary["unique_source_documents"] != total:
        raise ValueError("Frozen candidate reservoir does not resolve to one source document per review job")
    return {key: value for key, value in policy.items() if key != "selection"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("candidates", "documents", "exclude-documents", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--seed", type=int, default=3241202)
    a = p.parse_args(argv)
    print(json.dumps(build(a.candidates, a.documents, a.exclude_documents, a.out, a.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
