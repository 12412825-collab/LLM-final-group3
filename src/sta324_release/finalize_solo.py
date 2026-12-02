"""Bind the frozen source, group and real collator receipts to a data-only version."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import re

from .release import rows, sha_file, write_json, write_rows


VARIANTS = {"D1": "D1.paired.jsonl", "D2": "D2.paired.jsonl", "short-only": "short-only.jsonl"}


def load(path):
    return json.loads(path.read_bytes())


def file_assert(path, expected):
    if sha_file(path) != expected:
        raise ValueError(f"file receipt mismatch: {path.name}")


def corpus_evidence(corpus, course):
    execution_path = corpus / "cpu_execution_receipt.json"
    profiles_path = corpus / "profile/source-profile.json"
    integrity_path = corpus / "audit/source_integrity_audit.json"
    execution = load(execution_path)
    profile, integrity = load(profiles_path), load(integrity_path)
    ingest = load(corpus / "ingest/ingest.manifest.json")
    search_path = corpus / "extract/extract.manifest.json"
    search = load(search_path)
    span_path = corpus / "audit/audit.manifest.json"
    span = load(span_path)
    if (execution["all_stages_pass"] is not True or [stage["exit_code"] for stage in execution["stages"]] != [0, 0, 0]
            or integrity["counts"]["source_integrity_failures"] != 0
            or integrity["counts"]["valid_spans"] != integrity["counts"]["checked_spans"]
            or profile["documents"] != course["archive_rows"]
            or profile["candidates"] != search["counts"]["candidates"]
            or profile["candidates"] != integrity["counts"]["candidate_records"]):
        raise ValueError("full-corpus execution or source-span evidence is incomplete")
    member = ingest["counts"]["records_member_sha256"]
    archive = ingest["inputs"].get("sha256")
    if archive != course["archive_sha256"] or member != course["member_sha256"]:
        raise ValueError("full profile and release member SHA-256 differ")
    audit_outputs = {entry["name"]: entry for entry in span["outputs"]}
    file_assert(integrity_path, audit_outputs[integrity_path.name]["sha256"])
    documents_hash = sha_file(corpus / "ingest/documents.jsonl")
    candidates_hash = sha_file(corpus / "extract/candidates.jsonl")
    if (profile["inputs"]["documents"] != documents_hash or profile["inputs"]["candidates"] != candidates_hash
            or span["inputs"]["documents"]["sha256"] != documents_hash
            or span["inputs"]["candidates"]["sha256"] != candidates_hash):
        raise ValueError("corpus reports refer to different source or candidate bytes")
    for name in ("legacy-alignment.jsonl", "prior-signal-explicit-remainder.jsonl"):
        file_assert(corpus / "profile" / name, profile["outputs"][name])
    addendum_path = corpus / "profile/legacy-semantic-addendum.json"
    addendum = load(addendum_path)
    if (addendum["archive_sha256"] != course["archive_sha256"] or
            addendum["ledger_sha256"] != profile["inputs"]["historic_ledger"] or
            addendum["question_only_worker_exit"] != 0):
        raise ValueError("historical semantic addendum refers to different source or ledger bytes")
    return {
        "documents": profile["documents"], "documents_with_any_candidate": profile["documents_with_any_candidate"],
        "documents_without_candidate": profile["documents_without_candidate"], "candidate_intervals": profile["candidates"],
        "source_spans_replayed": integrity["counts"]["checked_spans"], "source_spans_valid": integrity["counts"]["valid_spans"],
        "legacy_source_alignment": profile["legacy_source_alignment"],
        "legacy_semantic_addendum_sha256": sha_file(addendum_path),
        "documents_sha256": documents_hash, "candidate_intervals_sha256": candidates_hash,
        "receipts": {path.name: sha_file(path) for path in (execution_path, profiles_path, integrity_path, search_path, span_path)},
    }


def dataset_evidence(root, package):
    for name, binding in package["files"].items():
        path = root / name
        file_assert(path, binding["sha256"])
        if sum(1 for _ in rows(path)) != binding["rows"]:
            raise ValueError(f"release row receipt mismatch: {name}")
    d1, d2, short_only = (list(rows(root / path)) for path in VARIANTS.values())
    group_rows = {row["id"]: row for row in rows(root / "group-members.jsonl")}
    origins = {row["candidate_id"]: row for row in rows(root / "lineage.jsonl")}
    primary = {row["candidate_id"]: row for row in rows(root / "dispositions.jsonl")}
    files = {row["candidate_id"]: row for row in d1 + short_only}
    for candidate_id, row in files.items():
        group = group_rows.get(candidate_id, {})
        lineage = origins.get(candidate_id, {})
        disposition = primary.get(candidate_id, {})
        expected = "RELEASE_SHORT_ONLY" if row["variant"] == "short_only" else "RELEASE_PAIRED"
        if (group.get("protected_by") != [] or row["split"] != "train" or group.get("split") != "train"
                or group.get("group_id") != row["group_id"] or lineage.get("group_id") != row["group_id"]
                or lineage.get("archive_id") != row["document_id"] or not lineage.get("answer_spans")
                or disposition.get("disposition") != expected
                or (expected == "RELEASE_PAIRED" and not lineage.get("solution_spans"))):
            raise ValueError(f"release protection, disposition or lineage differs for {candidate_id}")
    if (len(files) != len(d1) + len(short_only) or len(origins) != len(files)
            or len(d1) != len(d2) or not d1
            or any((a["candidate_id"], a["group_id"], a["split"], a["messages"][0], a["answer"])
                    != (b["candidate_id"], b["group_id"], b["split"], b["messages"][0], b["answer"])
                    for a, b in zip(d1, d2))):
        raise ValueError("paired or short-only partition does not reconcile")
    return {
        "paired_rows": len(d1), "short_only_rows": len(short_only),
        "quarantine_rows": package["files"]["quarantine.jsonl"]["rows"],
        "source_counts": dict(Counter(row["document_id"] for row in files.values()).most_common()),
        "group_count": len({row["group_id"] for row in files.values()}),
        "answer_types": dict(Counter(row["answer_type"] for row in files.values())),
    }


def label_evidence(release, labels, package):
    path = labels / "collator_audit.json"
    audit = load(path)
    if (audit["status"] != "PASS" or audit["pairs_match_in_order"] is not True
            or audit["truncations_performed"] != 0 or audit["model_loaded"] or audit["gpu_used"]
            or audit["optimizer_steps"] != 0 or audit["terminal_hook_probe"]["matched"] is not True
            or audit["terminal_policy"]["accepted_tokens"] != [151643, 151645]):
        raise ValueError("real collator or historical dual-stop check failed")
    for variant, name in VARIANTS.items():
        source = package["files"][name]
        evidence = audit["variants"][variant]
        if (audit["input_files_sha256"][variant] != source["sha256"] or evidence["rows"] != source["rows"]
                or evidence["rows_pass"] != source["rows"] or evidence["rows_fail"] != 0
                or evidence["status"] != ("PASS" if source["rows"] else "EMPTY_INPUT")
                or evidence["supervised_stop_counts"] != ({"151645": source["rows"]} if source["rows"] else {})):
            raise ValueError(f"collator receipt and frozen {variant} view disagree")
        file_assert(release / name, source["sha256"])
    for name, digest in audit["outputs_sha256"].items():
        file_assert(labels / name, digest)
    return {"receipt_sha256": sha_file(path), "runtime": audit["runtime"], "variants": audit["variants"],
            "max_length": audit["max_length"], "course_template_sha256": audit["course_template_sha256"],
            "tokenizer_sha256": audit["tokenizer_sha256"], "historical_trainer": audit["historical_training_git"],
            "terminal": audit["terminal_policy"], "terminal_probe": audit["terminal_hook_probe"]}


def protection_paths(release):
    members = {row["id"]: row for row in rows(release / "group-members.jsonl")}
    neighbors = defaultdict(list)
    for edge in rows(release / "group-edges.jsonl"):
        neighbors[edge["left"]].append((edge["right"], edge["kind"]))
        neighbors[edge["right"]].append((edge["left"], edge["kind"]))
    # Shadow rows held out historically also reappear in a frozen reviewed dev view.
    rooted = {identifier for identifier, row in members.items() if row["pool"] != "current" and
              row["protected_by"] and (row["split"] in {"dev", "excluded"} or row["pool"].casefold().startswith("d0"))}
    visited = dict.fromkeys(rooted)
    pending = deque(sorted(rooted))
    while pending:
        source = pending.popleft()
        for target, reason in neighbors[source]:
            if target not in visited:
                visited[target] = (source, reason)
                pending.append(target)
    paths = []
    for row in rows(release / "dispositions.jsonl"):
        if "CONNECTED_TO_FROZEN_PROTECTION_POOL" not in row["cross_reasons"]:
            continue
        current = row["candidate_id"]
        if current not in visited:
            raise ValueError(f"missing transitive protection witness for {current}")
        steps = []
        while visited[current] is not None:
            neighbor, reason = visited[current]
            steps.append({"from": current, "to": neighbor, "kind": reason})
            current = neighbor
        paths.append({"candidate_id": row["candidate_id"], "anchor_id": current,
                      "anchor_pool": members[current]["pool"], "anchor_split": members[current]["split"], "edges": steps})
    return paths


def finalize(release, corpus, labels, commit):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("specify the exact personal-branch commit SHA")
    path = release / "release-evidence.json"
    package = load(path)
    if package.get("course_validation_input") or package.get("training_started") or not package.get("no_new_blind_dev"):
        raise ValueError("unexpected data scope for the solo release")
    source = corpus_evidence(corpus, package["course"])
    lengths = dataset_evidence(release, package)
    supervision = label_evidence(release, labels, package)
    paths = protection_paths(release)
    path_output = release / "protected-paths.jsonl"
    write_rows(path_output, paths)
    if len(paths) != package["cross_reasons_nonexclusive"].get("CONNECTED_TO_FROZEN_PROTECTION_POOL", 0):
        raise ValueError("exclusion paths do not reconcile with protected disposition count")
    manifest = {
        "version": package["version"], "status": "AUDITED_DATA_ONLY_TRAIN_VIEWS", "code_commit": commit,
        "formal_training_release": True, "release_scope": "versioned train views, no new benchmark dev or training run",
        "training_started": False, "course_validation_input": False, "review_origin": "automated",
        "release_evidence_sha256": sha_file(path), "course": package["course"], "source_extraction": source,
        "funnel": {"reviewed_unique": package["reviewed_total"], "math_candidates_entering_group": package["math_replay_candidates_before_grouping"],
                   "terminal_dispositions": package["dispositions_exclusive"], "cross_reasons_nonexclusive": package["cross_reasons_nonexclusive"]},
        "coverage": lengths, "files": package["files"], "supervision": supervision,
        "protection_paths": {"rows": len(paths), "sha256": sha_file(path_output)},
        "limitations": ["Bounded automatic mathematical models with source-only reasoning; no independent human precision estimate.",
                        "No new blind development set. Historical train/dev and shadow groups are protected.",
                        "Lexical near-duplicate checks do not prove all semantic equivalences; grouping also uses known fine relation templates.",
                        "A data-only release makes no statement about accuracy or optimization outcomes."],
    }
    write_json(release / "manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "corpus", "labels"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args(argv)
    result = finalize(args.release, args.corpus, args.labels, args.code_commit)
    print(json.dumps({key: result[key] for key in ("version", "status", "coverage", "funnel")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
