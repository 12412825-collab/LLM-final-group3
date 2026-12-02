"""Replay the historical explicit QA ledger against the approved archive and frozen D0."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import sc_data, sc_task_data, sft


HISTORICAL_BLOCK = "LEGACY_DOCUMENT_IDENTITY_GATE"
CONFLICT = "EXACT_QUESTION_ANSWER_CONFLICT"


def _file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _text_hash(value):
    return sha256(value.encode("utf-8")).hexdigest()


def _rows(path, receipt=None):
    with path.open("rb") as stream:
        if receipt is not None:
            if file_digest(stream, "sha256").hexdigest() != receipt["sha256"]:
                raise ValueError(f"frozen artifact hash mismatch: {path.name}")
            stream.seek(0)
        rows = [json.loads(line) for line in stream]
    if receipt is not None and len(rows) != receipt["rows"]:
        raise ValueError(f"frozen artifact row count mismatch: {path.name}")
    return rows


def _comparison_rows(root, archive_sha256, *, reviewed=False):
    receipt_path = root / ("summary.json" if reviewed else "manifest.json")
    receipt = sft._read_object(receipt_path, "frozen data receipt")
    if receipt["archive_sha256"] != archive_sha256:
        raise ValueError("frozen comparison data references a different archive")
    if reviewed:
        if receipt["data_status"] != "REVIEWED_CANDIDATES_ONLY_NOT_TRAINING_READY":
            raise ValueError("expected a private reviewed-candidate receipt")
        split_root = root / "d1-short"
        split_receipts = receipt["private_views"]["d1-short"]
    else:
        if receipt["variant"] != "D0-source-arithmetic-v1":
            raise ValueError("expected the frozen D0 course-source receipt")
        split_root = root
        split_receipts = receipt["splits"]
    lineage_rows = _rows(root / "lineage.jsonl", receipt["lineage"])
    lineage = {row["id"]: row for row in lineage_rows}
    if len(lineage) != len(lineage_rows):
        raise ValueError("duplicate comparison lineage ID")
    comparison = []
    for split in ("train", "dev"):
        for row in _rows(split_root / f"{split}.jsonl", split_receipts[split]):
            origin = lineage.pop(row["id"])
            ordinal = origin["source_row" if reviewed else "row"]
            if reviewed and (row["source_doc_id"] != origin["source_doc_id"] or split != origin["split"]):
                raise ValueError("reviewed comparison lineage changed")
            identifier = row["id"]
            comparison.append({**row, "ordinal": ordinal, "archive_id": origin["archive_id"],
                               "split": split, "historical_id": identifier, "comparison": root.name,
                               "bucket": "prior_reviewed" if reviewed else "prior_d0",
                               "id": f"{root.name}/{split}/{identifier}"})
    if lineage:
        raise ValueError("comparison lineage rows remained unjoined")
    return comparison, _file_hash(receipt_path)


def _verify_legacy_row(source, extracted, historical):
    text = source["text"]
    if (source["id"] != historical["archive_id"] or sc_data.get_warc_id(source) != historical["warc_id"]
            or len(text) != historical["source_characters"] or _text_hash(text) != historical["source_text_sha256"]
            or extracted != tuple(historical[field] for field in ("question", "answer", "rationale"))):
        raise ValueError(f"historical QA differs from archive at {historical['candidate_id']}")
    for span in historical["source_spans"].values():
        left, right = span["start"], span["end"]
        if not 0 <= left <= right <= len(text) or _text_hash(text[left:right]) != span["sha256"]:
            raise ValueError(f"historical QA span differs from archive at {historical['candidate_id']}")


def _shingles(row):
    return frozenset(sc_data._shingles(sc_data._tokens(row["question"])))


def _matched(rows):
    return [{"collection": row["comparison"], "split": row["split"], "id": row["historical_id"]}
            for row in rows]


def run(archive, approval, historical_ledger, d0, output, reviewed_batches=()):
    """Publish an aggregate receipt plus 408 technical review records without creating data splits."""
    archive_sha256 = sft._approval(approval)["archive_sha256"].lower()
    saved = _rows(historical_ledger)
    historical = {row["candidate_id"]: row for row in saved}
    expected = Counter({HISTORICAL_BLOCK: 404, CONFLICT: 4})
    if (len(historical) != len(saved) or Counter(row["primary_reject_reason"] for row in saved) != expected
            or any(row["archive_sha256"] != archive_sha256 for row in saved)):
        raise ValueError("historical ledger must contain the 404 blocked candidates and 4 conflict rows")

    comparisons, d0_sha = _comparison_rows(d0, archive_sha256)
    reviewed_shas = {}
    for path in reviewed_batches:
        if path.name in reviewed_shas or path.name == d0.name:
            raise ValueError("comparison collection basenames must be unique")
        rows, reviewed_shas[path.name] = _comparison_rows(path, archive_sha256, reviewed=True)
        comparisons.extend(rows)

    by_ordinal = defaultdict(list)
    for row in comparisons:
        by_ordinal[row["ordinal"]].append(row)
    audited = {}
    aliases = {}
    live_warc = set()
    corpus = Counter()

    def observe(ordinal, source, extracted):
        candidate_id = f"source-{ordinal}"
        nested = source.get("metadata")
        nested = nested.get("warc_id") if isinstance(nested, dict) else None
        canonical_warc = sc_data._warc_record_key(sc_data.get_warc_id(source))
        if canonical_warc:
            corpus["valid_warc_id"] += 1
            live_warc.add(canonical_warc)
        if sc_data._warc_record_key(nested):
            corpus["valid_metadata_warc_id"] += 1
        prior = by_ordinal.get(ordinal, ())
        if prior or candidate_id in historical:
            aliases[ordinal] = source["id"]
        for row in prior:
            if (source["id"] != row["archive_id"] or not canonical_warc
                    or sc_data._digest(sc_data.get_warc_id(source)) != row["source_doc_id"]):
                raise ValueError(f"frozen source lineage differs from archive at row {ordinal}")
        question, answer, _ = extracted
        if question and answer and not sft.SPECIAL.search(question + "\n" + answer):
            if candidate_id not in historical:
                raise ValueError(f"an extracted QA was absent from the historical ledger: {candidate_id}")
            row = historical[candidate_id]
            _verify_legacy_row(source, extracted, row)
            audited[candidate_id] = {"candidate_id": candidate_id, "source_row": ordinal, "archive_id": source["id"],
                                     "warc_id": row["warc_id"], "source_text_sha256": row["source_text_sha256"],
                                     "historical_filter_reason": row["primary_reject_reason"]}

    groups = {}

    def collect_groups(lookup):
        groups.update((ordinal, lookup(raw_id, ordinal)) for ordinal, raw_id in aliases.items())

    survivors, evidence = sc_data._course_qa(archive, approval, observe_source=observe,
                                             observe_document_groups=collect_groups, allow_insufficient=True,
                                             group_document_aliases=True)
    if set(audited) != set(historical):
        raise ValueError("some historical candidates were absent from the replay")
    survivor_by_id = {row["id"]: row for row in survivors}
    expected_survivors = {key for key, row in historical.items() if row["primary_reject_reason"] == HISTORICAL_BLOCK}
    if set(survivor_by_id) != expected_survivors or evidence["source_counts"].get("conflicting_exact_question_rows") != 4:
        raise ValueError("the historical 404 survivors or four excluded conflict rows changed")

    for row in comparisons:
        group, stable = groups[row["ordinal"]]
        if not stable:
            raise ValueError("comparison source identity is unverified")
        row["source_doc_id"] = group

    threshold = sc_data._NEAR_DUPLICATE_THRESHOLD
    all_rows = survivors + comparisons
    train, dev = sc_data.grouped_split(all_rows, seed=42, dev_fraction=.15, threshold=threshold)
    comparison_ids = {row["id"]: row for row in comparisons}
    cluster_by_id = {row["id"]: row["cluster_id"] for row in train + dev}
    comparisons_by_cluster = defaultdict(list)
    comparisons_by_source = defaultdict(list)
    comparisons_by_gram = defaultdict(list)
    comparison_signatures = {}
    for row in comparisons:
        comparisons_by_cluster[cluster_by_id[row["id"]]].append(row)
        comparisons_by_source[row["source_doc_id"]].append(row)
        signature = comparison_signatures[row["id"]] = _shingles(row)
        for gram in signature:
            comparisons_by_gram[gram].append(row["id"])

    reason_counts = Counter()
    confidence_counts = Counter()
    identity_clears = 0
    auto_eligible = 0
    for identifier, record in audited.items():
        group, stable = groups[record["source_row"]]
        record.update(source_group=group, source_group_verified=stable)
        direct_source = comparisons_by_source[group]
        signature = _shingles(historical[identifier])
        possible_matches = {key for gram in signature for key in comparisons_by_gram.get(gram, ())}
        direct_lexical = [comparison_ids[key] for key in sorted(possible_matches)
                          if sc_data._is_near_duplicate(signature, comparison_signatures[key], threshold)]
        cluster = cluster_by_id.get(identifier)
        connected = comparisons_by_cluster.get(cluster, ())
        reasons = []
        assessment = sc_task_data.assess(survivor_by_id[identifier]) if identifier in survivor_by_id else None
        confidence = assessment["confidence"] if assessment else None
        if not assessment:
            reasons.append(CONFLICT)
        else:
            if stable != assessment["grouping_safe"]:
                raise ValueError("QA assessment disagrees with archive document grouping")
            identity_clears += stable
            confidence_counts[confidence] += 1
            if not stable:
                reasons.append("UNVERIFIED_DOCUMENT_IDENTITY")
            if not assessment["d0"]:
                reasons.append(confidence.upper())
        overlaps = {}
        for bucket in ("prior_d0", "prior_reviewed"):
            for kind, matches in (("source", direct_source), ("lexical_or_exact", direct_lexical),
                                  ("connected_group", connected)):
                field = f"{bucket}_{kind}_overlaps"
                overlaps[field] = _matched(row for row in matches if row["bucket"] == bucket)
                if overlaps[field]:
                    reasons.append(field.upper())
        auto_eligible += assessment is not None and not reasons
        record.update(automatic_filter_reasons=reasons, confidence=confidence,
                      source_qa_component=cluster, **overlaps)
        reason_counts.update(reasons)

    summary = {**evidence, "historical_ledger_sha256": _file_hash(historical_ledger),
               "frozen_d0_manifest_sha256": d0_sha, "prior_reviewed_summary_sha256": reviewed_shas,
               "archive_valid_warc_id_rows": corpus["valid_warc_id"],
               "archive_valid_metadata_warc_id_rows": corpus["valid_metadata_warc_id"],
               "archive_distinct_canonical_warc_ids": len(live_warc),
               "historical_candidate_count": len(audited), "historical_document_blocked_reaudited": len(survivors),
               "historical_exact_conflicts_still_excluded": len(audited) - len(survivors),
               "survivors_passing_document_identity": identity_clears,
               "survivor_math_confidence": dict(confidence_counts), "automatically_eligible": auto_eligible,
               "automatic_filter_counts_all_408": dict(reason_counts),
               "comparison_denominators": dict(Counter(row["bucket"] for row in comparisons)),
               "near_duplicate_rule": {"tokens": "number-masked trigrams", "jaccard_threshold": str(threshold)},
               "sensitive_data_status": "PRIVATE_AUDIT_ONLY", "split_assignment_published": False}
    output.mkdir(parents=True, exist_ok=True)
    destination = [output / "qa-reaudit.jsonl", output / "qa-reaudit.json"]
    if any(path.exists() for path in destination):
        raise ValueError("QA re-audit output already exists")
    with TemporaryDirectory(dir=output) as temp:
        temporary = Path(temp)
        summary["audit_rows"] = sc_data._write_rows(temporary / destination[0].name, audited.values())
        (temporary / destination[1].name).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for target in destination:
            (temporary / target.name).rename(target)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "approval", "historical-ledger", "d0", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--reviewed-batch", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    result = run(args.archive, args.approval, args.historical_ledger, args.d0, args.output, args.reviewed_batch)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
