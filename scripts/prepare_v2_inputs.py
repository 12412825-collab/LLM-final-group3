"""Join frozen v1 seeds, v2 source reviews and question-only construction evidence."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from sta324_checks.source_construction import derived_case
from sta324_release.release import rows, sha_file, write_json, write_rows


def load(path):
    return json.loads(path.read_bytes())


def carry_v1(root):
    release = root / "release"
    manifest = load(release / "manifest.json")
    if not manifest["formal_training_release"]:
        raise ValueError("a finalized v1 release is required")
    ids = set()
    for name in ("D1.paired.jsonl", "short-only.jsonl"):
        if sha_file(release / name) != manifest["files"][name]["sha256"]:
            raise ValueError("v1 release data changed")
        ids.update(row["candidate_id"] for row in rows(release / name))
    matched, ledger = [], []
    for name in ("legacy-recheck", "review", "review-full-extension"):
        matched.extend(row for row in rows(root / name / "accepted-casebook.jsonl") if row["candidate_id"] in ids)
        ledger.extend(row for row in rows(root / name / "review-ledger.jsonl") if row["candidate_id"] in ids)
    if {r["candidate_id"] for r in matched} != ids or {r["candidate_id"] for r in ledger} != ids:
        raise ValueError("unable to recover every v1 release seed and review by ID")
    return matched, ledger, sha_file(release / "manifest.json")


def reserve_candidate(candidate):
    source = candidate["source"]
    return {"candidate_id": candidate["candidate_id"], "archive_id": source.get("archive_id", candidate.get("document_id")),
            "archive_row": source["archive_row"], "warc_id": source["warc_id"],
            "source_text_sha256": source.get("source_text_sha256"), "question": candidate["question"]["text"]}


def reserve_construction(row):
    return {key: row[key] for key in ("candidate_id", "archive_id", "archive_row", "warc_id", "source_text_sha256", "question")}


def split_constructed(items, exposed, held_sources):
    # Independent by archive source exposure. Result coverage is conditioned on a fixed constructible relation.
    seed = "sta324-v2-conditional-source-v1:"
    def rank(archive_id):
        return int(sha256((seed + archive_id).encode()).hexdigest(), 16)
    options = [row for row in items if row["archive_id"] not in exposed and row["archive_id"] not in held_sources
               and rank(row["archive_id"]) % 5 == 0 and row["archive_row"] > 18_000]
    options.sort(key=lambda row: (rank(row["archive_id"]), row["candidate_id"]))
    splits, seen, families = {"application": [], "pressure": []}, set(), set()
    for row in options:
        family = row["family"]
        if row["archive_id"] in seen or family in families and len(splits["application"]) < 2:
            continue
        key = "application" if len(splits["application"]) < 2 else "pressure"
        if len(splits[key]) >= 2:
            continue
        splits[key].append(row)
        seen.add(row["archive_id"])
        families.add(family)
    # Keep every selected source out of training, including other questions from the same document.
    return splits, seen


def work(args):
    v1_cases, v1_ledger, v1_hash = carry_v1(args.v1)
    real_cases, real_ledger = list(v1_cases), list(v1_ledger)
    inputs = {"v1": v1_hash}
    for root in args.review:
        book, ledger = root / "accepted-casebook.jsonl", root / "review-ledger.jsonl"
        real_cases.extend(rows(book))
        real_ledger.extend(rows(ledger))
        inputs[root.name] = {"verified": sha_file(book), "reviews": sha_file(ledger)}

    frozen, frozen_inputs = [], {}
    for ordinal, path in enumerate(args.reserved, 1):
        frozen.extend(reserve_candidate(row) for row in rows(path))
        frozen_inputs[f"{ordinal}:{path.parent.name}"] = sha_file(path)
    frozen_sources = {row["archive_id"] for row in frozen}
    exposures = load(args.exposed)
    exposed_ids = set(exposures["archive_ids"] if isinstance(exposures, dict) else exposures)
    construction_path = args.construction / "ledger.jsonl"
    construction = list(rows(construction_path))
    constructed = [row for row in construction if row["decision"] == "MODELED_SOURCE_DERIVED"]
    heldout, reserved_constructed_sources = split_constructed(constructed, exposed_ids, frozen_sources)
    for tier, cohort in heldout.items():
        frozen.extend({**reserve_construction(row), "cohort": tier} for row in cohort)

    for row in construction:
        case = derived_case(row) if row["decision"] == "MODELED_SOURCE_DERIVED" else None
        if not case:
            real_ledger.append({"candidate_id": row["candidate_id"], "decision": "UNSUPPORTED",
                                "review_origin": "automated", "is_human": False,
                                "reason_codes": [row["decision"]], "source_evidence": row})
            continue
        # Structural review uses its own immutable source reservation, independently of label acceptance.
        real_cases.append(case)
        real_ledger.append({"candidate_id": row["candidate_id"], "disposition": "AUTO_VERIFIED", "review_origin": "automated",
                            "is_human": False, "source": case["source"], "source_text_hash": case["source_text_hash"],
                            "verification": case["verification"], "short_target_supported": True,
                            "source_cot_supported": case["usage"]["source_cot_supported"],
                            "reasons_nonexclusive": [] if row["source_answer_span"] else ["SOURCE_DERIVED_TARGET_NO_PUBLISHED_NUMERIC_FINAL"]})

    if len({row["candidate_id"] for row in real_ledger}) != len(real_ledger):
        raise ValueError("review cohorts contain duplicate IDs")
    args.out.mkdir(parents=True)
    write_rows(args.out / "casebook.jsonl", real_cases)
    write_rows(args.out / "review-ledger.jsonl", real_ledger)
    write_rows(args.out / "evaluation-reserve.jsonl", frozen)
    for tier, cohort in heldout.items():
        write_rows(args.out / f"derived-{tier}.jsonl", cohort)
    receipt = {"v1_carried_seeds": len(v1_cases), "reviews": len(real_ledger), "before_grouping": len(real_cases),
               "v2_case_families": dict(Counter(case["verification"]["checker"] if "checker" in case["verification"] else "v1" for case in real_cases)),
               "construction_review_rows": len(construction), "construction_sha256": sha_file(construction_path),
               "reserved_original_audit_sources": len(frozen_sources), "derived_reserve_sources": len(reserved_constructed_sources),
               "prior_exposure_sha256": sha_file(args.exposed), "frozen_input_sha256": frozen_inputs, "review_inputs": inputs,
               "derived_reserve_policy": "hash bucket 0; preregistered prior source exclusion; keep original independent cohorts separate",
               "outputs": {path.name: sha_file(path) for path in sorted(args.out.glob("*.jsonl"))}}
    write_json(args.out / "input-receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("v1", "construction", "exposed", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in ("review", "reserved"):
        parser.add_argument(f"--{field}", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("use a new --out directory")
    work(args)


if __name__ == "__main__":
    main()
