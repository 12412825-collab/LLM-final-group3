"""Run exact source-grounded construction and an isolated question-only recheck."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


def isolated():
    from sta324_checks.source_construction import solve_stem

    for raw in sys.stdin.buffer:
        item = json.loads(raw)
        if item.keys() != {"candidate_id", "question"}:
            raise ValueError("question-only process received additional data")
        try:
            family, value, units = solve_stem(item["question"])
            output = {"status": "MODELED", "family": family, "answer": str(value), "units": units}
        except (ValueError, ArithmeticError) as failure:
            output = {"status": "UNSUPPORTED", "reason": str(failure)}
        print(json.dumps({"candidate_id": item["candidate_id"], **output}, ensure_ascii=True))


def work(args):
    from sta324 import sc_data, sft
    from sta324_checks.source_construction import proposals
    from sta324_release.release import sha_file, sha_text, write_json, write_rows

    approval = sft._approval(args.approval)
    archive_sha = sha_file(args.archive)
    if archive_sha != approval["archive_sha256"]:
        raise ValueError("Course archive changed")
    members, all_rounds = sha256(), []
    seen_sources = set()
    with ZipFile(args.archive) as z, z.open(approval["records_member"]) as corpus:
        if z.namelist().count(approval["records_member"]) != 1:
            raise ValueError("Ambiguous approved ZIP member")
        for ordinal, raw in enumerate(corpus, 1):
            members.update(raw)
            row = json.loads(raw, object_pairs_hook=sft._unique_keys, parse_constant=sft._reject_constant)
            if row.get("split") not in (None, "train", "training") or sft.EVALUATION_MARKERS.intersection(row):
                raise ValueError("Non-training material in approved stream")
            document_id = row["id"]
            if document_id in seen_sources:
                raise ValueError("Duplicate archive document identity")
            seen_sources.add(document_id)
            original = row["text"]
            warc = sc_data.get_warc_id(row)
            if not warc:
                raise ValueError("Missing WARC ID in approved source stream")
            for proposal in proposals(original):
                identifier = "derived-" + sha_text(f"{document_id}:{proposal['local_id']}")[:24]
                all_rounds.append({**proposal, "candidate_id": identifier, "archive_id": document_id,
                                   "archive_row": ordinal, "warc_id": warc, "source_original_text": original,
                                   "source_text_sha256": sha_text(original)})
    if len(seen_sources) != sft.COURSE_ROWS or members.hexdigest() != approval["records_sha256"]:
        raise ValueError("Approved member count or hash changed")
    if len({r["candidate_id"] for r in all_rounds}) != len(all_rounds):
        raise ValueError("Duplicate route B candidate keys")

    job_rows = [{"candidate_id": row["candidate_id"], "question": row["question"]} for row in all_rounds]
    worker = [sys.executable, "-I", str(Path(__file__).resolve()), "--question-only", "--import-root", *args.import_root]
    job_bytes = "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in job_rows).encode("ascii")
    execution = subprocess.run(worker, input=job_bytes, capture_output=True, check=True)
    results = [json.loads(row) for row in execution.stdout.splitlines()]
    if [row["candidate_id"] for row in results] != [row["candidate_id"] for row in all_rounds]:
        raise ValueError("Question-only reply IDs and order differ")
    dispositions = []
    for record, modeled in zip(all_rounds, results):
        conflict = record["counterexample_search"]["potentially_conflicting_source_values"]
        aligned = (modeled["status"] == "MODELED" and all(modeled[field] == record[field] for field in ("family", "answer", "units")))
        status = "QUARANTINE_POTENTIAL_SOURCE_CONFLICT" if conflict else "MODELED_SOURCE_DERIVED" if aligned else "QUARANTINE_MODEL_DISAGREEMENT"
        dispositions.append({**record, "question_only": modeled, "decision": status})
    args.out.mkdir(parents=True)
    write_rows(args.out / "ledger.jsonl", dispositions)
    write_rows(args.out / "question-only-input.jsonl", job_rows)
    write_rows(args.out / "question-only-results.jsonl", results)
    counts = Counter(row["decision"] for row in dispositions)
    accepted = [item for item in dispositions if item["decision"] == "MODELED_SOURCE_DERIVED"]
    summary = {"archive_sha256": archive_sha, "member_sha256": members.hexdigest(), "documents": len(seen_sources),
               "decisions": dict(counts), "candidate_sources": len({r["archive_id"] for r in dispositions}),
               "accepted_families": dict(Counter(r["family"] for r in accepted)),
               "accepted_with_source_reference": sum(bool(r["source_answer_span"]) for r in accepted),
               "accepted_with_source_cot": sum(bool(r["solution_source_span"]) for r in accepted),
               "question_only_exit_code": execution.returncode, "model_input_fields": ["candidate_id", "question"],
               "file_sha256": {name: sha_file(args.out / name) for name in ("ledger.jsonl", "question-only-input.jsonl", "question-only-results.jsonl")}}
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "approval", "out"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--import-root", nargs="+", default=[str(Path(__file__).resolve().parents[1] / "src")])
    parser.add_argument("--question-only", action="store_true")
    args = parser.parse_args(argv)
    sys.path[:0] = args.import_root
    if args.question_only:
        isolated()
    else:
        if not args.archive or not args.approval or not args.out or args.out.exists():
            parser.error("--archive, --approval, and a new --out are required")
        work(args)


if __name__ == "__main__":
    main()
