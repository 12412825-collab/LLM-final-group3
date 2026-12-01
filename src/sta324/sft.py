"""Prepare SFT samples from the approved archive or exercise a synthetic checkpoint."""

import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from zipfile import BadZipFile, ZipFile

from .benchmark_config import MODEL_NAME


COURSE_ROWS = 100_000
PENDING = "DATA_PROVENANCE_PENDING"
TOY = "TOY / NOT OFFICIAL"
RECIPES = ("direct_qa", "source_steps")
EVALUATION_MARKERS = {"perturbation_type", "reference_answer", "validation_id", "test_id"}
EVALUATION_MEMBER = re.compile(r"(?:^|[/_. -])(?:val|valid|validation|test)(?=\d|[/_. -]|$)", re.IGNORECASE)
SPECIAL = re.compile(r"<\|[^<>\n]*\|>|</?think>", re.IGNORECASE)
HEADING = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+)?(question|problem|solution|(?:final )?answer)"
    r"(?:[ \t]*[:：][ \t]*|[ \t]*$)", re.IGNORECASE | re.MULTILINE,
)


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _reject_constant(_value):
    raise ValueError("invalid JSON constant")


def _read_object(path, label):
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys,
                           parse_constant=_reject_constant)
    except (OSError, ValueError, RecursionError):
        raise ValueError(f"{label} must be a readable JSON object") from None
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _clean(value):
    if isinstance(value, str):
        return value.strip()
    if type(value) is int:
        return str(value)
    return ""


def _source_parts(record):
    question, answer = (_clean(record.get(field)) for field in ("question", "answer"))
    solution = record.get("solution")
    if isinstance(solution, list) and all(isinstance(step, str) for step in solution):
        solution = "\n".join(step.strip() for step in solution if step.strip())
    if question and answer:
        return question, answer, _clean(solution)

    text = _clean(record.get("text"))
    headings = list(HEADING.finditer(text))
    kinds = tuple(heading[1].lower().split()[-1] for heading in headings)
    if not kinds or kinds[0] not in {"question", "problem"} or kinds[1:] not in {("answer",), ("solution", "answer")}:
        return "", "", ""
    chunks = [text[heading.end():end].strip() for heading, end in zip(
        headings, [*(heading.start() for heading in headings[1:]), len(text)]
    )]
    return chunks[0], chunks[-1], chunks[1] if len(chunks) == 3 else ""


def build_recipes(records):
    """Use explicit source text only. Source ordinals refer to archive row order."""
    recipes = {name: [] for name in RECIPES}
    seen = {name: set() for name in RECIPES}
    counts = Counter()
    source_answers = {}
    for ordinal, record in enumerate(records, 1):
        counts["source_rows"] += 1
        if not isinstance(record, dict):
            counts["malformed_rows"] += 1
            continue
        if record.get("split") not in (None, "train", "training") or EVALUATION_MARKERS.intersection(record):
            raise ValueError(f"non-training record at source row {ordinal}")
        question, answer, solution = _source_parts(record)
        if not question or not answer or answer == "None" or SPECIAL.search(question + "\n" + answer):
            counts["unusable_qa"] += 1
            continue
        key = " ".join(question.split())
        normalized_answer = " ".join(answer.split())
        if source_answers.setdefault(key, normalized_answer) != normalized_answer:
            counts["conflicting_answers"] += 1
            continue
        responses = {"direct_qa": answer}
        if solution and solution != answer and not SPECIAL.search(solution):
            responses["source_steps"] = f"{solution}\n\nAnswer: {answer}"
        else:
            counts["no_usable_source_steps"] += 1
        for recipe, response in responses.items():
            if key in seen[recipe]:
                counts[f"duplicate_{recipe}"] += 1
                continue
            seen[recipe].add(key)
            recipes[recipe].append({"source_row": ordinal, "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": response},
            ]})
    return recipes, dict(counts)


def _approval(path):
    if path is None:
        raise ValueError(f"{PENDING}: supply a course-verified provenance record")
    approval = _read_object(path, "provenance record")
    if (approval.get("status") != "COURSE_SOURCE_VERIFIED"
            or not isinstance(approval.get("archive_sha256"), str)
            or not re.fullmatch(r"[0-9a-fA-F]{64}", approval["archive_sha256"])
            or not isinstance(approval.get("course_reference"), str)
            or not approval["course_reference"].strip()
            or not isinstance(approval.get("records_member"), str)
            or Path(approval["records_member"]).suffix.lower() not in {".json", ".jsonl"}):
        raise ValueError(f"{PENDING}: incomplete or unverified course provenance record")
    if EVALUATION_MEMBER.search(approval["records_member"].replace("\\", "/")):
        raise ValueError(f"{PENDING}: selected member appears to be validation or test data")
    return approval


def _archive_records(bundle, member):
    if bundle.namelist().count(member) != 1:
        raise ValueError("approved records member must occur exactly once in the ZIP")
    with bundle.open(member) as binary, io.TextIOWrapper(binary, encoding="utf-8-sig") as stream:
        if member.lower().endswith(".jsonl"):
            for line_number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        yield json.loads(line, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
                    except (ValueError, RecursionError):
                        raise ValueError(f"invalid JSONL at archive line {line_number}") from None
        else:
            try:
                rows = json.load(stream, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
            except (ValueError, RecursionError):
                raise ValueError("invalid JSON in approved records member") from None
            if isinstance(rows, dict):
                rows = rows.get("train")
            if not isinstance(rows, list):
                raise ValueError("expected a JSON list or an object with a train list")
            yield from rows


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(archive, approval_path, config_path, output):
    approval = _approval(approval_path)
    if archive is None:
        raise ValueError("set --archive or STA324_TRAIN_ZIP to the approved archive")
    config = _read_object(config_path, "SFT config")
    if config.get("schema_version") != 1 or config.get("base_model") != MODEL_NAME:
        raise ValueError("expected the version 1 Qwen3-0.6B-Base SFT config")
    if output.exists():
        raise ValueError("output directory already exists")
    try:
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != approval["archive_sha256"].lower():
                raise ValueError(f"{PENDING}: archive SHA-256 does not match the approval")
            stream.seek(0)
            with ZipFile(stream) as bundle:
                recipes, counts = build_recipes(_archive_records(bundle, approval["records_member"]))
    except (OSError, BadZipFile, UnicodeError, RuntimeError, NotImplementedError):
        raise ValueError("could not read the approved ZIP records") from None
    if counts.get("source_rows", 0) != COURSE_ROWS:
        raise ValueError(f"expected exactly {COURSE_ROWS} source records")
    if not recipes["direct_qa"]:
        raise ValueError("no usable explicit QA pairs found in the approved records member")
    audit = {"status": "PREPARED / NOT TRAINED", "archive_sha256": digest,
             "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
             "counts": counts, "recipe_sizes": {name: len(rows) for name, rows in recipes.items()}}
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in recipes.items():
        with (output / f"{name}.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    _write_json(output / "audit.json", audit)
    return audit


_TOY_ROWS = (
    {"split": "train", "question": "Synthetic item A: 8 plus 9?", "answer": "17", "solution": "Add 8 and 9."},
    {"split": "train", "question": "Synthetic item B: 3 times 5?", "answer": "15", "solution": ["Add 5 three times."]},
)


def reload_smoke(checkpoint_path):
    checkpoint = _read_object(checkpoint_path, "toy checkpoint")
    if checkpoint.get("scope") != TOY or checkpoint.get("format") != "synthetic_lookup_v1":
        raise ValueError("expected the toy JSON checkpoint")
    expected = {_TOY_ROWS[0]["question"]: "17", _TOY_ROWS[1]["question"]: "15"}
    learned = checkpoint.get("learned")
    if not isinstance(learned, dict) or set(learned) != set(expected):
        raise ValueError("toy checkpoint rows do not match the smoke fixture")
    matches = sum(learned[question] == answer for question, answer in expected.items())
    if matches != len(expected):
        raise ValueError("reloaded toy checkpoint returned different answers")
    return {"scope": TOY, "reloaded": True, "matched": matches, "checked": len(expected)}


def smoke(output):
    recipes, counts = build_recipes(_TOY_ROWS)
    learned = {}
    for sample in recipes["direct_qa"]:
        question, answer = sample["messages"]
        learned[question["content"]] = answer["content"]
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / "checkpoint.json"
    _write_json(checkpoint, {"scope": TOY, "format": "synthetic_lookup_v1", "learned": learned})
    process = subprocess.run([sys.executable, "-m", "sta324.sft", "reload-smoke", "--checkpoint", str(checkpoint)],
                             check=True, capture_output=True, encoding="utf-8")
    audit = {"scope": TOY, "checkpoint_format": "synthetic_lookup_v1", "independent_process_reload": True,
             "counts": counts, "recipe_sizes": {name: len(rows) for name, rows in recipes.items()},
             "reload": json.loads(process.stdout)}
    _write_json(output / "audit.json", audit)
    return audit


def main(argv=None):
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--archive", type=Path, default=os.environ.get("STA324_TRAIN_ZIP"))
    preparation.add_argument("--approval", type=Path)
    preparation.add_argument("--config", type=Path, default=Path("config/sft.phase1.json"))
    preparation.add_argument("--output", type=Path, required=True)
    commands.add_parser("smoke").add_argument("--output", type=Path, required=True)
    commands.add_parser("reload-smoke").add_argument("--checkpoint", type=Path, required=True)
    args = root.parse_args(argv)
    try:
        if args.command == "prepare":
            report = prepare(args.archive, args.approval, args.config, args.output)
        elif args.command == "smoke":
            report = smoke(args.output)
        else:
            report = reload_smoke(args.checkpoint)
    except ValueError as exc:
        root.error(str(exc))
    except (OSError, subprocess.CalledProcessError):
        root.error("could not write artifacts or independently reload the toy checkpoint")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
