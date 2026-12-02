"""Resolve an option-letter versus math-value mismatch in the historical QA ledger."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile

def latex_number(value):
    value = value.strip()
    return Fraction(re.sub(r"\\frac\{([0-9]+)\}\{([1-9][0-9]*)\}", r"\1/\2", value))


def solve(question):
    pattern = r"\|\s*\\frac\{([a-z])\}\{([1-9]\d*)\}\s*([-+])\s*(\\frac\{\d+\}\{[1-9]\d*\})\s*\|\s*<\s*(\\frac\{\d+\}\{[1-9]\d*\})"
    inequality, scale, sign, offset, radius = re.search(pattern, question).groups()
    goal = re.search(r"could be all of the following except", question, re.I)
    if goal is None:
        raise ValueError("unsupported goal")
    options = dict(re.findall(r"(?m)^([A-E])\.\s*(?:\\\()?([^\n]*?)(?:\\\))?\s*$", question))
    if set(options) != set("ABCDE"):
        raise ValueError("expected exactly five answer choices")
    factor = Fraction(1, int(scale))
    offset = latex_number(offset) * (-1 if sign == "-" else 1)
    radius = latex_number(radius)
    if radius <= 0:
        raise ValueError("unsupported nonpositive radius")
    values = {letter: latex_number(value) for letter, value in options.items()}
    probes = {letter: abs(value * factor + offset) for letter, value in values.items()}
    excluded = [letter for letter, value in probes.items() if value >= radius]
    if len(excluded) != 1:
        raise ValueError("problem does not have exactly one exception")
    return {"variable": inequality, "factor": str(factor), "offset": str(offset), "radius": str(radius),
            "lower": str((-radius - offset) / factor), "upper": str((radius - offset) / factor),
            "options": {key: str(value) for key, value in values.items()},
            "absolute_substitutions": {key: str(value) for key, value in probes.items()}, "letter": excluded[0],
            "excluded_value": str(values[excluded[0]])}


def adjudicate(args):
    from sta324_release.release import rows, sha_file, write_json

    record = next(row for row in rows(args.ledger) if row["candidate_id"] == args.candidate)
    ordinal = int(record["candidate_id"].removeprefix("source-"))
    approved = json.loads(args.approval.read_bytes())
    archive_hash = sha_file(args.archive)
    if approved["archive_sha256"] != archive_hash or record["archive_sha256"] != archive_hash:
        raise ValueError("archive receipt differs")
    with ZipFile(args.archive) as z, z.open(approved["records_member"]) as stream:
        doc = next(json.loads(raw) for index, raw in enumerate(stream, 1) if index == ordinal)
    text = doc["text"]
    if doc["id"] != record["archive_id"] or sha256(text.encode()).hexdigest() != record["source_text_sha256"]:
        raise ValueError("source receipt differs")
    for role, binding in record["source_spans"].items():
        value = text[binding["start"]:binding["end"]]
        if sha256(value.encode()).hexdigest() != binding["sha256"] or value != record["rationale" if role == "solution" else role]:
            raise ValueError(f"source {role} span differs")
    question_bytes = json.dumps({"question": record["question"]}).encode()
    proc = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--question-only"],
                          input=question_bytes, capture_output=True, check=True)
    result = json.loads(proc.stdout)
    letter = record["answer"].strip()
    interval_pattern = rf"(-?\d+)\s*<\s*{result['variable']}\s*<\s*(\\frac\{{\d+\}}\{{\d+\}})"
    intervals = [(str(Fraction(a)), str(latex_number(b))) for a, b in re.findall(interval_pattern, record["rationale"])]
    if letter != result["letter"] or not intervals or set(intervals) != {(result["lower"], result["upper"])}:
        raise ValueError("same-source answer or solution conflicts with exact replay")
    summary = {"candidate_id": record["candidate_id"], "archive_row": ordinal, "archive_id": record["archive_id"],
               "archive_sha256": archive_hash, "ledger_sha256": sha_file(args.ledger), "source_text_sha256": record["source_text_sha256"],
               "question_only_worker_exit": proc.returncode, "question_only_sha256": sha256(question_bytes).hexdigest(),
               "question_only_output_sha256": sha256(proc.stdout).hexdigest(), "source_spans": record["source_spans"],
               "result": result, "source_interval_replays": intervals, "source_answer_letter": letter,
               "finding": "OPTION_LETTER_AND_NUMERIC_REFERENCE_ARE_EQUIVALENT", "review_origin": "automated",
               "use": "LEGACY_DIAGNOSTIC_ONLY_OUTSIDE_APPLICATION_QA_RELEASE"}
    write_json(args.out, summary)
    print(summary["finding"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question-only", action="store_true")
    for name in ("ledger", "archive", "approval", "out"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--candidate")
    args = parser.parse_args(argv)
    if args.question_only:
        payload = json.load(sys.stdin)
        if set(payload) != {"question"}:
            raise ValueError("question-only worker received extra input")
        print(json.dumps(solve(payload["question"])))
        return
    adjudicate(args)


if __name__ == "__main__":
    main()
