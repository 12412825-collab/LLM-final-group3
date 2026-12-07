"""Run the frozen course evaluator with a new private experiment directory."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import signal
import sys


def paired_breakdown(evaluator):
    def read_rows(path):
        with path.open(encoding="utf-8-sig") as stream:
            return [json.loads(line) for line in stream]

    groups = {}
    reference = read_rows(evaluator.FULLB_RUN / "scored-rows.jsonl")
    candidate = read_rows(evaluator.OUTPUT / "scored-rows.jsonl")
    examples = read_rows(evaluator.INPUT)
    for example, fullb, new in zip(examples, reference, candidate, strict=True):
        counts = groups.setdefault(example["perturbation_type"], Counter())
        counts["n"] += 1
        counts["fullb"] += fullb["correct"]
        counts["candidate"] += new["correct"]
        counts["gains"] += new["correct"] and not fullb["correct"]
        counts["losses"] += fullb["correct"] and not new["correct"]
    for counts in groups.values():
        counts["net"] = counts["gains"] - counts["losses"]
        counts["fullb_correct_retained"] = counts["fullb"] - counts["losses"]
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "report"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--job", required=True, help="Name of the existing campus scheduler job")
    parser.add_argument("--contract-only", action="store_true", help="Preflight before checkpoint selection")
    parser.add_argument("--by-perturbation", action="store_true", help="Include paired groups in report output")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.job):
        parser.error("--job must be a scheduler job name")
    if args.contract_only and args.action != "preflight":
        parser.error("--contract-only requires preflight")
    if args.by_perturbation and args.action != "report":
        parser.error("--by-perturbation requires report")

    origin = args.evaluator.resolve(strict=True)
    spec = importlib.util.spec_from_file_location("sta324_overnight_course_eval", origin)
    evaluator = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = evaluator
    spec.loader.exec_module(evaluator)

    root = args.run.resolve(strict=True)
    evaluator.ROOT = root
    evaluator.JOB = args.job
    evaluator.OUTPUT = root / "course-public-eval"
    evaluator.RESULT = root / "course-public-result.json"
    evaluator.ATTEMPT = root / "course-public-attempt.json"
    evaluator.DEVELOPMENT = root / "development-selection.json"
    evaluator.SELECTION = root / "course-preselection.json"

    passthrough = [str(origin), args.action]
    if not args.contract_only:
        passthrough.extend(["--selection", str(evaluator.SELECTION)])
    previous = sys.argv
    try:
        if args.action == "run" and os.environ.get("STA324_JOB_TIMEOUT"):
            def deadline(signum, frame):
                raise TimeoutError("The experiment GPU budget expired")

            signal.signal(signal.SIGALRM, deadline)
            signal.alarm(int(os.environ["STA324_JOB_TIMEOUT"]))
        sys.argv = passthrough
        if args.by_perturbation:
            output = io.StringIO()
            with redirect_stdout(output):
                evaluator.main()
            result = json.loads(output.getvalue())
            if result.get("paired") is not None:
                result["paired_by_perturbation_type"] = paired_breakdown(evaluator)
            print(json.dumps(result, sort_keys=True))
        else:
            evaluator.main()
    finally:
        if args.action == "run" and os.environ.get("STA324_JOB_TIMEOUT"):
            signal.alarm(0)
        sys.argv = previous


if __name__ == "__main__":
    main()
