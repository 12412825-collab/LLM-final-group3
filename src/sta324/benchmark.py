"""Validate inputs or score existing predictions without loading any model."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from .benchmark_config import load_config
from .evaluation import load_legacy_predictions, load_predictions, load_validation, score_predictions


_KNOWN_COURSE_CATEGORIES = {
    "adding operation", "critical thinking", "digit expansion", "distraction insertion",
    "integer-decimal-fraction conversion", "numerical substitution", "problem understanding", "reversing operation",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "score"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, default=Path("config/benchmark.example.json"))
        command.add_argument("--validation", type=Path, help="Required in --toy mode; otherwise may use the configured environment variable")
        command.add_argument("--toy", action="store_true", help="Explicitly label synthetic local fixtures and bypass the formal row count")
        if name == "score":
            source = command.add_mutually_exclusive_group(required=True)
            source.add_argument("--predictions", type=Path, help="Ordered predictions JSONL")
            source.add_argument("--legacy-batches", type=Path, help="Private directory of saved vLLM batch JSON arrays")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        if args.toy and args.validation is None:
            raise ValueError("--toy requires an explicit synthetic --validation file")
        path = args.validation if args.validation is not None else config.assets.validation()
        rows = load_validation(path, expected_rows=None if args.toy else config.expected_validation_rows)
        if args.command == "validate":
            report = {"validation_rows": len(rows)}
        else:
            predictions = (load_legacy_predictions(args.legacy_batches, rows, path) if args.legacy_batches
                           else load_predictions(args.predictions))
            if not args.toy:
                rows = [row if row.perturbation_type in _KNOWN_COURSE_CATEGORIES
                        else replace(row, perturbation_type="(other)") for row in rows]
            report = {"scoring_version": 2, **score_predictions(rows, predictions)}
    except ValueError as error:
        parser.error(str(error))
    result = {
        "status": "TOY / NOT OFFICIAL" if args.toy else "LOCAL_METRIC",
        "experiment_id": config.experiment_id,
        **report,
    }
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
