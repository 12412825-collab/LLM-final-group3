"""Replay a private E000-compatible run and report only aggregate diagnostics."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from .benchmark import _KNOWN_COURSE_CATEGORIES
from .benchmark_config import load_config
from .evaluation import extract_final_answer, load_predictions, load_validation, match_answer, score_predictions
from .generate import _sha256
from .generate_vllm import matches_config_digest


def diagnose(rows, completions):
    results = score_predictions(rows, completions)
    refused = sum(
        row.answer.strip() != "None" and match_answer(extract_final_answer(text), "None")
        for row, text in zip(rows, completions, strict=True) if text and text.strip()
    )
    answerable = results["non_none_reference"]["total"]
    overall = results["overall"]
    return {**results, "explicit_false_refusals": refused, "answerable_questions": answerable,
            "false_refusal_rate": refused / answerable if answerable else None,
            "generation_failure_rate": overall["generation_failure"] / overall["total"] if overall["total"] else None}


def audit(config_path, validation, predictions, manifest_path):
    config = load_config(config_path)
    meta = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if (meta.get("rows") != config.expected_validation_rows
            or meta.get("validation_sha256") != _sha256(validation)
            or meta.get("predictions_sha256") != _sha256(predictions)
            or not matches_config_digest(config_path, meta.get("benchmark_config_sha256"))):
        raise ValueError("the supplied files do not match the recorded run inputs and predictions")
    rows = load_validation(validation, expected_rows=config.expected_validation_rows)
    rows = [row if row.perturbation_type in _KNOWN_COURSE_CATEGORIES else replace(row, perturbation_type="(other)")
            for row in rows]
    completions = load_predictions(predictions)
    finishes = meta["finish_counts"]
    if not all(type(count) is int and count >= 0 for count in finishes.values()) or sum(finishes.values()) != len(rows):
        raise ValueError("finish counts must cover exactly the evaluated rows")
    return {"status": "LOCAL_METRIC", "scoring_version": 2, "experiment_id": meta["experiment_id"],
            "predictions_sha256": meta["predictions_sha256"], **diagnose(rows, completions),
            "length_truncations": finishes.get("length", 0), "output_tokens": meta.get("output_tokens"),
            "generation_seconds": meta.get("generation_seconds")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/benchmark.example.json"))
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.config, args.validation, args.predictions, args.manifest), indent=2))


if __name__ == "__main__":
    main()
