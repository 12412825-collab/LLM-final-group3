"""Assess frozen FullB development pairs and select one public-evaluation model."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile


PANEL_COUNTS = {
    "hard_dev": 72,
    "algebra_retention": 36,
    "natural_retention": 13,
    "training_probe": 24,
}
STOP_RULE = {
    "total_correct_drop_at_least": 12,
    "old_correct_retention_below_percent": 80,
    "length_cap_increase_at_least_percentage_points": 10,
}
SELECTION_RULE = ["most correct on development and regression", "most old correct retained",
                  "earliest step", "F0 before F1"]
PUBLIC_ARTIFACTS = ("course-public-attempt.json", "course-public-eval", "course-public-result.json")


def read(path):
    return json.loads(path.read_bytes())


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_once(path, data):
    """Commit complete JSON without replacing any existing decision."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            require(read(path) == data, f"Existing receipt differs: {path.name}")
    finally:
        temporary.unlink(missing_ok=True)


def load_measure(path, run):
    spec = importlib.util.spec_from_file_location("frozen_development_measure", path)
    require(spec is not None and spec.loader is not None, "Frozen measure.py could not be imported")
    measure = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = measure
    spec.loader.exec_module(measure)
    measure.HERE = run
    return measure


def positive_step(text):
    step = int(text)
    if step < 1:
        raise argparse.ArgumentTypeError("checkpoint step must be positive")
    return step


def ensure_public_has_not_started(run):
    require(not any((run / name).exists() for name in PUBLIC_ARTIFACTS),
            "Public evaluation has already started")


def check_panel(run, measure):
    release = read(run / "data/release.json")
    panel = run / "data/evaluation.jsonl"
    require(sha256(panel) == release["eval_sha"], "Frozen panel SHA-256 differs")
    require(release["model_parent_sha"] == measure.FULLB_SHA, "Frozen release parent is not FullB")
    rows = measure.rows(panel)
    require(Counter(row["panel"] for row in rows) == PANEL_COUNTS,
            "Frozen panel must have 72 development, 49 regression and 24 probe rows")
    return release, rows


def load_observation(run, measure, name, rows):
    observation = run / "observations" / name
    receipt_path = observation / "receipt.json"
    receipt = read(receipt_path)
    scores = measure.rows(observation / "scored.jsonl")
    raw = measure.rows(observation / "raw.jsonl")
    expected = [(hashlib.sha256(row["question"].encode()).hexdigest(), row["panel"], row["source"])
                for row in rows]
    actual = [(row["question_sha256"], row["panel"], row["source"]) for row in scores]
    require(actual == expected and receipt["n"] == len(rows) == len(raw), f"Panel order differs for {name}")
    require(all(score["question_sha256"] == item["question_sha256"]
                and score["finish"] == item["finish"] in ("length", "stop")
                and score["tokens"] == item["generated_tokens"]
                for score, item in zip(scores, raw, strict=True)), f"Raw and scored outputs differ for {name}")
    return receipt, sha256(receipt_path), scores, raw


def assess_pair(run, measure, arm, step):
    release, rows = check_panel(run, measure)
    name = f"{arm}-{step}"
    baseline, baseline_sha, baseline_scores, baseline_raw = load_observation(run, measure, "fullb-0", rows)
    candidate, candidate_sha, candidate_scores, candidate_raw = load_observation(run, measure, name, rows)
    require(baseline["model_sha256"] == release["model_parent_sha"], "Baseline does not belong to frozen FullB")
    require(candidate["model_sha256"] != baseline["model_sha256"], "Candidate model matches FullB weights")
    require(baseline["panel_sha"] == candidate["panel_sha"] == release["eval_sha"], "Observation panel hash differs")
    prompt_fields = ("question_sha256", "prompt_tokens", "actual_new_token_cap")
    require(all(all(left[key] == right[key] for key in prompt_fields)
                for left, right in zip(baseline_raw, candidate_raw, strict=True)),
            "FullB and candidate prompt order, lengths, or context caps differ")
    panels = measure.paired("fullb-0", name)
    core = [[row for row in scores if row["panel"] != "training_probe"]
            for scores in (baseline_scores, candidate_scores)]
    total = measure.summarize_pair(*core)
    old = panels["retention"]
    require(old["parent"] > 0, "Regression baseline has no correct rows for retention")
    caps = [total["rows"] - stops for stops in total["stop"]]
    triggers = {
        "total_correct_drop": total["net"] <= -STOP_RULE["total_correct_drop_at_least"],
        "old_correct_retention": 100 * old["retained"] < STOP_RULE["old_correct_retention_below_percent"] * old["parent"],
        "length_cap_increase": 100 * (caps[1] - caps[0]) >= STOP_RULE["length_cap_increase_at_least_percentage_points"] * total["rows"],
    }
    stop_reasons = [name for name, fired in triggers.items() if fired]
    return {
        "arm": arm, "step": step, "status": "severe_degradation" if stop_reasons else "eligible",
        "eligible": not stop_reasons, "stop": bool(stop_reasons), "stop_reasons": stop_reasons,
        "stop_rule": STOP_RULE, "total": total, "length_caps": caps, "panels": panels,
        "parent_sha256": baseline["model_sha256"], "model_sha256": candidate["model_sha256"],
        "release_sha": sha256(run / "data/release.json"), "panel_sha256": release["eval_sha"],
        "baseline_receipt_sha256": baseline_sha, "candidate_receipt_sha256": candidate_sha,
        "generation_seconds": [item["generation_seconds"] for item in (baseline, candidate)],
        "model_load_seconds": [item["model_load_seconds"] for item in (baseline, candidate)],
    }


def assess(run, measure, arm, step):
    destination = run / "assessments" / f"{arm}-{step}.json"
    try:
        result = assess_pair(run, measure, arm, step)
    except (AssertionError, KeyError, OSError, TypeError, ValueError) as error:
        result = {"arm": arm, "step": step, "status": "technical_failure", "eligible": False,
                  "stop": False, "detail": f"{type(error).__name__}: {error}"}
        destination = destination.with_suffix(".technical.json")
    write_once(destination, result)
    print(json.dumps(result, sort_keys=True))
    return 2 if result["status"] == "technical_failure" else 0


def select(run, measure):
    release, _ = check_panel(run, measure)
    release_sha = sha256(run / "data/release.json")
    paths = sorted((run / "assessments").glob("*.json"))
    require(paths, "No checkpoint assessments to select from")
    assessments = [(path, read(path)) for path in paths]
    eligible = [item for path, item in assessments if item["eligible"]]
    require(all(item["release_sha"] == release_sha and item["panel_sha256"] == release["eval_sha"]
                and item["parent_sha256"] == release["model_parent_sha"] for item in eligible),
            "An eligible checkpoint assessment has a different frozen contract")
    require(len({item["baseline_receipt_sha256"] for item in eligible}) <= 1,
            "Eligible checkpoints were compared to different FullB baseline receipts")
    choice = max(eligible, key=lambda item: (item["total"]["candidate"], item["panels"]["retention"]["retained"],
                                            -item["step"], item["arm"] == "f0"), default=None)
    selected = None
    if choice is not None:
        model = (run / f"S-{choice['arm']}" / f"export-{choice['step']}").resolve()
        require(model.is_relative_to(run), "Selected model export is outside the run directory")
        require(sha256(model / "model.safetensors") == choice["model_sha256"], "Selected weight changed after assessment")
        selected = {"model_path": str(model), "model_sha256": choice["model_sha256"], "step": choice["step"],
                    "parent_sha256": release["model_parent_sha"], "release_sha": release_sha}
    receipt = run / "development-selection.json"
    timestamp = read(receipt)["selected_utc"] if receipt.exists() else datetime.now(timezone.utc).isoformat()
    decision = {
        "selected": selected, "selected_utc": timestamp, "arm": choice["arm"] if selected else None,
        "selection_rule": SELECTION_RULE, "stop_rule": STOP_RULE, "evaluation_sha256": release["eval_sha"],
        "assessment_sha256": {path.name: sha256(path) for path, _ in assessments},
        "status": "preselected" if selected else "no_eligible_checkpoint",
    }
    write_once(receipt, decision)
    if selected:
        manifest = selected | {
            "selection_receipt_sha256": sha256(receipt), "selected_utc": timestamp,
            "reason": (f"{choice['arm'].upper()} step {choice['step']} scored {choice['total']['candidate']}/121 "
                       f"and retained {choice['panels']['retention']['retained']}/{choice['panels']['retention']['parent']} "
                       "old correct answers. It ranked first by the frozen checkpoint rule without triggering a stop."),
        }
        write_once(run / "course-preselection.json", manifest)
    print(json.dumps(decision, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("evaluate", "assess"):
        command = commands.add_parser(action)
        command.add_argument("arm", type=str.lower, choices=("f0", "f1"))
        command.add_argument("step", type=positive_step)
    commands.add_parser("select")
    args = parser.parse_args()
    os.umask(0o077)
    run = args.run.resolve(strict=True)
    ensure_public_has_not_started(run)
    if args.action != "select":
        require(not (run / "development-selection.json").exists(), "Development selection is already frozen")
    measure = load_measure(args.measure.resolve(strict=True), run)
    if args.action == "evaluate":
        check_panel(run, measure)
        measure.run(args.arm, str(args.step))
    elif args.action == "assess":
        return assess(run, measure, args.arm, args.step)
    else:
        select(run, measure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
