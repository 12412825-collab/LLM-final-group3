"""Replay authenticated evaluation artifacts and compare one completion per held-out item."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from . import evaluation
from .evaluation import ValidationRow, extract_final_answer, load_predictions, load_validation, match_answer
from .generate import _sha256
from .generate_vllm import output_lengths
from .sc_score import diagnose


COURSE = "course-1000"
TIERS = ("d0", "application", "relation", "answerability")
COURSE_FIELDS = (
    "decoding", "backend", "device", "torch", "transformers", "vllm", "stop_token_ids",
    "validation_sha256", "template_sha256", "benchmark_config_sha256", "runner_sha256",
    "base_weights_sha256", "tokenizer_files_sha256", "effective_sampling",
    "prompt_max_tokens_on_full_validation", "audit_token_semantics",
    "base_tokenizer_eos_token_id", "base_generation_config_eos_token_ids",
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


def code_hash(path):
    return sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def grade(items, predictions, raw_path, *, course):
    """Retain rowwise states without emitting prompt / reference / output text into summary."""
    validation = [ValidationRow(i["question"], i["answer"], i["category"]) for i in items]
    metrics = diagnose(validation, predictions)
    scored, lengths, finishes = [], [], Counter()
    with raw_path.open(encoding="utf-8-sig") as stream:
        for index, (item, prediction, line) in enumerate(zip(items, predictions, stream, strict=True)):
            record = json.loads(line)
            if type(record["row"]) is not int or record["row"] != index:
                raise ValueError("telemetry row order mismatch")
            reason = record["finish_reason"] or "failed"
            if course and prediction != (record["text"] if reason in ("stop", "length") else None):
                raise ValueError("raw completion and scored completion disagree")
            if not course and ("text" not in record or prediction != record["text"]):
                raise ValueError("internal raw completion and scored completion disagree")
            ids = record["output_token_ids"]
            if ids is None:
                if record["generated_tokens"] is not None or reason in ("stop", "stop_token", "length"):
                    raise ValueError("missing returned tokens")
            else:
                if (not isinstance(ids, list) or type(record["generated_tokens"]) is not int
                        or len(ids) != record["generated_tokens"] or any(type(t) is not int or t < 0 for t in ids)):
                    raise ValueError("raw token sequence does not agree with telemetry")
                lengths.append(len(ids))
            finishes[reason] += 1
            extracted = extract_final_answer(prediction) if prediction and prediction.strip() else None
            answerable = item["answer"].strip() != "None"
            scored.append({"id": item["id"], "category": item["category"], "pair_id": item.get("pair_id"),
                           "answerable": answerable, "correct": match_answer(extracted, item["answer"]),
                           "false_refusal": answerable and match_answer(extracted, "None"),
                           "extraction_failure": bool(prediction and prediction.strip()) and extracted is None,
                           "generation_failure": not bool(prediction and prediction.strip()),
                           "generated_tokens": record["generated_tokens"], "finish_reason": reason})
    return scored, {**metrics, "finish_counts": dict(finishes), "output_tokens": output_lengths(lengths)}


def course_arm(prefix, validation_path, config_path):
    from .sc_score import audit
    predictions = prefix.with_suffix(".jsonl")
    manifest = prefix.with_suffix(".generation.json")
    raw = prefix.with_suffix(".raw.jsonl")
    meta = read(manifest)
    if meta["rows"] != 1000 or meta["status"] != "LOCAL_METRIC_INPUT" or _sha256(raw) != meta["audit_output_sha256"]:
        raise ValueError("expected a complete 1000-row course receipt and matching raw token file")
    original = audit(config_path, validation_path, predictions, manifest)
    items = [{"id": str(i), "question": row.question, "answer": row.answer, "category": row.perturbation_type}
             for i, row in enumerate(load_validation(validation_path, expected_rows=1000))]
    rows, metrics = grade(items, load_predictions(predictions), raw, course=True)
    if (original["overall"] != metrics["overall"] or metrics["finish_counts"] != meta["finish_counts"]
            or metrics["output_tokens"] != meta["output_tokens"]):
        raise ValueError("original score or engine telemetry differs from replay")
    protocol = {key: meta[key] for key in COURSE_FIELDS}
    bounds = [[s["row_start"], s["row_end_exclusive"]] for s in meta["generation_stages"]]
    if bounds != [[0, 8], [8, 1000]]:
        raise ValueError("unrecognized full-course batch boundaries")
    return {"tier": COURSE, "protocol": {**protocol, "bounds": bounds}, "rows": rows,
            "model_sha256": meta["weights_sha256"], "generation_seconds": meta["generation_seconds"],
            "metrics": metrics, "input_manifest_sha256": _sha256(manifest)}


def internal_arm(directory):
    meta = read(directory / "panel.json")
    if meta["tier"] not in TIERS or meta["status"] != "EVALUATION_ONLY":
        raise ValueError("expected a held-out internal evaluation run")
    for name in ("items.jsonl", "predictions.jsonl", "raw.jsonl"):
        if _sha256(directory / name) != meta["files"][name]:
            raise ValueError("internal evaluation artifact differs from its manifest")
    with (directory / "items.jsonl").open(encoding="utf-8") as stream:
        items = [json.loads(line) for line in stream]
    if not items or any(i.get("split") != "dev" for i in items) or len({i["id"] for i in items}) != len(items):
        raise ValueError("internal evaluation requires distinct held-out IDs")
    rows, metrics = grade(items, load_predictions(directory / "predictions.jsonl"), directory / "raw.jsonl", course=False)
    return {"tier": meta["tier"], "protocol": {**meta["protocol"], "items_sha256": meta["files"]["items.jsonl"]},
            "rows": rows, "metrics": metrics, "generation_seconds": meta["generation_seconds"],
            "model_sha256": meta["model_sha256"], "input_manifest_sha256": _sha256(directory / "panel.json")}


def compare(base, candidate, out):
    if base["tier"] != candidate["tier"] or base["protocol"] != candidate["protocol"]:
        raise ValueError("different evaluation panel or decoding protocol")
    transitions, per_pair, by_category, by_answerability = Counter(), defaultdict(list), defaultdict(Counter), defaultdict(Counter)
    details = []
    for left, right in zip(base["rows"], candidate["rows"], strict=True):
        if any(left[k] != right[k] for k in ("id", "category", "answerable", "pair_id")):
            raise ValueError("paired item identity mismatch")
        outcome = ("both_correct" if right["correct"] else "base_only") if left["correct"] else (
            "candidate_only" if right["correct"] else "both_wrong")
        transitions[outcome] += 1
        by_category[left["category"]][outcome] += 1
        by_answerability["answerable" if left["answerable"] else "underdetermined"][outcome] += 1
        if left["pair_id"] is not None:
            per_pair[left["pair_id"]].append((left["correct"], right["correct"]))
        details.append({"id": left["id"], "pair_id": left["pair_id"], "transition": outcome,
                        "base": left, "candidate": right})
    if any(len(group) != 2 for group in per_pair.values()):
        raise ValueError("incomplete diagnostic pair")
    summary = {"scope": "LOCAL_METRIC", "tier": base["tier"], "transitions": dict(transitions),
               "net_correct_gain": transitions["candidate_only"] - transitions["base_only"],
               "by_category": by_category, "by_answerability": by_answerability,
               "intact_pairs": {"pairs": len(per_pair),
                                "base_both_correct": sum(all(l for l, _ in g) for g in per_pair.values()),
                                "candidate_both_correct": sum(all(r for _, r in g) for g in per_pair.values())},
               "protocol": base["protocol"], "scorer_lf_sha256": code_hash(evaluation.__file__)}
    for label, arm in (("base", base), ("candidate", candidate)):
        summary[label] = {k: v for k, v in arm.items() if k not in ("rows", "protocol", "tier")}
    out.mkdir(parents=True, exist_ok=False)
    with (out / "paired.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for row in details:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary["paired_sha256"] = _sha256(out / "paired.jsonl")
    dump(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=[*TIERS, COURSE], required=True)
    for name in ("base", "candidate", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--course-validation", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/benchmark.example.json"))
    args = parser.parse_args()
    if args.tier == COURSE:
        if not args.course_validation:
            parser.error("course replay requires the frozen validation")
        arms = [course_arm(p, args.course_validation, args.config) for p in (args.base, args.candidate)]
        if arms[0]["model_sha256"] != arms[0]["protocol"]["base_weights_sha256"]:
            parser.error("the course baseline must carry the original Base weights")
    else:
        arms = [internal_arm(p) for p in (args.base, args.candidate)]
        if any(a["tier"] != args.tier for a in arms):
            parser.error("internal tier mismatch")
    result = compare(*arms, args.output)
    print(json.dumps({"tier": result["tier"], "transitions": result["transitions"]}))


if __name__ == "__main__":
    main()
