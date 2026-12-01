"""Screen raw training rollouts and allocate a fixed SC-RU / SC-RA token budget."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

from . import evaluation


_INITIAL_ATTEMPTS = 4
_ATTEMPT_LIMIT = 8
_KEPT_LIMIT = 2
_SUPPORTED_STOPS = {"stop", "eos"}
_ROLE_DELIMITER = re.compile(r"<\|[^<>\n]*\|>")


@dataclass(frozen=True)
class Rollout:
    completion: str | None
    tokens: int
    finish_reason: str


@dataclass(frozen=True)
class Attempt:
    question_id: str
    attempt: int
    raw: Rollout
    answer_matches: bool
    outcome: str


def _explicit_answer(line):
    line = line.strip()
    marker = evaluation._ANSWER.match(line)
    if marker:
        line = line[marker.end():].strip()
    box = evaluation._BOX.match(line)
    if not box:
        return (True, line or None) if marker else (False, None)

    depth = 1
    for token in evaluation._BRACE.finditer(line, box.end()):
        if token[0] == "{":
            depth += 1
        elif token[0] == "}":
            depth -= 1
            if depth == 0:
                # Another box or trailing assertion on this same line is ambiguous.
                value = line[box.end():token.start()].strip()
                return True, value if value and not line[token.end():].strip() else None
    return True, None


def _final_and_reasoning(completion):
    head, separator, final_section = completion.rpartition("</think>")
    if "<think>" in final_section or "</think>" in head or head.count("<think>") > 1:
        return None, "", "unfinished_thinking"
    parts = final_section.splitlines()
    explicit = [_explicit_answer(line) for line in parts]
    final_positions = [position for position, (found, _) in enumerate(explicit) if found]
    if not final_positions or any(line.strip() for line in parts[final_positions[-1] + 1:]):
        return None, "", "missing_explicit_final"

    answers = [explicit[index][1] for index in final_positions]
    answer = answers[-1]
    if answer is None:
        return None, "", "missing_explicit_final"
    if any(not evaluation.match_answer(previous, answer) for previous in answers[:-1]):
        return None, "", "conflicting_finals"
    # Standalone boxes earlier in the response may be intermediate results. Fail closed if conflicting.
    reasoning = "\n".join(line for position, line in enumerate(parts) if position not in final_positions)
    if separator:
        reasoning = head.removeprefix("<think>") + "\n" + reasoning
    return answer, reasoning, None


def _screen(row, rollout, min_tokens, reviewer):
    if rollout.finish_reason not in _SUPPORTED_STOPS:
        return False, "truncated_or_failed", None, None
    if rollout.completion is None or not rollout.completion.strip():
        return False, "empty_output", None, None
    if _ROLE_DELIMITER.search(rollout.completion):
        return False, "embedded_role_delimiter", None, None
    if rollout.tokens < min_tokens:
        return False, "too_short", None, None
    answer, reasoning, failure = _final_and_reasoning(rollout.completion)
    if failure:
        return False, failure, None, None
    if not evaluation.match_answer(answer, row["answer"]):
        return False, "wrong_answer", None, None
    normalized = unicodedata.normalize("NFKC", reasoning).casefold()
    reasoning_key = tuple(re.findall(r"\w+|[^\s]", normalized, re.UNICODE))
    if not any(token.isalnum() for token in reasoning_key):
        return True, "missing_reasoning", None, None
    if reviewer is None:
        return True, "pending_reasoning_review", None, None
    strategy = reviewer(row, rollout.completion, answer)
    if strategy is None:
        return True, "reasoning_rejected", None, None
    if not isinstance(strategy, str) or not strategy.strip():
        raise ValueError("reviewer must return a non-empty strategy label or None")
    return True, "reviewed", reasoning_key, strategy.strip().casefold()


def run_sampling(
    rows,
    generate,
    *,
    mode,
    total_tokens,
    max_attempt_tokens,
    min_tokens=4,
    seed=42,
    uniform_extra=False,
    reviewer=None,
    record_attempt=None,
):
    """Generate from question-only prompts; return raw accepted rows and aggregate evidence.

    generate(question, max_tokens, seed) must return the original Rollout and actual
    completion token count. A reviewer returns an audited reasoning strategy label or
    None. Callers may persist every Attempt immediately through record_attempt.
    """
    if (mode not in {"SC-RU", "SC-RA"} or type(total_tokens) is not int
            or type(max_attempt_tokens) is not int or type(min_tokens) is not int
            or not 1 <= min_tokens <= max_attempt_tokens or (uniform_extra and mode != "SC-RU")):
        raise ValueError("invalid mode or token limits")
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("sampling requires nonempty, unique training row ids")
    # Reserve worst-case pilot capacity so each fixed-cohort question gets four attempts.
    if total_tokens < _INITIAL_ATTEMPTS * len(rows) * max_attempt_tokens:
        raise ValueError("token budget cannot cover the full four-attempt pilot")

    order = sorted(rows, key=lambda row: row["id"])
    rng = random.Random(seed)
    rng.shuffle(order)
    stats = defaultdict(Counter)
    keys, strategies = defaultdict(set), defaultdict(set)
    kept = []
    reasons = Counter()
    tokens = 0

    def attempt(row):
        nonlocal tokens
        row_id = row["id"]
        rollout = generate(row["question"], max_attempt_tokens, rng.getrandbits(31))
        if (not isinstance(rollout, Rollout) or type(rollout.tokens) is not int
                or not 0 <= rollout.tokens <= max_attempt_tokens
                or (rollout.completion is not None and not isinstance(rollout.completion, str))
                or not isinstance(rollout.finish_reason, str)
                or (rollout.completion and rollout.completion.strip() and rollout.tokens == 0)):
            raise ValueError("rollout violates the generation backend contract")
        tokens += rollout.tokens
        counter = stats[row_id]
        counter["attempts"] += 1
        correct, reason, key, strategy = _screen(row, rollout, min_tokens, reviewer)
        counter["correct"] += correct
        if reason == "reviewed":
            if key in keys[row_id] or strategy in strategies[row_id]:
                reason = "duplicate_reasoning"
            elif counter["kept"] >= _KEPT_LIMIT:
                reason = "per_question_keep_limit"
            else:
                reason = "kept"
                keys[row_id].add(key)
                strategies[row_id].add(strategy)
                counter["kept"] += 1
                kept.append({
                    "id": f"{row_id}:rollout:{counter['attempts']}",
                    "parent_id": row_id,
                    "question": row["question"],
                    "source_doc_id": row["source_doc_id"],
                    "cluster_id": row["cluster_id"],
                    "completion": rollout.completion,
                    "completion_sha256": hashlib.sha256(rollout.completion.encode("utf-8")).hexdigest(),
                })
        reasons[reason] += 1
        if record_attempt is not None:
            record_attempt(Attempt(row_id, counter["attempts"], rollout, correct, reason))

    for _ in range(_INITIAL_ATTEMPTS):
        for row in order:
            attempt(row)
    pilot_tokens = tokens
    pilot_pass_counts = Counter(counter["correct"] for counter in stats.values())
    adaptive_pool = [
        row for row in order if 0 < stats[row["id"]]["correct"] < _INITIAL_ATTEMPTS
    ]
    extra_pool = []
    if mode == "SC-RA":
        # Prioritize least often correct learnable items. Never depend on review outcomes.
        extra_pool = sorted(adaptive_pool, key=lambda row: stats[row["id"]]["correct"])
    elif uniform_extra:
        extra_pool = order
    budget_censored = False
    for _ in range(_INITIAL_ATTEMPTS, _ATTEMPT_LIMIT):
        for row in extra_pool:
            if total_tokens - tokens < max_attempt_tokens:
                budget_censored = True
                break
            attempt(row)
        if budget_censored:
            break

    attempts = sum(counter["attempts"] for counter in stats.values())
    correct = sum(counter["correct"] for counter in stats.values())
    report = {
        "mode": mode,
        "seed": seed,
        "uniform_extra": uniform_extra,
        "questions": len(rows),
        "pilot_hits_per_question": dict(sorted(pilot_pass_counts.items())),
        "all_wrong_for_diagnosis": pilot_pass_counts[0],
        "adaptive_eligible_questions": len(adaptive_pool),
        "extra_pool_questions": len(extra_pool),
        "questions_with_any_kept": sum(counter["kept"] > 0 for counter in stats.values()),
        "attempts": attempts,
        "additional_attempts": attempts - _INITIAL_ATTEMPTS * len(rows),
        "correct_final_answers": correct,
        "kept_trajectories": len(kept),
        "kept_trajectories_per_1k_tokens": 1000 * len(kept) / tokens if tokens else 0,
        "max_attempts_on_one_question": max(counter["attempts"] for counter in stats.values()),
        "pilot_tokens": pilot_tokens,
        "generated_tokens": tokens,
        "token_budget": total_tokens,
        "unused_budget_tokens": total_tokens - tokens,
        "budget_censored_extra_rounds": budget_censored,
        "max_attempt_tokens": max_attempt_tokens,
        "min_attempt_tokens": min_tokens,
        "outcomes": dict(sorted(reasons.items())),
    }
    return kept, report


def _toy_sampling(mode, output, uniform_extra=False):
    rows = [
        {"id": key, "question": question, "answer": answer, "source_doc_id": "toy-" + key, "cluster_id": key}
        for key, question, answer in [("rare", "Toy L: solve 2*x=8.", "4"),
                                      ("easy", "Toy E: solve x+2=5.", "3"),
                                      ("all-wrong", "Toy Z: solve 3*x=6.", "2")]
    ]
    candidates = {
        rows[0]["question"]: iter([
            r"2 times 4 is 8." "\n" r"\boxed{4}",
            r"Incorrect arithmetic." "\n" r"\boxed{7}",
            "I did not find an answer.",
            r"2 times 5 is 8." "\n" r"\boxed{5}",
            r"Divide both sides by 2 to get 4." "\n" r"\boxed{4}",
            r"2 times 4 is 8." "\n" r"\boxed{4}",
            r"Divide both sides by 2 to get 4." "\n" r"\boxed{4}",
            r"2 times 4 is 8." "\n" r"\boxed{4}",
        ]),
        rows[1]["question"]: iter([r"Subtract 2 from 5 to get 3." "\n" r"\boxed{3}"] * 8),
        rows[2]["question"]: iter([r"3 times 4 is 6." "\n" r"\boxed{4}"] * 8),
    }
    strategies = {
        "2 times 4 is 8.": "substitution",
        "Divide both sides by 2 to get 4.": "division",
        "Subtract 2 from 5 to get 3.": "subtract",
    }

    def generate(question, _max_tokens, _seed):
        return Rollout(next(candidates[question]), 8, "stop")

    def reviewer(_row, raw, _answer):
        return strategies.get(raw.splitlines()[0])

    if output.exists():
        raise ValueError("output directory already exists")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "attempts.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        def append(attempt):
            log.write(json.dumps(asdict(attempt), ensure_ascii=True) + "\n")
            log.flush()

        kept, report = run_sampling(
            rows, generate, mode=mode, total_tokens=144, max_attempt_tokens=12, uniform_extra=uniform_extra,
            reviewer=reviewer, record_attempt=append,
        )
    with (output / "kept.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for row in kept:
            stream.write(json.dumps(row, ensure_ascii=True) + "\n")
    result = {"scope": "TOY / NOT OFFICIAL", "backend": "synthetic_replay", **report}
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toy", action="store_true", required=True)
    parser.add_argument("--mode", choices=("SC-RU", "SC-RA"), required=True)
    parser.add_argument("--uniform-extra", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = _toy_sampling(args.mode, args.output, args.uniform_extra)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
