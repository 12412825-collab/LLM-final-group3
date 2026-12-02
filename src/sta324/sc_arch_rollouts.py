"""Private training rollout accounting and deterministic offline rewards."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import unicodedata

from . import evaluation
from .evaluation import UNANSWERABLE_REFERENCE, _normalized, _number
from .sc_sampling import _explicit_answer


REWARD_VERSION = "strict-terminal-binary-math-v5"
MAX_ATTEMPTS = 8
MAX_UPDATES = 20
ROLE_TOKEN = re.compile(r"<\|[^<>\n]*\|>")
_CLAUSE_BOUNDARY = re.compile(r"(?<=[.!?。！？])\s+|\s*[;；]\s*|\n+")
_RESULT_CLAIM = re.compile(
    r"^(?:(?:therefore|thus|hence|so)[, \t]+)?(?:the[ \t]+)?(?:final[ \t]+)?result"
    r"(?:[ \t]+of[ \t]+(?:the[ \t]+)?(?:expression|calculation)[ \t]+[-+−0-9.,()*/×÷^ \t]+)?"
    r"[ \t]*(?::|=|\bis\b)[ \t]*(.*)$", re.IGNORECASE | re.ASCII,
)
_INEXACT_CLAIM = re.compile(
    r"\b(?:if|unless|assuming|approximately|roughly|about|maybe|perhaps|except)\b"
    r"|\b(?:answer|result)\s+(?:is\s+not|isn['’]t|might\s+be|could\s+be)\b"
    r"|\b(?:incorrect|wrong|tentative)\s+(?:answer|result)\b|[≈≃]", re.IGNORECASE,
)
_ALTERNATIVE = re.compile(r"\s+(?:or|and)\s+", re.IGNORECASE)
_CORRECTION_LEAD = re.compile(r"^(?:actually|finally|however|instead)[, \t]+", re.IGNORECASE)
_BEFORE_BOX_ALTERNATIVE = re.compile(r"\s+(?:or|and|but|then|versus)\s*[$*]*\s*$", re.IGNORECASE)


def digest(value):
    value = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


@dataclass(frozen=True)
class Reward:
    value: int | None
    outcome: str
    explicit_final: bool = False
    reasoning_key: str | None = None


def canonical_answer(text):
    if not isinstance(text, str) or not text.strip():
        return None
    candidate = _normalized(text.strip().removesuffix(".").removesuffix("。"))
    if candidate == UNANSWERABLE_REFERENCE:
        return ("literal_none", None)
    numeric = exact_scalar(candidate)
    if numeric is not None:
        return ("numeric", numeric)
    pair = re.fullmatch(r"\(([^,]+),([^,]+)\)|\\left\s*\(([^,]+),([^,]+)\\right\s*\)", candidate)
    if pair:
        left, right = pair.groups()[:2] if pair[1] is not None else pair.groups()[2:]
        values = (exact_scalar(left), exact_scalar(right))
        if None not in values:
            return ("ordered_pair", values)
    return None


def exact_scalar(text):
    percent = re.fullmatch(r"(.+?)\s*\\?%", text.strip())
    value = _number(percent[1] if percent else text)
    return value / 100 if value is not None and percent else value


def terminal_box(line):
    values, last_end, last_start = [], 0, 0
    for box in evaluation._BOX.finditer(line):
        before = line[:box.start()]
        if (len(before) - len(before.rstrip("\\"))) % 2:
            continue
        depth = 1
        for token in evaluation._BRACE.finditer(line, box.end()):
            if token[0] == "{":
                depth += 1
            elif token[0] == "}":
                depth -= 1
                if depth == 0:
                    values.append(line[box.end():token.start()].strip())
                    last_end, last_start = token.end(), box.start()
                    break
        else:
            return True, None, "", "missing_explicit_final"
    if not values:
        return False, None, "", None
    if not re.fullmatch(r"(?:[\s.$*。!！,，]|\\[)\]])*", line[last_end:]):
        return True, None, "", "trailing_text_after_box"
    answer = values[-1]
    if len(values) > 1 and any(canonical_answer(previous) != canonical_answer(answer) or canonical_answer(answer) is None
                               for previous in values[:-1]):
        return True, None, "", "conflicting_finals"
    prefix = line[:last_start]
    marker = evaluation._ANSWER.match(prefix)
    if marker and not any(character.isalnum() for character in prefix[marker.end():]):
        prefix = ""
    return True, answer or None, prefix, None


def declared_answer(clause):
    clause = _CORRECTION_LEAD.sub("", clause, count=1)
    boxed, answer, prefix, failure = terminal_box(clause)
    if boxed:
        if failure is None and _INEXACT_CLAIM.search(prefix):
            failure = "inexact_or_conditional_final"
        marker = evaluation._ANSWER.match(prefix)
        if failure is None and marker and (separator := _BEFORE_BOX_ALTERNATIVE.search(prefix, marker.end())):
            previous = re.sub(r"^either\s+", "", prefix[marker.end():separator.start()], flags=re.IGNORECASE)
            typed = canonical_answer(previous)
            if typed is not None and typed != canonical_answer(answer):
                failure = "conflicting_finals"
        return "box", answer, prefix, failure
    found, answer = _explicit_answer(clause)
    if not found and (result := _RESULT_CLAIM.fullmatch(clause)):
        found, answer = True, result[1].strip() or None
    alternatives = _ALTERNATIVE.split(re.sub(r"^either\s+", "", answer or clause, flags=re.IGNORECASE))
    if len(alternatives) > 1 and all(canonical_answer(value) is not None for value in alternatives):
        return "claim", None, "", "conflicting_finals"
    if found and answer and _INEXACT_CLAIM.search(answer):
        return "claim", None, "", "inexact_or_conditional_final"
    return "claim" if found else None, answer, "", None


def terminal_answer(text):
    head, separator, final = text.rpartition("</think>")
    if "<think>" in final or head.count("<think>") > 1 or "</think>" in head:
        return None, "", "unfinished_thinking"
    clauses = [clause.strip() for clause in _CLAUSE_BOUNDARY.split(final) if clause.strip()]
    if not clauses:
        return None, "", "missing_explicit_final"
    declarations = [declared_answer(clause) for clause in clauses]
    kind, answer, prefix, failure = declarations[-1]
    if failure:
        return None, "", failure
    if kind is None and canonical_answer(clauses[-1]) is not None:
        answer = clauses[-1]
    if answer is None:
        if any(previous_failure == "conflicting_finals" for _, _, _, previous_failure in declarations[:-1]):
            return None, "", "conflicting_finals"
        prior_claims = [previous_kind for previous_kind, previous, _, _ in declarations[:-1] if previous is not None]
        if prior_claims:
            return None, "", "trailing_text_after_box" if prior_claims[-1] == "box" else "text_after_final_claim"
        return None, "", "missing_explicit_final"
    canonical = canonical_answer(answer)
    explanation = []
    only_numbers = all(canonical_answer(clause) is not None for clause in clauses)
    for clause, (previous_kind, previous, previous_prefix, problem) in zip(clauses[:-1], declarations[:-1], strict=True):
        if previous_kind is None and only_numbers:
            previous = clause
        if problem == "conflicting_finals" or previous is not None and canonical_answer(previous) != canonical:
            return None, "", "conflicting_finals"
        if problem is not None:
            return None, "", "unverifiable_previous_final"
        if previous_kind is None and previous is None:
            explanation.append(clause)
        elif any(character.isalnum() for character in previous_prefix):
            explanation.append(previous_prefix)
    if any(character.isalnum() for character in prefix):
        explanation.append(prefix)
    if separator:
        explanation.insert(0, head.removeprefix("<think>"))
    return answer, "\n".join(explanation), None


def offline_reward(row, record):
    """Never promote truncated, malformed or conflicting finals to training positives."""
    if record["finish"] == "length":
        return Reward(None, "truncated")
    if record["finish"] != "eos":
        return Reward(None, "generation_failed")
    text = record["text"]
    if text is None:
        return Reward(None, "missing_completion")
    if not text.strip():
        return Reward(None, "empty_output")
    if ROLE_TOKEN.search(text):
        return Reward(None, "embedded_role_token")
    if text.count("<think>") != text.count("</think>"):
        return Reward(None, "unfinished_thinking")
    try:
        answer, reasoning, failure = terminal_answer(text)
        if failure:
            return Reward(None, failure)
        predicted = canonical_answer(answer)
        if predicted is None:
            return Reward(None, "unverifiable_prediction")
        reference = row.get("answer")
        if reference is None or isinstance(reference, str) and not reference.strip():
            return Reward(None, "missing_reference")
        expected = canonical_answer(reference)
        if expected is None and isinstance(reference, str) and evaluation._BOX.match(_normalized(reference)):
            boxed, value, prefix, bad_box = terminal_box(_normalized(reference))
            if boxed and not prefix.strip() and bad_box is None:
                expected = canonical_answer(value)
        if expected is None:
            return Reward(None, "unverifiable_reference")
        if predicted[0] != expected[0] and "literal_none" not in {predicted[0], expected[0]}:
            return Reward(None, "answer_type_mismatch")
        if predicted != expected:
            outcome = "false_explicit_none" if predicted[0] == "literal_none" else (
                "numeric_for_none" if expected[0] == "literal_none" else "wrong_answer")
            return Reward(0, outcome, True)
        key = normalized(reasoning)
        outcome = "correct_literal_none" if expected[0] == "literal_none" else "correct"
        return Reward(1, outcome, True, text_hash(key) if any(c.isalnum() for c in key) else None)
    except Exception:
        # A verifier error is missing evidence. It must not be used as a negative.
        return Reward(None, "checker_failed")


def legacy_assessment(row, text):
    if not text or not text.strip():
        return {"extracted_answer": None, "correct": None, "status": "generation_failure"}
    try:
        answer = evaluation.extract_final_answer(text)
        if answer is None:
            return {"extracted_answer": None, "correct": None, "status": "extraction_failure"}
        correct = evaluation.match_answer(answer, row["answer"])
        return {"extracted_answer": answer, "correct": correct, "status": "correct" if correct else "incorrect"}
    except Exception:
        return {"extracted_answer": None, "correct": None, "status": "checker_failed"}


def completion_record(ids, text, stops, max_tokens):
    if (not isinstance(ids, (list, tuple)) or not ids or len(ids) > max_tokens
            or any(type(token) is not int or token < 0 for token in ids) or not isinstance(text, str)):
        raise ValueError("backend returned an invalid completion")
    if any(token in stops for token in ids[:-1]):
        raise ValueError("backend returned tokens after the first EOS")
    finish = "eos" if ids[-1] in stops else "length" if len(ids) == max_tokens else "other"
    return {"ids": list(ids), "text": text, "finish": finish, "text_sha256": text_hash(text)}


@dataclass(frozen=True)
class Generated:
    prompt: str
    prompt_ids: list[int]
    ids: list[int]
    text: str
    raw_text: str


def generation_record(sample, stops, max_tokens):
    if (not isinstance(sample, Generated) or not isinstance(sample.prompt, str) or not sample.prompt.strip()
            or not isinstance(sample.raw_text, str) or not isinstance(sample.prompt_ids, list) or not sample.prompt_ids
            or any(type(token) is not int or token < 0 for token in sample.prompt_ids)):
        raise ValueError("backend did not record the rendered prompt and raw token IDs")
    return {**completion_record(sample.ids, sample.text, stops, max_tokens), "prompt": sample.prompt,
            "prompt_ids": sample.prompt_ids, "raw_text": sample.raw_text}


class RolloutStore:
    """Charge worst-case tokens before generation, using a SQLite transaction per attempt."""

    def __init__(self, path: Path, contract, *, readonly=False):
        self.path = path
        self.contract = contract
        location = path.resolve().as_uri() + "?mode=ro" if readonly else path
        self.conn = sqlite3.connect(location, uri=readonly, isolation_level="IMMEDIATE", timeout=30)
        try:
            if not readonly:
                self.conn.executescript("""
                CREATE TABLE IF NOT EXISTS contract (key INTEGER PRIMARY KEY CHECK(key=1), body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS attempts (
                    qid TEXT NOT NULL, round INTEGER NOT NULL, seed INTEGER NOT NULL,
                    charge INTEGER NOT NULL, state TEXT NOT NULL, body TEXT,
                    PRIMARY KEY (qid, round)
                );
                """)
            frozen = json.dumps(contract, sort_keys=True, allow_nan=False)
            if not readonly:
                with self.conn:
                    self.conn.execute("INSERT OR IGNORE INTO contract VALUES (1, ?)", (frozen,))
            if self.conn.execute("SELECT body FROM contract").fetchone() != (frozen,):
                raise ValueError("rollout store belongs to a different source, checkpoint or budget")
        except BaseException:
            self.conn.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.conn.close()

    def reserve(self, qid, round_index):
        if not 1 <= round_index <= self.contract["attempts_per_question"]:
            raise ValueError("per-question attempt cap exceeded")
        max_tokens = self.contract["max_tokens"]
        seed = int(digest([self.contract["seed"], qid, round_index])[:8], 16)
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            if self.conn.execute("SELECT 1 FROM attempts WHERE qid=? AND round=?", (qid, round_index)).fetchone():
                return "existing", None
            charged = self.conn.execute("SELECT COALESCE(SUM(charge), 0) FROM attempts").fetchone()[0]
            if charged + max_tokens > self.contract["token_budget"]:
                return "budget", None
            self.conn.execute("INSERT INTO attempts VALUES (?, ?, ?, ?, 'reserved', NULL)",
                              (qid, round_index, seed, max_tokens))
        return "reserved", seed

    def settle(self, qid, round_index, record):
        with self.conn:
            if record is None:
                args = (qid, round_index)
                cursor = self.conn.execute("UPDATE attempts SET state='failed' "
                                           "WHERE qid=? AND round=? AND state='reserved'", args)
            else:
                args = (len(record["ids"]), json.dumps(record, ensure_ascii=True), qid, round_index)
                cursor = self.conn.execute("UPDATE attempts SET charge=?, state='complete', body=? "
                                           "WHERE qid=? AND round=? AND state='reserved'", args)
            if cursor.rowcount != 1:
                raise ValueError("attempt settlement lacks a current reservation")

    def rows(self):
        for qid, index, seed, charge, state, body in self.conn.execute(
            "SELECT qid, round, seed, charge, state, body FROM attempts ORDER BY qid, round"
        ):
            yield qid, index, seed, charge, state, json.loads(body) if body is not None else None


def settings(*, seed, attempts, max_tokens, token_budget, temperature, top_p):
    if not 1 <= attempts <= MAX_ATTEMPTS or not 1 <= max_tokens <= token_budget:
        raise ValueError("invalid rollout attempt or token budget")
    if not 0 < temperature <= 2 or not 0 < top_p <= 1:
        raise ValueError("invalid rollout sampler settings")
    return {"seed": seed, "attempts_per_question": attempts, "max_tokens": max_tokens,
            "token_budget": token_budget, "temperature": temperature, "top_p": top_p}


def collect(rows, store, generate):
    """Generate question-only attempts, resuming from the same immutable ledger."""
    for index in range(1, store.contract["attempts_per_question"] + 1):
        for row in rows:
            status, seed = store.reserve(row["id"], index)
            if status == "budget":
                return
            if status == "existing":
                continue
            try:
                sample = generate(row["question"], store.contract["max_tokens"], seed)
                record = generation_record(sample, store.contract["eos_ids"], store.contract["max_tokens"])
            except Exception:
                store.settle(row["id"], index, None)
                raise
            store.settle(row["id"], index, record)


def attempt_evidence(row, index, seed, charge, state, record, reward, contract, render_missing):
    checkpoint = contract.get("checkpoint", {})
    checkpoint_hash = checkpoint.get("manifest_sha256") or checkpoint.get("files", {}).get("model.safetensors")
    prompt = record["prompt"] if record else None
    prompt_ids = record["prompt_ids"] if record else None
    if record is None and render_missing is not None:
        prompt, prompt_ids = render_missing(row["question"])
    review_status = "pending" if reward.value == 1 and reward.reasoning_key else (
        "isolated" if reward.value is None else "not_eligible")
    return {"question_id": row["id"], "source_doc_id": row.get("source_doc_id"), "cluster_id": row.get("cluster_id"),
            "attempt": index, "checkpoint": checkpoint, "checkpoint_sha256": checkpoint_hash,
            "sampling": {"seed": seed, "master_seed": contract["seed"], "max_tokens": contract["max_tokens"],
                         "temperature": contract["temperature"], "top_p": contract["top_p"],
                         "eos_ids": contract["eos_ids"]},
            "prompt": prompt, "prompt_ids": prompt_ids,
            "prompt_evidence": "raw_record" if record else "reconstructed_plan" if prompt is not None else "unavailable",
            "completion": record["text"] if record else None, "raw_completion": record["raw_text"] if record else None,
            "completion_ids": record["ids"] if record else None,
            "completion_sha256": record["text_sha256"] if record else None,
            "generation_state": state, "finish_reason": record["finish"] if record else None,
            "prompt_tokens": len(prompt_ids) if prompt_ids is not None else None,
            "completion_tokens": len(record["ids"]) if record else None,
            "total_tokens": len(prompt_ids) + len(record["ids"]) if record else None,
            "charged_completion_tokens": charge,
            "legacy_local_scorer": legacy_assessment(row, record["text"] if record else None),
            "offline_scorer": REWARD_VERSION, "reward": reward.value, "reward_outcome": reward.outcome,
            "review_status": review_status}


def audit(rows, store, *, verify_raw=None, on_reward=None, render_missing=None):
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate source IDs")
    outcomes, states, attempts, finishes = Counter(), Counter(), Counter(), Counter()
    math = defaultdict(set)
    scored = defaultdict(list)
    unique = defaultdict(set)
    approved_check = {}
    amount = 0
    total = 0
    for qid, index, seed, charge, state, record in store.rows():
        cap = store.contract["max_tokens"]
        if qid not in by_id or not 1 <= index <= store.contract["attempts_per_question"]:
            raise ValueError("rollout ledger contains an unauthorized row or attempt")
        if seed != int(digest([store.contract["seed"], qid, index])[:8], 16):
            raise ValueError("rollout ledger seed mismatch")
        amount += charge
        attempts[qid] += 1
        states[state] += 1
        if state != "complete":
            if state not in {"reserved", "failed"} or record is not None or charge != cap:
                raise ValueError("invalid unresolved rollout charge")
            if on_reward is not None:
                on_reward(attempt_evidence(by_id[qid], index, seed, charge, state, None, Reward(None, state),
                                           store.contract, render_missing))
            continue
        sample = Generated(record["prompt"], record["prompt_ids"], record["ids"], record["text"], record["raw_text"])
        if (record != generation_record(sample, store.contract["eos_ids"], cap)
                or charge != len(record["ids"])):
            raise ValueError("rollout ledger completion does not match the recorded charge")
        if verify_raw is not None and not verify_raw(by_id[qid]["question"], sample):
            raise ValueError("recorded prompt or token decode differs from the verified source and tokenizer")
        total += charge
        finishes[record["finish"]] += 1
        reward = offline_reward(by_id[qid], record)
        outcomes[reward.outcome] += 1
        key = text_hash(normalized(record["text"]))
        duplicate = key in unique[qid]
        unique[qid].add(key)
        if duplicate:
            outcomes["duplicate_completion"] += 1
        if reward.explicit_final and not duplicate:
            math[qid].add(reward.value)
        if reward.value is not None:
            scored[qid].append(reward.value)
        if reward.value == 1 and reward.reasoning_key:
            approved_check.setdefault((qid, record["text_sha256"]), (record, reward.reasoning_key))
        if on_reward is not None:
            on_reward(attempt_evidence(by_id[qid], index, seed, charge, state, record, reward,
                                       store.contract, render_missing))
    if amount > store.contract["token_budget"]:
        raise ValueError("rollout ledger exceeds the authorized token budget")
    group_outcomes = Counter("mixed" if values == {0, 1} else "all_correct" if values == {1} else "all_wrong"
                             for values in math.values())
    fully_scored = [values for values in scored.values() if len(values) == store.contract["attempts_per_question"]]
    sampler = {key: store.contract[key] for key in ("seed", "attempts_per_question", "max_tokens",
                                                    "temperature", "top_p", "eos_ids")}
    report = {"states": dict(states), "outcomes": dict(outcomes), "pool_rows": len(rows),
              "questions_attempted": len(attempts), "mixed_math_groups": group_outcomes["mixed"],
              "mixed_math_groups_scope": "unique scored completions, including partially scored groups",
              "fully_scored_groups": len(fully_scored),
              "fully_scored_mixed_groups": sum(set(values) == {0, 1} for values in fully_scored),
              "sampling": sampler,
              "math_group_outcomes": dict(group_outcomes), "finish_counts": dict(finishes),
              "no_explicit_math_groups": len(attempts) - len(math),
              "groups_with_explicit_math": len(math), "generated_tokens": total, "charged_tokens": amount,
              "token_budget": store.contract["token_budget"], "attempts": sum(states.values()),
              "max_attempts_one_question": max(attempts.values(), default=0), "optimizer_updates": 0,
              "reward_version": REWARD_VERSION, "contract_sha256": digest(store.contract)}
    return report, approved_check


def reviewed_training_rows(rows, verifiable, decisions):
    """Keep exact natural-EOS, mathematically correct traces with explicit rationale approval."""
    by_id = {row["id"]: row for row in rows}
    seen = set()
    reasoning = defaultdict(set)
    strategies = defaultdict(set)
    kept = []
    for decision in decisions:
        if set(decision) != {"question_id", "completion_sha256", "decision", "reviewer", "strategy"}:
            raise ValueError("invalid rationale-review schema")
        qid = decision["question_id"]
        key = (qid, decision["completion_sha256"])
        strategy = decision["strategy"]
        if (key in seen or key not in verifiable or decision["decision"] not in {"approve", "reject"}
                or not isinstance(decision["reviewer"], str) or not decision["reviewer"].strip()
                or not isinstance(strategy, str) or not strategy.strip()):
            raise ValueError("review must bind a unique verifiable trace, reviewer and strategy")
        seen.add(key)
        if decision["decision"] == "reject":
            continue
        record, reason = verifiable[key]
        strategy = normalized(strategy)
        if reason in reasoning[qid] or strategy in strategies[qid] or len(strategies[qid]) >= 2:
            continue
        reasoning[qid].add(reason)
        strategies[qid].add(strategy)
        kept.append({**by_id[qid], "completion": record["text"], "id": f"{qid}:{key[1]}"})
    return kept


def bounded_training_plan(examples, *, max_updates, token_budget, accumulation):
    if not 1 <= max_updates <= MAX_UPDATES or token_budget < 1 or accumulation < 1:
        raise ValueError("invalid training update or supervised-token budget")
    selected, charge = [], 0
    for index, example in enumerate(examples):
        if len(selected) == max_updates * accumulation:
            break
        if not 0 < example.assistant_tokens <= token_budget - charge:
            continue
        selected.append(index)
        charge += example.assistant_tokens
    groups = [[[index] for index in selected[start:start + accumulation]]
              for start in range(0, len(selected), accumulation)]
    return groups, charge
