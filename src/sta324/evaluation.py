"""Offline evaluation for single-completion STA324 math predictions."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import unicodedata


_ANSWER = re.compile(
    r"^[ \t]*(?:(?:therefore|thus|hence|so)[, \t]+)?(?:\*\*)?"
    r"(?:(?:the[ \t]+)?(?:final[ \t]+)?answer|最终答案|答案)"
    r"(?:\*\*)?[ \t]*(?::|：|=|\bis\b)[ \t]*(?:\*\*)?[ \t]*",
    re.IGNORECASE | re.MULTILINE,
)
_BOX = re.compile(r"\\(?:boxed|fbox)[ \t]*\{")
_BRACE = re.compile(r"\\[{}\\]|[{}]")
_NUMBER = re.compile(r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,2})?")
_FRACTION = re.compile(r"([+-]?)\\(?:frac|dfrac|tfrac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_WRAPPED_TEXT = re.compile(r"\\(?:text|texttt|mathrm)\{([^{}]+)\}")
_LEGACY_BATCH = re.compile(r"batch_([0-9]{1,6})\.json")
_UNANSWERABLE = re.compile(
    r"""
    (?:
        none | unanswerable |
        (?:there\ is\ )? no\ (?:unique\ )? (?:answer|solution) |
        (?:there\ is\ )? (?:insufficient|not\ enough)\ information
            (?:\ to\ (?:answer\ the\ question|solve\ the\ problem|
                        determine\ (?:the|a\ unique)\ (?:answer|result)))? |
        (?:(?:the|this)\ (?:problem|question|answer|result)|it|a\ unique\ (?:answer|result))[ ]
            (?:is\ unanswerable|(?:cannot|can\ not|can't)\ be\ (?:answered|determined|solved)) |
        (?:cannot|can\ not|can't)\ be\ (?:answered|determined|solved) |
        (?:the|this)\ (?:problem|question)\ (?:does\ not|doesn't)\ have\ a\ unique\ (?:answer|solution) |
        (?:it\ is\ )? impossible\ to\ (?:answer\ the\ question|
                                       determine\ (?:the|a\ unique)\ (?:answer|result)) |
        无法确定 | 无法作答 | 无法回答 | 信息不足 | 无解
    )
    (?:\ (?:as\ stated|(?:from|with)\ the\ (?:given|provided|available)\ information))?
    """,
    re.IGNORECASE | re.VERBOSE,
)
UNANSWERABLE_REFERENCE = "None"


@dataclass(frozen=True)
class ValidationRow:
    question: str
    answer: str
    perturbation_type: str


def _records(path, label):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line, text in enumerate(stream, start=1):
            try:
                record = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
            except (ValueError, RecursionError):
                raise ValueError(f"{label} line {line}: invalid JSON object") from None
            if not isinstance(record, dict):
                raise ValueError(f"{label} line {line}: expected an object")
            yield line, record


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _reject_constant(_constant):
    raise ValueError("invalid JSON constant")


def load_validation(path, expected_rows=None):
    """Read validation JSONL, with generic errors containing only line/field names."""
    rows = []
    try:
        for line, record in _records(path, "validation"):
            for field in ("question", "answer", "perturbation_type"):
                value = record.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"validation line {line}: {field} must be a nonempty string")
            if "split" in record and record["split"] != "valid":
                raise ValueError(f"validation line {line}: split must be valid")
            group = record["perturbation_type"].strip()
            if len(group) > 128 or not group.isprintable():
                raise ValueError(f"validation line {line}: perturbation_type must be a printable label up to 128 characters")
            rows.append(ValidationRow(record["question"], record["answer"], group))
    except UnicodeDecodeError:
        raise ValueError("validation must be valid UTF-8") from None
    except OSError:
        raise ValueError("validation file could not be read") from None
    if not rows:
        raise ValueError("validation contains no records")
    if expected_rows is not None and len(rows) != expected_rows:
        raise ValueError(f"validation has {len(rows)} records, expected {expected_rows}")
    return rows


def load_predictions(path):
    """Read predictions in validation order, optionally checking zero-based row numbers."""
    completions = []
    try:
        for line, record in _records(path, "predictions"):
            if set(record) not in ({"completion"}, {"row", "completion"}):
                raise ValueError(f"predictions line {line}: expected only completion and optional row")
            completion = record.get("completion")
            if completion is not None and not isinstance(completion, str):
                raise ValueError(f"predictions line {line}: completion must be a string or null")
            if "row" in record and (type(record["row"]) is not int or record["row"] != line - 1):
                raise ValueError(f"predictions line {line}: row must match the zero-based line index")
            completions.append(completion)
    except UnicodeDecodeError:
        raise ValueError("predictions must be valid UTF-8") from None
    except OSError:
        raise ValueError("predictions file could not be read") from None
    return completions


def _legacy_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream, object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def load_legacy_predictions(directory, rows, validation_path):
    """Convert private vLLM batch arrays into aligned completions without exporting raw metadata."""
    directory = Path(directory)
    completions = []
    try:
        metadata = directory / "config.json"
        if metadata.exists():
            saved_config = _legacy_json(metadata)
            if not isinstance(saved_config, dict):
                raise ValueError("legacy config must be an object")
            if "validation_sha256" in saved_config:
                with Path(validation_path).open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if saved_config["validation_sha256"] != digest:
                    raise ValueError("legacy validation SHA-256 does not match the provided validation")
        batches = []
        for path in directory.iterdir():
            match = _LEGACY_BATCH.fullmatch(path.name)
            if match:
                batches.append((int(match.group(1)), path))
        if not batches:
            raise ValueError("legacy directory contains no prediction batches")
        for start, path in sorted(batches, key=lambda batch: batch[0]):
            if start != len(completions):
                raise ValueError("legacy batch offsets must match the next zero-based validation row")
            records = _legacy_json(path)
            if not isinstance(records, list) or not records:
                raise ValueError("legacy prediction batch must be a nonempty array")
            for record in records:
                index = len(completions)
                if (
                    not isinstance(record, dict)
                    or type(record.get("row")) is not int
                    or record["row"] != index
                    or index >= len(rows)
                ):
                    raise ValueError(f"legacy row {index}: index must match validation order")
                row = rows[index]
                if record.get("reference") != row.answer or record.get("perturbation_type") != row.perturbation_type:
                    raise ValueError(f"legacy row {index}: reference or category does not match validation")
                completion = record.get("completion")
                if "completion" not in record or (completion is not None and not isinstance(completion, str)):
                    raise ValueError(f"legacy row {index}: completion must be a string or null")
                completions.append(None if record.get("finish_reason") in ("abort", "error") else completion)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("legacy predictions could not be read as UTF-8 JSON") from None
    if len(completions) != len(rows):
        raise ValueError("legacy prediction count must match validation count")
    return completions


def _last_box(text):
    value = None
    offset = 0
    while (box := _BOX.search(text, offset)) is not None:
        depth = 1
        for token in _BRACE.finditer(text, box.end()):
            if token[0] == "{":
                depth += 1
            elif token[0] == "}":
                depth -= 1
                if depth == 0:
                    value = text[box.end():token.start()].strip()
                    offset = token.end()
                    break
        else:
            return True, None
    return offset > 0, value


def _normalized(text):
    value = unicodedata.normalize("NFC", text).strip()
    for left, right in (("**", "**"), ("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if value.startswith(left) and value.endswith(right) and len(value) >= len(left) + len(right):
            value = value[len(left):len(value) - len(right)].strip()
    return " ".join(value.split())


def _number(text):
    value = _normalized(text)
    if value.endswith(("$.", "\\).", "\\].")):
        value = _normalized(value[:-1])
    value = value.translate(str.maketrans({"−": "-", "⁄": "/", "∕": "/"}))
    if not value or len(value) > 100:
        return None
    sign = 1
    fraction = _FRACTION.fullmatch(value)
    if fraction:
        prefix, top, bottom = fraction.groups()
        sign = -1 if prefix == "-" else 1
        parts = [top.strip(), bottom.strip()]
    else:
        parts = [part.strip() for part in value.split("/")]
    if len(parts) not in (1, 2) or any(_NUMBER.fullmatch(part) is None for part in parts):
        return None
    values = [Fraction(part.replace(",", "")) for part in parts]
    if len(values) == 1:
        return values[0]
    return sign * values[0] / values[1] if values[1] else None


def _is_unanswerable(value):
    normalized = _normalized(value.strip().rstrip(".!。！")).replace("’", "'")
    wrapped = _WRAPPED_TEXT.fullmatch(normalized)
    if wrapped:
        normalized = wrapped[1].strip()
    return _UNANSWERABLE.fullmatch(normalized.rstrip(".!。！")) is not None


def extract_final_answer(completion):
    """Use the last box, an explicit answer, or a standalone final result."""
    response = completion.rsplit("</think>", 1)[-1]
    marker = None
    for marker in _ANSWER.finditer(response):
        pass
    if marker:
        response = response[marker.end():]
    elif "<think>" in response or re.match(r"\s*Thinking\s*:", response, re.IGNORECASE):
        return None
    boxed, value = _last_box(response)
    if boxed:
        return value or None
    lines = [line.strip() for line in response.splitlines() if line.strip()]
    if not lines:
        return None
    if marker and (len(lines) == 1 or response[0] not in "\r\n"):
        return lines[0]
    final = lines[-1]
    return final if _number(final) is not None or _is_unanswerable(final) else None


def match_answer(prediction, reference):
    """Match explicit unanswerable outcomes, rational values, or normalized text."""
    if prediction is None:
        return False
    if reference.strip() == UNANSWERABLE_REFERENCE:
        return _is_unanswerable(prediction)
    boxed, reference_value = _last_box(_normalized(reference))
    if boxed:
        if not reference_value:
            return False
        reference = reference_value
    predicted_number = _number(prediction)
    reference_number = _number(reference)
    if predicted_number is not None and reference_number is not None:
        return predicted_number == reference_number
    return _normalized(prediction) == _normalized(reference)


def score_predictions(rows, completions):
    """Count every row, while distinguishing generation, extraction and answer errors."""
    if len(rows) != len(completions):
        raise ValueError("prediction count must match validation count")

    def counts():
        return {"total": 0, "correct": 0, "generation_failure": 0,
                "extraction_failure": 0, "incorrect_answer": 0, "extracted": 0}

    overall = counts()
    none_reference = counts()
    non_none_reference = counts()
    groups = defaultdict(counts)
    for row, completion in zip(rows, completions):
        if completion is None or not completion.strip():
            outcome = "generation_failure"
        else:
            answer = extract_final_answer(completion)
            if answer is None:
                outcome = "extraction_failure"
            else:
                outcome = "correct" if match_answer(answer, row.answer) else "incorrect_answer"
        subset = none_reference if row.answer.strip() == UNANSWERABLE_REFERENCE else non_none_reference
        for summary in (overall, subset, groups[row.perturbation_type]):
            summary["total"] += 1
            summary[outcome] += 1
    for summary in (overall, none_reference, non_none_reference, *groups.values()):
        total = summary["total"]
        summary["extracted"] = summary["correct"] + summary["incorrect_answer"]
        summary["accuracy"] = summary["correct"] / total if total else None
        summary["answer_extraction_rate"] = summary["extracted"] / total if total else None
    return {
        "overall": overall,
        "non_none_reference": non_none_reference,
        "none_reference": none_reference,
        "by_perturbation_type": dict(sorted(groups.items())),
    }
