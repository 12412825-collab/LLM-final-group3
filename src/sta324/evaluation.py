"""Offline evaluation for single-completion STA324 math predictions."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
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
            if not isinstance(completion, str):
                raise ValueError(f"predictions line {line}: completion must be a string")
            if "row" in record and (type(record["row"]) is not int or record["row"] != line - 1):
                raise ValueError(f"predictions line {line}: row must match the zero-based line index")
            completions.append(completion)
    except UnicodeDecodeError:
        raise ValueError("predictions must be valid UTF-8") from None
    except OSError:
        raise ValueError("predictions file could not be read") from None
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


def extract_final_answer(completion):
    """Use the last box, an explicit answer, or a standalone final numeric line."""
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
    return lines[-1] if _number(lines[-1]) is not None else None


def match_answer(prediction, reference):
    """Match exact rational values, then case-sensitive, normalized text."""
    if reference.strip() == "None":
        return None
    if prediction is None:
        return False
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
    """Aggregate one completion per row and keep scoring denominators explicit."""
    if len(rows) != len(completions):
        raise ValueError("prediction count must match validation count")

    def counts():
        return {"total": 0, "scored": 0, "unscored": 0, "correct": 0, "extracted": 0}

    overall = counts()
    groups = defaultdict(counts)
    for row, completion in zip(rows, completions):
        answer = extract_final_answer(completion)
        verdict = match_answer(answer, row.answer)
        for summary in (overall, groups[row.perturbation_type]):
            summary["total"] += 1
            summary["scored"] += verdict is not None
            summary["unscored"] += verdict is None
            summary["correct"] += verdict is True
            summary["extracted"] += answer is not None
    for summary in (overall, *groups.values()):
        total = summary["total"]
        scored = summary["scored"]
        summary["accuracy"] = summary["correct"] / scored if scored else None
        summary["scoring_coverage"] = scored / total if total else None
        summary["answer_extraction_rate"] = summary["extracted"] / total if total else None
    return {"overall": overall, "by_perturbation_type": dict(sorted(groups.items()))}
