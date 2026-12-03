"""Frozen outcome reward for the course's single-box, real scalar tasks.

Missing the requested box within the sampled token budget is a contract
failure. Unsupported or ambiguous declarations abstain. The formal course
scorer is kept separately and never imports this module.
"""
import re
from decimal import Decimal
from fractions import Fraction


REWARD_VERSION = "single-box-exact-scalar-v1"
TOLERANCE = Fraction(1, 10**9)
NUMBER = re.compile(r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE]([+-]?\d{1,3}))?", re.ASCII)
BOX = re.compile(r"\\boxed\s*\{")
BOX_LIKE = re.compile(r"(?i)\\(?:[dt]?boxed|fbox|colorbox|framebox|bbox)\b|\bboxed\s*[{(:]")
ROLE = re.compile(r"(?im)^\s*(?:user|system|assistant)\s*:|<\|(?:im_start|im_end|endoftext)\|>")
TERMINAL_SUFFIX = re.compile(r"(?:\s|[.!$]|\\\]|\\\)|\\quad|\\qquad)*\Z")


def _number(s):
    match = NUMBER.fullmatch(s)
    if not match or len(s) > 96 or abs(int(match[1] or 0)) > 100:
        raise ValueError("unsupported numeric literal")
    return Fraction(Decimal(s.replace(",", "")))


def scalar(text):
    """Parse only unambiguous scalar literals and exact fractions."""
    if not isinstance(text, str) or len(text) > 192:
        raise ValueError("unsupported scalar")
    s = text.strip().replace("−", "-").replace(r"\,", "").replace(r"\!", "")
    if s.startswith("$") and s.endswith("$") and len(s) > 2:
        s = s[1:-1].strip()
    latex = re.fullmatch(r"([+-]?)\\(?:[dt]?frac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}", s)
    if latex:
        value = _number(latex[2].strip()) / _number(latex[3].strip())
        if latex[1] == "-":
            value = -value
    elif s.count("/") == 1:
        lhs, rhs = s.split("/")
        value = _number(lhs.strip()) / _number(rhs.strip())
    else:
        value = _number(s)
    return value


def outcome(text, answer, finish):
    """Return (observable category, reward or None); extraction is reference-blind."""
    try:
        target = scalar(answer)
    except (ValueError, ArithmeticError):
        return "unknown_reference", None
    if finish in ("length", "max_tokens", "max_new_tokens"):
        truncated = True
    elif finish in ("stop", "eos", "stop_token"):
        truncated = False
    else:
        return "infrastructure_or_unknown_finish", None
    if not isinstance(text, str) or ROLE.search(text):
        return "unknown_role_or_payload", None
    boxes = list(BOX.finditer(text))
    if not boxes:
        if BOX_LIKE.search(text) or (truncated and re.search(r"\\(?:b|bo|box|boxe)\s*$", text)):
            return "unknown_incomplete_or_alternate_box", None
        return ("truncated_no_box" if truncated else "contract_failure_no_box"), 0.0
    if len(boxes) != 1 or len(BOX_LIKE.findall(text)) != 1:
        return "unknown_multiple_declarations", None
    start = boxes[0].end()
    depth = 1
    for i in range(start, len(text)):
        depth += int(text[i] == "{") - int(text[i] == "}")
        if depth == 0:
            break
    else:
        return "unknown_unclosed_box", None
    if not TERMINAL_SUFFIX.fullmatch(text[i + 1:]):
        return "unknown_trailing_content", None
    candidate = text[start:i].strip()
    prefix = "truncated_" if truncated else ""
    if candidate == "None":
        return prefix + "false_refusal", 0.0
    try:
        proposed = scalar(candidate)
    except (ValueError, ArithmeticError):
        return "unknown_unsupported_scalar", None
    if abs(proposed - target) <= TOLERANCE:
        return prefix + "correct", 1.0
    return prefix + "wrong", 0.0
