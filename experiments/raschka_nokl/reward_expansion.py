"""Outcome-only extension of the frozen exact-scalar training reward.

A completed new conversation after a boxed answer breaks the single-response
contract. Reiteration of a single scalar is identifiable independently of its
reference. Other substantive suffixes and unresolved mathematics abstain.
"""
import re

import reward as original


REWARD_VERSION = "single-response-exact-scalar-v2"
PUNCTUATION = re.compile(r"(?:\s|[.!,$*。！]|\\(?:\]|\)|quad|qquad|,|;|!))*")
COURTESY = re.compile(r"(?:thank you(?: very much)?|thanks|i hope this helps|hope this helps)[.!]?", re.I)
NEW_ROLE = re.compile(r"(?im)^[ \t]*(?:user|system|assistant)[ \t]*:[ \t]*(?=\S)")
ROLE_PAIR = re.compile(r"(?im)^[ \t]*user[ \t]*:[ \t]*(?=\S)[\s\S]*?^[ \t]*assistant[ \t]*:[ \t]*(?=\S)")
SPECIAL_TURN = re.compile(r"<\|im_start\|>(?:user|assistant|system)(?=\s)")
MARKED_ANSWER = re.compile(r"(?:the\s+)?(?:final\s+)?answer\s*(?:is\s+|:\s*)(.+?)\s*[.!]?\Z", re.I | re.S)


def declarations(text):
    """Return nonoverlapping complete standard boxes, retaining their spans."""
    matches = list(original.BOX.finditer(text))
    if len(matches) != len(original.BOX_LIKE.findall(text)):
        return None
    records = []
    for match in matches:
        if records and match.start() < records[-1][1]:
            return None
        depth = 1
        for end in range(match.end(), len(text)):
            depth += (text[end] == "{") - (text[end] == "}")
            if depth == 0:
                records.append((match.start(), end + 1, text[match.end():end].strip()))
                break
        else:
            return None
    return records


def _tail(tail, proposed):
    if PUNCTUATION.fullmatch(tail):
        return True
    # Remove only display closers. Equality on the parsed declaration cannot
    # be satisfied by an arbitrary intermediate number somewhere in prose.
    suffix = re.sub(r"^(?:\s|\$|\\\]|\\\)|[.,*!])+", "", tail).strip()
    if COURTESY.fullmatch(suffix):
        return True
    match = MARKED_ANSWER.fullmatch(suffix)
    if match:
        try:
            return original.scalar(match[1]) == proposed
        except (ValueError, ArithmeticError):
            return False
    return False


def outcome(text, answer, finish):
    category, value = original.outcome(text, answer, finish)
    if value is not None or category in ("unknown_reference", "infrastructure_or_unknown_finish"):
        return category, value
    if not isinstance(text, str):
        return category, None
    if category == "unknown_role_or_payload":
        # Exclude quoted/fenced examples. Require an actual role delimiter after
        # a complete answer, or a full new user/assistant exchange. A solitary
        # role word, or a role-like string embedded in a sentence, abstains.
        if '"""' in text or chr(96)*3 in text or any(line.lstrip().startswith(">") for line in text.splitlines()):
            return category, None
        boxes = declarations(text)
        if (boxes and (NEW_ROLE.search(text, boxes[0][1]) or SPECIAL_TURN.search(text, boxes[0][1]))) or ROLE_PAIR.search(text):
            return "contract_failure_new_conversation", 0.0
        return category, None
    if category not in ("unknown_multiple_declarations", "unknown_trailing_content"):
        return category, None
    boxes = declarations(text)
    if not boxes:
        return category, None
    try:
        proposed = [original.scalar(content) for _, _, content in boxes]
    except (ValueError, ArithmeticError):
        return "unknown_unsupported_scalar", None
    if len(set(proposed)) != 1:
        return "unknown_conflicting_scalar_declarations", None
    if not _tail(text[boxes[-1][1]:], proposed[0]):
        return "unknown_substantive_tail", None
    correct = abs(proposed[0] - original.scalar(answer)) <= original.TOLERANCE
    prefix = "truncated_" if finish in ("length", "max_tokens", "max_new_tokens") else ""
    return prefix + ("correct" if correct else "wrong"), float(correct)
