"""Train-only scalar outcome reward. Requires source-certified target-unit metadata.

The upstream DAPO/Minerva boxed-scalar convention and Math-Verify's anchored
last-match priority are used only after checking the declaration's scope.
Never search the response for a number that equals the reference.
"""
import re

import reward
import reward_expansion
import reward_safe


REWARD_VERSION = "anchored-scalar-recovery-1"
WRAP = re.compile(r"\\(?:[,;!()\[\]]|quad\b|qquad\b)|[$*]")
TEX_WORD = re.compile(r"\\(?:text|mathrm|operatorname)\s*\{([A-Za-z %.-]+)\}")
ROLE = re.compile(r"(?im)^[ \t>*_#]*(?:developer|human|system|assistant|user|tool)\s*[:\]]|<\|")
RISK = re.compile(r"""(?i)\b(?:suppose|assuming|assume|alternatively|hypothetical|perhaps|might|unless|candidate|intermediate|example|instead|either|possibly|estimate|approx(?:imately)?|rounded|about|apparently|could|probably|or)\b|[?≠"“”]|(?m:^\s*>)""")
NEG = reward_safe.NONASSERTIVE
CORRECTED = re.compile(r"(?i)^\s*(?:correction|corrected final answer|revised final answer)\s*[:,]\s*(?:(?:the\s+)?(?:correct(?:ed)?\s+|final\s+)?answer\s*(?:is|:)\s*)?$")
FINAL = re.compile(r"(?i)\b(?:final answer|answer|result|thus|therefore|hence|in conclusion|consequently|so)\b")
TYPED = re.compile(r"(?i)\b(?:is|are|equals?|was|were|becomes?|gives?|yields?|gets?|remains?|left with|amounts? to|of|by|to|as|has|have)\s*[:,=]?\s*$|[=:]\s*$")
VALUE = r"[+-]?(?:\\(?:dfrac|tfrac|frac)\s*\{\s*[+-]?\d+\s*\}\s*\{\s*[+-]?\d+\s*\}|(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?\d+)?)"
SAME_FINAL = re.compile(r"(?i)(?:(?:thus|so|hence|therefore)[, ]+\s*)?(?:the\s+)?(?:final\s+)?(?:answer|result)\s*(?:is|:|=)\s*(.+?)\s*[.!]?\s*$")
FORMULA = re.compile(r"[=+*/×÷]|\d\s*[-^]")
UNITS = {
    "meter": r"(?:m|met(?:er|re)s?)", "kilometer": r"(?:km|kilomet(?:er|re)s?)",
    "centimeter": r"(?:cm|centimet(?:er|re)s?)", "gram": r"(?:g|grams?)",
    "kilogram": r"(?:kg|kilograms?)", "minute": r"(?:min|minutes?)",
    "second": r"(?:s|sec|seconds?)", "hour": r"(?:h|hr|hours?)",
    "dollar": r"(?:dollars?|USD)", "percent": r"(?:%|percent|per cent)",
    "unit": r"units?", "counter": r"counters?", "liter": r"(?:l|lit(?:er|re)s?)",
    "item": r"items?", "mile": r"miles?", "day": r"days?",
}
EXPLICIT_UNIT = re.compile(r"(?i)(?<![A-Za-z])(?:" + "|".join(UNITS.values()) + r")(?![A-Za-z])")
CONTENT_WORD = re.compile(r"[a-z]{3,}")
STOP = frozenset("the and for with what how many much find give answer result final original problem question this that are will would therefore hence thus then using have from total value given calculate into after before does there".split())


def plain(text):
    return WRAP.sub("", TEX_WORD.sub(r"\1", text).replace(r"\%", "%")).strip()


def unit_pattern(unit):
    unit = unit.lower().strip().rstrip("s")
    unit = {"metre": "meter", "centimetre": "centimeter", "kilometre": "kilometer"}.get(unit, unit)
    return UNITS.get(unit)


def scalar_unit(payload, unit):
    # A dollar sign before a number signifies currency unless it occurs as a
    # matched pair of math delimiters. Do not strip unknown physical units.
    s = payload.strip()
    if s.startswith("$") and s.endswith("$") and len(s) > 1:
        s = s[1:-1].strip()
    if s.startswith((r"\$", "$")):
        if unit_pattern(unit) != UNITS["dollar"]:
            raise ValueError("currency mismatch")
        s = s.removeprefix("\\").removeprefix("$")
    if "$" in s:
        raise ValueError("unmatched currency or math delimiter")
    s = plain(s)
    try:
        return reward.scalar(s)
    except (ValueError, ArithmeticError):
        pattern = unit_pattern(unit)
        if not pattern:
            raise ValueError("unbound unit")
        match = re.fullmatch(r"(" + VALUE + r")\s*(?:" + pattern + r")", s, re.I)
        if not match:
            raise ValueError("unsupported numerical declaration")
        return reward.scalar(match[1])


def compatible_units(text, unit):
    target = unit_pattern(unit)
    return all(target and re.fullmatch(target, m[0], re.I) for m in EXPLICIT_UNIT.finditer(text))


def binds(text, question, unit):
    words = set(CONTENT_WORD.findall(text.lower())) - STOP
    expected = set(CONTENT_WORD.findall((question + " " + unit).lower())) - STOP
    return bool(words & expected)


def claim_context(prefix):
    segments = re.split(r"(?<=[.!?])\s+|\n\s*\n", prefix.rstrip())
    return plain(segments[-1]).strip()


def accept_head(clause, question, unit):
    if not clause:
        return True
    if RISK.search(clause) or NEG.search(clause) or re.search(r"\bif\b", clause, re.I):
        return False
    if re.search(r"(?i)\b(?:other|another|different|hypothesis|guess|opposite|counterfactual|mistake|unrelated)\b", clause):
        return False
    ending = re.split(r"[,;:]|\b(?:therefore|hence|thus)\b", clause, flags=re.I)[-1].strip()
    if not compatible_units(ending[-70:], unit):
        return False
    if not ending or re.fullmatch(r"(?:the\s+)?(?:final\s+)?answer\s*(?:is|=)?", ending, re.I):
        return bool(FINAL.search(clause))
    if FORMULA.search(ending.rstrip("= ")):
        return False
    return bool(TYPED.search(ending) and (FINAL.search(clause) or binds(ending, question, unit)))


def source_adjunct(adjunct, question):
    # A clause such as "during the requested leg" can safely qualify a
    # distance only when the *target question* names that same leg. Do not
    # match against a random context number or a previous leg of a journey.
    target = re.split(r"(?<=[.!?])\s+|\n", question.strip())
    target = next((s for s in reversed(target) if re.search(r"(?i)\b(?:what|how|find|give|calculate|determine|report|express|which)\b", s)), "")
    words = lambda s: re.findall(r"[a-z]+|\d+(?:\.\d+)?|[+-]", s.lower())
    ts = words(target)
    parts = words(adjunct)
    while parts and parts[0] in {"a", "an", "the", "this", "that"}:
        parts.pop(0)
    if not parts or any(w in {"not", "except", "rather", "different", "other", "instead", "approximately", "about", "plus", "minus"} for w in parts):
        return False
    return len(parts) <= 12 and any(ts[i:i+len(parts)] == parts for i in range(len(ts)))


def accept_tail(suffix, value, unit, question):
    raw = plain(suffix).strip(" .,!\t\n\r")
    if not raw:
        return True
    if RISK.search(raw) or NEG.search(raw):
        return False
    restatement = SAME_FINAL.fullmatch(raw)
    if restatement:
        try:
            return scalar_unit(restatement[1], unit) == value
        except (ValueError, ArithmeticError):
            return False
    pattern = unit_pattern(unit)
    if pattern and re.fullmatch(r"(?:" + pattern + r")(?:\s+(?:left|remaining|in total|altogether|in all))?", raw, re.I):
        return True
    if pattern:
        match = re.fullmatch(r"(?:" + pattern + r")\s+(?:during|in|over|for)\s+([a-zA-Z0-9 -]+)", raw, re.I)
        if match and source_adjunct(match[1], question):
            return True
    if unit == "fraction of remaining whole":
        match = re.fullmatch(r"of\s+([a-zA-Z -]+)", raw, re.I)
        if match and source_adjunct(match[1], question):
            return True
    return False


def extract(text, question, unit):
    boxes = reward_expansion.declarations(text)
    if not boxes or ROLE.search(text) or chr(96)*3 in text:
        return None, "structure"
    if reward_safe.HYPOTHETICAL.search(text) or re.search(r'["“”]|(?m:^\s*>)', text):
        return None, "scope"
    start, end, payload = boxes[-1]
    try:
        values = [scalar_unit(v, unit) for _, _, v in boxes]
    except (ValueError, ArithmeticError):
        return None, "unsupported_scalar_or_unit"
    value = values[-1]
    if not accept_tail(text[end:], value, unit, question):
        return None, "unresolved_tail"
    clause = claim_context(text[:start])
    if len(set(values)) > 1 or reward_safe.CORRECTION.search(text):
        # Only an explicitly superseded previous answer followed by a fresh,
        # unqualified, terminal correction supersedes a contradictory box.
        if len(boxes) != 2:
            return None, "conflicting_boxes"
        correction = plain(text[boxes[-2][1]:start]).strip(" .!\n\r\t")
        if not CORRECTED.fullmatch(correction):
            return None, "unresolved_revision"
        return value, "explicit_correction"
    if not accept_head(clause, question, unit):
        return None, "unbound_box"
    return value, "bound_terminal"


def outcome(text, answer, finish, *, question="", target_unit=""):
    old_category, old_value = reward_safe.outcome(text, answer, finish)
    if old_value is not None or finish not in {"stop", "stop_token", "eos"} or not isinstance(text, str):
        return old_category, old_value
    if not question or not target_unit:
        return old_category, None
    value, channel = extract(text, question, target_unit)
    if value is None:
        return old_category, None
    try:
        gold = reward.scalar(answer)
    except (ValueError, ArithmeticError):
        return "unknown_reference", None
    correct = abs(value-gold) <= reward.TOLERANCE
    return f"recovered_{channel}_{'correct' if correct else 'wrong'}", float(correct)
