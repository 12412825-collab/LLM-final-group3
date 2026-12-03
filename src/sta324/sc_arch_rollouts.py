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
from .sc_question_identity import IDENTITY_VERSION, canonical_question_id, canonical_representatives, split_options


REWARD_VERSION = "strict-terminal-binary-math-v6"
RECOVERED_REWARD_VERSION = "strict-terminal-binary-math-v7"
GUARDED_REWARD_VERSION = "strict-terminal-binary-math-v8"
SUPPORTED_REWARD_VERSIONS = (REWARD_VERSION, RECOVERED_REWARD_VERSION, GUARDED_REWARD_VERSION)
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
_DISPLAY = re.compile(r"\\\[.*?\\\]|\\\(.*?\\\)|\$\$.*?\$\$", re.DOTALL)
_OPTION_AMOUNT = re.compile(r"^(?:option\s+)?([A-H])[.)]\s*(.+)$")
_NAMED_ANSWER = re.compile(r"^(?:(?:therefore|thus|hence|so)[, \t]+)?(?:the[ \t]+)?"
                           r"(?:correct[ \t]+(?:answer|option)|final[ \t]+answer)\s*(?::|=|\bis\b)\s*(.*)$",
                           re.IGNORECASE)
_PROPERTY_ANSWER = re.compile(r"^(?:(?:therefore|thus|hence|so)[, \t]+)?(?:the\s+)?"
                              r"(?P<subject>[^.:=]{1,140}?)(?:\s+(?:is|are|consumes|uses|costs|produces|delivers|generates|draws)|\s*:)\s*:?\s*"
                              r"(?P<amount>.+)$", re.IGNORECASE | re.DOTALL)
_PROPERTY = re.compile(r"\b(probability|chance|payment[s]?|energy|consumption|duration|distance|cost)\b",
                       re.IGNORECASE)
_PROPERTY_KIND = {'chance': 'probability', 'consumption': 'energy', 'payments': 'payment'}
_SCOPE_WORDS = {'a', 'an', 'the', 'of', 'that', 'to', 'for', 'randomly', 'given', 'certain', 'each', 'it'}
_SAMPLE_SPACE = re.compile(r'\b(?:from|in)\s+(?:(?:the|a|this)\s+)?(?:given\s+|following\s+)?'
                           r'(?:set|sample|list)\b', re.IGNORECASE)
_REFUSAL = re.compile(r"^(?:i|we|the assistant)\s+(?:cannot|can not|can't|am unable to|are unable to)\s+"
                      r"(?:determine|calculate|answer|solve|find)\b", re.IGNORECASE)
_UNDERDETERMINED = re.compile(r"^(?:(?:there is\s+)?(?:insufficient|not enough)\s+(?:information|data)\b"
                             r"|(?:there is\s+)?no unique\s+(?:answer|solution|result)\b"
                             r"|(?:the\s+)?(?:problem|question)\s+is\s+underdetermined\b)", re.IGNORECASE)
_META_FOOTER = re.compile(r"^(?:(?:this|the)\s+(?:solution|response|assistant|(?:final\s+)?(?:user-facing\s+)?"
                          r"(?:reply|answer))\s+(?:ensures?|is|has|should|must)\b)"
                          r"(?!.*\d)(?=.*\b(?:written|presented|stated|explained|provided|clear(?:ly)?|boxed)\b).*$",
                          re.IGNORECASE | re.DOTALL)
_UNITS = {"wh": ("energy", 1), "watt-hour": ("energy", 1), "watt-hours": ("energy", 1),
          "kwh": ("energy", 1000), "kilowatt-hour": ("energy", 1000), "kilowatt-hours": ("energy", 1000),
          "w": ("power", 1), "watt": ("power", 1), "watts": ("power", 1),
          "kw": ("power", 1000), "kilowatt": ("power", 1000), "kilowatts": ("power", 1000),
          "second": ("time", 1), "seconds": ("time", 1), "minute": ("time", 60), "minutes": ("time", 60),
          "hour": ("time", 3600), "hours": ("time", 3600), "day": ("time", 86400), "days": ("time", 86400),
          "usd": ("usd", 1), "dollar": ("usd", 1), "dollars": ("usd", 1), "eur": ("eur", 1)}
_UNIT_WORDS = "|".join(re.escape(unit) for unit in sorted(_UNITS, key=len, reverse=True))
_MEASURE = re.compile(rf"(?P<value>.+?)\s*(?P<unit>{_UNIT_WORDS})(?=\b)(?P<suffix>.*)$", re.IGNORECASE)
_TARGET_UNIT = re.compile(rf"\b(?:how\s+many|measured\s+in)\s+({_UNIT_WORDS})\b", re.IGNORECASE)
_ENERGY_WINDOW = re.compile(r"(?:\s+of\s+energy)?(?:\s+(?:in|over)\s+\d+\s+(?:days?|hours?|minutes?))?\s*$",
                            re.IGNORECASE)
_DURATION = re.compile(r"\b(?:for|over|in)\s+([1-9]\d*)\s+(days?|hours?|minutes?|seconds?)\b", re.IGNORECASE)
_CURRENCY_PERIOD = re.compile(r"\s+every\s+(?P<count>[1-9]\d*|[A-Za-z]+)\s+months?$", re.IGNORECASE)
_CADENCE = r'(?:semi[- ]?annual(?:ly)?|quarterly|monthly|annual(?:ly)?|yearly|per year)'
_PERIOD_WORD = re.compile(rf'\b{_CADENCE}\b', re.IGNORECASE)
_SOURCE_CADENCE = re.compile(rf'\b(?:paid|payable|payments?\s+(?:are|is|made))\s+({_CADENCE})\b', re.IGNORECASE)
_REQUEST_CLAUSE = re.compile(r'(?:^|[.!?,;]\s+)((?:what|how much|how many|how far|how long|find|calculate|determine|give)\b[^?]*)(?:\?|$)',
                             re.IGNORECASE)
_CARDINALS = {word: n for n, word in enumerate(("zero", "one", "two", "three", "four", "five", "six", "seven",
                                              "eight", "nine", "ten", "eleven", "twelve"))}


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
    declaration: dict | None = None
    calculation: dict | None = None


@dataclass(frozen=True)
class Statement:
    value: tuple | None
    unit: str | None
    option: str | None
    period_months: int | None
    quantity_window_seconds: int | None
    property: str | None
    subject: str | None
    span: tuple[int, int]
    raw: str

    def evidence(self):
        return {"start": self.span[0], "end": self.span[1], "raw_sha256": text_hash(self.raw),
                "type": self.value[0] if self.value else None, "unit": self.unit,
                "option": self.option, "period_months": self.period_months,
                "quantity_window_seconds": self.quantity_window_seconds, "property": self.property,
                'subject': self.subject}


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


def qualified_value(text):
    clean = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r" \1 ", text.strip().rstrip(".。"))
    clean = re.sub(r"\\[,;!]", " ", clean).replace("**", "").strip()
    clean = _normalized(clean)
    option = _OPTION_AMOUNT.match(clean)
    label = option[1] if option else None
    if option:
        clean = option[2]
    unit, period, window = None, None, None
    timing = _CURRENCY_PERIOD.search(clean)
    if timing:
        amount = timing['count'].lower()
        period = int(amount) if amount.isdecimal() else _CARDINALS.get(amount)
        if not period:
            return None
        clean = clean[:timing.start()]
    currency = re.match(r"^\\?([$€])\s*(.+)$", clean)
    if currency:
        unit = 'usd' if currency[1] == '$' else 'eur'
        clean = currency[2]
    elif measured := _MEASURE.fullmatch(clean):
        candidate_unit = measured['unit'].lower()
        suffix = measured['suffix']
        if not suffix.strip() or _UNITS[candidate_unit][0] == 'energy' and _ENERGY_WINDOW.fullmatch(suffix):
            unit, clean = candidate_unit, measured['value']
            duration = _DURATION.search(suffix)
            if duration:
                window = int(duration[1]) * _UNITS[duration[2].casefold()][1]
    candidate = canonical_answer(clean)
    if candidate is None or (unit is not None or period is not None) and candidate[0] != 'numeric':
        return None
    return candidate, unit, label, period, window


def statement_clauses(text):
    head, separator, final = text.rpartition('</think>')
    offset = len(head) + len(separator)
    protected = [match.span() for match in _DISPLAY.finditer(final)]
    start = 0
    for boundary in _CLAUSE_BOUNDARY.finditer(final):
        left, right = boundary.span()
        if any(begin < left < end for begin, end in protected):
            continue
        if re.search(r'(?:^|\W)[A-H]\.$', final[max(0, left-3):left]) and re.match(r'[-+−$€\\\d]', final[right:]):
            continue
        raw = final[start:left]
        if raw.strip():
            yield offset + start + len(raw) - len(raw.lstrip()), offset + left - len(raw) + len(raw.rstrip()), raw.strip()
        start = right
    raw = final[start:]
    if raw.strip():
        yield offset + start + len(raw) - len(raw.lstrip()), offset + len(final.rstrip()), raw.strip()


def claim_fingerprint(statement):
    if statement.unit is None:
        return statement.value
    family, scale = _UNITS[statement.unit]
    return family, statement.value[1] * scale


def period_months(word):
    normalized_word = re.sub(r'[- ]', '', word.casefold())
    if normalized_word.startswith('semiannual'):
        return 6
    return {'quarterly': 3, 'monthly': 1}.get(normalized_word, 12)


def target_bound_period(row):
    if 'answer_period_months' in row:
        value = row['answer_period_months']
        return value if type(value) is int and value > 0 else None
    stem, _ = split_options(row.get('question', ''))
    request = _REQUEST_CLAUSE.search(' '.join(stem.split()))
    if request is None:
        return None
    target = re.split(r'\b(?:for|given|if|when|on)\b', request[1], maxsplit=1, flags=re.IGNORECASE)[0]
    explicit = {period_months(match[0]) for match in _PERIOD_WORD.finditer(target)}
    if explicit:
        return next(iter(explicit)) if len(explicit) == 1 else None
    if (re.search(r'\b(?:coupon payments?|each payment|per payment|periodic payments?)\b', target, re.I)
            and not re.search(r'\b(?:total|aggregate|principal|yield|rate|lifetime)\b', target, re.I)):
        cadences = {period_months(match[1]) for match in _SOURCE_CADENCE.finditer(stem)}
        return next(iter(cadences)) if len(cadences) == 1 else None
    return None


def scope_tokens(text):
    words = re.findall(r'\b[a-zA-Z0-9_]+\b', text.casefold())
    return tuple(word for word in words if word not in _SCOPE_WORDS)


def contains_scope(phrase, body):
    return bool(phrase) and any(body[start:start + len(phrase)] == phrase for start in range(len(body)))


def qualified_scope(subject):
    if not subject:
        return ()
    prop = _PROPERTY.search(subject)
    if prop:
        tail = subject[prop.end():]
        qualifier = re.match(r'\s+(?:of|that|for|from|between)\s+(.+)', tail, flags=re.IGNORECASE)
        if qualifier is None:
            return ()
        subject = qualifier[1]
    subject = re.sub(r'\s+(?:is|are)\s*[:=\\($\s]*$', '', subject, flags=re.IGNORECASE)
    subject = _SAMPLE_SPACE.split(subject, maxsplit=1)[0]
    return scope_tokens(subject)


def sample_space(subject):
    match = _SAMPLE_SPACE.search(subject or '')
    if match is None:
        return ()
    tail = re.sub(r'\s+(?:is|are)\s*[:=\\($\s]*$', '', subject[match.end():], flags=re.IGNORECASE)
    return tuple(token for token in re.findall(r'[+-]?\d+(?:\.\d+)?|\w+', tail.casefold())
                 if token not in _SCOPE_WORDS)


def property_bound(row, statement, reasoning):
    if statement.property is None:
        return True
    stem, _ = split_options(row.get('question', ''))
    request = _REQUEST_CLAUSE.search(' '.join(stem.split()))
    if request is None:
        return False
    target = request[1]
    target_property = _PROPERTY.search(target)
    target_unit = _TARGET_UNIT.search(target)
    if target_property:
        label = target_property[1].casefold()
        expected = _PROPERTY_KIND.get(label, label)
    elif target_unit:
        expected = _UNITS[target_unit[1].casefold()][0]
    else:
        return False
    actual = _PROPERTY_KIND.get(statement.property, statement.property)
    if actual != expected:
        return False
    scope = qualified_scope(statement.subject)
    target_scope = qualified_scope(target) if target_property else ()
    if actual == 'probability':
        declared_space = sample_space(statement.subject)
        if declared_space and declared_space != sample_space(target):
            return False
        if not target_scope or not scope and not contains_scope(target_scope, scope_tokens(reasoning)):
            return False
        return not scope or scope == target_scope
    if scope and target_scope:
        return contains_scope(scope, target_scope)
    if scope:
        return contains_scope(scope, scope_tokens(stem))
    return not target_scope or contains_scope(target_scope, scope_tokens(reasoning))


def extract_statement(text):
    """Find one terminal claim using only generated text. No question or gold is read here."""
    provisional, reasoning, legacy_error = terminal_answer(text)
    if legacy_error == 'unfinished_thinking':
        return None, reasoning, legacy_error, []
    clauses = list(statement_clauses(text))
    candidates = []
    ambiguous = []
    heading = None
    for index, (start, end, raw) in enumerate(clauses):
        flat = ' '.join(raw.replace('**', '').split())
        kind, declared, prefix, failure = declared_answer(flat)
        prop = None
        subject = None
        declared_period = None
        marker = evaluation._ANSWER.match(flat)
        refusal_text = flat[marker.end():] if marker else flat
        if _REFUSAL.match(refusal_text) or _UNDERDETERMINED.match(refusal_text):
            kind, declared, failure = 'claim', refusal_text, None
        if failure is not None and failure != 'inexact_or_conditional_final':
            if failure == 'conflicting_finals':
                ambiguous.append({'start': start, 'end': end, 'raw_sha256': text_hash(text[start:end])})
            continue
        if kind is None and (named := _NAMED_ANSWER.fullmatch(flat)):
            kind, declared = 'claim', named[1]
        if kind is None and (described := _PROPERTY_ANSWER.fullmatch(flat)):
            aspect = _PROPERTY.search(described['subject'])
            measured = qualified_value(described['amount'])
            if aspect or measured is not None and measured[1] is not None:
                prop = aspect[1].casefold() if aspect else _UNITS[measured[1]][0]
                subject = described['subject']
                kind, declared = 'property', described['amount']
                if prop in {'payment', 'payments'} and measured is not None:
                    periods = {period_months(match[0]) for match in _PERIOD_WORD.finditer(described['subject'])}
                    if len(periods) == 1 and measured[3] is None:
                        declared_period = next(iter(periods))
                    else:
                        declared_period = None
        if kind == 'box' and (aspect := _PROPERTY.search(prefix)):
            prop = aspect[1].casefold()
            subject = prefix
        if kind is None and _REFUSAL.match(flat):
            kind, declared = 'claim', flat
        if (not declared and kind == 'claim' or
                _PROPERTY.search(flat) is not None and re.search(r'\b(?:is|are)\s*:$', flat, re.I)):
            heading_aspect = _PROPERTY.search(flat)
            heading = (start, index, heading_aspect[1].casefold() if heading_aspect else None, flat)
            continue
        if kind is None and heading is not None and heading[1] == index - 1:
            start, _, prop, subject = heading
            kind, declared = 'claim', flat
        if kind is None and index == len(clauses) - 1:
            declared = flat
        typed = qualified_value(declared) if declared else None
        refusal = declared and (_REFUSAL.match(declared) or _UNDERDETERMINED.match(declared))
        if typed is None and not refusal:
            continue
        if failure == 'inexact_or_conditional_final' or _INEXACT_CLAIM.search(declared) and not refusal:
            if index == len(clauses) - 1:
                return None, reasoning, 'inexact_or_conditional_final', [
                    {'start': start, 'end': end, 'raw_sha256': text_hash(text[start:end])}]
            continue
        if refusal:
            statement_kind = 'underdetermined' if _UNDERDETERMINED.match(declared) else 'refusal'
            typed = ((statement_kind, None), None, None, None, None)
        elif declared_period is not None:
            typed = (*typed[:3], declared_period, typed[4])
        candidates.append((index, Statement(*typed, prop, subject, (start, end), text[start:end]), kind, prefix))

    evidence = ambiguous + [item[1].evidence() for item in candidates]
    if legacy_error == 'conflicting_finals' or ambiguous:
        return None, reasoning, 'conflicting_finals', evidence
    if candidates:
        index, current, kind, prefix = candidates[-1]
        tail = clauses[index + 1:]
        if not tail or all(_META_FOOTER.fullmatch(' '.join(raw.replace('**', '').split())) for _, _, raw in tail):
            for _, earlier, previous_kind, _ in candidates[:-1]:
                if earlier.value[0] in {'refusal', 'underdetermined'} or current.value[0] in {'refusal', 'underdetermined'}:
                    if earlier.value != current.value:
                        return None, reasoning, 'conflicting_finals', evidence
                if previous_kind in {'claim', 'box'} and kind in {'claim', 'box'} or (
                    earlier.property is not None and earlier.property == current.property or
                    earlier.unit is not None and current.unit is not None and
                    _UNITS[earlier.unit][0] == _UNITS[current.unit][0]
                ):
                    both_units = earlier.unit is not None and current.unit is not None
                    if (claim_fingerprint(earlier) != claim_fingerprint(current) if both_units
                        else earlier.value != current.value):
                        return None, reasoning, 'conflicting_finals', evidence
            if current.span[0] > 0:
                reasoning = text[:current.span[0]]
            return current, reasoning or prefix, None, evidence
    if provisional is not None and (typed := qualified_value(provisional)):
        start = text.rfind(provisional)
        if start >= 0:
            end = start + len(provisional)
            return Statement(*typed, None, None, (start, end), text[start:end]), reasoning, None, evidence
    return None, reasoning, legacy_error or 'unverifiable_prediction', evidence


def reference_value(row):
    gold = row.get('answer')
    if gold is None or isinstance(gold, str) and not gold.strip():
        return None, None, 'missing_reference'
    if row.get('reference_trusted') is False:
        return None, None, 'unverifiable_reference'
    typed = qualified_value(gold) if isinstance(gold, str) else None
    if typed is None and isinstance(gold, str) and evaluation._BOX.match(_normalized(gold)):
        boxed, value, prefix, failure = terminal_box(_normalized(gold))
        if boxed and not prefix.strip() and failure is None and value:
            typed = qualified_value(value)
    if typed is None:
        return None, None, 'unverifiable_reference'
    expected, unit, _, _, _ = typed
    stem, choices = split_options(row.get('question', ''))
    explicit_unit = row.get('answer_unit')
    if explicit_unit is not None and (not isinstance(explicit_unit, str) or explicit_unit.casefold() not in _UNITS):
        return None, None, 'unverifiable_reference'
    if explicit_unit:
        unit = explicit_unit.casefold()
    elif unit is None and (target := _TARGET_UNIT.search(stem)):
        unit = target[1].casefold()
    elif unit is None and re.search(r'\b(?:payments?|prices?|fare|cost)\b', stem, re.I) and not re.search(r'\bhow many\b', stem, re.I):
        if '$' in stem and '€' not in stem:
            unit = 'usd'
        elif '€' in stem and '$' not in stem:
            unit = 'eur'
    if unit is None and choices:
        types = {qualified_value(choice)[1] if qualified_value(choice) else None for choice in choices.values()}
        if len(types) == 1:
            unit = types.pop()
    return expected, unit, None


def comparison_value(value, unit, implied_unit):
    if value[0] != 'numeric' or (unit or implied_unit) is None:
        return value
    family, scale = _UNITS[unit or implied_unit]
    return family, value[1] * scale


def exact_calculation(left, right):
    def serialize(datum):
        kind, value = datum
        if value is None:
            return [kind, None]
        components = value if isinstance(value, tuple) else (value,)
        return [kind, [[component.numerator, component.denominator] for component in components]]

    return {'candidate': serialize(left), 'reference': serialize(right), 'relation': 'exact_rational_equal'}


def compare_statement(row, statement, reasoning):
    expected, expected_unit, failure = reference_value(row)
    evidence = statement.evidence()
    if failure:
        return Reward(None, failure, declaration=evidence)
    if not property_bound(row, statement, reasoning):
        return Reward(None, 'target_property_unbound', declaration=evidence)
    if statement.option is not None:
        _, choices = split_options(row.get('question', ''))
        option = qualified_value(choices[statement.option]) if statement.option in choices else None
        if option is None:
            return Reward(None, 'unbound_option', declaration=evidence)
        if comparison_value(option[0], option[1], expected_unit) != comparison_value(statement.value, statement.unit, expected_unit):
            return Reward(None, 'conflicting_option_amount', declaration=evidence)
    if statement.value[0] in {'refusal', 'underdetermined'}:
        if expected[0] == 'literal_none' and statement.value[0] == 'refusal':
            return Reward(None, 'capability_refusal_not_unanswerability', declaration=evidence)
        value = int(expected[0] == 'literal_none')
        return Reward(value, 'correct_explicit_underdetermination' if value else 'explicit_task_failure', True,
                      declaration=evidence, calculation={'relation': 'statement_vs_reference_type', 'reference_type': expected[0]})
    if statement.value[0] != expected[0] and 'literal_none' not in {statement.value[0], expected[0]}:
        return Reward(None, 'answer_type_mismatch', declaration=evidence)
    if statement.unit is not None and expected_unit is None:
        return Reward(None, 'reference_unit_or_scope_unknown', declaration=evidence)
    if statement.period_months is not None:
        expected_period = target_bound_period(row)
        if expected_period is None:
            return Reward(None, 'reference_unit_or_scope_unknown', declaration=evidence)
        if statement.period_months != expected_period:
            return Reward(0, 'wrong_payment_period', True, declaration=evidence,
                          calculation={'relation': 'payment_period_months_equal', 'candidate': statement.period_months,
                                       'reference': expected_period})
    if statement.quantity_window_seconds is not None:
        stem, _ = split_options(row.get('question', ''))
        windows = {int(match[1]) * _UNITS[match[2].casefold()][1] for match in _DURATION.finditer(stem)}
        if len(windows) != 1:
            return Reward(None, 'reference_unit_or_scope_unknown', declaration=evidence)
        if statement.quantity_window_seconds not in windows:
            return Reward(0, 'wrong_quantity_time_scope', True, declaration=evidence,
                          calculation={'relation': 'duration_seconds_equal', 'candidate': statement.quantity_window_seconds,
                                       'reference': next(iter(windows))})
    actual = comparison_value(statement.value, statement.unit, expected_unit)
    reference = comparison_value(expected, expected_unit, expected_unit)
    calculation = exact_calculation(actual, reference)
    if actual != reference:
        outcome = 'false_explicit_none' if statement.value[0] == 'literal_none' else (
            'numeric_for_none' if expected[0] == 'literal_none' else 'wrong_unit_dimension' if actual[0] != reference[0] else 'wrong_answer')
        return Reward(0, outcome, True, declaration=evidence, calculation=calculation)
    key = normalized(reasoning)
    outcome = 'correct_literal_none' if expected[0] == 'literal_none' else 'correct'
    return Reward(1, outcome, True, text_hash(key) if any(c.isalnum() for c in key) else None,
                  evidence, calculation)


def _v6_reward(row, record):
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
        statement, reasoning, failure, evidence = extract_statement(text)
        if failure:
            return Reward(None, failure, declaration={'candidates': evidence} if evidence else None)
        return compare_statement(row, statement, reasoning)
    except Exception:
        # A verifier error is missing evidence. It must not be used as a negative.
        return Reward(None, "checker_failed")


def offline_reward(row, record, *, reward_version=REWARD_VERSION):
    if reward_version not in SUPPORTED_REWARD_VERSIONS:
        raise ValueError("unknown offline reward version")
    decision = _v6_reward(row, record)
    if reward_version == REWARD_VERSION:
        return decision
    from .sc_reward_recovery import recovered_reward

    try:
        recovered = recovered_reward(row, record["text"], decision)
        if reward_version == RECOVERED_REWARD_VERSION:
            return recovered
        from .sc_reward_scope import apply_scope_guards

        return apply_scope_guards(row, record, recovered)
    except (ArithmeticError, KeyError, TypeError, ValueError):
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


def reward_category(reward, generation_state='complete'):
    if generation_state != 'complete' or reward.outcome in {'generation_failed', 'checker_failed'}:
        return 'infrastructure_or_verification_exception'
    if reward.outcome == 'truncated':
        return 'truncation'
    if reward.outcome in {'explicit_task_failure', 'false_explicit_none'}:
        return 'explicit_task_failure'
    if reward.value == 0:
        return 'mathematical_error'
    if reward.value == 1:
        return 'mathematically_correct'
    if reward.outcome.startswith('conflicting'):
        return 'disputed_claim'
    if reward.outcome in {'missing_reference', 'unverifiable_reference', 'reference_unit_or_scope_unknown'}:
        return 'reference_unverified'
    return 'parser_unknown'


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


def question_key(row, contract):
    return canonical_question_id(row) if contract.get('question_identity') == IDENTITY_VERSION else row['id']


def collect(rows, store, generate):
    """Generate question-only attempts, resuming from the same immutable ledger."""
    for index in range(1, store.contract["attempts_per_question"] + 1):
        for row in rows:
            key = question_key(row, store.contract)
            status, seed = store.reserve(key, index)
            if status == "budget":
                return
            if status == "existing":
                continue
            try:
                sample = generate(row["question"], store.contract["max_tokens"], seed)
                record = generation_record(sample, store.contract["eos_ids"], store.contract["max_tokens"])
            except Exception:
                store.settle(key, index, None)
                raise
            store.settle(key, index, record)


def attempt_evidence(row, index, seed, charge, state, record, reward, contract, render_missing,
                     reward_version=REWARD_VERSION):
    checkpoint = contract.get("checkpoint", {})
    checkpoint_hash = checkpoint.get("manifest_sha256") or checkpoint.get("files", {}).get("model.safetensors")
    prompt = record["prompt"] if record else None
    prompt_ids = record["prompt_ids"] if record else None
    if record is None and render_missing is not None:
        prompt, prompt_ids = render_missing(row["question"])
    review_status = "pending" if reward.value == 1 and reward.reasoning_key else (
        "isolated" if reward.value is None else "not_eligible")
    return {"question_id": row["id"], "source_doc_id": row.get("source_doc_id"), "cluster_id": row.get("cluster_id"),
            "canonical_question_id": canonical_question_id(row),
            "attempt": index, "checkpoint": checkpoint, "checkpoint_sha256": checkpoint_hash,
            "sampling": {"seed": seed, "master_seed": contract["seed"], "max_tokens": contract["max_tokens"],
                         "temperature": contract["temperature"], "top_p": contract["top_p"],
                         "eos_ids": contract["eos_ids"]},
            "prompt": prompt, "prompt_ids": prompt_ids,
            "prompt_evidence": "raw_record" if record else "reconstructed_plan" if prompt is not None else "unavailable",
            "completion": record["text"] if record else None, "raw_completion": record["raw_text"] if record else None,
            "completion_ids": record["ids"] if record else None,
            "completion_sha256": record["text_sha256"] if record else None,
            "raw_completion_sha256": text_hash(record['raw_text']) if record else None,
            "generation_state": state, "finish_reason": record["finish"] if record else None,
            "prompt_tokens": len(prompt_ids) if prompt_ids is not None else None,
            "completion_tokens": len(record["ids"]) if record else None,
            "total_tokens": len(prompt_ids) + len(record["ids"]) if record else None,
            "charged_completion_tokens": charge,
            "legacy_local_scorer": legacy_assessment(row, record["text"] if record else None),
            "offline_scorer": reward_version, "reward": reward.value, "reward_outcome": reward.outcome,
            'reward_category': reward_category(reward, state),
            "answer_declaration": reward.declaration, "exact_comparison": reward.calculation,
            "review_status": review_status}


def group_accounting(records, attempts_per_question, identity_field):
    """Keep every charged attempt while admitting only complete G-sized groups."""
    grouped = defaultdict(list)
    for row in records:
        grouped[row[identity_field]].append(row)
    results = []
    for key, entries in grouped.items():
        values = [row['reward'] for row in entries]
        scored = {value for value in values if value is not None}
        legacy_ids = {row['question_id'] for row in entries}
        attempt_indexes = [row['attempt'] for row in entries]
        if len(legacy_ids) > 1:
            state = 'alias_exposure_overflow' if len(entries) > attempts_per_question else 'alias_exposure'
        elif len(set(attempt_indexes)) != len(attempt_indexes) or any(type(index) is not int or
                not 1 <= index <= attempts_per_question for index in attempt_indexes):
            state = 'invalid_attempt_sequence'
        elif len(entries) < attempts_per_question:
            state = 'incomplete_attempt_group'
        elif any(row['generation_state'] != 'complete' for row in entries):
            state = 'infrastructure_attempt_unresolved'
        elif None in values:
            state = 'unscorable_group'
        else:
            state = 'complete_mixed' if scored == {0, 1} else 'complete_all_correct' if scored == {1} else 'complete_all_wrong'
        results.append({'identity_sha256': text_hash(key), 'attempts': len(entries),
                        'historical_attempts': [{'question_id_sha256': text_hash(r['question_id']), 'attempt': r['attempt']}
                                                for r in entries],
                        'scored_attempts': sum(value is not None for value in values),
                        'observed_mixed_scored_subset': scored == {0, 1}, 'status': state,
                        'structurally_mixed': state == 'complete_mixed',
                        'prompt_tokens_completed': sum((r.get('prompt_tokens') or 0) for r in entries
                                                       if r['generation_state'] == 'complete'),
                        'completion_tokens_completed': sum((r.get('completion_tokens') or 0) for r in entries),
                        'charged_completion_tokens': sum(r['charged_completion_tokens'] for r in entries),
                        'unscorable_reasons': dict(Counter(r['reward_outcome'] for r in entries if r['reward'] is None))})
    totals = Counter(group['status'] for group in results)
    costs = ('prompt_tokens_completed', 'completion_tokens_completed', 'charged_completion_tokens')
    return {'group_count': len(results), 'groups_with_scored_attempts': sum(r['scored_attempts'] > 0 for r in results),
            'observed_mixed_scored_subsets': sum(r['observed_mixed_scored_subset'] for r in results),
            'fully_scored_groups': sum(totals[key] for key in ('complete_mixed','complete_all_correct','complete_all_wrong')),
            'fully_scored_mixed_groups': totals['complete_mixed'], 'group_status_counts': dict(totals),
            'totals': {field: sum(row[field] for row in results) for field in costs}, 'groups': results}


def audit(rows, store, *, verify_raw=None, on_reward=None, render_missing=None, reward_version=REWARD_VERSION):
    if reward_version not in SUPPORTED_REWARD_VERSIONS:
        raise ValueError("unsupported rollout reward version")
    canonical_representatives(rows, canonical_answer)
    by_id = {question_key(row, store.contract): row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate source IDs")
    outcomes, states, attempts, finishes = Counter(), Counter(), Counter(), Counter()
    math = defaultdict(set)
    unique = defaultdict(set)
    approved_check = {}
    group_records = []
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
                                           store.contract, render_missing, reward_version))
            group_records.append({'question_id': by_id[qid]['id'], 'canonical_question_id': canonical_question_id(by_id[qid]),
                                  'attempt': index,
                                  'reward': None, 'reward_outcome': state, 'generation_state': state,
                                  'charged_completion_tokens': charge})
            continue
        sample = Generated(record["prompt"], record["prompt_ids"], record["ids"], record["text"], record["raw_text"])
        if (record != generation_record(sample, store.contract["eos_ids"], cap)
                or charge != len(record["ids"])):
            raise ValueError("rollout ledger completion does not match the recorded charge")
        if verify_raw is not None and not verify_raw(by_id[qid]["question"], sample):
            raise ValueError("recorded prompt or token decode differs from the verified source and tokenizer")
        total += charge
        finishes[record["finish"]] += 1
        reward = offline_reward(by_id[qid], record, reward_version=reward_version)
        outcomes[reward.outcome] += 1
        key = text_hash(normalized(record["text"]))
        duplicate = key in unique[qid]
        unique[qid].add(key)
        if duplicate:
            outcomes["duplicate_completion"] += 1
        if reward.explicit_final and not duplicate:
            math[qid].add(reward.value)
        if reward.value == 1 and reward.reasoning_key:
            approved_check.setdefault((by_id[qid]['id'], record["text_sha256"]), (record, reward.reasoning_key))
        group_records.append({'question_id': by_id[qid]['id'], 'canonical_question_id': canonical_question_id(by_id[qid]),
                              'attempt': index,
                              'reward': reward.value, 'reward_outcome': reward.outcome, 'generation_state': state,
                              'charged_completion_tokens': charge, 'prompt_tokens': len(record['prompt_ids']),
                              'completion_tokens': len(record['ids'])})
        if on_reward is not None:
            on_reward(attempt_evidence(by_id[qid], index, seed, charge, state, record, reward,
                                       store.contract, render_missing, reward_version))
    if amount > store.contract["token_budget"]:
        raise ValueError("rollout ledger exceeds the authorized token budget")
    group_outcomes = Counter("mixed" if values == {0, 1} else "all_correct" if values == {1} else "all_wrong"
                             for values in math.values())
    legacy_groups = group_accounting(group_records, store.contract['attempts_per_question'], 'question_id')
    canonical_groups = group_accounting(group_records, store.contract['attempts_per_question'], 'canonical_question_id')
    sampler = {key: store.contract[key] for key in ("seed", "attempts_per_question", "max_tokens",
                                                    "temperature", "top_p", "eos_ids")}
    report = {"states": dict(states), "outcomes": dict(outcomes), "pool_rows": len(rows),
              'question_identity': store.contract.get('question_identity', 'legacy-row-id'),
              "questions_attempted": len(attempts), "mixed_math_groups": group_outcomes["mixed"],
              "mixed_math_groups_scope": "unique scored completions, including partially scored groups",
              "fully_scored_groups": canonical_groups['fully_scored_groups'],
              "fully_scored_mixed_groups": canonical_groups['fully_scored_mixed_groups'],
              "legacy_identity_groups": legacy_groups, "canonical_question_groups": canonical_groups,
              "sampling": sampler,
              "math_group_outcomes": dict(group_outcomes), "finish_counts": dict(finishes),
              "no_explicit_math_groups": len(attempts) - len(math),
              "groups_with_explicit_math": len(math), "generated_tokens": total, "charged_tokens": amount,
              "token_budget": store.contract["token_budget"], "attempts": sum(states.values()),
              "max_attempts_one_question": max(attempts.values(), default=0), "optimizer_updates": 0,
              "reward_version": reward_version, "contract_sha256": digest(store.contract)}
    if reward_version in {RECOVERED_REWARD_VERSION, GUARDED_REWARD_VERSION}:
        recovery_path = Path(__file__).with_name("sc_reward_recovery.py")
        report["reward_implementation_sha256"] = hashlib.sha256(recovery_path.read_bytes()).hexdigest()
    if reward_version == GUARDED_REWARD_VERSION:
        scope_path = Path(__file__).with_name("sc_reward_scope.py")
        report["reward_scope_sha256"] = hashlib.sha256(scope_path.read_bytes()).hexdigest()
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
        identity = canonical_question_id(by_id[qid])
        if reason in reasoning[identity] or strategy in strategies[identity] or len(strategies[identity]) >= 2:
            continue
        reasoning[identity].add(reason)
        strategies[identity].add(strategy)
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
