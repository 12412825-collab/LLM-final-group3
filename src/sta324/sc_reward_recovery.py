"""Question-independent terminal extraction and checked quantity comparison for rollout rewards."""

from dataclasses import dataclass
from fractions import Fraction
import re

from . import evaluation
from .sc_arch_rollouts import (Reward, _INEXACT_CLAIM, _NAMED_ANSWER, exact_calculation, exact_scalar,
                               extract_statement, normalized, statement_clauses, text_hash)
from .sc_question_identity import split_options


_SUFFIX_OPTION = re.compile(r'^\s*[-*]?\s*([A-H])[.)]\s+(.+?)\s*$')
_PUNCTUATION = re.compile(r'(?:[\s.$*。!！,，]|\\[)\]])*')
_LEAD = re.compile(r'^(?:(?:therefore|thus|hence|so|finally)[, ]+|rounding to [^,]+,\s*)', re.I)
_APPROX = re.compile(r'^(?:(?:approximately|roughly|about)\b\s*|[≈~]\s*)', re.I)
_PREDICATE = re.compile(
    r'^(?P<subject>[^:=!?]{1,125}?)\s+(?P<verb>is|are|was|were|equals?|(?:will\s+)?travels?'
    r'|(?:will\s+)?covers?|(?:will\s+)?uses?|puts?\s+[^=!:?]{1,55}?\s+on)\s*(?::)?\s+(?P<value>.+)$', re.I,
)
_TEMPORAL_SUFFIX = re.compile(r'(?P<value>.+?)\s+in\s+(?P<window>[0-9][^?!,]*)$', re.I)
_TIME_WINDOW = re.compile(r'\b\d+(?:\.\d+)?\s+(?:seconds?|minutes?|hours?|days?)\b', re.I)
_FINAL_CUE = re.compile(r'\b(?:(?P<scope>final|correct)\s+)?answer\s*(?:is\b|[:=])', re.I)
_NUMBER_WITH_UNIT = re.compile(r'(?P<value>.+?)\s*(?P<unit>[a-z][a-z0-9 /\-^]{0,32}|%|°[cf])$', re.I)
_DECIMAL_COUNTS = {name:value for value,name in enumerate('zero one two three four five six seven eight'.split())}
_ROUNDING = re.compile(
    r'\b(?:round(?:ed|ing)?\s+(?:the\s+(?:answer|result)\s+)?to\s+(?:the\s+)?'
    r'(?:nearest\s+(?P<nearest>integer|whole number|percent|tenth|hundredth|thousandth)'
    r'|(?P<decimal>[0-8]|zero|one|two|three|four|five|six|seven|eight)\s+decimal places?))\b', re.I,
)
_ASK = re.compile(r'\b(?:what|which|how\s+many|how\s+much|how\s+far|how\s+long|find|calculate|determine|give)\b', re.I)
_PROPERTY = {
    'speed': r'\b(?:speed|velocity)\b', 'distance': r'\b(?:distance|length|height|width|how far|travel|covers?)\b',
    'perimeter': r'\bperimeter\b', 'area': r'\barea\b', 'volume': r'\bvolume\b',
    'frequency': r'\bfrequency\b', 'percentage': r'\b(?:percent(?:age)?|percentage points?)\b',
    'time': r'\b(?:duration|how long|time)\b', 'mass': r'\b(?:mass|weight)\b',
    'cost': r'\b(?:price|cost|fare)\b', 'probability': r'\b(?:probability|chance)\b',
    'power': r'\bpower\b', 'energy': r'\benergy\b', 'payment': r'\bpayments?\b',
}
_WORD = re.compile(r'[a-z][a-z0-9]*', re.I)
_SCOPE_FILLER = frozenset(
    'the a an its their your what which how many much far long will would is are was were be do does did of by on '
    'in has have does and it for to from at over after before or this that calculate determine find give given '
    'distance length height width travel traveled travels covers cover time duration seconds second minutes minute '
    'hours hour days day area perimeter volume speed velocity frequency percent percentage decrease increase '
    'meters meter metres metre kilometers kilometer centimetres centimeters hertz square cubic long wide '
    'total amount number uses use puts put stickers each'.split()
)
_ENTITY = re.compile(r'\b(?i:event|point|object|box|jug|tank|container|person|car|option|case)\s+([A-Z0-9])\b')
_PERSON_PRONOUN = re.compile(r'\b(?:he|she|they|him|her|his|their)\b', re.I)
_QUALIFIER = re.compile(r'\b(initial|original|remaining|final|before|after|left|right|total|average|net)\b', re.I)
_EXPRESSION = re.compile(r'[\d\s.,()+\-*/^%×÷−]+')


def _unit_aliases():
    entries = (
        ('length', 1, 'm|meter|metre'), ('length', 1000, 'km|kilometer|kilometre'),
        ('length', Fraction(1,100), 'cm|centimeter|centimetre'),
        ('length', Fraction(1,1000), 'mm|millimeter|millimetre'),
        ('length', Fraction('0.3048'), 'ft|foot|feet'), ('length', Fraction('0.0254'), 'in|inch|inches'),
        ('length', Fraction('1609.344'), 'mi|mile'),
        ('time', 1, 's|sec|second'), ('time', 60, 'min|minute'),
        ('time', 3600, 'h|hr|hour'), ('time', 86400, 'day'),
        ('mass', 1, 'kg|kilogram'), ('mass', Fraction(1,1000), 'g|gram'),
        ('frequency', 1, 'hz|hertz'), ('frequency', 1000, 'khz|kilohertz'),
        ('speed', 1, 'm/s|m/sec|meter per second|meters per second|metre per second|metres per second'),
        ('speed', Fraction(5,18), 'km/h|km/hr|kmph|kilometer per hour|kilometers per hour'),
        ('speed', Fraction('0.44704'), 'mph|mile per hour|miles per hour'),
        ('area', 1, 'm^2|m2|sq m|square meter|square metre'),
        ('area', Fraction(1,10000), 'cm^2|cm2|sq cm|square centimeter|square centimetre'),
        ('area', Fraction('0.09290304'), 'ft^2|ft2|sq ft|square foot|square feet'),
        ('volume', 1, 'l|liter|litre'), ('volume', Fraction(1,1000), 'ml|milliliter|millilitre'),
        ('energy', 1, 'wh|watt-hour'), ('energy', 1000, 'kwh|kilowatt-hour'),
        ('power', 1, 'w|watt'), ('power', 1000, 'kw|kilowatt'),
        ('usd', 1, 'usd|dollar'), ('usd', Fraction(1,100), 'cent'),
        ('eur', 1, 'eur|euro'), ('percent', Fraction(1,100), '%|percent|per cent'),
    )
    aliases = {}
    for dimension, scale, names in entries:
        for name in names.split('|'):
            aliases[name] = dimension, Fraction(scale)
            if len(name) > 3 and not name.endswith('s') and ' per ' not in name and name.replace(' ','').isalpha():
                aliases[name + 's'] = dimension, Fraction(scale)
    return aliases


_UNITS = _unit_aliases()


@dataclass(frozen=True)
class Quantity:
    number: Fraction
    unit: str | None
    dimension: str | None
    scale: Fraction

    def comparable(self, fallback=None):
        unit = self if self.unit is not None else fallback or self
        return unit.dimension or 'numeric', self.number * unit.scale


@dataclass(frozen=True)
class Claim:
    quantity: Quantity
    subject: str
    form: str
    approximate: bool
    option: str | None
    window: Quantity | None
    expression: str | None
    start: int
    end: int

    def evidence(self, text):
        return {'start': self.start, 'end': self.end, 'raw_sha256': text_hash(text[self.start:self.end]),
                'type': 'numeric', 'unit': self.quantity.unit, 'dimension': self.quantity.dimension,
                'option': self.option, 'subject': self.subject or None, 'form': self.form,
                'approximate': self.approximate}


def quantity(text, *, allow_count=True):
    value = text.strip().rstrip('.。').replace('²','^2').replace('³','^3')
    value = re.sub(r'\\(?:text|mathrm)\{([^{}]*)\}', r' \1 ', value)
    value = re.sub(r'\\[,;!]|\\[()[\]]', ' ', value).replace('**','').strip(' $\t')
    value = ' '.join(value.split())
    if value.startswith(('\\$', '$', '€')):
        unit = 'eur' if value.startswith('€') else 'usd'
        number = exact_scalar(value.lstrip('\\$€ '))
        if number is not None:
            return Quantity(number, unit, unit, Fraction(1))
    match = _NUMBER_WITH_UNIT.fullmatch(value)
    if match:
        unit = re.sub(r'\s*/\s*', '/', match['unit'].casefold()).strip()
        number = exact_scalar(match['value'].rstrip('\\ '))
        if number is not None and unit in _UNITS:
            dimension, scale = _UNITS[unit]
            return Quantity(number, unit, dimension, scale)
        if number is not None and allow_count and re.fullmatch(r'[a-z]{3,24}', unit):
            dimension = 'count:' + unit.removesuffix('s')
            return Quantity(number, unit, dimension, Fraction(1))
    number = exact_scalar(value)
    return Quantity(number, None, None, Fraction(1)) if number is not None else None


def boxes(text):
    found = []
    for opening in evaluation._BOX.finditer(text):
        if (opening.start() - len(text[:opening.start()].rstrip('\\'))) % 2:
            continue
        depth = 1
        for token in evaluation._BRACE.finditer(text, opening.end()):
            if token[0] == '{':
                depth += 1
            elif token[0] == '}':
                depth -= 1
            if depth == 0:
                found.append((opening.start(), token.end(), text[opening.end():token.start()]))
                break
        else:
            return None
    return found


def predicate(text):
    clean = _LEAD.sub('', text, count=1).strip()
    if match := _PREDICATE.fullmatch(clean):
        verb = match['verb'].casefold()
        subject = match['subject']
        if any(word in verb for word in ('travel','cover')):
            subject = 'distance ' + subject
        return subject, match['value']
    return '', clean


def extract_clause(raw, start, end):
    flat = ' '.join(raw.replace('**','').split())
    boxed = boxes(flat)
    if boxed is None or len(boxed) > 1:
        return None
    marker = evaluation._ANSWER.match(flat) or _NAMED_ANSWER.fullmatch(flat)
    option = None
    expression = None
    window = None
    subject, value, form = '', flat, 'bare'
    prefix = ''
    if boxed:
        left, right, value = boxed[0]
        prefix, suffix = flat[:left], flat[right:]
        if not _PUNCTUATION.fullmatch(suffix):
            clean_suffix = re.sub(r'\\[)\]]|[$*]', ' ', suffix).strip()
            value = value + ' ' + clean_suffix
        subject, _ = predicate(prefix.rstrip(' :\\($') + ' 0')
        if re.search(r'[A-Za-z]', prefix) and not subject:
            prefix_marker = _LEAD.sub('', prefix.strip(), count=1)
            if not re.fullmatch(r'(?:the\s+)?(?:(?:final|correct)\s+)?answer\s*(?:is)?\s*[:=]?\s*(?:\\[([])?',
                                prefix_marker,re.I):
                return None
        form = 'box'
    elif marker:
        value = marker[1] if marker.re is _NAMED_ANSWER else flat[marker.end():]
        form = 'explicit'
    elif opt := _SUFFIX_OPTION.fullmatch(flat):
        option, value, form = opt[1], opt[2], 'option'
    else:
        subject, value = predicate(flat)
        if subject:
            form = 'prose'
    if subject and (scoped := _TEMPORAL_SUFFIX.fullmatch(value)):
        candidate = quantity(scoped['window'], allow_count=False)
        if candidate is not None and candidate.dimension == 'time':
            value, window = scoped['value'], candidate
    if '=' in value and form in {'bare', 'prose'}:
        pieces = [piece.strip() for piece in value.split('=')]
        if form == 'bare' and not all(_EXPRESSION.fullmatch(piece) for piece in pieces[:-1]):
            return None
        expression, value = pieces[0], pieces[-1]
        if form == 'bare':
            form = 'equation'
    if form == 'prose' and subject.casefold() in {'it','this','that','which'}:
        return None
    sniff = prefix + ' ' + value
    approx = _APPROX.match(value.strip())
    if _INEXACT_CLAIM.search(sniff) and approx is None:
        return None
    if approx:
        value = value.strip()[approx.end():]
    parsed = quantity(value)
    if parsed is None:
        return None
    return Claim(parsed, subject, form, bool(approx), option, window, expression, start, end)


def extract_claim(text):
    """Inspect only the completion. Return the terminal claim and older explicit declarations."""
    clauses = list(statement_clauses(text))
    if not clauses:
        return None, ()
    last_start, last_end, last = clauses[-1]
    terminal = extract_clause(last, last_start, last_end)
    if terminal is None:
        return None, ()
    earlier = tuple(candidate for start,end,clause in clauses[:-1]
                    if (candidate := extract_clause(clause,start,end)) is not None)
    return terminal, earlier


def split_choices(question):
    stem, choices = split_options(question)
    if choices:
        return stem, choices
    lines = question.splitlines()
    first = next((index for index,line in enumerate(lines) if (match := _SUFFIX_OPTION.fullmatch(line))
                  and match[1] == 'A'), len(lines))
    if first == len(lines) or not '\n'.join(lines[:first]).strip().endswith('?'):
        return question, {}
    found = [_SUFFIX_OPTION.fullmatch(line) for line in lines[first:] if line.strip()]
    if len(found) < 2 or any(match is None for match in found):
        return question, {}
    if ''.join(match[1] for match in found) != 'ABCDEFGH'[:len(found)]:
        return question, {}
    return '\n'.join(lines[:first]).strip(), {match[1]: match[2] for match in found}


def goal_clause(stem):
    for chunk in reversed(re.split(r'(?<=[.?!])\s+|\n+', stem)):
        if match := _ASK.search(chunk):
            return re.split(r'\b(?:given|provided that|assuming that)\b',chunk[match.start():],maxsplit=1,flags=re.I)[0]
    return ''


def aspects(text):
    return {kind for kind, pattern in _PROPERTY.items() if re.search(pattern, text, re.I)}


def scope_bound(claim, goal, stem):
    if claim.form in {'explicit','option','bare'} or claim.form == 'box' and not claim.subject:
        return True
    if claim.form == 'equation':
        target = re.search(r'\b(?:what is|calculate|evaluate|compute|find)\s+(?:the\s+value\s+of\s+)?'
                           r'([0-9][0-9\s.,()+\-*/^%×÷−]+)[?!.]?\s*$', goal, re.I)
        normalize_expression = lambda text: re.sub(r'\s+', '',text).rstrip('.!?').translate(str.maketrans('×÷−','*/-'))
        return bool(target and normalize_expression(target[1]) == normalize_expression(claim.expression))
    measured = claim.quantity.dimension or ''
    actual, requested = aspects(claim.subject), aspects(goal)
    if claim.quantity.unit and re.search(rf'\b(?:how many|measured in)\s+{re.escape(claim.quantity.unit)}\b',goal,re.I):
        requested.add({'length':'distance','percent':'percentage'}.get(measured,measured))
    if claim.form == 'box' and claim.subject.casefold() in {'the answer','final answer','the final answer','answer'}:
        return True
    if measured.startswith('count:'):
        target = re.search(r'\bhow many\s+([a-z]+)', goal, re.I)
        if not target or target[1].casefold().removesuffix('s') != measured[6:]:
            return False
    elif not (actual & requested):
        return False
    if actual & {'probability','payment'}:
        # These have a more specific event/period contract in the established verifier.
        return False
    entities = set(_ENTITY.findall(claim.subject))
    required_entities = set(_ENTITY.findall(goal))
    if entities != required_entities and (entities or required_entities):
        return False
    expressed = set(_WORD.findall(claim.subject.casefold())) - _SCOPE_FILLER
    required = set(_WORD.findall(goal.casefold())) - _SCOPE_FILLER
    available = set(_WORD.findall(stem.casefold()))
    if expressed - available:
        return False
    if required and expressed and not required & expressed:
        names = {item.casefold() for item in re.findall(r'\b[A-Z][a-z]{2,}\b',stem)
                 if item.casefold() not in _SCOPE_FILLER and not _PERSON_PRONOUN.fullmatch(item)}
        if not (_PERSON_PRONOUN.search(goal) and len(names) == 1 and names <= expressed):
            return False
    modifiers = {item.casefold() for item in _QUALIFIER.findall(claim.subject)}
    qualifiers = {item.casefold() for item in _QUALIFIER.findall(goal)}
    return not modifiers.difference(qualifiers | {'total'})


def explicit_windows(text):
    return {quantity(match[0], allow_count=False).comparable() for match in _TIME_WINDOW.finditer(text)}


def rounding_quantum(stem, unit):
    rules = set()
    for match in _ROUNDING.finditer(stem):
        word = (match['nearest'] or match['decimal']).casefold()
        rules.add(int(word) if word.isdecimal() else _DECIMAL_COUNTS.get(word,word))
    if len(rules) != 1:
        return None
    rule = rules.pop()
    if rule == 'percent':
        return Fraction(1,100) if unit.dimension == 'percent' else None
    if type(rule) is int:
        return unit.scale / 10**rule
    div = {'integer':1,'whole number':1,'tenth':10,'hundredth':100,'thousandth':1000}
    return unit.scale / div[rule]


def exact_round(value, quantum):
    magnitude = abs(value / quantum)
    whole = (2*magnitude.numerator+magnitude.denominator) // (2*magnitude.denominator)
    return quantum * whole * (-1 if value < 0 else 1)


def source_reference(row):
    if row.get('reference_trusted') is False or not isinstance(row.get('answer'), str):
        return None
    expected = quantity(row['answer'])
    label = row.get('answer_unit')
    if expected is not None and isinstance(label, str):
        declared = quantity(f'{expected.number} {label}')
        if declared is None or declared.unit is None:
            return None
        if expected.unit is not None and (expected.dimension, expected.scale) != (declared.dimension, declared.scale):
            return None
        return declared
    if label is not None:
        return None
    return expected


def has_conflict(terminal, earlier, expected):
    for claim in earlier:
        explicit = claim.form in {'box','explicit','option'}
        same_scope = claim.form == terminal.form == 'prose' and normalized(claim.subject) == normalized(terminal.subject)
        numerically_same = claim.quantity.comparable(expected) == terminal.quantity.comparable(expected)
        if explicit and not numerically_same or same_scope and not numerically_same:
            return True
        if claim.option is not None and terminal.option is not None and claim.option != terminal.option:
            return True
    return False


def recovered_reward(row, text, previous):
    # Preserve infrastructure, stop, explicit refusal, and semantic decisions already established by v6.
    if previous.value is not None or previous.outcome not in {
        'missing_explicit_final', 'unverifiable_prediction', 'inexact_or_conditional_final',
        'unverifiable_previous_final', 'trailing_text_after_box', 'conflicting_finals',
        'reference_unit_or_scope_unknown', 'target_property_unbound', 'unverifiable_reference',
    }:
        return previous
    if previous.outcome == 'unverifiable_reference':
        statement, _, failure, _ = extract_statement(text)
        if failure is None and statement is not None and statement.value[0] in {'refusal','underdetermined','literal_none'}:
            if source_reference(row) is None:
                return previous
            outcome = 'false_explicit_none' if statement.value[0] == 'literal_none' else 'explicit_task_failure'
            return Reward(0,outcome,True,declaration=statement.evidence(),
                          calculation={'relation':'statement_vs_reference_type','reference_type':'numeric'})
    claim, earlier = extract_claim(text)
    if claim is None:
        return previous
    evidence = claim.evidence(text)
    if previous.outcome == 'conflicting_finals':
        # Semantic intermediates may resemble v6 finals. An isolated real ambiguity remains unresolved.
        original = (previous.declaration or {}).get('candidates', [])
        cues = list(_FINAL_CUE.finditer(text))
        if (claim.form != 'box' or claim.subject or len(original) != 1 or original[0].get('type') != 'numeric'
                or len(cues) != 1 or (cues[0]['scope'] or '').casefold() != 'final'
                or not re.search(r'\bfinal answer\s*(?:is|:)\s*:?\s*\\(?:boxed|fbox)', text, re.I)):
            return previous
    if (box_list := boxes(text)) is None or len(box_list) > 1:
        return previous
    expected = source_reference(row)
    if expected is None:
        return previous
    stem, choices = split_choices(row['question'])
    goal = goal_clause(stem)
    if has_conflict(claim, earlier, expected):
        return Reward(None, 'conflicting_finals', declaration={'candidates': [item.evidence(text) for item in (*earlier,claim)]})
    if not scope_bound(claim, goal, stem):
        return Reward(None, 'target_property_unbound', declaration=evidence)
    expressed_windows = explicit_windows(claim.subject)
    if claim.window is not None:
        expressed_windows.add(claim.window.comparable())
    if expressed_windows and (len(expressed_windows) != 1 or explicit_windows(goal) != expressed_windows):
        return Reward(None, 'reference_unit_or_scope_unknown', declaration=evidence)
    if claim.quantity.unit is not None and expected.unit is None:
        # A bare released reference may be expressed in the unit explicitly requested by the question.
        needle = re.escape(claim.quantity.unit)
        explicit = re.search(rf'\b(?:in|how many)\s+{needle}\b', goal,re.I)
        if explicit is None:
            return Reward(None, 'reference_unit_or_scope_unknown', declaration=evidence)
        expected = Quantity(expected.number,claim.quantity.unit,claim.quantity.dimension,claim.quantity.scale)
    left, right = claim.quantity.comparable(expected), expected.comparable()
    if claim.option:
        option = quantity(choices.get(claim.option,''))
        if option is None:
            return Reward(None, 'unbound_option', declaration=evidence)
        if option.comparable(expected) != left:
            return Reward(None, 'conflicting_option_amount', declaration=evidence)
    quantum = rounding_quantum(stem,expected)
    if claim.approximate and quantum is None:
        return Reward(None,'inexact_or_conditional_final', declaration=evidence)
    calculation = exact_calculation(left,right)
    if quantum is not None and left[0] == right[0]:
        right = right[0], exact_round(right[1], quantum)
        calculation.update(relation='explicit_rounding', quantum=str(quantum), rounded_reference=str(right[1]))
    correct = left == right
    outcome = 'correct' if correct else 'wrong_unit_dimension' if left[0] != right[0] else 'wrong_answer'
    reasoning = normalized(text[:claim.start])
    key = text_hash(reasoning) if correct and any(character.isalnum() for character in reasoning) else None
    return Reward(int(correct),outcome,True,key,evidence,calculation)
