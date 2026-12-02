"""Bind independent v2 math to source answer and worked proof evidence.

Source answer selection deliberately has no access to the computed answer. It
consumes the requested unit and the projected section roles, then preserves any
conflicting source values. Proof support is a separate, bounded numeric lane.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import json
import re

from .verifiers import make_span, source_hash


VERSION = "sta324-source-ir-review-v2"
INTEGER = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
PLAIN = rf"[+\-−]?{INTEGER}(?:\.\d+)?(?:/\d+)?"
LATEX = r"[+\-−]?\\(?:d?frac|tfrac)\s*\{[+\-−]?\d+\}\s*\{[1-9]\d*\}"
NUMBER = rf"(?:{LATEX}|{PLAIN})"
MIXED = rf"(?:[+\-−]?{INTEGER}\s+(?:{LATEX}|\d+\s*/\s*[1-9]\d*))"
ANSWER_LABEL = re.compile(r"^\s*(?:(?:the\s+)?(?:correct\s+|final\s+)?answer\s*(?:is\b|[:=])\s*)", re.I)
TAIL_MARKER = re.compile(r"(?im)^\s*(?:(?:best responses?|view solution|explanation|comments?|recommended videos?|related topics?|you might also like)\s*:|(?:question|problem)\s*(?:\d+[. :]|:)|[-_]{3,}\s*$)")
ATOMIC_EQUATION = re.compile(r"\\\[(.*?)\\\]|\\\((.*?)\\\)|\$\$(.*?)\$\$|(?<!\$)\$([^$\n]+)\$(?!\$)", re.S)
CONCLUSION = re.compile(r"(?i)\b(?:therefore|thus|hence|finally|in total|altogether|in conclusion|correct option|correct answer|final answer)\b")
VALUE_BOUNDARY = r"(?<![.\w])(?P<value>" + rf"(?:{MIXED}|{NUMBER})" + r")(?![.\w/])"
EXPLICIT_OPTION = re.compile(r"(?im)(?:^|\n|(?<=\s{2}))(?:\s*[-*]\s*)?\s*(?:\(([a-e1-5])\)|([a-e1-5])[.)])\s*(.+?)(?=\s{2,}(?:\([a-e1-5]\)|[a-e1-5][.)])\s|\n|$)")
OPTION_ANSWER = re.compile(r"(?i)^(?:option|choice)\s+\(?([a-e1-5])\)?(?:\s*[:.]?\s*\((.+)\)|\s*[.:]?\s*(.+))?$|^\(([a-e1-5])\)(?:\s*(.+))?$|^([A-E])(?:[.):]\s*(.+)|[.]?)$")
UNIT_ALIASES = {
    "": ("",), "1": ("",), "unitless": ("",), "dimensionless": ("",), "count": ("",),
    "fraction": ("",), "probability": ("",), "ratio": ("",),
    "%": ("%", "percent", "per cent", "percentage point", "percentage points"),
    "percent": ("%", "percent", "per cent"),
    "dollars": ("$", "usd", "dollar", "dollars"), "usd": ("$", "usd", "dollar", "dollars"),
    "rupees": ("inr", "rupee", "rupees", "rs", "₹"), "dollars per share": ("usd per share", "dollar per share", "dollars per share"),
    "km/h": ("km/h", "km/hr", "kph", "kilometers per hour", "kilometres per hour"),
    "mph": ("mph", "mi/h", "miles per hour"), "m/s": ("m/s", "meter per second", "metre per second", "meters per second", "metres per second"),
    "ft": ("ft", "foot", "feet"), "in": ("in", "inch", "inches"),
    "cm": ("cm", "centimeters", "centimetres", "centimeter", "centimetre"),
    "m": ("m", "meter", "meters", "metre", "metres"),
    "km": ("km", "kilometer", "kilometers", "kilometre", "kilometres"),
    "mi": ("mi", "mile", "miles"),
    "s": ("s", "sec", "secs", "second", "seconds"),
    "min": ("min", "mins", "minute", "minutes"),
    "h": ("h", "hr", "hrs", "hour", "hours"),
    "kg": ("kg", "kilogram", "kilograms"), "g": ("g", "gram", "grams"),
    "l": ("l", "litre", "litres", "liter", "liters"),
    "m2": ("m2", "m^2", "square meter", "square meters", "square metres"),
    "ft2": ("ft2", "ft^2", "sq ft", "square foot", "square feet"),
}
UNIT_SUFFIX = re.compile(r"^[\sA-Za-z%$°/²³^0-9.-]{0,80}$")
TARGET_WORDS = re.compile(r"[a-z]{3,}")
COMMON = frozenset("the and are was were which how many much what amount value compute evaluate calculate using find solve of that this with for does did will would after before each same following total answer original required should show determine number long from then not one can have there could when has had above where they him her his you their".split())
PLAIN_MATH = re.compile(r"^[\d.+*/()^% -]+$")


def project(source, spans):
    """Replay original Unicode offsets, text and optional UTF-8 byte receipts."""
    outputs = []
    for given in spans:
        value = make_span(source, given['start'], given['end'])
        if given.get('sha256') != value['sha256'] or given.get('text', value['text']) != value['text']:
            raise ValueError('source span text or hash disagrees')
        for field, offset in (('byte_start', given['start']), ('byte_end', given['end'])):
            if field in given and given[field] != len(source[:offset].encode('utf-8')):
                raise ValueError('source span byte offset disagrees')
        outputs.append(value)
    return {'text': '\n\n'.join(item['text'] for item in outputs), 'spans': outputs,
            'projection': 'verbatim_source_segments_joined_by_blank_lines'}


def absolute_binding(source, question, relative):
    """Map a question-only range over the two-newline projection to source offsets."""
    left, right = relative['start'], relative['end']
    if not 0 <= left < right <= len(question['text']) or question['text'][left:right] != relative['text']:
        raise ValueError('model emitted an invalid question interval')
    blocks, position = [], 0
    for span in question['spans']:
        length = span['end'] - span['start']
        a, b = max(left, position), min(right, position + length)
        if a < b:
            blocks.append(make_span(source, span['start'] + a - position, span['start'] + b - position))
        position += length + 2
    if '\n\n'.join(item['text'] for item in blocks).strip() != relative['text'].strip():
        raise ValueError('model condition did not map exactly onto source text')
    return blocks


def plain(text):
    text = text.replace('−', '-').replace('²', '^2').replace('³', '^3')
    text = re.sub(r"\\(?:d?frac|tfrac)\s*\{([+\-]?\d+)\}\s*\{([1-9]\d*)\}", r"\1/\2", text)
    text = re.sub(r"\\(?:text|mathrm|mathbf)\s*\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\(?:left|right|quad|qquad)\b|\\[,;!()\[\]]|[{}*](?=\s*$)", '', text)
    return text.replace(r'\%', '%').replace(r'\$', '$').replace('\\times', '*').replace('\\cdot', '*').replace('\\div', '/').replace('×', '*').replace('÷', '/')


def clean_unit(unit):
    unit = ' '.join(plain(str(unit or '')).lower().split()).strip(' .,;:')
    unit = re.sub(r"\s*\^\s*([23])\s*$", r"\1", unit)
    unit = re.sub(r"\s*/\s*", '/', unit)
    return unit


def unit_options(expected):
    if isinstance(expected, dict):
        expected = expected.get('name') or expected.get('symbol') or expected.get('unit')
    key = clean_unit(expected)
    for unit, names in UNIT_ALIASES.items():
        if key == unit or key in names:
            return {clean_unit(item) for item in (unit, *names)}
    singular = key[:-1] if key.endswith('s') and len(key) > 3 else key
    return {key, singular, singular + 's'}


def strip_presentation(text):
    text = re.sub(r"\*{1,3}", '', text.strip()).strip()
    text = re.sub(r"^(?:[-–•]\s+)", '', text)
    text = ANSWER_LABEL.sub('', text)
    return re.sub(r"^[\t $]+|[\t $.]+$", '', plain(text)).strip()


def scalar(text, expected, *, allow_bare=False):
    """Parse an entire short answer, never a number mined from arbitrary prose."""
    body = strip_presentation(text)
    currency = not text.strip().endswith('$') and re.match(r"^\$\s*[+-]?\d", text.lstrip()) is not None
    prefix_unit = re.match(r"(?i)^(rs\.?|inr|₹|usd)\s*(?=[+-]?\d)", body)
    if prefix_unit:
        body = body[prefix_unit.end():]
    if not body or (len(body) > 96):
        return None
    match = re.fullmatch(rf"(?P<value>{MIXED}|{PLAIN})\s*(?P<unit>.*)", body)
    if not match or not UNIT_SUFFIX.fullmatch(match['unit']):
        return None
    literal = match['value'].replace(',', '')
    mixed = re.fullmatch(r"([+-]?\d+)\s+(\d+)\s*/\s*([1-9]\d*)", literal)
    if mixed:
        value = (-1 if mixed[1].startswith('-') else 1)*(abs(int(mixed[1]))+Fraction(int(mixed[2]),int(mixed[3])))
    else:
        value = Fraction(literal)
    units = unit_options(expected)
    unit = clean_unit(match['unit'])
    if currency:
        unit = 'dollars '+unit if unit else '$'
    if prefix_unit and not unit:
        unit = clean_unit(prefix_unit[1])
    if unit == '%' and ('probability' in units or 'fraction' in units):
        return str(value / 100), unit
    if unit not in units and not (allow_bare and not unit):
        return None
    return str(value), unit


def option_table(question, expected):
    parsed = {}
    for match in EXPLICIT_OPTION.finditer(question):
        label = (match[1] or match[2]).lower()
        try:
            value = scalar(match[3], expected, allow_bare=True)
        except (ValueError, ZeroDivisionError):
            value = None
        if label in parsed:
            return {}
        parsed[label] = value
    return parsed if len(parsed) >= 2 else {}


def explicit_answer(text, expected, options):
    stripped = strip_presentation(text)
    match = OPTION_ANSWER.fullmatch(stripped)
    if match:
        a, parenthetical, tail, b, parenthesized_tail, c, marker_tail = match.groups()
        choice = (a or b or c).lower()
        written = parenthetical or tail or parenthesized_tail or marker_tail
        selected = options.get(choice)
        if written:
            direct = scalar(written, expected, allow_bare=True)
            if direct is not None and (selected is None or selected[0] == direct[0]):
                return direct
            return None
        return selected
    return scalar(text, expected, allow_bare=True)


def target_words(model):
    target = model.get('target_span', {}).get('text', '').lower()
    return set(TARGET_WORDS.findall(target)) - COMMON


def sentence_value(line, expected, words, signed_percentage=False):
    """Accept only a conclusion with a structurally final numeric quantity."""
    stripped = line.strip()
    ends = list(re.finditer(VALUE_BOUNDARY, stripped))
    if not ends:
        return None
    value = ends[-1]
    prefix, suffix = stripped[:value.start()], stripped[value.end():]
    prefix_words = set(TARGET_WORDS.findall(prefix.lower()))
    if not (CONCLUSION.search(prefix) or words.intersection(prefix_words) or re.match(r"(?i)^(?:answer|final result)\b", prefix)):
        return None
    if prefix and not re.search(r"(?i)\b(?:is|are|be|by|of|to|rest|takes?|travels?|needed|requires?|remaining|equals?|reaches?|costs?|place|there)\b|=|≈", prefix):
        return None
    # Context after the result is admitted only as a unit or a nonnumeric modifier.
    tail = plain(suffix).strip(' .$*')
    if re.match(r"(?i)^(?:of the|of water\b|of paint\b|is required\b|are needed\b)", tail):
        tail = ''
    else:
        tail = re.split(r"\s+(?:of|long|wide|high|deep|away|per day in total|in total|altogether|to complete|to finish|to the|from each|in the|which corresponds|which is)\b", tail, maxsplit=1, flags=re.I)[0]
        tail = re.sub(r"(?i)\s+(?:of\s+water\s+evaporated|evaporated|are needed|is required|were used|were needed|remaining|remained|long|wide|high)\s*$", '', tail)
    money_marker = re.search(r"(?i)(\$|rs\.?|inr|₹|usd)\s*$", prefix)
    source_quantity = (money_marker[1] if money_marker else '') + value['value'] + ((' ' + tail) if tail else '')
    quantity = scalar(source_quantity, expected, allow_bare=bool(words.intersection(prefix_words)))
    if quantity is None:
        return None
    if signed_percentage and clean_unit(quantity[1]) in {'%', 'percent'} and re.search(r"(?i)\b(?:decrease|deficit|loss)\b", stripped):
        quantity = (str(-abs(Fraction(quantity[0]))), quantity[1])
    return quantity


def terminal_equation_value(fragment, expected):
    """Last displayed numeric equality or arrow carrying the requested unit."""
    stripped = fragment.strip()
    match = re.search(r"(?is)(?:=|≈|\\approx\b)\s*(.*)$", stripped)
    if not match:
        return None
    suffix = re.split(r"=|≈|\\approx\b", match[1])[-1]
    # A bare RHS could be the last intermediate, e.g. time rather than distance.
    result = scalar(suffix, expected, allow_bare=False)
    return result if result is not None and result[1] else None


def _line_parts(source, spans):
    found = {}
    for item in spans:
        text = item['text']
        marker = TAIL_MARKER.search(text)
        if marker and marker.start() > 0:
            text = text[:marker.start()]
        for match in re.finditer(r"[^\n]+", text):
            line = match[0].strip()
            if 0 < len(line) <= 480:
                start = item['start'] + match.start() + (len(match[0]) - len(match[0].lstrip()))
                span = make_span(source, start, start + len(line))
                found[(span['start'], span['end'])] = span
    return sorted(found.values(), key=lambda span: span['start'])


def paired_values(text, units):
    cleaned = strip_presentation(text)
    if marker := OPTION_ANSWER.fullmatch(cleaned):
        cleaned = next((marker[index] for index in (2,3,5,7) if marker[index]), '')
    parts = re.split(r'\s*[:;]\s*|\s*,\s+(?=[^\n]+$)', cleaned)
    if len(parts)!=2:
        return None
    results = [scalar(part,unit,allow_bare=True) for part,unit in zip(parts,units)]
    return ','.join(result[0] for result in results) if all(result is not None for result in results) else None


def paired_reference(source, projection, model):
    units = model['output_units']
    if len(units)!=2:
        return {'status':'ORDERED_TARGET_SOURCE_NORMALIZER_OUTSIDE_SUPPORT','matches':[]}
    fields = ('answer_spans','inline_answer_spans','answer_section_spans','solution_spans')
    matches = []
    if model['family']=='group_fraction_of_total':
        target = model['target_span']['text']
        groups = re.search(r'(?i)fraction .*?\bare ([a-z]+),?\s+and what fraction are ([a-z]+)',target)
        if groups:
            lines = _line_parts(source,[span for key in fields for span in projection[key]])
            operands = []
            for name in groups.groups():
                witnessed = {}
                for span in lines:
                    case = re.search(rf'(?i)\b(\d+) out of (\d+) are {re.escape(name)}\b',span['text'])
                    if case and int(case[2]) and 0 <= int(case[1]) <= int(case[2]):
                        witnessed.setdefault(str(Fraction(int(case[1]),int(case[2]))),span)
                operands.append(witnessed)
            if all(len(group)==1 for group in operands):
                values,spans = zip(*(next(iter(group.items())) for group in operands))
                matches.append({'value':','.join(values),'observed_unit':units,'spans':list(spans),'normalizer':'EXPLICIT_NAMED_PARTS_OVER_WHOLE','priority':0})
    elif model['family']=='weighted_interest_linear_system':
        choices = {}
        for option in EXPLICIT_OPTION.finditer(projection['question']['text']):
            label = (option[1] or option[2]).lower()
            if label not in choices:
                choices[label] = paired_values(option[3],units)
        for span in _line_parts(source,projection['answer_spans']+projection['inline_answer_spans']+projection['answer_section_spans']):
            if len(span['text'])>115:
                continue
            value = paired_values(span['text'],units)
            explicit = OPTION_ANSWER.fullmatch(strip_presentation(span['text']))
            if explicit:
                label = (explicit[1] or explicit[4] or explicit[6]).lower()
                if label in choices and (not choices[label] or (value and value!=choices[label])):
                    continue
                value = value or choices.get(label)
            if value:
                matches.append({'value':value,'observed_unit':units,'spans':[span],'normalizer':'SOURCE_ORDERED_PAIR_AND_OPTIONS','priority':0})
    if not matches:
        return {'status':'NO_INDEPENDENT_ORDERED_SOURCE_TARGET','matches':[]}
    if len({match['value'] for match in matches})>1:
        return {'status':'CONFLICTING_SAME_TARGET_SOURCE_VALUES','matches':matches}
    return {'status':'BOUND_EXPLICIT_SOURCE_TARGET','reference':matches[0],'matches':matches}


def select_reference(source, projection, model):
    """Select an independently normalized single target from original answer sections."""
    expected = model.get('output_units')
    if isinstance(expected, list):
        return paired_reference(source,projection,model)
    options = option_table(projection['question']['text'], expected)
    words = target_words(model)
    signed_percentage = re.search(r'\b(?:percentage|percent)\s+change\b',model['target_span']['text'],re.I) is not None
    direct = [*projection['answer_spans'], *projection['inline_answer_spans']]
    answer_blocks = projection['answer_section_spans']
    worked = projection['solution_spans']
    proposals = []

    def submit(span, result, route, priority):
        if result is not None:
            proposals.append({'value': result[0], 'observed_unit': result[1], 'span': span,
                              'normalizer': route, 'priority': priority})

    for span in direct:
        if len(span['text'].strip()) <= 96 and '\n' not in span['text'].strip():
            submit(span, explicit_answer(span['text'], expected, options), 'EXPLICIT_FINAL_OR_ANSWER_OPTION', 0)
            if model['family']=='water_evaporation_conserved_solute' and re.search(r'(?i) of water evaporated[.]?$', span['text']):
                result = scalar(re.sub(r'(?i) of water evaporated[.]?$','',span['text']),expected)
                submit(span,result,'EXPLICIT_EVAPORATED_MASS',0)
        submit(span, sentence_value(span['text'], expected, words, signed_percentage), 'FINAL_ANCHOR_CONCLUSION', 1)
        submit(span, terminal_equation_value(span['text'], expected), 'FINAL_ANCHOR_TERMINAL_EQUATION', 1)
    for block in answer_blocks:
        if len(block['text'].strip()) <= 96 and '\n' not in block['text'].strip():
            submit(block, explicit_answer(block['text'], expected, options), 'EXPLICIT_ANSWER_SECTION', 0)
    for span in _line_parts(source, [*answer_blocks, *worked]):
        body = span['text']
        if ANSWER_LABEL.match(strip_presentation(body)) or ANSWER_LABEL.match(body.replace('**', '')):
            submit(span, explicit_answer(body, expected, options), 'LABELLED_SOURCE_ANSWER', 0)
        if CONCLUSION.search(body) or (model['family']=='equal_side_margin' and re.search(r'(?i)\bshould place\b',body)):
            submit(span, sentence_value(body, expected, words, signed_percentage), 'WORKED_CONCLUSION', 1)
        if len(body) <= 140 and re.match(r"^\s*(?:\\\(|\\\[|\$|[a-zA-Z] ?=)", body):
            submit(span, terminal_equation_value(body, expected), 'WORKED_TERMINAL_EQUATION', 2)
    unique = {(entry['value'], entry['span']['start'], entry['span']['end'], entry['priority']): entry for entry in proposals}
    choices = sorted(unique.values(), key=lambda entry: (entry['priority'], entry['span']['start'], entry['span']['end']))
    if not choices:
        return {'status': 'NO_INDEPENDENT_SAME_TARGET_SOURCE_VALUE', 'matches': []}
    primary = choices[0]['priority']
    selected = [entry for entry in choices if entry['priority'] == primary]
    # An explicit answer and contradictory prose conclusion both refer to the same target.
    if primary == 0:
        selected += [entry for entry in choices if entry['priority'] == 1 and 'CONCLUSION' in entry['normalizer']]
    values = {entry['value'] for entry in selected}
    if len(values) != 1:
        return {'status': 'CONFLICTING_SAME_TARGET_SOURCE_VALUES', 'matches': selected}
    return {'status': 'BOUND_EXPLICIT_SOURCE_TARGET', 'reference': selected[0], 'matches': selected}


def _value_tree(node, expression):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Fraction(ast.get_source_segment(expression, node)), ()
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val, trace = _value_tree(node.operand, expression)
        return (-val if isinstance(node.op, ast.USub) else val), trace
    if not isinstance(node, ast.BinOp):
        raise ValueError('outside source proof domain')
    a, left = _value_tree(node.left, expression)
    b, right = _value_tree(node.right, expression)
    op = type(node.op)
    if op is ast.Add:
        kind, value = '+', a+b
    elif op is ast.Sub:
        kind, value = '-', a-b
    elif op is ast.Mult:
        kind, value = '*', a*b
    elif op is ast.Div:
        kind, value = '/', a/b
    elif op is ast.Pow and b.denominator == 1 and 0 <= b <= 4 and abs(a) <= 10000:
        kind, value = '^', a**int(b)
    else:
        raise ValueError('outside source proof domain')
    operands = tuple(sorted((a,b))) if kind in {'+','*'} else (a,b)
    return value, (*left, *right, (kind, operands, value))


def numeric_trace(expression):
    clean = re.sub(r"(?<=\d),(?=\d{3}\b)", '', plain(expression)).strip().strip(' $')
    clean = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", clean)
    clean = clean.replace('^', '**')
    if not clean or len(clean)>140 or not PLAIN_MATH.fullmatch(clean):
        raise ValueError('outside source proof domain')
    return _value_tree(ast.parse(clean, mode='eval').body, clean)


def _model_atoms(model):
    values = set()
    for parameter in model.get('quantities', {}).values():
        if isinstance(parameter, dict):
            parameter = parameter.get('value')
        try:
            values.add(Fraction(parameter))
        except (ValueError, TypeError, ZeroDivisionError):
            continue
    return values


def _expected_numeric_trace(model):
    values = {name:Fraction(item['value']) for name,item in model['quantities'].items()}
    operations = []

    def value(tree):
        if isinstance(tree,str):
            return values[tree]
        operation,left,right = tree
        if operation=='number':
            return Fraction(left)
        a,b = value(left),value(right)
        operators = {'add':('+',lambda: a+b),'sub':('-',lambda: a-b),'mul':('*',lambda: a*b),'div':('/',lambda: a/b)}
        symbol,calc = operators[operation]
        result = calc()
        operands = tuple(sorted((a,b))) if operation in {'add','mul'} else (a,b)
        operations.append((symbol,operands,result))
        return result

    try:
        if len(model['target_expression'])==1 and value(model['target_expression'][0])==Fraction(model['computed']):
            return operations
    except (ValueError,TypeError,KeyError,ZeroDivisionError):
        pass
    return []


def _clean_proof_math(fragment, model):
    unit_set = set().union(*(unit_options(quantity['unit']) for quantity in model['quantities'].values()),unit_options(model.get('output_units')))
    fragment = re.sub(r"\\(?:text|mathrm)\s*\{([^{}]*)\}",
                      lambda match: '' if clean_unit(match[1]) in unit_set else match[0],fragment)
    fragment = plain(fragment).strip(' .$*')
    for _ in range(8):
        new = re.sub(r"\\(?:d?frac|tfrac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}",r'((\1)/(\2))',fragment)
        if new==fragment:
            break
        fragment = new
    return fragment


def _numeric_proof(fragment, goal, model):
    units = unit_options(model.get('output_units'))
    atoms = _model_atoms(model)
    if len(atoms)<2:
        return None
    body = _clean_proof_math(fragment,model)
    lhs_rhs = re.split(r'\s*=\s*', body)
    if lhs_rhs and not lhs_rhs[0]:
        lhs_rhs.pop(0)
    if len(lhs_rhs)<2:
        return None
    labelled_target = bool(re.fullmatch(r'[A-Za-z][A-Za-z _]{0,35}', lhs_rhs[0]))
    if labelled_target:
        lhs_rhs.pop(0)
    if len(lhs_rhs)<1 or (not labelled_target and len(lhs_rhs)<2):
        return None
    if trailing := re.search(r'\s+([A-Za-z][A-Za-z/ ^0-9]*)$', lhs_rhs[-1]):
        if clean_unit(trailing[1]) not in units:
            return None
        lhs_rhs[-1] = lhs_rhs[-1][:trailing.start()]
    try:
        lines = [numeric_trace(part) for part in lhs_rhs]
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        return None
    if any(value!=goal for value, _ in lines):
        return None
    traces = [entry for _, trace in lines for entry in trace]
    if not traces:
        return None
    expected = _expected_numeric_trace(model)
    if not expected or any(step not in traces for step in expected):
        return None
    return [{'operator':operator,'operands':[str(x) for x in operands],'result':str(result)}
            for operator,operands,result in expected]


def select_proof(source, projection, model):
    if isinstance(model.get('computed'), list) or isinstance(model.get('output_units'), list):
        return {'status':'SOURCE_COT_UNSUPPORTED','reason':'MULTI_TARGET_PROOF_SCOPE','spans':[]}
    try:
        goal = Fraction(model['computed'])
    except (ValueError, TypeError, ZeroDivisionError):
        return {'status':'SOURCE_COT_UNSUPPORTED','reason':'NON_RATIONAL_PROOF_SCOPE','spans':[]}
    for span in _line_parts(source,[*projection['solution_spans'], *projection['answer_section_spans']]):
        body = span['text']
        probes = [(match.start(), match.end(), next(s for s in match.groups() if s is not None)) for match in ATOMIC_EQUATION.finditer(body)]
        if not probes and '=' in body and len(body)<180:
            for sentence in re.finditer(r"[^.!?]+(?:\.(?=\d)[^.!?]*)*",body):
                fragment = sentence[0].strip()
                start = sentence.start()+len(sentence[0])-len(sentence[0].lstrip())
                if fragment.lower().startswith('so, '):
                    fragment = fragment[4:]
                    start += 4
                if '=' in fragment:
                    probes.append((start,start+len(fragment),fragment))
        for a,b,fragment in probes:
            if witness := _numeric_proof(fragment,goal,model):
                return {'status':'SOURCE_COT_SUPPORTED_BOUNDED','spans':[make_span(source,span['start']+a,span['start']+b)],
                        'witnesses':witness,'scope':'complete source-projected arithmetic trace for the bound IR target'}
    return {'status':'SOURCE_COT_UNSUPPORTED','reason':'NO_SOURCE_PROJECTION_CONTAINS_FULLY_VERIFIED_RELATION','spans':[]}


def verification(source, source_projection, model):
    question = source_projection['question']
    bindings = {
        'parameters':{name:absolute_binding(source, question, span) for name,span in model['parameter_spans'].items()},
        'conditions':[absolute_binding(source, question, span) for span in model['constraint_spans']],
        'target':absolute_binding(source, question, model['target_span']),
    }
    reference = select_reference(source, source_projection, model)
    spec = {'kind':'question_only_ir_v2','question_model':model,'source_projection':source_projection,
            'binding':{'document_sha256':source_hash(source),'question_span_sha256':[span['sha256'] for span in question['spans']],
                       'bound_math_roles':bindings},'reference':reference}
    verdict = {'checker':VERSION,'spec_sha256':source_hash(json.dumps(spec, sort_keys=True, ensure_ascii=False)),
               'model_check':model.get('verification_evidence'),'binding_valid':True,'verifier_domain':'question_only_ir_v2',
               'computed_value':model['computed'],'source_reference_value':None,'decision':'UNSUPPORTED'}
    if reference['status']=='BOUND_EXPLICIT_SOURCE_TARGET':
        value = reference['reference']['value']
        expected = ','.join(model['computed']) if isinstance(model['computed'],list) else model['computed']
        verdict.update(source_reference_value=value, source_value_matches=expected==value,
                       decision='AUTO_VERIFIED' if expected==value else 'SOURCE_ERROR_REJECT')
        spec['source_reference_value'] = value
        spec['source_reference_spans'] = (reference['reference'].get('spans') or [reference['reference']['span']])
        verdict['spec_sha256'] = source_hash(json.dumps(spec, sort_keys=True, ensure_ascii=False))
        if expected!=value:
            source_description = ' '.join(span['text'] for span in spec['source_reference_spans'])
            decimals = re.findall(r'(?<![\d.])(?:\d+)\.(\d+)(?![\d.])', source_description)
            requested = model.get('rounding_decimal_places')
            likely_whole_percent = ('%' in unit_options(model.get('output_units')) and ',' not in value and
                                    Fraction(value).denominator==1)
            inferred_rounding = (decimals or likely_whole_percent) and not re.search(r'\bexact(?:ly)?\b',source_description,re.I)
            if ',' not in value and (requested is not None or inferred_rounding):
                places = requested if requested is not None else len(decimals[-1]) if decimals else 0
                exact = Fraction(expected) * 10**places
                nearest = int(abs(exact)+Fraction(1,2)) * (-1 if exact<0 else 1)
                rounded = Fraction(nearest,10**places)
                if Fraction(value)==rounded:
                    verdict.update(decision='AUTO_VERIFIED' if requested is not None and requested==places else 'UNSUPPORTED',
                                   source_value_matches=requested is not None and requested==places,
                                   precision_policy='QUESTION_REQUESTED_DECIMAL_ROUNDING' if requested is not None else 'UNMARKED_ROUNDING_OF_EXACT_VALUE')
            if verdict['decision']=='SOURCE_ERROR_REJECT':
                verdict['counterexample'] = {'model_value':expected,'source_value':value,'source_spans':spec['source_reference_spans']}
    return spec, verdict


def replay_case(case):
    """Re-derive model, original source binding, final value and approved proof."""
    from .math_ir_v2 import model

    source = case['source_original_text']
    projection = case['verification_spec']['source_projection']
    question = project(source, projection['question']['spans'])
    if question != projection['question'] or question != case['question'] or source_hash(source)!=case['source_text_hash']:
        return ['IR_V2_SOURCE_QUESTION_REPLAY_MISMATCH']
    for field in ('answer_spans','inline_answer_spans','answer_section_spans','solution_spans'):
        if project(source, projection[field])['spans'] != projection[field]:
            return ['IR_V2_SOURCE_ANSWER_OR_SOLUTION_REPLAY_MISMATCH']
    independent = model(question['text'])
    if independent.get('status')!='MODELED':
        return ['IR_V2_QUESTION_MODEL_REPLAY_FAILED']
    spec, verdict = verification(source,projection,independent)
    # The isolated worker's JSON turns dimensional tuples into arrays. Compare
    # the serialized evidence contract, not incidental Python container types.
    actual = json.dumps([spec,verdict],sort_keys=True,ensure_ascii=False)
    recorded = json.dumps([case['verification_spec'],case['verification']],sort_keys=True,ensure_ascii=False)
    if actual != recorded or verdict['decision']!='AUTO_VERIFIED':
        return ['IR_V2_MATH_EVIDENCE_REPLAY_MISMATCH']
    source_answer = case['source_answer']
    if source_answer['spans'] != spec['source_reference_spans'] or source_answer.get('normalized_value') != verdict['source_reference_value']:
        return ['IR_V2_REFERENCE_PROJECTION_REPLAY_MISMATCH']
    if case['usage']['source_cot_supported']:
        proof = select_proof(source,projection,independent)
        if proof['status']!='SOURCE_COT_SUPPORTED_BOUNDED' or proof!=case['source_cot_audit'] or project(source,proof['spans']) != case['solution']:
            return ['IR_V2_SOURCE_COT_REPLAY_FAILED']
    return []
