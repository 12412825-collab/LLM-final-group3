"""Apply completion-role and assumption-scope guards to frozen mathematical rewards."""

import re

from .sc_arch_rollouts import Reward, exact_scalar, text_hash


_PLAIN_ROLE = re.compile(
    r'(?im)^[\t >]*(?:#{1,6}[\t ]+)?(?:\*\*|__)?\[?'
    r'(?:assistant|user|system|developer|human|tool)'
    r'(?:\][\t ]*(?:\*\*|__)?(?:[:：][\t ]*)?|(?:\*\*|__)?[\t ]*[:：])',
)
_HYPOTHESIS = re.compile(
    r'(?im)(?:^|(?<=[.!?;])\s+)\s*(?:[-*]\s+)?'
    r"(?:(?:let(?:['’]s|\s+us)\s+|now\s+)?(?:assume|suppose|presume|imagine)\b(?:\s+that)?"
    r'|(?:for\s+(?:this|an)\s+example|for\s+illustration|hypothetically)\b\s*[,.:]?'
    r'|if\b)\s+(?P<scope>(?:[^.!?;\n]|\.(?=\d)){1,160})',
)
_ASSIGNMENT = re.compile(
    r"(?P<subject>[^=<>!?;:,]{1,76}?)\s*(?:=|\bis\b|\bwere\b|\bequals?\b|\bto be\b)"
    r'\s*(?P<number>[+−-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*[+−-]?\d+(?:\.\d+)?)?)'
    r'(?![0-9]|\.[0-9])',
    re.I,
)
_DISCHARGE = re.compile(
    r'(?i)\b(?:this\s+(?:is\s+a\s+contradiction|contradicts\b)|'
    r'(?:the|this|that)\s+(?:assumption|case)\s+(?:is\s+false|is\s+impossible|can be ruled out)'
    r'|(?:reject|exclude|rule out)\s+(?:the|this|that)\s+(?:assumption|case))\b',
)
_SUBJECT_PREFIX = re.compile(
    r"^.*?\b(?:if|assume|suppose|presume|imagine|given(?:\s+that)?|"
    r"for\s+(?:this|an)\s+example|for\s+illustration)\s+",
    re.I,
)
_MATH_WRAPPERS = re.compile(r'\\(?:[()[\]]|left\b|right\b)|[$*\x60]')
_SUBJECT_FILLER = {'the','a','an','that','to','be','let','of','for','this','other','given'}


def assignment(text):
    clause = _MATH_WRAPPERS.sub(' ', text).strip()
    match = _ASSIGNMENT.search(clause)
    if match is None:
        return None
    number = exact_scalar(match['number'].translate(str.maketrans({'−':'-'})))
    left = re.split(r'[.!?,:;\n]', match['subject'])[-1]
    left = _SUBJECT_PREFIX.sub('', left).strip()
    words = tuple(word for word in re.findall(r'[a-z_][a-z_0-9]*',left.casefold()) if word not in _SUBJECT_FILLER)
    if not words or len(words) > 6 or number is None:
        return None
    return words, number


def question_assignments(question):
    parts = re.split(r'(?<=[.!?;])\s+|\n+|[,;]|\band\b',question,flags=re.I)
    return {item for part in parts if (item := assignment(part)) is not None}


def span_evidence(text, start, end):
    return {'start':start,'end':end,'raw_sha256':text_hash(text[start:end])}


def apply_scope_guards(row, record, previous):
    """Abstain on generated role turns and on numerics scoped to unsupported hypotheses."""
    if record['finish'] != 'eos' or previous.value is None:
        return previous
    text = record['text']
    if role := _PLAIN_ROLE.search(text):
        return Reward(None,'generated_role_replay',
                      declaration={'role_header':span_evidence(text,*role.span()),'prior_terminal':previous.declaration})
    declaration = previous.declaration or {}
    if declaration.get('type') not in {'numeric','ordered_pair'}:
        return previous
    final_start = declaration.get('start')
    final_end = declaration.get('end')
    if type(final_start) is not int or type(final_end) is not int:
        return previous
    posed = question_assignments(row['question'])
    for hypothesis in _HYPOTHESIS.finditer(text[:final_end]):
        made = assignment(hypothesis['scope'])
        if made is None or made in posed:
            continue
        # Scope is closed only by an explicit rejection of the case before a separate conclusion.
        if hypothesis.start() < final_start and _DISCHARGE.search(text[hypothesis.end():final_start]):
            continue
        return Reward(None,'unbound_hypothetical_final',
                      declaration={'hypothesis':span_evidence(text,*hypothesis.span()),
                                   'prior_terminal':previous.declaration})
    return previous
