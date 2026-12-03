"""Binary outcome reward for a pool whose underdetermined rows have verified witnesses."""
import re

import reward as scalar_v1
import reward_expansion as scalar_v2
import reward_safe as scalar_v3


NEGATION = re.compile(r"(?:\bnot(?:\s+equal\s+to)?|\bnever|\bexcept|\bperhaps|\bmaybe|\bmight\s+be)\s*(?:[\s$]|\\\(|\\\[)*$",re.I)
PREVIOUS_NUMERIC_FINAL = re.compile(r"(?im)(?:^|[.\n])\s*(?:(?:therefore|thus|so)\s*,?\s*)?(?:the\s+)?(?:final\s+)?(?:answer|result)\s*(?:is|:|=)\s*[$(\s]*[+-]?(?:\d|\.\d)")
PREVIOUS_NONE_FINAL = re.compile(r"(?im)(?:^|[.\n])\s*(?:(?:therefore|thus|so)\s*,?\s*)?(?:the\s+)?(?:final\s+)?(?:answer|result)\s*(?:is|:|=)\s*None\b")


def outcome(text, reference, finish):
    if reference != 'None':
        return scalar_v3.outcome(text, reference, finish)
    if finish not in ('stop','eos','stop_token'):
        return ('unknown_truncated_witnessed' if finish in ('length','max_tokens','max_new_tokens')
                else 'infrastructure_or_unknown_finish'), None
    if not isinstance(text,str) or scalar_v1.ROLE.search(text) or scalar_v3.PSEUDO_ROLE.search(text):
        return 'unknown_role_or_payload', None
    boxes = scalar_v2.declarations(text)
    if not boxes or len(boxes) != 1:
        return 'unknown_absent_incomplete_or_multiple_witnessed', None
    start, end, declaration = boxes[0]
    if not scalar_v2.PUNCTUATION.fullmatch(text[end:]):
        return 'unknown_trailing_content_witnessed', None
    prefix=text[:start]
    if (scalar_v3._declaration_context(text,boxes) or NEGATION.search(prefix)
        or PREVIOUS_NUMERIC_FINAL.search(prefix) or (declaration!='None' and PREVIOUS_NONE_FINAL.search(prefix))):
        return 'unknown_retracted_or_conflicting_witnessed', None
    if declaration == 'None':
        return 'correct_witnessed_none', 1.
    try:
        scalar_v1.scalar(declaration)
    except (ValueError, ArithmeticError):
        return 'unknown_witnessed_declaration', None
    return 'wrong_numeric_on_witnessed_none', 0.
