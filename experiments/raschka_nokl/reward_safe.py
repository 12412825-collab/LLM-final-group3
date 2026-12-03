"""Conservative scalar training outcome. Terminal declarations in an unresolved
quotation, hypothetical, correction, or negation abstain. A new interaction
has to begin *after* an unambiguous numeric box to count as a contract failure.
"""
import re

import reward as original
import reward_expansion as v2


REWARD_VERSION = "single-response-exact-scalar-v3.1-affirmative-boundary"
PSEUDO_ROLE = re.compile(r"(?im)^\s*(?:[*_#>]{1,3}\s*)?(?:user|system|assistant)(?:[*_]{1,2})?\s*:")
USER_TURN = re.compile(r"(?im)^[ \t]*user[ \t]*:[ \t]*([^\r\n]+)")
MACHINE_TURN = re.compile(r"<\|im_start\|>user(?:\r?\n|[ \t]+)([^\r\n]+)")
INTERROGATIVE = re.compile(r"(?i)^(?:(?:now|then)[, ]+\s*)?(?:what|how|why|when|where|which|who|can\s+you|could\s+you|please|solve|evaluate|calculate|compute|find|explain|give|tell|show)\b")
ROLE_CONTEXT = re.compile(r"""(?im)["“”‘]|^\s*>|\b(?:quot(?:e|ed|ation)|transcript|dialogue|role[- ]play|example|table|account|character|label|username|variable\s+name|named|suppose|assuming|hypothetical)\b""")
CORRECTION = re.compile(r"(?i)\b(?:correction|retract(?:ed|ion)?|revis(?:e|ed|ion)|actually\s+(?:not|incorrect|wrong)|rather\s+than|previous(?:ly)?\s+(?:wrong|incorrect)|mistaken|contradict(?:ed|ion)?)\b")
HYPOTHETICAL = re.compile(r"(?i)\b(?:assuming|assume|supposing|suppose|under\s+(?:the|this|that|an)\s+assumption|hypothetical(?:ly)?|without\s+loss\s+of\s+generality)\b")
MARKUP = re.compile(r"\\(?:mathrm|text|operatorname)\s*\{([^{}]*)\}")
NEGATED = re.compile(r"(?i)(?:\b(?:not|never|isn.t|cannot\s+be|can.t\s+be|incorrect(?:\s+answer)?|wrong(?:\s+answer)?|negative\s+example|counterexample|deny|reject(?:ed)?|opposite\s+of)\b|≠|!=|\\(?:neq?|not\s*=))\s*(?:\\[(\[]|[\s$*:={(\[])*$")
CONDITIONAL_CLAIM = re.compile(r"(?i)\b(?:if|unless|perhaps|possibly|might|may\s+be|could\s+be|probably|otherwise)\b")
QUOTED_CLAIM = re.compile(r"""(?im)["“”‘]|^\s*>|\b(?:quot(?:e|ed|ation)|transcript|counterexample|incorrect\s+claim)\b""")
DISPLAY_END = re.compile(r"(?:\\\(|\\\[|\$+|\\(?:displaystyle|quad|qquad|,|!|;)|[*_])+\s*$")
NONASSERTIVE = re.compile(r"(?i)\b(?:not|no|never|neither|except|rather|incorrect|wrong|false|invalid|impossible|different\s+from|other\s+than|instead\s+of|rule[ds]?\s+out|ruled\s+out|reject(?:ed)?|exclude[ds]?|excluding|eliminat(?:e|ed|ing)|untrue|counterexample)\b|n['’]t\b|≠|!=|\\(?:neq?|not\s*=)")
DECLARATION = re.compile(r"(?i)(?:\b(?:answer|result|solution|value|total|quantity|distance|speed|rate|fraction|price|length|remainder|area|volume|cost|amount|percentage|difference|product|ratio|sum)\s*(?:is|equals|comes\s+to|:)|\b(?:therefore|thus|hence|consequently|so)\s*[,;:]?|(?<!!)(?<!=)=)\s*$")


def _declaration_context(text, boxes):
    """Inspect the declaration's clause and unclosed quote without trusting a reference."""
    before = text[:boxes[-1][0]]
    # Periods inside decimals can only shorten the preceding clause. Keep the
    # immediate negation check on the uncut prefix as a separate condition.
    plain = MARKUP.sub(r"\1", before)
    if NEGATED.search(plain) or CORRECTION.search(text):
        return "quarantine_negation_or_correction"
    if HYPOTHETICAL.search(text):
        return "quarantine_hypothetical"
    sentence = re.split(r"(?<=[.!?])\s+|\n\s*\n", plain)[-1]
    if CONDITIONAL_CLAIM.search(sentence):
        return "quarantine_conditional_declaration"
    if QUOTED_CLAIM.search(sentence) or before.count('"') % 2 or before.count("“") > before.count("”") or chr(96)*3 in text:
        return "quarantine_quoted_declaration"
    # A standalone displayed box or an affirmative, anchored declaration is
    # admissible. Free prose which merely happens to end with a number abstains.
    # An introduction immediately above a displayed answer is part of its context.
    preceding = re.split(r"(?<=[.!?])\s+|\n\s*\n", plain.rstrip())[-1]
    if NONASSERTIVE.search(preceding) or CONDITIONAL_CLAIM.search(preceding):
        return "quarantine_nonassertive_context"
    head = plain.rsplit("\n", 1)[-1].strip()
    while head:
        shorter = DISPLAY_END.sub("", head).rstrip()
        if shorter == head:
            break
        head = shorter
    if head and not DECLARATION.search(head):
        return "quarantine_unanchored_declaration"
    return None


def _postbox_new_turn(text, boxes):
    if not boxes or ROLE_CONTEXT.search(text) or chr(96)*3 in text:
        return False
    first_start, first_end, content = boxes[0]
    if PSEUDO_ROLE.search(text[:first_start]) or original.ROLE.search(text[:first_start]):
        return False
    try:
        original.scalar(content)
    except (ValueError, ArithmeticError):
        return False
    for pattern in (USER_TURN, MACHINE_TURN):
        m=pattern.search(text, first_end)
        if m is None:
            continue
        # An uninterrupted terminal box followed by a distinct user request.
        # Prose or further declarations between the box and role marker abstain.
        if not v2.PUNCTUATION.fullmatch(text[first_end:m.start()]):
            continue
        message=m[1].strip()
        if INTERROGATIVE.match(message) or message.endswith("?"):
            return True
    return False


def outcome(text, answer, finish):
    category, value = v2.outcome(text, answer, finish)
    if value is None or not isinstance(text, str):
        return category, value
    boxes = v2.declarations(text)
    if category == "contract_failure_new_conversation":
        if not _postbox_new_turn(text, boxes):
            return "quarantine_unproven_role_boundary", None
        if _declaration_context(text[:boxes[0][1]], boxes[:1]):
            return "quarantine_uncertain_prior_declaration", None
        return category, value
    if PSEUDO_ROLE.search(text) and not original.ROLE.search(text):
        return "quarantine_decorated_role_context", None
    if boxes:
        uncertain = _declaration_context(text, boxes)
        if uncertain:
            return uncertain, None
    return category, value
