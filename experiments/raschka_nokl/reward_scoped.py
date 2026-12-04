"""Reject explicit changes of output units or objective before numeric comparison."""
import re

import reward_expansion
import reward_verified


REWARD_VERSION = "two-checker-declared-scope-2"
DIMENSIONS = {
    "length": ("meter metre kilometer kilometre centimeter centimetre millimeter millimetre mile foot feet inch yard",
               "length distance height width depth displacement"),
    "time": ("second minute hour day week month year", "time duration"),
    "mass": ("gram kilogram milligram ounce pound tonne", "mass weight"),
    "currency": ("dollar cent euro yuan penny pence", "cost price expense revenue"),
    "volume": ("liter litre milliliter millilitre gallon", "volume capacity"),
    "percent": ("percent percentage", "percent percentage"),
    "count": ("unit item counter object", "count"),
}
ABBREVIATIONS = {"cm":"centimeter","km":"kilometer","m":"meter","mm":"millimeter","s":"second",
                 "sec":"second","min":"minute","h":"hour","hr":"hour","kg":"kilogram",
                 "g":"gram","mg":"milligram","lb":"pound","usd":"dollar","%":"percent",
                 "metre":"meter","litre":"liter","centimetre":"centimeter","kilometre":"kilometer"}
ALL_UNITS = set(ABBREVIATIONS)
for literal, _ in DIMENSIONS.values():
    ALL_UNITS.update(literal.split())
UNIT = r"(?P<unit>" + "|".join(sorted(ALL_UNITS,key=len,reverse=True)) + r")(?:s|es)?(?=\b|[ .,%]|$)"
QUALIFIER = re.compile(r"(?i)\b(?:express(?:ed|ing)?|stat(?:e|ed|ing)|measur(?:ed|ing)|report(?:ed|ing)?|"
    r"convert(?:ed|ing)?|answer(?:ed|ing)?|calculat(?:e|ed|ing))\s+(?:(?:the|this|our|my|it|that|final|answer|"
    r"quantity|distance|value|result|total|figure|amount|unit|units)\s+){0,5}(?:in(?:to)?|to|as)\s+(?:units?\s+of\s+)?"+UNIT)
NAMED_UNIT = re.compile(r"(?i)\b(?:answer|total|result|quantity|distance|length|time|amount|price|mass|duration|speed)"
                        r"\s+(?:in|using units of)\s+"+UNIT)
UNRECOGNIZED = re.compile(r"(?i)\b(?:expressed|reported|measured|stated|converted|(?:answer|result|distance|length|duration|mass|amount))"
                           r"\s+(?:in|into)\s+(?:units?\s+of\s+)?([a-z]+)")
SUBJECT = re.compile(r"(?i)\b(?:the|our|its|their|that|this)\s+(?:final\s+|net\s+|total\s+)?"
                     r"(distance|length|height|width|depth|time|duration|mass|weight|cost|price|volume|count|"
                     r"percentage|percent|speed|velocity|acceleration)\s*(?:is|are|equals|:|=)\s*[, :]*$")
NON_TARGET = re.compile(r"(?i)\b(?:intermediate|unrequested|irrelevant|unrelated|auxiliary|other|alternate|"
                        r"alternative|another|different|wrong|hypothetical|originally guessed)\b")


def normalize(unit):
    base = unit.lower().strip()
    if base.endswith("s"):
        base = base[:-1]
    return ABBREVIATIONS.get(base,base)


def target_class(unit):
    key=normalize(unit)
    if key in {"1","fraction of remaining whole","dimensionless","fraction","ratio"}:
        return "fraction"
    for dimension, (units, _) in DIMENSIONS.items():
        if key in units.split():
            return dimension
    return None


def scope_reason(text, target_unit):
    if not target_unit or not isinstance(text,str):
        return None
    boxes=reward_expansion.declarations(text)
    if not boxes:
        return None
    prefix=text[:boxes[-1][0]]
    # A display enclosure preceding the final box belongs to the same clause.
    prefix=re.sub(r"[\s$*_]|\\[\[(]", " ", prefix).strip()
    sentences=re.split(r"(?<=[.!?])\s+",prefix)
    clause=sentences[-1]
    # A prior final solution directive may bind the standalone final box in
    # the following sentence. Intermediary unit conversions do not bind it.
    ambient=clause
    if len(sentences)>1 and re.search(r"(?i)\b(?:report|express|give|state|write) (?:it|the (?:final )?answer|the result)\b",sentences[-2]):
        ambient=sentences[-2]+" "+clause
    for parser in (QUALIFIER,NAMED_UNIT):
        for m in parser.finditer(ambient):
            if normalize(m["unit"]) != normalize(target_unit):
                return "explicit_alternate_unit"
            if re.match(r"(?i)\s*(?:/|\bper\b|\bsquared\b|\bcubed\b|\^)",ambient[m.end():]):
                return "explicit_compound_unit"
    for m in UNRECOGNIZED.finditer(ambient):
        if m[1].lower() not in {"the","a","an","this","that","total","simplest","decimal","exact","fractional","scientific","standard","numeric","numerical","lowest","terms"} and normalize(m[1])!=normalize(target_unit):
            return "unbound_unit_expression"
    if NON_TARGET.search(clause) and re.search(r"(?i)\b(?:answer|result|speed|value|distance|amount|cost|price|time|duration|mass|quantity|ratio|share|fraction|rate|sum|count|total|target)\b",clause):
        return "explicit_alternate_objective"
    subject=SUBJECT.search(clause)
    target=target_class(target_unit)
    if subject and target:
        noun=subject[1].lower()
        actual=next((k for k,(_,v) in DIMENSIONS.items() if noun in v.split()),"rate")
        if actual!=target:
            return "explicit_other_dimension"
    return None


def outcome(text,answer,finish,*,question="",target_unit=""):
    tag,value=reward_verified.outcome(text,answer,finish,question=question,target_unit=target_unit)
    if value is not None and (reason:=scope_reason(text,target_unit)):
        return "quarantine_"+reason,None
    return tag,value
