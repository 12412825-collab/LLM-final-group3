"""Construct bounded questions from explicitly stated course-source relations."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
import re

from .verifiers import make_span


VERSION = "source-construction-v2"
NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d{1,7})(?:\.\d{1,6})?"
LENGTH = r"meters?|metres?|centimeters?|centimetres?|kilometers?|kilometres?|feet|foot|inches|inch|yards?|miles?|km|cm|m|ft|in|yd|mi"
TIME = r"hours?|minutes?|seconds?|hrs?|mins?|secs?"
SUBJECT = r"garden|field|room|floor|lawn|pool|park|plot|rug|window|table|sheet|wall|court|yard"
BOUNDARY = re.compile(r"(?m)^\s*(?:#{1,6}\s+|(?:\*\*)?(?:Question|Problem|Example)\s+\d+\b)|\n\s*\n\s*\d+[.)]\s+", re.I)
NEGATION = re.compile(r"\b(?:incorrect|wrong answer|common mistake|hypothetical error|not\s+(?:the|equal|a\s+valid))\b", re.I)


def pattern(expression):
    return re.compile(expression, re.I)


@dataclass(frozen=True)
class Relation:
    condition: re.Pattern
    goals: tuple[tuple[str, re.Pattern], ...]


RELATIONS = {
    "retail_price": Relation(
        pattern(rf"\b(?:original|list|regular|marked)\s+price\s*:\s*\\?\$\s*(?P<base>{NUMBER})\s*(?:[,;]|\n\s*[-*]?)\s*(?:\*\*)?discount(?:\s+rate)?\s*:\s*(?P<rate>{NUMBER})\s*\\?%"),
        (("percentage_sale_price", pattern(r"\b(?:sale|discounted)\s+price\b")),
         ("percentage_discount_amount", pattern(r"\b(?:discount\s+amount|dollars?\s+saved|amount\s+saved)\b"))),
    ),
    "wholesale_price": Relation(
        pattern(rf"\b(?:wholesale|cost)\s+price\s*:\s*\\?\$\s*(?P<base>{NUMBER})\s*(?:[,;]|\n\s*[-*]?)\s*(?:\*\*)?markup(?:\s+rate)?\s*:\s*(?P<rate>{NUMBER})\s*\\?%"),
        (("percentage_price_markup", pattern(r"\b(?:selling|retail|final)\s+price\b")),),
    ),
    "rectangle_measure": Relation(
        pattern(rf"\b(?:a|the|this)\s+rectangular\s+(?P<subject>{SUBJECT})\s+(?:is|measures)\s+(?P<length>{NUMBER})\s*(?P<length_unit>{LENGTH})\s+(?:long|in\s+length)\s+(?:and|by)\s+(?P<width>{NUMBER})\s*(?P<width_unit>{LENGTH})\s+(?:wide|in\s+width)\b"),
        (("rectangle_area", pattern(r"\barea\b")), ("rectangle_perimeter", pattern(r"\bperimeter\b"))),
    ),
    "travel_measure": Relation(
        pattern(rf"\b(?:a|the)\s+(?P<subject>car|train|traveler|driver|truck|runner|cyclist|vehicle|bus)\s+(?:travels?|drove|drives?|runs?|ran|covers?)\s+(?P<distance>{NUMBER})\s*(?P<distance_unit>{LENGTH})\s+(?:in|over)\s+(?P<duration>{NUMBER})\s*(?P<duration_unit>{TIME})\s*(?=\.|\?|\n|[,;]\s*(?:find|what|calculate|determine))"),
        (("average_travel_speed", pattern(r"\b(?:average\s+)?speed\b")),),
    ),
    "equal_unit_cost": Relation(
        pattern(rf"\b(?P<count>{NUMBER})\s+(?P<subject>apples|oranges|books|pencils|tickets|copies|pens|eggs|items|notebooks|sessions|lessons)\s+cost(?:s)?\s+\\?\$\s*(?P<base>{NUMBER})(?=[\s.,;!?]|$)"),
        (("average_unit_cost", pattern(r"\b(?:unit\s+(?:price|cost)|price\s+per\s+(?:item|unit)|cost\s+(?:per|for)\s+(?:one|each|a\s+single|\w+))\b")),),
    ),
}


def value(raw):
    return Fraction(raw.replace(",", ""))


UNIT_NAMES = {
    "m": "meters", "meter": "meters", "metre": "meters", "metres": "meters",
    "km": "kilometers", "kilometer": "kilometers", "kilometre": "kilometers", "kilometres": "kilometers",
    "cm": "centimeters", "centimeter": "centimeters", "centimetre": "centimeters", "centimetres": "centimeters",
    "ft": "feet", "foot": "feet", "in": "inches", "inch": "inches", "yd": "yards", "yard": "yards",
    "mi": "miles", "mile": "miles", "h": "hours", "hr": "hours", "hrs": "hours", "hour": "hours",
    "min": "minutes", "mins": "minutes", "minute": "minutes", "sec": "seconds", "secs": "seconds", "second": "seconds",
}


def unit(token):
    key = token.casefold()
    return UNIT_NAMES.get(key, key)


def calculate(family, values):
    """One executable relation and one dimension-labelled target per construction."""
    if family in {"percentage_sale_price", "percentage_discount_amount", "percentage_price_markup"}:
        base, rate = value(values["base"]), value(values["rate"]) / 100
        if base <= 0 or rate <= 0 or (family != "percentage_price_markup" and rate >= 1):
            raise ValueError("Invalid positive price or percentage")
        factors = {"percentage_sale_price": 1 - rate, "percentage_discount_amount": rate, "percentage_price_markup": 1 + rate}
        labels = {"percentage_sale_price": "sale price", "percentage_discount_amount": "discount amount", "percentage_price_markup": "selling price"}
        factor, name = factors[family], labels[family]
        sign = "markup" if family == "percentage_price_markup" else "discount"
        prompt = f"The {'wholesale' if sign == 'markup' else 'original'} price is ${values['base']} and the {sign} is {values['rate']}%. What is the {name} in dollars?"
        return base * factor, "dollars", (base, factor, "mul"), prompt
    if family in {"rectangle_area", "rectangle_perimeter"}:
        length, width = value(values["length"]), value(values["width"])
        first_unit, second_unit = unit(values["length_unit"]), unit(values["width_unit"])
        if min(length, width) <= 0 or first_unit != second_unit:
            raise ValueError("A rectangle requires positive, consistently expressed dimensions")
        prop = family.removeprefix("rectangle_")
        selected_unit = f"square {first_unit}" if prop == "area" else first_unit
        prompt = (f"A rectangular {values['subject'].casefold()} is {values['length']} {first_unit} long and "
                  f"{values['width']} {first_unit} wide. What is its {prop} in {selected_unit}?")
        computation = (length, width, "mul") if prop == "area" else (Fraction(2), length + width, "mul")
        return computation[0] * computation[1], selected_unit, computation, prompt
    if family == "average_travel_speed":
        distance, duration = value(values["distance"]), value(values["duration"])
        if min(distance, duration) <= 0:
            raise ValueError("Travel duration and distance must be positive")
        dunit, tunit = unit(values["distance_unit"]), unit(values["duration_unit"])
        prompt = (f"A {values['subject'].casefold()} travels {values['distance']} {dunit} in {values['duration']} {tunit}. "
                  f"What is its average speed in {dunit} per {tunit.rstrip('s')}?")
        return distance / duration, f"{dunit} per {tunit.rstrip('s')}", (distance, duration, "div"), prompt
    if family == "average_unit_cost":
        count, total = value(values["count"]), value(values["base"])
        if count <= 0 or total <= 0 or count.denominator != 1:
            raise ValueError("Unit count must be a positive whole number and have a positive total price")
        subject = values["subject"].casefold()
        prompt = f"A group of {values['count']} {subject} costs ${values['base']} in total. What is the average cost per item in dollars?"
        return total / count, "dollars per item", (total, count, "div"), prompt
    raise ValueError(f"Unsupported constructed relation {family}")


EQUATION = pattern(rf"(?P<left>{NUMBER})\s*(?P<operator>\\times|\\cdot|\\div|[×*÷/])\s*(?P<right>{NUMBER})\s*=\s*(?P<final>{NUMBER})(?![.\d])")
FINAL_LABEL = pattern(rf"\b(?:sale\s+price|selling\s+price|final\s+price|discount\s+amount|average\s+speed|area|perimeter|unit\s+(?:cost|price))\b\s*(?:is|[:=])\s*(?:\\?\$\s*)?(?P<final>{NUMBER})(?![.\d])")


def proof_and_reference(original, start, end, target_pattern, expected, operands):
    proof, reference, conflicts = None, None, []
    left, right, operation = operands
    for candidate in EQUATION.finditer(original, start, end):
        a, b, final = (value(candidate[name]) for name in ("left", "right", "final"))
        operator = "div" if candidate["operator"] in {"÷", "/", "\\div"} else "mul"
        same = operator == operation and ((a, b) == (left, right) or operation == "mul" and (a, b) == (right, left))
        if not same:
            if candidate.start() - start <= 105 and final != expected:
                conflicts.append(make_span(original, *candidate.span()))
            continue
        absolute = make_span(original, *candidate.span("final"))
        if final != expected:
            conflicts.append(absolute)
            continue
        if proof is None:
            proof = make_span(original, *candidate.span())
            reference = absolute
    for candidate in FINAL_LABEL.finditer(original, start, min(end, start + 140)):
        if not target_pattern.search(candidate[0]):
            continue
        # A labelled candidate is compared only when its numeric extent is not an expression.
        tail = original[candidate.end():min(end, candidate.end() + 15)].lstrip()
        if tail.startswith(("*", "×", "\\times", "+", "-", "/", "÷", "\\div", "=")):
            continue
        span = make_span(original, *candidate.span("final"))
        if value(candidate["final"]) == expected:
            reference = reference or span
        else:
            conflicts.append(span)
    return proof, reference, conflicts


def proposals(original):
    """Keep the earliest bounded example for each distinct condition and target."""
    for route_id, route in RELATIONS.items():
        for condition in route.condition.finditer(original):
            end = min(len(original), condition.end() + 320)
            boundary = BOUNDARY.search(original, condition.end(), end)
            if boundary:
                end = boundary.start()
            if NEGATION.search(original, max(0, condition.start() - 90), end):
                continue
            goal = None
            for family, candidate_goal in route.goals:
                match = candidate_goal.search(original, condition.end(), min(end, condition.end() + 145))
                if match is not None and (goal is None or match.start() < goal[1].start()):
                    goal = (family, match, candidate_goal)
            if goal is None:
                continue
            family, target, target_pattern = goal
            try:
                result, units, operands, question = calculate(family, condition.groupdict())
            except ValueError:
                continue
            proof, reference, conflicts = proof_and_reference(original, target.start(), end, target_pattern, result, operands)
            bindings = {key: make_span(original, *condition.span(key)) for key in condition.groupdict()}
            target_span = make_span(original, *target.span())
            statement = make_span(original, *condition.span())
            key = sha256(f"{condition.start()}:{target.start()}:{family}".encode()).hexdigest()[:16]
            yield {
                "route": route_id, "family": family, "structure_key": f"{family}:{units}", "local_id": key,
                "question": question, "answer": str(result), "units": units,
                "question_source_spans": [statement], "condition_spans": [statement], "target_span": target_span,
                "parameter_spans": bindings, "source_answer_span": reference, "solution_source_span": proof,
                "derivation_policy": "source terminal projection" if reference else "exact evaluation of source-bound relation",
                "equation": {"operation": operands[2], "operands": [str(operands[0]), str(operands[1])], "result": str(result)},
                "counterexample_search": {"invalid_inputs_screened": True, "potentially_conflicting_source_values": conflicts},
                "review_origin": "automated", "tool_version": VERSION,
            }


def solve_stem(question):
    """Independent renderer-facing parser for the fresh question-only worker."""
    retail = re.fullmatch(rf"The (wholesale|original) price is \$({NUMBER}) and the (markup|discount) is ({NUMBER})%\. What is the (sale price|discount amount|selling price) in dollars\?", question)
    if retail:
        _, price, operation, rate, target = retail.groups()
        base, percentage = value(price), value(rate) / 100
        difference = base * percentage
        computed = {"sale price": base - difference, "discount amount": difference, "selling price": base + difference}[target]
        family = {"sale price": "percentage_sale_price", "discount amount": "percentage_discount_amount", "selling price": "percentage_price_markup"}[target]
        if (operation == "markup") != (target == "selling price"):
            raise ValueError("retail target and sign disagree")
        return family, computed, "dollars"
    rectangle = re.fullmatch(rf"A rectangular ({SUBJECT}) is ({NUMBER}) (\w+) long and ({NUMBER}) (\w+) wide\. What is its (area|perimeter) in (.+)\?", question)
    if rectangle:
        _, height, first_unit, width, second_unit, target, output_unit = rectangle.groups()
        l, w = value(height), value(width)
        actual = f"square {first_unit}" if target == "area" else first_unit
        if min(l, w) <= 0 or first_unit != second_unit or actual != output_unit:
            raise ValueError("invalid or mixed rectangle units")
        computed = l * w if target == "area" else l + w + l + w
        return f"rectangle_{target}", computed, actual
    travel = re.fullmatch(rf"A (\w+) travels ({NUMBER}) (\w+) in ({NUMBER}) (\w+)\. What is its average speed in (\w+) per (\w+)\?", question)
    if travel:
        _, distance, first_unit, time, second_unit, dunit, tunit = travel.groups()
        rate = value(distance) * (1 / value(time))
        if first_unit != dunit or second_unit.rstrip("s") != tunit or rate <= 0:
            raise ValueError("rate units disagree")
        return "average_travel_speed", rate, f"{dunit} per {tunit}"
    cost = re.fullmatch(rf"A group of ({NUMBER}) (\w+) costs \$({NUMBER}) in total\. What is the average cost per item in dollars\?", question)
    if cost:
        count, _, total = cost.groups()
        count, total = value(count), value(total)
        if count <= 0 or count.denominator != 1 or total <= 0:
            raise ValueError("undefined average price")
        return "average_unit_cost", total * Fraction(1, count), "dollars per item"
    raise ValueError("unsupported rooted question")


def derived_case(record):
    original = record["source_original_text"]
    model = next((p for p in proposals(original) if p["local_id"] == record["local_id"]), None)
    if model is None or any(model[key] != record[key] for key in model) or model["counterexample_search"]["potentially_conflicting_source_values"]:
        raise ValueError("source-derived evidence is stale or conflicting")
    family, answer, units = solve_stem(model["question"])
    expected_worker = {"candidate_id": record["candidate_id"], "status": "MODELED", "family": family,
                       "answer": str(answer), "units": units}
    if record["question_only"] != expected_worker or str(answer) != model["answer"]:
        raise ValueError("question-only derivation and source relation disagree")
    spec = {"kind": VERSION, "relation": model, "question_only": expected_worker}
    digest = sha256(json.dumps(spec, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    proof = model["solution_source_span"]
    reference = model["source_answer_span"] or model["target_span"]
    return {
        "candidate_id": record["candidate_id"], "document_id": record["archive_id"],
        "source_original_text": original, "source_text_hash": record["source_text_sha256"],
        "source": {"archive_id": record["archive_id"], "archive_row": record["archive_row"], "warc_id": record["warc_id"]},
        "question": {"text": model["question"], "spans": model["question_source_spans"]},
        "source_answer": {"text": reference["text"], "spans": [reference], "normalized_value": str(answer),
                          "normalization_origin": model["derivation_policy"]},
        "solution": {"text": proof["text"], "spans": [proof]} if proof else {"text": "", "spans": []},
        "verification_spec": spec, "verification": {"decision": "AUTO_VERIFIED", "spec_sha256": digest,
                                                      "computed_value": str(answer), "checker": VERSION},
        "automated_review": {"review_origin": "automated", "is_human": False},
        "usage": {"short_target_supported": True, "source_cot_supported": proof is not None, "eligible_for_new_dev": False},
    }


def replay_case(case):
    model = case["verification_spec"]["relation"]
    source = case["source"]
    record = {**model, **source, "candidate_id": case["candidate_id"],
              "source_original_text": case["source_original_text"], "source_text_sha256": case["source_text_hash"],
              "question_only": case["verification_spec"]["question_only"]}
    try:
        expected = derived_case(record)
    except (ValueError, KeyError, ArithmeticError):
        return ["DERIVED_SOURCE_RELATION_REPLAY_FAILED"]
    fields = ("question", "source_answer", "solution", "verification_spec", "verification", "usage")
    if any(expected[field] != case[field] for field in fields):
        return ["DERIVED_SOURCE_RELATION_REPLAY_FAILED"]
    return []
