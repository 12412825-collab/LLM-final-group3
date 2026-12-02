"""Bound question-only modeling and exact, dimension-aware offline verification."""

from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import comb, isqrt, prod
import json
import re
import sys


VERSION = "sta324-math-ir-v2.1"
NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
SIGNED = rf"[+\-−]?{NUM}"
NUMWORD = r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)"
NAT = rf"(?:{NUM}|{NUMWORD})"
RATIONAL = rf"(?:{SIGNED}\s+(?:\\(?:d|t)?frac\{{\d+\}}\{{\d+\}}|\d+\s*/\s*\d+)|{SIGNED}\s*/\s*\d+|\\(?:d|t)?frac\{{{SIGNED}\}}\{{\d+\}}|{SIGNED}|(?:a|one)\s+half|half(?:\s+an?)?|{NUMWORD})"
LEN = r"(?:kilomet(?:re|er)s?|centimet(?:re|er)s?|millimet(?:re|er)s?|met(?:re|er)s?|miles?|feet|foot|inch(?:es)?|yards?|km|cm|mm|mi|ft|yd|in|m)\b"
TIME = r"(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|sec|min|hr|s|h)\b"
SPEED = rf"(?:mph\b|kph\b|{LEN}\s*(?:/|per\s+){TIME})"
PEOPLE = r"(?:workers?|laborers?|labourers?|men|women|people|persons?|employees?)\b"
MONEY = r"(?:\\?\$|USD\s*|Rs\.?\s*|INR\s*|₹\s*|£\s*|GBP\s*|€\s*|EUR\s*)"
COUNT_NAMES = r"(?:stickers?|stamps?|books?|balls?|marbles?|pens?|pencils?|coins?|cookies?|apples?|oranges?|bottles?|boxes?|bags?|tickets?|items?|beads?|pages?|candies|flowers?|cakes?|eggs?|shirts?|chairs?|students?|workers?|people|men|women|girls?|boys?|children|kids?|employees?|mugs?|plates?|copies|pieces?)\b"

WORD_NUMBERS = {word: index for index, word in enumerate(NUMWORD[3:-1].split("|"))}
LENGTH = {"m": (1, "meters"), "km": (1000, "kilometers"), "cm": (Fraction(1, 100), "centimeters"),
          "mm": (Fraction(1, 1000), "millimeters"), "mi": (Fraction(201168, 125), "miles"),
          "ft": (Fraction(381, 1250), "feet"), "in": (Fraction(127, 5000), "inches"),
          "yd": (Fraction(1143, 1250), "yards")}
DURATION = {"s": (1, "seconds"), "min": (60, "minutes"), "h": (3600, "hours"), "day": (86400, "days")}
MEASURE_UNITS = {**{key: ({"length": 1}, scale) for key, (scale, _) in LENGTH.items()},
                 **{key: ({"time": 1}, scale) for key, (scale, _) in DURATION.items()},
                 "1": ({}, 1), "percent": ({}, Fraction(1, 100)), "kg": ({"mass": 1}, 1),
                 "L": ({"volume": 1}, 1), "mL": ({"volume": 1}, Fraction(1, 1000)),
                 "Hz": ({"time": -1}, 1), "USD": ({"currency:USD": 1}, 1),
                 "INR": ({"currency:INR": 1}, 1), "GBP": ({"currency:GBP": 1}, 1), "EUR": ({"currency:EUR": 1}, 1)}
MONEY_LABELS = {"USD": "dollars", "INR": "rupees", "GBP": "pounds sterling", "EUR": "euros"}
OP_SYMBOL = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
ANSWER_OR_WEB_TAIL = re.compile(
    r"(?:\*\*\s*(?:answer|solution|explanation|best responses)\s*:|\b(?:solve for .*using the numbers|cross-multiply|"
    r"show full answer|the correct answer|as shown (?:below|above|in the figure)|from the chart below)\b)", re.I)


def canonical_num(text):
    value = text.strip().replace("−", "-").replace(",", "").casefold()
    if value in WORD_NUMBERS:
        return Fraction(WORD_NUMBERS[value])
    if re.fullmatch(r"(?:a |one )?half(?:\s+an?)?", value):
        return Fraction(1, 2)
    value = re.sub(r"\\(?:d|t)?frac\{([+-]?\d+(?:\.\d+)?)\}\{(\d+)\}", r"\1/\2", value)
    mixed = re.fullmatch(r"([+-]?\d+)\s+(\d+)\s*/\s*(\d+)", value)
    if mixed:
        sign = -1 if mixed[1].startswith("-") else 1
        return sign * (abs(int(mixed[1])) + Fraction(int(mixed[2]), int(mixed[3])))
    plain = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)(?:\s*/\s*(\d+))?", value)
    if not plain:
        raise ValueError("unsupported number representation")
    return Fraction(plain[1]) / int(plain[2] or 1)


def unit_name(value):
    unit = value.casefold().strip().replace(" ", "")
    if unit in {"km", "cm", "mm", "mi", "m", "ft", "yd", "in", "s", "h", "min"}:
        return unit
    unit = unit.replace("metre", "meter")
    for prefix, key in (("kilometer", "km"), ("centimeter", "cm"), ("millimeter", "mm"), ("meter", "m"),
                        ("mile", "mi"), ("yard", "yd"), ("inch", "in"), ("sec", "s"), ("min", "min"),
                        ("hour", "h"), ("hr", "h"), ("day", "day")):
        if unit.startswith(prefix):
            return key
    if unit in {"feet", "foot"}:
        return "ft"
    raise ValueError("unrecognized unit")


def speed_name(value):
    if value.casefold() == "mph":
        return "mi/h"
    if value.casefold() == "kph":
        return "km/h"
    left, right = re.split(r"\s*(?:/|\bper\b)\s*", value, maxsplit=1, flags=re.I)
    return f"{unit_name(left)}/{unit_name(right)}"


def currency(value):
    tag = value.replace("\\", "").strip().casefold()
    return {"$": "USD", "usd": "USD", "rs": "INR", "rs.": "INR", "inr": "INR", "₹": "INR", "£": "GBP",
            "gbp": "GBP", "€": "EUR", "eur": "EUR"}[tag]


def dim_key(dimensions):
    return tuple(sorted((name, exponent) for name, exponent in dimensions.items() if exponent))


def combine_dims(left, right, direction=1):
    dimensions = dict(left)
    for key, exponent in right:
        dimensions[key] = dimensions.get(key, 0) + direction * exponent
    return dim_key(dimensions)


def unit_parse(unit):
    if unit in MEASURE_UNITS:
        dims, scale = MEASURE_UNITS[unit]
        return dim_key(dims), Fraction(scale)
    if "/" in unit:
        top, bottom = unit.split("/", 1)
        topd, tops = unit_parse(top)
        bottomd, bottoms = unit_parse(bottom)
        return combine_dims(topd, bottomd, -1), tops / bottoms
    if "*" in unit:
        left, right = unit.split("*", 1)
        leftd, lefts = unit_parse(left)
        rightd, rights = unit_parse(right)
        return combine_dims(leftd, rightd), lefts * rights
    if unit.endswith("^2"):
        dimensions, scale = unit_parse(unit[:-2])
        return tuple((key, exponent * 2) for key, exponent in dimensions), scale**2
    raise ValueError(f"unknown unit {unit}")


def scalar(value, unit):
    dimensions, scale = unit_parse(unit)
    return Fraction(value) * scale, dimensions


def in_units(value, unit):
    dimensions, scale = unit_parse(unit)
    amount, actual = value
    if actual != dimensions:
        raise ValueError("target dimensions do not match requested units")
    return amount / scale


def expr(operation, left, right):
    return [operation, left, right]


def val(number, unit="1"):
    return ["number", str(Fraction(number)), unit]


def add(a, b): return expr("add", a, b)
def sub(a, b): return expr("sub", a, b)
def mul(a, b): return expr("mul", a, b)
def div(a, b): return expr("div", a, b)
def square(a): return ["pow", a, 2]
def eq(a, b): return {"left": a, "right": b}


def evaluate(tree, values):
    if isinstance(tree, str):
        return values[tree]
    operation, left, right = tree
    if operation == "number":
        return scalar(left, right)
    lhs, ldim = evaluate(left, values)
    if operation == "pow":
        if type(right) is not int or not 0 <= right <= 4:
            raise ValueError("exponent outside support")
        return lhs**right, tuple((key, power * right) for key, power in ldim if right)
    if operation == "sqrt":
        if lhs < 0 or any(power % 2 for _, power in ldim):
            raise ValueError("square root cannot preserve dimensions")
        n, d = isqrt(lhs.numerator), isqrt(lhs.denominator)
        if n*n != lhs.numerator or d*d != lhs.denominator:
            raise ValueError("square root has no rational result")
        return Fraction(n, d), tuple((key, power // 2) for key, power in ldim)
    rhs, rdim = evaluate(right, values)
    if operation in {"add", "sub"}:
        if ldim != rdim:
            raise ValueError("incompatible dimensions")
        return lhs + rhs if operation == "add" else lhs - rhs, ldim
    if operation == "mul":
        return lhs * rhs, combine_dims(ldim, rdim)
    if operation == "div":
        return lhs / rhs, combine_dims(ldim, rdim, -1)
    if operation == "choose":
        if ldim or rdim or not (lhs.denominator == rhs.denominator == 1 and 0 <= rhs <= lhs <= 10000):
            raise ValueError("choose requires bounded nonnegative integer cardinalities")
        return Fraction(comb(int(lhs), int(rhs))), ()
    raise ValueError("unknown expression operation")


def degree(tree, variables):
    if isinstance(tree, str):
        return int(tree in variables)
    operation, left, right = tree
    if operation == "number":
        return 0
    lhs = degree(left, variables)
    if operation in {"pow", "sqrt"}:
        return 2 if lhs else 0
    rhs = degree(right, variables)
    if operation in {"add", "sub"}:
        return max(lhs, rhs)
    if operation == "mul":
        return lhs + rhs
    return 2 if rhs or (operation != "div" and lhs) else lhs


def gaussian(matrix, size):
    rows = [list(row) for row in matrix]
    pivot_row = 0
    for column in range(size):
        candidate = next((idx for idx in range(pivot_row, len(rows)) if rows[idx][column]), None)
        if candidate is None:
            continue
        rows[pivot_row], rows[candidate] = rows[candidate], rows[pivot_row]
        pivot = rows[pivot_row]
        divisor = pivot[column]
        pivot[:] = [item / divisor for item in pivot]
        for idx, row in enumerate(rows):
            if idx != pivot_row and row[column]:
                factor = row[column]
                row[:] = [a - factor*b for a, b in zip(row, pivot)]
        pivot_row += 1
    if any(not any(row[:size]) and row[-1] for row in rows):
        raise ValueError("linear equations inconsistent")
    if pivot_row != size:
        raise ValueError("linear equations do not define a unique solution")
    return [row[-1] for row in rows[:size]]


def compare(operator, left, right):
    if left[1] != right[1]:
        raise ValueError("constraint compares incompatible dimensions")
    a, b = left[0], right[0]
    return {"eq": a == b, "lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}[operator]


def prove_ir(ir):
    """Solve explicit finite domains or unique rational systems, and replay constraints."""
    quantities = ir["quantities"]
    values = {name: scalar(item["value"], item["unit"]) for name, item in quantities.items()}
    variables = ir["variables"]
    equations = ir["equations"]
    constraints = ir["constraints"]
    target_exprs = ir["target_expression"]
    units = ir["target_units"]
    domains = ir["domains"]

    def check_rules(bindings):
        return all(compare(item.get("op", "eq"), evaluate(item["left"], bindings), evaluate(item["right"], bindings))
                   for item in [*equations, *constraints])

    def target(bindings):
        return [in_units(evaluate(tree, bindings), unit) for tree, unit in zip(target_exprs, units)]

    available = None
    if ir.get("enumeration"):
        finite = [range(int(domains[name]["min"]), int(domains[name]["max"]) + 1) for name in variables]
        scanned = prod(len(domain) for domain in finite)
        if not finite or scanned > 50000:
            raise ValueError("finite enumeration exceeds safe verification bound")
        valid = []
        for combination in product(*finite):
            tentative = {**values, **{name: scalar(number, variables[name]["unit"]) for name, number in zip(variables, combination)}}
            if check_rules(tentative):
                valid.append(combination)
        mode = ir["enumeration"]
        if mode not in {"count", "unique", "min", "max"}:
            raise ValueError("unsupported enumeration objective")
        if mode == "count":
            return {"computed": str(len(valid)), "scanned_assignments": scanned, "feasible_assignments": len(valid),
                    "witness": list(valid[0]) if valid else None, "check": "complete_bounded_exact_enumeration"}
        if not valid:
            raise ValueError("no feasible integer assignment")
        if mode == "unique" and len(valid) != 1:
            raise ValueError("integer domain does not admit a unique solution")
        def result_at(combination):
            bindings = {**values, **{name: scalar(number, variables[name]["unit"]) for name, number in zip(variables, combination)}}
            return target(bindings)
        available = valid[0] if mode == "unique" else (min if mode == "min" else max)(valid, key=result_at)
        solution = {name: scalar(number, variables[name]["unit"]) for name, number in zip(variables, available)}
        check = "complete_bounded_exact_enumeration"
    elif variables:
        keys = list(variables)
        initial = {**values, **{name: scalar(0, spec["unit"]) for name, spec in variables.items()}}
        matrix = []
        for equation in equations:
            residual = sub(equation["left"], equation["right"])
            if degree(residual, variables) > 1:
                raise ValueError("unbounded nonlinear solve unsupported")
            origin, dimension = evaluate(residual, initial)
            coeffs = []
            for name in keys:
                point = {**initial, name: scalar(1, variables[name]["unit"])}
                shifted, shifted_dimension = evaluate(residual, point)
                if shifted_dimension != dimension:
                    raise ValueError("equation has dimension-dependent terms")
                coeffs.append(shifted - origin)
            matrix.append([*coeffs, -origin])
        roots = gaussian(matrix, len(keys))
        solution = {name: scalar(number, variables[name]["unit"]) for name, number in zip(keys, roots)}
        check = "unique_exact_linear_solution_with_substitution"
    else:
        solution = {}
        check = "exact_dimension_checked_expression"
    bindings = {**values, **solution}
    for name, domain in domains.items():
        number = in_units(bindings[name], variables[name]["unit"])
        if ((domain.get("integer") and number.denominator != 1) or
            ("min" in domain and number < Fraction(domain["min"])) or
            ("max" in domain and number > Fraction(domain["max"]))):
            raise ValueError("solution violates source quantity domain")
    if not check_rules(bindings):
        raise ValueError("source constraints fail exact substitution")
    results = target(bindings)
    evaluated = []
    for equation in equations:
        lhs, dims = evaluate(equation["left"], bindings)
        rhs, _ = evaluate(equation["right"], bindings)
        evaluated.append({"left_base_value": str(lhs), "right_base_value": str(rhs), "dimensions": list(dims)})
    intermediates = {}
    for key, item in ir.get("intermediate_expressions", {}).items():
        intermediates[key] = str(in_units(evaluate(item["expression"], bindings), item["unit"]))
    return {"computed": str(results[0]) if len(results) == 1 else [str(number) for number in results],
            "evaluated_equations": evaluated, "intermediates": intermediates,
            "solution": {name: str(in_units(value, variables[name]["unit"])) for name, value in solution.items()},
            "check": check, **({"scanned_assignments": scanned, "feasible_assignments": len(valid),
                                 "witness": list(available)} if available is not None else {})}


def source_span(question, start, end):
    return {"start": start, "end": end, "text": question[start:end]}


def split_question(question):
    """Locate a question and detachable options without rewriting any source offsets."""
    if ANSWER_OR_WEB_TAIL.search(question) or len(question) > 1700:
        return None
    start = re.match(r"\A\s*(?:(?:\*\*)?(?:question|example|problem)\s*\d*\s*:(?:\*\*)?\s*)?", question, re.I).end()
    for prefix in (r"(?:\d+[.)]\s+|\d+[.]\d+\s+)", r"-\s+\*\*[^\n?!]{1,28}:\*\*\s+", r"\*\*\s*"):
        match = re.match(prefix, question[start:], re.I)
        if match:
            start += match.end()
    end = len(question.rstrip())
    option = re.search(r"\?\s*(?:\*\*|\s)*(?:(?:\*\*)?(?:possible answers|options?|choices)\s*:?(?:\*\*)?\s*|"
                       r"(?=(?:[-*]\s*)?(?:[A-Ea-e][.):]|\([A-Ea-e1-5]\))\s))", question[start:], re.I)
    if option:
        end = start + option.start() + 1
    else:
        trailing = re.search(r"(?<=\?)\s*(?:[-*]\s*)?asked by [^\n]+\Z", question[start:], re.I)
        if trailing:
            end = start + trailing.start()
    trimmed_end = start + len(question[start:end].rstrip().removesuffix("**").rstrip())
    return question[start:trimmed_end], start


def make_model(question, offset, match, family, params, formulas, output_units, *, equations=(), variables=None,
               domains=None, constraints=(), assumptions=(), semantics="APPLICATION", intermediates=None, enumeration=None,
               extra_spans=(), precision=None):
    target = source_span(question, offset + match.start("target"), offset + match.end("target"))
    condition = source_span(question, offset + match.start(), offset + match.end())
    quantities = {}
    span_by_role = {}
    for role, definition in params.items():
        group, unit, *override = definition
        begin, end = group if isinstance(group, tuple) else match.span(group)
        span = source_span(question, offset + begin, offset + end)
        value = Fraction(override[0]) if override else canonical_num(span["text"])
        item = {"value": str(value), "unit": unit, "span": span}
        quantities[role] = item
        span_by_role[role] = span
    constraint_receipts = [condition, *extra_spans]
    ir = {"schema_version": VERSION, "status": "MODELED", "family": family, "data_scope": semantics,
          "source_id": None, "parameter_spans": span_by_role, "target_span": target, "constraint_spans": constraint_receipts,
          "entities": list(quantities), "quantities": quantities, "variables": variables or {}, "equations": list(equations),
          "constraints": list(constraints), "domains": domains or {}, "assumptions": list(assumptions),
          "target_expression": list(formulas), "target_units": [unit for unit, _ in output_units],
          "output_units": output_units[0][1] if len(output_units) == 1 else [label for _, label in output_units],
          "units": sorted({unit for unit, _ in output_units} | {item["unit"] for item in quantities.values()}),
          "intermediate_expressions": intermediates or {}}
    if enumeration:
        ir["enumeration"] = enumeration
    evidence = prove_ir(ir)
    ir["verification_evidence"] = evidence
    ir["computed"] = evidence["computed"]
    if precision is not None:
        ir["rounding_decimal_places"] = precision
    return ir


def named(unit, label): return ((unit, label),)


def rule(pattern, question):
    return re.fullmatch(pattern, question, re.I | re.S)


def positive(*values):
    if any(canonical_num(value) <= 0 for value in values):
        raise ValueError("physical amount must be positive")


def rates(question, stem, offset):
    # A single stated constant rate, a stated elapsed time, and a distance target.
    speed_subject = r"(?:a[n]?|the) [a-z][a-z -]{1,34}"
    speed_action = r"(?:moves?|travels?|runs?|flies|drives?|walks?|cycles?|covers?|(?:is )?(?:moving|travel(?:l)?ing|running|driving|walking|cycling|flying))"
    distance_goal = r"(?:how far (?:does|will|can|did|would) [^?.]+?\b|(?:find|what (?:is|will be)|calculate) (?:the )?distance(?:\s+(?:travel(?:l)?ed|covered)(?: by [a-z][a-z -]{0,32})?)?)"
    speed_part = rf"(?:at|with) (?:a (?:constant |uniform )?speed of )?(?P<speed>{RATIONAL})\s*(?P<velocity_unit>{SPEED})"
    duration_part = rf"(?:in|for|over) (?P<time>{RATIONAL})\s*(?P<duration_unit>{TIME})"
    patterns = (
        rf"(?:if )?{speed_subject} {speed_action} {speed_part}(?: on (?:a|the) [\w -]{{1,32}})?[,.!?]\s*(?P<target>{distance_goal}(?: (?:travel|go|move|cover))? {duration_part}\?)",
        rf"(?:if )?{speed_subject} {speed_action} {speed_part} {duration_part}[,.]\s*(?P<target>{distance_goal}[?.])",
        rf"(?P<target>how far (?:does|will|can|did|would) {speed_subject} (?:travel|go|move) {duration_part} (?:if it (?:travels?|moves?|drives?)|when (?:travel(?:l)?ing|moving)) {speed_part}\?)",
    )
    for pattern in patterns:
        m = rule(pattern, stem)
        if m:
            positive(m['speed'], m['time']); spd = speed_name(m['velocity_unit']); length = spd.split('/')[0]
            return make_model(question, offset, m, 'constant_speed_distance', {'speed': ('speed', spd), 'duration': ('time', unit_name(m['duration_unit']))},
                              (mul('speed','duration'),), named(length,LENGTH[length][1]))
    m = rule(rf"{speed_subject} {speed_action} (?:a distance of )?(?P<distance>{RATIONAL})\s*(?P<length_unit>{LEN}) {duration_part}[,.]\s*"
             r"(?P<target>(?:what (?:is|was) (?:its|the)|(?:find|calculate) (?:its|the)) (?:average )?speed(?: of [a-z -]{1,30})?[?.])", stem)
    if m:
        positive(m['distance'], m['time']); length, duration = unit_name(m['length_unit']), unit_name(m['duration_unit']); unit=f'{length}/{duration}'
        return make_model(question, offset, m, 'average_speed_single_leg', {'distance': ('distance',length),'duration': ('time',duration)},
                          (div('distance','duration'),), named(unit,f'{LENGTH[length][1]} per {DURATION[duration][1].rstrip("s")}'))
    m = rule(rf"(?:if )?(?P<workers>{NAT}) {PEOPLE} (?:can |would )?(?:complete|finish|do|build|paint|dig) (?:a |the )?(?:piece of work|work|job|task|project|wall|house|ditch|trench) in (?P<days>{RATIONAL})\s*(?P<tu>{TIME})[,.]\s*"
             rf"(?P<target>(?:in )?how (?:many (?P<wanted>{TIME})|long) (?:will|can|would) (?P<new>{NAT}) {PEOPLE} (?:complete|finish|do|build|paint|dig|take to (?:complete|finish|do)) (?:the )?(?:same |this )?(?:piece of work|work|job|task|project|wall|house|ditch|trench)\?)", stem)
    if m:
        positive(m['workers'],m['days'],m['new']); time=unit_name(m['tu']); target=unit_name(m['wanted']) if m['wanted'] else time
        return make_model(question, offset, m, 'equal_work_inverse_group_size', {'workers': ('workers','1'), 'duration': ('days',time), 'new_workers': ('new','1')},
                          (div(mul('workers','duration'),'new_workers'),), named(target,DURATION[target][1]),
                          assumptions=('constant_and_equal_worker_productivity_for_same_job',))
    m = rule(rf"(?P<a>[a-z][\w-]{{0,22}}) (?:can |could )?(?:complete|finish|do) (?:a|one|the) (?:piece of )?(?:work|job|task|project) in (?P<first>{RATIONAL})\s*(?P<u1>{TIME})[.;,]\s*"
             rf"(?:and\s+)?(?P<b>[a-z][\w-]{{0,22}}) (?:alone )?(?:can |could )?(?:(?:complete|finish|do) (?:the )?(?:same |it |a )?(?:work|job|task|project)?\s*)?(?:in|takes) (?P<second>{RATIONAL})\s*(?P<u2>{TIME})[.;,]\s*"
             rf"(?P<target>how (?:long|many (?P<u3>{TIME})) (?:will|would|do|can) (?:it take (?:them|the two) to (?:finish|complete|do) (?:the )?(?:work|job|task|project) working together|they (?:take to )?(?:finish|complete|do) (?:the )?(?:work|job|task|project) (?:if they )?(?:work|working) together|(?:they|both) take together)\?)", stem)
    if m and m['a'].casefold()!=m['b'].casefold():
        positive(m['first'],m['second']); u1,u2=unit_name(m['u1']),unit_name(m['u2']); unit=unit_name(m['u3']) if m['u3'] else u1
        rate = add(div(val(1),'a_duration'),div(val(1),'b_duration'))
        return make_model(question, offset, m, 'additive_work_rates', {'a_duration': ('first',u1), 'b_duration': ('second',u2)},
                          (div(val(1),rate),), named(unit,DURATION[unit][1]),
                          assumptions=('constant_and_additive_work_rates',), intermediates={'total_rate_per_unit': {'expression': rate, 'unit':f'1/{unit}'}})
    m=rule(rf"(?P<a>[a-z]+) and (?P<b>[a-z]+) can complete (?:a |the )?(?:piece of )?work in (?P<t1>{RATIONAL})\s*(?P<u1>{TIME})\.\s*"
           rf"(?P=b) and (?P<c>[a-z]+) can complete the same work in (?P<t2>{RATIONAL})\s*(?P<u2>{TIME})\.\s*"
           rf"(?P=c) and (?P=a) can complete (?:it|the same work) in (?P<t3>{RATIONAL})\s*(?P<u3>{TIME})\.\s*"
           r"(?P<target>how (?:many days|long) will it take for (?:[a-z]+, [a-z]+,? and [a-z]+|them) (?:combined |working )?together to complete (?:it|the same (?:amount of )?work)\?)",stem)
    if m and len({m['a'].casefold(),m['b'].casefold(),m['c'].casefold()})==3:
        positive(m['t1'],m['t2'],m['t3']); units=tuple(unit_name(m[i]) for i in ('u1','u2','u3')); unit='day' if 'days' in m['target'].casefold() else units[0]
        specs={letter: {'unit':f'1/{unit}'} for letter in ('a_rate','b_rate','c_rate')}
        domains={letter:{'min':'0'} for letter in specs}
        equations=[eq(add(a,b),div(val(1),c)) for a,b,c in (('a_rate','b_rate','first_pair'),('b_rate','c_rate','second_pair'),('c_rate','a_rate','third_pair'))]
        return make_model(question, offset, m, 'pairwise_work_rate_system', dict(zip(('first_pair','second_pair','third_pair'),zip(('t1','t2','t3'),units))),
                          (div(val(1),add(add('a_rate','b_rate'),'c_rate')),), named(unit,DURATION[unit][1]), variables=specs,
                          domains=domains,equations=equations,assumptions=('constant_and_additive_work_rates',))
    m=rule(rf"a [a-z][a-z -]{{2,35}} vibrates with a frequency of (?P<hz>{RATIONAL})\s*Hz\.\s*(?:if )?(?:the )?speed of sound(?: in air)? is (?P<speed>{RATIONAL})\s*(?P<sp>{SPEED})[,;]\s*"
           r"(?P<target>what is the distance (?:the )?sound travels when the [a-z][a-z -]{2,30} makes (?P<count>\d+) oscillations\?)",stem)
    if m:
        positive(m['hz'],m['speed'],m['count']); speed=speed_name(m['sp']); distance=speed.split('/')[0]
        return make_model(question,offset,m,'oscillation_distance',{'frequency':('hz','Hz'),'speed':('speed',speed),'oscillations':('count','1')},
                          (mul('speed',div('oscillations','frequency')),),named(distance,LENGTH[distance][1]),
                          intermediates={'elapsed_seconds': {'expression': div('oscillations','frequency'),'unit':'s'}})
    m=rule(rf"a sound wave travels(?: through [a-z -]+?)? at (?:a speed of )?(?P<speed>{RATIONAL})\s*(?P<sp>{SPEED})[.]\s*"
           rf"if (?:the )?wavelength (?:of the (?:sound )?wave )?is (?P<wave>{RATIONAL})\s*(?P<du>{LEN}),\s*(?P<target>what is the frequency (?:of the (?:sound )?wave)?\?)",stem)
    if m:
        positive(m['speed'],m['wave'])
        return make_model(question,offset,m,'wave_frequency',{'speed':('speed',speed_name(m['sp'])),'wavelength':('wave',unit_name(m['du']))},
                          (div('speed','wavelength'),),named('Hz','Hz'))
    accel_units=rf"(?P<acceleration_length>{LEN})\s*(?:/|per )(?P<acceleration_time>{TIME})\s*(?:\^\s*2|²|squared)"
    m=rule(rf"{speed_subject} (?:starting from rest(?: on [a-z -]{{1,32}})? |starts from rest and |initially at rest )"
           rf"accelerates(?: in a straight line)? at (?:a (?:constant|uniform) (?:rate|acceleration) of )?(?P<a>{RATIONAL})\s*{accel_units} {duration_part}[.]\s*"
           r"(?P<target>how far (?:does|will|did) [^?.]+? (?:travel|move)(?: during this time)?\?)",stem)
    if m:
        positive(m['a'],m['time']); length=unit_name(m['acceleration_length']); time=unit_name(m['acceleration_time']); u=f'{length}/{time}^2'
        return make_model(question,offset,m,'distance_from_uniform_acceleration_at_rest',{'acceleration':('a',u),'duration':('time',unit_name(m['duration_unit']))},
                          (mul(val(Fraction(1,2)),mul('acceleration',square('duration'))),),named(length,LENGTH[length][1]))
    delta_time = rf"(?P<t>{RATIONAL})\s*(?P<u>{TIME})"
    m=rule(rf"(?:what is|find|calculate) (?P<target>the (?:average )?speed of {speed_subject}) (?:that )?{speed_action} (?:a distance of )?(?P<d>{RATIONAL})\s*(?P<lu>{LEN}) in {delta_time}[?.]",stem)
    if m:
        positive(m['d'],m['t']); d,t=unit_name(m['lu']),unit_name(m['u']); unit=f'{d}/{t}'
        return make_model(question,offset,m,'average_speed_single_leg',{'distance':('d',d),'duration':('t',t)},(div('distance','duration'),),
                          named(unit,f'{LENGTH[d][1]} per {DURATION[t][1].rstrip("s")}'))
    return None


def ratios_and_geometry(question, stem, offset):
    name = r"[a-z][\w'’\-]{0,24}"
    m=rule(rf"(?:in (?:a|the) class,? )?there are (?P<a>{NAT}) (?P<group1>{COUNT_NAMES}) and (?P<b>{NAT}) (?P<group2>{COUNT_NAMES})(?: in (?:a|the) class)?[.]\s*"
           r"(?P<target>what fraction of (?:the class|all (?:of them|the people|the students)|the total) (?:are|is) (?P=group1)(?:,? and what fraction are (?P=group2))?\?)",stem)
    if m and m['group1'].casefold()!=m['group2'].casefold():
        positive(m['a'],m['b']); total=add('group_a','group_b'); both='and what fraction' in m['target'].casefold(); terms=(div('group_a',total),div('group_b',total)) if both else (div('group_a',total),)
        return make_model(question,offset,m,'group_fraction_of_total',{'group_a':('a','1'),'group_b':('b','1')},terms,
                          tuple(('1','proportion') for _ in terms),intermediates={'total': {'expression':total,'unit':'1'}})
    m=rule(rf"(?:when {name} goes [\w -]{{1,28}},? (?:he|she)|{name}) (?:rests|takes a break for) (?P<a>{RATIONAL})\s*(?P<u1>{TIME}) for every (?P<b>{RATIONAL})\s*(?P<u2>{TIME}) (?:that (?:he|she) [a-z]+|of [a-z]+)[.]\s*"
           rf"if (?:his|her|[a-z'’]+) combined time is (?P<total>{RATIONAL})\s*(?P<u3>{TIME}),\s*(?P<target>how (?:many (?P<u4>{TIME})|long) (?:does|did|will) (?:he|she|{name}) rest\?)",stem)
    if m:
        positive(m['a'],m['b'],m['total']); u1,u2,u3=(unit_name(m[n]) for n in ('u1','u2','u3')); u4=unit_name(m['u4']) if m['u4'] else u1
        return make_model(question,offset,m,'combined_time_ratio',{'rest':('a',u1),'active':('b',u2),'total_time':('total',u3)},
                          (mul('total_time',div('rest',add('rest','active'))),),named(u4,DURATION[u4][1]))
    m=rule(rf"(?:a (?:class|group|collection|set|bag|box) contains|there are) (?P<p>{NAT}) (?P<item>{COUNT_NAMES})[.]\s*"
           rf"(?:(?:they are|the [a-z]+ are) placed|(?:he|she|{name}) (?:puts|places|arranges)) (?P<q>{NAT}) (?P=item) (?:on (?:each|every)|in (?:each|every)|per) (?P<container>{COUNT_NAMES})[.]\s*"
           r"(?P<target>(?:on )?how many (?P<asked>[a-z]+) (?:are (?:there|used|needed)|does (?:he|she|[a-z]+) (?:put|place|arrange) (?:the )?[a-z]+|will (?:he|she|they|[a-z]+) (?:use|need))\?)",stem)
    if not m:
        m=rule(rf"{name} has (?P<p>{NAT}) (?P<item>{COUNT_NAMES})[.]\s*(?:he|she|{name}) (?:puts|places|arranges) (?P<q>{NAT}) (?P=item) (?:on|in) (?:each|every) (?P<container>{COUNT_NAMES})[.]\s*"
               r"(?P<target>(?:on |in )?how many (?P<asked>[a-z]+) (?:does (?:he|she|[a-z]+) (?:put|place|arrange) (?:the )?[a-z]+|are (?:there|used|needed))\?)",stem)
    if m and m['container'].casefold().rstrip('s')==m['asked'].casefold().rstrip('s'):
        a,b=canonical_num(m['p']),canonical_num(m['q'])
        if a.denominator==b.denominator==1 and a>=0 and b>0 and (a/b).denominator==1:
            return make_model(question,offset,m,'equal_groups_count',{'total_items':('p','1'),'items_per_group':('q','1')},
                              (div('total_items','items_per_group'),),named('1',m['asked'].casefold()))
    m=rule(rf"(?:calculate|find|what is) (?P<target>the length of (?:a|the) [a-z ]{{1,30}} in a scale drawing) if the actual [a-z ]{{1,26}} is (?P<a>{RATIONAL})\s*(?P<lu>{LEN}) long and (?:the )?scale is (?P<d>{NUM})\s*(?::|to)\s*(?P<r>{NUM})[.?]",stem)
    if m:
        positive(m['a'],m['d'],m['r']); unit=unit_name(m['lu'])
        return make_model(question,offset,m,'drawing_length_scale_ratio',{'actual_length':('a',unit),'drawing_ratio':('d','1'),'actual_ratio':('r','1')},
                          (mul('actual_length',div('drawing_ratio','actual_ratio')),),named(unit,LENGTH[unit][1]))
    m=rule(rf"(?:find|calculate|what is) (?P<target>the perimeter of (?:a|the) rectangle) (?:whose|if its) length is (?P<a>{RATIONAL})\s*(?P<u1>{LEN}) and (?:a |its |the )?diagonal is (?P<b>{RATIONAL})\s*(?P<u2>{LEN})[.?]",stem)
    if m:
        positive(m['a'],m['b']); unit=unit_name(m['u1']); side=['sqrt',sub(square('diagonal'),square('length')),None]
        return make_model(question,offset,m,'rectangle_perimeter_from_diagonal',{'length':('a',unit),'diagonal':('b',unit_name(m['u2']))},
                          (mul(val(2),add('length',side)),),named(unit,LENGTH[unit][1]),
                          constraints=({'op':'gt','left':'diagonal','right':'length'},),intermediates={'width':{'expression':side,'unit':unit}})
    dim_one=rf"(?P<a>{RATIONAL})\s*(?P<u1>{LEN})"; dim_two=rf"(?P<b>{RATIONAL})\s*(?P<u2>{LEN})"
    geometry_target=r"(?P<target>(?:what is|find|calculate|determine) (?:the |its )?(?P<kind>area|perimeter)(?: of (?:the|this) [a-z -]+)?[?.])"
    rectangle = r"(?:rectangle|rectangular [a-z -]{2,30})"
    m=rule(rf"(?:a |the )?{rectangle} (?:is|has a length of|measures) {dim_one}(?: long)? (?:and|by) (?:a width of )?{dim_two}(?: wide)?[,.]\s*{geometry_target}",stem)
    if not m:
        m=rule(rf"(?:the )?length of (?:a |the ){rectangle} is {dim_one} and (?:the|its) width is {dim_two}[.]\s*{geometry_target}",stem)
    if not m:
        m=rule(rf"(?P<target>(?:find|calculate|determine|what is) the (?P<kind>area|perimeter) of (?:a|the) {rectangle}) "
               rf"(?:that is|measuring|whose dimensions are|with dimensions|with sides equal to|with a length of) {dim_one}(?: long)? (?:by|and|×|x) (?:a width of )?{dim_two}(?: wide)?[?.]",stem)
    if m:
        positive(m['a'],m['b']); unit=unit_name(m['u1']); area=m['kind'].casefold()=='area'
        return make_model(question,offset,m,'rectangle_area' if area else 'rectangle_perimeter',{'length':('a',unit),'width':('b',unit_name(m['u2']))},
                          (mul('length','width') if area else mul(val(2),add('length','width')),),
                          named(f'{unit}^2' if area else unit,('square ' if area else '')+LENGTH[unit][1]))
    m=rule(rf"(?P<target>(?:find|calculate|determine|what (?:are|is)) the (?P<first>area|perimeter) and (?P<second>area|perimeter) of (?:a|the) {rectangle}) "
           rf"(?:that is|measuring|whose dimensions are|with dimensions|with sides equal to) {dim_one}(?: long)? (?:by|and|×|x) {dim_two}(?: wide)?[?.]",stem)
    if m and m['first'].casefold()!=m['second'].casefold():
        positive(m['a'],m['b']); unit=unit_name(m['u1']); length=LENGTH[unit][1]
        expressions={'area':mul('length','width'),'perimeter':mul(val(2),add('length','width'))}
        labels={'area':(f'{unit}^2','square '+length),'perimeter':(unit,length)}
        requested=[m[key].casefold() for key in ('first','second')]
        return make_model(question,offset,m,'rectangle_area_perimeter',{'length':('a',unit),'width':('b',unit_name(m['u2']))},
                          tuple(expressions[key] for key in requested),tuple(labels[key] for key in requested))
    m=rule(rf"(?:a|the) rectangle has a length that is (?P<times>twice|thrice|{NAT}\s+times) its width[.]\s*"
           rf"if (?:the )?perimeter(?: of (?:the )?rectangle)? is (?P<p>{RATIONAL})\s*(?P<u>{LEN}),\s*"
           r"(?P<target>(?:find|calculate|determine|what are) (?:its|the) dimensions[?.])",stem)
    if m:
        positive(m['p']); key=m['times'].casefold(); k={'twice':2,'thrice':3}.get(key)
        k=canonical_num(key.removesuffix(' times')) if k is None else k
        if k<=0: raise ValueError('rectangle aspect ratio is not positive')
        u=unit_name(m['u']); units=(u,LENGTH[u][1]); variables={'length':{'unit':u},'width':{'unit':u}}
        return make_model(question,offset,m,'rectangle_dimensions_from_ratio_and_perimeter',{'ratio':('times','1',k),'perimeter':('p',u)},
                          tuple(variables),(units,units),variables=variables,domains={k:{'min':'0'} for k in variables},
                          equations=(eq(mul(val(2),add('length','width')),'perimeter'),eq('length',mul('ratio','width'))))
    coord = lambda i: rf"(?:\\\()?\s*\(\s*(?P<x{i}>{SIGNED})\s*,\s*(?P<y{i}>{SIGNED})\s*\)\s*(?:\\\))?"
    m=rule(rf"(?:{name} is (?:building|drawing) a rectangular [a-z]{{2,14}} in [a-z ']+? and is planning out the design on a coordinate plane where each unit represents |on a coordinate plane where each unit represents )"
           rf"(?P<scale>{RATIONAL})\s*(?P<lu>{LEN})[.]\s*(?:the vertices of (?:the|her|his) [a-z]+ are|the vertices are) "
           rf"{coord(0)},\s*{coord(1)},\s*{coord(2)},?\s*and\s*{coord(3)}[.]\s*"
           r"(?P<target>(?:find|calculate|determine|what is) (?:the )?(?P<kind>area|perimeter)(?: of (?:the|this) [a-z]+)?[?.]|"
           r"(?:he|she|they) needs? to figure out the (?P<kind2>area|perimeter) of (?:her|his|their|the) [a-z]+ in order to decide how much [a-z]+ to buy[.])",stem)
    if m:
        positive(m['scale']); coords=[(canonical_num(m[f'x{i}']),canonical_num(m[f'y{i}'])) for i in range(4)]
        xs,ys=({pair[k] for pair in coords} for k in (0,1)); a,b=sorted(xs); c,d=sorted(ys)
        if len(set(coords))!=4 or set(coords)!={(x,y) for x in xs for y in ys}:
            raise ValueError('coordinates do not give four axis-aligned rectangle vertices')
        lo_x,hi_x,lo_y,hi_y = (next(i for i, pair in enumerate(coords) if pair[key]==value) for key,value in ((0,a),(0,b),(1,c),(1,d)))
        params={f'{axis}{i}':(f'{axis}{i}','1') for i in range(4) for axis in ('x','y')}
        unit=unit_name(m['lu']); params['axis_scale']=('scale',unit)
        width=mul(sub(f'x{hi_x}',f'x{lo_x}'),'axis_scale'); height=mul(sub(f'y{hi_y}',f'y{lo_y}'),'axis_scale'); area=(m['kind'] or m['kind2']).casefold()=='area'
        return make_model(question,offset,m,'coordinate_rectangle_area' if area else 'coordinate_rectangle_perimeter',params,
                          (mul(width,height) if area else mul(val(2),add(width,height)),),named(f'{unit}^2' if area else unit,('square ' if area else '')+LENGTH[unit][1]),
                          intermediates={'width':{'expression':width,'unit':unit},'height':{'expression':height,'unit':unit}})
    group = r"[a-z]+(?: [a-z]+){0,3}"
    m=rule(rf"(?:a |the )?[a-z'’]+(?: [a-z'’]+){{0,3}} (?:consists of|has) (?P<g1>{group}),\s*(?P<g2>{group}),? and (?P<g3>{group}) in the ratio (?P<n1>\d+)\s*:\s*(?P<n2>\d+)\s*:\s*(?P<n3>\d+)[.]\s*"
           rf"(?P<target>how many (?:[a-z]+ )?(?:are )?(?:either )?(?P<req1>{group}) or (?P<req2>{group}) if (?:there are|(?:the )?[a-z]+ has) (?:a total of )?(?P<total>{NAT})(?: [a-z]+)?\?)",stem)
    if m:
        components={m[f'g{i}'].casefold(): f'part_{i}' for i in range(1,4)}; targets=[m[key].casefold() for key in ('req1','req2')]
        p=[canonical_num(m[f'n{i}']) for i in range(1,4)]; total=canonical_num(m['total'])
        if len(components)!=3 or len(set(targets))!=2 or any(key not in components for key in targets) or min(p)<=0 or (total/sum(p)).denominator!=1:
            raise ValueError('categories or integer group size are inconsistent')
        all_parts=add(add('part_1','part_2'),'part_3'); selected=add(*(components[key] for key in targets)); group_size=div('total',all_parts)
        return make_model(question,offset,m,'ratio_groups_combined_part',{'total':('total','1'),**{f'part_{i}':(f'n{i}','1') for i in range(1,4)}},
                          (mul(group_size,selected),),named('1','people'),intermediates={'one_part':{'expression':group_size,'unit':'1'}})
    m=rule(rf"(?:the )?ages of (?P<person_a>{name}) and (?P<person_b>{name}) are in the ratio (?P<a>\d+)\s*(?::|to)\s*(?P<b>\d+)[.]\s*"
           rf"(?P<shift>{NAT}) years? (?:later|from now|hence),? the sum of their ages will be (?P<total>{NAT}) years?[.]\s*"
           r"(?P<target>(?:what are|find|calculate) their (?:present|current) ages[?.])",stem)
    if m and m['person_a'].casefold()!=m['person_b'].casefold():
        positive(m['a'],m['b'],m['shift'],m['total']); present=sub('future_total',mul(val(2),'years_delta'))
        left=mul(present,div('first_part',add('first_part','second_part'))); right=sub(present,left)
        return make_model(question,offset,m,'present_ages_ratio_with_future_total',{'first_part':('a','1'),'second_part':('b','1'),'years_delta':('shift','1'),'future_total':('total','1')},
                          (left,right),(('1','years'),)*2,constraints=({'op':'gt','left':present,'right':val(0)},),
                          intermediates={'present_total':{'expression':present,'unit':'1'}})
    m=rule(rf"(?:over the summer,? )?[a-z][a-z'-]+ played (?P<activity>[a-z ]{{2,35}}) (?P<a>{RATIONAL})(?: an?)? (?P<u1>{TIME}) per day[.]\s*"
           rf"when school began(?: in the fall)?,? (?:he|she|they) (?:was |were )?(?:only allowed to play|played)(?: (?P=activity))? (?:for )?(?P<b>{RATIONAL})(?: an?)? (?P<u2>{TIME}) per day[.]\s*"
           r"(?P<target>what is the percent(?:age)? decrease\?)(?:\s*round to the nearest percent[.])?",stem)
    if m:
        positive(m['a'],m['b']); a,b=unit_name(m['u1']),unit_name(m['u2']); decrease=div(sub('first','second'),'first')
        return make_model(question,offset,m,'percentage_change_daily_duration',{'first':('a',a),'second':('b',b)},
                          (decrease,),named('percent','percent'),constraints=({'op':'ge','left':'first','right':'second'},),
                          precision=0 if re.search(r'round to the nearest percent',stem,re.I) else None)
    return None


def finance_and_percent(question, stem, offset):
    code = r"(?:[a-z][\w'’\-]*(?:\s+[a-z][\w'’\-]*){0,6})"
    money1 = rf"(?P<c1>{MONEY})(?P<a>{SIGNED})"; money2 = rf"(?P<c2>{MONEY})(?P<b>{SIGNED})"
    m=rule(rf"(?P<target>what is the percent(?:age)? (?P<direction>increase|decrease|change) from (?P<a>{RATIONAL}) to (?P<b>{RATIONAL})\?)",stem)
    if m:
        a,b=canonical_num(m['a']),canonical_num(m['b']); direction=m['direction'].casefold()
        if a<=0 or b<0 or (direction=='increase' and b<a) or (direction=='decrease' and b>a):
            raise ValueError('percent base or direction is inconsistent')
        difference=sub('new','original') if direction!='decrease' else sub('original','new')
        return make_model(question,offset,m,'percentage_change_bare',{'original':('a','1'),'new':('b','1')},
                          (div(difference,'original'),),named('percent','percent'),semantics='MATHEMATICAL_CONTROL')
    m=rule(rf"(?:the )?(?:price|cost)(?: of (?:a|an|the|this) (?P<object>{code}))? (?:is|was|increased|decreased|changed|rose|fell|went (?:up|down))(?: originally)? (?:from )?{money1}(?: to |[.;]\s*(?:it|the (?:price|cost)) (?:is|was|now is|is now|rose to|fell to)) {money2}[.]\s*"
           r"(?P<target>what (?:is|was) the percent(?:age)? (?P<direction>increase|decrease|change)(?: in (?:the )?price)?\?)",stem)
    if m and currency(m['c1'])==currency(m['c2']):
        a,b=canonical_num(m['a']),canonical_num(m['b']); direction=m['direction'].casefold(); unit=currency(m['c1'])
        if a<=0 or b<0 or (direction=='increase' and b<a) or (direction=='decrease' and b>a):
            raise ValueError('money or percentage direction is inconsistent')
        difference=sub('current_price','original_price') if direction!='decrease' else sub('original_price','current_price')
        return make_model(question,offset,m,'percentage_price_change',{'original_price':('a',unit),'current_price':('b',unit)},
                          (div(difference,'original_price'),),named('percent','percent'))
    m=rule(rf"(?:a[n]?|the) {code} (?:originally |regularly |normally )?(?:costs?|was priced at|is priced at|lists? at|sells? for) {money1}[.]\s*"
           rf"(?:it is|it was|the (?:price|cost) is|the (?:price|cost) was) (?:on sale (?:at|with) (?:a )?|reduced by |increased by |marked (?:down|up) (?:by )?|discounted by )(?P<p>{NUM})\s*(?:\\?%|percent)(?: discount)?[.]\s*"
           r"(?P<target>what is the (?:new|sale|discounted|resulting|final) (?:price|cost)\?)",stem)
    if not m:
        m=rule(rf"(?:a[n]?|the) {code} (?:originally |regularly |normally )?(?:costs?|was priced at|is priced at|lists? at|sells? for) {money1}[.]\s*"
               rf"(?P<target>what (?:is|will be) (?:the |its )?(?:sale|new|discounted|final) (?:price|cost) (?:after|with) (?:a[n]? )?(?P<p>{NUM})\s*(?:\\?%|percent) (?:discount|increase|decrease|markup|markdown)\?)",stem)
    if m:
        unit=currency(m['c1']); p=canonical_num(m['p']); price=canonical_num(m['a']); direction='increase' if re.search(r'\b(?:increas\w*|markup|marked up)\b',stem,re.I) else 'decrease'
        if price<=0 or p<0 or (direction=='decrease' and p>100): raise ValueError('invalid price or percent domain')
        factor=add(val(1),'rate') if direction=='increase' else sub(val(1),'rate')
        return make_model(question,offset,m,'percentage_price_adjustment',{'original_price':('a',unit),'rate':('p','percent')},
                          (mul('original_price',factor),),named(unit,MONEY_LABELS[unit]))
    m=rule(rf"{code} is selling {code} for (?:\\\()?\s*(?P<current>{RATIONAL})(?:\s*\\\))? of a dollar,? which is a (?:decrease|increase) of (?:\\\()?\s*(?P<change>{RATIONAL})(?:\s*\\\))? of the original price[.]\s*"
           r"(?P<target>what was the original price\?)",stem)
    if m:
        positive(m['current'],m['change']); rate=canonical_num(m['change']); down='decrease' in stem.casefold()
        if down and rate>=1: raise ValueError('decrease consumes full price')
        factor=sub(val(1),'rate') if down else add(val(1),'rate')
        return make_model(question,offset,m,'original_price_after_fractional_change',{'current_price':('current','USD'),'rate':('change','1')},
                          (div('current_price',factor),),named('USD','dollars'))
    count_group=r"(?:boys|girls|men|women)"
    m=rule(rf"(?P<part>{NUM})\s*(?:\\?%|percent) of (?:the )?(?:students|people|members|children)(?: in [a-z -]{{1,30}})? (?:are|were) (?P<wanted>{count_group})[.]\s*"
           rf"if (?:the )?(?:number of (?P<other>{count_group}) (?:is|was) (?P<num>{NAT})|(?:there are|there were) (?P<num2>{NAT}) (?P<other2>{count_group})),\s*"
           r"(?P<target>how many (?P=wanted) (?:are|were) there(?: in [a-z -]{1,28})?\?)",stem)
    if m:
        opposite={'boys':'girls','girls':'boys','men':'women','women':'men'}; wanted=m['wanted'].casefold(); other=(m['other'] or m['other2']).casefold()
        p=canonical_num(m['part']); n=canonical_num(m['num'] or m['num2']); result=n*p/(100-p) if p<100 else None
        if opposite[wanted]!=other or not (0<p<100 and n>0 and n.denominator==1 and result.denominator==1): raise ValueError('population category or integer constraint not established')
        return make_model(question,offset,m,'complementary_group_percentage',{'percentage':('part','percent'),'other_count':('num' if m['num'] else 'num2','1')},
                          (mul('other_count',div('percentage',sub(val(1),'percentage'))),),named('1',wanted),
                          assumptions=('the_two_named_categories_exhaust_the_exercise_population',))
    m=rule(rf"(?:the )?profit (?:obtained |made )?(?:by |from )?selling (?:an?|the) {code} for {money1} is (?P<times>twice|thrice|{NAT}\s+times) (?:the )?loss (?:obtained |made )?(?:by |from )?selling (?:it|the same [a-z]+) for {money2}[.]\s*"
           r"(?P<target>what is the (?:cost price|original cost)(?: of (?:the )?[a-z]+)?\?)",stem)
    if m and currency(m['c1'])==currency(m['c2']):
        unit=currency(m['c1']); k={'twice':2,'thrice':3}.get(m['times'].casefold()); k=canonical_num(m['times'].removesuffix(' times')) if k is None else k
        a,b=canonical_num(m['a']),canonical_num(m['b'])
        if not (a>b>0 and k>0): raise ValueError('prices cannot realize stated profit and loss')
        return make_model(question,offset,m,'cost_price_linked_profit_loss',{'profit_sale':('a',unit),'loss_sale':('b',unit),'profit_to_loss':('times','1',k)},
                          ('cost',),named(unit,MONEY_LABELS[unit]),variables={'cost':{'unit':unit}},
                          equations=(eq(sub('profit_sale','cost'),mul('profit_to_loss',sub('cost','loss_sale'))),),
                          domains={'cost':{'min':str(b),'max':str(a)}})
    m=rule(rf"(?:a[n]?|the) {code} (?:borrowed|invested) {money1} (?:from two (?:people|persons|lenders)|in two (?:accounts|investments))[.]\s*"
           rf"(?:he|she|they|the person) (?:paid|received|earned) (?P<r1>{NUM})\s*(?:\\?%|percent) interest per annum (?:to|from) one and (?P<r2>{NUM})\s*(?:\\?%|percent) interest per annum (?:to|from) the other[.]\s*"
           rf"(?:in the first year,? )?(?:he|she|they) (?:paid|received|earned) (?:a )?total interest of {money2}[.]\s*(?P<target>how much did (?:he|she|they) (?:borrow|invest) at each rate\?)",stem)
    if m and currency(m['c1'])==currency(m['c2']):
        unit=currency(m['c1']); t=canonical_num(m['a']); low,high=canonical_num(m['r1']),canonical_num(m['r2'])
        if t<=0 or low<0 or high<0 or low==high: raise ValueError('distinct nonnegative interest rates required')
        variables={key:{'unit':unit} for key in ('first_principal','second_principal')}
        equations=(eq(add('first_principal','second_principal'),'total'),eq(add(mul('first_principal','rate_first'),mul('second_principal','rate_second')),'interest'))
        return make_model(question,offset,m,'weighted_interest_linear_system',{'total':('a',unit),'interest':('b',unit),'rate_first':('r1','percent'),'rate_second':('r2','percent')},
                          tuple(variables),((unit,MONEY_LABELS[unit]),)*2,variables=variables,equations=equations,
                          domains={key:{'min':'0','max':str(t)} for key in variables})
    m=rule(rf"(?:at the end of {NAT} days,? )?(?:a |the )?stock (?:was selling at|was worth|closed at) {money1} per share[.]\s*"
           rf"there had been a (?P<op1>gain|loss) of (?P<c1x>{MONEY})(?P<x>{SIGNED}), a (?P<op2>gain|loss) of (?P<c2x>{MONEY})(?P<y>{SIGNED}), and a (?P<op3>gain|loss) of (?P<c3x>{MONEY})(?P<z>{SIGNED})[.]\s*"
           r"(?P<target>what was the (?:price per share|share price) at the beginning\?)",stem)
    if m and len({currency(m[key]) for key in ('c1','c1x','c2x','c3x')})==1:
        unit=currency(m['c1']); positive(m['a'],m['x'],m['y'],m['z']); p={item:(item,unit,canonical_num(m[item])*(1 if m[f'op{i}'].casefold()=='gain' else -1)) for i,item in enumerate('xyz',1)}
        opening=sub('closing',add(add('x','y'),'z'))
        return make_model(question,offset,m,'reversed_signed_price_changes',{'closing':('a',unit),**p},(opening,),named(unit,f'{MONEY_LABELS[unit]} per share'),
                          constraints=({'op':'gt','left':opening,'right':val(0,unit)},))
    m=rule(rf"(?:a |the )?(?:sum (?:of )?|principal (?:of )?|loan (?:of )?)?{money1} (?:amounts to|becomes|grows to) {money2} in (?P<t>{NAT}) years? (?:at the rate of|at|with) simple interest[.]\s*"
           r"(?P<target>(?:what is|what was|find|calculate|determine) the (?:annual )?(?:rate of interest|interest rate)\?)",stem)
    if m and currency(m['c1'])==currency(m['c2']):
        positive(m['a'],m['b'],m['t']); unit=currency(m['c1']); a,b=canonical_num(m['a']),canonical_num(m['b'])
        if b<a: raise ValueError('inconsistent initial and final loan values')
        return make_model(question,offset,m,'simple_interest_rate',{'principal':('a',unit),'final_amount':('b',unit),'years':('t','1')},
                          (div(sub('final_amount','principal'),mul('principal','years')),),named('percent','percent'),
                          intermediates={'total_interest':{'expression':sub('final_amount','principal'),'unit':unit}})
    m=rule(rf"(?:a |the )?(?:sum of |principal of |loan of )?{money1} (?:is|was) (?:invested|borrowed|deposited|lent) (?:for (?P<t1>{NAT}) years? at (?P<r1>{NUM})\s*(?:\\?%|percent)|at (?P<r2>{NUM})\s*(?:\\?%|percent)(?: annual)? simple interest for (?P<t2>{NAT}) years?)(?: (?:annual )?simple interest(?: per year| per annum)?)?[.]\s*"
           r"(?P<target>(?:how much|what is|find|calculate|determine) (?:the )?(?P<goal>simple interest(?: earned| paid)?|total interest(?: earned| paid)?|final amount|total amount)(?: will (?:it|be|he|she|they)[a-z ]{0,14})?\?)",stem)
    if m and 'simple interest' in stem.casefold():
        t,r=('t1','r1') if m['t1'] else ('t2','r2'); positive(m['a'],m[t]); unit=currency(m['c1'])
        interest=mul(mul('principal','rate'),'years'); total='amount' in m['goal'].casefold()
        return make_model(question,offset,m,'simple_interest_amount',{'principal':('a',unit),'rate':(r,'percent'),'years':(t,'1')},
                          (add('principal',interest) if total else interest,),named(unit,MONEY_LABELS[unit]))
    m=rule(rf"(?P<n>{NAT}) (?P<item>{COUNT_NAMES}) (?:cost|sell for|are sold for) (?:a total of )?{money1}[.]\s*"
           rf"(?P<target>(?:what is the (?:cost|price) (?:per|of each|of one) (?P<ask>[a-z]+)|how much does (?:each|one) (?P<ask2>[a-z]+) (?:cost|sell for))\?)",stem)
    if not m:
        m=rule(rf"(?:[a-z][a-z'’\-]{{1,22}}|he|she|they) (?:bought|purchased|sold|paid for) (?P<n>{NAT}) (?P<item>{COUNT_NAMES}) for (?:a total of )?{money1}[.]\s*"
               rf"(?P<target>(?:what is the (?:cost|price) (?:per|of each|of one) (?P<ask>[a-z]+)|how much does (?:each|one) (?P<ask2>[a-z]+) (?:cost|sell for))\?)",stem)
    if m and m['item'].casefold().rstrip('s')==(m['ask'] or m['ask2']).casefold().rstrip('s'):
        positive(m['a'],m['n']); unit=currency(m['c1'])
        if canonical_num(m['n']).denominator!=1: raise ValueError('count of purchased items must be an integer')
        return make_model(question,offset,m,'equal_quantity_unit_price_generic',{'price':('a',unit),'items':('n','1')},
                          (div('price','items'),),named(unit,f'{MONEY_LABELS[unit]} per {(m["ask"] or m["ask2"]).casefold()}'),
                          assumptions=('uniform_price_for_the_stated_items',))
    return None


def quantities_and_concentrations(question, stem, offset):
    m=rule(rf"(?:salt solution\s+)?(?:a )?(?P<mass>{RATIONAL})[- ]kg (?:salt )?solution (?:initially (?:contains )?|is initially |is )(?P<p>{NUM})\s*(?:\\?%|percent)(?: salt)? by (?:weight|mass)[.]\s*"
           rf"(?:salt in water is boiled to reduce water content|(?:the )?solution is boiled(?: to (?:evaporate|remove|reduce) (?:some |the )?water(?: content)?)?) until (?:the )?concentration is (?P<r>{NUM})\s*(?:\\?%|percent) by (?:weight|mass)[.]\s*"
           r"(?P<target>how much water evaporated\?)",stem)
    if m:
        a,b=canonical_num(m['p']),canonical_num(m['r']); positive(m['mass'])
        if not 0<a<b<=100: raise ValueError('evaporation cannot realize this concentration target')
        total=div(mul('initial_mass','initial_fraction'),'final_fraction')
        return make_model(question,offset,m,'water_evaporation_conserved_solute',{'initial_mass':('mass','kg'),'initial_fraction':('p','percent'),'final_fraction':('r','percent')},
                          (sub('initial_mass',total),),named('kg','kg'),intermediates={'final_mass':{'expression':total,'unit':'kg'}},
                          assumptions=('boiling_removes_only_water_at_stated_precision',))
    volume=r"(?:liters?|litres?|lts?|l|ml)\b"
    m=rule(rf"to (?P<a>{RATIONAL})\s*(?P<u1>{volume}) of (?:water|(?:a )?solution) containing (?P<p>{NUM})\s*(?:\\?%|percent) (?P<solute>[a-z]+),?\s*"
           rf"(?:we add|(?:you|they) add) (?P<b>{RATIONAL})\s*(?P<u2>{volume}) of (?:pure )?water[.]\s*"
           r"(?P<target>what is the (?:%|percent|percentage|concentration)(?: (?:of )?(?P=solute))?\?)",stem)
    if m:
        p=canonical_num(m['p']); positive(m['a'],m['b'])
        if not 0<p<=100: raise ValueError('initial concentration outside physical domain')
        u1,u2=('mL' if m[name].casefold()=='ml' else 'L' for name in ('u1','u2'))
        total=add('original_volume','added_water')
        return make_model(question,offset,m,'dilution_conserved_solute',{'original_volume':('a',u1),'added_water':('b',u2),'original_fraction':('p','percent')},
                          (div(mul('original_volume','original_fraction'),total),),named('percent','percent'),
                          assumptions=('exercise_uses_additive_liquid_volumes',),intermediates={'result_volume':{'expression':total,'unit':u1}})
    m=rule(rf"a (?P<a>{RATIONAL})\s*(?P<u1>{LEN}) long and (?P<b>{RATIONAL})\s*(?P<u2>{LEN}) wide (?:cistern|tank|rectangular tank) contains water (?:that reaches|to) a depth of (?P<c>{RATIONAL})\s*(?P<u3>{LEN})(?: (?P<d>{RATIONAL})\s*(?P<u4>{LEN}))?[.]\s*"
           r"(?P<target>what is the (?:total )?wet surface area\?)",stem)
    if m:
        positive(m['a'],m['b'],m['c']); base=unit_name(m['u1']); params={'length':('a',base),'width':('b',unit_name(m['u2'])),'main_depth':('c',unit_name(m['u3']))}
        depth='main_depth'
        if m['d']:
            positive(m['d']); params['added_depth']=('d',unit_name(m['u4'])); depth=add('main_depth','added_depth')
        base_area=mul('length','width'); wall_area=mul(mul(val(2),add('length','width')),depth)
        return make_model(question,offset,m,'rectangular_container_wetted_area',params,(add(base_area,wall_area),),
                          named(f'{base}^2','square '+LENGTH[base][1]),assumptions=('interior_is_a_rectangular_prism',),
                          intermediates={'bottom_area':{'expression':base_area,'unit':f'{base}^2'},'wall_area':{'expression':wall_area,'unit':f'{base}^2'}})
    m=rule(r"[a-z][\w-]{0,20} (?:is hanging a picture|wants to hang a picture)[.]\s*"
           rf"(?:he|she|they) wants? to cent(?:er|re) it horizontally on (?:a|the) wall[.]\s*the picture is (?P<a>{RATIONAL})\s*(?P<u1>{LEN}) long,? and the wall is (?P<b>{RATIONAL})\s*(?P<u2>{LEN}) long[.]\s*"
           r"(?P<target>how far from each edge of the wall should (?:he|she|they) place the picture\?)",stem)
    if m:
        positive(m['a'],m['b']); a,b=unit_name(m['u1']),unit_name(m['u2'])
        return make_model(question,offset,m,'equal_side_margin',{'picture_width':('a',a),'wall_width':('b',b)},
                          (div(sub('wall_width','picture_width'),val(2)),),named(b,LENGTH[b][1]),
                          constraints=({'op':'gt','left':'wall_width','right':'picture_width'},))
    return None


def table_models(question, stem, offset):
    """Use a complete, internally reconciled contingency table and exact selectors."""
    lines=list(re.finditer(r"(?m)^\s*\|[^\n]+?\|\s*(?=\r?\n|\Z)",stem))
    if not 4<=len(lines)<=15 or any(stem[a.end():b.start()].strip() for a,b in zip(lines,lines[1:])):
        return None

    def cells(line):
        row_start=line[0].index('|')
        raw=line[0][row_start:]
        stops=[i for i,char in enumerate(raw) if char=='|']
        parts=[]
        for left,right in zip(stops,stops[1:]):
            value=raw[left+1:right]; a=left+1+len(value)-len(value.lstrip()); b=right-(len(value)-len(value.rstrip()))
            parts.append((raw[a:b],(line.start()+row_start+a,line.start()+row_start+b)))
        return parts

    matrix=[cells(item) for item in lines]
    width=len(matrix[0]); end=lines[-1].end()
    if width<4 or any(len(row)!=width for row in matrix) or not all(re.fullmatch(r"\s*[:-]+\s*",item[0]) for item in matrix[1]):
        return None
    normalize=lambda label: label.lower().replace('*','').strip()
    headings=[normalize(label) for label,_ in matrix[0]]
    column_start=2 if headings[:2]==['major','gender'] and all(not row[1][0] for row in matrix[2:]) else 1
    columns=headings[column_start:-1]
    body=matrix[2:-1]; row_names=[normalize(row[0][0]) for row in body]
    if headings[-1] not in {'total','row total'} or normalize(matrix[-1][0][0]) not in {'total','column total'}:
        return None
    if not columns or len(set(columns))!=len(columns) or len(set(row_names))!=len(row_names):
        return None
    if any(not re.fullmatch(r"(?:\d{1,3}(?:,\d{3})+|\d+)",cell[0]) for row in matrix[2:] for cell in row[column_start:]):
        return None
    numbers=[[int(cell[0].replace(',','')) for cell in row[column_start:]] for row in body]
    totals=[int(cell[0].replace(',','')) for cell in matrix[-1][column_start:]]
    if any(sum(row[:-1])!=row[-1] for row in numbers) or [sum(row[i] for row in numbers) for i in range(len(totals))]!=totals:
        raise ValueError('table margins do not reconcile')
    tail=stem[end:]
    match=re.fullmatch(r"\s*(?P<target>what is the probability of selecting (?:an?|the) (?P<col>[a-z][a-z ]{1,24}) major,? given that (?:the )?person selected is (?:a |an )?(?P<row>[a-z]+)\?)",tail,re.I)
    is_expected=False
    if not match:
        match=re.fullmatch(r"\s*(?:if you conduct a chi-square test of independence,? )?(?P<target>what is the expected frequency count of (?P<row>[a-z]+) (?P<col>[a-z]+)\?)",tail,re.I)
        is_expected=bool(match)
    if not match:
        return None
    row=normalize(match['row']); col=normalize(match['col']); normalized_columns={name.rstrip('s'):i for i,name in enumerate(columns)}
    if row not in row_names or col.rstrip('s') not in normalized_columns or len(normalized_columns)!=len(columns):
        return None
    index=row_names.index(row); column=column_start+normalized_columns[col.rstrip('s')]; table_span=source_span(question,offset+lines[0].start(),offset+end)
    params={'row_total':(body[index][-1][1],'1')}
    if is_expected:
        params.update(column_total=(matrix[-1][column][1],'1'),grand_total=(matrix[-1][-1][1],'1'))
        formula=div(mul('row_total','column_total'),'grand_total'); label='expected count'; family='independence_expected_table_cell'
    else:
        params.update(cell_count=(body[index][column][1],'1')); formula=div('cell_count','row_total'); label='probability'; family='conditional_probability_from_table'
    # Param spans are relative to the table+question source rather than the tail match.
    witness=re.fullmatch(r"(?s).*?\s*(?P<target>"+re.escape(tail[match.start('target'):match.end('target')])+r")", stem)
    if witness is None:
        return None
    return make_model(question,offset,witness,family,params,(formula,),named('1',label),extra_spans=(table_span,))


def model(question):
    """Model only a complete supported question after removing recognizable wrappers."""
    selected = split_question(question)
    if selected is None:
        return {"status":"UNSUPPORTED", "reason":"UNSAFE_OR_UNBOUNDED_QUESTION_PROJECTION"}
    stem, offset = selected
    solvers = [rates, ratios_and_geometry, finance_and_percent, quantities_and_concentrations, table_models]
    if __package__:
        try:
            from .math_probability_v2 import probability
        except ModuleNotFoundError as error:
            if error.name != f'{__package__}.math_probability_v2':
                raise
        else:
            solvers.append(probability)
    for parser in solvers:
        try:
            result = parser(question, stem, offset)
        except (ValueError, KeyError, ZeroDivisionError, ArithmeticError) as error:
            return {"status":"ASSUMPTION_UNRESOLVED", "reason": str(error)}
        if result is not None:
            return result
    return {"status":"UNSUPPORTED", "reason":"NO_COMPLETE_COMPOSABLE_RELATION"}


def main():
    for raw in sys.stdin.buffer:
        item = json.loads(raw)
        if item.keys() != {"job_id", "question"} or not all(isinstance(item[key],str) for key in item):
            raise ValueError("worker accepts exactly string job_id and question fields")
        result = {"job_id":item["job_id"],"question_model":model(item["question"])}
        sys.stdout.buffer.write(json.dumps(result,sort_keys=True,ensure_ascii=False).encode()+b"\n")


if __name__ == '__main__':
    main()
