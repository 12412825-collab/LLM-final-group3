"""Independent arithmetic for explicitly bound development examples.

The caller supplies a typed mathematical representation, prepared separately
from the source solution. This module verifies that representation's declared
source bindings and computes it without executing source text. It does NOT
infer correct semantics from arbitrary natural language. See VERIFICATION_LIMITS.
"""
from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext
from fractions import Fraction
from math import comb, isqrt
from typing import Any


POLICY_ID = "sta324-conventions-v1"
ACCEPTED_CONVENTIONS = {
    "independent_fair_coin_tosses",
    "constant_equal_additive_worker_rates",
    "constant_additive_agent_rates",
    "ordinary_leg_counts_and_distinct_nested_objects",
}


def source_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_span(text: str, start: int, end: int) -> dict[str, Any]:
    if not (0 <= start < end <= len(text)):
        raise ValueError(f"Invalid source span: {start}:{end}/{len(text)}")
    return {"start": start, "end": end, "sha256": source_hash(text[start:end]),
            "text": text[start:end], "unit": "unicode_codepoints"}


def _fraction(value: Any) -> Fraction:
    # Do not silently import binary float rounding into exact arithmetic.
    if isinstance(value, float) or isinstance(value, bool):
        raise ValueError("Exact parameters must be integers or decimal/fraction strings")
    return Fraction(value)


def _decimal(value: Any) -> Decimal:
    f = _fraction(value)
    return Decimal(f.numerator) / Decimal(f.denominator)


def _canonical(value: Fraction | Decimal | int) -> str:
    if isinstance(value, Fraction):
        return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
    if isinstance(value, Decimal):
        return format(value, "f")
    return str(value)


def _binding_valid(spec: dict, text: str, question_spans: list[dict]) -> tuple[bool, list[str]]:
    errors = []
    binding = spec.get("binding", {})
    if binding.get("document_sha256") != source_hash(text):
        errors.append("DOCUMENT_HASH_MISMATCH")
    if not question_spans:
        errors.append("NO_QUESTION_SPANS")
    for role, spans in (("question", question_spans), ("condition", binding.get("condition_spans", []))):
        for span in spans:
            a, b = span.get("start"), span.get("end")
            if not isinstance(a, int) or not isinstance(b, int) or not (0 <= a < b <= len(text)):
                errors.append(f"{role.upper()}_SPAN_INVALID")
                continue
            if source_hash(text[a:b]) != span.get("sha256"):
                errors.append(f"{role.upper()}_SPAN_HASH_MISMATCH")
            if "text" in span and text[a:b] != span["text"]:
                errors.append(f"{role.upper()}_SPAN_TEXT_MISMATCH")
    actual_q = [s.get("sha256") for s in question_spans]
    if binding.get("question_span_sha256") != actual_q:
        errors.append("QUESTION_BINDING_MISMATCH")
    if not binding.get("condition_mapping_reviewed_by_automated_analyst"):
        errors.append("CONDITION_MAPPING_UNREVIEWED")
    return not errors, errors


def compute(kind: str, p: dict) -> tuple[Fraction | Decimal | int, dict]:
    """Compute an explicit typed model; unsupported models raise KeyError."""
    f = _fraction
    detail: dict = {}
    if kind == "unit_scale":
        value = f(p["quantity"]) * f(p["factor"])
    elif kind == "right_triangle_height":
        rad = f(p["hypotenuse"]) ** 2 - f(p["base"]) ** 2
        if rad <= 0:
            raise ValueError("Triangle must have positive height")
        n, d = isqrt(rad.numerator), isqrt(rad.denominator)
        value = Fraction(n, d) if n*n == rad.numerator and d*d == rad.denominator else _decimal(rad).sqrt()
    elif kind == "conditional_divisibility_uniform":
        sample = [n for n in range(p["low"], p["high"]+1) if n % p["given_divisor"] == 0]
        good = [n for n in sample if n % p["event_divisor"] == 0]
        value = Fraction(len(good), len(sample))
        detail = {"sample_space_count": len(sample), "event_count": len(good)}
    elif kind == "binomial_strict_majority":
        n = p["trials"]
        if f(p["head_probability"]) != Fraction(1, 2):
            raise ValueError("This template supports an unbiased coin only")
        value = Fraction(sum(comb(n, k) for k in range(n//2+1, n+1)), 2**n)
    elif kind == "fixed_work_additional_workers":
        value = f(p["workers"]) * f(p["original_days"]) / f(p["target_days"]) - f(p["workers"])
    elif kind == "two_additive_work_rates":
        rate_a = 1 / f(p["a_duration"])
        rate_b = rate_a / f(p["a_rate_over_b_rate"])
        value = 1 / (rate_a + rate_b)
    elif kind == "nested_legs":
        girls = p["girls"]
        big = girls * p["backpacks_per_girl"] * p["big_cats_per_backpack"]
        little = big * p["little_cats_per_big_cat"]
        value = girls*p["human_legs"]+(big+little)*p["cat_legs"]
        detail = {"big_cats": big, "little_cats": little}
    elif kind == "table_probability_sum":
        probabilities = [f(v) for v in p["probabilities"]]
        if sum(probabilities) != 1 or any(x < 0 for x in probabilities):
            raise ValueError("Invalid probability table")
        value = sum((probabilities[i] for i in p["indices"]), Fraction())
    elif kind == "probability_complement":
        probability = f(p["probability"])
        if not 0 <= probability <= 1:
            raise ValueError("Invalid probability")
        value = 1 - probability
    elif kind == "committee_at_most_one_per_couple":
        value = comb(p["couples"], p["committee_size"]) * 2**p["committee_size"]
    elif kind == "equal_sale_profit_loss":
        selling = f(p["sale_price_each"])
        costs = selling/(1+f(p["profit_rate"])) + selling/(1-f(p["loss_rate"]))
        value = 2*selling-costs
        detail = {"total_cost": _canonical(costs), "net_result_sign": "loss" if value < 0 else "profit"}
    elif kind == "electrical_energy_kwh":
        value = f(p["watts"])/1000 * f(p["days"]) * 24
    elif kind == "pure_recurring_decimal":
        block = p["repeating_digits"]
        if not block.isdigit():
            raise ValueError("Repeating block must be digit text")
        value = Fraction(int(block), 10**len(block)-1)
    elif kind == "linear_kinetic_energy_mean_speed":
        k0, k1, mass = (_decimal(p[x]) for x in ("initial_joules", "final_joules", "mass_kg"))
        if min(k0, k1) < 0 or mass <= 0:
            raise ValueError("Nonphysical energy or mass")
        if _decimal(p["duration_seconds"]) <= 0:
            raise ValueError("Nonpositive duration")
        u, v = 2*k0/mass, 2*k1/mass
        value = u.sqrt() if u == v else Decimal(2)*(u*u.sqrt()-v*v.sqrt())/(Decimal(3)*(u-v))
        detail = {"initial_speed": _canonical(u.sqrt()), "final_speed": _canonical(v.sqrt()),
                  "model": "kinetic energy affine in time; integral mean of speed"}
    elif kind == "heron_land_value":
        sides = [_decimal(x) for x in p["sides_feet"]]
        s = sum(sides)/2
        if any(s-x <= 0 for x in sides):
            raise ValueError("Triangle inequality failed")
        area = (s*(s-sides[0])*(s-sides[1])*(s-sides[2])).sqrt()
        value = area/_decimal(p["square_feet_per_acre"]) * _decimal(p["price_per_acre"])
        detail = {"area_square_feet": _canonical(area)}
    elif kind == "finite_uniform_square_probability":
        numbers = p["numbers"]
        if len(set(numbers)) != len(numbers):
            raise ValueError("Finite population must enumerate distinct outcomes")
        value = Fraction(sum(n >= 0 and isqrt(n)**2 == n for n in numbers), len(numbers))
    elif kind == "conditional_complements":
        sums = [f(x)+f(y) for x, y in p["pairs"]]
        value = int(all(s == 1 for s in sums))
        detail = {"conditional_pair_sums": [_canonical(s) for s in sums], "all_pairs_sum_to_one": bool(value)}
    else:
        raise KeyError(kind)
    return value, detail


def verify(spec: dict, document_text: str, question_spans: list[dict]) -> dict:
    """Return a bounded automated decision, preserving unsupported/assumed cases.

    AUTO_VERIFIED means the explicit model, source target and configured policy
    agree after bindings pass. It never means independently human annotated or
    universally correct across arbitrary natural-language paraphrases.
    """
    valid, errors = _binding_valid(spec, document_text, question_spans)
    base = {"is_human": False, "policy_id": POLICY_ID,
            "verifier_domain": spec.get("kind", "unknown"), "binding_valid": valid,
            "binding_errors": errors, "semantic_mapping_origin": "automated_analyst_prepared_bound_case",
            "source_reference_value": spec.get("source_reference_value"),
            "assumptions": spec.get("assumptions", []),
            "spec_sha256": source_hash(json.dumps(spec, sort_keys=True, ensure_ascii=False))}
    if not valid:
        return {**base, "decision": "BINDING_REJECT", "computed_value": None}
    if spec.get("kind") == "question_only_typed":
        from .source_model_audit import replay_typed

        return replay_typed(spec, document_text, question_spans, base)
    try:
        with localcontext() as ctx:
            ctx.prec = 50
            value, detail = compute(spec.get("kind", "unknown"), spec.get("parameters", {}))
            source_value = spec.get("source_reference_value")
            matches = None if source_value is None else abs(_decimal(value)-_decimal(source_value)) <= _decimal(spec.get("absolute_tolerance", "0"))
    except KeyError:
        return {**base, "decision": "UNSUPPORTED", "computed_value": None,
                "reason": "Typed model not implemented; no guessed semantic verdict"}
    except (ValueError, ArithmeticError, TypeError) as exc:
        return {**base, "decision": "UNSUPPORTED", "computed_value": None, "reason": str(exc)}
    assumptions = spec.get("assumptions", [])
    unresolved = [a for a in assumptions if a.get("kind") in {"added_assumption", "unresolved"}
                  or (a.get("kind") == "standard_convention" and a.get("name") not in ACCEPTED_CONVENTIONS)]
    decision = "AUTO_VERIFIED"
    if matches is False or detail.get("all_pairs_sum_to_one") is False:
        decision = "SOURCE_ERROR_REJECT"
    elif unresolved:
        decision = "ASSUMPTION_UNRESOLVED"
    elif matches is None:
        decision = "UNSUPPORTED"
    return {**base, "decision": decision, "computed_value": _canonical(value),
            "source_value_matches": matches, "details": detail,
            "accepted_conventions": [a["name"] for a in assumptions if a.get("kind") == "standard_convention" and a.get("name") in ACCEPTED_CONVENTIONS]}
