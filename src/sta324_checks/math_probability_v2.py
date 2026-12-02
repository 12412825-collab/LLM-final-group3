"""Bounded probability relations for the source-bound question-only IR."""

from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import prod
import re

from .math_ir_v2 import NAT, NUM, add, canonical_num, div, expr, make_model, mul, named, rule, sub, val


COLOR = r"(?:red|blue|green|yellow|white|black|orange|purple|brown|pink)"
TOKEN = r"(?:balls?|marbles?|beads?|counters?|tokens?)"
PERSON = r"(?:men|women|children|boys|girls|adults)"
FRACTION = rf"(?:\\(?:d|t)?frac\{{\d+\}}\{{[1-9]\d*\}}|\d+\s*/\s*[1-9]\d*|{NUM})"
OPTION_HEADING = re.compile(r"(?im)^\s*(?:\*{1,2})?(?:answer choices|choices|options?)\s*:?(?:\*{1,2})?\s*$")


def choose(a, b):
    return expr("choose", a, b)


def positive_integer(value, *, limit=10000):
    value = canonical_num(value)
    if value.denominator != 1 or not 1 <= value <= limit:
        raise ValueError("sample cardinality outside bounded positive integers")
    return int(value)


def probability_output():
    return named("1", "probability")


def solve_partition(question, stem, offset):
    ball_parts = (
        rf"(?:a[n]?|the) (?:bag|box|urn|jar|container) (?:contains?|holds?|has) "
        rf"(?P<first>{NAT}) (?P<first_label>{COLOR}) (?P<item1>{TOKEN})(?:,| and)\s*"
        rf"(?P<second>{NAT}) (?P<second_label>{COLOR}) (?P<item2>{TOKEN})"
        rf"(?:,? and (?P<third>{NAT}) (?P<third_label>{COLOR}) (?P<item3>{TOKEN}))?[.]\s*"
        rf"(?:if )?(?P<draws>{NAT}) (?P<sample_item>{TOKEN}) (?:is|are) (?:drawn|picked|selected|chosen) "
        r"(?:at random (?:and )?without replacement|without replacement at random|at random (?:and )?together|together at random|at random)[,.]\s*"
        rf"(?P<target>what is the probability that (?:exactly )?(?P<successes>{NAT}) "
        rf"(?:of (?:them|the (?:selected |drawn )?(?P<repeated_item>{TOKEN})) |(?P<target_subject>{TOKEN}) )?"
        rf"(?:is |are )?(?P<target_label>{COLOR})(?: (?P<target_item>{TOKEN}))?\?)"
    )
    members_parts = (
        rf"(?P<draws>{NAT}) (?:people|persons|members) are (?:drawn|picked|selected|chosen) at random from (?:a|the) group of "
        rf"(?P<first>{NAT}) (?P<first_label>{PERSON})(?:,| and)\s*"
        rf"(?P<second>{NAT}) (?P<second_label>{PERSON})(?:,? and (?P<third>{NAT}) (?P<third_label>{PERSON}))?[.]\s*"
        rf"(?P<target>what is the probability that exactly (?P<successes>{NAT}) (?:of them (?:are|will be) )?(?P<target_label>{PERSON})(?: are selected)?\?)"
    )
    match = rule(ball_parts, stem)
    if match:
        selected_kind = "ball_color"
    else:
        match = rule(members_parts, stem)
        selected_kind = "disjoint_population_categories"
    if not match:
        return None

    groups = {match[group + "_label"].casefold(): group for group in ("first", "second", "third") if match[group]}
    target_label = match["target_label"].casefold()
    if len(groups) != 2 + bool(match["third"]) or target_label not in groups:
        raise ValueError("source partition does not identify distinct event categories")
    if selected_kind == "ball_color":
        labels = ("item1", "item2", "item3", "sample_item", "repeated_item", "target_subject", "target_item")
        if len({match[label].casefold().rstrip("s") for label in labels if match[label]}) != 1:
            raise ValueError("source sample and outcome objects do not match the container objects")
    if selected_kind == "disjoint_population_categories" and "adults" in groups and ("men" in groups or "women" in groups):
        raise ValueError("sample population categories may overlap")
    if selected_kind == "disjoint_population_categories" and "children" in groups and ("boys" in groups or "girls" in groups):
        raise ValueError("sample population categories may overlap")
    group_values = {group: positive_integer(match[group]) for group in groups.values()}
    draws = positive_integer(match["draws"], limit=200)
    desired = canonical_num(match["successes"])
    favorable_group = groups[target_label]
    others = [group for group in groups.values() if group != favorable_group]
    total = sum(group_values.values())
    good = group_values[favorable_group]
    rest = total - good
    if not (desired.denominator == 1 and 0 <= desired <= draws <= total <= 10000):
        raise ValueError("sample cardinalities violate integer domain")
    other_count = others[0] if len(others) == 1 else add(*others)
    count_draws = None
    if desired <= good and draws - desired <= rest:
        count_draws = mul(choose(favorable_group, "requested_successes"), choose(other_count, sub("draws", "requested_successes")))
    else:
        count_draws = val(0)
    whole = add(favorable_group, other_count)
    full_sample = choose(whole, "draws")
    params = {name: (name, "1") for name in groups.values()}
    params.update(draws=("draws", "1"), requested_successes=("successes", "1"))
    sampling_note = "uniform_distinct_subset_from_the_named_population"
    if selected_kind == "ball_color" and draws > 1 and not re.search(r"\b(?:without replacement|together)\b", stem, re.I):
        return {"status": "ASSUMPTION_UNRESOLVED", "family": "urn_exact_hypergeometric_probability",
                "reason": "multiple draws lack explicit replacement or simultaneous selection"}
    return make_model(question, offset, match, "urn_exact_hypergeometric_probability", params,
                      (div(count_draws, full_sample),), probability_output(), assumptions=(sampling_note,),
                      intermediates={"favorable_subsets": {"expression": count_draws, "unit": "1"},
                                     "sample_subsets": {"expression": full_sample, "unit": "1"}})


def probability_capture(group):
    return rf"(?:\\\(|\$)?\s*(?P<{group}>{FRACTION})\s*(?P<{group}_percent>\\?%)?\s*(?:\\\)|\$)?"


def independent_events(question, stem, offset):
    event_pattern = (
        rf"(?P<a>[a-z]),\s*(?P<b>[a-z]),?\s+and\s+(?P<c>[a-z]) (?:try|attempt) to hit (?:a|the) target "
        r"(?:simultaneously but independently|independently|independently and simultaneously)[.]\s*"
        rf"their respective probabilities of hitting the target are {probability_capture('p1')},\s*"
        rf"{probability_capture('p2')}(?:,\s*(?:and\s+)?|\s+and\s+){probability_capture('p3')}[.]\s*"
        r"(?P<target>what is the probability that the target is hit by (?P<left>[a-z]) (?P<connective>or|and) "
        r"(?P<right>[a-z]) but not (?:by )?(?P<negative>[a-z])\?)"
    )
    match = rule(event_pattern, stem)
    if not match:
        return None
    quantities = {match[actor].casefold(): f"p{idx}" for idx, actor in enumerate(("a", "b", "c"), 1)}
    targets = [match[actor].casefold() for actor in ("left", "right", "negative")]
    if len(quantities) != 3 or set(targets) != set(quantities):
        raise ValueError("event target roles do not match the three independent source actors")
    rates = {name: canonical_num(match[name]) / (100 if match[name + "_percent"] else 1) for name in quantities.values()}
    if any(not 0 <= value <= 1 for value in rates.values()):
        raise ValueError("event probability outside unit interval")
    left, right, negative = (quantities[name] for name in targets)
    union = match["connective"].casefold() == "or"
    both = mul(left, right)
    positive = sub(add(left, right), both) if union else both
    inputs = {name: (name, "percent" if match[name + "_percent"] else "1") for name in rates}
    result = make_model(question, offset, match, "independent_bernoulli_event_expression", inputs,
                        (mul(positive, sub(val(1), negative)),), probability_output(),
                        assumptions=("explicitly_independent_source_events",))
    # An exhaustive second check catches a mistake in the event expression or role mapping.
    event_total, all_total, selected = Fraction(0), Fraction(0), []
    ordered = [left, right, negative]
    for a, b, c in product((False, True), repeat=3):
        bits = [a, b, c]
        weight = prod(rates[key] if bit else 1 - rates[key] for key, bit in zip(ordered, bits))
        all_total += weight
        if ((a or b) if union else (a and b)) and not c:
            event_total += weight
            selected.append({"outcomes": list(map(int, bits)), "probability": str(weight)})
    if all_total != 1 or event_total != Fraction(result["computed"]):
        raise ValueError("finite independent-event check disagrees with expression")
    result["verification_evidence"]["finite_bernoulli_witness"] = {"scanned_outcomes": 8, "all_mass": str(all_total),
                                                               "event_mass": str(event_total), "selected": selected}
    return result


def conditioned_score_sequences(question, stem, offset):
    if marker := OPTION_HEADING.search(stem):
        stem = stem[:marker.start()].rstrip()
    pattern = (
        rf"(?:if )?(?:a|the) (?:certain )?(?:soccer|football|hockey) (?:game|match) (?:ended|finished) (?:with (?:a|the) score of )?"
        rf"(?P<a>{NAT})\s*(?::|–|-)\s*(?P<b>{NAT})[,.]\s*"
        r"(?P<target>what is the probability that the (?:side|team) that (?P<rank>lost|won) scored first\?)"
        r"(?:\s*\(?(?:assume|assuming) that all (?:scoring scenarios|scoring orders|sequences of goals|goal sequences) "
        r"(?:are equiprobable|are (?:equally likely|equally probable))[.]\)?)?"
    )
    match = rule(pattern, stem)
    if not match:
        return None
    if not re.search(r"\b(?:equiprobable|equally likely|equally probable)\b", stem, re.I):
        return {"status": "ASSUMPTION_UNRESOLVED", "family": "uniform_order_conditioned_score_probability",
                "reason": "scoring orders are not stated to have equal probability"}
    a, b = [canonical_num(match[name]) for name in ("a", "b")]
    if a.denominator != 1 or b.denominator != 1 or a == b or min(a, b) < 0 or a + b > 100:
        raise ValueError("score shape outside bounded nonnegative unequal integer totals")
    want_loser = match["rank"].casefold() == "lost"
    selected = "score_a" if (a < b) == want_loser else "score_b"
    other = "score_b" if selected == "score_a" else "score_a"
    total = add("score_a", "score_b")
    # Count the remaining slots after fixing the first goal's team.
    whole = choose(total, selected)
    favorable = choose(sub(total, val(1)), other) if (a if selected == "score_a" else b) else val(0)
    return make_model(question, offset, match, "uniform_order_conditioned_score_probability",
                      {"score_a": ("a", "1"), "score_b": ("b", "1")}, (div(favorable, whole),), probability_output(),
                      assumptions=("source_explicit_equal_probability_of_scoring_orders",),
                      intermediates={"total_orders": {"expression": whole, "unit": "1"},
                                     "favorable_orders": {"expression": favorable, "unit": "1"}})


def repeated_product(value, power):
    if power == 0:
        return val(1)
    if power <= 4:
        return ["pow", value, power]
    left = repeated_product(value, power // 2)
    square = mul(left, left)
    return mul(square, value) if power % 2 else square


def fair_coin_counts(question, stem, offset):
    pattern = (
        rf"(?:a|an) (?:fair|unbiased) coin is (?:tossed|flipped) (?P<n>{NAT}) times[.]\s*"
        rf"(?P<target>what is the probability of (?:getting|obtaining|observing) "
        rf"(?P<comparator>exactly|at least|at most) (?P<k>{NAT}) (?:heads|tails)\?)"
    )
    match = rule(pattern, stem)
    if not match:
        return None
    n = positive_integer(match["n"], limit=64)
    k = canonical_num(match["k"])
    if k.denominator != 1 or not 0 <= k <= n:
        raise ValueError("requested toss count outside possible integer domain")
    comparator = match["comparator"].casefold()
    if comparator == "exactly":
        count = choose("trials", "target_count")
    else:
        indices = range(int(k), n + 1) if comparator == "at least" else range(0, int(k) + 1)
        count = val(0)
        for i in indices:
            count = add(count, choose("trials", val(i)))
    sample_size = repeated_product(val(2), n)
    return make_model(question, offset, match, "fair_independent_coin_count_probability",
                      {"trials": ("n", "1"), "target_count": ("k", "1")},
                      (div(count, sample_size),), probability_output(), assumptions=("independent_fair_coin_tosses",),
                      intermediates={"favorable_outcomes": {"expression": count, "unit": "1"},
                                     "all_outcomes": {"expression": sample_size, "unit": "1"}})


def probability(question, stem, offset):
    for binder in (solve_partition, independent_events, conditioned_score_sequences, fair_coin_counts):
        if result := binder(question, stem, offset):
            return result
    return None
