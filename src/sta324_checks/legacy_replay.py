"""Re-adjudicate bounded development cases with fresh question-only modeling."""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
import json
from math import comb, isqrt, prod
from pathlib import Path
import re
import subprocess
import sys

from sta324_release.release import check_projection, rows, sha_file, write_json, write_rows

from .source_model_audit import project_binding


NUM = r"[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?"
CONDITION = {
    "unit_scale": rf"one acre is defined as (?P<factor>{NUM}) square feet\.\s+to illustrate, let's convert (?P<quantity>{NUM}) acres to square feet:",
    "right_triangle_height": rf"(?:ladder).*?forming a right triangle with the ground.*?ladder is (?P<hypotenuse>{NUM}) feet long and the base of the ladder is (?P<base>{NUM}) feet away from the wall, how high up the wall does the ladder reach\?",
    "binomial_strict_majority": r"an unbiased coin is tossed (?P<trials>\d+) times\. what is the probability of getting more heads than tails\?",
    "fixed_work_additional_workers": r"(?P<workers>\d+) laborers complete a work in (?P<original_days>\d+) days\. if the work is to be completed in (?P<target_days>\d+) days, how many additional laborers are needed\?",
    "two_additive_work_rates": rf"'A' is (?P<more>{NUM})% more efficient than B\. if 'A' takes (?P<a_duration>{NUM}) days to complete the work, how many days will A and B together take to complete the work\?",
    "nested_legs": r"there are (?P<girls>\d+) girls on a bus with no driver\. each girl has (?P<backpacks_per_girl>\d+) backpacks\. in each backpack, there are (?P<big_cats_per_backpack>\d+) big cats\. for every big cat, there are (?P<little_cats_per_big_cat>\d+) little cats\.\s*(?:\*\*question:\*\*\s*)?how many total legs are there in the bus\?",
    "committee_at_most_one_per_couple": r"if a committee of (?P<committee_size>\d+) people is to be chosen from (?P<couples>\d+) couples with the restriction that no husband and wife can be on the same committee, how many possible committees are there\?",
    "electrical_energy_kwh": rf"a certain appliance uses (?P<watts>{NUM}) W\. if it is allowed to run continuously for (?P<days>{NUM}) days, how many kilowatt-hours of energy does it consume\?",
    "finite_uniform_square_probability": rf"consider a set of numbers, one of which is to be picked at random with equal probability:\s*\\\[\s*\\\{{(?P<numbers>[\d ,]+)\\\}}\s*\\\]\s+the probability of each number being chosen is \\\(\s*\\frac\{{1\}}\{{(?P<stated_outcomes>\d+)\}}\s*\\\)\..*?what is the probability of randomly choosing a square number from the above set\?",
}
CONVENTIONS = {
    "binomial_strict_majority": "independent_fair_coin_tosses",
    "fixed_work_additional_workers": "constant_equal_additive_worker_rates",
    "two_additive_work_rates": "constant_additive_agent_rates",
    "nested_legs": "ordinary_leg_counts_and_distinct_nested_objects",
}
UNIT = {"unit_scale": "square feet", "right_triangle_height": "feet", "fixed_work_additional_workers": "laborers",
        "two_additive_work_rates": "days", "nested_legs": "legs", "electrical_energy_kwh": "kWh"}


def get_model(question):
    for kind, pattern in CONDITION.items():
        match = re.search(pattern, question, re.I | re.S)
        if not match or question[:match.start()].strip() not in {"", "Consider a"}:
            continue
        tail = question[match.end():].strip()
        if tail and not re.fullmatch(r"(?:### Possible Answers\s+)?(?:[- ]+(?:\[ \]|[A-D][.)])\s*[^\n]+[\n\s]*)+", tail, re.I):
            continue
        captures = match.groupdict()
        parameters = {key: value.replace(",", "") for key, value in captures.items()}
        if kind in {"binomial_strict_majority", "nested_legs", "committee_at_most_one_per_couple"}:
            parameters = {key: int(value) for key, value in parameters.items()}
        if kind == "binomial_strict_majority":
            if not 1 <= parameters["trials"] <= 128:
                continue
            parameters["head_probability"] = "1/2"
        if kind == "nested_legs":
            parameters.update(human_legs=2, cat_legs=4)
        if kind == "two_additive_work_rates":
            parameters["a_rate_over_b_rate"] = str(1 + Fraction(parameters.pop("more")) / 100)
        if kind == "finite_uniform_square_probability":
            numbers = [int(value) for value in re.findall(r"\d+", captures["numbers"])]
            if len(numbers) != int(parameters.pop("stated_outcomes")) or len(set(numbers)) != len(numbers):
                continue
            parameters["numbers"] = numbers
        if kind == "committee_at_most_one_per_couple" and not (1 <= parameters["committee_size"] <= parameters["couples"] <= 64):
            continue
        assumption = CONVENTIONS.get(kind)
        return {"kind": kind, "parameters": parameters, "goal_unit": UNIT.get(kind),
                "condition_and_goal_range": list(match.span()),
                "parsed_parameter_ranges": {key: list(match.span(key)) for key in captures},
                "assumptions": [{"kind": "standard_convention", "name": assumption}] if assumption else []}
    return None


def source_value(text, unit):
    value = text.strip().replace("\\(", "").replace("\\)", "").replace("$", "")
    value = re.sub(r"\\(?:d?frac|tfrac)\{(-?\d+)\}\{([1-9]\d*)\}", r"\1/\2", value)
    label = r"(?:\s+" + re.escape(unit) + r")?" if unit else ""
    match = re.fullmatch(rf"(-?{NUM}(?:/[1-9]\d*)?){label}", value.strip(), re.I)
    return Fraction(match[1].replace(",", "")) if match else None


def math_key(text):
    text = re.sub(r"\\text\{[^{}]+\}", "", text).replace("\\left", "").replace("\\right", "")
    return re.sub(r"[\s,]", "", text.replace(r"\,", ""))


def decimal_value(value):
    value = Fraction(value)
    with localcontext() as ctx:
        ctx.prec = 40
        return format(Decimal(value.numerator) / Decimal(value.denominator), "f")


def proof_terms(model, result):
    kind, p = model["kind"], model["parameters"]
    if kind == "right_triangle_height":
        a, c = int(p["base"]), int(p["hypotenuse"])
        h = result
        return [f"{a}^2+b^2={c}^2", f"{a*a}+b^2={c*c}", f"b^2={h*h}", f"b={h}"]
    if kind == "fixed_work_additional_workers":
        workers, before, after = (int(p[key]) for key in ("workers", "original_days", "target_days"))
        needed = workers * Fraction(before, after)
        return [rf"{workers}\times(\frac{{{before}}}{{{after}}})={needed}", f"{needed}-{workers}={result}"]
    if kind == "electrical_energy_kwh":
        w, d = int(p["watts"]), int(p["days"])
        kw, hours = decimal_value(Fraction(w, 1000)), d * 24
        return [f"{w}={kw}", rf"{d}\times24={hours}", rf"{kw}\times{hours}={decimal_value(result)}"]
    if kind == "unit_scale":
        q, factor = p["quantity"], p["factor"]
        return [rf"={q}\times{factor}={result}"]
    if kind == "committee_at_most_one_per_couple":
        n, k = p["couples"], p["committee_size"]
        slots = r"\times".join(str(2 * (n - i)) for i in range(k))
        denominator = r"\times".join(str(i) for i in range(k, 0, -1))
        valid = comb(n, k) * 2**k
        if prod(2 * (n - i) for i in range(k)) != valid * prod(range(1, k + 1)):
            raise ValueError("equivalent committee count disagrees")
        return [rf"\frac{{{slots}}}{{{denominator}}}", f"={valid}"]
    if kind == "finite_uniform_square_probability":
        numbers = p["numbers"]
        squares = ",".join(str(n) for n in numbers if n >= 0 and isqrt(n)**2 == n)
        return [rf"\{{{squares}\}}", rf"\frac{{{result.numerator}}}{{{result.denominator}}}"]
    if kind == "nested_legs":
        g, b, c, k = (p[key] for key in ("girls", "backpacks_per_girl", "big_cats_per_backpack", "little_cats_per_big_cat"))
        large, small = g*b*c, g*b*c*k
        return [rf"{g}\times2={g*2}", rf"{b}\times{c}={b*c}", rf"{b*c}\times{g}={large}",
                rf"{large}\times4={large*4}", rf"{large}\times{k}={small}", rf"{small}\times4={small*4}",
                f"{2*g}+{4*large}+{4*small}={result}"]
    return []


def validate_source_proof(kind, model, proof, result):
    expected = proof_terms(model, result)
    normalized = math_key(proof)
    def witnessed(term):
        value = math_key(term)
        pattern = (r"(?<![\d.])" if value[0].isdigit() else "") + re.escape(value)
        pattern += r"(?![\d.])" if value[-1].isdigit() else ""
        return re.search(pattern, normalized) is not None

    if not expected or not all(witnessed(term) for term in expected):
        return False
    if kind == "right_triangle_height":
        a, c = model["parameters"]["base"], model["parameters"]["hypotenuse"]
        return bool(re.search(rf"a\s*=\s*{a}.*?c\s*=\s*{c}", proof, re.S))
    if kind == "committee_at_most_one_per_couple":
        return "spouse" in proof.casefold()
    return True


def verify_again(case, model):
    stored = case["verification_spec"]
    if model is None or model["kind"] != stored["kind"]:
        return ["LEGACY_QUESTION_MODEL_UNSUPPORTED"], False
    same = json.dumps(model["parameters"], sort_keys=True) == json.dumps(stored["parameters"], sort_keys=True)
    if not same:
        try:
            same = model["parameters"].keys() == stored["parameters"].keys() and all(
                a == stored["parameters"][key] or Fraction(a) == Fraction(stored["parameters"][key])
                for key, a in model["parameters"].items())
        except (ValueError, TypeError):
            same = False
    if not same or model["assumptions"] != stored["assumptions"]:
        return ["LEGACY_QUESTION_PARAMETER_OR_CONVENTION_MISMATCH"], False
    source = source_value(case["source_answer"]["text"], model["goal_unit"])
    if source is None or source != Fraction(case["verification"]["computed_value"]):
        return ["LEGACY_SOURCE_ANSWER_NORMALIZATION_FAILED"], False
    if check_projection(case["solution"], case["source_original_text"]):
        return [], False
    return [], validate_source_proof(model["kind"], model, case["solution"]["text"], source)


def strong_check(case):
    claim = case.get("legacy_replay", {})
    model = get_model(case["question"]["text"])
    if claim.get("question_model") != model:
        return ["LEGACY_MODEL_REPLAY_MISMATCH"]
    if model is not None and claim.get("question_source_bindings") != question_bindings(case, model):
        return ["LEGACY_QUESTION_SPAN_REPLAY_MISMATCH"]
    failures, is_valid_cot = verify_again(case, model)
    if is_valid_cot != case["usage"].get("source_cot_supported"):
        failures.append("LEGACY_COT_REPLAY_MISMATCH")
    return failures


def question_bindings(case, model):
    question = case["question"]["text"]
    original = case["source_original_text"]
    spans = case["question"]["spans"]

    def project(bounds):
        start, end = bounds
        return project_binding(original, spans, {"start": start, "end": end, "text": question[start:end]})

    return {"condition_and_goal": project(model["condition_and_goal_range"]),
            "parameter_bindings": {key: project(bounds) for key, bounds in model["parsed_parameter_ranges"].items()}}


def run(casebook, out):
    data = list(rows(casebook))
    if out.exists():
        raise ValueError("use a new legacy re-audit directory")
    out.mkdir(parents=True)
    isolated = [{"candidate_id": row["candidate_id"], "question": row["question"]["text"]} for row in data
                if row["verification"]["decision"] == "AUTO_VERIFIED" and row["automated_review"]["task_fit"] == "numeric_word_problem"]
    input_path, output_path = out / "question-only-input.jsonl", out / "question-only-results.jsonl"
    write_rows(input_path, isolated)
    command = [sys.executable, "-m", __name__.replace("__main__", "sta324_checks.legacy_replay"), "--question-only"]
    proc = subprocess.run(command, input=input_path.read_bytes(), capture_output=True, check=True)
    output_path.write_bytes(proc.stdout)
    models = {row["candidate_id"]: row for row in rows(output_path)}
    approved, ledger = [], []
    for case in data:
        identifier = case["candidate_id"]
        original_result = case["verification"]["decision"]
        model = models.get(identifier, {}).get("question_model")
        reasons, cot = [], False
        if original_result == "AUTO_VERIFIED":
            if case["automated_review"]["task_fit"] != "numeric_word_problem":
                reasons.append("OUTSIDE_APPLICATION_QA_SCOPE")
            else:
                reasons, cot = verify_again(case, model)
            if not reasons:
                case["usage"].update(short_target_supported=True, source_cot_supported=cot)
                case["legacy_replay"] = {**models[identifier], "source_cot_check": cot,
                                         "question_source_bindings": question_bindings(case, model)}
                case["narrow_structure_key"] = f"legacy-role-graph:{model['kind']}"
                approved.append(case)
        decision = "UNSUPPORTED" if reasons else original_result
        ledger.append({"candidate_id": identifier, "review_id": case["review_id"],
                       "review_origin": "automated", "is_human": False, "decision": decision,
                       "reason_codes": reasons or ([] if decision == "AUTO_VERIFIED" else [decision]),
                       "historical": original_result, "source": case["source"], "source_text_hash": case["source_text_hash"],
                       "source_final": case["source_answer"], "question_model": model, "verifier_replay": case["verification"],
                       "source_cot_supported": cot, "new_dev_eligible": False})
    write_rows(out / "review-ledger.jsonl", ledger)
    write_rows(out / "accepted-casebook.jsonl", approved)
    summary = {"decisions": dict(Counter(row["decision"] for row in ledger)), "cases": len(ledger),
               "paired_before_protection": sum(case["usage"]["source_cot_supported"] for case in approved),
               "short_only_before_protection": sum(not case["usage"]["source_cot_supported"] for case in approved),
               "question_only_worker_exit": proc.returncode, "question_only_input_sha256": sha_file(input_path),
               "question_only_output_sha256": sha_file(output_path), "casebook_sha256": sha_file(casebook),
               "tool_sha256": sha_file(Path(__file__)), "review_origin": "automated"}
    write_json(out / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--casebook", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--question-only", action="store_true")
    args = parser.parse_args(argv)
    if args.question_only:
        for line in sys.stdin.buffer:
            job = json.loads(line)
            if job.keys() != {"candidate_id", "question"}:
                raise ValueError("isolated job contains an unexpected field")
            result = {"candidate_id": job["candidate_id"], "question_model": get_model(job["question"]),
                      "question_sha256": sha256(job["question"].encode()).hexdigest()}
            sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False).encode() + b"\n")
        return
    if not args.casebook or not args.out:
        parser.error("--casebook and --out are required")
    print(json.dumps(run(args.casebook, args.out), indent=2))


if __name__ == "__main__":
    main()
