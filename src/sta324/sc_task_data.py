"""Prepare task-focused, split-locked QA and compact source-CoT comparisons."""

import argparse
import ast
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import operator
from pathlib import Path
import re
import tempfile
import unicodedata
from zipfile import BadZipFile

from . import evaluation, sc_data, sc_sampling, sft


_NUMBER = re.compile(r"(?<![\w.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?![\w.])")
_ASK = re.compile(r"\b(?:how (?:many|much|long)|what (?:is|are)|find|solve|calculate|determine|compute)\b|多少|求", re.I)
_CONTEXT = re.compile(
    r"\b(?:has|have|bought|sold|paid|receives?|costs?|owns?|items?|apples?|stickers?|books?|minutes?|"
    r"hours?|grams?|miles?|kilograms?|people|students|containers?|boxes|dollars?|coins?)\b|购买|元|个|份|小时", re.I
)
_RELATION = re.compile(
    r"\b(?:each|per|remaining|left over|difference|twice|total|together|equally|times as many|"
    r"(?:more|fewer|less)\b.{0,30}\bthan|combined|shared|split)\b|每|共|比.{0,12}[多少]|剩|倍", re.I
)
_VARIABLE = re.compile(r"\b([a-z])\s*(?=[=+*/-])", re.I)
_DOMAINS = (
    ("calculus_advanced", r"\b(?:integral|derivative|eigenvalue|eigenvectors?|differential equation|l'h[oô]pital|limit as)\b|微分|特征值|积分"),
    ("probability_statistics", r"\b(?:probability|variance|standard deviation|hypothesis test|distribution|likelihood)\b|概率|方差"),
    ("geometry", r"\b(?:triangle|polygon|area|circumference|perimeter|volume|radius)\b|面积|周长|三角形"),
    ("number_theory", r"\b(?:prime|divisors?|evenly divide|modulo|greatest common divisor)\b|整除|质数"),
)
_DOMAIN_RE = tuple((name, re.compile(pattern, re.I)) for name, pattern in _DOMAINS)
_MATH = re.compile(r"\b(?:solve|calculate|find|compute|value|count|number|equation|function|expression|theorem)\b|计算|求|多少|等式", re.I)
_RELATIONAL = re.compile(
    r"(?P<left>[A-Z][a-z]{1,24}) has (?P<gap>[0-9]{1,6}) more (?P<item>[a-z]{2,20}) than "
    r"(?P<right>[A-Z][a-z]{1,24})\. Together they have (?P<total>[0-9]{1,7}) (?P=item)\. "
    r"How many (?P=item) does (?P<ask>[A-Z][a-z]{1,24}) have\?"
)
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_ARITHMETIC = re.compile(r"[0-9().+*/\- \t]{1,96}")
_SYMBOLS = str.maketrans({"−": "-", "×": "*", "÷": "/", "⁄": "/", "∕": "/"})
_ARMS = ("d0", "d1", "d1-paired", "compact-cot")


def _normalized(text):
    return unicodedata.normalize("NFKC", text).translate(_SYMBOLS)


def features(text):
    text = _normalized(text[:4096])
    numbers = _NUMBER.findall(text)
    variables = {name.casefold() for name in _VARIABLE.findall(text)}
    contextual = bool(_CONTEXT.search(text))
    relational = bool(_RELATION.search(text))
    requested = bool(_ASK.search(text))
    domain = next((name for name, pattern in _DOMAIN_RE if pattern.search(text)), None)
    if domain is None:
        if len(numbers) >= 2 and contextual and relational and requested:
            domain = "arithmetic_word"
        elif len(numbers) >= 2 and requested and (variables or relational):
            domain = "arithmetic_relation"
        else:
            domain = "other"
    return domain, len(numbers), len(variables), contextual, relational


def _relationship(question):
    match = _RELATIONAL.fullmatch(question)
    if not match:
        return None
    names = match["left"], match["right"]
    gap, total = int(match["gap"]), int(match["total"])
    if names[0] == names[1] or match["ask"] not in names or gap == 0 or total < gap or (total - gap) % 2:
        return None
    smaller = (total - gap) // 2
    target_index = names.index(match["ask"])
    return names, match["item"], gap, total, target_index, (smaller + gap, smaller)


def _strict_reference(answer):
    answer = answer.strip()
    if not answer or len(answer) > 160 or len(answer.splitlines()) != 1:
        return None
    found, final = sc_sampling._explicit_answer(answer)
    if found:
        answer = final
    if not answer or evaluation._BOX.search(answer):
        return None
    scalar = evaluation._number(answer)
    return str(scalar) if scalar is not None else answer


def relational_augment(row):
    """Verified sum-and-difference numeric, relation and missing-condition variants."""
    data = _relationship(row["question"])
    if data is None:
        return []
    names, item, gap, total, index, solution = data
    if str(solution[index]) != _strict_reference(row["answer"]):
        return []
    left, right = names
    ask = f"How many {item} does {names[index]} have?"
    variants = []
    for kind, known, relation in (
        ("numeric", total + 2, f"{left} has {gap} more {item} than {right}."),
        ("structure", total, f"{right} has {gap} fewer {item} than {left}."),
    ):
        lesser = (known - gap) // 2
        greater = lesser + gap
        values = (greater, lesser)
        if min(values) < 0 or greater - lesser != gap or sum(values) != known:
            raise RuntimeError("derived values violate the word problem constraints")
        proof = f"Subtract the difference {gap} from the total {known} and divide by two. This gives {right} {lesser}. Add {gap} to get {left} {greater}."
        variants.append((kind, f"{relation} Together they have {known} {item}. {ask}", str(values[index]), proof, []))
    witnesses = [(gap, 0), (gap + 1, 1)]
    if not all(min(pair) >= 0 and pair[0] - pair[1] == gap for pair in witnesses) or witnesses[0][index] == witnesses[1][index]:
        raise RuntimeError("missing-condition witnesses do not establish non-uniqueness")
    proof = (f"{left} and {right} can have {gap} and 0, or {gap + 1} and 1. "
             f"Both pairs satisfy the difference, but give different counts for {names[index]}.")
    variants.append(("remove-total", f"{left} has {gap} more {item} than {right}. {ask}", "None", proof, witnesses))
    return [
        (
            {**row, "id": f"{row['id']}:sc-a:relation-{kind}", "question": question, "answer": answer, "rationale": proof},
            {"variant": "relation-" + kind, "parent_id": row["id"],
             "witnesses": [{**dict(zip(names, pair, strict=True)), "target": pair[index]} for pair in pairs]},
        )
        for kind, question, answer, proof, pairs in variants
    ]


def _arithmetic(expression):
    text = _normalized(expression).strip()
    if not _ARITHMETIC.fullmatch(text):
        raise ValueError("unsupported numeric expression")

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = Fraction(ast.get_source_segment(text, node))
            return value, ("literal", value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value, _ = evaluate(node.operand)
            if not isinstance(node.operand, ast.Constant):
                raise ValueError("unsupported signed compound term")
            value = -value if isinstance(node.op, ast.USub) else value
            return value, ("literal", value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            lhs, left = evaluate(node.left)
            rhs, right = evaluate(node.right)
            operands = tuple(sorted((left, right), key=repr)) if isinstance(node.op, (ast.Add, ast.Mult)) else (left, right)
            return _OPS[type(node.op)](lhs, rhs), (type(node.op).__name__, *operands)
        raise ValueError("unsupported operation")

    return evaluate(ast.parse(text, mode="eval").body)


def _compact(rationale, family):
    if family is None or not rationale or len(rationale) > 400:
        return ""
    _, _, gap, total, target, solutions = family
    steps = []
    computed = []
    smaller = solutions[1]
    split = f"({total} - {gap}) / 2"
    unpacked = (f"{total} - {gap}", f"{total - gap} / 2")
    if target == 0:
        traces = [(split, f"{smaller} + {gap}"), (*unpacked, f"{smaller} + {gap}"),
                  (f"({total} + {gap}) / 2",)]
    else:
        traces = [(split,), unpacked]
    oracle = {tuple(_arithmetic(expression) for expression in trace) for trace in traces}
    try:
        for line in (line.strip() for line in rationale.splitlines() if line.strip()):
            found, final = sc_sampling._explicit_answer(line)
            if found:
                if not evaluation.match_answer(final, str(solutions[target])):
                    return ""
                continue
            left, right = line.split("=")
            lhs, signature = _arithmetic(left)
            rhs, rhs_signature = _arithmetic(right)
            if lhs != rhs or rhs_signature[0] != "literal":
                return ""
            steps.append(line)
            computed.append((rhs, signature))
    except (ValueError, SyntaxError, ZeroDivisionError, RecursionError):
        return ""
    return "\n".join(steps) if tuple(computed) in oracle else ""


def _qa_identity(row):
    return sc_data._digest({key: row.get(key) for key in ("id", "source_doc_id", "question", "answer", "rationale")})


def assess(row, manual=None):
    question, answer = row["question"], row["answer"].strip()
    rationale = row.get("rationale", "")
    domain, count, variables, _, relation = features(question)
    family = _relationship(question)
    bounded = bool(sc_data._BOUNDED_LINEAR.fullmatch(question))
    expected = Fraction(family[-1][family[-2]]) if family else None
    rationale_finals = [answer for found, answer in map(sc_sampling._explicit_answer, rationale.splitlines()) if found]
    reference = _strict_reference(answer)
    stated = evaluation._number(reference) if reference else None
    mathematics = bool(domain != "other" or _MATH.search(question))
    conflicting_reasoning = reference is None or any(
        not evaluation.match_answer(value, reference) for value in rationale_finals
    )
    if conflicting_reasoning or "\n" in answer:
        confidence = "contradictory_or_ambiguous"
    elif family and str(expected) != reference:
        confidence = "inconsistent_word_problem"
    elif _RELATIONAL.fullmatch(question) and family is None:
        confidence = "inconsistent_word_problem"
    elif bounded and not sc_data.linear_augment({**row, "cluster_id": row.get("cluster_id", ""), "answer": reference}):
        confidence = "inconsistent_bounded_equation"
    elif family or bounded:
        confidence = "verified_supported_math"
    elif evaluation._is_unanswerable(reference):
        confidence = "unverified_none"
    elif rationale_finals and mathematics:
        confidence = "source_rationale_agrees"
    elif (stated is not None or reference.casefold() in {"true", "false"}) and mathematics:
        confidence = "source_stated_scalar"
    else:
        confidence = "unsupported_source_answer"
    manual = manual or {}
    verdict = manual.get("verdict")
    automatically_verified = confidence == "verified_supported_math"
    reviewable = confidence in {"source_rationale_agrees", "source_stated_scalar", "unsupported_source_answer"}
    if reviewable and verdict == "verified":
        confidence = "verified_manual"
    grouping_safe = not row.get("document_identity_unverified")
    eligible = grouping_safe and verdict != "rejected" and (automatically_verified or confidence == "verified_manual")
    return {
        "domain": domain, "confidence": confidence, "d0": eligible,
        "d1": eligible and domain in {"arithmetic_word", "arithmetic_relation"},
        "compact": _compact(rationale, family) if eligible else "",
        "number_literals": count, "named_symbolic_variables": variables,
        "relation_marker": relation, "rationale_chars": len(rationale), "manual_verdict": verdict,
        "grouping_safe": grouping_safe,
    }


def read_reviews(path):
    raw = path.read_bytes()
    reviews = {}
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        review = json.loads(line, object_pairs_hook=sft._unique_keys, parse_constant=sft._reject_constant)
        if (not isinstance(review, dict) or set(review) != {"qa_sha256", "verdict", "evidence"}
                or not isinstance(review["qa_sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", review["qa_sha256"])
                or review["verdict"] not in ("verified", "rejected") or not isinstance(review["evidence"], str)
                or not review["evidence"].strip() or review["qa_sha256"] in reviews):
            raise ValueError(f"manual QA review line {number}: expected a unique source hash, verdict and evidence")
        reviews[review["qa_sha256"]] = review
    return reviews, hashlib.sha256(raw).hexdigest()


def _length_bucket(length):
    return "absent" if length == 0 else "1-120" if length <= 120 else "121-400" if length <= 400 else "401+"


class DocumentAudit:
    def __init__(self):
        self.domain = Counter()
        self.reasoning_lengths = Counter()
        self.counts = Counter()
        self.exact = set()
        self.numeric_template = set()

    def observe(self, _ordinal, source, extracted):
        self.counts["records"] += 1
        question, answer, rationale = extracted
        valid = bool(question and answer and not sft.SPECIAL.search(question + "\n" + answer))
        self.counts["explicit_qa_before_conflicts"] += valid
        if valid:
            self.reasoning_lengths[_length_bucket(len(rationale))] += 1
        raw = sft._clean(source.get("text")) or " ".join((question, answer, rationale)).strip()
        if not raw:
            return
        self.counts["text_records"] += 1
        domain, _, variables, _, relation = features(question or raw)
        self.domain[domain] += 1
        self.counts["with_symbolic_variables"] += variables > 0
        self.counts["with_relation_markers"] += relation
        self.counts["feature_preview_clipped_at_4096"] += len(question or raw) > 4096
        normalized = " ".join(unicodedata.normalize("NFC", raw).split())
        exact = hashlib.sha256(normalized.encode("utf-8")).digest()
        template = hashlib.sha256(_NUMBER.sub("<n>", _normalized(normalized[:4096])).casefold().encode("utf-8")).digest()
        self.counts["duplicate_preview_clipped_at_4096"] += len(normalized) > 4096
        self.counts["exact_duplicate_rows_beyond_first"] += exact in self.exact
        self.counts["preview_numeric_template_duplicates_beyond_first"] += template in self.numeric_template
        self.exact.add(exact)
        self.numeric_template.add(template)

    def summary(self):
        return {**self.counts, "domain": dict(self.domain),
                "explicit_qa_rationale_chars": dict(self.reasoning_lengths)}


def _direct(row):
    return {**{key: row[key] for key in ("id", "source_doc_id", "cluster_id", "question")},
            "answer": _strict_reference(row["answer"])}


def prepare(rows, evidence, documents, output, *, seed=42, dev_fraction=0.25, audit_per_stratum=2, augment=False,
            reviews=None, review_sha256=None):
    if output.exists() or type(audit_per_stratum) is not int or audit_per_stratum < 1:
        raise ValueError("use a new output directory and positive audit quota")
    split_blocker = None
    train, dev = [], []
    if len(rows) < 2:
        split_blocker = "fewer_than_two_extracted_QA"
    else:
        try:
            train, dev = sc_data.grouped_split(rows, seed, dev_fraction)
        except ValueError as exc:
            if "one connected group" not in str(exc):
                raise
            split_blocker = "one_connected_group"
    reviews = reviews or {}
    if set(reviews) - {_qa_identity(row) for row in rows}:
        raise ValueError("manual QA review references a row absent from this source version")
    scored = [(split, row, assess(row, reviews.get(_qa_identity(row))))
              for split, samples in (("train", train), ("dev", dev)) for row in samples]
    shared_dev = [_direct(row) for split, row, info in scored if split == "dev" and info["d0"]]
    d0 = [_direct(row) for split, row, info in scored if split == "train" and info["d0"]]
    d1 = [_direct(row) for split, row, info in scored if split == "train" and info["d1"]]
    paired = [(_direct(row), info["compact"]) for split, row, info in scored
              if split == "train" and info["d1"] and info["compact"]]
    cohorts = dict(zip(_ARMS, (d0, d1, [row for row, _ in paired],
                             [{**row, "rationale": compact} for row, compact in paired]), strict=True))
    witnesses = []
    skipped = {}
    if augment:
        cohorts["sc-a"] = []
        if d1 and shared_dev:
            def all_variants(row):
                return sc_data.linear_augment(row) + relational_augment(row)
            witnesses, skipped = sc_data._verified_variants(d1, dev, all_variants)
            if witnesses:
                cohorts["sc-a"] = d1 + [_direct(row) for row, _ in witnesses]
    groups = Counter(row["cluster_id"] for _, row, _ in scored)
    audit = {
        "schema_version": 1, **evidence, "documents": documents, "qa_after_exact_dedup": len(rows),
        "split_blocker": split_blocker,
        "grouped_qa": {"rows": len(scored), "train": len(train), "dev": len(dev), "components": len(groups),
                       "rows_in_multirow_components": sum(count for count in groups.values() if count > 1)},
        "qa_domain": dict(Counter(info["domain"] for _, _, info in scored)),
        "confidence": dict(Counter(info["confidence"] for _, _, info in scored)),
        "grouped_qa_without_stable_document_identity": sum(not info["grouping_safe"] for _, _, info in scored),
        "rationale_chars": dict(Counter(_length_bucket(info["rationale_chars"]) for _, _, info in scored)),
        "numeric_or_variable_features": {
            "multiple_numeric_literals": sum(info["number_literals"] >= 2 for _, _, info in scored),
            "named_symbolic_variables": sum(info["named_symbolic_variables"] > 0 for _, _, info in scored),
            "relation_marker": sum(info["relation_marker"] for _, _, info in scored),
        },
        "augmentation_skipped": skipped,
    }
    source = hashlib.sha256()
    for row in sorted(rows, key=lambda row: row["id"]):
        source.update(sc_data._encoded(row) + b"\n")
    source_hash = source.hexdigest()
    samples = defaultdict(list)
    for split, row, info in scored:
        samples[(split, info["domain"], info["confidence"])].append((row, info))
    audit_rows = [
        {"split": key[0], **row, **info, "qa_sha256": _qa_identity(row),
         "review_status": info["manual_verdict"] or "MANUAL_REVIEW_PENDING"}
        for key in sorted(samples)
        for row, info in sorted(samples[key], key=lambda sample: sc_data._digest([seed, sample[0]["id"]]))[:audit_per_stratum]
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp) / "prepared"
        work.mkdir()
        candidate_arms = {}
        pair_sha = sc_data._digest([row["id"] for row, _ in paired])
        for name, subset in cohorts.items():
            candidate_arms[name] = {"train_rows": len(subset), "dev_rows": len(shared_dev),
                                    "status": "PREPARED" if subset and shared_dev else "NOT_READY"}
            if not subset or not shared_dev:
                continue
            folder = work / name
            folder.mkdir()
            train_receipt = sc_data._write_rows(folder / "train.jsonl", subset)
            dev_receipt = sc_data._write_rows(folder / "dev.jsonl", shared_dev)
            manifest = {
                "schema_version": 1, **evidence, "variant": name, "source_sha256": source_hash,
                "split_seed": seed, "dev_fraction_requested": dev_fraction,
                "splits": {"train": train_receipt, "dev": dev_receipt},
            }
            if name in {"d1-paired", "compact-cot"}:
                manifest["paired_row_ids_sha256"] = pair_sha
            if review_sha256:
                manifest["manual_qa_review_sha256"] = review_sha256
            if name == "sc-a":
                manifest["augmentation"] = sc_data._write_rows(folder / "augmentation-audit.jsonl",
                                                                [{**proof, "proof": row["rationale"]}
                                                                 for row, proof in witnesses])
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            candidate_arms[name]["splits"] = manifest["splits"]
        audit["arms"] = candidate_arms
        audit["manual_audit"] = {"status": "MANUAL_REVIEW_PENDING", "per_stratum": audit_per_stratum,
                                 "decisions_sha256": review_sha256, "decisions": len(reviews),
                                 "strata": [{"split": key[0], "domain": key[1], "confidence": key[2],
                                             "eligible": len(samples[key]), "queued": min(len(samples[key]), audit_per_stratum)}
                                            for key in sorted(samples)],
                                 **sc_data._write_rows(work / "manual-review.jsonl", audit_rows)}
        (work / "quality-audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        work.rename(output)
    return audit


_TOY_RELATIONAL = (
    {"id": "sticker", "source_doc_id": "doc-e", "answer": "14",
     "question": "Mia has 4 more stickers than Noah. Together they have 24 stickers. How many stickers does Mia have?",
     "rationale": "(24 - 4) / 2 = 10\n10 + 4 = 14\nFinal answer: 14"},
    {"id": "marble", "source_doc_id": "doc-f", "answer": "8",
     "question": "Lina has 3 more marbles than Omar. Together they have 19 marbles. How many marbles does Omar have?",
     "rationale": "(19 - 3) / 2 = 8\nFinal answer: 8"},
    {"id": "geometry", "source_doc_id": "doc-g", "answer": "6",
     "question": "Calculate the perimeter of an equilateral triangle with side length 2.",
     "rationale": "Final answer: 6"},
    {"id": "bad", "source_doc_id": "doc-h", "answer": "99",
     "question": "Jade has 9 more buttons than Will. Together they have 11 buttons. How many buttons does Jade have?",
     "rationale": "Final answer: 99"},
    {"id": "none", "source_doc_id": "doc-i", "answer": "None",
     "question": "How many coins are currently kept inside the box?"},
)


def toy_reviews(rows):
    proofs = {
        "c": "Triangle area is 6 * 10 / 2 = 30.",
        "d": "The positive divisors of 9 are exactly 1, 3 and 9.",
        "geometry": "All three sides are 2, yielding perimeter 6.",
    }
    return {_qa_identity(row): {"verdict": "verified", "evidence": proofs[row["id"]]}
            for row in rows if row["id"] in proofs}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--toy", action="store_true")
    source.add_argument("--archive", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--qa-review", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-fraction", type=float, default=0.25)
    parser.add_argument("--audit-per-stratum", type=int, default=2)
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args(argv)
    try:
        if not 0 < args.dev_fraction < 1:
            raise ValueError("dev fraction must lie strictly between zero and one")
        documents = DocumentAudit()
        if args.toy:
            if args.qa_review:
                raise ValueError("toy mode uses its included proof receipts")
            rows, evidence = [*sc_data._TOY_ROWS, *_TOY_RELATIONAL], {"scope": sft.TOY, "status": "SYNTHETIC_SMOKE"}
            for position, row in enumerate(rows, 1):
                documents.observe(position, row, (row["question"], row["answer"], row.get("rationale", "")))
            reviews = toy_reviews(rows)
            review_sha256 = sc_data._digest(reviews)
        else:
            rows, evidence = sc_data._course_qa(args.archive, args.approval, observe_source=documents.observe,
                                                 allow_insufficient=True, group_document_aliases=True)
            reviews, review_sha256 = read_reviews(args.qa_review) if args.qa_review else ({}, None)
        result = prepare(rows, evidence, documents.summary(), args.output, seed=args.seed,
                         dev_fraction=args.dev_fraction, audit_per_stratum=args.audit_per_stratum,
                         augment=args.augment, reviews=reviews, review_sha256=review_sha256)
    except (OSError, ValueError, UnicodeError, BadZipFile, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
