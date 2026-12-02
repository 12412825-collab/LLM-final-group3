"""Build the first D0 split from explicit, independently checked course-source arithmetic."""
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
from zipfile import ZipFile

from . import sc_data, sft

MATH = re.compile(r"\\\(([^$\n]{1,140}?)\\\)|\\\[([^$\n]{1,140}?)\\\]|\$([^$\n]{1,140}?)\$")
OPERATORS = {r"\times": "*", r"\cdot": "*", r"\div": "/", "×": "*", "÷": "/", "−": "-"}
FRAC = re.compile(r"\\(?:d?frac|tfrac)\s*\{(-?\d{1,8})\}\s*\{(\d{1,8})\}")
LITERAL = r"[+-]?(?:\d{1,8}(?:\.\d{1,6})?|\.\d{1,6})"
SCALAR = re.compile(rf"({LITERAL})(?:\s*/\s*([1-9]\d{{0,7}}))?")
PERCENT = re.compile(r"\bWhat is (\d{1,3}(?:\.\d{1,3})?)\s*(?:%|percent) of (\d{1,7}(?:\.\d{1,3})?)\s*\?", re.I)
NEAR_ANSWER = re.compile(rf"^\s*(?:(?:answer|solution)\s*:\s*|the answer is\s+)(?:\\\(|\$)?({LITERAL})(?:\\\)|\$)?[ \t]*[.!]?[ \t]*(?:\r?\n|\Z)", re.I)
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_ARITHMETIC = re.compile(r"[0-9().+*/\- \t]{1,96}")
_SYMBOLS = str.maketrans({"−": "-", "×": "*", "÷": "/", "⁄": "/", "∕": "/"})


def _normalized(text):
    return unicodedata.normalize("NFKC", text).translate(_SYMBOLS)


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


def convert(text):
    for old, new in OPERATORS.items():
        text = text.replace(old, new)
    for spacing in (r"\,", r"\;", r"\!", r"\left", r"\right"):
        text = text.replace(spacing, "")
    return FRAC.sub(r"(\1/\2)", text).strip()


def equation(span):
    if span.count("=") != 1:
        return
    left, right = (part.strip() for part in span.split("="))
    rhs = FRAC.fullmatch(right)
    scalar = SCALAR.fullmatch(right)
    if not rhs and not scalar:
        return
    pair = rhs or scalar
    try:
        answer = Fraction(pair[1]) / Fraction(pair[2] or 1)
        expression = convert(left)
        value, tree = _arithmetic(expression)
        if tree[0] == "literal" or value != answer or abs(answer) > 10**8:
            return
        syntax = ast.parse(expression, mode="eval").body
        operations = sum(isinstance(node, ast.BinOp) for node in ast.walk(syntax))
        if not 1 <= operations <= 8 or len(str(answer)) > 22:
            return
        # Put spaces around operators so signed literals do not swallow the operator in split shingling.
        rendered = ast.unparse(syntax)
        if _arithmetic(rendered)[0] != answer:
            return
        skeleton = re.sub(r"\d+(?:\.\d+)?", "#", rendered)
    except (ValueError, SyntaxError, ZeroDivisionError, RecursionError):
        return
    return f"Evaluate {rendered}.", str(answer), skeleton, operations


def pick(text):
    for match in PERCENT.finditer(text):
        nearby = NEAR_ANSWER.match(text[match.end():match.end() + 100])
        if nearby and Fraction(nearby[1]) == Fraction(match[1]) * Fraction(match[2]) / 100:
            return match.group(), str(Fraction(nearby[1])), "percent-of", match.start(), match.end() + nearby.end()
    best = None
    for match in MATH.finditer(text):
        span = next(group for group in match.groups() if group is not None)
        result = equation(span)
        if result:
            question, answer, skeleton, operations = result
            if best is None or operations > best[0]:
                best = (operations, question, answer, skeleton, match.start(), match.end())
    return best[1:] if best else None


def sample(rows, limit):
    # Cycle through held-out near-duplicate groups before taking a second item from any group.
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda x: sc_data._digest([42, x["id"]])):
        groups[row["cluster_id"]].append(row)
    result = []
    ordered = sorted(groups, key=lambda key: sc_data._digest([42, key]))
    while ordered and len(result) < limit:
        remaining = []
        for key in ordered:
            result.append(groups[key].pop())
            if len(result) == limit:
                break
            if groups[key]:
                remaining.append(key)
        ordered = remaining
    return result


def build(archive, approval_file, output, train_limit, dev_limit):
    approval = sft._approval(approval_file)
    if output.exists() or min(train_limit, dev_limit) < 1:
        raise ValueError("use a new run directory and positive split limits")
    rows, provenance, families = [], {}, Counter()
    seen_docs = set()
    with archive.open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if archive_hash != approval["archive_sha256"].lower():
            raise ValueError("course archive identity mismatch")
        stream.seek(0)
        with ZipFile(stream) as z:
            corpus = sft._archive_records(z, approval["records_member"])
            count = 0
            for count, item in enumerate(corpus, 1):
                if not isinstance(item, dict) or item.get("split") not in (None, "train", "training") or sft.EVALUATION_MARKERS.intersection(item):
                    raise ValueError("unexpected source record")
                text = item["text"]
                doc = item["metadata"].get("warc_id")
                if not isinstance(doc, str) or not doc or doc in seen_docs:
                    continue
                chosen = pick(text)
                if not chosen:
                    continue
                seen_docs.add(doc)
                question, answer, family, begin, end = chosen
                row_id = f"doc-{count}-{begin}"
                source_doc_id = sc_data._digest(doc)
                rows.append(dict(id=row_id, source_doc_id=source_doc_id, question=question,
                                 answer=answer, cluster_id=sc_data._digest(["formula", family])))
                provenance[row_id] = {"row": count, "archive_id": item["id"], "start": begin, "end": end,
                                      "span_sha256": hashlib.sha256(text[begin:end].encode()).hexdigest(),
                                      "structure": family}
                families[family] += 1
    if count != sft.COURSE_ROWS:
        raise ValueError("course record count mismatch")
    unique, dedup = sc_data.deduplicate_source_qa(rows)
    train, dev = sc_data.grouped_split(unique, seed=42, dev_fraction=.15)
    train, dev = sample(train, train_limit), sample(dev, dev_limit)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "d0"
        folder.mkdir()
        splits = {name: sc_data._write_rows(folder / f"{name}.jsonl", part)
                  for name, part in (("train", train), ("dev", dev))}
        lineage = sc_data._write_rows(folder / "lineage.jsonl",
                                      [{"id": r["id"], **provenance[r["id"]]} for r in train + dev])
        schema = {"schema_version": 1, "scope": "COURSE_SOURCE_VERIFIED", "status": "DATA_PROVENANCE_VERIFIED",
                  "variant": "D0-source-arithmetic-v1", "archive_sha256": archive_hash,
                  "approval_sha256": hashlib.sha256(approval_file.read_bytes()).hexdigest(), "splits": splits,
                  "source_sha256": approval["records_sha256"], "lineage": lineage, "seed": 42,
                  "records": count, "source_rows_with_verified_qa": len(rows), "unique_qa": len(unique),
                  "distinct_structures_before_split": len(families), "deduplication": dedup,
                  "cluster_counts": {n:len({r["cluster_id"] for r in part}) for n, part in (("train", train), ("dev", dev))}}
        (folder / "manifest.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
        folder.rename(output)
    print(json.dumps(schema, sort_keys=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "approval", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--train-limit", type=int, default=3072)
    cli.add_argument("--dev-limit", type=int, default=48)
    args = cli.parse_args()
    build(args.archive, args.approval, args.output, args.train_limit, args.dev_limit)
