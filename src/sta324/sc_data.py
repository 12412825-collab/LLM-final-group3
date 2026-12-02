"""Prepare private grouped train/dev files from the verified course archive."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
from itertools import accumulate
import json
from math import ceil
from pathlib import Path
import re
import tempfile
import unicodedata
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from zipfile import BadZipFile, ZipFile

from . import evaluation, sft


_WORD = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)|[^\W\d_]+|[^\s]", re.UNICODE)
_NUMERIC = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)")
_NEAR_DUPLICATE_THRESHOLD = Fraction(4, 5)
_MATH_PUNCTUATION = str.maketrans({"−": "-", "⁄": "/", "∕": "/"})
_WARC_UUID = re.compile(
    r"urn:uuid:([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})",
    re.IGNORECASE | re.ASCII,
)
_BOUNDED_LINEAR = re.compile(
    r"Find integer x in \[(-?\d{1,6}), (-?\d{1,6})\] such that "
    r"(-?\d{1,6})\*x ([+-]) (\d{1,6}) = (-?\d{1,8})\.", re.ASCII
)


def _encoded(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")


def _digest(value):
    return hashlib.sha256(_encoded(value)).hexdigest()


def _tokens(text):
    normalized = unicodedata.normalize("NFKC", text).casefold().translate(_MATH_PUNCTUATION)
    tokens = _WORD.findall(normalized)
    return tuple("<number>" if _NUMERIC.fullmatch(token) else token for token in tokens)


def _shingles(tokens):
    if len(tokens) < 3:
        return {tokens}
    return set(zip(tokens, tokens[1:], tokens[2:]))


def _is_near_duplicate(left, right, threshold):
    lower, upper = sorted((len(left), len(right)))
    if lower < threshold * upper:
        return False
    shared = len(left & right)
    return shared >= threshold * (len(left) + len(right) - shared)


def grouped_split(rows, seed=42, dev_fraction=0.15, threshold=_NEAR_DUPLICATE_THRESHOLD):
    """Keep transitive document, known cluster and lexical duplicate links together."""
    if not 0 < dev_fraction < 1 or not 0 < threshold <= 1:
        raise ValueError("invalid split fraction or near-duplicate threshold")
    threshold = Fraction(str(threshold))
    if len(rows) < 2:
        raise ValueError("need at least two rows for grouped train/dev")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(rows):
        raise ValueError("source QA row ids must be unique")
    parents = list(range(len(rows)))
    group_sizes = [1] * len(rows)

    def root(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def join(left, right):
        left, right = root(left), root(right)
        if left == right:
            return
        if group_sizes[left] < group_sizes[right]:
            left, right = right, left
        parents[right] = left
        group_sizes[left] += group_sizes[right]

    seen = {}
    for index, row in enumerate(rows):
        for field in ("source_doc_id", "cluster_id"):
            if row.get(field):
                key = (field, row[field])
                join(index, seen.setdefault(key, index))

    signatures = {}
    for index, row in enumerate(rows):
        signature = frozenset(_shingles(_tokens(row["question"])))
        join(index, signatures.setdefault(signature, index))
    frequency = Counter(gram for signature in signatures for gram in signature)
    prefixes = defaultdict(list)
    for signature, index in signatures.items():
        length = len(signature)
        prefix = sorted(signature, key=lambda gram: (frequency[gram], gram))[:length - ceil(threshold * length) + 1]
        candidates = set(previous for gram in prefix for previous in prefixes[gram])
        for previous in candidates:
            other, previous_index = previous
            if root(index) != root(previous_index) and _is_near_duplicate(signature, other, threshold):
                join(index, previous_index)
        for gram in prefix:
            prefixes[gram].append((signature, index))

    components = defaultdict(list)
    for index, row in enumerate(rows):
        components[root(index)].append(row)
    if len(components) < 2:
        raise ValueError("all rows form one connected group; train/dev would leak")

    groups = [(_digest(sorted(row["id"] for row in group)), group) for group in components.values()]
    groups.sort(key=lambda item: (_digest([seed, item[0]]), item[0]))
    target_dev_rows = round(len(rows) * dev_fraction)
    prefix_sizes = list(accumulate(len(group) for _, group in groups))
    dev_group_count = min(
        range(1, len(groups)),
        key=lambda index: (abs(prefix_sizes[index - 1] - target_dev_rows), index),
    )
    train, dev = [], []
    for position, (cluster_id, group) in enumerate(groups):
        split = dev if position < dev_group_count else train
        split.extend({**row, "cluster_id": cluster_id} for row in group)
    return sorted(train, key=lambda row: row["id"]), sorted(dev, key=lambda row: row["id"])


def _equation(lower, upper, coefficient, offset, target):
    sign = "+" if offset >= 0 else "-"
    return f"Find integer x in [{lower}, {upper}] such that {coefficient}*x {sign} {abs(offset)} = {target}."


def linear_augment(row):
    """Verify a specific bounded linear form and emit train-only variants with proofs."""
    match = _BOUNDED_LINEAR.fullmatch(row["question"])
    if not match:
        return []
    lower, upper, coefficient, sign, offset, target = match.groups()
    lower, upper, coefficient, offset, target = map(int, (lower, upper, coefficient, offset, target))
    offset = offset if sign == "+" else -offset
    if not (lower < upper and coefficient and (target - offset) % coefficient == 0):
        return []
    solution = (target - offset) // coefficient
    if not (lower <= solution <= upper and row["answer"].strip() == str(solution)):
        return []

    new_solution = solution + 1 if solution < upper else solution - 1
    transformed = [
        ("numeric", coefficient, offset, offset + coefficient * new_solution, new_solution),
        ("scale", 2 * coefficient, 2 * offset, 2 * target, solution),
    ]
    results = []
    for kind, a, b, c, expected in transformed:
        if a == 0 or not lower <= expected <= upper or a * expected + b != c:
            raise RuntimeError("invalid transformed linear equation")
        proof = f"Subtract {b} from both sides and divide by {a}; x = {expected}, which is in the interval."
        results.append((kind, _equation(lower, upper, a, b, c), str(expected), proof, {}))

    # The only retained predicates are integrality and the interval. The target is x itself.
    witnesses = (lower, upper)
    if not (all(type(x) is int and lower <= x <= upper for x in witnesses) and witnesses[0] != witnesses[1]):
        raise RuntimeError("invalid non-uniqueness witnesses")
    question = f"What is the unique value of integer x in [{lower}, {upper}]?"
    proof = f"Both x = {lower} and x = {upper} meet the stated conditions and have different values."
    results.append(("remove-equation", question, "None", proof, {"witness_x_and_target": list(witnesses)}))
    identity = {key: row[key] for key in ("source_doc_id", "cluster_id")}
    return [
        (
            {**identity, "id": f"{row['id']}:sc-a:{kind}", "question": question, "answer": answer, "rationale": proof},
            {"variant": kind, "parent_id": row["id"], "target_values": witness.get("witness_x_and_target", [])},
        )
        for kind, question, answer, proof, witness in results
    ]


def deduplicate_source_qa(rows):
    """Quarantine conflicting exact questions and preserve links to deduplicated documents."""
    questions = defaultdict(list)
    for row in rows:
        question_key = " ".join(unicodedata.normalize("NFC", row["question"]).split())
        questions[question_key].append(row)
    selected = []
    neighbors = defaultdict(set)
    counts = Counter()
    for matches in questions.values():
        if len(matches) == 1:
            selected.extend(matches)
            continue
        documents = sorted({row["source_doc_id"] for row in matches})
        for document in documents[1:]:
            neighbors[documents[0]].add(document)
            neighbors[document].add(documents[0])

        answer_keys = set()
        for row in matches:
            value = " ".join(unicodedata.normalize("NFC", row["answer"]).split())
            number = evaluation._number(value)
            answer_keys.add(("literal", value) if number is None else ("numeric", number))
        if len(answer_keys) != 1:
            counts["conflicting_exact_question_groups"] += 1
            counts["conflicting_exact_question_rows"] += len(matches)
            continue
        selected.append(min(matches, key=lambda row: (
            bool(row.get("document_identity_unverified")), not bool(row.get("rationale")), row["id"]
        )))
        counts["duplicate_equivalent_qa_rows"] += len(matches) - 1

    doc_cluster = {}
    for document in sorted(neighbors):
        if document in doc_cluster:
            continue
        pending = [document]
        doc_cluster[document] = document
        while pending:
            for other in neighbors[pending.pop()]:
                if other not in doc_cluster:
                    doc_cluster[other] = document
                    pending.append(other)
    normalized = []
    for row in selected:
        group = doc_cluster.get(row["source_doc_id"])
        normalized.append({**row, "cluster_id": _digest(["exact-linked-documents", group])} if group else row)
    return normalized, dict(counts)


def _canonical_source_url(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 4096:
        return ""
    try:
        url = urlsplit(value.strip())
        if url.scheme not in {"https", "http"} or not url.hostname or "@" in url.netloc:
            return ""
        host = url.hostname.casefold()
        if ":" in host:
            host = f"[{host}]"
        if url.port is not None and (url.scheme, url.port) not in {("http", 80), ("https", 443)}:
            host = f"{host}:{url.port}"
        query = urlencode(sorted(
            (key, val) for key, val in parse_qsl(url.query, keep_blank_values=True, max_num_fields=100)
            if not key.casefold().startswith("utm_") and key.casefold() not in {"fbclid", "gclid"}
        ))
        return urlunsplit((url.scheme, host, url.path or "/", query, ""))
    except ValueError:
        return ""


def _warc_record_key(value):
    """Canonical UUID for a WARC record identifier."""
    if not isinstance(value, str) or len(value) > 64:
        return ""
    value = value.strip()
    if value.startswith("<") and value.endswith(">"):
        value = value[1:-1]
    match = _WARC_UUID.fullmatch(value)
    return match[1].lower() if match else ""


def get_warc_id(source):
    """Return the verified raw WARC ID so existing D0 digests remain comparable."""
    metadata = source.get("metadata")
    nested = metadata.get("warc_id") if isinstance(metadata, dict) else None
    top_level = source.get("warc_id")
    nested_key, top_level_key = _warc_record_key(nested), _warc_record_key(top_level)
    if nested_key and top_level_key and nested_key != top_level_key:
        raise ValueError("conflicting metadata and top-level WARC record IDs")
    if nested_key:
        return nested
    return top_level if top_level_key else ""


def _raw_document_key(raw_id, ordinal):
    return _digest(["archive-raw-id", raw_id]) if raw_id else _digest(["archive-ordinal", ordinal])


class _SourceDocuments:
    def __init__(self, *, raw_id_documents=False):
        self.parents = {}
        self.stable = set()
        self.raw_id_documents = raw_id_documents

    def root(self, key):
        while self.parents[key] != key:
            self.parents[key] = self.parents[self.parents[key]]
            key = self.parents[key]
        return key

    def add(self, source, ordinal):
        raw_id = sft._clean(source.get("id"))
        raw = _raw_document_key(raw_id, ordinal)
        meta = source.get("metadata")
        containers = (source, meta) if isinstance(meta, dict) else (source,)
        aliases = {
            _digest(["source-document-id", ident])
            for record in containers for field in ("document_id", "source_doc_id", "source_document_id", "doc_id")
            if (ident := sft._clean(record.get(field))) and len(ident) <= 512
        } | {
            _digest(["source-url", url])
            for record in containers for field in ("url", "source_url", "original_url", "canonical_url")
            if (url := _canonical_source_url(record.get(field)))
        }
        if warc := _warc_record_key(get_warc_id(source)):
            aliases.add(_digest(["source-warc-record-id", warc]))
        self.stable.update(aliases)
        if self.raw_id_documents and raw_id:
            self.stable.add(raw)
        for key in aliases | {raw}:
            self.parents.setdefault(key, key)
        for alias in aliases:
            first, second = sorted((self.root(alias), self.root(raw)))
            self.parents[second] = first
        return raw


def _course_qa(archive, approval_path, *, observe_source=None, observe_document_groups=None,
               allow_insufficient=False, group_document_aliases=False):
    approval = sft._approval(approval_path)
    counts = Counter()
    rows = []
    raw_id_documents = False
    if group_document_aliases and {"document_id_field", "document_id_evidence"}.intersection(approval):
        explanation = approval.get("document_id_evidence")
        if approval.get("document_id_field") != "id" or not isinstance(explanation, str) or not explanation.strip():
            raise ValueError("the optional one-original-document-per-id schema needs explicit evidence")
        raw_id_documents = True
    documents = _SourceDocuments(raw_id_documents=raw_id_documents) if group_document_aliases else None
    if observe_document_groups and not documents:
        raise ValueError("source group observation requires document alias grouping")
    with archive.open("rb") as stream:
        archive_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        if archive_sha256 != approval["archive_sha256"].lower():
            raise ValueError("course archive SHA-256 does not match approval")
        stream.seek(0)
        with ZipFile(stream) as bundle:
            for ordinal, source in enumerate(sft._archive_records(bundle, approval["records_member"]), 1):
                counts["source_rows"] += 1
                if not isinstance(source, dict):
                    counts["malformed_rows"] += 1
                    if observe_source:
                        observe_source(ordinal, {}, ("", "", ""))
                    continue
                if source.get("split") not in (None, "train", "training") or sft.EVALUATION_MARKERS.intersection(source):
                    raise ValueError(f"non-training source record at archive row {ordinal}")
                document_id = documents.add(source, ordinal) if documents else (
                    sft._clean(source.get("id")) or f"source-{ordinal}"
                )
                question, answer, rationale = sft._source_parts(source)
                if observe_source:
                    observe_source(ordinal, source, (question, answer, rationale))
                if not question or not answer or sft.SPECIAL.search(question + "\n" + answer):
                    counts["no_explicit_qa"] += 1
                    continue
                row = {"id": f"source-{ordinal}", "source_doc_id": document_id, "question": question, "answer": answer}
                if rationale and rationale != answer and not sft.SPECIAL.search(rationale):
                    row["rationale"] = rationale
                rows.append(row)
    if counts["source_rows"] != sft.COURSE_ROWS:
        raise ValueError(f"expected exactly {sft.COURSE_ROWS} course source records")
    if documents:
        stable = {documents.root(key) for key in documents.stable}
        counts["stable_document_components"] = len(stable)
        if observe_document_groups:
            def lookup(raw_id, ordinal):
                group = documents.root(_raw_document_key(sft._clean(raw_id), ordinal))
                return group, group in stable

            observe_document_groups(lookup)
        for row in rows:
            row["source_doc_id"] = documents.root(row["source_doc_id"])
            if row["source_doc_id"] not in stable:
                row["document_identity_unverified"] = True
                counts["explicit_qa_without_stable_document_identity"] += 1
    rows, deduplicated = deduplicate_source_qa(rows)
    counts.update(deduplicated)
    if len(rows) < 2 and not allow_insufficient:
        raise ValueError(
            f"only {len(rows)} unambiguous explicit QA rows for internal train/dev "
            f"({counts['no_explicit_qa']} absent or unusable, "
            f"{counts['conflicting_exact_question_rows']} quarantined for answer conflicts)"
        )
    return rows, {
        "scope": "COURSE_SOURCE_VERIFIED", "status": "DATA_PROVENANCE_VERIFIED",
        "archive_sha256": archive_sha256, "approval_sha256": hashlib.sha256(approval_path.read_bytes()).hexdigest(),
        **({"raw_id_verified_as_original_document": raw_id_documents} if group_document_aliases else {}),
        "source_counts": dict(counts),
    }


def _write_rows(path, rows):
    with path.open("xb") as stream:
        for row in rows:
            stream.write(_encoded(row) + b"\n")
    with path.open("rb") as stream:
        return {"sha256": hashlib.file_digest(stream, "sha256").hexdigest(), "rows": len(rows)}


def _verified_variants(train, dev, augmenter=linear_augment):
    dev_signatures = {frozenset(_shingles(_tokens(row["question"]))) for row in dev}
    seen = {row["question"] for row in train}
    variants = []
    skipped = Counter()
    for source in train:
        for variant, audit in augmenter(source):
            candidate_signature = _shingles(_tokens(variant["question"]))
            if variant["question"] in seen:
                skipped["duplicate_training_question"] += 1
            elif any(_is_near_duplicate(candidate_signature, signature, _NEAR_DUPLICATE_THRESHOLD)
                     for signature in dev_signatures):
                skipped["near_duplicate_of_dev"] += 1
            else:
                variants.append((variant, audit))
                seen.add(variant["question"])
    return variants, dict(skipped)


_TOY_ROWS = (
    {"id": "a", "source_doc_id": "doc-a", "question": "Find integer x in [0, 8] such that 2*x + 3 = 9.", "answer": "3"},
    {"id": "b", "source_doc_id": "doc-b", "question": "Find integer x in [1, 7] such that 4*x + 1 = 13.", "answer": "3"},
    {"id": "c", "source_doc_id": "doc-c", "question": "What is the area of a triangle of height six and base ten?", "answer": "30"},
    {"id": "d", "source_doc_id": "doc-d", "question": "How many positive integers evenly divide the number nine?", "answer": "3"},
)


def write_splits(rows, evidence, output, seed=42, dev_fraction=0.15, augment=False):
    if output.exists():
        raise ValueError("output directory already exists")
    train, dev = grouped_split(rows, seed, dev_fraction)
    variants, skipped = _verified_variants(train, dev) if augment else ([], {})
    if augment and not variants:
        raise ValueError("no supported verified SC-A transformations in the grouped train split")
    # Publish both files and their manifest together.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp) / "prepared"
        work.mkdir()
        digest = hashlib.sha256()
        for row in sorted(rows, key=lambda row: row["id"]):
            digest.update(_encoded(row) + b"\n")
        prepared_train = train + [row for row, _ in variants]
        manifest = {
            "schema_version": 1, **evidence, "source_sha256": digest.hexdigest(), "split_seed": seed,
            "dev_fraction_requested": dev_fraction, "near_duplicate_jaccard": 0.8,
            "variant": "SC-A" if augment else "original",
            "splits": {"train": _write_rows(work / "train.jsonl", prepared_train),
                       "dev": _write_rows(work / "dev.jsonl", dev)},
            "augmentation": dict(Counter(audit["variant"] for _, audit in variants)),
            "augmentation_skipped": skipped,
        }
        if variants:
            manifest["augmentation_audit"] = _write_rows(
                work / "augmentation-audit.jsonl", [audit for _, audit in variants]
            )
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        work.rename(output)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--toy", action="store_true")
    source.add_argument("--archive", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-fraction", type=float, default=0.15)
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.toy:
            rows, evidence = _TOY_ROWS, {"scope": sft.TOY, "status": "SYNTHETIC_SMOKE"}
        else:
            rows, evidence = _course_qa(args.archive, args.approval, group_document_aliases=True)
            if any(row.get("document_identity_unverified") for row in rows):
                raise ValueError("explicit QA has unverified original document identity")
        report = write_splits(rows, evidence, args.output, args.seed, args.dev_fraction, args.augment)
    except (OSError, ValueError, UnicodeError, BadZipFile, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
