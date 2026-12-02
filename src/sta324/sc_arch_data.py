"""Verify private post-training inputs and adapt published views to the existing runner."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

from . import evaluation, sc_data, sft


_FROZEN_D0 = "d00577a84ed553206bb77b28f910276993090ee6bca1fea0625a8482d7f07928"
_SOLO_PENDING = "SOURCE_AND_PROTECTION_AUDITED_PENDING_REAL_LABEL_RECEIPT"
_SOLO_FINAL = "AUDITED_DATA_ONLY_TRAIN_VIEWS"
_CAP = 64
_VIEWS = {"D1": "D1.paired.jsonl", "D2": "D2.paired.jsonl", "short-only": "short-only.jsonl"}
_LEDGERS = ("group-members.jsonl", "group-edges.jsonl", "lineage.jsonl", "source-index.jsonl",
            "dispositions.jsonl", "quarantine.jsonl")
_TUPLE_COMPONENT = r"-?\d+(?:\.\d+|/[1-9]\d*)?"
_TUPLE = re.compile(rf"\({_TUPLE_COMPONENT}(?:,{_TUPLE_COMPONENT})+\)", re.ASCII)
_WARC = re.compile(r"<urn:uuid:([a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})>", re.IGNORECASE | re.ASCII)
_STOP_IDS = [151643, 151645]
_TOKENIZER_FILES = {"config.json", "generation_config.json", "merges.txt", "tokenizer.json",
                    "tokenizer_config.json", "vocab.json"}


def _hex(value, size=64):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]+", value) is not None and len(value) == size


def _canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _fingerprint(value):
    return sha256(_canonical(value)).hexdigest()


def _object(raw, label):
    try:
        value = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=sft._unique_keys, parse_constant=sft._reject_constant)
    except (ValueError, RecursionError):
        raise ValueError(f"{label} is not valid JSON") from None
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _bound_jsonl(root, name, receipt):
    raw = (root / name).read_bytes()
    if not _hex(receipt.get("sha256")) or sha256(raw).hexdigest() != receipt["sha256"]:
        raise ValueError(f"{name} file hash mismatch")
    rows = [_object(line, f"{name} line {number}") for number, line in enumerate(raw.splitlines(), 1)]
    if type(receipt.get("rows")) is not int or len(rows) != receipt["rows"]:
        raise ValueError(f"{name} rows do not match its receipt")
    return rows


def _unique(rows, field, label):
    output = {}
    for row in rows:
        key = row.get(field)
        if type(key) not in (str, int) or key in output or not key:
            raise ValueError(f"{label} has an invalid or repeated {field}")
        output[key] = row
    return output


def _question_key(question):
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def _course_ok(approval, archive_hash, approval_hash, member=None):
    checked = sft._approval(approval)
    if (checked["archive_sha256"].lower() != archive_hash
            or sha256(approval.read_bytes()).hexdigest() != approval_hash
            or (member is not None and checked["records_member"] != member)):
        raise ValueError("DATA_PROVENANCE_PENDING: course approval does not bind this dataset")


def _frozen(root, approval):
    raw = (root / "manifest.json").read_bytes()
    signature = sha256(raw).hexdigest()
    if signature != _FROZEN_D0:
        raise ValueError("not the frozen D0 training manifest")
    manifest = _object(raw, "D0 manifest")
    if (manifest["status"] != "DATA_PROVENANCE_VERIFIED" or manifest["scope"] != "COURSE_SOURCE_VERIFIED"
            or not _hex(manifest["source_sha256"])):
        raise ValueError("D0 provenance is incomplete")
    _course_ok(approval, manifest["archive_sha256"], manifest["approval_sha256"])
    splits = {name: _bound_jsonl(root, name + ".jsonl", manifest["splits"][name]) for name in ("train", "dev")}
    lineage = _unique(_bound_jsonl(root, "lineage.jsonl", manifest["lineage"]), "id", "D0 lineage")
    required = {"id", "source_doc_id", "cluster_id", "question", "answer"}
    for items in splits.values():
        for row in items:
            if (set(row) != required or any(not isinstance(value, str) or not value.strip() for value in row.values())
                    or not _hex(row["source_doc_id"]) or not _hex(row["cluster_id"])
                    or sft.SPECIAL.search(row["question"]) or evaluation._number(row["answer"]) is None):
                raise ValueError("D0 has an unusable or unverified training row")
    indexed = _unique(splits["train"] + splits["dev"], "id", "D0")
    if set(indexed) != set(lineage):
        raise ValueError("D0 lineage coverage differs from the frozen splits")
    for field in ("source_doc_id", "cluster_id", "question"):
        transform = _question_key if field == "question" else str
        if {transform(row[field]) for row in splits["train"]} & {transform(row[field]) for row in splits["dev"]}:
            raise ValueError("D0 train/dev share a protected identity")
    return splits, {
        "source_kind": "frozen_d0", "prepared_manifest_sha256": signature, "archive_sha256": manifest["archive_sha256"],
        "approval_sha256": manifest["approval_sha256"], "train_sha256": manifest["splits"]["train"]["sha256"],
        "dev_sha256": manifest["splits"]["dev"]["sha256"], "lineage_sha256": manifest["lineage"]["sha256"],
        "scope": manifest["scope"], "status": manifest["status"], "source_sha256": manifest["source_sha256"],
        "train_rows": len(splits["train"]), "dev_rows": len(splits["dev"]),
    }


def _bounded(rows, limit, seed, identity=None):
    if type(seed) is not int or type(limit) is not int or not 1 <= limit <= min(_CAP, len(rows)):
        raise ValueError("requested the wrong number of pool rows or an invalid seed")
    keys = [(row['id'] if identity is None else identity(row), row) for row in rows]
    return [row for _, row in sorted(keys, key=lambda item: (_fingerprint([seed, item[0]]), item[0]))[:limit]]


def load_d0_pool(root, approval, *, limit, seed=42):
    splits, evidence = _frozen(root, approval)
    chosen = _bounded(splits["train"], limit, seed)
    return chosen, {**evidence, "seed": seed, "rows": len(chosen), "ordered_pool_sha256": _fingerprint(chosen),
                    "usage": "zero_update_diagnostic"}


def load_d0_sft(root, approval, *, limit, seed=42):
    splits, evidence = _frozen(root, approval)
    chosen = _bounded(splits["train"], limit, seed)
    return {"train": chosen, "dev": splits["dev"]}, {**evidence, "seed": seed, "rows": len(chosen),
            "ordered_pool_sha256": _fingerprint(chosen), "usage": "bounded_interface_validation",
            "splits": _split_records(chosen, splits["dev"], evidence["dev_sha256"])}


def load_d0_dev(root, approval):
    splits, evidence = _frozen(root, approval)
    return splits["dev"], {**evidence, "rows": len(splits["dev"]), "usage": "arithmetic_regression_only"}


def _split_records(train, dev, dev_sha256):
    return {
        "train": {"rows": len(train), "sha256": _fingerprint(train), "encoding": "canonical-json-array"},
        "dev": {"rows": len(dev), "sha256": dev_sha256, "encoding": "frozen-jsonl-bytes"},
    }


def _adapt_solo(row, lineage, version, variant):
    fields = {"candidate_id", "split", "group_id", "document_id", "answer", "answer_type", "review_origin",
              "target_origin", "dataset_version", "family", "narrow_structure_key", "variant", "messages"}
    projected = row.get("target_origin") == "certified_course_source_projection"
    constructed = (
        row.get("target_origin") == "certified_course_source_constructed_relation"
        and version.endswith("-v2")
        and variant == "short_only"
        and lineage.get("verifier") == "source-construction-v2"
    )
    if (set(row) != fields or row["split"] != "train" or row["variant"] != variant
            or not (projected or constructed) or row["review_origin"] != "automated"
            or row["dataset_version"] != version
            or any(not isinstance(row[key], str) or not row[key].strip() for key in fields - {"messages"})):
        raise ValueError("unexpected Solo training row field or origin")
    messages = row["messages"]
    if (not isinstance(messages, list) or len(messages) != 2 or any(
        not isinstance(item, dict) or set(item) != {"role", "content"} or item["role"] != role
        or not isinstance(item["content"], str) or not item["content"].strip() or sft.SPECIAL.search(item["content"])
        for item, role in zip(messages, ("user", "assistant"))
    )):
        raise ValueError("invalid Solo user/assistant messages")
    answer, label = row["answer"], row["answer_type"]
    if not ((label == "numeric" and evaluation._number(answer) is not None)
            or (label == "ordered_tuple" and _TUPLE.fullmatch(answer))):
        raise ValueError("unknown or unverified Solo answer type")
    terminal = r"\boxed{" + answer + "}"
    content = messages[1]["content"]
    rationale = ""
    if variant == "D2":
        rationale, separator, final = content.rpartition("\n\n")
        if not separator or final != terminal or not rationale.strip() or re.search(r"\\(?:boxed|fbox)\s*\{", rationale):
            raise ValueError("D2 must have source reasoning and exactly one canonical final answer")
    elif content != terminal:
        raise ValueError("short view must contain only the canonical final answer")
    return {
        "id": row["candidate_id"], "source_doc_id": sc_data._digest(lineage["warc_id"]),
        "cluster_id": _fingerprint(["solo-release-group", row["group_id"]]),
        "question": messages[0]["content"], "answer": answer, **({"rationale": rationale} if rationale else {}),
    }


def _reference_spans(spans):
    return isinstance(spans, list) and bool(spans) and all(
        isinstance(span, dict) and type(span.get("start")) is int and type(span.get("end")) is int
        and 0 <= span["start"] < span["end"] for span in spans
    )


def _soloviews(root, evidence):
    view = {name: _bound_jsonl(root, file, evidence["files"][file]) for name, file in _VIEWS.items()}
    ledgers = {name: _bound_jsonl(root, name, evidence["files"][name]) for name in _LEDGERS}
    members = _unique(ledgers["group-members.jsonl"], "id", "Solo grouping")
    lineage = _unique(ledgers["lineage.jsonl"], "candidate_id", "Solo lineage")
    dispositions = _unique(ledgers["dispositions.jsonl"], "candidate_id", "Solo decisions")
    sources = _unique(ledgers["source-index.jsonl"], "archive_row", "Solo source index")
    buckets = {row["group_id"] for row in members.values() if row["protected_by"]}
    rejected = {row["candidate_id"] for row in ledgers["quarantine.jsonl"]}
    for edge in ledgers["group-edges.jsonl"]:
        if (edge["left"] not in members or edge["right"] not in members
                or members[edge["left"]]["group_id"] != members[edge["right"]]["group_id"]):
            raise ValueError("Solo group edges do not reconcile")
    originals = _unique(view["D1"] + view["short-only"], "candidate_id", "Solo release views")
    if set(originals) != set(lineage) or set(originals) & rejected:
        raise ValueError("Solo release and quarantine lineage do not reconcile")
    if (len(view["D1"]) != evidence["paired_rows"] or not view["D1"] or len(view["D1"]) != len(view["D2"])
            or len(view["short-only"]) != evidence["short_only_rows"]):
        raise ValueError("Solo paired counts do not match release evidence")
    for left, right in zip(view["D1"], view["D2"], strict=True):
        if (left["messages"][0] != right["messages"][0] or
                any(left[key] != right.get(key) for key in left.keys() - {"messages", "variant"})):
            raise ValueError("D1/D2 ordered questions, gold or grouping differ")
    result = {}
    for name, rows in view.items():
        result[name] = []
        for row in rows:
            key = row["candidate_id"]
            origin = lineage[key]
            member = members.get(key, {})
            source = sources.get(origin["archive_row"], {})
            decision = dispositions.get(key, {})
            kind = "short_only" if name == "short-only" else name
            warc = _WARC.fullmatch(origin["warc_id"]) if isinstance(origin.get("warc_id"), str) else None
            if (origin["group_id"] != row["group_id"] or member.get("group_id") != row["group_id"]
                    or origin["archive_id"] != row["document_id"] or source.get("archive_id") != row["document_id"]
                    or not 1 <= origin["archive_row"] <= evidence["course"]["archive_rows"]
                    or not _hex(origin["source_text_sha256"]) or origin["source_text_sha256"] != source.get("source_text_hash")
                    or not _hex(origin["spec_sha256"]) or not _reference_spans(origin["question_spans"])
                    or not _reference_spans(origin["answer_spans"])
                    or (name == "D2" and not _reference_spans(origin["solution_spans"]))
                    or source.get("warc_id") != origin["warc_id"] or warc is None or warc[1].lower() != source.get("warc_key")
                    or member.get("warc_key") != source.get("warc_key") or row["group_id"] in buckets
                    or member.get("protected_by") != [] or member.get("pool") != "current" or member.get("split") != "train"
                    or decision.get("disposition") != ("RELEASE_SHORT_ONLY" if name == "short-only" else "RELEASE_PAIRED")):
                raise ValueError("Solo train row fails lineage, group protection, or review disposition")
            result[name].append(_adapt_solo(row, origin, evidence["version"], kind))
    available = result["D1"] + result["short-only"]
    if len({_question_key(row["question"]) for row in available}) != len(available):
        raise ValueError("Solo released multiple copies of the same normalized question")
    return result, {"paired_rows": len(result["D1"]), "short_only_rows": len(result["short-only"]),
                    "train_groups": len({row["cluster_id"] for row in available}),
                    "source_documents": len({row["source_doc_id"] for row in available}),
                    "answer_types": dict(Counter(row["answer_type"] for row in originals.values()))}


def _supervision(supervision, views):
    cap = supervision.get("max_length")
    tokenizer = supervision.get("tokenizer_sha256")
    terminal = supervision.get("terminal", {})
    if (type(cap) is not int or not 1 <= cap <= 2048 or not _hex(supervision.get("course_template_sha256"))
            or not isinstance(tokenizer, dict) or set(tokenizer) != _TOKENIZER_FILES
            or any(not _hex(value) for value in tokenizer.values()) or not _hex(supervision.get("receipt_sha256"))
            or terminal.get("accepted_tokens") != _STOP_IDS or terminal.get("supervised_token") != 151645
            or supervision.get("terminal_probe", {}).get("matched") is not True):
        raise ValueError("Solo supervision caps, tokenizer/template or stop contract are not verified")
    for name, rows in views.items():
        audit = supervision["variants"][name]
        tokens, maximum = audit["supervised_tokens"], audit["max_sequence_tokens"]
        if (audit["rows"] != len(rows) or audit["rows_pass"] != len(rows) or audit["rows_fail"] != 0
                or audit["status"] != ("PASS" if rows else "EMPTY_INPUT")
                or audit["supervised_stop_counts"] != ({"151645": len(rows)} if rows else {})
                or type(tokens) is not int or type(maximum) is not int or not (1 if rows else 0) <= maximum <= cap
                or not len(rows) <= tokens <= min(audit["total_tokens"], len(rows) * maximum)
                or audit["supervised_content_tokens"] != tokens - len(rows)):
            raise ValueError("Solo collator counts or supervision caps disagree with the release")
    return cap


def _solo(root, approval, expected_manifest_sha256):
    raw = (root / "release-evidence.json").read_bytes()
    evidence = _object(raw, "Solo release evidence")
    course = evidence["course"]
    if (evidence["status"] != _SOLO_PENDING or evidence["formal_training_release"] is not False
            or evidence["training_started"] is not False or evidence["course_validation_input"] is not False
            or evidence["no_new_blind_dev"] is not True or course["archive_rows"] != 100000
            or not _hex(course["member_sha256"]) or set(evidence["files"]) != set(_LEDGERS) | set(_VIEWS.values())):
        raise ValueError("unknown Solo release scope or wire format")
    _course_ok(approval, course["archive_sha256"], course["approval_sha256"], course["member"])
    views, counts = _soloviews(root, evidence)
    receipt = {"source_kind": "solo_data_v1", "release_version": evidence["version"],
               "archive_sha256": course["archive_sha256"], "approval_sha256": course["approval_sha256"],
               "scope": "COURSE_SOURCE_VERIFIED", "source_sha256": course["member_sha256"],
               "release_evidence_sha256": sha256(raw).hexdigest(), "new_application_dev": False, **counts}
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return views, {**receipt, "status": _SOLO_PENDING, "ready": False}
    manifest_raw = manifest_path.read_bytes()
    digest = sha256(manifest_raw).hexdigest()
    manifest = _object(manifest_raw, "Solo manifest")
    if (manifest["status"] != _SOLO_FINAL or manifest["formal_training_release"] is not True
            or manifest["training_started"] is not False or manifest["course_validation_input"] is not False
            or manifest["version"] != evidence["version"] or manifest["release_evidence_sha256"] != receipt["release_evidence_sha256"]
            or manifest["files"] != evidence["files"] or manifest["course"] != course
            or not _hex(manifest["code_commit"], 40)):
        raise ValueError("Solo final manifest is not a verified training-view release")
    coverage, corpus = manifest["coverage"], manifest["source_extraction"]
    if (coverage["paired_rows"] != counts["paired_rows"] or coverage["short_only_rows"] != counts["short_only_rows"]
            or coverage["quarantine_rows"] != evidence["files"]["quarantine.jsonl"]["rows"]
            or coverage["group_count"] != counts["train_groups"]
            or sum(coverage["source_counts"].values()) != counts["paired_rows"] + counts["short_only_rows"]
            or len(coverage["source_counts"]) != counts["source_documents"] or coverage["answer_types"] != counts["answer_types"]
            or corpus["documents"] != course["archive_rows"] or type(corpus["source_spans_replayed"]) is not int
            or not 0 < corpus["source_spans_replayed"] == corpus["source_spans_valid"]):
        raise ValueError("Solo final publication coverage or source-span receipt differs")
    protected = _bound_jsonl(root, "protected-paths.jsonl", manifest["protection_paths"])
    if len(protected) != evidence["cross_reasons_nonexclusive"].get("CONNECTED_TO_FROZEN_PROTECTION_POOL", 0):
        raise ValueError("Solo protected paths do not match attached receipts")
    sequence_cap = _supervision(manifest["supervision"], views)
    if expected_manifest_sha256 is not None and expected_manifest_sha256 != digest:
        raise ValueError("Solo formal manifest does not match the pinned external SHA-256")
    return views, {**receipt, "status": _SOLO_FINAL, "ready": expected_manifest_sha256 == digest,
                   "prepared_manifest_sha256": digest, "sequence_cap": sequence_cap,
                   "collator_receipt_sha256": manifest["supervision"]["receipt_sha256"],
                   "course_template_sha256": manifest["supervision"]["course_template_sha256"],
                   "tokenizer_sha256": manifest["supervision"]["tokenizer_sha256"],
                   "training_label_tokens": {name: value["supervised_tokens"]
                                             for name, value in manifest["supervision"]["variants"].items()},
                   "max_sequence_tokens_by_view": {name: value["max_sequence_tokens"]
                                                   for name, value in manifest["supervision"]["variants"].items()}}


def inspect_solo_release(root, approval, *, expected_manifest_sha256=None):
    """Return only aggregates, including a non-admissible provisional status."""
    _, receipt = _solo(root, approval, expected_manifest_sha256)
    return receipt


def load_solo_pool(root, approval, *, limit, seed=42, expected_manifest_sha256, canonical=False):
    views, receipt = _solo(root, approval, expected_manifest_sha256)
    if not receipt["ready"]:
        raise ValueError("Solo final data and collator release is not published and pinned")
    # First RLVR pilot uses exact rational gold. Tuple rows remain available to SFT.
    numeric = [row for row in views["D1"] if evaluation._number(row["answer"]) is not None]
    if canonical:
        from .sc_question_identity import IDENTITY_VERSION, canonical_question_id, canonical_representatives

        independent = canonical_representatives(numeric, evaluation._number)
        chosen = _bounded(independent, limit, seed, canonical_question_id)
        return chosen, {**receipt, 'usage': 'training', 'variant': 'paired-numeric-only', 'seed': seed,
                        'eligible_numeric_rows': len(numeric), 'canonical_eligible_rows': len(independent),
                        'rows': len(chosen), 'question_identity': IDENTITY_VERSION,
                        'ordered_canonical_question_ids_sha256': _fingerprint([canonical_question_id(row) for row in chosen]),
                        'ordered_pool_sha256': _fingerprint(chosen)}
    chosen = _bounded(numeric, limit, seed)
    return chosen, {**receipt, "usage": "training", "variant": "paired-numeric-only", "seed": seed,
                    "eligible_numeric_rows": len(numeric), "rows": len(chosen),
                    "ordered_pool_sha256": _fingerprint(chosen)}


def load_solo_sft(root, approval, *, variant, expected_manifest_sha256, dev_root):
    views, receipt = _solo(root, approval, expected_manifest_sha256)
    if not receipt["ready"]:
        raise ValueError("Solo final data and collator release is not published and pinned")
    if variant == "d1-short":
        selected = views["D1"]
    elif variant == "d2-compact":
        selected = views["D2"]
    elif variant == "mixed":
        selected = [short if index % 2 == 0 else compact
                    for index, (short, compact) in enumerate(zip(views["D1"], views["D2"], strict=True))]
    else:
        raise ValueError("unknown Solo SFT variant")
    if dev_root is None:
        raise ValueError("Solo provides no new application dev; explicitly supply frozen D0 regression dev")
    dev, dev_receipt = load_d0_dev(dev_root, approval)
    if receipt["archive_sha256"] != dev_receipt["archive_sha256"]:
        raise ValueError("Solo and frozen regression dev have different certified origins")
    for field in ("id", "source_doc_id", "cluster_id", "question"):
        transform = _question_key if field == "question" else str
        if {transform(row[field]) for row in selected} & {transform(row[field]) for row in dev}:
            raise ValueError("Solo train intersects the frozen regression dev")
    paired_fields = ("id", "source_doc_id", "cluster_id", "question", "answer")
    pair_hash = _fingerprint([[row[key] for key in paired_fields] for row in selected])
    return {"train": selected, "dev": dev}, {**receipt, "usage": "training", "variant": variant,
            "release_status": receipt["status"], "status": "DATA_PROVENANCE_VERIFIED",
            "rows": len(selected), "paired_questions_sha256": pair_hash, "train_rows_sha256": _fingerprint(selected),
            "regression_dev_sha256": dev_receipt["dev_sha256"], "dev_kind": dev_receipt["usage"],
            "splits": _split_records(selected, dev, dev_receipt["dev_sha256"])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("d0", "solo"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expected-manifest-sha256")
    args = parser.parse_args(argv)
    try:
        if args.kind == "d0":
            _, report = load_d0_pool(args.root, args.approval, limit=args.limit, seed=args.seed)
        else:
            report = inspect_solo_release(args.root, args.approval,
                                          expected_manifest_sha256=args.expected_manifest_sha256)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error) if isinstance(error, ValueError) else "missing or malformed private data receipt")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
