"""Source-preserving ingestion, conservative extraction, grouping and audits.

No model/API/GPU is used. Extraction success is never mathematical approval.
Offsets are half-open Unicode codepoint AND UTF-8 byte offsets into exact text.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html.parser
import io
import json
import os
import re
import sqlite3
import sys
import unicodedata
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator

VERSION = "0.1.0"
SCHEMA = "sta324-data-v1"


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_text(text: str) -> str:
    return sha_bytes(text.encode("utf-8"))


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def load_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{path.name}:{i}: expected a JSON object")
            yield obj


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".part-{os.getpid()}")
    try:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".part-{os.getpid()}")
    count = 0
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(canonical_json(row) + "\n")
                count += 1
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return count


def source_fingerprint(path: Path) -> dict:
    if path.is_file():
        return {"name": path.name, "sha256": sha_file(path), "bytes": path.stat().st_size}
    if path.is_dir():
        names = ["review.html", "priority-review.html", "ten-problems.json", "review-manifest.json"]
        members = [{"name": n, "sha256": sha_file(path / n), "bytes": (path / n).stat().st_size}
                   for n in names if (path / n).is_file()]
        if not members:
            raise ValueError("Directory input must contain review.html or priority-review.html")
        return {"name": path.name, "members": members, "sha256": sha_text(canonical_json(members))}
    raise FileNotFoundError(path)


def stage_key(stage: str, inputs: dict, config: dict) -> str:
    return sha_text(canonical_json({"stage": stage, "version": VERSION, "tool_source_sha256": sha_file(Path(__file__)), "inputs": inputs, "config": config}))


def reusable(out: Path, stage: str, key: str, force: bool) -> dict | None:
    manifest_path = out / f"{stage}.manifest.json"
    if force or not manifest_path.exists():
        return None
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    if m.get("stage_key") != key:
        raise ValueError(f"{manifest_path} belongs to different inputs/configuration; use a new --out or explicit --force")
    for rec in m.get("outputs", []):
        p = out / rec["name"]
        if not p.is_file() or sha_file(p) != rec["sha256"]:
            raise ValueError(f"Output hash mismatch: {p}; preserve evidence and choose a new --out")
    return {"status": "REUSED_HASH_VERIFIED_STAGE", "manifest": str(manifest_path), "counts": m["counts"]}


def finish_stage(out: Path, stage: str, key: str, inputs: dict, config: dict,
                 outputs: list[str], counts: dict, limitations: list[str] | None = None) -> dict:
    manifest = {
        "schema_version": SCHEMA, "tool_version": VERSION, "stage": stage, "stage_key": key,
        "tool_source_sha256": sha_file(Path(__file__)),
        "created_utc": datetime.now(timezone.utc).isoformat(), "inputs": inputs, "config": config,
        "outputs": [{"name": n, "sha256": sha_file(out / n), "bytes": (out / n).stat().st_size} for n in outputs],
        "counts": counts, "human_annotations_created": 0, "training_approval_granted": False,
        "limitations": limitations or [],
    }
    atomic_json(out / f"{stage}.manifest.json", manifest)
    return {"status": "COMPLETED", "manifest": str(out / f"{stage}.manifest.json"), "counts": counts}


def canonical_warc(value: Any) -> str | None:
    if value is None:
        return None
    result = str(value).strip().lower()
    if not result:
        return None
    return result.removeprefix("<").removesuffix(">")


def valid_course_warc(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    if stripped.startswith("<") and stripped.endswith(">"):
        stripped = stripped[1:-1]
    return bool(re.fullmatch(r"urn:uuid:[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", stripped, re.I | re.ASCII))


def normalize_document(raw: dict, locator: dict, raw_record_sha: str | None = None) -> dict:
    metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    source = raw.get("source") if isinstance(raw.get("source"), dict) else {}
    # Nested metadata wins over top-level legacy aliases. Disagreements are retained.
    found = [("metadata.warc_id", metadata.get("warc_id")), ("source.warc_id", source.get("warc_id")),
             ("warc_id", raw.get("warc_id"))]
    present = [(k, canonical_warc(v)) for k, v in found if canonical_warc(v)]
    warc = present[0][1] if present else None
    text_field = next((k for k in ("original_text", "text", "content", "document") if isinstance(raw.get(k), str)), None)
    text = raw.get(text_field, "") if text_field else ""
    text_hash = sha_text(text)
    raw_id = raw.get("id", raw.get("document_id", raw.get("archive_id")))
    flags = []
    if not text_field:
        flags.append("MISSING_TEXT_FIELD")
    if not text.strip():
        flags.append("EMPTY_TEXT")
    if not warc:
        flags.append("MISSING_SOURCE_IDENTITY")
    if len({v for _, v in present}) > 1:
        flags.append("SOURCE_IDENTITY_DISAGREEMENT")
    declared = source.get("source_text_sha256", raw.get("source_text_sha256"))
    if declared and declared != text_hash:
        flags.append("SOURCE_TEXT_HASH_MISMATCH")
    stable_source = warc or "text:" + text_hash
    document_id = "doc-" + sha_text(stable_source + "\0" + text_hash)[:24]
    return {
        "schema_version": SCHEMA, "document_id": document_id, "text": text,
        "source": {
            "archive_id": raw_id, "archive_row": source.get("archive_row", source.get("source_row", locator.get("line", locator.get("row")))),
            "warc_id": warc, "warc_id_field": present[0][0] if present else None,
            "warc_id_observations": dict(present),
            "warc_filename": metadata.get("warc_filename", source.get("warc_filename", raw.get("warc_filename"))),
            "category": metadata.get("category", source.get("category", raw.get("category"))),
            "source_text_sha256": text_hash, "declared_source_text_sha256": declared,
            "raw_record_sha256": raw_record_sha or sha_text(canonical_json(raw)), "locator": locator,
            "identity_status": "EXPLICIT_WARC_PRESENT" if warc else "IDENTITY_UNRESOLVED",
        },
        "flags": flags, "status": "SOURCE_REVIEW_REQUIRED" if flags else "INGESTED",
        "review_aliases": [], "legacy_question_anchors": [], "source_seed_cases": [],
    }


class EmbeddedJSON(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.active = False
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "script" and a.get("id") == "review-data" and a.get("type") == "application/json":
            self.active = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self.active = False

    def handle_data(self, data: str) -> None:
        if self.active:
            self.parts.append(data)


def parse_review_html(content: str) -> dict:
    parser = EmbeddedJSON()
    parser.feed(content)
    if not parser.parts:
        raise ValueError("No non-executable review-data JSON block found")
    packet = json.loads("".join(parser.parts))
    if not isinstance(packet, dict) or not isinstance(packet.get("cohorts"), list):
        raise ValueError("Malformed review packet")
    return packet


def check_zip(z: zipfile.ZipFile) -> None:
    names = set()
    for item in z.infolist():
        name = item.filename
        parts = PurePosixPath(name.replace("\\", "/")).parts
        if name.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", name) or ".." in parts:
            raise ValueError(f"Unsafe ZIP member: {name}")
        if name in names:
            raise ValueError(f"Duplicate ZIP member name: {name}")
        names.add(name)
        if (item.external_attr >> 16) & 0o170000 == 0o120000:
            raise ValueError(f"ZIP symlink member not accepted: {name}")


def review_documents(read_bytes, names: list[str], input_name: str) -> Iterator[dict]:
    docs: dict[str, dict] = {}
    for name in sorted(names):
        if PurePosixPath(name).name not in {"review.html", "priority-review.html"}:
            continue
        packet = parse_review_html(read_bytes(name).decode("utf-8-sig"))
        for cohort in packet["cohorts"]:
            for raw in cohort["rows"]:
                locator = {"input": input_name, "member": name, "packet_id": packet.get("packet_id"),
                           "review_id": raw.get("review_id"), "cohort": cohort.get("id")}
                doc = normalize_document(raw, locator)
                key = doc["document_id"]
                if key not in docs:
                    docs[key] = doc
                existing = docs[key]
                existing["review_aliases"].append({"review_id": raw.get("review_id"), "cohort": cohort.get("id"),
                                                   "packet_id": packet.get("packet_id"), "member": name})
                extracted = raw.get("extracted")
                if isinstance(extracted, dict) and isinstance(extracted.get("question"), str):
                    existing["legacy_question_anchors"].append({"review_id": raw.get("review_id"),
                                                                "question": extracted["question"]})
    # Only source spans from this optional file are imported, never its computed answer or generated derivation.
    for name in names:
        if PurePosixPath(name).name != "ten-problems.json":
            continue
        evidence = json.loads(read_bytes(name).decode("utf-8-sig"))
        by_archive = defaultdict(list)
        for doc in docs.values():
            by_archive[str(doc["source"]["archive_id"])].append(doc)
        for case in evidence.get("cases", []):
            for doc in by_archive.get(str(case.get("archive_id")), []):
                if case.get("source_text_sha256") != doc["source"]["source_text_sha256"]:
                    doc["flags"].append("SEED_SOURCE_HASH_MISMATCH")
                    continue
                doc["source_seed_cases"].append({
                    "seed_id": case.get("review_id"), "question_spans": case.get("question_spans", []),
                    "solution_span": case.get("proof_source_span"),
                    "declared_source_text_sha256": case.get("source_text_sha256"),
                })
    for doc in sorted(docs.values(), key=lambda d: d["document_id"]):
        doc["review_aliases"].sort(key=lambda a: (a.get("review_id") or "", a.get("packet_id") or ""))
        yield doc


def stream_raw_jsonl(f: Iterable[bytes], locator: dict, member_digest=None) -> Iterator[dict]:
    for line_no, b in enumerate(f, 1):
        if member_digest is not None:
            member_digest.update(b)
        if not b.strip():
            # Blank records are retained as an explicit failure, not silently counted away.
            raw = {}
            error = "BLANK_JSONL_RECORD"
        else:
            try:
                raw = json.loads(b.decode("utf-8-sig" if line_no == 1 else "utf-8"))
                if not isinstance(raw, dict):
                    raise ValueError("not an object")
                error = None
            except (UnicodeDecodeError, ValueError) as exc:
                raw = {"raw_record_text": b.decode("utf-8", errors="replace")}
                error = "INVALID_JSON_RECORD"
        here = dict(locator, row=line_no - 1, line=line_no)
        doc = normalize_document(raw, here, sha_bytes(b))
        if member_digest is not None:
            doc["source"]["archive_row"] = line_no
            metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
            if not valid_course_warc(metadata.get("warc_id")):
                doc["flags"].append("INVALID_OR_MISSING_COURSE_METADATA_WARC_UUID")
            if raw.get("split") not in (None, "train", "training") or {
                "perturbation_type", "reference_answer", "validation_id", "test_id"
            }.intersection(raw):
                doc["flags"].append("NON_TRAINING_SOURCE_MARKER")
            if not isinstance(raw.get("id"), str) or not raw["id"].strip():
                doc["flags"].append("MISSING_COURSE_ARCHIVE_ID")
            if doc["flags"]:
                doc["status"] = "SOURCE_REVIEW_REQUIRED"
        if error:
            doc["document_id"] = "invalid-" + sha_text(canonical_json(here) + sha_bytes(b))[:24]
            doc["flags"].append(error)
            doc["status"] = "SOURCE_REVIEW_REQUIRED"
            doc["raw_record_text"] = b.decode("utf-8", errors="replace")
            doc["raw_record_base64"] = base64.b64encode(b).decode("ascii")
        yield doc


def iter_documents(path: Path, member: str | None = None, member_digest=None) -> Iterator[dict]:
    if path.is_dir():
        if member_digest is not None:
            raise ValueError("An exact member hash requires raw JSONL or a ZIP member")
        names = [n for n in ("review.html", "priority-review.html", "ten-problems.json") if (path / n).exists()]
        yield from review_documents(lambda n: (path / n).read_bytes(), names, path.name)
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            check_zip(z)
            names = [n for n in z.namelist() if not n.endswith("/")]
            review_names = [n for n in names if PurePosixPath(n).name in {"review.html", "priority-review.html"}]
            if review_names and member is None:
                if member_digest is not None:
                    raise ValueError("A review packet is not an exact raw JSONL member")
                yield from review_documents(z.read, names, path.name)
            else:
                choices = [n for n in names if n.lower().endswith(".jsonl")]
                if member is None:
                    if len(choices) != 1:
                        raise ValueError(f"Specify --member: ZIP has {len(choices)} JSONL files")
                    member = choices[0]
                if member not in names:
                    raise ValueError("Requested JSONL ZIP member not present")
                with z.open(member) as f:
                    yield from stream_raw_jsonl(f, {"input": path.name, "member": member}, member_digest)
    else:
        with path.open("rb") as f:
            yield from stream_raw_jsonl(f, {"input": path.name, "member": None}, member_digest)


def span(text: str, start: int, end: int) -> dict:
    if not (0 <= start <= end <= len(text)):
        raise ValueError("Span outside exact source text")
    return {"start": start, "end": end, "byte_start": len(text[:start].encode("utf-8")),
            "byte_end": len(text[:end].encode("utf-8")), "sha256": sha_text(text[start:end])}


def trim_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while start < end and text[end - 1].isspace():
        end -= 1
    return start, end


def field_from_spans(text: str, pairs: list[tuple[int, int]]) -> dict:
    valid = [trim_bounds(text, a, b) for a, b in pairs if a < b]
    valid = [(a, b) for a, b in valid if a < b]
    return {"text": "\n\n".join(text[a:b] for a, b in valid), "spans": [span(text, a, b) for a, b in valid],
            "assembly": "exact_source_spans_joined_by_double_newline"}


def classify_answer(text: str) -> str:
    t = text.strip().replace("\\(", "").replace("\\)", "").replace("$", "").strip()
    if not t:
        return "MISSING"
    if re.fullmatch(r"[A-Ha-h][.)]?", t):
        return "CHOICE"
    if re.fullmatch(r"[-+]?\d[\d,]*(?:\.\d+)?(?:\s*/\s*[-+]?\d+)?\s*%?", t):
        return "NUMBER_OR_FRACTION"
    if re.search(r"\\(?:frac|sqrt|boxed)|[=<>]", t) and len(t) < 300:
        return "MATHEMATICAL_EXPRESSION"
    if len(t) < 180 and re.search(r"\d", t):
        return "NUMBER_WITH_CONTEXT_OR_UNIT"
    if len(t) < 180:
        return "SHORT_TEXT"
    return "LONG_PROSE_UNPARSED"


def final_answer_field(text: str, answer_pairs: list[tuple[int, int]], solution_pairs: list[tuple[int, int]]) -> dict:
    # Bounded source-anchor extraction. Never manufacture a numerical answer.
    search_pairs = answer_pairs + solution_pairs
    boxed = []
    for a, b in search_pairs:
        block = text[a:b]
        for m in re.finditer(r"\\boxed\s*\{", block):
            start = a + m.start()
            pos = a + m.end()
            depth = 1
            while pos < b and depth:
                if text[pos] == "{": depth += 1
                if text[pos] == "}": depth -= 1
                pos += 1
            if depth == 0:
                boxed.append((start, pos))
    if boxed:
        result = field_from_spans(text, [boxed[-1]])
        result["anchor_method"] = "LAST_BALANCED_BOX_IN_SOURCE_SOLUTION"
        return result
    matches = []
    for a, b in search_pairs:
        for m in re.finditer(r"(?im)^\s*(?:Thus\b|Therefore\b|Hence\b|So,|The (?:final )?answer\b|Answer\s*:)[^\n]*", text[a:b]):
            matches.append((a + m.start(), a + m.end()))
    if matches:
        result = field_from_spans(text, [max(matches)])
        result["anchor_method"] = "LAST_SOURCE_CONCLUSION_LINE"
        return result
    if answer_pairs:
        a, b = answer_pairs[0]
        # A distinct answer heading is meaningful; keep its first paragraph verbatim.
        cut = re.search(r"\n\s*\n", text[a:b])
        end = a + cut.start() if cut else b
        result = field_from_spans(text, [(a, end)])
        result["anchor_method"] = "EXPLICIT_ANSWER_FIRST_PARAGRAPH"
        return result
    result = field_from_spans(text, [])
    result["anchor_method"] = "NO_EXPLICIT_FINAL_ANSWER_ANCHOR"
    return result


def heading_nodes(text: str) -> list[dict]:
    nodes = []
    offset = 0
    for line in text.splitlines(keepends=True):
        bare = line.rstrip("\r\n")
        md = re.match(r"^\s{0,3}(#{1,6})\s+", bare)
        body_start = md.end() if md else len(bare) - len(bare.lstrip())
        content = bare[body_start:]
        body = content.strip("* \t")
        role = None
        label = re.match(r"(?i)^(question|problem|exercise|example)(?:\s*#?\s*\d+[a-z]?)?(?=\s|[:.：?\-]|$)", body)
        answer = re.match(r"(?i)^(?:final\s+)?answer(?=\s|[:.：\-]|$)", body)
        solution = re.match(r"(?i)^(solution|explanation|proof|calculation|formula\s+for|worked\s+solution|step.by.step\s+solution)(?=\s|[:.：\-]|$)", body)
        barrier = re.match(r"(?i)^(comments?|discussion|related\s+(?:topics?|questions?|articles?)|recommended\s+videos?|references|educators|topics|advertisement|share\b)", body)
        metadata = re.match(r"(?i)^(asked\s+by|submitted\s+by|posted\s+by|posted\s+on)(?=\s|[:.：\-]|$)", body)
        explicit = bool(md or content.startswith("**") or label or answer or solution or barrier or metadata)
        if explicit:
            if barrier: role = "barrier"
            elif metadata: role = "metadata"
            elif label: role = "question"
            elif answer: role = "answer"
            elif solution: role = "solution"
            elif md: role = "other"
        # Do not let ordinary prose such as 'This problem ...' become a heading.
        if role:
            match = label if role == "question" else answer if role == "answer" else solution
            inline_start = None
            if match:
                suffix = body[match.end():]
                # Inline Q/A content after ':'; strip a closing bold marker, but not source itself.
                colon = re.match(r"\s*[:：.]\s*", suffix)
                if colon:
                    token = suffix[colon.end():].lstrip("* \t")
                    if token:
                        idx = bare.find(token, body_start)
                        if idx >= 0:
                            inline_start = offset + idx
            nodes.append({"start": offset, "end": offset + len(line), "level": len(md.group(1)) if md else 7,
                          "role": role, "label": body, "inline_start": inline_start})
        offset += len(line)
    return nodes


def normalized_question(text: str, mask_numbers: bool = False) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    value = value.replace("\\(", " ").replace("\\)", " ").replace("\\[", " ").replace("\\]", " ")
    value = value.replace("**", "").replace("$", "")
    if mask_numbers:
        value = re.sub(r"(?<!\w)[-+]?\d+(?:[,.]\d+)*(?:/\d+)?", " NUM ", value)
    return re.sub(r"\s+", " ", value).strip()


def candidate_from_parts(doc: dict, question_pairs: list[tuple[int, int]], solution_pairs: list[tuple[int, int]],
                         answer_pairs: list[tuple[int, int]], method: str, seed_id: str | None = None) -> dict:
    text = doc["text"]
    question = field_from_spans(text, question_pairs)
    answer = field_from_spans(text, answer_pairs)
    answer_contains_worked_steps = (not solution_pairs and len(answer["text"]) > 180
                                   and bool(re.search(r"=|\\frac|\\times|(?i:therefore|thus|first,|calculate)", answer["text"])))
    if answer_contains_worked_steps:
        solution_pairs = list(answer_pairs)
    solution = field_from_spans(text, solution_pairs)
    final_answer = final_answer_field(text, answer_pairs, solution_pairs)
    identity = {"source_text_sha256": doc["source"]["source_text_sha256"], "document_identity": doc["document_id"],
                "question_spans": [(s["start"], s["end"]) for s in question["spans"]]}
    cid = "qa-" + sha_text(canonical_json(identity))[:24]
    flags = list(doc.get("flags", []))
    if answer_contains_worked_steps:
        flags.append("SOLUTION_ANCHORED_IN_ANSWER_SECTION")
    if not solution["text"]:
        flags.append("NO_SEPARATE_SOLUTION_SPAN")
    if not final_answer["text"]:
        flags.append("NO_EXPLICIT_FINAL_ANSWER_ANCHOR")
    if re.search(r"(?i)\b(?:figure|diagram|graph)\s+(?:above|below|shown)|shown\s+(?:above|below|in\s+the\s+(?:figure|diagram))", question["text"]):
        flags.append("POSSIBLE_MISSING_VISUAL_CONTEXT")
    if re.search(r"(?i)\b(?:the\s+above|previous\s+problem|as\s+mentioned\s+earlier)\b", question["text"]):
        flags.append("POSSIBLE_EXTERNAL_CONTEXT_DEPENDENCY")
    if len(question["text"]) > 5000:
        flags.append("LONG_QUESTION_BOUNDARY_REVIEW")
    if question["text"].count("?") > 3:
        flags.append("MULTIPLE_QUESTION_MARKS_REVIEW")
    return {
        "schema_version": SCHEMA, "candidate_id": cid, "document_id": doc["document_id"],
        "source": dict(doc["source"], review_aliases=doc.get("review_aliases", [])),
        "question": question, "solution": solution, "answer": answer, "final_answer": final_answer,
        "answer_type": classify_answer(final_answer["text"]), "extraction_method": method, "seed_id": seed_id,
        "question_normalized_sha256": sha_text(normalized_question(question["text"])),
        "status": "EXTRACTED_CANDIDATE_REQUIRES_MATH_REVIEW", "flags": sorted(set(flags)),
        "automatic_review": {"label_origin": "rule_based_not_human", "decision": "UNREVIEWED",
                             "training_eligible": False, "mathematical_correctness": "NOT_ESTABLISHED"},
    }


def extract_document(doc: dict, *, multientry: bool = False) -> tuple[list[dict], dict]:
    text = doc["text"]
    if not text.strip():
        return [], {"document_id": doc["document_id"], "status": "EMPTY_OR_INVALID_SOURCE", "candidate_count": 0, "flags": doc.get("flags", [])}
    nodes = heading_nodes(text)
    if multientry:
        from .multientry import contextual_candidates, enhanced_heading_nodes
        nodes = enhanced_heading_nodes(text, nodes)
    candidates: list[dict] = []
    diagnostics = []
    # Explicit, hash-checked source spans have precedence over broad structural heuristics.
    for case in doc.get("source_seed_cases", []):
        spans = case.get("question_spans", [])
        proof = case.get("solution_span")
        checks = spans + ([proof] if proof else [])
        if any(not isinstance(s, dict) or not (0 <= s.get("start", -1) < s.get("end", -1) <= len(text))
               or s.get("sha256") != sha_text(text[s["start"]:s["end"]]) for s in checks):
            diagnostics.append("SEED_SPAN_HASH_OR_RANGE_INVALID")
            continue
        if spans:
            candidates.append(candidate_from_parts(doc, [(s["start"], s["end"]) for s in spans],
                                                    [(proof["start"], proof["end"])] if proof else [], [],
                                                    "source_span_seed", case.get("seed_id")))
    question_nodes = [n for n in nodes if n["role"] == "question"]
    for q in question_nodes:
        end = len(text)
        for n in nodes:
            if n["start"] <= q["start"]:
                continue
            if n["role"] in {"question", "barrier"} or (n["role"] == "other" and n["level"] <= q["level"]):
                end = n["start"]
                break
        later = [n for n in nodes if q["start"] < n["start"] < end and n["role"] in {"answer", "solution"}]
        start = q["inline_start"] if q["inline_start"] is not None else q["end"]
        qend = min([n["start"] for n in nodes if start < n["start"] < end and n["role"] in {"answer", "solution", "metadata"}] + [end])
        if start >= qend or not text[start:qend].strip():
            continue
        solution_pairs, answer_pairs = [], []
        for n in later:
            begin = n["inline_start"] if n["inline_start"] is not None else n["end"]
            # Stop at ANY next heading, not the entire tail of a webpage.
            stops = [m["start"] for m in nodes if n["start"] < m["start"] < end]
            stop = min(stops) if stops else end
            if begin < stop:
                (answer_pairs if n["role"] == "answer" else solution_pairs).append((begin, stop))
        method = q.get("method", "explicit_question_heading")
        candidate = candidate_from_parts(doc, [(start, qend)], solution_pairs, answer_pairs, method)
        # Seeds may preserve noncontiguous context. A generic block containing its question is redundant.
        if any(c["seed_id"] and any(start <= s["start"] < qend for s in c["question"]["spans"][-1:]) for c in candidates):
            continue
        candidates.append(candidate)
    # Recover exact old question anchors, re-segmenting answers instead of copying legacy answer tails.
    for legacy in doc.get("legacy_question_anchors", []):
        question = legacy.get("question", "")
        start = text.find(question) if len(question.strip()) >= 12 else -1
        if start < 0:
            diagnostics.append("LEGACY_QUESTION_NOT_EXACT_SOURCE_SUBSTRING")
            continue
        end = start + len(question)
        if any(any(s["start"] <= start < s["end"] for s in c["question"]["spans"]) for c in candidates):
            continue
        next_nodes = [n for n in nodes if n["start"] >= end]
        stop = next((n["start"] for n in next_nodes if n["role"] in {"question", "barrier"}), len(text))
        targets = [n for n in next_nodes if n["start"] < stop and n["role"] in {"answer", "solution"}]
        answers, solutions = [], []
        for n in targets:
            begin = n["inline_start"] if n["inline_start"] is not None else n["end"]
            boundary = min([m["start"] for m in nodes if n["start"] < m["start"] < stop] + [stop])
            if begin < boundary:
                (answers if n["role"] == "answer" else solutions).append((begin, boundary))
        candidates.append(candidate_from_parts(doc, [(start, end)], solutions, answers, "legacy_question_source_anchor"))
    # Conservative numbered-question fallback; preserve uncertain answer absence.
    if not candidates:
        numbered = list(re.finditer(r"(?m)^\s*(?:\*\*)?(?:\d{1,3}[.)]|\([a-z]\))\s+", text))
        for i, n in enumerate(numbered):
            a, b = n.end(), numbered[i + 1].start() if i + 1 < len(numbered) else len(text)
            body = text[a:b]
            if len(body) > 4000 or len(body.strip()) < 20:
                continue
            if "?" not in body and not re.match(r"(?i)(?:find|calculate|determine|prove|evaluate|show)\b", body.lstrip()):
                continue
            boundaries = [h for h in nodes if a < h["start"] < b and h["role"] in {"answer", "solution", "barrier"}]
            qend = boundaries[0]["start"] if boundaries else b
            candidates.append(candidate_from_parts(doc, [(a, qend)], [], [], "numbered_question_conservative"))
    if multientry:
        candidates.extend(contextual_candidates(doc, nodes, candidates))
    unique = {c["candidate_id"]: c for c in candidates if c["question"]["text"]}
    result = sorted(unique.values(), key=lambda c: (c["question"]["spans"][0]["start"], c["candidate_id"]))
    return result, {"document_id": doc["document_id"], "status": "HAS_CANDIDATES" if result else "NO_SUPPORTED_QUESTION_BOUNDARY",
                    "candidate_count": len(result), "flags": sorted(set(diagnostics)),
                    "meaning": "Absence of extracted candidates does not prove absence of useful mathematics"}


def numeric_answer_key(text: str) -> str | None:
    t = text.strip().replace("\\(", "").replace("\\)", "").replace("$", "").strip()
    m = re.fullmatch(r"\\boxed\{([^{}]+)\}", t)
    if m: t = m.group(1).strip()
    frac = re.fullmatch(r"\\frac\{([-+]?\d+)\}\{([-+]?\d+)\}", t)
    if frac:
        try: return str(Fraction(int(frac.group(1)), int(frac.group(2))))
        except ZeroDivisionError: return None
    if not re.fullmatch(r"[-+]?\d[\d,]*(?:\.\d+)?(?:\s*/\s*[-+]?\d+)?", t):
        return None
    try:
        return str(Fraction(t.replace(",", "").replace(" ", "")))
    except (ValueError, ZeroDivisionError):
        return None


class UnionFind:
    def __init__(self, names: Iterable[str]): self.parent = {n: n for n in names}
    def find(self, x: str) -> str:
        if self.parent[x] != x: self.parent[x] = self.find(self.parent[x])
        return self.parent[x]
    def union(self, a: str, b: str) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            left, right = sorted((a, b)); self.parent[right] = left


def shingles(text: str) -> set[str]:
    tokens = re.findall(r"\w+|[^\w\s]", normalized_question(text, mask_numbers=True))
    if len(tokens) < 3: return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i:i+3]) for i in range(len(tokens)-2)}


def minhash_signature(values: set[str], count: int = 16) -> tuple[int, ...]:
    if not values: return tuple([0] * count)
    hashes = [int.from_bytes(hashlib.blake2b(v.encode(), digest_size=8).digest(), "big") for v in values]
    prime = (1 << 61) - 1
    return tuple(min(((2 * i + 3) * h + (i + 1) * 104729) % prime for h in hashes) for i in range(count))


def group_candidates(rows: list[dict], threshold: float = 0.8, seed: int = 3241202,
                     dev_fraction: float = 0.1, bucket_cap: int = 200, pair_cap: int = 400) -> tuple[list[dict], list[dict], dict]:
    by_id = {}
    for row in rows:
        cid = row["candidate_id"]
        if cid in by_id:
            previous = by_id[cid]
            immutable = ("question", "solution", "answer", "final_answer", "document_id")
            if any(previous.get(k) != row.get(k) for k in immutable):
                raise ValueError(f"Duplicate candidate_id with different extracted content: {cid}")
            aliases = previous.setdefault("source_record_aliases", [previous["source"]])
            if canonical_json(row["source"]) not in {canonical_json(s) for s in aliases}:
                aliases.append(row["source"])
            previous["flags"] = sorted(set(previous.get("flags", [])) | set(row.get("flags", [])))
            continue
        by_id[cid] = row
    ids = sorted(by_id)
    uf = UnionFind(ids)
    edges = []
    exact_maps = {"SAME_SOURCE_WARC": {}, "EXACT_SOURCE_TEXT": {}, "EXACT_NORMALIZED_QUESTION": {}}
    question_members = defaultdict(list)
    for cid in ids:
        r = by_id[cid]
        q = normalized_question(r["question"]["text"])
        keys = {"SAME_SOURCE_WARC": canonical_warc(r["source"].get("warc_id")),
                "EXACT_SOURCE_TEXT": r["source"].get("source_text_sha256"), "EXACT_NORMALIZED_QUESTION": q}
        question_members[q].append(cid)
        for kind, value in keys.items():
            if not value: continue
            first = exact_maps[kind].get(value)
            if first:
                uf.union(first, cid)
                edges.append({"left": first, "right": cid, "kind": kind, "score": 1.0})
            else: exact_maps[kind][value] = cid
    # Approximate retrieval avoids all-pairs. Exact similarity is checked on retrieved pairs.
    postings = defaultdict(list)
    shingle_sets = {}
    truncated_ids = set()
    near_comparisons = 0
    for cid in ids:
        values = shingles(by_id[cid]["question"]["text"])
        shingle_sets[cid] = values
        sig = minhash_signature(values)
        keys = [(band, sig[band*4:(band+1)*4]) for band in range(4)]
        previous = set()
        for key in keys:
            previous.update(postings[key])
            if len(postings[key]) >= bucket_cap: truncated_ids.add(cid)
        selected = sorted(previous)
        if len(selected) > pair_cap:
            truncated_ids.add(cid); selected = selected[:pair_cap]
        for other in selected:
            other_values = shingle_sets[other]
            union = len(values | other_values)
            score = len(values & other_values) / union if union else 0.0
            near_comparisons += 1
            if score >= threshold:
                uf.union(cid, other)
                edges.append({"left": other, "right": cid, "kind": "NUMBER_MASKED_TRIGRAM_NEAR_DUPLICATE", "score": score})
        for key in keys:
            if len(postings[key]) < bucket_cap: postings[key].append(cid)
    conflicts = []
    for q, members in question_members.items():
        if len(members) < 2: continue
        keys = {cid: numeric_answer_key(by_id[cid].get("final_answer", {}).get("text", "")) for cid in members}
        known = {value for value in keys.values() if value is not None}
        if len(known) > 1:
            conflicts.append({"kind": "POTENTIAL_EXACT_QUESTION_NUMERIC_ANSWER_CONFLICT", "members": members, "numeric_values": keys})
        elif len({normalized_question(by_id[cid].get("answer", {}).get("text", "")) for cid in members}) > 1:
            conflicts.append({"kind": "ANSWER_TEXT_DIFFERENCE_UNRESOLVED", "members": members,
                              "meaning": "Different answer text is not proof of mathematical contradiction"})
    components = defaultdict(list)
    for cid in ids: components[uf.find(cid)].append(cid)
    group_for = {}
    for members in components.values():
        gid = "group-" + sha_text("\n".join(sorted(members)))[:24]
        u = int(sha_text(str(seed) + "\0" + gid)[:16], 16) / float(1 << 64)
        split = "dev_proposal" if u < dev_fraction else "train_proposal"
        for cid in members: group_for[cid] = (gid, split, len(members))
    output = []
    for cid in ids:
        r = dict(by_id[cid])
        gid, split, size = group_for[cid]
        r["grouping"] = {"group_id": gid, "proposed_split": split, "component_size": size,
                         "split_status": "PROPOSAL_REQUIRES_PROTECTED_POOL_RECONCILIATION",
                         "near_duplicate_retrieval": "APPROXIMATE_MINHASH_LSH",
                         "near_search_capped": cid in truncated_ids}
        r["flags"] = sorted(set(r.get("flags", [])) | ({"NEAR_DUP_SEARCH_CAPPED"} if cid in truncated_ids else set()))
        output.append(r)
    summary = {"input_records": len(rows), "unique_candidates": len(ids), "groups": len(components),
               "edge_counts": dict(Counter(e["kind"] for e in edges)), "near_comparisons": near_comparisons,
               "near_search_capped_candidates": len(truncated_ids), "conflicts": conflicts,
               "proposed_split_counts": dict(Counter(r["grouping"]["proposed_split"] for r in output)),
               "proposals_only": True, "semantic_structure_isolation_proven": False,
               "near_duplicate_search_is_exhaustive": False}
    return output, edges, summary


def cmd_ingest(args) -> dict:
    p, out = Path(args.input), Path(args.out)
    if p.is_file() and p.resolve() == (out / "documents.jsonl").resolve():
        raise ValueError("Output would overwrite the source input; choose a different --out")
    inputs = source_fingerprint(p)
    if args.expected_sha256 and inputs["sha256"] != args.expected_sha256.lower():
        raise ValueError("Input SHA-256 differs from supplied expected hash")
    expected_member_sha = getattr(args, "expected_member_sha256", None)
    config = {"member": args.member, "expected_sha256": args.expected_sha256,
              "expected_member_sha256": expected_member_sha}
    key = stage_key("ingest", inputs, config)
    reuse = reusable(out, "ingest", key, args.force)
    if reuse: return reuse
    status_counts, flag_counts = Counter(), Counter()
    counts = {"documents": 0, "review_aliases": 0, "source_seed_cases": 0}
    def rows():
        member_digest = hashlib.sha256() if expected_member_sha else None
        for doc in iter_documents(p, args.member, member_digest):
            counts["documents"] += 1
            counts["review_aliases"] += len(doc["review_aliases"])
            counts["source_seed_cases"] += len(doc["source_seed_cases"])
            status_counts[doc["status"]] += 1
            flag_counts.update(doc["flags"])
            yield doc
        if member_digest is not None:
            counts["records_member_sha256"] = member_digest.hexdigest()
            if counts["records_member_sha256"] != expected_member_sha.lower():
                raise ValueError("The streamed raw training member SHA-256 does not match approval")
    atomic_jsonl(out / "documents.jsonl", rows())
    counts.update({"exclusive_status_counts": dict(status_counts), "nonexclusive_flag_counts": dict(flag_counts)})
    return finish_stage(out, "ingest", key, inputs, config, ["documents.jsonl"], counts,
                        ["Expected hash only binds supplied bytes; this tool does not confer course authorization", "WARC identity is not proof of mathematical quality"])


def cmd_extract(args) -> dict:
    p, out = Path(args.documents), Path(args.out)
    multientry = getattr(args, "multientry", False)
    inputs = source_fingerprint(p)
    config = {"multientry": multientry}
    if multientry:
        config["multientry_source_sha256"] = sha_file(Path(__file__).with_name("multientry.py"))
    key = stage_key("extract", inputs, config)
    reuse = reusable(out, "extract", key, args.force)
    if reuse: return reuse
    out.mkdir(parents=True, exist_ok=True)
    diagnostics = []
    flags, methods, answer_types = Counter(), Counter(), Counter()
    counts = {"documents": 0, "candidates": 0}
    def rows():
        for doc in load_jsonl(p):
            counts["documents"] += 1
            candidates, diag = extract_document(doc, multientry=multientry)
            diagnostics.append(diag)
            for r in candidates:
                counts["candidates"] += 1
                flags.update(r["flags"]); methods[r["extraction_method"]] += 1; answer_types[r["answer_type"]] += 1
                yield r
    atomic_jsonl(out / "candidates.jsonl", rows())
    atomic_jsonl(out / "extraction_ledger.jsonl", diagnostics)
    counts.update({"exclusive_document_stage_counts": dict(Counter(d["status"] for d in diagnostics)),
                   "nonexclusive_candidate_flags": dict(flags), "extraction_methods": dict(methods), "answer_types": dict(answer_types)})
    return finish_stage(out, "extract", key, inputs, config, ["candidates.jsonl", "extraction_ledger.jsonl"], counts,
                        ["Extraction is heuristic; unknown boundaries are retained in the document ledger", "No mathematical approval or human annotation is produced"])


def cmd_group(args) -> dict:
    p, out = Path(args.candidates), Path(args.out)
    inputs = source_fingerprint(p)
    config = {k: getattr(args, k) for k in ("threshold", "seed", "dev_fraction", "bucket_cap", "pair_cap")}
    key = stage_key("group", inputs, config)
    reuse = reusable(out, "group", key, args.force)
    if reuse: return reuse
    if not 0 <= args.dev_fraction < 1 or not 0 < args.threshold <= 1:
        raise ValueError("Invalid dev fraction or near duplicate threshold")
    grouped, edges, summary = group_candidates(list(load_jsonl(p)), **config)
    atomic_jsonl(out / "grouped_candidates.jsonl", grouped)
    atomic_jsonl(out / "group_edges.jsonl", edges)
    atomic_json(out / "group_summary.json", summary)
    counts = {k: v for k, v in summary.items() if k != "conflicts"}
    counts["conflict_or_text_difference_groups"] = len(summary["conflicts"])
    return finish_stage(out, "group", key, inputs, config, ["grouped_candidates.jsonl", "group_edges.jsonl", "group_summary.json"], counts,
                        ["Approximate bounded MinHash retrieval can miss near duplicates; not semantic structure proof",
                         "Protected historical dev/train pools are not supplied automatically; proposed splits are not training-ready",
                         "Component IDs and split proposals may change when the candidate pool changes; freeze membership before experiments"])


def cmd_audit(args) -> dict:
    docs_path, candidates_path, out = Path(args.documents), Path(args.candidates), Path(args.out)
    inputs = {"documents": source_fingerprint(docs_path), "candidates": source_fingerprint(candidates_path)}
    key = stage_key("audit", inputs, {})
    reuse = reusable(out, "audit", key, args.force)
    if reuse: return reuse
    out.mkdir(parents=True, exist_ok=True)
    db_path = out / f".source-index-{os.getpid()}.sqlite"
    db = sqlite3.connect(db_path)
    db.execute("CREATE TABLE source_document (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
    # Disk-backed index keeps full100K source text out of Python RAM.
    for d in load_jsonl(docs_path):
        previous = db.execute("SELECT body FROM source_document WHERE id=?", (d["document_id"],)).fetchone()
        if previous is not None and json.loads(previous[0])["text"] != d["text"]:
            raise ValueError("Same document_id identifies different source text")
        db.execute("INSERT OR REPLACE INTO source_document(id,body) VALUES (?,?)", (d["document_id"], canonical_json(d)))
    db.commit()
    failures = []
    counts = {"candidate_records": 0, "checked_spans": 0, "valid_spans": 0, "human_annotations_created": 0}
    seen = set()
    for c in load_jsonl(candidates_path):
        counts["candidate_records"] += 1
        if c["candidate_id"] in seen:
            failures.append({"candidate_id": c["candidate_id"], "reason": "DUPLICATE_CANDIDATE_ID"})
        seen.add(c["candidate_id"])
        stored = db.execute("SELECT body FROM source_document WHERE id=?", (c["document_id"],)).fetchone()
        doc = json.loads(stored[0]) if stored else None
        if not doc:
            failures.append({"candidate_id": c["candidate_id"], "reason": "MISSING_SOURCE_DOCUMENT"}); continue
        text = doc["text"]
        if sha_text(text) != c["source"]["source_text_sha256"]:
            failures.append({"candidate_id": c["candidate_id"], "reason": "SOURCE_HASH_MISMATCH"})
        for name in ("question", "solution", "answer", "final_answer"):
            f = c.get(name, {"text": "", "spans": []})
            parts = []
            for s in f["spans"]:
                counts["checked_spans"] += 1
                try:
                    expected = span(text, s["start"], s["end"])
                    valid = all(s.get(k) == expected[k] for k in ("start", "end", "byte_start", "byte_end", "sha256"))
                    parts.append(text[s["start"]:s["end"]])
                except (KeyError, ValueError): valid = False
                if valid: counts["valid_spans"] += 1
                else: failures.append({"candidate_id": c["candidate_id"], "field": name, "reason": "INVALID_SOURCE_SPAN"})
            if "\n\n".join(parts) != f["text"]:
                failures.append({"candidate_id": c["candidate_id"], "field": name, "reason": "NON_SOURCE_FIELD_TEXT"})
        if c.get("automatic_review", {}).get("training_eligible"):
            failures.append({"candidate_id": c["candidate_id"], "reason": "CORE_EXTRACTION_MUST_NOT_GRANT_TRAINING_APPROVAL"})
    db.close()
    db_path.unlink(missing_ok=True)
    counts["source_integrity_failures"] = len(failures)
    atomic_json(out / "source_integrity_audit.json", {"counts": counts, "failures": failures, "mathematical_correctness_tested": False})
    result = finish_stage(out, "audit", key, inputs, {}, ["source_integrity_audit.json"], counts,
                          ["This audit verifies source fidelity, not mathematical correctness"])
    if failures: result["status"] = "SOURCE_INTEGRITY_FAILURE"
    return result


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ingest", help="Read review packet or stream source JSONL/ZIP without extracting files")
    p.add_argument("--input", required=True); p.add_argument("--member"); p.add_argument("--expected-sha256")
    p.add_argument("--expected-member-sha256", help="SHA-256 of exact raw JSONL bytes, independent of the ZIP hash")
    p.set_defaults(func=cmd_ingest)
    p = sub.add_parser("extract", help="Extract source-bound candidate questions; no automatic mathematical approval")
    p.add_argument("--documents", required=True); p.set_defaults(func=cmd_extract)
    p.add_argument("--multientry", action="store_true", help="Include worked, numbered, table and prose/question recall routes")
    p = sub.add_parser("group", help="Trace grouping edges and propose component-held-out splits")
    p.add_argument("--candidates", required=True); p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=3241202); p.add_argument("--dev-fraction", type=float, default=0.1)
    p.add_argument("--bucket-cap", type=int, default=200); p.add_argument("--pair-cap", type=int, default=400)
    p.set_defaults(func=cmd_group)
    p = sub.add_parser("audit", help="Independently recompute every extracted source span")
    p.add_argument("--documents", required=True); p.add_argument("--candidates", required=True); p.set_defaults(func=cmd_audit)
    for p in sub.choices.values():
        p.add_argument("--out", required=True); p.add_argument("--force", action="store_true", help="Explicitly rerun this derived stage")
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        result = args.func(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2 if result.get("status") == "SOURCE_INTEGRITY_FAILURE" else 0
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        print(json.dumps({"status": "FAILED", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
