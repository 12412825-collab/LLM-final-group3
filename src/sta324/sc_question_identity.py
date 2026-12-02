"""Conservative identity for authenticated rollout questions and their explicit option aliases."""

import hashlib
import json
import re
import unicodedata


IDENTITY_VERSION = "source-stem-v1"
_OPTIONS = re.compile(r"(?im)^\s*(?:\*\*)?(?:answer\s+)?(?:options|choices)\s*:(?:\*\*)?\s*$")
_OPTION = re.compile(r"^\s*(?:[-*]\s+)?(?:\*\*)?([A-H])[.)]\s+(.*?)(?:\*\*)?\s*$")
_OPTION_DEPENDENT = re.compile(r"\b(?:following|listed|options?|choices?|closest|nearest|except|best describes)\b",
                               re.IGNORECASE)


def split_options(question):
    header = _OPTIONS.search(question)
    if header is not None:
        split_at, suffix_at = header.start(), header.end()
    else:
        start = re.search(r"(?m)^\s*[-*]\s+A[.)]\s+", question)
        if start is None or not question[:start.start()].rstrip().endswith(("?", "？")):
            return question, {}
        split_at = suffix_at = start.start()
    suffix = [item for item in question[suffix_at:].splitlines() if item.strip()]
    numbered = [_OPTION.fullmatch(item) for item in suffix]
    if (len(numbered) < 2 or not all(numbered) or [item[1] for item in numbered] != list("ABCDEFGH"[:len(numbered)])
            or any(not item[2].strip() for item in numbered)):
        return question, {}
    return question[:split_at].rstrip(), {item[1]: item[2] for item in numbered}


def canonical_stem(question):
    stem, choices = split_options(question)
    if choices and (not stem.rstrip().endswith(("?", "？")) or _OPTION_DEPENDENT.search(stem)):
        stem = question
    # Keep visual rows and case: both tables and mathematical units can depend on them.
    text = unicodedata.normalize("NFC", stem).replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).rstrip("\n")


def canonical_question_id(row):
    key = [IDENTITY_VERSION, row.get("source_doc_id"), row.get("cluster_id"), canonical_stem(row["question"])]
    if not all(key[1:3]):
        # A missing lineage cannot support alias merging.
        key.append(row["id"])
    return hashlib.sha256(json.dumps(key, ensure_ascii=True, separators=(",", ":")).encode("ascii")).hexdigest()


def canonical_representatives(rows, answer_key):
    groups = {}
    for row in rows:
        key = canonical_question_id(row)
        previous = groups.get(key)
        if previous is not None:
            left, right = answer_key(previous["answer"]), answer_key(row["answer"])
            if left is None or left != right:
                raise ValueError("a proposed same-source question alias has inconsistent mathematical references")
            prefer = lambda item: (bool(split_options(item["question"])[1]), item["id"])
            row = min(row, previous, key=prefer)
        groups[key] = row
    return list(groups.values())
