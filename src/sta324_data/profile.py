"""Join the full-corpus extraction to historic failures and profile source coverage."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from .core import atomic_json, atomic_jsonl, canonical_warc, heading_nodes, load_jsonl, normalized_question, parse_review_html, sha_file, sha_text
from .multientry import previous_signal


_LEGACY_HEADING = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+)?(question|problem|solution|(?:final )?answer)"
    r"(?:[ \t]*[:：][ \t]*|[ \t]*$)", re.IGNORECASE | re.MULTILINE,
)
_FORMULA = re.compile(r"\\\(|\\\[|\$[^$\n]+\$|\\(?:frac|sqrt|times|begin)|\b[\dA-Za-z]\s*[:=]\s*[\dA-Za-z]")
_TABLE = re.compile(r"(?:^[ \t]*\|[^\n]*\|[ \t]*\n){2,}|\\begin\{(?:tabular|array)\}", re.MULTILINE)
_ENGLISH = re.compile(r"\b(?:the|is|are|and|to|of|for|in|what|how)\b", re.IGNORECASE)
_WORD_TEXT = re.compile(r"[^\W\d_]+", re.UNICODE)
_WEB_TAIL = re.compile(r"^[ \t]*(?:#{1,6}\s+)?(?:\*\*)?(?:comments?|related (?:topics?|questions?|articles?)|recommended videos?|leave a reply)\b", re.I | re.M)
_DEMAND = re.compile(r"\b(?:how (?:many|much|long)|what is|find|calculate|determine)\b", re.I)


def histogram(values):
    count = sum(values.values())
    if not count:
        return {"count": 0}
    thresholds = {key: max(1, (count * percentile + 99) // 100)
                  for key, percentile in (("p10", 10), ("p50", 50), ("p90", 90), ("p95", 95), ("p99", 99))}
    result = {"count": count, "min": min(values), "max": max(values),
              "mean": round(sum(length * n for length, n in values.items()) / count, 3)}
    total = 0
    for length, n in sorted(values.items()):
        total += n
        for key, threshold in thresholds.items():
            if total >= threshold:
                result.setdefault(key, length)
    return result


def languages(text):
    first_words = [part.group() for _, part in zip(range(200), _WORD_TEXT.finditer(text))]
    letters = sum(len(word) for word in first_words)
    ascii_letters = sum(char.isascii() for word in first_words for char in word)
    if letters < 20:
        return "FORMULA_OR_TOO_LITTLE_NATURAL_LANGUAGE"
    if ascii_letters * 100 >= 85 * letters and len(_ENGLISH.findall(" ".join(first_words))) >= 3:
        return "ENGLISH_CUE"
    if ascii_letters * 100 < 60 * letters:
        return "NON_LATIN_OR_MIXED_CUE"
    return "UNCLASSIFIED_LANGUAGE"


def legacy_status(text):
    kinds = tuple(heading[1].lower().split()[-1] for heading in _LEGACY_HEADING.finditer(text))
    if not kinds:
        return "no_legacy_heading"
    if kinds[0] not in {"question", "problem"}:
        return "legacy_first_heading_not_question"
    if kinds[1:] not in {("answer",), ("solution", "answer")}:
        return "legacy_heading_shape_mismatch"
    return "legacy_empty_field_or_special_token"


def legacy_record(document, candidates, old):
    src = document["source"]
    text = document["text"]
    ordinal = src["archive_row"]
    if (src["archive_id"] != old["archive_id"] or src["source_text_sha256"] != old["source_text_sha256"]
            or src["warc_id"] != canonical_warc(old["warc_id"])):
        raise ValueError(f"Legacy document identity mismatch at original line {ordinal}")
    for source_span in old["source_spans"].values():
        a, b = source_span["start"], source_span["end"]
        if not 0 <= a <= b <= len(text) or sha_text(text[a:b]) != source_span["sha256"]:
            raise ValueError(f"Legacy source span mismatch at original line {ordinal}")
    old_q = next(old["source_spans"][key] for key in ("question", "problem") if key in old["source_spans"])
    old_q_start, old_q_end = old_q["start"], old_q["end"]
    legacy_question_key = normalized_question(old["question"])
    aligned = []
    for candidate in candidates:
        spans = candidate["question"]["spans"]
        exact = normalized_question(candidate["question"]["text"]) == legacy_question_key
        if not exact and not any(s["start"] < old_q_end and old_q_start < s["end"] for s in spans):
            continue
        aligned.append({"candidate_id": candidate["candidate_id"], "extraction_method": candidate["extraction_method"],
                        "question_boundary": "NORMALIZED_EXACT" if exact else "OVERLAPS_OLD_QUESTION",
                        "question_spans": spans, "final_anchor": candidate["final_answer"]["spans"],
                        "final_anchor_method": candidate["final_answer"]["anchor_method"],
                        "answer_type": candidate["answer_type"]})
    answer_text = old["answer"].strip()
    old_flags = old["all_reject_reasons"]
    flags = []
    if len(answer_text) > 160:
        flags.append("LEGACY_REFERENCE_OVER_160_CHARACTERS")
    if len(answer_text.splitlines()) != 1:
        flags.append("LEGACY_REFERENCE_NOT_SINGLE_LINE")
    if _WEB_TAIL.search(answer_text):
        flags.append("LEGACY_REFERENCE_CONTAINS_WEB_TAIL_MARKER")
    if len(heading_nodes(answer_text)) and any(n["role"] == "question" for n in heading_nodes(answer_text)):
        flags.append("LEGACY_REFERENCE_CONTAINS_SUBSEQUENT_QUESTION_HEADING")
    if not aligned:
        flags.append("NO_NEW_QUESTION_BOUNDARY_ALIGNED")
    elif not any(row["final_anchor"] for row in aligned):
        flags.append("NO_FINAL_ANCHOR_IN_ALIGNED_CANDIDATES")
    if old["primary_reject_reason"] == "EXACT_QUESTION_ANSWER_CONFLICT":
        primary = "HISTORIC_EXACT_QUESTION_ANSWER_CONFLICT_REMAINS_EXCLUDED"
    elif "LEGACY_REFERENCE_CONTAINS_WEB_TAIL_MARKER" in flags or "LEGACY_REFERENCE_CONTAINS_SUBSEQUENT_QUESTION_HEADING" in flags:
        primary = "LEGACY_REFERENCE_DEMONSTRATED_BOUNDARY_CONTAMINATION"
    elif "CONTRADICTORY_OR_AMBIGUOUS" in old_flags and any(flag in flags for flag in (
            "LEGACY_REFERENCE_OVER_160_CHARACTERS", "LEGACY_REFERENCE_NOT_SINGLE_LINE")):
        primary = "LEGACY_REFERENCE_LENGTH_OR_LINE_STRUCTURE_UNSUPPORTED"
    elif "CONTRADICTORY_OR_AMBIGUOUS" in old_flags:
        primary = "LEGACY_AMBIGUOUS_OR_CONTRADICTORY_NEEDS_SEMANTIC_REVIEW"
    else:
        primary = "LEGACY_REFERENCE_MATHEMATICAL_SUPPORT_NOT_ESTABLISHED"
    return {"legacy_candidate_id": old["candidate_id"], "archive_id": src["archive_id"],
            "source_row": ordinal, "normalized_warc_id": src["warc_id"],
            "old_primary_reason": old["primary_reject_reason"], "old_reasons": old_flags,
            "old_reference_chars": len(answer_text), "old_reference_lines": len(answer_text.splitlines()),
            "new_extraction_primary_reason": primary, "new_cross_reasons": flags,
            "new_candidate_count_same_document": len(candidates), "aligned_candidates": aligned,
            "disposition_scope": "AUTOMATED_BOUNDARY_AND_REFERENCE_AUDIT", "mathematical_approval": False}


def run(documents, candidates, legacy, review, output, tokenizer_json=None):
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("source-profile.json", "document-profile.jsonl", "legacy-alignment.jsonl")):
        raise ValueError("Profile outputs already exist; use a new --out")
    legacy_rows = list(load_jsonl(legacy))
    legacy_by_id = {row["archive_id"]: row for row in legacy_rows}
    if len(legacy_by_id) != 408 or len(legacy_rows) != 408:
        raise ValueError("Expected the frozen 408-row legacy ledger")
    review_packet = parse_review_html(review.read_text(encoding="utf-8-sig"))
    reserved = set()
    for cohort in review_packet["cohorts"]:
        for row in cohort["rows"]:
            archive_id = row["document_id"]
            if cohort["id"] in {"random", "d0", "qa"} or (cohort["id"] == "filtered" and archive_id in legacy_by_id):
                reserved.add(archive_id)
    tok = None
    info = {"status": "NOT_EXECUTED", "reason": "No tokenizer file provided"}
    if tokenizer_json:
        import tokenizers
        tok = tokenizers.Tokenizer.from_file(str(tokenizer_json))
        info = {"status": "EXECUTED_ALL_SOURCE_DOCUMENTS", "engine": "tokenizers", "version": tokenizers.__version__,
                "sha256": sha_file(tokenizer_json), "add_special_tokens": False}
    chars, byte_lengths, tokens, types, language, flags, methods, sources = (Counter() for _ in range(8))
    candidate_counts, signal_counts, old_coverage = Counter(), Counter(), Counter()
    signal_resolved, old_aligned = [], []
    seen_archive_ids, seen_warc = set(), set()
    input_rows = iter(load_jsonl(candidates))
    next_candidate = next(input_rows, None)

    def profile_batch(batch):
        nonlocal next_candidate
        lengths = [len(e.ids) for e in tok.encode_batch([row["text"] for row in batch], add_special_tokens=False)] if tok else [None] * len(batch)
        for doc, token_len in zip(batch, lengths):
            src = doc["source"]
            text = doc["text"]
            ordinal = src["archive_row"]
            archive_id = src["archive_id"]
            if archive_id in seen_archive_ids:
                flags["DUPLICATE_ARCHIVE_ID"] += 1
            seen_archive_ids.add(archive_id)
            if src["warc_id"] in seen_warc:
                flags["REPETITION_OF_WARC_ID"] += 1
            seen_warc.add(src["warc_id"])
            flags.update(doc["flags"])
            chars[len(text)] += 1
            text_bytes = len(text.encode("utf-8"))
            byte_lengths[text_bytes] += 1
            if token_len is not None:
                tokens[token_len] += 1
            lang = languages(text)
            language[lang] += 1
            sources[(src.get("category") or "UNSPECIFIED")] += 1
            doc_candidates = []
            while next_candidate and next_candidate["source"]["archive_row"] == ordinal:
                if next_candidate["source"]["archive_id"] != archive_id:
                    raise ValueError(f"Candidate and document archive identities differ at row {ordinal}")
                doc_candidates.append(next_candidate)
                next_candidate = next(input_rows, None)
            if next_candidate and next_candidate["source"]["archive_row"] < ordinal:
                raise ValueError("Candidate input is no longer in order of archive row")
            all_methods = Counter(row["extraction_method"] for row in doc_candidates)
            methods.update(all_methods)
            formula, table = bool(_FORMULA.search(text)), bool(_TABLE.search(text))
            explicit = archive_id in legacy_by_id
            worked = "worked_example_heading" in all_methods
            doc_flags = [name for name, result in (("FORMULA_MARKER", formula), ("TABLE_MARKER", table),
                         ("LEGACY_EXPLICIT_QA", explicit), ("WORKED_EXAMPLE_RECALL", worked),
                         ("QUESTION_CUE", bool(_DEMAND.search(text)))) if result]
            types.update(doc_flags)
            candidate_counts[len(doc_candidates)] += 1
            if archive_id not in reserved and previous_signal(text):
                signal_counts["candidate_signal_pool"] += 1
                if explicit:
                    old = legacy_by_id[archive_id]
                    signal_counts["explicit_qa_remainder"] += 1
                    signal_resolved.append({"archive_row": ordinal, "archive_id": archive_id,
                                            "legacy_candidate_id": old["candidate_id"],
                                            "old_primary_reason": old["primary_reject_reason"],
                                            "same_document_new_candidates": len(doc_candidates)})
                else:
                    signal_counts[legacy_status(text)] += 1
            if explicit:
                old_aligned.append(legacy_record(doc, doc_candidates, legacy_by_id[archive_id]))
                old_coverage["with_new_candidate_same_document" if doc_candidates else "no_new_candidate_same_document"] += 1
            yield {"archive_id": archive_id, "archive_row": ordinal, "warc_id": src["warc_id"],
                   "char_length": len(text), "utf8_length": text_bytes, "token_length": token_len,
                   "language_cue": lang, "nonexclusive_document_markers": doc_flags, "candidate_methods": dict(all_methods)}

    def stream():
        batch = []
        for doc in load_jsonl(documents):
            batch.append(doc)
            if len(batch) == 32:
                yield from profile_batch(batch)
                batch.clear()
        if batch:
            yield from profile_batch(batch)
        if next_candidate:
            raise ValueError("Candidate input contains an unmatched source ordinal")
        if len(old_aligned) != 408:
            raise ValueError("Failed to align all 408 legacy source documents")

    n = atomic_jsonl(output / "document-profile.jsonl", stream())
    atomic_jsonl(output / "legacy-alignment.jsonl", old_aligned)
    atomic_jsonl(output / "prior-signal-explicit-remainder.jsonl", signal_resolved)
    profile = {
        "documents": n, "unique_archive_ids": len(seen_archive_ids), "unique_warc_ids": len(seen_warc),
        "flags": dict(flags), "category_metadata": dict(sources), "nonexclusive_document_markers": dict(types),
        "language_cues": dict(language), "characters": histogram(chars), "utf8_bytes": histogram(byte_lengths),
        "raw_document_tokenizer": info, "raw_document_tokens": histogram(tokens),
        "candidates": sum(methods.values()), "candidate_recall_methods": dict(methods),
        "documents_with_any_candidate": n - candidate_counts[0], "documents_without_candidate": candidate_counts[0],
        "prior_sample_reserved_archive_ids": len(reserved), "prior_word_problem_signal_pool": dict(signal_counts),
        "legacy_source_alignment": {"rows": len(old_aligned), **old_coverage,
            "with_aligned_question": sum(bool(row["aligned_candidates"]) for row in old_aligned),
            "with_final_anchor_in_aligned_question": sum(any(item["final_anchor"] for item in row["aligned_candidates"]) for row in old_aligned),
            "exclusive_new_review_reasons": dict(Counter(row["new_extraction_primary_reason"] for row in old_aligned)),
            "nonexclusive_review_reasons": dict(Counter(reason for row in old_aligned for reason in row["new_cross_reasons"])),
            "old_398_exclusive_new_review_reasons": dict(Counter(
                row["new_extraction_primary_reason"] for row in old_aligned if "CONTRADICTORY_OR_AMBIGUOUS" in row["old_reasons"])),
        },
        "inputs": {name: sha_file(path) for name, path in (("documents", documents), ("candidates", candidates),
                   ("historic_ledger", legacy), ("prior_review", review))},
        "outputs": {name: sha_file(output / name) for name in ("document-profile.jsonl", "legacy-alignment.jsonl", "prior-signal-explicit-remainder.jsonl")},
        "tool_source_sha256": sha_file(Path(__file__)), "mathematical_approval": False,
        "limitations": ["Language labels are lexical cues. Recall and source-anchor counts do not measure problem correctness.",
                        "Historic reason refinement localizes parser or boundary failures. A source truth check is separate."],
    }
    atomic_json(output / "source-profile.json", profile)
    return profile


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("documents", "candidates", "legacy", "review", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--tokenizer-json", type=Path)
    a = p.parse_args(argv)
    result = run(a.documents, a.candidates, a.legacy, a.review, a.out, a.tokenizer_json)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
