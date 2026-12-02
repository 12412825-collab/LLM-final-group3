#!/usr/bin/env python3
"""Audit normalized generation evidence. This is NOT a course scorer."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path


class InputError(ValueError):
    pass


def nonnegative_int(value, name, optional=False):
    if value is None and optional:
        return None
    if type(value) is not int or value < 0:
        raise InputError(f"{name} must be a nonnegative integer")
    return value


def token_ids(value, name):
    if not isinstance(value, list):
        raise InputError(f"{name} must be a list of integer token IDs")
    return [nonnegative_int(v, name) for v in value]


def id_key(value):
    if type(value) not in (str, int) or value == "":
        raise InputError("id must be a nonempty string or integer (not bool)")
    return (type(value).__name__, value)


def boxed_spans(text):
    """Return balanced literal \\boxed{...} spans; nested braces are supported."""
    result = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        depth = 1
        end = None
        for i in range(match.end(), len(text)):
            preceding_slashes = 0
            j = i - 1
            while j >= 0 and text[j] == "\\":
                preceding_slashes += 1
                j -= 1
            if preceding_slashes % 2:
                continue
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        result.append((match.start(), end))
    return result


def load_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise InputError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise InputError(f"{path}:{line_number}: expected JSON object")
            rows.append(row)
    if not rows:
        raise InputError("input contains no records")
    return rows


def median_or_none(values):
    if not values:
        return None
    values = sorted(values)
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def audit_generation(rows, eos_ids=None, max_new_tokens=None, max_total_tokens=None):
    if not rows:
        raise InputError("input contains no records")
    if eos_ids is not None:
        eos_ids = token_ids(eos_ids, "eos_ids")
    for value, name in ((max_new_tokens, "max_new_tokens"), (max_total_tokens, "max_total_tokens")):
        nonnegative_int(value, name, optional=True)
        if value == 0:
            raise InputError(f"{name} must be positive when supplied")
    seen = set()
    results = []
    finish_counts = Counter()
    for row_number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise InputError(f"record {row_number} must be an object")
        key = id_key(row.get("id"))
        if key in seen:
            raise InputError(f"duplicate id: {row['id']!r}")
        seen.add(key)
        text = row.get("text")
        if not isinstance(text, str):
            raise InputError(f"record {row['id']!r}: text must be a string")
        output_ids = row.get("output_token_ids")
        if output_ids is not None:
            output_ids = token_ids(output_ids, "output_token_ids")
        generated = nonnegative_int(row.get("generated_tokens"), "generated_tokens", optional=True)
        if generated is None and output_ids is not None:
            generated = len(output_ids)
        if output_ids is not None and generated is not None and len(output_ids) != generated:
            raise InputError(f"record {row['id']!r}: generated_tokens differs from output_token_ids length")
        prompt = nonnegative_int(row.get("prompt_tokens"), "prompt_tokens", optional=True)
        record_eos = row.get("eos_token_ids")
        if record_eos is not None:
            record_eos = token_ids(record_eos, "eos_token_ids")
        if record_eos is not None and eos_ids is not None and set(record_eos) != set(eos_ids):
            raise InputError(f"record {row['id']!r}: record EOS IDs conflict with CLI EOS IDs")
        effective_eos = record_eos if record_eos is not None else eos_ids
        eos_positions = None
        after_eos = None
        if output_ids is not None and effective_eos:
            eos_positions = [i for i, t in enumerate(output_ids) if t in set(effective_eos)]
            after_eos = len(output_ids) - eos_positions[0] - 1 if eos_positions else 0
        finish = row.get("finish_reason")
        if finish is not None and not isinstance(finish, str):
            raise InputError("finish_reason must be a string or null")
        finish = finish.strip().lower() if finish else "unknown"
        finish = finish or "unknown"
        finish_counts[finish] += 1
        length_labeled = finish in {"length", "max_tokens", "max_length", "max_new_tokens"}
        finish_source = row.get("finish_reason_source")
        if finish_source is not None and (not isinstance(finish_source, str) or not finish_source.strip()):
            raise InputError("finish_reason_source must be a nonempty string or null")
        if finish_source is None and "engine_stop_reason" in row:
            finish_source = "vllm_output_finish_reason"
        length_reported = False
        if length_labeled:
            length_reported = {
                "vllm_output_finish_reason": True,
                "inferred_from_output_ids_not_engine_callback": False,
            }.get(finish_source)
        new_cap = max_new_tokens if max_new_tokens is not None else row.get("max_new_tokens")
        total_cap = max_total_tokens if max_total_tokens is not None else row.get("max_total_tokens")
        nonnegative_int(new_cap, "max_new_tokens", optional=True)
        nonnegative_int(total_cap, "max_total_tokens", optional=True)
        if new_cap == 0 or total_cap == 0:
            raise InputError("length limits must be positive when supplied")
        hits_new = generated >= new_cap if generated is not None and new_cap is not None else None
        total = prompt + generated if prompt is not None and generated is not None else None
        hits_total = total >= total_cap if total is not None and total_cap is not None else None
        exceeds_total = total > total_cap if total is not None and total_cap is not None else None
        spans = boxed_spans(text)
        complete = [end for _, end in spans if end is not None]
        first_closed = min(complete, default=None)
        recorded_end = nonnegative_int(row.get("first_box_end_char"), "first_box_end_char", optional=True)
        if recorded_end is not None and recorded_end != first_closed:
            raise InputError(f"record {row['id']!r}: first_box_end_char differs from the first closure")
        suffix_chars = len(text) - first_closed if first_closed is not None else None
        visible_suffix = bool(text[first_closed:].strip()) if first_closed is not None else None
        # This token index must come from the tokenizer/engine, NOT a character estimate.
        boundary = nonnegative_int(row.get("first_box_closed_token_index"), "first_box_closed_token_index", optional=True)
        suffix_tokens = None
        if boundary is not None:
            if not complete or generated is None or boundary >= generated:
                raise InputError(f"record {row['id']!r}: invalid first_box_closed_token_index")
            suffix_tokens = generated - boundary - 1
        findings = []
        if after_eos:
            findings.append("TOKENS_AFTER_CONFIGURED_EOS")
        if length_reported:
            findings.append("ENGINE_REPORTED_LENGTH_STOP")
        elif length_labeled:
            findings.append("LENGTH_STOP_SOURCE_UNSPECIFIED" if length_reported is None else "LENGTH_STOP_INFERRED")
        if hits_new or hits_total:
            findings.append("REACHED_RECORDED_LENGTH_LIMIT")
        if exceeds_total:
            findings.append("EXCEEDED_TOTAL_TOKEN_BUDGET")
        if visible_suffix:
            findings.append("VISIBLE_TEXT_AFTER_FIRST_CLOSED_BOX")
        results.append({
            "id": row["id"], "evidence_kind": row.get("evidence_kind", "UNSPECIFIED"),
            "prompt_tokens": prompt, "generated_tokens": generated, "total_tokens": total,
            "finish_reason": finish, "finish_reason_source": finish_source,
            "engine_reported_length_stop": length_reported,
            "reached_new_token_limit": hits_new, "reached_total_token_limit": hits_total,
            "exceeded_total_token_budget": exceeds_total, "configured_eos_ids": effective_eos,
            "eos_positions": eos_positions, "tokens_after_first_eos": after_eos,
            "boxed_markers": len(spans), "complete_boxed_spans": len(complete),
            "unclosed_boxed_spans": len(spans) - len(complete),
            "suffix_characters_after_first_closed_box": suffix_chars,
            "has_visible_suffix_after_first_closed_box": visible_suffix,
            "suffix_tokens_after_first_closed_box": suffix_tokens,
            "findings": findings,
        })
    known_generated = [r["generated_tokens"] for r in results if r["generated_tokens"] is not None]
    all_findings = Counter(f for r in results for f in r["findings"])
    unknowns = {
        "generated_token_count": sum(r["generated_tokens"] is None for r in results),
        "finish_reason": finish_counts.get("unknown", 0),
        "eos_continuation_check": sum(r["eos_positions"] is None for r in results),
        "suffix_token_count": sum(r["suffix_tokens_after_first_closed_box"] is None for r in results),
    }
    status = "BEHAVIOR_FINDINGS" if all_findings else "NO_DETECTED_FINDINGS"
    if not all_findings and any(unknowns.values()):
        status = "INCOMPLETE_EVIDENCE"
    return {
        "schema_version": 1, "tool": "audit_generation", "is_course_score": False,
        "status": status, "records": len(results), "finish_reason_counts": dict(finish_counts),
        "finding_counts": dict(all_findings), "unknown_counts": unknowns,
        "known_generated_token_total": sum(known_generated),
        "generated_token_total_complete": len(known_generated) == len(results),
        "median_generated_tokens_known_records": median_or_none(known_generated),
        "median_suffix_characters_known_records": median_or_none([
            r["suffix_characters_after_first_closed_box"] for r in results
            if r["suffix_characters_after_first_closed_box"] is not None]),
        "notes": ["Characters are never presented as tokens.",
                  "A reached limit is not proof of the engine's stop reason.",
                  "No answer correctness, course compliance, or root cause is inferred."],
        "rows": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--eos-id", type=int, action="append", dest="eos_ids")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--max-total-tokens", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        report = audit_generation(load_jsonl(args.input), args.eos_ids, args.max_new_tokens, args.max_total_tokens)
        content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(content)
        else:
            print(content, end="")
        return 1 if report["status"] == "BEHAVIOR_FINDINGS" else 0
    except (InputError, OSError, UnicodeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "INPUT_ERROR", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
