"""Reduce fixed-parent Mao V4 diagnostic completions without model inference.

Samples are JSONL with temperature, zero-based draw_index (0–15), question_id,
source_id, family, role (numeric | witnessed_none), token_ids (generated IDs only),
and checkpoint_sha256 (a fixed parent fingerprint). Flatten campaign_reward.assess
fields into each row. A panel JSONL can also declare those four identity fields
for questions with no logged draws. The optional private-source JSONL has one
row per frozen question and temperature, with K16 outcomes when complete.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import re


TEMPERATURES = (0.5, 0.7, 0.9, 1.1)
GROUP_SIZES = (4, 8, 10, 16)
DRAW_COUNT = 16
IDENTITY_FIELDS = ("question_id", "source_id", "family", "role")
BOOL_FIELDS = ("v4_known", "v4_output_truncated", "v4_course_correct", "v4_course_none", "v4_course_extracted")
SIGN_FIELDS = ("v4_semantic_sign", "v4_strict_semantic_sign")
PARENT_RL_EXPOSURES = {"parent_rl_seen_prompt", "parent_rl_seen_archive_new_prompt", "parent_rl_unseen_archive"}


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path.name}:{line_number}") from exc


def identity(row):
    fields = tuple(row.get(key) for key in IDENTITY_FIELDS)
    if any(not isinstance(field, str) or not field.strip() for field in fields):
        raise ValueError("Every question must have a question ID, source ID, family and role")
    if fields[3] not in ("numeric", "witnessed_none"):
        raise ValueError("The question role must be numeric or witnessed_none")
    if "seen_sft" not in row and "seen_sft_source" not in row:
        return (*fields, "sft_provenance_unmeasured")
    seen_prompt, seen_source = row.get("seen_sft"), row.get("seen_sft_source")
    if type(seen_prompt) is not bool or type(seen_source) is not bool or (seen_prompt and not seen_source):
        raise ValueError("Inconsistent SFT exposure metadata")
    if seen_prompt:
        return (*fields, "sft_seen_prompt")
    return (*fields, "sft_seen_source_new_prompt" if seen_source else "sft_unseen_source")


def load_samples(samples_path, panel_path, temperatures=TEMPERATURES):
    panel = {}
    if panel_path is not None:
        for row in records(panel_path):
            question_id, *metadata = identity(row)
            if question_id in panel:
                raise ValueError("Duplicate question in the frozen panel")
            panel[question_id] = metadata

    fingerprints = set()
    groups = defaultdict(dict)
    for row in records(samples_path):
        question_id, *metadata = identity(row)
        if panel_path is not None and question_id not in panel:
            raise ValueError("A sample identifies a question outside the frozen panel")
        if panel.setdefault(question_id, metadata) != metadata:
            raise ValueError("Question source, family or role changed within the sample records")
        temperature, draw = row.get("temperature"), row.get("draw_index")
        if temperature not in temperatures or type(draw) is not int or not 0 <= draw < DRAW_COUNT:
            raise ValueError("Invalid temperature or draw index")
        parent = row.get("checkpoint_sha256")
        if not isinstance(parent, str) or re.fullmatch("[0-9a-fA-F]{64}", parent) is None:
            raise ValueError("Each draw must record the fixed parent checkpoint SHA-256")
        fingerprints.add(parent.lower())
        if any(type(row.get(field)) is not bool for field in BOOL_FIELDS):
            raise ValueError("A draw is missing a Boolean frozen score field")
        if any(type(row.get(field)) is not int or row[field] not in (-1, 0, 1) for field in SIGN_FIELDS):
            raise ValueError("A draw is missing a valid frozen semantic sign")
        label, tokens, length = row.get("v4_label"), row.get("token_ids"), row.get("v4_generated_tokens")
        if not isinstance(label, str) or row["v4_known"] != (label != "unknown"):
            raise ValueError("A draw has an invalid frozen reward label")
        if not row["v4_known"] and any(row[field] for field in SIGN_FIELDS):
            raise ValueError("An UNKNOWN draw cannot provide a verified semantic sign")
        if not isinstance(tokens, list) or type(length) is not int or len(tokens) != length:
            raise ValueError("Generated token IDs must match the observed rollout length")
        if any(type(token) is not int or token < 0 for token in tokens):
            raise ValueError("Generated token IDs must be nonnegative integers")
        group = groups[temperature, question_id]
        if draw in group:
            raise ValueError("Duplicate draw for one question and temperature")
        group[draw] = row
    if len(fingerprints) != 1:
        raise ValueError("All sample rows must identify one fixed parent checkpoint")
    return panel, groups, fingerprints.pop()


def load_parent_exposure(sidecar_path, panel_path, panel, parent):
    sidecar = json.loads(sidecar_path.read_bytes())
    with panel_path.open("rb") as stream:
        panel_sha = file_digest(stream, "sha256").hexdigest()
    if (sidecar.get("schema_version") != 1 or sidecar.get("parent_outer") != 16
            or sidecar.get("panel_sha256") != panel_sha or sidecar.get("checkpoint_sha256") != parent):
        raise ValueError("Parent RL exposure must bind the same frozen panel and step-16 checkpoint")
    exposure = sidecar.get("questions")
    if not isinstance(exposure, dict) or exposure.keys() != panel.keys() or any(
            not isinstance(label, str) or label not in PARENT_RL_EXPOSURES for label in exposure.values()):
        raise ValueError("Parent RL exposure must supply one valid label per frozen question")
    return exposure


def without_category(n, category_count, k):
    return math.comb(n - category_count, k) / math.comb(n, k)


def group_statistics(rows, k, role):
    n = len(rows)
    online = Counter(row["v4_semantic_sign"] for row in rows)
    strict = Counter(row["v4_strict_semantic_sign"] for row in rows)
    course_hits = sum(row["v4_course_correct"] for row in rows)
    lengths = sum(row["v4_generated_tokens"] for row in rows)
    multiplicities = Counter(tuple(row["token_ids"]) for row in rows)

    counts = {
        "reliable_positives": online[1],
        "strict_reliable_positives": strict[1],
        "unknown": sum(not row["v4_known"] for row in rows),
        "truncated": sum(row["v4_output_truncated"] for row in rows),
        "course_extraction_failure": sum(not row["v4_course_extracted"] for row in rows),
        "expected_generated_tokens": lengths,
    }
    if role == "numeric":
        counts["course_false_refusals"] = sum(row["v4_course_none"] for row in rows)
        counts["reward_false_refusals"] = sum(row["v4_label"] == "false_refusal" for row in rows)
    estimates = Counter({metric: count * k / n for metric, count in counts.items()})
    estimates["duplicates"] = max(
        0.0, k - math.fsum(1 - without_category(n, count, k) for count in multiplicities.values())
    )
    for criterion, signs in (("online", online), ("strict", strict)):
        p_no_pos = without_category(n, signs[1], k)
        p_no_neg = without_category(n, signs[-1], k)
        p_neither = without_category(n, signs[1] + signs[-1], k)
        mixed = 1 - p_no_pos - p_no_neg + p_neither
        estimates[f"{criterion}_mixed"] = min(1.0, max(0.0, mixed)) if signs[1] and signs[-1] else 0.0
        estimates[f"{criterion}_pass"] = 1 - p_no_pos
    estimates["course_pass"] = 1 - without_category(n, course_hits, k)
    strict_hits = strict[1]
    estimates["strict_repeat"] = (
        max(0.0, 1 - without_category(n, strict_hits, k)
            - strict_hits * math.comb(n - strict_hits, k - 1) / math.comb(n, k))
        if strict_hits >= 2 else 0.0
    )
    return estimates


def summarize(questions, panel, groups, temperature, k):
    counts = Counter()
    sources = set()
    mixed_sources = set()
    mixed_families = set()
    repeat_sources = set()
    numeric_questions = 0
    for question in questions:
        source, family, role, _ = panel[question]
        sources.add(source)
        numeric_questions += role == "numeric"
        estimate = group_statistics(groups[temperature, question].values(), k, role)
        counts.update(estimate)
        if estimate["online_mixed"] > 0:
            mixed_sources.add(source)
            mixed_families.add(family)
        if estimate["strict_repeat"] > 0:
            repeat_sources.add(source)

    def rate(total, denominator):
        return total / denominator if denominator else None

    n = len(questions)
    sampled_slots = k * n
    tokens = counts["expected_generated_tokens"]
    return {
        "prompts": n,
        "numeric_prompts": numeric_questions,
        "unique_sources": len(sources),
        "sources_with_possible_online_mixed_group": len(mixed_sources),
        "families_with_possible_online_mixed_group": len(mixed_families),
        "estimated_generated_tokens": tokens,
        "estimated_online_mixed_groups": counts["online_mixed"],
        "estimated_online_mixed_fraction": rate(counts["online_mixed"], n),
        "estimated_online_mixed_groups_per_10000_tokens": rate(counts["online_mixed"] * 10000, tokens),
        "estimated_strict_mixed_groups": counts["strict_mixed"],
        "estimated_strict_mixed_fraction": rate(counts["strict_mixed"], n),
        "estimated_strict_mixed_groups_per_10000_tokens": rate(counts["strict_mixed"] * 10000, tokens),
        "estimated_course_pass_at_k": rate(counts["course_pass"], n),
        "estimated_online_pass_at_k": rate(counts["online_pass"], n),
        "estimated_strict_pass_at_k": rate(counts["strict_pass"], n),
        "sources_with_possible_strict_repeat": len(repeat_sources),
        "estimated_strict_repeat_prompts": counts["strict_repeat"],
        "estimated_strict_repeat_fraction": rate(counts["strict_repeat"], n),
        "estimated_reliable_positive_rate": rate(counts["reliable_positives"], sampled_slots),
        "estimated_strict_reliable_positive_rate": rate(counts["strict_reliable_positives"], sampled_slots),
        "estimated_unknown_rate": rate(counts["unknown"], sampled_slots),
        "estimated_truncation_rate": rate(counts["truncated"], sampled_slots),
        "estimated_course_extraction_failure_rate": rate(counts["course_extraction_failure"], sampled_slots),
        "estimated_exact_duplicate_rate": rate(counts["duplicates"], sampled_slots),
        "estimated_course_false_refusal_rate": rate(counts["course_false_refusals"], k * numeric_questions),
        "estimated_reward_false_refusal_rate": rate(counts["reward_false_refusals"], k * numeric_questions),
    }


def matched_complete_questions(panel, groups, temperatures):
    return {question for question in panel
            if all(len(groups.get((temp, question), ())) == DRAW_COUNT for temp in temperatures)}


def private_source_rows(panel, groups, temperatures, parent_exposure):
    matched = matched_complete_questions(panel, groups, temperatures)
    for question, (source, family, role, sft_exposure) in panel.items():
        for temperature in temperatures:
            draws = groups.get((temperature, question), {}).values()
            complete = len(draws) == DRAW_COUNT
            result = dict(
                question_id=question, source_id=source, family=family, role=role,
                sft_exposure=sft_exposure, parent_rl_exposure=parent_exposure[question] if parent_exposure else None,
                temperature=temperature, observed_draws=len(draws), complete_k16=complete,
                all_temperatures_matched_k16=question in matched,
                observed_generated_tokens=sum(draw["v4_generated_tokens"] for draw in draws),
            )
            if complete:
                online = Counter(draw["v4_semantic_sign"] for draw in draws)
                strict = Counter(draw["v4_strict_semantic_sign"] for draw in draws)
                strict_outputs = {tuple(draw["token_ids"]) for draw in draws if draw["v4_strict_semantic_sign"] == 1}
                result["k16"] = dict(
                    online_positives=online[1], strict_positives=strict[1], strict_repeat=strict[1] >= 2,
                    distinct_strict_positive_outputs=len(strict_outputs),
                    online_mixed=online[1] > 0 and online[-1] > 0,
                    strict_mixed=strict[1] > 0 and strict[-1] > 0,
                )
            else:
                result["k16"] = None
            yield result


def build_report(panel, groups, parent, parent_exposure=None, *, temperatures=TEMPERATURES, group_sizes=GROUP_SIZES):
    available = {
        temp: {k: {q for q in panel if len(groups.get((temp, q), ())) >= k} for k in group_sizes}
        for temp in temperatures
    }
    matched = {k: set.intersection(*(available[temp][k] for temp in temperatures)) for k in group_sizes}
    complete = matched_complete_questions(panel, groups, temperatures)
    role_groups = defaultdict(set)
    family_groups = defaultdict(set)
    role_family_groups = defaultdict(set)
    exposure_groups = defaultdict(set)
    parent_groups = defaultdict(set)
    for question, (_, family, role, exposure) in panel.items():
        role_groups[role].add(question)
        family_groups[family].add(question)
        role_family_groups[f"{role}/{family}"].add(question)
        exposure_groups[f"{role}/{exposure}"].add(question)
        if parent_exposure is not None:
            parent_groups[f"{role}/{exposure}/{parent_exposure[question]}"].add(question)

    results = {}
    for temp in temperatures:
        observed = [draws for (temperature, _), draws in groups.items() if temperature == temp]
        reduced = {}
        for k in group_sizes:
            matched_questions = matched[k]
            eligible = available[temp][k]
            reduced[str(k)] = {
                "temperature_eligible_prompts": len(eligible),
                "temperature_missing_prompts": len(panel) - len(eligible),
                "all_temperatures_matched_prompts": len(matched_questions),
                "all_temperatures_missing_prompts": len(panel) - len(matched_questions),
                "matched_overall": summarize(sorted(matched_questions), panel, groups, temp, k),
                "matched_by_role": {
                    label: summarize(sorted(questions & matched_questions), panel, groups, temp, k)
                    for label, questions in sorted(role_groups.items())
                },
                "matched_by_family": {
                    label: summarize(sorted(questions & matched_questions), panel, groups, temp, k)
                    for label, questions in sorted(family_groups.items())
                },
                "matched_by_role_and_family": {
                    label: summarize(sorted(questions & complete), panel, groups, temp, k)
                    for label, questions in sorted(role_family_groups.items())
                },
                "matched_by_role_and_sft_exposure": {
                    label: summarize(sorted(questions & complete), panel, groups, temp, k)
                    for label, questions in sorted(exposure_groups.items())
                },
            }
            if eligible != matched_questions:
                reduced[str(k)]["available_at_this_temperature"] = summarize(
                    sorted(eligible), panel, groups, temp, k
                )
            if parent_exposure is not None:
                reduced[str(k)]["matched_by_role_sft_and_parent_rl"] = {
                    label: summarize(sorted(questions & complete), panel, groups, temp, k)
                    for label, questions in sorted(parent_groups.items())
                }
        results[str(temp)] = {
            "actual_completion_count": sum(len(draws) for draws in observed),
            "actual_generated_tokens": sum(
                draw["v4_generated_tokens"] for draws in observed for draw in draws.values()
            ),
            "observed_draws_per_prompt": dict(sorted(Counter(
                len(groups.get((temp, question), ())) for question in panel
            ).items())),
            "group_sizes": reduced,
        }
    report = {
        "schema_version": 1,
        "checkpoint_sha256": parent,
        "panel_prompts": len(panel),
        "panel_role_counts": {role: len(questions) for role, questions in sorted(role_groups.items())},
        "panel_role_and_sft_exposure_counts": {label: len(questions) for label, questions in sorted(exposure_groups.items())},
        "panel_has_complete_16_draws_for_all_temperatures": len(complete) == len(panel),
        "total_observed_generated_tokens": sum(report["actual_generated_tokens"] for report in results.values()),
        "temperatures": results,
    }
    if parent_exposure is not None:
        report["panel_role_sft_and_parent_rl_counts"] = {
            label: len(questions) for label, questions in sorted(parent_groups.items())
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, type=Path, help="private scored draws JSONL")
    parser.add_argument("--panel", type=Path, help="optional frozen prompt identities JSONL")
    parser.add_argument("--parent-exposure", type=Path, help="optional private step-16 RL exposure sidecar")
    parser.add_argument("--temperatures", type=float, nargs="+", choices=TEMPERATURES, default=TEMPERATURES)
    parser.add_argument("--group-sizes", type=int, nargs="+", choices=GROUP_SIZES, default=GROUP_SIZES)
    parser.add_argument("--private-source-output", type=Path, help="private JSONL by frozen question and temperature")
    parser.add_argument("--output", required=True, type=Path, help="aggregate diagnostic JSON output")
    args = parser.parse_args()
    if (args.parent_exposure or args.private_source_output) and args.panel is None:
        parser.error("Parent RL exposure and private source outputs require the corresponding frozen panel")
    if len(set(args.temperatures)) != len(args.temperatures) or len(set(args.group_sizes)) != len(args.group_sizes):
        parser.error("Temperatures and group sizes cannot contain duplicates")
    inputs = {path.resolve() for path in (args.samples, args.panel, args.parent_exposure) if path is not None}
    outputs = [path.resolve() for path in (args.output, args.private_source_output) if path is not None]
    if len(set(outputs)) != len(outputs) or inputs.intersection(outputs):
        parser.error("Outputs must differ from each other and from the inputs")
    if any(path.exists() for path in outputs):
        parser.error("Output files must be new")
    try:
        panel, groups, parent = load_samples(args.samples, args.panel, args.temperatures)
        exposure = load_parent_exposure(args.parent_exposure, args.panel, panel, parent) if args.parent_exposure else None
        report = build_report(panel, groups, parent, exposure, temperatures=args.temperatures, group_sizes=args.group_sizes)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    if args.private_source_output:
        with open(args.private_source_output, "x", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
            for record in private_source_rows(panel, groups, args.temperatures, exposure):
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
