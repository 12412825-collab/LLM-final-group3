"""Freeze the H2 three-temperature expansion from the pinned training roster."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re

from h2_sample import DRAWS, SEED, digest, panel_row, read_json, rows, seeded, write_json


TEMPERATURES = (0.7, 0.9, 1.1)
TRAVEL_COUNT = 8
NONTRAVEL_COUNT = 12
SEEN_FAMILIES = ("equal_distance_roundtrip_speed", "blend_dilution_and_fresh_ratio",
                 "pooled_markup_after_two_discounts", "single_variable_equation")
MATCH_QUOTAS = {"travel": 3, "mixture": 2, "discount": 1}
DIFFICULTY_BINS = {"0", "1-3", "4-7", "8-9", "10"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def choose(approved, prior_archives, difficulty):
    eligible = sorted((row for row in approved if row["archive_id"] not in prior_archives),
                      key=lambda row: seeded(row["id"]))
    under = [row for row in eligible if row["role"] == "under"]
    fresh = [row for row in under if not row["seen_sft_source"]]
    nontravel = [row for row in fresh if row["family"] != "travel"]
    travel = [row for row in fresh if row["family"] == "travel"]
    require(len(nontravel) == NONTRAVEL_COUNT and len(travel) >= TRAVEL_COUNT,
            "The frozen release no longer supports eight travel and all twelve other fresh questions")
    selected = nontravel + travel[:TRAVEL_COUNT]
    seen_archives = {row["archive_id"] for row in selected}
    require(len(seen_archives) == len(selected), "Fresh questions must use distinct archives")

    panel = [dict(panel_row(row, difficulty), expansion_stratum="sft_unseen_under") for row in selected]
    for family in SEEN_FAMILIES:
        control = next((row for row in under if row["seen_sft"] and row["family"] == family
                        and row["archive_id"] not in seen_archives), None)
        require(control is not None, f"No distinct SFT-seen under control for {family}")
        seen_archives.add(control["archive_id"])
        panel.append(dict(panel_row(control, difficulty), expansion_stratum="sft_seen_under_control"))

    numeric_by_archive = defaultdict(list)
    for row in eligible:
        if row["role"] == "answerable":
            numeric_by_archive[row["archive_id"]].append(row)
    for family, quota in MATCH_QUOTAS.items():
        pairs = []
        for target in selected:
            if target["family"] == family:
                numeric = next((row for row in numeric_by_archive[target["archive_id"]]
                                if row["family"] == family), None)
                if numeric is not None:
                    pairs.append((target, numeric))
        require(bool(pairs), f"No matched numeric control for {family}")
        for target, numeric in pairs[:quota]:
            panel.append(dict(panel_row(numeric, difficulty), expansion_stratum="same_archive_numeric_control",
                              paired_under_question_id=target["id"]))

    matched = len(panel) - len(selected) - len(SEEN_FAMILIES)
    require(4 <= matched <= 6 and len({row["question_id"] for row in panel}) == len(panel),
            "Matched numeric controls must contain four to six distinct approved questions")
    return sorted(panel, key=lambda row: seeded(row["question_id"]))


def freeze(args):
    manifest_path = args.release / "release.json"
    approved_path = args.release / "approved.jsonl"
    release_sha = digest(manifest_path)
    require(release_sha == args.release_sha, "The selected training release identity differs")
    manifest = read_json(manifest_path)
    require(manifest["scope"] == "train_only" and manifest["protected_overlap"] == 0,
            "The release does not certify protected-source isolation")
    approved_sha = digest(approved_path)
    require(approved_sha == manifest["files"]["approved.jsonl"], "The approved roster differs from the frozen release")
    approved = rows(approved_path)
    roster = {row["id"]: row for row in approved}
    require(len(roster) == len(approved) == manifest["questions"] and all(
        row["split"] == "train" and row["approved"] is True and row["role"] in {"under", "answerable"}
        and type(row["seen_sft"]) is bool and type(row["seen_sft_source"]) is bool
        and (not row["seen_sft"] or row["seen_sft_source"]) for row in approved
    ), "The approved roster has invalid training identities or exposure labels")

    previous = args.prior_travel_panel
    previous_sha = digest(previous)
    previous_contract = read_json(previous.parent / "contract.json")
    require(previous_contract["panel_scope"] == "unseen_sft_travel_supplement"
            and previous_contract["panel_sha256"] == previous_sha
            and previous_contract["release_sha256"] == release_sha
            and previous_contract["approved_sha256"] == approved_sha,
            "The prior travel panel is outside the frozen training release")
    require(re.fullmatch(r"[0-9a-f]{64}", args.checkpoint_sha) is not None
            and previous_contract["checkpoint_sha256"] == args.checkpoint_sha,
            "The expansion must use the same frozen BF16 parent as the travel panel")
    prior = [roster[row["question_id"]] for row in rows(previous)]
    archives = {row["archive_id"] for row in prior}
    require(len(prior) == len(archives) == 4 and all(row["family"] == "travel"
            and row["role"] == "under" and not row["seen_sft_source"] for row in prior),
            "The prior four travel archives do not match the certified training roster")
    difficulty = read_json(args.difficulty) if args.difficulty else {}
    require(all(ident in roster and label in DIFFICULTY_BINS for ident, label in difficulty.items()),
            "Difficulty labels must bind certified training prompts and measured K10 bins")

    panel = choose(approved, archives, difficulty)
    args.output.mkdir(mode=0o700)
    panel_path = args.output / "panel.private.jsonl"
    with panel_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in panel:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    families = defaultdict(Counter)
    for row in panel:
        families[row["expansion_stratum"]][row["family"]] += 1
    write_json(args.output / "contract.json", dict(
        panel_scope="h2_sft_unseen_expansion", panel_sha256=digest(panel_path), release_sha256=release_sha,
        approved_sha256=approved_sha, checkpoint_sha256=args.checkpoint_sha, prior_travel_panel_sha256=previous_sha,
        prior_travel_excluded_archives=len(archives), questions=dict(Counter(row["role"] for row in panel)),
        by_expansion_stratum_and_actual_family=families,
        unseen_sft_source_counts=dict(Counter(row["role"] for row in panel if not row["seen_sft_source"])),
        difficulty=dict(Counter(row["difficulty"] for row in panel)),
        difficulty_sha256=digest(args.difficulty) if args.difficulty else None,
        prompt_limit=manifest["prompt_limit"], temperatures=TEMPERATURES, draws=DRAWS, top_p=1.0, top_k=-1, seed=SEED,
    ))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "prior-travel-panel", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("release-sha", "checkpoint-sha"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--difficulty", type=Path)
    freeze(parser.parse_args())
