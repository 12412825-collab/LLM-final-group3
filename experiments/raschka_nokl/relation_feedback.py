"""Summarize committed training groups from a single policy branch by math relation."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def summarize(rows):
    by_relation = defaultdict(list)
    previous = None
    for row in rows:
        step = row["actual_new_updates"]
        if step not in (0, 1) or row["policy_update_after"] != row["policy_update_before"] + step:
            raise ValueError("Invalid optimizer transition")
        if previous is not None and (
            row["run"] != previous["run"]
            or row["attempt"] != previous["attempt"] + 1
            or row["policy_update_before"] != previous["policy_update_after"]
        ):
            raise ValueError("Nonconsecutive records or mixed training branches")
        if any(t["reward"] not in (None, 0, 1) for t in row["rollouts"]):
            raise ValueError("Unsupported reward in committed group")
        by_relation[row["relation"]].append(row)
        previous = row
    summaries = {}
    for family, group in sorted(by_relation.items()):
        costs = sum(r["generated_tokens"] for r in group)
        updates = sum(r["actual_new_updates"] for r in group)
        terminals = [t for r in group for t in r["rollouts"]]
        counts = Counter(t["category"] for t in terminals)
        signals = Counter(r["signal_class"] for r in group)
        pos = sum(t["reward"] == 1 for t in terminals)
        zero = sum(t["reward"] == 0 for t in terminals)
        unknown = sum(t["reward"] is None for t in terminals)
        if sum(r["positive"] for r in group) != pos or sum(r["negative"] for r in group) != zero:
            raise ValueError(f"Reward counts disagree for {family}")
        if sum(t["completion_tokens"] for t in terminals) != costs:
            raise ValueError(f"Completion token counts disagree for {family}")
        times = [r["elapsed_group_seconds"] for r in group]
        seconds = sum(times) if all(t is not None for t in times) else None
        summaries[family] = dict(
            attempts=len(group), canonical_questions=len({r["canonical_question_id"] for r in group}),
            sources=len({r.get("original_archive_id") or r["source_id"] for r in group}),
            positive=pos, zero=zero, unknown=unknown, truncated=sum(r["truncated"] for r in group),
            complete_mixed=signals["complete_mixed"], partial_mixed=signals["partial_mixed"],
            effective_updates=updates, generated_tokens=costs,
            generated_tokens_per_update=costs / updates if updates else None,
            measured_group_seconds=seconds,
            group_seconds_per_update=seconds / updates if seconds is not None and updates else None,
            reward_categories=dict(sorted(counts.items())), group_outcomes=dict(sorted(signals.items())),
        )
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    content = args.groups.read_bytes()
    rows = [json.loads(line) for line in content.splitlines()]
    names = {row["run"] for row in rows}
    keys = [row["group_key"] for row in rows]
    if len(names) != 1 or len(keys) != len(set(keys)) or any(row["split"] != "train" for row in rows):
        raise ValueError("Expected distinct committed training groups from one run")
    result = dict(run=names.pop(), input_sha256=hashlib.sha256(content).hexdigest(),
                  initial_updates=rows[0]["policy_update_before"], final_updates=rows[-1]["policy_update_after"],
                  by_relation=summarize(rows))
    with args.out.open("x", encoding="utf-8") as target:
        json.dump(result, target, indent=2, allow_nan=False)
        target.write("\n")


if __name__ == "__main__":
    main()
