"""Compare two Mao V4 K10/greedy evaluations using the H1 frozen training horizon."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from runpy import run_path
import sys


UNRESOLVED_FAMILIES = {"", "ordinary_math", "unclassified"}


def read_json(path):
    return json.loads(path.read_bytes())


def training_context(release, sft, freeze_outer, sealed_records):
    manifest = read_json(release / "release.json")
    if manifest["scope"] != "train_only" or manifest["protected_overlap"] != 0:
        raise ValueError("The frozen training release does not certify protected-source isolation")
    approved = sealed_records(release, "approved.jsonl", manifest["files"]["approved.jsonl"])
    order = sealed_records(release, "rl_order.jsonl", manifest["files"]["rl_order.jsonl"])
    roster = {row["id"]: row for row in approved}
    if len(roster) != len(approved) or any(not row["approved"] or row["split"] != "train" for row in approved):
        raise ValueError("The training inventory contains duplicate or ineligible questions")
    prefix = [row for row in order if row["outer"] <= freeze_outer]
    if [row["outer"] for row in prefix] != list(range(1, freeze_outer + 1)):
        raise ValueError("The frozen training order does not cover the requested horizon")
    if any(len(set(row["slot_ids"])) != manifest["batch_size"] for row in prefix):
        raise ValueError("The frozen training order contains an invalid batch")
    rl = [roster[slot] for outer in prefix for slot in outer["slot_ids"]]
    sft_manifest = read_json(sft / "data-manifest.json")
    sft_rows = sealed_records(sft, "supervised.jsonl", sft_manifest["files"]["supervised.jsonl"])
    if any(row["split"] != "train" for row in sft_rows):
        raise ValueError("The SFT exposure includes rows outside the training split")
    sources = {row["source_id"] for row in rl} | {row["source"] for row in sft_rows}
    relations = {row["family"] for row in rl} | {row["relation"] for row in sft_rows}
    return sources, relations


def provenance(ident, training_sources, relations):
    source, _, _, family, _, _ = ident
    if source in training_sources:
        return "seen_source"
    if family in UNRESOLVED_FAMILIES:
        return "unseen_source_unresolved_relation"
    if family in relations:
        return "unseen_source_same_relation"
    return "unseen_source_unseen_relation_label"


def checkpoint_receipt(directory, sha):
    receipt = read_json(directory / "receipt.json")
    sampled = read_json(directory / "k10.json")
    if sha(directory / "k10.private.jsonl") != sampled["data_sha256"]:
        raise ValueError("The evaluation K10 output differs from its receipt")
    return receipt, sampled


def pass_metrics(probes, passk):
    groups = defaultdict(list)
    for row in probes.values():
        groups["all"].append(row)
        groups[row["role"]].append(row)
    return {role: {
        label: {str(k): sum(passk(row[field], 10, k) for row in group) / len(group) for k in (1, 3, 5, 10)}
        for label, field in (("course", "course_hits"), ("strict", "strict_hits"))
    } for role, group in sorted(groups.items())}


def greedy_refusals(before, after):
    counts = defaultdict(lambda: dict(answerable=0, parent=0, candidate=0, gained=0, lost=0))
    for ident, parent in before.items():
        role = parent["role"]
        if role == "under":
            continue
        old, new = parent["explicit_none"], after[ident]["explicit_none"]
        for label in ("all", role):
            stat = counts[label]
            stat["answerable"] += 1
            stat["parent"] += old
            stat["candidate"] += new
            stat["gained"] += new and not old
            stat["lost"] += old and not new
    return dict(counts)


def report_pair(before, after, paired, passk):
    groups = defaultdict(dict)
    for ident, row in before.items():
        groups["all"][ident] = row
        groups[row["provenance"]][ident] = row
    return {
        stratum: dict(
            independent_sources=len({row["identity"][0] for row in base.values()}),
            counts=paired(base, {ident: after[ident] for ident in base}),
            greedy_false_refusals=greedy_refusals(base, after),
            sampled_pass_at_k=dict(parent=pass_metrics(base, passk),
                                   candidate=pass_metrics({ident: after[ident] for ident in base}, passk)),
        )
        for stratum, base in sorted(groups.items())
    }


def main(args):
    sys.path[:0] = [str(args.campaign), str(args.k10_module)]
    from epoch_evidence import paired, probes, sha
    from k10 import passk
    from mixed_reward import assess as historical_assess
    from source_evidence import sealed_records
    from summarize_development import rows
    from transformers import AutoTokenizer

    parent, parent_k10 = checkpoint_receipt(args.parent, sha)
    candidate, candidate_k10 = checkpoint_receipt(args.candidate, sha)
    for key in ("probe_sha256", "scorer_sha256", "template_sha256", "vllm"):
        if parent[key] != candidate[key]:
            raise ValueError(f"Matched evaluations must use the same {key}")
    if parent["scorer_sha256"] != sha(args.scorer):
        raise ValueError("The course scorer differs from the evaluation receipts")
    if parent["template_sha256"] != sha(args.tokenizer / "chat_template.jinja"):
        raise ValueError("The course template differs from the evaluation receipts")
    if not 0 < int(parent["stage"]) <= int(candidate["stage"]) <= args.freeze_outer:
        raise ValueError("The comparison baseline cannot follow the candidate or the frozen horizon")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    scorer = run_path(str(args.scorer))
    before, after = [probes(path, tokenizer, historical_assess, scorer) for path in (args.parent, args.candidate)]
    if not before or set(before) != set(after):
        raise ValueError("Matched evaluations must have the same complete development question set")
    training_sources, relations = training_context(args.release, args.sft, args.freeze_outer, sealed_records)
    for ident, row in before.items():
        if row["identity"] != after[ident]["identity"]:
            raise ValueError("Matched evaluations must have the same development identities")
        row["provenance"] = provenance(row["identity"], training_sources, relations)
        if row["provenance"] == "seen_source":
            raise ValueError("A development source matches the frozen training roster")

    def aggregate_cost(raw, sampled):
        return dict(sampled_tokens=sampled["generated_tokens"],
                    greedy_tokens=sum(row["generated_tokens"] for row in rows(raw / "greedy.private.jsonl")))

    def summarize_seen(sampled):
        return [entry for entry in sampled["scores"] if entry["seen_sft"]]

    report = dict(
        parent_stage=parent["stage"], candidate_stage=candidate["stage"],
        parent_model_sha256=parent["model_sha256"], candidate_model_sha256=candidate["model_sha256"],
        provenance_frozen_through_outer=args.freeze_outer, probe_sha256=parent["probe_sha256"],
        scorer_sha256=parent["scorer_sha256"], template_sha256=parent["template_sha256"], vllm=parent["vllm"],
        development=report_pair(before, after, paired, passk),
        training_seen_sampled=dict(parent=summarize_seen(parent_k10), candidate=summarize_seen(candidate_k10)),
        generated_tokens=dict(parent=aggregate_cost(args.parent, parent_k10),
                              candidate=aggregate_cost(args.candidate, candidate_k10)),
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("parent", "candidate", "campaign", "k10-module", "release", "sft", "scorer", "tokenizer"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--freeze-outer", type=int, default=32)
    main(parser.parse_args())
