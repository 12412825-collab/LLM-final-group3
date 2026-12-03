"""Revalidate source-certified RFT trajectories across distinct immutable rollout ledgers."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unicodedata

import sc_posttrain as native
import sc_train
from sta324.sc_arch_data import load_d0_dev
from sta324.sc_question_identity import canonical_question_id


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bound_path(root, value):
    path = (root / value).resolve(strict=True)
    require(path.is_relative_to(root.resolve()), "bundle input escapes the sprint directory")
    return path


def pinned(root, entry):
    path = bound_path(root, entry["path"])
    require(native.sha(path) == entry["sha256"], "a pinned RFT source receipt changed")
    return path


def normalized_question(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def review_shards(args):
    sprint = args.sprint.resolve()
    require(native.sha(args.bundle) == args.bundle_sha256, "R2 assembly manifest SHA-256 mismatch")
    plan = sc_train.read_object(args.bundle)
    require(plan["schema_version"] == 1 and plan["purpose"] == "R2_DUAL_TRAIN_ONLY"
            and plan["epochs"] in (1, 2), "unapproved R2 objective or exposure schedule")
    with pinned(sprint, plan["prior_crosswalk"]).open(encoding="utf-8-sig") as stream:
        crosswalk = json.load(stream)
    eligible_old = {row["canonical_question_id"]: set(row["historical_exact_approvals"])
                    for row in crosswalk if row["kept_as_prior_candidate_not_resampled"]}
    d0, _ = load_d0_dev(args.frozen_d0, args.course_approval)
    protected = {key: {row[key] for row in d0} for key in ("id", "source_doc_id", "cluster_id")}
    protected["question"] = {normalized_question(row["question"]) for row in d0}
    base_info = sc_train.verify_base(args.base, args.template, args.model_approval)
    parent = {"kind": "base", **base_info, "base_provenance": base_info}
    reviews = []
    decisions = []
    selected = []
    seen = set()
    for shard in plan["shards"]:
        prepared = bound_path(sprint, shard["prepared"])
        rollouts = bound_path(sprint, shard["rollouts"])
        ledger_sha = native.sha(rollouts / "rollouts.sqlite3")
        require(ledger_sha == shard["ledger_sha256"], "archived sampling evidence changed")
        local = SimpleNamespace(prepared=prepared, pool_manifest_sha256=shard["manifest_sha256"],
                                questions=shard["questions"], seed=shard["seed"], approval=args.course_approval,
                                rollouts=rollouts, reward_ledger=Path("in-memory-only"),
                                reward_version=shard["reward_version"],
                                independent_review=None, independent_proofs=None)
        for name in ("independent_review", "independent_proofs"):
            setattr(local, name, (str(pinned(sprint, shard[name])), shard[name]["sha256"]))
        rows, source = native.actual_pool(local)
        require(native.sha(pinned(sprint, shard["protection"])) == source["exclusion"]["protected_manifest_sha256"],
                "source protection receipt does not match the frozen shard")
        report, _, reward_rows = native.offline(local, rows, source, parent, args.base, args.template)
        require(report["ledger_sha256"] == ledger_sha and report["reward_version"] == shard["reward_version"],
                "offline reward replay used a different policy or database")
        accepted, internal = native.source_rationale_review(local, rows, {}, reward_rows=reward_rows)
        by_id = {row["id"]: row for row in rows}
        permit = set(shard["selected_exact_trace_ids"]) if "selected_exact_trace_ids" in shard else None
        used_here = []
        natural_traces = {(row["question_id"], row["completion_sha256"]): row for row in reward_rows
                          if row["generation_state"] == "complete" and row["finish_reason"] == "eos"}
        for verified in accepted:
            qid, completion_sha = verified["id"].rsplit(":", 1)
            original = by_id[qid]
            canonical = canonical_question_id(original)
            if shard["historical"] and completion_sha not in eligible_old.get(canonical, set()):
                continue
            if permit is not None and verified["id"] not in permit:
                continue
            match = natural_traces[(qid, completion_sha)]
            require(match["completion"] == verified["completion"], "approved trace bytes differ from natural generation")
            require(canonical not in seen, "R2 contains a repeated canonical question")
            for key, frozen_values in protected.items():
                value = normalized_question(original[key]) if key == "question" else original[key]
                require(value not in frozen_values, "selected R2 source overlaps frozen D0 dev")
            seen.add(canonical)
            selected.append((canonical, verified))
            used_here.append(verified["id"])
            decisions.append({"question_id": qid, "canonical_question_id": canonical,
                              "completion_sha256": completion_sha, "ledger_sha256": ledger_sha,
                              "source_manifest_sha256": shard["manifest_sha256"],
                              "reward_version": report["reward_version"], "natural_eos": True,
                              "source_doc_id": original["source_doc_id"], "cluster_id": original["cluster_id"],
                              "family": original.get("family", "unlabeled"),
                              "pool_kind": "historical_eligible" if shard["historical"] else "new_expansion",
                              "generated_tokens": match["completion_tokens"]})
        require(permit is None or permit == set(used_here), "a frozen R2 trace did not pass arithmetic review or privacy protection")
        reviews.append({"source": source, "audit": internal, "ledger_sha256": ledger_sha,
                        "reward_version": report["reward_version"], "candidate_traces_verified": len(accepted),
                        "trace_ids_retained_sha256": native.digest(used_here), "accepted_for_r2": len(used_here)})
    require(selected, "no verified naturally stopped source rationale is available for R2")
    ordered = [row for _, row in sorted(selected, key=lambda record: native.digest([42, record[0]]))]
    proof = {"selected": len(ordered), "epoch_plan": plan["epochs"], "source_shards": reviews,
             "training_examples_sha256": native.digest([row["id"] for row in ordered]),
             "decision_receipt_sha256": native.digest(decisions),
             "derivations_sha256": native.digest([shard["audit"]["derivations_sha256"] for shard in reviews]),
             "source_roles": dict(Counter(row["pool_kind"] for row in decisions)),
             "source_families": dict(Counter(row["family"] for row in decisions)),
             "unique_source_documents": len({row["source_doc_id"] for row in decisions}),
             "frozen_native_dev_sha256": native.sha(args.frozen_d0 / "dev.jsonl"),
             "prior_crosswalk_sha256": plan["prior_crosswalk"]["sha256"]}
    return ordered, decisions, proof, parent


def executable_plan(args, selected, proof):
    tokenizer, _ = native.local_tokenizer(args.base, args.template)
    encoded, _, excluded = native.source_rft_examples(selected, tokenizer, 2048)
    require(not excluded and len(encoded) == len(selected), "approved R2 traces must all fit and roundtrip")
    used = encoded * proof["epoch_plan"]
    proof = {**proof, "plan_scope": "R2_ORIGINAL_BASE_ONE_FACTOR_TRAINING", "learning_rate": 2e-5, "seed": 42,
             "batch_size": 1, "microbatches_per_optimizer_step": 4, "actual_admitted_exposures": len(used),
             "optimizer_steps": (len(used) + 3) // 4,
             "assistant_loss_tokens": sum(row.assistant_tokens for row in used),
             "termination_targets": native.rft_terminal_targets(used, tokenizer),
             "training_runner_sha256": native.sha(Path(native.__file__)),
             "supervision_runner_sha256": native.sha(Path(sc_train.__file__)),
             "bundle_runner_sha256": native.sha(Path(__file__)),
             "bundle_sha256": args.bundle_sha256}
    require(1 <= proof["optimizer_steps"] <= 128 and 1 <= proof["assistant_loss_tokens"] <= 32768,
            "R2 exposure exceeds the bounded optimizer or supervision budget")
    return proof


def main(args):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    selected, decisions, review, parent = review_shards(args)
    proof = executable_plan(args, selected, review)
    if args.phase == "plan":
        sc_train.write_object(args.plan, proof)
        print(json.dumps({key: proof[key] for key in
                          ("selected", "source_roles", "epoch_plan", "optimizer_steps", "assistant_loss_tokens")}))
        return 0
    require(sc_train.read_object(args.plan) == proof and not args.output.exists(),
            "R2 selection, mathematical proof, labels or batch plan changed after freeze")
    launch = SimpleNamespace(
        source="actual-learning", checkpoint_kind="base", rft_epochs=proof["epoch_plan"],
        rft_end_supervision="dual-stop", record_rft_adapters=True, max_updates=proof["optimizer_steps"],
        training_token_budget=proof["assistant_loss_tokens"], learning_rate=2e-5, seed=42, output=args.output,
    )

    def same_review(_args, _rows, _reviewable, *, evidence_path=None, reward_rows=()):
        if evidence_path is not None:
            with evidence_path.open("x", encoding="utf-8", newline="\n") as stream:
                for row in decisions:
                    stream.write(json.dumps(row, ensure_ascii=True) + "\n")
        return selected, {**review, "review_sha256": native.sha(evidence_path) if evidence_path else None}

    result = native.source_rft(launch, [], args.base, args.template, {}, (), review_provider=same_review)
    require(result["training"]["optimizer_steps"] == proof["optimizer_steps"]
            and result["training"]["assistant_loss_tokens"] == proof["assistant_loss_tokens"]
            and result["termination_targets"] == proof["termination_targets"],
            "real R2 optimizer schedule differs from the CPU plan")
    manifest = {"scope": "LOCAL_METRIC", "status": "PASS", "method": "rft", "mode": "pilot",
                "experiment_id": "SC-R2-dual", "run_id": args.output.name, "formal_evaluation": "NOT_RUN",
                "model": parent["base_provenance"], "checkpoint": parent, "learning_rate": 2e-5, "seed": 42,
                "data": {"archive_sha256": sc_train.read_object(args.course_approval)["archive_sha256"],
                         "scope": "COURSE_SOURCE_VERIFIED", "status": "DATA_PROVENANCE_VERIFIED",
                         "approval_sha256": native.sha(args.course_approval),
                         "source_kind": "actual-learning-rft-bundle", "prepared_manifest_sha256": args.bundle_sha256,
                         "bundle_shards": review["source_shards"], "frozen_native_dev_sha256": review["frozen_native_dev_sha256"]},
                "runner_sha256": native.sha(Path(native.__file__)), "bundle_runner_sha256": native.sha(Path(__file__)),
                "plan_sha256": native.sha(args.plan), **result}
    sc_train.write_object(args.output / "run_manifest.json", manifest)
    print(json.dumps({"status": "PASS", "optimizer_steps": proof["optimizer_steps"],
                      "run_manifest_sha256": native.sha(args.output / "run_manifest.json")}))
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "train"))
    for option in ("sprint", "bundle", "plan", "output", "course-approval", "model-approval", "base", "template", "frozen-d0"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--bundle-sha256", required=True)
    raise SystemExit(main(parser.parse_args()))
