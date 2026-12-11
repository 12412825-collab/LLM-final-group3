"""Audit a sealed Mao V4 checkpoint and replay its frozen prompt indices on CPU."""

import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def json_digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def verify_files(directory, files):
    verified = {}
    for name, expected in files.items():
        path = directory / name
        require(path.is_file(), f"Missing sealed file {name}")
        actual = digest(path)
        require(actual == expected, f"Sealed file digest differs for {name}")
        verified[name] = dict(sha256=actual, bytes=path.stat().st_size)
    return verified


def json_value(value):
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def inspect_extra(path, torch, start):
    extra = torch.load(path, map_location="cpu", weights_only=False)
    scheduler = extra["lr_scheduler"]
    rng_fields = extra["rng"]
    require(isinstance(scheduler, dict) and isinstance(rng_fields, dict), "Native scheduler or RNG is missing")
    require(set(rng_fields) == {"cpu", "numpy", "random", "cuda"}
            and all(value is not None for value in rng_fields.values()), "Native RNG contains missing state")
    require(scheduler["last_epoch"] == start and scheduler["_step_count"] == start + 1,
            "Native scheduler is not at the sealed outer step")
    require(scheduler["base_lrs"] == scheduler["_last_lr"] == [1e-6],
            "Native scheduler does not carry the expected constant LR")
    return dict(scheduler=json_value(scheduler),
                rng={name: json_digest(json_value(value)) for name, value in sorted(rng_fields.items())})


def verify_order(release, checkpoint_state, start, through, width, batches):
    from pyarrow.parquet import read_table
    from torch.utils.data import SequentialSampler
    from torchdata.stateful_dataloader import StatefulDataLoader

    plan = read_jsonl(release / "rl_order.jsonl")
    roster = read_table(release / "train.parquet", columns=["extra_info"])["extra_info"].to_pylist()
    require(len(plan) >= through and len(plan) % batches == 0
            and [row["outer"] for row in plan] == list(range(1, len(plan) + 1)),
            "Frozen batch numbers differ from the checkpoint contract")
    require(len(roster) == len(plan) * width, "Parquet and frozen batch dimensions differ")
    slot_base = roster[0]["v4_slot"]
    require(slot_base in (0, 1), "Unexpected native zero- or one-based slot")
    for row in plan:
        step = row["outer"]
        expected = row["slot_ids"]
        records = roster[(step - 1) * width:step * width]
        require(len(expected) == width and len(set(expected)) == width, f"Invalid frozen slots at outer {step}")
        require(all(r["v4_outer"] == step and r["v4_slot"] == index
                    for index, r in enumerate(records, start=slot_base)),
                f"Parquet metadata has unexpected positions at outer {step}")
        require([r["v4_id"] for r in records] == expected, f"Parquet and plan IDs differ at outer {step}")

    # The loader state concerns sampler indices. No prompt tensors or tokenizer are needed.
    dataset = list(range(len(roster)))
    loader = StatefulDataLoader(dataset, batch_size=width, sampler=SequentialSampler(dataset),
                                drop_last=True, num_workers=0)
    loader.load_state_dict(checkpoint_state)
    running = iter(loader)
    resumed = []
    for step in range(start + 1, through + 1):
        indices = next(running).tolist()
        expected = list(range((step - 1) * width, step * width))
        require(indices == expected, f"Restored loader index sequence differs at outer {step}")
        ids = [roster[index]["v4_id"] for index in indices]
        require(ids == plan[step - 1]["slot_ids"], f"Restored loader question sequence differs at outer {step}")
        resumed.append(dict(outer=step, slots=len(ids), under_slots=plan[step - 1]["under_slots"],
                            order_sha256=json_digest(ids)))
    return dict(full_epoch_outer_batches=batches, dataset_outer_batches=len(plan), prompts_per_outer=width,
                first_outer=start + 1, last_outer=through, resumed_batches=resumed)


def summarize_history(path, order, temperature):
    historical = read_jsonl(path)
    relevant = [row for row in historical if order["first_outer"] <= row["outer"] <= order["last_outer"]]
    fields = ("numeric_semantic_mixed_groups", "witnessed_none_semantic_mixed_groups",
              "numeric_actor_tokens", "witnessed_none_actor_tokens",
              "numeric_unknown_rollouts", "witnessed_none_unknown_rollouts", "reward_format",
              "reward_non_terminating", "reward_false_refusal")
    require(len(relevant) == len(order["resumed_batches"]), "Historical segment length differs")
    for row, expected in zip(relevant, order["resumed_batches"], strict=True):
        require(row["outer"] == expected["outer"]
                and json_digest(row["slot_ids"]) == expected["order_sha256"],
                f"Historical order differs for outer {expected['outer']}")
        require(row["rollout_policy_outer"] == row["outer"] - 1
                and row["temperature"] == temperature
                and not row["actor_update_skipped"] and row["campaign_optimizer_calls"] == 1,
                f"Historical batch was not a completed update for outer {expected['outer']}")
    return dict(log_sha256=digest(path), actual_updates=len(relevant), first_outer=order["first_outer"],
                last_outer=order["last_outer"], matches_frozen_order=True,
                generated_tokens=sum(row["generated_tokens"] for row in relevant),
                gradient_norm_min=min(row["grad_norm"] for row in relevant),
                gradient_norm_max=max(row["grad_norm"] for row in relevant),
                groups={field: sum(row["groups"][field] for row in relevant) for field in fields})


def audit(args):
    import torch

    checkpoint = args.checkpoint
    release = args.release
    manifest = read_json(checkpoint / "campaign-checkpoint.json")
    binding = manifest["binding"]
    require(manifest["outer"] == args.start, "Checkpoint outer step differs")
    require(binding["world_size"] == 1, "Expected the original one-rank checkpoint")
    require(0 < args.start < args.through <= binding["outer_batches_per_epoch"], "Invalid replay range")
    release_hash = digest(release / "release.json")
    require(release_hash == binding["release_sha256"], "Frozen release differs from the checkpoint binding")
    if args.release_sha256:
        require(release_hash == args.release_sha256, "Release differs from the separately pinned digest")
    release_manifest = read_json(release / "release.json")
    require(release_manifest["scope"] == "train_only" and release_manifest["protected_overlap"] == 0,
            "Release does not certify its source partition")
    release_files = verify_files(release, {name: release_manifest["files"][name]
                                          for name in ("train.parquet", "rl_order.jsonl")})
    model = "actor/model_world_size_1_rank_0.pt"
    optimizer = "actor/optim_world_size_1_rank_0.pt"
    extra = "actor/extra_state_world_size_1_rank_0.pt"
    for name in (model, optimizer, extra, "data.pt"):
        require(name in manifest["files"], f"Checkpoint has no identity for {name}")
    checkpoint_files = verify_files(checkpoint, manifest["files"])
    rng_scheduler = inspect_extra(checkpoint / extra, torch, args.start)
    state = torch.load(checkpoint / "data.pt", map_location="cpu", weights_only=False)
    cursor = dict(yielded_batches=state["_num_yielded"],
                  sampler_yielded_batches=state["_sampler_iter_yielded"],
                  sampler_yielded_indices=state["_sampler_iter_state"]["samples_yielded"],
                  iterator_finished=state["_iterator_finished"])
    require(cursor == dict(yielded_batches=args.start, sampler_yielded_batches=args.start,
                           sampler_yielded_indices=args.start * binding["batch_size"], iterator_finished=False),
            "Native dataset cursor is not at the sealed outer step")
    order = verify_order(release, state, args.start, args.through,
                         binding["batch_size"], binding["outer_batches_per_epoch"])
    report = dict(outer=manifest["outer"], temperature=manifest["temperature"], binding=binding,
                  sealed_checkpoint_sha256=digest(checkpoint / "campaign-checkpoint.json"),
                  checkpoint_files=checkpoint_files, release_files=release_files,
                  resume_state={**rng_scheduler, "cursor": cursor}, order=order)
    if args.history_log:
        report["historical_a_line"] = summarize_history(args.history_log, order, manifest["temperature"])
    return report


if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--release-sha256")
    parser.add_argument("--history-log", type=Path)
    parser.add_argument("--start", type=int, default=16)
    parser.add_argument("--through", type=int, default=32)
    print(json.dumps(audit(parser.parse_args()), indent=2, sort_keys=True, allow_nan=False))
