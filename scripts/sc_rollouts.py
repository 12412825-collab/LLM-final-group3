"""Collect private SC-RU/RA rollouts and replay explicit human rationale reviews."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import time

from sc_train import (BASE_ID, BASE_WEIGHTS_SHA256, MODEL_NAME, REPO, load_config, load_splits,
                      read_object, run_candidate, sha, write_object)
from sta324.sc_sampling import Rollout, _screen, run_sampling


def raw_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verified_checkpoint(run, prepared):
    result = read_object(run / "run_manifest.json")
    if (result["scope"] != "LOCAL_METRIC" or result["status"] != "PASS" or result["mode"] != "budget"
            or result["model"]["base_id"] != BASE_ID
            or result["model"]["files"]["model.safetensors"] != BASE_WEIGHTS_SHA256
            or result["data"]["prepared_manifest_sha256"] != prepared["prepared_manifest_sha256"]
            or not result["export"]["independent_process"]):
        raise ValueError("use a completed course SFT run on this prepared split")
    checkpoint = run / MODEL_NAME
    expected = {key: value for key, value in result["export"]["artifact_files"].items()
                if key.startswith(MODEL_NAME + "/")}
    actual = {f.relative_to(run).as_posix(): sha(f) for f in checkpoint.rglob("*") if f.is_file()}
    if not expected or actual != expected:
        raise ValueError("checkpoint files differ from recorded SFT export")
    return checkpoint


def collect(args, train, prepared):
    if args.uniform_extra and args.mode != "SC-RU":
        raise ValueError("uniform extras apply only to the uniform sampling arm")
    checkpoint = verified_checkpoint(args.run, prepared)
    if not 1 <= args.questions <= len(train):
        raise ValueError("cohort size must fit the verified training split")
    cohort = random.Random(args.seed).sample(sorted(train, key=lambda x: x["id"]), args.questions)
    if args.max_tokens < 4 or args.token_budget < 4 * len(cohort) * args.max_tokens:
        raise ValueError("budget cannot cover the four-attempt pilot")
    os.environ.update(HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
    import vllm
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    template = (checkpoint / "chat_template.jinja").read_text(encoding="utf-8-sig")
    if args.output.exists():
        raise ValueError("choose a new output directory")
    engine = vllm.LLM(model=str(checkpoint), tokenizer=str(checkpoint), trust_remote_code=False,
                      seed=args.seed, gpu_memory_utilization=0.5, dtype="bfloat16", generation_config="vllm")

    def generate(question, limit, seed):
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": question}], chat_template=template,
                                               tokenize=True, add_generation_prompt=True, return_dict=False)
        settings = vllm.SamplingParams(n=1, temperature=0.7, top_p=0.95, seed=seed, max_tokens=limit,
                                       stop_token_ids=stop_ids)
        response = engine.generate([{"prompt_token_ids": prompt}], settings, use_tqdm=False)[0]
        if not response.outputs:
            return Rollout(None, 0, "failed")
        output = response.outputs[0]
        return Rollout(output.text, len(output.token_ids), output.finish_reason or "failed")

    stop_ids = [tokenizer.eos_token_id]
    turn_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if turn_end is not None and turn_end != tokenizer.unk_token_id and turn_end not in stop_ids:
        stop_ids.append(turn_end)
    args.output.mkdir(parents=True)
    raw = args.output / "attempts.jsonl"
    started = time.perf_counter()
    with raw.open("x", encoding="utf-8", newline="\n") as stream:
        def append(attempt):
            stream.write(json.dumps(asdict(attempt), ensure_ascii=False) + "\n")
            stream.flush()

        _, report = run_sampling(cohort, generate, mode=args.mode, total_tokens=args.token_budget,
                                 max_attempt_tokens=args.max_tokens, seed=args.seed,
                                 uniform_extra=args.uniform_extra, record_attempt=append)
    report.update(scope="PRIVATE_TRAIN_ONLY", cohort_ids=[x["id"] for x in cohort],
                  prepared_manifest_sha256=prepared["prepared_manifest_sha256"],
                  training_run_sha256=sha(args.run / "run_manifest.json"), attempts_sha256=sha(raw),
                  collection_seconds=time.perf_counter() - started, vllm_version=vllm.__version__,
                  temperature=0.7, top_p=0.95, stop_ids=stop_ids)
    write_object(args.output / "collection.json", report)
    return {k: v for k, v in report.items() if k != "cohort_ids"}


def review(rows, attempts, decisions, min_tokens):
    by_id = {row["id"]: row for row in rows}
    seen = defaultdict(set)
    strategies = defaultdict(set)
    counts = Counter()
    approved = []
    matched = set()
    for attempt in attempts:
        row = by_id[attempt["question_id"]]
        raw = Rollout(**attempt["raw"])
        key = (row["id"], raw_hash(raw.completion)) if raw.completion else None
        if key in decisions:
            matched.add(key)
        label = decisions.get(key)
        _, outcome, reasoning, strategy = _screen(row, raw, min_tokens, lambda *_: label)
        if outcome == "reviewed":
            if reasoning in seen[row["id"]] or strategy in strategies[row["id"]]:
                outcome = "duplicate_reasoning"
            elif len(strategies[row["id"]]) >= 2:
                outcome = "per_question_keep_limit"
            else:
                seen[row["id"]].add(reasoning)
                strategies[row["id"]].add(strategy)
                approved.append({"parent_id": row["id"], "source_doc_id": row["source_doc_id"],
                                 "cluster_id": row["cluster_id"], "completion": raw.completion,
                                 "completion_sha256": key[1], "reviewed_strategy": label})
                outcome = "kept"
        counts[outcome] += 1
    if matched != set(decisions):
        raise ValueError("review decisions reference unknown question/completion hashes")
    return approved, dict(counts)


def reviewed_collection(args, train, prepared):
    report = read_object(args.collection / "collection.json")
    raw = args.collection / "attempts.jsonl"
    if (report["scope"] != "PRIVATE_TRAIN_ONLY" or report["attempts_sha256"] != sha(raw)
            or prepared["prepared_manifest_sha256"] != report["prepared_manifest_sha256"]):
        raise ValueError("collection has different split or raw attempt log")
    decisions = {}
    with args.decisions.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            key = (item["question_id"], item["completion_sha256"])
            if key in decisions or not isinstance(item["strategy"], str) or not item["strategy"].strip():
                raise ValueError("review needs a unique hash-bound decision and nonempty audited strategy")
            decisions[key] = item["strategy"]
    with raw.open(encoding="utf-8") as stream:
        kept, outcomes = review(train, map(json.loads, stream), decisions, report["min_attempt_tokens"])
    return report, kept, outcomes


def continue_sft(args, splits, prepared):
    checkpoint = verified_checkpoint(args.run, prepared)
    parent_hash = sha(args.run / "run_manifest.json")
    parent = read_object(args.run / "run_manifest.json")
    config, shared = load_config(args.config, toy=False)
    config["candidates"][args.experiment] = parent["candidate"]
    lineage = {"parent_run_sha256": parent_hash, "source_train": prepared["splits"]["train"],
               "continuation_arm": args.experiment}
    if args.experiment == "SC-CONT":
        if args.collection or args.decisions:
            raise ValueError("continued SFT control uses the original training rows")
    else:
        if not args.collection or not args.decisions:
            raise ValueError("RFT requires the raw collection and its hash-bound reasoning reviews")
        report, kept, outcomes = reviewed_collection(args, splits["train"], prepared)
        if not kept or report["mode"] != args.experiment or report["training_run_sha256"] != parent_hash:
            raise ValueError("no reviewed traces for this checkpoint and sampling arm")
        sources = {row["id"]: row for row in splits["train"]}
        train = [{**sources[item["parent_id"]], "id": item["parent_id"] + "-" + item["completion_sha256"],
                  "completion": item["completion"]} for item in kept]
        splits = {**splits, "train": train}
        digest = hashlib.sha256()
        for row in train:
            digest.update((json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n").encode())
        prepared = {**prepared, "splits": {**prepared["splits"], "train": {"rows": len(train),
                                                                           "sha256": digest.hexdigest()}}}
        lineage.update(collection_sha256=sha(args.collection / "collection.json"), decisions_sha256=sha(args.decisions),
                       outcomes=outcomes, all_attempt_tokens=report["generated_tokens"])
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    model_info = {**parent["model"], "continuation": lineage}
    return run_candidate(args, config, shared, args.experiment, splits, prepared, model_info, checkpoint,
                         checkpoint / "chat_template.jinja", args.output, toy=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    generate = commands.add_parser("collect")
    replay = commands.add_parser("review")
    cont = commands.add_parser("continue")
    for cmd in (generate, replay, cont):
        cmd.add_argument("--prepared", required=True, type=Path)
        cmd.add_argument("--approval", required=True, type=Path)
        cmd.add_argument("--output", required=True, type=Path)
    generate.add_argument("--run", required=True, type=Path)
    generate.add_argument("--mode", required=True, choices=["SC-RU", "SC-RA"])
    generate.add_argument("--questions", required=True, type=int)
    generate.add_argument("--token-budget", required=True, type=int)
    generate.add_argument("--max-tokens", required=True, type=int)
    generate.add_argument("--uniform-extra", action="store_true")
    generate.add_argument("--seed", type=int, default=42)
    replay.add_argument("--collection", required=True, type=Path)
    replay.add_argument("--decisions", required=True, type=Path, help="Reviewed JSONL: question_id, completion_sha256, strategy")
    cont.add_argument("--experiment", required=True, choices=["SC-CONT", "SC-RU", "SC-RA"])
    cont.add_argument("--run", required=True, type=Path)
    cont.add_argument("--config", type=Path, default=REPO / "config/sc_sft.json")
    cont.add_argument("--collection", type=Path)
    cont.add_argument("--decisions", type=Path)
    cont.add_argument("--device", required=True, choices=["cpu", "cuda"])
    cont.add_argument("--precision", required=True, choices=["fp32", "bf16", "fp16"])
    cont.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    splits, prepared = load_splits(args.prepared, args.approval)
    if args.action == "collect":
        print(json.dumps(collect(args, splits["train"], prepared), indent=2))
        return
    if args.action == "continue":
        print(json.dumps(continue_sft(args, splits, prepared), indent=2))
        return
    _, kept, outcomes = reviewed_collection(args, splits["train"], prepared)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "reviewed.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in kept:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"outcomes": outcomes, "kept": len(kept), "reviewed_sha256": sha(path),
               "decisions_sha256": sha(args.decisions), "collection_sha256": sha(args.collection / "collection.json")}
    write_object(args.output / "review.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
