"""Train or export a scheduled segment of a native full-parameter SFT run."""

import argparse
from collections import Counter
import inspect
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from importlib.metadata import version


EOS = 151643
CHECKPOINT_FILES = (
    "model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth",
    "trainer_state.json", "training_args.bin",
)
TRL_SFT_SHA = "8736bd75cf49cccdbf6ad979ffa65f007fdb71b560f7a5c1fcf7fbe2c35f75bd"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, default=str)
        stream.write("\n")


def collect_examples(native, tokenizer, records, max_length):
    examples = []
    registry = {}
    for row in records:
        prompt = tokenizer.encode(native.rendered(tokenizer, row["question"]), add_special_tokens=False)
        reason = row["rationale"].strip()
        target = r"\boxed{" + str(row["gold"]) + "}"
        if r"\boxed" in reason and (reason.count(r"\boxed") != 1 or not reason.endswith(target)):
            raise ValueError("Invalid boxed claim in released supervision")
        completion = reason if target in reason else reason + "\n" + target
        response = tokenizer.encode(completion, add_special_tokens=False) + [EOS]
        ids = prompt + response
        if not prompt or len(response) < 2 or len(ids) > max_length or EOS in response[:-1]:
            raise ValueError("Invalid training sequence or EOS boundary")
        labels = [-100] * len(prompt) + response
        examples.append(dict(input_ids=ids, labels=labels, completion_mask=[0] * len(prompt) + [1] * len(response)))
        if tuple(ids) in registry:
            raise ValueError("Two released records have identical input tokens")
        registry[tuple(ids)] = (labels, dict(
            canonical=row["canonical"], source=row["source"], supervised_tokens=len(response),
        ))
    return examples, registry


def observe(trainer, registry, trace):
    original = trainer.training_step

    def check(batch):
        events = []
        for ids, labels, mask in zip(batch["input_ids"].tolist(), batch["labels"].tolist(),
                                     batch["attention_mask"].tolist(), strict=True):
            live_ids = tuple(token for token, live in zip(ids, mask, strict=True) if live)
            expected, event = registry[live_ids]
            if [label for label, live in zip(labels, mask, strict=True) if live] != expected:
                raise ValueError("Collator changed completion-only labels")
            if any(label != -100 for label, live in zip(labels, mask, strict=True) if not live):
                raise ValueError("Padding contributed to the loss")
            events.append(event)
        return events

    def training_step(model, inputs, *args, **kwargs):
        events = check(inputs)
        result = original(model, inputs, *args, **kwargs)
        with trace.open("a", encoding="utf-8") as stream:
            for event in events:
                stream.write(json.dumps(dict(step=trainer.state.global_step + 1, **event)) + "\n")
        return result

    trainer.training_step = training_step
    return check


def checkpoint(stage, step):
    return stage / "checkpoints" / f"checkpoint-{step}"


def verify_checkpoint(path, step, total_steps):
    if any(not (path / file).is_file() for file in CHECKPOINT_FILES):
        raise ValueError(f"Incomplete native checkpoint: {path.name}")
    state = read(path / "trainer_state.json")
    if state["global_step"] != step or state["max_steps"] != total_steps:
        raise ValueError("Checkpoint has a different step or scheduler horizon")


def train(native, args, config, total_steps, prior_step):
    torch = native.torch
    stage = args.stage
    out = stage / f"segment-{args.step}"
    previous = checkpoint(stage, prior_step)
    if prior_step:
        verify_checkpoint(previous, prior_step, total_steps)
        if not (stage / f"segment-{prior_step}" / "complete.json").is_file():
            raise ValueError("Preceding segment was not independently validated")
    out.mkdir(mode=0o700)
    seed = config["seed"]
    native.set_seed(seed)
    tokenizer = native.AutoTokenizer.from_pretrained(native.BASE, local_files_only=True)
    tokenizer.chat_template = (native.BASE / "chat_template.jinja").read_text("utf-8-sig")
    tokenizer.padding_side = "right"
    records = native.load("supervised", read(native.HERE / "release.json"))
    count = len(records)
    if count != total_steps * config["microbatch"] * config["accumulation"]:
        raise ValueError("Frozen release does not match the one-pass optimizer horizon")
    if any(len({row[key] for row in records}) != count for key in ("source", "canonical")):
        raise ValueError("Frozen training sources or canonical records are not unique")
    examples, registry = collect_examples(native, tokenizer, records, config["max_length"])
    target_tokens = sum(event["supervised_tokens"] for _, event in registry.values())
    if target_tokens != read(native.HERE / "release.json")["tokenization"]["effective_supervision_once"]:
        raise ValueError("Target token count differs from the frozen release")
    model = native.AutoModelForCausalLM.from_pretrained(
        args.parent, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa",
    )
    model.generation_config.eos_token_id = sorted(native.STOP)
    if not all(p.requires_grad and p.dtype == torch.float32 for p in model.parameters()):
        raise ValueError("Expected all model parameters to start trainable in FP32")
    cls = native.SFTTrainer
    if version("trl") != "1.18.0" or native.sha(Path(inspect.getsourcefile(cls))) != TRL_SFT_SHA:
        raise ValueError("Installed native TRL differs from the validated runner")

    class Milestone(native.TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == self.step:
                control.should_save = True
                control.should_training_stop = True
            return control

    milestone = Milestone()
    milestone.step = args.step
    settings = native.SFTConfig(
        output_dir=str(stage / "checkpoints"), bf16=True, fp16=False, learning_rate=config["peak_lr"],
        optim="adamw_torch_fused", weight_decay=0.0, lr_scheduler_type="linear",
        warmup_steps=config["warmup_steps"], num_train_epochs=1, max_steps=total_steps,
        max_grad_norm=1.0, seed=seed, data_seed=seed, logging_steps=1, save_strategy="steps",
        save_steps=total_steps, report_to="none", gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, disable_tqdm=True, dataloader_num_workers=0,
        per_device_train_batch_size=config["microbatch"], gradient_accumulation_steps=config["accumulation"],
        packing=False, max_length=config["max_length"], completion_only_loss=True,
        dataset_kwargs={"skip_prepare_dataset": True}, remove_unused_columns=False,
    )
    trainer = cls(model=model, args=settings, train_dataset=native.Dataset.from_list(examples),
                  processing_class=tokenizer, callbacks=[native.Monitor(out, model), milestone])
    trace = out / "actual-exposures.jsonl"
    check = observe(trainer, registry, trace)
    check(trainer.data_collator([examples[0], examples[-1]]))
    write(out / "config.json", settings.to_dict())
    write(out / "label-receipt.json", dict(rows=count, supervised_tokens=target_tokens, eos=EOS,
                                          prompt_and_padding_masked=True))
    start = time.monotonic()
    trainer.train(resume_from_checkpoint=str(previous) if prior_step else None)
    seconds = time.monotonic() - start
    verify_checkpoint(checkpoint(stage, args.step), args.step, total_steps)
    inner = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    moments = Counter(str(item["exp_avg"].dtype) for item in inner.state.values() if "exp_avg" in item)
    if not moments or set(moments) != {"torch.float32"}:
        raise ValueError("Unexpected AdamW moment precision")
    current = [json.loads(line) for line in trace.read_bytes().splitlines()]
    batch = config["microbatch"] * config["accumulation"]
    expected = list(range(prior_step + 1, args.step + 1))
    if [row["step"] for row in current] != [step for step in expected for _ in range(batch)]:
        raise ValueError("Expected one full effective batch at each optimizer call")
    historical = [json.loads(line) for step in config["milestones"] if step < args.step
                  for line in (stage / f"segment-{step}" / trace.name).read_bytes().splitlines()]
    all_rows = historical + current
    sources = {row["source"] for row in all_rows}
    tokens = sum(row["supervised_tokens"] for row in all_rows)
    identities = {row["canonical"] for row in all_rows}
    if len(sources) != len(all_rows) or len(identities) != len(all_rows):
        raise ValueError("Sample order repeated on a single-pass resume")
    if args.step == total_steps and (len(sources) != count or tokens != target_tokens):
        raise ValueError("The final run missed released examples or supervised tokens")
    updates = [json.loads(line) for line in (out / "updates.jsonl").read_bytes().splitlines()]
    if [row["step"] for row in updates] != expected:
        raise ValueError("Optimizer trace did not cover the segment")
    write(out / "complete.json", dict(
        step=args.step, first_step=expected[0], optimizer_calls=len(updates),
        projection_updates=sum(row["q_parameter_delta_l2"] > 0 for row in updates),
        segment_sources=len(current), segment_supervised_tokens=sum(row["supervised_tokens"] for row in current),
        cumulative_sources=len(sources), cumulative_supervised_tokens=tokens, training_seconds=seconds,
        peak_bytes=torch.cuda.max_memory_allocated(), moments=moments,
    ))


def export(native, args, total_steps):
    torch = native.torch
    torch.set_num_threads(3)
    stage = args.stage
    source = checkpoint(stage, args.step)
    verify_checkpoint(source, args.step, total_steps)
    if not (stage / f"segment-{args.step}" / "complete.json").is_file():
        raise ValueError("Training segment did not verify")
    target = stage / f"export-{args.step}"
    index_path = stage / "weights-index.json"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=stage, prefix=".export-") as temporary:
            dest = Path(temporary) / "complete"
            model = native.AutoModelForCausalLM.from_pretrained(source, local_files_only=True, dtype=torch.bfloat16)
            if any(p.dtype != torch.bfloat16 for p in model.parameters()):
                raise ValueError("Export is not fully BF16")
            model.save_pretrained(dest, safe_serialization=True)
            for asset in args.parent.iterdir():
                if asset.is_file() and asset.name not in {"model.safetensors", "config.json", "generation_config.json"}:
                    shutil.copy2(asset, dest / asset.name)
            for name in ("tokenizer.json", "chat_template.jinja"):
                if native.sha(dest / name) != native.sha(native.BASE / name):
                    raise ValueError(f"Export differs from course asset: {name}")
            files = {file.name: native.sha(file) for file in sorted(dest.iterdir()) if file.is_file()}
            write(dest / "identity.json", dict(step=args.step, sha=files["model.safetensors"], files=files))
            dest.rename(target)
    identity = read(target / "identity.json")
    if native.sha(target / "model.safetensors") != identity["sha"] or identity["sha"] == args.parent_sha:
        raise ValueError("Complete model differs from its identity or matches its parent")
    index = read(index_path) if index_path.exists() else {}
    index[str(args.step)] = identity
    temporary_index = stage / ".weights-index.tmp"
    write(temporary_index, index)
    temporary_index.replace(index_path)
    print(json.dumps(dict(step=args.step, sha=identity["sha"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "export"))
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--parent-sha", required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    args = parser.parse_args()
    args.stage.mkdir(mode=0o700, exist_ok=True)
    os.environ["STA324_RUNSPACE"] = str(args.release_dir.resolve())
    import train as native

    config = read(args.config)
    milestones = config["milestones"]
    if not milestones or sorted(set(milestones)) != milestones or args.step not in milestones:
        raise ValueError("Expected a known strictly ordered checkpoint milestone")
    if native.sha(args.parent / "model.safetensors") != args.parent_sha:
        raise ValueError("Parent no longer agrees with the frozen FullB identity")
    if native.sha(args.parent / "chat_template.jinja") != native.sha(native.BASE / "chat_template.jinja"):
        raise ValueError("FullB does not use the expected course template")
    if args.action == "train":
        position = milestones.index(args.step)
        train(native, args, config, milestones[-1], milestones[position - 1] if position else 0)
    else:
        export(native, args, milestones[-1])


if __name__ == "__main__":
    main()
