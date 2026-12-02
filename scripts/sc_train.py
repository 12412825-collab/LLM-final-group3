"""Train the four STA324 SFT candidates with a shared assistant-token plan."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import unicodedata

from sta324.benchmark_config import MODEL_NAME
from sta324.evaluation import ValidationRow
from sta324.generate import _write_predictions, generate_batches
from sta324.sc_score import diagnose
from sta324.sft import SPECIAL


REPO = Path(__file__).resolve().parents[1]
BASE_ID = "Qwen/" + MODEL_NAME
BASE_WEIGHTS_SHA256 = "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"
TOY = "TOY / NOT OFFICIAL"
EXPERIMENTS = ("SC-L32-a", "SC-L32-b", "SC-F-a", "SC-F-b")
REQUIRED_FIELDS = {"id", "source_doc_id", "cluster_id", "question", "answer"}
MODEL_FILES = {"config.json", "generation_config.json", "model.safetensors",
               "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
               "special_tokens_map.json", "added_tokens.json"}
REQUIRED_MODEL_FILES = {"config.json", "generation_config.json", "model.safetensors",
                        "tokenizer.json", "tokenizer_config.json"}
SHA256 = re.compile(r"[a-f0-9]{64}")
ROLE_DELIMITER = re.compile(r"<\|[^<>\n]*\|>")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def strict_keys(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("JSON contains a duplicate key")
    return value


def reject_constant(_value):
    raise ValueError("nonfinite JSON value")


def json_object(text):
    value = json.loads(text, object_pairs_hook=strict_keys, parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def read_object(path):
    return json_object(path.read_text(encoding="utf-8-sig"))


def write_object(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def label_hash(examples):
    digest = hashlib.sha256()
    for example in examples:
        digest.update((json.dumps(example.labels) + "\n").encode())
    return digest.hexdigest()


def verified_hash(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def load_config(path, toy):
    config = read_object(path)
    if config["schema_version"] != 1 or config["base_model"] != BASE_ID:
        raise ValueError("unsupported SFT configuration")
    if set(config["candidates"]) != set(EXPERIMENTS):
        raise ValueError("configuration must define all four paired candidates")
    for candidate in EXPERIMENTS:
        settings = config["candidates"][candidate]
        method = "lora" if candidate.startswith("SC-L32") else "full"
        if settings["method"] != method or not 0 < settings["learning_rate"] < 1:
            raise ValueError("invalid candidate method or learning rate")
    if config["lora"] != {"target_modules": "all-linear", "r": 32, "lora_alpha": 64, "lora_dropout": 0.05}:
        raise ValueError("the L32 candidates must share the named all-linear profile")
    shared = dict(config["shared"])
    if toy:
        shared.update(config["smoke"])
    for key in ("max_sequence_length", "micro_batch_size", "gradient_accumulation", "assistant_token_budget",
                "dev_max_new_tokens", "profile_steps"):
        if type(shared[key]) is not int or shared[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("budget_tolerance_fraction", "warmup_fraction", "weight_decay"):
        if not 0 <= shared[key] < 1:
            raise ValueError(f"invalid {key}")
    if not 0 < shared["max_grad_norm"] or type(shared["gradient_checkpointing"]) is not bool:
        raise ValueError("invalid optimizer control")
    return config, shared


def load_splits(root, course_approval=None, toy=False):
    manifest_path = root / "manifest.json"
    manifest = read_object(manifest_path)
    if manifest.get("schema_version") != 1 or not verified_hash(manifest.get("source_sha256")):
        raise ValueError("invalid prepared split manifest")
    if toy:
        if manifest.get("scope") != TOY:
            raise ValueError("smoke requires a synthetic manifest")
    else:
        if course_approval is None or manifest.get("scope") != "COURSE_SOURCE_VERIFIED":
            raise ValueError("DATA_PROVENANCE_PENDING: supply the verified pipeline output and course approval")
        approval = read_object(course_approval)
        course_reference = approval.get("course_reference")
        member = approval.get("records_member")
        approved_archive = approval.get("archive_sha256")
        if isinstance(approved_archive, str):
            approved_archive = approved_archive.lower()
        if (manifest.get("status") != "DATA_PROVENANCE_VERIFIED"
                or approval.get("status") != "COURSE_SOURCE_VERIFIED"
                or not verified_hash(approved_archive)
                or approved_archive != manifest.get("archive_sha256")
                or sha(course_approval) != manifest.get("approval_sha256")
                or not isinstance(course_reference, str) or not course_reference.strip()
                or not isinstance(member, str) or not member.strip()):
            raise ValueError("DATA_PROVENANCE_PENDING: prepared input does not match approved archive evidence")

    if set(manifest["splits"]) != {"train", "dev"}:
        raise ValueError("prepared manifest must contain only internal train and dev")
    grouped = {key: {} for key in ("id", "source_doc_id", "cluster_id", "question")}
    splits = {}
    for split in ("train", "dev"):
        path = root / f"{split}.jsonl"
        descriptor = manifest["splits"][split]
        digest = hashlib.sha256()
        rows = []
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                digest.update(line)
                try:
                    row = json_object(line.decode("utf-8-sig" if number == 1 else "utf-8"))
                    if not REQUIRED_FIELDS <= set(row) <= REQUIRED_FIELDS | {"rationale"}:
                        raise ValueError("unexpected row fields")
                    if not all(isinstance(value, str) and value.strip() for value in row.values()):
                        raise ValueError("expected nonempty text fields")
                    if not verified_hash(row["cluster_id"]) or any(SPECIAL.search(row[field]) for field in
                            ("question", "answer", "rationale") if field in row):
                        raise ValueError("invalid cluster or role-delimiter markup")
                    for key, owners in grouped.items():
                        identity = row[key] if key != "question" else " ".join(
                            unicodedata.normalize("NFKC", row[key]).casefold().split()
                        )
                        previous = owners.get(identity)
                        if (previous is not None and previous != split) or (key == "id" and previous is not None):
                            raise ValueError(f"split overlap or duplicate {key}")
                        owners[identity] = split
                except ValueError as error:
                    raise ValueError(f"{split} row {number}: {error}") from None
                rows.append(row)
        if not rows or len(rows) != descriptor["rows"] or digest.hexdigest() != descriptor["sha256"]:
            raise ValueError(f"prepared {split} file does not match its manifest")
        splits[split] = rows
    return splits, {**manifest, "prepared_manifest_sha256": sha(manifest_path)}


def verify_base(model_dir, template_path, approval_path):
    approval = read_object(approval_path)
    if (approval.get("schema_version") != 1 or approval.get("status") != "COURSE_ASSETS_VERIFIED"
            or approval.get("model_id") != BASE_ID
            or not re.fullmatch(r"[a-f0-9]{40}", approval.get("model_revision", ""))
            or not isinstance(approval.get("course_reference"), str) or not approval["course_reference"].strip()):
        raise ValueError("supply reviewed Base, tokenizer and course-template approval")
    files = approval.get("files", {})
    actual_model_files = {item.name for item in model_dir.iterdir() if item.is_file()} & MODEL_FILES
    if (not REQUIRED_MODEL_FILES <= set(files) <= MODEL_FILES or actual_model_files != set(files)
            or files.get("model.safetensors") != BASE_WEIGHTS_SHA256):
        raise ValueError("weights identity or the approved local model file list is invalid")
    unexpected = [item for item in model_dir.iterdir() if item.is_file()
                  and (item.suffix in {".safetensors", ".bin", ".py", ".model"}
                       or item.name.endswith(".index.json")) and item.name not in files]
    if unexpected or any(not verified_hash(digest) or sha(model_dir / name) != digest for name, digest in files.items()):
        raise ValueError("the local Base snapshot does not match its verified manifest")
    if approval.get("template_sha256") != sha(template_path):
        raise ValueError("the supplied Chat Template does not match the reviewed bytes")
    return {"base_id": BASE_ID, "revision": approval["model_revision"], "files": files,
            "approval_sha256": sha(approval_path), "template_sha256": approval["template_sha256"]}


@dataclass(frozen=True)
class Example:
    input_ids: tuple
    labels: tuple
    prompt_ids: tuple
    assistant_tokens: int


def encode_raw_completion(raw, tokenizer, prompt, prompt_ids):
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("audited raw completion must be nonempty text")
    turn_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop_id = turn_end if turn_end is not None and turn_end != tokenizer.unk_token_id else tokenizer.eos_token_id
    if stop_id is None:
        raise ValueError("the tokenizer supplies no assistant EOS")
    stop_text = tokenizer.convert_ids_to_tokens(stop_id)
    delimiters = list(ROLE_DELIMITER.finditer(raw))
    if delimiters and (len(delimiters) != 1 or delimiters[0].group() != stop_text or delimiters[0].end() != len(raw)):
        raise ValueError("raw completion contains an embedded role delimiter or EOS")
    if prompt.rstrip().endswith("<think>") and "<think>" in raw:
        raise ValueError("raw completion duplicates the template thinking opener")
    tokens = tuple(tokenizer(raw, add_special_tokens=False)["input_ids"])
    if tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False) != raw:
        raise ValueError("audited raw completion does not round-trip exactly through the tokenizer")
    eos_ids = {stop_id, tokenizer.eos_token_id}
    if not prompt_ids or not tokens or any(token in eos_ids for token in tokens[:-1]):
        raise ValueError("raw completion EOS or prompt boundary is invalid")
    if tokens[-1] not in eos_ids:
        tokens += (stop_id,)
    return Example(prompt_ids + tokens, (-100,) * len(prompt_ids) + tokens, prompt_ids, len(tokens))


def encode_row(row, tokenizer, template):
    messages = [{"role": "user", "content": row["question"]}]
    prompt = tokenizer.apply_chat_template(messages, chat_template=template, tokenize=False, add_generation_prompt=True)
    prompt_ids = tuple(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    if "completion" in row:
        # This in-memory path is used by the separately audited continuation replay. The split loader rejects it.
        return encode_raw_completion(row["completion"], tokenizer, prompt, prompt_ids)

    answer = row["answer"].strip()
    rationale = row.get("rationale", "").strip()
    boxed = answer if answer.startswith(r"\boxed{") and answer.endswith("}") else r"\boxed{" + answer + "}"
    user_turn = tokenizer.apply_chat_template(messages, chat_template=template, tokenize=False,
                                              add_generation_prompt=False)
    # The course generation prefix opens Answer directly. Its final answer can
    # include the supporting equations, as in the template's worked example.
    opens_answer = prompt.startswith(user_turn) and prompt[len(user_turn):].endswith("Answer:\n")
    if opens_answer:
        report = f"{rationale}\n\n{boxed}" if rationale else boxed
    else:
        report = f"<think>\n{rationale}\n</think>\n\n{boxed}" if rationale else f"<think>\n</think>\n\n{boxed}"
    full = tokenizer.apply_chat_template(
        [*messages, {"role": "assistant", "content": report}], chat_template=template,
        tokenize=False, add_generation_prompt=False,
    )
    if not prompt.startswith(user_turn) or not full.startswith(prompt) or boxed not in full[len(prompt):]:
        raise ValueError("template must preserve the prompt prefix and source answer")
    assistant_turn = full[len(user_turn):]
    if opens_answer and not full[len(prompt):].startswith(report):
        raise ValueError("course answer must begin with the source solution at the generation boundary")
    if not opens_answer and (assistant_turn.count("<think>") != 1 or assistant_turn.count("</think>") != 1):
        raise ValueError("template must render exactly one assistant thinking block")
    if rationale and rationale not in assistant_turn:
        raise ValueError("template did not preserve the source rationale")
    if not tokenizer.is_fast:
        raise ValueError("the verified tokenizer must provide offset mappings for assistant loss")
    rendered = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    full_ids = tuple(rendered["input_ids"])
    offsets = rendered["offset_mapping"]
    # A BPE token crossing the rendered prompt boundary is conservatively masked.
    loss_start = next((index for index, (start, end) in enumerate(offsets)
                       if start >= len(prompt) and start < end), len(full_ids))
    if not prompt_ids or not 0 < loss_start < len(full_ids):
        raise ValueError("tokenization did not preserve a usable assistant boundary")
    turn_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop_ids = {tokenizer.eos_token_id}
    if turn_end is not None and turn_end != tokenizer.unk_token_id:
        stop_ids.add(turn_end)
    eligible = [index for index in range(loss_start, len(full_ids)) if full_ids[index] in stop_ids]
    if not eligible or eligible[0] == loss_start:
        raise ValueError("template did not preserve assistant response followed by EOS")
    stop_position = eligible[0]
    remainder = tokenizer.decode(full_ids[stop_position + 1:], skip_special_tokens=False)
    if remainder.strip():
        raise ValueError("unexpected non-whitespace template suffix after assistant EOS")
    if any(start < len(prompt) or start >= end for start, end in offsets[loss_start:stop_position + 1]):
        raise ValueError("assistant label offsets are invalid")
    supervised = full_ids[loss_start:stop_position + 1]
    if boxed not in tokenizer.decode(supervised, skip_special_tokens=False):
        raise ValueError("source answer did not survive assistant tokenization")
    labels = (-100,) * loss_start + supervised + (-100,) * (len(full_ids) - stop_position - 1)
    return Example(full_ids, labels, prompt_ids, len(supervised))


def encode_splits(splits, tokenizer, template, shared):
    encoded = {}
    retained = {}
    counts = {}
    for split in ("train", "dev"):
        retained[split], encoded[split] = [], []
        for number, row in enumerate(splits[split], 1):
            try:
                entry = encode_row(row, tokenizer, template)
            except ValueError as error:
                raise ValueError(f"{split} row {number}: {error}") from None
            if len(entry.input_ids) <= shared["max_sequence_length"]:
                encoded[split].append(entry)
                retained[split].append(row)
        if not encoded[split]:
            raise ValueError(f"{split} has no examples within the declared context length")
        counts[split] = {"kept": len(encoded[split]), "excluded_overlength": len(splits[split]) - len(encoded[split]),
                         "source_docs_kept": len({row["source_doc_id"] for row in retained[split]}),
                         "max_kept_sequence": max(len(item.input_ids) for item in encoded[split]),
                         "truncated": 0, "available_assistant_tokens": sum(x.assistant_tokens for x in encoded[split])}
    return encoded, retained, counts


def plan_batches(examples, shared, seed, profile):
    rng = random.Random(seed)
    budget = shared["assistant_token_budget"]
    batch_width = shared["micro_batch_size"]
    accumulation = shared["gradient_accumulation"]
    steps = []
    step = []
    batch = []
    used = 0

    def append_pending():
        if batch:
            step.append(tuple(batch))
        if step:
            steps.append(tuple(step))
        return steps, used

    while True:
        indices = list(range(len(examples)))
        rng.shuffle(indices)
        for index in indices:
            cost = examples[index].assistant_tokens
            if not profile and used + cost > budget:
                if budget - used > budget * shared["budget_tolerance_fraction"] or not used:
                    raise ValueError("assistant-token budget cannot be matched without truncating an example")
                return append_pending()
            used += cost
            batch.append(index)
            if len(batch) == batch_width:
                step.append(tuple(batch))
                batch.clear()
            if len(step) == accumulation:
                steps.append(tuple(step))
                step.clear()
                if profile and len(steps) == shared["profile_steps"]:
                    return steps, used


def batch_tensors(torch, examples, pad_id, device):
    width = max(len(item.input_ids) for item in examples)
    padding = [width - len(item.input_ids) for item in examples]
    input_ids = [item.input_ids + (pad_id,) * pad for item, pad in zip(examples, padding, strict=True)]
    attention = [(1,) * len(item.input_ids) + (0,) * pad for item, pad in zip(examples, padding, strict=True)]
    labels = [item.labels + (-100,) * pad for item, pad in zip(examples, padding, strict=True)]
    return {key: torch.tensor(value, dtype=torch.long, device=device) for key, value in
            (("input_ids", input_ids), ("attention_mask", attention), ("labels", labels))}


def train_model(torch, model, examples, steps, tokenizer, settings, learning_rate, device, precision):
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=settings["weight_decay"], foreach=False)
    warmup = math.ceil(settings["warmup_fraction"] * len(steps))
    scale = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    if settings["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    started = time.perf_counter()
    input_tokens = 0
    loss_tokens_sum = 0
    gradient_norms = []
    losses = []
    for step_index, batches in enumerate(steps, 1):
        batch_examples = [[examples[index] for index in batch] for batch in batches]
        step_tokens = sum(sample.assistant_tokens for batch in batch_examples for sample in batch)
        optimizer.param_groups[0]["lr"] = learning_rate * min(1.0, step_index / max(warmup, 1))
        optimizer.zero_grad(set_to_none=True)
        for examples_in_batch in batch_examples:
            tensors = batch_tensors(torch, examples_in_batch, tokenizer.pad_token_id, device)
            actual_tokens = int(tensors["labels"][:, 1:].ne(-100).sum().item())
            expected_tokens = sum(item.assistant_tokens for item in examples_in_batch)
            if actual_tokens != expected_tokens:
                raise RuntimeError("actual shifted-label accounting disagrees with the token plan")
            input_tokens += int(tensors["attention_mask"].sum().item())
            loss_tokens_sum += actual_tokens
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=precision != "fp32"):
                loss = model(**tensors, use_cache=False).loss
            if not torch.isfinite(loss).item():
                raise RuntimeError("nonfinite training loss")
            scale.scale(loss * (actual_tokens / step_tokens)).backward()
            losses.append((float(loss.detach().item()), actual_tokens))
        scale.unscale_(optimizer)
        gradient = torch.nn.utils.clip_grad_norm_(trainable, settings["max_grad_norm"], error_if_nonfinite=True,
                                                   foreach=False)
        gradient_norms.append(float(gradient.item()))
        if gradient_norms[-1] == 0:
            raise RuntimeError("zero aggregate gradient")
        scale.step(optimizer)
        scale.update()
    duration = time.perf_counter() - started
    return {"optimizer_steps": len(steps), "input_tokens": input_tokens, "assistant_loss_tokens": loss_tokens_sum,
            "training_wall_clock_seconds": duration, "assistant_tokens_per_second": loss_tokens_sum / duration,
            "train_loss_token_weighted": sum(loss * count for loss, count in losses) / loss_tokens_sum,
            "gradient_norm_min": min(gradient_norms), "gradient_norm_max": max(gradient_norms),
            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}


def dev_metrics(torch, transformers, model, tokenizer, template, rows, shared, predictions_path):
    # The team generator takes question-only rows and uses the same greedy direct path as E000.
    validation = [ValidationRow(row["question"], row["answer"], "internal-dev") for row in rows]
    stops = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
                else [model.generation_config.eos_token_id])
    turn_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if turn_end != tokenizer.unk_token_id:
        stops.add(turn_end)
    stops.discard(None)
    if not stops:
        raise ValueError("model and tokenizer expose no stop token")
    generation = transformers.GenerationConfig(
        do_sample=False, num_beams=1, num_return_sequences=1, eos_token_id=sorted(stops),
        pad_token_id=tokenizer.pad_token_id, max_new_tokens=shared["dev_max_new_tokens"],
    )
    finish = Counter()
    diagnostics = []
    model.eval()
    original_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    start = time.perf_counter()
    try:
        with torch.inference_mode():
            result = list(generate_batches(validation, template, tokenizer, model, generation,
                                           shared["micro_batch_size"], finish, diagnostics=diagnostics))
    finally:
        tokenizer.padding_side = original_side
    generation_seconds = time.perf_counter() - start
    _write_predictions(predictions_path, result)
    telemetry = predictions_path.with_name(predictions_path.stem + "_generation.jsonl")
    _write_predictions(telemetry, diagnostics)
    scored = diagnose(validation, [item["completion"] for item in result])
    return {"protocol": "LOCAL_METRIC / INTERNAL DEV", **scored, "finish_counts": dict(finish),
            "wall_clock_seconds": generation_seconds, "predictions_sha256": sha(predictions_path),
            "generation_sha256": sha(telemetry), "generated_tokens": sum(row["generated_tokens"] for row in diagnostics),
            "ordered_dev_ids_sha256": stable_hash([row["id"] for row in rows])}


def fingerprint(torch, model, ids):
    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        return model(input_ids=torch.tensor([ids], device=device), use_cache=False).logits[0, -1].detach().float().cpu()


def reload_export(output):
    import torch
    import transformers

    torch.set_num_threads(1)
    probe = read_object(output / "reload_probe.json")
    model_path = output / MODEL_NAME
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
    )
    if model.config.model_type != "qwen3" or tokenizer.eos_token_id != probe["eos_id"]:
        raise RuntimeError("reloaded model or tokenizer identity changed")
    if sha(model_path / "chat_template.jinja") != probe["template_sha256"]:
        raise RuntimeError("reloaded template differs")
    logits = fingerprint(torch, model, probe["ids"])
    reference = torch.tensor(probe["logits"])
    torch.testing.assert_close(logits, reference, atol=probe["atol"], rtol=probe["atol"])
    generation = {}
    if "full_prompt_ids" in probe:
        ids = torch.tensor([probe["full_prompt_ids"]])
        with torch.inference_mode():
            result = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                    max_new_tokens=16, eos_token_id=probe["stop_ids"],
                                    pad_token_id=tokenizer.pad_token_id)
        suffix = result[0, ids.shape[1]:].tolist()
        generation = {"reload_generated_tokens": len(suffix), "reload_generation_ids_sha256": stable_hash(suffix)}
        if not suffix:
            raise RuntimeError("reloaded model produced no generated token")
    return {**generation, "independent_process": True, "cpu_reload": True, "device": "cpu",
            "compared_logits": logits.numel(), "max_abs_delta": float((logits - reference).abs().max().item())}


def git_identity():
    def git(*args):
        process = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, encoding="utf-8", check=False)
        return process.stdout.strip() if process.returncode == 0 else None

    root = git("rev-parse", "--show-toplevel")
    if root is None or Path(root).resolve() != REPO:
        return {"commit": None, "branch": None, "dirty": None}
    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
            "dirty": bool(status) if status is not None else None}


def install_adapter(model, config):
    from peft import LoraConfig, TaskType, get_peft_model

    output_layer = model.get_output_embeddings()
    import torch
    expected = {name for name, layer in model.named_modules()
                if isinstance(layer, torch.nn.Linear) and layer is not output_layer}
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, **config))
    targets = {name.removeprefix("base_model.model.") for name, layer in model.named_modules()
               if hasattr(layer, "lora_A")}
    if not expected or targets != expected:
        raise RuntimeError("PEFT did not select the expected all-linear Qwen3 module set")
    return model, sorted(targets)


def run_candidate(args, config, shared, candidate, splits, data, model_info, base_dir, template_path, out, toy):
    import torch
    import transformers

    started_at = datetime.now().astimezone().isoformat()
    seed = config["seed"]
    transformers.set_seed(seed)
    device = torch.device(args.device)
    if device.type == "cpu" and args.precision != "fp32":
        raise ValueError("use fp32 on CPU")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA runtime is unavailable")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("this CUDA device does not support bf16")
    if toy:
        torch.set_num_threads(1)
    template = template_path.read_text(encoding="utf-8-sig")
    tokenizer = transformers.AutoTokenizer.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False,
                                                           padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("tokenizer exposes neither padding nor EOS")
    encoded, retained, data_counts = encode_splits(splits, tokenizer, template, shared)
    profile = toy or args.profile
    if getattr(args, "base_dev", False) and config["candidates"][candidate]["method"] != "lora":
        raise ValueError("--base-dev requires a LoRA run")
    steps, expected_tokens = plan_batches(encoded["train"], shared, seed, profile)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        base_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32,
    ).to(device)
    if model.config.model_type != "qwen3" or shared["max_sequence_length"] > model.config.max_position_embeddings:
        raise ValueError("local model must implement Qwen3 with sufficient context capacity")
    original_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    settings = config["candidates"][candidate]
    if settings["method"] == "lora":
        model, targets = install_adapter(model, config["lora"])
    else:
        model.requires_grad_(True)
        targets = []
    parameters = dict(model.named_parameters())
    trainable = {name for name, parameter in parameters.items() if parameter.requires_grad}
    if not trainable or (settings["method"] == "lora" and any(".lora_" not in name for name in trainable)):
        raise RuntimeError("adapter parameter freeze check failed")
    if settings["method"] == "full" and len(trainable) != len(parameters):
        raise RuntimeError("at least one full-parameter tensor is frozen")
    trainable_count = sum(parameters[name].numel() for name in trainable)
    del parameters
    probe_ids = list(encoded["dev"][0].prompt_ids[:24])
    before = fingerprint(torch, model, probe_ids)
    out.mkdir(parents=True, exist_ok=False)
    if getattr(args, "base_dev", False):
        # A freshly initialized PEFT adapter is a no-op, but disable it explicitly for Base.
        with model.disable_adapter():
            baseline = dev_metrics(torch, transformers, model, tokenizer, template, retained["dev"], shared,
                                   out / "base_dev_predictions.jsonl")
        write_object(out / "base_dev.json", baseline)
    report = train_model(torch, model, encoded["train"], steps, tokenizer, shared,
                         settings["learning_rate"], device, args.precision)
    if report["assistant_loss_tokens"] != expected_tokens:
        raise RuntimeError("actual supervision differs from the planned paired budget")
    fitted = fingerprint(torch, model, probe_ids)
    update = float((before - fitted).abs().max().item())
    if not update:
        raise RuntimeError("optimizer update left the probe unchanged")
    if settings["method"] == "lora":
        model.save_pretrained(out / "adapter", safe_serialization=True)
        model = model.merge_and_unload(safe_merge=True)

    exported = fingerprint(torch, model, probe_ids)
    tolerance = 2e-6 if toy else 2e-4
    torch.testing.assert_close(exported, fitted, atol=tolerance, rtol=tolerance)
    dev = dev_metrics(torch, transformers, model, tokenizer, template, retained["dev"], shared,
                      out / "dev_predictions.jsonl")
    artifact = out / MODEL_NAME
    model.save_pretrained(artifact, safe_serialization=True)
    tokenizer.chat_template = template
    tokenizer.save_pretrained(artifact)
    (artifact / "chat_template.jinja").write_bytes(template_path.read_bytes())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    write_object(out / "reload_probe.json", {"ids": probe_ids, "logits": exported.tolist(),
                                            "eos_id": tokenizer.eos_token_id, "atol": tolerance,
                                            "full_prompt_ids": list(encoded["dev"][0].prompt_ids),
                                            "stop_ids": sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}),
                                            "template_sha256": sha(template_path)})
    child_env = {**os.environ, "PYTHONUTF8": "1"}
    child = subprocess.run([sys.executable, __file__, "reload", "--output", str(out)], check=True,
                           stdout=subprocess.PIPE, encoding="utf-8", errors="replace", env=child_env)
    independent = json_object(child.stdout)
    files = {path.relative_to(out).as_posix(): sha(path) for directory in [artifact, out / "adapter"]
             if directory.exists() for path in sorted(directory.rglob("*")) if path.is_file()}
    packages = {}
    for name in ("torch", "transformers", "peft", "safetensors", "accelerate"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    outcome = {"scope": TOY if toy else "LOCAL_METRIC", "status": "PASS", "experiment_id": candidate,
               "owner": os.environ.get("STA324_RUN_OWNER", "unspecified").strip() or "unspecified", "run_id": out.name, "git": git_identity(), "started_at": started_at,
               "completed_at": datetime.now().astimezone().isoformat(), "runner_sha256": sha(Path(__file__)),
               "config_sha256": sha(args.config), "seed": seed, "mode": "profile" if profile else "budget",
               "model": model_info, "candidate": settings, "shared": shared,
               "data": {"prepared_manifest_sha256": data["prepared_manifest_sha256"], "source_sha256": data["source_sha256"],
                        "archive_sha256": data.get("archive_sha256"), "scope": data["scope"],
                        "status": data.get("status"), "splits": data["splits"], "rows": data_counts},
               "runtime": {"device": str(device), "precision": args.precision, "cuda": torch.version.cuda,
                           "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                           "python": sys.version.split()[0], "packages": packages},
               "training": {**report, "trainable_parameters": trainable_count, "base_parameters": original_parameter_count,
                            "adapter_targets": targets, "planned_assistant_tokens": expected_tokens,
                            "batch_plan_sha256": stable_hash(steps),
                            "assistant_labels_sha256": label_hash(encoded["train"]),
                            "probe_change_max_abs": update},
               "dev": dev, "formal_evaluation": "NOT_RUN",
               "export": {"format": "standalone Transformers safetensors",
                          "max_merge_logit_delta": float((exported - fitted).abs().max().item()),
                          "artifact_files": files, "reload_probe_sha256": sha(out / "reload_probe.json"), **independent}}
    write_object(out / "run_manifest.json", outcome)
    return outcome


def compare(paths):
    reports = [read_object(path / "run_manifest.json") for path in paths]
    if len(reports) != len(EXPERIMENTS) or {item["experiment_id"] for item in reports} != set(EXPERIMENTS):
        raise ValueError("supply one completed run per paired candidate")

    def controls(report):
        return [report[field] for field in ("scope", "status", "config_sha256", "runner_sha256", "seed", "mode", "model",
                                            "shared", "data", "runtime")] + [
            report["training"][field] for field in ("input_tokens", "assistant_loss_tokens", "batch_plan_sha256",
                                                     "assistant_labels_sha256", "optimizer_steps")
        ]

    expected = controls(reports[0])
    if reports[0]["status"] != "PASS" or any(controls(report) != expected for report in reports[1:]):
        raise ValueError("paired runs do not share the same data, runtime, configuration or assistant-token plan")
    ranking = [{"experiment_id": item["experiment_id"], "correct": item["dev"]["overall"]["correct"],
                "total": item["dev"]["overall"]["total"],
                "answer_extraction_rate": item["dev"]["overall"]["answer_extraction_rate"]} for item in reports]
    ranking.sort(key=lambda result: (-result["correct"], -result["answer_extraction_rate"], result["experiment_id"]))
    top = ranking[0]
    ties = [item["experiment_id"] for item in ranking if
            (item["correct"], item["answer_extraction_rate"]) == (top["correct"], top["answer_extraction_rate"])]
    eligible = reports[0]["scope"] != TOY and reports[0]["mode"] == "budget"
    return {"scope": reports[0]["scope"], "shared_assistant_tokens": reports[0]["training"]["assistant_loss_tokens"],
            "matched_labels_order_budget_and_runtime": True, "internal_dev_ranking": ranking, "ties": ties,
            "selected_candidate": top["experiment_id"] if eligible and top["correct"] > 0 and len(ties) == 1 else None,
            "formal_evaluation": "NOT_RUN"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "smoke"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, default=REPO / "config" / "sc_sft.json")
        command.add_argument("--output", type=Path, required=True)
        if name == "train":
            for key in ("prepared", "model-dir", "template", "course-approval", "model-approval"):
                command.add_argument(f"--{key}", type=Path, required=True)
            command.add_argument("--experiment", required=True, choices=EXPERIMENTS)
            command.add_argument("--device", required=True, choices=("cpu", "cuda"))
            command.add_argument("--precision", required=True, choices=("fp32", "bf16", "fp16"))
            command.add_argument("--profile", action="store_true")
            command.add_argument("--base-dev", action="store_true", help="score the untrained LoRA base on identical dev rows")
    commands.add_parser("reload").add_argument("--output", type=Path, required=True)
    commands.add_parser("compare").add_argument("runs", type=Path, nargs=4)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HUB_DISABLE_PROGRESS_BARS="1",
                      TOKENIZERS_PARALLELISM="false")
    try:
        if args.command == "reload":
            result = reload_export(args.output)
        elif args.command == "compare":
            result = compare(args.runs)
        elif args.command == "smoke":
            from sc_sft_fixture import smoke

            args.device, args.precision = "cpu", "fp32"
            result = smoke(args, sys.modules[__name__])
        else:
            config, shared = load_config(args.config, toy=False)
            splits, data = load_splits(args.prepared, args.course_approval)
            model_info = verify_base(args.model_dir, args.template, args.model_approval)
            result = run_candidate(args, config, shared, args.experiment, splits, data, model_info, args.model_dir,
                                   args.template, args.output, toy=False)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    except subprocess.CalledProcessError:
        parser.error("independent export reload failed")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
