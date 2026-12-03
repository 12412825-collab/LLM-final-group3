"""Train the four STA324 SFT candidates with a shared assistant-token plan."""

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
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
from sta324.sc_sft_diagnostics import (ANSWER, MASK, RAW_BODY, REASONING, LossAudit, classify_end,
                                      configured_stop_ids, parameter_delta, probe_stops, shifted_objective,
                                      snapshot_parameters, trajectory_metrics, validate_labeled_sequence)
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


def verify_initial_checkpoint(run, expected, base, data):
    if not verified_hash(expected):
        raise ValueError("continuation requires the exact parent training manifest SHA-256")
    manifest_path = run / "run_manifest.json"
    if sha(manifest_path) != expected:
        raise ValueError("continuation parent manifest differs from its pinned SHA-256")
    manifest = read_object(manifest_path)
    if (manifest.get("status") != "PASS" or manifest.get("scope") != "LOCAL_METRIC"
            or manifest["model"] != base or manifest["data"].get("status") != "DATA_PROVENANCE_VERIFIED"
            or manifest["data"].get("archive_sha256") != data.get("archive_sha256")
            or not manifest["export"].get("independent_process") or not manifest["export"].get("cpu_reload")):
        raise ValueError("continuation requires a verified same-Base, same-course export with independent CPU reload")
    artifact = run / MODEL_NAME
    expected_artifact = {key: value for key, value in manifest["export"]["artifact_files"].items()
                         if key.startswith(MODEL_NAME + "/")}
    observed_artifact = {path.relative_to(run).as_posix(): sha(path) for path in artifact.rglob("*")
                         if path.is_file() and not path.is_symlink()}
    if (expected_artifact != observed_artifact or f"{MODEL_NAME}/model.safetensors" not in observed_artifact
            or observed_artifact.get(f"{MODEL_NAME}/chat_template.jinja") != base["template_sha256"]):
        raise ValueError("continuation parent files differ from independently reloaded export")
    binding = {"experiment_id": manifest["experiment_id"], "manifest_sha256": expected,
               "weights_sha256": observed_artifact[f"{MODEL_NAME}/model.safetensors"]}
    prepared = manifest["data"].get("prepared_manifest_sha256")
    if verified_hash(prepared):
        binding["prepared_manifest_sha256"] = prepared
    elif (manifest["data"].get("paired_n1") is True
          and manifest.get("rationale_review", {}).get("arm") == "control"
          and verified_hash(manifest["data"].get("old_arm_deterministic_replay_sha256"))
          and verified_hash(manifest.get("training_examples_sha256"))
          and verified_hash(manifest.get("termination_targets", {}).get("identity_sha256"))):
        binding["training_examples_sha256"] = manifest["training_examples_sha256"]
        binding["deterministic_replay_sha256"] = manifest["data"]["old_arm_deterministic_replay_sha256"]
        binding["encoded_labels_sha256"] = manifest["termination_targets"]["identity_sha256"]
    else:
        raise ValueError("verified parent has no supported training-data identity")
    return artifact, binding


@dataclass(frozen=True)
class Example:
    input_ids: tuple
    labels: tuple
    prompt_ids: tuple
    assistant_tokens: int
    target_kinds: tuple = ()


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
    kinds = (MASK,) * len(prompt_ids) + (RAW_BODY,) * (len(tokens) - 1) + (classify_end(tokenizer, tokens[-1]),)
    return Example(prompt_ids + tokens, (-100,) * len(prompt_ids) + tokens, prompt_ids, len(tokens), kinds)


def encode_row(row, tokenizer, template, end_supervision="template"):
    messages = [{"role": "user", "content": row["question"]}]
    prompt = tokenizer.apply_chat_template(messages, chat_template=template, tokenize=False, add_generation_prompt=True)
    prompt_ids = tuple(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    if "completion" in row:
        # This in-memory path is used by the separately audited continuation replay. The split loader rejects it.
        if end_supervision != "template":
            raise ValueError("a raw audited continuation cannot use modified stop targets")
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
    answer_start = full.rfind(boxed, len(prompt), offsets[stop_position][0])
    if answer_start < len(prompt):
        raise ValueError("cannot locate the final verified answer before the assistant stop")
    kinds = ((MASK,) * loss_start
             + tuple(ANSWER if end > answer_start else REASONING for _, end in offsets[loss_start:stop_position])
             + (classify_end(tokenizer, full_ids[stop_position]),)
             + (MASK,) * (len(full_ids) - stop_position - 1))
    if end_supervision == "dual-stop":
        verified_stops = configured_stop_ids(tokenizer)
        if len(verified_stops) != 2 or full_ids[stop_position] != verified_stops[0]:
            raise ValueError("dual-stop requires a verified native turn-end target and a distinct document end")
    result = Example(full_ids, labels, prompt_ids, sum(kind != MASK for kind in kinds), kinds)
    validate_labeled_sequence(result)
    return result


def encode_splits(splits, tokenizer, template, shared, *, end_supervision="template"):
    encoded = {}
    retained = {}
    counts = {}
    for split in ("train", "dev"):
        retained[split], encoded[split] = [], []
        for number, row in enumerate(splits[split], 1):
            try:
                entry = encode_row(row, tokenizer, template, end_supervision)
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


def select_answer_style(splits, style):
    train = splits["train"]
    if style != "prepared" and any("completion" in row for row in train):
        raise ValueError("an audited raw completion may only use its prepared style")
    if style == "short":
        train = [{key: value for key, value in row.items() if key != "rationale"} for row in train]
    counts = Counter("raw" if "completion" in row else "cot" if row.get("rationale", "").strip() else "short"
                     for row in train)
    if style == "cot" and set(counts) != {"cot"}:
        raise ValueError("cot style requires a verified rationale in every prepared train row")
    if style == "mix" and set(counts) != {"short", "cot"}:
        raise ValueError("mix style requires a prepared cohort containing both verified styles")
    return {**splits, "train": train}, dict(counts)


def solo_release_binding(data, model_info, style, *, plan_only):
    release_status = data.get("release_status", data.get("status"))
    expected_styles = {"d1-short": "short", "d2-compact": "cot", "mixed": "mix"}
    if (release_status != "AUDITED_DATA_ONLY_TRAIN_VIEWS" or data.get("ready") is not True
            or data.get("scope") != "COURSE_SOURCE_VERIFIED" or data.get("usage") != "training"
            or not verified_hash(data.get("archive_sha256")) or not verified_hash(data.get("prepared_manifest_sha256"))):
        raise ValueError("a pinned final Solo release is required")
    if data.get("variant") not in expected_styles or style not in {"prepared", expected_styles[data["variant"]]}:
        raise ValueError("answer style must preserve the published Solo train view")
    token_fingerprints = data["tokenizer_sha256"]
    approved_files = model_info["files"]
    mismatches = sorted(name for name, digest in token_fingerprints.items() if approved_files.get(name) != digest)
    same_template = data["course_template_sha256"] == model_info["template_sha256"]
    verified = len(token_fingerprints) == 6 and not mismatches and same_template
    if not verified and not plan_only:
        raise ValueError("Solo optimization requires the exact release tokenizer and course-template bytes")
    return {"status": "DATA_PROVENANCE_VERIFIED" if verified and not plan_only else release_status,
            "release_status": release_status, "release_tokenizer_and_template_verified": verified,
            "release_tokenizer_mismatch_files": mismatches, "release_template_match": same_template}


def plan_batches(examples, shared, seed, profile, *, one_pass=False):
    if one_pass and profile:
        raise ValueError("one-pass exposure is distinct from a fixed-step profile")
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
                if one_pass:
                    raise ValueError("the assistant-token ceiling cannot fit the requested one-pass exposure")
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
        if one_pass:
            return append_pending()


def batch_tensors(torch, examples, pad_id, device):
    width = max(len(item.input_ids) for item in examples)
    padding = [width - len(item.input_ids) for item in examples]
    input_ids = [item.input_ids + (pad_id,) * pad for item, pad in zip(examples, padding, strict=True)]
    attention = [(1,) * len(item.input_ids) + (0,) * pad for item, pad in zip(examples, padding, strict=True)]
    labels = [item.labels + (-100,) * pad for item, pad in zip(examples, padding, strict=True)]
    return {key: torch.tensor(value, dtype=torch.long, device=device) for key, value in
            (("input_ids", input_ids), ("attention_mask", attention), ("labels", labels))}


def parse_reasoning_weight(value):
    try:
        ratio = Fraction(value)
    except (ValueError, ZeroDivisionError, TypeError) as error:
        raise ValueError("reasoning weight must be a positive rational at most 1") from error
    if not 0 < ratio <= 1:
        raise ValueError("reasoning weight must be a positive rational at most 1")
    return ratio


def effective_weight_ticks(samples, ratio):
    ticks = 0
    for sample in samples:
        reasoning = sample.target_kinds.count(REASONING)
        if not 0 <= reasoning <= sample.assistant_tokens:
            raise ValueError("reasoning targets exceed shifted assistant labels")
        ticks += reasoning * ratio.numerator + (sample.assistant_tokens - reasoning) * ratio.denominator
    if ticks <= 0:
        raise ValueError("each optimizer step needs positive total effective supervision")
    return ticks


def weighted_objective_sum(objective, kinds, ratio):
    reasoning = kinds.eq(REASONING)
    return objective[reasoning].sum() * ratio.numerator + objective[~reasoning].sum() * ratio.denominator


def train_model(torch, model, examples, steps, tokenizer, settings, learning_rate, device, precision, *,
                audit_loss=False, audit_update_step=None, checkpoint=None, end_supervision="template",
                reasoning_weight=1):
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
    objective_steps = []
    ratio = parse_reasoning_weight(reasoning_weight)
    weighted = ratio != 1
    marginal = end_supervision == "dual-stop"
    loss_audit = LossAudit() if audit_loss or marginal or weighted else None
    stop_ids = configured_stop_ids(tokenizer) if loss_audit is not None else ()
    update_audit = None
    checkpoint_seconds = 0.0
    for step_index, batches in enumerate(steps, 1):
        batch_examples = [[examples[index] for index in batch] for batch in batches]
        step_tokens = sum(sample.assistant_tokens for batch in batch_examples for sample in batch)
        step_ticks = (effective_weight_ticks((sample for batch in batch_examples for sample in batch), ratio)
                      if weighted else step_tokens)
        step_objective = 0.0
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
                if loss_audit is None:
                    loss = model(**tensors, use_cache=False).loss
                else:
                    output = model(input_ids=tensors["input_ids"], attention_mask=tensors["attention_mask"],
                                   use_cache=False)
            if loss_audit is not None:
                classified = shifted_objective(torch, output.logits, examples_in_batch, tensors, stop_ids,
                                               marginal=marginal)
                loss = classified[1].mean()
                if weighted:
                    weighted_sum = weighted_objective_sum(classified[1], classified[2], ratio)
                loss_audit.update(classified, examples_in_batch, tensors)
                del output, classified
            if not torch.isfinite(loss).item():
                raise RuntimeError("nonfinite training loss")
            backward_loss = weighted_sum / step_ticks if weighted else loss * (actual_tokens / step_tokens)
            scale.scale(backward_loss).backward()
            if audit_loss or weighted:
                step_objective += float(backward_loss.detach().item())
            losses.append((float(loss.detach().item()), actual_tokens))
        scale.unscale_(optimizer)
        gradient = torch.nn.utils.clip_grad_norm_(trainable, settings["max_grad_norm"], error_if_nonfinite=True,
                                                   foreach=False)
        gradient_norms.append(float(gradient.item()))
        if gradient_norms[-1] == 0:
            raise RuntimeError("zero aggregate gradient")
        if audit_loss or weighted:
            objective_steps.append({"optimizer_step": step_index, "assistant_loss_tokens": step_tokens,
                                    "effective_token_weight_sum": step_ticks / ratio.denominator,
                                    "normalized_training_objective": step_objective,
                                    "pre_clip_gradient_l2": gradient_norms[-1],
                                    "learning_rate": optimizer.param_groups[0]["lr"]})
        snapshot = snapshot_parameters(trainable) if step_index == audit_update_step else None
        scale.step(optimizer)
        scale.update()
        if snapshot is not None:
            update_audit = {"optimizer_step": step_index, "learning_rate": optimizer.param_groups[0]["lr"],
                            "pre_clip_gradient_l2": gradient_norms[-1], **parameter_delta(torch, trainable, snapshot)}
            del snapshot
        if checkpoint is not None:
            at_checkpoint = time.perf_counter()
            checkpoint(step_index, loss_tokens_sum, model)
            checkpoint_seconds += time.perf_counter() - at_checkpoint
    duration = time.perf_counter() - started
    return {"optimizer_steps": len(steps), "input_tokens": input_tokens, "assistant_loss_tokens": loss_tokens_sum,
            "training_wall_clock_seconds": duration, "assistant_tokens_per_second": loss_tokens_sum / duration,
            "checkpoint_callback_seconds": checkpoint_seconds,
            "training_excluding_checkpoint_callbacks_seconds": duration - checkpoint_seconds,
            "train_loss_token_weighted": sum(loss * count for loss, count in losses) / loss_tokens_sum,
            "training_objective": {
                "reasoning_weight": str(ratio), "all_other_active_targets": 1,
                "normalization": "total_effective_weight_per_optimizer_step",
                "effective_token_weight_sum": sum(row["effective_token_weight_sum"] for row in objective_steps),
                "steps": objective_steps,
            } if objective_steps else None,
            "gradient_norm_min": min(gradient_norms), "gradient_norm_max": max(gradient_norms),
            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "loss_audit": loss_audit.summary() if loss_audit is not None else None, "update_audit": update_audit}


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
        try:
            process = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, encoding="utf-8", check=False)
        except FileNotFoundError:
            return None
        return process.stdout.strip() if process.returncode == 0 else None

    root = git("rev-parse", "--show-toplevel")
    if root is None or Path(root).resolve() != REPO:
        empty = {"commit": None, "branch": None, "dirty": None}
        try:
            from sta324.sc_source import archive_identity
        except ModuleNotFoundError as error:
            if error.name != "sta324.sc_source":
                raise
            return empty
        return archive_identity(REPO) or empty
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
    source_identity = git_identity()
    seed = config["seed"]
    transformers.set_seed(seed)
    device = torch.device(args.device)
    plan_only = getattr(args, "plan_only", False)
    if not plan_only:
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
    style = getattr(args, "answer_style", "prepared")
    end_supervision = getattr(args, "end_supervision", "template")
    data_kind = getattr(args, "data_kind", "prepared")
    release = solo_release_binding(data, model_info, style, plan_only=plan_only) if data_kind == "solo" else {}
    manifest_experiment = getattr(args, "experiment_id", None) or candidate
    if not re.fullmatch(r"SC-[A-Za-z0-9-]+", manifest_experiment):
        raise ValueError("experiment ID must start with SC-")
    initialization = base_dir
    parent = getattr(args, "initial_checkpoint_run", None)
    parent_sha = getattr(args, "initial_checkpoint_manifest_sha256", None)
    if (parent is None) != (parent_sha is None):
        raise ValueError("continuation requires a parent run and its pinned training manifest")
    parent_binding = None
    if parent is not None:
        if toy or data_kind != "prepared" or config["candidates"][candidate]["method"] != "lora":
            raise ValueError("checkpoint continuation uses LoRA on a verified prepared course split")
        initialization, parent_binding = verify_initial_checkpoint(parent, parent_sha, model_info, data)
    splits, style_counts = select_answer_style(splits, style)
    encoded, retained, data_counts = encode_splits(splits, tokenizer, template, shared,
                                                   end_supervision=end_supervision)
    if release and not plan_only and any(info["excluded_overlength"] for info in data_counts.values()):
        raise ValueError("Solo training configuration would exclude rows from the frozen train/dev views")
    profile = toy or args.profile
    one_pass = getattr(args, "one_pass", False)
    reasoning_weight = parse_reasoning_weight(getattr(args, "reasoning_weight", 1))
    if one_pass and data_counts["train"]["excluded_overlength"]:
        raise ValueError("one-pass exposure requires every frozen train row to fit")
    steps, expected_tokens = plan_batches(encoded["train"], shared, seed, profile, one_pass=one_pass)
    audit_step = getattr(args, "audit_update_step", None)
    checkpoint_steps = set(getattr(args, "checkpoint_step", ()))
    stop_probe_limit = getattr(args, "stop_probe_limit", 0)
    stop_probe_cap = getattr(args, "stop_probe_max_new_tokens", 128)
    if audit_step is not None and not 1 <= audit_step <= len(steps):
        raise ValueError("audit update step is outside the actual optimizer step plan")
    if any(not 1 <= step < len(steps) for step in checkpoint_steps):
        raise ValueError("checkpoint steps must precede the final exported step")
    if (not 0 <= stop_probe_limit <= len(retained["dev"])
            or (stop_probe_limit and not 1 <= stop_probe_cap <= shared["dev_max_new_tokens"])):
        raise ValueError("stop probe must be bounded by retained internal dev and its decode cap")
    architecture = {"answer_style": style, "train_styles": style_counts, "end_supervision": end_supervision,
                     "reasoning_weight": str(reasoning_weight), "one_pass": one_pass,
                    "data_kind": data_kind,
                    "ordered_train_input_sha256": stable_hash([row["id"] for row in retained["train"]]),
                    "sample_exposure_order_sha256": stable_hash([
                        retained["train"][index]["id"] for step in steps for batch in step for index in batch
                    ])}
    if parent_binding is not None:
        architecture["initial_checkpoint"] = parent_binding
    data_report = {"prepared_manifest_sha256": data["prepared_manifest_sha256"], "source_sha256": data["source_sha256"],
                   "archive_sha256": data.get("archive_sha256"), "scope": data["scope"], "status": data.get("status"),
                   "splits": data["splits"], "rows": data_counts}
    data_report.update({key: data[key] for key in (
        "selection", "view", "paired_questions_sha256", "train_rows_sha256", "regression_dev_sha256",
        "dev_kind", "ordered_pool_sha256", "usage", "variant", "source_manifest_sha256", "release_status",
        "release_evidence_sha256", "approval_sha256", "collator_receipt_sha256",
    ) if key in data})
    data_report.update(release)
    plan_report = {"planned_assistant_tokens": expected_tokens, "batch_plan_sha256": stable_hash(steps),
                   "assistant_labels_sha256": label_hash(encoded["train"]),
                   "ordered_dev_ids_sha256": stable_hash([row["id"] for row in retained["dev"]]),
                   "training_examples_exposed": sum(len(batch) for step in steps for batch in step)}
    if reasoning_weight != 1:
        planned_weights = [effective_weight_ticks((encoded["train"][index] for batch in step for index in batch),
                                                   reasoning_weight) for step in steps]
        plan_report["planned_effective_weight"] = {"ticks_by_optimizer_step": planned_weights,
                                                    "tick_denominator": reasoning_weight.denominator}
    if plan_only:
        out.mkdir(parents=True, exist_ok=False)
        planned = {"status": "PLAN_ONLY", "scope": "LOCAL PLAN / NOT TRAINED", "experiment_id": manifest_experiment,
                   "git": source_identity, "config_sha256": sha(args.config), "model": model_info,
                    "seed": seed, "mode": "profile" if profile else "one_pass" if one_pass else "budget", "shared": shared,
                   "architecture": architecture, "data": data_report, "optimizer_steps": len(steps), **plan_report}
        write_object(out / "plan_manifest.json", planned)
        return planned
    model = transformers.AutoModelForCausalLM.from_pretrained(
        initialization, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32,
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
    trajectory = None
    if stop_probe_limit:
        stops = configured_stop_ids(tokenizer)
        if not stops:
            raise ValueError("verified tokenizer supplies no stop token for trajectory audit")
        trajectory_rows = tuple(retained["dev"][:stop_probe_limit])
        trajectory_examples = tuple(encoded["dev"][:stop_probe_limit])
        trajectory_dir = out / "trajectory"
        trajectory_dir.mkdir()
        trajectory = {"scope": "internal dev diagnostic only", "rows": stop_probe_limit,
                      "diagnostic_set_sha256": stable_hash([
                          (row["id"], row["question"], row["answer"], example.prompt_ids)
                          for row, example in zip(trajectory_rows, trajectory_examples, strict=True)
                      ]), "decode": {"do_sample": False, "num_beams": 1, "num_return_sequences": 1,
                                     "max_new_tokens": stop_probe_cap, "eos_token_ids": sorted(stops)}, "steps": []}

    def run_checkpoint_probe(step, tokens_seen, current_model, source):
        if trajectory is None:
            return None
        name = f"step-{step:06d}"
        trace = out / "stop_probes.jsonl" if source == "final_export" else trajectory_dir / f"{name}.jsonl"
        metrics_path = trajectory_dir / f"{name}.metrics.json"
        started = time.perf_counter()
        traces = probe_stops(torch, transformers, current_model, tokenizer, trajectory_rows,
                             trajectory_examples, stops, stop_probe_limit, stop_probe_cap)
        metrics = trajectory_metrics(trajectory_rows, traces)
        _write_predictions(trace, traces)
        details = {"optimizer_step": step, "assistant_loss_tokens": tokens_seen, "checkpoint": source,
                   "diagnostic_set_sha256": trajectory["diagnostic_set_sha256"], "decode": trajectory["decode"],
                   "trace_path": trace.relative_to(out).as_posix(), "trace_sha256": sha(trace),
                   **metrics, "probe_wall_clock_seconds": time.perf_counter() - started}
        write_object(metrics_path, details)
        record = {**details, "metrics_path": metrics_path.relative_to(out).as_posix(), "metrics_sha256": sha(metrics_path)}
        trajectory["steps"].append(record)
        return record

    if stop_probe_limit:
        with model.disable_adapter() if settings["method"] == "lora" else nullcontext():
            run_checkpoint_probe(0, 0, model, "initial_checkpoint" if parent_binding else "base")
    if getattr(args, "base_dev", False):
        # A freshly initialized PEFT adapter is a no-op, but disable it explicitly for Base.
        with model.disable_adapter() if settings["method"] == "lora" else nullcontext():
            baseline = dev_metrics(torch, transformers, model, tokenizer, template, retained["dev"], shared,
                                   out / "base_dev_predictions.jsonl")
        write_object(out / "base_dev.json", baseline)
    intermediate = []

    def save_checkpoint(step, tokens_seen, current_model):
        if step not in checkpoint_steps:
            return
        path = out / "intermediate" / f"step-{step:06d}"
        current_model.save_pretrained(path, safe_serialization=True)
        tokenizer.chat_template = template
        tokenizer.save_pretrained(path)
        (path / "chat_template.jinja").write_bytes(template_path.read_bytes())
        checkpoint_record = {"optimizer_step": step, "assistant_loss_tokens": tokens_seen,
                             "path": path.relative_to(out).as_posix(),
                             "format": "adapter" if settings["method"] == "lora" else "full_weights",
                             "files": {file.name: sha(file) for file in sorted(path.iterdir()) if file.is_file()}}
        step_probe = run_checkpoint_probe(step, tokens_seen, current_model, "intermediate_checkpoint")
        if step_probe is not None:
            checkpoint_record["trajectory_metrics_sha256"] = step_probe["metrics_sha256"]
        intermediate.append(checkpoint_record)

    report = train_model(torch, model, encoded["train"], steps, tokenizer, shared,
                         settings["learning_rate"], device, args.precision,
                         audit_loss=getattr(args, "audit_loss", False), audit_update_step=audit_step,
                         checkpoint=save_checkpoint if checkpoint_steps else None, end_supervision=end_supervision,
                         reasoning_weight=reasoning_weight)
    if report["assistant_loss_tokens"] != expected_tokens:
        raise RuntimeError("actual supervision differs from the planned paired budget")
    if reasoning_weight != 1:
        actual = report["training_objective"]["steps"]
        if len(actual) != len(planned_weights) or any(row["effective_token_weight_sum"] != ticks / reasoning_weight.denominator
                                                     for row, ticks in zip(actual, planned_weights, strict=True)):
            raise RuntimeError("actual weighted supervision differs from the frozen optimizer-step plan")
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
    final_probe = run_checkpoint_probe(report["optimizer_steps"], report["assistant_loss_tokens"], model, "final_export")
    if final_probe is not None:
        dev["stop_probe"] = {"rows": stop_probe_limit, "cap": stop_probe_cap, "sha256": final_probe["trace_sha256"],
                             "scope": "internal dev diagnostic only"}
        dev["trajectory"] = trajectory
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
    scope = TOY if toy else "LOCAL_DIAGNOSTIC / NOT OFFICIAL" if data_kind == "d0" else "LOCAL_METRIC"
    outcome = {"scope": scope, "status": "PASS", "experiment_id": manifest_experiment,
               "owner": os.environ.get("STA324_RUN_OWNER", "unspecified").strip() or "unspecified", "run_id": out.name, "git": source_identity, "started_at": started_at,
               "completed_at": datetime.now().astimezone().isoformat(), "runner_sha256": sha(Path(__file__)),
               "config_sha256": sha(args.config), "seed": seed,
               "mode": "profile" if profile else "one_pass" if one_pass else "budget",
               "model": model_info, "candidate": settings, "shared": shared,
               "architecture": {**architecture, "intermediate_checkpoints": intermediate}, "data": data_report,
               "runtime": {"device": str(device), "precision": args.precision, "cuda": torch.version.cuda,
                           "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                           "python": sys.version.split()[0], "packages": packages},
               "training": {**report, "trainable_parameters": trainable_count, "base_parameters": original_parameter_count,
                            "adapter_targets": targets, **plan_report, "probe_change_max_abs": update},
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


def load_training_data(args, seed):
    solo_values = (args.solo_variant, args.expected_prepared_sha256, args.frozen_dev_root)
    if args.data_kind == "solo":
        from sta324.sc_arch_data import load_solo_sft

        if any(value is None for value in solo_values) or args.train_limit is not None:
            raise ValueError("solo requires the release variant, pinned manifest and frozen dev root")
        return load_solo_sft(args.prepared, args.course_approval, variant=args.solo_variant,
                             expected_manifest_sha256=args.expected_prepared_sha256, dev_root=args.frozen_dev_root)
    if any(value is not None for value in solo_values):
        raise ValueError("solo release options require --data-kind solo")
    if args.data_kind == "d0":
        from sta324.sc_arch_data import load_d0_sft

        if args.train_limit is None or args.train_limit < 1:
            raise ValueError("a bounded D0 selection requires a positive --train-limit")
        return load_d0_sft(args.prepared, args.course_approval, limit=args.train_limit, seed=seed)
    if args.train_limit is not None:
        raise ValueError("--train-limit requires --data-kind d0")
    return load_splits(args.prepared, args.course_approval)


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
            command.add_argument("--experiment-id", help="optional distinct SC-* receipt ID using the selected config profile")
            command.add_argument("--initial-checkpoint-run", type=Path)
            command.add_argument("--initial-checkpoint-manifest-sha256")
            command.add_argument("--device", required=True, choices=("cpu", "cuda"))
            command.add_argument("--precision", required=True, choices=("fp32", "bf16", "fp16"))
            command.add_argument("--profile", action="store_true")
            command.add_argument("--one-pass", action="store_true", help="consume every frozen train example once")
            command.add_argument("--base-dev", action="store_true", help="score the untrained base on identical dev rows")
            command.add_argument("--answer-style", choices=("prepared", "short", "cot", "mix"), default="prepared")
            command.add_argument("--end-supervision", choices=("template", "dual-stop"), default="template")
            command.add_argument("--audit-loss", action="store_true", help="record actual shifted label masks and NLL by target kind")
            command.add_argument("--reasoning-weight", default="1", help="positive rational up to 1, applied only to reasoning targets")
            command.add_argument("--audit-update-step", type=int, help="measure the exact delta of all trainable parameters once")
            command.add_argument("--checkpoint-step", type=int, action="append", default=[])
            command.add_argument("--stop-probe-limit", type=int, default=0)
            command.add_argument("--stop-probe-max-new-tokens", type=int, default=128)
            command.add_argument("--plan-only", action="store_true", help="tokenize and freeze the comparison before training")
            command.add_argument("--data-kind", choices=("prepared", "d0", "solo"), default="prepared")
            command.add_argument("--train-limit", type=int)
            command.add_argument("--solo-variant", choices=("d1-short", "d2-compact", "mixed"))
            command.add_argument("--expected-prepared-sha256")
            command.add_argument("--frozen-dev-root", type=Path)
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
            splits, data = load_training_data(args, config["seed"])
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
