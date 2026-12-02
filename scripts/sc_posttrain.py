"""Collect, audit and train from private STA324 course training pools."""

import argparse
from importlib.metadata import version
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import sc_train
from sc_rollouts import verified_checkpoint
from sc_train import (BASE_ID, BASE_WEIGHTS_SHA256, MODEL_NAME, encode_row, fingerprint, install_adapter,
                      read_object, sha, train_model, verify_base)
from sta324.sc_arch_rollouts import (MAX_UPDATES, Generated, RolloutStore, audit, bounded_training_plan, canonical_answer,
                                    collect, completion_record, digest, generation_record, offline_reward, question_key,
                                    reviewed_training_rows, settings, text_hash)
from sta324.sc_question_identity import IDENTITY_VERSION, canonical_question_id, canonical_representatives


LORA = {"target_modules": "all-linear", "r": 32, "lora_alpha": 64, "lora_dropout": 0.05}
TRL_VERSION = "1.18.0"


def pool(args):
    from sta324 import sc_arch_data

    if args.source == "d0":
        return sc_arch_data.load_d0_pool(args.prepared, args.approval, limit=args.questions, seed=args.seed)
    if not args.pool_manifest_sha256:
        raise ValueError("a finalized Solo pool requires its externally reviewed manifest SHA-256")
    ledger = (args.output if args.action == 'collect' else args.rollouts) / 'rollouts.sqlite3'
    canonical = not ledger.is_file() or ledger_contract(ledger)['schema_version'] == 3
    return sc_arch_data.load_solo_pool(args.prepared, args.approval, limit=args.questions, seed=args.seed,
                                      expected_manifest_sha256=args.pool_manifest_sha256, canonical=canonical)


def checkpoint(args, source):
    if args.checkpoint_kind == "base":
        if (args.run or args.parent_prepared or args.parent_manifest_sha256
                or not (args.model_dir and args.model_approval and args.template)):
            raise ValueError("Base requires its local model, template and their approval")
        parent = verify_base(args.model_dir, args.template, args.model_approval)
        if source.get("course_template_sha256", parent["template_sha256"]) != parent["template_sha256"]:
            raise ValueError("Base template differs from the verified training release")
        return args.model_dir, args.template, {"kind": "base", **parent, "base_provenance": parent}
    if not args.run or args.model_dir or args.model_approval or args.template:
        raise ValueError("a selected SFT checkpoint requires its completed run directory")
    if args.checkpoint_kind == "solo-sft":
        return solo_checkpoint(args, source)
    if source["source_kind"] != "frozen_d0":
        from sta324.sc_arch_data import load_d0_pool

        if not args.parent_prepared:
            raise ValueError("supply the frozen D0 prepared input to bind independent parent lineage")
        _, d0 = load_d0_pool(args.parent_prepared, args.approval, limit=1, seed=args.seed)
        if d0["archive_sha256"] != source["archive_sha256"]:
            raise ValueError("parent and training pool have different course archives")
    else:
        d0 = source
    model_dir = verified_checkpoint(args.run, d0)
    template = model_dir / "chat_template.jinja"
    run = read_object(args.run / "run_manifest.json")
    if (run["data"]["archive_sha256"] != d0["archive_sha256"]
            or source.get("course_template_sha256", sha(template)) != sha(template)
            or args.parent_manifest_sha256 is not None and sha(args.run / "run_manifest.json") != args.parent_manifest_sha256
            or run["model"]["template_sha256"] != sha(template)):
        raise ValueError("D0 archive or chat template differs from its approval")
    return model_dir, template, {"kind": "d0", "manifest_sha256": sha(args.run / "run_manifest.json"),
                                 "template_sha256": sha(template), "base_id": run["model"]["base_id"],
                                 "base_provenance": run["model"],
                                 "prepared_manifest_sha256": d0["prepared_manifest_sha256"]}


def solo_checkpoint(args, source):
    if source["source_kind"] != "solo_data_v1" or args.parent_prepared or not args.parent_manifest_sha256:
        raise ValueError("Solo SFT requires the same final Solo release and a pinned parent run manifest")
    path = args.run / "run_manifest.json"
    if sha(path) != args.parent_manifest_sha256:
        raise ValueError("Solo SFT differs from the explicitly pinned run manifest")
    run = read_object(path)
    data, identity, export = run["data"], run["model"], run["export"]
    if (run["status"] != "PASS" or run["scope"] != "LOCAL_METRIC" or identity["base_id"] != BASE_ID
            or identity["files"]["model.safetensors"] != BASE_WEIGHTS_SHA256
            or data["archive_sha256"] != source["archive_sha256"]
            or data["prepared_manifest_sha256"] != source["prepared_manifest_sha256"]
            or data["status"] not in {"DATA_PROVENANCE_VERIFIED", source["status"]}
            or not export["independent_process"] or not export["cpu_reload"]):
        raise ValueError("Solo SFT lacks matching Base provenance or independent reload evidence")
    model_dir = args.run / MODEL_NAME
    template = model_dir / "chat_template.jinja"
    expected = {key: value for key, value in export["artifact_files"].items() if key.startswith(MODEL_NAME + "/")}
    files = {path.relative_to(args.run).as_posix(): sha(path) for path in model_dir.rglob("*") if path.is_file()}
    if (f"{MODEL_NAME}/model.safetensors" not in expected or files != expected
            or sha(template) != identity["template_sha256"]
            or source.get("course_template_sha256", sha(template)) != sha(template)):
        raise ValueError("Solo SFT artifact or chat template differs from its manifest")
    answer_style = run.get("architecture", {}).get("answer_style")
    return model_dir, template, {"kind": "solo-sft", "manifest_sha256": args.parent_manifest_sha256,
                                 "template_sha256": sha(template), "base_id": identity["base_id"],
                                 "base_provenance": identity, "answer_style": answer_style, "variant": data.get("variant"),
                                 "prepared_manifest_sha256": data["prepared_manifest_sha256"]}


def cuda_device(torch):
    if torch.cuda.device_count() != 1 or "RTX 5090" not in torch.cuda.get_device_name(0):
        raise ValueError("select exactly the assigned single RTX 5090 before running CUDA")
    if not torch.cuda.is_bf16_supported():
        raise ValueError("the selected device does not support bf16")
    return torch.device("cuda:0")


def local_tokenizer(model_dir, template):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    tokenizer.chat_template = template.read_text(encoding="utf-8-sig")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")})
    if eos != [151643, 151645] or tokenizer.pad_token_id != 151643:
        raise ValueError("verified Qwen3 tokenizer must expose the expected stop and pad IDs")
    return tokenizer, eos


def render_prompt(tokenizer, question):
    text = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                        add_generation_prompt=True)
    return text, tokenizer(text, add_special_tokens=False)["input_ids"]


def prompt_tokens(tokenizer, question):
    return render_prompt(tokenizer, question)[1]


def decode_completion(tokenizer, ids, eos):
    visible = ids[:-1] if ids and ids[-1] in eos else ids
    return tokenizer.decode(visible, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def raw_verifier(tokenizer, eos):
    def verify(question, sample):
        return (render_prompt(tokenizer, question) == (sample.prompt, sample.prompt_ids)
                and sample.raw_text == tokenizer.decode(sample.ids, skip_special_tokens=False,
                                                        clean_up_tokenization_spaces=False)
                and sample.text == decode_completion(tokenizer, sample.ids, eos))

    return verify


def model_sampler(model, tokenizer, eos, sampler, torch, device):
    from transformers import GenerationConfig

    if version("transformers").split(".", 1)[0] != "5":
        raise ValueError("the rollout sampler is verified against the Transformers v5 generation API")

    def generate(question, max_tokens, seed):
        prompt_text, prompt = render_prompt(tokenizer, question)
        if len(prompt) + max_tokens > model.config.max_position_embeddings:
            raise ValueError("prompt and requested completion exceed model context")
        ids = torch.tensor([prompt], device=device)
        config = GenerationConfig(max_new_tokens=max_tokens, do_sample=True, num_beams=1, num_return_sequences=1,
                                  temperature=sampler["temperature"], top_p=sampler["top_p"], top_k=0,
                                  eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
                                  min_new_tokens=0, use_cache=True)
        original_training = model.training
        original_generation_config = model.generation_config
        base_model = model.get_base_model() if hasattr(model, "peft_config") else model
        base_generation_config = base_model.generation_config
        # Transformers v5 merges unset fields from the checkpoint. Isolate that fallback with an explicit config.
        model.generation_config = config
        model.eval()
        try:
            devices = [device.index] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices), torch.inference_mode(), \
                    torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bool(devices)):
                torch.manual_seed(seed)
                result = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                        generation_config=config)
                completion = result[0, len(prompt):].cpu().tolist()
        finally:
            model.generation_config = original_generation_config
            base_model.generation_config = base_generation_config
            model.train(original_training)
        text = decode_completion(tokenizer, completion, eos)
        raw = tokenizer.decode(completion, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return Generated(prompt_text, prompt, completion, text, raw)

    return generate


def collect_run(args, rows, source, model_dir, template, parent):
    import torch
    from transformers import AutoModelForCausalLM

    delivery = settings(seed=args.seed, attempts=args.attempts, max_tokens=args.max_tokens,
                        token_budget=args.token_budget, temperature=args.temperature, top_p=args.top_p)
    device = cuda_device(torch)
    tokenizer, eos = local_tokenizer(model_dir, template)
    contract = {**delivery, "kind": "offline-rollouts", "schema_version": 2, "source": source,
                "checkpoint": recorded_parent(parent), "eos_ids": eos, "model_dtype": "bfloat16", "backend": "transformers",
                "seed_algorithm": "sha256-v1", "torch": torch.__version__, "transformers": version("transformers"),
                "generation_api": "transformers-v5-explicit-config", "use_checkpoint_generation_defaults": False}
    if source.get('question_identity') == IDENTITY_VERSION:
        contract.update(schema_version=3, question_identity=IDENTITY_VERSION)
    if args.output.exists() and not (args.output / "rollouts.sqlite3").is_file():
        raise ValueError("choose a new output directory or resume an existing rollout ledger")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    sampler = None

    def generate(question, max_tokens, seed):
        nonlocal sampler
        if sampler is None:
            model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False,
                                                        use_safetensors=True, dtype=torch.bfloat16).to(device)
            if model.config.model_type != "qwen3":
                raise ValueError("verified checkpoint must implement Qwen3")
            sampler = model_sampler(model, tokenizer, eos, delivery, torch, device)
        return sampler(question, max_tokens, seed)

    with RolloutStore(args.output / "rollouts.sqlite3", contract) as store:
        verify_raw = raw_verifier(tokenizer, eos)
        audit(rows, store, verify_raw=verify_raw)
        collect(rows, store, generate)
        report, _ = audit(rows, store, verify_raw=verify_raw)
    return {"status": "TRAIN_ROLLOUT_DIAGNOSTIC", "source": source["source_kind"],
            "generation_api": contract["generation_api"], "transformers": contract["transformers"],
            "checkpoint": parent["kind"], **report}


def ledger_contract(path):
    if not path.is_file():
        raise ValueError("private rollout ledger does not exist")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        row = db.execute("SELECT body FROM contract WHERE key=1").fetchone()
        if row is None:
            raise ValueError("private rollout ledger has no immutable contract")
        return json.loads(row[0])


def recorded_parent(parent):
    return {key: value for key, value in parent.items() if key != "base_provenance"}


def offline(args, rows, source, parent, model_dir, template):
    path = args.rollouts / "rollouts.sqlite3"
    contract = ledger_contract(path)
    if (contract["kind"] != "offline-rollouts" or contract["schema_version"] not in {2, 3} or contract["source"] != source
            or contract.get('question_identity') != source.get('question_identity')
            or contract["checkpoint"] != recorded_parent(parent)):
        raise ValueError("offline rollout data have different source or checkpoint lineage")
    tokenizer, eos = local_tokenizer(model_dir, template)
    if eos != contract["eos_ids"]:
        raise ValueError("rollout EOS configuration differs from the verified tokenizer")
    ledger_hash = sha(path)
    reward_rows = []
    export_attempt = reward_rows.append if getattr(args, "reward_ledger", None) is not None else None
    with RolloutStore(path, contract, readonly=True) as store:
        report, reviewable = audit(rows, store, verify_raw=raw_verifier(tokenizer, eos), on_reward=export_attempt,
                                   render_missing=lambda question: render_prompt(tokenizer, question))
    if sha(path) != ledger_hash:
        raise ValueError("the rollout ledger changed during offline verification")
    return {**report, "ledger_sha256": ledger_hash}, reviewable, reward_rows


def write_review_queue(path, rows, reviewable):
    by_id = {row["id"]: row for row in rows}
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for (qid, completion_hash), (record, _) in reviewable.items():
            stream.write(json.dumps({"question_id": qid, "question": by_id[qid]["question"],
                                     "reference": by_id[qid]["answer"], "completion": record["text"],
                                     "completion_sha256": completion_hash, "review_status": "pending"},
                                    ensure_ascii=False) + "\n")


def load_decisions(path):
    if not path.is_file():
        raise ValueError("reasoning decisions require a private, hash-bound review file")
    decisions_hash = sha(path)
    with path.open(encoding="utf-8-sig") as stream:
        decisions = [sc_train.json_object(line) for line in stream]
    if decisions_hash != sha(path):
        raise ValueError("reasoning reviews changed while loading")
    return decisions_hash, decisions


def attach_reviews(reward_rows, rows, reviewable, decisions):
    kept = {row["id"] for row in reviewed_training_rows(rows, reviewable, decisions)}
    by_id = {(row["question_id"], row["completion_sha256"]): row for row in decisions}
    for row in reward_rows:
        key = (row["question_id"], row["completion_sha256"])
        decision = by_id.get(key)
        if decision is None:
            continue
        row["reviewer"] = decision["reviewer"]
        row["review_strategy"] = decision["strategy"]
        if decision["decision"] == "reject":
            row["review_status"] = "rejected"
        else:
            row["review_status"] = "approved_for_training" if f"{key[0]}:{key[1]}" in kept else "approved_filtered"


def open_training_checkpoint(args, model_dir, template):
    import torch
    from transformers import AutoModelForCausalLM, set_seed

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("this training run requires one process and one GPU")
    device = cuda_device(torch)
    set_seed(args.seed)
    tokenizer, eos = local_tokenizer(model_dir, template)
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False,
                                                use_safetensors=True, dtype=torch.float32).to(device)
    if model.config.model_type != "qwen3":
        raise ValueError("verified checkpoint must implement Qwen3")
    model, targets = install_adapter(model, LORA)
    if any(".lora_" not in name for name, parameter in model.named_parameters() if parameter.requires_grad):
        raise ValueError("the training runner may only update newly attached LoRA parameters")
    return torch, device, model, tokenizer, eos, targets


def export_candidate(output, model, tokenizer, template, eos, question, torch, before):
    probe = prompt_tokens(tokenizer, question)
    fitted = fingerprint(torch, model, probe[:24])
    delta = (fitted - before).abs().max().item()
    if not math.isfinite(delta) or delta == 0:
        raise ValueError("trained checkpoint did not change finite logits on the fingerprint probe")
    model = model.merge_and_unload(safe_merge=True)
    exported = fingerprint(torch, model, probe[:24])
    tolerance = 2e-4
    torch.testing.assert_close(exported, fitted, atol=tolerance, rtol=tolerance)
    partial = output / ".incomplete-export"
    artifact = partial / MODEL_NAME
    partial.mkdir(mode=0o700)
    model.save_pretrained(artifact, safe_serialization=True)
    tokenizer.save_pretrained(artifact)
    (artifact / "chat_template.jinja").write_bytes(template.read_bytes())
    sc_train.write_object(partial / "reload_probe.json", {"ids": probe[:24], "logits": exported.tolist(),
                          "eos_id": tokenizer.eos_token_id, "atol": tolerance, "full_prompt_ids": probe,
                          "stop_ids": eos, "template_sha256": sha(template)})
    check = subprocess.run([sys.executable, str(Path(sc_train.__file__)), "reload", "--output", str(partial)],
                           capture_output=True, encoding="utf-8", check=False)
    if check.returncode != 0:
        raise ValueError("independent CPU reload or direct generation failed")
    validation = json.loads(check.stdout)
    if not validation["independent_process"] or not validation["cpu_reload"] or not validation["reload_generated_tokens"]:
        raise ValueError("standalone candidate did not pass the independent CPU generation contract")
    files = {path.relative_to(partial).as_posix(): sha(path) for path in sorted(artifact.rglob("*")) if path.is_file()}
    artifact.rename(output / MODEL_NAME)
    probe_manifest = (partial / "reload_probe.json").rename(output / "reload_probe.json")
    partial.rmdir()
    return {"format": "standalone Transformers safetensors", "artifact_files": files,
            "reload_probe_sha256": sha(probe_manifest), "logit_change_max_abs": delta, **validation}


def paired_sources(rows, originals, reviewed):
    originals = {row["id"]: row for row in originals}
    prompts = {row["id"]: row for row in rows}
    for row in reviewed:
        qid = row["id"].rsplit(":", 1)[0]
        original = originals.get(qid)
        fields = ("source_doc_id", "cluster_id", "question", "answer")
        if original is None or any(original[field] != prompts[qid][field] for field in fields):
            raise ValueError("reviewed trajectory and original SFT view differ on a verified question or answer")
        yield row, {**original, "id": row["id"]}


def original_solo_view(args, variant):
    from sta324.sc_arch_data import _solo

    views, receipt = _solo(args.prepared, args.approval, args.pool_manifest_sha256)
    if not receipt["ready"]:
        raise ValueError("original supervision needs the pinned, finalized Solo release")
    if variant == "d1-short":
        return views["D1"]
    if variant == "d2-compact":
        return views["D2"]
    if variant == "mixed":
        return [short if index % 2 == 0 else compact
                for index, (short, compact) in enumerate(zip(views["D1"], views["D2"], strict=True))]
    raise ValueError("unsupported original Solo supervision view")


def supervised_continuation(args, rows, parent, model_dir, template, reviewable):
    decisions_hash, decisions = load_decisions(args.decisions)
    kept = reviewed_training_rows(rows, reviewable, decisions)
    if not kept:
        raise ValueError("no approved usable RFT trajectories")
    if args.training_token_budget < 1:
        raise ValueError("continued training requires a positive supervised-token budget")
    original_view = args.continuation_view or parent.get("variant") or "d1-short"
    if parent.get("variant") is not None and original_view != parent["variant"]:
        raise ValueError("the matched supervised control must use the parent checkpoint's original Solo view")
    originals = original_solo_view(args, original_view)
    torch, device, model, tokenizer, eos, targets = open_training_checkpoint(args, model_dir, template)
    traces, original_examples, accepted = [], [], []
    excluded = 0
    length_limit = min(model.config.max_position_embeddings, 2048)
    for row, original in paired_sources(rows, originals, kept):
        try:
            trace = encode_row(row, tokenizer, tokenizer.chat_template)
            control = encode_row(original, tokenizer, tokenizer.chat_template)
        except ValueError:
            excluded += 1
            continue
        if max(len(trace.input_ids), len(control.input_ids)) > length_limit:
            excluded += 1
            continue
        traces.append(trace)
        original_examples.append(control)
        accepted.append(row)
    pair_caps = [SimpleNamespace(assistant_tokens=max(rft.assistant_tokens, sft.assistant_tokens))
                 for rft, sft in zip(traces, original_examples, strict=True)]
    steps, reserved = bounded_training_plan(pair_caps, max_updates=args.max_updates,
                                            token_budget=args.training_token_budget, accumulation=4)
    if not steps:
        raise ValueError("no matched continuation pair fits the shared optimizer and token budget")
    selected = [batch[0] for step in steps for batch in step]
    rft_tokens = sum(traces[index].assistant_tokens for index in selected)
    control_tokens = sum(original_examples[index].assistant_tokens for index in selected)
    use_rft = args.action == "rft"
    encoded, tokens = (traces, rft_tokens) if use_rft else (original_examples, control_tokens)
    probe_question = accepted[selected[0]]["question"]
    before = fingerprint(torch, model, prompt_tokens(tokenizer, probe_question)[:24])
    args.output.mkdir(mode=0o700, parents=True)
    training = train_model(torch, model, encoded, steps, tokenizer,
                           {"warmup_fraction": 0.03, "weight_decay": 0.01, "max_grad_norm": 1.0,
                            "gradient_checkpointing": True}, args.learning_rate, device, "bf16")
    if training["assistant_loss_tokens"] != tokens or training["optimizer_steps"] != len(steps):
        raise ValueError("supervised continuation differs from the prevalidated paired plan")
    return {"decisions_sha256": decisions_hash, "reviewed_rows": len(kept), "encoding_exclusions": excluded,
            "loss_type": "causal_lm_token_mean", "training": training, "lora": LORA, "lora_targets": targets,
            "seed": args.seed, "continued_sft_view": original_view,
            "training_examples_sha256": digest([accepted[index]["id"] for index in selected]),
            "paired_budget": {"max_supervised_tokens": args.training_token_budget, "reserved_upper_bound": reserved,
                              "rft_supervised_tokens": rft_tokens, "continued_sft_supervised_tokens": control_tokens,
                              "rft_minus_continued_sft_supervised_tokens": rft_tokens - control_tokens,
                              "optimizer_updates": len(steps), "gradient_accumulation": 4},
            "export": export_candidate(args.output, model, tokenizer, template, eos, probe_question, torch, before)}


def grpo_rollout_hook(rows, store, make_generate, encode_prompt, eos, args):
    by_question = {row["question"]: row for row in rows}
    if len(by_question) != len(rows):
        raise ValueError("GRPO requires distinct question texts in the selected train pool")

    def generate_group(prompts, trainer):
        if (len(prompts) != args.generations or not prompts or not isinstance(prompts[0], str)
                or any(prompt != prompts[0] for prompt in prompts) or prompts[0] not in by_question
                or trainer.state.global_step >= args.max_updates):
            raise ValueError("unexpected TRL prompt group before online generation")
        row = by_question[prompts[0]]
        key = question_key(row, store.contract)
        generate = make_generate(trainer)
        ids = []
        unscorable = 0
        for index in range(1, args.generations + 1):
            status, seed = store.reserve(key, index)
            if status != "reserved":
                raise ValueError("online rollout would repeat a question or exceed its token budget")
            try:
                sample = generate(row["question"], args.max_tokens, seed)
                record = generation_record(sample, eos, args.max_tokens)
            except Exception:
                store.settle(key, index, None)
                raise
            store.settle(key, index, record)
            reward = offline_reward(row, record)
            unscorable += reward.value is None
            ids.append(sample.ids)
            if sample.prompt_ids != encode_prompt(row["question"]):
                raise ValueError("online rollout tokenized an inconsistent question prompt")
        if unscorable:
            raise ValueError(f"GRPO stopped before the group optimizer step: {unscorable} unscoreable completion(s)")
        return {"prompt_ids": [encode_prompt(row["question"])] * len(ids), "completion_ids": ids, "logprobs": None}

    return generate_group


class RewardWarningFilter(logging.Filter):
    def filter(self, record):
        return not record.getMessage().startswith("All reward functions returned None for the following kwargs:")


def verify_grpo_admission(args, report):
    if report.get('question_identity') != IDENTITY_VERSION:
        raise ValueError('legacy or development rollout evidence cannot admit optimizer updates; use a newly frozen canonical pool')
    online = {"seed": args.seed, "attempts_per_question": args.generations, "max_tokens": args.max_tokens,
              "temperature": args.temperature, "top_p": args.top_p, "eos_ids": [151643, 151645]}
    if report["sampling"] != online:
        raise ValueError("GRPO requires offline and online sampling parameters with the same group size and token cap")
    if args.min_mixed_groups < 1 or report["fully_scored_mixed_groups"] < args.min_mixed_groups:
        raise ValueError("GRPO requires at least one fully scored offline group with mixed mathematical rewards")


def select_grpo_questions(args, rows, report):
    verified_mixed = {group['identity_sha256'] for group in report['canonical_question_groups']['groups']
                      if group['status'] == 'complete_mixed'}
    available = [row for row in canonical_representatives(rows, canonical_answer)
                 if text_hash(canonical_question_id(row)) in verified_mixed]
    selected = available[:args.max_updates]
    if len(available) != len(verified_mixed) or len(selected) < args.min_mixed_groups:
        raise ValueError('the selected optimizer plan lacks the minimum number of bound, complete mixed groups')
    if len(selected) * args.generations * args.max_tokens > args.token_budget:
        raise ValueError('GRPO token budget must cover the selected update plan at its maximum length')
    return selected


def grpo(args, rows, source, parent, model_dir, template, offline_report):
    if not 2 <= args.generations <= 8:
        raise ValueError("short GRPO allows 2–8 generations per question")
    verify_grpo_admission(args, offline_report)
    selected = select_grpo_questions(args, rows, offline_report)
    max_steps = len(selected)
    budget = settings(seed=args.seed, attempts=args.generations, max_tokens=args.max_tokens,
                      token_budget=args.token_budget, temperature=args.temperature, top_p=args.top_p)
    try:
        actual_trl = version("trl")
        from datasets import Dataset
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as error:
        raise ValueError("GRPO requires the course environment's TRL and datasets packages") from error
    if actual_trl != TRL_VERSION:
        raise ValueError(f"GRPO budget and reward hooks are verified for TRL {TRL_VERSION}; found {actual_trl}")
    torch, device, model, tokenizer, eos, targets = open_training_checkpoint(args, model_dir, template)
    tokenizer.padding_side = "left"
    if any(len(prompt_tokens(tokenizer, row["question"])) + args.max_tokens > 2048 for row in selected):
        raise ValueError("GRPO pilot prompt plus completion budget exceeds 2048 tokens")
    before = fingerprint(torch, model, prompt_tokens(tokenizer, selected[0]["question"])[:24])
    model.train()
    args.output.mkdir(mode=0o700, parents=True)
    lookup = {row["question"]: row for row in selected}
    contract = {**budget, "source": source, "checkpoint": parent, "eos_ids": eos, "kind": "grpo-online",
                "loss_type": args.loss_type, "trl": actual_trl, "planned_updates": max_steps,
                'question_identity': IDENTITY_VERSION,
                "selected_ids_sha256": digest([canonical_question_id(row) for row in selected])}
    dataset = Dataset.from_list([{"prompt": row["question"]} for row in selected])

    def strict_math_reward(prompts, completion_ids, **unused):
        rewards = []
        for question, ids in zip(prompts, completion_ids, strict=True):
            record = completion_record(ids, decode_completion(tokenizer, ids, eos), eos, args.max_tokens)
            checked = offline_reward(lookup[question], record)
            rewards.append(checked.value)
        if any(value is None for value in rewards):
            raise ValueError("GRPO rejected unscoreable reward values before computing group advantages")
        return rewards

    # One group per optimizer update, one pass over ordered training rows, no evaluation or tools.
    config = GRPOConfig(output_dir=str(args.output / "trainer"), num_generations=args.generations,
                        per_device_train_batch_size=args.generations, gradient_accumulation_steps=1,
                        steps_per_generation=1, num_iterations=1, num_train_epochs=1, max_steps=max_steps,
                        shuffle_dataset=False, max_completion_length=args.max_tokens, use_vllm=False,
                        generation_kwargs={"eos_token_id": eos}, mask_truncated_completions=True,
                        disable_dropout=True, beta=0.0, loss_type="grpo", scale_rewards="group",
                        temperature=args.temperature, top_p=args.top_p, learning_rate=args.learning_rate,
                        lr_scheduler_type="constant", warmup_steps=0,
                        max_grad_norm=1.0, bf16=True, gradient_checkpointing=True,
                        gradient_checkpointing_kwargs={"use_reentrant": False}, remove_unused_columns=False,
                        eval_strategy="no", save_strategy="no", report_to="none", disable_tqdm=True,
                        push_to_hub=False, log_completions=False, seed=args.seed)
    with RolloutStore(args.output / "online-rollouts.sqlite3", contract) as store:
        hook = grpo_rollout_hook(selected, store,
                                 lambda trainer: model_sampler(trainer.accelerator.unwrap_model(trainer.model_wrapped),
                                                               tokenizer, eos, budget, torch, device),
                                 lambda question: prompt_tokens(tokenizer, question), eos, args)
        trl_logger = logging.getLogger("trl.trainer.grpo_trainer")
        redact = RewardWarningFilter()
        trl_logger.addFilter(redact)
        original_eos = model.generation_config.eos_token_id
        # TRL reads the checkpoint property before applying generation_kwargs. Match its loss mask too.
        model.generation_config.eos_token_id = eos
        try:
            trainer = GRPOTrainer(model=model, processing_class=tokenizer, args=config, train_dataset=dataset,
                                  reward_funcs=strict_math_reward, rollout_func=hook)
            if trainer.accelerator.num_processes != 1 or set(trainer.eos_token_ids) != set(eos):
                raise ValueError("TRL context does not match the authorized GPU or stop-token contract")
            result = trainer.train()
        finally:
            model.generation_config.eos_token_id = original_eos
            trl_logger.removeFilter(redact)
        online_report, _ = audit(selected, store, verify_raw=raw_verifier(tokenizer, eos))
    if (result.global_step != max_steps or online_report["attempts"] != max_steps * args.generations
            or not math.isfinite(result.training_loss) or not online_report["fully_scored_mixed_groups"]):
        raise ValueError("GRPO candidate lacks verified updates, finite loss or fully scored mixed online rewards")
    online_report["optimizer_updates"] = result.global_step
    return {"trl": actual_trl, "loss_type": args.loss_type, "scale_rewards": config.scale_rewards,
            "runtime": {"torch": torch.__version__, "transformers": version("transformers"),
                        "peft": version("peft"), "datasets": version("datasets"), "accelerate": version("accelerate")},
            "training": {"optimizer_steps": result.global_step, "loss": result.training_loss,
                         "lr_scheduler_type": "constant", "warmup_steps": 0},
            "online_rollout": online_report, "lora_targets": targets,
            "export": export_candidate(args.output, model, tokenizer, template, eos, selected[0]["question"],
                                       torch, before)}


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--source", choices=("d0", "solo"), required=True)
    shared.add_argument("--prepared", type=Path, required=True)
    shared.add_argument("--approval", type=Path, required=True)
    shared.add_argument("--pool-manifest-sha256")
    shared.add_argument("--questions", type=int, required=True)
    shared.add_argument("--seed", type=int, default=42)
    shared.add_argument("--checkpoint-kind", choices=("base", "d0", "solo-sft"), required=True)
    shared.add_argument("--run", type=Path)
    shared.add_argument("--parent-prepared", type=Path)
    shared.add_argument("--parent-manifest-sha256")
    shared.add_argument("--model-dir", type=Path)
    shared.add_argument("--model-approval", type=Path)
    shared.add_argument("--template", type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    sampling = commands.add_parser("collect", parents=[shared])
    sampling.add_argument("--output", type=Path, required=True)
    sampling.add_argument("--attempts", type=int, required=True)
    sampling.add_argument("--max-tokens", type=int, required=True)
    sampling.add_argument("--token-budget", type=int, required=True)
    sampling.add_argument("--temperature", type=float, default=0.7)
    sampling.add_argument("--top-p", type=float, default=0.95)
    reward = commands.add_parser("reward", parents=[shared])
    reward.add_argument("--rollouts", type=Path, required=True)
    reward.add_argument("--review-queue", type=Path, help="optional private JSONL of math-correct traces for review")
    reward.add_argument("--reward-ledger", type=Path, help="optional private JSONL of reward and review states")
    reward.add_argument("--decisions", type=Path, help="optional hash-bound rationale decisions for the reward ledger")
    rft_parser = commands.add_parser("rft", parents=[shared], help="train on human-reviewed verified rationales")
    continued = commands.add_parser("continue-sft", parents=[shared],
                                    help="matched RFT control using original pinned Solo supervision")
    for supervised in (rft_parser, continued):
        supervised.add_argument("--decisions", type=Path, required=True, help="same reviews for both paired arms")
        supervised.add_argument("--training-token-budget", type=int, required=True)
        supervised.add_argument("--continuation-view", choices=("d1-short", "d2-compact", "mixed"),
                                help="original Solo view, inferred from the SFT parent when available")
    grpo_parser = commands.add_parser("grpo", parents=[shared])
    grpo_parser.add_argument("--loss-type", choices=("grpo",), default="grpo")
    grpo_parser.add_argument("--min-mixed-groups", type=int, default=1,
                             help="minimum fully scored mixed groups in the matched offline pilot")
    grpo_parser.add_argument("--generations", type=int, default=4)
    grpo_parser.add_argument("--max-tokens", type=int, required=True)
    grpo_parser.add_argument("--token-budget", type=int, required=True)
    grpo_parser.add_argument("--temperature", type=float, default=0.7)
    grpo_parser.add_argument("--top-p", type=float, default=0.95)
    for training in (rft_parser, continued, grpo_parser):
        training.add_argument("--rollouts", type=Path, required=True)
        training.add_argument("--output", type=Path, required=True)
        training.add_argument("--experiment-id")
        training.add_argument("--max-updates", type=int, default=20)
        training.add_argument("--learning-rate", type=float, default=1e-5)
    args = parser.parse_args(argv)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
    if os.name == "posix":
        os.umask(0o077)
    try:
        rows, source = pool(args)
        training = args.action in {"rft", "continue-sft", "grpo"}
        if training:
            experiment_id = args.experiment_id or f"SC-{args.action.upper()}"
            if (source["usage"] != "training" or not 1 <= args.max_updates <= MAX_UPDATES
                    or not 0 < args.learning_rate < 1 or args.output.exists()
                    or not re.fullmatch(r"SC-[A-Za-z0-9-]+", experiment_id)):
                raise ValueError("updates require a verified training pool, SC experiment ID, new directory and capped update plan")
        if args.action in {"rft", "continue-sft"} and args.checkpoint_kind == "base":
            raise ValueError("matched supervised continuations require a verified SFT parent")
        model_dir, template, parent = checkpoint(args, source)
        if args.action == "collect":
            return collect_run(args, rows, source, model_dir, template, parent)
        report, reviewable, reward_rows = offline(args, rows, source, parent, model_dir, template)
        if training and report.get('question_identity') != IDENTITY_VERSION:
            raise ValueError('legacy rollouts remain available for CPU review only; training needs a newly frozen canonical pool')
        if args.action == "reward":
            if args.decisions is not None:
                if args.reward_ledger is None or source["usage"] != "training":
                    raise ValueError("reasoning reviews require the private reward ledger and verified training pool")
                decisions_hash, decisions = load_decisions(args.decisions)
                attach_reviews(reward_rows, rows, reviewable, decisions)
                report["decisions_sha256"] = decisions_hash
            if args.reward_ledger is not None:
                with args.reward_ledger.open("x", encoding="utf-8", newline="\n") as stream:
                    for row in reward_rows:
                        stream.write(json.dumps(row, ensure_ascii=True) + "\n")
            if args.review_queue is not None:
                if source["usage"] != "training":
                    raise ValueError("a diagnostic-only pool cannot produce a rationale-review queue")
                write_review_queue(args.review_queue, rows, reviewable)
            return {"status": "OFFLINE_REWARD_DIAGNOSTIC", "source": source["source_kind"],
                    "reviewable_traces": len(reviewable), **report}
        if args.action in {"rft", "continue-sft"}:
            result = supervised_continuation(args, rows, parent, model_dir, template, reviewable)
        else:
            result = grpo(args, rows, source, parent, model_dir, template, report)
        manifest = {"status": "PASS", "scope": "LOCAL_METRIC", "method": args.action, "mode": "pilot",
                    "experiment_id": experiment_id, "run_id": args.output.name, "formal_evaluation": "NOT_RUN",
                    "model": parent["base_provenance"], "checkpoint": parent, "offline_reward": report,
                    "data": {**source, "release_status": source["status"], "status": "DATA_PROVENANCE_VERIFIED"},
                    "max_updates": args.max_updates, "learning_rate": args.learning_rate,
                    "git": sc_train.git_identity(), "runner_sha256": sha(Path(__file__)), **result}
        sc_train.write_object(args.output / "run_manifest.json", manifest)
        return {"status": "PASS", "method": args.action, "updates": result["training"]["optimizer_steps"],
                "loss_type": result["loss_type"], "manifest_sha256": sha(args.output / "run_manifest.json")}
    except (OSError, ValueError, ImportError, sqlite3.Error) as error:
        parser.error(str(error))
    except (KeyError, TypeError) as error:
        parser.error(f"malformed private source, checkpoint or rollout evidence ({type(error).__name__})")


if __name__ == "__main__":
    print(json.dumps(cli(), indent=2, allow_nan=False))
