"""Collect, audit and train from private STA324 course training pools."""

import argparse
import ast
from collections import Counter, defaultdict
from fractions import Fraction
from importlib.metadata import version
import hashlib
import json
import logging
import math
import os
import operator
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
from sta324.sc_arch_rollouts import (MAX_UPDATES, REWARD_VERSION, SUPPORTED_REWARD_VERSIONS, Generated, RolloutStore,
                                    audit, bounded_training_plan, canonical_answer,
                                    collect, completion_record, digest, generation_record, offline_reward, question_key,
                                    reviewed_training_rows, settings, terminal_box, text_hash)
from sta324.sc_question_identity import IDENTITY_VERSION, canonical_question_id, canonical_representatives
from sta324.sc_sft_diagnostics import TURN_END, configured_stop_ids, validate_labeled_sequence


LORA = {"target_modules": "all-linear", "r": 32, "lora_alpha": 64, "lora_dropout": 0.05}
TRL_VERSION = "1.18.0"
SOURCE_REVIEW_POLICY = 'source-derived-exact-rationale-v1'
INDEPENDENT_REVIEW_POLICY = 'source-and-completion-independent-arithmetic-v1'
MAX_SOURCE_RFT_UPDATES = 128
ACTUAL_POOL_SCOPE = 'AUDITED_SOURCE_ATTESTED_TRAIN_ONLY'


def bound_jsonl(root, name, descriptor):
    raw = (root / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != descriptor['sha256']:
        raise ValueError(f'{name} differs from its frozen manifest')
    rows = [sc_train.json_object(line) for line in raw.decode('utf-8-sig').splitlines()]
    if len(rows) != descriptor['rows'] or not rows:
        raise ValueError(f'{name} differs from its frozen row count')
    return rows


def actual_pool(args):
    path = args.prepared / 'manifest.json'
    pinned = sha(path)
    if not args.pool_manifest_sha256 or pinned != args.pool_manifest_sha256:
        raise ValueError('verified actual-learning pool requires its externally pinned private manifest SHA-256')
    manifest = read_object(path)
    approval = read_object(args.approval)
    protected = manifest['exclusion']
    if (manifest['schema_version'] != 1 or manifest['status'] != ACTUAL_POOL_SCOPE
            or approval['status'] != 'COURSE_SOURCE_VERIFIED' or manifest['archive_sha256'] != approval['archive_sha256']
            or manifest['approval_sha256'] != sha(args.approval)
            or protected['ordinary_dev_excluded'] is not True or protected['source_families_disjoint'] is not True
            or not sc_train.verified_hash(protected['protected_manifest_sha256'])
            or not sc_train.verified_hash(manifest['source_release_sha256'])):
        raise ValueError('actual-learning training pool lacks certified source or frozen holdout exclusion')
    rows = bound_jsonl(args.prepared, 'pool.jsonl', manifest['files']['pool.jsonl'])
    required = {'id', 'question', 'answer', 'source_doc_id', 'cluster_id'}
    for row in rows:
        if (not required <= set(row) <= required | {'family', 'answer_unit'}
                or not all(isinstance(value, str) and value.strip() for value in row.values())
                or sc_train.SPECIAL.search(row['question']) or not sc_train.verified_hash(row['cluster_id'])
                or canonical_answer(row['answer']) is None or canonical_answer(row['answer'])[0] != 'numeric'):
            raise ValueError('actual-learning pool contains an invalid question or scalar reference')
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('actual-learning pool contains duplicate row identities')
    unique = canonical_representatives(rows, canonical_answer)
    if not 1 <= args.questions <= len(unique):
        raise ValueError('requested cohort exceeds the number of verified canonical questions')
    # Round-robin source documents after deterministic ranking, preserving diversity if work is interrupted.
    docs = defaultdict(list)
    for row in sorted(unique, key=lambda row: digest([args.seed, canonical_question_id(row)])):
        docs[row['source_doc_id']].append(row)
    cohort = [group[index] for index in range(max(map(len, docs.values()))) for group in docs.values() if index < len(group)]
    cohort = cohort[:args.questions]
    receipt = {'source_kind': 'actual-learning', 'usage': 'training', 'scope': 'COURSE_SOURCE_VERIFIED',
               'status': ACTUAL_POOL_SCOPE, 'prepared_manifest_sha256': pinned,
               'archive_sha256': manifest['archive_sha256'], 'source_release_sha256': manifest['source_release_sha256'],
               'approval_sha256': manifest['approval_sha256'], 'exclusion': protected,
               'question_identity': IDENTITY_VERSION, 'rows': len(cohort), 'canonical_eligible_rows': len(unique),
               'source_docs_in_cohort': len({row['source_doc_id'] for row in cohort}),
               'source_families_in_cohort': len({row.get('family') for row in cohort if row.get('family')}),
               'ordered_pool_sha256': digest(cohort), 'seed': args.seed}
    return cohort, receipt


def pool(args):
    from sta324 import sc_arch_data

    if args.source == "d0":
        return sc_arch_data.load_d0_pool(args.prepared, args.approval, limit=args.questions, seed=args.seed)
    if args.source == 'actual-learning':
        return actual_pool(args)
    if not args.pool_manifest_sha256:
        raise ValueError("a finalized Solo pool requires its externally reviewed manifest SHA-256")
    ledger = (args.output if args.action in {'collect', 'greedy'} else args.rollouts) / 'rollouts.sqlite3'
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
        sampled = not sampler.get('greedy', False)
        decoding = {'temperature': sampler['temperature'], 'top_p': sampler['top_p'], 'top_k': 0} if sampled else {}
        config = GenerationConfig(max_new_tokens=max_tokens, do_sample=sampled, num_beams=1, num_return_sequences=1,
                                  eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
                                  min_new_tokens=0, use_cache=True, **decoding)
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
    greedy = args.action == 'greedy'
    if greedy and args.attempts != 1:
        raise ValueError('greedy comparison generates one completion per canonical question')
    if greedy:
        delivery['greedy'] = True
    device = cuda_device(torch)
    tokenizer, eos = local_tokenizer(model_dir, template)
    contract = {**delivery, "kind": "offline-rollouts", "schema_version": 2, "source": source,
                "checkpoint": recorded_parent(parent), "eos_ids": eos, "model_dtype": "bfloat16", "backend": "transformers",
                "seed_algorithm": "sha256-v1", "torch": torch.__version__, "transformers": version("transformers"),
                "generation_api": "transformers-v5-explicit-config", "use_checkpoint_generation_defaults": False}
    if source.get('question_identity') == IDENTITY_VERSION:
        contract.update(schema_version=3, question_identity=IDENTITY_VERSION)
    if greedy:
        contract['kind'] = 'offline-greedy'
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
        audit(rows, store, verify_raw=verify_raw, reward_version=args.reward_version)
        collect(rows, store, generate)
        report, _ = audit(rows, store, verify_raw=verify_raw, reward_version=args.reward_version)
    decision = report['outcomes']
    comparison = {'correct': sum(decision.get(key, 0) for key in ('correct','correct_literal_none','correct_explicit_underdetermination')),
                  'denominator': len(rows)} if greedy else {}
    return {"status": "GREEDY_TRAIN_POOL_METRIC" if greedy else "TRAIN_ROLLOUT_DIAGNOSTIC", "source": source["source_kind"],
            "generation_api": contract["generation_api"], "transformers": contract["transformers"],
            "checkpoint": parent["kind"], **comparison, **report}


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
    want_attempts = getattr(args, 'reward_ledger', None) is not None or getattr(args, 'independent_review', None) is not None
    export_attempt = reward_rows.append if want_attempts else None
    with RolloutStore(path, contract, readonly=True) as store:
        report, reviewable = audit(rows, store, verify_raw=raw_verifier(tokenizer, eos), on_reward=export_attempt,
                                   render_missing=lambda question: render_prompt(tokenizer, question),
                                   reward_version=getattr(args, "reward_version", REWARD_VERSION))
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


_OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_NUMBER_EXPR = r'[+\-]?(?:\d+(?:\.\d+)?|\.\d+|\()(?:(?:[\d.()+*/^\-]|[ \t])*)'
_EQUATION = re.compile(rf'(?<![A-Za-z0-9.])({_NUMBER_EXPR}(?:\s*=\s*{_NUMBER_EXPR})+)', re.ASCII)


def arithmetic_tree(text):
    """Use a bounded expression grammar and exact rational arithmetic. Never execute source text."""
    rendered = text.strip().replace('^', '**')
    if len(rendered) > 160:
        raise ValueError('arithmetic expression exceeds audit limit')
    tree = ast.parse(rendered, mode='eval').body

    def decode(node, depth):
        if depth > 12:
            raise ValueError('arithmetic expression nesting exceeds audit limit')
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            value = Fraction(ast.get_source_segment(rendered, node))
            return (value, ('value', value), ())
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value, signature, children = decode(node.operand, depth + 1)
            if isinstance(node.op, ast.UAdd):
                return value, signature, children
            return (-value, ('value', -value), ()) if signature[0] == 'value' else (-value, ('neg', signature), ())
        if not isinstance(node, ast.BinOp):
            raise ValueError('unsupported arithmetic operation')
        left, right = decode(node.left, depth + 1), decode(node.right, depth + 1)
        op = type(node.op)
        if op is ast.Pow and right[0].denominator == 1 and 0 <= right[0] <= 12:
            value = left[0] ** int(right[0])
        elif op in _OPERATIONS:
            value = _OPERATIONS[op](left[0], right[0])
        else:
            raise ValueError('unsupported arithmetic operation')
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 256:
            raise ValueError('arithmetic expression exceeds audit precision limit')
        children = (left, right)
        keys = [left[1], right[1]]
        if op in {ast.Add, ast.Mult}:
            keys.sort(key=repr)
        return value, (op.__name__, *keys), children

    return decode(tree, 0)


def normalized_equations(text):
    value = text.translate(str.maketrans({'×':'*','÷':'/','−':'-','²':'^2','³':'^3'}))
    value = re.sub(r'\\[()\[\]]|\\(?:left|right)\b', '', value)
    value = re.sub(r'\\(?:frac|dfrac|tfrac)\s*\{([+-]?\d+(?:\.\d+)?)\}\s*\{([+-]?\d+(?:\.\d+)?)\}',
                   r'(\1/\2)', value)
    value = re.sub(r'\\(?:times|cdot|div)', lambda match: '/' if match[0] == r'\div' else '*', value)
    value = re.sub(r'(?<=\d),(?=\d{3}\b)', '', value)
    for word, symbol in (('plus','+'),('minus','-'),('times','*'),('divided by','/'),('equals','=')):
        value = re.sub(rf'(?<=\d)\s+{word}\s+(?=[+\-]?\d)', symbol, value, flags=re.IGNORECASE)
    return value, [match[1].split('=') for match in _EQUATION.finditer(value)]


def certify_rationale(completion, witness, expected):
    expr = arithmetic_tree(witness)
    if expr[0] != expected or not expr[2]:
        return 'source_expression_not_verifiable', []
    raw, equations = normalized_equations(completion)
    if not equations or sum(len(chain)-1 for chain in equations) != raw.count('='):
        return 'missing_or_unparsed_asserted_equations', []
    proved = set()

    def variants(tree):
        value, signature, children = tree
        if not children:
            return {signature}
        left, right = children
        alternatives = {signature}
        for lhs in variants(left):
            for rhs in variants(right):
                keys = [lhs, rhs]
                if signature[0] in {'Add','Mult'}:
                    keys.sort(key=repr)
                alternatives.add((signature[0], *keys))
                if len(alternatives) >= 32:
                    break
            if len(alternatives) >= 32:
                break
        if signature in proved:
            alternatives.add(('value', value))
        return alternatives

    def attest(tree, signature, value):
        for child in tree[2]:
            attest(child, signature, value)
        if tree[2] and signature[0] != 'value' and tree[0] == value and signature in variants(tree):
            proved.add(tree[1])

    equations_checked = []
    for chain in equations:
        terms = [arithmetic_tree(part.rstrip(' .')) for part in chain]
        if any(term[0] != terms[0][0] for term in terms[1:]):
            return 'false_displayed_equality', equations_checked
        for term in terms:
            attest(expr, term[1], term[0])
        equations_checked.append({'equation_sha256': text_hash('='.join(chain)), 'value': str(terms[0][0])})
    return ('source_arithmetic_attested' if expr[1] in proved else 'no_source_bound_root_equation'), equations_checked


def pinned_review_file(path_and_hash):
    path, expected_hash = path_and_hash
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError('independent RFT audit file differs from its pinned SHA-256')
    return raw


def source_unit_after_box(completion, question, expected):
    """RFT-only: accept a single terminal box followed by the unit requested explicitly."""
    if completion.count(r'\boxed') != 1:
        return False
    line = completion.rstrip().splitlines()[-1]
    suffix = re.search(r'\s*(?:\\[)\]]|[$*])*\s+(?P<unit>[A-Za-z]+)\s*[.!。]?\s*$', line)
    if suffix is None:
        return False
    unit = re.escape(suffix['unit'])
    if not re.search(rf'\bhow many\s+{unit}\b[^?]*\?\s*$', question, re.IGNORECASE):
        return False
    boxed, value, _, problem = terminal_box(line[:suffix.start()])
    return boxed and problem is None and canonical_answer(value) == expected


def source_scoped_box_final(completion, declaration, expected):
    """Recheck a separately reviewed scoped answer with a single explicit terminal box."""
    if completion.count(r'\boxed') != 1 or len((declaration or {}).get('candidates', ())) != 1:
        return False
    heads = list(re.finditer(r'\b(?:(?P<scope>final|correct)\s+)?answer\s*(?:is\b|[:=])',
                            completion, re.IGNORECASE))
    if len(heads) != 1 or (heads[0]['scope'] or '').casefold() != 'final':
        return False
    remainder = completion[heads[0].end():].lstrip(' :\t\r\n')
    boxed, value, prefix, problem = terminal_box(remainder)
    return boxed and problem is None and not prefix.strip() and canonical_answer(value) == expected


def independent_rationale_review(args, bound_rows, reward_rows, selections):
    by_id, witnesses, derivation_hash = bound_rows
    accepted, used, decisions = selections
    accepted = list(accepted)
    decisions = list(decisions)
    used = set(used)
    approval_file = pinned_review_file(args.independent_review)
    proof_file = pinned_review_file(args.independent_proofs)
    proofs = {hashlib.sha256(line).hexdigest(): sc_train.json_object(line.decode('utf-8'))
              for line in proof_file.splitlines()}
    attempts = {(row['question_id'], row['completion_sha256'], row['attempt']): row for row in reward_rows}
    ledger_hash = sha(args.rollouts / 'rollouts.sqlite3')
    candidates = []
    seen = set()
    for line in approval_file.decode('utf-8-sig').splitlines():
        approval = sc_train.json_object(line)
        qid = approval['question_id']
        row, witness = by_id[qid], witnesses[qid]
        canonical = canonical_question_id(row)
        proof = proofs[approval['proof_sha256']]
        key = (qid, approval['completion_sha256'], proof['attempt'])
        sample = attempts[key]
        expected = canonical_answer(row['answer'])
        match = {'question_id': qid, 'canonical_question_id': canonical, 'completion_sha256': key[1],
                 'source_doc_id': row['source_doc_id'], 'cluster_id': row['cluster_id'],
                 'question_sha256': text_hash(row['question']), 'ledger_sha256': ledger_hash,
                 'derivations_sha256': derivation_hash, 'reviewer_kind': 'independent_arithmetic_agent',
                 'decision': 'approve', 'opinion': 'source_and_completion_verified'}
        if (key in seen or any(approval.get(field) != value for field, value in match.items())
                or approval['human_review'] is not False or approval['tool_or_code'] is not False
                or any(approval[field] is not True for field in ('full_reasoning','unique_final','natural_eos'))
                or not isinstance(approval['reviewer'], str) or not approval['reviewer'].strip()
                or any(proof[field] != match[field] for field in ('question_id', 'canonical_question_id','completion_sha256'))
                or not isinstance(proof['independent_mathematical_proof'], str)
                or not proof['independent_mathematical_proof'].strip()
                or proof['raw_sha256'] != sample['raw_completion_sha256']
                or any(witness[field] != match[field] for field in ('question_sha256','source_doc_id','cluster_id'))
                or expected is None or expected[0] != 'numeric' or canonical_answer(witness['answer']) != expected
                or arithmetic_tree(witness['expression'])[0] != expected[1]):
            raise ValueError('independent RFT audit does not bind to a unique exact source and raw rollout')
        seen.add(key)
        outcome = sample['reward_outcome']
        if sample['generation_state'] != 'complete' or sample['finish_reason'] != 'eos':
            reason = 'independent_not_natural_eos'
        elif '\x60\x60\x60' in sample['completion'] or '<tool_call>' in sample['completion']:
            reason = 'independent_tool_or_code'
        elif sample['reward'] == 1 and sample['review_status'] == 'pending':
            reason = 'independent_v6_positive'
        elif (sample['reward'] is None and outcome == 'trailing_text_after_box'
              and source_unit_after_box(sample['completion'], row['question'], expected)):
            reason = 'independent_exact_requested_unit'
        elif (sample['reward'] is None and outcome == 'conflicting_finals'
              and source_scoped_box_final(sample['completion'], sample['answer_declaration'], expected)):
            reason = 'independent_exact_scoped_final'
        else:
            reason = 'independent_conflict_or_unresolved'
        decision = {**approval, 'decision': reason, 'offline_reward': sample['reward'],
                    'offline_reward_outcome': outcome, 'offline_reward_policy': sample['offline_scorer'],
                    'policy': INDEPENDENT_REVIEW_POLICY}
        candidates.append((reason, row, sample, decision))

    priority = {'independent_v6_positive': 0, 'independent_exact_requested_unit': 1,
                'independent_exact_scoped_final': 1}
    candidates.sort(key=lambda item: (priority.get(item[0], 2), item[2]['completion_tokens'] or 0, item[1]['id']))
    for reason, row, sample, decision in candidates:
        canonical = decision['canonical_question_id']
        if reason in priority:
            if canonical in used:
                decision['decision'] = 'canonical_question_already_selected'
            else:
                used.add(canonical)
                accepted.append({**row, 'id': f"{row['id']}:{sample['completion_sha256']}",
                                 'completion': sample['completion']})
        decisions.append(decision)
    return accepted, decisions, {'independent_policy': INDEPENDENT_REVIEW_POLICY,
                                'independent_approvals_sha256': args.independent_review[1],
                                'independent_proofs_sha256': args.independent_proofs[1]}


def source_rationale_review(args, rows, reviewable, *, evidence_path=None, reward_rows=()):
    manifest_path = args.prepared / 'manifest.json'
    manifest = read_object(manifest_path)
    descriptor = manifest['files'].get('derivations.jsonl')
    if not descriptor or sha(manifest_path) != args.pool_manifest_sha256:
        raise ValueError('source-arithmetic RFT requires the same pinned derivation evidence')
    witnesses = bound_jsonl(args.prepared, 'derivations.jsonl', descriptor)
    by_id = {row['id']: row for row in rows}
    witness_ids = {row['id']: row for row in witnesses}
    if len(witness_ids) != len(witnesses):
        raise ValueError('source derivations have duplicate row identity')
    accepted, used, decisions = [], set(), []
    for (qid, completion_hash), (record, _) in sorted(reviewable.items()):
        row, witness = by_id[qid], witness_ids.get(qid)
        canonical = canonical_question_id(row)
        expected = canonical_answer(row['answer'])[1]
        checked = []
        if not witness:
            reason = 'missing_source_witness'
        elif (witness['question_sha256'] != text_hash(row['question']) or witness['source_doc_id'] != row['source_doc_id']
              or witness['cluster_id'] != row['cluster_id'] or canonical_answer(witness['answer']) != canonical_answer(row['answer'])):
            raise ValueError('source derivation does not bind to its verified question and mathematical reference')
        else:
            try:
                reason, checked = certify_rationale(record['text'], witness['expression'], expected)
            except (ArithmeticError, ValueError, SyntaxError):
                reason = 'unparseable_or_unsupported_arithmetic'
        if reason == 'source_arithmetic_attested' and canonical in used:
            reason = 'canonical_question_already_selected'
        if reason == 'source_arithmetic_attested':
            used.add(canonical)
            fields = ('id','source_doc_id','cluster_id','question','answer')
            accepted.append({**{field: row[field] for field in fields}, 'id': f'{qid}:{completion_hash}',
                             'completion': record['text']})
        decisions.append({'question_id': qid, 'canonical_question_id': canonical, 'completion_sha256': completion_hash,
                          'question_sha256': text_hash(row['question']), 'source_doc_id': row['source_doc_id'],
                          'reviewer_kind': 'deterministic_source_arithmetic_checker', 'human_review': False,
                          'policy': SOURCE_REVIEW_POLICY, 'decision': reason, 'checked_equations': checked})
    if getattr(args, 'independent_review', None) is not None:
        accepted, decisions, external = independent_rationale_review(
            args, (by_id, witness_ids, descriptor['sha256']), reward_rows, (accepted, used, decisions))
    else:
        external = {}
    if evidence_path is not None:
        with evidence_path.open('x', encoding='utf-8', newline='\n') as stream:
            for row in decisions:
                stream.write(json.dumps(row, ensure_ascii=True) + '\n')
    return accepted, {'policy': SOURCE_REVIEW_POLICY, 'human_review': False, 'accepted_rows': len(accepted), **external,
                      'candidate_rows_with_reasoning': len(decisions), 'decisions': dict(Counter(row['decision'] for row in decisions)),
                      'derivations_sha256': descriptor['sha256'], 'review_sha256': sha(evidence_path) if evidence_path else None}


def source_rft_examples(kept, tokenizer, max_length):
    examples, used, excluded = [], [], 0
    for row in kept:
        try:
            encoded = encode_row(row, tokenizer, tokenizer.chat_template)
        except ValueError:
            excluded += 1
            continue
        if len(encoded.input_ids) > max_length:
            excluded += 1
            continue
        examples.append(encoded)
        used.append(row)
    return examples, used, excluded


def rft_terminal_targets(examples, tokenizer):
    stop_ids = configured_stop_ids(tokenizer)
    if len(stop_ids) != 2 or not examples:
        raise ValueError('source RFT dual-stop requires two verified stop IDs and eligible rationale labels')
    stops = []
    for row in examples:
        validate_labeled_sequence(row)
        terminals = [pos for pos, kind in enumerate(row.target_kinds) if kind == TURN_END]
        if (terminals != [len(row.labels) - 1] or row.labels[terminals[0]] != stop_ids[0]
                or terminals[0] <= len(row.prompt_ids)):
            raise ValueError('source RFT dual-stop requires exactly one existing shifted final native turn-end per example')
        stops.append({'label_index': terminals[0], 'predicting_logit_index': terminals[0] - 1,
                      'label_id': row.labels[terminals[0]], 'assistant_labels': row.assistant_tokens,
                      'prompt_labels_masked': len(row.prompt_ids)})
    return {'stop_ids': list(stop_ids), 'stop_targets': len(stops), 'positions': stops,
            'identity_sha256': digest([(row.input_ids, row.labels, row.target_kinds) for row in examples])}


def source_rft_snapshot_roles(steps):
    if not steps:
        raise ValueError("RFT snapshot plan requires a real optimizer step")
    positions = {"early": 1, "middle": max(1, (steps + 1) // 2), "final": steps}
    return {step: [role for role, position in positions.items() if position == step]
            for step in sorted(set(positions.values()))}


def source_rft(args, rows, model_dir, template, reviewable, reward_rows, *, review_provider=None):
    if args.checkpoint_kind != 'base' or args.source != 'actual-learning' or not 1 <= args.rft_epochs <= 2:
        raise ValueError('source-arithmetic RFT requires original Base and one or two passes on the verified train-only pool')
    reviewer = source_rationale_review if review_provider is None else review_provider
    kept, preview = reviewer(args, rows, reviewable, reward_rows=reward_rows)
    if not kept:
        raise ValueError('no source-attested natural-EOS rationale survived the RFT review')
    torch, device, model, tokenizer, eos, targets = open_training_checkpoint(args, model_dir, template)
    examples, used, excluded = source_rft_examples(kept, tokenizer, min(model.config.max_position_embeddings, 2048))
    chosen, tokens = [], 0
    for index in list(range(len(examples))) * args.rft_epochs:
        length = examples[index].assistant_tokens
        if len(chosen) >= args.max_updates * 4 or tokens + length > args.training_token_budget:
            break
        tokens += length
        chosen.append(index)
    steps = [[[index] for index in chosen[position:position + 4]] for position in range(0, len(chosen), 4)]
    if not steps:
        raise ValueError('no reviewed rationale fits the tokenizer or supervised-token budget')
    termination = (rft_terminal_targets([examples[index] for index in chosen], tokenizer)
                   if args.rft_end_supervision == 'dual-stop' else None)
    probe_question = used[chosen[0]]['question']
    before = fingerprint(torch, model, prompt_tokens(tokenizer, probe_question)[:24])
    args.output.mkdir(mode=0o700, parents=True)
    snapshots = []
    record_checkpoints = getattr(args, 'record_rft_adapters', False)
    roles = source_rft_snapshot_roles(len(steps)) if record_checkpoints else {}
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    initial_parameters = sc_train.snapshot_parameters(trainable) if record_checkpoints else None

    def save_adapter(step, seen_tokens, current_model):
        if step not in roles:
            return
        path = args.output / 'rft_adapters' / f'step-{step:06d}'
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
        current_model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
        files = {file.name: sha(file) for file in sorted(path.iterdir()) if file.is_file()}
        if not {'adapter_model.safetensors', 'adapter_config.json'} <= set(files):
            raise RuntimeError("the RFT checkpoint did not include loadable LoRA weights")
        snapshots.append({'optimizer_step': step, 'assistant_loss_tokens_seen': seen_tokens,
                          'roles': roles[step], 'path': path.relative_to(args.output).as_posix(),
                          'cumulative_update_from_initial': sc_train.parameter_delta(torch, trainable, initial_parameters),
                          'files': files})

    frozen, review = reviewer(args, rows, reviewable, evidence_path=args.output / 'source-review.jsonl',
                              reward_rows=reward_rows)
    if frozen != kept or preview['derivations_sha256'] != review['derivations_sha256']:
        raise ValueError('source review changed before the first update')
    training = train_model(torch, model, examples, steps, tokenizer,
                           {'warmup_fraction': 0.03, 'weight_decay': 0.01, 'max_grad_norm': 1.0,
                            'gradient_checkpointing': True}, args.learning_rate, device, 'bf16',
                           end_supervision=args.rft_end_supervision, audit_loss=record_checkpoints,
                           audit_update_step=1 if record_checkpoints else None,
                           checkpoint=save_adapter if record_checkpoints else None)
    if training['assistant_loss_tokens'] != tokens or training['optimizer_steps'] != len(steps):
        raise ValueError('actual RFT differs from the frozen source-reviewed training plan')
    if record_checkpoints and (len(snapshots) != len(roles) or training['update_audit']['update_l2'] <= 0
                               or any(row['cumulative_update_from_initial']['update_l2'] <= 0 for row in snapshots)):
        raise RuntimeError("a planned RFT snapshot or actual parameter delta is missing")
    return {'loss_type': 'causal_lm_token_mean', 'training': training, 'rationale_review': review,
            'end_supervision': args.rft_end_supervision, 'termination_targets': termination,
            'encoding_exclusions': excluded, 'planned_passes': args.rft_epochs, 'supervised_token_cap': args.training_token_budget,
            'actual_exposures': len(chosen), 'unique_reviewed_traces_exposed': len(set(chosen)),
            **({'rft_adapter_checkpoints': snapshots, 'distinct_rft_checkpoint_steps': len(snapshots)}
               if record_checkpoints else {}),
            'training_examples_sha256': digest([used[index]['id'] for index in chosen]), 'lora': LORA, 'lora_targets': targets,
            'export': export_candidate(args.output, model, tokenizer, template, eos, probe_question, torch, before)}


def runtime_git_identity():
    try:
        identity = sc_train.git_identity()
    except OSError:
        identity = {'commit': None, 'branch': None, 'dirty': None}
    declared = os.environ.get('STA324_RUNTIME_SOURCE_COMMIT', '')
    if not identity.get('commit') and re.fullmatch(r'[a-f0-9]{40}', declared):
        identity = {'commit': declared, 'branch': None, 'dirty': True, 'transport': 'verified_source_archive_with_runner_overlay'}
    return identity


class OnlineGroupRejected(ValueError):
    pass


class OnlineGroupsExhausted(ValueError):
    pass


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
        rewards = []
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
            reward = offline_reward(row, record,
                                    reward_version=getattr(args, "reward_version", REWARD_VERSION))
            unscorable += reward.value is None
            rewards.append(reward.value)
            ids.append(sample.ids)
            if sample.prompt_ids != encode_prompt(row["question"]):
                raise ValueError("online rollout tokenized an inconsistent question prompt")
        if unscorable:
            raise OnlineGroupRejected(f"GRPO stopped before the group optimizer step: {unscorable} unscoreable completion(s)")
        if getattr(args, 'require_online_mixed', False) and set(rewards) != {0, 1}:
            raise OnlineGroupRejected('online rewards were constant; group skipped before optimizer step')
        return {"prompt_ids": [encode_prompt(row["question"])] * len(ids), "completion_ids": ids, "logprobs": None}

    return generate_group


class RewardWarningFilter(logging.Filter):
    def filter(self, record):
        return not record.getMessage().startswith("All reward functions returned None for the following kwargs:")


def verify_grpo_admission(args, report):
    if report.get("reward_version", REWARD_VERSION) != getattr(args, "reward_version", REWARD_VERSION):
        raise ValueError("offline and online GRPO must use the same frozen reward version")
    if report.get('question_identity') != IDENTITY_VERSION:
        raise ValueError('legacy or development rollout evidence cannot admit optimizer updates; use a newly frozen canonical pool')
    online = {"seed": args.seed, "attempts_per_question": args.generations, "max_tokens": args.max_tokens,
              "temperature": args.temperature, "top_p": args.top_p, "eos_ids": [151643, 151645]}
    if report["sampling"] != online:
        raise ValueError("GRPO requires offline and online sampling parameters with the same group size and token cap")
    if args.min_mixed_groups < 1 or report["fully_scored_mixed_groups"] < args.min_mixed_groups:
        raise ValueError(f"GRPO requires {args.min_mixed_groups} fully scored offline groups with mixed mathematical rewards; "
                         f"verified {report['fully_scored_mixed_groups']}")


def fully_scored_mixed_questions(rows, report):
    verified_mixed = {group['identity_sha256'] for group in report['canonical_question_groups']['groups']
                      if group['status'] == 'complete_mixed'}
    available = [row for row in canonical_representatives(rows, canonical_answer)
                 if text_hash(canonical_question_id(row)) in verified_mixed]
    if len(available) != len(verified_mixed):
        raise ValueError('verified mixed groups could not be bound to the exact source pool')
    return available


def select_grpo_questions(args, rows, report):
    available = fully_scored_mixed_questions(rows, report)
    selected = available[:args.max_updates]
    if len(selected) < args.min_mixed_groups:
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
    online_rows = selected
    args.require_online_mixed = args.source == 'actual-learning'
    if args.require_online_mixed:
        if args.checkpoint_kind != 'base' or args.generations != 4 or args.max_tokens != 512 or args.learning_rate != 1e-6:
            raise ValueError('actual G1 requires original Base, G=4, cap=512 and lr=1e-6')
        if not 0 <= args.online_spares <= MAX_UPDATES:
            raise ValueError('invalid online spare-group limit')
        allowed = min(max_steps + args.online_spares, args.token_budget // (args.generations * args.max_tokens))
        online_rows = fully_scored_mixed_questions(rows, offline_report)[:allowed]
    budget = settings(seed=args.seed, attempts=args.generations, max_tokens=args.max_tokens,
                      token_budget=args.token_budget, temperature=args.temperature, top_p=args.top_p)
    try:
        actual_trl = version("trl")
        from datasets import Dataset
        from trl import GRPOConfig, GRPOTrainer
        from transformers import TrainerCallback
    except ImportError as error:
        raise ValueError("GRPO requires the course environment's TRL and datasets packages") from error
    if actual_trl != TRL_VERSION:
        raise ValueError(f"GRPO budget and reward hooks are verified for TRL {TRL_VERSION}; found {actual_trl}")
    torch, device, model, tokenizer, eos, targets = open_training_checkpoint(args, model_dir, template)
    tokenizer.padding_side = "left"
    if any(len(prompt_tokens(tokenizer, row["question"])) + args.max_tokens > 2048 for row in online_rows):
        raise ValueError("GRPO pilot prompt plus completion budget exceeds 2048 tokens")
    before = fingerprint(torch, model, prompt_tokens(tokenizer, selected[0]["question"])[:24])
    model.train()
    args.output.mkdir(mode=0o700, parents=True)
    lookup = {row["question"]: row for row in online_rows}
    contract = {**budget, "source": source, "checkpoint": parent, "eos_ids": eos, "kind": "grpo-online",
                "loss_type": args.loss_type, "trl": actual_trl, "planned_updates": max_steps,
                "reward_version": args.reward_version,
                'question_identity': IDENTITY_VERSION,
                'available_online_groups': len(online_rows),
                "selected_ids_sha256": digest([canonical_question_id(row) for row in online_rows])}
    dataset = Dataset.from_list([{"prompt": row["question"]} for row in selected])

    def strict_math_reward(prompts, completion_ids, **unused):
        rewards = []
        for question, ids in zip(prompts, completion_ids, strict=True):
            record = completion_record(ids, decode_completion(tokenizer, ids, eos), eos, args.max_tokens)
            checked = offline_reward(lookup[question], record, reward_version=args.reward_version)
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
                        push_to_hub=False, log_completions=False, seed=args.seed,
                        logging_strategy='steps', logging_steps=1)
    telemetry = args.output / 'online-diagnostics.jsonl'

    def event(data):
        with telemetry.open('a', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(data, ensure_ascii=True, allow_nan=False) + '\n')

    class StepTelemetry(TrainerCallback):
        def on_log(self, _args, state, control, logs=None, **_kwargs):
            numbers = {key: value for key, value in (logs or {}).items() if type(value) in {int,float}
                       and math.isfinite(value)}
            event({'event': 'trainer_metrics', 'optimizer_steps': state.global_step, 'metrics': numbers,
                   'reference_kl': None, 'reference_kl_status': 'disabled_beta_zero'})

    candidate_order = iter(online_rows)

    class AuditedTrainer(GRPOTrainer):
        def _generate_and_score_completions(self, inputs):
            if not args.require_online_mixed:
                return super()._generate_and_score_completions(inputs)
            for row in candidate_order:
                keyed = canonical_question_id(row)
                try:
                    result = super()._generate_and_score_completions([{**item, 'prompt': row['question']} for item in inputs])
                except OnlineGroupRejected as failure:
                    event({'event': 'skipped_online_group', 'canonical_question_id': keyed,
                           'optimizer_steps': self.state.global_step, 'reason': str(failure)})
                    continue
                advantages = result['advantages'].detach().float().cpu().flatten().tolist()
                mask = result['completion_mask'].detach().cpu()
                if (len(advantages) != args.generations or not all(math.isfinite(x) for x in advantages)
                        or not min(advantages) < 0 < max(advantages) or mask.size(0) != args.generations
                        or not bool(mask.sum(dim=1).gt(0).all())):
                    raise ValueError('online complete mixed group failed the advantage or completion-mask check')
                event({'event': 'admitted_online_group', 'canonical_question_id': keyed,
                       'optimizer_steps_before': self.state.global_step, 'advantages': advantages,
                       'active_completion_tokens': mask.sum(dim=1).tolist(), 'padded_completion_width': mask.size(1)})
                return result
            raise OnlineGroupsExhausted('bounded pool exhausted before requested effective mixed updates')

    incomplete = None
    with RolloutStore(args.output / "online-rollouts.sqlite3", contract) as store:
        hook = grpo_rollout_hook(online_rows, store,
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
            trainer = AuditedTrainer(model=model, processing_class=tokenizer, args=config, train_dataset=dataset,
                                     reward_funcs=strict_math_reward, rollout_func=hook, callbacks=[StepTelemetry()])
            if trainer.accelerator.num_processes != 1 or set(trainer.eos_token_ids) != set(eos):
                raise ValueError("TRL context does not match the authorized GPU or stop-token contract")
            try:
                result = trainer.train()
            except OnlineGroupsExhausted as error:
                incomplete = {'status': 'INSUFFICIENT_ONLINE_COMPLETE_MIXED_GROUPS', 'optimizer_updates': trainer.state.global_step,
                              'planned_updates': max_steps, 'reason': str(error)}
        finally:
            model.generation_config.eos_token_id = original_eos
            trl_logger.removeFilter(redact)
        online_report, _ = audit(online_rows, store, verify_raw=raw_verifier(tokenizer, eos),
                                 reward_version=args.reward_version)
    if incomplete is not None:
        incomplete.update(online_rollout=online_report, telemetry_sha256=sha(telemetry) if telemetry.is_file() else None)
        sc_train.write_object(args.output / 'partial-report.json', incomplete)
        raise ValueError(incomplete['reason'])
    if (result.global_step != max_steps or not math.isfinite(result.training_loss)
            or online_report["fully_scored_mixed_groups"] < (max_steps if args.require_online_mixed else 1)):
        raise ValueError("GRPO candidate lacks verified updates, finite loss or fully scored mixed online rewards")
    online_report["optimizer_updates"] = result.global_step
    return {"trl": actual_trl, "loss_type": args.loss_type, "scale_rewards": config.scale_rewards,
            "runtime": {"torch": torch.__version__, "transformers": version("transformers"),
                        "peft": version("peft"), "datasets": version("datasets"), "accelerate": version("accelerate")},
            "training": {"optimizer_steps": result.global_step, "loss": result.training_loss,
                         "lr_scheduler_type": "constant", "warmup_steps": 0},
            "online_rollout": online_report, "lora_targets": targets, 'online_diagnostics_sha256': sha(telemetry),
            "export": export_candidate(args.output, model, tokenizer, template, eos, selected[0]["question"],
                                       torch, before)}


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--source", choices=("d0", "solo", 'actual-learning'), required=True)
    shared.add_argument("--reward-version", choices=SUPPORTED_REWARD_VERSIONS, default=REWARD_VERSION,
                        help="frozen offline evaluator, also used for online GRPO rewards")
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
    for action in ('collect', 'greedy'):
        sampling = commands.add_parser(action, parents=[shared])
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
    rationale = commands.add_parser('rationale-audit', parents=[shared], help='CPU-only deterministic source proof audit')
    rationale.add_argument('--rollouts', type=Path, required=True)
    rationale.add_argument('--evidence', type=Path, required=True)
    rft_parser = commands.add_parser("rft", parents=[shared], help="train on source-verified rationales")
    continued = commands.add_parser("continue-sft", parents=[shared],
                                    help="matched RFT control using original pinned Solo supervision")
    review_mode = rft_parser.add_mutually_exclusive_group(required=True)
    review_mode.add_argument('--decisions', type=Path, help='existing explicit human-review protocol')
    review_mode.add_argument('--source-rationale-review', action='store_true', help='replay source arithmetic attestation before Base RFT')
    for source_review in (rationale, rft_parser):
        source_review.add_argument('--independent-review', nargs=2, metavar=('JSONL', 'SHA256'),
                                   help='pinned independent arithmetic-agent approvals for source-only RFT')
        source_review.add_argument('--independent-proofs', nargs=2, metavar=('JSONL', 'SHA256'),
                                   help='pinned evidence for the independent source review')
        source_review.add_argument('--rft-end-supervision', choices=('template','dual-stop'), default='template',
                                   help='dual-stop replaces only the loss on an existing native turn-end label')
    rft_parser.add_argument('--rft-epochs', type=int, default=1)
    rft_parser.add_argument('--record-rft-adapters', action='store_true',
                            help='retain early, middle and final LoRA with realized update telemetry')
    continued.add_argument('--decisions', type=Path, required=True, help='same reviews for both paired arms')
    for supervised in (rft_parser, continued):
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
    grpo_parser.add_argument('--online-spares', type=int, default=4)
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
        source_rft_mode = args.action == 'rft' and args.source_rationale_review
        if getattr(args, 'record_rft_adapters', False) and not source_rft_mode:
            raise ValueError("RFT adapter snapshots require audited source RFT mode")
        independent = getattr(args, 'independent_review', None)
        proofs = getattr(args, 'independent_proofs', None)
        if bool(independent) != bool(proofs) or independent and not (source_rft_mode or args.action == 'rationale-audit'):
            raise ValueError('independent RFT requires both pinned agent approvals and proofs in source-review mode')
        if getattr(args, 'rft_end_supervision', 'template') == 'dual-stop' and not (
                source_rft_mode or args.action == 'rationale-audit'):
            raise ValueError('RFT dual-stop requires the independently audited Base source RFT mode')
        if training:
            experiment_id = args.experiment_id or f"SC-{args.action.upper()}"
            update_cap = MAX_SOURCE_RFT_UPDATES if source_rft_mode else MAX_UPDATES
            if (source["usage"] != "training" or not 1 <= args.max_updates <= update_cap
                    or not 0 < args.learning_rate < 1 or args.output.exists()
                    or not re.fullmatch(r"SC-[A-Za-z0-9-]+", experiment_id)):
                raise ValueError("updates require a verified training pool, SC experiment ID, new directory and capped update plan")
        if args.action in {"rft", "continue-sft"} and args.checkpoint_kind == "base" and not source_rft_mode:
            raise ValueError("matched supervised continuations require a verified SFT parent")
        model_dir, template, parent = checkpoint(args, source)
        if args.action in {'collect', 'greedy'}:
            return collect_run(args, rows, source, model_dir, template, parent)
        report, reviewable, reward_rows = offline(args, rows, source, parent, model_dir, template)
        if args.action == 'rationale-audit':
            if args.source != 'actual-learning' or report.get('question_identity') != IDENTITY_VERSION:
                raise ValueError('source-arithmetic review requires the verified actual-learning pool')
            kept, evidence = source_rationale_review(args, rows, reviewable, evidence_path=args.evidence, reward_rows=reward_rows)
            if args.rft_end_supervision == 'dual-stop':
                tokenizer, _ = local_tokenizer(model_dir, template)
                examples, used, excluded = source_rft_examples(kept, tokenizer, 2048)
                evidence.update(encoding_exclusions=excluded, training_examples_sha256=digest([row['id'] for row in used]),
                                assistant_tokens=sum(row.assistant_tokens for row in examples),
                                termination_targets=rft_terminal_targets(examples, tokenizer))
            return {'status': 'CPU_RATIONALE_AUDIT', 'optimizer_updates': 0, 'ledger_sha256': report['ledger_sha256'], **evidence}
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
        if source_rft_mode:
            result = source_rft(args, rows, model_dir, template, reviewable, reward_rows)
        elif args.action in {"rft", "continue-sft"}:
            result = supervised_continuation(args, rows, parent, model_dir, template, reviewable)
        else:
            result = grpo(args, rows, source, parent, model_dir, template, report)
        manifest = {"status": "PASS", "scope": "LOCAL_METRIC", "method": args.action, "mode": "pilot",
                    "experiment_id": experiment_id, "run_id": args.output.name, "formal_evaluation": "NOT_RUN",
                    "model": parent["base_provenance"], "checkpoint": parent, "offline_reward": report,
                    "data": {**source, "release_status": source["status"], "status": "DATA_PROVENANCE_VERIFIED"},
                    "max_updates": args.max_updates, "learning_rate": args.learning_rate,
                    "git": runtime_git_identity(), "runner_sha256": sha(Path(__file__)), **result}
        sc_train.write_object(args.output / "run_manifest.json", manifest)
        return {"status": "PASS", "method": args.action, "updates": result["training"]["optimizer_steps"],
                "loss_type": result["loss_type"], "manifest_sha256": sha(args.output / "run_manifest.json")}
    except (OSError, ValueError, ImportError, sqlite3.Error) as error:
        parser.error(str(error))
    except (KeyError, TypeError) as error:
        parser.error(f"malformed private source, checkpoint or rollout evidence ({type(error).__name__})")


if __name__ == "__main__":
    print(json.dumps(cli(), indent=2, allow_nan=False))
