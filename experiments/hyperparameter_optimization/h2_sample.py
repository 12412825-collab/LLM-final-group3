"""Freeze and sample a train-only H2 temperature panel with the Mao V4 scorer."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import sys


TEMPERATURES = (0.5, 0.7, 0.9, 1.1)
EXPANSION_TEMPERATURES = (0.7, 0.9, 1.1)
QUOTAS = {"under": 16, "answerable": 32}
ROLES = {"under": "witnessed_none", "answerable": "numeric"}
TRAVEL_SUPPLEMENT_SIZE = 4
DRAWS = 16
SEED = 42
SCORER_SHA = "8e99492c0f979d94db452a12520b0490dd60de19f2efc9d6e31eec33d7ad4991"
TEMPLATE_SHA = "8673dc788378c69c2a7a53f4f55724532eebd68cf78b0ca2fb1869101be15f9c"
ADAPTER_SHA = "b2e95ad06521a4193f9e81e74e56087f0ec1713b2208c54d76e63401fa80d16c"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")


def seeded(text):
    return sha256(f"h-line/h2/{SEED}/{text}".encode()).digest()


def order_strata(queues):
    order = sorted(queues, key=seeded)
    while any(queues.values()):
        for key in order:
            if queues[key]:
                yield queues[key].popleft()


def panel_row(row, difficulty):
    return dict(question_id=row["id"], source_id=row["source_id"], archive_id=row["archive_id"],
                role=ROLES[row["role"]], family=row["family"], difficulty=difficulty.get(row["id"], "unmeasured"),
                problem=row["problem"], ground_truth=row["ground_truth"], proof_sha256=row["proof_sha256"],
                answer_encoding=row.get("answer_encoding", "scalar"), prompt_tokens=row["prompt_tokens"],
                seen_sft=row["seen_sft"], seen_sft_source=row["seen_sft_source"])


def select_panel(approved, difficulty):
    selected = []
    sources = set()
    for role, quota in QUOTAS.items():
        families = defaultdict(lambda: defaultdict(deque))
        for row in sorted(approved, key=lambda item: seeded(item["id"])):
            if row["role"] == role:
                families[row["family"]][difficulty.get(row["id"], "unmeasured")].append(row)
        ordered = {family: deque(order_strata(bins)) for family, bins in families.items()}
        count = 0
        for row in order_strata(ordered):
            archive = row["archive_id"]
            if archive in sources:
                continue
            sources.add(archive)
            selected.append(panel_row(row, difficulty))
            count += 1
            if count == quota:
                break
        if count != quota:
            raise ValueError(f"Insufficient independent training archives for role {role}")
    return sorted(selected, key=lambda row: seeded(row["question_id"]))


def select_travel_supplement(approved, difficulty, main_panel):
    archives = {row["archive_id"] for row in main_panel}
    bins = defaultdict(deque)
    for row in sorted(approved, key=lambda item: seeded(item["id"])):
        if row["family"] == "travel" and row["role"] == "under" and not row["seen_sft_source"]:
            bins[difficulty.get(row["id"], "unmeasured")].append(row)
    selected = []
    for row in order_strata(bins):
        archive = row["archive_id"]
        if archive in archives:
            continue
        archives.add(archive)
        selected.append(panel_row(row, difficulty))
        if len(selected) == TRAVEL_SUPPLEMENT_SIZE:
            return selected
    raise ValueError("Insufficient disjoint certified travel sources for the supplement")


def freeze(args):
    manifest_path = args.release / "release.json"
    approved_path = args.release / "approved.jsonl"
    if digest(manifest_path) != args.release_sha:
        raise ValueError("The selected training release identity differs")
    manifest = read_json(manifest_path)
    if manifest["scope"] != "train_only" or manifest["protected_overlap"] != 0:
        raise ValueError("The training release does not certify protected-source isolation")
    approved_sha = manifest["files"]["approved.jsonl"]
    if digest(approved_path) != approved_sha:
        raise ValueError("The training roster differs from the frozen manifest")
    approved = rows(approved_path)
    ids = {row["id"] for row in approved}
    if (len(approved) != manifest["questions"] or len(ids) != len(approved)
            or any(row["split"] != "train" or row["approved"] is not True or row["role"] not in QUOTAS for row in approved)):
        raise ValueError("The frozen roster contains malformed or ineligible questions")
    if any(type(row["seen_sft"]) is not bool or type(row["seen_sft_source"]) is not bool
           or (row["seen_sft"] and not row["seen_sft_source"]) for row in approved):
        raise ValueError("The freeze requires verified SFT exposure labels")
    difficulty = read_json(args.difficulty) if args.difficulty else {}
    allowed_bins = {"0", "1-3", "4-7", "8-9", "10"}
    if any(ident not in ids or label not in allowed_bins for ident, label in difficulty.items()):
        raise ValueError("Difficulty bins must use certified training IDs and observed K10 hit bins")
    if not re.fullmatch(r"[0-9a-f]{64}", args.checkpoint_sha):
        raise ValueError("The exported BF16 parent needs a SHA-256 identity")
    main_panel = select_panel(approved, difficulty)
    panel = select_travel_supplement(approved, difficulty, main_panel) if args.travel_supplement else main_panel
    args.output.mkdir(mode=0o700)
    panel_path = args.output / "panel.private.jsonl"
    with panel_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in panel:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(args.output / "contract.json", dict(
        panel_scope="unseen_sft_travel_supplement" if args.travel_supplement else "main_training_diagnostic",
        panel_sha256=digest(panel_path), release_sha256=args.release_sha, approved_sha256=approved_sha,
        checkpoint_sha256=args.checkpoint_sha, difficulty_sha256=digest(args.difficulty) if args.difficulty else None,
        questions=dict(Counter(row["role"] for row in panel)), difficulty=dict(Counter(row["difficulty"] for row in panel)),
        unseen_sft_source_counts=dict(Counter(row["role"] for row in panel if not row["seen_sft_source"])),
        prompt_limit=manifest["prompt_limit"], temperatures=TEMPERATURES, draws=DRAWS, top_p=1.0, top_k=-1, seed=SEED,
    ))


def sample(args):
    import vllm
    from transformers import AutoTokenizer
    import reward_adapter
    from campaign_reward import assess
    from v4_reward import MAX_RESPONSE, STOP_IDS, response_terminal

    panel_path = args.panel / "panel.private.jsonl"
    contract = read_json(args.panel / "contract.json")
    if (contract["panel_sha256"] != digest(panel_path) or
            contract["checkpoint_sha256"] != digest(args.model / "model.safetensors")):
        raise ValueError("The selected panel or BF16 parent differs from the frozen H2 contract")
    if digest(args.scorer) != SCORER_SHA or digest(Path(reward_adapter.__file__)) != ADAPTER_SHA:
        raise ValueError("The scorer or reward adapter differs from the online campaign")
    if any(digest(path / "chat_template.jinja") != TEMPLATE_SHA for path in (args.model, args.tokenizer)):
        raise ValueError("The course template differs from the online campaign")
    temperatures = tuple(contract["temperatures"])
    if (temperatures not in (TEMPERATURES, EXPANSION_TEMPERATURES)
            or (contract["draws"], contract["top_p"], contract["top_k"], contract["seed"]) != (DRAWS, 1.0, -1, SEED)):
        raise ValueError("The frozen H2 sampling configuration differs")

    panel = rows(panel_path)
    worst_case_per_question = MAX_RESPONSE * DRAWS * len(temperatures)
    token_budget = len(panel) * worst_case_per_question if args.token_budget is None else args.token_budget
    if token_budget < worst_case_per_question:
        raise ValueError("The requested budget cannot cover all temperatures even for one question")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    template = (args.tokenizer / "chat_template.jinja").read_text("utf-8-sig")
    prompts = []
    for row in panel:
        encoded = tokenizer.apply_chat_template([dict(role="user", content=row["problem"])], chat_template=template,
                                                tokenize=True, add_generation_prompt=True)
        token_ids = encoded if isinstance(encoded, list) else encoded["input_ids"]
        if not 0 < len(token_ids) == row["prompt_tokens"] <= contract["prompt_limit"]:
            raise ValueError("The prompt token count differs from the frozen training release")
        prompts.append(dict(prompt_token_ids=token_ids))

    grader = reward_adapter.RewardAdapter(reward_adapter.load_course_scorer(args.scorer))
    args.output.mkdir(mode=0o700)
    raw_path = args.output / "samples.private.jsonl"
    engine = vllm.LLM(model=str(args.model), dtype="bfloat16", max_model_len=contract["prompt_limit"] + MAX_RESPONSE,
                     tensor_parallel_size=1, enforce_eager=True, attention_config={"backend": "TRITON_ATTN"},
                     gpu_memory_utilization=0.4, max_num_seqs=40, disable_log_stats=True)
    generated_tokens = Counter()
    completed_questions = 0
    with raw_path.open("x", encoding="utf-8", newline="\n") as stream:
        while completed_questions < len(panel):
            remaining = token_budget - sum(generated_tokens.values())
            size = min(8, len(panel) - completed_questions, remaining // worst_case_per_question)
            if not size:
                break
            start, end = completed_questions, completed_questions + size
            for temperature in temperatures:
                params = vllm.SamplingParams(n=DRAWS, temperature=temperature, top_p=contract["top_p"],
                                             top_k=contract["top_k"], max_tokens=MAX_RESPONSE, seed=SEED,
                                             stop_token_ids=sorted(STOP_IDS))
                groups = engine.generate(prompts[start:end], params, use_tqdm=False)
                count = sum(len(draw.token_ids) for group in groups for draw in group.outputs)
                generated_tokens[temperature] += count
                print(json.dumps(dict(temperature=temperature, batch_start=start, questions=size, generated_tokens=count)),
                      flush=True)
                for row, group in zip(panel[start:end], groups, strict=True):
                    if sorted(draw.index for draw in group.outputs) != list(range(DRAWS)):
                        raise ValueError("The temperature panel has incomplete or duplicated draws")
                    identity = {key: row[key] for key in ("question_id", "source_id", "role", "family",
                                                          "seen_sft", "seen_sft_source")}
                    for draw in group.outputs:
                        tokens = list(draw.token_ids)
                        finish, decoded = response_terminal(tokens, draw.finish_reason, MAX_RESPONSE)
                        completion = tokenizer.decode(decoded, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                        scored = assess(grader, completion, row["ground_truth"], row["role"], finish, len(tokens), row["answer_encoding"])
                        result = dict(identity, **scored, draw_index=draw.index, temperature=temperature, token_ids=tokens,
                                      raw_finish=draw.finish_reason, checkpoint_sha256=contract["checkpoint_sha256"])
                        stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
            completed_questions = end
    write_json(args.output / "receipt.json", dict(temperatures=generated_tokens, generated_tokens=sum(generated_tokens.values()),
                                                 completed_questions=completed_questions, target_questions=len(panel), token_budget=token_budget,
                                                 panel_sha256=contract["panel_sha256"], samples_sha256=digest(raw_path),
                                                 checkpoint_sha256=contract["checkpoint_sha256"], vllm=vllm.__version__))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_parser = commands.add_parser("freeze")
    sample_parser = commands.add_parser("sample")
    for name in ("release", "output"):
        freeze_parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("release-sha", "checkpoint-sha"):
        freeze_parser.add_argument(f"--{name}", required=True)
    freeze_parser.add_argument("--difficulty", type=Path)
    freeze_parser.add_argument("--travel-supplement", action="store_true")
    for name in ("panel", "model", "tokenizer", "scorer", "output"):
        sample_parser.add_argument(f"--{name}", type=Path, required=True)
    sample_parser.add_argument("--token-budget", type=int)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args)
    else:
        if "CUDA_VISIBLE_DEVICES" not in os.environ or not os.environ["CUDA_VISIBLE_DEVICES"].isdigit():
            sys.exit("Run sampling under the shared cost wrapper and the existing locked GPU entry point")
        sample(args)
