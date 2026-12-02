"""Compare course supervision with the historical CPU trainer encoder and collator."""

import argparse
import ast
from collections import Counter
import hashlib
import importlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
from tarfile import open as open_tar
from types import SimpleNamespace

from .release import build_labels, rows, sha_file, write_json, write_rows


TOKENIZER_FILES = {"config.json", "generation_config.json", "merges.txt", "tokenizer.json",
                   "tokenizer_config.json", "vocab.json"}
REPAIR_SHA256 = "2e3432cbb74113292cb278b2cb6e3bd48e23342be015fe105b51ce8c051147d1"


def read_historical(evidence):
    with open_tar(evidence, "r:gz") as archive:
        run = json.load(archive.extractfile("stop-profile/run_manifest.json"))
        repair = archive.extractfile("termination_audit_two_stop.py").read()
    terminal = run["training"]["terminal_objective"]
    if hashlib.sha256(repair).hexdigest() != REPAIR_SHA256 or terminal["evidence_script_sha256"] != REPAIR_SHA256:
        raise ValueError("historical terminal repair differs from the run receipt")
    return run, terminal, repair


def authenticate(tokenizer, template, runner_repo, run):
    model = run["model"]
    actual = {name: sha_file(tokenizer / name) for name in sorted(TOKENIZER_FILES)}
    if actual != {name: model["files"][name] for name in sorted(TOKENIZER_FILES)}:
        raise ValueError("local tokenizer bytes differ from the historical stop-repair run")
    if sha_file(template) != model["template_sha256"]:
        raise ValueError("course template bytes differ from the historical stop-repair run")
    runner_source = runner_repo / "scripts/sc_train.py"
    runner_bytes = runner_source.read_bytes()
    runner_hash = hashlib.sha256(runner_bytes.replace(b"\r\n", b"\n")).hexdigest()
    if runner_hash != run["runner_sha256"]:
        raise ValueError("trainer bytes differ from the historical stop-repair run")
    sys.path[:0] = [str(runner_repo / "scripts"), str(runner_repo / "src")]
    runner = importlib.import_module("sc_train")
    if Path(runner.__file__).resolve() != runner_source.resolve():
        raise ValueError("the requested historical runner was not imported")
    return runner, actual, runner_hash


def parse_training_record(row):
    messages = row["messages"]
    if (not isinstance(messages, list) or len(messages) != 2
            or [item.get("role") for item in messages] != ["user", "assistant"]):
        raise ValueError("expected exactly a user turn and an assistant turn")
    question, target = (item.get("content") for item in messages)
    if (not isinstance(question, str) or not question.strip() or not isinstance(target, str)
            or target != target.strip()):
        raise ValueError("empty question or unstable assistant text boundaries")
    marker = r"\boxed{"
    start = target.rfind(marker)
    if start < 0 or not target.endswith("}"):
        raise ValueError("the final target requires a terminal boxed answer")
    answer_start = start + len(marker)
    depth = 1
    for offset in range(answer_start, len(target)):
        depth += (target[offset] == "{") - (target[offset] == "}")
        if depth == 0:
            break
    if depth or offset != len(target) - 1 or offset == answer_start:
        raise ValueError("the terminal boxed answer has invalid boundaries")
    answer = target[answer_start:offset]
    if "answer" in row and str(row["answer"]) not in (answer, target[start:]):
        raise ValueError("the explicit gold answer differs from the assistant's final box")
    rationale = target[:start].strip()
    if target != (rationale + "\n\n" if rationale else "") + target[start:]:
        raise ValueError("the dataset text is not the trainer's rationale/answer projection")
    return {"question": question, "answer": answer, "rationale": rationale}


def terminal_probe(torch, terminal, repair):
    """Use the verified historical hook with controlled logits and no model weights."""
    turn_end = terminal["supervised_token"]
    allowed = tuple(terminal["accepted_tokens"])
    if set(allowed) != {151643, 151645} or turn_end != 151645:
        raise ValueError("the repaired run did not use the historical dual-stop objective")
    syntax = ast.parse(repair)
    matches = [node for node in syntax.body if isinstance(node, ast.FunctionDef) and node.name == "two_stop_training"]
    if len(matches) != 1:
        raise ValueError("the evidence script does not identify a unique terminal loss hook")
    scope = {"EOS": allowed, "TURN_END": turn_end}
    exec(compile(ast.Module(body=matches, type_ignores=[]), "<verified stop-repair hook>", "exec"), scope)

    class Probe(torch.nn.Module):
        def forward(self, labels):
            logits = torch.full((1, labels.size(1), max(allowed) + 1), -30, dtype=torch.float32)
            logits[0, 0, 23] = 4
            logits[0, :2, 24] = 3
            logits[0, 1, allowed[0]] = 5
            logits[0, 1, turn_end] = 2
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
            return SimpleNamespace(loss=loss, logits=logits)

    probe = Probe()
    labels = torch.tensor([[-100, 23, turn_end, -100]])
    native = probe(labels=labels)
    repaired = scope["two_stop_training"](lambda _torch, model: model(labels=labels))(torch, probe)
    answer = native.logits[0, 0]
    stop = native.logits[0, 1]
    expected = ((answer.logsumexp(dim=-1) - answer[23])
                + (stop.logsumexp(dim=-1) - stop[list(allowed)].logsumexp(dim=-1))) / 2
    torch.testing.assert_close(repaired.loss, expected, rtol=1e-6, atol=1e-6)
    return {"shape": list(native.logits.size()), "native_single_stop_loss": native.loss.item(),
            "historical_hook_loss": repaired.loss.item(), "independent_shifted_dual_stop_loss": expected.item(),
            "matched": True, "synthetic_logits": True}


def inspect_partition(data, variant, tokenizer, template, terminal, limit, runner, torch):
    expected, problems = [], []
    seen = set()
    for row in rows(data):
        identifier = row["candidate_id"]
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError(f"missing or repeated candidate ID in {variant}")
        seen.add(identifier)
        try:
            example = parse_training_record(row)
            if bool(example["rationale"]) != (variant == "D2"):
                raise ValueError("unexpected rationale presence for variant")
            if any(runner.SPECIAL.search(value) for value in example.values()):
                raise ValueError("content would fail the trainer's role-delimiter validation")
            want = build_labels(tokenizer, row["messages"], set(terminal["accepted_tokens"]), limit)
            encoded = runner.encode_row(example, tokenizer, template)
            if (list(encoded.input_ids) != want["input_ids"] or list(encoded.labels) != want["labels"]
                    or encoded.assistant_tokens != want["supervised_tokens"] or len(encoded.prompt_ids) != want["prompt_tokens"]):
                raise ValueError("independent mask differs from actual trainer encoding")
            stop = want["end_position"]
            if (want["end_token_id"] != terminal["supervised_token"] or not want["prompt_tokens"]
                    or any(token in terminal["accepted_tokens"] for token in want["labels"][want["prompt_tokens"]:stop])):
                raise ValueError("invalid or multiple supervised assistant stop targets")
            visible = tokenizer.decode(encoded.input_ids[want["prompt_tokens"]:stop], skip_special_tokens=False,
                                       clean_up_tokenization_spaces=False)
            if visible != row["messages"][-1]["content"]:
                raise ValueError("supervised region differs from final answer or complete source rationale")
            want["candidate_id"] = identifier
            want["split"] = row.get("split")
            want["group_id"] = row.get("group_id")
            want["family"] = row.get("structure_family", row.get("family", row.get("meta", {}).get("family")))
            want["causal_stop_logit_index"] = stop - 1
            want["masked_template_suffix_ids"] = want["input_ids"][stop + 1:]
            if tokenizer.decode(want["masked_template_suffix_ids"], skip_special_tokens=False) != "\n":
                raise ValueError("course template suffix must be a masked newline")
            key = (identifier, example["question"], example["answer"], want["split"], want["group_id"])
            expected.append((encoded, want, key))
        except ValueError as exc:
            problems.append({"candidate_id": identifier, "reason": str(exc)})

    passed = []
    for start in range(0, len(expected), 8):
        batch = expected[start:start + 8]
        actual = runner.batch_tensors(torch, [item[0] for item in batch], tokenizer.pad_token_id, "cpu")
        width = actual["labels"].size(1)
        for index, (_, want, pair_key) in enumerate(batch):
            pad = width - want["total_tokens"]
            expected_batch = {"input_ids": want["input_ids"] + [tokenizer.pad_token_id] * pad,
                              "labels": want["labels"] + [-100] * pad,
                              "attention_mask": [1] * want["total_tokens"] + [0] * pad}
            captured = {name: tensor[index].tolist() for name, tensor in actual.items()}
            if captured != expected_batch:
                problems.append({"candidate_id": want["candidate_id"], "reason": "ACTUAL_COLLATOR_TENSOR_MISMATCH"})
                continue
            shifted = actual["labels"][index, 1:]
            if (int(shifted.eq(terminal["supervised_token"]).sum()) != 1
                    or int(shifted[want["causal_stop_logit_index"]]) != terminal["supervised_token"]
                    or int(shifted.ne(-100).sum()) != want["supervised_tokens"]):
                problems.append({"candidate_id": want["candidate_id"], "reason": "CAUSAL_SHIFT_MISMATCH"})
                continue
            want["actual_collator"] = captured
            want["collator_padding"] = pad
            passed.append((want, pair_key))
    return passed, problems, len(seen)


def summarize(passed, problems, count):
    items = [item for item, _ in passed]
    tokens_by_family = Counter()
    for item in items:
        tokens_by_family[item["family"] or "unclassified"] += item["supervised_tokens"]
    return {"status": "REVISE" if problems else "PASS" if count else "EMPTY_INPUT",
            "rows": count, "rows_pass": len(items), "rows_fail": len(problems),
            "total_tokens": sum(item["total_tokens"] for item in items),
            "supervised_tokens": sum(item["supervised_tokens"] for item in items),
            "supervised_content_tokens": sum(item["supervised_tokens"] - 1 for item in items),
            "max_sequence_tokens": max((item["total_tokens"] for item in items), default=0),
            "supervised_stop_counts": dict(Counter(item["end_token_id"] for item in items)),
            "padding_tokens_checked": sum(item["collator_padding"] for item in items),
            "supervised_tokens_by_family": dict(tokens_by_family),
            "rejection_reasons": dict(Counter(item["reason"] for item in problems))}


def run(d1, d2, short_only, tokenizer_dir, template_path, runner_repo, evidence, out):
    import torch
    from transformers import AutoTokenizer

    history, terminal, repair = read_historical(evidence)
    runner, verified, runner_hash = authenticate(tokenizer_dir, template_path, runner_repo, history)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True, trust_remote_code=False,
                                              padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if ({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")} != set(terminal["accepted_tokens"])
            or tokenizer.pad_token_id is None or not tokenizer.is_fast):
        raise ValueError("tokenizer lacks the historical stop identities, padding or offsets")
    template = template_path.read_text(encoding="utf-8-sig")
    tokenizer.chat_template = template
    max_length = history["shared"]["max_sequence_length"]
    probe = terminal_probe(torch, terminal, repair)
    variants = {"D1": d1, "D2": d2, **({"short-only": short_only} if short_only is not None else {})}
    results = {name: inspect_partition(path, name, tokenizer, template, terminal, max_length, runner, torch)
               for name, path in variants.items()}
    pair_keys_match = [key for _, key in results["D1"][0]] == [key for _, key in results["D2"][0]]
    totals = {name: summarize(*result) for name, result in results.items()}
    status = ("REVISE" if not pair_keys_match or any(item["rows_fail"] for item in totals.values())
              else "PASS" if totals["D1"]["rows"] else "EMPTY_PAIRED_INPUT")
    receipt = {"status": status, "audit_code_sha256": sha_file(Path(__file__)),
               "historical_training_git": history["git"], "runner_normalized_sha256": runner_hash,
               "historical_evidence_sha256": sha_file(evidence), "history_runtime": history["runtime"],
               "runtime": {"torch": version("torch"), "transformers": version("transformers"),
                           "tokenizers": version("tokenizers"), "device": "cpu"},
               "tokenizer_sha256": verified, "course_template_sha256": sha_file(template_path),
               "input_files_sha256": {name: sha_file(path) for name, path in variants.items()},
               "variants": totals, "pairs_match_in_order": pair_keys_match, "max_length": max_length,
               "truncations_performed": 0, "pad_id": tokenizer.pad_token_id, "terminal_policy": terminal,
               "terminal_hook_probe": probe, "model_loaded": False, "gpu_used": False, "optimizer_steps": 0}
    out.mkdir(parents=True, exist_ok=False)
    for name, (passed, problems, _) in results.items():
        write_rows(out / f"{name}.labels.jsonl", (item for item, _ in passed))
        write_rows(out / f"{name}.rejections.jsonl", problems)
    receipt["outputs_sha256"] = {p.name: sha_file(p) for p in sorted(out.iterdir())}
    write_json(out / "collator_audit.json", receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("d1", "d2", "tokenizer", "template", "runner-repo", "historical-evidence", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--short-only", type=Path)
    args = parser.parse_args(argv)
    receipt = run(args.d1, args.d2, args.short_only, args.tokenizer, args.template, args.runner_repo,
                  args.historical_evidence, args.out)
    print(json.dumps({"status": receipt["status"], "variants": receipt["variants"]}, indent=2))
    return 2 if receipt["status"] == "REVISE" else 0


if __name__ == "__main__":
    raise SystemExit(main())
