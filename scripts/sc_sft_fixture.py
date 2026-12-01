"""Generate and run offline synthetic Qwen3 fixtures for the paired SFT runner."""

import json
from pathlib import Path
import string


TEMPLATE = """{% for message in messages %}{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n<think>\\n' }}{% endif %}
"""


def build_fixture(root, runner, extra_qa=False):
    from tokenizers import Tokenizer, decoders
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Split
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen3Config, set_seed

    special = ["<pad>", "<unk>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    vocabulary = {char: index for index, char in enumerate(special + list(string.printable))}
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Split("", behavior="isolated")
    tokenizer.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", unk_token="<unk>",
        eos_token="<|im_end|>", bos_token="<|im_start|>", additional_special_tokens=special[4:],
        clean_up_tokenization_spaces=False,
    )
    base_dir = root / "synthetic_initial"
    set_seed(324)
    config = Qwen3Config(vocab_size=len(vocabulary), hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=192,
                         pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                         bos_token_id=tokenizer.bos_token_id)
    model = AutoModelForCausalLM.from_config(config)
    model.save_pretrained(base_dir, safe_serialization=True)
    tokenizer.save_pretrained(base_dir)
    template_path = root / "toy_chat_template.jinja"
    template_path.write_bytes(TEMPLATE.encode())
    row_values = [(1, "1+2?", "3", "Add."),
                  (2, "6-2?", "4", ""),
                  (3, "5+7?", "12", "Add two values."),
                  (4, "3*3?", "9", "Multiply."),
                  (5, "What is x?", "None", "x is unknown.")]
    if extra_qa:
        row_values.append((6, "long " * 60, "12", "Too long."))
    prepared = root / "synthetic_prepared"
    prepared.mkdir()
    split_counts = {}
    rows = {"train": [], "dev": []}
    for number, question, answer, rationale in row_values:
        row = {"id": f"toy-{number}", "source_doc_id": f"toy-doc-{number}",
               "cluster_id": runner.stable_hash(f"toy-cluster-{number}"), "question": question, "answer": answer}
        if rationale:
            row["rationale"] = rationale
        rows["dev" if number in {4, 5} else "train"].append(row)
    for name, split_rows in rows.items():
        path = prepared / f"{name}.jsonl"
        path.write_bytes("".join(json.dumps(row) + "\n" for row in split_rows).encode())
        split_counts[name] = {"rows": len(split_rows), "sha256": runner.sha(path)}
    runner.write_object(prepared / "manifest.json", {"schema_version": 1, "scope": runner.TOY,
                                                     "source_sha256": runner.stable_hash(row_values), "splits": split_counts})
    model_info = {"base_id": "locally generated random Qwen3Config", "template_sha256": runner.sha(template_path),
                  "files": {path.name: runner.sha(path) for path in sorted(base_dir.iterdir())}}
    return base_dir, template_path, prepared, tokenizer, model_info


def smoke(args, runner):
    import torch

    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    initial, template, prepared, tokenizer, model_info = build_fixture(args.output, runner, extra_qa=True)
    check_answer_section(tokenizer, runner)
    configuration, settings = runner.load_config(args.config, toy=True)
    splits, manifest = runner.load_splits(prepared, toy=True)
    encoded, _, counts = runner.encode_splits(splits, tokenizer, TEMPLATE, settings)
    for data, item in zip(splits["train"], encoded["train"]):
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": data["question"]}],
                                               chat_template=TEMPLATE, tokenize=False, add_generation_prompt=True)
        assert item.prompt_ids == tuple(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        full = tokenizer.decode(item.input_ids, skip_special_tokens=False)
        assert full.count("<think>") == full.count("</think>") == 1 and "system\n" not in full
    raw = "Add.\n</think>\n\n" + r"\boxed{3}"
    raw_row = {**splits["train"][0], "answer": "99", "completion": raw}
    raw_example = runner.encode_row(raw_row, tokenizer, TEMPLATE)
    raw_labels = [token for token in raw_example.labels if token != -100]
    assert tokenizer.decode(raw_labels[:-1], skip_special_tokens=False) == raw
    assert raw_labels[-1] == tokenizer.eos_token_id
    # Force unequal-length examples into one batch and inspect masks even though profiler microbatch is one.
    short, long = sorted(encoded["train"], key=lambda item: len(item.input_ids))[::2]
    if len(short.input_ids) == len(long.input_ids):
        raise AssertionError("smoke requires examples of different lengths")
    batch = runner.batch_tensors(torch, [short, long], tokenizer.pad_token_id, torch.device("cpu"))
    for index, row in enumerate((short, long)):
        assert batch["labels"][index, :len(row.prompt_ids)].eq(-100).all().item()
        assert batch["labels"][index, len(row.input_ids):].eq(-100).all().item()
        assert batch["labels"][index, 1:].ne(-100).sum().item() == row.assistant_tokens
        labels = [token for token in row.labels if token != -100]
        assert labels[-1] == tokenizer.eos_token_id and r"\boxed{" in tokenizer.decode(labels, skip_special_tokens=False)
    assert counts["train"]["excluded_overlength"] == 1 and counts["train"]["truncated"] == 0
    reports = []
    for candidate in runner.EXPERIMENTS:
        run_output = args.output / candidate
        reports.append(runner.run_candidate(args, configuration, settings, candidate, splits, manifest, model_info,
                                            initial, template, run_output, toy=True))
    comparison = runner.compare([args.output / candidate for candidate in runner.EXPERIMENTS])
    evidence = {"scope": runner.TOY, "status": "PASS",
                "mask_checks": {"team_question_only_prompt": True, "single_thinking_block": True,
                                "raw_completion_preserved_without_gold": True,
                                "prompt_ignored": True, "padding_ignored": True, "final_box_and_eos_supervised": True,
                                "overlength_rows_dropped": 1, "truncated_rows": 0},
                "runs": [{"experiment_id": report["experiment_id"], "training": report["training"],
                          "dev": report["dev"], "export": report["export"]} for report in reports],
                "paired_comparison": comparison}
    runner.write_object(args.output / "smoke_summary.json", evidence)
    return evidence


def check_answer_section(tokenizer, runner):
    """Keep the direct Answer prefix and the assistant loss span aligned."""
    template = (
        "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' }}"
        "{% if m.role == 'assistant' %}{{ 'Answer:\\n' }}{% endif %}"
        "{{ m.content + '<|im_end|>\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\nAnswer:\\n' }}{% endif %}"
    )
    for rationale in ("", "6 - 4 = 2"):
        row = {"question": "How many remain?", "answer": "2", "rationale": rationale}
        item = runner.encode_row(row, tokenizer, template)
        assert item.labels[:len(item.prompt_ids)] == (-100,) * len(item.prompt_ids)
        supervised = [token for token in item.labels if token != -100]
        assert supervised[-1] == tokenizer.convert_tokens_to_ids("<|im_end|>")
        expected = (rationale + "\n\n" if rationale else "") + r"\boxed{2}"
        assert tokenizer.decode(supervised[:-1], skip_special_tokens=False) == expected
