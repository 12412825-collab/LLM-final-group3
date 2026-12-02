#!/usr/bin/env python3
"""Freeze one evaluation-only prompt per course validation category for R1."""

import argparse
import hashlib
import json
from pathlib import Path

from sta324.evaluation import UNANSWERABLE_REFERENCE, load_validation


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(args):
    from transformers import AutoTokenizer

    validation_sha = sha(args.validation)
    template_sha = sha(args.template)
    if validation_sha != args.validation_sha256 or template_sha != args.template_sha256:
        raise ValueError("validation or template differs from the frozen fingerprint")
    rows = load_validation(args.validation, expected_rows=1000)
    selected = {}
    for index, row in enumerate(rows):
        selected.setdefault(row.perturbation_type, (index, row))
    if len(selected) != 8:
        raise ValueError("expected eight validation categories")

    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True, trust_remote_code=False)
    template = args.template.read_text(encoding="utf-8-sig")
    manifest_rows = []
    prompt_token_ids = []
    args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
    prompts = args.output / "prompts.jsonl"
    with prompts.open("x", encoding="utf-8", newline="\n") as stream:
        for category, (index, row) in selected.items():
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": row.question}],
                chat_template=template, tokenize=False, add_generation_prompt=True,
            )
            row_id = f"valid-{index:04d}"
            item = {"id": row_id, "prompt": prompt, "reference_completion": r"\boxed{" + row.answer + "}"}
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            token_ids = tokenizer.encode(prompt, add_special_tokens=False)
            prompt_token_ids.append(token_ids)
            manifest_rows.append({"id": row_id, "validation_index": index, "category": category,
                                  "answerable": row.answer != UNANSWERABLE_REFERENCE,
                                  "prompt_tokens": len(token_ids)})

    serialized_tokens = json.dumps(prompt_token_ids, separators=(",", ":")).encode("ascii")
    manifest = {
        "selection": "first official validation row per category",
        "evidence_kind": "COURSE_VALIDATION_PREPARATION_NO_MODEL_GENERATION",
        "validation_sha256": validation_sha,
        "template_sha256": template_sha,
        "tokenizer_config_sha256": sha(args.base / "tokenizer_config.json"),
        "tokenizer_sha256": sha(args.base / "tokenizer.json"),
        "prompt_token_ids_sha256": hashlib.sha256(serialized_tokens).hexdigest(),
        "prompt_file_sha256": sha(prompts),
        "rows": manifest_rows,
    }
    (args.output / "prompt_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--template-sha256", required=True)
    parser.add_argument("--validation-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True, help="New private directory outside the checkout")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
