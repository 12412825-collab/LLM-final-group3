"""Generate one offline Base completion per validation row on an authorized GPU."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import file_digest
import json
import os
from pathlib import Path
import tempfile
import time

from .benchmark_config import load_config
from .evaluation import load_validation


class GenerationInputError(ValueError):
    """An input error whose detail can appear in the local CLI."""


def _sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def generate_batches(rows, template, tokenizer, model, generation_config, batch_size, finish_counts, *, diagnostics=None, include_token_ids=False):
    """Render question-only messages and decode only generated token suffixes."""
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        prompts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": row.question}], chat_template=template,
            tokenize=False, add_generation_prompt=True,
        ) for row in batch]
        encoded = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
        input_width = encoded["input_ids"].shape[1]
        capacity = model.config.max_position_embeddings
        if input_width + generation_config.max_new_tokens > capacity:
            raise GenerationInputError("prompt and generation budget exceed the model context length")
        batch_start = time.perf_counter()
        generated = model.generate(**encoded, generation_config=generation_config)
        suffixes = generated[:, input_width:].tolist()
        elapsed = time.perf_counter() - batch_start
        eos = generation_config.eos_token_id
        stop_ids = {eos} if isinstance(eos, int) else set(eos or ())
        stops = [next((i for i, token in enumerate(token_ids) if token in stop_ids), None) for token_ids in suffixes]
        effective = [ids if stop is None else ids[:stop + 1] for ids, stop in zip(suffixes, stops, strict=True)]
        completions = tokenizer.batch_decode(effective if include_token_ids else suffixes, skip_special_tokens=True)
        for index, (_, token_ids, stop, actual_ids, completion) in enumerate(
            zip(batch, suffixes, stops, effective, completions, strict=True), start=start
        ):
            finish = "stop_token" if stop is not None else (
                "length" if len(token_ids) == generation_config.max_new_tokens else "other")
            finish_counts[finish] += 1
            if diagnostics is not None:
                diagnostics.append({"row": index, "finish_reason": finish,
                                    "generated_tokens": len(token_ids) if stop is None else stop + 1,
                                    "batch_size": len(batch), "batch_generation_seconds": elapsed})
                if include_token_ids:
                    diagnostics[-1].update(output_token_ids=actual_ids, text=completion)
            yield {"row": index, "completion": completion}


def _write_predictions(output, predictions):
    if output.suffix.lower() != ".jsonl":
        raise GenerationInputError("prediction output must use a .jsonl filename")
    if output.exists() or output.is_symlink():
        raise GenerationInputError("prediction output already exists; select a new run filename")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=output.parent,
                                         prefix=".incomplete-", suffix=".jsonl", delete=False) as stream:
            temporary = Path(stream.name)
            for prediction in predictions:
                stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")
        # Reserve the destination exclusively so concurrent jobs cannot replace each other's result.
        with output.open("x", encoding="utf-8"):
            pass
        try:
            temporary.replace(output)
        except OSError:
            output.unlink(missing_ok=True)
            raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run(args):
    try:
        config = load_config(args.config)
        model_path = config.assets.model_dir()
        template_path = config.assets.chat_template()
        validation_path = config.assets.validation()
        rows = load_validation(validation_path, expected_rows=config.expected_validation_rows)[:args.limit]
    except ValueError as error:
        raise GenerationInputError(str(error)) from None
    if not model_path.is_dir() or model_path.name != config.model_name:
        raise GenerationInputError("provide the authorized local Qwen3-0.6B-Base directory")
    template = template_path.read_text(encoding="utf-8-sig")
    if not template.strip():
        raise GenerationInputError("the Chat Template is empty")
    weights = sorted(path for path in model_path.glob("*.safetensors") if path.is_file() and path.stat().st_size)
    if not weights:
        raise GenerationInputError("local Base directory has no nonempty safetensors file")
    if args.output.suffix.lower() != ".jsonl" or args.output.exists() or args.output.is_symlink():
        raise GenerationInputError("choose a new output path ending in .jsonl")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise GenerationInputError("CUDA is required for generation; the evaluation CLI can score on CPU")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    transformers.set_seed(config.decoding.seed)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, padding_side="left",
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, use_safetensors=True, torch_dtype=dtype,
    ).to("cuda").eval()
    if model.config.model_type != "qwen3":
        raise GenerationInputError("the local architecture must be qwen3")
    base_eos = model.generation_config.eos_token_id
    eos = [base_eos] if isinstance(base_eos, int) else list(base_eos or [])
    turn_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if turn_end is not None and turn_end != tokenizer.unk_token_id and turn_end not in eos:
        eos.append(turn_end)
    if not eos:
        raise GenerationInputError("the authorized model and tokenizer supply no stop token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = eos[0]
    decoding = asdict(config.decoding)
    decoding.pop("seed")
    generation = transformers.GenerationConfig(**decoding, eos_token_id=eos, pad_token_id=tokenizer.pad_token_id)
    finish_counts = Counter({"stop_token": 0, "length": 0, "other": 0})
    with torch.inference_mode():
        predictions = generate_batches(rows, template, tokenizer, model, generation, args.batch_size, finish_counts)
        _write_predictions(args.output, predictions)
    return {
        "status": "SMOKE / NOT OFFICIAL" if args.limit is not None else "LOCAL GENERATION / NOT OFFICIAL",
        "experiment_id": config.experiment_id, "rows": len(rows), "decoding": asdict(config.decoding),
        "stop_token_ids": eos, "finish_counts": dict(finish_counts), "dtype": str(dtype), "batch_size": args.batch_size,
        "device": torch.cuda.get_device_name(), "torch": torch.__version__, "transformers": transformers.__version__,
        "template_sha256": _sha256(template_path), "validation_sha256": _sha256(validation_path),
        "benchmark_config_sha256": _sha256(args.config), "weights_sha256": [_sha256(path) for path in weights],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/benchmark.example.json"))
    parser.add_argument("--output", type=Path, required=True, help="New private JSONL path")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Generate only the first N validation rows for a smoke test")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or (args.limit is not None and not 1 <= args.limit < 1000):
        parser.error("batch size must be positive; a smoke limit must be from 1 through 999")
    try:
        report = run(args)
    except GenerationInputError as error:
        parser.error(str(error))
    except Exception as error:
        parser.error(f"generation failed ({type(error).__name__}); check local assets, PyTorch/Transformers and CUDA memory")
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
