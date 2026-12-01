"""Run the frozen Base benchmark with the campus vLLM installation."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path

from .benchmark_config import load_config
from .evaluation import load_validation
from .generate import _sha256, _write_predictions


def run(config_path, output):
    config = load_config(config_path)
    model_path = config.assets.model_dir()
    template_path = config.assets.chat_template()
    validation_path = config.assets.validation()
    manifest_path = output.with_suffix(".generation.json")
    if model_path.name != config.model_name or not model_path.is_dir():
        raise ValueError("use the authorized local Base model directory")
    if output.suffix != ".jsonl" or output.exists() or manifest_path.exists():
        raise ValueError("use a new private .jsonl output path")
    weights = sorted(path for path in model_path.glob("*.safetensors") if path.is_file() and path.stat().st_size)
    if not weights or json.loads((model_path / "config.json").read_text(encoding="utf-8"))["model_type"] != "qwen3":
        raise ValueError("expected Qwen3 safetensors weights")
    rows = load_validation(validation_path, expected_rows=config.expected_validation_rows)
    template = template_path.read_text(encoding="utf-8-sig")
    if not template.strip():
        raise ValueError("the authorized chat template is empty")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1")

    import torch
    import transformers
    import vllm

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("this profile requires a CUDA device with BF16")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    prompts = []
    for row in rows:
        text = tokenizer.apply_chat_template([{"role": "user", "content": row.question}],
                                             chat_template=template, tokenize=False, add_generation_prompt=True)
        prompts.append({"prompt_token_ids": tokenizer.encode(text, add_special_tokens=False)})
    settings = config.decoding
    max_model_len = max(len(prompt["prompt_token_ids"]) for prompt in prompts) + settings.max_new_tokens
    eos = json.loads((model_path / "generation_config.json").read_text(encoding="utf-8")).get("eos_token_id")
    stop_ids = [eos] if isinstance(eos, int) else list(eos or [])
    for token_id in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")):
        if token_id is not None and token_id != tokenizer.unk_token_id and token_id not in stop_ids:
            stop_ids.append(token_id)
    if not stop_ids:
        raise ValueError("no end-of-turn token was available")

    backend = {"max_num_seqs": 80, "gpu_memory_utilization": 0.50, "enforce_eager": True,
               "dtype": "bfloat16", "max_model_len": max_model_len}
    engine = vllm.LLM(model=str(model_path), tokenizer=str(model_path), trust_remote_code=False,
                      seed=settings.seed, generation_config="vllm", disable_log_stats=True, **backend)
    sampling = vllm.SamplingParams(n=1, temperature=0, seed=settings.seed,
                                   max_tokens=settings.max_new_tokens, stop_token_ids=stop_ids)
    finish_counts = Counter()

    def predictions():
        for start, stop in ((0, 8), (8, len(prompts))):
            outputs = engine.generate(prompts[start:stop], sampling, use_tqdm=True)
            for index, (_, response) in enumerate(zip(prompts[start:stop], outputs, strict=True), start=start):
                candidate = response.outputs[0] if response.outputs else None
                reason = candidate.finish_reason if candidate and candidate.finish_reason else "failed"
                finish_counts[reason] += 1
                yield {"row": index, "completion": candidate.text if reason in ("stop", "length") else None}
            print(f"Completed {stop}/{len(prompts)} generations", flush=True)

    _write_predictions(output, predictions())
    report = {
        "status": "LOCAL_METRIC_INPUT", "experiment_id": config.experiment_id,
        "model": config.model_name, "rows": len(rows), "decoding": asdict(settings),
        "backend": backend, "device": torch.cuda.get_device_name(), "torch": torch.__version__,
        "transformers": transformers.__version__, "vllm": vllm.__version__, "stop_token_ids": stop_ids,
        "finish_counts": dict(finish_counts), "benchmark_config_sha256": _sha256(config_path),
        "runner_sha256": _sha256(Path(__file__)), "weights_sha256": [_sha256(path) for path in weights],
        "template_sha256": _sha256(template_path), "validation_sha256": _sha256(validation_path),
        "predictions_sha256": _sha256(output),
    }
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/benchmark.example.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        run(args.config, args.output)
    except Exception as error:
        parser.exit(1, f"E000 generation failed ({type(error).__name__}). Check the authorized runtime and assets.\n")


if __name__ == "__main__":
    main()
