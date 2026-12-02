"""Run the frozen Base benchmark with the campus vLLM installation."""

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time

from .benchmark_config import load_config
from .evaluation import load_validation
from .generate import _sha256, _write_predictions


def output_lengths(lengths):
    """Nearest-rank quantiles over all returned candidate token sequences."""
    ordered = sorted(lengths)
    if not ordered:
        return {"count": 0, "total": 0, "p50": None, "p95": None, "max": None}
    return {"count": len(ordered), "total": sum(ordered), "p50": ordered[(len(ordered) - 1) // 2],
            "p95": ordered[(95 * len(ordered) - 1) // 100], "max": ordered[-1]}


def matches_config_digest(path, expected):
    """Git checkouts may use CRLF on Windows and LF on the course runner."""
    data = path.read_bytes()
    lf = data.replace(b"\r\n", b"\n")
    return expected in {sha256(raw).hexdigest() for raw in (data, lf, lf.replace(b"\n", b"\r\n"))}


def run(config_path, output, *, checkpoint=None, experiment_id=None, reference_manifest=None,
        audit_output=None, pilot_first_eight=False):
    config = load_config(config_path)
    model_path = config.assets.model_dir()
    template_path = config.assets.chat_template()
    validation_path = config.assets.validation()
    manifest_path = output.with_suffix(".generation.json")
    if model_path.name != config.model_name or not model_path.is_dir():
        raise ValueError("use the authorized local Base model directory")
    if output.suffix != ".jsonl" or output.exists() or manifest_path.exists():
        raise ValueError("use a new private .jsonl output path")
    if audit_output is not None and (audit_output.suffix != ".jsonl" or audit_output.exists()
                                     or audit_output.resolve() == output.resolve()):
        raise ValueError("use a separate new private .jsonl audit path")
    weights = sorted(path for path in model_path.glob("*.safetensors") if path.is_file() and path.stat().st_size)
    if not weights or json.loads((model_path / "config.json").read_text(encoding="utf-8"))["model_type"] != "qwen3":
        raise ValueError("expected Qwen3 safetensors weights")
    asset_hashes = {"weights_sha256": [_sha256(path) for path in weights],
                    "validation_sha256": _sha256(validation_path), "template_sha256": _sha256(template_path),
                    "benchmark_config_sha256": _sha256(config_path)}
    inference_path = model_path
    evaluated_weights = asset_hashes["weights_sha256"]
    if checkpoint is not None:
        if not re.fullmatch(r"SC-[A-Za-z0-9-]+", experiment_id or "") or reference_manifest is None:
            raise ValueError("candidate evaluation requires an SC experiment ID and the frozen E000 manifest")
        reference = json.loads(reference_manifest.read_text(encoding="utf-8"))
        if (reference.get("experiment_id") != config.experiment_id
                or not matches_config_digest(config_path, reference.get("benchmark_config_sha256"))
                or any(reference.get(key) != asset_hashes[key] for key in
                       ("weights_sha256", "validation_sha256", "template_sha256"))):
            raise ValueError("Base, validation, template or config differs from the E000 reference")
        shards = sorted(checkpoint.glob("*.safetensors"))
        if not shards or (checkpoint / "adapter_config.json").exists() or json.loads(
                (checkpoint / "config.json").read_text(encoding="utf-8")).get("model_type") != "qwen3":
            raise ValueError("expected a full Qwen3 checkpoint exported by the training run")
        inference_path, evaluated_weights = checkpoint, [_sha256(path) for path in shards]
        training = json.loads((checkpoint.parent / "run_manifest.json").read_text(encoding="utf-8"))
        export = training["export"]
        if (training.get("scope") != "LOCAL_METRIC" or training.get("status") != "PASS"
                or training["data"].get("status") != "DATA_PROVENANCE_VERIFIED"
                or training["model"].get("base_id") != "Qwen/" + config.model_name
                or training["model"].get("template_sha256") != asset_hashes["template_sha256"]
                or training["model"]["files"].get("model.safetensors") not in asset_hashes["weights_sha256"]
                or training.get("experiment_id") != experiment_id or not export.get("independent_process")):
            raise ValueError("candidate lineage does not match the authorized training run")
        # Check the model config and any shard index along with the weights.
        recorded = {key: value for key, value in export["artifact_files"].items()
                    if key.startswith(checkpoint.name + "/")}
        if {path.relative_to(checkpoint.parent).as_posix(): _sha256(path)
                for path in checkpoint.rglob("*") if path.is_file()} != recorded:
            raise ValueError("candidate files differ from independently reloaded export")
    elif experiment_id is not None or reference_manifest is not None:
        raise ValueError("candidate arguments require a checkpoint")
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
    base_eos_ids = [eos] if isinstance(eos, int) else list(eos or [])
    stop_ids = base_eos_ids.copy()
    for token_id in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")):
        if token_id is not None and token_id != tokenizer.unk_token_id and token_id not in stop_ids:
            stop_ids.append(token_id)
    if not stop_ids:
        raise ValueError("no end-of-turn token was available")

    backend = {"max_num_seqs": 80, "gpu_memory_utilization": 0.50, "enforce_eager": True,
               "dtype": "bfloat16", "max_model_len": max_model_len}
    engine = vllm.LLM(model=str(inference_path), tokenizer=str(model_path), trust_remote_code=False,
                      seed=settings.seed, generation_config="vllm", disable_log_stats=True, **backend)
    sampling = vllm.SamplingParams(n=1, temperature=0, seed=settings.seed,
                                   max_tokens=settings.max_new_tokens, stop_token_ids=stop_ids)
    finish_counts = Counter()
    lengths = []
    generation_seconds = 0.0
    total = min(8, len(prompts)) if pilot_first_eight else len(prompts)
    generation_stages = []

    def predictions(audit_stream):
        nonlocal generation_seconds
        for start, stop in ((0, min(8, total)), (8, total)):
            if start >= stop:
                continue
            before = time.perf_counter()
            outputs = engine.generate(prompts[start:stop], sampling, use_tqdm=True)
            elapsed = time.perf_counter() - before
            generation_seconds += elapsed
            stage_tokens = 0
            for index, (prompt, response) in enumerate(zip(prompts[start:stop], outputs, strict=True), start=start):
                candidate = response.outputs[0] if response.outputs else None
                reason = candidate.finish_reason if candidate and candidate.finish_reason else "failed"
                finish_counts[reason] += 1
                if candidate is not None:
                    lengths.append(len(candidate.token_ids))
                    stage_tokens += len(candidate.token_ids)
                if audit_stream is not None:
                    ids = list(candidate.token_ids) if candidate is not None else None
                    audit = {"id": index, "row": index,
                             "text": candidate.text if candidate is not None else None,
                             "output_token_ids": ids,
                             "generated_tokens": len(ids) if ids is not None else None,
                             "prompt_tokens": len(prompt["prompt_token_ids"]),
                             "finish_reason": candidate.finish_reason if candidate is not None else None,
                             "engine_stop_reason": getattr(candidate, "stop_reason", None),
                             "max_new_tokens": settings.max_new_tokens, "max_total_tokens": max_model_len}
                    audit_stream.write(json.dumps(audit, ensure_ascii=False) + "\n")
                yield {"row": index, "completion": candidate.text if reason in ("stop", "length") else None}
            if audit_stream is not None:
                audit_stream.flush()
            generation_stages.append({"row_start": start, "row_end_exclusive": stop,
                                      "generated_tokens": stage_tokens, "seconds": elapsed})
            print(f"Completed {stop}/{total} generations", flush=True)

    if audit_output is not None:
        audit_output.parent.mkdir(parents=True, exist_ok=True)
    audit_context = audit_output.open("x", encoding="utf-8", newline="\n") if audit_output is not None else nullcontext()
    with audit_context as audit_stream:
        _write_predictions(output, predictions(audit_stream))
    report = {
        "status": "DIAGNOSTIC_PILOT_ONLY" if pilot_first_eight else "LOCAL_METRIC_INPUT",
        "experiment_id": experiment_id or config.experiment_id,
        "model": experiment_id or config.model_name, "base_model": config.model_name,
        "rows": total, "decoding": asdict(settings),
        "backend": backend, "device": torch.cuda.get_device_name(), "torch": torch.__version__,
        "transformers": transformers.__version__, "vllm": vllm.__version__, "stop_token_ids": stop_ids,
        **asset_hashes, "finish_counts": dict(finish_counts), "output_tokens": output_lengths(lengths),
        "generation_seconds": generation_seconds, "runner_sha256": _sha256(Path(__file__)),
        "base_weights_sha256": asset_hashes["weights_sha256"], "weights_sha256": evaluated_weights,
        "predictions_sha256": _sha256(output),
    }
    if audit_output is not None:
        tokenizer_files = {name: _sha256(model_path / name)
                           for name in ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json")
                           if (model_path / name).is_file()}
        report["tokenizer_files_sha256"] = tokenizer_files
        report["base_tokenizer_eos_token_id"] = tokenizer.eos_token_id
        report["base_generation_config_eos_token_ids"] = base_eos_ids
        report["effective_sampling"] = {"temperature": sampling.temperature, "ignore_eos": sampling.ignore_eos,
                                        "min_tokens": sampling.min_tokens, "stop_strings": sampling.stop}
        report["audit_output_sha256"] = _sha256(audit_output)
        report["audit_token_semantics"] = "vLLM result token_ids exactly as returned, including any returned stop ID"
        report["generation_stages"] = generation_stages
        report["prompt_max_tokens_on_full_validation"] = max_model_len - settings.max_new_tokens
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/benchmark.example.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Local merged/full checkpoint from a verified course run")
    parser.add_argument("--experiment-id", help="Personal candidate ID, e.g. SC-L32-a")
    parser.add_argument("--reference-manifest", type=Path, help="Frozen E000 generation manifest")
    parser.add_argument("--audit-output", type=Path, help="Write raw per-row token and stop records to a new private JSONL")
    parser.add_argument("--pilot-first-eight", action="store_true",
                        help="Generate the fixed first eight rows using full-validation context sizing")
    args = parser.parse_args(argv)
    try:
        run(args.config, args.output, checkpoint=args.checkpoint, experiment_id=args.experiment_id,
            reference_manifest=args.reference_manifest, audit_output=args.audit_output,
            pilot_first_eight=args.pilot_first_eight)
    except Exception as error:
        parser.exit(1, f"E000 generation failed ({type(error).__name__}). Check the authorized runtime and assets.\n")


if __name__ == "__main__":
    main()
