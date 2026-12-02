#!/usr/bin/env python3
"""Inspect local configs, or explicitly run a small HF termination probe.

Inputs must contain the EXACT course-rendered prompt, not a bare question.
No prompt/template substitution, answer injection, network model download, or scoring.
Keep the prompt manifest, reference completions and raw predictions in private storage.
"""
import argparse
import copy
import hashlib
import json
import re
import time
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config_snapshot(model_dir):
    result = {}
    for name in ("config.json", "generation_config.json", "tokenizer_config.json", "special_tokens_map.json"):
        p = model_dir / name
        if p.exists():
            v = json.loads(p.read_text(encoding="utf-8"))
            result[name] = {"sha256": sha(p), "selected_fields": {
                k: v[k] for k in ("model_type", "eos_token_id", "bos_token_id", "pad_token_id", "eos_token",
                                  "pad_token", "min_length", "min_new_tokens", "max_length", "max_new_tokens",
                                  "forced_eos_token_id", "suppress_tokens", "begin_suppress_tokens") if k in v}}
        else:
            result[name] = None
    return result


def first_box_end(text):
    ends = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        depth = 0
        for i in range(match.end() - 1, len(text)):
            slashes, j = 0, i - 1
            while j >= 0 and text[j] == "\\":
                slashes += 1
                j -= 1
            if slashes % 2:
                continue
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    ends.append(i + 1)
                    break
    return min(ends, default=None)


def budget_for_prompt(prompt_tokens, max_new_tokens, max_total_tokens=None):
    if type(prompt_tokens) is not int or type(max_new_tokens) is not int or (
        max_total_tokens is not None and type(max_total_tokens) is not int
    ):
        raise ValueError("Token budgets must be integers, not booleans or floats")
    if prompt_tokens < 1 or max_new_tokens < 1:
        raise ValueError("Prompt and generation budgets must be positive")
    if max_total_tokens is None:
        return max_new_tokens
    remaining = max_total_tokens - prompt_tokens
    if remaining < 1:
        raise ValueError("Prompt exceeds explicit total context budget")
    return min(max_new_tokens, remaining)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, help="Use the same frozen course tokenizer for both Base and candidate")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--run", action="store_true", help="Actually load model and generate; default only inspects JSON configs")
    ap.add_argument("--prompts", type=Path, help="JSONL: id, prompt (exact rendered text), optional reference_completion")
    ap.add_argument("--template", type=Path, help="Read/hash only; rendered prompt is supplied by the existing course runner")
    ap.add_argument("--expected-template-sha256")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--dtype", default="bfloat16", choices=("float32", "bfloat16"))
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-total-tokens", type=int, default=None, help="Only set from verified runtime/platform context limit; no invented 9012 total cap")
    ap.add_argument("--stop-token-ids", help="JSON list; omit to inspect the checkpoint's own effective EOS config")
    ap.add_argument("--exact-d0-dev-config", action="store_true", help="Use the old runner's fresh greedy config")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if not a.model.is_dir() or a.output_dir.exists():
        ap.error("Model must be a local directory; output directory must be new")
    if a.limit < 1 or a.max_new_tokens < 1:
        ap.error("limit and max-new-tokens must be positive")
    if a.expected_template_sha256 and not a.template:
        ap.error("expected template hash requires --template")
    if a.exact_d0_dev_config and not a.stop_token_ids:
        ap.error("the D0 dev mode requires the historically observed explicit EOS IDs")
    if a.template and a.expected_template_sha256 and sha(a.template) != a.expected_template_sha256:
        ap.error("Course template hash mismatch")
    report = {"schema_version": 1, "scope": "TERMINATION_DIAGNOSTIC_NOT_OFFICIAL_SCORE",
              "model": str(a.model.resolve()), "tokenizer": str((a.tokenizer or a.model).resolve()),
              "config_snapshot": config_snapshot(a.model), "status": "CONFIG_INSPECTION_ONLY",
              "template_sha256": sha(a.template) if a.template else None,
              "max_new_tokens": a.max_new_tokens, "max_total_tokens": a.max_total_tokens}
    a.output_dir.mkdir(parents=True)
    report_path = a.output_dir / "probe_manifest.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not a.run:
        print(str(report_path))
        return
    if not a.prompts:
        ap.error("--run requires exact rendered --prompts")
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if a.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; do not silently fall back to CPU")
        if a.device == "cuda" and a.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 unsupported in this interpreter/device")
        torch.manual_seed(a.seed)
        report["seed"] = a.seed
        rows = [json.loads(x) for x in a.prompts.read_text(encoding="utf-8-sig").splitlines() if x.strip()][:a.limit]
        if not rows or len({str(x["id"]) for x in rows}) != len(rows):
            raise ValueError("Prompt IDs must be unique and nonempty")
        if any(not isinstance(x.get("prompt"), str) or not x["prompt"] for x in rows):
            raise ValueError("Every row needs an exact rendered prompt; no automatic template substitution")
        tokenizer = AutoTokenizer.from_pretrained(str(a.tokenizer or a.model), local_files_only=True,
                                                  trust_remote_code=False, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(str(a.model), local_files_only=True, trust_remote_code=False,
                                                     use_safetensors=True, dtype=getattr(torch, a.dtype)).to(a.device).eval()
        gen = (transformers.GenerationConfig(pad_token_id=tokenizer.pad_token_id)
               if a.exact_d0_dev_config else copy.deepcopy(model.generation_config))
        gen.do_sample = False
        gen.num_beams = 1
        gen.num_return_sequences = 1
        gen.return_dict_in_generate = False
        if a.stop_token_ids:
            ids = json.loads(a.stop_token_ids)
            if not isinstance(ids, list) or not ids or any(type(x) is not int or x < 0 for x in ids):
                raise ValueError("stop-token-ids must be a nonempty JSON list of nonnegative integers")
            gen.eos_token_id = ids
        eos = gen.eos_token_id
        eos_ids = eos if isinstance(eos, list) else ([] if eos is None else [eos])
        if any(x < 0 or x >= model.config.vocab_size for x in eos_ids):
            raise ValueError("EOS ID outside model vocabulary")
        report["requested_generation_config_before_per_row_budget"] = gen.to_dict()
        report["checkpoint_stop_config"] = {
            field: getattr(model.generation_config, field, None)
            for field in ("eos_token_id", "min_length", "min_new_tokens", "forced_eos_token_id", "stop_strings")
        }
        report["runtime"] = {"device": a.device, "dtype": a.dtype, "torch": torch.__version__,
                             "transformers": transformers.__version__,
                             "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None,
                             "position_embeddings_capacity": model.config.max_position_embeddings}
        report["prompt_file_sha256"] = sha(a.prompts)
        report["raw_logit_probe_note"] = "EOS probabilities are raw forward logits, not post-processor sampling scores."

        def eos_probability(prefix_ids):
            if not eos_ids:
                return {"status": "NO_EOS_CONFIGURED"}
            with torch.inference_mode():
                logits = model(input_ids=prefix_ids, attention_mask=torch.ones_like(prefix_ids), use_cache=False).logits[0, -1].float()
                probs = torch.softmax(logits, dim=-1)
            return {"scope": "raw_forward_logits", "eos_probability_sum": float(probs[eos_ids].sum().item()),
                    "best_eos_rank": int((logits > logits[eos_ids].max()).sum().item()) + 1,
                    "eos_token_ids": eos_ids}

        with (a.output_dir / "generations.jsonl").open("x", encoding="utf-8") as f:
            for row in rows:
                enc = tokenizer([row["prompt"]], padding=True, return_tensors="pt", add_special_tokens=False).to(a.device)
                n = enc["input_ids"].shape[1]
                budget = budget_for_prompt(n, a.max_new_tokens, a.max_total_tokens)
                if n + budget > model.config.max_position_embeddings:
                    raise ValueError("prompt and generation budget exceed the model context length")
                row_gen = copy.deepcopy(gen)
                row_gen.max_new_tokens = budget
                if a.device == "cuda": torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.inference_mode():
                    output = model.generate(**enc, generation_config=row_gen, tokenizer=tokenizer)
                if a.device == "cuda": torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                generated = output[0, n:].tolist()
                text_raw = tokenizer.decode(generated, skip_special_tokens=False)
                text = tokenizer.decode(generated, skip_special_tokens=True)
                hit_limit = len(generated) >= budget
                ended_with_eos = bool(generated and generated[-1] in eos_ids)
                reason = "eos_at_length_boundary" if ended_with_eos and hit_limit else (
                    "eos" if ended_with_eos else ("length" if hit_limit else "unknown"))
                item = {"id": row["id"], "prompt_tokens": n, "output_token_ids": generated,
                        "generated_tokens": len(generated), "eos_token_ids": eos_ids,
                        "finish_reason": reason, "max_new_tokens": budget, "elapsed_seconds": elapsed,
                        "max_total_tokens": a.max_total_tokens, "evidence_kind": "REAL_MODEL_EVALUATION",
                        "finish_reason_source": "inferred_from_output_ids_not_engine_callback",
                        "reached_token_budget": hit_limit,
                        "text": text, "raw_text_with_special_tokens": text_raw,
                        "ended_with_eos": ended_with_eos}
                end = first_box_end(text)
                if end is not None:
                    boundary = next((i for i in range(1, len(generated)+1)
                                     if tokenizer.decode(generated[:i], skip_special_tokens=True).startswith(text[:end])), None)
                    item["first_box_end_char"] = end
                    item["suffix_characters"] = len(text) - end
                    item["first_box_closed_token_index"] = boundary - 1 if boundary is not None else None
                    item["suffix_tokens"] = len(generated) - boundary if boundary is not None else None
                    if boundary:
                        item["boundary_overshoot_characters"] = len(tokenizer.decode(generated[:boundary], skip_special_tokens=True)) - end
                        item["generated_answer_end_eos_probe"] = eos_probability(output[:, :n+boundary])
                if isinstance(row.get("reference_completion"), str):
                    reference = tokenizer(row["prompt"] + row["reference_completion"], return_tensors="pt", add_special_tokens=False).input_ids.to(a.device)
                    item["reference_answer_end_eos_probe"] = eos_probability(reference)
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                f.flush()
        report["status"] = "PROBE_COMPLETED_NOT_OFFICIAL_SCORE"
        report["rows"] = len(rows)
        report["generations_sha256"] = sha(a.output_dir / "generations.jsonl")
    except Exception as e:
        report["status"] = "FAILED"
        report["error"] = f"{type(e).__name__}: {e}"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        raise
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(report_path))


if __name__ == "__main__":
    main()
