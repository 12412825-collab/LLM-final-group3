"""Portable course evaluation or CPU replay of an already generated private raw.jsonl."""
import argparse
import hashlib
import importlib.util
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time


SCORER = "8e99492c0f979d94db452a12520b0490dd60de19f2efc9d6e31eec33d7ad4991"
TEMPLATE = "8673dc788378c69c2a7a53f4f55724532eebd68cf78b0ca2fb1869101be15f9c"
TOKENIZER_FILES = {
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "10264e61587b4a73734833b46fec925b0418e41af554e7f9f6f0275626df8823",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
COURSE = "33bb1eb0ae12a99d59907e6437de859554c557cf3b1e2b47e184541178e0a6b3"
STOP_IDS = [151643, 151645]
CONTEXT = 9012


def file_sha(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def check_file(path, expected):
    if file_sha(path) != expected:
        raise ValueError(f"SHA-256 differs for {path.name}")


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream]


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_object(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def load_scorer(path):
    check_file(path, SCORER)
    spec = importlib.util.spec_from_file_location("frozen_course_evaluation", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def get_inputs(args):
    check_file(args.input, args.input_sha256)
    records = read_rows(args.input)
    if not records:
        raise ValueError("Input is empty")
    questions, references = [], []
    if args.format == "panel":
        if not args.refs or not args.refs_sha256:
            raise ValueError("The panel format requires --refs and --refs-sha256")
        check_file(args.refs, args.refs_sha256)
        references = read_rows(args.refs)
        for row, ref in zip(records, references, strict=True):
            question = row["question"]
            if hashlib.sha256(question.encode()).hexdigest() != row["question_sha256"] or ref["id"] != row["question_sha256"]:
                raise ValueError("Panel text hash or reference order differs")
            questions.append(question)
    else:
        for row in records:
            if args.format == "novel":
                question, answer = row["problem"], row["canonical_answer"]
                category = row.get("relation") or row["answer_type"]
            else:
                question, answer, category = row["question"], row["answer"], row["perturbation_type"]
            questions.append(question)
            references.append({"answer": answer, "relation": category})
    if args.format == "course":
        if args.input_sha256 != COURSE or len(questions) != 1000 or len(set(questions)) != 999:
            raise ValueError("The frozen course release has 1,000 ordered rows and 999 distinct question texts")
    return questions, references


def generate(args, questions):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model_file = args.model / "model.safetensors"
    check_file(model_file, args.model_sha256)
    template_file = args.template or args.course_base / "chat_template.jinja"
    check_file(template_file, TEMPLATE)
    for filename, expected in TOKENIZER_FILES.items():
        check_file(args.course_base / filename, expected)
    tok = AutoTokenizer.from_pretrained(args.course_base, local_files_only=True, trust_remote_code=False)
    tmpl = template_file.read_text("utf-8-sig")
    prompts = [
        tok.encode(tok.apply_chat_template([{"role": "user", "content": q}], chat_template=tmpl,
                                          tokenize=False, add_generation_prompt=True), add_special_tokens=False)
        for q in questions
    ]
    limits = [CONTEXT - len(row) for row in prompts]
    if min(limits) <= 0:
        raise ValueError("A rendered prompt exhausts the context")
    params = [SamplingParams(n=1, temperature=0, top_p=1, seed=42, max_tokens=cap,
                             stop_token_ids=STOP_IDS) for cap in limits]
    start = time.monotonic()
    engine = LLM(model=str(args.model), tokenizer=str(args.course_base), dtype="bfloat16",
                 enforce_eager=True, seed=42, trust_remote_code=False, generation_config="vllm",
                 max_num_seqs=80, gpu_memory_utilization=0.5, max_model_len=CONTEXT)
    loaded = time.monotonic()
    outputs = engine.generate([{"prompt_token_ids": row} for row in prompts], params, use_tqdm=False)
    elapsed = time.monotonic() - loaded
    raw = []
    for question, prompt, cap, output in zip(questions, prompts, limits, outputs, strict=True):
        if list(output.prompt_token_ids) != prompt or len(output.outputs) != 1:
            raise ValueError("Engine prompt or completion count differs")
        c = output.outputs[0]
        raw.append(dict(question_sha256=hashlib.sha256(question.encode()).hexdigest(), text=c.text,
                        prompt_tokens=len(prompt), token_ids=list(c.token_ids), generated_tokens=len(c.token_ids),
                        finish=c.finish_reason, stop_reason=c.stop_reason, actual_new_token_cap=cap))
    return raw, dict(model_sha256=args.model_sha256, template_sha256=TEMPLATE, vllm=version("vllm"),
                     generation_seconds=elapsed, model_load_seconds=loaded-start)


def score(ev, questions, refs, raw):
    form, text, details = [], [], []
    for i, (q, ref, r) in enumerate(zip(questions, refs, raw, strict=True), 1):
        h = hashlib.sha256(q.encode()).hexdigest()
        if r["question_sha256"] != h or r["prompt_tokens"] + r["actual_new_token_cap"] != CONTEXT:
            raise ValueError(f"Question order or context mismatch at row {i}")
        if (r["prompt_tokens"] <= 0 or r["actual_new_token_cap"] <= 0 or r["finish"] not in ("length","stop")
                or len(r["token_ids"]) != r["generated_tokens"] or r["generated_tokens"] > r["actual_new_token_cap"]):
            raise ValueError(f"Invalid generation receipt at row {i}")
        answer = ref["answer"]
        prediction = ev.extract_final_answer(r["text"]) if r["text"].strip() else None
        details.append(dict(row=i, question_sha256=h, correct=prediction is not None and ev.match_answer(prediction, answer),
                            answerable=answer.strip() != "None", extracted=prediction is not None,
                            refused=prediction is not None and ev.match_answer(prediction, "None"),
                            finish=r["finish"], tokens=r["generated_tokens"]))
        form.append(ev.ValidationRow(q, answer, ref["relation"]))
        text.append(r["text"])
    report = ev.score_predictions(form, text)
    if sum(row["correct"] for row in details) != report["overall"]["correct"]:
        raise ValueError("Row-level replay disagrees with the frozen aggregate")
    return report, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "scorer", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--format", choices=("panel","novel","course"), required=True)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--refs", type=Path)
    parser.add_argument("--refs-sha256")
    parser.add_argument("--course-base", type=Path)
    parser.add_argument("--template", type=Path, help="defaults to chat_template.jinja in the course Base")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--model-sha256")
    parser.add_argument("--replay-raw", type=Path)
    parser.add_argument("--raw-sha256")
    args = parser.parse_args()
    if args.replay_raw is None and (not args.course_base or not args.model or not args.model_sha256):
        parser.error("Generation requires --course-base, --model and --model-sha256")
    if args.replay_raw is not None and not args.raw_sha256:
        parser.error("CPU replay requires --raw-sha256 from the completed generation receipt")
    if args.format != "panel" and (args.refs or args.refs_sha256):
        parser.error("Only the panel format uses separate references")
    os.umask(0o077)
    questions, refs = get_inputs(args)
    ev = load_scorer(args.scorer)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    if args.replay_raw is None:
        raw, provenance = generate(args, questions)
        raw_path = args.output/"raw.jsonl"
        write_rows(raw_path, raw)
        origin = "generated"
    else:
        raw_path = args.replay_raw
        check_file(raw_path, args.raw_sha256)
        raw, provenance = read_rows(raw_path), {}
        origin = "CPU scoring replay"
    report, details = score(ev, questions, refs, raw)
    write_rows(args.output/"scored-rows.jsonl", details)
    write_object(args.output/"scores.json", report)
    summary = dict(origin=origin, rows=len(details), correct=report["overall"]["correct"], input_sha256=args.input_sha256,
                   raw_sha256=file_sha(raw_path), scorer_sha256=SCORER, refs_sha256=args.refs_sha256,
                   tokens=sum(r["tokens"] for r in details), stops=sum(r["finish"]=="stop" for r in details),
                   false_refusals=sum(r["refused"] and r["answerable"] for r in details), **provenance)
    write_object(args.output/"receipt.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
