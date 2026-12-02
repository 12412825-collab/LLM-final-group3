"""Generate once on the frozen D0 dev or a producer-signed-by-digest internal dev panel."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import time
import unicodedata

import sc_train as train
from sta324.evaluation import ValidationRow
from sta324.generate import _write_predictions, generate_batches
from sta324.sc_regression import TIERS, code_hash, dump


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def heldout(items, train_rows, tier):
    if not items:
        raise ValueError("the data window has not provided a populated held-out panel")
    blocked = {field: {normalized(r[field]) for r in train_rows} for field in
               ("id", "question", "source_doc_id", "cluster_id")}
    pairs = defaultdict(list)
    ids = set()
    for row in items:
        for field in (*blocked, "answer", "category"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError("missing internal evaluation identity, reference or category")
        identity = normalized(row["id"])
        if row.get("split") != "dev" or identity in ids:
            raise ValueError("only distinct held-out IDs are accepted")
        if train.SPECIAL.search(row["question"]):
            raise ValueError("held-out question contains a role or reasoning delimiter")
        ids.add(identity)
        if any(normalized(row[field]) in forbidden for field, forbidden in blocked.items()):
            raise ValueError("a held-out item intersects the declared training registry")
        if tier in ("relation", "answerability"):
            if not isinstance(row.get("pair_id"), str) or not row["pair_id"].strip():
                raise ValueError("each diagnostic item requires a transformation pair ID")
            pairs[row["pair_id"]].append(row)
        elif row.get("pair_id") is not None:
            raise ValueError("unpaired evaluation panel contains a pair ID")
    for group in pairs.values():
        if len(group) != 2 or len({normalized(r["question"]) for r in group}) != 2:
            raise ValueError("each pair requires two distinct prompts")
        if tier == "answerability" and sum(r["answer"].strip() == "None" for r in group) != 1:
            raise ValueError("answerability pairs require one answerable and one underdetermined variant")
        if tier == "relation" and any(r["answer"].strip() == "None" for r in group):
            raise ValueError("relation pairs require two answerable variants")
    return items


def jsonl(path):
    with path.open(encoding="utf-8-sig") as src:
        return [train.json_object(line) for line in src]


def panel(args):
    from sta324.sc_arch_data import load_d0_dev
    d0, _ = load_d0_dev(args.prepared, args.course_approval)
    if args.tier == "d0":
        if args.panel_manifest or args.panel_sha256:
            raise ValueError("D0 dev is fixed by its existing release")
        return [{**r, "category": "d0-arithmetic", "split": "dev"} for r in d0], train.sha(args.prepared / "manifest.json")
    if not args.panel_manifest or not args.panel_sha256 or train.sha(args.panel_manifest) != args.panel_sha256:
        raise ValueError("supply the held-out producer manifest and its independently recorded digest")
    manifest = train.read_object(args.panel_manifest)
    if (manifest["tier"] != args.tier or manifest["usage"] != "internal-evaluation-only"
            or manifest["course_validation_input"] is not False
            or manifest["archive_sha256"] != train.read_object(args.course_approval)["archive_sha256"].lower()):
        raise ValueError("panel release scope or course source mismatch")
    directory = args.panel_manifest.parent
    for name in ("items.jsonl", "train-registry.jsonl"):
        if train.sha(directory / name) != manifest["files"][name]:
            raise ValueError("dev panel or train exclusion registry differs from its release")
    splits, _ = train.load_splits(args.prepared, args.course_approval)
    # The producer's registry includes every training row in the named release(s).
    train_rows = [*splits["train"], *jsonl(directory / "train-registry.jsonl")]
    if not manifest["training_manifest_sha256"] or any(not train.verified_hash(h) for h in manifest["training_manifest_sha256"]):
        raise ValueError("the producer must enumerate the training releases covered by the exclusion registry")
    return heldout(jsonl(directory / "items.jsonl"), train_rows, args.tier), args.panel_sha256


def export(candidate, base, template_hash, archive_hash=None):
    record = train.read_object(candidate / "run_manifest.json")
    if (record["scope"] != "LOCAL_METRIC" or record["status"] != "PASS"
            or record["model"]["base_id"] != base["base_id"]
            or record["model"]["files"]["model.safetensors"] != base["files"]["model.safetensors"]
            or record["model"]["template_sha256"] != template_hash
            or record["data"]["status"] != "DATA_PROVENANCE_VERIFIED"
            or (archive_hash is not None and record["data"].get("archive_sha256") != archive_hash)
            or not record["export"]["independent_process"]):
        raise ValueError("expected an independently reloaded candidate of the authorized Base and course data")
    directory = candidate / train.MODEL_NAME
    expected = {p: h for p, h in record["export"]["artifact_files"].items() if p.startswith(directory.name + "/")}
    actual = {p.relative_to(candidate).as_posix(): train.sha(p) for p in directory.rglob("*") if p.is_file()}
    if not expected or actual != expected:
        raise ValueError("candidate bytes differ from the run record")
    return directory, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=TIERS, required=True)
    for name in ("prepared", "course-approval", "model-dir", "model-approval", "template", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--candidate-run", type=Path)
    parser.add_argument("--training-release", type=Path, help="Pinned Solo release for a rollout-trained candidate")
    parser.add_argument("--panel-manifest", type=Path)
    parser.add_argument("--panel-sha256")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("require a positive generation budget")
    items, release = panel(args)
    base = train.verify_base(args.model_dir, args.template, args.model_approval)
    directory = args.model_dir
    if args.candidate_run:
        archive_hash = train.read_object(args.course_approval)["archive_sha256"].lower()
        directory, candidate = export(args.candidate_run, base, base["template_sha256"], archive_hash)
        if (args.tier == "d0" and candidate["data"].get("splits", {}).get("dev", {}).get("sha256")
                != train.sha(args.prepared / "dev.jsonl")):
            if (not args.training_release or candidate["data"].get("source_kind") != "solo_data_v1"
                    or candidate.get("method") not in {"grpo", "rft", "continue-sft"}):
                raise ValueError("candidate receipt does not establish exclusion of the frozen D0 dev")
            from sta324.sc_arch_data import load_solo_sft
            # Rebind the full paired source population and check exclusion against this exact D0 dev.
            load_solo_sft(args.training_release, args.course_approval, variant="d1-short",
                          expected_manifest_sha256=candidate["data"]["prepared_manifest_sha256"], dev_root=args.prepared)
        if args.tier != "d0" and candidate["data"]["prepared_manifest_sha256"] not in train.read_object(
                args.panel_manifest)["training_manifest_sha256"]:
            raise ValueError("candidate training release outside producer's dev-exclusion registry")
    import torch
    import transformers
    from sta324 import generate

    device_name = torch.cuda.get_device_name() if args.device == "cuda" else "cpu"
    if args.device == "cuda" and "RTX 5090" not in device_name:
        raise ValueError("expected the assigned GPU")
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = transformers.AutoModelForCausalLM.from_pretrained(directory, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=getattr(torch, args.dtype)).to(args.device).eval()
    stop_ids = [151643, 151645]
    if [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")] != stop_ids:
        raise ValueError("unexpected template stop tokens")
    generation = transformers.GenerationConfig(do_sample=False, num_beams=1, num_return_sequences=1,
            eos_token_id=stop_ids, max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.pad_token_id)
    args.output.mkdir(parents=True, exist_ok=False)
    _write_predictions(args.output / "items.jsonl", items)
    telemetry = []
    rows = [ValidationRow(r["question"], r["answer"], r["category"]) for r in items]
    start = time.perf_counter()
    with torch.inference_mode():
        _write_predictions(args.output / "predictions.jsonl", generate_batches(
            rows, args.template.read_text(encoding="utf-8-sig"), tokenizer, model, generation, 1, Counter(),
            diagnostics=telemetry, include_token_ids=True))
    seconds = time.perf_counter() - start
    _write_predictions(args.output / "raw.jsonl", telemetry)
    protocol = {"panel_release": release, "base": base["files"], "template": base["template_sha256"],
                "stop_ids": stop_ids, "dtype": args.dtype, "device": device_name, "torch": torch.__version__,
                "transformers": transformers.__version__, "batch_size": 1, "greedy": True,
                "max_new_tokens": args.max_new_tokens, "runner_lf_sha256": code_hash(__file__),
                "generate_lf_sha256": code_hash(generate.__file__)}
    dump(args.output / "panel.json", {"status": "EVALUATION_ONLY", "tier": args.tier, "protocol": protocol,
        "generation_seconds": seconds, "files": {p.name: train.sha(p) for p in args.output.glob("*.jsonl")},
        "model_sha256": [train.sha(p) for p in sorted(directory.glob("*.safetensors"))]})


if __name__ == "__main__":
    main()
