from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def rows(path: Path):
    with path.open(encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON at {path}:{n}: {e}") from e


def write_json(path: Path, obj: object):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_rows(path: Path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _norm(s: str) -> str:
    return " ".join(s.split())


def compact_source_solution(text: str):
    """Remove explicit answer/heading duplicates and repair one unambiguous delimiter.

    This is formatting only, never generated reasoning. Every deletion/replacement
    records the exact source-projection-relative interval and original bytes hash.
    """
    output=[];changes=[];offset=0
    for line in text.splitlines(keepends=True):
        stripped=line.strip()
        heading=bool(re.fullmatch(r"(?:#{1,6}\s*)?(?:\*\*)?(?:Solution|Explanation)(?:\*\*)?\s*:?(?:\*\*)?",stripped,re.I))
        answer_label=bool(re.match(r"^(?:\*\*)?Answer(?:\*\*)?\s*:",stripped,re.I))
        repeated_option_conclusion=bool(re.match(r"^(?:Therefore,?\s*)?the correct answer is\s+\*?\*?[A-D][.)]",stripped,re.I))
        ruler=bool(re.fullmatch(r"[-*_]{3,}",stripped))
        if heading or answer_label or repeated_option_conclusion or ruler:
            changes.append({"operation":"remove_redundant_source_label_or_answer_line","start":offset,"end":offset+len(line),"source_sha256":sha_text(line),"original":line})
        else:
            replacement=line
            if line.count("\\(")==1 and line.count("\\)")==0 and len(re.findall(r"(?<!\\)\$",line))==1:
                replacement=re.sub(r"(?<!\\)\$(?=\s*[.,;:]?\s*$)",lambda _:"\\)",line)
                if replacement!=line:
                    changes.append({"operation":"repair_inline_math_closing_delimiter","start":offset,"end":offset+len(line),"source_sha256":sha_text(line),"original":line,"replacement":replacement})
            output.append(replacement)
        offset+=len(line)
    rendered=re.sub(r"\n{3,}","\n\n","".join(output)).strip()
    return rendered,changes


def check_projection(block: dict, original: str, required: bool = True):
    if not block or not block.get("spans"):
        return [] if not required else ["MISSING_SOURCE_SPANS"]
    projected = []
    for sp in block["spans"]:
        a, b = sp.get("start"), sp.get("end")
        if not isinstance(a, int) or not isinstance(b, int) or not 0 <= a < b <= len(original):
            return ["SOURCE_SPAN_RANGE_INVALID"]
        text = original[a:b]
        if sp.get("sha256") != sha_text(text):
            return ["SOURCE_SPAN_HASH_MISMATCH"]
        if "text" in sp and sp["text"] != text:
            return ["SOURCE_SPAN_TEXT_MISMATCH"]
        projected.append(text)
    if _norm(block.get("text", "")) != _norm("\n\n".join(projected)):
        return ["PROJECTION_CHANGES_CONTENT"]
    return []


def validate_case(record: dict, mode: str, ledger: dict | None = None):
    reasons = []
    original = record.get("source_original_text", "")
    if not original or sha_text(original) != record.get("source_text_hash"):
        reasons.append("SOURCE_TEXT_HASH_MISMATCH")
    for key in ("question", "solution", "source_answer"):
        reasons.extend(f"{key.upper()}:{r}" for r in check_projection(record.get(key, {}), original))
    verification = record.get("verification", {})
    # Re-execute instead of trusting a stale status string in a JSON record.
    from sta324_checks.verifiers import verify
    spec = record.get("verification_spec", {})
    replay = verify(spec, original, record.get("question", {}).get("spans", []))
    if replay.get("decision") != "AUTO_VERIFIED" or replay.get("spec_sha256") != verification.get("spec_sha256"):
        reasons.append("INDEPENDENT_VERIFIER_REPLAY_FAILED")
    if verification.get("decision") != "AUTO_VERIFIED":
        reasons.append("NOT_AUTO_VERIFIED")
    if verification.get("binding_valid") is not True:
        reasons.append("MATH_BINDING_NOT_VALIDATED")
    if not verification.get("verifier_domain"):
        reasons.append("VERIFIER_DOMAIN_MISSING")
    if record.get("automated_review", {}).get("is_human") is not False:
        reasons.append("AUTOMATION_ORIGIN_MISSING")
    answer = record.get("source_answer", {}).get("normalized_value")
    if answer is None or str(answer).strip() == "":
        reasons.append("MISSING_SOURCE_FINAL_VALUE")
    if str(answer) != str(replay.get("source_reference_value")):
        reasons.append("EXPORTED_ANSWER_DIFFERS_FROM_VERIFIED_SOURCE_REFERENCE")
    usage = record.get("usage", {})
    if usage.get("control_only") is True or record.get("data_role") == "CONTROL_ONLY":
        reasons.append("DIAGNOSTIC_CONTROL_NOT_TRAINING_DATA")
    if usage.get("must_not_enter_train"):
        reasons.append("PROTECTED_PRIOR_DEV_SOURCE")
    if usage.get("existing_full_d0_source_exclusion_applies"):
        reasons.append("EXISTING_FULL_D0_SOURCE_EXCLUSION")
    for key in ("question", "solution"):
        text = record.get(key, {}).get("text", "")
        if re.search(r"<\|(?:im_start|im_end|endoftext)\|>", text):
            reasons.append("UNESCAPED_CHAT_CONTROL_TOKEN")
    if len(record.get("solution", {}).get("text", "")) > 4000:
        reasons.append("SOURCE_SOLUTION_TOO_LONG_FOR_COMPACT_CANDIDATE")
    if mode == "demo":
        if record.get("usage", {}).get("exportable_demo_pair") is not True:
            reasons.append("DEMO_PAIR_NOT_ELIGIBLE")
    else:
        entry = (ledger or {}).get("records", {}).get(record.get("candidate_id"), {})
        if not entry or entry.get("candidate_sha256") != sha_text(json.dumps(record, sort_keys=True, ensure_ascii=False)):
            reasons.append("RELEASE_LEDGER_NOT_BOUND_TO_RECORD")
        if entry.get("split") not in ("train", "dev") or not entry.get("group_id"):
            reasons.append("FINAL_GROUP_SPLIT_MISSING")
        if entry.get("source_policy_pass") is not True or entry.get("protected_overlap_free") is not True:
            reasons.append("SOURCE_OR_PROTECTED_SPLIT_POLICY_INCOMPLETE")
        if entry.get("mathematical_mapping_review") != "AUTO_SUPPORTED_WITHIN_DECLARED_DOMAIN":
            reasons.append("MATH_MAPPING_EVIDENCE_INCOMPLETE")
        if entry.get("split") == "dev" and record.get("usage", {}).get("development_only"):
            reasons.append("DEVELOPMENT_CASE_CANNOT_BECOME_NEW_DEV")
        if entry.get("split") == "dev" and record.get("usage", {}).get("eligible_for_new_dev") is not True:
            reasons.append("NEW_DEV_ELIGIBILITY_NOT_DECLARED")
    return sorted(set(reasons))


def export_pairs(casebook: Path, out: Path, mode: str, release_ledger: Path | None = None):
    ledger = None
    if mode == "release-candidate":
        if release_ledger is None:
            raise ValueError("Release-candidate mode requires a file-bound split/protection ledger; no human-signature gate.")
        ledger = json.loads(release_ledger.read_text(encoding="utf-8"))
        if ledger.get("origin") != "automated_policy_v1" or not ledger.get("certified_corpus_sha256"):
            raise ValueError("Release ledger must declare automated policy and certified corpus SHA-256")
        group_splits = {}
        for v in ledger.get("records", {}).values():
            if v.get("group_id") in group_splits and group_splits[v["group_id"]] != v.get("split"):
                raise ValueError("Same connected group appears in train and dev")
            group_splits[v.get("group_id")] = v.get("split")
    accepted, rejected, d1, d2 = [], [], [], []
    for record in rows(casebook):
        reasons = validate_case(record, mode, ledger)
        if reasons:
            rejected.append({"candidate_id": record.get("candidate_id"), "review_id": record.get("review_id"), "reasons": reasons})
            continue
        question = record["question"]["text"].strip()
        reasoning, cot_changes = compact_source_solution(record["solution"]["text"])
        if not reasoning:
            rejected.append({"candidate_id":record["candidate_id"],"review_id":record.get("review_id"),"reasons":["COMPACT_PROJECTION_EMPTY"]})
            continue
        final = str(record["source_answer"]["normalized_value"]).strip()
        # A wrapper is added only after source binding + math checks. Never fill a failed generation.
        short = "\\boxed{" + final + "}"
        cot = reasoning + "\n\n" + short
        entry = (ledger or {}).get("records", {}).get(record["candidate_id"], {})
        common = {
            "candidate_id": record["candidate_id"], "review_id": record.get("review_id"),
            "document_id": record.get("document_id"), "source_text_hash": record["source_text_hash"],
            "group_id": entry.get("group_id", "development-source:" + record["source_text_hash"]),
            "split": entry.get("split", "development_demo"),
            "review_origin": "automated_not_human", "target_origin": "source_projection_plus_declared_format_transforms_and_verified_wrapper",
            "training_started": False,
        }
        a = dict(common, variant="D1", messages=[{"role": "user", "content": question}, {"role": "assistant", "content": short}])
        b = dict(common, variant="D2", source_solution_format_transforms=cot_changes, messages=[{"role": "user", "content": question}, {"role": "assistant", "content": cot}])
        d1.append(a); d2.append(b)
        accepted.append(dict(common, source_question_spans=record["question"]["spans"], source_solution_spans=record["solution"]["spans"], source_answer_spans=record["source_answer"]["spans"], source_solution_format_transforms=cot_changes))
    ids1 = [r["candidate_id"] for r in d1]
    if len(ids1) != len(set(ids1)):
        raise ValueError("Duplicate candidate ID in export")
    write_rows(out / "D1.paired.jsonl", d1)
    write_rows(out / "D2.paired.jsonl", d2)
    write_rows(out / "pair_provenance.jsonl", accepted)
    write_rows(out / "export_rejections.jsonl", rejected)
    summary = {
        "mode": mode, "input_sha256": sha_file(casebook), "pairs": len(d1),
        "rejected_records": len(rejected), "rejection_flags_nonexclusive": dict(Counter(x for r in rejected for x in r["reasons"])),
        "distinct_source_documents": len({r["source_text_hash"] for r in accepted}),
        "identical_D1_D2_question_ids_and_splits": all(a["candidate_id"] == b["candidate_id"] and a["messages"][0] == b["messages"][0] and a["split"] == b["split"] for a,b in zip(d1,d2)),
        "human_review_claimed": False, "formal_training_release": False,
        "release_readiness": "DEVELOPMENT_DEMO" if mode == "demo" else "DECLARATION_BACKED_CANDIDATE_EXPORT_NOT_INDEPENDENT_FULL_CORPUS_CERTIFICATION",
        "remaining_release_gates": ["Replay actual full certified source and protected pools", "Bind source/near-duplicate graph artifacts", "Run real course tokenizer and existing trainer label comparison"],
        "tokenizer_audit": "NOT_RUN_BY_EXPORT", "original_text_unchanged": True,
    }
    write_json(out / "export_summary.json", summary)
    return summary


def build_labels(tokenizer, messages, stop_ids: set[int], max_length: int):
    prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    if not full.startswith(prefix):
        raise ValueError("COURSE_TEMPLATE_PREFIX_MISMATCH")
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    ids = tokenizer.encode(full, add_special_tokens=False)
    if ids[:len(prefix_ids)] != prefix_ids:
        raise ValueError("TOKEN_BOUNDARY_CROSSES_PROMPT_COMPLETION")
    if len(ids) > max_length:
        raise ValueError("WOULD_TRUNCATE_TARGET_OR_STOP: no truncation performed")
    end_positions = [i for i in range(len(prefix_ids),len(ids)) if ids[i] in stop_ids]
    if not end_positions:
        raise ValueError("NO_ACCEPTED_TERMINATOR_IN_ASSISTANT_SEGMENT")
    if len(end_positions) != 1:
        raise ValueError("MULTIPLE_TERMINATORS_IN_ASSISTANT_SEGMENT")
    end = end_positions[0]
    labels = [-100] * len(ids)
    for i in range(len(prefix_ids),end+1):
        labels[i] = ids[i]
    if end <= len(prefix_ids):
        raise ValueError("EMPTY_ASSISTANT_CONTENT")
    rendered_answer = tokenizer.decode(ids[len(prefix_ids):end], skip_special_tokens=False)
    if "\\boxed{" not in rendered_answer:
        raise ValueError("FINAL_ANSWER_BOX_MISSING_FROM_SUPERVISED_REGION")
    return {
        "input_ids": ids, "labels": labels, "prompt_tokens": len(prefix_ids),
        "supervised_tokens": end + 1 - len(prefix_ids), "total_tokens": len(ids),
        "end_token_id": ids[end], "end_position": end,
        "masked_template_suffix_tokens": len(ids)-end-1,
        "label_shift_convention": "unshifted_labels_model_applies_causal_shift",
    }


def audit_tokens(data: Path, tokenizer_dir: Path, template_path: Path, out: Path, stop_ids: set[int], max_length: int):
    # Optional dependency: this is a CPU tokenizer check, not model loading or training.
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True, trust_remote_code=False)
    template = template_path.read_text(encoding="utf-8")
    tok.chat_template = template
    result, errors = [], []
    for row in rows(data):
        try:
            item = build_labels(tok, row["messages"], stop_ids, max_length)
            result.append(dict(item, candidate_id=row["candidate_id"], variant=row.get("variant")))
        except ValueError as exc:
            errors.append({"candidate_id":row.get("candidate_id"),"reason":str(exc)})
    write_rows(out / "label_audit.jsonl", result)
    write_rows(out / "label_rejections.jsonl", errors)
    summary = {
        "status":"PASS" if result and not errors else "REVISE", "rows_pass":len(result), "rows_fail":len(errors),
        "supervised_tokens":sum(x["supervised_tokens"] for x in result), "total_tokens":sum(x["total_tokens"] for x in result),
        "stop_targets":dict(Counter(str(x["end_token_id"]) for x in result)),
        "input_sha256":sha_file(data), "course_template_sha256":sha_text(template),
        "tokenizer_files_sha256":{p.name:sha_file(p) for p in tokenizer_dir.iterdir() if p.is_file() and p.suffix in (".json",".txt",".model",".jinja")},
        "max_length":max_length, "accepted_stop_ids":sorted(stop_ids), "model_loaded":False,"gpu_used":False,
        "label_warning":"Compare with actual existing trainer collator before use; this audit does not change stop-loss objective.",
    }
    write_json(out / "token_audit_summary.json", summary)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    e=sub.add_parser("export-pairs")
    e.add_argument("--casebook",type=Path,required=True);e.add_argument("--out",type=Path,required=True)
    e.add_argument("--mode",choices=("demo","release-candidate"),default="demo")
    e.add_argument("--release-ledger",type=Path)
    a=sub.add_parser("audit-tokens")
    a.add_argument("--data",type=Path,required=True);a.add_argument("--tokenizer",type=Path,required=True)
    a.add_argument("--template",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--accepted-stop-ids",type=int,nargs="+",required=True)
    a.add_argument("--max-length",type=int,default=2048)
    args=p.parse_args(argv)
    if args.command=="export-pairs":
        result=export_pairs(args.casebook,args.out,args.mode,args.release_ledger)
    else:
        result=audit_tokens(args.data,args.tokenizer,args.template,args.out,set(args.accepted_stop_ids),args.max_length)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if args.command=="audit-tokens" and result.get("status")!="PASS":
        raise SystemExit(2)


if __name__=="__main__":
    main()
