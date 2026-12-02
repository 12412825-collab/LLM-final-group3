"""Build source-attested paired views with historical split protection on CPU."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from sta324 import sc_data, sc_qa_reaudit, sft
from sta324_checks.verifiers import verify
from sta324_data.core import UnionFind, normalize_document

from .release import check_projection, compact_source_solution, rows, sha_file, sha_text, write_json, write_rows


VERSION = "sta324-solo-20261202-v1"
THRESHOLD = sc_data._NEAR_DUPLICATE_THRESHOLD
CONTROL = re.compile(r"<\|[^<>\n]*\|>|</?think>", re.IGNORECASE)
RELATION_ALIASES = {
    "unit_scale": "area_conversion", "convert_area": "area_conversion",
    "right_triangle_height": "ladder_height", "right_triangle": "ladder_height",
    "majority_fair_tosses": "binomial_strict_majority",
    "additional_workers": "fixed_work_additional_workers", "combined_work_rates": "two_additive_work_rates",
    "nested_legs": "nested_bus_legs", "nested_population_legs": "nested_bus_legs",
    "distinct_couples": "committee_at_most_one_per_couple", "electrical_energy_kwh": "electrical_energy",
}


def family(case):
    spec = case["verification_spec"]
    original = (spec.get("question_model", {}).get("family") or spec.get("model", {}).get("family")
                or spec.get("relation", {}).get("family") or spec["kind"])
    return RELATION_ALIASES.get(original, original)


def read(path):
    return json.loads(path.read_bytes())


def receipt(path, count):
    return {"sha256": sha_file(path), "rows": count}


def load_protections(archive_hash, d0_roots, reviewed_roots, shadow):
    records, hashes = [], {}
    for mode, paths in (("d0", d0_roots), ("reviewed", reviewed_roots)):
        for root in paths:
            compared, digest = sc_qa_reaudit._comparison_rows(root, archive_hash, reviewed=mode == "reviewed")
            name = root.name
            if name in hashes:
                raise ValueError(f"duplicate protection collection {name}")
            hashes[name] = digest
            # The complete D0 inventory retains its original train and dev grouping.
            for record in compared:
                records.append({**record, "pool": name, "protected": mode == "d0" or record["split"] == "dev",
                                "historical_cluster": (name, record["cluster_id"]), "relation": None})
    manifest_path = shadow / "receipt.json"
    manifest = read(manifest_path)
    pool = shadow / "review-pool.private.jsonl"
    source_rows = list(rows(pool))
    if (manifest["archive_sha256"] != archive_hash or manifest["pool_sha256"] != sha_file(pool)
            or manifest["pool_rows"] != len(source_rows)):
        raise ValueError("shadow lineage pool receipt mismatch")
    hashes[shadow.name] = sha_file(manifest_path)
    mapped = shadow / "shadow-mapped-short"
    mapping_receipt = mapped / "mapping_report.json"
    mapped_manifest = read(mapping_receipt)
    if mapped_manifest["course_archive_sha256_from_input_not_independently_verified"] != archive_hash:
        raise ValueError("shadow mapping refers to a different archive")
    mapped_rows = {}
    for name in ("train.jsonl", "dev.jsonl", "lineage.jsonl"):
        path = mapped / name
        data = list(rows(path))
        if receipt(path, len(data)) != mapped_manifest["files"][name]:
            raise ValueError(f"shadow mapping receipt mismatch for {name}")
        mapped_rows[name] = data
    split_by_id = {row["id"]: split for split in ("train", "dev") for row in mapped_rows[f"{split}.jsonl"]}
    mapping_by_id = {row["id"]: row for row in mapped_rows["lineage.jsonl"]}
    if (len(split_by_id) != len(source_rows) or len(mapping_by_id) != len(source_rows)
            or split_by_id.keys() != mapping_by_id.keys() or set(split_by_id) != {row["id"] for row in source_rows}
            or any(mapping_by_id[key]["split"] != split for key, split in split_by_id.items())):
        raise ValueError("shadow pool, mapped split and lineage IDs disagree")
    hashes[f"{shadow.name}/mapped"] = sha_file(mapping_receipt)
    for data in source_rows:
        identifier = data["id"]
        split = split_by_id[identifier]
        source_export = mapping_by_id[identifier]["source_export"]
        shadow_group = source_export.get("split_component_id") or mapping_by_id[identifier]["runner_cluster_id"]
        records.append({**data, "id": f"{shadow.name}/{split}/{identifier}", "split": split,
                        "pool": shadow.name, "ordinal": data["source_row"],
                        "historical_cluster": (data["input_batch"], data["historical_cluster_id"]) if data.get("historical_cluster_id") else None,
                        "shadow_cluster": (shadow.name, shadow_group),
                        "protected": "dev" in {split, data.get("historical_split")},
                        "structure": RELATION_ALIASES.get(data["proof_family"], data["proof_family"]),
                        "parent_id": data["base_question_id"]})
    if len({row["id"] for row in records}) != len(records):
        raise ValueError("duplicate protection record IDs")
    return records, hashes


def archive_index(archive, approval_path, ordinals):
    approval = sft._approval(approval_path)
    archive_hash = sha_file(archive)
    if archive_hash != approval["archive_sha256"]:
        raise ValueError("course archive SHA-256 differs from certified receipt")
    source_digest = sha256()
    entries, doc_ids, warc_ids = {}, set(), set()
    with ZipFile(archive) as bundle, bundle.open(approval["records_member"]) as stream:
        if bundle.namelist().count(approval["records_member"]) != 1:
            raise ValueError("certified archive member is not unique")
        for ordinal, raw in enumerate(stream, 1):
            source_digest.update(raw)
            original = json.loads(raw, object_pairs_hook=sft._unique_keys, parse_constant=sft._reject_constant)
            if original.get("split") not in (None, "train", "training") or sft.EVALUATION_MARKERS.intersection(original):
                raise ValueError(f"non-training archive record at row {ordinal}")
            warc = sc_data.get_warc_id(original)
            key = sc_data._warc_record_key(warc)
            doc_id = original["id"]
            if not key or key in warc_ids or doc_id in doc_ids:
                raise ValueError(f"unstable or duplicate course identity at row {ordinal}")
            doc_ids.add(doc_id)
            warc_ids.add(key)
            if ordinal in ordinals:
                text = original["text"]
                entries[ordinal] = {"archive_id": doc_id, "warc_id": warc, "warc_key": key,
                                    "source_text_hash": sha_text(text), "source_text": text,
                                    "normalized_document_hash": sha_text(" ".join(text.split()))}
    if (len(doc_ids) != approval["records_count"] or entries.keys() != ordinals
            or source_digest.hexdigest() != approval["records_sha256"]):
        raise ValueError("certified course member count, row index, or hash differs")
    return entries, {"archive_sha256": archive_hash, "member_sha256": source_digest.hexdigest(),
                     "member": approval["records_member"], "archive_rows": len(doc_ids),
                     "archive_ids_unique": len(doc_ids), "warc_ids_unique": len(warc_ids),
                     "approval_sha256": sha_file(approval_path)}


def exact_question(text):
    return " ".join(text.casefold().split())


def graph(records):
    """Use a complete length-bounded 0.8 Jaccard join for every live-to-graph comparison."""
    union = UnionFind(record["id"] for record in records)
    groups, edges, hard = {}, [], set()
    prior_by_length = defaultdict(list)
    records_by_id = {row["id"]: row for row in records}

    def edge(left, right, kind, score=None):
        row = {"left": left, "right": right, "kind": kind}
        if score is not None:
            row["score"] = str(score)
        edges.append(row)
        union.union(left, right)
        if kind in {"exact_question", "masked_trigram_near_duplicate"}:
            hard.add((min(left, right), max(left, right)))

    for row in records:
        identifier = row["id"]
        for kind, field in (("same_warc", "warc_key"), ("same_source_text", "normalized_document_hash"),
                            ("same_frozen_component", "historical_cluster"), ("same_shadow_component", "shadow_cluster"), ("fine_structure", "structure"),
                            ("shared_parent", "parent_id")):
            value = row.get(field)
            if not value:
                continue
            previous = groups.setdefault((kind, value), identifier)
            if previous != identifier:
                edge(previous, identifier, kind)
        if (parent := row.get("parent_id")) and parent != identifier and parent in records_by_id:
            edge(parent, identifier, "derived_from")
        question = exact_question(row["question"])
        if not question:
            continue
        sig = frozenset(sc_data._shingles(sc_data._tokens(row["question"])))
        if row.get("live"):
            for length in range((len(sig) * 4 + 4) // 5, len(sig) * 5 // 4 + 1):
                for other, previous, other_question in prior_by_length[length]:
                    if question == other_question:
                        edge(previous, identifier, "exact_question", Fraction(1))
                    elif sc_data._is_near_duplicate(sig, other, THRESHOLD):
                        edge(previous, identifier, "masked_trigram_near_duplicate",
                             Fraction(len(sig & other), len(sig | other)))
        prior_by_length[len(sig)].append((sig, identifier, question))

    components = defaultdict(list)
    for row in records:
        components[union.find(row["id"])].append(row)
    by_id = {}
    for group in components.values():
        group_id = "g-" + sha_text(json.dumps(sorted(row["id"] for row in group)))[:20]
        flags = sorted({f"{row['pool']}/{split}" for row in group if row.get("protected")
                        for split in ([row["split"], "historical-dev"] if row.get("historical_split") == "dev" else [row["split"]])})
        for row in group:
            by_id[row["id"]] = {"group_id": group_id, "component_size": len(group), "protected_by": flags}
    return by_id, edges, hard


def candidate_ordinal(row):
    info = row.get("source") or {}
    return info.get("archive_row") or info.get("source_row") or row.get("source_row")


def core_candidate(case, index):
    original = case["source_original_text"]
    actual_id = index["archive_id"]
    supplied_id = case["source"].get("archive_id", case["document_id"])
    derived_id = normalize_document({"id": actual_id, "text": index["source_text"],
                                     "metadata": {"warc_id": index["warc_id"]}}, {})["document_id"]
    if (supplied_id != actual_id or case["document_id"] not in {actual_id, derived_id}
            or case["source_text_hash"] != index["source_text_hash"]
            or original != index["source_text"]
            or sc_data._warc_record_key(case["source"].get("warc_id")) != index["warc_key"]):
        raise ValueError(f"casebook source failed archive replay for {case['candidate_id']}")
    return {**index, "id": case["candidate_id"], "live": True, "question": case["question"]["text"],
            "parent_id": case.get("parent_id"), "structure": case["verification_spec"].get("relation", {}).get("structure_key", family(case))}


def cases_by_id(paths, *, allow_reaudit=False):
    found, digests = {}, {}
    for path in paths:
        digest = sha_file(path)
        for row in rows(path):
            candidate_id = row["candidate_id"]
            if candidate_id in found:
                previous = found[candidate_id]
                if (not allow_reaudit or previous.get("disposition") != "UNSUPPORTED"
                        or row.get("supersedes_prior_disposition") != "UNSUPPORTED"
                        or row.get("supersedes_ledger_sha256") != digests[candidate_id]
                        or row.get("source_text_hash") != previous.get("source_text_hash")
                        or row.get("source") != previous.get("source")):
                    raise ValueError(f"unbound duplicate audited candidate ID {candidate_id}")
            found[candidate_id] = row
            digests[candidate_id] = digest
    return found


def validate_case(case, strong_check):
    original = case["source_original_text"]
    reasons = []
    kind = case["verification_spec"]["kind"]
    if kind not in {"question_only_ir_v2", "source-construction-v2"}:
        for part in ("question", "source_answer"):
            reasons.extend(f"{part}:{reason}" for reason in check_projection(case.get(part, {}), original))
    if case["automated_review"].get("is_human") is not False:
        reasons.append("UNATTESTED_AUTOMATIC_ORIGIN")
    if CONTROL.search(case["question"]["text"]):
        reasons.append("QUESTION_CONTAINS_CONTROL_TOKEN")
    if case.get("data_role") == "CONTROL_ONLY" or case.get("usage", {}).get("control_only"):
        reasons.append("DIAGNOSTIC_ONLY")
    if case.get("usage", {}).get("must_not_enter_train"):
        reasons.append("EXISTING_DEV_HOLDOUT")
    if case.get("usage", {}).get("existing_full_d0_source_exclusion_applies"):
        reasons.append("EXISTING_D0_HOLDOUT")
    if kind not in {"question_only_ir_v2", "source-construction-v2"}:
        verdict = verify(case["verification_spec"], original, case["question"]["spans"])
        if verdict.get("decision") != "AUTO_VERIFIED" or verdict.get("spec_sha256") != case["verification"].get("spec_sha256"):
            reasons.append("MATH_SOLVER_REPLAY_FAILED")
        if str(verdict.get("source_reference_value")) != str(case["source_answer"].get("normalized_value")):
            reasons.append("REFERENCE_REPLAY_MISMATCH")
        supported_spans = case["verification_spec"].get("source_reference_spans")
        if supported_spans is not None:
            published_spans = case["source_answer"].get("spans", [])
            if len(published_spans) != 1 or published_spans[0] not in supported_spans:
                reasons.append("EXPORTED_ANSWER_SPAN_DIFFERS_FROM_REPLAY")
    reasons.extend(strong_check(case))
    return sorted(set(reasons))


def attach_dataset(case, group_id, source, short_only, version=VERSION):
    question = case["question"]["text"].strip()
    target = str(case["source_answer"]["normalized_value"]).strip()
    number = r"-?\d+(?:\.\d+|/[1-9]\d*)?"
    answer_type = "ordered_tuple" if re.fullmatch(rf"{number}(?:,{number})+", target) else "numeric"
    if answer_type == "ordered_tuple":
        target = f"({target})"
    treatment = {
        "candidate_id": case["candidate_id"], "split": "train", "group_id": group_id,
        "document_id": source["archive_id"], "answer": target, "answer_type": answer_type, "review_origin": "automated",
        "target_origin": ("certified_course_source_constructed_relation" if case["verification_spec"]["kind"] == "source-construction-v2"
                          else "certified_course_source_projection"), "dataset_version": version,
        "family": family(case), "narrow_structure_key": family(case),
    }
    short_messages = [{"role": "user", "content": question}, {"role": "assistant", "content": f"\\boxed{{{target}}}"}]
    short = {**treatment, "variant": "short_only" if short_only else "D1", "messages": short_messages}
    if short_only:
        return short, None, [], []
    errors = check_projection(case["solution"], source["source_text"])
    raw_proof = case["solution"]["text"]
    if case["verification_spec"]["kind"] in {"question_only_ir_v2", "source-construction-v2"}:
        reasoning, transforms = raw_proof.strip(), []
        if re.search(r"\\(?:boxed|fbox)\s*\{", reasoning):
            errors.append("REDUNDANT_BOXED_TARGET_IN_PROOF")
    else:
        reasoning, transforms = compact_source_solution(raw_proof)
    if errors or not reasoning or CONTROL.search(raw_proof) or not proof_checks(case, reasoning):
        return {**short, "variant": "short_only"}, None, transforms, ["COT_COMPACTION_REPLAY_FAILED"]
    # Keep only verified source reasoning, plus the same formatting wrapper as D1.
    cot_target = f"{reasoning}\n\n{short_messages[1]['content']}"
    return short, {**treatment, "variant": "D2", "messages": [short_messages[0], {"role": "assistant", "content": cot_target}]}, transforms, []


def assemble(args, strong_check):
    archive_hash = sft._approval(args.approval)["archive_sha256"]
    history, protection_receipts = load_protections(archive_hash, args.d0, args.reviewed, args.shadow)
    version = getattr(args, "version", VERSION)
    for path in getattr(args, "reserved", []):
        protection_receipts[f"assessment-reserve/{path.name}"] = sha_file(path)
        for row in rows(path):
            history.append({**row, "id": f"evaluation-reserve/{row['candidate_id']}", "pool": "evaluation-reserve",
                            "split": "dev", "ordinal": row["archive_row"], "protected": True,
                            "warc_capture_sha256": sha_text(sc_data._warc_record_key(row["warc_id"]))})
    historical_qa = list(rows(args.legacy_ledger))
    historic_conflict = [row for row in historical_qa if row["primary_reject_reason"] == "EXACT_QUESTION_ANSWER_CONFLICT"]
    if len(historical_qa) != 408 or len(historic_conflict) != 4 or {row["archive_sha256"] for row in historical_qa} != {archive_hash}:
        raise ValueError("expected the full historical 408 QA ledger with four unresolved exact conflicts")
    protection_receipts["historical_explicit_qa"] = sha_file(args.legacy_ledger)
    for row in historic_conflict:
        history.append({**row, "id": f"legacy-conflict/{row['candidate_id']}", "pool": "legacy-conflict", "split": "excluded",
                        "ordinal": int(row["candidate_id"].removeprefix("source-")), "protected": True,
                        "source_doc_id": sc_data._digest(row["warc_id"]), "source_text_sha256": row["source_text_sha256"]})
    reviewed = cases_by_id(args.casebook)
    review_ledger = cases_by_id(args.review_ledger, allow_reaudit=True)
    if not reviewed.keys() <= review_ledger.keys():
        raise ValueError("release candidates are missing automatic decisions")
    ordinals = {row["ordinal"] for row in history} | {candidate_ordinal(row) for row in reviewed.values()}
    if not all(type(ordinal) is int and ordinal > 0 for ordinal in ordinals):
        raise ValueError("invalid or absent archive ordinal in reviewed/protected records")
    index, course_receipt = archive_index(args.archive, args.approval, ordinals)
    for row in history:
        source = index[row["ordinal"]]
        raw_warc = source["warc_id"]
        frozen_identity = row.get("source_doc_id")
        canonical_hash = sha_text(source["warc_key"])
        verified_identity = (frozen_identity == sc_data._digest(raw_warc) if frozen_identity
                             else row.get("warc_capture_sha256") == canonical_hash)
        if row.get("source_group", "warc-record:" + canonical_hash) != "warc-record:" + canonical_hash:
            verified_identity = False
        if (row["archive_id"] != source["archive_id"] or not verified_identity
                or (row.get("source_text_sha256") and row["source_text_sha256"] != source["source_text_hash"])):
            raise ValueError(f"frozen protection source replay failed for {row['id']}")
        for span in row.get("checked_source_spans", []):
            first, last = span["start"], span["end"]
            if not (0 <= first < last <= len(source["source_text"]) and
                    sha_text(source["source_text"][first:last]) == span["sha256"]):
                raise ValueError(f"frozen protection span replay failed for {row['id']}")
        row.update(warc_key=source["warc_key"], normalized_document_hash=source["normalized_document_hash"])
    live = [core_candidate(case, index[candidate_ordinal(case)]) for case in reviewed.values()]
    group_map, edges, equivalent = graph(history + live)

    by_exact = defaultdict(set)
    for case in reviewed.values():
        answer = str(case["source_answer"]["normalized_value"])
        try:
            answer = str(Fraction(answer))
        except ValueError:
            pass
        by_exact[exact_question(case["question"]["text"])].add(answer)

    result, dispositions, provenance = defaultdict(list), [], []
    accepted_ids = set()
    # Prefer the source-projected paired evidence when two approved formulations duplicate.
    sequence = sorted(reviewed, key=lambda identifier: (not reviewed[identifier].get("usage", {}).get("source_cot_supported"), identifier))
    planned = sequence + sorted(review_ledger.keys() - reviewed.keys())
    for identifier in planned:
        ledger = review_ledger[identifier]
        ledger_origin = ledger.get("review_origin") or ledger.get("automated_review", {}).get("review_origin")
        if not ledger_origin:
            raise ValueError(f"missing review origin for {identifier}")
        reasons = []
        group = group_map.get(identifier, {})
        if identifier in reviewed:
            case = reviewed[identifier]
            ledger_verification = ledger.get("verification") or ledger.get("verifier_replay", {})
            attestation_failed = (ledger.get("disposition", ledger.get("decision")) != "AUTO_VERIFIED" or ledger.get("is_human") is not False
                    or ledger.get("source_text_hash") != case["source_text_hash"]
                    or ledger.get("source") != case["source"]
                    or ledger_verification.get("spec_sha256") != case["verification"]["spec_sha256"]
                    or ledger.get("source_cot_supported") != case["usage"]["source_cot_supported"]
                    or ledger.get("short_target_supported", "legacy_replay" in case) is not True)
            # Advisory review flags remain evidence; only replay failures block the short view.
            blocking_reasons = set(validate_case(case, strong_check))
            reasons = set(ledger.get("reasons_nonexclusive", []))
            if attestation_failed:
                blocking_reasons.add("CASEBOOK_AND_AUTOMATIC_LEDGER_DISAGREE")
            if group.get("protected_by"):
                blocking_reasons.add("CONNECTED_TO_FROZEN_PROTECTION_POOL")
            if len(by_exact[exact_question(case["question"]["text"])]) > 1:
                blocking_reasons.add("EXACT_QUESTION_ANSWER_CONFLICT")
            if any((min(identifier, peer), max(identifier, peer)) in equivalent for peer in accepted_ids):
                blocking_reasons.add("DUPLICATE_OF_RELEASED_FORMULATION")
            if case.get("usage", {}).get("short_target_supported") is not True:
                blocking_reasons.add("SHORT_TARGET_EVIDENCE_INCOMPLETE")
            status = "QUARANTINE_PROTECTION" if group.get("protected_by") else "QUARANTINE_RELEASE_CHECK"
            if "EXACT_QUESTION_ANSWER_CONFLICT" in blocking_reasons:
                status = "QUARANTINE_CONFLICT"
            if blocking_reasons == {"DUPLICATE_OF_RELEASED_FORMULATION"}:
                status = "QUARANTINE_DUPLICATE"
            reasons = sorted(set(reasons) | blocking_reasons)
            if not blocking_reasons:
                source = index[candidate_ordinal(case)]
                short_only = case["usage"].get("source_cot_supported") is not True
                short, cot, transforms, compact_flags = attach_dataset(case, group["group_id"], source, short_only, version)
                short_only = cot is None
                reasons = sorted(set(reasons) | set(compact_flags))
                result["short-only" if short_only else "D1.paired"].append(short)
                if cot:
                    result["D2.paired"].append(cot)
                status = "RELEASE_SHORT_ONLY" if short_only else "RELEASE_PAIRED"
                accepted_ids.add(identifier)
                provenance.append({"candidate_id": identifier, "group_id": group["group_id"], "archive_row": candidate_ordinal(case),
                                   "archive_id": source["archive_id"], "warc_id": source["warc_id"],
                                   "source_text_sha256": source["source_text_hash"], "verifier": case["verification_spec"]["kind"],
                                   "spec_sha256": case["verification"]["spec_sha256"],
                                   "question_spans": case["question"]["spans"], "answer_spans": case["source_answer"]["spans"],
                                   "solution_spans": case["solution"]["spans"] if cot else [], "format_transforms": transforms})
        else:
            decision = ledger.get("disposition") or ledger.get("decision") or ledger.get("verification", {}).get("decision")
            if not decision:
                raise ValueError(f"missing automatic disposition for {identifier}")
            status = {"SOURCE_ERROR_REJECT": "QUARANTINE_SOURCE_ERROR", "ASSUMPTION_UNRESOLVED": "QUARANTINE_ASSUMPTION"}.get(decision, "QUARANTINE_UNSUPPORTED")
            reasons = sorted(set([decision, *ledger.get("reason_codes", []), *ledger.get("reasons_nonexclusive", [])]))
        dispositions.append({"candidate_id": identifier, "disposition": status,
                             "cross_reasons": reasons, "group": group, "review_origin": "automated"})

    d1, d2, short_only = (result[label] for label in ("D1.paired", "D2.paired", "short-only"))
    if len(d1) != len(d2) or any((a["candidate_id"], a["group_id"], a["split"], a["answer"], a["messages"][0])
                                != (b["candidate_id"], b["group_id"], b["split"], b["answer"], b["messages"][0])
                                for a, b in zip(d1, d2)):
        raise ValueError("D1/D2 alignment failed")
    counts = Counter(row["disposition"] for row in dispositions)
    quarantine = [{**entry, "review": review_ledger[entry["candidate_id"]]} for entry in dispositions
                  if entry["disposition"].startswith("QUARANTINE")]
    files = {
        "D1.paired.jsonl": d1, "D2.paired.jsonl": d2, "short-only.jsonl": short_only,
        "quarantine.jsonl": quarantine, "dispositions.jsonl": dispositions, "lineage.jsonl": provenance,
        "group-edges.jsonl": edges, "group-members.jsonl": [
            {"id": row["id"], **group_map[row["id"]], "pool": row.get("pool", "current"),
             "split": "train" if row["id"] in accepted_ids else row.get("split"),
             "warc_key": row["warc_key"], "parent_id": row.get("parent_id")}
            for row in history + live],
        "source-index.jsonl": [{"archive_row": ordinal, **{key: value for key, value in item.items() if key != "source_text"}}
                               for ordinal, item in sorted(index.items())],
    }
    summary = {
        "version": version, "status": "SOURCE_AND_PROTECTION_AUDITED_PENDING_REAL_LABEL_RECEIPT",
        "formal_training_release": False, "course": course_receipt, "protection_receipts": protection_receipts,
        "review_input_hashes": [sha_file(path) for path in args.review_ledger],
        "casebook_input_hashes": [sha_file(path) for path in args.casebook],
        "protected_pool_rows": dict(Counter(f"{x['pool']}/{x['split']}" for x in history)),
        "historical_rows_distinct_warc": len({row["warc_key"] for row in history}),
        "dispositions_exclusive": dict(counts), "reviewed_total": len(review_ledger),
        "targeted_reaudits_superseding_unsupported": sum(bool(row.get("supersedes_prior_disposition")) for row in review_ledger.values()),
        "math_replay_candidates_before_grouping": len(reviewed),
        "cross_reasons_nonexclusive": dict(Counter(reason for row in dispositions for reason in row["cross_reasons"])),
        "paired_rows": len(d1), "short_only_rows": len(short_only), "no_new_blind_dev": True,
        "distinct_exported_sources": len({row["document_id"] for row in d1 + short_only}),
        "exported_source_count_distribution": list(Counter(Counter(row["document_id"] for row in d1 + short_only).values()).items()),
        "paired_verifier_domains": dict(Counter(row["family"] for row in d1)),
        "short_only_verifier_domains": dict(Counter(row["family"] for row in short_only)),
        "exported_answer_types": dict(Counter(row["answer_type"] for row in d1 + short_only)),
        "graph_edge_types": dict(Counter(row["kind"] for row in edges)),
        "graph_component_count": len({entry["group_id"] for entry in group_map.values()}),
        "near_duplicate": {"threshold": str(THRESHOLD), "join_cap": None, "scope": "all casebook candidates versus every indexed protection row and one another",
                           "definition": "exact Jaccard on number-masked trigrams with necessary length bound"},
        "exposure_policy": "One row per selected formulation per view, no augmentation; same question exposures for paired arms",
        "course_validation_input": False, "training_started": False,
    }
    if len(dispositions) != sum(counts.values()) or len(dispositions) != len(review_ledger):
        raise ValueError("automatic review funnel does not reconcile")
    if args.out.exists():
        raise ValueError("release output must be a new directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        work = Path(temp) / "release"
        work.mkdir()
        for name, items in files.items():
            write_rows(work / name, items)
        summary["files"] = {name: receipt(work / name, len(items)) for name, items in files.items()}
        write_json(work / "release-evidence.json", summary)
        work.rename(args.out)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for value in ("archive", "approval", "shadow", "legacy-ledger", "out"):
        parser.add_argument(f"--{value}", type=Path, required=True)
    for value in ("d0", "reviewed", "casebook", "review-ledger"):
        parser.add_argument(f"--{value}", type=Path, action="append", required=True)
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--reserved", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    summary = assemble(args, strong_check)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def strong_check(case):
    if case["verification_spec"]["kind"] == "question_only_ir_v2":
        from sta324_checks.v2_source_review import replay_case
        return replay_case(case)
    if case["verification_spec"]["kind"] == "source-construction-v2":
        from sta324_checks.source_construction import replay_case
        return replay_case(case)
    if "legacy_replay" in case:
        from sta324_checks.legacy_replay import strong_check as replay_legacy
        return replay_legacy(case)
    from sta324_checks.source_model_audit import VERSION as CHECKER_VERSION
    spec = case["verification_spec"]
    model = spec.get("question_model")
    if not model or spec["kind"] != "question_only_typed" or case["verification"].get("checker") != CHECKER_VERSION:
        return ["SOURCE_MODEL_REPLAY_POLICY_MISSING"]
    if model["family"] == "catch_up" and not re.search(r"\bfrom (?:the )?same (?:station|place|point)\b", case["question"]["text"], re.I):
        return ["SAME_START_LOCATION_NOT_EXPLICIT"]
    if case["usage"].get("source_cot_supported") and not proof_checks(case, case["solution"]["text"]):
        return ["SOURCE_PROOF_REPLAY_FAILED"]
    return []


def proof_checks(case, proof):
    if case["verification_spec"]["kind"] in {"question_only_ir_v2", "source-construction-v2"}:
        return proof == case["solution"]["text"].strip() and not strong_check(case)
    if legacy := case.get("legacy_replay"):
        from sta324_checks.legacy_replay import validate_source_proof
        model = legacy["question_model"]
        return validate_source_proof(model["kind"], model, proof, Fraction(case["source_answer"]["normalized_value"]))
    from sta324_checks.source_model_audit import check_proof
    result = check_proof(case["verification_spec"]["question_model"], proof)
    return result["status"] == "SOURCE_COT_SUPPORTED_BOUNDED"


if __name__ == "__main__":
    main()
