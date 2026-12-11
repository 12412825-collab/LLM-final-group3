"""Bind a frozen H2 panel's training-source exposure to the audited step-16 parent."""

import argparse
import json
import os
from pathlib import Path
import re

from audit_parent import digest, read_json, read_jsonl, require


PARENT_OUTER = 16
ROLE = {"answerable": "numeric", "under": "witnessed_none"}


def build_sidecar(panel_path, release, parent_audit_path, export_identity_path):
    contract = read_json(panel_path.parent / "contract.json")
    release_path = release / "release.json"
    release_hash = digest(release_path)
    approved_path = release / "approved.jsonl"
    order_path = release / "rl_order.jsonl"
    manifest = read_json(release_path)
    audit = read_json(parent_audit_path)
    export = read_json(export_identity_path)
    width = manifest["batch_size"]

    require(digest(panel_path) == contract["panel_sha256"], "H2 panel differs from its frozen contract")
    require(release_hash == contract["release_sha256"] == audit["binding"]["release_sha256"],
            "H2 panel and native parent audit must bind the same training release")
    require(manifest["scope"] == "train_only" and manifest["protected_overlap"] == 0,
            "The frozen release does not certify its training source partition")
    require(digest(approved_path) == manifest["files"]["approved.jsonl"] == contract["approved_sha256"],
            "Approved question roster differs from the frozen release")
    order_hash = digest(order_path)
    require(order_hash == manifest["files"]["rl_order.jsonl"] == audit["release_files"]["rl_order.jsonl"]["sha256"],
            "Frozen order differs from the native parent audit")
    cursor = audit["resume_state"]["cursor"]
    require(audit["outer"] == export["step"] == PARENT_OUTER and audit["binding"]["batch_size"] == width and cursor == {
        "yielded_batches": PARENT_OUTER, "sampler_yielded_batches": PARENT_OUTER,
        "sampler_yielded_indices": PARENT_OUTER * width, "iterator_finished": False,
    }, "The audited native cursor must end exactly at outer 16")
    checkpoint_hash = contract["checkpoint_sha256"]
    require(re.fullmatch(r"[0-9a-f]{64}", checkpoint_hash) is not None
            and checkpoint_hash == export["model_sha256"]
            and export["parent_model_sha256"] == audit["binding"]["parent_sft_sha256"],
            "The recorded BF16 export does not bind the panel parent")

    approved = read_jsonl(approved_path)
    roster = {row["id"]: row for row in approved}
    require(len(roster) == len(approved) == manifest["questions"] and all(
        row["split"] == "train" and row["approved"] is True for row in approved
    ), "The frozen question roster contains duplicate or ineligible questions")
    prefix = read_jsonl(order_path)[:PARENT_OUTER]
    require([row["outer"] for row in prefix] == list(range(1, PARENT_OUTER + 1))
            and all(len(row["slot_ids"]) == len(set(row["slot_ids"])) == width for row in prefix),
            "Unexpected question slots in the audited training prefix")
    exposed_ids = {ident for row in prefix for ident in row["slot_ids"]}
    require(exposed_ids <= roster.keys(), "The frozen prefix includes a question outside the training roster")
    exposed_archives = {roster[ident]["archive_id"] for ident in exposed_ids}

    exposure = {}
    for row in read_jsonl(panel_path):
        ident = row["question_id"]
        source = roster.get(ident)
        require(source is not None and ident not in exposure, "Panel question missing from roster or duplicated")
        require(ROLE[source["role"]] == row["role"] and all(row[key] == source[key] for key in (
            "source_id", "archive_id", "family", "proof_sha256", "seen_sft", "seen_sft_source",
        )), "H2 panel provenance differs from the frozen training roster")
        if ident in exposed_ids:
            exposure[ident] = "parent_rl_seen_prompt"
        elif source["archive_id"] in exposed_archives:
            exposure[ident] = "parent_rl_seen_archive_new_prompt"
        else:
            exposure[ident] = "parent_rl_unseen_archive"
    require(bool(exposure), "The frozen H2 panel is empty")
    return dict(schema_version=1, parent_outer=PARENT_OUTER, panel_sha256=contract["panel_sha256"],
                checkpoint_sha256=checkpoint_hash, release_sha256=release_hash, frozen_order_sha256=order_hash,
                sealed_native_checkpoint_sha256=audit["sealed_checkpoint_sha256"],
                parent_audit_sha256=digest(parent_audit_path), questions=exposure)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "release", "parent-audit", "parent-export-identity", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    sidecar = build_sidecar(args.panel, args.release, args.parent_audit, args.parent_export_identity)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(sidecar, stream, indent=2, sort_keys=True)
        stream.write("\n")
