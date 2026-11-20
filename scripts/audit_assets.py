#!/usr/bin/env python3
"""Read-only audit of expected course assets. No PyTorch, network, or GPU required."""
import argparse
import json
import lzma
import zlib
from collections import Counter
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from zipfile import BadZipFile, ZipFile


VALIDATION_FIELDS = {"question", "answer", "perturbation_type", "split"}
PUBLIC_CATEGORIES = {
    "adding operation",
    "critical thinking",
    "digit expansion",
    "distraction insertion",
    "integer-decimal-fraction conversion",
    "numerical substitution",
    "problem understanding",
    "reversing operation",
    "toy",
}


def stat_if_present(path: Path):
    try:
        return path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None


def is_nonempty_file(path: Path):
    info = stat_if_present(path)
    return info is not None and S_ISREG(info.st_mode) and info.st_size > 0


def zip_crc_matches(archive: ZipFile):
    try:
        for member in archive.infolist():
            with archive.open(member) as stream:
                while stream.read(1 << 20):
                    pass
    except BadZipFile:
        return False
    return True


def audit_zip(path: Path, full_crc: bool = False):
    out = {"exists": False, "ok": False, "zip_format": False, "crc_ok": None}
    try:
        info = stat_if_present(path)
        if info is None or not S_ISREG(info.st_mode):
            return out
        out.update(exists=True, size_bytes=info.st_size)
        with ZipFile(path) as archive:
            infos = archive.infolist()
            out.update(zip_format=True, entries=len(infos),
                       total_uncompressed_bytes=sum(item.file_size for item in infos))
            if full_crc:
                out["crc_ok"] = zip_crc_matches(archive)
            has_payload = any(not item.is_dir() and item.file_size > 0 for item in infos)
            out["ok"] = has_payload and (not full_crc or out["crc_ok"] is True)
    except BadZipFile:
        out["error"] = "invalid_zip"
    except OSError:
        out["error"] = "io_error"
    except (RuntimeError, EOFError, lzma.LZMAError, zlib.error):
        out["error"] = "zip_read_error"
    return out


def unique_json_object(pairs):
    row = {}
    for key, value in pairs:
        if key in row:
            raise ValueError("duplicate JSON object key")
        row[key] = value
    return row


def reject_json_constant(_constant):
    raise ValueError("invalid JSON constant")


def category_bucket(row):
    if "perturbation_type" not in row:
        return "(missing)"
    value = row["perturbation_type"]
    if not isinstance(value, str) or not value.strip():
        return "(invalid)"
    return value if value in PUBLIC_CATEGORIES else "(other)"


def audit_validation(path: Path):
    result = {"exists": False, "ok": False}
    count = 0
    invalid = 0
    schema_invalid = 0
    types = Counter()
    fields = set()
    try:
        info = stat_if_present(path)
        if info is None or not S_ISREG(info.st_mode):
            return result
        result["exists"] = True
        with path.open("rb") as handle:
            for number, line in enumerate(handle, 1):
                try:
                    encoding = "utf-8-sig" if number == 1 else "utf-8"
                    row = json.loads(line.decode(encoding), object_pairs_hook=unique_json_object,
                                     parse_constant=reject_json_constant)
                except (ValueError, RecursionError):
                    invalid += 1
                    continue
                if not isinstance(row, dict):
                    invalid += 1
                    continue
                count += 1
                fields.update(VALIDATION_FIELDS.intersection(row))
                types[category_bucket(row)] += 1
                required = (row.get(key) for key in ("question", "answer", "perturbation_type"))
                if (not all(isinstance(value, str) and value.strip() for value in required)
                        or row.get("split", "valid") != "valid"):
                    schema_invalid += 1
    except OSError:
        result["error"] = "io_error"
    result.update(rows=count, invalid_lines=invalid, schema_invalid_rows=schema_invalid,
                  fields=sorted(fields), perturbation_type_counts=dict(sorted(types.items())))
    result["ok"] = count > 0 and not (invalid or schema_invalid or result.get("error"))
    return result


def audit_model(path: Path):
    result = {"exists": False, "ok": False, "weight_file_count": 0,
              "has_template": False, "has_config": False}
    try:
        info = stat_if_present(path)
        if info is None or not S_ISDIR(info.st_mode):
            return result
        result["exists"] = True
        result["weight_file_count"] = sum(
            is_nonempty_file(item) for item in path.iterdir() if item.suffix.lower() == ".safetensors"
        )
        result["has_template"] = is_nonempty_file(path / "chat_template.jinja")
        result["has_config"] = is_nonempty_file(path / "config.json")
        result["ok"] = bool(result["weight_file_count"] and result["has_template"] and result["has_config"])
    except OSError:
        result["error"] = "io_error"
    return result


def run(train: Path, valid: Path, model: Path, full_crc=False, toy=False):
    assets = {"train_zip": audit_zip(train, full_crc=full_crc),
              "validation": audit_validation(valid),
              "model": audit_model(model)}
    return {**assets, "ok": all(item["ok"] for item in assets.values()),
            "scope": "TOY / NOT OFFICIAL" if toy else "READ-ONLY ASSET AUDIT",
            "interpretation": (
                "Structural checks cover ZIP entries, validation JSONL and candidate model files. "
                "Course provenance, the 100K training row count, model loading and accuracy require separate evidence."
            )}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-zip", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="Directory containing weights, config and template.")
    parser.add_argument("--full-crc", action="store_true", help="Read the full ZIP to check member CRC.")
    parser.add_argument("--toy", action="store_true", help="Label the report as an audit of synthetic fixtures.")
    args = parser.parse_args()
    result = run(args.train_zip, args.validation, args.model, full_crc=args.full_crc, toy=args.toy)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
