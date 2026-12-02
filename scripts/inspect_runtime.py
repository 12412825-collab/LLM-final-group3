#!/usr/bin/env python3
"""Read-only inventory of a course checkout, its runtime, and its assets."""

import argparse
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
from zipfile import BadZipFile, ZipFile


REPORT_PREFIX = "STA324_ENVIRONMENT_REPORT="
RUNTIME_PACKAGES = ("torch", "transformers", "peft", "accelerate", "vllm", "safetensors")
ENTRIES = (
    "scripts/run_d0.sh", "scripts/sc_train.py", "src/sta324/d0_course.py", "src/sta324/generate_vllm.py",
    "src/sta324/sc_score.py", "config/benchmark.example.json",
)


def command(args, timeout=20):
    if not shutil.which(args[0]):
        return {"status": "NOT_FOUND"}
    try:
        result = subprocess.run(args, text=True, errors="replace", capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT"}
    except OSError:
        return {"status": "EXECUTION_FAILED"}
    return {"status": "OK" if result.returncode == 0 else "EXECUTION_FAILED",
            "returncode": result.returncode, "stdout": result.stdout.strip()}


def installed_packages():
    packages = {}
    for name in RUNTIME_PACKAGES:
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            version = None
        packages[name] = {"version": version, "module_visible": util.find_spec(name) is not None}
    return packages


def course_archive(archive, approval_file, audit_zip, read_approval):
    structure = audit_zip(archive)
    if not structure["ok"]:
        return {"status": "INVALID_ARCHIVE" if structure["exists"] else "PATH_MISSING"}
    if not approval_file.is_file():
        return {"status": "APPROVAL_PATH_MISSING"}
    try:
        approval = read_approval(approval_file)
    except (OSError, ValueError):
        return {"status": "APPROVAL_UNREADABLE_OR_INVALID"}
    if (approval.get("records_count") != 100_000
            or not re.fullmatch(r"[0-9a-fA-F]{64}", str(approval.get("records_sha256", "")))):
        return {"status": "APPROVAL_INCOMPLETE"}
    try:
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != approval["archive_sha256"].lower():
                return {"status": "ARCHIVE_HASH_MISMATCH"}
            stream.seek(0)
            with ZipFile(stream) as compressed:
                if compressed.namelist().count(approval["records_member"]) != 1:
                    return {"status": "ARCHIVE_MEMBER_MISMATCH"}
    except (OSError, ValueError, BadZipFile):
        return {"status": "ARCHIVE_UNREADABLE"}
    return {"status": "CERTIFIED_ARCHIVE_MATCH", "approved_records": approval["records_count"]}


def inspect_assets(args):
    # Use the same asset audit and provenance parser as the actual remote checkout.
    sys.path[:0] = [str(args.repo / "scripts"), str(args.repo / "src")]
    try:
        from audit_assets import audit_model, audit_validation, audit_zip, is_nonempty_file
        from sta324.sft import _approval
    except ImportError:
        return {"status": "CHECKOUT_ENTRY_MISSING"}

    model = audit_model(args.model_dir)
    model_status = "INCOMPLETE" if model["exists"] else "PATH_MISSING"
    if model["has_config"] and model["weight_file_count"]:
        try:
            config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
            if isinstance(config, dict) and config.get("model_type") == "qwen3":
                model_status = "STRUCTURE_OK"
            else:
                model_status = "UNEXPECTED_MODEL_TYPE"
        except (OSError, ValueError):
            model_status = "UNREADABLE_CONFIG"
    validation = audit_validation(args.validation)
    validation_status = "INVALID" if validation["exists"] else "PATH_MISSING"
    if validation["ok"] and validation["rows"] == 1000:
        validation_status = "STRUCTURE_OK"
    try:
        template_status = "PRESENT" if is_nonempty_file(args.template) else "PATH_MISSING"
    except OSError:
        template_status = "UNREADABLE"
    return {
        "status": "CHECKED",
        "base_model": {"status": model_status, "weight_file_count": model["weight_file_count"]},
        "chat_template": {"status": template_status},
        "validation": {"status": validation_status, "rows": validation.get("rows")},
        "training_archive": course_archive(args.train_zip, args.course_approval, audit_zip, _approval),
    }


def inspect(args):
    packages = installed_packages()
    # Import Torch only to read version metadata. No CUDA calls or allocations.
    torch = command([sys.executable, "-B", "-c", "import torch; print(torch.version.cuda)"], timeout=30)
    gpu_inventory = command(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version",
                             "--format=csv,noheader"])
    gpu_processes = command(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                             "--format=csv,noheader"])
    revision = command([args.git, "-C", str(args.repo), "rev-parse", "HEAD"])
    entries = {name: (args.repo / name).is_file() for name in ENTRIES}
    assets = inspect_assets(args)
    problems = []
    if sys.version_info < (3, 11) or torch["status"] != "OK" or torch.get("stdout") in ("", "None"):
        problems.append({"code": "REMOTE_PYTHON_RUNTIME", "action": "Use --remote-python with the approved CUDA interpreter."})
    missing = [name for name, info in packages.items() if not info["version"] or not info["module_visible"]]
    if missing:
        problems.append({"code": "PYTHON_PACKAGES_MISSING", "packages": missing,
                         "action": "Select the existing course environment. Ask the team before package changes."})
    if gpu_inventory["status"] != "OK" or "RTX 5090" not in gpu_inventory.get("stdout", ""):
        problems.append({"code": "ASSIGNED_GPU_NOT_VISIBLE", "action": "Confirm this is the Group 3 GPU host."})
    if gpu_processes["status"] != "OK":
        problems.append({"code": "GPU_PROCESSES_UNAVAILABLE", "action": "Check nvidia-smi compute-process visibility with the team."})
    if revision["status"] == "NOT_FOUND":
        problems.append({"code": "REMOTE_GIT_NOT_FOUND", "action": "Use --remote-git with the existing approved personal Git path."})
    elif revision["status"] != "OK":
        problems.append({"code": "REMOTE_GIT_CHECK_FAILED", "action": "Verify the existing Git tool and the personal checkout metadata."})
    if not all(entries.values()) or assets["status"] != "CHECKED":
        problems.append({"code": "REMOTE_CHECKOUT_INCOMPLETE", "action": "Point --remote-repo at the personal checkout of the reviewed team branch."})
    expected = {"base_model": "STRUCTURE_OK", "chat_template": "PRESENT",
                "validation": "STRUCTURE_OK", "training_archive": "CERTIFIED_ARCHIVE_MATCH"}
    if assets["status"] == "CHECKED":
        for name, status in expected.items():
            if assets[name]["status"] != status:
                problems.append({"code": "COURSE_ASSET_CHECK_FAILED", "asset": name, "detail": assets[name]["status"],
                                 "action": "Check the private course path or approved provenance with the team."})
    return {
        "hostname": socket.gethostname(), "checkout_head": revision.get("stdout"),
        "python": {"executable": sys.executable, "version": sys.version.split()[0], "packages": packages,
                   "torch_import_and_cuda_build": torch},
        "gpu": {"inventory_columns": ["index", "gpu_uuid", "name", "memory_total", "memory_used", "utilization", "driver"],
                "inventory": gpu_inventory, "process_columns": ["gpu_uuid", "pid", "process", "memory_used"],
                "processes": gpu_processes},
        "persistent_tools": {tool: shutil.which(tool) is not None for tool in ("tmux", "screen", "nohup")},
        "entrypoints": entries, "assets": assets, "problems": problems,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "model-dir", "train-zip", "course-approval", "template", "validation"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--git", default="git", help="Existing Git executable, from PATH or an absolute path.")
    parser.add_argument("--ssh-response", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.repo = args.repo.resolve()
    if sys.version_info < (3, 11):
        parser.exit(2, "Use the approved remote Python 3.11 or newer.\n")
    result = inspect(args)
    if args.ssh_response:
        print(REPORT_PREFIX + json.dumps(result))
    else:
        print(json.dumps(result, indent=2))
    return 1 if result["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
