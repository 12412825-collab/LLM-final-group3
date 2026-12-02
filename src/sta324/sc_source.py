"""Package committed runtime files for a private checkout without a campus Git binary."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile


DIRECTORIES = ("src", "scripts", "config")
RECEIPT = "source-manifest.json"


def runtime_name(name):
    path = PurePosixPath(name)
    return (len(path.parts) >= 2 and path.parts[0] in DIRECTORIES and ".." not in path.parts
            and "\\" not in name and path.suffix in (".py", ".json", ".sh", ".ps1"))


def pack(repo, output):
    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args])
    commit = git("rev-parse", "HEAD").decode("ascii").strip()
    branch = git("branch", "--show-current").decode("utf-8").strip()
    files = {}
    archived = git("archive", "--format=tar", commit, *DIRECTORIES)
    with tarfile.open(fileobj=io.BytesIO(archived), mode="r:") as source, tarfile.open(output, "x:gz") as dest:
        for entry in source:
            if not entry.isfile() or not runtime_name(entry.name):
                continue
            data = source.extractfile(entry).read()
            files[entry.name] = sha256(data).hexdigest()
            dest.addfile(entry, io.BytesIO(data))
        manifest = {"schema": 1, "commit": commit, "branch": branch, "files": files}
        data = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
        info = tarfile.TarInfo(RECEIPT)
        info.size = len(data)
        dest.addfile(info, io.BytesIO(data))
    return {"commit": commit, "files": len(files), "archive_sha256": sha256(output.read_bytes()).hexdigest()}


def archive_identity(repo):
    receipt = repo / RECEIPT
    if not receipt.is_file():
        return None
    data = receipt.read_bytes()
    record = json.loads(data)
    if (record.get("schema") != 1 or not re.fullmatch(r"[a-f0-9]{40}", record.get("commit", ""))
            or not record["files"] or any(not runtime_name(p) for p in record["files"])):
        raise ValueError("invalid private source bundle manifest")
    actual = {}
    for directory in DIRECTORIES:
        for path in (repo / directory).rglob("*"):
            name = path.relative_to(repo).as_posix()
            if runtime_name(name) and path.is_file():
                if path.is_symlink() or repo.resolve() not in path.resolve().parents:
                    raise ValueError("runtime file is outside the deployment bundle")
                actual[name] = sha256(path.read_bytes()).hexdigest()
    if actual != record["files"]:
        raise ValueError("deployed runtime differs from its committed bundle")
    return {"commit": record["commit"], "branch": record["branch"], "dirty": False,
            "source": "git-archive", "source_manifest_sha256": sha256(data).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    pack_cmd = commands.add_parser("pack")
    pack_cmd.add_argument("--repo", type=Path, default=Path("."))
    pack_cmd.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("verify")
    check.add_argument("--repo", type=Path, default=Path("."))
    args = parser.parse_args()
    result = pack(args.repo, args.output) if args.action == "pack" else archive_identity(args.repo)
    if result is None:
        parser.exit(1, "source manifest is missing\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
