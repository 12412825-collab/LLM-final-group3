#!/usr/bin/env python3
"""Check the local checkout and an authorized campus host without changing either."""

import argparse
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess

from inspect_runtime import REPORT_PREFIX, command


SSH_HINTS = {
    "HOST_KEY_UNVERIFIED": "Verify the host key fingerprint with the course before accepting it interactively.",
    "AUTHENTICATION_FAILED": "Check the course account, public-key registration and local ssh-agent with ssh-add -l.",
    "NETWORK_FAILED": "Check campus network or approved VPN, then verify the private host and port in SSH config.",
    "SSH_TRANSPORT_FAILED": "Check the existing OpenSSH host alias and course access with the team.",
    "REMOTE_PYTHON_FAILED": "Check the existing approved interpreter and pass its path via --remote-python.",
    "REMOTE_REPORT_FAILED": "Check the approved interpreter, checkout and asset paths on the campus host.",
}


def remote_failure(stderr):
    message = stderr.lower()
    if any(term in message for term in ("host key verification failed", "host identification has changed",
                                        "host key is known", "no matching host key")):
        return "HOST_KEY_UNVERIFIED"
    if any(term in message for term in ("permission denied", "authentication failed",
                                        "authentication failures", "no supported authentication")):
        return "AUTHENTICATION_FAILED"
    if any(term in message for term in ("could not resolve", "timed out", "connection refused",
                                        "connection reset", "connection closed", "no route to host",
                                        "network is unreachable")):
        return "NETWORK_FAILED"
    return "SSH_TRANSPORT_FAILED"


def failed_remote(code):
    return {"status": code, "action": SSH_HINTS[code]}


def ssh_agent(ssh):
    client = Path(ssh)
    add = shutil.which(str(client.with_name("ssh-add" + client.suffix))) or shutil.which("ssh-add")
    if not add:
        return {"status": "SSH_ADD_NOT_FOUND"}
    output = command([add, "-l"], timeout=10)
    if output["status"] == "OK":
        return {"status": "KEYS_LOADED", "key_count": len(output["stdout"].splitlines())}
    if output.get("returncode") == 1:
        return {"status": "NO_IDENTITIES"}
    return {"status": "AGENT_UNREACHABLE"}


def check_remote(args, ssh, source):
    remote = [args.remote_python, "-B", "-u", "-", "--ssh-response", "--repo", args.remote_repo]
    remote.extend(("--git", args.remote_git))
    for name in ("model-dir", "train-zip", "course-approval", "template", "validation"):
        remote.extend((f"--{name}", getattr(args, name.replace("-", "_"))))
    argv = [ssh, "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=yes",
            "-o", "UpdateHostKeys=no", args.host, shlex.join(remote)]
    try:
        result = subprocess.run(argv, input=source, text=True, encoding="utf-8", errors="replace",
                                capture_output=True, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return {"status": "CHECK_TIMEOUT",
                "action": "Check network and remote I/O. Increase --timeout for a slow read of the course archive."}
    except OSError:
        return failed_remote("SSH_TRANSPORT_FAILED")
    if result.returncode == 255:
        return failed_remote(remote_failure(result.stderr))
    records = [line[len(REPORT_PREFIX):] for line in result.stdout.splitlines() if line.startswith(REPORT_PREFIX)]
    try:
        if len(records) != 1:
            raise ValueError("missing or duplicate report")
        report = json.loads(records[0])
        if not isinstance(report, dict) or not isinstance(report.get("problems"), list):
            raise ValueError("invalid report")
    except ValueError:
        return failed_remote("REMOTE_PYTHON_FAILED" if result.returncode in (2, 126, 127) else "REMOTE_REPORT_FAILED")
    return {**report, "status": "CHECKED", "batch_mode_authenticated": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="Existing OpenSSH Host alias, e.g. sta324-group3.")
    parser.add_argument("--ssh-client", help="OpenSSH executable. Defaults to ssh on PATH.")
    parser.add_argument("--remote-python", default="python3", help="Existing course Python interpreter.")
    parser.add_argument("--remote-git", default="git", help="Existing remote Git name or absolute path.")
    parser.add_argument("--remote-repo", required=True, help="Remote personal checkout. Use an absolute path.")
    for name in ("model-dir", "train-zip", "course-approval", "template", "validation"):
        parser.add_argument(f"--{name}", required=True, help="Private absolute path on the remote host.")
    parser.add_argument("--timeout", type=int, default=120, help="Overall SSH and read-only inventory timeout in seconds.")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.host):
        parser.error("--host must be a configured OpenSSH alias")
    if any(not value or value.startswith("-") for value in (args.remote_python, args.remote_git)) or args.timeout < 11:
        parser.error("use interpreter and Git paths or names, and --timeout of at least 11 seconds")
    for field in ("remote_repo", "model_dir", "train_zip", "course_approval", "template", "validation"):
        if not getattr(args, field).startswith("/"):
            parser.error(f"--{field.replace('_', '-')} must be an absolute remote path")

    repo = str(Path(__file__).resolve().parents[1])
    branch = command(["git", "-C", repo, "rev-parse", "--abbrev-ref", "HEAD"])
    commit = command(["git", "-C", repo, "rev-parse", "HEAD"])
    local = {"git": {"branch": branch.get("stdout") or None, "commit": commit.get("stdout") or None}}
    if commit["status"] != "OK":
        local["git"]["action"] = "Run the helper from a Git checkout with Git on PATH."

    ssh = shutil.which(args.ssh_client or "ssh")
    if ssh is None:
        local["ssh"] = {"status": "SSH_NOT_FOUND", "action": "Install or select your existing OpenSSH client."}
        remote = {"status": "NOT_ATTEMPTED"}
    else:
        # OpenSSH prints its version on stderr; do not capture authentication stderr in the report.
        try:
            version = subprocess.run([ssh, "-V"], text=True, errors="replace", capture_output=True, timeout=10)
            client_version = (version.stderr or version.stdout).strip() if version.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            client_version = None
        local["ssh"] = {"executable": ssh, "version": client_version, "agent": ssh_agent(ssh)}
        source = Path(__file__).with_name("inspect_runtime.py").read_text(encoding="utf-8")
        remote = check_remote(args, ssh, source)

    print(json.dumps({"scope": "PRIVATE_READ_ONLY_ENVIRONMENT_CHECK", "local": local, "remote": remote}, indent=2))
    return int(commit["status"] != "OK" or remote["status"] != "CHECKED" or bool(remote.get("problems")))


if __name__ == "__main__":
    raise SystemExit(main())
