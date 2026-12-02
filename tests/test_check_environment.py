import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]

from audit_assets import audit_zip
from check_environment import check_remote, remote_failure, ssh_agent
from inspect_runtime import REPORT_PREFIX, course_archive
from sta324.sft import _approval


def remote_args():
    return SimpleNamespace(host="campus-example", remote_python="/opt/env with spaces/bin/python3",
                           remote_repo="/work/example's repo", remote_git="/opt/git/bin/git", model_dir="/course/base", train_zip="/course/train.zip",
                           course_approval="/work/approval.json", template="/course/template.jinja",
                           validation="/course/validation.jsonl", timeout=60)


class RemoteEnvironmentCheckTests(unittest.TestCase):
    def test_batchmode_uses_verified_hosts_and_literal_remote_arguments(self):
        receipt = {"hostname": "campus-example", "problems": []}
        process = subprocess.CompletedProcess([], 0, stdout="login banner\n" + REPORT_PREFIX + json.dumps(receipt), stderr="")
        args = remote_args()
        with patch("check_environment.subprocess.run", return_value=process) as run:
            report = check_remote(args, "ssh", "print('source')")
        self.assertEqual(report, {**receipt, "status": "CHECKED", "batch_mode_authenticated": True})
        command = run.call_args.args[0]
        for option in ("BatchMode=yes", "StrictHostKeyChecking=yes", "UpdateHostKeys=no", "-T"):
            self.assertIn(option, command)
        remote = shlex.split(command[-1])
        self.assertEqual(remote[0], args.remote_python)
        self.assertIn(args.remote_repo, remote)
        self.assertEqual(remote[remote.index("--git") + 1], args.remote_git)
        self.assertEqual(run.call_args.kwargs["input"], "print('source')")

    def test_failure_messages_distinguish_network_keys_and_authentication(self):
        for stderr, expected in (
            ("ssh: could not resolve hostname", "NETWORK_FAILED"),
            ("Connection timed out", "NETWORK_FAILED"),
            ("Host key verification failed.", "HOST_KEY_UNVERIFIED"),
            ("private-user@internal.example: Permission denied (publickey).", "AUTHENTICATION_FAILED"),
            ("unexpected SSH transport error", "SSH_TRANSPORT_FAILED"),
        ):
            with self.subTest(stderr=stderr):
                self.assertEqual(remote_failure(stderr), expected)

    def test_ssh_failure_does_not_publish_raw_stderr(self):
        process = subprocess.CompletedProcess([], 255, stdout="", stderr="private-user: Permission denied (publickey)")
        with patch("check_environment.subprocess.run", return_value=process):
            report = check_remote(remote_args(), "ssh", "")
        self.assertEqual(report["status"], "AUTHENTICATION_FAILED")
        self.assertNotIn("private-user", json.dumps(report))

    def test_remote_missing_interpreter_is_not_authentication_failure(self):
        process = subprocess.CompletedProcess([], 127, stdout="", stderr="python: not found")
        with patch("check_environment.subprocess.run", return_value=process):
            report = check_remote(remote_args(), "ssh", "")
        self.assertEqual(report["status"], "REMOTE_PYTHON_FAILED")

    def test_agent_reports_key_count_without_fingerprints(self):
        with (patch("check_environment.shutil.which", return_value="ssh-add"),
              patch("check_environment.command", return_value={"status": "OK", "stdout": "one key\nanother key"})):
            self.assertEqual(ssh_agent("ssh"), {"status": "KEYS_LOADED", "key_count": 2})

    def test_archive_uses_existing_approval_and_rejects_mismatched_hash(self):
        with TemporaryDirectory() as work:
            archive = Path(work) / "toy.zip"
            approval = Path(work) / "toy-approval.json"
            with ZipFile(archive, "w") as bundle:
                bundle.writestr("train.jsonl", '{"text": "synthetic check fixture"}\n')
            record = {"status": "COURSE_SOURCE_VERIFIED", "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                      "course_reference": "synthetic test only", "records_member": "train.jsonl",
                      "records_count": 100_000, "records_sha256": "1" * 64}
            approval.write_text(json.dumps(record), encoding="utf-8")
            self.assertEqual(course_archive(archive, approval, audit_zip, _approval)["status"], "CERTIFIED_ARCHIVE_MATCH")
            record["archive_sha256"] = "0" * 64
            approval.write_text(json.dumps(record), encoding="utf-8")
            self.assertEqual(course_archive(archive, approval, audit_zip, _approval)["status"], "ARCHIVE_HASH_MISMATCH")


if __name__ == "__main__":
    unittest.main()
