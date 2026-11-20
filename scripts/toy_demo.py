#!/usr/bin/env python3
"""Run the audit and offline evaluator using temporary synthetic fixtures only."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def tool_output(*args):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1"}
    run = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env,
                         check=True, capture_output=True, encoding="utf-8")
    return json.loads(run.stdout)


def main():
    with tempfile.TemporaryDirectory(prefix="sta324 toy ") as temporary:
        root = Path(temporary)
        archive = root / "training.zip"
        with ZipFile(archive, "w") as bundle:
            bundle.writestr("fixture.txt", "Synthetic archive used only to test CRC.")
        validation = root / "validation.jsonl"
        write_jsonl(validation, [
            {"question": "What is half of one?", "answer": "0.5", "perturbation_type": "toy", "split": "valid"},
            {"question": "What is two plus two?", "answer": "4", "perturbation_type": "toy", "split": "valid"},
            {"question": "Explain an open-ended idea.", "answer": "None", "perturbation_type": "toy", "split": "valid"},
        ])
        predictions = root / "predictions.jsonl"
        write_jsonl(predictions, [
            {"row": 0, "completion": r"\boxed{\frac{1}{2}}"},
            {"row": 1, "completion": r"\boxed{5}"},
            {"row": 2, "completion": "An open-ended response."},
        ])
        model = root / "synthetic model directory"
        model.mkdir()
        (model / "config.json").write_text("{}", encoding="utf-8")
        (model / "chat_template.jinja").write_text("placeholder", encoding="utf-8")
        (model / "fixture.safetensors").write_bytes(b"not a model; file presence fixture only")
        audit = tool_output(ROOT / "scripts" / "audit_assets.py", "--train-zip", archive,
                            "--validation", validation, "--model", model, "--full-crc", "--toy")
        score = tool_output("-m", "sta324.benchmark", "score", "--toy", "--validation", validation,
                            "--predictions", predictions)
        print(json.dumps({"status": "TOY / NOT OFFICIAL", "asset_audit": audit, "synthetic_scoring": score}, indent=2))


if __name__ == "__main__":
    main()
