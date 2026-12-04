"""Materialize the deployed low-LR control from its exact parent trainer and two-hunk patch."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


ORIGINAL = "02d48db65152c383ec35f2c69500b319bfe461a64c53bfd2ea8b58c2401581d5"
LOW = "15410ae9dc53f2755cfe951f30405578553285642c24a5233195582a5c6bb749"
MODULES = ("recovery_train.py", "precision_master.py", "reward_recovery.py",
           "independent_terminal_oracle.py", "reward_verified.py", "reward_scoped.py")
SELECTOR = ("Only low-LR control from retained e14. Stop this LR line if the old37 retention gate fails. "
            "If it passes and earns nonzero mathematical gradient, allow the separately frozen 24 new multistep "
            "sources at the same LR. Nominate the last retention-passing checkpoint in this line, falling back "
            "to e14 if necessary. Only one fresh13 challenger. No further LR search.")


def materialize(base_plan, name, output):
    root = Path(__file__).resolve().parent
    base_bytes = base_plan.read_bytes()
    plan = json.loads(base_bytes)
    if not name.isidentifier() or plan.get("precision") != "master" or "learning_rate" in plan:
        raise ValueError("Expected a fresh identifier and the matched, original FP32-master plan")
    if set(plan["code"]) != set(MODULES) or plan["code"]["recovery_train.py"] != ORIGINAL:
        raise ValueError("Base plan does not bind the deployed starting code")
    data = {n: (root / n).read_bytes().replace(b"\r\n", b"\n") for n in MODULES}
    if any(sha256(data[n]).hexdigest() != plan["code"][n] for n in MODULES):
        raise ValueError("A source dependency differs from the frozen baseline plan")
    with TemporaryDirectory() as work:
        stage = Path(work)
        source = stage / "recovery_train.py"
        source.write_bytes(data["recovery_train.py"])
        env = os.environ.copy()
        env["GIT_CEILING_DIRECTORIES"] = str(stage.parent)
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--no-index", "--whitespace=nowarn", "-"], cwd=stage,
                       env=env, input=(root / "low_lr.patch").read_bytes().replace(b"\r\n", b"\n"), check=True)
        data["recovery_train.py"] = source.read_bytes()
    if sha256(data["recovery_train.py"]).hexdigest() != LOW:
        raise ValueError("Reconstructed trainer differs from the executed low-LR source")
    plan["code"]["recovery_train.py"] = LOW
    plan.update(name=name, selector=SELECTOR, learning_rate=2.5e-6)
    output.mkdir(mode=0o700, exist_ok=False)
    for n, content in data.items():
        with (output / n).open("xb") as handle:
            handle.write(content)
    line_ending = "\r\n" if b"\r\n" in base_bytes else "\n"
    with (output / "plan.json").open("x", encoding="utf-8", newline=line_ending) as handle:
        json.dump(plan, handle, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-plan", required=True, type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    materialize(args.base_plan, args.name, args.output)
