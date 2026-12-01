#!/usr/bin/env bash
# Team entry point for the frozen D0 run on the course GPU.
set -euo pipefail

usage() {
    printf 'Usage: %s {prepare|profile|train}\n' "$0"
}

action=${1:-}
case "$action" in
    --help|-h) usage; exit 0 ;;
    prepare|profile|train) ;;
    *) usage >&2; exit 2 ;;
esac
test "$#" -eq 1 || { usage >&2; exit 2; }

repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd "$repo"
if [[ -f .sta324-d0.local.sh ]]; then
    source .sta324-d0.local.sh
fi

: "${STA324_D0_ROOT:?Set an approved private run root in .sta324-d0.local.sh}"
umask 077
root=$(realpath -m -- "$STA324_D0_ROOT")
if [[ "$root/" == "$repo/"* ]]; then
    printf 'Set STA324_D0_ROOT outside this Git checkout.\n' >&2
    exit 2
fi
mkdir -p -- "$root"
python=${STA324_PYTHON:-python3}
course="$repo/config/d0.course-source.json"
model_approval="$repo/config/d0.model-assets.json"
prepared="$root/prepared"
export PYTHONPATH="$repo/src" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1

if [[ "$action" == prepare && ! -d "$prepared" ]]; then
    : "${STA324_TRAIN_ZIP:?Set the path to the course-approved 100K ZIP}"
    "$python" -m sta324.d0_course --archive "$STA324_TRAIN_ZIP" --approval "$course" \
        --output "$prepared" --train-limit 3072 --dev-limit 48
fi

"$python" - "$prepared" "$course" <<'PY'
import json
from pathlib import Path
import sys
sys.path.insert(0, "scripts")
from sc_train import load_splits

prepared, approval = map(Path, sys.argv[1:])
_, manifest = load_splits(prepared, approval)
expected = json.loads(approval.read_text(encoding="utf-8"))["expected_d0_splits"]
if manifest["splits"] != expected:
    raise SystemExit("Prepared train/dev hashes or row counts differ from the frozen D0 split.")
print("Frozen D0 split verified (3072 train / 48 dev).")
PY
if [[ "$action" == prepare ]]; then
    exit 0
fi

: "${STA324_MODEL_DIR:?Set the course Base directory}"
: "${STA324_CHAT_TEMPLATE:?Set the course chat_template.jinja path}"
: "${STA324_GPU_INDEX:?Set the assigned and available GPU index}"
: "${STA324_RUN_OWNER:?Set the run owner label}"
# Check Git before training. The manifest records this checkout's commit.
git rev-parse --verify HEAD >/dev/null
mkdir -p -- "$root/runs" "$root/logs" "$root/jobs"
exec 9>"$root/.training.lock"
flock -n 9 || { printf 'A training task already uses this run root.\n' >&2; exit 1; }

# Resolve the assigned index to a UUID so CUDA and nvidia-smi address the same GPU.
if [[ ! "$STA324_GPU_INDEX" =~ ^[0-9]+$ ]]; then
    printf 'Set STA324_GPU_INDEX to one assigned GPU index.\n' >&2
    exit 2
fi
gpu=$(nvidia-smi -i "$STA324_GPU_INDEX" --query-gpu=uuid --format=csv,noheader)
if [[ "$gpu" != GPU-* || "$gpu" == *$'\n'* ]]; then
    printf 'The assigned index must resolve to one GPU.\n' >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES="$gpu" STA324_RUN_OWNER
"$python" - <<'PY'
import torch
if torch.cuda.device_count() != 1 or "RTX 5090" not in torch.cuda.get_device_name(0):
    raise SystemExit("Training requires one assigned course RTX 5090.")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("The assigned GPU does not support BF16.")
PY
apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n "$apps" ]]; then
    printf 'The assigned GPU has an active compute process. Check the team schedule.\n' >&2
    exit 1
fi

id="d0-$action-$(date -u +%Y%m%dT%H%M%SZ)-$$"
out="$root/runs/$id"
log="$root/logs/$id.log"
state="$root/jobs/$id"
mkdir -- "$state"
extra=()
if [[ "$action" == profile ]]; then
    extra=(--profile --base-dev)
fi
printf 'RUN_ID=%s\nCHECKPOINT=%s\nLOG=%s\nSTATE=%s\n' \
    "$id" "$out/Qwen3-0.6B-Base" "$log" "$state" | tee "$log"
"$python" scripts/sc_train.py train --experiment SC-L32-a --device cuda --precision bf16 \
    --config "$repo/config/d0.one-pass.json" --prepared "$prepared" \
    --course-approval "$course" --model-approval "$model_approval" \
    --model-dir "$STA324_MODEL_DIR" --template "$STA324_CHAT_TEMPLATE" \
    --output "$out" "${extra[@]}" >>"$log" 2>&1 &
pid=$!
printf '%s\n' "$pid" > "$state/pid"
if wait "$pid"; then
    rc=0
else
    rc=$?
fi
printf '%s\n' "$rc" > "$state/exit_code"
printf 'EXIT_CODE=%s\n' "$rc" | tee -a "$log"
exit "$rc"
