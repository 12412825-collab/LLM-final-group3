#!/usr/bin/env bash
# Run the existing Mao V4 development sampler in a private H-line output directory.
set -euo pipefail
umask 077

if [[ ${1:-} == locked ]]; then
    shift
    uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
    [[ ${CUDA_VISIBLE_DEVICES:-} == "$uuid" ]]
    ordinal=$(nvidia-smi --id="$uuid" --query-gpu=index --format=csv,noheader)
    [[ "$ordinal" =~ ^[0-9]+$ ]]
    export CUDA_VISIBLE_DEVICES="$ordinal" CUDA_DEVICE_ORDER=PCI_BUS_ID
    exec "$@"
fi

if [[ $# != 10 ]]; then
    printf 'Usage: %s RUN LABEL STEP EXPORT SHA COST_WRAPPER VENV_PYTHON SAMPLER PROBE SCORER\n' "$0" >&2
    exit 2
fi

launcher=$(realpath -e -- "$0")
run=$(realpath -e -- "$1")
label=$2
step=$3
model=$(realpath -e -- "$4")
digest=$5
cost=$(realpath -e -- "$6")
evaluation_python=$(realpath -e -- "$(dirname -- "$7")")/$(basename -- "$7")
sampler=$(realpath -e -- "$8")
probe=$(realpath -e -- "$9")
scorer=$(realpath -e -- "${10}")
[[ "$label" =~ ^[a-zA-Z0-9][a-zA-Z0-9-]*$ && "$step" =~ ^[1-9][0-9]*$ && "$digest" =~ ^[0-9a-f]{64}$ ]]
[[ -x "$evaluation_python" ]]

output="$run/evaluation/$label"
[[ -f "$probe/contract.json" && -f "$probe/probe.private.jsonl" && ! -e "$output" ]]
mkdir -p "$run/evaluation"
export HF_HOME="$run/cache/hf" XDG_CACHE_HOME="$run/cache"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0

exec python3 -Bu "$cost" "panel-${run##*/}-$label" bash "$launcher" locked \
    "$evaluation_python" -Bu "$sampler" sample --probe "$probe" \
    --model "$model" --sha "$digest" --stage "$step" --scorer "$scorer" --output "$output"
