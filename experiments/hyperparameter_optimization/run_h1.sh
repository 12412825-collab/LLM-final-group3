#!/usr/bin/env bash
set -euo pipefail
umask 077

mode=${1:?config, start or locked}
shift
arm=${1:?low, control or high}; shift
run=${1:?H1 arm run directory}; shift
inputs=${1:?verified snapshot directory}; shift
code=${1:?adapted campaign code directory}; shift
python=${1:?Mao venv Python}; shift
cost=${1:?existing cost wrapper}; shift
ready=${1:?Mao B-ready directory}; shift
adapter=${1:?frozen reward adapter directory}; shift
scorer=${1:?frozen course scorer}; shift
parent=${1:?SFT-238 model directory}; shift
job=${1:?unique cost job ID}; shift
[[ $# == 0 && "$arm" =~ ^(low|control|high)$ && "$job" =~ ^train-[a-z0-9-]+$ ]]

args=(--arm "$arm" --release-dir "$inputs/rl-release-verified"
    --release-sha256 b2058cba807c8972a2132d2a3827e192f3b9c05735f5a364e168d2c5fc78d875
    --parent-model "$parent" --run-dir "$run/native"
    --resume-from "$inputs/global_step_16" --through 32)

export MAO_V4_COURSE_SCORER="$scorer"
export PYTHONPATH="$ready/native-overlay:$ready/cpu-bundle-v1:$code:$adapter"
export PATH="$(dirname "$python"):$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 VLLM_NO_USAGE_STATS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_USE_FLASHINFER_SAMPLER=0
export XDG_CACHE_HOME="$run/cache" HF_HOME="$run/cache/hf"
export TRITON_CACHE_DIR="$run/cache/triton" TORCHINDUCTOR_CACHE_DIR="$run/cache/inductor"

case "$mode" in
    config)
        export CUDA_VISIBLE_DEVICES=
        exec "$python" -Bu "$code/native_campaign.py" "${args[@]}" --config-only
        ;;
    start)
        exec python3 -Bu "$cost" "$job" bash "$0" locked "$arm" "$run" "$inputs" \
            "$code" "$python" "$cost" "$ready" "$adapter" "$scorer" "$parent" "$job"
        ;;
    locked)
        uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
        [[ "${CUDA_VISIBLE_DEVICES:-}" == "$uuid" ]]
        ordinal=$(nvidia-smi --id="$uuid" --query-gpu=index --format=csv,noheader)
        [[ "$ordinal" =~ ^[0-9]+$ ]]
        export CUDA_VISIBLE_DEVICES="$ordinal"
        export RAY_TMPDIR
        RAY_TMPDIR=$(mktemp -d /tmp/sta324-h1-ray.XXXXXXXX)
        exec "$python" -Bu "$code/native_campaign.py" "${args[@]}"
        ;;
    *) exit 2 ;;
esac
