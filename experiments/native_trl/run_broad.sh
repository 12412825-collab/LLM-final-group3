#!/bin/bash
set -euo pipefail
umask 077

action=$1
root=$(cd "$2" && pwd)
code=$(cd "$(dirname "$0")" && pwd)
source "$root/inputs.sh"
export STA324_BASE HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PYTHONDONTWRITEBYTECODE=1

job_name() {
    printf '%s-%s%s' "$1" "$RUN_ID" "${2:+-$2}"
}

remaining_gpu() {
    python - "$MANAGER/cost-events.jsonl" "$RUN_ID" "$GPU_BUDGET" <<'PY'
import json, sys
from pathlib import Path

ledger, run, budget = sys.argv[1:]
jobs = Path(ledger).parent / "jobs"
spent = 0
for path in jobs.glob(f"*-{run}*"):
    if not any(path.name == f"{kind}-{run}" or path.name.startswith(f"{kind}-{run}-")
               for kind in ("train", "panel", "course", "preflight")):
        continue
    receipt = path / "receipt.json"
    if not receipt.is_file():
        raise SystemExit(f"Missing terminal receipt for {path.name}; reconcile the existing ledger")
    spent += json.loads(receipt.read_bytes())["charged_seconds"]
print(max(0, int(budget) - spent))
PY
}

verify_wall() {
    if (( $(date +%s) >= DEADLINE_EPOCH )); then
        echo 'Experiment wall-clock deadline reached' >&2
        exit 46
    fi
}

gpu() {
    local name=$1
    shift
    verify_wall
    local available
    available=$(remaining_gpu)
    if (( available <= 20 )); then
        echo 'Experiment GPU budget reached' >&2
        exit 46
    fi
    STA324_JOB_TIMEOUT=$(( available - 15 )) \
        timeout --foreground "$(( DEADLINE_EPOCH - $(date +%s) ))" bash "$root/scheduled.sh" "$name" "$@"
}

eval_args=(--measure "$PANEL_EVALUATOR" --run "$root")
course_job=$(job_name course "")
course_args=(--run "$root" --evaluator "$COURSE_EVALUATOR" --job "$course_job")

case "$action" in
    preflight)
        python -Bu "$code/public_eval.py" preflight "${course_args[@]}" --contract-only
        ;;
    arm)
        arm=$3
        case "$arm" in f0|f1) ;; *) exit 2 ;; esac
        test ! -e "$root/development-selection.json"
        config="$root/$arm.json"
        mkdir -p "$root/S-$arm"
        mapfile -t steps < <(python -c 'import json, sys; print(*json.load(open(sys.argv[1]))["milestones"], sep="\n")' "$config")
        for step in "${steps[@]}"; do
            args=(--release-dir "$root/data" --parent "$FULLB" --parent-sha "$FULLB_SHA"
                  --config "$config" --stage "$root/S-$arm" --step "$step")
            if [[ ! -f "$root/S-$arm/segment-$step/complete.json" ]]; then
                remaining=$(remaining_gpu)
                if (( remaining <= 370 )); then
                    echo 'Reserved remaining GPU time for the candidate evaluation' >&2
                    exit 46
                fi
                gpu "$(job_name train "$arm-$step")" timeout --foreground --kill-after=10 "$(( remaining - 350 ))" \
                    python -Bu "$code/train_broad.py" train "${args[@]}"
            fi
            if [[ ! -f "$root/S-$arm/export-$step/identity.json" ]]; then
                CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 python -Bu "$code/train_broad.py" export "${args[@]}"
            fi
            assessment="$root/assessments/$arm-$step.json"
            if [[ ! -f "$assessment" ]]; then
                remaining=$(remaining_gpu)
                if (( remaining <= 300 )); then
                    echo 'Reserved remaining GPU time for the candidate evaluation' >&2
                    exit 46
                fi
                gpu "$(job_name panel "$arm-$step")" timeout --foreground --kill-after=10 "$(( remaining - 285 ))" \
                    python -Bu "$code/selection.py" "${eval_args[@]}" evaluate "$arm" "$step"
                python -Bu "$code/selection.py" "${eval_args[@]}" assess "$arm" "$step"
            fi
            stop=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["stop"])' "$assessment")
            if [[ "$stop" == True ]]; then
                printf '%s\n' "stop-$step" > "$root/$arm.status"
                exit 0
            fi
        done
        printf '%s\n' complete > "$root/$arm.status"
        ;;
    course)
        python -Bu "$code/selection.py" "${eval_args[@]}" select
        test -f "$root/course-preselection.json" || exit 45
        python -Bu "$code/public_eval.py" preflight "${course_args[@]}"
        gpu "$course_job" python -Bu "$code/public_eval.py" run "${course_args[@]}"
        python -Bu "$code/public_eval.py" report "${course_args[@]}" --by-perturbation > "$root/course-public-breakdown.json"
        ;;
    *) exit 2 ;;
esac
