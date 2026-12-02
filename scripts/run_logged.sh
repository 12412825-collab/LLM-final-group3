#!/usr/bin/env bash
# Start an explicitly selected job and keep its control files after SSH exits.
set -euo pipefail

if [[ $# -lt 2 ]]; then
    printf 'Usage: %s NEW_JOB_DIR COMMAND [ARG ...]\n' "$0" >&2
    exit 2
fi

command -v nohup >/dev/null
state=$(realpath -m -- "$1")
shift
umask 077
mkdir -- "$state"
log="$state/run.log"

nohup bash -c '
    state=$1
    shift
    date -u +%FT%TZ > "$state/started_at_utc"
    "$@"
    result=$?
    printf "%s\n" "$result" > "$state/exit_code.tmp"
    mv -- "$state/exit_code.tmp" "$state/exit_code"
    exit "$result"
' bash "$state" "$@" </dev/null >"$log" 2>&1 &
pid=$!
printf '%s\n' "$pid" > "$state/pid"
printf 'RUN_ID=%s\nPID=%s\nLOG=%s\nEXIT_CODE_FILE=%s\n' \
    "$(basename -- "$state")" "$pid" "$log" "$state/exit_code"
