#!/bin/bash
# Attempt-4 jobs on Zaratan through ~/leaguetst_zaratan/zrun (owner's decision, 8 Dec 2026: Nexus dropped; the 8B SFT,
# training, gates and deployment run on Zaratan GPUs of any type zrun offers, inside the LeagueTST SU cap and the cut
# ladder). zrun ships the worktree's committed HEAD on msai635-class only and enforces its own caps; this template adds
# attempt 4's kill date and SU booking cap (a usage ledger on the Mac, preflight.py reserve) and refuses only what the
# registration still forbids: a GPU type zrun does not offer, the continuity model, and any test-side path. It prints
# zrun's dry run unless SUBMIT=1. Exactly one of TASK_FILE (a committed task file) or COMMAND (one job line; the 8B
# stages come from scripts/rl4_launch/zaratan_8b.py).
#
#   KILL_DATE=2027-02-26 VENUE_CAP_SU=<cap> WORKTREE=<worktree> GPU=a100 TIME=06:00:00 TASKS=1 COMMAND='...' \
#   NAME=attempt4-train bash scripts/rl4_launch/zaratan.sh
set -euo pipefail
: "${KILL_DATE:?set KILL_DATE=YYYY-MM-DD}"
: "${VENUE_CAP_SU:?set VENUE_CAP_SU, the Zaratan SU booking cap of attempt 4}"
: "${WORKTREE:?set WORKTREE to the worktree whose committed HEAD zrun ships}"
: "${TASKS:?set TASKS to the number of array tasks}"
: "${TIME:?set TIME to the per-task limit HH:MM:SS}"
ZRUN=${ZRUN:-$HOME/leaguetst_zaratan/zrun}
USAGE=${USAGE:-$HOME/leaguetst_zaratan/attempt4_usage.jsonl}
GPU=${GPU:-mig}
ENV_NAME=${ENV_NAME:-base}
NAME=${NAME:-attempt4}

case "$GPU" in
    mig) RATE=7;;
    a100) RATE=48;;
    h100) RATE=144;;
    *) echo "refused: zrun offers --gpu mig, a100 or h100, not $GPU" >&2; exit 2;;
esac
if [ -n "${TASK_FILE:-}" ] && [ -n "${COMMAND:-}" ]; then echo "refused: give TASK_FILE or COMMAND, not both" >&2; exit 2; fi
if [ -z "${TASK_FILE:-}" ] && [ -z "${COMMAND:-}" ]; then echo "refused: give TASK_FILE or COMMAND" >&2; exit 2; fi
for value in "${TASK_FILE:-}" "${COMMAND:-}"; do
    case "$value" in
        *qwen2.5-1.5b*|*Qwen2.5-1.5B*)
            echo "refused: the continuity model is not a registered base" >&2; exit 2;;
        *results/final*|*results/revalidation*|*eval_test*|*msml612*|*download_data*|*make_trainval*)
            echo "refused: test-side path or account in the job ($value)" >&2; exit 2;;
    esac
done

WORST=$(echo "$TIME" | awk -F: -v tasks="$TASKS" -v rate="$RATE" \
    '{ printf "%.2f", tasks * ($1 + $2 / 60 + $3 / 3600) * rate }')
CMD=("$ZRUN" submit --agent rl --worktree "$WORKTREE" --gpu "$GPU" --env "$ENV_NAME" --time "$TIME" --name "$NAME")
if [ "$TASKS" -gt 1 ]; then CMD+=(--array "$TASKS"); fi
if [ -n "${TASK_FILE:-}" ]; then TAIL=(--task-file "$TASK_FILE"); else TAIL=(-- "$COMMAND"); fi
if [ "${SUBMIT:-0}" != "1" ]; then
    echo "dry run (worst case $WORST SU at $RATE SU per GPU-hour of the $VENUE_CAP_SU SU cap; SUBMIT=1 to submit):"
    "${CMD[@]}" --dry-run "${TAIL[@]}"
    exit 0
fi
(cd "$WORKTREE" && python3 -m leaguetst.rl4.llm.preflight reserve --kill-date "$KILL_DATE" --cap "$VENUE_CAP_SU" \
    --unit su --usage-ledger "$USAGE" --job "$NAME-$(date +%Y%m%d-%H%M%S)" --worst "$WORST")
"${CMD[@]}" "${TAIL[@]}"
echo "after the job ends: settle the measured SU (zrun su) with preflight.py settle --unit su on $USAGE"
