#!/bin/bash
# Template: attempt-4 work on Zaratan goes through ~/leaguetst_zaratan/zrun and is limited to MIG 1g.5gb jobs
# that train forecasters (picks at fresh seeds, new tables). Never H100, never an A100 for the LLM, never the 8B
# or any LLM training (critic item 2; owner's venue decision, 5 Dec 2026: the LLM runs on Nexus). zrun ships
# committed HEAD plus data/trainval/ and enforces its own SU caps; this template adds attempt 4's calendar kill
# date and its own SU cap, kept in a usage ledger on the Mac (preflight.py reserve). It prints zrun's dry run
# unless SUBMIT=1.
#
#   KILL_DATE=2026-12-31 VENUE_CAP_SU=<cap> WORKTREE=<worktree> TASK_FILE=<committed task file> TASKS=<n> \
#   TIME=01:00:00 bash scripts/rl4_launch/zaratan_mig.sh
set -euo pipefail
: "${KILL_DATE:?set KILL_DATE=YYYY-MM-DD}"
: "${VENUE_CAP_SU:?set VENUE_CAP_SU, the Zaratan SU cap of attempt 4}"
: "${WORKTREE:?set WORKTREE to the worktree whose committed HEAD zrun ships}"
: "${TASK_FILE:?set TASK_FILE to a committed task file}"
: "${TASKS:?set TASKS to the number of array tasks}"
: "${TIME:?set TIME to the per-task limit HH:MM:SS}"
ZRUN=${ZRUN:-$HOME/leaguetst_zaratan/zrun}
USAGE=${USAGE:-$HOME/leaguetst_zaratan/attempt4_usage.jsonl}
SU_PER_SLICE_HOUR=7

for value in "$TASK_FILE" "${GPU:-mig}" "${COMMAND:-}"; do
    case "$value" in
        *h100*|*H100*|*a100*|*A100*|*qwen*|*Qwen*|*vllm*|*8b*|*8B*|*grpo*|*sft*)
            echo "refused: Zaratan runs only MIG pick and table jobs for attempt 4 ($value)" >&2; exit 2;;
    esac
done
if [ "${GPU:-mig}" != "mig" ]; then echo "refused: --gpu must be mig on Zaratan" >&2; exit 2; fi

WORST=$(echo "$TIME" | awk -F: -v tasks="$TASKS" -v rate="$SU_PER_SLICE_HOUR" \
    '{ printf "%.2f", tasks * ($1 + $2 / 60 + $3 / 3600) * rate }')
CMD=("$ZRUN" submit --agent rl --worktree "$WORKTREE" --gpu mig --time "$TIME" --task-file "$TASK_FILE"
     --name attempt4-mig)
if [ "${SUBMIT:-0}" != "1" ]; then
    echo "dry run (worst case $WORST SU of the $VENUE_CAP_SU SU cap; SUBMIT=1 to submit):"
    "${CMD[@]}" --dry-run
    exit 0
fi
(cd "$WORKTREE" && python3 -m leaguetst.rl4.llm.preflight reserve --kill-date "$KILL_DATE" --cap "$VENUE_CAP_SU" \
    --unit su --usage-ledger "$USAGE" --job "attempt4-mig-$(date +%Y%m%d-%H%M%S)" --worst "$WORST")
"${CMD[@]}"
echo "after the job ends: settle the measured SU (zrun su) with preflight.py settle --unit su on $USAGE"
