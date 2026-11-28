#!/bin/zsh
# AB3 addendum 5 (2026-11-28, exploratory): R0, R1, R2 on this Mac, one at a time, in that order.
# Status lines go to results/logs/repair_queue_status.txt; each job's output to results/logs/repair_<job>.log.
# A relaunch keeps finished policies and searches (llm_mps_repaired.py de-duplicates on (method, seed)).
cd "$(dirname "$0")/../.."
PY=.venv-llm/bin/python
STATUS=results/logs/repair_queue_status.txt
echo "QUEUE_START $(date -Iseconds) git $(git rev-parse --short=8 HEAD)" >> "$STATUS"
run() {
  local job=$1; shift
  echo "START $job $(date -Iseconds)" >> "$STATUS"
  if "$PY" scripts/ablations/llm_mps_repaired.py "$@" > "results/logs/repair_${job}.log" 2>&1; then
    echo "DONE $job rc=0 $(date -Iseconds)" >> "$STATUS"
  else
    echo "FAILED $job rc=$? $(date -Iseconds)" >> "$STATUS"
  fi
}
run R0 deploy-only --source ETTh1 --target ILI --policies 10 --level 30 --searches 3 --revin-on-deploy --item ABL_G_repair_mps
run R1 steps --source ETTh1 --target ILI --policies 10 --steps 30 --searches 3 --advantage centered --skip-tied --item ABL_G_repair_mps
run R2 steps --source ETTh1 --target ILI --policies 10 --steps 30 --searches 3 --advantage centered --skip-tied --kl forward --item ABL_G_repair_mps
echo "QUEUE_DONE $(date -Iseconds)" >> "$STATUS"
