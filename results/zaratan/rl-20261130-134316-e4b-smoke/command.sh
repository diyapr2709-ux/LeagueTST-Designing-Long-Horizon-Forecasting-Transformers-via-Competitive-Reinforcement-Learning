# zrun job command, run by bash from the task's work copy
T=$([ "$ZRUN_TASK" = 0 ] && echo ILI || echo ETTh1); python scripts/e4b_run.py smoke --target $T --backend zaratan --per-gpu 2 --adapters "${TMPDIR:-/tmp}/e4b_adapters_$ZRUN_TASK"
