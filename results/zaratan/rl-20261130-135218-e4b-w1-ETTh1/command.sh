# zrun job command, run by bash from the task's work copy
S=$((2*ZRUN_TASK)); E=$((S+1)); python scripts/e4b_run.py run --target ETTh1 --seeds $S-$E --arms league2,league_e4,none2,norelabel2 --prompted --backend zaratan --per-gpu 2 --adapters "$ZRUN_OUT/adapters"
