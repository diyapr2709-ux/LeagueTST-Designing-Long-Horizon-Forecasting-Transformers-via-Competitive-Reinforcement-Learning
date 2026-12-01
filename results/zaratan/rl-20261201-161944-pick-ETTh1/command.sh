# zrun job command, run by bash from the task's work copy
P=$((ZRUN_TASK / 2)); SEED=$((4001 + ZRUN_TASK % 2)); python scripts/run_local.py --item PICK_E4B --dataset ETTh1 --horizon 336 --seed $SEED --device cuda --ids-file results/e4b/picks/parts/ETTh1_T336_b1_part$P.txt
