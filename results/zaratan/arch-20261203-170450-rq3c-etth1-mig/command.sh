# zrun job command, run by bash from the task's work copy
H=(96 192 336 720); S=(2021,2022,2023,2024,2025 2026,2027,2028,2029,2030); python scripts/rq3_control_run.py --item RQ3C --arms-file configs/rq3_control_etth1.json --horizons ${H[$((ZRUN_TASK % 4))]} --seeds ${S[$((ZRUN_TASK / 4))]} --device cuda
