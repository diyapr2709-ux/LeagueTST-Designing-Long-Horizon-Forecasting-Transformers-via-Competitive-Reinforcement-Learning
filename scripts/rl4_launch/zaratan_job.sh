#!/bin/bash
# Runs inside a zrun job (the work copy is the current folder): the attempt-4 pre-flight, then one Python script of the
# repo under the vLLM environment. Refuses after KILL_DATE or when any file of the pinned 8B weights differs from its
# sha256 manifest; Hugging Face reads the read-only cache only (no download inside a job).
#
#   bash scripts/rl4_launch/zaratan_job.sh scripts/rl4_launch/train.py grpo --arm grpo_v3 ... --resume
set -euo pipefail
: "${KILL_DATE:?set KILL_DATE=YYYY-MM-DD}"
MODEL_KEY=${MODEL_KEY:-qwen3-8b}
LEAGUETST=${LEAGUETST:-/scratch/zt1/project/msai635/user/diyapr/leaguetst}
RL4=$LEAGUETST/rl4
PY=$RL4/env/venv-vllm/bin/python
if [ ! -x "$PY" ]; then echo "no vLLM environment at $PY (scripts/rl4_launch/zaratan_stage.sh env)" >&2; exit 4; fi
export HF_HUB_CACHE=$LEAGUETST/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LEAGUETST_VENUE="zaratan:${ZRUN_DEVICE_LABEL:-unknown}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# W6: every Python process of the job, vLLM workers included, runs under the audit hook (firewall_site/sitecustomize).
export LEAGUETST_FIREWALL_ROOTS="$LEAGUETST/data:$LEAGUETST/runs:$PWD/results${LEAGUETST_LATER_ROOTS:+:$LEAGUETST_LATER_ROOTS}"
export LEAGUETST_FIREWALL_LOG="$RL4/attempt4/firewall.log"
export PYTHONPATH="$PWD/leaguetst/rl4/llm/firewall_site:$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$PY" -m leaguetst.rl4.llm.preflight job --kill-date "$KILL_DATE" --hf-cache "$HF_HUB_CACHE" --model "$MODEL_KEY"
exec "$PY" "$@"
