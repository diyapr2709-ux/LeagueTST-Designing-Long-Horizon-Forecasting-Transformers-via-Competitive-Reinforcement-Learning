#!/bin/bash -l
# Template (do not submit until the owner approves): the five SFT students s0..s4, one per array task, at most
# four GPUs at once (the Nexus per-user limit). Student i is the warm start of policy i in both trained arms.
#   sbatch --export=ALL,KILL_DATE=...,VENUE_CAP_GPU_HOURS=...,COMMIT=<sha>,ROWS=<teacher rows JSONL on scratch> \
#       scripts/rl4_launch/nexus_sft.sbatch
#SBATCH --job-name=rl4-sft
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-4%4
#SBATCH --output=/fs/nexus-scratch/diyapr/leaguetst/rl4/logs/%x-%A_%a.out
GPUS=1
JOB_HOURS=8
GPU_TYPE=rtxa6000
MODEL=${MODEL:-qwen3-8b}
: "${ROWS:?set ROWS to the teacher rows JSONL}"
set -euo pipefail
: "${COMMIT:?set COMMIT}"
# Slurm runs a spooled copy of this file, so the shared setup is read from the checkout of COMMIT.
source "/fs/nexus-scratch/diyapr/leaguetst/rl4/code/$COMMIT/scripts/rl4_launch/nexus_common.sh"

python scripts/rl4_launch/train.py sft --student "$SLURM_ARRAY_TASK_ID" --model "$MODEL" --rows "$ROWS" \
    --root "$OUT" --seed "$SLURM_ARRAY_TASK_ID"
