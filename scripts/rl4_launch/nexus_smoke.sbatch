#!/bin/bash -l
# Template (do not submit until the owner approves): the smoke run that measures seconds per update and decode
# tokens per second at 8B (and 1.5B) before any cost is registered. Full-size updates (32 tables x 8 searches,
# k 8, budget 50) on the synthetic timing core; writes $OUT/smoke/<model>/smoke.json with the K-V3-1 checks.
#   sbatch --export=ALL,KILL_DATE=2026-12-31,VENUE_CAP_GPU_HOURS=<cap>,COMMIT=<sha>,MODEL=qwen3-8b \
#       scripts/rl4_launch/nexus_smoke.sbatch
# MODEL=qwen2.5-1.5b fits an A5000 (change --gres to gpu:rtxa5000:1 and GPU_TYPE). Host memory: vLLM's sleep
# level 1 parks the 16.4 GB of 8B weights in host RAM while the trainer runs; if the job dies of host OOM at
# 32 GB, record it (the smoke's purpose) and ask the owner about a QoS with more memory.
#SBATCH --job-name=rl4-smoke
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/fs/nexus-scratch/diyapr/leaguetst/rl4/logs/%x-%j.out
GPUS=1
JOB_HOURS=4
GPU_TYPE=rtxa6000
MODEL=${MODEL:-qwen3-8b}
ARM=${ARM:-grpo_v3}
set -euo pipefail
: "${COMMIT:?set COMMIT}"
# Slurm runs a spooled copy of this file, so the shared setup is read from the checkout of COMMIT.
source "/fs/nexus-scratch/diyapr/leaguetst/rl4/code/$COMMIT/scripts/rl4_launch/nexus_common.sh"

python scripts/rl4_launch/smoke.py --model "$MODEL" --backend vllm --arm "$ARM" --updates 3 --tables 32 --drawn 40 \
    --group 8 --k 8 --budget 50 --reasoning 96 --answer 192 --out "$OUT/smoke/${MODEL}_${ARM}"
