#!/bin/bash -l
# Template (do not submit until the owner approves): five trained policies of one arm, p0..p4, one per array
# task, at most four GPUs at once. Policy i starts from SFT student i (submit after nexus_sft.sbatch, with
# --dependency=afterok:<sft job>). ARM is one of artifacts.TRAINED_ARMS: grpo_v3, league_v3 (the league arm,
# owner's decision 5 Dec 2026), uniform_v3 (its uniform-rival control) or shuffled_v3 (the shuffled-reward arm;
# three policies, --array=0-2). Each runs its preset in leaguetst.rl4.objective (artifacts.ARM_PRESETS).
# CORE defaults to leaguetst.rl4.core:make_core (Tier B surrogates until the Tier A and C pools are built).
#   sbatch --export=ALL,KILL_DATE=...,VENUE_CAP_GPU_HOURS=...,COMMIT=<sha>,ARM=grpo_v3 \
#       scripts/rl4_launch/nexus_train.sbatch
# Same-seed rerun (GPU nondeterminism check): add RERUN_TAG=rerun1 and --array=<i> to rerun policy i with the
# same seed into p<i>_rerun1/, then the job writes p<i>/compare_rerun1.json (validation and return spread,
# identical adapter digests or not).
# A policy runs as a chain of jobs (A42.6): every job passes --resume, so it continues from the state saved after
# the last finished update; with CHAIN_LEFT=<n> each job first queues its successor for the same array index
# (afterany, so a time-limit kill starts the next job), and a finished or failed policy exits at once. An update
# started three times without finishing marks the policy failed.
#SBATCH --job-name=rl4-train
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-4%4
#SBATCH --output=/fs/nexus-scratch/diyapr/leaguetst/rl4/logs/%x-%A_%a.out
GPUS=1
JOB_HOURS=72
GPU_TYPE=rtxa6000
MODEL=${MODEL:-qwen3-8b}
UPDATES=${UPDATES:-150}
CORE=${CORE:-leaguetst.rl4.core:make_core}
CORE_KWARGS=${CORE_KWARGS:-"{}"}
: "${ARM:?set ARM to grpo_v3, league_v3, uniform_v3 or shuffled_v3}"
set -euo pipefail
: "${COMMIT:?set COMMIT}"
# Slurm runs a spooled copy of this file, so the shared setup is read from the checkout of COMMIT.
source "/fs/nexus-scratch/diyapr/leaguetst/rl4/code/$COMMIT/scripts/rl4_launch/nexus_common.sh"

CHAIN_LEFT=${CHAIN_LEFT:-0}
if [ "$CHAIN_LEFT" -gt 0 ]; then
    sbatch --array="$SLURM_ARRAY_TASK_ID" --dependency="afterany:${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" \
        --export="ALL,CHAIN_LEFT=$((CHAIN_LEFT - 1))" "$CODE/scripts/rl4_launch/nexus_train.sbatch"
fi
EXTRA=(--resume)
if [ -n "${RERUN_TAG:-}" ]; then EXTRA+=(--rerun-tag "$RERUN_TAG"); fi
python scripts/rl4_launch/train.py grpo --arm "$ARM" --policy-index "$SLURM_ARRAY_TASK_ID" --model "$MODEL" \
    --backend vllm --core "$CORE" --core-kwargs "$CORE_KWARGS" --root "$OUT" --updates "$UPDATES" \
    --seed "$SLURM_ARRAY_TASK_ID" "${EXTRA[@]}"
if [ -n "${RERUN_TAG:-}" ]; then
    python scripts/rl4_launch/train.py compare --root "$OUT" --arm "$ARM" --policy-index "$SLURM_ARRAY_TASK_ID" \
        --tag "$RERUN_TAG"
fi
