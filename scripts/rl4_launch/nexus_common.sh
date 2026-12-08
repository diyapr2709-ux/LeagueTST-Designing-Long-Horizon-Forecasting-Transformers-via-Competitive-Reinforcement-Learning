# Shared setup for the attempt-4 LLM jobs on UMIACS Nexus; sourced by the nexus_*.sbatch templates.
#
# Venue (owner's decision, 5 Dec 2026): partition tron, account nexus, QoS default, at most 4 GPUs per user,
# scratch /fs/nexus-scratch/diyapr (200 GB), RTX A6000 48 GB (8B) and A5000 24 GB (1.5B) cards, no conda,
# modules through a login shell. Nothing heavy runs on the submission node: the venv and model cache are built
# by nexus_env.sbatch on a compute node.
#
# Required at submission, no defaults (sbatch --export=ALL,KILL_DATE=...,VENUE_CAP_GPU_HOURS=...,COMMIT=...):
#   KILL_DATE            calendar kill date, YYYY-MM-DD; after it no job starts
#   VENUE_CAP_GPU_HOURS  attempt 4's Nexus cap in GPU-hours; every job reserves GPUS x JOB_HOURS against it
#   COMMIT               the 40-character commit the job runs (a sparse checkout from prepare_checkout.sh)
# Each template sets GPUS and JOB_HOURS to match its #SBATCH --gres and --time lines.

set -euo pipefail
: "${KILL_DATE:?set KILL_DATE=YYYY-MM-DD}"
: "${VENUE_CAP_GPU_HOURS:?set VENUE_CAP_GPU_HOURS}"
: "${COMMIT:?set COMMIT to the committed sha}"
: "${GPUS:?the template sets GPUS}"
: "${JOB_HOURS:?the template sets JOB_HOURS}"

SCRATCH=/fs/nexus-scratch/diyapr
RL4=$SCRATCH/leaguetst/rl4
CODE=$RL4/code/$COMMIT
OUT=$RL4/attempt4
VENV=$RL4/venv
USAGE=$RL4/usage.jsonl

if [ -n "${PYTHON_MODULE:-}" ]; then module load "$PYTHON_MODULE"; fi
export HF_HOME=$RL4/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LEAGUETST_GIT_HASH=$COMMIT
export LEAGUETST_VENUE="nexus:${SLURM_JOB_PARTITION:-tron}:${GPU_TYPE:-gpu}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
JOB_KEY="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${SLURM_ARRAY_TASK_ID:-0}"

source "$VENV/bin/activate"
cd "$CODE"
if [ "$(git rev-parse HEAD)" != "$COMMIT" ]; then echo "checkout is not at $COMMIT" >&2; exit 3; fi
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then echo "checkout has local changes" >&2; exit 3; fi

WORST=$(python -c "print($GPUS * $JOB_HOURS)")
python -m leaguetst.rl4.llm.preflight check --root "$CODE" --kill-date "$KILL_DATE" --cap "$VENUE_CAP_GPU_HOURS" \
    --unit gpu_hours --usage-ledger "$USAGE" --job "$JOB_KEY" --worst "$WORST"
START_SECONDS=$SECONDS
settle_usage() {
    python -m leaguetst.rl4.llm.preflight settle --usage-ledger "$USAGE" --job "$JOB_KEY" --unit gpu_hours \
        --used "$(python -c "print($GPUS * ($SECONDS - $START_SECONDS) / 3600)")"
}
trap settle_usage EXIT
