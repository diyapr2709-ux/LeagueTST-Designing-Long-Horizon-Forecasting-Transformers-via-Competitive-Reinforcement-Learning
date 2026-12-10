#!/bin/bash
# Runs inside an attempt-4 8B job from the sparse checkout (attempt4.sbatch; never zrun's job layout): unpacks the one
# packed vLLM environment to node-local /tmp, runs the pre-flight (kill date, checkout and clean tree, forbidden paths
# in arguments and environment, symlinks, the group quota, the weights file by file and against the published list),
# then one Python script of the repo under the audit hook. Hugging Face reads the read-only cache only.
#
#   bash scripts/rl4_launch/zaratan_job.sh scripts/rl4_launch/train.py grpo --arm grpo_v3 ... --resume
set -euo pipefail
: "${KILL_DATE:?set KILL_DATE=YYYY-MM-DD}"
MODEL_KEY=${MODEL_KEY:-qwen3-8b}
LEAGUETST=${LEAGUETST:-/scratch/zt1/project/msai635/user/diyapr/leaguetst}
RL4=$LEAGUETST/rl4
: "${GROUP_FREE_GB:?set GROUP_FREE_GB, the msai635 group quota free at submission}"
: "${WORST_WRITES_GB:?set WORST_WRITES_GB, the worst-case writes of the job}"
PACK=$RL4/env/venv-vllm.tar
if [ ! -f "$PACK" ]; then echo "no packed vLLM environment at $PACK (scripts/rl4_launch/zaratan_stage.sh env)" >&2; exit 4; fi
ENVDIR=${TMPDIR:-/tmp}/rl4env-${SLURM_JOB_ID:-local}
mkdir -p "$ENVDIR" && tar -xf "$PACK" -C "$ENVDIR"
trap 'rm -rf "$ENVDIR"' EXIT
PY=$ENVDIR/venv-vllm/bin/python
export HF_HUB_CACHE=$LEAGUETST/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LEAGUETST_VENUE="zaratan:${ZRUN_DEVICE_LABEL:-unknown}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# W6: every Python process of the job, vLLM workers included, runs under the audit hook (firewall_site/sitecustomize).
# zrun's shipped code copies ($LEAGUETST/code/<branch>-<sha>/) hold results/ledger.jsonl: a forbidden root too (N2).
export LEAGUETST_FIREWALL_ROOTS="$LEAGUETST/data:$LEAGUETST/runs:$LEAGUETST/code:$PWD/results${LEAGUETST_LATER_ROOTS:+:$LEAGUETST_LATER_ROOTS}"
export LEAGUETST_ENV_PACK=$PACK
export LEAGUETST_FIREWALL_LOG="$RL4/attempt4/firewall.log"
export PYTHONPATH="$PWD/leaguetst/rl4/llm/firewall_site:$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$PY" -m leaguetst.rl4.llm.preflight job --kill-date "$KILL_DATE" --hf-cache "$HF_HUB_CACHE" --model "$MODEL_KEY" \
    --group-free-gb "$GROUP_FREE_GB" --worst-writes-gb "$WORST_WRITES_GB" -- "$@"
"$PY" "$@"
