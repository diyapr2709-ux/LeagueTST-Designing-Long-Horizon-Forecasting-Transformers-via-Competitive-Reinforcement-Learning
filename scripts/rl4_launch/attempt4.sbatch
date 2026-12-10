#!/bin/bash
# Attempt 4's 8B job template on Zaratan (A42.7): runs from the read-only sparse checkout of $COMMIT made by
# prepare_checkout.sh, never through zrun's job layout. zaratan_8b.py submits it with the card's --gres, --time,
# --cpus-per-task and --mem after booking the worst case in zrun's registry (zrun book), and passes STAGE (the repo
# script and its arguments), KILL_DATE, COMMIT and the quota inputs in the environment.
#SBATCH --account=msai635-class
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
: "${COMMIT:?set COMMIT}"
: "${STAGE:?set STAGE to the repo script and its arguments}"
LEAGUETST=${LEAGUETST:-/scratch/zt1/project/msai635/user/diyapr/leaguetst}
cd "$LEAGUETST/rl4/code/$COMMIT"
export LEAGUETST_GIT_HASH=$COMMIT
read -r -a ARGS <<< "$STAGE"
exec bash scripts/rl4_launch/zaratan_job.sh "${ARGS[@]}"
