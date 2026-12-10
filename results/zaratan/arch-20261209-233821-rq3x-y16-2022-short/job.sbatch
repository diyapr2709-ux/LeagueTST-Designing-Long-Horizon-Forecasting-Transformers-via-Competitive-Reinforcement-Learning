#!/bin/bash
#SBATCH --account=msai635-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:45:00
#SBATCH --job-name=lt-arch-20261209-233821-rq3x-y16-2022-short
#SBATCH --output=/scratch/zt1/project/msai635/user/diyapr/leaguetst/runs/arch/arch-20261209-233821-rq3x-y16-2022-short/slurm/%A_%a.out
#SBATCH --open-mode=append
# the array range is given on the sbatch command line (zrun submit or relaunch)
exec /bin/bash /scratch/zt1/project/msai635/user/diyapr/leaguetst/env/zrun/task.sh /scratch/zt1/project/msai635/user/diyapr/leaguetst/runs/arch/arch-20261209-233821-rq3x-y16-2022-short
