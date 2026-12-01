#!/bin/bash
#SBATCH --account=msai635-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:05:00
#SBATCH --job-name=lt-rl-20261130-135239-e4b-w2-ETTh1
#SBATCH --output=/scratch/zt1/project/msai635/user/diyapr/leaguetst/runs/rl/rl-20261130-135239-e4b-w2-ETTh1/slurm/%A_%a.out
#SBATCH --open-mode=append
# the array range is given on the sbatch command line (zrun submit or relaunch)
exec /bin/bash /scratch/zt1/project/msai635/user/diyapr/leaguetst/env/zrun/task.sh /scratch/zt1/project/msai635/user/diyapr/leaguetst/runs/rl/rl-20261130-135239-e4b-w2-ETTh1
