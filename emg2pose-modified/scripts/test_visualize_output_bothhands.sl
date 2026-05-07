#!/bin/bash
#SBATCH --job-name=emg2pose-render-both
#SBATCH --partition=l40-gpu
#SBATCH --account=rc_fuchs_pi
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -eo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate emg2pose
cd /work/users/a/n/aneall/projects/emg2poserepo

srun python -u scripts/visualize_emg2pose_bothhands.py