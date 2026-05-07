#!/bin/bash
#SBATCH --job-name=emg2pose-analysis
#SBATCH --partition=l40-gpu
#SBATCH --account=rc_fuchs_pi
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -eo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate emg2pose
cd /work/users/a/n/aneall/projects/emg2poserepo

# (optional but nice for speed on L40S)
python - <<'PY'
import torch
torch.set_float32_matmul_precision("high")
print("matmul_precision set")
PY

srun python -u -m emg2pose.test_analysis \
  data_location="/work/users/a/n/aneall/projects/emg2poserepo/emg2pose_data" \
  experiment=tracking_vemg2pose \
  checkpoint="/work/users/a/n/aneall/projects/emg2poserepo/checkpoints/tracking_vemg2pose.ckpt" \
  batch_size=64 \
  num_workers=2