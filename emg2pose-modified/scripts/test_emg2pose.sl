#!/bin/bash
#SBATCH --job-name=emg2pose-full-eval
#SBATCH --partition=l40-gpu
#SBATCH --account=rc_fuchs_pi
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -eo pipefail
# (NO -u)

source ~/miniconda3/etc/profile.d/conda.sh
conda activate emg2pose

cd /work/users/a/n/aneall/projects/emg2poserepo

echo "HOST=$(hostname)"
python -c "import torch; import emg2pose; print('import ok'); print('cuda?', torch.cuda.is_available())"
nvidia-smi

python -u -m emg2pose.train \
  train=False \
  eval=True \
  experiment=tracking_vemg2pose \
  data_location="/work/users/a/n/aneall/projects/emg2poserepo/emg2pose_data" \
  checkpoint="/work/users/a/n/aneall/projects/emg2poserepo/checkpoints/tracking_vemg2pose.ckpt"