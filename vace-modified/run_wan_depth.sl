#!/bin/bash
#SBATCH --job-name=wan-vace
#SBATCH --partition=l40-gpu
#SBATCH --account=rc_fuchs_pi
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wan21-vace
cd /work/users/a/n/aneall/projects/wan-test1/VACE

export HF_HOME=/work/users/a/n/aneall/hf-cache
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=$HF_HOME

DEPTH_VIDEO="processed/depth_mano_1408_20260208_181413/src_video-depth.mp4"
REF_IMG="assets/images/aria-frame1.jpg"

PROMPT="Two stylized hands perform a smooth, natural motion. Stable shape, coherent fingers, no extra limbs. Clean background."

python -u vace/vace_wan_inference.py \
  --model_name vace-1.3B \
  --ckpt_dir models/Wan2.1-VACE-1.3B/ \
  --size 480p \
  --frame_num 81 \
  --src_video "${DEPTH_VIDEO}" \
  --src_ref_images "${REF_IMG}" \
  --prompt "${PROMPT}" \
  --sample_steps 50 \
  --sample_guide_scale 5.0 \
  --save_dir "results_depth_run" \
  --save_file "results_depth_run/out.mp4"