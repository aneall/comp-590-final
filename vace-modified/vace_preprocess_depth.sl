#!/bin/bash
#SBATCH --job-name=vace-depth
#SBATCH --partition=l40-gpu
#SBATCH --account=rc_fuchs_pi
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate wan21-vace

cd /work/users/a/n/aneall/projects/wan-test1/VACE

export HF_HOME=/work/users/a/n/aneall/hf-cache
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=$HF_HOME
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

IN_VIDEO="assets/videos/original/original-video.mp4"
OUT_DIR="processed/depth_video_test_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUT_DIR}"

echo "Host: $(hostname)"
echo "IN:  ${IN_VIDEO}"
echo "OUT: ${OUT_DIR}"
nvidia-smi || true

python - <<'PY'
import onnxruntime as ort
print("ORT:", ort.__version__)
print("Providers:", ort.get_available_providers())
assert "CUDAExecutionProvider" in ort.get_available_providers()
PY

python -u vace/vace_preproccess.py \
  --task depth \
  --video "${IN_VIDEO}" \
  --pre_save_dir "${OUT_DIR}" \
  --save_fps 16

echo "Done. Listing outputs:"
find "${OUT_DIR}" -maxdepth 3 -type f | head -200