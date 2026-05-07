#!/bin/bash
#SBATCH --job-name=gpu-smoke
#SBATCH --partition=l40-gpu
#SBATCH --account=rc_fuchs_pi
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x-%j.out
#SBATCH -a-error=logs/%x-%j.err

set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wan21-vace

echo "Host: $(hostname)"
nvidia-smi

python - <<'PY'
import onnxruntime as ort
print("ORT:", ort.__version__)
print("Providers:", ort.get_available_providers())
assert "CUDAExecutionProvider" in ort.get_available_providers()
PY

echo "OK"