#!/usr/bin/env bash
# One-shot setup for a CUDA 12.x GPU cloud server (Ubuntu 22.04 typical).
# Run from the same directory that contains run_mofa_gpu.py.
set -euo pipefail

echo "==> Python version"
python3 --version
echo "==> CUDA"
nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv

# Use a venv to avoid touching system packages.
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
python -m pip install --upgrade pip

python -m pip install -r requirements_cloud.txt

echo "==> Verifying cupy + mofapy2"
python - <<'PY'
import numpy, scipy, cupy, mofapy2
print("numpy", numpy.__version__)
print("scipy", scipy.__version__)
print("cupy", cupy.__version__)
print("mofapy2", mofapy2.__version__)
free, total = cupy.cuda.Device(0).mem_info
print(f"GPU free {free/1e9:.2f}/{total/1e9:.2f} GB")
PY

echo "==> Ready. Now run:"
echo "    python run_mofa_gpu.py --input mofa_input.npz --seed 0 --out mofa_seed0.npz"
