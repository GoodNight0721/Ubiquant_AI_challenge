#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-/tmp/contestant_env}"

echo "[setup.sh] Creating virtual environment..."
python3.12 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

echo "[setup.sh] Python target: 3.12.13"
echo "[setup.sh] Installing vLLM from cu128 index and letting it resolve torch..."
uv pip install --extra-index-url https://download.pytorch.org/whl/cu128 vllm==0.19.0

echo "[setup.sh] Installing remaining dependencies..."
uv pip install -r "${ROOT_DIR}/requirements.txt"

echo "[setup.sh] Final resolved versions:"
python - <<'PY'
import torch, vllm
print("torch:", torch.__version__)
print("cuda :", torch.version.cuda)
print("vllm :", vllm.__version__)
PY

echo "[setup.sh] Expected CUDA runtime: 12.8"
echo "[setup.sh] Expected vLLM version: 0.19.0"
echo "[setup.sh] Setup finished."
