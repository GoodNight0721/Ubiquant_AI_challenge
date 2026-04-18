#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-/tmp/contestant_env}"

echo "[setup.sh] Creating virtual environment..."
python3.12 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

VLLM_VERSION="0.19.0"
TRANSFORMERS_VERSION="4.55.4"
AIOHTTP_VERSION="3.12.15"
UVLOOP_VERSION="0.21.0"

echo "[setup.sh] Installing pinned vLLM stack from cu128 index..."
uv pip install --extra-index-url https://download.pytorch.org/whl/cu128 "vllm==${VLLM_VERSION}"

echo "[setup.sh] Installing remaining dependencies..."
uv pip install -r "${ROOT_DIR}/requirements.txt"

echo "[setup.sh] Final resolved versions:"
python - <<'PY'
import torch, vllm, transformers, aiohttp
print("torch:", torch.__version__)
print("cuda :", torch.version.cuda)
print("vllm :", vllm.__version__)
print("transformers:", transformers.__version__)
print("aiohttp:", aiohttp.__version__)
try:
    import uvloop
    print("uvloop:", uvloop.__version__)
except Exception as exc:
    print("uvloop:", f"<not available: {exc}>")
PY

echo "[setup.sh] Pinned versions:"
echo "  vllm=${VLLM_VERSION}"
echo "  transformers=${TRANSFORMERS_VERSION}"
echo "  aiohttp=${AIOHTTP_VERSION}"
echo "  uvloop=${UVLOOP_VERSION}"
echo "[setup.sh] Setup finished."
