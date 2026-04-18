#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-/tmp/contestant_env}"

echo "[setup.sh] Creating virtual environment..."
python3.12 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

PIP_VERSION="26.0.1"
WHEEL_VERSION="0.46.3"
SETUPTOOLS_VERSION="80.9.0"
VLLM_VERSION="0.19.0"
TRANSFORMERS_VERSION="4.56.1"
TOKENIZERS_VERSION="0.21.4"
AIOHTTP_VERSION="3.12.15"
UVLOOP_VERSION="0.21.0"

echo "[setup.sh] Installing pinned packaging tools..."
python -m pip install \
  "pip==${PIP_VERSION}" \
  "wheel==${WHEEL_VERSION}" \
  "setuptools==${SETUPTOOLS_VERSION}"

echo "[setup.sh] Installing pinned core dependencies..."
python -m pip install \
  "vllm==${VLLM_VERSION}" \
  "transformers==${TRANSFORMERS_VERSION}" \
  "tokenizers==${TOKENIZERS_VERSION}" \
  "aiohttp==${AIOHTTP_VERSION}" \
  "uvloop==${UVLOOP_VERSION}; platform_system != 'Windows'"

echo "[setup.sh] Installing pinned repository requirements..."
python -m pip install -r "${ROOT_DIR}/requirements.txt"

echo "[setup.sh] Final resolved versions:"
python - <<'PY'
import platform
import sys

print("python :", sys.version.replace("\n", " "))
print("platform:", platform.platform())

try:
    import torch
    print("torch  :", torch.__version__)
    print("cuda   :", torch.version.cuda)
except Exception as e:
    print("torch  : import failed:", e)

try:
    import vllm
    print("vllm   :", vllm.__version__)
except Exception as e:
    print("vllm   : import failed:", e)

try:
    import transformers
    print("transformers:", transformers.__version__)
except Exception as e:
    print("transformers: import failed:", e)

try:
    import tokenizers
    print("tokenizers  :", tokenizers.__version__)
except Exception as e:
    print("tokenizers  : import failed:", e)
PY

echo "[setup.sh] Pinned versions:"
echo "  pip=${PIP_VERSION}"
echo "  wheel=${WHEEL_VERSION}"
echo "  setuptools=${SETUPTOOLS_VERSION}"
echo "  vllm=${VLLM_VERSION}"
echo "  transformers=${TRANSFORMERS_VERSION}"
echo "  tokenizers=${TOKENIZERS_VERSION}"
echo "  aiohttp=${AIOHTTP_VERSION}"
echo "  uvloop=${UVLOOP_VERSION}"
echo "[setup.sh] Setup finished."
