#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-/tmp/contestant_env}"
FORCE_REINSTALL="${FORCE_REINSTALL:-0}"

export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/root/autodl-tmp/uv-cache}"
mkdir -p "${UV_CACHE_DIR}"

if [[ "${FORCE_REINSTALL}" == "1" ]]; then
  echo "[setup.sh] FORCE_REINSTALL=1, removing ${VENV_DIR} ..."
  rm -rf "${VENV_DIR}"
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "[setup.sh] Creating virtual environment at ${VENV_DIR} ..."
  python3.12 -m venv "${VENV_DIR}"
else
  echo "[setup.sh] Reusing existing virtual environment at ${VENV_DIR} ..."
fi

source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip

if ! python -c "import vllm" >/dev/null 2>&1; then
  echo "[setup.sh] Installing vLLM 0.19.0 with multi-index resolution..."
  uv pip install \
    --index-strategy unsafe-best-match \
    -i https://pypi.tuna.tsinghua.edu.cn/simple \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    "vllm==0.19.0"
else
  echo "[setup.sh] vLLM already installed, skipping."
fi

if [[ -f "${ROOT_DIR}/requirements.txt" ]]; then
  echo "[setup.sh] Installing remaining dependencies..."
  uv pip install \
    -i https://pypi.tuna.tsinghua.edu.cn/simple \
    -r "${ROOT_DIR}/requirements.txt"
fi

echo "[setup.sh] Final resolved versions:"
python - <<'PY'
import sys
print("python:", sys.version.replace("\n", " "))

try:
    import torch
    print("torch :", torch.__version__)
    print("cuda  :", torch.version.cuda)
except Exception as e:
    print("torch import failed:", e)

try:
    import vllm
    print("vllm  :", vllm.__version__)
except Exception as e:
    print("vllm import failed:", e)

try:
    import transformers
    print("transformers:", transformers.__version__)
except Exception as e:
    print("transformers import failed:", e)

try:
    import tokenizers
    print("tokenizers  :", tokenizers.__version__)
except Exception as e:
    print("tokenizers import failed:", e)
PY

echo "[setup.sh] Setup finished."