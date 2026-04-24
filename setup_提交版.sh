#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-/tmp/contestant_env}"

echo "[setup.sh] Recreating virtual environment..."
rm -rf "${VENV_DIR}"
python3.12 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

echo "[setup.sh] Installing vLLM 0.19.0 with multi-index resolution..."
uv pip install \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  "vllm==0.19.0"

echo "[setup.sh] Installing remaining dependencies..."
uv pip install -r "${ROOT_DIR}/requirements.txt"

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
