#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-/tmp/contestant_env}"

echo "[setup.sh] Creating virtual environment..."
python3.12 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip wheel setuptools

echo "[setup.sh] Installing pinned core dependencies..."
python -m pip install \
  "vllm>=0.8.5,<0.10" \
  "transformers>=4.48,<4.51" \
  "tokenizers>=0.21,<0.22" \
  "aiohttp>=3.9.3,<4" \
  "uvloop>=0.19.0,<1; platform_system != 'Windows'"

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

echo "[setup.sh] Setup finished."
