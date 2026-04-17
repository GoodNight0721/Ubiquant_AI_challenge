#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-/tmp/contestant_env}"

echo "[setup.sh] Creating virtual environment..."
python3.12 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

# 官方预装了 uv，我们用 uv 替代原生的 python -m pip
# uv 能够完全兼容 requirements.txt，但速度快几十倍，节省调试时间
echo "[setup.sh] Installing dependencies using uv..."
uv pip install -r "${ROOT_DIR}/requirements.txt"

echo "[setup.sh] Setup finished."
