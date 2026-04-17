#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-/tmp/contestant_env}"

echo "[setup.sh] Creating virtual environment..."
python3.12 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

echo "[setup.sh] Installing pinned torch build..."
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0

echo "[setup.sh] Installing remaining dependencies using uv..."
uv pip install -r "${ROOT_DIR}/requirements.txt"

echo "[setup.sh] Setup finished."
