#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-/tmp/contestant_env}"

echo "[setup.sh] Creating virtual environment..."
python3.12 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

echo "[setup.sh] Python target: 3.12.13"
echo "[setup.sh] Installing pinned torch build: 2.11.0+cu128"
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0

echo "[setup.sh] Installing pinned vLLM without dependency resolution..."
uv pip install vllm==0.19.0 --no-deps

echo "[setup.sh] Installing remaining dependencies without touching torch/vLLM..."
uv pip install --no-deps -r "${ROOT_DIR}/requirements.txt"

echo "[setup.sh] Expected CUDA runtime: 12.8"
echo "[setup.sh] Expected vLLM version: 0.19.0"
echo "[setup.sh] Setup finished."
