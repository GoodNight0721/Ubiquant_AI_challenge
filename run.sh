#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-/tmp/contestant_env}"
SERVER_LOG="${ROOT_DIR}/server.log"
CLIENT_LOG="${ROOT_DIR}/client.log"

if [[ -d "${VENV_DIR}" ]]; then
  source "${VENV_DIR}/bin/activate"
fi

export PYTHONUNBUFFERED=1
export CONTESTANT_PORT="${CONTESTANT_PORT:-9000}"
export INFERENCE_URL="${INFERENCE_URL:-http://127.0.0.1:${CONTESTANT_PORT}}"

# ==========================================
# [新增] 架构师注入：AI 硬件底层保命环境变量
# ==========================================
export NCCL_IGNORE_DISABLED_P2P=1
export NCCL_P2P_DISABLE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn 

cleanup() {
  local exit_code=$?
  if [[ -n "${CLIENT_PID:-}" ]]; then
    kill "${CLIENT_PID}" 2>/dev/null || true
  fi
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill "${SERVER_PID}" 2>/dev/null || true
  fi
  wait 2>/dev/null || true
  exit "${exit_code}"
}

trap cleanup EXIT INT TERM

# ==========================================
# 启动 Server
# 强烈建议你的 server.py 能接收这些参数，或者在 server.py 内部将其写死
# ==========================================
python3.12 "${ROOT_DIR}/PythonProject/server.py" \
    --model-path "${MODEL_PATH}" \
    --port "${CONTESTANT_PORT}" \
    --pipeline-parallel-size 4 \
    --enable-chunked-prefill \
    >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

# ==========================================
# Python 探活机制 (你的原始代码，保持不变，非常棒)
# ==========================================
python3.12 - "${CONTESTANT_PORT}" <<'PY'
import sys
import time
import urllib.error
import urllib.request

port = int(sys.argv[1])
# 注意：确保你 server.py 确实暴露了 /healthz 路由。
# vLLM 默认的健康检查路由是 /health
url = f"http://127.0.0.1:{port}/health"  
deadline = time.time() + 55.0
last_error = None

while time.time() < deadline:
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            if resp.status == 200:
                sys.exit(0)
    except Exception as exc:
        last_error = exc
        time.sleep(0.5)

print(f"server did not become healthy in time: {last_error}", file=sys.stderr)
sys.exit(1)
PY

# ==========================================
# 启动 Client
# ==========================================
python3.12 "${ROOT_DIR}/PythonProject/client.py" \
    --platform-url "${PLATFORM_URL:-http://10.0.0.1:8003}" \
    --contestant-port "${CONTESTANT_PORT}" \
    >"${CLIENT_LOG}" 2>&1 &
CLIENT_PID=$!

wait -n "${SERVER_PID}" "${CLIENT_PID}"
