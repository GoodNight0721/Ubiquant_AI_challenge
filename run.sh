#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-/tmp/contestant_env}"
SERVER_LOG="${ROOT_DIR}/server.log"
CLIENT_LOG="${ROOT_DIR}/client.log"
SERVER_PID_FILE="${ROOT_DIR}/.server.pid"
CLIENT_PID_FILE="${ROOT_DIR}/.client.pid"

# 1. 严格遵守规范：激活虚拟环境 
if [[ -d "${VENV_DIR}" ]]; then
  source "${VENV_DIR}/bin/activate"
fi

export PYTHONUNBUFFERED=1

# 2. 接收平台注入的环境变量 (并提供本地调试的默认值) [cite: 172, 173, 174]
export CONTESTANT_PORT="${CONTESTANT_PORT:-9000}"
export PLATFORM_URL="${PLATFORM_URL:-http://10.0.0.1:8003}"
export MODEL_PATH="${MODEL_PATH:-/mnt/model/Qwen3-32B}"
export CONFIG_PATH="${CONFIG_PATH:-/mnt/config/contest.json}"

# ==========================================
# [更新] 填入“啊对对对队”的具体凭据 
# ==========================================
export TEAM_NAME="${TEAM_NAME:-啊对对对队}"
export TEAM_TOKEN="${TEAM_TOKEN:-763d6c21948d1fc1acdea211978e826d}"

export INFERENCE_URL="${INFERENCE_URL:-http://127.0.0.1:${CONTESTANT_PORT}}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-${VLLM_ATTENTION_BACKEND:-TRITON_ATTN}}"
export SERVER_INSTANCE_ID="${SERVER_INSTANCE_ID:-$(python3.12 - <<'PY'
import uuid
print(uuid.uuid4().hex)
PY
)}"

# ==========================================
# 架构师注入：AI 硬件底层保命环境变量
# ==========================================
export NCCL_IGNORE_DISABLED_P2P=1
export NCCL_P2P_DISABLE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn 

echo "[run.sh] ATTENTION_BACKEND=${ATTENTION_BACKEND}"
echo "[run.sh] SERVER_INSTANCE_ID=${SERVER_INSTANCE_ID}"
python3.12 - <<'PY'
import platform

def version_or_error(module_name: str) -> str:
    try:
        mod = __import__(module_name)
        return getattr(mod, "__version__", "<unknown>")
    except Exception as exc:
        return f"<import failed: {exc}>"

try:
    import torch
    torch_version = torch.__version__
    cuda_version = torch.version.cuda
except Exception as exc:
    torch_version = f"<import failed: {exc}>"
    cuda_version = "<unknown>"

print(f"[run.sh] Python={platform.python_version()}")
print(f"[run.sh] torch={torch_version}")
print(f"[run.sh] torch_cuda={cuda_version}")
print(f"[run.sh] vllm={version_or_error('vllm')}")
PY

cleanup_pid_file() {
  local pid_file="$1"
  local expected_cmd="$2"
  if [[ ! -f "${pid_file}" ]]; then
    return
  fi

  local pid
  pid="$(cat "${pid_file}" 2>/dev/null || true)"
  if [[ -n "${pid}" ]] && [[ -d "/proc/${pid}" ]]; then
    local cmdline
    cmdline="$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true)"
    if [[ "${cmdline}" == *"${expected_cmd}"* ]]; then
      echo "[run.sh] Stopping stale process ${pid} for ${expected_cmd}"
      kill "${pid}" 2>/dev/null || true
      for _ in $(seq 1 20); do
        [[ ! -d "/proc/${pid}" ]] && break
        sleep 0.5
      done
      if [[ -d "/proc/${pid}" ]]; then
        echo "[run.sh] Force killing stale process ${pid}"
        kill -9 "${pid}" 2>/dev/null || true
      fi
    fi
  fi

  rm -f "${pid_file}"
}

cleanup_port_conflicts() {
  local target_port="$1"
  if ! command -v lsof >/dev/null 2>&1; then
    return
  fi

  local pids
  pids="$(lsof -ti "tcp:${target_port}" -sTCP:LISTEN 2>/dev/null || true)"
  for pid in ${pids}; do
    [[ -z "${pid}" ]] && continue
    local cmdline
    cmdline="$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true)"
    if [[ "${cmdline}" == *"${ROOT_DIR}/server.py"* ]] || [[ "${cmdline}" == *"${ROOT_DIR}/client.py"* ]]; then
      echo "[run.sh] Reclaiming port ${target_port} from stale repo process ${pid}"
      kill "${pid}" 2>/dev/null || true
      for _ in $(seq 1 20); do
        [[ ! -d "/proc/${pid}" ]] && break
        sleep 0.5
      done
      if [[ -d "/proc/${pid}" ]]; then
        echo "[run.sh] Force killing stale repo process ${pid}"
        kill -9 "${pid}" 2>/dev/null || true
      fi
    fi
  done
}

cleanup() {
  local exit_code=$?
  if [[ -n "${CLIENT_PID:-}" ]]; then
    kill "${CLIENT_PID}" 2>/dev/null || true
  fi
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill "${SERVER_PID}" 2>/dev/null || true
  fi
  wait 2>/dev/null || true
  rm -f "${SERVER_PID_FILE}" "${CLIENT_PID_FILE}"
  exit "${exit_code}"
}

trap cleanup EXIT INT TERM

cleanup_pid_file "${SERVER_PID_FILE}" "${ROOT_DIR}/server.py"
cleanup_pid_file "${CLIENT_PID_FILE}" "${ROOT_DIR}/client.py"
cleanup_port_conflicts "${CONTESTANT_PORT}"
: > "${SERVER_LOG}"
: > "${CLIENT_LOG}"

# ==========================================
# 启动 Server (使用传入的 MODEL_PATH 和 PORT)
# ==========================================
python3.12 "${ROOT_DIR}/server.py" \
    --model-path "${MODEL_PATH}" \
    --port "${CONTESTANT_PORT}" \
    --tensor-parallel-size 4 \
    --attention-backend "${ATTENTION_BACKEND}" \
    --enable-chunked-prefill \
    >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!
echo "${SERVER_PID}" > "${SERVER_PID_FILE}"

# ==========================================
# Python 探活机制 (60s 内启动要求 [cite: 171]) 
# ==========================================
python3.12 - "${CONTESTANT_PORT}" "${SERVER_INSTANCE_ID}" <<'PY'
import json
import sys
import time
import urllib.error
import urllib.request

port = int(sys.argv[1])
expected_instance_id = sys.argv[2]
url = f"http://127.0.0.1:{port}/health"  
deadline = time.time() + 55.0
last_error = None

while time.time() < deadline:
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            if resp.status == 200:
                payload = json.loads(resp.read().decode("utf-8"))
                if payload.get("instance_id") == expected_instance_id:
                    sys.exit(0)
                last_error = (
                    f"health came from another instance: "
                    f"{payload.get('instance_id')!r} != {expected_instance_id!r}"
                )
    except Exception as exc:
        last_error = exc
    time.sleep(0.5)

print(f"server did not become healthy in time: {last_error}", file=sys.stderr)
sys.exit(1)
PY

# ==========================================
# 启动 Client (将所有环境变量透传给客户端)
# ==========================================
python3.12 "${ROOT_DIR}/client.py" \
    --platform-url "${PLATFORM_URL}" \
    --contestant-port "${CONTESTANT_PORT}" \
    --token "${TEAM_TOKEN}" \
    --team-name "${TEAM_NAME}" \
    >"${CLIENT_LOG}" 2>&1 &
CLIENT_PID=$!
echo "${CLIENT_PID}" > "${CLIENT_PID_FILE}"

wait -n "${SERVER_PID}" "${CLIENT_PID}"
