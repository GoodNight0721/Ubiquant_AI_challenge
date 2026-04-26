#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-/tmp/contestant_env}"
SERVER_LOG="${ROOT_DIR}/server.log"
CLIENT_LOG="${ROOT_DIR}/client.log"
SERVER_PID_FILE="${ROOT_DIR}/.server.pid"
CLIENT_PID_FILE="${ROOT_DIR}/.client.pid"

if [[ -d "${VENV_DIR}" ]]; then
  source "${VENV_DIR}/bin/activate"
fi

export PYTHONUNBUFFERED=1
export CONTESTANT_PORT="${CONTESTANT_PORT:-9000}"
export PLATFORM_URL="${PLATFORM_URL:-http://10.0.0.1:8003}"
export MODEL_PATH="${MODEL_PATH:-/mnt/model/Qwen3-32B}"
export CONFIG_PATH="${CONFIG_PATH:-/mnt/config/contest.json}"
RUN_MODE="${RUN_MODE:-all}"
export TEAM_NAME="啊对对对队"
export TEAM_TOKEN="763d6c21948d1fc1acdea211978e826d"
export INFERENCE_URL="http://127.0.0.1:${CONTESTANT_PORT}"

# 关键：给 client 一个稳定默认值，但 client 最终会以 /v1/models 实际返回为准
export MODEL_NAME="${MODEL_NAME:-${MODEL_PATH}}"

# Stable defaults for PCIe 4x5090
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [[ -x "${CUDA_HOME}/bin/ptxas" ]]; then
  export TRITON_PTXAS_PATH="${CUDA_HOME}/bin/ptxas"
  export PATH="${CUDA_HOME}/bin:${PATH}"
fi
if [[ -d /usr/local/cuda-12.9/compat ]]; then
  export LD_LIBRARY_PATH="/usr/local/cuda-12.9/compat:${LD_LIBRARY_PATH:-}"
fi
export NCCL_IGNORE_DISABLED_P2P=1
export NCCL_P2P_DISABLE=1
export NCCL_CUMEM_HOST_ENABLE=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn

ATTENTION_BACKEND="${ATTENTION_BACKEND:-TRITON_ATTN}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-4}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.55}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
CLIENT_MAX_INFLIGHT="${CLIENT_MAX_INFLIGHT:-4}"
CLIENT_EXECUTION_SLOTS="${CLIENT_EXECUTION_SLOTS:-4}"
CLIENT_MAX_QUEUE_BACKLOG="${CLIENT_MAX_QUEUE_BACKLOG:-0}"
CLIENT_QUERY_INTERVAL="${CLIENT_QUERY_INTERVAL:-0.03125}"
CLIENT_MAX_QUERY_INTERVAL="${CLIENT_MAX_QUERY_INTERVAL:-0.03125}"
CLIENT_SKIP_BACKOFF_FACTOR="${CLIENT_SKIP_BACKOFF_FACTOR:-1.0}"
CLIENT_BACKEND_POLL_INTERVAL="${CLIENT_BACKEND_POLL_INTERVAL:-0.5}"
CLIENT_BACKEND_METRICS_URL="${CLIENT_BACKEND_METRICS_URL:-http://127.0.0.1:${CONTESTANT_PORT}/metrics}"
export ATTENTION_BACKEND TENSOR_PARALLEL_SIZE GPU_MEMORY_UTILIZATION MAX_MODEL_LEN
export RUN_MODE
export CLIENT_MAX_INFLIGHT CLIENT_EXECUTION_SLOTS CLIENT_MAX_QUEUE_BACKLOG CLIENT_QUERY_INTERVAL
export CLIENT_MAX_QUERY_INTERVAL CLIENT_SKIP_BACKOFF_FACTOR
export CLIENT_BACKEND_POLL_INTERVAL CLIENT_BACKEND_METRICS_URL
SERVER_INSTANCE_ID="$(python3.12 - <<'PY'
import uuid
print(uuid.uuid4().hex)
PY
)"
export SERVER_INSTANCE_ID

echo "[run.sh] Python=$(python3.12 --version 2>/dev/null || python --version)"
echo "[run.sh] ATTENTION_BACKEND=${ATTENTION_BACKEND}"
echo "[run.sh] TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE}"
echo "[run.sh] GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION}"
echo "[run.sh] RUN_MODE=${RUN_MODE}"
echo "[run.sh] CLIENT_MAX_INFLIGHT=${CLIENT_MAX_INFLIGHT}"
echo "[run.sh] CLIENT_EXECUTION_SLOTS=${CLIENT_EXECUTION_SLOTS}"
echo "[run.sh] CLIENT_MAX_QUEUE_BACKLOG=${CLIENT_MAX_QUEUE_BACKLOG}"
echo "[run.sh] CLIENT_QUERY_INTERVAL=${CLIENT_QUERY_INTERVAL}"
echo "[run.sh] CLIENT_MAX_QUERY_INTERVAL=${CLIENT_MAX_QUERY_INTERVAL}"
echo "[run.sh] CLIENT_SKIP_BACKOFF_FACTOR=${CLIENT_SKIP_BACKOFF_FACTOR}"
echo "[run.sh] CLIENT_BACKEND_POLL_INTERVAL=${CLIENT_BACKEND_POLL_INTERVAL}"
echo "[run.sh] CLIENT_BACKEND_METRICS_URL=${CLIENT_BACKEND_METRICS_URL}"
python3.12 - <<'PY'
import platform
try:
    import torch
    print(f"[run.sh] torch={torch.__version__}")
    print(f"[run.sh] torch_cuda={torch.version.cuda}")
except Exception as exc:
    print(f"[run.sh] torch=<import failed: {exc}>")
try:
    import vllm
    print(f"[run.sh] vllm={vllm.__version__}")
except Exception as exc:
    print(f"[run.sh] vllm=<import failed: {exc}>")
print(f"[run.sh] platform={platform.platform()}")
PY

cleanup_pid_file() {
  local pid_file="$1"
  if [[ ! -f "${pid_file}" ]]; then
    return
  fi
  local pid
  pid="$(cat "${pid_file}" 2>/dev/null || true)"
  if [[ -n "${pid}" ]] && [[ -d "/proc/${pid}" ]]; then
    kill "${pid}" 2>/dev/null || true
    sleep 1
    [[ -d "/proc/${pid}" ]] && kill -9 "${pid}" 2>/dev/null || true
  fi
  rm -f "${pid_file}"
}

cleanup_gpu_workers() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return
  fi
  while IFS=, read -r pid pname; do
    pid="$(echo "${pid}" | xargs || true)"
    pname="$(echo "${pname}" | xargs || true)"
    [[ -z "${pid}" ]] && continue
    if [[ "${pname}" == VLLM::* ]]; then
      echo "[run.sh] Killing stale GPU worker ${pid} (${pname})"
      kill -9 "${pid}" 2>/dev/null || true
    fi
  done < <(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader,nounits 2>/dev/null || true)
}

inference_ready() {
  command -v curl >/dev/null 2>&1 && curl -fsS "http://127.0.0.1:${CONTESTANT_PORT}/v1/models" >/dev/null 2>&1
}

cleanup() {
  local exit_code=$?
  [[ -n "${CLIENT_PID:-}" ]] && kill "${CLIENT_PID}" 2>/dev/null || true
  [[ -n "${SERVER_PID:-}" ]] && kill "${SERVER_PID}" 2>/dev/null || true
  wait 2>/dev/null || true
  rm -f "${SERVER_PID_FILE}" "${CLIENT_PID_FILE}"
  exit "${exit_code}"
}
trap cleanup EXIT INT TERM

if [[ "${RUN_MODE}" != "model" && "${RUN_MODE}" != "all" ]]; then
  echo "[run.sh] invalid RUN_MODE=${RUN_MODE}; expected model or all" >&2
  exit 2
fi

SERVER_ALREADY_READY=0
SERVER_PID=""
CLIENT_PID=""
if inference_ready; then
  echo "[run.sh] existing inference server detected, skip starting vLLM"
  SERVER_ALREADY_READY=1
  rm -f "${SERVER_PID_FILE}"
else
  echo "[run.sh] no existing server, starting vLLM"
  cleanup_pid_file "${SERVER_PID_FILE}"
fi
cleanup_pid_file "${CLIENT_PID_FILE}"
pkill -f "${ROOT_DIR}/client.py" 2>/dev/null || true
if [[ "${SERVER_ALREADY_READY}" == "0" ]]; then
  cleanup_gpu_workers
  : > "${SERVER_LOG}"
fi
: > "${CLIENT_LOG}"

if [[ "${SERVER_ALREADY_READY}" == "0" ]]; then
  python3.12 -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_PATH}" \
    --host 0.0.0.0 \
    --port "${CONTESTANT_PORT}" \
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --disable-custom-all-reduce \
    --attention-backend "${ATTENTION_BACKEND}" \
    >"${SERVER_LOG}" 2>&1 &
  SERVER_PID=$!
  echo "${SERVER_PID}" > "${SERVER_PID_FILE}"
fi

python3.12 - "${CONTESTANT_PORT}" <<'PY'
import json
import sys
import time
import urllib.error
import urllib.request

port = int(sys.argv[1])
url = f"http://127.0.0.1:{port}/v1/models"
deadline = time.time() + 1000.0
last_error = None

while time.time() < deadline:
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            if resp.status == 200:
                body = json.loads(resp.read().decode("utf-8"))
                models = body.get("data", [])
                model_ids = [m.get("id") for m in models if isinstance(m, dict)]
                print(f"[run.sh] inference ready, models={model_ids}")
                sys.exit(0)
    except Exception as exc:
        last_error = exc
    time.sleep(0.5)

print(f"server did not become ready in time: {last_error}", file=sys.stderr)
sys.exit(1)
PY

if [[ "${RUN_MODE}" == "model" ]]; then
  echo "[run.sh] RUN_MODE=model, inference server is ready; client will not start."
  if [[ -n "${SERVER_PID}" ]]; then
    wait "${SERVER_PID}"
  else
    while true; do
      sleep 3600
    done
  fi
fi

python3.12 "${ROOT_DIR}/client.py" \
  --platform-url "${PLATFORM_URL}" \
  --contestant-port "${CONTESTANT_PORT}" \
  --token "${TEAM_TOKEN}" \
  --team-name "${TEAM_NAME}" \
  --max-inflight "${CLIENT_MAX_INFLIGHT}" \
  --query-interval "${CLIENT_QUERY_INTERVAL}" \
  >"${CLIENT_LOG}" 2>&1 &
CLIENT_PID=$!
echo "${CLIENT_PID}" > "${CLIENT_PID_FILE}"

if [[ -n "${SERVER_PID}" ]]; then
  wait -n "${SERVER_PID}" "${CLIENT_PID}"
else
  wait "${CLIENT_PID}"
fi

