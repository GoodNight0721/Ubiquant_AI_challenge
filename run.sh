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
export TEAM_NAME="${TEAM_NAME:-team}"
export TEAM_TOKEN="${TEAM_TOKEN:-token}"
export INFERENCE_URL="http://127.0.0.1:${CONTESTANT_PORT}"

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
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
VLLM_EXECUTION_MODE="${VLLM_EXECUTION_MODE:-eager}"
VLLM_GRAPH_FALLBACK_TO_EAGER="${VLLM_GRAPH_FALLBACK_TO_EAGER:-1}"
VLLM_GRAPH_MAX_NUM_SEQS="${VLLM_GRAPH_MAX_NUM_SEQS:-}"
VLLM_GRAPH_MAX_NUM_BATCHED_TOKENS="${VLLM_GRAPH_MAX_NUM_BATCHED_TOKENS:-}"
CLIENT_MAX_INFLIGHT="${CLIENT_MAX_INFLIGHT:-5}"
CLIENT_EXECUTION_SLOTS="${CLIENT_EXECUTION_SLOTS:-3}"
CLIENT_MAX_QUEUE_BACKLOG="${CLIENT_MAX_QUEUE_BACKLOG:-2}"
CLIENT_QUERY_INTERVAL="${CLIENT_QUERY_INTERVAL:-0.05}"
CLIENT_BACKEND_POLL_INTERVAL="${CLIENT_BACKEND_POLL_INTERVAL:-0.5}"
CLIENT_BACKEND_METRICS_URL="${CLIENT_BACKEND_METRICS_URL:-http://127.0.0.1:${CONTESTANT_PORT}/metrics}"
CLIENT_GRAPH_FRIENDLY_DISPATCH="${CLIENT_GRAPH_FRIENDLY_DISPATCH:-auto}"
export ATTENTION_BACKEND TENSOR_PARALLEL_SIZE GPU_MEMORY_UTILIZATION MAX_MODEL_LEN
export CLIENT_MAX_INFLIGHT CLIENT_EXECUTION_SLOTS CLIENT_MAX_QUEUE_BACKLOG CLIENT_QUERY_INTERVAL
export CLIENT_BACKEND_POLL_INTERVAL CLIENT_BACKEND_METRICS_URL
export CLIENT_GRAPH_FRIENDLY_DISPATCH
export VLLM_EXECUTION_MODE VLLM_GRAPH_FALLBACK_TO_EAGER VLLM_GRAPH_MAX_NUM_SEQS VLLM_GRAPH_MAX_NUM_BATCHED_TOKENS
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
echo "[run.sh] VLLM_EXECUTION_MODE=${VLLM_EXECUTION_MODE}"
echo "[run.sh] VLLM_GRAPH_FALLBACK_TO_EAGER=${VLLM_GRAPH_FALLBACK_TO_EAGER}"
echo "[run.sh] VLLM_GRAPH_MAX_NUM_SEQS=${VLLM_GRAPH_MAX_NUM_SEQS:-<default>}"
echo "[run.sh] VLLM_GRAPH_MAX_NUM_BATCHED_TOKENS=${VLLM_GRAPH_MAX_NUM_BATCHED_TOKENS:-<default>}"
echo "[run.sh] CLIENT_MAX_INFLIGHT=${CLIENT_MAX_INFLIGHT}"
echo "[run.sh] CLIENT_EXECUTION_SLOTS=${CLIENT_EXECUTION_SLOTS}"
echo "[run.sh] CLIENT_MAX_QUEUE_BACKLOG=${CLIENT_MAX_QUEUE_BACKLOG}"
echo "[run.sh] CLIENT_QUERY_INTERVAL=${CLIENT_QUERY_INTERVAL}"
echo "[run.sh] CLIENT_BACKEND_POLL_INTERVAL=${CLIENT_BACKEND_POLL_INTERVAL}"
echo "[run.sh] CLIENT_BACKEND_METRICS_URL=${CLIENT_BACKEND_METRICS_URL}"
echo "[run.sh] CLIENT_GRAPH_FRIENDLY_DISPATCH=${CLIENT_GRAPH_FRIENDLY_DISPATCH}"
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

wait_for_server_ready() {
  python3.12 - "${CONTESTANT_PORT}" <<'PY'
import sys
import time
import urllib.request

port = int(sys.argv[1])
url = f"http://127.0.0.1:{port}/v1/models"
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
print(f"server did not become ready in time: {last_error}", file=sys.stderr)
sys.exit(1)
PY
}

launch_vllm_server() {
  local execution_mode="$1"
  local -a server_args=(
    -m vllm.entrypoints.openai.api_server
    --model "${MODEL_PATH}"
    --host 127.0.0.1
    --port "${CONTESTANT_PORT}"
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
    --max-model-len "${MAX_MODEL_LEN}"
    --disable-custom-all-reduce
    --attention-backend "${ATTENTION_BACKEND}"
  )

  if [[ "${execution_mode}" == "eager" ]]; then
    server_args+=(--enforce-eager)
  else
    if [[ -n "${VLLM_GRAPH_MAX_NUM_SEQS}" ]]; then
      server_args+=(--max-num-seqs "${VLLM_GRAPH_MAX_NUM_SEQS}")
    fi
    if [[ -n "${VLLM_GRAPH_MAX_NUM_BATCHED_TOKENS}" ]]; then
      server_args+=(--max-num-batched-tokens "${VLLM_GRAPH_MAX_NUM_BATCHED_TOKENS}")
    fi
  fi

  echo "[run.sh] Launching vLLM in ${execution_mode} mode"
  python3.12 "${server_args[@]}" >"${SERVER_LOG}" 2>&1 &
  SERVER_PID=$!
  echo "${SERVER_PID}" > "${SERVER_PID_FILE}"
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

cleanup_pid_file "${SERVER_PID_FILE}"
cleanup_pid_file "${CLIENT_PID_FILE}"
pkill -f "${ROOT_DIR}/client.py" 2>/dev/null || true
cleanup_gpu_workers
: > "${SERVER_LOG}"
: > "${CLIENT_LOG}"

launch_vllm_server "${VLLM_EXECUTION_MODE}"
if ! wait_for_server_ready; then
  if [[ "${VLLM_EXECUTION_MODE}" != "eager" ]] && [[ "${VLLM_GRAPH_FALLBACK_TO_EAGER}" == "1" ]]; then
    echo "[run.sh] Graph-capable mode failed readiness check, falling back to eager mode"
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
    rm -f "${SERVER_PID_FILE}"
    : > "${SERVER_LOG}"
    launch_vllm_server "eager"
    wait_for_server_ready
  else
    exit 1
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

wait -n "${SERVER_PID}" "${CLIENT_PID}"

