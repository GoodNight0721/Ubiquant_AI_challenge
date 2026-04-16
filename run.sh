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

python3.12 "${ROOT_DIR}/PythonProject/server.py" >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

python3.12 - "${CONTESTANT_PORT}" <<'PY'
import sys
import time
import urllib.error
import urllib.request

port = int(sys.argv[1])
url = f"http://127.0.0.1:{port}/healthz"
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

python3.12 "${ROOT_DIR}/PythonProject/client.py" >"${CLIENT_LOG}" 2>&1 &
CLIENT_PID=$!

wait -n "${SERVER_PID}" "${CLIENT_PID}"
