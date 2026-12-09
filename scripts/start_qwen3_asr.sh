#!/usr/bin/env bash
# Start Qwen3-ASR-0.6B HTTP service (default port 8003).
set -euo pipefail

SERVICE_DIR="${QWEN3_ASR_DIR:-$(cd "$(dirname "$0")/.." && pwd)/third_party/qwen3_asr_service}"
PY="${SERVICE_DIR}/.venv/bin/python"
HOST="${ASR_HOST:-127.0.0.1}"
PORT="${ASR_PORT:-8003}"
GPU="${ASR_GPU:-5}"
LOG_DIR="${LOG_DIR:-$(cd "$(dirname "$0")/.." && pwd)/.cache/logs}"
mkdir -p "$LOG_DIR"
PID_FILE="$LOG_DIR/qwen3_asr.pid"
LOG_FILE="$LOG_DIR/qwen3_asr.log"

if [[ ! -x "$PY" ]]; then
  echo "ERROR: missing venv python: $PY" >&2
  exit 1
fi

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "Already running pid=$(cat "$PID_FILE") port=$PORT"
  exit 0
fi

export CUDA_VISIBLE_DEVICES="$GPU"
export ASR_HOST="$HOST"
export ASR_PORT="$PORT"
export ASR_LOCAL_DIR="${ASR_LOCAL_DIR:-$SERVICE_DIR/models/Qwen3-ASR-0.6B}"
export ASR_MODEL="${ASR_MODEL:-Qwen/Qwen3-ASR-0.6B}"
export ASR_GPU_MEMORY_UTILIZATION="${ASR_GPU_MEMORY_UTILIZATION:-0.35}"
export ASR_MAX_MODEL_LEN="${ASR_MAX_MODEL_LEN:-8192}"

cd "$SERVICE_DIR"
nohup "$PY" -m uvicorn server:app --host "$HOST" --port "$PORT" \
  >"$LOG_FILE" 2>&1 &
echo $! >"$PID_FILE"
echo "Started Qwen3-ASR pid=$(cat "$PID_FILE") gpu=$GPU $HOST:$PORT"
echo "log: $LOG_FILE"

for i in $(seq 1 90); do
  if curl -fsS "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
    curl -sS "http://${HOST}:${PORT}/health"
    echo
    exit 0
  fi
  sleep 2
done
echo "ERROR: health check timed out; see $LOG_FILE" >&2
exit 1
