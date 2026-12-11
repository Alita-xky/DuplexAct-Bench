#!/usr/bin/env bash
# Start the ASR HTTP service used by the scoring steps (default 127.0.0.1:8003).
# Uses $QWEN3_ASR_DIR/server.py with its .venv when that exists (the paper's setup); otherwise the
# reference service scripts/qwen3_asr_server.py (Qwen3-ASR-0.6B through transformers) with
# $ASR_PY / $FD_PY / python3. ASR_GPU selects the card (CUDA or Ascend).
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
SERVICE_DIR="${QWEN3_ASR_DIR:-$REPO/third_party/qwen3_asr_service}"
HOST="${ASR_HOST:-127.0.0.1}"
PORT="${ASR_PORT:-8003}"
GPU="${ASR_GPU:-0}"
LOG_DIR="${LOG_DIR:-$REPO/.cache/logs}"
mkdir -p "$LOG_DIR"
PID_FILE="$LOG_DIR/qwen3_asr.pid"
LOG_FILE="$LOG_DIR/qwen3_asr.log"

if [[ -f "$SERVICE_DIR/server.py" && -x "$SERVICE_DIR/.venv/bin/python" ]]; then
  PY="$SERVICE_DIR/.venv/bin/python"; APP_DIR="$SERVICE_DIR"; APP="server:app"
  export ASR_LOCAL_DIR="${ASR_LOCAL_DIR:-$SERVICE_DIR/models/Qwen3-ASR-0.6B}"
  export ASR_MODEL="${ASR_MODEL:-Qwen/Qwen3-ASR-0.6B}"
  export ASR_GPU_MEMORY_UTILIZATION="${ASR_GPU_MEMORY_UTILIZATION:-0.35}"
  export ASR_MAX_MODEL_LEN="${ASR_MAX_MODEL_LEN:-8192}"
else
  PY="${ASR_PY:-${FD_PY:-python3}}"; APP_DIR="$REPO/scripts"; APP="qwen3_asr_server:app"
  export ASR_MODEL="${ASR_MODEL:-Qwen/Qwen3-ASR-0.6B-hf}"
fi

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "Already running pid=$(cat "$PID_FILE") port=$PORT"
  exit 0
fi

export CUDA_VISIBLE_DEVICES="$GPU" ASCEND_RT_VISIBLE_DEVICES="$GPU"
export ASR_HOST="$HOST" ASR_PORT="$PORT"

cd "$APP_DIR"
nohup "$PY" -m uvicorn "$APP" --host "$HOST" --port "$PORT" \
  >"$LOG_FILE" 2>&1 < /dev/null &
echo $! >"$PID_FILE"
echo "Started ASR pid=$(cat "$PID_FILE") card=$GPU $HOST:$PORT ($APP_DIR/$APP)"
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
