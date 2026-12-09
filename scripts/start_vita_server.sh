#!/usr/bin/env bash
# Start VITA-1.5 real-time demo server (2 GPUs, HTTPS SocketIO).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/activate_vita_env.sh"

HOST="${VITA_HOST:-0.0.0.0}"
PORT="${VITA_PORT:-8082}"
GPUS="${VITA_GPUS:-5,6}"
MAX_USERS="${VITA_MAX_USERS:-1}"
MODEL_DIR="${VITA_DEMO_CKPT:-$VITA_ROOT/demo_VITA_ckpt}"

if [[ ! -d "$MODEL_DIR" ]] || [[ ! -f "$MODEL_DIR/config.json" ]]; then
  echo "ERROR: demo_VITA_ckpt not found at $MODEL_DIR"
  echo "  Run: bash scripts/download_vita_weights.sh"
  exit 1
fi

VAD_DIR="${VITA_VAD_DIR:-$VITA_ROOT/web_demo/wakeup_and_vad/resource}"
if [[ ! -f "$VAD_DIR/silero_vad.onnx" ]] || [[ ! -f "$VAD_DIR/silero_vad.jit" ]]; then
  echo "ERROR: Silero VAD files missing in $VAD_DIR"
  echo "  Run: bash scripts/download_vita_weights.sh"
  exit 1
fi

LOG="${LOG_DIR}/vita_server.log"
mkdir -p "$LOG_DIR"
echo "Starting VITA server (model=$MODEL_DIR gpus=$GPUS host=$HOST port=$PORT)"
echo "Log: $LOG"

cd "$VITA_ROOT"
IFS=',' read -r VITA_LLM_GPU_0 VITA_LLM_GPU_1 <<< "${VITA_GPUS:-5,6}"
export VITA_LLM_GPU_0="${VITA_LLM_GPU_0:-5}"
export VITA_LLM_GPU_1="${VITA_LLM_GPU_1:-6}"
export VITA_TTS_GPU="${VITA_TTS_GPU:-$VITA_LLM_GPU_1}"
unset CUDA_VISIBLE_DEVICES
export LD_PRELOAD="${LD_PRELOAD:-}${LD_PRELOAD:+:}${VITA_ENV}/lib/libiomp5.so"
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
PYTHON="${VITA_ENV}/bin/python"
nohup "$PYTHON" -m web_demo.server \
  --model_path "$MODEL_DIR" \
  --ip "$HOST" \
  --port "$PORT" \
  --max_users "$MAX_USERS" \
  >"$LOG" 2>&1 &
echo $! > "${LOG_DIR}/vita_server.pid"
echo "VITA server PID $(cat "${LOG_DIR}/vita_server.pid") — loading models may take several minutes."
