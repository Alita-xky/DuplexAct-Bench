#!/usr/bin/env bash
# Start Freeze-Omni real-time demo server (HTTPS SocketIO).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/activate_freeze_omni_env.sh"

HOST="${FREEZE_OMNI_HOST:-0.0.0.0}"
PORT="${FREEZE_OMNI_PORT:-8081}"
GPU="${FREEZE_OMNI_GPU:-6}"
MAX_USERS="${FREEZE_OMNI_MAX_USERS:-1}"
LLM_EXEC_NUMS="${FREEZE_OMNI_LLM_EXEC_NUMS:-1}"
TIMEOUT="${FREEZE_OMNI_TIMEOUT:-600}"
MODEL_DIR="${FREEZE_OMNI_MODEL_DIR:-$EVAL_MODELS_DIR/freeze-omni/checkpoints/checkpoints}"
LLM_DIR="${FREEZE_OMNI_LLM_DIR:-$EVAL_MODELS_DIR/Qwen2-7B-Instruct}"

if [[ ! -d "$MODEL_DIR" ]] || [[ ! -f "$MODEL_DIR/server.json" ]]; then
  echo "ERROR: Freeze-Omni checkpoints not found at $MODEL_DIR"
  echo "  Run: bash scripts/download_freeze_omni_weights.sh"
  exit 1
fi

if [[ ! -d "$LLM_DIR" ]] || [[ ! -f "$LLM_DIR/config.json" ]]; then
  echo "ERROR: Qwen2-7B-Instruct not found at $LLM_DIR"
  echo "  Run: bash scripts/download_freeze_omni_weights.sh"
  exit 1
fi

LOG="${LOG_DIR}/freeze_omni_server.log"
PID_FILE="${LOG_DIR}/freeze_omni_server.pid"
mkdir -p "$LOG_DIR"

echo "Starting Freeze-Omni server (model=$MODEL_DIR llm=$LLM_DIR host=$HOST port=$PORT)"
echo "Log: $LOG"

cd "$FREEZE_OMNI_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"
PYTHON="${FREEZE_OMNI_ENV}/bin/python"
nohup "$PYTHON" bin/server.py \
  --model_path "$MODEL_DIR" \
  --llm_path "$LLM_DIR" \
  --ip "$HOST" \
  --port "$PORT" \
  --max_users "$MAX_USERS" \
  --llm_exec_nums "$LLM_EXEC_NUMS" \
  --timeout "$TIMEOUT" \
  --top_p 0.8 \
  --top_k 5 \
  --temperature 0.7 \
  >"$LOG" 2>&1 &
echo $! > "$PID_FILE"
echo "Freeze-Omni server PID $(cat "$PID_FILE") — loading models may take ~1 minute."
