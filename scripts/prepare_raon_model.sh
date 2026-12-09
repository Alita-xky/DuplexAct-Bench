#!/usr/bin/env bash
# Download HF weights and export SGLang bundle for Raon-SpeechChat-9B.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/scripts/activate_raon_env.sh"

mkdir -p "$RAON_MODEL_DIR" "$RAON_HF_CACHE" "$RAON_SGLANG_BUNDLE"
LOG="${LOG_DIR}/prepare_raon_model.log"
echo "Preparing Raon model (log: $LOG)"

cd "$RAON_ROOT"
"$RAON_ENV/bin/python" scripts/prepare_model.py 2>&1 | tee "$LOG"

if [[ -f "$RAON_MODEL_PATH_FILE" ]]; then
  export MODEL_PATH="$(cat "$RAON_MODEL_PATH_FILE")"
fi

if [[ ! -f "$RAON_SGLANG_BUNDLE/text_model/config.json" ]]; then
  echo "ERROR: SGLang bundle missing under $RAON_SGLANG_BUNDLE"
  exit 1
fi
echo "Raon model ready: $MODEL_PATH"
