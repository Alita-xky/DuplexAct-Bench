#!/usr/bin/env bash
# Download DuplexCascade LoRA weights and ensure Qwen2-7B base is cached.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/scripts/activate_duplex_cascade_env.sh"

mkdir -p "$DUPLEX_CASCADE_MODEL_DIR" "$HF_HOME" "$LOG_DIR"
LOG="${LOG_DIR}/download_duplex_cascade.log"

echo "Downloading sbintuitions/DuplexCascade -> $DUPLEX_CASCADE_MODEL_DIR"
python - <<'PY' 2>&1 | tee "$LOG"
import os
from huggingface_hub import snapshot_download

model_dir = os.environ["DUPLEX_CASCADE_MODEL_DIR"]
repo = os.environ["DUPLEX_CASCADE_HF_REPO"]
path = snapshot_download(
    repo_id=repo,
    repo_type="model",
    local_dir=model_dir,
    local_dir_use_symlinks=False,
)
print("DuplexCascade weights:", path)
PY

if [[ ! -f "${EVAL_MODELS_DIR}/Qwen2-7B-Instruct/config.json" ]]; then
  echo "Downloading Qwen2-7B-Instruct base..."
  python - <<'PY' 2>&1 | tee -a "$LOG"
from huggingface_hub import snapshot_download
import os

path = snapshot_download(
    repo_id="Qwen/Qwen2-7B-Instruct",
    local_dir=os.environ["EVAL_MODELS_DIR"] + "/Qwen2-7B-Instruct",
    local_dir_use_symlinks=False,
)
print("Qwen2-7B-Instruct:", path)
PY
fi

echo "DuplexCascade weights ready."
