#!/usr/bin/env bash
# Download VITA-1.5 checkpoint, InternViT, and Silero VAD assets.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"
# shellcheck disable=SC1091
source "$ROOT/scripts/use_network_turbo.sh"

mkdir -p "$VITA_MODEL_DIR" "$VITA_INTERNVIT_DIR" "$VITA_VAD_DIR"

if ! command -v huggingface-cli >/dev/null 2>&1; then
  echo "Installing huggingface_hub CLI..."
  pip install -U "huggingface_hub[cli]"
fi

echo "Downloading VITA-MLLM/VITA-1.5 -> $VITA_MODEL_DIR"
huggingface-cli download VITA-MLLM/VITA-1.5 \
  --local-dir "$VITA_MODEL_DIR" \
  --local-dir-use-symlinks False

echo "Downloading OpenGVLab/InternViT-300M-448px -> $VITA_INTERNVIT_DIR"
huggingface-cli download OpenGVLab/InternViT-300M-448px \
  --local-dir "$VITA_INTERNVIT_DIR" \
  --local-dir-use-symlinks False

SILERO_ONNX="$VITA_VAD_DIR/silero_vad.onnx"
SILERO_JIT="$VITA_VAD_DIR/silero_vad.jit"
if [[ ! -f "$SILERO_ONNX" ]]; then
  echo "Downloading silero_vad.onnx"
  curl -L --connect-timeout 30 --max-time 300 \
    -o "$SILERO_ONNX" \
    "https://github.com/snakers4/silero-vad/raw/v4.0/files/silero_vad.onnx"
fi
if [[ ! -f "$SILERO_JIT" ]]; then
  echo "Downloading silero_vad.jit"
  curl -L --connect-timeout 30 --max-time 300 \
    -o "$SILERO_JIT" \
    "https://github.com/snakers4/silero-vad/raw/v4.0/files/silero_vad.jit"
fi

bash "$ROOT/scripts/prepare_vita_ckpt.sh"

echo "Done. Verify:"
ls -la "$VITA_DEMO_CKPT/config.json" "$VITA_DEMO_CKPT/origin_config.json"
ls -la "$SILERO_ONNX" "$SILERO_JIT"
