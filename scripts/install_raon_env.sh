#!/usr/bin/env bash
# Install Raon-SpeechChat native conda env (torch + sglang + ray + raon).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"

CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
if [[ ! -d "$RAON_ROOT" ]]; then
  echo "ERROR: Raon demo not found at $RAON_ROOT"
  exit 1
fi

if [[ ! -d "$RAON_ENV" ]]; then
  # shellcheck disable=SC1091
  source "$CONDA_SH"
  conda create -p "$RAON_ENV" python=3.11 -y
fi

PIP="$RAON_ENV/bin/pip"
PY="$RAON_ENV/bin/python"

"$PIP" install -U pip wheel setuptools

# Match upstream worker image: recent torch + sglang 0.5.9 (CUDA 12.x wheels).
"$PIP" install torch==2.5.1 torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu124

"$PIP" install -r "$RAON_ROOT/requirements.txt"
"$PIP" install -r "$RAON_ROOT/requirements.gateway.txt"
"$PIP" install sglang==0.5.9 huggingface_hub
"$PIP" install --no-deps speechbrain==1.0.1 python-dotenv soundfile
"$PIP" install hyperpyyaml
"$PIP" install "raon @ git+https://github.com/krafton-ai/Raon-Speech.git"

# SpeechBrain import warmup (same as Dockerfile.worker).
"$PY" - <<'PY'
import torchaudio
setattr(torchaudio, "list_audio_backends", getattr(torchaudio, "list_audio_backends", lambda: []))
setattr(torchaudio, "set_audio_backend", getattr(torchaudio, "set_audio_backend", lambda _backend: None))
from speechbrain.inference.speaker import EncoderClassifier  # noqa: F401
print("speechbrain ok")
PY

"$PY" - <<'PY'
import ray, sglang, torch
print("ray", ray.__version__)
print("sglang", sglang.__version__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
PY

echo "Raon env ready: $RAON_ENV"
