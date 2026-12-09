#!/usr/bin/env bash
# Install MiniCPM-o Demo venv (work around librosa pin in minicpmo-utils).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEMO="${MINICPM_O_ROOT:-$ROOT/third_party/MiniCPM-o-Demo}"
PYTHON="${PYTHON:-python3.10}"
VENV="${DEMO}/.venv/base"
PIP="${VENV}/bin/pip"
PY="${VENV}/bin/python"

cd "$DEMO"
if [[ ! -x "$PY" ]]; then
  "$PYTHON" -m venv "$VENV"
fi
"$PIP" install -U pip wheel
"$PIP" install 'setuptools<82'

if ! "$PY" -c "import torch; assert torch.__version__.startswith('2.8')" 2>/dev/null; then
  "$PIP" install "torch==2.8.0" "torchaudio==2.8.0"
fi

# minicpmo-utils pins librosa==0.9.0; Demo requirements.txt asks >=0.10.2 — use 0.9.0.
"$PIP" install "librosa==0.9.0" "soundfile>=0.12.1"
"$PIP" install "transformers==4.51.0" "accelerate==1.12.0" "safetensors>=0.7.0"
"$PIP" install "minicpmo-utils[all]>=1.0.5"
"$PIP" install \
  "fastapi>=0.128.0" "uvicorn>=0.40.0" "httpx>=0.28.0" "websockets>=16.0" \
  "python-multipart" "markdown>=3.6" "Pygments>=2.18.0" \
  "PyYAML>=6.0" "pydantic>=2.11.0" "numpy>=2.2.0" "tqdm>=4.67.0"

"$PY" - <<'PY'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__)
import minicpmo  # noqa: F401
print("minicpmo OK")
PY
echo "MiniCPM-o env ready: $VENV"
