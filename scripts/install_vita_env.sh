#!/usr/bin/env bash
# Install VITA-1.5 demo conda env (vllm 0.5.5 + torch 2.4) and patch vLLM.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"

VITA_ENV="${VITA_ENV:-$HOME/envs/vita_demo}"
VITA_ROOT="${VITA_ROOT:-$ROOT/third_party/VITA}"
CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"

if [[ ! -d "$VITA_ROOT/web_demo" ]]; then
  echo "ERROR: VITA repo not found at $VITA_ROOT"
  echo "  Download: curl -L -o VITA-main.zip https://github.com/VITA-MLLM/VITA/archive/refs/heads/main.zip"
  exit 1
fi

if [[ ! -d "$VITA_ENV" ]]; then
  # shellcheck disable=SC1091
  source "$CONDA_SH"
  conda create -p "$VITA_ENV" python=3.10 -y
fi

PIP="$VITA_ENV/bin/pip"
PY="$VITA_ENV/bin/python"

"$PIP" install -U pip wheel

# PyTorch via pip cu121 (conda pytorch + pip vllm can break MKL symbols on this host).
"$PIP" install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
  --index-url https://download.pytorch.org/whl/cu121

REQ_FILTERED="$(mktemp)"
grep -v -E '^(torch|torchvision|torchaudio|pyaudio)==' \
  "$VITA_ROOT/web_demo/web_demo_requirements.txt" >"$REQ_FILTERED"

VLLM_WHEEL="${FD_BENCH_CACHE:-$ROOT/.cache}/pip/vllm-0.5.5-cp38-abi3-manylinux1_x86_64.whl"
if [[ -f "$VLLM_WHEEL" ]] && [[ "$(stat -c%s "$VLLM_WHEEL")" -ge 130000000 ]]; then
  "$PIP" install "$VLLM_WHEEL"
  grep -v -E '^vllm==' "$REQ_FILTERED" >"${REQ_FILTERED}.novllm"
  mv "${REQ_FILTERED}.novllm" "$REQ_FILTERED"
fi

"$PIP" install -r "$REQ_FILTERED"
rm -f "$REQ_FILTERED"
"$PIP" install flask==3.1.0 flask-socketio==5.5.0 cryptography==44.0.0 timm==1.0.12

# shellcheck disable=SC1091
source "$CONDA_SH"
conda install -p "$VITA_ENV" -y portaudio pyaudio -c conda-forge

# outlines pulls a broken empty pyairports wheel from PyPI; stub is enough for VITA inference.
SITE="$VITA_ENV/lib/python3.10/site-packages"
mkdir -p "$SITE/pyairports"
printf '%s\n' 'AIRPORT_LIST = []' >"$SITE/pyairports/airports.py"
touch "$SITE/pyairports/__init__.py"

VLLM_MODELS_DIR="$VITA_ENV/lib/python3.10/site-packages/vllm/model_executor/models"
mkdir -p "$VLLM_MODELS_DIR"
cp -f "$VITA_ROOT/web_demo/vllm_tools/vllm_file/"*.py "$VLLM_MODELS_DIR/"

"$PY" - <<'PY'
import importlib
import torch
import vllm
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("vllm", vllm.__version__)
importlib.import_module("vllm.model_executor.models.qwen2")
print("vllm qwen2 patch OK")
PY

echo "VITA env ready: $VITA_ENV"
