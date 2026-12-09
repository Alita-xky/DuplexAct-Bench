#!/usr/bin/env bash
# Activate raon_demo conda env and path variables.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"

if [[ -f "$ROOT/configs/personaplex.env.local" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/configs/personaplex.env.local"
fi

CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
if [[ -f "$CONDA_SH" ]]; then
  # shellcheck disable=SC1091
  source "$CONDA_SH"
  conda activate "$RAON_ENV" 2>/dev/null || true
elif [[ -f "$RAON_ENV/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$RAON_ENV/bin/activate"
fi

export PYTHONPATH="${RAON_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-$FD_BENCH_CACHE/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export RAON_SGLANG_BUNDLE_DIR="${RAON_SGLANG_BUNDLE}"
export RAON_HF_CACHE_DIR="${RAON_HF_CACHE}"
export RAON_MODEL_PATH_FILE="${RAON_MODEL_DIR}/.model_path"
export MODEL_PATH="${MODEL_PATH:-$RAON_SGLANG_BUNDLE}"
export HF_MODEL_ID="${HF_MODEL_ID:-$RAON_HF_REPO}"
export FD_GPU_IDS="${FD_GPU_IDS:-$RAON_GPU}"
export FD_MAX_SESSIONS_PER_GPU="${FD_MAX_SESSIONS_PER_GPU:-$RAON_MAX_SESSIONS_PER_GPU}"
export RAY_ADDRESS="${RAY_ADDRESS:-ray://127.0.0.1:${RAON_RAY_CLIENT_PORT}}"
# Ray AF_UNIX sockets must stay under 107 bytes; project .cache/tmp paths are too long.
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/ray-${USER:-raon}}"
mkdir -p "$RAY_TMPDIR"
export TMPDIR="$RAY_TMPDIR"
