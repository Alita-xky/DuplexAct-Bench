#!/usr/bin/env bash
# Activate personaplex conda env, paths, and HuggingFace token.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"
# shellcheck disable=SC1091
source "$ROOT/scripts/use_network_turbo.sh"

if [[ -f "$ROOT/configs/personaplex.env.local" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/configs/personaplex.env.local"
fi

if [[ -f "$PERSONAPLEX_ENV/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$PERSONAPLEX_ENV/bin/activate"
elif [[ -f "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}" ]]; then
  # shellcheck disable=SC1091
  source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
  conda activate "$PERSONAPLEX_ENV" 2>/dev/null || true
fi

export FD_BENCH_ROOT="$ROOT"
export HF_HOME="${HF_HOME:-$FD_BENCH_CACHE/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$HF_HOME" 2>/dev/null || true
cd "$ROOT"
