#!/usr/bin/env bash
# Activate DuplexCascade conda env and path variables.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"

CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
if [[ -f "$CONDA_SH" ]]; then
  # shellcheck disable=SC1091
  source "$CONDA_SH"
  conda activate "$DUPLEX_CASCADE_ENV" 2>/dev/null || true
elif [[ -f "$DUPLEX_CASCADE_ENV/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$DUPLEX_CASCADE_ENV/bin/activate"
fi

export PYTHONPATH="${DUPLEX_CASCADE_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME HF_HUB_CACHE
