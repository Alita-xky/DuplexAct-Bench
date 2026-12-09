#!/usr/bin/env bash
# Activate vita_demo conda env and path variables for VITA-1.5 server.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"
# shellcheck disable=SC1091
source "$ROOT/scripts/use_network_turbo.sh"

if [[ -f "$VITA_ENV/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$VITA_ENV/bin/activate"
elif [[ -f "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}" ]]; then
  # shellcheck disable=SC1091
  source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
  conda activate "$VITA_ENV" 2>/dev/null || true
fi

export FD_BENCH_ROOT="$ROOT"
export PYTHONPATH="${VITA_ROOT}:${PYTHONPATH:-}"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" 2>/dev/null || true
cd "$VITA_ROOT"
