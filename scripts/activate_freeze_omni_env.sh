#!/usr/bin/env bash
# Activate freeze-omni conda env and path variables for Freeze-Omni server.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"
# shellcheck disable=SC1091
source "$ROOT/scripts/use_network_turbo.sh"

if [[ -f "$FREEZE_OMNI_ENV/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$FREEZE_OMNI_ENV/bin/activate"
elif [[ -f "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}" ]]; then
  # shellcheck disable=SC1091
  source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
  conda activate "$FREEZE_OMNI_ENV" 2>/dev/null || true
fi

export FD_BENCH_ROOT="$ROOT"
export PYTHONPATH="${FREEZE_OMNI_ROOT}:${PYTHONPATH:-}"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" 2>/dev/null || true
cd "$ROOT"
