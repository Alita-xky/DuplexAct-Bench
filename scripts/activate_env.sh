#!/usr/bin/env bash
# Activate fd-benchmark conda env and path variables.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"
# shellcheck disable=SC1091
source "$ROOT/scripts/use_network_turbo.sh"

if [[ -f "$FD_BENCH_ENV/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$FD_BENCH_ENV/bin/activate"
elif [[ -f "$FD_BENCH_ENV/activate" ]]; then
  # shellcheck disable=SC1091
  source "$FD_BENCH_ENV/activate"
elif [[ -f "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}" ]]; then
  # shellcheck disable=SC1091
  source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
  conda activate "$FD_BENCH_ENV" 2>/dev/null || true
fi

export FD_BENCH_ROOT="$ROOT"
mkdir -p \
  "$TMPDIR" \
  "$PIP_CACHE_DIR" \
  "${PIP_BUILD_DIR:-$FD_BENCH_CACHE/pip-build}" \
  "${VLLM_WHEEL_DIR:-$FD_BENCH_CACHE/wheels/vllm}" \
  "${VLLM_DEPS_DIR:-$FD_BENCH_CACHE/wheels/vllm-deps}" \
  2>/dev/null || true
cd "$ROOT"
