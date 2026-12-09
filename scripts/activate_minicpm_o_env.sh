#!/usr/bin/env bash
# Activate MiniCPM-o Demo venv and project paths.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"
# shellcheck disable=SC1091
source "$ROOT/scripts/use_network_turbo.sh"

if [[ -f "$MINICPM_O_VENV/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$MINICPM_O_VENV/bin/activate"
else
  echo "WARN: MiniCPM-o venv missing at $MINICPM_O_VENV — run: cd $MINICPM_O_ROOT && bash install.sh"
fi

export FD_BENCH_ROOT="$ROOT"
export HF_HOME="${HF_HOME:-$FD_BENCH_CACHE/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export PYTHONPATH="${MINICPM_O_ROOT}:${PYTHONPATH:-}"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$HF_HOME" 2>/dev/null || true
cd "$MINICPM_O_ROOT"
