#!/usr/bin/env bash
# Record (+ timing-score) one trial with any config, e.g. a plug-in model (release addition;
# generic version of scripts/run_with_<model>.sh, without the conda activation).
# usage: scripts/run_trial.sh configs/my_model.yaml data/<behaviour>/<subset>/trials/<id>.json [--score-only]
# Uses $PYTHON (default python3) and sources configs/<config name>.env.local (for X_bc_noidle.yaml
# also configs/X.env.local) when it exists.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:?config yaml required}"
TRIAL="${2:?trial json required}"
MODE="${3:-}"
cd "$ROOT"
CONFIG_DIR="$(cd "$(dirname "$CONFIG")" && pwd)"
if [[ "$CONFIG_DIR" != "$ROOT/configs" ]]; then
  # the recorder resolves trial audio paths (data/...) against the parent of the config folder
  echo "ERROR: put the config in $ROOT/configs/ (got $CONFIG)" >&2
  exit 2
fi
STEM="$(basename "${CONFIG%.yaml}")"
for ENV_LOCAL in "$ROOT/configs/$STEM.env.local" "$ROOT/configs/${STEM%_bc_noidle}.env.local"; do
  if [[ -f "$ENV_LOCAL" ]]; then
    # shellcheck disable=SC1090
    source "$ENV_LOCAL"
    break
  fi
done
ARGS=(--config "$CONFIG" --trial "$TRIAL")
if [[ "$MODE" == "--score-only" ]]; then
  ARGS+=(--score-only)
else
  ARGS+=(--record-only)
fi
"${PYTHON:-python3}" -m fd_benchmark.cli "${ARGS[@]}"
