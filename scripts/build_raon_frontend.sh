#!/usr/bin/env bash
# Build Raon-SpeechChat frontend static export (required by gateway).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"

FRONTEND="${RAON_ROOT}/frontend-next"
OUT="${FRONTEND}/out"

if [[ ! -d "$FRONTEND" ]]; then
  echo "ERROR: Raon demo not found at $RAON_ROOT"
  echo "  git clone https://github.com/krafton-ai/Raon-SpeechChat-Demo.git third_party/Raon-SpeechChat-Demo"
  exit 1
fi

if [[ -f "$OUT/index.html" ]]; then
  echo "Frontend already built: $OUT (skip rebuild)"
  exit 0
fi

# Prefer nvm npm when system npm is missing.
if ! command -v npm >/dev/null 2>&1; then
  for _npm in \
    "$HOME/.nvm/versions/node/v24.18.0/bin" \
    "$HOME/.nvm/versions/node"/*/bin
  do
    if [[ -x "${_npm}/npm" ]]; then
      export PATH="${_npm}:$PATH"
      break
    fi
  done
fi
if ! command -v npm >/dev/null 2>&1; then
  echo "ERROR: npm not found and no existing frontend export at $OUT/index.html"
  exit 1
fi

cd "$FRONTEND"
if [[ ! -d node_modules ]]; then
  echo "Installing frontend dependencies..."
  npm install
fi

echo "Building Raon frontend static export..."
npm run export

if [[ ! -f "$OUT/index.html" ]]; then
  echo "ERROR: frontend export missing at $OUT/index.html"
  exit 1
fi
echo "Frontend ready: $OUT"
