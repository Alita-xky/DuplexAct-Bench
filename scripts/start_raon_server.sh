#!/usr/bin/env bash
# Start Raon-SpeechChat-9B (Docker if daemon available, else native conda env).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/configs/paths.env"

if docker info >/dev/null 2>&1; then
  exec bash "$ROOT/scripts/start_raon_server_docker.sh" "$@"
fi

echo "Docker daemon unavailable — using native deployment."
if [[ ! -d "$RAON_ENV" ]]; then
  echo "Installing Raon env (first time)..."
  bash "$ROOT/scripts/install_raon_env.sh"
fi
exec bash "$ROOT/scripts/start_raon_server_native.sh" "$@"
