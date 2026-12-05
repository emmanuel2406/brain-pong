#!/usr/bin/env bash
# Serve biocompute pong on http://localhost:8000. All simulation runs in the
# browser (Web Worker); this only serves static files.
#   ./run.sh            serve web/
#   ./run.sh --rebuild  regenerate web/culture.json with BL-1 first
set -euo pipefail
cd "$(dirname "$0")"
PORT="${PORT:-8000}"

if [ "${1:-}" = "--rebuild" ] || [ ! -f web/culture.json ]; then
  if [ ! -d vendor/bl1 ]; then
    git clone --depth 1 https://github.com/m9h/bl1.git vendor/bl1
  fi
  if [ ! -x .venv/bin/python ]; then
    uv venv .venv --python 3.12
    # non-editable install: macOS can flag editable .pth files as hidden, which Python skips
    uv pip install --python .venv/bin/python ./vendor/bl1
  fi
  .venv/bin/python -m server.export_culture
fi

echo "biocompute pong -> http://localhost:${PORT}"
exec python3 -m http.server "${PORT}" --bind 127.0.0.1 --directory web
