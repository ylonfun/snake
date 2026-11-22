#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
"$ROOT/.venv/Scripts/python.exe" -m compileall -q "$ROOT/snake3d"
node --check "$ROOT/snake3d/web/app.js"
node --check "$ROOT/snake3d/web/dashboard.js"