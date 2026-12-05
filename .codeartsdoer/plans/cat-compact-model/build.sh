#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
"$ROOT/.venv/Scripts/python.exe" -m compileall -q "$ROOT/snake3d" "$ROOT/demo_pursuit.py"
node --check "$ROOT/snake3d/web/scene.js"