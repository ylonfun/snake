#!/usr/bin/env bash
set -u
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$ROOT/.venv/Scripts/python.exe"
if [[ ! -x "$PYTHON" ]]; then
  printf '%s\n' 'DYNAMIC: FAILURE — project Python is missing'
  exit 1
fi
exec "$PYTHON" "$ROOT/.codeartsdoer/plans/snake3d-web/runtime_checks.py" "$@"