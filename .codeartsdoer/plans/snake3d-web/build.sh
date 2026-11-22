#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/Scripts/python.exe}"
LOG="$(mktemp)"
trap 'rm -f "$LOG"' EXIT

if [[ ! -x "$PYTHON" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON="$(command -v python3)"
  elif command -v python >/dev/null 2>&1; then
    PYTHON="$(command -v python)"
  else
    printf '%s\n' 'BUILD: FAILURE — Python interpreter not found'
    exit 1
  fi
fi

if ! "$PYTHON" -m compileall -q -f "$ROOT/snake3d" "$ROOT/run_snake3d_web.py" >"$LOG" 2>&1; then
  command cat "$LOG"
  printf '%s\n' 'BUILD: FAILURE — Python compileall failed'
  exit 1
fi

if ! command -v node >/dev/null 2>&1; then
  printf '%s\n' 'BUILD: FAILURE — Node.js not found for JavaScript syntax checks'
  exit 1
fi

for file in "$ROOT"/snake3d/web/*.js; do
  if ! node --check "$file" >"$LOG" 2>&1; then
    command cat "$LOG"
    printf 'BUILD: FAILURE — JavaScript syntax check failed: %s\n' "${file#$ROOT/}"
    exit 1
  fi
done

printf '%s\n' 'BUILD: SUCCESS'