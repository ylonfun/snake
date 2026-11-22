#!/usr/bin/env bash
set -u
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$ROOT/.codeartsdoer/plans/snake3d-web/contract_checks.sh" "$@"