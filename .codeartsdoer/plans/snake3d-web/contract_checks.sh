#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
PASSED=0
FAILED=0

pass() {
  PASSED=$((PASSED + 1))
  printf 'CHECK %s %s: PASS\n' "$1" "$2"
}

fail() {
  FAILED=$((FAILED + 1))
  printf 'CHECK %s %s: FAIL — %s\n' "$1" "$2" "$3"
}

check_file() {
  local id="$1" clause="$2" relative="$3"
  if [[ -f "$ROOT/$relative" ]]; then
    pass "$id" "$clause"
  else
    fail "$id" "$clause" "missing file $relative"
  fi
}

check_regex() {
  local id="$1" clause="$2" relative="$3" pattern="$4"
  if [[ ! -f "$ROOT/$relative" ]]; then
    fail "$id" "$clause" "missing file $relative"
  elif grep -n -m 1 -E -- "$pattern" "$ROOT/$relative" >/dev/null 2>&1; then
    pass "$id" "$clause"
  else
    fail "$id" "$clause" "pattern not found in $relative: $pattern"
  fi
}

check_absent() {
  local id="$1" clause="$2" relative="$3" pattern="$4"
  if [[ ! -f "$ROOT/$relative" ]]; then
    fail "$id" "$clause" "missing file $relative"
  elif grep -n -m 1 -E -i -- "$pattern" "$ROOT/$relative" >/dev/null 2>&1; then
    fail "$id" "$clause" "forbidden dependency found in $relative"
  else
    pass "$id" "$clause"
  fi
}

# C-SNAPSHOT@1 provider and T1 write_set.
check_file C-SNAPSHOT@1 provider-file snake3d/web_state.py
check_regex C-SNAPSHOT@1 scene-snapshot-function snake3d/web_state.py '^def scene_snapshot\('
check_regex C-SNAPSHOT@1 snapshot-state-type snake3d/web_state.py "[\"']type[\"'][[:space:]]*:[[:space:]]*[\"']state[\"']"
check_file C-WS@1 provider-file snake3d/webapp.py
check_file C-ENTRY@1 root-entry run_snake3d_web.py
check_file C-ENTRY@1 web-dependencies snake3d/requirements-web.txt

# C-WS@1 HTTP/WebSocket routes and client protocol vocabulary.
check_regex C-WS@1 create-app snake3d/webapp.py '^def create_app\('
check_regex C-WS@1 health-route snake3d/webapp.py "@[A-Za-z_][A-Za-z0-9_]*\.get\([\"']/api/health[\"']"
check_regex C-WS@1 index-route snake3d/webapp.py "@[A-Za-z_][A-Za-z0-9_]*\.get\([\"']/[\"']"
check_regex C-WS@1 websocket-route snake3d/webapp.py "@[A-Za-z_][A-Za-z0-9_]*\.websocket\([\"']/ws[\"']"
check_regex C-WS@1 static-files snake3d/webapp.py 'StaticFiles'
check_regex C-WS@1 environment-provider snake3d/webapp.py 'Snake3DEnv'
check_regex C-WS@1 client-action-message snake3d/web/app.js "[\"']action[\"']"
check_regex C-WS@1 client-reset-message snake3d/web/app.js "[\"']reset[\"']"

# C-SCENE@1 provider, exact public method names, and fixed Three.js version.
check_file C-SCENE@1 scene-file snake3d/web/scene.js
check_file C-SCENE@1 index-file snake3d/web/index.html
check_file C-SCENE@1 style-file snake3d/web/style.css
check_regex C-SCENE@1 exported-class snake3d/web/scene.js '^export class SnakeScene'
check_regex C-SCENE@1 constructor snake3d/web/scene.js '^[[:space:]]*constructor\([[:space:]]*container[[:space:]]*\)'
check_regex C-SCENE@1 update snake3d/web/scene.js '^[[:space:]]*update\([[:space:]]*state[[:space:]]*\)'
check_regex C-SCENE@1 toggle-camera snake3d/web/scene.js '^[[:space:]]*toggleCamera\([[:space:]]*\)'
check_regex C-SCENE@1 set-camera-mode snake3d/web/scene.js '^[[:space:]]*setCameraMode\([[:space:]]*mode[[:space:]]*\)'
check_regex C-SCENE@1 update-camera snake3d/web/scene.js '^[[:space:]]*updateCamera\([[:space:]]*dtSeconds[[:space:]]*,[[:space:]]*pressedKeys[[:space:]]*\)'
check_regex C-SCENE@1 resize snake3d/web/scene.js '^[[:space:]]*resize\([[:space:]]*\)'
check_regex C-SCENE@1 dispose snake3d/web/scene.js '^[[:space:]]*dispose\([[:space:]]*\)'
check_regex C-SCENE@1 readonly-camera-mode snake3d/web/scene.js '^[[:space:]]*get cameraMode\([[:space:]]*\)'
check_regex C-SCENE@1 orbit-controls snake3d/web/scene.js 'OrbitControls'
check_regex C-SCENE@1 import-map snake3d/web/index.html "type=[\"']importmap[\"']"
check_regex C-SCENE@1 three-version snake3d/web/index.html 'three@0\.170\.0'

for id in scene-container connection status captures health energy fatigue zone camera-mode pause-button reset-button camera-button; do
  check_regex C-SCENE@1 "dom-$id" snake3d/web/index.html "id=[\"']$id[\"']"
done

# T3 write_set and C-ENTRY@1 command-line/dependency surface.
check_file C-SCENE@1 app-consumer snake3d/web/app.js
check_file C-SCENE@1 controls-consumer snake3d/web/controls.js
check_regex C-ENTRY@1 main-function snake3d/webapp.py '^def main\('
check_regex C-ENTRY@1 host-option snake3d/webapp.py "[\"']--host[\"']"
check_regex C-ENTRY@1 port-option snake3d/webapp.py "[\"']--port[\"']"
check_regex C-ENTRY@1 no-browser-option snake3d/webapp.py "[\"']--no-browser[\"']"
check_regex C-ENTRY@1 default-host snake3d/webapp.py '127\.0\.0\.1'
check_regex C-ENTRY@1 default-port snake3d/webapp.py '8000'
check_regex C-ENTRY@1 browser-open snake3d/webapp.py 'webbrowser\.open'
check_regex C-ENTRY@1 uvicorn-server snake3d/webapp.py 'uvicorn\.run'
check_regex C-ENTRY@1 root-imports-main run_snake3d_web.py 'from snake3d\.webapp import main'
check_regex C-ENTRY@1 root-calls-main run_snake3d_web.py '^[[:space:]]*main\(\)'
for package in numpy gymnasium mujoco fastapi uvicorn; do
  check_regex C-ENTRY@1 "dependency-$package" snake3d/requirements-web.txt "^[[:space:]]*$package([<>=~!;[:space:]]|$)"
done
check_absent C-ENTRY@1 lightweight-dependencies snake3d/requirements-web.txt '^[[:space:]]*(torch|stable-baselines3|glfw)([<>=~!;[:space:]]|$)'
check_file C-ENTRY@1 desktop-entry-preserved run_snake3d.py
check_file C-ENTRY@1 training-entry-preserved snake3d/train_ppo.py

# NEEDS_DYNAMIC_VERIFICATION: C-SNAPSHOT@1 exact payload, finite native values, wxyz order, read-only serialization.
# NEEDS_DYNAMIC_VERIFICATION: C-WS@1 action/reset behavior, invalid-input zero-step, response order, done replay, per-connection isolation and cleanup.
# NEEDS_DYNAMIC_VERIFICATION: C-SCENE@1 rendering, camera behavior, six-way movement, safe pre-first-frame calls and dispose.
# NEEDS_DYNAMIC_VERIFICATION: R2/R3 browser keyboard, 100 ms submission, pause, reset, HUD, disconnect and no implicit reconnect.
# NEEDS_DYNAMIC_VERIFICATION: C-ENTRY@1 real startup, browser suppression, occupied-port error and shutdown cleanup.
# NEEDS_DYNAMIC_VERIFICATION: R5 no camera permission or gesture recognizer; absence is not inferred from unrelated names.

printf 'SUMMARY: %d passed, %d failed\n' "$PASSED" "$FAILED"
[[ "$FAILED" -eq 0 ]]