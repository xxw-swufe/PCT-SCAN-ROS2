#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STUDIO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PID_FILE="${STUDIO_ROOT}/logs/studio_web.pid"
STOP_ALL=0

for arg in "$@"; do
  case "$arg" in
    --all|-a) STOP_ALL=1 ;;
  esac
done

# 1. Stop Flask web process by PID file
if [ -f "${PID_FILE}" ]; then
  OLD_PID="$(cat "${PID_FILE}" 2>/dev/null || true)"
  if [ -n "${OLD_PID}" ] && kill -0 "${OLD_PID}" 2>/dev/null; then
    kill -TERM "${OLD_PID}" 2>/dev/null || true
    for _ in $(seq 1 10); do
      kill -0 "${OLD_PID}" 2>/dev/null || break
      sleep 0.2
    done
    kill -KILL "${OLD_PID}" 2>/dev/null || true
  fi
  rm -f "${PID_FILE}"
fi

# 2. Fallback match on app.py path
pkill -TERM -f "${STUDIO_ROOT}/app.py" 2>/dev/null || true
sleep 0.3
pkill -KILL -f "${STUDIO_ROOT}/app.py" 2>/dev/null || true

# 3. Optional full stop of managed onboard services
if [ "${STOP_ALL}" -eq 1 ]; then
  echo "[stop_studio] Stopping managed onboard ROS 2 services..."
  for pat in \
    "onboard_go2_nav.launch.py" \
    "go2_onboard_bridge" \
    "live_global_planner" \
    "scan_planner_node" \
    "closed_loop_controller" \
    "pointlio_mapping" \
    "realsense2_camera_node"; do
    pkill -INT -f "${pat}" 2>/dev/null || true
  done
  sleep 1.0
  for pat in \
    "onboard_go2_nav.launch.py" \
    "go2_onboard_bridge" \
    "live_global_planner" \
    "scan_planner_node" \
    "closed_loop_controller" \
    "pointlio_mapping"; do
    pkill -TERM -f "${pat}" 2>/dev/null || true
  done
fi

echo "[stop_studio] Go2 Nav Studio stopped."
