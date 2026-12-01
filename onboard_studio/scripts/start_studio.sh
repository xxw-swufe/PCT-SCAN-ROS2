#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STUDIO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PORT="${GO2_STUDIO_PORT:-8088}"
BG_MODE=0

for arg in "$@"; do
  case "$arg" in
    --bg|-d) BG_MODE=1 ;;
    --fg) BG_MODE=0 ;;
    --port=*) PORT="${arg#*=}" ;;
    -h|--help)
      echo "Usage: $0 [--bg|-d] [--fg] [--port=8088]"
      exit 0
      ;;
  esac
done

mkdir -p "${STUDIO_ROOT}/logs" "${STUDIO_ROOT}/data" "${STUDIO_ROOT}/data/missions"

# Source ROS 2 (Go2 Foxy preferred, fallback to Humble on PC)
set +u
if [ -f /opt/ros/foxy/setup.bash ]; then
  source /opt/ros/foxy/setup.bash
elif [ -f /opt/ros/humble/setup.bash ]; then
  source /opt/ros/humble/setup.bash
fi

if [ -f /home/unitree/cyclonedds_ws/install/setup.bash ]; then
  source /home/unitree/cyclonedds_ws/install/setup.bash
fi

if [ -f "${STUDIO_ROOT}/ros2_ws/install/setup.bash" ]; then
  source "${STUDIO_ROOT}/ros2_ws/install/setup.bash"
fi
set -u

if [ -f /home/unitree/cyclonedds_ws/cyclonedds.xml ]; then
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export CYCLONEDDS_URI=/home/unitree/cyclonedds_ws/cyclonedds.xml
fi

export GO2_STUDIO_ROOT="${STUDIO_ROOT}"
export GO2_STUDIO_PORT="${PORT}"
export PYTHONUNBUFFERED=1

# Stop any prior studio process cleanly
bash "${SCRIPT_DIR}/stop_studio.sh" >/dev/null 2>&1 || true

# Detect LAN IP for phone access hint
LAN_IP="$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -E '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$' | grep -v '^127\.' | grep -v '^172\.17\.' | grep -v '^192\.168\.123\.' | head -n 1 || true)"
if [ -z "${LAN_IP}" ]; then
  LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || echo '127.0.0.1')"
fi

LOG_FILE="${STUDIO_ROOT}/logs/studio_web.log"
PID_FILE="${STUDIO_ROOT}/logs/studio_web.pid"

if [ "${BG_MODE}" -eq 1 ]; then
  nohup python3 "${STUDIO_ROOT}/app.py" --host 0.0.0.0 --port "${PORT}" > "${LOG_FILE}" 2>&1 < /dev/null &
  NEW_PID=$!
  echo "${NEW_PID}" > "${PID_FILE}"

  # Wait up to 8s for HTTP readiness
  READY=0
  for _ in $(seq 1 16); do
    if ! kill -0 "${NEW_PID}" 2>/dev/null; then
      echo "[ERROR] Go2 Nav Studio exited early! Last logs:"
      tail -n 30 "${LOG_FILE}" || true
      exit 1
    fi
    if curl -fsS --max-time 1 "http://127.0.0.1:${PORT}/api/status" >/dev/null 2>&1; then
      READY=1
      break
    fi
    sleep 0.5
  done

  echo "============================================================"
  echo " Go2 Nav Studio 已在后台启动 (PID: ${NEW_PID})"
  echo " 手机/电脑浏览器访问:  http://${LAN_IP}:${PORT}"
  echo " 日志路径:             ${LOG_FILE}"
  echo " 停止命令:             bash ${SCRIPT_DIR}/stop_studio.sh"
  echo "============================================================"
  if [ "${READY}" -ne 1 ]; then
    echo "[WARN] 服务进程已运行，但 8 秒内未收到 HTTP 响应，请检查日志。"
  fi
else
  echo "============================================================"
  echo " Go2 Nav Studio 前台启动中..."
  echo " 手机/电脑浏览器访问:  http://${LAN_IP}:${PORT}"
  echo " 按 Ctrl+C 退出"
  echo "============================================================"
  exec python3 "${STUDIO_ROOT}/app.py" --host 0.0.0.0 --port "${PORT}"
fi
