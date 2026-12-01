#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STUDIO_SRC="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${STUDIO_SRC}/.." && pwd)"

GO2_IP="10.243.252.50"
GO2_USER="unitree"
REMOTE_DIR="/home/unitree/go2_nav_studio"
REBUILD_ROS=0
DO_START=0

for arg in "$@"; do
  case "$arg" in
    --rebuild) REBUILD_ROS=1 ;;
    --start) DO_START=1 ;;
    --user=*) GO2_USER="${arg#*=}" ;;
    -h|--help)
      echo "Usage: $0 [GO2_IP] [--rebuild] [--start]"
      exit 0
      ;;
    *)
      if [[ "$arg" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        GO2_IP="$arg"
      fi
      ;;
  esac
done

REMOTE="${GO2_USER}@${GO2_IP}"
echo "[deploy] Target: ${REMOTE}:${REMOTE_DIR}"

ssh -o BatchMode=yes "${REMOTE}" "mkdir -p '${REMOTE_DIR}/data/missions' '${REMOTE_DIR}/logs' '${REMOTE_DIR}/scripts' '${REMOTE_DIR}/static'"

# Sync studio backend, frontend, and scripts (preserve remote data/, logs/, ros2_ws/)
rsync -az --delete \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude 'data/' \
  --exclude 'logs/' \
  --exclude 'ros2_ws/' \
  "${STUDIO_SRC}/" "${REMOTE}:${REMOTE_DIR}/"

# Seed initial learned global planner parameters if absent on robot
if [ -f "${REPO_ROOT}/dataset/learned_live_global_params.yaml" ]; then
  ssh -o BatchMode=yes "${REMOTE}" "test -f '${REMOTE_DIR}/data/learned_live_global_params.yaml'" || \
    scp -q "${REPO_ROOT}/dataset/learned_live_global_params.yaml" "${REMOTE}:${REMOTE_DIR}/data/learned_live_global_params.yaml"
fi

ssh -o BatchMode=yes "${REMOTE}" "chmod +x '${REMOTE_DIR}/scripts/'*.sh '${REMOTE_DIR}/app.py'"

if [ "${REBUILD_ROS}" -eq 1 ]; then
  echo "[deploy] Syncing ROS 2 packages and rebuilding on Go2..."
  ssh -o BatchMode=yes "${REMOTE}" "mkdir -p '${REMOTE_DIR}/ros2_ws/src/planner' '${REMOTE_DIR}/ros2_ws/src/integration'"
  rsync -az --delete --exclude '__pycache__/' --exclude '.pytest_cache/' "${REPO_ROOT}/src/planner/" "${REMOTE}:${REMOTE_DIR}/ros2_ws/src/planner/"
  rsync -az --delete --exclude '__pycache__/' --exclude '.pytest_cache/' "${REPO_ROOT}/src/integration/pct_scan_bridge/" "${REMOTE}:${REMOTE_DIR}/ros2_ws/src/integration/pct_scan_bridge/"
  ssh -o BatchMode=yes "${REMOTE}" \
    "source /opt/ros/foxy/setup.bash && cd '${REMOTE_DIR}/ros2_ws' && colcon build --parallel-workers 4 --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF"
fi

if [ "${DO_START}" -eq 1 ]; then
  echo "[deploy] Starting Go2 Nav Studio in background on ${GO2_IP}..."
  ssh -o BatchMode=yes "${REMOTE}" "bash '${REMOTE_DIR}/scripts/start_studio.sh' --bg"
fi

echo "[deploy] Done! Phone URL: http://${GO2_IP}:8088"
