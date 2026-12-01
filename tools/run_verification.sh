#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd -P)"

# 1. Kill any existing nodes
pkill -9 -f "scan_planner_node|bridge_node|map_pub|odom_visualization|robot_state_publisher|open_loop_controller" 2>/dev/null || true
sleep 1

# 2. Source environment
source "$PROJECT_ROOT/scripts/_pct_scan_env.sh"

# 3. Launch monitor in background first or start demo
echo "[RUNNER] Starting headless Building demo..."
"$PROJECT_ROOT/scripts/launch_pct_scan_building.sh" \
  use_rviz:=false \
  plan_on_startup:=true \
  publish_tomogram:=false \
  enable_interactive_markers:=false > "$PROJECT_ROOT/tools_verify.log" 2>&1 &
LAUNCH_PID=$!

cleanup() {
  echo "[RUNNER] Cleaning up launch process (PID $LAUNCH_PID)..."
  kill -INT "$LAUNCH_PID" 2>/dev/null || true
  sleep 1
  pkill -9 -f "scan_planner_node|bridge_node|map_pub|odom_visualization|robot_state_publisher|open_loop_controller" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[RUNNER] Launch started (PID $LAUNCH_PID). Running verification monitor..."
python3 "$PROJECT_ROOT/tools/verify_pct_scan.py"

echo "[RUNNER] Verification finished."
