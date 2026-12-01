#!/usr/bin/env bash
# Launch PCT + SCAN RViz 3D multi-floor navigation demo for the 1F-6F building.
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$SCRIPT_DIR/_pct_scan_env.sh"
PROJECT_ROOT="$PCT_SCAN_PROJECT_ROOT"
TOMOGRAM="$PROJECT_ROOT/assets/building_6f_1f/tomogram/building_6f_1f_ros2.pickle"
PCD_MAP="$PROJECT_ROOT/assets/building_6f_1f/pcd/building_6f_1f_nav.pcd"

for required_path in "$TOMOGRAM" "$PCD_MAP"; do
  if [[ ! -e "$required_path" ]]; then
    echo "[pct-scan-building-6f-1f] Missing required path: $required_path" >&2
    exit 2
  fi
done

exec ros2 launch pct_scan_bridge building_pct_scan.launch.py \
  tomogram_path:="$TOMOGRAM" \
  pcd_map_file:="$PCD_MAP" \
  preferred_clearance:=0.28 \
  clearance_cost:=10.0 \
  astar_step_cost_weight:=0.8 \
  map_size_x:=95.0 \
  map_size_y:=30.0 \
  map_size_z:=26.0 \
  init_x:=0.0 \
  init_y:=0.5 \
  init_z:=0.4 \
  "$@"
