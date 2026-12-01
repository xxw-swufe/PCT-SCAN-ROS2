#!/usr/bin/env bash
# Headless 1F-to-6F PCT C++ A* smoke test for the stitched 6-story building.
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$SCRIPT_DIR/_pct_scan_env.sh"
PROJECT_ROOT="$PCT_SCAN_PROJECT_ROOT"
TOMOGRAM="$PROJECT_ROOT/assets/building_6f_1f/tomogram/building_6f_1f_ros2.pickle"
ROUTE_OUTPUT="$PROJECT_ROOT/assets/building_6f_1f/routes/1f_to_6f.csv"

if [[ ! -e "$TOMOGRAM" ]]; then
  echo "[building-6f-1f-astar] Missing tomogram: $TOMOGRAM" >&2
  exit 2
fi

exec ros2 run pct_scan_bridge pct_route_smoke \
  --tomogram "$TOMOGRAM" \
  --output "$ROUTE_OUTPUT" \
  --start 0.0 0.5 0.0 \
  --goal 0.0 0.5 19.9 \
  --snap-radius 10 \
  --preferred-clearance 0.28 \
  --clearance-cost 10.0 \
  --astar-step-cost-weight 0.8 \
  --require-cross-floor \
  --min-height-gain 18.0 \
  "$@"
