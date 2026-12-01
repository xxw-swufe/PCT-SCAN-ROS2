#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd -P)"
source "$PROJECT_ROOT/scripts/_pct_scan_env.sh"

ROBOT_IP="${ROBOT_IP:-10.243.252.50}"
ROBOT_USER="${ROBOT_USER:-unitree}"
BAG_NAME="${1:-}"

if [[ -z "$BAG_NAME" ]]; then
  echo "[MAP] Discovering latest bag on ${ROBOT_USER}@${ROBOT_IP}:~/bags/ ..."
  BAG_NAME="$(ssh -o BatchMode=yes -o ConnectTimeout=5 "${ROBOT_USER}@${ROBOT_IP}" 'ls -1t ~/bags 2>/dev/null | head -n 1')"
fi

if [[ -z "$BAG_NAME" ]]; then
  echo "[ERROR] No bag found! Pass bag name explicitly: $0 <BAG_NAME>"
  exit 1
fi

LOCAL_BAGS_DIR="$PROJECT_ROOT/dataset/real_world_bags"
mkdir -p "$LOCAL_BAGS_DIR"
LOCAL_BAG="$LOCAL_BAGS_DIR/$BAG_NAME"

echo "[1/5] Syncing $BAG_NAME from ${ROBOT_USER}@${ROBOT_IP}:~/bags/$BAG_NAME ..."
rsync -avz --progress -e "ssh -o BatchMode=yes" "${ROBOT_USER}@${ROBOT_IP}:~/bags/${BAG_NAME}/" "$LOCAL_BAG/"

echo "[2/5] Verifying bag sensor & controller integrity..."
python3 "$PROJECT_ROOT/tools/verify_bag_integrity.py" "$LOCAL_BAG"

echo "[3/5] Extracting calibrated 6-DOF PCD & odom trajectory..."
OUT_PCD="$PROJECT_ROOT/dataset/real_world_scene.pcd"
OUT_TRAJ="$PROJECT_ROOT/dataset/human_ground_truth_trajectory.csv"
OUT_TOMO="$PROJECT_ROOT/dataset/real_world_tomogram.pickle"

python3 "$PROJECT_ROOT/tools/extract_real_world_dataset.py" \
  --bag "$LOCAL_BAG" \
  --out-pcd "$OUT_PCD" \
  --out-traj "$OUT_TRAJ"

echo "[4/5] Generating Go2 3D Tomogram ($OUT_TOMO)..."
python3 "$PROJECT_ROOT/scripts/generate_pct_tomogram.py" \
  --input "$OUT_PCD" \
  --output "$OUT_TOMO" \
  --resolution 0.10 --ground-height -0.10 --slice-height 0.45 \
  --safe-margin 0.05 --inflation 0.04 --interval-min 0.40 --interval-free 0.55 --kernel-size 5 --force

echo "[5/5] Running AI Navigation Tuner & indexing replay timeline..."
bash "$PROJECT_ROOT/tools/run_ai_tuner.sh" "$OUT_TOMO" "$OUT_TRAJ"
python3 "$PROJECT_ROOT/tools/generate_comparison_plot.py"
python3 "$PROJECT_ROOT/tools/bag_replay_indexer.py" "$BAG_NAME"

echo "======================================================="
echo " [SUCCESS] Real-world map & Tomogram ready for Go2!"
echo "   PCD      : $OUT_PCD"
echo "   Tomogram : $OUT_TOMO"
echo "   Traj     : $OUT_TRAJ"
echo "======================================================="
