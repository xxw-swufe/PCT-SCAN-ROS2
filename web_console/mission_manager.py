"""Live ROS 2 mission bridge, auto episode recorder, and offline multi-bag tuner."""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MISSION_BAGS_DIR = PROJECT_ROOT / "dataset" / "mission_bags"
TRAINING_EXPORTS_DIR = PROJECT_ROOT / "dataset" / "training_exports"
LEARNED_PARAMS_JSON = PROJECT_ROOT / "dataset" / "learned_live_global_params.json"
LEARNED_PARAMS_YAML = PROJECT_ROOT / "dataset" / "learned_live_global_params.yaml"

MISSION_BAGS_DIR.mkdir(parents=True, exist_ok=True)
TRAINING_EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Ensure pct_scan_bridge is importable even if launched directly
_bridge_pkg = PROJECT_ROOT / "install" / "pct_scan_bridge" / "lib" / "python3.10" / "site-packages"
_bridge_src = PROJECT_ROOT / "src" / "integration" / "pct_scan_bridge"
for _p in (str(_bridge_pkg), str(_bridge_src)):
    if _p not in sys.path and os.path.isdir(_p):
        sys.path.insert(0, _p)

try:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from geometry_msgs.msg import Point, PoseStamped, Twist
    from nav_msgs.msg import OccupancyGrid, Odometry, Path as RosPath
    from rcl_interfaces.msg import Log
    from sensor_msgs.msg import Joy, PointCloud2
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Empty
    from visualization_msgs.msg import Marker
    ROS2_AVAILABLE = True
except Exception as _exc:  # pragma: no cover - degraded mode when ROS env missing
    ROS2_AVAILABLE = False
    _ROS2_IMPORT_ERROR = str(_exc)


def _rle_encode_grid(arr: np.ndarray) -> List[int]:
    """Run-length encode flat int8 occupancy grid [val, count, ...] for compact JSON."""
    flat = np.asarray(arr, dtype=np.int8).ravel()
    if flat.size == 0:
        return []
    changes = np.nonzero(flat[1:] != flat[:-1])[0] + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [flat.size]))
    counts = ends - starts
    vals = flat[starts]
    out: List[int] = []
    for v, c in zip(vals.tolist(), counts.tolist()):
        out.append(int(v))
        out.append(int(c))
    return out


def _compute_min_clearance(robot_xy: Tuple[float, float], pts_xy: List[List[float]]) -> float:
    if not pts_xy:
        return 1.5
    arr = np.asarray(pts_xy, dtype=np.float32)
    dists = np.hypot(arr[:, 0] - robot_xy[0], arr[:, 1] - robot_xy[1])
    valid = dists[dists >= 0.18]
    if valid.size == 0:
        return 1.5
    return float(np.min(valid))


class LiveMissionManager:
    """Thread-safe ROS 2 bridge for Web click-to-navigate, recording, and episode tuning."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = Path(project_root)
        self.bags_dir = self.project_root / "dataset" / "mission_bags"
        self.bags_dir.mkdir(parents=True, exist_ok=True)

        self.lock = threading.Lock()
        self.auto_record: bool = True
        self.ros_ready: bool = False
        self.ros_error: str = "" if ROS2_AVAILABLE else f"ROS2 unavailable: {_ROS2_IMPORT_ERROR}"

        # Live telemetry snapshots
        self.odom: Optional[Dict[str, float]] = None
        self.odom_time: float = 0.0
        self.cloud_xy: List[List[float]] = []
        self.cloud_3d_sample: Optional[np.ndarray] = None
        self.pct_path: List[List[float]] = []
        self.optimal_list: List[List[float]] = []
        self.cmd_vel: List[float] = [0.0, 0.0, 0.0]
        self.stick: List[float] = [0.0, 0.0, 0.0, 0.0]
        self.rc_keys: int = 0
        self.trail: deque = deque(maxlen=400)
        self.logs: deque = deque(maxlen=40)

        self.costmap_meta: Optional[Dict[str, Any]] = None
        self.costmap_arr: Optional[np.ndarray] = None
        self.costmap_rle: List[int] = []
        self.costmap_seq: int = 0

        # Active navigation mission state
        self.active_ep: Optional[Dict[str, Any]] = None
        self.last_ep_summary: Optional[Dict[str, Any]] = None

        self._node = None
        self._goal_pub = None
        self._cancel_pub = None
        self._cmd_pub = None
        self._map_reset_pub = None
        self._last_cloud_ts = 0.0
        self._last_frame_ts = 0.0

        if ROS2_AVAILABLE:
            threading.Thread(target=self._ros_spin_thread, daemon=True).start()

    def _ros_spin_thread(self) -> None:  # pragma: no cover - integration tested
        try:
            if not rclpy.ok():
                rclpy.init()
            node = rclpy.create_node("go2_web_mission_bridge")
            self._node = node

            sensor_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
            latched_qos = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )

            self._goal_pub = node.create_publisher(PoseStamped, "/move_base_simple/goal", 10)
            self._cancel_pub = node.create_publisher(Empty, "/planning/cancel", 10)
            self._cmd_pub = node.create_publisher(Twist, "/cmd_vel", 10)
            self._map_reset_pub = node.create_publisher(Empty, "/global_costmap/reset", 10)

            node.create_subscription(Odometry, "/go2_real/odom", self._on_odom, sensor_qos)
            node.create_subscription(PointCloud2, "/go2_real/cloud_world", self._on_cloud, sensor_qos)
            node.create_subscription(OccupancyGrid, "/global_costmap", self._on_costmap, latched_qos)
            node.create_subscription(RosPath, "/pct_path", self._on_pct_path, latched_qos)
            node.create_subscription(Marker, "/optimal_list", self._on_optimal_list, latched_qos)
            node.create_subscription(PoseStamped, "/move_base_simple/goal", self._on_goal, 10)
            node.create_subscription(Joy, "/go2_real/rc", self._on_rc, sensor_qos)
            node.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
            node.create_subscription(Log, "/rosout", self._on_rosout, 50)

            node.create_timer(0.20, self._watchdog_cb)

            executor = SingleThreadedExecutor()
            executor.add_node(node)
            self.ros_ready = True
            executor.spin()
        except Exception as exc:
            self.ros_error = str(exc)
            self.ros_ready = False

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        vx = msg.twist.twist.linear.x
        vy = msg.twist.twist.linear.y
        wz = msg.twist.twist.angular.z
        v = math.hypot(vx, vy)
        now = time.time()

        with self.lock:
            if (
                self.odom is not None
                and math.hypot(float(p.x) - self.odom["x"], float(p.y) - self.odom["y"]) > 2.5
            ):
                self.trail.clear()
                self.costmap_arr = None
                self.costmap_meta = None
                self.costmap_rle = []
                self.costmap_seq += 1
            self.odom = {
                "x": round(float(p.x), 3),
                "y": round(float(p.y), 3),
                "z": round(float(p.z), 3),
                "yaw": round(float(yaw), 4),
                "v": round(float(v), 3),
                "wz": round(float(wz), 3),
            }
            self.odom_time = now
            if not self.trail or math.hypot(p.x - self.trail[-1][0], p.y - self.trail[-1][1]) > 0.08:
                self.trail.append([round(float(p.x), 3), round(float(p.y), 3)])

    def _on_cloud(self, msg: PointCloud2) -> None:
        now = time.time()
        if now - self._last_cloud_ts < 0.18:
            return
        self._last_cloud_ts = now

        pts = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
        if pts.size == 0:
            return
        if pts.dtype.names is not None:
            xyz = np.column_stack([pts["x"], pts["y"], pts["z"]]).astype(np.float32)
        else:
            xyz = np.asarray(pts, dtype=np.float32).reshape(-1, 3)

        with self.lock:
            oz = self.odom["z"] if self.odom else 0.38
        floor_z = oz - 0.38
        obs = xyz[(xyz[:, 2] >= floor_z + 0.12) & (xyz[:, 2] <= floor_z + 0.90)]
        if len(obs) == 0:
            obs = xyz
        step = max(1, len(obs) // 500)
        sampled = obs[::step]
        xy_list = [[round(float(r[0]), 2), round(float(r[1]), 2)] for r in sampled]
        with self.lock:
            self.cloud_xy = xy_list
            self.cloud_3d_sample = sampled

    def _on_costmap(self, msg: OccupancyGrid) -> None:
        w, h = int(msg.info.width), int(msg.info.height)
        arr = np.asarray(msg.data, dtype=np.int8).reshape((h, w))
        rle = _rle_encode_grid(arr)
        meta = {
            "width": w,
            "height": h,
            "resolution": round(float(msg.info.resolution), 4),
            "origin_x": round(float(msg.info.origin.position.x), 3),
            "origin_y": round(float(msg.info.origin.position.y), 3),
        }
        with self.lock:
            self.costmap_meta = meta
            self.costmap_arr = arr
            self.costmap_rle = rle
            self.costmap_seq += 1

    def _on_pct_path(self, msg: RosPath) -> None:
        pts = [[round(p.pose.position.x, 3), round(p.pose.position.y, 3)] for p in msg.poses]
        with self.lock:
            self.pct_path = pts
            if self.active_ep is not None and len(pts) >= 2:
                self.active_ep["no_path_count"] = 0
                self.active_ep["no_path_first_ts"] = None

    def _on_optimal_list(self, msg: Marker) -> None:
        if not msg.points:
            return
        pts = [[round(p.x, 3), round(p.y, 3)] for p in msg.points]
        with self.lock:
            self.optimal_list = pts

    def _on_rc(self, msg: Joy) -> None:
        axes = [round(float(a), 3) for a in (list(msg.axes) + [0.0] * 4)[:4]]
        keys = int(msg.buttons[0]) if msg.buttons else 0
        with self.lock:
            self.stick = axes
            self.rc_keys = keys

    def _on_cmd_vel(self, msg: Twist) -> None:
        with self.lock:
            self.cmd_vel = [round(float(msg.linear.x), 3), round(float(msg.linear.y), 3), round(float(msg.angular.z), 3)]

    def _on_rosout(self, msg: Log) -> None:
        if not any(k in msg.name for k in ("scan_planner", "bspline", "path_searching", "live_global_planner", "closed_loop")):
            return
        if msg.level < 30:
            return
        entry = f"[{msg.name}] {msg.msg}"
        now = time.time()
        with self.lock:
            self.logs.append(entry)
            if self.active_ep is not None:
                self.active_ep["errors"].append(entry)
                if any(f in msg.msg for f in ("Replan failed 1000", "EMERGENCY_STOP")):
                    self.active_ep["plan_fail_hit"] = True
                elif "could not find route" in msg.msg:
                    self.active_ep["no_path_count"] += 1
                    if self.active_ep["no_path_first_ts"] is None:
                        self.active_ep["no_path_first_ts"] = now
                    elif (
                        self.active_ep["no_path_count"] >= 6
                        and (now - self.active_ep["no_path_first_ts"]) >= 3.0
                    ):
                        self.active_ep["plan_fail_hit"] = True

    def _on_goal(self, msg: PoseStamped) -> None:
        gx, gy = float(msg.pose.position.x), float(msg.pose.position.y)
        now = time.time()
        with self.lock:
            ep = self.active_ep
            if (
                ep is not None
                and (now - ep["start_time"]) < 2.0
                and abs(ep["goal_xy"][0] - gx) < 0.02
                and abs(ep["goal_xy"][1] - gy) < 0.02
            ):
                return
        self._start_or_rotate_episode(gx, gy)

    def _start_or_rotate_episode(self, gx: float, gy: float) -> Dict[str, Any]:
        # Close previous active episode if still running
        if self.active_ep is not None:
            self._finalize_episode("PREEMPTED")

        now = time.time()
        ep_id = time.strftime("ep_%Y%m%d_%H%M%S", time.localtime(now))
        ep_dir = self.bags_dir / ep_id
        # Avoid duplicate name within same second
        suffix = 1
        while ep_dir.exists():
            ep_dir = self.bags_dir / f"{ep_id}_{suffix}"
            suffix += 1
        ep_dir.mkdir(parents=True, exist_ok=True)
        ep_id = ep_dir.name

        with self.lock:
            start_xy = [self.odom["x"], self.odom["y"]] if self.odom else [0.0, 0.0]
            record_bag = self.auto_record

        bag_proc = None
        bag_dir = ep_dir / "bag"
        if record_bag:
            topics = [
                "/go2_real/odom",
                "/go2_real/cloud",
                "/go2_real/cloud_world",
                "/go2_real/rc",
                "/move_base_simple/goal",
                "/pct_path",
                "/global_costmap",
                "/planning/bspline",
                "/optimal_list",
                "/cmd_vel",
                "/rosout",
            ]
            cmd = (
                f"source {self.project_root}/scripts/_pct_scan_env.sh && "
                f"exec ros2 bag record -o '{bag_dir}' " + " ".join(topics)
            )
            bag_proc = subprocess.Popen(
                cmd,
                shell=True,
                executable="/bin/bash",
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )

        with self.lock:
            self.active_ep = {
                "id": ep_id,
                "dir": ep_dir,
                "bag_dir": bag_dir,
                "bag_proc": bag_proc,
                "recording": bool(record_bag),
                "start_time": now,
                "start_xy": start_xy,
                "goal_xy": [round(gx, 3), round(gy, 3)],
                "frames": [],
                "errors": [],
                "plan_fail_hit": False,
                "no_path_count": 0,
                "no_path_first_ts": None,
                "reached_since": None,
                "progress_anchor_time": now,
                "progress_anchor_xy": list(start_xy),
                "min_dist_m": 999.0,
                "min_clearance_m": 9.9,
                "traj_len_m": 0.0,
                "last_odom_xy": list(start_xy),
            }
            return self.active_ep

    def _watchdog_cb(self) -> None:  # pragma: no cover - integration tested
        now = time.time()
        outcome_to_finish: Optional[str] = None

        with self.lock:
            ep = self.active_ep
            if ep is None:
                return

            elapsed = now - ep["start_time"]
            if self.odom:
                ox, oy, oz, oyaw = self.odom["x"], self.odom["y"], self.odom["z"], self.odom["yaw"]
                v, wz = self.odom["v"], self.odom["wz"]
                dist = math.hypot(ep["goal_xy"][0] - ox, ep["goal_xy"][1] - oy)
                ep["min_dist_m"] = min(ep["min_dist_m"], dist)
                step_d = math.hypot(ox - ep["last_odom_xy"][0], oy - ep["last_odom_xy"][1])
                ep["traj_len_m"] += step_d
                ep["last_odom_xy"] = [ox, oy]

                clr = _compute_min_clearance((ox, oy), self.cloud_xy)
                ep["min_clearance_m"] = min(ep["min_clearance_m"], clr)

                # Capture compact 5 Hz frame for zero-wait web replay
                if now - self._last_frame_ts >= 0.18:
                    self._last_frame_ts = now
                    ep["frames"].append({
                        "t": round(elapsed, 2),
                        "pose": [ox, oy, oz, oyaw],
                        "v": v,
                        "wz": wz,
                        "stick": list(self.stick),
                        "clearance": round(clr, 3),
                        "cloud": self.cloud_xy[:220],
                    })

                if dist <= 0.35:
                    if ep["reached_since"] is None:
                        ep["reached_since"] = now
                    elif now - ep["reached_since"] >= 0.4:
                        outcome_to_finish = "SUCCESS"
                else:
                    ep["reached_since"] = None

                if any(abs(a) > 0.08 for a in self.stick) or self.rc_keys != 0:
                    outcome_to_finish = "RC_OVERRIDE"
                elif ep["plan_fail_hit"]:
                    outcome_to_finish = "PLAN_FAIL"
                else:
                    moved = math.hypot(ox - ep["progress_anchor_xy"][0], oy - ep["progress_anchor_xy"][1])
                    if moved >= 0.15:
                        ep["progress_anchor_xy"] = [ox, oy]
                        ep["progress_anchor_time"] = now
                    elif elapsed > 10.0 and (now - ep["progress_anchor_time"]) > 8.0 and dist > 0.45:
                        outcome_to_finish = "STUCK"

        if outcome_to_finish is not None:
            self._finalize_episode(outcome_to_finish)

    def _finalize_episode(self, outcome: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            ep = self.active_ep
            if ep is None:
                return None
            self.active_ep = None
            costmap_meta = dict(self.costmap_meta) if self.costmap_meta else None
            costmap_arr = self.costmap_arr.copy() if self.costmap_arr is not None else None
            pct_path_snap = list(self.pct_path)

        bag_proc = ep.get("bag_proc")
        if bag_proc is not None and bag_proc.poll() is None:
            try:
                os.killpg(os.getpgid(bag_proc.pid), signal.SIGINT)
                bag_proc.wait(timeout=4)
            except Exception:
                try:
                    os.killpg(os.getpgid(bag_proc.pid), signal.SIGKILL)
                except Exception:
                    pass

        ep_dir: Path = ep["dir"]
        duration_s = round(time.time() - ep["start_time"], 2)
        frames = ep["frames"]

        if costmap_arr is not None and costmap_meta is not None:
            np.savez_compressed(
                ep_dir / "costmap_snapshot.npz",
                grid=costmap_arr,
                meta=np.array([
                    costmap_meta["width"],
                    costmap_meta["height"],
                    costmap_meta["resolution"],
                    costmap_meta["origin_x"],
                    costmap_meta["origin_y"],
                ], dtype=np.float64),
            )

        meta = {
            "id": ep["id"],
            "outcome": outcome,
            "recorded_bag": bool(ep["recording"] and ep["bag_dir"].exists()),
            "bag_dir": str(ep["bag_dir"]) if ep["recording"] else "",
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ep["start_time"])),
            "duration_sec": duration_s,
            "start_xy": ep["start_xy"],
            "goal_xy": ep["goal_xy"],
            "final_xy": ep["last_odom_xy"],
            "min_dist_to_goal_m": round(float(ep["min_dist_m"]), 3),
            "traj_len_m": round(float(ep["traj_len_m"]), 3),
            "min_clearance_m": round(float(ep["min_clearance_m"]), 3),
            "frame_count": len(frames),
            "errors": ep["errors"][-15:],
            "has_costmap_snapshot": costmap_arr is not None,
        }
        with open(ep_dir / "episode_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        replay_doc = {
            "bag_name": ep["id"],
            "outcome": outcome,
            "duration_sec": duration_s,
            "fps": 5,
            "total_frames": len(frames),
            "start_xy": ep["start_xy"],
            "goal_xy": ep["goal_xy"],
            "pct_path": pct_path_snap,
            "frames": frames,
        }
        with open(ep_dir / "replay.json", "w", encoding="utf-8") as f:
            json.dump(replay_doc, f)

        with self.lock:
            self.last_ep_summary = meta
        return meta

    def set_auto_record(self, enabled: bool) -> Dict[str, Any]:
        with self.lock:
            self.auto_record = bool(enabled)
            return {"auto_record": self.auto_record}

    def send_goal(self, x: float, y: float, yaw: float = 0.0, record: Optional[bool] = None) -> Dict[str, Any]:
        if not self.ros_ready or self._goal_pub is None:
            raise RuntimeError(self.ros_error or "ROS 2 live bridge is not ready")
        if record is not None:
            with self.lock:
                self.auto_record = bool(record)

        ep = self._start_or_rotate_episode(float(x), float(y))
        if ep.get("recording"):
            time.sleep(0.35)

        msg = PoseStamped()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.header.frame_id = "world"
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.position.z = 0.38
        msg.pose.orientation.z = math.sin(0.5 * yaw)
        msg.pose.orientation.w = math.cos(0.5 * yaw)
        self._goal_pub.publish(msg)
        return {"status": "sent", "goal": [round(x, 3), round(y, 3)], "yaw": round(yaw, 3)}

    def cancel_navigation(self) -> Dict[str, Any]:
        if self.ros_ready:
            if self._cancel_pub is not None:
                self._cancel_pub.publish(Empty())
            if self._cmd_pub is not None:
                self._cmd_pub.publish(Twist())
        with self.lock:
            self.pct_path = []
            self.optimal_list = []
        meta = self._finalize_episode("CANCELED")
        return {"status": "canceled", "episode": meta}

    def clear_map(self) -> Dict[str, Any]:
        if self.ros_ready and self._map_reset_pub is not None:
            self._map_reset_pub.publish(Empty())
        with self.lock:
            self.costmap_arr = None
            self.costmap_meta = None
            self.costmap_rle = []
            self.costmap_seq += 1
            self.trail.clear()
            self.pct_path = []
            self.optimal_list = []
        return {"status": "cleared", "costmap_seq": self.costmap_seq}

    def get_live_state(self, since_map_seq: int = -1) -> Dict[str, Any]:
        now = time.time()
        with self.lock:
            ep = self.active_ep
            ep_info = None
            if ep is not None:
                ep_info = {
                    "id": ep["id"],
                    "recording": ep["recording"],
                    "elapsed_sec": round(now - ep["start_time"], 1),
                    "goal_xy": ep["goal_xy"],
                    "start_xy": ep["start_xy"],
                }
            payload: Dict[str, Any] = {
                "ros_ready": self.ros_ready,
                "ros_error": self.ros_error,
                "odom_online": bool(self.odom is not None and (now - self.odom_time) < 2.0),
                "auto_record": self.auto_record,
                "odom": self.odom,
                "cloud_xy": self.cloud_xy,
                "pct_path": self.pct_path,
                "optimal_list": self.optimal_list,
                "cmd_vel": self.cmd_vel,
                "stick": self.stick,
                "trail": list(self.trail),
                "logs": list(self.logs)[-10:],
                "active_episode": ep_info,
                "last_episode": self.last_ep_summary,
                "costmap_seq": self.costmap_seq,
            }
            if self.costmap_meta is not None and since_map_seq != self.costmap_seq:
                payload["costmap"] = {
                    **self.costmap_meta,
                    "rle": self.costmap_rle,
                }
        return payload

    def list_episodes(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for meta_file in sorted(self.bags_dir.glob("ep_*/episode_meta.json"), reverse=True):
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    items.append(json.load(f))
            except Exception:
                continue
        return items

    def get_episode_replay(self, ep_id: str) -> Dict[str, Any]:
        ep_dir = self.bags_dir / ep_id
        replay_file = ep_dir / "replay.json"
        if not replay_file.exists():
            raise FileNotFoundError(f"Episode replay not found: {ep_id}")
        with open(replay_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        snap_file = ep_dir / "costmap_snapshot.npz"
        if snap_file.exists():
            npz = np.load(snap_file)
            grid = npz["grid"]
            w, h, res, ox, oy = npz["meta"].tolist()
            data["costmap"] = {
                "width": int(w),
                "height": int(h),
                "resolution": float(res),
                "origin_x": float(ox),
                "origin_y": float(oy),
                "rle": _rle_encode_grid(grid),
            }
        return data

    def delete_episode(self, ep_id: str) -> bool:
        import shutil
        ep_dir = self.bags_dir / ep_id
        if ep_dir.exists() and ep_dir.is_dir():
            shutil.rmtree(ep_dir)
            return True
        return False


def evaluate_and_tune_missions(bags_dir: Path = MISSION_BAGS_DIR) -> Dict[str, Any]:
    """Evaluate candidate global A* parameter sets offline across all recorded mission snapshots."""
    from pct_scan_bridge.live_global_planner import Global2DOccupancyMapper, plan_global_route

    ep_dirs = sorted(bags_dir.glob("ep_*"))
    test_cases = []
    for d in ep_dirs:
        meta_path = d / "episode_meta.json"
        snap_path = d / "costmap_snapshot.npz"
        if not (meta_path.exists() and snap_path.exists()):
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            npz = np.load(snap_path)
            grid = npz["grid"]
            w, h, res, ox, oy = npz["meta"].tolist()
            test_cases.append({
                "id": meta["id"],
                "outcome": meta.get("outcome", "UNKNOWN"),
                "start_xy": tuple(meta["start_xy"]),
                "final_xy": tuple(meta.get("final_xy", meta["start_xy"])),
                "goal_xy": tuple(meta["goal_xy"]),
                "grid": grid,
                "width": int(w),
                "height": int(h),
                "res": float(res),
                "ox": float(ox),
                "oy": float(oy),
            })
        except Exception:
            continue

    if not test_cases:
        return {
            "success": False,
            "message": "暂无包含实时地图快照的任务包可训练，请先勾选“自动录包”执行至少 1 次网页/RViz 导航任务。",
            "episode_count": 0,
        }

    candidates = [
        {"name": "当前默认配置", "robot_radius": 0.25, "preferred_clearance": 0.50, "clearance_weight": 1.5, "unknown_cost_weight": 2.6},
        {"name": "脱困增强型 (紧凑半径+高未知代价)", "robot_radius": 0.22, "preferred_clearance": 0.45, "clearance_weight": 1.8, "unknown_cost_weight": 3.4},
        {"name": "宽裕稳健型 (高裕度+强居中)", "robot_radius": 0.26, "preferred_clearance": 0.60, "clearance_weight": 2.4, "unknown_cost_weight": 3.0},
        {"name": "窄门穿行型 (贴合足端+低障碍惩罚)", "robot_radius": 0.20, "preferred_clearance": 0.40, "clearance_weight": 1.2, "unknown_cost_weight": 2.8},
    ]

    results = []
    for cfg in candidates:
        passed = 0
        recovered_failures = 0
        total_failures = 0
        clearances = []
        ep_details = []

        for tc in test_cases:
            mapper = Global2DOccupancyMapper(
                map_size_m=tc["width"] * tc["res"],
                resolution=tc["res"],
                origin_x=tc["ox"],
                origin_y=tc["oy"],
            )
            grid = tc["grid"]
            mapper.observed = grid != -1
            mapper.log_odds = np.where(grid == 100, 1.5, np.where(grid == 0, -1.0, 0.0)).astype(np.float32)

            # Evaluate from the point where previous episode ended/stuck (or start) -> goal
            eval_start = tc["final_xy"] if tc["outcome"] in ("STUCK", "PLAN_FAIL", "RC_OVERRIDE") else tc["start_xy"]
            route, mode = plan_global_route(
                mapper,
                eval_start,
                tc["goal_xy"],
                robot_radius_m=cfg["robot_radius"],
                preferred_clearance_m=cfg["preferred_clearance"],
                clearance_weight=cfg["clearance_weight"],
                unknown_cost_weight=cfg["unknown_cost_weight"],
            )
            ok = route is not None and len(route) >= 2
            if ok:
                passed += 1
                occ = mapper.observed & (mapper.log_odds > 0.55)
                if np.any(occ):
                    from scipy.ndimage import distance_transform_edt
                    dist_map = distance_transform_edt(~occ) * mapper.resolution
                    pts_clr = []
                    for rx, ry in route:
                        ix, iy = mapper.world_to_grid(rx, ry)
                        if mapper.in_bounds(ix, iy):
                            pts_clr.append(float(dist_map[iy, ix]))
                    if pts_clr:
                        clearances.append(min(pts_clr))
            if tc["outcome"] in ("STUCK", "PLAN_FAIL", "RC_OVERRIDE"):
                total_failures += 1
                if ok:
                    recovered_failures += 1
            ep_details.append({"id": tc["id"], "prev_outcome": tc["outcome"], "offline_pass": ok, "mode": mode})

        pass_rate = passed / len(test_cases)
        avg_min_clr = float(np.mean(clearances)) if clearances else 0.0
        # Composite score: prioritize pass rate, then failure recovery, then safety clearance
        score = pass_rate * 100.0 + (recovered_failures * 10.0) + min(avg_min_clr, 0.6) * 15.0
        results.append({
            **cfg,
            "passed": passed,
            "total": len(test_cases),
            "pass_rate_pct": round(pass_rate * 100.0, 1),
            "recovered_failures": recovered_failures,
            "total_failures": total_failures,
            "avg_min_clearance_m": round(avg_min_clr, 3),
            "score": round(score, 2),
            "episodes": ep_details,
        })

    results.sort(key=lambda r: r["score"], reverse=True)
    best = results[0]
    baseline = next((r for r in results if r["name"] == "当前默认配置"), results[-1])

    learned_payload = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "episode_count": len(test_cases),
        "best_config": {k: best[k] for k in ("name", "robot_radius", "preferred_clearance", "clearance_weight", "unknown_cost_weight")},
        "baseline_pass_rate_pct": baseline["pass_rate_pct"],
        "best_pass_rate_pct": best["pass_rate_pct"],
        "candidates": results,
    }
    LEARNED_PARAMS_JSON.write_text(json.dumps(learned_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    yaml_text = (
        "live_global_planner:\n"
        "  ros__parameters:\n"
        f"    robot_radius: {best['robot_radius']}\n"
        f"    preferred_clearance: {best['preferred_clearance']}\n"
        f"    clearance_weight: {best['clearance_weight']}\n"
        f"    unknown_cost_weight: {best['unknown_cost_weight']}\n"
    )
    LEARNED_PARAMS_YAML.write_text(yaml_text, encoding="utf-8")

    return {"success": True, **learned_payload}


def apply_learned_params(project_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Push learned parameters to running live_global_planner (if active) and confirm YAML."""
    if not LEARNED_PARAMS_JSON.exists():
        return {"success": False, "message": "尚未运行离线多包寻优，请先点击训练/寻优。"}
    data = json.loads(LEARNED_PARAMS_JSON.read_text(encoding="utf-8"))
    best = data["best_config"]
    live_applied = []
    for k in ("robot_radius", "preferred_clearance", "clearance_weight", "unknown_cost_weight"):
        cmd = (
            f"source {project_root}/scripts/_pct_scan_env.sh && "
            f"ros2 param set /live_global_planner {k} {best[k]}"
        )
        res = subprocess.run(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=4)
        if res.returncode == 0:
            live_applied.append(k)
    return {
        "success": True,
        "best_config": best,
        "yaml_path": str(LEARNED_PARAMS_YAML),
        "live_params_updated": live_applied,
        "message": (
            f"已写入 {LEARNED_PARAMS_YAML.name}"
            + (f" 并热更新在线节点参数 ({len(live_applied)} 项)" if live_applied else "（将在下次启动实机导航时自动加载）")
        ),
    }


def export_training_npz(bags_dir: Path = MISSION_BAGS_DIR) -> Dict[str, Any]:
    """Export recorded episode trajectories and local clouds into an NPZ dataset for IL/DAgger."""
    poses, goals, vels, sticks, outcomes, ep_ids = [], [], [], [], [], []
    for d in sorted(bags_dir.glob("ep_*")):
        replay_file = d / "replay.json"
        if not replay_file.exists():
            continue
        try:
            doc = json.loads(replay_file.read_text(encoding="utf-8"))
            goal = doc.get("goal_xy", [0.0, 0.0])
            outcome = doc.get("outcome", "UNKNOWN")
            for fr in doc.get("frames", []):
                poses.append(fr["pose"])
                goals.append(goal)
                vels.append([fr.get("v", 0.0), fr.get("wz", 0.0)])
                sticks.append(fr.get("stick", [0.0, 0.0, 0.0, 0.0]))
                outcomes.append(outcome)
                ep_ids.append(d.name)
        except Exception:
            continue

    if not poses:
        return {"success": False, "message": "暂无可导出的任务帧数据", "sample_count": 0}

    out_path = TRAINING_EXPORTS_DIR / "go2_nav_episodes.npz"
    np.savez_compressed(
        out_path,
        poses=np.asarray(poses, dtype=np.float32),
        goals=np.asarray(goals, dtype=np.float32),
        vels=np.asarray(vels, dtype=np.float32),
        sticks=np.asarray(sticks, dtype=np.float32),
        outcomes=np.asarray(outcomes),
        episode_ids=np.asarray(ep_ids),
    )
    return {"success": True, "sample_count": len(poses), "output_path": str(out_path)}
