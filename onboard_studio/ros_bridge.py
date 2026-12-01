"""Onboard ROS 2 bridge & mission episode recorder (Foxy & Humble compatible).

Runs directly on the Go2 Orin (or dev PC) with zero SSH hops:
- Subscribes to /go2_real/* (falling back to /utlidar/robot_odom), /global_costmap,
  /pct_path, /optimal_list, /cmd_vel, /rosout, /lf/sportmodestate, /lf/lowstate, /wirelesscontroller
- Publishes /move_base_simple/goal, /planning/cancel, /cmd_vel, /global_costmap/reset,
  /go2_real/gait_cmd, and direct /api/sport/request (ClassicWalk 2049 & StopMove 1003)
- Records per-goal mission bags & compact 5Hz replay JSONs for offline replay/tuning.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped, Twist
    from nav_msgs.msg import OccupancyGrid, Odometry, Path as RosPath
    from rcl_interfaces.msg import Log
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Joy, PointCloud2
    from std_msgs.msg import Empty, String
    from visualization_msgs.msg import Marker

    ROS2_AVAILABLE = True
except Exception as _exc:  # pragma: no cover
    ROS2_AVAILABLE = False
    _ROS2_IMPORT_ERROR = str(_exc)
else:
    _ROS2_IMPORT_ERROR = ""

try:
    from unitree_api.msg import Request as SportRequest
    from unitree_go.msg import LowState, SportModeState, WirelessController
except Exception:
    SportRequest = None
    LowState = None
    SportModeState = None
    WirelessController = None


SPORT_STATE_NAMES = {
    100: "灵动步态",
    1001: "阻尼",
    1002: "站立锁定",
    1004: "蹲下",
    1006: "特殊动作",
    1007: "坐下",
    1013: "平衡站立",
    1015: "行走",
    2006: "蹲下",
    2010: "经典步态",
}


def _extract_xyz(msg: PointCloud2) -> np.ndarray:
    n = int(msg.width) * int(msg.height)
    if n <= 0 or msg.point_step < 12:
        return np.zeros((0, 3), dtype=np.float32)
    offsets = {f.name: int(f.offset) for f in msg.fields}
    if "x" not in offsets or "y" not in offsets or "z" not in offsets:
        return np.zeros((0, 3), dtype=np.float32)
    ox, oy, oz = offsets["x"], offsets["y"], offsets["z"]
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    if len(raw) < n * msg.point_step:
        return np.zeros((0, 3), dtype=np.float32)
    rows = raw[: n * msg.point_step].reshape(n, msg.point_step)
    if oy == ox + 4 and oz == ox + 8:
        xyz = np.frombuffer(
            np.ascontiguousarray(rows[:, ox : ox + 12]), dtype=np.float32
        ).reshape(n, 3)
    else:
        x = np.frombuffer(np.ascontiguousarray(rows[:, ox : ox + 4]), dtype=np.float32)
        y = np.frombuffer(np.ascontiguousarray(rows[:, oy : oy + 4]), dtype=np.float32)
        z = np.frombuffer(np.ascontiguousarray(rows[:, oz : oz + 4]), dtype=np.float32)
        xyz = np.column_stack((x, y, z))
    return xyz[np.isfinite(xyz).all(axis=1)]


def _rle_encode_grid(arr: np.ndarray) -> List[int]:
    flat = np.asarray(arr, dtype=np.int16).ravel()
    if flat.size == 0:
        return []
    changes = np.nonzero(flat[1:] != flat[:-1])[0] + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [flat.size]))
    out: List[int] = []
    for s, e in zip(starts, ends):
        out.append(int(flat[s]))
        out.append(int(e - s))
    return out


def _compute_min_clearance(robot_xy: Tuple[float, float], pts_xy: List[List[float]]) -> float:
    if not pts_xy:
        return 1.5
    arr = np.asarray(pts_xy, dtype=np.float32)
    dists = np.hypot(arr[:, 0] - robot_xy[0], arr[:, 1] - robot_xy[1])
    valid = dists[dists >= 0.18]
    return float(np.min(valid)) if valid.size > 0 else 1.5


def build_ros_env_prefix(studio_root: Path) -> str:
    """Return shell source snippet for Go2 Foxy or PC Humble cleanly."""
    parts = []
    if Path("/opt/ros/foxy/setup.bash").exists():
        parts.append("source /opt/ros/foxy/setup.bash")
        if Path("/home/unitree/cyclonedds_ws/install/setup.bash").exists():
            parts.append("source /home/unitree/cyclonedds_ws/install/setup.bash")
        if (studio_root / "ros2_ws/install/setup.bash").exists():
            parts.append(f"source '{studio_root}/ros2_ws/install/setup.bash'")
        parts.append("export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp")
        if Path("/home/unitree/cyclonedds_ws/cyclonedds.xml").exists():
            parts.append("export CYCLONEDDS_URI=/home/unitree/cyclonedds_ws/cyclonedds.xml")
    elif Path("/opt/ros/humble/setup.bash").exists():
        parts.append("source /opt/ros/humble/setup.bash")
        local_ws = studio_root.parent / "install/setup.bash"
        if local_ws.exists():
            parts.append(f"source '{local_ws}'")
    return " && ".join(parts)


class OnboardRosBridge:
    """Thread-safe onboard ROS 2 telemetry, control, and mission-episode manager."""

    def __init__(self, studio_root: Path, missions_dir: Path):
        self.studio_root = Path(studio_root)
        self.missions_dir = Path(missions_dir)
        self.missions_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

        self.ros_ready = False
        self.ros_error = _ROS2_IMPORT_ERROR
        self.auto_record = True

        self.odom: Optional[Dict[str, float]] = None
        self.odom_time = 0.0
        self.odom_source = ""
        self.cloud_xy: List[List[float]] = []
        self.pct_path: List[List[float]] = []
        self.optimal_list: List[List[float]] = []
        self.cmd_vel: List[float] = [0.0, 0.0, 0.0]
        self.stick: List[float] = [0.0, 0.0, 0.0, 0.0]
        self.rc_keys = 0
        self.trail: deque = deque(maxlen=600)
        self.logs: deque = deque(maxlen=50)

        # Robot hardware telemetry
        self.battery_soc: Optional[int] = None
        self.battery_voltage: Optional[float] = None
        self.max_motor_temp: Optional[int] = None
        self.sport_state_code: Optional[int] = None
        self.sport_state_name: str = "未知"

        # Costmap cache
        self.costmap_meta: Optional[Dict[str, Any]] = None
        self.costmap_arr: Optional[np.ndarray] = None
        self.costmap_rle: List[int] = []
        self.costmap_seq = 0

        # Mission recording state
        self.active_ep: Optional[Dict[str, Any]] = None
        self.last_ep_summary: Optional[Dict[str, Any]] = None
        self._goal_seq = 0
        self._nav_running: Optional[bool] = None

        self._node = None
        self._goal_pub = None
        self._cancel_pub = None
        self._cmd_pub = None
        self._map_reset_pub = None
        self._gait_pub = None
        self._sport_pub = None
        self._last_cloud_ts = 0.0
        self._last_frame_ts = 0.0

        if ROS2_AVAILABLE:
            threading.Thread(target=self._spin_thread, daemon=True).start()

    def _spin_thread(self) -> None:
        try:
            if not rclpy.ok():
                rclpy.init()
            node = rclpy.create_node("go2_studio_bridge")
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
            self._gait_pub = node.create_publisher(String, "/go2_real/gait_cmd", 10)
            if SportRequest is not None:
                self._sport_pub = node.create_publisher(SportRequest, "/api/sport/request", 10)

            node.create_subscription(Odometry, "/go2_real/odom", self._on_nav_odom, sensor_qos)
            node.create_subscription(Odometry, "/utlidar/robot_odom", self._on_raw_odom, sensor_qos)
            node.create_subscription(PointCloud2, "/go2_real/cloud_world", self._on_cloud, sensor_qos)
            node.create_subscription(OccupancyGrid, "/global_costmap", self._on_costmap, latched_qos)
            node.create_subscription(RosPath, "/pct_path", self._on_pct_path, latched_qos)
            node.create_subscription(Marker, "/optimal_list", self._on_optimal_list, latched_qos)
            node.create_subscription(PoseStamped, "/move_base_simple/goal", self._on_goal, 10)
            node.create_subscription(Joy, "/go2_real/rc", self._on_rc_joy, sensor_qos)
            node.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
            node.create_subscription(Log, "/rosout", self._on_rosout, 50)

            if WirelessController is not None:
                node.create_subscription(WirelessController, "/wirelesscontroller", self._on_rc_raw, sensor_qos)
            if SportModeState is not None:
                node.create_subscription(SportModeState, "/lf/sportmodestate", self._on_sport_state, sensor_qos)
                node.create_subscription(SportModeState, "/sportmodestate", self._on_sport_state, sensor_qos)
            if LowState is not None:
                node.create_subscription(LowState, "/lf/lowstate", self._on_low_state, sensor_qos)

            node.create_timer(0.20, self._watchdog_cb)

            executor = SingleThreadedExecutor()
            executor.add_node(node)
            self.ros_ready = True
            executor.spin()
        except Exception as exc:
            self.ros_error = str(exc)
            self.ros_ready = False

    def _store_odom(self, msg: Odometry, source: str, z_shift: float = 0.0) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        vx = float(msg.twist.twist.linear.x)
        vy = float(msg.twist.twist.linear.y)
        wz = float(msg.twist.twist.angular.z)
        v = math.hypot(vx, vy)
        now = time.time()

        with self.lock:
            if source == "raw" and self.odom_source == "nav" and (now - self.odom_time) < 1.5:
                return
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
                "z": round(float(p.z) + z_shift, 3),
                "yaw": round(float(yaw), 4),
                "v": round(float(v), 3),
                "wz": round(float(wz), 3),
            }
            self.odom_time = now
            self.odom_source = source
            if not self.trail or math.hypot(p.x - self.trail[-1][0], p.y - self.trail[-1][1]) > 0.08:
                self.trail.append([round(float(p.x), 3), round(float(p.y), 3)])

    def _on_nav_odom(self, msg: Odometry) -> None:
        self._store_odom(msg, "nav", 0.0)

    def _on_raw_odom(self, msg: Odometry) -> None:
        self._store_odom(msg, "raw", 0.071)

    def _on_cloud(self, msg: PointCloud2) -> None:
        now = time.time()
        if now - self._last_cloud_ts < 0.20:
            return
        self._last_cloud_ts = now
        with self.lock:
            if self._nav_running is False:
                return
            oz = self.odom["z"] if self.odom else 0.38
        xyz = _extract_xyz(msg)
        if len(xyz) == 0:
            return
        floor_z = oz - 0.38
        z_rel = xyz[:, 2] - floor_z
        mask = (z_rel >= 0.14) & (z_rel <= 0.85)
        obs = xyz[mask]
        if len(obs) > 700:
            step = max(1, len(obs) // 700)
            obs = obs[::step]
        xy = [[round(float(r[0]), 2), round(float(r[1]), 2)] for r in obs]
        with self.lock:
            self.cloud_xy = xy

    def _on_costmap(self, msg: OccupancyGrid) -> None:
        with self.lock:
            if self._nav_running is False:
                return
        w, h = int(msg.info.width), int(msg.info.height)
        if w <= 0 or h <= 0:
            return
        arr = np.asarray(msg.data, dtype=np.int16).reshape(h, w)
        rle = _rle_encode_grid(arr)
        meta = {
            "width": w,
            "height": h,
            "resolution": float(msg.info.resolution),
            "origin_x": float(msg.info.origin.position.x),
            "origin_y": float(msg.info.origin.position.y),
        }
        with self.lock:
            self.costmap_arr = arr
            self.costmap_meta = meta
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

    def _on_rc_joy(self, msg: Joy) -> None:
        axes = [round(float(a), 3) for a in (list(msg.axes) + [0.0] * 4)[:4]]
        keys = int(msg.buttons[0]) if msg.buttons else 0
        with self.lock:
            self.stick = axes
            self.rc_keys = keys

    def _on_rc_raw(self, msg) -> None:
        axes = [round(float(msg.lx), 3), round(float(msg.ly), 3), round(float(msg.rx), 3), round(float(msg.ry), 3)]
        with self.lock:
            self.stick = axes
            self.rc_keys = int(msg.keys)

    def _on_sport_state(self, msg) -> None:
        code = int(msg.error_code)
        with self.lock:
            self.sport_state_code = code
            self.sport_state_name = SPORT_STATE_NAMES.get(code, f"状态({code})")

    def _on_low_state(self, msg) -> None:
        try:
            soc = int(msg.bms_state.soc)
            volt = round(float(msg.power_v), 2)
            temps = [int(m.temperature) for m in msg.motor_state[:12]]
            max_t = max(temps) if temps else None
            with self.lock:
                self.battery_soc = soc
                self.battery_voltage = volt
                self.max_motor_temp = max_t
        except Exception:
            pass

    def _on_cmd_vel(self, msg: Twist) -> None:
        with self.lock:
            self.cmd_vel = [
                round(float(msg.linear.x), 3),
                round(float(msg.linear.y), 3),
                round(float(msg.angular.z), 3),
            ]

    def _on_rosout(self, msg: Log) -> None:
        if not any(
            k in msg.name
            for k in ("scan_planner", "bspline", "path_searching", "live_global_planner", "closed_loop", "go2_onboard_bridge")
        ):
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
        q = msg.pose.orientation
        q_norm2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
        goal_yaw: Optional[float] = None
        if q_norm2 > 0.25:
            goal_yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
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
        self._start_or_rotate_episode(gx, gy, goal_yaw)

    def _start_or_rotate_episode(self, gx: float, gy: float, goal_yaw: Optional[float] = None) -> Dict[str, Any]:
        if self.active_ep is not None:
            self._finalize_episode("PREEMPTED")

        now = time.time()
        ep_id = time.strftime("ep_%Y%m%d_%H%M%S", time.localtime(now))
        ep_dir = self.missions_dir / ep_id
        suffix = 1
        while ep_dir.exists():
            ep_dir = self.missions_dir / f"{ep_id}_{suffix}"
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
            env_prefix = build_ros_env_prefix(self.studio_root)
            prefix_part = f"{env_prefix} && " if env_prefix else ""
            cmd = f"{prefix_part}exec ros2 bag record -o '{bag_dir}' " + " ".join(topics)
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
                "goal_yaw": round(float(goal_yaw), 4) if goal_yaw is not None else None,
                "frames": [],
                "errors": [],
                "plan_fail_hit": False,
                "no_path_count": 0,
                "no_path_first_ts": None,
                "reached_since": None,
                "yaw_wait_since": None,
                "progress_anchor_time": now,
                "progress_anchor_xy": list(start_xy),
                "min_dist_m": 999.0,
                "min_clearance_m": 9.9,
                "traj_len_m": 0.0,
                "last_odom_xy": list(start_xy),
            }
            return self.active_ep

    def _watchdog_cb(self) -> None:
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

                if now - self._last_frame_ts >= 0.18:
                    self._last_frame_ts = now
                    ep["frames"].append(
                        {
                            "t": round(elapsed, 2),
                            "pose": [ox, oy, oz, oyaw],
                            "v": v,
                            "wz": wz,
                            "stick": list(self.stick),
                            "clearance": round(clr, 3),
                            "cloud": self.cloud_xy[:200],
                        }
                    )

                yaw_ok = True
                if ep.get("goal_yaw") is not None:
                    dyaw = math.atan2(math.sin(ep["goal_yaw"] - oyaw), math.cos(ep["goal_yaw"] - oyaw))
                    yaw_ok = abs(dyaw) <= 0.14

                path_end_dist = 999.0
                if self.pct_path:
                    px, py = self.pct_path[-1]
                    if math.hypot(px - ep["goal_xy"][0], py - ep["goal_xy"][1]) <= 1.2:
                        path_end_dist = math.hypot(px - ox, py - oy)

                settled_adjusted_goal = (
                    dist <= 0.55
                    and path_end_dist <= 0.30
                    and abs(v) <= 0.05
                    and abs(wz) <= 0.08
                )

                if (dist <= 0.35 or settled_adjusted_goal) and yaw_ok:
                    ep["yaw_wait_since"] = None
                    if ep["reached_since"] is None:
                        ep["reached_since"] = now
                    elif now - ep["reached_since"] >= 0.4:
                        outcome_to_finish = "SUCCESS"
                elif dist <= 0.45 and ep.get("goal_yaw") is not None and not yaw_ok:
                    ep["reached_since"] = None
                    if ep.get("yaw_wait_since") is None:
                        ep["yaw_wait_since"] = now
                    elif now - ep["yaw_wait_since"] >= 12.0:
                        outcome_to_finish = "YAW_TIMEOUT"
                else:
                    ep["reached_since"] = None
                    ep["yaw_wait_since"] = None

                if any(abs(a) > 0.08 for a in self.stick) or self.rc_keys != 0:
                    outcome_to_finish = "RC_OVERRIDE"
                elif ep["plan_fail_hit"]:
                    outcome_to_finish = "PLAN_FAIL"
                elif outcome_to_finish is None:
                    moved = math.hypot(ox - ep["progress_anchor_xy"][0], oy - ep["progress_anchor_xy"][1])
                    if moved >= 0.15:
                        ep["progress_anchor_xy"] = [ox, oy]
                        ep["progress_anchor_time"] = now
                    elif elapsed > 12.0 and (now - ep["progress_anchor_time"]) > 10.0 and dist > 0.45:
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
                bag_proc.wait(timeout=5.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(bag_proc.pid), signal.SIGTERM)
                except Exception:
                    pass

        duration = round(time.time() - ep["start_time"], 2)
        ep_dir: Path = ep["dir"]
        has_snap = False
        if costmap_arr is not None and costmap_meta is not None:
            np.savez_compressed(
                ep_dir / "costmap_snapshot.npz",
                grid=costmap_arr,
                meta=np.array(
                    [
                        costmap_meta["width"],
                        costmap_meta["height"],
                        costmap_meta["resolution"],
                        costmap_meta["origin_x"],
                        costmap_meta["origin_y"],
                    ],
                    dtype=np.float64,
                ),
            )
            has_snap = True

        bag_exists = (ep["bag_dir"] / "metadata.yaml").exists()
        meta = {
            "id": ep["id"],
            "outcome": outcome,
            "recorded_bag": bool(ep["recording"] and bag_exists),
            "bag_dir": str(ep["bag_dir"]) if bag_exists else "",
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ep["start_time"])),
            "duration_sec": duration,
            "start_xy": ep["start_xy"],
            "goal_xy": ep["goal_xy"],
            "goal_yaw": ep.get("goal_yaw"),
            "final_xy": ep["last_odom_xy"],
            "min_dist_to_goal_m": round(ep["min_dist_m"], 3) if ep["min_dist_m"] < 900 else None,
            "traj_len_m": round(ep["traj_len_m"], 3),
            "min_clearance_m": round(ep["min_clearance_m"], 3) if ep["min_clearance_m"] < 9.0 else None,
            "frame_count": len(ep["frames"]),
            "errors": ep["errors"][-15:],
            "has_costmap_snapshot": has_snap,
        }
        with open(ep_dir / "episode_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        with open(ep_dir / "replay.json", "w", encoding="utf-8") as f:
            json.dump({"meta": meta, "pct_path": pct_path_snap, "frames": ep["frames"]}, f)

        with self.lock:
            self.last_ep_summary = meta
        return meta

    def set_auto_record(self, enabled: bool) -> Dict[str, Any]:
        with self.lock:
            self.auto_record = bool(enabled)
            return {"auto_record": self.auto_record}

    def send_goal(self, x: float, y: float, yaw: Optional[float] = None, record: Optional[bool] = None) -> Dict[str, Any]:
        if not self.ros_ready or self._goal_pub is None:
            raise RuntimeError(self.ros_error or "ROS 2 bridge is not ready")
        with self.lock:
            self._goal_seq += 1
            seq = self._goal_seq
            if record is not None:
                self.auto_record = bool(record)

        ep = self._start_or_rotate_episode(float(x), float(y), yaw)
        ep_id = ep["id"]
        if ep.get("recording"):
            time.sleep(0.35)

        with self.lock:
            if self._goal_seq != seq or self.active_ep is None or self.active_ep.get("id") != ep_id:
                return {
                    "status": "superseded",
                    "goal": [round(x, 3), round(y, 3)],
                    "yaw": round(float(yaw), 4) if yaw is not None else None,
                }

        msg = PoseStamped()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.header.frame_id = "world"
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.position.z = 0.38
        if yaw is not None:
            msg.pose.orientation.z = math.sin(0.5 * float(yaw))
            msg.pose.orientation.w = math.cos(0.5 * float(yaw))
        else:
            # Zero-norm quaternion signals "no forced final heading" to closed_loop_controller
            msg.pose.orientation.z = 0.0
            msg.pose.orientation.w = 0.0
        self._goal_pub.publish(msg)
        return {
            "status": "sent",
            "goal": [round(x, 3), round(y, 3)],
            "yaw": round(float(yaw), 4) if yaw is not None else None,
        }

    def on_nav_stack_stopped(self) -> None:
        """Clear stale navigation overlays/logs and cancel any active episode when nav_stack stops."""
        self.cancel_navigation()
        with self.lock:
            self._goal_seq += 1
            self.costmap_arr = None
            self.costmap_meta = None
            self.costmap_rle = []
            self.costmap_seq += 1
            self.cloud_xy = []
            self.pct_path = []
            self.optimal_list = []
            self.cmd_vel = [0.0, 0.0, 0.0]
            if self.odom_source == "nav":
                self.odom_source = "raw"
            self.logs.clear()
            self.logs.append("[studio] 导航栈已停止，请点击「启动机载导航栈」后再下发目标")

    def sync_nav_running(self, nav_running: bool) -> None:
        with self.lock:
            prev = self._nav_running
            self._nav_running = bool(nav_running)
            if not prev and nav_running and list(self.logs) == [
                "[studio] 导航栈已停止，请点击「启动机载导航栈」后再下发目标"
            ]:
                self.logs.clear()
        if prev and not nav_running:
            self.on_nav_stack_stopped()

    def cancel_navigation(self) -> Dict[str, Any]:
        if self.ros_ready:
            if self._cancel_pub is not None:
                self._cancel_pub.publish(Empty())
            if self._cmd_pub is not None:
                self._cmd_pub.publish(Twist())
            if self._sport_pub is not None and SportRequest is not None:
                rq = SportRequest()
                rq.header.identity.id = time.monotonic_ns()
                rq.header.identity.api_id = 1003  # StopMove
                rq.header.policy.noreply = True
                rq.parameter = "{}"
                rq.binary = []
                self._sport_pub.publish(rq)
        with self.lock:
            self._goal_seq += 1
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

    def set_gait(self, gait: str) -> Dict[str, Any]:
        mode = (gait or "").strip().lower()
        enable_classic = mode == "classic"
        if self.ros_ready:
            if self._gait_pub is not None:
                s = String()
                s.data = "classic" if enable_classic else "agile"
                self._gait_pub.publish(s)
            if self._sport_pub is not None and SportRequest is not None:
                rq = SportRequest()
                rq.header.identity.id = time.monotonic_ns()
                rq.header.identity.api_id = 2049  # ClassicWalk
                rq.header.policy.noreply = True
                rq.parameter = json.dumps({"data": enable_classic}, separators=(",", ":"))
                rq.binary = []
                self._sport_pub.publish(rq)
        return {"status": "sent", "gait": "classic" if enable_classic else "agile"}

    def get_hardware_telemetry(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "battery_soc": self.battery_soc,
                "battery_voltage": self.battery_voltage,
                "max_motor_temp": self.max_motor_temp,
                "sport_state_code": self.sport_state_code,
                "sport_state_name": self.sport_state_name,
            }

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
                    "goal_yaw": ep.get("goal_yaw"),
                    "start_xy": ep["start_xy"],
                }
            payload: Dict[str, Any] = {
                "ros_ready": self.ros_ready,
                "ros_error": self.ros_error,
                "odom_online": bool(self.odom is not None and (now - self.odom_time) < 2.5),
                "odom_source": self.odom_source,
                "auto_record": self.auto_record,
                "odom": self.odom,
                "cloud_xy": self.cloud_xy,
                "pct_path": self.pct_path,
                "optimal_list": self.optimal_list,
                "cmd_vel": self.cmd_vel,
                "stick": self.stick,
                "trail": list(self.trail),
                "logs": list(self.logs)[-12:],
                "active_episode": ep_info,
                "last_episode": self.last_ep_summary,
                "costmap_seq": self.costmap_seq,
                "hardware": {
                    "battery_soc": self.battery_soc,
                    "battery_voltage": self.battery_voltage,
                    "max_motor_temp": self.max_motor_temp,
                    "sport_state_code": self.sport_state_code,
                    "sport_state_name": self.sport_state_name,
                },
            }
            if self.costmap_meta is not None and since_map_seq != self.costmap_seq:
                payload["costmap"] = {**self.costmap_meta, "rle": self.costmap_rle}
        return payload

    def list_episodes(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for meta_file in sorted(self.missions_dir.glob("ep_*/episode_meta.json"), reverse=True):
            try:
                items.append(json.loads(meta_file.read_text(encoding="utf-8")))
            except Exception:
                continue
        return items

    def get_episode_replay(self, ep_id: str) -> Dict[str, Any]:
        ep_dir = self.missions_dir / ep_id
        replay_file = ep_dir / "replay.json"
        if not replay_file.exists():
            raise FileNotFoundError(f"Episode replay not found: {ep_id}")
        data = json.loads(replay_file.read_text(encoding="utf-8"))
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
        ep_dir = self.missions_dir / ep_id
        if ep_dir.exists() and ep_dir.is_dir():
            shutil.rmtree(ep_dir)
            return True
        return False
