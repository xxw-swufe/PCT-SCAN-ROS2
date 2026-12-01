"""Direct onboard ROS 2 Foxy bridge for Unitree Go2 (zero-TCP, native DDS).

Runs directly on the Go2 Orin to transform factory /utlidar/* & /wirelesscontroller
streams into PCT-SCAN-ROS2 aligned /go2_real/* topics and forward clamped /cmd_vel
to /api/sport/request with Classic Walk gait lock and RC manual override safety.
"""

from __future__ import annotations

import collections
import json
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Joy, PointCloud2, PointField
from std_msgs.msg import Empty, Header, String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from pct_scan_bridge.live_global_planner import read_xyz_from_pointcloud2

try:
    from unitree_api.msg import Request as SportRequest
    from unitree_go.msg import SportModeState, WirelessController
except ImportError:  # pragma: no cover - only available on Go2 Orin
    SportRequest = None
    SportModeState = None
    WirelessController = None

CLASSIC_WALK_API_ID = 2049
CLASSIC_WALK_STATE_CODE = 2010


def _rot_z_deg(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _quat_to_rot_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _compute_utlidar_to_base_extrinsic():
    """Calibrated 6-DOF extrinsic from utlidar_lidar to base_link."""
    n_plane = np.array([-0.141, 0.228, 0.963], dtype=np.float64)
    n_plane /= np.linalg.norm(n_plane)
    target_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    v = np.cross(n_plane, target_down)
    c = float(np.dot(n_plane, target_down))
    vx = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    r_flip = np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (float(np.linalg.norm(v)) ** 2 + 1e-12))
    r_yaw = _rot_z_deg(-120.0)
    return r_yaw @ r_flip, np.array([0.29, 0.0, 0.0], dtype=np.float64)


R_EXT, T_EXT = _compute_utlidar_to_base_extrinsic()


def transform_utlidar_to_base(pts_lidar: np.ndarray) -> np.ndarray:
    if len(pts_lidar) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    dists = np.linalg.norm(pts_lidar, axis=1)
    # Keep close-range hits down to 0.22m from chin LiDAR so nearby chair legs & overhanging seats stay visible
    valid = (dists > 0.22) & (dists < 18.0)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float32)
    p = (R_EXT @ pts_lidar[valid].T).T + T_EXT
    # Two-zone Go2 self-filter calibrated against open-corridor walking bag (NAV_DIAG_20261128_135830):
    # 1) Torso/upper hull: cap z <= +0.10m so overhanging chair seats & table aprons are NEVER erased
    in_torso = (
        (p[:, 0] >= -0.48)
        & (p[:, 0] <= 0.34)
        & (np.abs(p[:, 1]) <= 0.22)
        & (p[:, 2] <= 0.10)
    )
    # 2) Swinging knees/legs below hip (z <= -0.10m): Classic gait knees swing out to |y| <= 0.32m
    in_legs = (
        (p[:, 0] >= -0.44)
        & (p[:, 0] <= 0.24)
        & (np.abs(p[:, 1]) <= 0.32)
        & (p[:, 2] <= -0.10)
    )
    in_body = in_torso | in_legs
    horiz = np.linalg.norm(p[:, :2], axis=1)
    behind_op = (p[:, 0] < -0.15) & (horiz < 2.2) & (p[:, 2] > -0.25)
    keep = (~in_body) & (~behind_op) & (horiz < 9.0)
    return p[keep].astype(np.float32)


def make_pointcloud2(points_xyz: np.ndarray, frame_id: str, stamp_msg) -> PointCloud2:
    msg = PointCloud2()
    msg.header = Header(stamp=stamp_msg, frame_id=frame_id)
    msg.height = 1
    msg.width = int(len(points_xyz))
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * msg.width
    msg.is_dense = True
    msg.data = points_xyz.astype(np.float32).tobytes()
    return msg


class Go2OnboardBridge(Node):
    """Native Go2 DDS bridge replacing TCP robot+host bridge pair when running onboard."""

    def __init__(self) -> None:
        super().__init__("go2_onboard_bridge")

        self.declare_parameter("enable_control", True)
        self.declare_parameter("classic_gait", True)
        self.declare_parameter("z_shift", 0.071)
        self.declare_parameter("max_vx", 0.55)
        self.declare_parameter("max_vy", 0.30)
        self.declare_parameter("max_vyaw", 0.80)
        self.declare_parameter("deadband_vx", 0.05)
        self.declare_parameter("deadband_vy", 0.05)
        self.declare_parameter("deadband_vyaw", 0.10)
        self.declare_parameter("min_vx", 0.10)
        self.declare_parameter("min_vy", 0.09)
        self.declare_parameter("min_vyaw", 0.20)
        self.declare_parameter("cloud_rate_hz", 12.0)

        self.enable_control = bool(self.get_parameter("enable_control").value)
        self.classic_gait = bool(self.get_parameter("classic_gait").value)
        self.z_shift = float(self.get_parameter("z_shift").value)
        self.max_vx = float(self.get_parameter("max_vx").value)
        self.max_vy = float(self.get_parameter("max_vy").value)
        self.max_vyaw = float(self.get_parameter("max_vyaw").value)
        self.deadband_vx = float(self.get_parameter("deadband_vx").value)
        self.deadband_vy = float(self.get_parameter("deadband_vy").value)
        self.deadband_vyaw = float(self.get_parameter("deadband_vyaw").value)
        self.min_vx = float(self.get_parameter("min_vx").value)
        self.min_vy = float(self.get_parameter("min_vy").value)
        self.min_vyaw = float(self.get_parameter("min_vyaw").value)
        self.cloud_min_dt = 1.0 / max(1.0, float(self.get_parameter("cloud_rate_hz").value))

        self.odom_ring = collections.deque(maxlen=200)
        self.last_cloud_ts = 0.0
        self.last_odom_pub_ts = 0.0
        self.last_cmd_ts = 0.0
        self.moving = False
        self.manual_override_until = 0.0
        self.sport_state = None
        self.last_gait_req_ts = 0.0

        sensor_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        # Publish odom & rc as RELIABLE (compatible with BOTH reliable and best_effort subscribers/baggers)
        self.odom_pub = self.create_publisher(Odometry, "/go2_real/odom", 10)
        self.cloud_pub = self.create_publisher(PointCloud2, "/go2_real/cloud", sensor_qos)
        self.cloud_world_pub = self.create_publisher(PointCloud2, "/go2_real/cloud_world", sensor_qos)
        self.rc_pub = self.create_publisher(Joy, "/go2_real/rc", 10)
        self.sport_pub = (
            self.create_publisher(SportRequest, "/api/sport/request", 10)
            if SportRequest is not None
            else None
        )

        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self._publish_static_tfs()

        self.create_subscription(Odometry, "/utlidar/robot_odom", self._on_odom, sensor_qos)
        self.create_subscription(PointCloud2, "/utlidar/cloud", self._on_cloud, sensor_qos)
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
        self.create_subscription(Empty, "/planning/cancel", self._on_cancel, 10)
        self.create_subscription(String, "/go2_real/gait_cmd", self._on_gait_cmd, 10)
        if WirelessController is not None:
            self.create_subscription(WirelessController, "/wirelesscontroller", self._on_rc, sensor_qos)
        if SportModeState is not None:
            self.create_subscription(SportModeState, "/lf/sportmodestate", self._on_sport_state, sensor_qos)
            self.create_subscription(SportModeState, "/sportmodestate", self._on_sport_state, sensor_qos)

        self.create_timer(0.05, self._watchdog_cb)
        self.add_on_set_parameters_callback(self._on_params_changed)
        self.get_logger().info(
            f"Go2OnboardBridge ready (control={self.enable_control}, classic_gait={self.classic_gait}, "
            f"max_v=({self.max_vx:.2f},{self.max_vy:.2f},{self.max_vyaw:.2f}))"
        )

    def _publish_static_tfs(self) -> None:
        now_msg = self.get_clock().now().to_msg()
        st_odom = TransformStamped()
        st_odom.header.stamp = now_msg
        st_odom.header.frame_id = "world"
        st_odom.child_frame_id = "odom"
        st_odom.transform.rotation.w = 1.0

        st_base = TransformStamped()
        st_base.header.stamp = now_msg
        st_base.header.frame_id = "base"
        st_base.child_frame_id = "base_link"
        st_base.transform.rotation.w = 1.0
        self.static_tf.sendTransform([st_odom, st_base])

    def _on_params_changed(self, params):
        from rcl_interfaces.msg import SetParametersResult
        for p in params:
            if p.name in ("max_vx", "max_vy", "max_vyaw"):
                setattr(self, p.name, float(p.value))
            elif p.name in ("classic_gait", "enable_control"):
                setattr(self, p.name, bool(p.value))
        return SetParametersResult(successful=True)

    def _on_gait_cmd(self, msg: String) -> None:
        val = (msg.data or "").strip().lower()
        if val == "classic":
            self.classic_gait = True
            self._send_classic_walk(True)
        elif val in ("agile", "default", "normal"):
            self.classic_gait = False
            self._send_classic_walk(False)

    def _on_sport_state(self, msg) -> None:
        code = int(msg.error_code)
        if code != self.sport_state:
            self.sport_state = code
            if code == CLASSIC_WALK_STATE_CODE:
                self.get_logger().info("Go2 gait confirmed: CLASSIC WALK (state=2010)")

    def _send_classic_walk(self, enable: bool) -> None:
        if not self.enable_control or self.sport_pub is None:
            return
        rq = SportRequest()
        rq.header.identity.id = time.monotonic_ns()
        rq.header.identity.api_id = CLASSIC_WALK_API_ID
        rq.header.lease.id = 0
        rq.header.policy.priority = 0
        rq.header.policy.noreply = True
        rq.parameter = json.dumps({"data": bool(enable)}, separators=(",", ":"))
        rq.binary = []
        self.sport_pub.publish(rq)
        self.last_gait_req_ts = time.time()
        self.get_logger().info(f"Sent ClassicWalk({enable}) (api_id=2049, state={self.sport_state})")

    def _ensure_classic_gait(self) -> None:
        if not self.enable_control or not self.classic_gait or self.sport_pub is None:
            return
        if self.sport_state == CLASSIC_WALK_STATE_CODE:
            return
        now = time.time()
        if now < self.manual_override_until or (now - self.last_gait_req_ts) < 1.2:
            return
        if self.sport_state not in (100, 1002, 1013, 1015):
            return
        self._send_classic_walk(True)

    def _on_odom(self, msg: Odometry) -> None:
        now = time.time()
        if now - self.last_odom_pub_ts < 0.018:  # ~55Hz cap
            return
        self.last_odom_pub_ts = now

        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        w = msg.twist.twist.angular
        z_cal = float(p.z) + self.z_shift
        stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        pos = np.array([float(p.x), float(p.y), z_cal], dtype=np.float64)
        rot_mat = _quat_to_rot_matrix(float(q.x), float(q.y), float(q.z), float(q.w))
        self.odom_ring.append((stamp_s, pos, rot_mat))

        now_msg = self.get_clock().now().to_msg()
        odom = Odometry()
        odom.header.stamp = now_msg
        odom.header.frame_id = "world"
        odom.child_frame_id = "base"
        odom.pose.pose.position.x = float(p.x)
        odom.pose.pose.position.y = float(p.y)
        odom.pose.pose.position.z = z_cal
        odom.pose.pose.orientation = q
        odom.twist.twist.linear = v
        odom.twist.twist.angular = w
        self.odom_pub.publish(odom)

        tf = TransformStamped()
        tf.header.stamp = now_msg
        tf.header.frame_id = "world"
        tf.child_frame_id = "base"
        tf.transform.translation.x = float(p.x)
        tf.transform.translation.y = float(p.y)
        tf.transform.translation.z = z_cal
        tf.transform.rotation = q
        self.tf_broadcaster.sendTransform(tf)

    def _on_cloud(self, msg: PointCloud2) -> None:
        now = time.time()
        if now - self.last_cloud_ts < self.cloud_min_dt:
            return
        self.last_cloud_ts = now

        xyz_lidar = read_xyz_from_pointcloud2(msg)
        if len(xyz_lidar) == 0:
            return
        pts_base = transform_utlidar_to_base(xyz_lidar)
        if len(pts_base) == 0:
            return

        now_msg = self.get_clock().now().to_msg()
        self.cloud_pub.publish(make_pointcloud2(pts_base, "base_link", now_msg))

        if self.odom_ring:
            stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            best = min(self.odom_ring, key=lambda item: abs(item[0] - stamp_s))
            _, pos, rot_mat = best
            pts_world = (rot_mat @ pts_base.T).T + pos
            self.cloud_world_pub.publish(make_pointcloud2(pts_world, "world", now_msg))

    def _on_rc(self, msg) -> None:
        if (
            abs(msg.lx) > 0.08
            or abs(msg.ly) > 0.08
            or abs(msg.rx) > 0.08
            or abs(msg.ry) > 0.08
            or msg.keys != 0
        ):
            self.manual_override_until = time.time() + 3.0
            if self.moving:
                self._publish_stop()
                self.get_logger().warn("Manual RC input detected -> yielding control to joystick!")
        joy = Joy()
        joy.header.stamp = self.get_clock().now().to_msg()
        joy.header.frame_id = "base"
        joy.axes = [float(msg.lx), float(msg.ly), float(msg.rx), float(msg.ry)]
        joy.buttons = [int(msg.keys)]
        self.rc_pub.publish(joy)

    def _on_cancel(self, _msg: Empty) -> None:
        self._publish_stop()

    @staticmethod
    def _shape_axis(val: float, deadband: float, min_step: float, max_limit: float) -> float:
        if abs(val) < deadband:
            return 0.0
        mag = min(max_limit, max(min_step, abs(val)))
        return mag if val > 0.0 else -mag

    def _on_cmd_vel(self, msg: Twist) -> None:
        if not self.enable_control or self.sport_pub is None:
            return
        if time.time() < self.manual_override_until:
            return
        vx = self._shape_axis(float(msg.linear.x), self.deadband_vx, self.min_vx, self.max_vx)
        vy = self._shape_axis(float(msg.linear.y), self.deadband_vy, self.min_vy, self.max_vy)
        vyaw = self._shape_axis(float(msg.angular.z), self.deadband_vyaw, self.min_vyaw, self.max_vyaw)
        if vx == 0.0 and vy == 0.0 and vyaw == 0.0:
            if self.moving:
                self._publish_stop()
            return
        self._ensure_classic_gait()
        rq = SportRequest()
        rq.header.identity.id = time.monotonic_ns()
        rq.header.identity.api_id = 1008  # Move
        rq.header.lease.id = 0
        rq.header.policy.priority = 0
        rq.header.policy.noreply = True
        rq.parameter = json.dumps({"x": vx, "y": vy, "z": vyaw}, separators=(",", ":"))
        rq.binary = []
        self.sport_pub.publish(rq)
        self.last_cmd_ts = time.time()
        self.moving = True

    def _publish_stop(self) -> None:
        if not self.enable_control or self.sport_pub is None:
            self.moving = False
            return
        rq = SportRequest()
        rq.header.identity.id = time.monotonic_ns()
        rq.header.identity.api_id = 1003  # StopMove
        rq.header.lease.id = 0
        rq.header.policy.priority = 0
        rq.header.policy.noreply = True
        rq.parameter = "{}"
        rq.binary = []
        self.sport_pub.publish(rq)
        self.moving = False

    def _watchdog_cb(self) -> None:
        self._ensure_classic_gait()
        if self.moving and (time.time() - self.last_cmd_ts > 0.40):
            self._publish_stop()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Go2OnboardBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._publish_stop()
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
