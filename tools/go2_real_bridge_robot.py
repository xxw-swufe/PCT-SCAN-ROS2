#!/usr/bin/env python3
"""Go2 On-Robot ROS 2 (Foxy / eth0) <-> Host Bridge Server.

Runs on the Unitree Go2 (Jetson Orin, ROS 2 Foxy) to bridge eth0 DDS sensor
streams cleanly to the host workstation over Wi-Fi/LAN TCP without modifying
factory cyclonedds.xml, and optionally forwards clamped /cmd_vel commands to
/api/sport/request when explicitly armed (--enable-control).
"""
import argparse
import json
import socket
import struct
import threading
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from unitree_api.msg import Request
from unitree_go.msg import SportModeState, WirelessController

CLASSIC_WALK_API_ID = 2049
CLASSIC_WALK_STATE_CODE = 2010


class Go2RobotBridge(Node):
    def __init__(
        self,
        port: int,
        enable_control: bool,
        max_vx: float,
        max_vy: float,
        max_vyaw: float,
        deadband_vx: float,
        deadband_vy: float,
        deadband_vyaw: float,
        min_vx: float,
        min_vy: float,
        min_vyaw: float,
        classic_gait: bool = True,
    ):
        super().__init__("go2_real_bridge_robot")
        self.enable_control = enable_control
        self.classic_gait = classic_gait
        self.max_vx = max_vx
        self.max_vy = max_vy
        self.max_vyaw = max_vyaw
        self.deadband_vx = deadband_vx
        self.deadband_vy = deadband_vy
        self.deadband_vyaw = deadband_vyaw
        self.min_vx = min_vx
        self.min_vy = min_vy
        self.min_vyaw = min_vyaw

        self.client_lock = threading.Lock()
        self.send_lock = threading.Lock()
        self.client_sock = None
        self.last_cmd_time = 0.0
        self.moving = False
        self.manual_override_until = 0.0
        self.last_cloud_send = 0.0
        self.last_odom_send = 0.0
        self.sport_state = None
        self.last_gait_req_time = 0.0

        self.sport_pub = self.create_publisher(Request, "/api/sport/request", 10)

        sensor_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Odometry, "/utlidar/robot_odom", self._on_odom, sensor_qos)
        self.create_subscription(PointCloud2, "/utlidar/cloud", self._on_cloud, sensor_qos)
        self.create_subscription(WirelessController, "/wirelesscontroller", self._on_rc, sensor_qos)
        self.create_subscription(SportModeState, "/lf/sportmodestate", self._on_sport_state, sensor_qos)
        self.create_subscription(SportModeState, "/sportmodestate", self._on_sport_state, sensor_qos)

        self.create_timer(0.05, self._watchdog_cb)

        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("0.0.0.0", port))
        self.srv.listen(2)
        threading.Thread(target=self._accept_loop, daemon=True).start()

        mode_str = "ARMED (CONTROL ENABLED)" if enable_control else "READ-ONLY TELEMETRY (SAFE)"
        self.get_logger().info(f"Go2RobotBridge listening on 0.0.0.0:{port} [{mode_str}]")

    def _send_packet(self, pkt_type: bytes, payload: bytes):
        header = struct.pack("<cI", pkt_type, len(payload))
        with self.client_lock:
            sock = self.client_sock
        if sock is None:
            return
        try:
            with self.send_lock:
                sock.sendall(header + payload)
        except Exception:
            with self.client_lock:
                if self.client_sock is sock:
                    self.client_sock = None
            try:
                sock.close()
            except Exception:
                pass
            if self.moving:
                self._publish_stop()

    def _accept_loop(self):
        while rclpy.ok():
            try:
                conn, addr = self.srv.accept()
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                conn.settimeout(0.5)
                with self.client_lock:
                    old = self.client_sock
                    self.client_sock = conn
                if old is not None:
                    try:
                        old.close()
                    except Exception:
                        pass
                self.get_logger().info(f"Host connected from {addr}")
                threading.Thread(target=self._recv_loop, args=(conn,), daemon=True).start()
            except Exception:
                time.sleep(0.2)

    def _recv_exact(self, conn, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n and rclpy.ok():
            try:
                chunk = conn.recv(n - len(buf))
            except socket.timeout:
                continue
            if not chunk:
                return b""
            buf.extend(chunk)
        return bytes(buf) if len(buf) == n else b""

    def _recv_loop(self, conn):
        try:
            while rclpy.ok():
                hdr = self._recv_exact(conn, 5)
                if not hdr:
                    break
                ptype, length = struct.unpack("<cI", hdr)
                if length > 1_000_000:
                    break
                payload = self._recv_exact(conn, length) if length > 0 else b""
                if length > 0 and not payload:
                    break

                if ptype == b"V" and len(payload) == 24:
                    vx, vy, vyaw = struct.unpack("<ddd", payload)
                    self._handle_cmd_vel(vx, vy, vyaw)
                elif ptype == b"S":
                    self._publish_stop()
        except Exception:
            pass
        finally:
            with self.client_lock:
                if self.client_sock is conn:
                    self.client_sock = None
            if self.moving:
                self._publish_stop()
            try:
                conn.close()
            except Exception:
                pass
            self.get_logger().info("Host disconnected")

    def _on_rc(self, msg: WirelessController):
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
        payload = struct.pack("<ffffi", msg.lx, msg.ly, msg.rx, msg.ry, int(msg.keys))
        self._send_packet(b"W", payload)

    def _on_odom(self, msg: Odometry):
        now = time.time()
        if now - self.last_odom_send < 0.018:  # ~50Hz over Wi-Fi
            return
        self.last_odom_send = now
        stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        w = msg.twist.twist.angular
        payload = struct.pack(
            "<11d", stamp_s, p.x, p.y, p.z, q.x, q.y, q.z, q.w, v.x, v.y, w.z
        )
        self._send_packet(b"O", payload)

    def _on_cloud(self, msg: PointCloud2):
        now = time.time()
        if now - self.last_cloud_send < 0.06:  # up to ~15Hz
            return
        self.last_cloud_send = now
        num_pts = msg.width * msg.height
        if num_pts == 0 or len(msg.data) < num_pts * msg.point_step:
            return
        raw = np.frombuffer(msg.data, dtype=np.uint8)[: num_pts * msg.point_step].reshape(
            num_pts, msg.point_step
        )
        xyz = np.ascontiguousarray(raw[:, :12]).view(np.float32).reshape(num_pts, 3)
        dists = np.linalg.norm(xyz, axis=1)
        mask = np.isfinite(xyz).all(axis=1) & (dists > 0.35) & (dists < 15.0)
        pts = xyz[mask]
        if len(pts) > 2200:
            idx = np.random.choice(len(pts), 2200, replace=False)
            pts = pts[idx]
        stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        payload = struct.pack("<d", stamp_s) + pts.astype(np.float32).tobytes()
        self._send_packet(b"C", payload)

    @staticmethod
    def _shape_axis(val: float, deadband: float, min_step: float, max_limit: float) -> float:
        """Zero sub-deadband noise and lift tiny non-zero commands to a clean stepping floor."""
        if abs(val) < deadband:
            return 0.0
        mag = min(max_limit, max(min_step, abs(val)))
        return mag if val > 0.0 else -mag

    def _on_sport_state(self, msg: SportModeState):
        code = int(msg.error_code)
        if code != self.sport_state:
            self.sport_state = code
            if code == CLASSIC_WALK_STATE_CODE:
                self.get_logger().info("Go2 gait confirmed: CLASSIC WALK (state=2010)")

    def _ensure_classic_gait(self):
        if not self.enable_control or not self.classic_gait:
            return
        if self.sport_state == CLASSIC_WALK_STATE_CODE:
            return
        now = time.time()
        if now < self.manual_override_until or (now - self.last_gait_req_time) < 1.0:
            return
        # Only request ClassicWalk from normal standing/agile/walk states
        if self.sport_state not in (None, 100, 1002, 1013, 1015):
            return
        rq = Request()
        rq.header.identity.id = time.monotonic_ns()
        rq.header.identity.api_id = CLASSIC_WALK_API_ID  # 2049 ClassicWalk
        rq.header.lease.id = 0
        rq.header.policy.priority = 0
        rq.header.policy.noreply = True
        rq.parameter = json.dumps({"data": True}, separators=(",", ":"))
        rq.binary = []
        self.sport_pub.publish(rq)
        self.last_gait_req_time = now
        self.get_logger().info(f"Requested Classic Walk gait (api_id=2049, current_state={self.sport_state})")

    def _handle_cmd_vel(self, vx: float, vy: float, vyaw: float):
        if not self.enable_control:
            return
        if time.time() < self.manual_override_until:
            return
        self._ensure_classic_gait()
        vx = self._shape_axis(vx, self.deadband_vx, self.min_vx, self.max_vx)
        vy = self._shape_axis(vy, self.deadband_vy, self.min_vy, self.max_vy)
        vyaw = self._shape_axis(vyaw, self.deadband_vyaw, self.min_vyaw, self.max_vyaw)
        if vx == 0.0 and vy == 0.0 and vyaw == 0.0:
            if self.moving:
                self._publish_stop()
            return
        rq = Request()
        rq.header.identity.id = time.monotonic_ns()
        rq.header.identity.api_id = 1008  # Move
        rq.header.lease.id = 0
        rq.header.policy.priority = 0
        rq.header.policy.noreply = True
        rq.parameter = json.dumps({"x": vx, "y": vy, "z": vyaw}, separators=(",", ":"))
        rq.binary = []
        self.sport_pub.publish(rq)
        self.last_cmd_time = time.time()
        self.moving = True

    def _publish_stop(self):
        if not self.enable_control:
            self.moving = False
            return
        rq = Request()
        rq.header.identity.id = time.monotonic_ns()
        rq.header.identity.api_id = 1003  # StopMove
        rq.header.lease.id = 0
        rq.header.policy.priority = 0
        rq.header.policy.noreply = True
        rq.parameter = "{}"
        rq.binary = []
        self.sport_pub.publish(rq)
        self.moving = False

    def _watchdog_cb(self):
        self._ensure_classic_gait()
        if self.moving and (time.time() - self.last_cmd_time > 0.40):
            self._publish_stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=19090)
    parser.add_argument("--enable-control", action="store_true", help="Arm /api/sport/request Move forwarding")
    parser.add_argument("--classic-gait", dest="classic_gait", action="store_true", default=True, help="Keep Go2 in Classic Walk gait (api_id=2049, state=2010)")
    parser.add_argument("--no-classic-gait", dest="classic_gait", action="store_false", help="Do not switch to Classic Walk gait")
    parser.add_argument("--max-vx", type=float, default=0.55)
    parser.add_argument("--max-vy", type=float, default=0.30)
    parser.add_argument("--max-vyaw", type=float, default=0.80)
    parser.add_argument("--deadband-vx", type=float, default=0.05)
    parser.add_argument("--deadband-vy", type=float, default=0.05)
    parser.add_argument("--deadband-vyaw", type=float, default=0.10)
    parser.add_argument("--min-vx", type=float, default=0.10)
    parser.add_argument("--min-vy", type=float, default=0.09)
    parser.add_argument("--min-vyaw", type=float, default=0.20)
    args = parser.parse_args()

    rclpy.init()
    node = Go2RobotBridge(
        args.port,
        args.enable_control,
        args.max_vx,
        args.max_vy,
        args.max_vyaw,
        args.deadband_vx,
        args.deadband_vy,
        args.deadband_vyaw,
        args.min_vx,
        args.min_vy,
        args.min_vyaw,
        args.classic_gait,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._publish_stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
