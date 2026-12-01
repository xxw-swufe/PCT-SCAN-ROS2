#!/usr/bin/env python3
"""Host-side ROS 2 Humble bridge for live Unitree Go2 telemetry and safe control.

Connects via TCP to go2_real_bridge_robot.py running on the Go2, applies the
calibrated 6-DOF utlidar_lidar -> base_link extrinsic, and publishes standard
ROS 2 Humble topics (/go2_real/odom, /go2_real/cloud, /go2_real/cloud_world,
and TF world -> base_link) aligned with PCT-SCAN-ROS2.
"""
import argparse
import collections
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation as R
from sensor_msgs.msg import Joy, PointCloud2, PointField
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_real_world_dataset import transform_local_cloud_to_base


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


class Go2HostBridge(Node):
    def __init__(self, robot_ip: str, port: int, enable_control: bool, z_shift: float):
        super().__init__("go2_real_bridge_host")
        self.robot_ip = robot_ip
        self.port = port
        self.enable_control = enable_control
        self.z_shift = z_shift

        self.sock_lock = threading.Lock()
        self.sock = None
        self.odom_ring = collections.deque(maxlen=200)  # (sensor_stamp, pos, rot_mat)

        sensor_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.odom_pub = self.create_publisher(Odometry, "/go2_real/odom", sensor_qos)
        self.cloud_pub = self.create_publisher(PointCloud2, "/go2_real/cloud", sensor_qos)
        self.cloud_world_pub = self.create_publisher(PointCloud2, "/go2_real/cloud_world", sensor_qos)
        self.rc_pub = self.create_publisher(Joy, "/go2_real/rc", sensor_qos)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)

        # Publish static world -> odom = identity and base -> base_link = identity
        # so RViz2 fixed frame "world", URDF root "base", and cloud frame "base_link" align.
        now_static = self.get_clock().now().to_msg()
        st_odom = TransformStamped()
        st_odom.header.stamp = now_static
        st_odom.header.frame_id = "world"
        st_odom.child_frame_id = "odom"
        st_odom.transform.rotation.w = 1.0

        st_base = TransformStamped()
        st_base.header.stamp = now_static
        st_base.header.frame_id = "base"
        st_base.child_frame_id = "base_link"
        st_base.transform.rotation.w = 1.0
        self.static_tf.sendTransform([st_odom, st_base])

        self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)

        self.stats = {"odom": 0, "cloud": 0, "rc": 0, "cmd": 0}
        self.create_timer(2.0, self._log_stats)
        threading.Thread(target=self._connect_loop, daemon=True).start()

        mode = "CONTROL FORWARDING ARMED" if enable_control else "READ-ONLY TELEMETRY"
        self.get_logger().info(f"Connecting to Go2 {robot_ip}:{port} [{mode}]...")

    def _log_stats(self):
        self.get_logger().info(
            f"Telemetry rx: odom={self.stats['odom']}, cloud={self.stats['cloud']}, rc={self.stats['rc']}, cmd_tx={self.stats['cmd']}"
        )

    def _on_cmd_vel(self, msg: Twist):
        if not self.enable_control:
            return
        payload = struct.pack("<ddd", msg.linear.x, msg.linear.y, msg.angular.z)
        pkt = struct.pack("<cI", b"V", len(payload)) + payload
        with self.sock_lock:
            if self.sock is not None:
                try:
                    self.sock.sendall(pkt)
                    self.stats["cmd"] += 1
                except Exception:
                    pass

    def _send_stop(self):
        pkt = struct.pack("<cI", b"S", 0)
        with self.sock_lock:
            if self.sock is not None:
                try:
                    self.sock.sendall(pkt)
                except Exception:
                    pass

    def _recv_exact(self, conn, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                return b""
            buf.extend(chunk)
        return bytes(buf)

    def _connect_loop(self):
        while rclpy.ok():
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(5.0)
                s.connect((self.robot_ip, self.port))
                s.settimeout(None)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                with self.sock_lock:
                    self.sock = s
                self.get_logger().info(f"Connected to Go2 bridge at {self.robot_ip}:{self.port}")
                while rclpy.ok():
                    hdr = self._recv_exact(s, 5)
                    if not hdr:
                        break
                    ptype, length = struct.unpack("<cI", hdr)
                    if length > 2_000_000:
                        break
                    payload = self._recv_exact(s, length) if length > 0 else b""
                    if length > 0 and not payload:
                        break
                    self._dispatch_packet(ptype, payload)
            except Exception as exc:
                self.get_logger().warn(f"Bridge connection retry ({exc})...")
            finally:
                with self.sock_lock:
                    if self.sock is not None:
                        try:
                            self.sock.close()
                        except Exception:
                            pass
                        self.sock = None
                time.sleep(1.0)

    def _dispatch_packet(self, ptype: bytes, payload: bytes):
        now_msg = self.get_clock().now().to_msg()

        if ptype == b"O" and len(payload) == 88:
            stamp_s, x, y, z, qx, qy, qz, qw, vx, vy, wz = struct.unpack("<11d", payload)
            z_cal = z + self.z_shift
            pos = np.array([x, y, z_cal], dtype=np.float64)
            rot_mat = R.from_quat([qx, qy, qz, qw]).as_matrix()
            self.odom_ring.append((stamp_s, pos, rot_mat))

            odom = Odometry()
            odom.header.stamp = now_msg
            odom.header.frame_id = "world"
            odom.child_frame_id = "base"
            odom.pose.pose.position.x = float(x)
            odom.pose.pose.position.y = float(y)
            odom.pose.pose.position.z = float(z_cal)
            odom.pose.pose.orientation.x = float(qx)
            odom.pose.pose.orientation.y = float(qy)
            odom.pose.pose.orientation.z = float(qz)
            odom.pose.pose.orientation.w = float(qw)
            odom.twist.twist.linear.x = float(vx)
            odom.twist.twist.linear.y = float(vy)
            odom.twist.twist.angular.z = float(wz)
            self.odom_pub.publish(odom)

            tf = TransformStamped()
            tf.header.stamp = now_msg
            tf.header.frame_id = "world"
            tf.child_frame_id = "base"
            tf.transform.translation.x = float(x)
            tf.transform.translation.y = float(y)
            tf.transform.translation.z = float(z_cal)
            tf.transform.rotation.x = float(qx)
            tf.transform.rotation.y = float(qy)
            tf.transform.rotation.z = float(qz)
            tf.transform.rotation.w = float(qw)
            self.tf_broadcaster.sendTransform(tf)
            self.stats["odom"] += 1

        elif ptype == b"C" and len(payload) >= 8:
            stamp_s = struct.unpack("<d", payload[:8])[0]
            xyz_lidar = np.frombuffer(payload[8:], dtype=np.float32).reshape(-1, 3)
            pts_base = transform_local_cloud_to_base(xyz_lidar)
            if len(pts_base) == 0:
                return
            self.cloud_pub.publish(make_pointcloud2(pts_base, "base_link", now_msg))

            if self.odom_ring:
                best = min(self.odom_ring, key=lambda item: abs(item[0] - stamp_s))
                _, pos, rot_mat = best
                pts_world = (rot_mat @ pts_base.T).T + pos
                self.cloud_world_pub.publish(make_pointcloud2(pts_world, "world", now_msg))
            self.stats["cloud"] += 1

        elif ptype == b"W" and len(payload) == 20:
            lx, ly, rx, ry, keys = struct.unpack("<ffffi", payload)
            joy = Joy()
            joy.header.stamp = now_msg
            joy.header.frame_id = "base"
            joy.axes = [float(lx), float(ly), float(rx), float(ry)]
            joy.buttons = [int(keys)]
            self.rc_pub.publish(joy)
            self.stats["rc"] += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-ip", default="10.243.252.50")
    parser.add_argument("--port", type=int, default=19090)
    parser.add_argument("--enable-control", action="store_true")
    parser.add_argument("--z-shift", type=float, default=0.071)
    args = parser.parse_args()

    rclpy.init()
    node = Go2HostBridge(args.robot_ip, args.port, args.enable_control, args.z_shift)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if args.enable_control:
            node._send_stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
