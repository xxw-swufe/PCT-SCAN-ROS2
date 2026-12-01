import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from nav_msgs.msg import Path, Odometry
from scan_planner_msgs.msg import Bspline
import sys
import time

class VerificationMonitor(Node):
    def __init__(self):
        super().__init__('verification_monitor')
        self.pct_path_received = False
        self.bspline_count = 0
        self.trajectories = []
        self.poses = []
        
        # Transient local QoS in case /pct_path was published with latched/transient_local QoS
        qos_transient = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL
        )
        qos_volatile = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE
        )
        
        self.sub_pct = self.create_subscription(
            Path, '/pct_path', self.pct_cb, qos_transient
        )
        self.sub_pct_vol = self.create_subscription(
            Path, '/pct_path', self.pct_cb, qos_volatile
        )
        self.sub_bspline = self.create_subscription(
            Bspline, '/planning/bspline', self.bspline_cb, 10
        )
        self.sub_pose = self.create_subscription(
            Odometry, '/quad_0/body_pose', self.pose_cb, 10
        )
        self.start_time = time.time()
        
    def pct_cb(self, msg):
        if not self.pct_path_received and len(msg.poses) > 0:
            self.pct_path_received = True
            first_p = msg.poses[0].pose.position
            last_p = msg.poses[-1].pose.position
            print(f"[VERIFY] /pct_path received! Frame: {msg.header.frame_id}, Total poses: {len(msg.poses)}")
            print(f"         Start: ({first_p.x:.2f}, {first_p.y:.2f}, {first_p.z:.2f})")
            print(f"         Goal:  ({last_p.x:.2f}, {last_p.y:.2f}, {last_p.z:.2f})")
            
    def bspline_cb(self, msg):
        self.bspline_count += 1
        self.trajectories.append((msg.traj_id, msg.order, len(msg.pos_pts)))
        print(f"[VERIFY] /planning/bspline trajectory #{msg.traj_id} received (order={msg.order}, pos_pts={len(msg.pos_pts)}, total_count={self.bspline_count})")
        
    def pose_cb(self, msg):
        pos = msg.pose.pose.position
        if len(self.poses) == 0 or abs(pos.z - self.poses[-1][2]) > 0.2:
            self.poses.append((pos.x, pos.y, pos.z, time.time() - self.start_time))
            print(f"[VERIFY] Quadruped Pose: x={pos.x:.2f}, y={pos.y:.2f}, z={pos.z:.2f} (Z climbed to {pos.z:.2f} m)")

def main():
    rclpy.init()
    node = VerificationMonitor()
    
    start_t = time.time()
    print("[VERIFY] Starting monitoring loop (target: 8+ bsplines and Z climb)...")
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.bspline_count >= 8 and len(node.poses) >= 4:
                print("\n[VERIFY] Successfully collected required continuous B-spline trajectories and height changes!")
                break
            if time.time() - start_t > 45.0:
                print("\n[VERIFY] Verification window completed (45s).")
                break
    finally:
        print("\n=== VERIFICATION SUMMARY ===")
        print(f"PCT Path Received: {node.pct_path_received}")
        print(f"Total B-spline trajectories received: {node.bspline_count}")
        if node.poses:
            min_z = min(p[2] for p in node.poses)
            max_z = max(p[2] for p in node.poses)
            print(f"Go2 Robot initial Z: {node.poses[0][2]:.2f}m, current Z: {node.poses[-1][2]:.2f}m (Height delta: {max_z - min_z:.2f}m)")
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
