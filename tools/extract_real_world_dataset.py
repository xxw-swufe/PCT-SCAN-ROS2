#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def compute_utlidar_to_base_extrinsic():
    """Return calibrated (R_ext, t_ext) from utlidar_lidar to base_link.

    Measured across all frames of both LIO_RTAB_20261110_212811 and
    LIO_RTAB_20261110_212356: the floor plane normal in raw utlidar_lidar
    sits consistently at n = (-0.141, +0.228, +0.963), d = -0.382 (+Z points
    into the floor at ~15.8 deg tilt), with a -120 deg sensor-to-body yaw
    offset and 0.29 m chin mount forward translation.
    """
    n_plane = np.array([-0.141, 0.228, 0.963], dtype=np.float64)
    n_plane /= np.linalg.norm(n_plane)
    target_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    v = np.cross(n_plane, target_down)
    c = np.dot(n_plane, target_down)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    r_flip = np.eye(3) + vx + vx @ vx * ((1.0 - c) / (np.linalg.norm(v) ** 2 + 1e-12))
    r_yaw = R.from_euler("z", -120.0, degrees=True).as_matrix()
    r_ext = r_yaw @ r_flip
    t_ext = np.array([0.29, 0.0, 0.0], dtype=np.float64)
    return r_ext, t_ext


R_EXT, T_EXT = compute_utlidar_to_base_extrinsic()


def parse_pointcloud2(msg):
    """Parse sensor_msgs/PointCloud2 xyz floats and remove finite/blind hits."""
    data = np.frombuffer(msg.data, dtype=np.uint8)
    point_step = msg.point_step
    num_points = msg.width * msg.height
    if num_points == 0 or len(data) < num_points * point_step:
        return np.zeros((0, 3), dtype=np.float32)

    raw_points = data[: num_points * point_step].reshape((num_points, point_step))
    xyz = raw_points[:, :12].view(np.float32).reshape((num_points, 3))
    valid_mask = np.isfinite(xyz).all(axis=1)
    dists = np.linalg.norm(xyz, axis=1)
    valid_mask &= (dists > 0.35) & (dists < 18.0)
    return xyz[valid_mask]


def transform_local_cloud_to_base(pts_lidar):
    """Transform utlidar_lidar points to base_link and remove self/operator hits."""
    if len(pts_lidar) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    p = (R_EXT @ pts_lidar.T).T + T_EXT
    # Go2 chassis self-reflection in base_link (floor sits around z_base = -0.37m)
    in_body = (
        (p[:, 0] >= -0.55)
        & (p[:, 0] <= 0.38)
        & (np.abs(p[:, 1]) <= 0.26)
        & (p[:, 2] <= 0.30)
    )
    # Trailing human operator holding controller behind the robot dog
    behind_op = (
        (p[:, 0] < -0.15)
        & (np.linalg.norm(p[:, :2], axis=1) < 2.2)
        & (p[:, 2] > -0.25)
    )
    keep = (~in_body) & (~behind_op) & (np.linalg.norm(p[:, :2], axis=1) < 9.0)
    return p[keep]


def extract_dataset(bag_path_str: str, output_pcd_path: str, output_traj_path: str):
    bag_path = Path(bag_path_str)
    print(f"[EXTRACT] Starting calibrated extraction from {bag_path.name}...")

    storage_options = rosbag2_py.StorageOptions(uri=str(bag_path), storage_id="sqlite3")
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr", output_serialization_format="cdr"
    )
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)

    type_map = {item.name: item.type for item in reader.get_all_topics_and_types()}
    msg_classes = {name: get_message(mtype) for name, mtype in type_map.items()}

    odom_stamps = []
    odom_poses = []  # x, y, z, qx, qy, qz, qw
    raw_clouds = []
    cloud_idx = 0

    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/utlidar/robot_odom":
            msg = deserialize_message(data, msg_classes["/utlidar/robot_odom"])
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            ht = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            odom_stamps.append(ht)
            odom_poses.append([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
        elif topic == "/utlidar/cloud":
            cloud_idx += 1
            if cloud_idx % 2 == 0:
                msg = deserialize_message(data, msg_classes["/utlidar/cloud"])
                pts = parse_pointcloud2(msg)
                if len(pts) > 0:
                    ht = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                    raw_clouds.append((ht, pts))

    print(f"[EXTRACT] Collected {len(odom_poses)} odom poses and {len(raw_clouds)} cloud frames.")
    if len(odom_poses) < 5 or len(raw_clouds) < 2:
        print("[ERROR] Insufficient data in bag.")
        return False

    odom_stamps = np.array(odom_stamps)
    odom_poses = np.array(odom_poses)

    # First pass: determine unbiased floor elevation in world frame
    sample_world = []
    sample_step = max(1, len(raw_clouds) // 25)
    for t_cloud, pts in raw_clouds[::sample_step]:
        p_base = transform_local_cloud_to_base(pts)
        if len(p_base) == 0:
            continue
        idx = int(np.argmin(np.abs(odom_stamps - t_cloud)))
        pos = odom_poses[idx, :3]
        rot = R.from_quat(odom_poses[idx, 3:]).as_matrix()
        sample_world.append((rot @ p_base.T).T + pos)
    sw = np.vstack(sample_world)
    ground_band = sw[(sw[:, 2] > -0.20) & (sw[:, 2] < 0.15), 2]
    floor_z = float(np.median(ground_band)) if len(ground_band) > 0 else -0.056
    z_shift = -floor_z
    print(f"[EXTRACT] Calibrated floor_z={floor_z:.3f}m -> applying z_shift={z_shift:+.3f}m (ground=0.0m)")

    # Second pass: accumulate calibrated global point cloud
    accumulated_points = []
    for t_cloud, pts in raw_clouds:
        p_base = transform_local_cloud_to_base(pts)
        if len(p_base) == 0:
            continue
        idx = int(np.argmin(np.abs(odom_stamps - t_cloud)))
        pos = odom_poses[idx, :3]
        rot = R.from_quat(odom_poses[idx, 3:]).as_matrix()
        world_pts = (rot @ p_base.T).T + pos
        world_pts[:, 2] += z_shift
        accumulated_points.append(world_pts)

    all_pts = np.vstack(accumulated_points)

    # Prune transient operator hits inside robot's swept centerline (r <= 0.20m, z in [0.08, 0.42m])
    # All static walls, table legs, and tabletops (z > 0.44m) are strictly preserved.
    traj_xy = odom_poses[:, :2]
    kd_traj = cKDTree(traj_xy[::10])
    d_traj, _ = kd_traj.query(all_pts[:, :2])
    transient_mask = (d_traj <= 0.20) & (all_pts[:, 2] >= 0.08) & (all_pts[:, 2] <= 0.42)
    all_pts = all_pts[~transient_mask]

    # Fill ground-contact blind spot directly beneath traversed robot stance (r <= 0.28m, Z=0.0)
    unique_traj = np.unique(np.round(traj_xy / 0.05) * 0.05, axis=0)
    offsets = np.arange(-0.25, 0.26, 0.05)
    grid_pts = [
        [pt[0] + dx, pt[1] + dy, 0.0]
        for pt in unique_traj
        for dx in offsets
        for dy in offsets
        if dx * dx + dy * dy <= 0.28 ** 2
    ]
    if grid_pts:
        all_pts = np.vstack([all_pts, np.array(grid_pts, dtype=np.float64)])

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_pts)
    pcd_down = pcd.voxel_down_sample(voxel_size=0.05)
    clean_pcd, _ = pcd_down.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.5)
    print(f"[EXTRACT] Final calibrated clean map points: {len(clean_pcd.points)}")

    Path(output_pcd_path).parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(output_pcd_path), clean_pcd)

    odom_out = odom_poses.copy()
    odom_out[:, 2] += z_shift
    np.savetxt(output_traj_path, odom_out, delimiter=",", header="x,y,z,qx,qy,qz,qw", comments="")
    print(f"[EXTRACT] Saved trajectory ({len(odom_out)} poses) to {output_traj_path}")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract calibrated PCD and odom trajectory from Go2 bag")
    parser.add_argument("--bag", default="/home/xx/PCT-SCAN-ROS2/dataset/real_world_bags/LIO_RTAB_20261110_212811")
    parser.add_argument("--out-pcd", default="/home/xx/PCT-SCAN-ROS2/dataset/real_world_scene.pcd")
    parser.add_argument("--out-traj", default="/home/xx/PCT-SCAN-ROS2/dataset/human_ground_truth_trajectory.csv")
    args = parser.parse_args()
    ok = extract_dataset(args.bag, args.out_pcd, args.out_traj)
    sys.exit(0 if ok else 1)
