#!/usr/bin/env python3
import sys
import json
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path("/home/xx/PCT-SCAN-ROS2")
sys.path.insert(0, str(PROJECT_ROOT / "tools"))
from extract_real_world_dataset import parse_pointcloud2, transform_local_cloud_to_base

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import interp1d

CACHE_DIR = PROJECT_ROOT / "dataset" / "replay_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def generate_replay_timeline(bag_name: str, force_recompute: bool = False):
    cache_file = CACHE_DIR / f"{bag_name}.json"
    if cache_file.exists() and not force_recompute:
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    bag_path = PROJECT_ROOT / "dataset" / "real_world_bags" / bag_name
    if not bag_path.exists():
        raise FileNotFoundError(f"Bag not found: {bag_path}")

    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=str(bag_path), storage_id="sqlite3")
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )
    reader.open(storage_options, converter_options)
    topic_types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}

    odom_bag_times, odom_hdr_times, odom_poses, odom_twists = [], [], [], []
    stick_bag_times, stick_vals = [], []
    clouds = []  # (bag_t, hdr_t, base_link_pts)

    filter_topics = {"/utlidar/robot_odom", "/wirelesscontroller", "/utlidar/cloud"}

    while reader.has_next():
        topic, data, stamp = reader.read_next()
        if topic not in filter_topics:
            continue
        msg = deserialize_message(data, topic_types[topic])
        bag_t = stamp * 1e-9

        if topic == "/utlidar/robot_odom":
            p = msg.pose.pose.position
            o = msg.pose.pose.orientation
            v = msg.twist.twist.linear
            w = msg.twist.twist.angular
            rot = R.from_quat([o.x, o.y, o.z, o.w])
            yaw = float(rot.as_euler("zyx")[0])
            hdr_t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            odom_bag_times.append(bag_t)
            odom_hdr_times.append(hdr_t)
            odom_poses.append([float(p.x), float(p.y), float(p.z), yaw, float(o.x), float(o.y), float(o.z), float(o.w)])
            odom_twists.append([float(v.x), float(v.y), float(w.z)])

        elif topic == "/wirelesscontroller":
            lx = float(getattr(msg, "lx", 0.0))
            ly = float(getattr(msg, "ly", 0.0))
            rx = float(getattr(msg, "rx", 0.0))
            ry = float(getattr(msg, "ry", 0.0))
            stick_bag_times.append(bag_t)
            stick_vals.append([lx, ly, rx, ry])

        elif topic == "/utlidar/cloud":
            pts = parse_pointcloud2(msg)
            if len(pts) > 0:
                p_base = transform_local_cloud_to_base(pts)
                # Keep obstacle-height hits relative to robot base (floor is ~ -0.37m; keep > -0.25m)
                p_obs = p_base[(p_base[:, 2] > -0.25) & (p_base[:, 2] < 0.85)]
                if len(p_obs) > 180:
                    idx = np.random.choice(len(p_obs), 180, replace=False)
                    p_obs = p_obs[idx]
                hdr_t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                clouds.append((bag_t, hdr_t, p_obs))

    if not odom_bag_times:
        raise ValueError("No /utlidar/robot_odom messages found in bag")

    t_start = odom_bag_times[0]
    t_end = odom_bag_times[-1]
    duration = t_end - t_start

    odom_bag_times = np.array(odom_bag_times) - t_start
    odom_hdr_times = np.array(odom_hdr_times)
    odom_poses = np.array(odom_poses)
    odom_twists = np.array(odom_twists)

    # 10Hz sampling grid
    step = 0.1
    sample_times = np.arange(0.0, duration, step)

    interp_pos_x = interp1d(odom_bag_times, odom_poses[:, 0], fill_value="extrapolate")
    interp_pos_y = interp1d(odom_bag_times, odom_poses[:, 1], fill_value="extrapolate")
    interp_pos_z = interp1d(odom_bag_times, odom_poses[:, 2], fill_value="extrapolate")
    interp_yaw = interp1d(odom_bag_times, np.unwrap(odom_poses[:, 3]), fill_value="extrapolate")
    interp_vx = interp1d(odom_bag_times, odom_twists[:, 0], fill_value="extrapolate")
    interp_vy = interp1d(odom_bag_times, odom_twists[:, 1], fill_value="extrapolate")
    interp_wz = interp1d(odom_bag_times, odom_twists[:, 2], fill_value="extrapolate")

    if stick_bag_times:
        stick_t = np.array(stick_bag_times) - t_start
        stick_v = np.array(stick_vals)
        interp_lx = interp1d(stick_t, stick_v[:, 0], bounds_error=False, fill_value=0.0)
        interp_ly = interp1d(stick_t, stick_v[:, 1], bounds_error=False, fill_value=0.0)
        interp_rx = interp1d(stick_t, stick_v[:, 2], bounds_error=False, fill_value=0.0)
        interp_ry = interp1d(stick_t, stick_v[:, 3], bounds_error=False, fill_value=0.0)
    else:
        interp_lx = lambda t: np.zeros_like(t)
        interp_ly = lambda t: np.zeros_like(t)
        interp_rx = lambda t: np.zeros_like(t)
        interp_ry = lambda t: np.zeros_like(t)

    cloud_bag_times = np.array([c[0] - t_start for c in clouds]) if clouds else np.array([])

    # Choose calibrated static PCD matching bag (floor at Z=0.0 -> dog-height obstacles in [0.10, 0.45m])
    pcd_candidate = (
        PROJECT_ROOT / "dataset" / "cruise_212356_scene.pcd"
        if "212356" in bag_name and (PROJECT_ROOT / "dataset" / "cruise_212356_scene.pcd").exists()
        else PROJECT_ROOT / "dataset" / "real_world_scene.pcd"
    )
    obs_kd = None
    if pcd_candidate.exists():
        import open3d as o3d
        from scipy.spatial import cKDTree

        pcd = o3d.io.read_point_cloud(str(pcd_candidate))
        pcd_pts = np.asarray(pcd.points)
        obs_pts = pcd_pts[(pcd_pts[:, 2] >= 0.10) & (pcd_pts[:, 2] <= 0.45)][:, :2]
        if len(obs_pts) > 0:
            obs_kd = cKDTree(obs_pts)

    frames = []
    for st in sample_times:
        x = float(interp_pos_x(st))
        y = float(interp_pos_y(st))
        z = float(interp_pos_z(st))
        yaw = float(interp_yaw(st))
        vx = float(interp_vx(st))
        vy = float(interp_vy(st))
        wz = float(interp_wz(st))
        v_linear = float(np.hypot(vx, vy))

        lx = float(interp_lx(st))
        ly = float(interp_ly(st))
        rx = float(interp_rx(st))
        ry = float(interp_ry(st))

        min_clearance = 0.50
        if obs_kd is not None:
            d, _ = obs_kd.query([x, y], k=1)
            min_clearance = max(0.02, float(d) - 0.18)

        cloud_sample = []
        if len(cloud_bag_times) > 0:
            c_idx = int(np.argmin(np.abs(cloud_bag_times - st)))
            if abs(cloud_bag_times[c_idx] - st) < 0.6:
                _, c_hdr_t, base_pts = clouds[c_idx]
                if len(base_pts) > 0:
                    # Use exact header.stamp odom pose for transforming calibrated base_link scan to world
                    oi = int(np.argmin(np.abs(odom_hdr_times - c_hdr_t)))
                    c_pos = odom_poses[oi, :3]
                    c_rot = R.from_quat(odom_poses[oi, 4:]).as_matrix()
                    w_pts = (c_rot @ base_pts.T).T + c_pos
                    if len(w_pts) > 70:
                        w_pts = w_pts[np.random.choice(len(w_pts), 70, replace=False)]
                    cloud_sample = np.round(w_pts[:, :2], 2).tolist()

        frames.append({
            "t": round(st, 2),
            "pose": [round(x, 3), round(y, 3), round(z, 3), round(yaw, 3)],
            "v": round(v_linear, 2),
            "wz": round(wz, 2),
            "stick": [round(lx, 2), round(ly, 2), round(rx, 2), round(ry, 2)],
            "clearance": round(min_clearance, 2),
            "cloud": cloud_sample,
        })

    timeline = {
        "bag_name": bag_name,
        "duration_sec": round(duration, 2),
        "total_frames": len(frames),
        "fps": 10,
        "frames": frames,
    }

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(timeline, f, ensure_ascii=False)

    print(f"[REPLAY] Generated calibrated timeline for {bag_name}: {len(frames)} frames ({duration:.1f}s)")
    return timeline


if __name__ == "__main__":
    bag = sys.argv[1] if len(sys.argv) > 1 else "LIO_RTAB_20261110_212811"
    res = generate_replay_timeline(bag, force_recompute=True)
    print("Done! Total frames:", res["total_frames"], "Duration:", res["duration_sec"])
