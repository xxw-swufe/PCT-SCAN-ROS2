"""100% Onboard Go2 autonomous navigation launch (ROS 2 Foxy & Humble compatible).

Launches zero-TCP go2_onboard_bridge + persistent global A* replanner +
SCAN 3D local B-spline planner + quadruped leg-guard closed-loop controller
directly on the Unitree Go2 Orin with no PC or RViz dependencies.

NOTE (ROS 2 Foxy compatibility):
In ROS 2 Foxy, `rcl_yaml_param_parser` gives explicit node-name YAML sections
(e.g. `scan_planner_node:`) higher precedence than wildcard `/**` sections
generated from inline launch dicts, regardless of order in `parameters=[...]`.
We therefore load base YAML files in Python and merge all onboard overrides
into a SINGLE unified dict per node so every parameter is guaranteed to apply
identically on both Foxy and Humble.
"""

import os
import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _load_yaml_node_params(yaml_path: str, node_key: str) -> dict:
    if not os.path.isfile(yaml_path):
        return {}
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if node_key in data and isinstance(data[node_key], dict):
        return dict(data[node_key].get("ros__parameters", {}) or {})
    if "/**" in data and isinstance(data["/**"], dict):
        return dict(data["/**"].get("ros__parameters", {}) or {})
    return {}


def _as_bool(val: str) -> bool:
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _launch_setup(context, *args, **kwargs):
    studio_root = os.environ.get("GO2_STUDIO_ROOT", "/home/unitree/go2_nav_studio")
    scan_share = get_package_share_directory("scan_planner")

    enable_control = _as_bool(LaunchConfiguration("enable_control").perform(context))
    classic_gait = _as_bool(LaunchConfiguration("classic_gait").perform(context))
    max_vel = float(LaunchConfiguration("max_vel").perform(context))
    max_acc = float(LaunchConfiguration("max_acc").perform(context))
    planning_horizon = float(LaunchConfiguration("planning_horizon").perform(context))

    planner_yaml = os.path.join(scan_share, "config", "planner.yaml")
    controllers_yaml = os.path.join(scan_share, "config", "controllers.yaml")
    learned_yaml = os.path.join(studio_root, "data", "learned_live_global_params.yaml")

    bridge_params = {
        "use_sim_time": False,
        "enable_control": enable_control,
        "classic_gait": classic_gait,
        "max_vx": max_vel,
        "max_vy": 0.30,
        "max_vyaw": 0.80,
        "cloud_rate_hz": 12.0,
    }

    live_global_params = {
        "use_sim_time": False,
        "cloud_topic": "/go2_real/cloud_world",
        "odom_topic": "/go2_real/odom",
        "goal_topic": "/move_base_simple/goal",
        "path_topic": "/pct_path",
        "map_topic": "/global_costmap",
        "frame_id": "world",
        "map_size_m": 40.0,
        "resolution": 0.10,
        "robot_radius": 0.30,
        "preferred_clearance": 0.65,
        "clearance_weight": 2.6,
        "unknown_cost_weight": 2.6,
        "obs_min_z": 0.15,
    }
    live_global_params.update(_load_yaml_node_params(learned_yaml, "live_global_planner"))

    scan_planner_params = _load_yaml_node_params(planner_yaml, "scan_planner_node")
    scan_planner_params.update(
        {
            "use_sim_time": False,
            "fsm.navi_mode": 3,
            "fsm.reference_path_min_distance": 0.15,
            "fsm.reference_path_simplify_tolerance": 0.10,
            "fsm.planning_horizon": planning_horizon,
            "manager.planning_horizon": planning_horizon,
            "manager.max_vel": max_vel,
            "manager.max_acc": max_acc,
            "optimization.max_vel": max_vel,
            "optimization.max_acc": max_acc,
            "grid_map.sensor_type": "lidar",
            "grid_map.cloud_is_world": False,
            "grid_map.need_extrinsic": False,
            "grid_map.min_obstacle_height": 0.16,
            "grid_map.min_obstacle_range": 0.22,
            "grid_map.p_hit": 0.72,
            "grid_map.double_cylinder_radius": 0.27,
            "grid_map.double_cylinder_offset": 0.18,
            "grid_map.obstacles_inflation_z_up": 0.28,
            "grid_map.obstacles_inflation_z_down": 0.30,
        }
    )

    closed_loop_params = _load_yaml_node_params(controllers_yaml, "closed_loop_controller")
    closed_loop_params.update(
        {
            "use_sim_time": False,
            "max_vx": max_vel,
            "max_vy": 0.30,
            "max_vyaw": 0.85,
            "finish_dist": 0.16,
        }
    )

    onboard_bridge = Node(
        package="pct_scan_bridge",
        executable="go2_onboard_bridge",
        name="go2_onboard_bridge",
        output="screen",
        parameters=[bridge_params],
    )

    live_global_planner = Node(
        package="pct_scan_bridge",
        executable="live_global_planner",
        name="live_global_planner",
        output="screen",
        parameters=[live_global_params],
    )

    scan_planner = Node(
        package="scan_planner",
        executable="scan_planner_node",
        name="scan_planner_node",
        output="screen",
        parameters=[scan_planner_params],
        remappings=[
            ("body_pose", "/go2_real/odom"),
            ("sensor_pose", "/go2_real/odom"),
            ("cloud", "/go2_real/cloud"),
            ("move_base_simple/goal", "/move_base_simple/goal"),
            ("initial_path", "/pct_path"),
        ],
    )

    closed_loop = Node(
        package="scan_planner",
        executable="closed_loop_controller",
        name="closed_loop_controller",
        output="screen",
        parameters=[closed_loop_params],
        remappings=[
            ("body_pose", "/go2_real/odom"),
            ("cloud", "/go2_real/cloud"),
            ("move_base_simple/goal", "/move_base_simple/goal"),
            ("cmd_vel", "/cmd_vel"),
        ],
    )

    return [onboard_bridge, live_global_planner, scan_planner, closed_loop]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("enable_control", default_value="true"),
            DeclareLaunchArgument("classic_gait", default_value="true"),
            DeclareLaunchArgument("max_vel", default_value="0.55"),
            DeclareLaunchArgument("max_acc", default_value="0.75"),
            DeclareLaunchArgument("planning_horizon", default_value="2.2"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
