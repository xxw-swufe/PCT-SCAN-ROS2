"""Launch real-world Unitree Go2 PCT + SCAN navigation using live /go2_real/* streams."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    project_root = os.environ.get("PCT_SCAN_ROS2_ROOT", "/home/xx/PCT-SCAN-ROS2")
    default_tomogram = os.path.join(project_root, "dataset", "real_world_tomogram.pickle")
    default_pcd = os.path.join(project_root, "dataset", "real_world_scene.pcd")

    bridge_share = get_package_share_directory("pct_scan_bridge")
    scan_share = get_package_share_directory("scan_planner")
    go2_share = get_package_share_directory("go2_description")

    planner_yaml = os.path.join(scan_share, "config", "planner.yaml")
    controllers_yaml = os.path.join(scan_share, "config", "controllers.yaml")

    declarations = [
        DeclareLaunchArgument("navi_mode", default_value="3"),
        DeclareLaunchArgument("live_global", default_value="false"),
        DeclareLaunchArgument("global_cloud_topic", default_value="/go2_real/cloud_world"),
        DeclareLaunchArgument("global_odom_topic", default_value="/go2_real/odom"),
        DeclareLaunchArgument("tomogram_path", default_value=default_tomogram),
        DeclareLaunchArgument("pcd_map_file", default_value=default_pcd),
        DeclareLaunchArgument("use_rviz", default_value="true"),
        DeclareLaunchArgument("plan_on_startup", default_value="false"),
        DeclareLaunchArgument("publish_tomogram", default_value="true"),
        DeclareLaunchArgument("enable_interactive_markers", default_value="true"),
        DeclareLaunchArgument("preferred_clearance", default_value="0.28"),
        DeclareLaunchArgument("clearance_cost", default_value="10.0"),
        DeclareLaunchArgument("astar_step_cost_weight", default_value="0.8"),
        DeclareLaunchArgument("max_vel", default_value="0.55"),
        DeclareLaunchArgument("max_acc", default_value="0.75"),
        DeclareLaunchArgument("planning_horizon", default_value="3.5"),
        DeclareLaunchArgument("use_scene_waypoint_overrides", default_value="false"),
        DeclareLaunchArgument("scene_start_x", default_value="0.0"),
        DeclareLaunchArgument("scene_start_y", default_value="0.0"),
        DeclareLaunchArgument("scene_start_z", default_value="0.0"),
        DeclareLaunchArgument("scene_goal_x", default_value="1.5"),
        DeclareLaunchArgument("scene_goal_y", default_value="0.0"),
        DeclareLaunchArgument("scene_goal_z", default_value="0.0"),
    ]

    bridge = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(bridge_share, "launch", "pct_bridge.launch.py")
        ),
        condition=IfCondition(
            PythonExpression([
                "'",
                LaunchConfiguration("navi_mode"),
                "' == '3' and '",
                LaunchConfiguration("live_global"),
                "' != 'true'",
            ])
        ),
        launch_arguments={
            "tomogram_path": LaunchConfiguration("tomogram_path"),
            "rsg_root": os.path.join(project_root, "dataset"),
            "scene_name": "building",
            "coord_mode": "identity",
            "path_topic": "/pct_path",
            "publish_tomogram": LaunchConfiguration("publish_tomogram"),
            "plan_on_startup": LaunchConfiguration("plan_on_startup"),
            "enable_interactive_markers": LaunchConfiguration("enable_interactive_markers"),
            "plan_on_marker_release": "false",
            "snap_search_radius_cells": "12",
            "restrict_endpoints_to_main_components": "false",
            "endpoint_height_tolerance": "0.4",
            "centerline_bias_enabled": "true",
            "preferred_clearance": LaunchConfiguration("preferred_clearance"),
            "clearance_cost": LaunchConfiguration("clearance_cost"),
            "astar_step_cost_weight": LaunchConfiguration("astar_step_cost_weight"),
            "tomogram_visual_min_cost": "0.0",
            "tomogram_visual_max_cost": "50.0",
            "use_scene_waypoint_overrides": LaunchConfiguration("use_scene_waypoint_overrides"),
            "scene_start_x": LaunchConfiguration("scene_start_x"),
            "scene_start_y": LaunchConfiguration("scene_start_y"),
            "scene_start_z": LaunchConfiguration("scene_start_z"),
            "scene_goal_x": LaunchConfiguration("scene_goal_x"),
            "scene_goal_y": LaunchConfiguration("scene_goal_y"),
            "scene_goal_z": LaunchConfiguration("scene_goal_z"),
        }.items(),
    )

    learned_live_params = os.path.join(project_root, "dataset", "learned_live_global_params.yaml")
    live_global_params = [
        {
            "use_sim_time": False,
            "cloud_topic": LaunchConfiguration("global_cloud_topic"),
            "odom_topic": LaunchConfiguration("global_odom_topic"),
            "goal_topic": "/move_base_simple/goal",
            "path_topic": "/pct_path",
            "map_topic": "/global_costmap",
            "frame_id": "world",
            "map_size_m": 40.0,
            "resolution": 0.10,
            "robot_radius": 0.28,
            "preferred_clearance": 0.60,
            "clearance_weight": 2.4,
            "obs_min_z": 0.15,
        }
    ]
    if os.path.isfile(learned_live_params):
        live_global_params.append(learned_live_params)

    live_global_planner = Node(
        package="pct_scan_bridge",
        executable="live_global_planner",
        name="live_global_planner",
        output="screen",
        condition=IfCondition(LaunchConfiguration("live_global")),
        parameters=live_global_params,
    )

    scan_planner = Node(
        package="scan_planner",
        executable="scan_planner_node",
        name="scan_planner_node",
        output="screen",
        parameters=[
            planner_yaml,
            {
                "use_sim_time": False,
                "fsm.navi_mode": ParameterValue(
                    PythonExpression([
                        "3 if '",
                        LaunchConfiguration("live_global"),
                        "' == 'true' else ",
                        LaunchConfiguration("navi_mode"),
                    ]),
                    value_type=int,
                ),
                "fsm.reference_path_min_distance": 0.15,
                "fsm.reference_path_simplify_tolerance": 0.1,
                "fsm.planning_horizon": LaunchConfiguration("planning_horizon"),
                "manager.planning_horizon": LaunchConfiguration("planning_horizon"),
                "manager.max_vel": LaunchConfiguration("max_vel"),
                "manager.max_acc": LaunchConfiguration("max_acc"),
                "optimization.max_vel": LaunchConfiguration("max_vel"),
                "optimization.max_acc": LaunchConfiguration("max_acc"),
                "grid_map.sensor_type": "lidar",
                "grid_map.cloud_is_world": False,
                "grid_map.need_extrinsic": False,
                "grid_map.min_obstacle_height": 0.16,
                "grid_map.min_obstacle_range": 0.20,
                "grid_map.p_hit": 0.72,
                "grid_map.double_cylinder_radius": 0.25,
                "grid_map.double_cylinder_offset": 0.18,
                "grid_map.obstacles_inflation_z_up": 0.28,
                "grid_map.obstacles_inflation_z_down": 0.12,
            },
        ],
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
        parameters=[controllers_yaml, {"use_sim_time": False}],
        remappings=[
            ("body_pose", "/go2_real/odom"),
            ("cloud", "/go2_real/cloud"),
            ("cmd_vel", "/cmd_vel"),
        ],
    )

    rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="go2_robot_state_publisher",
        output="screen",
        parameters=[
            {"use_sim_time": False},
            {
                "robot_description": Command(
                    ["xacro ", os.path.join(go2_share, "xacro", "robot.xacro"), " use_gazebo:=false"]
                )
            },
        ],
    )

    gait_pub = Node(
        package="scan_planner",
        executable="go2_gait_publisher",
        name="go2_gait_publisher",
        output="screen",
        parameters=[controllers_yaml, {"use_sim_time": False}],
        remappings=[("body_pose", "/go2_real/odom")],
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", os.path.join(scan_share, "rviz", "building.rviz")],
        parameters=[{"use_sim_time": False}],
        condition=IfCondition(LaunchConfiguration("use_rviz")),
    )

    return LaunchDescription([*declarations, bridge, live_global_planner, scan_planner, closed_loop, rsp, gait_pub, rviz])
