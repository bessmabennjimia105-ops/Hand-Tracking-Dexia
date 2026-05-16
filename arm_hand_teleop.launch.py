"""Launch the full 6-axis IK-based teleoperation pipeline.

This launch file starts:
  1. The MoveIt stack (robot model, controllers, RViz)
  2. The hand tracker camera node (hand_teleop_node)
  3. The hand bridge (coordinate transformer pixels -> meters)
  4. The hand follower (IK solver for all 6 joints)
  5. The Arduino bridge (serial communication to real robot)
  6. The pick & place scene manager
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, Shutdown
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    use_rviz = LaunchConfiguration("use_rviz")
    camera_index = LaunchConfiguration("camera_index")
    show_window = LaunchConfiguration("show_window")
    use_ros_camera = LaunchConfiguration("use_ros_camera")
    color_topic = LaunchConfiguration("color_topic")
    depth_topic = LaunchConfiguration("depth_topic")
    enable_pick_place = LaunchConfiguration("enable_pick_place")
    serial_port = LaunchConfiguration("serial_port")
    lpf_alpha = LaunchConfiguration("lpf_alpha")
    auto_start = LaunchConfiguration("auto_start")

    # ── 1. MoveIt stack (robot + controllers + RViz) ────────────────
    moveit_stack_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("moveit_bridge"),
                "launch",
                "dexia_moveit_stack.launch.py",
            )
        ),
        launch_arguments={
            "use_joint_state_gui": "false",
        }.items(),
    )

    # ── 2. Hand tracker (camera + MediaPipe) ────────────────────────
    hand_teleop_node = Node(
        package="robot_hri",
        executable="hand_teleop_node",
        name="hand_teleop_node",
        on_exit=Shutdown(),
        parameters=[
            {
                "use_ros_camera": use_ros_camera,
                "camera_index": camera_index,
                "show_window": show_window,
                "color_topic": color_topic,
                "depth_topic": depth_topic,
            }
        ],
        output="screen",
    )

    # ── 3. Hand Bridge (Pixels -> Meters) ───────────────────────────
    # Converts hand coordinates to target position in robot workspace (meters)
    hand_bridge = Node(
        package="robot_hri",
        executable="hand_bridge_node",
        name="hand_bridge",
        on_exit=Shutdown(),
        parameters=[
            {
                "x_limits": [0.22, 0.45],   # Forward/Backward
                "y_limits": [-0.30, 0.30], # Left/Right
                "z_limits": [0.10, 0.45],  # Up/Down
                "initial_pose": [0.30, 0.0, 0.30],
                "auto_start_tracking": auto_start,
                "lpf_alpha": 0.40,
                "delta_x_full_range_px": 300.0,
                "delta_y_full_range_px": 300.0,
                "delta_depth_full_range_mm": 300.0,
                "ratio_deadzone": 0.02,
                "gripper_command_topic": "/dexia/command/gripper",
            }
        ],
        output="screen",
    )

    # ── 4. Hand Follower (3D Spatial IK Control) ─────────────────────
    # Calculates joint angles from 3D target using Inverse Kinematics
    hand_follower = Node(
        package="robot_hri",
        executable="hand_follower_node",
        name="hand_follower",
        parameters=[
            {
                "arm_group_name": "dexia_arm",
                "ik_link_name": "link_6",
                "target_frame_id": "world",
                "joint_command_topic": "/dexia/command/joints",
                "gripper_command_topic": "/dexia/command/gripper",
                "goal_throttle_sec": 0.04,
                "min_goal_delta_m": 0.005,
                "ik_timeout_sec": 0.1,
            }
        ],
        output="screen",
    )

    # ── 5. Pick & Place scene manager ───────────────────────────────
    pick_place_node = Node(
        package="robot_hri",
        executable="pick_place_scene_node",
        name="pick_place_scene_node",
        condition=IfCondition(enable_pick_place),
        parameters=[
            {
                "frame_id": "base_link",
                "cube_id": "pick_cube",
                "cube_size": 0.035,
                "cube_start_xyz": [0.32, -0.22, 0.03],
                "cube_rgba": [0.2, 0.6, 1.0, 0.95],
                "place_target_xyz": [0.32, 0.22, 0.03],
                "place_target_rgba": [0.1, 0.9, 0.3, 0.4],
                "attach_link": "grasp_frame",
                "touch_links": ["gripper_left", "gripper_right", "grasp_frame"],
                "attach_distance_m": 0.15,
            }
        ],
        output="screen",
    )

    # ── 6. Arduino Bridge (Real Robot) ──────────────────────────────
    # CRITICAL: command_source=joint_states to receive IK pipeline output
    serial_port_arg = LaunchConfiguration("serial_port")
    arduino_bridge_node = Node(
        package="moveit_bridge",
        executable="arduino_bridge_node",
        name="arduino_bridge",
        parameters=[
            {
                "serial_port": serial_port_arg,
                "baudrate": 9600,
                "command_source": "joint_states",  # reads /joint_states from IK pipeline
                "dry_run": False,
                "forward_serial_pause_sec": 0.02,  # prevents Errno 5 at 9600 baud
                "deadband_deg": 0.1,
                "send_period_sec": 0.10,
            }
        ],
        output="screen",
    )

    return LaunchDescription(
        [
            # Arguments
            DeclareLaunchArgument("use_rviz", default_value="true"),
            DeclareLaunchArgument("serial_port", default_value="/dev/ttyACM0"),
            DeclareLaunchArgument("use_ros_camera", default_value="false"),
            DeclareLaunchArgument("camera_index", default_value="0"),
            DeclareLaunchArgument("show_window", default_value="true"),
            DeclareLaunchArgument("enable_pick_place", default_value="true"),
            DeclareLaunchArgument("color_topic", default_value="/camera/color/image_raw"),
            DeclareLaunchArgument("depth_topic", default_value="/camera/aligned_depth_to_color/image_raw"),
            DeclareLaunchArgument("lpf_alpha", default_value="0.40"),
            DeclareLaunchArgument("auto_start", default_value="true"),

            # Nodes
            moveit_stack_launch,
            hand_teleop_node,
            hand_bridge,
            hand_follower,
            pick_place_node,
            arduino_bridge_node,
        ]
    )
