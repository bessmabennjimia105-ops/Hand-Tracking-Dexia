"""Start a full Dexia MoveIt stack (RViz + move_group + joint controls)."""

import os
import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def _load_yaml(path: str) -> dict:
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def generate_launch_description() -> LaunchDescription:
    hand_teleop_sim = LaunchConfiguration("hand_teleop_sim")
    use_joint_state_gui = LaunchConfiguration("use_joint_state_gui")

    dexia_desc_dir = get_package_share_directory("mon_robot_description")
    bridge_share = get_package_share_directory("moveit_bridge")

    urdf_path = os.path.join(dexia_desc_dir, "urdf", "robot.urdf")
    srdf_path = os.path.join(bridge_share, "config", "dexia.srdf")
    kinematics_path = os.path.join(bridge_share, "config", "kinematics.yaml")
    ompl_path = os.path.join(bridge_share, "config", "ompl_planning.yaml")
    rviz_config_path = os.path.join(bridge_share, "config", "dexia_moveit.rviz")

    with open(urdf_path, encoding="utf-8") as f:
        robot_description = {"robot_description": f.read()}
    with open(srdf_path, encoding="utf-8") as f:
        robot_description_semantic = {"robot_description_semantic": f.read()}

    ompl_config = _load_yaml(ompl_path)
    kinematics_config = {"robot_description_kinematics": _load_yaml(kinematics_path)}

    move_group_params = [
        robot_description,
        robot_description_semantic,
        kinematics_config,
        ompl_config,
        {
            "planning_pipelines": ["ompl"],
            "default_planning_pipeline": "ompl",
            "publish_robot_description": True,
            "publish_robot_description_semantic": True,
            "allow_trajectory_execution": True,
            "capabilities": "move_group/ExecuteTaskSolutionCapability",
        },
        {
            "trajectory_execution.allowed_execution_duration_scaling": 1.2,
            "trajectory_execution.allowed_goal_duration_margin": 0.5,
            "trajectory_execution.allowed_start_tolerance": 0.01,
        },
    ]

    static_tf_node = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="static_transform_publisher",
        output="log",
        arguments=["0", "0", "0", "0", "0", "0", "world", "base_link"],
    )

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[robot_description],
    )

    # GUI sliders — désactivés si hand_teleop_sim (Servo) ou use_joint_state_gui=false (hand direct → /joint_states).
    joint_state_publisher_gui = Node(
        package="joint_state_publisher_gui",
        executable="joint_state_publisher_gui",
        name="joint_state_publisher_gui",
        output="screen",
        parameters=[robot_description],
        condition=IfCondition(
            PythonExpression(
                [
                    "'",
                    hand_teleop_sim,
                    "'.lower() != 'true' and '",
                    use_joint_state_gui,
                    "'.lower() == 'true'",
                ]
            )
        ),
    )

    # Hand direct (/dexia/command/joints) → /joint_states (sans conflit avec joint_state_publisher_gui).
    dexia_command_joint_states = Node(
        package="moveit_bridge",
        executable="dexia_command_joint_states_node",
        name="dexia_command_joint_states",
        output="screen",
        condition=IfCondition(
            PythonExpression(
                [
                    "'",
                    hand_teleop_sim,
                    "'.lower() != 'true' and '",
                    use_joint_state_gui,
                    "'.lower() != 'true'",
                ]
            )
        ),
    )

    # Consomme /dexia_*_controller/joint_trajectory (MoveIt Servo) → /joint_states pour RViz + TF.
    dexia_trajectory_bridge = Node(
        package="moveit_bridge",
        executable="dexia_trajectory_bridge_node",
        name="dexia_trajectory_bridge",
        output="screen",
        condition=IfCondition(hand_teleop_sim),
        parameters=[
            {"publish_joint_states": True},
            {"streaming_joint_trajectory": True},
            {"servo_stream_dt_fallback": 0.026},
            {"min_point_delay_sec": 0.0},
            {"last_point_settle_sec": 0.0},
        ],
    )

    move_group_node = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=move_group_params,
        arguments=["--ros-args", "--log-level", "info"],
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", rviz_config_path],
        parameters=[
            robot_description,
            robot_description_semantic,
            kinematics_config,
            ompl_config,
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "hand_teleop_sim",
                default_value="false",
                description="If true: no joint_state_publisher_gui; bridge Servo joint_trajectory → /joint_states.",
            ),
            DeclareLaunchArgument(
                "use_joint_state_gui",
                default_value="true",
                description="If false with hand_teleop_sim=false: dexia_command_joint_states publishes /joint_states from /dexia/command/joints.",
            ),
            static_tf_node,
            robot_state_publisher,
            joint_state_publisher_gui,
            dexia_command_joint_states,
            dexia_trajectory_bridge,
            move_group_node,
            rviz_node,
        ]
    )
