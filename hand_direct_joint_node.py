#!/usr/bin/env python3
"""Direct angular teleop: maps hand position to joint angles without IK.

Maps hand displacement from the image center directly to joint angles.
No inverse kinematics needed — pure angular mapping.

Joint mapping:
  - joint_1 (base):     horizontal hand displacement → -90° to +90°
  - joint_2 (shoulder): vertical   hand displacement → -90° to +90°
  - joints 3-6:         maintain neutral angles (0 rad)

Gestures:
  - Closed_Fist  → close gripper
  - Open_Palm    → open gripper
  - Thumb_Up     → pause tracking (release to resume)
  - Thumb_Down   → stop tracking + optional shutdown

Subscribes:
  /waypoint       (PoseStamped) — hand centroid in pixels from hand_teleop_node
  /right_gesture  (String)      — gesture label from hand_teleop_node

Publishes:
  /dexia/command/joints   (JointState) — direct joint angle commands
  /dexia/command/gripper  (String)     — open / close gripper
"""

from __future__ import annotations

import math
import os
import signal
import time
from typing import Optional

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String


class HandDirectJointNode(Node):
    """Map hand XY displacement from image center to joint_1/joint_2 angles."""

    def __init__(self) -> None:
        super().__init__('hand_direct_joint_node')

        # ── Parameters ──────────────────────────────────────────────
        # Image dimensions (must match the camera resolution)
        self.declare_parameter('image_width', 640)
        self.declare_parameter('image_height', 480)

        # Pixels of displacement from center that correspond to full ±90°.
        # Smaller value = more sensitive.  Larger = needs bigger hand movement.
        self.declare_parameter('half_range_px', 180.0)

        # Maximum joint angle in radians (π/2 = 90° → 180° total range)
        self.declare_parameter('max_joint_angle_rad', math.pi / 2.0)

        # Joint names for the arm
        self.declare_parameter(
            'arm_joint_names',
            ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6'],
        )

        # Neutral (initial) angle for each joint in radians
        self.declare_parameter(
            'neutral_joint_angles', [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        )

        # Command topics (must agree with moveit_bridge_node)
        self.declare_parameter('joint_command_topic', '/dexia/command/joints')
        self.declare_parameter('gripper_command_topic', '/dexia/command/gripper')

        # Smoothing (low-pass filter coefficient: 0 = frozen, 1 = instant)
        self.declare_parameter('lpf_alpha', 0.30)

        # Publishing rate
        self.declare_parameter('publish_rate_hz', 25.0)

        # Dead-zone ratio (0–1). Inside dead-zone, angle is 0.
        self.declare_parameter('deadzone_ratio', 0.05)

        # Axis inversion (depends on camera/robot orientation)
        self.declare_parameter('invert_x', False)
        self.declare_parameter('invert_y', True)   # pixel Y is inverted vs. "up"

        # Gesture behaviour
        self.declare_parameter('auto_start', True)
        self.declare_parameter('shutdown_on_thumb_down', True)

        # ── Read parameters ─────────────────────────────────────────
        self.image_width = int(self.get_parameter('image_width').value)
        self.image_height = int(self.get_parameter('image_height').value)
        self.half_range_px = max(1.0, float(self.get_parameter('half_range_px').value))
        self.max_angle = float(self.get_parameter('max_joint_angle_rad').value)
        self.arm_joint_names = [
            str(v) for v in self.get_parameter('arm_joint_names').value
        ]
        neutral = [float(v) for v in self.get_parameter('neutral_joint_angles').value]
        while len(neutral) < len(self.arm_joint_names):
            neutral.append(0.0)
        self.neutral_angles = neutral

        self.joint_command_topic = str(self.get_parameter('joint_command_topic').value)
        self.gripper_command_topic = str(self.get_parameter('gripper_command_topic').value)
        self.lpf_alpha = max(0.0, min(1.0, float(self.get_parameter('lpf_alpha').value)))
        self.publish_rate_hz = max(1.0, float(self.get_parameter('publish_rate_hz').value))
        self.deadzone = max(0.0, min(0.5, float(self.get_parameter('deadzone_ratio').value)))
        self.invert_x = bool(self.get_parameter('invert_x').value)
        self.invert_y = bool(self.get_parameter('invert_y').value)
        self.auto_start = bool(self.get_parameter('auto_start').value)
        self.shutdown_on_thumb_down = bool(self.get_parameter('shutdown_on_thumb_down').value)

        # ── Image center = reference / initial state ────────────────
        self.center_x = self.image_width / 2.0
        self.center_y = self.image_height / 2.0

        # ── State ───────────────────────────────────────────────────
        self.tracking_active = self.auto_start
        self.prev_gesture = 'None'
        self.last_gripper_cmd = 'open'
        self.current_angles = list(self.neutral_angles)
        self.target_angles = list(self.neutral_angles)
        self.latest_waypoint: Optional[np.ndarray] = None
        self.last_log_time = 0.0

        # ── Publishers ──────────────────────────────────────────────
        self.joint_pub = self.create_publisher(
            JointState, self.joint_command_topic, 10
        )
        self.gripper_pub = self.create_publisher(
            String, self.gripper_command_topic, 10
        )

        # ── Subscribers ─────────────────────────────────────────────
        self.create_subscription(PoseStamped, 'waypoint', self._waypoint_cb, 10)
        self.create_subscription(String, 'right_gesture', self._gesture_cb, 10)

        # ── Timer ───────────────────────────────────────────────────
        period = 1.0 / self.publish_rate_hz
        self.create_timer(period, self._timer_cb)

        # Initial gripper open
        self.gripper_pub.publish(String(data='open'))

        self.get_logger().info(
            f'Direct joint teleop ready | '
            f'center=({self.center_x:.0f}, {self.center_y:.0f}), '
            f'half_range={self.half_range_px:.0f}px, '
            f'max_angle=±{math.degrees(self.max_angle):.0f}°, '
            f'joints controlled: {self.arm_joint_names[0]}, {self.arm_joint_names[1]}'
        )

    # ── Callbacks ───────────────────────────────────────────────────

    def _waypoint_cb(self, msg: PoseStamped) -> None:
        """Receive hand centroid position (absolute pixels)."""
        self.latest_waypoint = np.array(
            [msg.pose.position.x, msg.pose.position.y], dtype=float
        )

    def _gesture_cb(self, msg: String) -> None:
        """Handle gestures for gripper + tracking control."""
        gesture = msg.data.strip() if msg.data else 'None'

        # Gripper
        if gesture == 'Closed_Fist':
            self._set_gripper('close')
        elif gesture == 'Open_Palm':
            self._set_gripper('open')

        # Tracking pause / stop
        if gesture == 'Thumb_Up':
            if self.tracking_active:
                self.get_logger().info('Thumb_Up: tracking paused.')
            self.tracking_active = False
        elif gesture == 'Thumb_Down':
            if self.shutdown_on_thumb_down:
                self.get_logger().error('Poucet vers le bas détecté : FERMETURE TOTALE DU SYSTÈME...')
                # Force exit of the entire process
                os.kill(os.getpid(), signal.SIGINT)
                return

        # Resume after Thumb_Up release
        if (
            self.prev_gesture == 'Thumb_Up'
            and gesture not in ('Thumb_Up', 'Thumb_Down')
        ):
            self.tracking_active = True
            self.get_logger().info('Tracking resumed.')

        self.prev_gesture = gesture

    def _set_gripper(self, cmd: str) -> None:
        if cmd != self.last_gripper_cmd:
            self.gripper_pub.publish(String(data=cmd))
            self.last_gripper_cmd = cmd
            self.get_logger().info(f'Gripper → {cmd}')

    # ── Joint mapping ───────────────────────────────────────────────

    def _apply_deadzone(self, ratio: float) -> float:
        """Remove small jitter near center."""
        if abs(ratio) < self.deadzone:
            return 0.0
        # Rescale so that edge of dead-zone starts at 0
        sign = 1.0 if ratio >= 0.0 else -1.0
        return sign * (abs(ratio) - self.deadzone) / (1.0 - self.deadzone)

    def _compute_target_angles(self) -> None:
        """Map hand X/Y displacement from image center to joint_1 and joint_2."""
        if self.latest_waypoint is None or not self.tracking_active:
            return

        # Displacement from image center (pixels)
        dx = float(self.latest_waypoint[0] - self.center_x)
        dy = float(self.latest_waypoint[1] - self.center_y)

        if self.invert_x:
            dx = -dx
        if self.invert_y:
            dy = -dy

        # Normalize to [-1, 1]
        ratio_x = float(np.clip(dx / self.half_range_px, -1.0, 1.0))
        ratio_y = float(np.clip(dy / self.half_range_px, -1.0, 1.0))

        # Apply dead-zone
        ratio_x = self._apply_deadzone(ratio_x)
        ratio_y = self._apply_deadzone(ratio_y)

        # Map to angles
        self.target_angles = list(self.neutral_angles)
        self.target_angles[0] = ratio_x * self.max_angle   # joint_1: left/right
        self.target_angles[1] = ratio_y * self.max_angle   # joint_2: up/down

    # ── Timer publish ───────────────────────────────────────────────

    def _timer_cb(self) -> None:
        """Smooth-filter target angles and publish joint command."""
        if self.latest_waypoint is None:
            return  # DO NOT publish until a hand is detected to avoid random startup motion
            
        self._compute_target_angles()

        # Low-pass filter for smooth motion
        alpha = self.lpf_alpha
        for i in range(len(self.current_angles)):
            self.current_angles[i] = (
                alpha * self.target_angles[i]
                + (1.0 - alpha) * self.current_angles[i]
            )

        # Publish JointState
        cmd = JointState()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.name = list(self.arm_joint_names)
        cmd.position = [float(a) for a in self.current_angles]
        self.joint_pub.publish(cmd)

        # Periodic log
        now = time.time()
        if now - self.last_log_time > 3.0 and self.tracking_active:
            j1_deg = math.degrees(self.current_angles[0])
            j2_deg = math.degrees(self.current_angles[1])
            self.get_logger().info(
                f'Joints → j1={j1_deg:+6.1f}° (L/R), j2={j2_deg:+6.1f}° (U/D) | '
                f'gripper={self.last_gripper_cmd}'
            )
            self.last_log_time = now


def main(args=None) -> None:
    rclpy.init(args=args)
    node = HandDirectJointNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
