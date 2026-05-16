#!/usr/bin/env python3
"""Bridge /joint_command (and optionally /joint_states) -> Arduino serial (bras.ino protocol)."""

from __future__ import annotations

import re
import threading
import time
from typing import Dict, Optional

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from control_msgs.msg import JointTrajectoryControllerState

try:
    import serial
    import serial.tools.list_ports
except ImportError:  # pragma: no cover
    serial = None  # type: ignore

from moveit_bridge.dexia_servo_mapping import JOINT_ORDER, JOINT_TO_SERVO, joint_to_deg

SERVO_TO_JOINT = {v: k for k, v in JOINT_TO_SERVO.items()}

LINE_RE = re.compile(r"^\s*(\d+)\s+([\d.]+)\s*$")
JOINT_NAMES = list(JOINT_ORDER)
ARM_JOINTS = [j for j in JOINT_NAMES if j != "joint_7_left"]


class ArduinoBridgeNode(Node):
    def __init__(self) -> None:
        super().__init__("arduino_bridge")

        self.declare_parameter("serial_port", "/dev/ttyACM0")
        self.declare_parameter("baudrate", 9600)
        self.declare_parameter("serial_timeout", 2.0)
        self.declare_parameter("default_speed", 50)
        self.declare_parameter("auto_mode", True)
        self.declare_parameter("dry_run", False)
        self.declare_parameter("command_source", "joint_command")
        self.declare_parameter("joint_command_topic", "/joint_command")
        self.declare_parameter("send_period_sec", 0.10)
        self.declare_parameter("deadband_deg", 0.2)
        self.declare_parameter("publish_done_topic", "/dexia_serial_done")
        self.declare_parameter("read_serial", True)
        self.declare_parameter("startup_arm_home_90", True)
        self.declare_parameter("startup_arm_deg", 90.0)
        self.declare_parameter("joint_2_mirror_servo_index", -1)
        self.declare_parameter("joint_2_mirror_invert", False)
        self.declare_parameter("joint_2_mirror_deg_offset", 0.0)
        # Inter-command delay to prevent buffer overflow at 9600 baud (Errno 5)
        self.declare_parameter("forward_serial_pause_sec", 0.02)

        _dr = self.get_parameter("dry_run").value
        if isinstance(_dr, str):
            self._dry_run = _dr.lower() in ("1", "true", "yes")
        else:
            self._dry_run = bool(_dr)
        self._serial_port_name = str(self.get_parameter("serial_port").value)
        self._baud = int(self.get_parameter("baudrate").value)
        self._serial_timeout = float(self.get_parameter("serial_timeout").value)
        self._default_speed = int(self.get_parameter("default_speed").value)
        self._auto_mode = bool(self.get_parameter("auto_mode").value)
        self._cmd_source = str(self.get_parameter("command_source").value).lower().strip()
        self._jc_topic = str(self.get_parameter("joint_command_topic").value)
        self._send_period = float(self.get_parameter("send_period_sec").value)
        self._deadband = float(self.get_parameter("deadband_deg").value)
        self._done_topic = str(self.get_parameter("publish_done_topic").value)
        self._read_serial = bool(self.get_parameter("read_serial").value) and not self._dry_run
        self._startup_arm_home_90 = bool(self.get_parameter("startup_arm_home_90").value)
        self._startup_arm_deg = float(self.get_parameter("startup_arm_deg").value)
        self._j2_mirror_servo = int(self.get_parameter("joint_2_mirror_servo_index").value)
        self._j2_mirror_invert = bool(self.get_parameter("joint_2_mirror_invert").value)
        self._j2_mirror_off = float(self.get_parameter("joint_2_mirror_deg_offset").value)
        self._forward_serial_pause = float(self.get_parameter("forward_serial_pause_sec").value)

        self._deg_offsets: Dict[str, float] = {j: 0.0 for j in JOINT_NAMES}
        for j in JOINT_NAMES:
            p = f"calib_deg_offset_{j}"
            self.declare_parameter(p, 0.0)
            self._deg_offsets[j] = float(self.get_parameter(p).value)

        self.serial_port: Optional["serial.Serial"] = None
        self._serial_lock = threading.Lock()
        if not self._dry_run and serial is not None:
            self._connect_serial()
        elif self._dry_run:
            self.get_logger().info("dry_run=true: serial disabled.")

        self._target_deg: Dict[str, float] = {j: 90.0 for j in JOINT_NAMES}
        self._sent_deg: Dict[str, Optional[float]] = {j: None for j in JOINT_NAMES}
        self._have_joint_state = False
        self._pending_batch = False
        self._last_info_time = time.time()
        self._tx_count = 0
        self._rx_count = 0
        self._hand_detected_once = False

        self._done_pub = self.create_publisher(String, self._done_topic, 10)

        use_js = self._cmd_source in ("joint_states", "both")
        use_jc = self._cmd_source in ("joint_command", "both")

        if use_js:
            self.create_subscription(
                JointState,
                "/joint_states",
                self._on_joint_states,
                qos_profile_sensor_data,
            )
            self.create_subscription(
                JointTrajectoryControllerState,
                "/arm_controller/state",
                self._on_arm_state,
                10,
            )
            self.create_subscription(
                JointTrajectoryControllerState,
                "/gripper_controller/state",
                self._on_gripper_state,
                10,
            )
            self._tx_timer = self.create_timer(self._send_period, self._tx_batch_if_needed)
        else:
            self._tx_timer = None

        if use_jc:
            self.create_subscription(String, self._jc_topic, self._on_joint_command, 50)

        # Gripper String Support (for direct teleop/hand tracker)
        self.create_subscription(
            String,
            "/dexia/command/gripper",
            self._on_gripper_command_string,
            10
        )

        if self.serial_port:
            self._init_serial_connection()
        else:
            self.get_logger().warn(
                "No serial port found. Retrying every 5s — plug in the Arduino!"
            )

        # Auto-reconnect timer: retries every 5s if no serial
        self._reconnect_timer = self.create_timer(5.0, self._try_reconnect)

        # Disable automatic startup movement to avoid random motion
        self._startup_arm_home_90 = False
        
        if self._startup_arm_home_90:
            self._send_arm_startup_pose_only()

        self.get_logger().info(f"arduino_bridge ready | joint_command={self._jc_topic}")

    def _init_serial_connection(self) -> None:
        """Configure and activate the serial port after opening."""
        self._send_serial(f"MODE {1 if self._auto_mode else 0}")
        time.sleep(0.1)
        self._send_serial(f"SPD {self._default_speed}")
        time.sleep(0.1)
        self.get_logger().info(
            f"Serial ready {self.serial_port.port} | MODE={'AUTO' if self._auto_mode else 'DIRECT'} "
            f"SPD={self._default_speed} source={self._cmd_source}"
        )
        if self._read_serial:
            threading.Thread(target=self._serial_reader_loop, daemon=True).start()

    def _try_reconnect(self) -> None:
        """Called every 5s: tries to open serial if not already connected."""
        if self.serial_port and self.serial_port.is_open:
            return  # already connected
        self.get_logger().info("Attempting serial reconnection...")
        self._connect_serial()
        if self.serial_port and self.serial_port.is_open:
            self.get_logger().info("Reconnected! Reinitializing Arduino...")
            self._init_serial_connection()
            if self._startup_arm_home_90:
                self._send_arm_startup_pose_only()

    def _send_arm_startup_pose_only(self) -> None:
        self.get_logger().info("FIXATION INITIALE : Mise de tous les joints à 90°...")

        # Temporary direct mode to avoid mandatory 7-command batch behavior.
        self._send_serial("MODE 0")
        time.sleep(0.05)
        self._send_serial(f"SPD {self._default_speed}")
        time.sleep(0.05)
        
        # Force Joint 1 and 2 to 90 first (base stability)
        self._send_serial("1 90.0")
        self._send_serial("2 90.0")
        time.sleep(0.05)
        
        # Force every joint to 90 degrees
        for i in range(1, 7):
            self._send_serial(f"{i} 90.0")
            time.sleep(0.03)

        # Restore runtime mode.
        self._send_serial(f"MODE {1 if self._auto_mode else 0}")
        time.sleep(0.05)

    def _connect_serial(self) -> None:
        if serial is None:
            self.get_logger().error("pyserial not installed.")
            return
        ports_to_try = [self._serial_port_name]
        available = [p.device for p in serial.tools.list_ports.comports()]
        if self._serial_port_name not in available:
            auto_ports = [
                p.device
                for p in serial.tools.list_ports.comports()
                if "ttyACM" in p.device or "ttyUSB" in p.device or "Arduino" in (p.description or "")
            ]
            if auto_ports:
                ports_to_try = auto_ports
                self.get_logger().warn(f"{self._serial_port_name} missing, trying {auto_ports[0]}")

        for dev in ports_to_try:
            try:
                self.serial_port = serial.Serial(dev, self._baud, timeout=self._serial_timeout)
                time.sleep(2.0)
                self.serial_port.reset_input_buffer()
                return
            except serial.SerialException as exc:
                self.get_logger().error(f"Cannot open {dev}: {exc}")

    def _serial_reader_loop(self) -> None:
        buf = ""
        while rclpy.ok() and self.serial_port and self.serial_port.is_open:
            try:
                raw = self.serial_port.read(1)
                if not raw:
                    continue
                ch = raw.decode("utf-8", errors="ignore")
                if ch in ("\n", "\r"):
                    line = buf.strip()
                    buf = ""
                    if line == "DONE":
                        m = String()
                        m.data = "DONE"
                        self._done_pub.publish(m)
                else:
                    buf += ch
            except Exception as exc:  # pragma: no cover
                self.get_logger().warn(f"serial read: {exc}")
                time.sleep(0.05)

    def _send_serial(self, command: str) -> None:
        if self._dry_run:
            self.get_logger().info(f"[dry_run TX] {command}")
            return
        if self.serial_port and self.serial_port.is_open:
            with self._serial_lock:
                try:
                    self.serial_port.write((command + "\n").encode("utf-8"))
                except serial.SerialException as exc:
                    self.get_logger().error(f"Serial write failed: {exc}")
        else:
            self.get_logger().debug(f"[no-serial] {command}")

    def _on_joint_command(self, msg: String) -> None:
        line = msg.data.strip()
        if not line:
            return
        upper = line.upper()
        if upper.startswith("MODE") or upper.startswith("SPD"):
            self._send_serial(line)
            return
        m = LINE_RE.match(line)
        if m:
            servo = int(m.group(1))
            deg = float(m.group(2))
            j = SERVO_TO_JOINT.get(servo)
            if j:
                self._target_deg[j] = deg
            self._send_serial(f"{servo} {deg:.1f}")
            return
        self.get_logger().warn(f"Ignoring joint_command line: {line}")

    def _on_gripper_command_string(self, msg: String) -> None:
        cmd = msg.data.strip().lower()
        if not cmd:
            return
        
        # Adjust these values if your gripper moves the wrong way or not enough
        # Most servos prefer 45-135 degrees to avoid hitting internal limits
        if cmd == "close":
            target_deg = 170.0 # Inverted: Close is now 170
        else:
            target_deg = 10.0  # Inverted: Open is now 10
            
        name = "joint_7_left"
        self._target_deg[name] = target_deg
        self._have_joint_state = True
        self._pending_batch = True
        
        # Force immediate send for the gripper to make it reactive
        servo_idx = JOINT_TO_SERVO.get(name, 1)
        self._send_serial(f"{servo_idx} {target_deg:.1f}")
        self.get_logger().info(f"Gripper PHYSICAL command {cmd} -> {target_deg:.1f} deg sent to Servo {servo_idx}")

    def _on_joint_states(self, msg: JointState) -> None:
        # We now process all joint states regardless of initial motion to ensure 'reset' poses work.
        if not self._hand_detected_once:
            self._hand_detected_once = True
            self.get_logger().info("DÉTECTION DE MAIN : Commandes débloquées.")
        
        updated = False
        for name, pos in zip(msg.name, msg.position):
            if name in JOINT_TO_SERVO:
                self._target_deg[name] = joint_to_deg(float(pos), name, deg_offsets=self._deg_offsets)
                updated = True
        if updated:
            self._rx_count += 1
            self._have_joint_state = True
            self._pending_batch = True

    def _on_arm_state(self, msg: JointTrajectoryControllerState) -> None:
        updated = False
        for name, pos in zip(msg.joint_names, msg.desired.positions):
            if name in JOINT_TO_SERVO:
                self._target_deg[name] = joint_to_deg(float(pos), name, deg_offsets=self._deg_offsets)
                updated = True
        if updated:
            self._rx_count += 1
            self._have_joint_state = True
            self._pending_batch = True

    def _on_gripper_state(self, msg: JointTrajectoryControllerState) -> None:
        updated = False
        for name, pos in zip(msg.joint_names, msg.desired.positions):
            if name in JOINT_TO_SERVO:
                self._target_deg[name] = joint_to_deg(float(pos), name, deg_offsets=self._deg_offsets)
                updated = True
        if updated:
            self._rx_count += 1
            self._have_joint_state = True
            self._pending_batch = True

    def _tx_batch_if_needed(self) -> None:
        if not JOINT_NAMES or not self._have_joint_state or not self._pending_batch:
            return

        # Only send joints that changed beyond deadband (saves bandwidth at 9600 baud)
        changed_joints = []
        for name in JOINT_NAMES:
            prev = self._sent_deg[name]
            target = self._target_deg[name]
            if prev is None or abs(target - prev) >= self._deadband:
                changed_joints.append(name)

        if not changed_joints:
            self._pending_batch = False
            return

        for name in changed_joints:
            servo = JOINT_TO_SERVO[name]
            target = max(0.0, min(180.0, self._target_deg[name]))
            self._send_serial(f"{servo} {target:.1f}")
            # Anti-saturation delay: essential at 9600 baud to prevent Errno 5
            if self._forward_serial_pause > 0:
                time.sleep(self._forward_serial_pause)
            if name == "joint_2" and self._j2_mirror_servo > 0:
                d2 = 180.0 - target if self._j2_mirror_invert else target
                d2 = max(0.0, min(180.0, d2 + self._j2_mirror_off))
                self._send_serial(f"{self._j2_mirror_servo} {d2:.1f}")
                time.sleep(self._forward_serial_pause)
            self._sent_deg[name] = target
            self._tx_count += 1

        now = time.time()
        if self._tx_count <= 28 or (now - self._last_info_time > 2.0):
            self.get_logger().info(
                f"TX -> {len(changed_joints)} joints changed (rx={self._rx_count}, tx={self._tx_count})"
            )
            self._last_info_time = now
        self._pending_batch = False

    def destroy_node(self) -> None:
        if self.serial_port and self.serial_port.is_open:
            self.serial_port.close()
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ArduinoBridgeNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
