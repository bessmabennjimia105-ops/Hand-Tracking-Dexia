import threading
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String

class DexiaCommandJointStatesNode(Node):
    """Bridges /dexia/command topics to /joint_states for MoveIt/RViz.
    This allows 'direct' control without MoveIt planning for teleop.
    """
    def __init__(self):
        super().__init__("dexia_command_joint_states")
        self._first_cmd_received = False  # DO NOT publish until we get data

        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("arm_cmd_topic", "/dexia/command/joints")
        self.declare_parameter("gripper_cmd_topic", "/dexia/command/gripper")
        self.declare_parameter("publish_rate_hz", 50.0)
        self.declare_parameter("gripper_open_m", 0.002)
        self.declare_parameter("gripper_close_m", 0.02)
        self.declare_parameter(
            "arm_joint_names",
            [f"joint_{i}" for i in range(1, 7)],
        )
        self.declare_parameter("gripper_joint_left", "joint_7_left")
        self.declare_parameter("gripper_joint_right", "joint_7_right")

        self._js_topic = self.get_parameter("joint_states_topic").value
        self._arm_topic = self.get_parameter("arm_cmd_topic").value
        self._gripper_topic = self.get_parameter("gripper_cmd_topic").value
        self._rate = self.get_parameter("publish_rate_hz").value
        self._open_m = self.get_parameter("gripper_open_m").value
        self._close_m = self.get_parameter("gripper_close_m").value
        self._arm_names = self.get_parameter("arm_joint_names").value
        self._jg_left = self.get_parameter("gripper_joint_left").value
        self._jg_right = self.get_parameter("gripper_joint_right").value

        self._lock = threading.Lock()
        self._positions = {n: 0.0 for n in self._arm_names}
        self._positions[self._jg_left] = self._open_m
        self._positions[self._jg_right] = self._open_m

        self.js_pub = self.create_publisher(JointState, self._js_topic, 10)
        self.arm_sub = self.create_subscription(JointState, self._arm_topic, self._on_arm, 10)
        self.gripper_sub = self.create_subscription(String, self._gripper_topic, self._on_gripper, 10)

        self.timer = self.create_timer(1.0 / self._rate, self._tick)
        self.get_logger().info(f"Command bridge started. Open={self._open_m}, Close={self._close_m}")

    def _on_arm(self, msg: JointState) -> None:
        self._first_cmd_received = True
        with self._lock:
            for n, p in zip(msg.name, msg.position):
                if n in self._positions:
                    self._positions[n] = float(p)

    def _on_gripper(self, msg: String) -> None:
        self._first_cmd_received = True
        raw = (msg.data or "").strip().lower()
        if raw in {"open", "ouvrir"}:
            g = self._open_m
        elif raw in {"close", "closed", "fermer"}:
            g = self._close_m
        else:
            return
        with self._lock:
            self._positions[self._jg_left] = g
            self._positions[self._jg_right] = g

    def _tick(self) -> None:
        if not self._first_cmd_received:
            return
            
        out = JointState()
        out.header.stamp = self.get_clock().now().to_msg()
        with self._lock:
            order = list(self._arm_names) + [self._jg_left, self._jg_right]
            for jn in order:
                out.name.append(jn)
                out.position.append(float(self._positions.get(jn, 0.0)))
        self.js_pub.publish(out)

def main():
    rclpy.init()
    node = DexiaCommandJointStatesNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
