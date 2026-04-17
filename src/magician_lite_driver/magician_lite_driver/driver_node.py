import math
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from pydobot import Dobot


def wrap_deg(a: float) -> float:
    """Wrap degrees to [-180, 180)."""
    return (a + 180.0) % 360.0 - 180.0


def wrap_rad(a: float) -> float:
    """Wrap radians to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class MagicianLiteDriver(Node):
    def __init__(self):
        super().__init__('magician_lite_driver')

        # Parameters
        self.declare_parameter('port', '/dev/ttyACM0')
        self.declare_parameter('publish_rate_hz', 15.0)

        self.declare_parameter('joint_names', [
            'magician_joint_1',
            'magician_joint_2',
            'magician_joint_3',
            'magician_joint_4',
        ])

        # Offsets/signs in DEGREES space before converting to radians
        self.declare_parameter('joint_offsets_deg', [0.0, 0.0, 0.0, 0.0])
        self.declare_parameter('joint_signs', [1.0, 1.0, 1.0, 1.0])

        # How to source joint4:
        # - "r": use pose()[3] (end tool rotation) as joint4 (most likely for your case)
        # - "j4": use pose()[7] if the SDK actually provides it
        self.declare_parameter('joint4_source', 'r')  # 'r' or 'j4'

        # Debug print
        self.declare_parameter('debug', False)

        self.port = self.get_parameter('port').value
        self.rate = float(self.get_parameter('publish_rate_hz').value)
        self.joint_names = list(self.get_parameter('joint_names').value)
        self.joint_offsets_deg = list(self.get_parameter('joint_offsets_deg').value)
        self.joint_signs = list(self.get_parameter('joint_signs').value)
        self.joint4_source = str(self.get_parameter('joint4_source').value).lower()
        self.debug = bool(self.get_parameter('debug').value)

        if self.joint4_source not in ('r', 'j4'):
            self.get_logger().warn("joint4_source must be 'r' or 'j4'. Falling back to 'r'.")
            self.joint4_source = 'r'

        self.pub = self.create_publisher(JointState, '/joint_states', 10)

        # Connect robot
        try:
            self.robot = Dobot(port=self.port, verbose=False)
        except Exception as e:
            self.get_logger().error(f"Failed to connect Dobot on {self.port}: {e}")
            raise

        self.get_logger().info(f"Connected Dobot on {self.port}")

        # Keep last good joint state (rad)
        self.last_good_joints = [0.0, 0.0, 0.0, 0.0]

        period = 1.0 / max(self.rate, 1.0)
        self.timer = self.create_timer(period, self.tick)

    def _parse_pose(self, p):
        """
        Returns joint degrees [j1,j2,j3,j4] if possible.
        Falls back to using r as joint4 when requested.
        """
        if p is None:
            raise RuntimeError("pose() returned None")

        # pydobot pose formats vary; keep it robust
        if not isinstance(p, (list, tuple)) or len(p) < 4:
            raise RuntimeError(f"pose() unexpected format: {type(p)} len={getattr(p, '__len__', lambda: 'NA')()}")

        # Always available (usually): x,y,z,r
        r_val = float(p[3])

        # Try to read joints if present
        j1 = j2 = j3 = j4 = None
        if len(p) >= 8:
            # Some firmwares/libraries put joints at [4:8]
            try:
                j1, j2, j3, j4 = map(float, p[4:8])
            except Exception:
                j1 = j2 = j3 = j4 = None

        # Select joint4 source
        if self.joint4_source == 'r':
            # r is almost certainly DEGREES for Dobot pose() in most SDKs
            j4 = r_val
        else:
            # use j4 if available, else fallback to r
            if j4 is None:
                j4 = r_val

        # If we didn't get j1..j3, we cannot publish a real kinematic state.
        # In that case, we keep last_good for j1..j3, but we can still update joint4.
        joints_deg = [j1, j2, j3, j4]
        return joints_deg, r_val, (float(p[7]) if len(p) >= 8 else None)

    def tick(self):
        try:
            p = self.robot.pose()
            joints_deg_raw, r_val, j4_raw = self._parse_pose(p)

            # Build degrees list, using last-good when missing
            joints_deg = []
            for i in range(4):
                v = joints_deg_raw[i]
                if v is None:
                    # convert last_good rad back to deg for applying offsets/signs consistently
                    v = math.degrees(self.last_good_joints[i])
                joints_deg.append(float(v))

            # Wrap only joint4 (wrist) to avoid 360-jumps (others often are already in range)
            joints_deg[3] = wrap_deg(joints_deg[3])

            # Apply offsets + signs
            joints_deg = [
                self.joint_signs[i] * (joints_deg[i] + self.joint_offsets_deg[i])
                for i in range(4)
            ]

            # Convert to rad and wrap wrist rad
            joints_rad = [math.radians(d) for d in joints_deg]
            joints_rad[3] = wrap_rad(joints_rad[3])

            # Update last good
            self.last_good_joints = joints_rad

            if self.debug:
                self.get_logger().info(
                    f"pose_r={r_val:.3f}  pose_j4={0.0 if j4_raw is None else j4_raw:.3f}  "
                    f"pub_deg={[round(x,3) for x in joints_deg]}  src={self.joint4_source}"
                )

            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = self.joint_names
            msg.position = joints_rad
            self.pub.publish(msg)

        except Exception as e:
            # IMPORTANT: do not publish garbage; keep last_good_joints in effect
            self.get_logger().warn(f"Read failed (keeping last state): {e}")

    def destroy_node(self):
        try:
            if hasattr(self, 'robot') and hasattr(self.robot, 'close'):
                self.robot.close()
        except Exception:
            pass
        super().destroy_node()


def main():
    rclpy.init()
    node = MagicianLiteDriver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()