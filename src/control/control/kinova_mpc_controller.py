#!/usr/bin/env python3
"""
Kinova MPC Controller Node

Subscribes to /kinova/joint_vel_cmd (std_msgs/Float64MultiArray) from /mpc_catch_node
and sends joint velocity commands to the Kinova robot using the Kortex API.

Uses HIGH-LEVEL SERVOING (SINGLE_LEVEL_SERVOING) for joint velocity control.

After receiving stop commands (zero velocity), waits for a timeout then returns to HOME.
"""

import time
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

# Hardcoded robot connection info
ROBOT_IP = "192.168.1.10"
USERNAME = "admin"
PASSWORD = "admin"

# Conversion factor
RAD2DEG = 180.0 / np.pi

# Import KinovaHelper from the same package
from .kinova_helper import KinovaHelper
try:
    from kortex_api.Exceptions.KServerException import KServerException
except Exception:
    KServerException = Exception


class KinovaMPCController(Node):
    """
    Subscribes to /kinova/joint_vel_cmd (Float64MultiArray) and sends joint velocity
    commands to the Kinova robot via send_joint_speeds().
    
    Uses HIGH-LEVEL SERVOING (SINGLE_LEVEL_SERVOING).
    
    After motion stops (zero velocity commands), waits HOME_RETURN_TIMEOUT_S seconds
    then returns to HOME position.
    """
    
    # Home return timeout (starts AFTER robot receives zero velocity / stops moving)
    HOME_RETURN_TIMEOUT_S = 3.0  # seconds to wait before returning home
    
    # Threshold to consider velocity as "stopped"
    ZERO_VEL_THRESHOLD = 0.01  # rad/s

    def __init__(self):
        super().__init__("kinova_mpc_controller")

        # ====== Parameters ======
        self.declare_parameter('robot_ip', ROBOT_IP)
        self.declare_parameter('username', USERNAME)
        self.declare_parameter('password', PASSWORD)
        self.declare_parameter('joint_cmd_topic', '/kinova/joint_vel_cmd')
        self.declare_parameter('home_return_timeout', self.HOME_RETURN_TIMEOUT_S)

        robot_ip = self.get_parameter('robot_ip').get_parameter_value().string_value
        username = self.get_parameter('username').get_parameter_value().string_value
        password = self.get_parameter('password').get_parameter_value().string_value
        joint_cmd_topic = self.get_parameter('joint_cmd_topic').get_parameter_value().string_value
        self.home_return_timeout = self.get_parameter('home_return_timeout').get_parameter_value().double_value

        # ====== Connect to Kinova ======
        self.get_logger().info(f"Connecting to Kinova at {robot_ip}...")
        self.helper = KinovaHelper(ip=robot_ip, username=username, password=password)
        self.get_logger().info(f"Connected to Kinova at {robot_ip}")

        # ====== Ensure SINGLE_LEVEL_SERVOING mode (high-level) ======
        self.get_logger().info("Setting SINGLE_LEVEL_SERVOING mode (high-level)...")
        self.helper.set_servoing_mode(self.helper.SINGLE_LEVEL_SERVOING)

        # ====== State tracking for HOME return ======
        self.last_cmd_time = None           # Time of last non-zero velocity command
        self.stopped_time = None            # Time when robot stopped (received zero vel)
        self.returning_home = False         # True while robot is returning home
        self.was_moving = False             # Track if robot was moving before stopping

        # ====== Subscriber ======
        self.sub_joint_cmd = self.create_subscription(
            Float64MultiArray,
            joint_cmd_topic,
            self.joint_cmd_callback,
            10
        )
        
        # ====== Timer for home return check (5 Hz) ======
        self.home_timer = self.create_timer(0.2, self._check_home_return)

        self.get_logger().info(
            f"Kinova MPC Controller started.\n"
            f"  Subscribing to [{joint_cmd_topic}]\n"
            f"  Home return timeout: {self.home_return_timeout}s (after motion stops)"
        )

        # Clean shutdown
        rclpy.get_default_context().on_shutdown(self._on_shutdown)

    def joint_cmd_callback(self, msg: Float64MultiArray):
        """
        Callback for /kinova/joint_vel_cmd.
        Receives joint velocities (rad/s) from MPC and converts to deg/s for the robot.
        Tracks motion state for HOME return logic.
        """
        # Check if this is a stop command (all velocities near zero)
        max_vel = max(abs(v) for v in msg.data) if msg.data else 0.0
        is_stop_cmd = max_vel < self.ZERO_VEL_THRESHOLD
        
        if is_stop_cmd:
            # Robot is stopping - record time if it was moving before
            if self.was_moving and self.stopped_time is None:
                self.stopped_time = time.time()
                self.get_logger().info(
                    f"[STOPPED] Robot stopped. Will return HOME in {self.home_return_timeout}s if no new commands..."
                )
            self.was_moving = False
        else:
            # Robot is moving - cancel any pending home return
            self.was_moving = True
            self.stopped_time = None
            self.returning_home = False
            self.last_cmd_time = time.time()
        
        # Don't send commands if returning home
        if self.returning_home:
            return
        
        # Convert rad/s to deg/s
        velocities_deg = [v * RAD2DEG for v in msg.data]

        try:
            self.helper.send_joint_speeds(velocities_deg)
        except KServerException as e:
            self.get_logger().error(f"Joint velocity command error: {e}")
    
    def _check_home_return(self):
        """Timer callback to check if we should return home."""
        
        # Don't check if already returning home
        if self.returning_home:
            return
        
        # Check if we've been stopped long enough to return home
        if self.stopped_time is not None:
            elapsed = time.time() - self.stopped_time
            
            if elapsed > self.home_return_timeout:
                self.returning_home = True
                self.stopped_time = None
                
                self.get_logger().info(
                    f"[HOME] No motion for {self.home_return_timeout}s. Returning to HOME position..."
                )
                
                try:
                    # Send zero velocities first to ensure stop
                    self.helper.send_joint_speeds([0.0] * 7)
                    # Go to home position
                    self.helper.go_home()
                    self.get_logger().info("[HOME] Reached HOME position. Ready for next goal.")
                except Exception as e:
                    self.get_logger().error(f"Failed to go home: {e}")
                finally:
                    self.returning_home = False

    def _on_shutdown(self):
        """Clean shutdown: stop robot and close connection."""
        try:
            self.get_logger().info("Shutting down Kinova MPC Controller...")
            
            # Send zero velocities to stop the robot
            n_joints = 7  # Kinova Gen3 has 7 joints
            self.helper.send_joint_speeds([0.0] * n_joints)
            
            # Close connection
            if hasattr(self.helper, "close"):
                self.helper.close()
        except Exception as e:
            self.get_logger().warn(f"Shutdown error: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = KinovaMPCController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
