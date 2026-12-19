"""
Foxglove Telemetry Bridge Node
Digital twin visualization for UR5
Ali Nasser Aldine - Mechanical Engineering
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, String
from trajectory_msgs.msg import JointTrajectory
import json
import asyncio
from foxglove_websocket import run_cancellable
from foxglove_websocket.server import FoxgloveServer, FoxgloveServerListener


class TelemetryBridge(Node):
    def __init__(self):
        super().__init__('telemetry_bridge')
        
        # Subscribers
        self.create_subscription(JointState, '/joint_states', self.joint_callback, 10)
        self.create_subscription(Float64, '/estimated_payload_mass', self.mass_callback, 10)
        self.create_subscription(String, '/mission_state', self.state_callback, 10)
        
        # Data storage
        self.joint_positions = [0.0] * 6
        self.joint_velocities = [0.0] * 6
        self.estimated_mass = 0.0
        self.mission_state = 'HOME'
        
        # Foxglove server (simplified: log to JSONL for import)
        self.log_file = open('/tmp/ur5_telemetry.jsonl', 'w')
        
        self.get_logger().info('Telemetry Bridge initialized')
        self.get_logger().info('Logging to /tmp/ur5_telemetry.jsonl')
        
        # Timer: log at 10 Hz
        self.timer = self.create_timer(0.1, self.log_telemetry)
    
    def joint_callback(self, msg):
        if len(msg.position) >= 6:
            self.joint_positions = list(msg.position[:6])
            self.joint_velocities = list(msg.velocity[:6]) if msg.velocity else [0.0]*6
    
    def mass_callback(self, msg):
        self.estimated_mass = msg.data
    
    def state_callback(self, msg):
        self.mission_state = msg.data
    
    def log_telemetry(self):
        """Write telemetry to JSONL file for Foxglove import."""
        data = {
            'timestamp': self.get_clock().now().nanoseconds / 1e9,
            'joint_positions': self.joint_positions,
            'joint_velocities': self.joint_velocities,
            'estimated_mass': self.estimated_mass,
            'mission_state': self.mission_state
        }
        self.log_file.write(json.dumps(data) + '\n')
        self.log_file.flush()
    
    def destroy_node(self):
        self.log_file.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = TelemetryBridge()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
