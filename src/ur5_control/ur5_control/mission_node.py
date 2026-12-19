"""
UR5 Mission Manager Node
State machine for pick-and-place
Ali Nasser Aldine - Mechanical Engineering
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Float64
from trajectory_msgs.msg import JointTrajectory
import numpy as np


class MissionManager(Node):
    def __init__(self):
        super().__init__('mission_manager')
        
        # Publishers
        self.state_pub = self.create_publisher(String, '/mission_state', 10)
        self.gripper_pub = self.create_publisher(Float64, '/gripper_command', 10)
        self.traj_request_pub = self.create_publisher(String, '/traj_request', 10)
        
        # Subscriber
        self.create_subscription(String, '/mission_state', self.state_callback, 10)
        
        self.state = 'HOME'
        self.timer = self.create_timer(1.0, self.run_state_machine)
        
        self.get_logger().info('Mission Manager initialized')
        self.get_logger().info('State: HOME')
    
    def state_callback(self, msg):
        pass  # Internal state management
    
    def run_state_machine(self):
        """Simple state machine for pick-and-place."""
        msg = String()
        msg.data = self.state
        self.state_pub.publish(msg)
        
        if self.state == 'HOME':
            self.get_logger().info('State: HOME -> Moving to PRE_GRASP')
            self.state = 'PRE_GRASP'
            
        elif self.state == 'PRE_GRASP':
            self.get_logger().info('State: PRE_GRASP -> Moving to GRASP')
            self.state = 'GRASP'
            
        elif self.state == 'GRASP':
            self.get_logger().info('State: GRASP -> Closing gripper')
            gripper_msg = Float64()
            gripper_msg.data = 1.0  # Close
            self.gripper_pub.publish(gripper_msg)
            self.state = 'LIFT'
            
        elif self.state == 'LIFT':
            self.get_logger().info('State: LIFT -> Moving to PLACE')
            self.state = 'PLACE'
            
        elif self.state == 'PLACE':
            self.get_logger().info('State: PLACE -> Opening gripper')
            gripper_msg = Float64()
            gripper_msg.data = 0.0  # Open
            self.gripper_pub.publish(gripper_msg)
            self.state = 'RETURN'
            
        elif self.state == 'RETURN':
            self.get_logger().info('State: RETURN -> Back to HOME')
            self.state = 'HOME'


def main(args=None):
    rclpy.init(args=args)
    node = MissionManager()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
