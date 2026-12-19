"""
UR5 Trajectory Playback Node
Reads JointTrajectory and publishes JointState for RViz
Ali Nasser Aldine - Mechanical Engineering
"""

import rclpy
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory
from sensor_msgs.msg import JointState
import numpy as np


class TrajectoryPlayback(Node):
    def __init__(self):
        super().__init__('trajectory_playback')
        
        self.sub = self.create_subscription(
            JointTrajectory, '/joint_trajectory', self.traj_callback, 10)
        self.pub = self.create_publisher(JointState, '/joint_states', 10)
        
        self.joint_names = [
            'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
            'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'
        ]
        
        self.trajectory = None
        self.index = 0
        self.timer = None
        
        self.get_logger().info('Trajectory Playback ready')
    
    def traj_callback(self, msg):
        self.trajectory = msg.points
        self.index = 0
        self.get_logger().info(f'Playing back {len(msg.points)} points')
        
        # Start playback timer at 50 Hz
        if self.timer:
            self.timer.cancel()
        self.timer = self.create_timer(0.02, self.play_step)
    
    def play_step(self):
        if self.trajectory is None or self.index >= len(self.trajectory):
            return
        
        point = self.trajectory[self.index]
        
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joint_names
        msg.position = list(point.positions)
        msg.velocity = list(point.velocities) if point.velocities else [0.0]*6
        
        self.pub.publish(msg)
        self.index += 1


def main(args=None):
    rclpy.init(args=args)
    node = TrajectoryPlayback()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
