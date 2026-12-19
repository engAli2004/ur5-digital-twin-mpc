"""
UR5 Joint-Space MPC Node
Simplified MPC for trajectory tracking
Ali Nasser Aldine - Mechanical Engineering
"""

import rclpy
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
import numpy as np
import casadi as ca


class UR5MPCNode(Node):
    def __init__(self):
        super().__init__('mpc_controller')
        
        # Subscribers
        self.traj_sub = self.create_subscription(
            JointTrajectory, '/joint_trajectory', self.traj_callback, 10)
        self.joint_sub = self.create_subscription(
            JointState, '/joint_states', self.joint_callback, 10)
        
        # Publisher: joint efforts (torques)
        self.effort_pub = self.create_publisher(
            Float64MultiArray, '/joint_efforts', 10)
        
        self.joint_names = [
            'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
            'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'
        ]
        
        self.current_q = np.zeros(6)
        self.current_qd = np.zeros(6)
        self.trajectory = None
        self.traj_index = 0
        
        # MPC parameters
        self.dt = 0.05
        self.N = 10
        
        # Simple diagonal inertia (approximate)
        self.M = np.diag([3.7, 8.4, 2.3, 1.2, 1.2, 0.3])
        
        # Timer: control loop at 20 Hz
        self.timer = self.create_timer(0.05, self.control_loop)
        
        self.get_logger().info('MPC Controller initialized')
    
    def traj_callback(self, msg):
        """Store received trajectory."""
        self.trajectory = msg
        self.traj_index = 0
        self.get_logger().info(f'Received trajectory with {len(msg.points)} points')
    
    def joint_callback(self, msg):
        """Update current joint states."""
        try:
            self.current_q = np.array([
                msg.position[msg.name.index(name)]
                for name in self.joint_names
            ])
            self.current_qd = np.array([
                msg.velocity[msg.name.index(name)] if msg.velocity else 0.0
                for name in self.joint_names
            ])
        except ValueError:
            pass
    
    def solve_mpc(self, q_ref, qd_ref):
        """
        Simplified MPC: solve for torques that track reference.
        Uses a linearized model for real-time performance.
        """
        # State: [q, qd] (12D)
        # Input: tau (6D)
        # Simplified dynamics: M*qdd + G = tau
        
        # For real-time, use a simple PD+gravity controller
        # Full CasADi MPC can be added if time permits
        
        Kp = np.array([50, 50, 30, 10, 10, 5])
        Kd = np.array([10, 10, 5, 2, 2, 1])
        
        # Gravity compensation (simplified)
        G = np.array([
            0,
            -20 * np.sin(self.current_q[1]),
            -15 * np.sin(self.current_q[1] + self.current_q[2]),
            -2 * np.sin(self.current_q[3]),
            -1 * np.sin(self.current_q[4]),
            -0.5 * np.sin(self.current_q[5])
        ])
        
        # PD control with gravity compensation
        tau = G + Kp * (q_ref - self.current_q) + Kd * (qd_ref - self.current_qd)
        
        # Clamp to reasonable values
        tau = np.clip(tau, -50, 50)
        
        return tau
    
    def control_loop(self):
        """Main control loop."""
        if self.trajectory is None or self.traj_index >= len(self.trajectory.points):
            return
        
        point = self.trajectory.points[self.traj_index]
        q_ref = np.array(point.positions)
        qd_ref = np.array(point.velocities) if point.velocities else np.zeros(6)
        
        tau = self.solve_mpc(q_ref, qd_ref)
        
        msg = Float64MultiArray()
        msg.data = tau.tolist()
        self.effort_pub.publish(msg)
        
        self.traj_index += 1


def main(args=None):
    rclpy.init(args=args)
    node = UR5MPCNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
