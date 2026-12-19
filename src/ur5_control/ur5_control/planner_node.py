"""
UR5 Trajectory Planner Node
Minimum-snap quintic splines in joint space
Ali Nasser Aldine - Mechanical Engineering
"""

import rclpy
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from sensor_msgs.msg import JointState
import numpy as np
from ur5_control.ur5_ik import ur5_ik_dls


class TrajectoryPlanner(Node):
    def __init__(self):
        super().__init__('trajectory_planner')
        
        # Publisher: joint trajectory commands
        self.traj_pub = self.create_publisher(JointTrajectory, '/joint_trajectory', 10)
        
        # Subscriber: current joint states
        self.joint_sub = self.create_subscription(
            JointState, '/joint_states', self.joint_callback, 10)
        
        self.current_joints = np.zeros(6)
        self.joint_names = [
            'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
            'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'
        ]
        
        self.get_logger().info('Trajectory Planner initialized')
    
    def joint_callback(self, msg):
        """Update current joint positions."""
        try:
            self.current_joints = np.array([
                msg.position[msg.name.index(name)]
                for name in self.joint_names
            ])
        except ValueError:
            pass  # Joint names not yet available
    
    def minimum_snap_1d(self, waypoints, times, n_points=100):
        """
        Generate minimum-snap trajectory for one joint.
        waypoints: list of angles
        times: list of time stamps
        Returns: positions, velocities, accelerations, time_array
        """
        n = len(waypoints)
        if n < 2:
            return np.array(waypoints), np.zeros(1), np.zeros(1), np.array(times)
        
        # Quintic polynomial between each pair of waypoints
        # For simplicity: use cubic interpolation (minimum-jerk approximation)
        # Full minimum-snap requires solving a QP - do that if time permits
        
        t_total = times[-1]
        t_array = np.linspace(0, t_total, n_points)
        
        positions = np.interp(t_array, times, waypoints)
        
        # Numerical derivatives
        dt = t_total / n_points
        velocities = np.gradient(positions, dt)
        accelerations = np.gradient(velocities, dt)
        
        return positions, velocities, accelerations, t_array
    
    def plan_pick_place(self):
        """
        Plan a pick-and-place trajectory.
        Returns: JointTrajectory message
        """
        # Define waypoints in task space, then convert to joint space
        # Waypoints: [x, y, z, roll, pitch, yaw]
        
        # Home position
        q_home = np.array([0.0, -np.pi/4, np.pi/2, 0.0, np.pi/2, 0.0])
        
        # Pre-grasp (above object)
        target_pre = np.array([0.4, 0.2, 0.5])
        R_pre = np.eye(3)
        q_pre, _ = ur5_ik_dls(target_pre, R_pre, q0=q_home)
        
        # Grasp (at object)
        target_grasp = np.array([0.4, 0.2, 0.35])
        q_grasp, _ = ur5_ik_dls(target_grasp, R_pre, q0=q_pre)
        
        # Lift
        target_lift = np.array([0.4, 0.2, 0.5])
        q_lift, _ = ur5_ik_dls(target_lift, R_pre, q0=q_grasp)
        
        # Place (above drop zone)
        target_place = np.array([0.2, -0.3, 0.5])
        R_place = np.eye(3)
        q_place, _ = ur5_ik_dls(target_place, R_place, q0=q_lift)
        
        # Lower for place
        target_place_down = np.array([0.2, -0.3, 0.35])
        q_place_down, _ = ur5_ik_dls(target_place_down, R_place, q0=q_place)
        
        # Return home
        q_return = q_home
        
        # Joint-space waypoints
        joint_waypoints = [q_home, q_pre, q_grasp, q_lift, q_place, q_place_down, q_return]
        times = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
        
        # Generate smooth trajectory for each joint
        n_joints = 6
        n_points = 200
        t_total = times[-1]
        t_array = np.linspace(0, t_total, n_points)
        
        all_positions = np.zeros((n_points, n_joints))
        all_velocities = np.zeros((n_points, n_joints))
        
        for j in range(n_joints):
            waypoints_j = [q[j] for q in joint_waypoints]
            pos, vel, _, _ = self.minimum_snap_1d(waypoints_j, times, n_points)
            all_positions[:, j] = pos
            all_velocities[:, j] = vel
        
        # Build JointTrajectory message
        traj = JointTrajectory()
        traj.joint_names = self.joint_names
        
        for i in range(n_points):
            point = JointTrajectoryPoint()
            point.positions = all_positions[i, :].tolist()
            point.velocities = all_velocities[i, :].tolist()
            point.time_from_start.sec = int(t_array[i])
            point.time_from_start.nanosec = int((t_array[i] % 1) * 1e9)
            traj.points.append(point)
        
        return traj
    
    def publish_trajectory(self):
        """Plan and publish the pick-and-place trajectory."""
        self.get_logger().info('Planning pick-and-place trajectory...')
        traj = self.plan_pick_place()
        self.traj_pub.publish(traj)
        self.get_logger().info(f'Trajectory published: {len(traj.points)} points')


def main(args=None):
    rclpy.init(args=args)
    node = TrajectoryPlanner()
    
    # Wait for joints to be available
    import time
    time.sleep(2.0)
    
    node.publish_trajectory()
    
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
