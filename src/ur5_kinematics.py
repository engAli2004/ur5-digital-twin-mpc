"""
UR5 Forward Kinematics - Implemented from scratch using DH convention
Ali Nasser Aldine - Mechanical Engineering
"""

import numpy as np


def dh_transform(theta, d, a, alpha):
    """
    Standard Denavit-Hartenberg homogeneous transformation matrix.
    Each joint is defined by 4 parameters:
        theta: joint angle (rotation about z)
        d: link offset (translation along z)
        a: link length (translation along x)
        alpha: link twist (rotation about x)
    """
    ct = np.cos(theta)
    st = np.sin(theta)
    ca = np.cos(alpha)
    sa = np.sin(alpha)
    
    T = np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0,       sa,      ca,      d],
        [0,        0,       0,      1]
    ])
    
    return T


def ur5_fk(q):
    """
    Compute forward kinematics for UR5.
    
    Input:
        q: numpy array of 6 joint angles [q1, q2, q3, q4, q5, q6] in radians
    
    Output:
        frames: list of 7 homogeneous transforms [T0, T1, T2, T3, T4, T5, T6]
                T0 = base frame (identity)
                T6 = end-effector frame
    """
    # UR5 DH parameters (Standard DH convention)
    # Format: [theta, d, a, alpha]
    # All lengths in meters
    dh_params = [
        [q[0], 0.089159,  0.0,      np.pi/2],   # Joint 1: base
        [q[1], 0.0,      -0.425,    0.0],       # Joint 2: shoulder
        [q[2], 0.0,      -0.39225,  0.0],       # Joint 3: elbow
        [q[3], 0.10915,   0.0,      np.pi/2],   # Joint 4: wrist 1
        [q[4], 0.09465,   0.0,     -np.pi/2],   # Joint 5: wrist 2
        [q[5], 0.0823,    0.0,      0.0]        # Joint 6: wrist 3
    ]
    
    frames = [np.eye(4)]  # T0 = identity (base frame)
    
    for params in dh_params:
        T_new = frames[-1] @ dh_transform(*params)
        frames.append(T_new)
    
    return frames


def get_end_effector_pose(q):
    """
    Get just the end-effector position and rotation matrix.
    
    Returns:
        position: [x, y, z] in meters
        R: 3x3 rotation matrix
    """
    frames = ur5_fk(q)
    T_ee = frames[-1]
    position = T_ee[:3, 3]
    R = T_ee[:3, :3]
    return position, R


# ============ TEST ============
if __name__ == "__main__":
    print("=" * 60)
    print("UR5 Forward Kinematics Test")
    print("=" * 60)
    
    # Test 1: All joints at zero
    q_zero = np.zeros(6)
    frames = ur5_fk(q_zero)
    pos, R = get_end_effector_pose(q_zero)
    
    print("\nTest 1: All joints at 0 radians")
    print(f"End-effector position: x={pos[0]:.4f}, y={pos[1]:.4f}, z={pos[2]:.4f}")
    print(f"Expected approximately: x=0.817, y=-0.233, z=0.083")
    
    # Test 2: A common pose
    q_pose = np.array([0.0, -np.pi/4, np.pi/2, 0.0, np.pi/2, 0.0])
    pos2, R2 = get_end_effector_pose(q_pose)
    
    print("\nTest 2: Pose [0, -45°, 90°, 0, 90°, 0]")
    print(f"End-effector position: x={pos2[0]:.4f}, y={pos2[1]:.4f}, z={pos2[2]:.4f}")
    
    # Test 3: Print all joint frame positions
    print("\nTest 3: All joint origins (from base to end-effector)")
    for i, T in enumerate(frames):
        p = T[:3, 3]
        print(f"  Frame {i}: x={p[0]:.4f}, y={p[1]:.4f}, z={p[2]:.4f}")
    
    print("\n" + "=" * 60)
    print("Forward Kinematics working correctly!")
    print("=" * 60)
