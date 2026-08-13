"""
UR5 Jacobian and Singularity Analysisg
"""

import numpy as np
import matplotlib.pyplot as plt
from .ur5_kinematics import ur5_fk


def ur5_jacobian(q):
    """
    Compute the 6x6 geometric Jacobian for the UR5.
    
    For a revolute joint i:
        J[:, i] = [z_i x (p_ee - p_i)]
                   [        z_i        ]
    
    where:
        z_i = z-axis of joint i frame (in base coordinates)
        p_i = origin of joint i frame
        p_ee = end-effector position
    """
    frames = ur5_fk(q)
    T_ee = frames[-1]
    p_ee = T_ee[:3, 3]
    
    J = np.zeros((6, 6))
    
    for i in range(6):
        T_i = frames[i]  # Frame of joint i
        z_i = T_i[:3, 2]  # z-axis (3rd column of rotation matrix)
        p_i = T_i[:3, 3]  # origin position
        
        # Linear velocity part (cross product)
        J[:3, i] = np.cross(z_i, p_ee - p_i)
        # Angular velocity part
        J[3:, i] = z_i
    
    return J


def position_jacobian_determinant(q):
    """
    Compute determinant of the 3x3 position Jacobian (top-left block).
    Near zero = singularity (loss of translational DOF).
    """
    J = ur5_jacobian(q)
    J_pos = J[:3, :3]  # Position part only
    return np.linalg.det(J_pos)


def manipulability(q):
    """
    Yoshikawa manipulability measure: sqrt(det(J_pos * J_pos^T))
    Higher = better dexterity. Zero = singularity.
    """
    J = ur5_jacobian(q)
    J_pos = J[:3, :3]
    return np.sqrt(np.linalg.det(J_pos @ J_pos.T))


def analyze_trajectory_singularities(trajectory):
    """
    Check a joint-space trajectory for singularities.
    trajectory: Nx6 array of joint angles
    """
    dets = []
    manips = []
    
    print("Analyzing trajectory for singularities...")
    for i, q in enumerate(trajectory):
        det = position_jacobian_determinant(q)
        manip = manipulability(q)
        dets.append(det)
        manips.append(manip)
        
        if abs(det) < 0.001:
            print(f"  WARNING: Near singularity at step {i}, det={det:.6f}")
    
    return np.array(dets), np.array(manips)


def plot_jacobian_analysis(trajectory, dets, manips, save_path='jacobian_analysis.png'):
    """
    Plot determinant and manipulability along a trajectory.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    steps = np.arange(len(trajectory))
    
    # Plot 1: Determinant
    ax1.plot(steps, dets, 'b-', linewidth=1.5)
    ax1.axhline(y=0, color='r', linestyle='--', label='Singularity (det=0)')
    ax1.axhline(y=0.001, color='orange', linestyle='--', label='Warning threshold')
    ax1.set_ylabel('det(J_pos)', fontsize=12)
    ax1.set_title('Position Jacobian Determinant Along Trajectory', fontsize=13)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Manipulability
    ax2.plot(steps, manips, 'g-', linewidth=1.5)
    ax2.set_ylabel('Manipulability', fontsize=12)
    ax2.set_xlabel('Trajectory Step', fontsize=12)
    ax2.set_title('Yoshikawa Manipulability Measure', fontsize=13)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Jacobian analysis plot saved to: {save_path}")


# ============ TEST ============
if __name__ == "__main__":
    print("=" * 60)
    print("UR5 Jacobian & Singularity Analysis")
    print("=" * 60)
    
    # Test 1: Jacobian at zero pose
    q_zero = np.zeros(6)
    J = ur5_jacobian(q_zero)
    det = position_jacobian_determinant(q_zero)
    manip = manipulability(q_zero)
    
    print("\nTest 1: Zero pose")
    print(f"Jacobian shape: {J.shape}")
    print(f"Position Jacobian det: {det:.6f}")
    print(f"Manipulability: {manip:.6f}")
    
    # Test 2: A known near-singular pose (elbow straight with shoulder)
    q_singular = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    det2 = position_jacobian_determinant(q_singular)
    print(f"\nTest 2: Straight arm pose")
    print(f"Position Jacobian det: {det2:.6f} (should be near zero)")
    
    # Test 3: Generate a test trajectory and check for singularities
    print("\nTest 3: Trajectory singularity check")
    # Simple linear interpolation in joint space
    q_start = np.array([0.0, -np.pi/4, np.pi/2, 0.0, np.pi/2, 0.0])
    q_end = np.array([np.pi/2, -np.pi/3, np.pi/3, np.pi/4, np.pi/3, np.pi/6])
    
    n_steps = 100
    trajectory = np.array([
        q_start + (q_end - q_start) * t
        for t in np.linspace(0, 1, n_steps)
    ])
    
    dets, manips = analyze_trajectory_singularities(trajectory)
    plot_jacobian_analysis(trajectory, dets, manips)
    
    print("\n" + "=" * 60)
    print("Jacobian analysis completed")
    print("=" * 60)
