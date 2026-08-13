"""
UR5 Workspace Analysis - Monte Carlo Method
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from ur5_kinematics import ur5_fk


def sample_workspace(n_samples=5000):
    """
    Randomly sample joint angles within UR5 limits and collect end-effector positions.
    UR5 joint limits (approximate, in radians):
        q1: [-pi, pi]
        q2: [-pi, pi]
        q3: [-pi, pi]
        q4: [-pi, pi]
        q5: [-pi, pi]
        q6: [-pi, pi]
    """
    positions = []
    
    for i in range(n_samples):
        # Random joint angles
        q = np.random.uniform(-np.pi, np.pi, 6)
        
        # Compute FK
        frames = ur5_fk(q)
        T_ee = frames[-1]
        pos = T_ee[:3, 3]
        positions.append(pos)
        
        # Progress print every 1000 samples
        if (i + 1) % 1000 == 0:
            print(f"  Sampled {i + 1}/{n_samples} configurations...")
    
    return np.array(positions)


def plot_workspace(positions, save_path='ur5_workspace.png'):
    """
    3D scatter plot of reachable workspace.
    """
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    
    # Scatter plot with transparency
    ax.scatter(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
        c='royalblue',
        alpha=0.15,
        s=2,
        label='Reachable points'
    )
    
    # Labels and title
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_zlabel('Z (m)', fontsize=12)
    ax.set_title('UR5 Reachable Workspace (Monte Carlo, n={})'.format(len(positions)), fontsize=14)
    
    # Equal aspect ratio (approximate)
    max_range = np.array([
        positions[:, 0].max() - positions[:, 0].min(),
        positions[:, 1].max() - positions[:, 1].min(),
        positions[:, 2].max() - positions[:, 2].min()
    ]).max() / 2.0
    
    mid_x = (positions[:, 0].max() + positions[:, 0].min()) * 0.5
    mid_y = (positions[:, 1].max() + positions[:, 1].min()) * 0.5
    mid_z = (positions[:, 2].max() + positions[:, 2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    # Add a reference point for base
    ax.scatter([0], [0], [0], c='red', s=100, marker='o', label='Base origin')
    
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"\nWorkspace plot saved to: {save_path}")
    
    # Also print statistics
    print("\n" + "=" * 50)
    print("Workspace Statistics")
    print("=" * 50)
    print(f"X range: {positions[:, 0].min():.3f} to {positions[:, 0].max():.3f} m")
    print(f"Y range: {positions[:, 1].min():.3f} to {positions[:, 1].max():.3f} m")
    print(f"Z range: {positions[:, 2].min():.3f} to {positions[:, 2].max():.3f} m")
    print(f"Total reachable volume (approx bounding box): "
          f"{(positions[:, 0].max()-positions[:, 0].min()) * (positions[:, 1].max()-positions[:, 1].min()) * (positions[:, 2].max()-positions[:, 2].min()):.3f} m^3")
    print("=" * 50)


# ============ RUN ============
if __name__ == "__main__":
    print("=" * 60)
    print("UR5 Workspace Analysis - Monte Carlo Sampling")
    print("=" * 60)
    print("Sampling 5000 random configurations...")
    
    positions = sample_workspace(n_samples=5000)
    plot_workspace(positions, save_path='ur5_workspace.png')
    
