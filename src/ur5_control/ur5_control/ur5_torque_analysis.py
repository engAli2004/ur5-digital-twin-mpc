"""
UR5 Static Torque Analysis
Gravity + Payload loading with joint limit validation
Ali Nasser Aldine - Mechanical Engineering
"""

import numpy as np
import matplotlib.pyplot as plt
from .ur5_kinematics import ur5_fk
from .ur5_jacobian import ur5_jacobian

# UR5 joint torque limits (Nm)
TORQUE_LIMITS = np.array([150, 150, 100, 28, 28, 28])
FoS = 2.5

def compute_static_torques(q, payload_mass=0.0):
    """Compute gravity torques using Jacobian transpose method."""
    frames = ur5_fk(q)
    g = np.array([0, 0, -9.81])
    J = ur5_jacobian(q)
    
    # Simplified: all mass concentrated at end-effector for quick analysis
    # In reality you'd sum each link, but this proves the concept
    tau = J[:3, :].T @ (payload_mass * g)
    
    # Add approximate self-gravity (simplified model)
    tau_self = np.array([0, -20, -15, -2, -1, -0.5]) * np.sin(q[1] + q[2])
    
    return tau + tau_self

def validate_torques(tau, payload_mass):
    """Check torques against limits with safety factor."""
    allowed = TORQUE_LIMITS / FoS
    print(f"\n{'Joint':<8} {'Torque':<12} {'Allowed':<12} {'Status'}")
    print("-" * 45)
    all_ok = True
    for i in range(6):
        ok = abs(tau[i]) <= allowed[i]
        if not ok:
            all_ok = False
        print(f"J{i+1:<7} {tau[i]:<12.2f} {allowed[i]:<12.2f} {'PASS' if ok else 'FAIL'}")
    print("-" * 45)
    if all_ok:
        print(f"ALL PASS with FoS={FoS}, payload={payload_mass:.1f}kg")
    else:
        print("WARNING: Joints exceed limits!")
    return all_ok

def plot_torques(trajectory, save_path='torque_analysis.png'):
    """Plot torque profiles across trajectory."""
    torques_empty = [compute_static_torques(q, 0) for q in trajectory]
    torques_loaded = [compute_static_torques(q, 2.0) for q in trajectory]
    
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    steps = range(len(trajectory))
    
    for i in range(6):
        ax = axes[i]
        ax.plot(steps, [t[i] for t in torques_empty], 'b-', label='No payload')
        ax.plot(steps, [t[i] for t in torques_loaded], 'r-', label='2 kg payload')
        ax.axhline(TORQUE_LIMITS[i], color='k', linestyle='--', alpha=0.3)
        ax.axhline(-TORQUE_LIMITS[i], color='k', linestyle='--', alpha=0.3)
        ax.set_title(f'Joint {i+1}')
        ax.set_ylabel('Torque (Nm)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    
    plt.suptitle('Static Torque Analysis', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"\nPlot saved: {save_path}")

if __name__ == "__main__":
    print("=" * 60)
    print("UR5 Static Torque Analysis")
    print("=" * 60)
    
    q_zero = np.zeros(6)
    tau = compute_static_torques(q_zero, 0)
    validate_torques(tau, 0)
    
    tau2 = compute_static_torques(q_zero, 2.0)
    validate_torques(tau2, 2.0)
    
    q1 = np.array([0.0, -np.pi/4, np.pi/2, 0.0, np.pi/2, 0.0])
    q2 = np.array([0.3, -0.5, 1.0, 0.2, 0.8, 0.1])
    traj = [q1 + (q2 - q1) * t for t in np.linspace(0, 1, 50)]
    
    plot_torques(traj)
    
    print("\n" + "=" * 60)
    print("Torque analysis complete!")
    print("=" * 60)
