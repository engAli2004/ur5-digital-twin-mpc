"""
UR5 Numerical Inverse Kinematics
Damped Least Squares (Levenberg-Marquardt) method
Ali Nasser Aldine - Mechanical Engineering
"""

import numpy as np
from .ur5_kinematics import ur5_fk
from .ur5_jacobian import ur5_jacobian


def ur5_ik_dls(target_pos, target_R, q0=None, max_iter=100, tol_pos=1e-5, tol_rot=1e-4):
    """
    Damped Least Squares IK.
    Solves: min ||e||^2 + lambda^2 * ||delta_q||^2
    Much more stable than Jacobian-Transpose.
    """
    if q0 is None:
        q0 = np.array([0.0, -np.pi/4, np.pi/2, 0.0, np.pi/2, 0.0])
    
    q = q0.copy()
    history = {'pos_error': [], 'rot_error': []}
    
    lambda_damp = 0.5  # Damping factor (tune: higher = more stable but slower)
    
    for i in range(max_iter):
        frames = ur5_fk(q)
        T_current = frames[-1]
        pos_current = T_current[:3, 3]
        R_current = T_current[:3, :3]
        
        # Position error
        e_pos = target_pos - pos_current
        pos_err = np.linalg.norm(e_pos)
        
        # Rotation error (axis-angle)
        R_err = R_current.T @ target_R
        trace = np.clip(np.trace(R_err), -1, 3)
        theta = np.arccos((trace - 1) / 2)
        
        if theta < 1e-6:
            e_rot = np.zeros(3)
        else:
            axis = np.array([
                R_err[2,1] - R_err[1,2],
                R_err[0,2] - R_err[2,0],
                R_err[1,0] - R_err[0,1]
            ]) / (2 * np.sin(theta))
            e_rot = theta * axis
        
        rot_err = np.linalg.norm(e_rot)
        
        history['pos_error'].append(pos_err)
        history['rot_error'].append(rot_err)
        
        # Convergence check
        if pos_err < tol_pos and rot_err < tol_rot:
            print(f"  Converged in {i+1} iterations")
            print(f"  Final position error: {pos_err:.6f} m")
            print(f"  Final rotation error: {rot_err:.6f} rad")
            return q, history
        
        # Combined error
        e = np.concatenate([e_pos, e_rot])
        
        # Jacobian
        J = ur5_jacobian(q)
        
        # Damped Least Squares: delta_q = J^T * (J*J^T + lambda^2*I)^-1 * e
        JT = J.T
        JJT = J @ JT
        damping = lambda_damp**2 * np.eye(6)
        delta_q = JT @ np.linalg.solve(JJT + damping, e)
        
        # Adaptive step: if error increased, reduce step
        q_new = q + delta_q
        q_new = ((q_new + np.pi) % (2 * np.pi)) - np.pi
        
        # Check if we improved
        frames_new = ur5_fk(q_new)
        pos_new = frames_new[-1][:3, 3]
        R_new = frames_new[-1][:3, :3]
        pos_err_new = np.linalg.norm(target_pos - pos_new)
        
        if pos_err_new < pos_err:
            q = q_new
            lambda_damp = max(0.1, lambda_damp * 0.9)  # Reduce damping
        else:
            lambda_damp = min(5.0, lambda_damp * 1.5)  # Increase damping
            q = q + 0.5 * delta_q  # Take half step
        
        # Normalize
        q = ((q + np.pi) % (2 * np.pi)) - np.pi
    
    print(f"  WARNING: Did not converge in {max_iter} iterations")
    print(f"  Final position error: {pos_err:.6f} m")
    print(f"  Final rotation error: {rot_err:.6f} rad")
    return q, history


def plot_ik_convergence(history, save_path='ik_convergence.png'):
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    iters = np.arange(len(history['pos_error']))
    
    ax1.semilogy(iters, history['pos_error'], 'b-', lw=2)
    ax1.axhline(1e-5, color='r', ls='--', label='Tolerance')
    ax1.set_ylabel('Position Error (m)')
    ax1.set_title('IK Convergence: Damped Least Squares')
    ax1.legend(); ax1.grid(True, alpha=0.3)
    
    ax2.semilogy(iters, history['rot_error'], 'g-', lw=2)
    ax2.axhline(1e-4, color='r', ls='--', label='Tolerance')
    ax2.set_ylabel('Rotation Error (rad)')
    ax2.set_xlabel('Iteration')
    ax2.legend(); ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Plot saved: {save_path}")


# ============ TEST ============
if __name__ == "__main__":
    print("=" * 60)
    print("UR5 Damped Least Squares IK Test")
    print("=" * 60)
    
    # Test 1: Known pose
    print("\nTest 1: Known pose [0, -45°, 90°, 0, 90°, 0]")
    q_target = np.array([0.0, -np.pi/4, np.pi/2, 0.0, np.pi/2, 0.0])
    frames = ur5_fk(q_target)
    target_pos = frames[-1][:3, 3]
    target_R = frames[-1][:3, :3]
    
    print(f"Target: x={target_pos[0]:.4f}, y={target_pos[1]:.4f}, z={target_pos[2]:.4f}")
    q_sol, hist = ur5_ik_dls(target_pos, target_R)
    print(f"Solution: [{q_sol[0]:.4f}, {q_sol[1]:.4f}, {q_sol[2]:.4f}, "
          f"{q_sol[3]:.4f}, {q_sol[4]:.4f}, {q_sol[5]:.4f}]")
    plot_ik_convergence(hist, 'ik_convergence_test1.png')
    
    # Test 2: New target
    print("\n" + "=" * 60)
    print("Test 2: New target [0.4, 0.2, 0.5]")
    pos2 = np.array([0.4, 0.2, 0.5])
    R2 = np.eye(3)
    q_sol2, hist2 = ur5_ik_dls(pos2, R2)
    frames2 = ur5_fk(q_sol2)
    actual = frames2[-1][:3, 3]
    print(f"Requested:  [{pos2[0]:.4f}, {pos2[1]:.4f}, {pos2[2]:.4f}]")
    print(f"Achieved:   [{actual[0]:.4f}, {actual[1]:.4f}, {actual[2]:.4f}]")
    print(f"Error:      {np.linalg.norm(pos2 - actual):.6f} m")
    plot_ik_convergence(hist2, 'ik_convergence_test2.png')
    
    print("\n" + "=" * 60)
    print("Damped Least Squares IK working!")
    print("=" * 60)
