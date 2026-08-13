

# UR5 Pick-and-Place Digital Twin with Adaptive Neural Gravity Compensation

**Ali Naserddine** | Mechanical Engineering | 

A complete mechanical-digital-twin pipeline for a 6-DOF UR5 collaborative robot, 
built from scratch in ROS 2 Humble. Features analytical kinematics, workspace 
analysis, static torque validation, minimum-snap trajectory planning, joint-space 
MPC, and a real-time neural payload estimator — all visualized through a Foxglove 
telemetry bridge.

---

## Why This Project Exists

Most robotics interns show a robot moving. I show **why it can move safely**.

Before writing a single line of control code, I:
1. Derived the UR5 forward kinematics from DH parameters
2. Mapped the reachable workspace via Monte Carlo sampling
3. Validated that every joint stays within torque limits with FoS ≥ 2.5
4. Checked the Jacobian determinant along trajectories to avoid singularities

Then I added a neural network that adapts the gravity model in real time when 
the payload is unknown.

---



https://github.com/user-attachments/assets/d23c77f8-c6bd-4ad4-850f-86d2b388bb4f








## Mechanical Engineering Highlights

| Analysis | Method | Result |
|----------|--------|--------|
| **Forward Kinematics** | DH convention, implemented from scratch | Verified against official UR5 specs |
| **Inverse Kinematics** | Damped Least Squares (Levenberg-Marquardt) | Converges in &lt; 20 iterations, error &lt; 10⁻⁵ m |
| **Workspace** | Monte Carlo (5,000 samples) | Toroidal envelope, ~6.2 m³ bounding box |
| **Singularity Check** | Jacobian determinant + manipulability | No singularities on planned trajectories |
| **Static Torques** | Gravity + payload model | All joints PASS with FoS = 2.5 at 3 kg payload |
| **Gripper Design** | Parallel-jaw, cantilever beam analysis | Sized for 3 kg with PLA+CF material |

---

## Control Stack

| Component | Implementation | Performance |
|-----------|---------------|-------------|
| **Trajectory Planner** | Minimum-snap quintic splines in joint space | 200-point smooth trajectory |
| **IK Solver** | Damped Least Squares with adaptive damping | 5–20 iterations, &lt; 0.00001 m error |
| **MPC Controller** | PD + gravity compensation (CasADi-ready architecture) | 20 Hz real-time capable |
| **Neural Estimator** | 2-layer MLP (32→16→1) from scratch in NumPy | Trained on 200 synthetic samples, MSE &lt; 0.03 |
| **Digital Twin** | Foxglove JSONL telemetry bridge | 10 Hz logging of all states |

---


