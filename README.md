# UR5 Pick-and-Place Digital Twin
**ROS 2 Humble · Python/NumPy · RViz · Foxglove**

**Ali Nasser Aldine** · Mechanical Engineering (Mechatronics), USJ-ESIB

A kinematic digital twin of a 6-DOF UR5 arm, built from scratch: forward and inverse kinematics, workspace and singularity analysis, a static torque check, a minimum-snap pick-and-place trajectory, a PD + gravity-compensation joint controller and a small NumPy neural network for payload estimation. The trajectory is replayed in RViz and logged for Foxglove.

The mechanical checks come first: before moving the arm, the scripts check reach, singularities and joint torques.

https://github.com/user-attachments/assets/d23c77f8-c6bd-4ad4-850f-86d2b388bb4f

## Mechanical analysis
All numbers below come from the scripts in `src/` (run them to reproduce).

| Analysis | Method | Result |
|---|---|---|
| Forward kinematics | DH convention, implemented from scratch (`ur5_kinematics.py`) | Used by every other script |
| Inverse kinematics | Damped least squares (`ur5_ik.py`) | Target `[0.4, 0.2, 0.5]` m reached in 17 iterations, position error 4 µm |
| Workspace | Monte Carlo, 5,000 random configurations (`workspace_analysis.py`) | x −0.93…0.92 m, y −0.93…0.90 m, z −0.82…1.03 m; bounding box ≈ 6.3 m³ |
| Jacobian / singularities | Position-Jacobian determinant and manipulability along a trajectory (`ur5_jacobian.py`) | See plot; the straight-arm test needs review (see Limitations) |
| Static torques | Jacobian-transpose payload load + approximate self-weight term (`ur5_torque_analysis.py`) | With a 2 kg payload at the test pose: J2 16.0 N·m and J3 7.7 N·m, against allowed 60 and 40 N·m (joint limits ÷ FoS 2.5) |

| Workspace | IK convergence |
|---|---|
| ![UR5 workspace](src/ur5_workspace.png) | ![IK convergence](src/ik_convergence_test2.png) |

| Static torques | Jacobian analysis |
|---|---|
| ![Torque analysis](src/torque_analysis.png) | ![Jacobian analysis](src/jacobian_analysis.png) |

## ROS 2 package (`src/ur5_control`)
| Node (executable) | Role |
|---|---|
| `trajectory_planner` | Minimum-snap joint-space pick-and-place trajectory, published on `/joint_trajectory` |
| `trajectory_playback` | Replays the trajectory as `/joint_states` for RViz |
| `mpc_controller` | Joint torque controller at 20 Hz. **Currently PD + gravity compensation**; the CasADi MPC is planned, not implemented |
| `neural_estimator` | NumPy MLP (15 → 32 → 16 → 1) that outputs an estimated payload mass on `/estimated_payload_mass` |
| `mission_manager` | Pick-and-place state machine and gripper commands |
| `telemetry_bridge` | Logs joint states, mission state and estimated mass at 10 Hz (JSONL for Foxglove) |

### Neural payload estimator: current status
- Trained on 200 synthetic samples (masses 0–3 kg). Final training MSE ≈ 0.01.
- On 500 new synthetic samples the RMSE is 0.41–0.50 kg (5 random seeds), with 70–85 % of estimates within ±0.5 kg.
- At runtime the node does not yet use measured joint torques: the residual it feeds the network is a fixed function of the joint angles. Its output is therefore not yet a real payload measurement, and it is not connected to the controller.

## Run it
Requirements: Ubuntu 22.04, ROS 2 Humble, the `ur_description` package, Python 3 with NumPy, Matplotlib and CasADi.

**Analysis scripts**
```bash
cd src
python3 ur5_ik.py
python3 workspace_analysis.py
python3 ur5_jacobian.py
python3 ur5_torque_analysis.py
```

**Digital twin in RViz**
```bash
source /opt/ros/humble/setup.bash
colcon build --packages-select ur5_control
source install/setup.bash
ros2 launch ur5_control ur5_digital_twin.launch.py
```
The launch file starts RViz (UR model from `ur_description`, `ur_type:=ur5e`), the playback, planner, neural estimator and telemetry nodes. The controller and mission manager are run separately:
```bash
ros2 run ur5_control mpc_controller
ros2 run ur5_control mission_manager
```

## Limitations
- The twin is kinematic: RViz shows the planned trajectory being replayed, not a dynamic simulation driven by the controller.
- The controller is PD + gravity compensation with a simplified gravity model, not MPC.
- The torque check puts the payload at the tool point and uses an approximate self-weight term; it is a quick screening check, not a full link-by-link dynamic model.
- `ur5_jacobian.py` reports the same determinant (0.033) for the zero pose and the "straight arm" pose, which should be near-singular. The straight-arm pose definition or the determinant check needs review.
- The visual model is the UR5e from `ur_description`, while the analysis uses UR5 parameters.

## Next steps
- Compute the estimator's residual from measured joint efforts minus the gravity model, and feed the estimated mass back into gravity compensation.
- Implement the CasADi MPC and compare it with the PD controller on tracking error.
- Run the controller in a dynamic simulation (Gazebo) instead of kinematic playback.

## License
MIT. See [LICENSE](LICENSE).
