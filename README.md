<div style="text-align: left;">
  <img src="https://img.shields.io/badge/Mujoco%20-v3.16%20|%20v4.0-blue" alt="Mujoco" style="margin-bottom: 1px;">
  <img src="https://img.shields.io/badge/ROS2%20-humble%20|%20lyrical-orange" alt="ROS2" style="margin-bottom: 1px;">
</div>

## Overview

> **Contact-aided EKF for quadruped robots in plain Python (numpy + MuJoCo), with foot contacts from a momentum
> observer. One robot, no JAX, no PyTorch, no GPU.**

Features:
- Error-state EKF (Bloesch et al., *State Estimation for Legged Robots - Consistent Fusion of Leg Kinematics and
  IMU*, RSS 2012) on IMU pose, velocity, the four foot positions and the IMU biases, with the rolling of spherical
  feet compensated
- Leg kinematics with the classic MuJoCo API, from the robot XML in [robot_model](./robot_model)
- Binary foot contacts from the generalized momentum observer of De Luca on the joint torques, no foot force sensor
- Sim-to-Sim in [MuJoCo](https://github.com/google-deepmind/mujoco)
- Sim-to-Real with ROS 2

The code structure and the filter equations are described in
[ekf_legged_robot/README_structure.md](./ekf_legged_robot/README_structure.md).

On one core of a laptop CPU (AMD Ryzen AI 7 350) a filter step takes about 0.13 ms with four feet in stance, and a
full cycle of the robot node (momentum observer, kinematics, EKF) about 0.2 ms: at 400 Hz it uses less than 10% of
a core.


## Installation

1. Install [pixi](https://pixi.prefix.dev/latest/installation/).

2. Activate the environment from anywhere inside the repo (it uses [pixi.toml](./pixi.toml) in the repo root). The
   first run creates it, with ROS 2, MuJoCo and `ekf_legged_robot`:

```bash
# ROS2 lyrical (default)
pixi shell

# ROS2 humble
pixi shell -e humble
```

The environments restrict ROS 2 to localhost for safety (`ROS_LOCALHOST_ONLY` on humble,
`ROS_AUTOMATIC_DISCOVERY_RANGE` on lyrical).

The package needs only `numpy` and `mujoco`: outside ROS 2 (e.g. in the simulation of a policy repo),
`pip install -e .` is enough.

Run the tests with `pixi run test`.


## Run Sim-to-Real

Choose in [deploy/config.py](./deploy/config.py) the robot, the noise and the rate of the filter. Then:

```bash
python3 deploy/run_state_estimator_ros2.py
```

What the node does:
- **Topics:** it subscribes to `/blind_state` (`dls2_interface/msg/BlindState`: joint positions, velocities and
  efforts, matched by `joints_name`) and `/imu` (`dls2_interface/msg/Imu`), and publishes
  `dls2_interface/msg/BaseState` on `/base_state_ekf`.
- **Published state:** the pose and velocity of the base body origin in the world (odometry frame: the base starts
  at the origin, with the orientation of the IMU), and the angular velocity in the base frame (gyro minus the
  estimated bias). The filter estimates the IMU frame; the node moves it to the base with the IMU site pose of the
  model.
- **Contacts:** the momentum observer, from the joint torques (`joints_effort`) and the estimated base state.
- **Console:** `showState`, `showNoise`, `setNoise` (tune the noise at runtime), `resetNoise`, `resetFilter`.

The first run builds the messages in [deploy/ros2_ws](./deploy/ros2_ws). It matches the repo
[unitree-ros2-dls](https://github.com/iit-DLSLab/unitree_ros2_dls/tree/main), that you can use to control the
Unitree Go2. **If you use it, remember to source first ros2_connect.sh in every terminal.**

To look at the estimate with PlotJuggler, source the messages first:

```bash
source deploy/ros2_ws/install/setup.bash
ros2 run plotjuggler plotjuggler
```


## Test a controller with the state estimator in MuJoCo

`MujocoStateEstimator` of [ekf_legged_robot/mujoco_estimator.py](./ekf_legged_robot/mujoco_estimator.py) runs the
same observer and EKF of the robot node on the sensors of a running simulation:

```python
from ekf_legged_robot.mujoco_estimator import MujocoStateEstimator
estimator = MujocoStateEstimator.from_deploy_config(mj_model, mj_data)  # settings of deploy/config.py
# in the loop, after mujoco.mj_step:
estimator.update()                          # filter at output_rate_hz of simulated time
policy_data = estimator.estimate_data()     # MjData with the estimated base and the true joints
```

Build the policy input from `policy_data` in place of `mj_data` (base pose and velocities), and call
`estimator.reset()` after resetting the simulation. The model needs an `imu` site on the base body with the
`imu_acc` and `imu_gyro` sensors, as the models in [robot_model](./robot_model).

Note: with the default soft contacts of MuJoCo, hard foot impacts sink the feet several mm into the ground at
touchdown and lift them back during the stance. A filter with still feet in stance reads this as a vertical drift
(a few cm/s with the violent PD trot of the tests); stiffer contacts (e.g. `solref="0.004 1"` on the feet) remove it.
