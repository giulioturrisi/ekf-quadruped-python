# `ekf_legged_robot` code structure

```text
ekf_legged_robot/
├── ekf_math.py                  pure EKF equations for one robot (no classes, no state)
├── ekf_estimator.py             EKFEstimator: the only stateful class, used by the deploy and MuJoCo
├── lie.py                       SO(3) and quaternion operations used by the EKF
├── mujoco_kinematics.py         MuJoCo forward kinematics of the legs
├── momentum_based_residuals.py  foot contacts from De Luca's momentum observer
├── mujoco_estimator.py          the EKF on a running MuJoCo simulation (sim-to-sim)
├── types.py                     state, noise and robot-name constants
├── __init__.py                  public API
└── tests/                       tests (Jacobians checked by finite differences, closed loop in MuJoCo)
```

Everything is plain numpy on one robot, and MuJoCo is the classic C API (`mujoco` python bindings): no JAX, no
PyTorch, no MJX/Warp, no batching.

## EKF formulation

A standard (not invariant) error-state EKF, as in Bloesch et al., *State Estimation for Legged Robots - Consistent
Fusion of Leg Kinematics and IMU* (RSS 2012).

- **State** (`types.EKFState`): IMU orientation `R`, velocity `v` and position `p` in the world, the world position of
  the four feet `c_i` (`[FL, FR, RL, RR]`), the gyroscope and accelerometer biases `bg`, `ba`. The four foot slots
  always exist: a foot in swing is masked, not removed.
- **Error state** (27): `[dtheta, dv, dp, dc_FL, dc_FR, dc_RL, dc_RR, dbg, dba]`, with the orientation error in the
  body frame (`R = R_hat exp(dtheta)`) and every other error additive.
- **Prediction** (`ekf_math.propagate`): IMU strapdown integration. The feet in stance stay still up to a
  body-frame velocity noise (`noise.contact`, the slip). A spherical foot rolls during stance, so its centre, the
  measured point, moves by `r (R w_foot) x up`: the filter applies it, with its Jacobian, using the foot angular
  velocities from the joint velocities (`MujocoKinematics.foot_positions_and_angular_velocities`). Without it the
  feet lag about 1 cm per stance on the Go2, which reads as a slower base and, in turns, as a gyro bias.
- **Touchdown** (`ekf_math.initialize_contacts`): a foot entering stance gets `c = p + R p_bf` from the leg
  kinematics, and its covariance (with the cross terms) from the pose uncertainty and `noise.kinematic`.
- **Correction** (`ekf_math.correct_contacts`): every foot that stays in stance measures `p_bf = R^T (c - p) + n`,
  its position in the IMU frame from the leg kinematics. Joseph form, then the reset of the orientation error.

`ekf_math.step` runs the three in sequence. Every function takes an `EKFState` and returns a new one.

## The other files

- `ekf_estimator.py` contains `EKFEstimator`, the only class. It holds the noise, the state and the MuJoCo
  kinematics, takes the IMU, joint readings and foot contacts, and calls `ekf_math.step`. The filter estimates the
  IMU frame (`state_dict`); `base_state_dict(gyro)` gives the pose and velocities of the base body origin, from the
  IMU site pose on the base. The robot node and `mujoco_estimator.py` use the latter.
- `mujoco_kinematics.py` loads the MuJoCo XML, resolves the joint/body/site ids, and computes with `mj_kinematics`
  and `mj_jacBody` the foot positions in the IMU frame and the foot angular velocities relative to the body. The
  floating base is pinned at the origin, so world-frame quantities are base-frame ones. It is the only kinematics
  implementation used by the EKF.
- `momentum_based_residuals.py` contains `MomentumBasedResiduals`, the generalized momentum observer of De Luca on
  the MuJoCo model (`mj_fwdPosition`, `mj_fwdVelocity`, `mj_fullM`, `mj_jac`). It estimates the foot forces from the
  joint torques and the estimated base state and thresholds them into foot contacts, in place of the foot force
  sensors.
- `mujoco_estimator.py` contains `MujocoStateEstimator`: it reads the sensors of a running `MjData`, steps the
  observer and the EKF at a fixed rate of simulated time, and gives the estimated base state, also as an `MjData`
  copy to build a policy input from.
- `types.py` defines the state, the noise and the error-state layout, and the shared leg, joint and foot names.

The dependency direction is:

```text
joint angles → MuJoCo foot positions ┐
joint torques → momentum observer    ├→ ekf_math.step → EKF state
IMU                                  ┘
```

## Rules for future changes

- Put estimator equations only in `ekf_math.py`.
- Put robot kinematics and MuJoCo model resolution only in `mujoco_kinematics.py`.
- Keep a single stateful wrapper (`EKFEstimator`) for the deploy and the simulation.
- Preserve `DEFAULT_JOINT_NAMES` ordering (the MuJoCo order) when passing joint vectors.
- When changing `ekf_math.py`, keep `tests/test_ekf_math.py` passing: it checks the transition and measurement
  Jacobians against finite differences.
