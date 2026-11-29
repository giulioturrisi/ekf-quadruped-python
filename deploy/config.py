"""Robot and state estimator configuration of the deploy (and of MujocoStateEstimator.from_deploy_config)."""

from pathlib import Path

from ekf_legged_robot.types import DEFAULT_FOOT_BODY_NAMES, DEFAULT_FOOT_NAMES, DEFAULT_JOINT_NAMES

PROJECT_ROOT = Path(__file__).resolve().parents[1]

robot = "go2"

leg_order = list(DEFAULT_FOOT_NAMES)
joint_names = list(DEFAULT_JOINT_NAMES)
foot_names = list(DEFAULT_FOOT_BODY_NAMES)

# Foot contacts: the generalized momentum observer of De Luca (ekf_legged_robot/momentum_based_residuals.py).
# Observer gain, the bandwidth with which the residual follows the external forces [1/s], and vertical foot force
# above which a leg is in stance [N].
momentum_based_residuals_gain = 100.0
momentum_based_residuals_force_threshold = 20.0

# EKF rate [Hz]: the robot steps the EKF (and publishes) at this rate with the latest BlindState and Imu.
output_rate_hz = 400.0

# Noise standard deviations: one value, or [x, y, z].
ekf_noise_std = {
    "gyro": 0.015,       # gyroscope white noise [rad/s]
    "accel": 0.15,       # accelerometer white noise [m/s^2]
    "gyro_bias": 0.0005,  # gyroscope bias random walk [rad/s]
    "accel_bias": 0.005,  # accelerometer bias random walk [m/s^2]
    "contact": 0.05,     # foot velocity in stance (slip) [m/s]
    "kinematic": 0.015,  # leg kinematics measurement [m]
}

# Initial standard deviations of the state: one value, or [x, y, z].
ekf_initial_std = {
    "orientation": 1.0,  # [rad]
    "velocity": 1.0,     # [m/s]
    "position": 1.0,     # [m]
    # Biases: a realistic turn-on bias. Much looser, the filter explains contact errors in turns as a gyro bias and
    # the yaw drifts.
    "gyro_bias": 0.01,   # [rad/s]
    "accel_bias": 0.1,   # [m/s^2]
}
