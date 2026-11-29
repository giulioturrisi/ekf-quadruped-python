"""Stateful contact-aided EKF of one robot.

``EKFEstimator`` holds the EKF state and the leg kinematics of the robot, and calls the pure equations of
``ekf_math.py``. It is the only EKF class: the ROS2 node (deploy/run_state_estimator_ros2.py) and the MuJoCo
simulation (``mujoco_estimator.py``) both use it.

The foot contacts are given to ``step`` by the caller: the stance of the generalized momentum observer
(``momentum_based_residuals.py``), or any other contact detector.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from . import ekf_math
from .lie import quat_conjugate_wxyz, quat_multiply_wxyz, quat_wxyz_to_rot, skew
from .mujoco_kinematics import MujocoKinematics
from .types import (
    DEFAULT_FOOT_BODY_NAMES,
    DEFAULT_GRAVITY,
    DEFAULT_JOINT_NAMES,
    N_CONTACTS,
    EKFNoise,
    EKFState,
)


DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "robot_model" / "go2" / "go2.xml"


def _vector(value: Any, size: int, dtype: Any = np.float64) -> np.ndarray:
    return np.asarray(value, dtype=dtype).reshape(size)


class EKFEstimator:
    """EKF of one robot, with the leg kinematics of its MuJoCo model.

    ``noise_std`` maps ``EKFNoise`` fields to standard deviations and ``initial_std`` maps
    ``ekf_math.INITIAL_STD_BLOCKS`` names to initial standard deviations (one value or x, y, z each); missing entries
    keep the defaults. The deploy takes them from ``deploy/config.py``.

    ``foot_radius`` is the radius of the spherical feet, whose rolling the filter compensates (see
    ``ekf_math.propagate``); by default it comes from the foot collision spheres of the model, 0 disables it.
    The compensation needs the joint velocities at every step.

    The filter estimates the IMU frame (``state_dict``); ``base_state_dict`` moves the estimate to the origin of the
    base body, using the IMU site pose on the base from the model.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        joint_names: Sequence[str] = DEFAULT_JOINT_NAMES,
        foot_names: Sequence[str] = DEFAULT_FOOT_BODY_NAMES,
        *,
        noise_std: Optional[Mapping[str, Any]] = None,
        initial_std: Optional[Mapping[str, Any]] = None,
        imu_site_name: str = "imu",
        base_body_name: str = "base",
        foot_radius: Optional[float] = None,
        gravity: Sequence[float] = DEFAULT_GRAVITY,
    ) -> None:
        self.model_path = Path(model_path)
        self.num_joints = len(joint_names)
        self.kinematics = MujocoKinematics(
            model_path, joint_names, foot_names, imu_site_name=imu_site_name, base_body_name=base_body_name
        )
        self.foot_radius = self.kinematics.foot_radius if foot_radius is None else float(foot_radius)
        self.gravity = _vector(gravity, 3)
        # Pose of the IMU site in the base frame, for base_state_dict.
        self.imu_position_base = self.kinematics.imu_position_base
        self.imu_quat_base_wxyz = self.kinematics.imu_quat_base_wxyz
        self.imu_rotation_base = quat_wxyz_to_rot(self.imu_quat_base_wxyz)

        self.noise = EKFNoise.from_std(noise_std or {})
        self.initial_std = dict(initial_std or {})
        # Foot positions in the IMU frame at the last step, for logging.
        self.last_foot_positions = np.zeros((N_CONTACTS, 3))
        self._last_quat_wxyz = np.array((1.0, 0.0, 0.0, 0.0))
        self.state: EKFState = ekf_math.init_state(initial_std=self.initial_std)

    def set_noise(self, noise: EKFNoise) -> None:
        """Change the noise covariances; takes effect at the next step."""
        self.noise = EKFNoise(*(np.array(value, dtype=np.float64) if isinstance(value, np.ndarray) else value for value in noise))

    def reset(
        self,
        *,
        position: Any = None,
        orientation_wxyz: Any = None,
        linear_velocity: Any = None,
        base_position: Any = None,
    ) -> None:
        """Re-initialize the filter.

        ``position``, ``orientation_wxyz`` and ``linear_velocity`` are those of the IMU, the frame the filter
        estimates; when omitted they default to zero / identity. ``base_position`` places the base origin instead
        (e.g. the robot odometry starting with the base at the origin): the IMU then starts at
        ``base_position + R_base p_imu_base``, with the orientation of ``orientation_wxyz``.
        """
        quat = np.array((1.0, 0.0, 0.0, 0.0)) if orientation_wxyz is None else _vector(orientation_wxyz, 4)
        if base_position is not None:
            if position is not None:
                raise ValueError("Pass either position (of the IMU) or base_position, not both")
            rotation_base = quat_wxyz_to_rot(quat) @ self.imu_rotation_base.T
            position = _vector(base_position, 3) + rotation_base @ self.imu_position_base
        self.state = ekf_math.init_state(
            position=None if position is None else _vector(position, 3),
            orientation_wxyz=quat,
            linear_velocity=None if linear_velocity is None else _vector(linear_velocity, 3),
            initial_std=self.initial_std,
        )
        self._last_quat_wxyz = quat / np.linalg.norm(quat)

    def step(
        self,
        imu: Any,
        joint_positions: Any,
        contacts: Any,
        dt: float,
        *,
        joint_velocities: Any = None,
    ) -> None:
        """Run one EKF update.

        ``imu`` (6,) as [gyro, accel]; ``joint_positions`` (J,) in the order of ``joint_names``; ``contacts`` (4,) bool,
        the feet in stance; ``dt`` [s]. ``joint_velocities`` (J,) are needed by the rolling-foot compensation
        (``foot_radius`` > 0).
        """
        joint_positions = _vector(joint_positions, self.num_joints)
        dt = max(float(dt), 1e-6)
        foot_angular_velocity = None
        if self.foot_radius > 0.0:
            if joint_velocities is None:
                raise ValueError("The rolling-foot compensation requires joint_velocities (foot_radius=0 disables it)")
            p_bf, foot_angular_velocity = self.kinematics.foot_positions_and_angular_velocities(
                joint_positions, _vector(joint_velocities, self.num_joints)
            )
        else:
            p_bf = self.kinematics.foot_positions(joint_positions)
        self.last_foot_positions = p_bf
        self.state = ekf_math.step(
            self.state,
            _vector(imu, 6),
            p_bf,
            _vector(contacts, N_CONTACTS, bool),
            dt,
            self.noise,
            self.gravity,
            foot_angular_velocity,
            self.foot_radius,
        )

    def state_dict(self) -> dict[str, np.ndarray]:
        """Named estimates of the IMU frame. The quaternion stays in the hemisphere of the previous call."""
        state = ekf_math.state_dict(self.state, self._last_quat_wxyz)
        self._last_quat_wxyz = state["quat_wxyz"]
        return state

    def base_state_dict(self, gyro: Any) -> dict[str, np.ndarray]:
        """``state_dict`` with the pose and velocity of the base body origin in place of those of the IMU.

        The filter does not estimate the angular velocity: it is ``gyro`` (3,), the latest gyro reading, minus the
        estimated bias, returned as ``angular_velocity`` in the base frame. The base moves rigidly with the IMU:
        ``p_base = p_imu - R_base p_imu_base`` and ``v_base = v_imu - R_base (w_base x p_imu_base)``, with
        ``p_imu_base`` the IMU position on the base. The biases and the covariance remain those of the IMU state.
        """
        state = self.state_dict()
        imu_angular_velocity = _vector(gyro, 3) - state["gyro_bias"]
        rotation = state["R"] @ self.imu_rotation_base.T
        angular_velocity = self.imu_rotation_base @ imu_angular_velocity
        lever_velocity = skew(angular_velocity) @ self.imu_position_base
        state.update(
            R=rotation,
            quat_wxyz=quat_multiply_wxyz(state["quat_wxyz"], quat_conjugate_wxyz(self.imu_quat_base_wxyz)),
            position=state["position"] - rotation @ self.imu_position_base,
            linear_velocity=state["linear_velocity"] - rotation @ lever_velocity,
            angular_velocity=angular_velocity,
        )
        return state
