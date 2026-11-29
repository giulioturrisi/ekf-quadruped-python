"""State, noise and constants of the contact-aided EKF.

The state of one robot holds the IMU pose and velocity, the world position of the four feet and the two IMU biases.
The four foot slots always exist; a foot that is not in stance is masked instead of being removed from the state.

The error state (the coordinates of the covariance ``P``) is ordered as

    [dtheta, dv, dp, dc_FL, dc_FR, dc_RL, dc_RR, dbg, dba]

with the orientation error in the body frame, ``R = R_hat exp(dtheta)``, and every other error additive,
``x = x_hat + dx``.
"""

from __future__ import annotations

from typing import Any, Mapping, NamedTuple

import numpy as np


N_CONTACTS = 4
ERROR_DIM = 9 + 3 * N_CONTACTS + 6

ROT = slice(0, 3)
VEL = slice(3, 6)
POS = slice(6, 9)
CONTACT_START = 9
BG = slice(CONTACT_START + 3 * N_CONTACTS, CONTACT_START + 3 * N_CONTACTS + 3)
BA = slice(BG.stop, BG.stop + 3)

DEFAULT_GRAVITY = (0.0, 0.0, -9.81)

DEFAULT_FOOT_NAMES = ("FL", "FR", "RL", "RR")
DEFAULT_JOINT_NAMES = tuple(
    f"{leg}_{joint}_joint"
    for leg in DEFAULT_FOOT_NAMES
    for joint in ("hip", "thigh", "calf")
)
DEFAULT_FOOT_BODY_NAMES = tuple(f"{leg}_foot" for leg in DEFAULT_FOOT_NAMES)


def contact_slice(index: int) -> slice:
    """Error-state slice of the foot slot ``index``."""
    return slice(CONTACT_START + 3 * index, CONTACT_START + 3 * (index + 1))


class EKFNoise(NamedTuple):
    """Noise covariances (3 x 3 each).

    ``gyro``, ``accel``, ``gyro_bias``, ``accel_bias`` and ``contact`` are continuous-time densities of the process
    noise: the IMU white noise, the bias random walks and the foot velocity in stance (slip), in the body frame.
    ``kinematic`` is the covariance of the foot position given by the leg kinematics, in the body frame.
    """

    gyro: np.ndarray
    accel: np.ndarray
    gyro_bias: np.ndarray
    accel_bias: np.ndarray
    contact: np.ndarray
    kinematic: np.ndarray
    innovation_jitter: float = 1e-9

    @classmethod
    def default(cls) -> "EKFNoise":
        """Conservative diagonal defaults."""
        return cls(
            gyro=np.eye(3) * 0.015**2,
            accel=np.eye(3) * 0.15**2,
            gyro_bias=np.eye(3) * 0.0005**2,
            accel_bias=np.eye(3) * 0.005**2,
            contact=np.eye(3) * 0.05**2,
            kinematic=np.eye(3) * 0.015**2,
        )

    @classmethod
    def from_std(cls, std: Mapping[str, Any]) -> "EKFNoise":
        """Diagonal covariances from standard deviations (one value or x, y, z); missing fields keep the default."""
        values = cls.default()._asdict()
        for name, value in std.items():
            if name not in values or not isinstance(values[name], np.ndarray):
                raise ValueError(f"Unknown EKF noise field: {name!r}")
            sigma = np.broadcast_to(np.asarray(value, dtype=np.float64), (3,))
            values[name] = np.diag(sigma**2)
        return cls(**values)


class EKFState(NamedTuple):
    """Filter state of one robot. The functions of ``ekf_math`` never modify it in place: they return a new one."""

    R: np.ndarray  # (3, 3) orientation of the IMU in the world
    v: np.ndarray  # (3,) velocity of the IMU, world frame
    p: np.ndarray  # (3,) position of the IMU, world frame
    contacts: np.ndarray  # (4, 3) world position of the feet; meaningful only for the active ones
    bg: np.ndarray  # (3,) gyroscope bias
    ba: np.ndarray  # (3,) accelerometer bias
    P: np.ndarray  # (ERROR_DIM, ERROR_DIM) error covariance
    contact_active: np.ndarray  # (4,) bool, feet in stance at the last step
