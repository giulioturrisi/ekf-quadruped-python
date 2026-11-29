"""Pure numpy equations of the contact-aided EKF, for one robot.

A standard (not invariant) error-state EKF, as in Bloesch et al., "State Estimation for Legged Robots - Consistent
Fusion of Leg Kinematics and IMU" (RSS 2012), on the state of ``types.EKFState``: IMU orientation, velocity and
position, the world position of the four feet and the two IMU biases.

- Prediction: IMU strapdown integration; the feet in stance stay still up to a body-frame velocity noise (slip).
- Touchdown: a foot that enters stance gets its world position from the leg kinematics, and its covariance from
  the pose uncertainty and the kinematic noise.
- Correction: for every foot that stays in stance, the leg kinematics measures its position in the IMU frame,
  ``y = R^T (c - p) + n``.

Every function takes an ``EKFState`` and returns a new one, without modifying its input. ``EKFEstimator``
(``ekf_estimator.py``) holds the state and calls these functions.
"""

from __future__ import annotations

from typing import Mapping, Optional

import numpy as np

from .lie import exp_so3, quat_wxyz_to_rot, rot_to_quat_wxyz, skew
from .types import BA, BG, CONTACT_START, ERROR_DIM, N_CONTACTS, POS, ROT, VEL, EKFNoise, EKFState, contact_slice


INITIAL_STD_BLOCKS = {"orientation": ROT, "velocity": VEL, "position": POS, "gyro_bias": BG, "accel_bias": BA}
"""Error-state blocks whose initial standard deviation can be set in ``init_state``. The foot slots are not listed:
their covariance is set at touchdown."""


def _symmetrize(P: np.ndarray) -> np.ndarray:
    return 0.5 * (P + P.T)


def _predict(
    state: EKFState,
    imu: np.ndarray,
    dt: float,
    gravity: np.ndarray,
    foot_angular_velocity: Optional[np.ndarray],
    foot_radius: float,
) -> tuple[EKFState, np.ndarray]:
    """Nominal state integrated over ``dt`` (covariance unchanged) and the error-state transition matrix ``Phi``."""
    R, v, p = state.R, state.v, state.p
    active = state.contact_active

    # Nominal state: remove the biases and integrate in the world frame.
    w = imu[0:3] - state.bg
    a = imu[3:6] - state.ba
    acc_world = R @ a + gravity
    dR = exp_so3(w * dt)
    R_pred = R @ dR
    v_pred = v + acc_world * dt
    p_pred = p + v * dt + 0.5 * acc_world * dt * dt

    # Error-state transition (first order in dt, exact for the rotation). With R = R_hat exp(dtheta):
    #   dtheta' = -[w]x dtheta - dbg,   dv' = -R [a]x dtheta - R dba,   dp' = dv.
    I3 = np.eye(3)
    R_skew_a = R @ skew(a)
    Phi = np.eye(ERROR_DIM)
    Phi[ROT, ROT] = dR.T
    Phi[ROT, BG] = -I3 * dt
    Phi[VEL, ROT] = -R_skew_a * dt
    Phi[VEL, BA] = -R * dt
    Phi[POS, VEL] = I3 * dt
    Phi[POS, ROT] = -0.5 * R_skew_a * dt * dt
    Phi[POS, BA] = -0.5 * R * dt * dt

    # A spherical foot rolls during stance: its centre, the measured point, moves at r (R w_foot) x up, with up the
    # ground normal (taken vertical) and w_foot = w + w_relative the foot angular velocity in the IMU frame. Without
    # this the feet lag behind (about 1 cm per stance on the Go2), which reads as a slower base and, in turns, as a
    # gyro bias. The motion depends on R and bg, hence its two Jacobian blocks.
    contacts_pred = state.contacts.copy()
    if foot_angular_velocity is not None and foot_radius > 0.0:
        up = -gravity / np.linalg.norm(gravity)
        skew_up = skew(up)
        foot_w = w[None, :] + np.asarray(foot_angular_velocity, dtype=np.float64).reshape(N_CONTACTS, 3)
        for index in np.flatnonzero(active):
            ci = contact_slice(index)
            contacts_pred[index] -= foot_radius * skew_up @ (R @ foot_w[index]) * dt  # (R w_foot) x up
            Phi[ci, ROT] = foot_radius * skew_up @ R @ skew(foot_w[index]) * dt
            Phi[ci, BG] = foot_radius * skew_up @ R * dt

    return state._replace(R=R_pred, v=v_pred, p=p_pred, contacts=contacts_pred), Phi


def propagate(
    state: EKFState,
    imu: np.ndarray,
    dt: float,
    noise: EKFNoise,
    gravity: np.ndarray,
    foot_angular_velocity: Optional[np.ndarray] = None,
    foot_radius: float = 0.0,
) -> EKFState:
    """Integrate the IMU ``[gyro, accel]`` over ``dt`` and propagate the covariance.

    ``foot_angular_velocity`` ``(4, 3)`` is the angular velocity of the feet relative to the body (from the joint
    velocities, in the IMU frame). With it, the feet in stance move as the centre of a sphere of radius
    ``foot_radius`` rolling on horizontal ground, instead of staying still.
    """
    imu = np.asarray(imu, dtype=np.float64)
    gravity = np.asarray(gravity, dtype=np.float64)
    predicted, Phi = _predict(state, imu, dt, gravity, foot_angular_velocity, foot_radius)

    # Discrete process noise, around the orientation of the start of the step. The accelerometer and the foot slip
    # noises are in the body frame; only the feet in stance get the slip noise.
    R = state.R
    Q = np.zeros((ERROR_DIM, ERROR_DIM))
    Q[ROT, ROT] = noise.gyro * dt
    Q[VEL, VEL] = R @ noise.accel @ R.T * dt
    contact_noise = R @ noise.contact @ R.T * dt
    for index in np.flatnonzero(state.contact_active):
        ci = contact_slice(index)
        Q[ci, ci] = contact_noise
    Q[BG, BG] = noise.gyro_bias * dt
    Q[BA, BA] = noise.accel_bias * dt

    return predicted._replace(P=_symmetrize(Phi @ state.P @ Phi.T + Q))


def initialize_contacts(
    state: EKFState,
    p_bf: np.ndarray,
    touchdown: np.ndarray,
    noise: EKFNoise,
) -> EKFState:
    """Set the world position of the feet ``touchdown`` ``(4,)`` from their position ``p_bf`` ``(4, 3)`` in the IMU
    frame: ``c = p + R p_bf``, with ``dc = dp - R [p_bf]x dtheta + R n_kinematic``."""
    p_bf = np.asarray(p_bf, dtype=np.float64).reshape(N_CONTACTS, 3)
    R, P = state.R, state.P.copy()
    contacts = state.contacts.copy()
    kinematic_world = R @ noise.kinematic @ R.T

    for index in np.flatnonzero(touchdown):
        ci = contact_slice(index)
        contacts[index] = state.p + R @ p_bf[index]
        # Linear map from the error state to the error of the new foot position.
        J = np.zeros((3, ERROR_DIM))
        J[:, ROT] = -R @ skew(p_bf[index])
        J[:, POS] = np.eye(3)
        JP = J @ P
        P[ci, :] = JP
        P[:, ci] = JP.T
        P[ci, ci] = JP @ J.T + kinematic_world

    return state._replace(contacts=contacts, P=_symmetrize(P))


def correct_contacts(
    state: EKFState,
    p_bf: np.ndarray,
    stance: np.ndarray,
    noise: EKFNoise,
) -> EKFState:
    """Correct with the position ``p_bf`` ``(4, 3)`` in the IMU frame of the feet ``stance`` ``(4,)`` (already in
    contact at the previous step): residual ``p_bf - R^T (c - p)``."""
    feet = np.flatnonzero(stance)
    if feet.size == 0:
        return state
    p_bf = np.asarray(p_bf, dtype=np.float64).reshape(N_CONTACTS, 3)

    # One three-row block per foot in stance.
    z = np.zeros(3 * feet.size)
    H = np.zeros((3 * feet.size, ERROR_DIM))
    N = np.zeros((3 * feet.size, 3 * feet.size))
    for row, index in enumerate(feet):
        rows = slice(3 * row, 3 * (row + 1))
        predicted, H[rows] = _foot_measurement(state, index)
        z[rows] = p_bf[index] - predicted
        N[rows, rows] = noise.kinematic

    return _kalman_update(state, z, H, N, noise)


def _foot_measurement(state: EKFState, index: int) -> tuple[np.ndarray, np.ndarray]:
    """Predicted position of the foot ``index`` in the IMU frame, ``y = R^T (c - p)``, and its Jacobian ``(3, n)``.
    With R = R_hat exp(dtheta): ``y ~ y_hat + [y_hat]x dtheta + R^T dc - R^T dp``."""
    R_T = state.R.T
    predicted = R_T @ (state.contacts[index] - state.p)
    H = np.zeros((3, ERROR_DIM))
    H[:, ROT] = skew(predicted)
    H[:, POS] = -R_T
    H[:, contact_slice(index)] = R_T
    return predicted, H


def _inject(state: EKFState, delta: np.ndarray) -> EKFState:
    """Apply the error-state correction: ``R <- R exp(dtheta)``, everything else additive."""
    contacts = state.contacts + delta[CONTACT_START : BG.start].reshape(N_CONTACTS, 3)
    return state._replace(
        R=state.R @ exp_so3(delta[ROT]),
        v=state.v + delta[VEL],
        p=state.p + delta[POS],
        contacts=contacts,
        bg=state.bg + delta[BG],
        ba=state.ba + delta[BA],
    )


def _kalman_update(state: EKFState, z: np.ndarray, H: np.ndarray, N: np.ndarray, noise: EKFNoise) -> EKFState:
    """Correct with the innovation ``z = H dx + n`` (covariance ``N``)."""
    P = state.P
    PHT = P @ H.T
    S = H @ PHT + N + noise.innovation_jitter * np.eye(z.shape[0])
    K = np.linalg.solve(S, PHT.T).T  # P H^T S^-1, S symmetric
    delta = K @ z

    # Joseph form: keeps P symmetric positive semi-definite under finite precision.
    IKH = np.eye(ERROR_DIM) - K @ H
    P_new = IKH @ P @ IKH.T + K @ N @ K.T

    # Error reset: the orientation error is now defined around the corrected R, exp(dtheta+) = exp(-delta) exp(dtheta),
    # so dtheta+ ~ (I - [delta/2]x) dtheta - delta.
    G = np.eye(ERROR_DIM)
    G[ROT, ROT] -= skew(0.5 * delta[ROT])
    P_new = G @ P_new @ G.T

    return _inject(state, delta)._replace(P=_symmetrize(P_new))


def step(
    state: EKFState,
    imu: np.ndarray,
    p_bf: np.ndarray,
    contact_flags: np.ndarray,
    dt: float,
    noise: EKFNoise,
    gravity: np.ndarray,
    foot_angular_velocity: Optional[np.ndarray] = None,
    foot_radius: float = 0.0,
) -> EKFState:
    """One EKF cycle: IMU propagation, touchdown of the feet entering stance, correction with the feet that stay in
    stance. ``p_bf`` ``(4, 3)``: foot positions in the IMU frame; ``contact_flags`` ``(4,)``: feet in stance now."""
    contact_flags = np.asarray(contact_flags, dtype=bool).reshape(N_CONTACTS)
    propagated = propagate(state, imu, dt, noise, gravity, foot_angular_velocity, foot_radius)
    # A foot that enters stance is initialized from this measurement, so it is not used to correct as well.
    touchdown = contact_flags & ~state.contact_active
    stance = contact_flags & state.contact_active
    initialized = initialize_contacts(propagated, p_bf, touchdown, noise)
    corrected = correct_contacts(initialized, p_bf, stance, noise)
    return corrected._replace(contact_active=contact_flags.copy())


def init_state(
    *,
    position: Optional[np.ndarray] = None,
    orientation_wxyz: Optional[np.ndarray] = None,
    linear_velocity: Optional[np.ndarray] = None,
    gyro_bias: Optional[np.ndarray] = None,
    accel_bias: Optional[np.ndarray] = None,
    initial_std: Optional[Mapping[str, object]] = None,
) -> EKFState:
    """Initial state; omitted fields are zero or identity, and no foot is in stance.

    ``initial_std`` maps names of ``INITIAL_STD_BLOCKS`` to a standard deviation (one value or x, y, z); blocks
    that are not listed keep unit variance.
    """

    def vector(value: Optional[np.ndarray]) -> np.ndarray:
        return np.zeros(3) if value is None else np.asarray(value, dtype=np.float64).reshape(3).copy()

    variance = np.ones(ERROR_DIM)
    for name, std in (initial_std or {}).items():
        if name not in INITIAL_STD_BLOCKS:
            raise ValueError(f"Unknown initial_std block {name!r}; expected one of {sorted(INITIAL_STD_BLOCKS)}")
        variance[INITIAL_STD_BLOCKS[name]] = np.asarray(std, dtype=np.float64) ** 2

    return EKFState(
        R=np.eye(3) if orientation_wxyz is None else quat_wxyz_to_rot(orientation_wxyz),
        v=vector(linear_velocity),
        p=vector(position),
        contacts=np.zeros((N_CONTACTS, 3)),
        bg=vector(gyro_bias),
        ba=vector(accel_bias),
        P=np.diag(variance),
        contact_active=np.zeros(N_CONTACTS, dtype=bool),
    )


def state_dict(state: EKFState, quat_reference_wxyz: Optional[np.ndarray] = None) -> dict[str, np.ndarray]:
    """Named copies of the estimates, for logging or publishing. The quaternion is flipped to the hemisphere of
    ``quat_reference_wxyz`` when given."""
    quat = rot_to_quat_wxyz(state.R)
    if quat_reference_wxyz is not None and np.dot(quat, quat_reference_wxyz) < 0.0:
        quat = -quat
    return {
        "R": state.R.copy(),
        "quat_wxyz": quat,
        "position": state.p.copy(),
        "linear_velocity": state.v.copy(),
        "gyro_bias": state.bg.copy(),
        "accel_bias": state.ba.copy(),
        "contacts": state.contacts.copy(),
        "contact_active": state.contact_active.copy(),
        "covariance": state.P.copy(),
    }
