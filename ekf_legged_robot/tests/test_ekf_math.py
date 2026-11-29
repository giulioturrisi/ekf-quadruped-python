from __future__ import annotations

import numpy as np

from ekf_legged_robot import ekf_math
from ekf_legged_robot.lie import exp_so3, rot_to_quat_wxyz
from ekf_legged_robot.types import (
    BA,
    BG,
    CONTACT_START,
    DEFAULT_GRAVITY,
    ERROR_DIM,
    N_CONTACTS,
    POS,
    ROT,
    VEL,
    EKFNoise,
    EKFState,
    contact_slice,
)

GRAVITY = np.asarray(DEFAULT_GRAVITY)
FEET_BODY = np.array(((0.19, 0.14, -0.30), (0.19, -0.14, -0.30), (-0.19, 0.14, -0.30), (-0.19, -0.14, -0.30)))


def _random_state(seed: int = 0) -> EKFState:
    rng = np.random.default_rng(seed)
    state = ekf_math.init_state(
        position=rng.standard_normal(3),
        orientation_wxyz=rot_to_quat_wxyz(exp_so3(0.5 * rng.standard_normal(3))),
        linear_velocity=rng.standard_normal(3),
        gyro_bias=0.01 * rng.standard_normal(3),
        accel_bias=0.1 * rng.standard_normal(3),
    )
    return state._replace(
        contacts=rng.standard_normal((N_CONTACTS, 3)),
        contact_active=np.array((True, False, True, True)),
    )


def _error(state: EKFState, reference: EKFState) -> np.ndarray:
    """Error of ``state`` around ``reference``, in the coordinates of P (the inverse of ``ekf_math._inject``)."""
    dR = reference.R.T @ state.R
    delta = np.zeros(ERROR_DIM)
    delta[ROT] = 0.5 * np.array((dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]))
    delta[VEL] = state.v - reference.v
    delta[POS] = state.p - reference.p
    delta[CONTACT_START : BG.start] = (state.contacts - reference.contacts).reshape(-1)
    delta[BG] = state.bg - reference.bg
    delta[BA] = state.ba - reference.ba
    return delta


def _numerical_jacobian(function, state: EKFState, eps: float = 1e-6) -> np.ndarray:
    columns = []
    for index in range(ERROR_DIM):
        delta = np.zeros(ERROR_DIM)
        delta[index] = eps
        columns.append((function(ekf_math._inject(state, delta)) - function(ekf_math._inject(state, -delta))) / (2 * eps))
    return np.stack(columns, axis=-1)


def test_init_state_shapes_and_initial_std() -> None:
    state = ekf_math.init_state(initial_std={"velocity": 0.5, "gyro_bias": (0.1, 0.2, 0.3)})
    assert state.P.shape == (ERROR_DIM, ERROR_DIM)
    assert state.contacts.shape == (N_CONTACTS, 3)
    assert not state.contact_active.any()
    np.testing.assert_allclose(np.diag(state.P)[VEL], 0.25)
    np.testing.assert_allclose(np.diag(state.P)[BG], (0.01, 0.04, 0.09))
    np.testing.assert_allclose(np.diag(state.P)[POS], 1.0)


def test_propagation_jacobian_matches_finite_differences() -> None:
    state = _random_state()
    imu = np.array((0.4, -0.3, 0.8, 1.0, -0.5, 9.5))
    foot_w = np.random.default_rng(1).standard_normal((N_CONTACTS, 3))
    dt = 1e-3

    def predict(s: EKFState) -> EKFState:
        return ekf_math._predict(s, imu, dt, GRAVITY, foot_w, 0.022)[0]

    nominal, Phi = ekf_math._predict(state, imu, dt, GRAVITY, foot_w, 0.022)
    numerical = _numerical_jacobian(lambda s: _error(predict(s), nominal), state)
    # Phi is first order in dt (the gyro-bias block neglects the right Jacobian of exp(w dt)).
    np.testing.assert_allclose(Phi, numerical, atol=2e-6)


def test_measurement_jacobian_matches_finite_differences() -> None:
    state = _random_state()
    for index in range(N_CONTACTS):
        _, H = ekf_math._foot_measurement(state, index)
        numerical = _numerical_jacobian(lambda s: ekf_math._foot_measurement(s, index)[0], state)
        np.testing.assert_allclose(H, numerical, atol=1e-8)


def test_touchdown_sets_foot_and_its_covariance() -> None:
    state = _random_state()._replace(contact_active=np.zeros(N_CONTACTS, dtype=bool))
    rng = np.random.default_rng(2)
    A = rng.standard_normal((ERROR_DIM, ERROR_DIM))
    state = state._replace(P=A @ A.T / ERROR_DIM)
    noise = EKFNoise.default()
    touchdown = np.array((True, False, False, True))

    new = ekf_math.initialize_contacts(state, FEET_BODY, touchdown, noise)

    for index in range(N_CONTACTS):
        if touchdown[index]:
            np.testing.assert_allclose(new.contacts[index], state.p + state.R @ FEET_BODY[index])
        else:
            np.testing.assert_array_equal(new.contacts[index], state.contacts[index])
    # Covariance of the new foot: J P J^T + R N R^T, with J the numerical Jacobian of p + R p_bf.
    ci = contact_slice(0)
    J = _numerical_jacobian(lambda s: s.p + s.R @ FEET_BODY[0], state)
    np.testing.assert_allclose(new.P[ci, ci], J @ state.P @ J.T + state.R @ noise.kinematic @ state.R.T, atol=1e-8)
    np.testing.assert_allclose(new.P[ci, POS], (J @ state.P)[:, POS], atol=1e-8)
    np.testing.assert_allclose(new.P, new.P.T)
    assert np.linalg.eigvalsh(new.P).min() > -1e-10


def test_step_marks_touchdown_then_corrects() -> None:
    noise = EKFNoise.default()
    state = ekf_math.init_state()
    imu = np.concatenate((np.zeros(3), -GRAVITY))
    flags = np.array((True, True, False, False))

    first = ekf_math.step(state, imu, FEET_BODY, flags, 0.002, noise, GRAVITY)
    np.testing.assert_array_equal(first.contact_active, flags)
    np.testing.assert_allclose(first.contacts[0], FEET_BODY[0])

    second = ekf_math.step(first, imu, FEET_BODY, flags, 0.002, noise, GRAVITY)
    lifted = ekf_math.step(first, imu, FEET_BODY, np.zeros(N_CONTACTS, dtype=bool), 0.002, noise, GRAVITY)
    np.testing.assert_array_equal(lifted.contact_active, False)
    # The feet that stay in stance correct the state: the velocity is less uncertain than without them.
    assert np.trace(second.P[VEL, VEL]) < np.trace(lifted.P[VEL, VEL])
    np.testing.assert_allclose(second.P, second.P.T)


def test_standing_robot_converges_and_does_not_drift() -> None:
    """Still robot, tilted, all feet in stance, consistent IMU and kinematics, wrong initial velocity."""
    noise = EKFNoise.default()
    R_true = exp_so3(np.array((0.1, -0.05, 0.3)))
    position = np.array((0.5, -0.2, 0.3))
    state = ekf_math.init_state(
        position=position,
        orientation_wxyz=rot_to_quat_wxyz(R_true),
        linear_velocity=(0.3, -0.2, 0.1),
        initial_std={"orientation": 0.01, "velocity": 1.0, "position": 0.01, "gyro_bias": 0.01, "accel_bias": 0.1},
    )
    imu = np.concatenate((np.zeros(3), R_true.T @ -GRAVITY))
    flags = np.ones(N_CONTACTS, dtype=bool)
    for _ in range(2000):
        state = ekf_math.step(state, imu, FEET_BODY, flags, 0.0025, noise, GRAVITY)

    np.testing.assert_allclose(state.v, 0.0, atol=1e-3)
    np.testing.assert_allclose(state.p, position, atol=0.02)
    assert np.linalg.eigvalsh(state.P).min() > 0.0


def test_state_dict_keeps_the_quaternion_hemisphere() -> None:
    state = _random_state()
    reference = -rot_to_quat_wxyz(state.R)
    out = ekf_math.state_dict(state, reference)
    assert np.dot(out["quat_wxyz"], reference) > 0.0
    out["position"][:] = 100.0
    assert not np.allclose(state.p, 100.0)
