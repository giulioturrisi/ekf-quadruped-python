from __future__ import annotations

import numpy as np

from ekf_legged_robot.lie import (
    exp_so3,
    quat_conjugate_wxyz,
    quat_multiply_wxyz,
    quat_wxyz_to_rot,
    rot_to_quat_wxyz,
    skew,
)


def test_skew_is_the_cross_product() -> None:
    a, b = np.array((1.0, -2.0, 3.0)), np.array((0.5, 0.1, -0.7))
    np.testing.assert_allclose(skew(a) @ b, np.cross(a, b))
    np.testing.assert_allclose(skew(a) + skew(a).T, 0.0)


def test_exp_so3_is_a_rotation_also_for_small_angles() -> None:
    np.testing.assert_allclose(exp_so3(np.zeros(3)), np.eye(3))
    for phi in (np.array((1e-9, -2e-9, 3e-9)), np.array((0.3, -1.2, 2.0))):
        R = exp_so3(phi)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(R), 1.0)
        np.testing.assert_allclose(R @ phi, phi, atol=1e-12)  # the axis does not move


def test_quaternion_round_trip_and_product() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        R = exp_so3(2.0 * rng.standard_normal(3))
        q = rot_to_quat_wxyz(R)
        assert q[0] >= 0.0
        np.testing.assert_allclose(quat_wxyz_to_rot(q), R, atol=1e-12)
    qa, qb = rot_to_quat_wxyz(exp_so3(np.array((0.1, 0.2, 0.3)))), rot_to_quat_wxyz(exp_so3(np.array((-1.0, 0.5, 0.0))))
    np.testing.assert_allclose(quat_wxyz_to_rot(quat_multiply_wxyz(qa, qb)), quat_wxyz_to_rot(qa) @ quat_wxyz_to_rot(qb))
    np.testing.assert_allclose(quat_multiply_wxyz(qa, quat_conjugate_wxyz(qa)), (1.0, 0.0, 0.0, 0.0), atol=1e-12)
