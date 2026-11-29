from __future__ import annotations

import mujoco
import numpy as np
import pytest

from ekf_legged_robot import EKFEstimator, MujocoKinematics
from ekf_legged_robot.ekf_estimator import DEFAULT_MODEL_PATH
from ekf_legged_robot.lie import exp_so3, rot_to_quat_wxyz
from ekf_legged_robot.types import DEFAULT_FOOT_BODY_NAMES, DEFAULT_JOINT_NAMES, ERROR_DIM, N_CONTACTS

STANCE_QPOS = np.array([0.0, 0.8, -1.6] * 4)
IMU = np.array((0.01, -0.02, 0.03, 0.1, 0.0, 9.81))


def _random_robot(seed: int = 0) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """The Go2 in a random pose and velocity, kinematics computed."""
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_MODEL_PATH))
    data = mujoco.MjData(model)
    data.qpos[0:3] = rng.standard_normal(3)
    data.qpos[3:7] = rot_to_quat_wxyz(exp_so3(rng.standard_normal(3)))
    data.qpos[7:19] = STANCE_QPOS + 0.3 * rng.standard_normal(12)
    data.qvel[:] = rng.standard_normal(model.nv)
    mujoco.mj_forward(model, data)
    return model, data


def test_step_and_state_shapes() -> None:
    estimator = EKFEstimator()
    contacts = np.array((True, False, True, True))
    estimator.step(IMU, STANCE_QPOS, contacts, 0.01, joint_velocities=np.zeros(12))
    state = estimator.state_dict()
    assert state["position"].shape == (3,)
    assert state["covariance"].shape == (ERROR_DIM, ERROR_DIM)
    np.testing.assert_array_equal(state["contact_active"], contacts)
    assert estimator.last_foot_positions.shape == (N_CONTACTS, 3)


def test_rolling_compensation_needs_joint_velocities() -> None:
    estimator = EKFEstimator()
    assert estimator.foot_radius > 0.0  # from the foot spheres of the Go2
    with pytest.raises(ValueError, match="joint_velocities"):
        estimator.step(IMU, STANCE_QPOS, np.ones(4, dtype=bool), 0.01)
    EKFEstimator(foot_radius=0.0).step(IMU, STANCE_QPOS, np.ones(4, dtype=bool), 0.01)


def test_reset_with_base_position_places_the_base() -> None:
    estimator = EKFEstimator()
    quat = rot_to_quat_wxyz(exp_so3(np.array((0.1, 0.2, 0.3))))
    estimator.reset(orientation_wxyz=quat, base_position=(1.0, 2.0, 3.0))
    base = estimator.base_state_dict(np.zeros(3))
    np.testing.assert_allclose(base["position"], (1.0, 2.0, 3.0))
    assert not estimator.state_dict()["contact_active"].any()


def test_kinematics_match_the_simulation() -> None:
    model, data = _random_robot()
    kinematics = MujocoKinematics(DEFAULT_MODEL_PATH, DEFAULT_JOINT_NAMES, DEFAULT_FOOT_BODY_NAMES)
    imu, feet = kinematics.imu_site_id, kinematics.foot_body_ids
    imu_rotation = data.site_xmat[imu].reshape(3, 3)
    positions, angular_velocities = kinematics.foot_positions_and_angular_velocities(data.qpos[7:19], data.qvel[6:18])

    np.testing.assert_allclose(positions, (data.xpos[feet] - data.site_xpos[imu]) @ imu_rotation, atol=1e-12)
    np.testing.assert_allclose(kinematics.foot_positions(data.qpos[7:19]), positions)
    # Foot angular velocity relative to the base, in the IMU frame.
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, kinematics.base_body_id, velocity, 0)
    for foot, body_id in enumerate(feet):
        foot_velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, foot_velocity, 0)
        np.testing.assert_allclose(angular_velocities[foot], imu_rotation.T @ (foot_velocity[:3] - velocity[:3]), atol=1e-10)


def test_base_state_from_the_imu_state() -> None:
    """With the filter state equal to the true IMU state, base_state_dict gives the true base state."""
    model, data = _random_robot(1)
    estimator = EKFEstimator()
    imu = estimator.kinematics.imu_site_id
    imu_velocity = np.zeros(6)  # [angular, linear], world frame
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, imu, imu_velocity, 0)
    imu_rotation = data.site_xmat[imu].reshape(3, 3).copy()
    estimator.state = estimator.state._replace(R=imu_rotation, p=data.site_xpos[imu].copy(), v=imu_velocity[3:6].copy())

    base = estimator.base_state_dict(imu_rotation.T @ imu_velocity[:3])

    quat = data.qpos[3:7] * np.sign(np.dot(data.qpos[3:7], base["quat_wxyz"]))
    np.testing.assert_allclose(base["position"], data.qpos[0:3], atol=1e-12)
    np.testing.assert_allclose(base["quat_wxyz"], quat, atol=1e-12)
    np.testing.assert_allclose(base["linear_velocity"], data.qvel[0:3], atol=1e-12)
    np.testing.assert_allclose(base["angular_velocity"], data.qvel[3:6], atol=1e-12)
