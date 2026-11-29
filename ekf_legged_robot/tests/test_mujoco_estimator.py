"""Closed-loop checks on the simulated Go2: the EKF with the momentum observer, against the ground truth."""

from __future__ import annotations

import mujoco
import numpy as np

from ekf_legged_robot.ekf_estimator import DEFAULT_MODEL_PATH
from ekf_legged_robot.mujoco_estimator import MujocoStateEstimator

SCENE_PATH = DEFAULT_MODEL_PATH.parent / "scene_flat.xml"


def _simulate(trot: bool, push: bool, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """PD on the home pose, optionally trotting in place and pushed. Returns the base velocity errors after 1 s and
    the final base position error."""
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    # Stiffer contacts than the default: the hard impacts of this PD trot sink the default soft feet by about 8 mm
    # and lift them back during the stance, which a filter with still feet in stance reads as a vertical drift.
    model.geom_solref[:] = (0.004, 1.0)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home"))
    mujoco.mj_forward(model, data)
    home = data.qpos[7:19].copy()
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    estimator = MujocoStateEstimator(model, data, DEFAULT_MODEL_PATH, rate_hz=1.0 / model.opt.timestep, print_interval=None)

    errors = []
    while data.time < duration:
        target = home.copy()
        if trot and data.time > 1.0:
            # Lift the diagonal pairs FL-RR and FR-RL in turn.
            wave = np.sin(2.0 * np.pi * data.time / 0.4)
            for leg, lift in ((0, wave), (3, wave), (1, -wave), (2, -wave)):
                target[3 * leg + 1 : 3 * leg + 3] += 0.5 * max(0.0, lift) * np.array((1.0, -2.0))
        data.ctrl[:12] = 60.0 * (target - data.qpos[7:19]) - 3.0 * data.qvel[6:18]
        data.xfrc_applied[base_id, :3] = 0.0
        if push and data.time > 1.0 and data.time % 1.0 < 0.1:
            data.xfrc_applied[base_id, :2] = 40.0 * np.array((np.cos(data.time), np.sin(data.time)))
        mujoco.mj_step(model, data)
        estimator.update()
        if data.time > 1.0:
            errors.append(estimator.base_state()["linear_velocity"] - data.qvel[0:3])
    return np.array(errors), estimator.base_state()["position"] - data.qpos[0:3]


def test_pushed_standing_robot() -> None:
    errors, position_error = _simulate(trot=False, push=True, duration=4.0)
    assert np.sqrt(np.mean(errors**2, axis=0)).max() < 0.02
    assert np.abs(position_error).max() < 0.02


def test_trotting_in_place() -> None:
    # The contacts of the momentum observer lag the true ones by a few ms, which biases the velocity a little.
    errors, position_error = _simulate(trot=True, push=True, duration=4.0)
    assert np.sqrt(np.mean(errors**2, axis=0)).max() < 0.03
    assert np.abs(np.mean(errors, axis=0)).max() < 0.025
    assert np.abs(position_error).max() < 0.08
