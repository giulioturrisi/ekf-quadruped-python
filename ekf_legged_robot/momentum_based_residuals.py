"""Foot contacts from momentum-based residuals: the generalized momentum observer of De Luca (MuJoCo, one robot).

The floating-base dynamics with external forces F_i on the feet are

    M(q) v' + h(q, v) = S^T tau + tau_f(v) + sum_i J_i(q)^T F_i,

with h = C(q, v) v + g(q) the bias forces and tau_f the joint damping and Coulomb friction of the model. Since
M' = C + C^T, the generalized momentum p = M v evolves as p' = S^T tau + tau_f + C^T v - g + tau_ext, and the residual

    r(t) = K_O (p(t) - p(0) - integral(S^T tau + tau_f + C^T v - g + r) dt)

follows r' = K_O (tau_ext - r): a first-order low pass of the external generalized force that needs no acceleration
measurement (De Luca and Mattone, "Sensorless robot collision detection and hybrid force/motion control", ICRA 2005).
The three joint rows of a leg only see the force on its own foot, F_i = J_i,leg^-T r_leg, and a leg is in stance when
the ground pushes its foot up by more than a threshold.

``MomentumBasedResiduals`` gives the foot contacts of the EKF in place of the foot force sensors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

from .mujoco_kinematics import foot_sphere_radius, free_joint_id, model_id
from .types import DEFAULT_FOOT_BODY_NAMES, DEFAULT_JOINT_NAMES


def _leg_dofs(model: mujoco.MjModel, body_id: int) -> list[int]:
    """Joint dofs between the floating base and a body, from the base outwards."""
    dofs = []
    while body_id > 0:
        for dof in range(model.body_dofadr[body_id], model.body_dofadr[body_id] + model.body_dofnum[body_id]):
            if model.jnt_type[model.dof_jntid[dof]] != mujoco.mjtJoint.mjJNT_FREE:
                dofs.append(dof)
        body_id = model.body_parentid[body_id]
    return sorted(dofs)


def _full_mass_matrix(model: mujoco.MjModel, data: mujoco.MjData, out: np.ndarray) -> np.ndarray:
    """Dense mass matrix (with the armature), for the mj_fullM signatures of the MuJoCo versions before and after 3.3."""
    try:
        mujoco.mj_fullM(model, data, out)
    except TypeError:
        mujoco.mj_fullM(model, out, data.qM)
    return out


class MomentumBasedResiduals:
    """Estimate the foot forces and contacts of one robot from the joint readings and the estimated base state.

    ``foot_forces``, ``contacts`` and ``residual`` hold the results of the last step.
    """

    def __init__(
        self,
        model_path: str | Path,
        joint_names: Sequence[str] = DEFAULT_JOINT_NAMES,
        foot_names: Sequence[str] = DEFAULT_FOOT_BODY_NAMES,
        *,
        gain: float = 100.0,
        contact_force_threshold: float = 20.0,
        friction_velocity_scale: float = 0.05,
    ) -> None:
        model = mujoco.MjModel.from_xml_path(str(Path(model_path).expanduser().resolve()))
        # Rigid-body dynamics only: no collisions and no constraints (the joint friction losses are modeled in step).
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
        self.model = model
        self.data = mujoco.MjData(model)

        free_joint = free_joint_id(model)
        self.base_qpos = int(model.jnt_qposadr[free_joint])
        self.base_dof = int(model.jnt_dofadr[free_joint])
        joint_ids = [model_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
        self.joint_qpos = np.array([model.jnt_qposadr[joint] for joint in joint_ids])
        self.joint_dofs = np.array([model.jnt_dofadr[joint] for joint in joint_ids])
        self.foot_body_ids = [model_id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in foot_names]
        self.foot_leg_dofs = [np.array(_leg_dofs(model, body_id)) for body_id in self.foot_body_ids]
        for name, dofs in zip(foot_names, self.foot_leg_dofs):
            if len(dofs) != 3:
                raise ValueError(f"The leg of {name!r} must have 3 joint dofs to invert its foot Jacobian, got {len(dofs)}")
        # The ground pushes on the bottom of the foot sphere.
        self.foot_radius = foot_sphere_radius(model, self.foot_body_ids)
        self.frictionloss = np.array(model.dof_frictionloss, dtype=np.float64)

        # Observer gain K_O [1/s], the bandwidth with which the residual follows the external forces.
        self.gain = float(gain)
        # Vertical foot force above which a leg is in stance [N].
        self.contact_force_threshold = float(contact_force_threshold)
        # Smoothing of the Coulomb friction of the model around zero joint velocity [rad/s].
        self.friction_velocity_scale = float(friction_velocity_scale)

        self._mass_matrix = np.zeros((model.nv, model.nv))
        self._jacp = np.zeros((3, model.nv))
        self.reset()

    def reset(self) -> None:
        """Restart the observer: the next step only initializes it, with no external force."""
        nv = self.model.nv
        self.initialized = False
        self.momentum = np.zeros(nv)
        self.mass_matrix = np.zeros((nv, nv))
        self.residual = np.zeros(nv)
        self.foot_forces = np.zeros((len(self.foot_body_ids), 3))
        self.contacts = np.zeros(len(self.foot_body_ids), dtype=bool)

    def step(
        self,
        joint_positions: np.ndarray,
        joint_velocities: np.ndarray,
        joint_torques: np.ndarray,
        base_quat_wxyz: np.ndarray,
        base_linear_velocity: np.ndarray,
        base_angular_velocity: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Update the residual and return the contact flags ``(4,)`` in foot order.

        The joint arrays follow ``joint_names``, ``joint_torques`` being the motor torques. The base state is that of
        the state estimator: the linear velocity of the base origin in the world frame and the angular velocity in the
        base frame. Its yaw does not matter. The foot forces are in a world frame with the estimated orientation.
        """
        model, data = self.model, self.data
        quat = np.asarray(base_quat_wxyz, dtype=np.float64)
        data.qpos[self.base_qpos : self.base_qpos + 3] = 0.0
        data.qpos[self.base_qpos + 3 : self.base_qpos + 7] = quat / np.linalg.norm(quat)
        data.qpos[self.joint_qpos] = joint_positions
        data.qvel[:] = 0.0
        data.qvel[self.base_dof : self.base_dof + 3] = base_linear_velocity
        data.qvel[self.base_dof + 3 : self.base_dof + 6] = base_angular_velocity
        data.qvel[self.joint_dofs] = joint_velocities
        qvel = data.qvel.copy()

        # Mass matrix (with the armature), bias forces h = C v + g (qfrc_bias) and joint damping (qfrc_passive).
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_fwdVelocity(model, data)
        mass_matrix = _full_mass_matrix(model, data, self._mass_matrix).copy()
        momentum = mass_matrix @ qvel

        dt = max(float(dt), 1e-6)
        generalized_torques = np.zeros(model.nv)
        generalized_torques[self.joint_dofs] = joint_torques
        friction = -self.frictionloss * np.tanh(qvel / self.friction_velocity_scale)
        if self.initialized:
            # C^T v - g = M' v - h, with M' from the mass matrices of the last two steps.
            mass_matrix_rate_velocity = (mass_matrix - self.mass_matrix) @ qvel / dt
            model_momentum_rate = (
                generalized_torques + data.qfrc_passive + friction + mass_matrix_rate_velocity - data.qfrc_bias
            )
            # External force that explains the momentum change of the step. The residual low-passes it with
            # r' = K_O (tau_ext - r), discretized exactly so that it stays stable for any dt.
            external_force = (momentum - self.momentum) / dt - model_momentum_rate
            self.residual = self.residual + (1.0 - np.exp(-self.gain * dt)) * (external_force - self.residual)

        for foot, (body_id, dofs) in enumerate(zip(self.foot_body_ids, self.foot_leg_dofs)):
            contact_point = data.xpos[body_id] - np.array((0.0, 0.0, self.foot_radius))
            mujoco.mj_jac(model, data, self._jacp, None, contact_point, body_id)
            # r_leg = J_leg^T F, with J_leg = jacp[:, dofs] (3 x 3).
            self.foot_forces[foot] = np.linalg.solve(self._jacp[:, dofs].T, self.residual[dofs])
        self.contacts = self.foot_forces[:, 2] > self.contact_force_threshold

        self.momentum = momentum
        self.mass_matrix = mass_matrix
        self.initialized = True
        return self.contacts.copy()
