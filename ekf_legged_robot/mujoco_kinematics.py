"""Leg kinematics of the EKF with MuJoCo (the classic C API, one robot).

MuJoCo is used only for forward kinematics: the foot positions in the IMU frame and the foot angular velocities
relative to the body. The floating base is pinned at the world origin with identity orientation, so world-frame
quantities are base-frame ones. No physics is stepped.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

from .types import N_CONTACTS


def model_id(model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str) -> int:
    """Id of a named MuJoCo object; raises instead of returning -1 for unknown names."""
    obj_id = mujoco.mj_name2id(model, obj_type, name)
    if obj_id < 0:
        raise ValueError(f"Could not find {obj_type.name} named {name!r} in the MuJoCo model")
    return int(obj_id)


def free_joint_id(model: mujoco.MjModel) -> int:
    """The free joint of the floating base (exactly one is expected)."""
    free_joints = [joint for joint in range(model.njnt) if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE]
    if len(free_joints) != 1:
        raise ValueError(f"Expected one floating base (free joint), found {len(free_joints)}")
    return free_joints[0]


def foot_sphere_radius(model: mujoco.MjModel, foot_body_ids: Sequence[int]) -> float:
    """Radius of the collision sphere centred on every foot body origin, or 0.0 if the feet have none.

    The EKF measures the foot body origin. When it is the centre of a spherical foot, the sphere rolls on the ground
    during stance and its centre moves, which ``ekf_math.propagate`` compensates for.
    """
    radii = []
    for body_id in foot_body_ids:
        spheres = [
            geom
            for geom in range(model.ngeom)
            if model.geom_bodyid[geom] == body_id
            and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_SPHERE
            and (model.geom_contype[geom] or model.geom_conaffinity[geom])
        ]
        if not spheres:
            return 0.0
        if np.linalg.norm(model.geom_pos[spheres[0]]) > 1e-9:
            raise ValueError("The foot collision sphere must be centred on the foot body origin, the measured point")
        radii.append(float(model.geom_size[spheres[0], 0]))
    if max(radii) - min(radii) > 1e-9:
        raise ValueError(f"The feet have different radii: {radii}")
    return radii[0]


class MujocoKinematics:
    """Forward kinematics of the legs of one robot, from its MuJoCo XML.

    ``joint_names`` fixes the order of the joint vectors given to the methods; ``foot_names`` are the foot bodies,
    in the order of the EKF foot slots (FL, FR, RL, RR).
    """

    def __init__(
        self,
        model_path: str | Path,
        joint_names: Sequence[str],
        foot_names: Sequence[str],
        *,
        imu_site_name: str = "imu",
        base_body_name: str = "base",
    ) -> None:
        if len(foot_names) != N_CONTACTS:
            raise ValueError(f"Expected {N_CONTACTS} foot names, got {len(foot_names)}")
        self.model = mujoco.MjModel.from_xml_path(str(Path(model_path).expanduser().resolve()))
        self.data = mujoco.MjData(self.model)
        model = self.model

        joint_ids = [model_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
        self.joint_qpos = np.array([model.jnt_qposadr[joint] for joint in joint_ids])
        self.joint_dofs = np.array([model.jnt_dofadr[joint] for joint in joint_ids])
        self.foot_body_ids = np.array([model_id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in foot_names])
        self.foot_radius = foot_sphere_radius(model, self.foot_body_ids)
        self.imu_site_id = model_id(model, mujoco.mjtObj.mjOBJ_SITE, imu_site_name)
        self.base_body_id = model_id(model, mujoco.mjtObj.mjOBJ_BODY, base_body_name)
        if model.site_bodyid[self.imu_site_id] != self.base_body_id:
            raise ValueError(f"The IMU site {imu_site_name!r} must be on the base body {base_body_name!r}")
        # Pose of the IMU site in the base frame.
        self.imu_position_base = np.array(model.site_pos[self.imu_site_id], dtype=np.float64)
        self.imu_quat_base_wxyz = np.array(model.site_quat[self.imu_site_id], dtype=np.float64)

        # Floating base at the origin with identity orientation, for good.
        base_qpos = model.jnt_qposadr[free_joint_id(model)]
        self.data.qpos[base_qpos : base_qpos + 7] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
        self._jacr = np.zeros((3, model.nv))

    def _forward(self, joint_positions: np.ndarray) -> None:
        self.data.qpos[self.joint_qpos] = joint_positions
        mujoco.mj_kinematics(self.model, self.data)

    def _imu_frame(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.site_xpos[self.imu_site_id], self.data.site_xmat[self.imu_site_id].reshape(3, 3)

    def foot_positions(self, joint_positions: np.ndarray) -> np.ndarray:
        """Positions ``(4, 3)`` of the feet in the IMU frame."""
        self._forward(joint_positions)
        imu_position, imu_rotation = self._imu_frame()
        return (self.data.xpos[self.foot_body_ids] - imu_position) @ imu_rotation

    def foot_positions_and_angular_velocities(
        self, joint_positions: np.ndarray, joint_velocities: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Positions ``(4, 3)`` of the feet in the IMU frame, and their angular velocities ``(4, 3)`` relative to the
        body due to the joint velocities, in the IMU frame. The foot angular velocity in the world is this plus the
        base angular velocity (the gyro)."""
        self._forward(joint_positions)
        mujoco.mj_comPos(self.model, self.data)  # the Jacobians need the com-based motion dofs
        imu_position, imu_rotation = self._imu_frame()
        positions = (self.data.xpos[self.foot_body_ids] - imu_position) @ imu_rotation
        angular_velocities = np.zeros((N_CONTACTS, 3))
        for foot, body_id in enumerate(self.foot_body_ids):
            mujoco.mj_jacBody(self.model, self.data, None, self._jacr, int(body_id))
            angular_velocities[foot] = self._jacr[:, self.joint_dofs] @ joint_velocities
        return positions, angular_velocities @ imu_rotation
