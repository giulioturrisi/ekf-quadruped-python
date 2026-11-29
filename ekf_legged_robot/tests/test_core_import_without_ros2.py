from __future__ import annotations

import subprocess
import sys


def test_package_import_needs_only_numpy_and_mujoco() -> None:
    # The estimator runs without ROS 2 (MuJoCo simulation, tests), and never needs JAX or PyTorch.
    code = (
        "import sys, ekf_legged_robot; "
        "sys.exit(int(any(name in sys.modules for name in ('rclpy', 'dls2_interface', 'unitree_go', 'jax', 'torch'))))"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
