"""Integration tests for the bundled Franka Emika Panda MJCF model."""

from __future__ import annotations

from pathlib import Path

import mujoco


def test_panda_scene_compiles_with_expected_robot_joints() -> None:
    scene_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "robot_embodiments"
        / "franka_emika_panda"
        / "scene.xml"
    )

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    joint_names = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        for joint_id in range(model.njnt)
    }

    assert model.njnt == 9
    assert model.nu == 8
    assert {
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
        "joint7",
        "finger_joint1",
        "finger_joint2",
    } <= joint_names
    assert model.nkey == 1
