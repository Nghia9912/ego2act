"""Tests for reusable Rerun lifecycle and 3D logging helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ego2act.visualizer import rerun as rerun_module
from ego2act.visualizer.rerun import MANO_HAND_BONES, RerunLogger


def test_mano_topology_contains_twenty_bones() -> None:
    assert len(MANO_HAND_BONES) == 20
    assert all(isinstance(bone, tuple) and len(bone) == 2 for bone in MANO_HAND_BONES)


def test_rerun_logger_lifecycle_and_hand_logging(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, object]] = []

    monkeypatch.setattr(
        rerun_module.rr, "init", lambda *args, **kwargs: calls.append(("init", kwargs))
    )
    monkeypatch.setattr(
        rerun_module.rr,
        "log",
        lambda entity_path, archetype, **kwargs: calls.append((entity_path, archetype)),
    )
    monkeypatch.setattr(
        rerun_module.rr, "set_time", lambda *args, **kwargs: calls.append(("time", kwargs))
    )
    monkeypatch.setattr(rerun_module.rr, "save", lambda path: calls.append(("save", path)))
    monkeypatch.setattr(rerun_module.rr, "disconnect", lambda: calls.append(("disconnect", None)))

    logger = RerunLogger(recording_path=tmp_path / "episode.rrd")
    logger.start()
    logger.set_frame(4)
    logger.log_hand(np.zeros((21, 3), dtype=np.float32))

    saved = logger.save()
    logger.close()

    assert saved == tmp_path / "episode.rrd"
    assert any(call[0] == "world/hand/joints" for call in calls)
    assert any(call[0] == "world/hand/skeleton" for call in calls)
    assert any(call[0] == "save" for call in calls)
    assert any(call[0] == "disconnect" for call in calls)


def test_rerun_logger_camera_frustum_and_end_effector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        rerun_module.rr,
        "log",
        lambda entity_path, archetype, **kwargs: calls.append((entity_path, archetype)),
    )

    logger = RerunLogger()
    transform = np.eye(4, dtype=np.float64)
    logger.log_camera_frustum(
        transform,
        np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]),
        image_width_px=640,
        image_height_px=480,
    )
    logger.log_end_effector(transform, gripper_openness=0.25)

    assert any(call[0] == "world/camera/frustum" for call in calls)
    assert any(call[0] == "world/end_effector/triad" for call in calls)
    assert any(call[0] == "world/end_effector/gripper_openness" for call in calls)


def test_rerun_logger_logs_panda_ik_links_and_tracking_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        rerun_module.rr,
        "log",
        lambda entity_path, archetype, **kwargs: calls.append((entity_path, archetype)),
    )

    from ego2act.stages.s4_kinematic_solver import initialize_headless_mink

    scene_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "robot_embodiments"
        / "franka_emika_panda"
        / "scene.xml"
    )
    runtime = initialize_headless_mink(scene_path)
    logger = RerunLogger()
    logger.log_panda_ik(runtime, runtime.data.qpos[:7].copy(), 0.004)

    assert any(call[0] == "world/panda/link7" for call in calls)
    assert any(call[0] == "world/panda/hand" for call in calls)
    assert any(call[0] == "world/panda/links" for call in calls)
    assert any(call[0] == "world/panda/tracking_error_mm" for call in calls)


@pytest.mark.parametrize(
    ("joints", "message"),
    [
        (np.zeros((20, 3)), "21 hand joints"),
        (np.full((21, 3), np.nan), "finite"),
    ],
)
def test_rerun_logger_rejects_invalid_hand(joints: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        RerunLogger().log_hand(joints)
