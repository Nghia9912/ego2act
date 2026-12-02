"""Unit tests for RGB-D point-cloud projection."""

from __future__ import annotations

import numpy as np
import pytest

from ego2act.visualizer import rgbd
from ego2act.visualizer.rgbd import backproject_rgbd, log_rgbd_point_cloud


def test_backproject_rgbd_downsamples_and_skips_invalid_depth() -> None:
    rgb = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    depth = np.ones((4, 4), dtype=np.float32)
    depth[0, 0] = 0.0
    intrinsics = np.array([[2.0, 0.0, 1.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]])

    points, colors = backproject_rgbd(rgb, depth, intrinsics, stride=2)

    assert points.shape == (3, 3)
    assert colors.shape == (3, 3)
    np.testing.assert_allclose(points[0], [0.5, -0.5, 1.0])
    np.testing.assert_array_equal(colors[0], rgb[0, 2])


def test_log_rgbd_point_cloud_emits_projected_points(monkeypatch: pytest.MonkeyPatch) -> None:
    logged: dict[str, str | int | np.ndarray] = {}

    def fake_points3d(
        *, positions: np.ndarray, colors: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return positions, colors

    def fake_log(entity_path: str, points: tuple[np.ndarray, np.ndarray]) -> None:
        logged["entity_path"] = entity_path
        logged["point_count"] = len(points[0])
        logged["positions"] = points[0]

    monkeypatch.setattr(rgbd.rr, "Points3D", fake_points3d)
    monkeypatch.setattr(rgbd.rr, "log", fake_log)

    count = log_rgbd_point_cloud(
        np.zeros((4, 4, 3), dtype=np.uint8),
        np.ones((4, 4), dtype=np.float32),
        np.eye(3),
        stride=2,
    )

    assert count == 4
    assert logged["entity_path"] == "camera/point_cloud"
    assert logged["point_count"] == count
    np.testing.assert_array_equal(
        logged["positions"],
        np.array([[0.0, 0.0, -1.0], [2.0, 0.0, -1.0], [0.0, -2.0, -1.0], [2, -2, -1]]),
    )


@pytest.mark.parametrize("stride", [0, -1, 1.5, True])
def test_backproject_rgbd_rejects_invalid_stride(stride: int) -> None:
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    depth = np.ones((2, 2), dtype=np.float32)

    with pytest.raises(ValueError, match="stride"):
        backproject_rgbd(rgb, depth, np.eye(3), stride=stride)
