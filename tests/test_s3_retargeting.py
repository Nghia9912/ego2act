"""Tests for Stage 3 ego-motion compensation."""

from __future__ import annotations

import numpy as np
import pytest

from ego2act.stages.s3_retargeting import align_metric_depth_for_wrist, compensate_ego_motion


def test_stationary_world_hand_is_invariant_to_camera_motion() -> None:
    joints_world = np.zeros((21, 3), dtype=np.float64)
    joints_world[:, 0] = np.linspace(-0.05, 0.05, 21)
    joints_world[:, 1] = np.linspace(0.0, 0.12, 21)
    joints_world[:, 2] = 0.5

    transforms = []
    joints_camera = []
    for offset in (0.0, 0.1, -0.07):
        angle = 0.15 * offset
        cos_angle = np.cos(angle)
        sin_angle = np.sin(angle)
        transform = np.array(
            [
                [cos_angle, 0.0, sin_angle, offset],
                [0.0, 1.0, 0.0, 0.02],
                [-sin_angle, 0.0, cos_angle, 0.1],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        camera_points = (joints_world - transform[:3, 3]) @ transform[:3, :3]
        transforms.append(transform)
        joints_camera.append(camera_points)

    compensated = compensate_ego_motion(
        np.asarray(joints_camera, dtype=np.float32),
        np.asarray(transforms, dtype=np.float32),
    )

    for frame_world in compensated:
        np.testing.assert_allclose(frame_world, joints_world, atol=2e-6)


def test_single_frame_compensation_matches_homogeneous_multiplication() -> None:
    transform = np.array(
        [
            [0.0, -1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 2.0],
            [0.0, 0.0, 1.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    joints_camera = np.arange(63, dtype=np.float64).reshape(21, 3)

    compensated = compensate_ego_motion(joints_camera, transform)
    homogeneous = np.column_stack((joints_camera, np.ones(21)))
    expected = (transform @ homogeneous.T).T[:, :3]

    np.testing.assert_allclose(compensated, expected)


@pytest.mark.parametrize(
    ("joints", "transforms", "message"),
    [
        (np.zeros((20, 3)), np.eye(4), "joints shape"),
        (np.zeros((21, 3)), np.eye(3), "camera pose shape"),
        (np.zeros((2, 21, 3)), np.eye(4), "camera poses shape"),
        (
            np.zeros((21, 3)),
            np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 2.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            ),
            "proper orthonormal",
        ),
        (np.array([[0.0, np.nan, 0.0]] * 21), np.eye(4), "finite"),
    ],
)
def test_compensate_ego_motion_rejects_invalid_input(
    joints: np.ndarray,
    transforms: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        compensate_ego_motion(joints, transforms)


def test_align_metric_depth_uses_median_and_shifts_all_joints() -> None:
    joints = np.zeros((21, 3), dtype=np.float64)
    joints[:, 2] = 1.0
    joints[0, 2] = 1.2
    depth = np.ones((5, 5), dtype=np.float32)
    depth[:, :] = 2.0
    depth[1, 1] = 20.0

    aligned = align_metric_depth_for_wrist(
        joints,
        wrist_uv=(2.0, 2.0),
        depth_metric_m=depth,
        patch_radius_px=1,
    )

    assert aligned.dtype == np.float64
    assert aligned[0, 2] == pytest.approx(2.0)
    np.testing.assert_allclose(aligned[1:, 2], 1.8)


@pytest.mark.parametrize(
    ("depth", "wrist_uv", "patch_radius", "message"),
    [
        (np.ones((3, 3)), (3.0, 1.0), 1, "outside"),
        (np.zeros((3, 3)), (1.0, 1.0), 1, "no positive"),
        (np.ones((3, 3)), (float("nan"), 1.0), 1, "finite"),
        (np.ones((3, 3)), (1.0, 1.0), -1, "patch_radius_px"),
    ],
)
def test_align_metric_depth_rejects_invalid_input(
    depth: np.ndarray,
    wrist_uv: tuple[float, float],
    patch_radius: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        align_metric_depth_for_wrist(
            np.zeros((21, 3)),
            wrist_uv,
            depth,
            patch_radius_px=patch_radius,
        )
