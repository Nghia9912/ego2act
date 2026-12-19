"""Tests for Stage 3 ego-motion compensation."""

from __future__ import annotations

import numpy as np
import pytest

from ego2act.stages.s3_retargeting import (
    CoordinateStabilizationStage,
    align_metric_depth_for_wrist,
    compensate_ego_motion,
    compute_ee_pose,
    compute_gripper_openness,
    compute_relative_se3_actions,
    compute_tcp_midpoint,
)


def test_stationary_world_hand_is_invariant_to_camera_motion() -> None:
    joints_world = np.zeros((21, 3), dtype=np.float64)
    joints_world[:, 0] = np.linspace(-0.05, 0.05, 21)
    joints_world[:, 1] = np.linspace(0.0, 0.12, 21)
    joints_world[:, 2] = 0.5

    transforms = []
    joints_camera = []
    for offset, angle in zip(
        (0.0, 0.1, -0.07),
        (0.0, np.pi / 2.0, np.pi - 0.01),
        strict=True,
    ):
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
        assert np.max(np.abs(frame_world - joints_world)) < 1e-5


def test_batched_ego_motion_matches_per_frame_se3_reference() -> None:
    rng = np.random.default_rng(41)
    num_frames = 256
    joints_camera = rng.normal(size=(num_frames, 21, 3)).astype(np.float32)
    transforms = np.repeat(np.eye(4)[np.newaxis, ...], num_frames, axis=0)
    for frame_index in range(num_frames):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = rng.uniform(-np.pi, np.pi)
        x, y, z = axis
        skew = np.array(
            [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
            dtype=np.float64,
        )
        transforms[frame_index, :3, :3] = (
            np.eye(3)
            + np.sin(angle) * skew
            + (1.0 - np.cos(angle)) * (skew @ skew)
        )
        transforms[frame_index, :3, 3] = rng.normal(size=3)

    actual = compensate_ego_motion(joints_camera, transforms)
    expected = np.stack(
        [
            joints_camera[index] @ transforms[index, :3, :3].T
            + transforms[index, :3, 3]
            for index in range(num_frames)
        ]
    )

    assert actual.shape == (num_frames, 21, 3)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_batched_ego_motion_preserves_empty_episode_shape() -> None:
    compensated = compensate_ego_motion(
        np.empty((0, 21, 3), dtype=np.float32),
        np.empty((0, 4, 4), dtype=np.float32),
    )

    assert compensated.shape == (0, 21, 3)
    assert compensated.dtype == np.float64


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
    depth[1, 2] = 1000.0
    depth[2, 1] = 0.01
    depth[2, 2] = 0.0

    aligned = align_metric_depth_for_wrist(
        joints,
        wrist_uv=(2.0, 2.0),
        depth_metric_m=depth,
        patch_radius_px=2,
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


def test_compute_tcp_midpoint_uses_thumb_and_index_tips() -> None:
    joints = np.zeros((21, 3), dtype=np.float32)
    joints[4] = [0.2, 0.4, 0.6]
    joints[8] = [0.6, 0.8, 1.0]

    tcp = compute_tcp_midpoint(joints)

    np.testing.assert_allclose(tcp, [0.4, 0.6, 0.8], atol=1e-7)
    assert tcp.dtype == np.float64


def test_compute_tcp_midpoint_accepts_visible_tip_mask() -> None:
    joints = np.zeros((21, 3), dtype=np.float64)
    joints[4] = [1.0, 0.0, 0.0]
    joints[8] = [0.0, 1.0, 0.0]
    visibility = np.ones(21, dtype=np.bool_)

    tcp = compute_tcp_midpoint(joints, visible_joints=visibility)

    np.testing.assert_array_equal(tcp, [0.5, 0.5, 0.0])


@pytest.mark.parametrize(
    ("visibility", "message"),
    [
        (np.zeros(21, dtype=np.bool_), "occluded thumb tip and index tip"),
        (
            np.array([True] * 8 + [False] + [True] * 12, dtype=np.bool_),
            "occluded index tip",
        ),
        (
            np.array([True] * 4 + [False] + [True] * 16, dtype=np.bool_),
            "occluded thumb tip",
        ),
        (np.ones(20, dtype=np.bool_), "visible_joints shape"),
        (np.ones(21, dtype=np.int64), "boolean array"),
    ],
)
def test_compute_tcp_midpoint_rejects_occluded_or_invalid_visibility(
    visibility: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        compute_tcp_midpoint(np.zeros((21, 3)), visible_joints=visibility)


@pytest.mark.parametrize(
    ("joints", "message"),
    [
        (np.zeros((20, 3)), "joints shape"),
        (np.full((21, 3), np.nan), "finite"),
    ],
)
def test_compute_tcp_midpoint_rejects_invalid_joints(
    joints: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        compute_tcp_midpoint(joints)


def test_compute_ee_pose_builds_orthonormal_right_handed_frame() -> None:
    joints = np.zeros((21, 3), dtype=np.float64)
    joints[0] = [0.0, 0.0, 0.0]
    joints[4] = [0.04, 0.02, 0.0]
    joints[5] = [-0.03, 0.02, 0.0]
    joints[8] = [-0.04, 0.02, 0.0]
    joints[9] = [-0.01, 0.04, 0.0]

    transform = compute_ee_pose(joints)
    rotation = transform[:3, :3]

    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(transform[:3, 3], (joints[4] + joints[8]) / 2.0)
    np.testing.assert_array_equal(transform[3], [0.0, 0.0, 0.0, 1.0])


@pytest.mark.parametrize(
    ("joints", "message"),
    [
        (np.zeros((20, 3)), "joints shape"),
        (np.full((21, 3), np.nan), "finite"),
        (
            np.zeros((21, 3)),
            "hand axes are degenerate",
        ),
    ],
)
def test_compute_ee_pose_rejects_invalid_or_degenerate_joints(
    joints: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        compute_ee_pose(joints)


def test_compute_ee_pose_uses_previous_rotation_for_degenerate_axes() -> None:
    joints = np.zeros((21, 3), dtype=np.float64)
    joints[4] = [0.02, 0.0, 0.0]
    joints[8] = [-0.02, 0.0, 0.0]
    joints[0] = [0.0, 0.0, 0.0]
    joints[5] = [0.1, 0.0, 0.0]
    joints[9] = [0.2, 0.0, 0.0]
    previous_rotation = np.array(
        [
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    transform = compute_ee_pose(joints, previous_rotation=previous_rotation)

    np.testing.assert_array_equal(transform[:3, :3], previous_rotation)
    np.testing.assert_allclose(transform[:3, 3], (joints[4] + joints[8]) / 2.0)


@pytest.mark.parametrize(
    ("previous_rotation", "message"),
    [
        (np.eye(4), "previous_rotation shape"),
        (np.full((3, 3), np.nan), "finite"),
        (np.zeros((3, 3)), "proper orthonormal"),
    ],
)
def test_compute_ee_pose_rejects_invalid_previous_rotation(
    previous_rotation: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        compute_ee_pose(np.zeros((21, 3)), previous_rotation=previous_rotation)


@pytest.mark.parametrize(
    ("distance", "expected"),
    [
        (0.0, 0.0),
        (0.015, 0.0),
        (0.05, 0.5),
        (0.085, 1.0),
        (0.2, 1.0),
    ],
)
def test_compute_gripper_openness_normalizes_and_clips_aperture(
    distance: float,
    expected: float,
) -> None:
    joints = np.zeros((21, 3), dtype=np.float64)
    joints[4] = [distance / 2.0, 0.0, 0.0]
    joints[8] = [-distance / 2.0, 0.0, 0.0]

    openness = compute_gripper_openness(joints)

    assert openness == pytest.approx(expected)
    assert 0.0 <= openness <= 1.0


def test_compute_gripper_openness_contact_fusion_closes_gripper() -> None:
    joints = np.zeros((21, 3), dtype=np.float64)
    joints[4] = [0.04, 0.0, 0.0]
    joints[8] = [-0.04, 0.0, 0.0]

    assert compute_gripper_openness(joints) == pytest.approx((0.08 - 0.015) / 0.07)
    assert compute_gripper_openness(joints, contact_detected=True) == 0.0


@pytest.mark.parametrize(
    ("min_aperture_m", "max_aperture_m", "message"),
    [
        (-0.01, 0.085, "min_aperture_m"),
        (0.1, 0.1, "max_aperture_m"),
        (0.015, float("inf"), "max_aperture_m"),
    ],
)
def test_compute_gripper_openness_rejects_invalid_options(
    min_aperture_m: float,
    max_aperture_m: float,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        compute_gripper_openness(
            np.zeros((21, 3)),
            min_aperture_m=min_aperture_m,
            max_aperture_m=max_aperture_m,
        )


def test_compute_relative_se3_actions_returns_body_frame_twists() -> None:
    angle = np.pi / 2.0
    current = np.eye(4)
    current[:3, :3] = [
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ]
    current[:3, 3] = [1.0, -2.0, 0.5]
    next_pose = current.copy()
    next_pose[:3, 3] += current[:3, :3] @ np.array([0.1, 0.0, 0.0])

    actions = compute_relative_se3_actions(np.stack([current, next_pose]))

    assert actions.shape == (1, 6)
    np.testing.assert_allclose(actions[0], [0.1, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-12)
    assert actions.dtype == np.float64


def test_compute_relative_se3_actions_uses_se3_log_translation_component() -> None:
    angle = np.pi / 2.0
    relative = np.eye(4)
    relative[:3, :3] = [
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ]
    relative[:3, 3] = [0.2, 0.1, 0.3]
    expected_coefficient = 1.0 / (angle * angle) - 1.0 / (2.0 * angle)
    expected_scale = 1.0 - expected_coefficient * angle * angle
    expected_translation_twist = [
        expected_scale * 0.2 + 0.1 * angle / 2.0,
        expected_scale * 0.1 - 0.2 * angle / 2.0,
        0.3,
    ]

    action = compute_relative_se3_actions(np.stack([np.eye(4), relative]))[0]

    np.testing.assert_allclose(
        action,
        [*expected_translation_twist, 0.0, 0.0, angle],
        atol=1e-12,
    )


def test_compute_relative_se3_actions_handles_single_pose_and_near_pi_rotation() -> None:
    empty_actions = compute_relative_se3_actions(np.eye(4)[np.newaxis, ...])
    assert empty_actions.shape == (0, 6)

    near_pi = np.eye(4)
    near_pi[:3, :3] = [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ]
    actions = compute_relative_se3_actions(np.stack([np.eye(4), near_pi]))
    np.testing.assert_allclose(np.linalg.norm(actions[0, 3:]), np.pi, atol=1e-12)


@pytest.mark.parametrize(
    ("transforms", "message"),
    [
        (np.empty((0, 4, 4)), "at least one pose"),
        (np.eye(4), "shape"),
        (np.stack([np.eye(4), np.full((4, 4), np.nan)]), "finite"),
        (
            np.stack([np.eye(4), np.diag([1.0, 1.0, 2.0, 1.0])]),
            "proper orthonormal",
        ),
    ],
)
def test_compute_relative_se3_actions_rejects_invalid_transforms(
    transforms: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        compute_relative_se3_actions(transforms)


def _make_retargetable_hand_pose() -> np.ndarray:
    joints = np.zeros((21, 3), dtype=np.float64)
    joints[0] = [0.0, 0.0, 0.0]
    joints[4] = [0.04, 0.02, 0.0]
    joints[5] = [-0.03, 0.02, 0.0]
    joints[8] = [-0.04, 0.02, 0.0]
    joints[9] = [-0.01, 0.04, 0.0]
    return joints


def test_coordinate_stabilization_stage_runs_pipeline_contract() -> None:
    joints_first = _make_retargetable_hand_pose()
    joints_second = joints_first + np.array([0.1, 0.0, 0.0])
    transforms_world_cam = np.repeat(np.eye(4)[np.newaxis, ...], 2, axis=0)
    transforms_world_cam[1, 0, 3] = 0.2
    joints_cam = np.stack([joints_first, joints_second])
    joints_cam[1, :, 0] -= 0.2
    contacts = np.array([False, True], dtype=np.bool_)
    visibility = np.ones((2, 21), dtype=np.bool_)

    stage = CoordinateStabilizationStage()
    stage.load_model()
    outputs = stage.run(
        {
            "joints_3d_cam": joints_cam,
            "transform_world_cam": transforms_world_cam,
            "visible_joints": visibility,
            "contact_detected": contacts,
        }
    )
    stage.unload()

    assert stage.name == "s3_coordinate_stabilization"
    np.testing.assert_allclose(outputs["joints_3d_world"], np.stack([joints_first, joints_second]))
    np.testing.assert_allclose(
        outputs["positions_m"],
        [[0.0, 0.02, 0.0], [0.1, 0.02, 0.0]],
        atol=1e-12,
    )
    np.testing.assert_allclose(outputs["gripper_openness"], [(0.08 - 0.015) / 0.07, 0.0])
    assert outputs["orientations_xyzw"].shape == (2, 4)
    assert outputs["actions_se3"].shape == (1, 6)
    assert np.dot(outputs["orientations_xyzw"][0], outputs["orientations_xyzw"][1]) >= 0.0


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        ({}, "joints_3d_cam"),
        (
            {
                "joints_3d_cam": np.zeros((21, 3)),
                "transform_world_cam": np.eye(4),
            },
            "joints_3d_cam shape",
        ),
        (
            {
                "joints_3d_cam": np.empty((0, 21, 3)),
                "transform_world_cam": np.empty((0, 4, 4)),
            },
            "at least one hand frame",
        ),
        (
            {
                "joints_3d_cam": np.zeros((1, 21, 3)),
                "transform_world_cam": np.eye(4)[np.newaxis, ...],
                "contact_detected": np.array([0]),
            },
            "contact_detected must be a boolean array",
        ),
    ],
)
def test_coordinate_stabilization_stage_rejects_invalid_inputs(
    inputs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        CoordinateStabilizationStage().run(inputs)


def test_coordinate_stabilization_stage_rejects_occluded_fingertip() -> None:
    visibility = np.ones((1, 21), dtype=np.bool_)
    visibility[0, 4] = False

    with pytest.raises(ValueError, match="frame 0.*occluded"):
        CoordinateStabilizationStage().run(
            {
                "joints_3d_cam": _make_retargetable_hand_pose()[np.newaxis, ...],
                "transform_world_cam": np.eye(4)[np.newaxis, ...],
                "visible_joints": visibility,
            }
        )
