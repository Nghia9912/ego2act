"""Orthogonality and handedness invariants for Stage 3 SO(3) frames."""

from __future__ import annotations

import numpy as np

from ego2act.stages.s3_retargeting import compute_ee_pose


def _random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    vector = rng.normal(size=3)
    return vector / np.linalg.norm(vector)


def _random_proper_rotation(rng: np.random.Generator) -> np.ndarray:
    matrix, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(matrix) < 0.0:
        matrix[:, 0] *= -1.0
    return matrix


def _assert_so3(rotation: np.ndarray) -> None:
    np.testing.assert_allclose(
        rotation.T @ rotation,
        np.eye(3),
        atol=1e-6,
        rtol=1e-6,
    )
    np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-6, rtol=1e-6)


def test_random_so3_rotations_are_orthonormal_with_positive_determinant() -> None:
    rng = np.random.default_rng(38)

    for _ in range(1_000):
        _assert_so3(_random_proper_rotation(rng))


def test_random_gram_schmidt_gripper_frames_are_so3() -> None:
    rng = np.random.default_rng(38)

    for _ in range(1_000):
        y_axis = _random_unit_vector(rng)
        forward_axis = _random_unit_vector(rng)
        forward_axis -= np.dot(forward_axis, y_axis) * y_axis
        if np.linalg.norm(forward_axis) <= 1e-6:
            continue
        forward_axis /= np.linalg.norm(forward_axis)

        joints = np.zeros((21, 3), dtype=np.float64)
        joints[0] = np.zeros(3)
        joints[4] = y_axis
        joints[8] = -y_axis
        joints[5] = 0.5 * forward_axis
        joints[9] = 1.5 * forward_axis

        transform = compute_ee_pose(joints)
        _assert_so3(transform[:3, :3])
        np.testing.assert_allclose(transform[:3, 3], np.zeros(3), atol=1e-12)
