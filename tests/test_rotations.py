"""Tests for SO(3), quaternion, and 6D rotation conversions."""

from __future__ import annotations

import numpy as np
import pytest

from ego2act.core.rotations import (
    quaternion_to_rotation_matrix,
    rotation_6d_to_rotation_matrix,
    rotation_matrix_to_quaternion,
    rotation_matrix_to_rotation_6d,
)


def _assert_rotation_matrix(rotation: np.ndarray) -> None:
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    "axis",
    [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 2.0, -3.0]) / np.sqrt(14.0),
    ],
)
@pytest.mark.parametrize("angle", [0.0, np.pi / 2.0, np.pi, 1.7 * np.pi])
def test_rotation_matrix_quaternion_round_trip(axis: np.ndarray, angle: float) -> None:
    half_angle = angle / 2.0
    quaternion = np.append(axis * np.sin(half_angle), np.cos(half_angle))
    expected = quaternion_to_rotation_matrix(quaternion)

    converted_quaternion = rotation_matrix_to_quaternion(expected)
    reconstructed = quaternion_to_rotation_matrix(converted_quaternion)

    assert converted_quaternion.shape == (4,)
    assert np.linalg.norm(converted_quaternion) == pytest.approx(1.0)
    assert converted_quaternion[3] >= 0.0
    np.testing.assert_allclose(reconstructed, expected, atol=1e-12)
    _assert_rotation_matrix(reconstructed)


@pytest.mark.parametrize("angle", [0.0, np.pi / 3.0, np.pi, 1.8 * np.pi])
def test_rotation_matrix_6d_round_trip(angle: float) -> None:
    axis = np.array([1.0, -2.0, 3.0]) / np.sqrt(14.0)
    half_angle = angle / 2.0
    rotation = quaternion_to_rotation_matrix(
        np.append(axis * np.sin(half_angle), np.cos(half_angle))
    )

    representation = rotation_matrix_to_rotation_6d(rotation)
    reconstructed = rotation_6d_to_rotation_matrix(representation)

    assert representation.shape == (6,)
    np.testing.assert_allclose(reconstructed, rotation, atol=1e-12)
    _assert_rotation_matrix(reconstructed)


def test_rotation_6d_gram_schmidt_orthogonalizes_axes() -> None:
    representation = np.array([2.0, 0.0, 0.0, 1.0, 3.0, 0.0])

    rotation = rotation_6d_to_rotation_matrix(representation)

    np.testing.assert_allclose(rotation, np.eye(3), atol=1e-12)


@pytest.mark.parametrize(
    "rotation",
    [
        np.eye(4),
        np.diag([1.0, 1.0, -1.0]),
        np.array([[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        np.full((3, 3), np.nan),
    ],
)
def test_rotation_matrix_to_representations_rejects_non_so3(rotation: np.ndarray) -> None:
    with pytest.raises(ValueError):
        rotation_matrix_to_quaternion(rotation)
    with pytest.raises(ValueError):
        rotation_matrix_to_rotation_6d(rotation)


@pytest.mark.parametrize(
    ("quaternion", "message"),
    [
        (np.zeros(3), "shape"),
        (np.zeros(4), "non-zero"),
        (np.array([0.0, np.nan, 0.0, 1.0]), "finite"),
    ],
)
def test_quaternion_to_rotation_rejects_invalid_values(
    quaternion: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        quaternion_to_rotation_matrix(quaternion)


def test_quaternion_to_rotation_normalizes_quaternion_magnitude() -> None:
    quaternion = np.array([0.0, 0.0, 2.0, 2.0])

    rotation = quaternion_to_rotation_matrix(quaternion)

    np.testing.assert_allclose(
        rotation,
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("representation", "message"),
    [
        (np.zeros(5), "shape"),
        (np.zeros(6), "First"),
        (np.array([1.0, 0.0, 0.0, 2.0, 0.0, 0.0]), "collinear"),
        (np.array([1.0, 0.0, 0.0, 0.0, np.inf, 0.0]), "finite"),
    ],
)
def test_rotation_6d_to_matrix_rejects_degenerate_values(
    representation: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        rotation_6d_to_rotation_matrix(representation)
