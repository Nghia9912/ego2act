"""Tests for SE(3) transform construction, inversion, and composition."""

from __future__ import annotations

import numpy as np
import pytest

from ego2act.core.se3 import compose_transforms, invert_transform, make_transform


def test_make_transform_builds_homogeneous_matrix() -> None:
    rotation = np.eye(3)
    translation = np.array([1.0, -2.0, 3.0])

    transform = make_transform(rotation, translation)

    np.testing.assert_array_equal(transform[:3, :3], rotation)
    np.testing.assert_array_equal(transform[:3, 3], translation)
    np.testing.assert_array_equal(transform[3], [0.0, 0.0, 0.0, 1.0])
    assert transform.dtype == np.float64


def test_inverse_uses_rigid_transform_inverse_and_round_trips() -> None:
    angle = np.pi / 3
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    transform = make_transform(rotation, np.array([0.3, -0.2, 1.1]))

    inverse = invert_transform(transform)

    np.testing.assert_allclose(inverse[:3, :3], rotation.T)
    np.testing.assert_allclose(inverse[:3, 3], -rotation.T @ transform[:3, 3])
    np.testing.assert_allclose(transform @ inverse, np.eye(4), atol=1e-12)
    np.testing.assert_allclose(inverse @ transform, np.eye(4), atol=1e-12)


def test_compose_transforms_matches_matrix_product() -> None:
    first = make_transform(np.eye(3), np.array([1.0, 0.0, 0.0]))
    second = make_transform(np.eye(3), np.array([0.0, 2.0, 0.0]))
    third = make_transform(np.eye(3), np.array([0.0, 0.0, 3.0]))

    composed = compose_transforms(first, second, third)

    np.testing.assert_allclose(composed, first @ second @ third)
    np.testing.assert_array_equal(composed[:3, 3], [1.0, 2.0, 3.0])


@pytest.mark.parametrize(
    ("rotation", "translation", "message"),
    [
        (np.eye(4), np.zeros(3), "rotation shape"),
        (np.eye(3), np.zeros((3, 1)), "translation shape"),
        (np.diag([1.0, 1.0, -1.0]), np.zeros(3), "proper orthonormal"),
        (np.full((3, 3), np.nan), np.zeros(3), "finite"),
        (np.eye(3), np.array([0.0, np.inf, 0.0]), "finite"),
    ],
)
def test_make_transform_rejects_invalid_inputs(
    rotation: np.ndarray,
    translation: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        make_transform(rotation, translation)


@pytest.mark.parametrize(
    "transform",
    [
        np.eye(3),
        np.full((4, 4), np.nan),
        np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 2.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
        np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0, 1.0],
            ]
        ),
    ],
)
def test_invert_transform_rejects_invalid_inputs(transform: np.ndarray) -> None:
    with pytest.raises(ValueError):
        invert_transform(transform)


def test_compose_transforms_requires_at_least_one_transform() -> None:
    with pytest.raises(ValueError, match="At least one"):
        compose_transforms()


def test_compose_transforms_validates_each_input() -> None:
    with pytest.raises(ValueError, match="proper orthonormal"):
        compose_transforms(np.eye(4), np.diag([1.0, 1.0, -1.0, 1.0]))
