"""Tests for OpenCV RDF to Rerun RUB coordinate conversions."""

from __future__ import annotations

import numpy as np
import pytest

from ego2act.visualizer.coordinates import rdf_pose_to_rub, rdf_to_rub


def test_rdf_to_rub_flips_down_and_forward_axes() -> None:
    points = np.array([[1.0, 2.0, 3.0], [0.0, -1.0, 2.0]], dtype=np.float64)

    converted = rdf_to_rub(points)

    np.testing.assert_array_equal(converted, [[1.0, -2.0, -3.0], [0.0, 1.0, -2.0]])
    assert converted.dtype == np.float32


def test_rdf_pose_to_rub_preserves_identity_and_converts_translation() -> None:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = [1.0, 2.0, 3.0]

    converted = rdf_pose_to_rub(transform)

    np.testing.assert_allclose(converted[:3, :3], np.eye(3))
    np.testing.assert_array_equal(converted[:3, 3], [1.0, -2.0, -3.0])
    np.testing.assert_array_equal(converted[3], [0.0, 0.0, 0.0, 1.0])


def test_pose_and_point_conversion_preserve_transformed_position() -> None:
    angle = np.pi / 4
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = [
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ]
    transform[:3, 3] = [0.2, -0.1, 0.3]
    point = np.array([[0.4, 0.5, 0.6]])
    basis = np.diag([1.0, -1.0, -1.0])

    original_world = point @ transform[:3, :3].T + transform[:3, 3]
    converted_world = (
        rdf_to_rub(point) @ rdf_pose_to_rub(transform)[:3, :3].T + rdf_pose_to_rub(transform)[:3, 3]
    )

    np.testing.assert_allclose(converted_world, original_world @ basis.T, atol=1e-6)


@pytest.mark.parametrize(
    "points",
    [np.zeros((2, 2)), np.array([[0.0, np.nan, 1.0]])],
)
def test_rdf_to_rub_rejects_invalid_points(points: np.ndarray) -> None:
    with pytest.raises(ValueError):
        rdf_to_rub(points)


@pytest.mark.parametrize(
    "transform",
    [
        np.eye(3),
        np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        ),
        np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
        ),
    ],
)
def test_rdf_pose_to_rub_rejects_invalid_transform(transform: np.ndarray) -> None:
    with pytest.raises(ValueError):
        rdf_pose_to_rub(transform)
