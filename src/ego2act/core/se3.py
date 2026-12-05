"""Validated helpers for rigid transforms in the SE(3) group."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

_ROTATION_TOLERANCE = 1e-5
_HOMOGENEOUS_TOLERANCE = 1e-7


def make_transform(
    rotation: NDArray[np.floating],
    translation: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Build an SE(3) homogeneous transform from rotation and translation."""
    rotation_array = np.asarray(rotation)
    translation_array = np.asarray(translation)
    if rotation_array.shape != (3, 3):
        raise ValueError(f"Expected rotation shape (3, 3), got {rotation_array.shape}")
    if translation_array.shape != (3,):
        raise ValueError(f"Expected translation shape (3,), got {translation_array.shape}")
    _validate_rotation(rotation_array)
    if (
        not np.issubdtype(translation_array.dtype, np.number)
        or not np.isfinite(translation_array).all()
    ):
        raise ValueError("Translation must contain only finite numeric values.")

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation_array
    transform[:3, 3] = translation_array
    return transform


def invert_transform(transform: NDArray[np.floating]) -> NDArray[np.float64]:
    """Invert an SE(3) transform using ``[R.T, -R.T @ t]``."""
    transform_array = _validate_transform(transform)
    rotation = transform_array[:3, :3]
    translation = transform_array[:3, 3]

    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -(rotation.T @ translation)
    return inverse


def compose_transforms(*transforms: NDArray[np.floating]) -> NDArray[np.float64]:
    """Compose SE(3) transforms from left to right using matrix multiplication."""
    if not transforms:
        raise ValueError("At least one transform is required.")

    composed = np.eye(4, dtype=np.float64)
    for transform in transforms:
        composed = composed @ _validate_transform(transform)
    return composed


def _validate_transform(transform: NDArray[np.floating]) -> NDArray[np.float64]:
    transform_array = np.asarray(transform)
    if transform_array.shape != (4, 4):
        raise ValueError(f"Expected transform shape (4, 4), got {transform_array.shape}")
    if (
        not np.issubdtype(transform_array.dtype, np.number)
        or not np.isfinite(transform_array).all()
    ):
        raise ValueError("Transform must contain only finite numeric values.")
    if not np.allclose(transform_array[3], [0.0, 0.0, 0.0, 1.0], atol=_HOMOGENEOUS_TOLERANCE):
        raise ValueError("Transform must have homogeneous bottom row [0, 0, 0, 1].")
    _validate_rotation(transform_array[:3, :3])
    return transform_array.astype(np.float64, copy=False)


def _validate_rotation(rotation: NDArray[np.floating]) -> None:
    if not np.issubdtype(rotation.dtype, np.number) or not np.isfinite(rotation).all():
        raise ValueError("Rotation must contain only finite numeric values.")
    if not np.allclose(
        rotation.T @ rotation, np.eye(3), atol=_ROTATION_TOLERANCE
    ) or not np.isclose(np.linalg.det(rotation), 1.0, atol=_ROTATION_TOLERANCE):
        raise ValueError("Rotation must be a proper orthonormal matrix.")
