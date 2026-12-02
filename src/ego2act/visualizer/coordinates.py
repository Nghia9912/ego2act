"""Coordinate conversions between OpenCV RDF and Rerun RUB conventions."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

_RDF_TO_RUB = np.diag([1.0, -1.0, -1.0])


def rdf_to_rub(points: NDArray[np.floating]) -> NDArray[np.float32]:
    """Convert 3D points from right-down-forward to right-up-back coordinates."""
    if points.ndim == 0 or points.shape[-1] != 3:
        raise ValueError(f"Expected points with final dimension 3, got {points.shape}")
    if not np.issubdtype(points.dtype, np.number) or not np.isfinite(points).all():
        raise ValueError("Points must contain only finite numeric coordinates.")
    return (points @ _RDF_TO_RUB.T).astype(np.float32, copy=False)


def rdf_pose_to_rub(transform_world_cam: NDArray[np.floating]) -> NDArray[np.float32]:
    """Convert an RDF-to-RDF homogeneous pose into the equivalent RUB pose."""
    if transform_world_cam.shape != (4, 4):
        raise ValueError(f"Expected transform shape (4, 4), got {transform_world_cam.shape}")
    if (
        not np.issubdtype(transform_world_cam.dtype, np.number)
        or not np.isfinite(transform_world_cam).all()
    ):
        raise ValueError("Transform must contain only finite numeric values.")
    if not np.allclose(transform_world_cam[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError("Transform must have homogeneous bottom row [0, 0, 0, 1].")
    rotation = transform_world_cam[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-4
    ):
        raise ValueError("Transform rotation must be a proper orthonormal matrix.")

    basis = np.eye(4, dtype=np.float64)
    basis[:3, :3] = _RDF_TO_RUB
    return (basis @ transform_world_cam @ basis).astype(np.float32, copy=False)
