"""Conversions between SO(3), xyzw quaternions, and 6D rotations."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

_ROTATION_TOLERANCE = 1e-5
_DEGENERATE_TOLERANCE = 1e-8


def rotation_matrix_to_quaternion(rotation: NDArray[np.floating]) -> NDArray[np.float64]:
    """Convert an SO(3) matrix to a unit quaternion in ``(x, y, z, w)`` order."""
    matrix = _validate_rotation_matrix(rotation)
    trace = float(np.trace(matrix))

    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        quaternion = np.array(
            [
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
                0.25 * scale,
            ],
            dtype=np.float64,
        )
    else:
        diagonal_axis = int(np.argmax(np.diag(matrix)))
        if diagonal_axis == 0:
            scale = 2.0 * np.sqrt(max(0.0, 1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]))
            quaternion = np.array(
                [
                    0.25 * scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                    (matrix[2, 1] - matrix[1, 2]) / scale,
                ],
                dtype=np.float64,
            )
        elif diagonal_axis == 1:
            scale = 2.0 * np.sqrt(max(0.0, 1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]))
            quaternion = np.array(
                [
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    0.25 * scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                    (matrix[0, 2] - matrix[2, 0]) / scale,
                ],
                dtype=np.float64,
            )
        else:
            scale = 2.0 * np.sqrt(max(0.0, 1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]))
            quaternion = np.array(
                [
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                    0.25 * scale,
                    (matrix[1, 0] - matrix[0, 1]) / scale,
                ],
                dtype=np.float64,
            )

    quaternion /= np.linalg.norm(quaternion)
    if quaternion[3] < 0.0:
        quaternion = -quaternion
    return quaternion


def quaternion_to_rotation_matrix(quaternion_xyzw: NDArray[np.floating]) -> NDArray[np.float64]:
    """Convert an ``(x, y, z, w)`` quaternion to SO(3), normalizing its magnitude."""
    quaternion = np.asarray(quaternion_xyzw)
    if quaternion.shape != (4,):
        raise ValueError(f"Expected quaternion shape (4,) in xyzw order, got {quaternion.shape}")
    if not np.issubdtype(quaternion.dtype, np.number):
        raise ValueError("Quaternion must contain numeric values.")
    quaternion = quaternion.astype(np.float64, copy=False)
    if not np.isfinite(quaternion).all():
        raise ValueError("Quaternion must contain only finite values.")
    norm = float(np.linalg.norm(quaternion))
    if norm <= _DEGENERATE_TOLERANCE:
        raise ValueError("Quaternion magnitude must be non-zero.")

    x, y, z, w = quaternion / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def make_quaternion_sequence_continuous(
    quaternions_xyzw: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Flip quaternion signs as needed so adjacent frames stay in one hemisphere.

    Quaternion magnitudes are preserved. For each frame after the first, the
    sign is selected so its dot product with the preceding quaternion is
    non-negative.
    """
    quaternions = np.asarray(quaternions_xyzw)
    if quaternions.ndim != 2 or quaternions.shape[1] != 4:
        raise ValueError(f"Expected quaternion sequence shape (T, 4), got {quaternions.shape}")
    if not np.issubdtype(quaternions.dtype, np.number):
        raise ValueError("Quaternion sequence must contain numeric values.")

    continuous = quaternions.astype(np.float64, copy=True)
    if not np.isfinite(continuous).all():
        raise ValueError("Quaternion sequence must contain only finite values.")
    if not len(continuous):
        return continuous

    norms = np.linalg.norm(continuous, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= _DEGENERATE_TOLERANCE):
        raise ValueError("Quaternion sequence must not contain zero-magnitude quaternions.")
    directions = continuous / norms[:, np.newaxis]

    for frame_index in range(1, len(continuous)):
        if np.dot(directions[frame_index - 1], directions[frame_index]) < 0.0:
            continuous[frame_index] *= -1.0
            directions[frame_index] *= -1.0
    return continuous


def rotation_matrix_to_rotation_6d(rotation: NDArray[np.floating]) -> NDArray[np.float64]:
    """Encode SO(3) using its first two columns, flattened column by column."""
    matrix = _validate_rotation_matrix(rotation)
    return matrix[:, :2].T.reshape(6).copy()


def rotation_6d_to_rotation_matrix(rotation_6d: NDArray[np.floating]) -> NDArray[np.float64]:
    """Decode a 6D rotation using Gram-Schmidt on two column vectors."""
    representation = np.asarray(rotation_6d)
    if representation.shape != (6,):
        raise ValueError(f"Expected rotation_6d shape (6,), got {representation.shape}")
    if not np.issubdtype(representation.dtype, np.number):
        raise ValueError("6D rotation must contain numeric values.")
    representation = representation.astype(np.float64, copy=False)
    if not np.isfinite(representation).all():
        raise ValueError("6D rotation must contain only finite values.")

    first = representation[:3]
    second = representation[3:]
    first_norm = float(np.linalg.norm(first))
    if first_norm <= _DEGENERATE_TOLERANCE:
        raise ValueError("First 6D rotation vector must be non-zero.")
    axis_x = first / first_norm
    orthogonal_second = second - np.dot(axis_x, second) * axis_x
    second_norm = float(np.linalg.norm(orthogonal_second))
    if second_norm <= _DEGENERATE_TOLERANCE:
        raise ValueError("6D rotation vectors must not be collinear.")
    axis_y = orthogonal_second / second_norm
    axis_z = np.cross(axis_x, axis_y)
    return np.column_stack((axis_x, axis_y, axis_z))


def _validate_rotation_matrix(rotation: NDArray[np.floating]) -> NDArray[np.float64]:
    matrix = np.asarray(rotation)
    if matrix.shape != (3, 3):
        raise ValueError(f"Expected rotation matrix shape (3, 3), got {matrix.shape}")
    if not np.issubdtype(matrix.dtype, np.number):
        raise ValueError("Rotation matrix must contain numeric values.")
    matrix = matrix.astype(np.float64, copy=False)
    if not np.isfinite(matrix).all():
        raise ValueError("Rotation matrix must contain only finite values.")
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=_ROTATION_TOLERANCE) or not np.isclose(
        np.linalg.det(matrix), 1.0, atol=_ROTATION_TOLERANCE
    ):
        raise ValueError("Rotation matrix must be a proper orthonormal matrix in SO(3).")
    return matrix
