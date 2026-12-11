"""Stage 3 ego-motion compensation and hand retargeting utilities."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ego2act.core.se3 import invert_transform


def compensate_ego_motion(
    joints_3d_cam: NDArray[np.floating],
    transform_world_cam: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Transform 3D hand joints from each camera frame into the world frame.

    ``joints_3d_cam`` may contain one pose ``(21, 3)`` or a batch
    ``(T, 21, 3)``. ``transform_world_cam`` must be a matching ``(4, 4)``
    or ``(T, 4, 4)`` camera-to-world homogeneous transform batch.

    The operation is ``P_world = T_world_cam @ P_camera`` in homogeneous
    coordinates.
    """
    joints = np.asarray(joints_3d_cam)
    transforms = np.asarray(transform_world_cam)

    batched_joints = joints.ndim == 3
    if batched_joints:
        if joints.shape[1:] != (21, 3):
            raise ValueError(f"Expected joints shape (T, 21, 3), got {joints.shape}")
        num_frames = joints.shape[0]
        if transforms.ndim != 3 or transforms.shape != (num_frames, 4, 4):
            raise ValueError(
                f"Expected camera poses shape ({num_frames}, 4, 4), got {transforms.shape}"
            )
    else:
        if joints.shape != (21, 3):
            raise ValueError(f"Expected joints shape (21, 3), got {joints.shape}")
        if transforms.shape != (4, 4):
            raise ValueError(f"Expected camera pose shape (4, 4), got {transforms.shape}")

    if not np.issubdtype(joints.dtype, np.number) or not np.isfinite(joints).all():
        raise ValueError("Camera joints must contain only finite numeric values.")
    if not np.issubdtype(transforms.dtype, np.number) or not np.isfinite(transforms).all():
        raise ValueError("Camera transforms must contain only finite numeric values.")

    if batched_joints:
        for transform in transforms:
            invert_transform(transform)
        homogeneous = np.concatenate(
            (joints, np.ones((*joints.shape[:-1], 1), dtype=np.float64)),
            axis=-1,
        )
        world_homogeneous = np.asarray(
            np.einsum(
                "tij,tpj->tpi",
                transforms.astype(np.float64, copy=False),
                homogeneous,
            ),
            dtype=np.float64,
        )
    else:
        invert_transform(transforms)
        homogeneous = np.concatenate(
            (joints, np.ones((joints.shape[0], 1), dtype=np.float64)),
            axis=-1,
        )
        world_homogeneous = np.asarray(
            homogeneous @ transforms.astype(np.float64, copy=False).T,
            dtype=np.float64,
        )

    return world_homogeneous[..., :3]
