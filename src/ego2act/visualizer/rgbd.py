"""RGB-D point-cloud projection and Rerun logging utilities."""

from __future__ import annotations

import numpy as np
import rerun as rr
from numpy.typing import NDArray

from ego2act.visualizer.coordinates import rdf_to_rub


def backproject_rgbd(
    rgb: NDArray[np.uint8],
    depth_metric_m: NDArray[np.floating],
    intrinsics: NDArray[np.floating],
    *,
    stride: int = 4,
) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    """Project a sampled RGB-D image into camera-frame XYZ points and colors."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected rgb shape (H, W, 3), got {rgb.shape}")
    if rgb.dtype != np.uint8:
        raise ValueError(f"Expected rgb dtype uint8, got {rgb.dtype}")
    if depth_metric_m.ndim != 2 or depth_metric_m.shape != rgb.shape[:2]:
        raise ValueError(
            f"Expected depth_metric_m shape {rgb.shape[:2]}, got {depth_metric_m.shape}"
        )
    if not np.issubdtype(depth_metric_m.dtype, np.number):
        raise ValueError(f"Expected numeric depth_metric_m, got {depth_metric_m.dtype}")
    if intrinsics.shape != (3, 3):
        raise ValueError(f"Expected intrinsics shape (3, 3), got {intrinsics.shape}")
    if not np.isfinite(intrinsics).all() or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
        raise ValueError("Camera intrinsics must be finite with positive focal lengths.")
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError(f"stride must be a positive integer, got {stride}")

    height, width = depth_metric_m.shape
    rows, columns = np.mgrid[0:height:stride, 0:width:stride]
    sampled_depth = depth_metric_m[::stride, ::stride].astype(np.float64, copy=False)
    valid = np.isfinite(sampled_depth) & (sampled_depth > 0)
    z = sampled_depth[valid]
    x = (columns[valid] - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y = (rows[valid] - intrinsics[1, 2]) * z / intrinsics[1, 1]
    points = np.column_stack((x, y, z)).astype(np.float32)
    colors = rgb[::stride, ::stride][valid]
    return points, colors


def log_rgbd_point_cloud(
    rgb: NDArray[np.uint8],
    depth_metric_m: NDArray[np.floating],
    intrinsics: NDArray[np.floating],
    *,
    entity_path: str = "camera/point_cloud",
    stride: int = 4,
) -> int:
    """Log a back-projected RGB-D point cloud in Rerun's RUB coordinates."""
    points, colors = backproject_rgbd(rgb, depth_metric_m, intrinsics, stride=stride)
    rr.log(entity_path, rr.Points3D(positions=rdf_to_rub(points), colors=colors))
    return len(points)
