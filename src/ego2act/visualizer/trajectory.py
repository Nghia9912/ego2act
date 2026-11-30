"""Rerun logging utilities for comparing 3D trajectories."""

from __future__ import annotations

import numpy as np
import rerun as rr
from numpy.typing import NDArray


def log_trajectory_comparison(
    raw_positions: NDArray[np.floating],
    smoothed_positions: NDArray[np.floating],
    *,
    entity_path: str = "trajectory",
) -> None:
    """Log raw and smoothed XYZ trajectories as separately colored 3D paths."""
    raw = _validate_positions(raw_positions, "raw_positions")
    smoothed = _validate_positions(smoothed_positions, "smoothed_positions")
    if raw.shape != smoothed.shape:
        raise ValueError(
            "raw_positions and smoothed_positions must have the same shape, "
            f"got {raw.shape} and {smoothed.shape}"
        )

    rr.log(
        f"{entity_path}/raw",
        rr.LineStrips3D(
            strips=[raw],
            colors=[(240, 110, 70)],
            radii=0.003,
            labels=["Raw"],
        ),
    )
    rr.log(
        f"{entity_path}/smoothed",
        rr.LineStrips3D(
            strips=[smoothed],
            colors=[(40, 170, 210)],
            radii=0.005,
            labels=["Smoothed"],
        ),
    )


def _validate_positions(positions: NDArray[np.floating], name: str) -> NDArray[np.float32]:
    if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] < 2:
        raise ValueError(f"{name} must have shape (T>=2, 3), got {positions.shape}")
    if not np.issubdtype(positions.dtype, np.number):
        raise ValueError(f"{name} must contain numeric coordinates")
    if not np.isfinite(positions).all():
        raise ValueError(f"{name} must contain only finite coordinates")
    return positions.astype(np.float32, copy=False)
