"""Deterministic pick-and-place episode generation with camera head motion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ego2act.core.entities import CameraPose, FrameState, HandObservation

_IMAGE_WIDTH = 640
_IMAGE_HEIGHT = 480
_FOCAL_LENGTH_PX = 600.0
_INTRINSICS = np.array(
    [
        [_FOCAL_LENGTH_PX, 0.0, _IMAGE_WIDTH / 2],
        [0.0, _FOCAL_LENGTH_PX, _IMAGE_HEIGHT / 2],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)
_HAND_JOINTS = np.array(
    [
        [0.000, 0.000, 0.000],  # Wrist
        [0.015, 0.008, 0.000],
        [0.030, 0.020, 0.000],
        [0.040, 0.035, 0.000],
        [0.045, 0.050, 0.000],  # Thumb tip
        [-0.030, 0.025, 0.000],  # Index MCP
        [-0.035, 0.055, 0.000],
        [-0.038, 0.080, 0.000],
        [-0.040, 0.105, 0.000],  # Index tip
        [-0.010, 0.030, 0.000],  # Middle MCP
        [-0.010, 0.065, 0.000],
        [-0.010, 0.095, 0.000],
        [-0.010, 0.120, 0.000],
        [0.010, 0.025, 0.000],  # Ring MCP
        [0.015, 0.055, 0.000],
        [0.020, 0.080, 0.000],
        [0.022, 0.100, 0.000],
        [0.028, 0.020, 0.000],  # Pinky MCP
        [0.038, 0.045, 0.000],
        [0.043, 0.065, 0.000],
        [0.045, 0.083, 0.000],
    ],
    dtype=np.float64,
)
_WAYPOINTS = np.array(
    [
        [0.00, -0.16, -0.10, 0.82],
        [0.22, -0.06, -0.02, 0.77],
        [0.34, 0.00, 0.00, 0.73],
        [0.47, 0.00, 0.00, 0.73],
        [0.60, 0.00, 0.00, 0.86],
        [0.78, 0.16, -0.08, 0.86],
        [0.90, 0.16, -0.08, 0.73],
        [0.95, 0.16, -0.08, 0.73],
        [1.00, 0.16, -0.08, 0.82],
    ],
    dtype=np.float64,
)


@dataclass(slots=True)
class SyntheticEpisode:
    """Geometry-only episode with camera poses and corresponding hand joints."""

    frames: list[FrameState]
    hand_observations: list[HandObservation]

    def __post_init__(self) -> None:
        if not self.frames or len(self.frames) != len(self.hand_observations):
            raise ValueError("frames and hand_observations must have the same non-zero length")
        if any(
            frame.frame_index != hand.frame_index
            for frame, hand in zip(self.frames, self.hand_observations, strict=True)
        ):
            raise ValueError("Each frame must match its hand observation by frame_index")


def generate_synthetic_pick_and_place(
    num_frames: int = 90,
    fps: float = 30.0,
) -> SyntheticEpisode:
    """Generate a deterministic hand pick-and-place sequence with camera head-shake.

    The episode contains metric 3D joints in each moving camera frame, matching
    camera-to-world poses, and contact labels. RGB images and depth maps are
    intentionally omitted so the generator stays lightweight and GPU-free.
    """
    if isinstance(num_frames, bool) or not isinstance(num_frames, (int, np.integer)):
        raise ValueError(f"num_frames must be an integer, got {num_frames}")
    if num_frames < 2:
        raise ValueError(f"num_frames must be at least 2, got {num_frames}")
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"fps must be finite and positive, got {fps}")

    phase = np.linspace(0.0, 1.0, num_frames)
    wrist_positions = _interpolate_waypoints(phase)
    frames: list[FrameState] = []
    hand_observations: list[HandObservation] = []

    for frame_index, (time_phase, wrist_world) in enumerate(
        zip(phase, wrist_positions, strict=True)
    ):
        transform_world_cam = _camera_pose(time_phase)
        rotation_world_cam = transform_world_cam[:3, :3]
        translation_world_cam = transform_world_cam[:3, 3]

        joints_world = _HAND_JOINTS + wrist_world
        closure = _grasp_closure(time_phase)
        joints_world = _apply_grasp_closure(joints_world, closure)
        joints_cam = (joints_world - translation_world_cam) @ rotation_world_cam

        wrist_cam = joints_cam[0]
        wrist_uv = (
            float(_INTRINSICS[0, 0] * wrist_cam[0] / wrist_cam[2] + _INTRINSICS[0, 2]),
            float(_INTRINSICS[1, 1] * wrist_cam[1] / wrist_cam[2] + _INTRINSICS[1, 2]),
        )
        timestamp_s = frame_index / fps
        camera_pose = CameraPose(
            transform_world_cam=transform_world_cam.astype(np.float32),
            intrinsics=_INTRINSICS.copy(),
        )
        frames.append(
            FrameState(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                camera_pose=camera_pose,
            )
        )
        hand_observations.append(
            HandObservation(
                frame_index=frame_index,
                joints_3d_cam=joints_cam.astype(np.float32),
                wrist_uv=wrist_uv,
                in_contact=0.34 <= time_phase < 0.90,
            )
        )

    return SyntheticEpisode(frames=frames, hand_observations=hand_observations)


def _interpolate_waypoints(phase: NDArray[np.float64]) -> NDArray[np.float64]:
    positions = np.empty((len(phase), 3), dtype=np.float64)
    waypoint_phases = _WAYPOINTS[:, 0]
    for index, value in enumerate(phase):
        segment = min(
            np.searchsorted(waypoint_phases, value, side="right") - 1, len(_WAYPOINTS) - 2
        )
        segment = max(segment, 0)
        start = _WAYPOINTS[segment]
        end = _WAYPOINTS[segment + 1]
        amount = np.clip((value - start[0]) / (end[0] - start[0]), 0.0, 1.0)
        smooth_amount = amount * amount * (3.0 - 2.0 * amount)
        positions[index] = start[1:] + smooth_amount * (end[1:] - start[1:])
    return positions


def _camera_pose(phase: float) -> NDArray[np.float64]:
    yaw = 0.035 * np.sin(2.0 * np.pi * 2.0 * phase)
    pitch = 0.020 * np.sin(2.0 * np.pi * 1.5 * phase + 0.3)
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
    cos_pitch, sin_pitch = np.cos(pitch), np.sin(pitch)
    rotation_yaw = np.array([[cos_yaw, 0.0, sin_yaw], [0.0, 1.0, 0.0], [-sin_yaw, 0.0, cos_yaw]])
    rotation_pitch = np.array(
        [[1.0, 0.0, 0.0], [0.0, cos_pitch, -sin_pitch], [0.0, sin_pitch, cos_pitch]]
    )
    translation = np.array(
        [
            0.012 * np.sin(2.0 * np.pi * 2.5 * phase),
            0.008 * np.sin(2.0 * np.pi * 1.8 * phase + 0.5),
            0.006 * np.sin(2.0 * np.pi * 2.2 * phase),
        ]
    )
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation_yaw @ rotation_pitch
    transform[:3, 3] = translation
    return transform


def _grasp_closure(phase: float) -> float:
    if 0.30 <= phase < 0.38:
        return (phase - 0.30) / 0.08
    if 0.38 <= phase < 0.84:
        return 1.0
    if 0.84 <= phase < 0.90:
        return 1.0 - (phase - 0.84) / 0.06
    return 0.0


def _apply_grasp_closure(joints_world: NDArray[np.float64], closure: float) -> NDArray[np.float64]:
    joints = joints_world.copy()
    thumb_indices = np.array([1, 2, 3, 4])
    index_indices = np.array([5, 6, 7, 8])
    joints[thumb_indices, 0] -= 0.018 * closure
    joints[index_indices, 0] += 0.018 * closure
    return joints
