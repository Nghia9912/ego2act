"""Reusable Rerun recording lifecycle and spatial logging helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rerun as rr
from numpy.typing import NDArray

MANO_HAND_BONES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)


class RerunLogger:
    """Manage a Rerun recording and provide common Ego2Act entities."""

    def __init__(
        self,
        application_id: str = "ego2act",
        *,
        spawn: bool = False,
        recording_path: str | Path | None = None,
    ) -> None:
        self.application_id = application_id
        self.spawn = spawn
        self.recording_path = Path(recording_path).resolve() if recording_path is not None else None
        self._started = False

    def start(self) -> None:
        """Initialize Rerun with the configured spawn mode."""
        rr.init(self.application_id, spawn=self.spawn)
        rr.log("world", rr.ViewCoordinates.RUB, static=True)
        self._started = True

    def set_frame(self, frame_index: int) -> None:
        """Set the sequence timeline for subsequent logged entities."""
        if frame_index < 0:
            raise ValueError(f"frame_index must be non-negative, got {frame_index}")
        rr.set_time("frame", sequence=frame_index)

    def log_camera(
        self,
        transform_world_cam: NDArray[np.floating],
        entity_path: str = "world/camera",
    ) -> None:
        """Log a camera transform and optional pinhole-facing frustum."""
        transform = np.asarray(transform_world_cam)
        if transform.shape != (4, 4):
            raise ValueError(f"Expected camera transform shape (4, 4), got {transform.shape}")
        if not np.isfinite(transform).all():
            raise ValueError("Camera transform must contain only finite values.")
        rr.log(
            entity_path,
            rr.Transform3D(
                mat3x3=transform[:3, :3],
                translation=transform[:3, 3],
                relation=rr.TransformRelation.ParentFromChild,
            ),
        )

    def log_camera_frustum(
        self,
        transform_world_cam: NDArray[np.floating],
        intrinsics: NDArray[np.floating],
        *,
        depth_m: float = 0.5,
        image_width_px: int = 640,
        image_height_px: int = 480,
        entity_path: str = "world/camera/frustum",
    ) -> None:
        """Log a pinhole camera frustum projected from camera intrinsics."""
        transform = np.asarray(transform_world_cam)
        camera_intrinsics = np.asarray(intrinsics)
        if transform.shape != (4, 4):
            raise ValueError(f"Expected camera transform shape (4, 4), got {transform.shape}")
        if camera_intrinsics.shape != (3, 3):
            raise ValueError(f"Expected intrinsics shape (3, 3), got {camera_intrinsics.shape}")
        if not np.isfinite(transform).all() or not np.isfinite(camera_intrinsics).all():
            raise ValueError("Camera transform and intrinsics must contain finite values.")
        if depth_m <= 0.0:
            raise ValueError(f"depth_m must be positive, got {depth_m}")
        if (
            isinstance(image_width_px, bool)
            or not isinstance(image_width_px, (int, np.integer))
            or image_width_px <= 0
            or isinstance(image_height_px, bool)
            or not isinstance(image_height_px, (int, np.integer))
            or image_height_px <= 0
        ):
            raise ValueError("image_width_px and image_height_px must be positive integers.")

        fx = float(camera_intrinsics[0, 0])
        fy = float(camera_intrinsics[1, 1])
        cx = float(camera_intrinsics[0, 2])
        cy = float(camera_intrinsics[1, 2])
        corners_cam = np.array(
            [
                [0.0, 0.0, 0.0],
                [(0.0 - cx) * depth_m / fx, (0.0 - cy) * depth_m / fy, depth_m],
                [
                    (float(image_width_px) - 1.0 - cx) * depth_m / fx,
                    (0.0 - cy) * depth_m / fy,
                    depth_m,
                ],
                [
                    (float(image_width_px) - 1.0 - cx) * depth_m / fx,
                    (float(image_height_px) - 1.0 - cy) * depth_m / fy,
                    depth_m,
                ],
                [
                    (0.0 - cx) * depth_m / fx,
                    (float(image_height_px) - 1.0 - cy) * depth_m / fy,
                    depth_m,
                ],
            ],
            dtype=np.float64,
        )
        edges = ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1))
        strips = [
            np.asarray([corners_cam[start], corners_cam[end]], dtype=np.float32)
            for start, end in edges
        ]
        rr.log(
            entity_path,
            rr.LineStrips3D(strips=strips, colors=[(80, 180, 220)] * len(strips), radii=0.002),
        )

    def log_hand(
        self,
        joints_world: NDArray[np.floating],
        entity_path: str = "world/hand",
    ) -> None:
        """Log 21 MANO joints and the shared 20-bone topology."""
        joints = np.asarray(joints_world)
        if joints.shape != (21, 3):
            raise ValueError(f"Expected 21 hand joints shape (21, 3), got {joints.shape}")
        if not np.isfinite(joints).all():
            raise ValueError("Hand joints must contain only finite values.")
        rr.log(
            f"{entity_path}/joints",
            rr.Points3D(
                positions=joints.astype(np.float32),
                colors=[(60, 170, 230)] * 21,
                radii=0.006,
            ),
        )
        rr.log(
            f"{entity_path}/skeleton",
            rr.LineStrips3D(
                strips=[joints[list(bone)].astype(np.float32) for bone in MANO_HAND_BONES],
                colors=[(245, 175, 70)] * len(MANO_HAND_BONES),
                radii=0.003,
            ),
        )

    def log_end_effector(
        self,
        transform_world_ee: NDArray[np.floating],
        gripper_openness: float,
        *,
        axis_length_m: float = 0.05,
        entity_path: str = "world/end_effector",
    ) -> None:
        """Log an RGB XYZ triad and normalized gripper aperture."""
        transform = np.asarray(transform_world_ee)
        if transform.shape != (4, 4):
            raise ValueError(f"Expected end-effector transform shape (4, 4), got {transform.shape}")
        if not np.isfinite(transform).all():
            raise ValueError("End-effector transform must contain only finite values.")
        if not 0.0 <= gripper_openness <= 1.0:
            raise ValueError(f"gripper_openness must be in [0, 1], got {gripper_openness}")
        if axis_length_m <= 0.0:
            raise ValueError(f"axis_length_m must be positive, got {axis_length_m}")

        origin = transform[:3, 3]
        rotation = transform[:3, :3]
        strips = [
            np.asarray([origin, origin + axis_length_m * rotation[:, axis]], dtype=np.float32)
            for axis in range(3)
        ]
        rr.log(
            f"{entity_path}/triad",
            rr.LineStrips3D(
                strips=strips,
                colors=[(255, 0, 0), (0, 255, 0), (0, 80, 255)],
                radii=0.003,
            ),
        )
        rr.log(f"{entity_path}/gripper_openness", rr.Scalars(float(gripper_openness)))

    def log_panda_ik(
        self,
        runtime: object,
        joint_positions_rad: NDArray[np.floating],
        position_error_m: float,
        *,
        entity_path: str = "world/panda",
    ) -> None:
        """Log Panda link poses and the per-frame IK position-tracking error."""
        joints = np.asarray(joint_positions_rad)
        if joints.shape != (7,):
            raise ValueError(f"Expected seven Panda joint positions, got {joints.shape}")
        if not np.issubdtype(joints.dtype, np.number) or not np.isfinite(joints).all():
            raise ValueError("Panda joint positions must contain finite numeric values.")
        if not np.isfinite(position_error_m) or position_error_m < 0:
            raise ValueError("position_error_m must be a finite non-negative value.")

        configuration = getattr(runtime, "configuration", None)
        if configuration is None:
            raise ValueError("runtime must provide a Mink Configuration.")
        full_qpos = np.asarray(configuration.data.qpos).copy()
        full_qpos[:7] = joints
        configuration.update(full_qpos)

        link_positions: list[np.ndarray] = []
        for body_name in ("link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand"):
            transform = configuration.get_transform_frame_to_world(body_name, "body").as_matrix()
            link_positions.append(transform[:3, 3])
            rr.log(
                f"{entity_path}/{body_name}",
                rr.Transform3D(
                    mat3x3=transform[:3, :3],
                    translation=transform[:3, 3],
                    relation=rr.TransformRelation.ParentFromChild,
                ),
            )
        rr.log(
            f"{entity_path}/links",
            rr.Points3D(
                positions=np.asarray(link_positions, dtype=np.float32),
                colors=[(255, 180, 60)] * len(link_positions),
                radii=0.012,
            ),
        )
        rr.log(
            f"{entity_path}/tracking_error_mm",
            rr.Scalars(float(position_error_m * 1000.0)),
        )

    def save(self) -> Path:
        """Save the recording to the configured path and return it."""
        if not self._started:
            raise RuntimeError("RerunLogger.start() must be called before save().")
        if self.recording_path is None:
            raise ValueError("recording_path is required for save().")
        self.recording_path.parent.mkdir(parents=True, exist_ok=True)
        rr.save(self.recording_path)
        return self.recording_path

    def close(self) -> None:
        """Disconnect the Rerun recording stream."""
        rr.disconnect()
