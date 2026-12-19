"""Stage 3 ego-motion compensation and hand retargeting utilities."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ego2act.core.config import Stage3RetargetingConfig
from ego2act.core.interfaces import PipelineStage
from ego2act.core.rotations import (
    make_quaternion_sequence_continuous,
    rotation_matrix_to_quaternion,
)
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
        transforms_float = transforms.astype(np.float64, copy=False)
        if not np.allclose(
            transforms_float[:, 3, :],
            [0.0, 0.0, 0.0, 1.0],
            atol=1e-7,
        ):
            raise ValueError("Transform must have homogeneous bottom row [0, 0, 0, 1].")
        rotations = transforms_float[:, :3, :3]
        if not np.allclose(
            np.swapaxes(rotations, 1, 2) @ rotations,
            np.eye(3),
            atol=1e-5,
        ) or not np.allclose(
            np.linalg.det(rotations),
            1.0,
            atol=1e-5,
        ):
            raise ValueError("Rotation must be a proper orthonormal matrix.")
        world_points = np.asarray(
            np.einsum(
                "tij,tpj->tpi",
                rotations,
                joints.astype(np.float64, copy=False),
            ),
            dtype=np.float64,
        )
        return world_points + transforms_float[:, np.newaxis, :3, 3]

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


def align_metric_depth_for_wrist(
    joints_3d_cam: NDArray[np.floating],
    wrist_uv: tuple[float, float],
    depth_metric_m: NDArray[np.floating],
    *,
    patch_radius_px: int = 3,
) -> NDArray[np.float64]:
    """Shift camera-frame wrist joints so wrist Z matches the local metric depth median."""
    joints = np.asarray(joints_3d_cam)
    depth = np.asarray(depth_metric_m)
    if joints.shape != (21, 3):
        raise ValueError(f"Expected joints shape (21, 3), got {joints.shape}")
    if depth.ndim != 2:
        raise ValueError(f"Expected depth_metric_m shape (H, W), got {depth.shape}")
    if not np.issubdtype(joints.dtype, np.number) or not np.isfinite(joints).all():
        raise ValueError("Camera joints must contain only finite numeric values.")
    if not np.issubdtype(depth.dtype, np.number) or not np.isfinite(depth).all():
        raise ValueError("Metric depth must contain only finite numeric values.")
    if (
        isinstance(patch_radius_px, bool)
        or not isinstance(patch_radius_px, (int, np.integer))
        or patch_radius_px < 0
    ):
        raise ValueError(f"patch_radius_px must be a non-negative integer, got {patch_radius_px}")

    u, v = wrist_uv
    if not np.isfinite([u, v]).all():
        raise ValueError("wrist_uv must contain finite coordinates.")
    u_index = int(round(u))
    v_index = int(round(v))
    if not (0 <= u_index < depth.shape[1] and 0 <= v_index < depth.shape[0]):
        raise ValueError(f"wrist_uv {wrist_uv} is outside depth map shape {depth.shape}.")

    radius = int(patch_radius_px)
    patch = depth[
        max(0, v_index - radius) : min(depth.shape[0], v_index + radius + 1),
        max(0, u_index - radius) : min(depth.shape[1], u_index + radius + 1),
    ]
    valid_depth = patch[np.isfinite(patch) & (patch > 0.0)]
    if not len(valid_depth):
        raise ValueError("Metric depth patch contains no positive finite samples.")

    target_z = float(np.median(valid_depth))
    aligned = joints.astype(np.float64, copy=True)
    aligned[:, 2] += target_z - float(aligned[0, 2])
    return aligned


def compute_tcp_midpoint(
    joints_3d_world: NDArray[np.floating],
    *,
    visible_joints: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Return the midpoint between thumb tip 4 and index tip 8 in world space.

    When visibility is supplied, the two fingertip joints must both be visible.
    The function fails explicitly for an occluded tip rather than returning a
    misleading TCP estimate from only one finger.
    """
    joints = np.asarray(joints_3d_world)
    if joints.shape != (21, 3):
        raise ValueError(f"Expected joints shape (21, 3), got {joints.shape}")
    if not np.issubdtype(joints.dtype, np.number) or not np.isfinite(joints).all():
        raise ValueError("World joints must contain only finite numeric values.")

    if visible_joints is not None:
        visibility = np.asarray(visible_joints)
        if visibility.shape != (21,):
            raise ValueError(f"Expected visible_joints shape (21,), got {visibility.shape}")
        if visibility.dtype != np.bool_:
            raise ValueError("visible_joints must be a boolean array.")
        if not visibility[4] or not visibility[8]:
            occluded_tips = [
                name
                for index, name in ((4, "thumb tip"), (8, "index tip"))
                if not visibility[index]
            ]
            raise ValueError(
                f"Cannot compute TCP midpoint: occluded {' and '.join(occluded_tips)}."
            )

    return np.asarray(
        (joints[4].astype(np.float64) + joints[8].astype(np.float64)) / 2.0,
        dtype=np.float64,
    )


def compute_ee_pose(
    joints_3d_world: NDArray[np.floating],
    *,
    previous_rotation: NDArray[np.floating] | None = None,
) -> NDArray[np.float64]:
    """Construct a right-handed end-effector frame from a hand pose.

    The parallel-jaw TCP is the midpoint between thumb and index fingertips.
    The gripper Y axis points from the index tip to the thumb tip, and the
    palm-forward Z axis is orthogonalized against Y with Gram-Schmidt. If the
    hand axes are degenerate, a valid previous rotation can preserve orientation.
    """
    joints = np.asarray(joints_3d_world)
    if joints.shape != (21, 3):
        raise ValueError(f"Expected joints shape (21, 3), got {joints.shape}")
    if not np.issubdtype(joints.dtype, np.number) or not np.isfinite(joints).all():
        raise ValueError("World joints must contain only finite numeric values.")

    prior = None
    if previous_rotation is not None:
        prior = np.asarray(previous_rotation, dtype=np.float64)
        if prior.shape != (3, 3):
            raise ValueError(f"Expected previous_rotation shape (3, 3), got {prior.shape}")
        if not np.isfinite(prior).all():
            raise ValueError("previous_rotation must contain only finite numeric values.")
        if (
            not np.allclose(prior.T @ prior, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(prior), 1.0, atol=1e-6)
        ):
            raise ValueError("previous_rotation must be a proper orthonormal rotation.")

    wrist = joints[0].astype(np.float64)
    thumb_tip = joints[4].astype(np.float64)
    index_mcp = joints[5].astype(np.float64)
    index_tip = joints[8].astype(np.float64)
    middle_mcp = joints[9].astype(np.float64)

    y_vector = thumb_tip - index_tip
    y_norm = float(np.linalg.norm(y_vector))
    degenerate_axis = y_norm <= 1e-8
    if not degenerate_axis:
        y_axis = y_vector / y_norm
        palm_center = 0.5 * (index_mcp + middle_mcp)
        forward_vector = palm_center - wrist
        z_vector = forward_vector - np.dot(forward_vector, y_axis) * y_axis
        z_norm = float(np.linalg.norm(z_vector))
        degenerate_axis = z_norm <= 1e-8

    if degenerate_axis:
        if prior is None:
            raise ValueError(
                "Cannot construct end-effector frame: hand axes are degenerate "
                "and previous_rotation was not provided."
            )
        rotation = prior
    else:
        z_axis = z_vector / z_norm
        x_vector = np.cross(y_axis, z_axis)
        x_norm = float(np.linalg.norm(x_vector))
        if x_norm <= 1e-8:
            if prior is None:
                raise ValueError(
                    "Cannot construct end-effector frame: hand axes are degenerate "
                    "and previous_rotation was not provided."
                )
            rotation = prior
        else:
            x_axis = x_vector / x_norm
            rotation = np.column_stack((x_axis, y_axis, z_axis))

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = 0.5 * (thumb_tip + index_tip)
    return transform


def compute_gripper_openness(
    joints_3d_world: NDArray[np.floating],
    *,
    min_aperture_m: float = 0.015,
    max_aperture_m: float = 0.085,
    contact_detected: bool = False,
) -> float:
    """Map fingertip distance to [0, 1], closing the gripper on detected contact.

    The distance is linearly normalized between the configured aperture bounds
    and clipped. A contact detection takes precedence and returns zero openness.
    """
    joints = np.asarray(joints_3d_world)
    if joints.shape != (21, 3):
        raise ValueError(f"Expected joints shape (21, 3), got {joints.shape}")
    if not np.issubdtype(joints.dtype, np.number) or not np.isfinite(joints).all():
        raise ValueError("World joints must contain only finite numeric values.")
    if (
        isinstance(min_aperture_m, (bool, np.bool_))
        or not np.isfinite(min_aperture_m)
        or min_aperture_m < 0.0
    ):
        raise ValueError("min_aperture_m must be a finite non-negative number.")
    if (
        isinstance(max_aperture_m, (bool, np.bool_))
        or not np.isfinite(max_aperture_m)
        or max_aperture_m <= min_aperture_m
    ):
        raise ValueError("max_aperture_m must be finite and greater than min_aperture_m.")
    if not isinstance(contact_detected, (bool, np.bool_)):
        raise ValueError("contact_detected must be a boolean.")
    if contact_detected:
        return 0.0

    distance = float(np.linalg.norm(joints[4].astype(np.float64) - joints[8]))
    return float(np.clip((distance - min_aperture_m) / (max_aperture_m - min_aperture_m), 0.0, 1.0))


def compute_relative_se3_actions(
    transforms_world_ee: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Return one 6D SE(3) logarithm for each consecutive end-effector pose pair.

    Each row is ``[rho_x, rho_y, rho_z, phi_x, phi_y, phi_z]`` for
    ``log(T_t^-1 @ T_(t+1))``, expressed in the end-effector frame at time t.
    ``rho`` is the translational component of the SE(3) twist, not the raw
    translation of the relative transform. A sequence of one pose returns an
    empty ``(0, 6)`` action array.
    """
    transforms = np.asarray(transforms_world_ee)
    if transforms.ndim != 3 or transforms.shape[1:] != (4, 4):
        raise ValueError(
            f"Expected transforms_world_ee shape (T, 4, 4), got {transforms.shape}"
        )
    if transforms.shape[0] == 0:
        raise ValueError("transforms_world_ee must contain at least one pose.")

    for transform in transforms:
        invert_transform(transform)
    validated = transforms.astype(np.float64, copy=False)
    actions = np.empty((len(validated) - 1, 6), dtype=np.float64)
    identity = np.eye(3, dtype=np.float64)

    for frame_index in range(len(validated) - 1):
        current_inverse = invert_transform(validated[frame_index])
        relative = current_inverse @ validated[frame_index + 1]
        quaternion = rotation_matrix_to_quaternion(relative[:3, :3])
        quaternion_vector = quaternion[:3]
        quaternion_vector_norm = float(np.linalg.norm(quaternion_vector))
        if quaternion_vector_norm <= 1e-12:
            rotation_vector = np.zeros(3, dtype=np.float64)
        else:
            angle = 2.0 * np.arctan2(quaternion_vector_norm, quaternion[3])
            rotation_vector = quaternion_vector * (angle / quaternion_vector_norm)

        angle = float(np.linalg.norm(rotation_vector))
        if angle <= 1e-8:
            coefficient = 1.0 / 12.0 + angle * angle / 720.0
        else:
            coefficient = (
                1.0 - 0.5 * angle / np.tan(0.5 * angle)
            ) / (angle * angle)
        x, y, z = rotation_vector
        skew = np.array(
            [
                [0.0, -z, y],
                [z, 0.0, -x],
                [-y, x, 0.0],
            ],
            dtype=np.float64,
        )
        inverse_left_jacobian = identity - 0.5 * skew + coefficient * (skew @ skew)
        translation_twist = inverse_left_jacobian @ relative[:3, 3]
        actions[frame_index, :3] = translation_twist
        actions[frame_index, 3:] = rotation_vector

    return actions


class CoordinateStabilizationStage(PipelineStage):
    """Stabilize hand joints and retarget them to a parallel-jaw EE trajectory."""

    def __init__(self, config: Stage3RetargetingConfig | None = None) -> None:
        self._config = config or Stage3RetargetingConfig()

    @property
    def name(self) -> str:
        return "s3_coordinate_stabilization"

    def load_model(self) -> None:
        """Stage 3 uses NumPy geometry only and has no model resources to load."""

    def run(self, inputs: dict[str, object]) -> dict[str, object]:
        """Transform one episode of camera-frame hand joints into EE actions.

        Required input keys are ``joints_3d_cam`` with shape ``(T, 21, 3)``
        and ``transform_world_cam`` with shape ``(T, 4, 4)``. Optional
        ``visible_joints`` and ``contact_detected`` arrays have shapes
        ``(T, 21)`` and ``(T,)`` respectively.
        """
        if "joints_3d_cam" not in inputs:
            raise ValueError("Missing required Stage 3 input: joints_3d_cam.")
        if "transform_world_cam" not in inputs:
            raise ValueError("Missing required Stage 3 input: transform_world_cam.")

        joints_cam = np.asarray(inputs["joints_3d_cam"])
        transforms_world_cam = np.asarray(inputs["transform_world_cam"])
        if joints_cam.ndim != 3 or joints_cam.shape[1:] != (21, 3):
            raise ValueError(f"Expected joints_3d_cam shape (T, 21, 3), got {joints_cam.shape}")
        if joints_cam.shape[0] == 0:
            raise ValueError("Stage 3 requires at least one hand frame.")
        if transforms_world_cam.shape != (joints_cam.shape[0], 4, 4):
            raise ValueError(
                "Expected transform_world_cam shape "
                f"({joints_cam.shape[0]}, 4, 4), got {transforms_world_cam.shape}"
            )

        visible_joints = None
        if "visible_joints" in inputs:
            visible_joints = np.asarray(inputs["visible_joints"])
            if visible_joints.shape != (joints_cam.shape[0], 21):
                raise ValueError(
                    f"Expected visible_joints shape ({joints_cam.shape[0]}, 21), "
                    f"got {visible_joints.shape}"
                )
            if visible_joints.dtype != np.bool_:
                raise ValueError("visible_joints must be a boolean array.")

        contact_detected = np.zeros(joints_cam.shape[0], dtype=np.bool_)
        if "contact_detected" in inputs:
            contact_detected = np.asarray(inputs["contact_detected"])
            if contact_detected.shape != (joints_cam.shape[0],):
                raise ValueError(
                    f"Expected contact_detected shape ({joints_cam.shape[0]},), "
                    f"got {contact_detected.shape}"
                )
            if contact_detected.dtype != np.bool_:
                raise ValueError("contact_detected must be a boolean array.")

        joints_world = compensate_ego_motion(joints_cam, transforms_world_cam)
        transforms_world_ee = np.empty((len(joints_world), 4, 4), dtype=np.float64)
        gripper_openness = np.empty(len(joints_world), dtype=np.float64)
        previous_rotation: NDArray[np.float64] | None = None
        for frame_index, frame_joints in enumerate(joints_world):
            if visible_joints is not None and (
                not visible_joints[frame_index, 4] or not visible_joints[frame_index, 8]
            ):
                raise ValueError(
                    f"Cannot retarget frame {frame_index}: thumb tip or index tip is occluded."
                )
            transform_world_ee = compute_ee_pose(
                frame_joints,
                previous_rotation=previous_rotation,
            )
            transforms_world_ee[frame_index] = transform_world_ee
            previous_rotation = transform_world_ee[:3, :3]
            gripper_openness[frame_index] = compute_gripper_openness(
                frame_joints,
                min_aperture_m=self._config.gripper_min_aperture_m,
                max_aperture_m=self._config.gripper_max_aperture_m,
                contact_detected=bool(contact_detected[frame_index]),
            )

        orientations_xyzw = np.stack(
            [
                rotation_matrix_to_quaternion(transform[:3, :3])
                for transform in transforms_world_ee
            ]
        )
        orientations_xyzw = make_quaternion_sequence_continuous(orientations_xyzw)
        return {
            "joints_3d_world": joints_world,
            "transforms_world_ee": transforms_world_ee,
            "positions_m": transforms_world_ee[:, :3, 3].copy(),
            "orientations_xyzw": orientations_xyzw,
            "gripper_openness": gripper_openness,
            "actions_se3": compute_relative_se3_actions(transforms_world_ee),
        }

    def unload(self) -> None:
        """Stage 3 uses NumPy geometry only and has no model resources to release."""
