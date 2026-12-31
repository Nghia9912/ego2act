"""Stage 4 trajectory smoothing and MuJoCo/Mink IK runtime helpers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mink
import mujoco
import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import make_smoothing_spline
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp

from ego2act.core.config import Stage4KinematicsConfig
from ego2act.core.entities import EpisodeMetadata, RobotAction, SE3Trajectory
from ego2act.core.interfaces import PipelineStage
from ego2act.core.rotations import (
    make_quaternion_sequence_continuous,
    rotation_matrix_to_quaternion,
)
from ego2act.core.se3 import compose_transforms


@dataclass(frozen=True, slots=True)
class SmoothnessMetrics:
    """RMS magnitudes for first, second, and third trajectory derivatives."""

    velocity_rms_m_s: float
    acceleration_rms_m_s2: float
    jerk_rms_m_s3: float

    @property
    def jitter_reduction_percent(self) -> float:
        """No-op compatibility metric; use paired metrics for jitter reduction."""
        return 0.0


@dataclass(frozen=True, slots=True)
class KinematicRuntime:
    """Initialized headless MuJoCo and Mink runtime objects."""

    model: mujoco.MjModel
    data: mujoco.MjData
    configuration: mink.Configuration
    frame_task: mink.FrameTask
    posture_task: mink.PostureTask
    configuration_limit: mink.ConfigurationLimit
    velocity_limit: mink.VelocityLimit
    collision_limit: mink.CollisionAvoidanceLimit


@dataclass(frozen=True, slots=True)
class IKTrajectory:
    """Per-frame Panda arm solutions and end-effector tracking errors."""

    joint_positions_rad: NDArray[np.float64]
    position_errors_m: NDArray[np.float64]
    orientation_errors_rad: NDArray[np.float64]
    converged: NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class CollisionValidation:
    """MuJoCo contact classification for each IK frame."""

    self_collision: NDArray[np.bool_]
    table_penetration: NDArray[np.bool_]
    contact_count: NDArray[np.int64]

    @property
    def is_valid(self) -> bool:
        return not bool(np.any(self.self_collision) or np.any(self.table_penetration))


@dataclass(frozen=True, slots=True)
class IKFeasibilityReport:
    """Trajectory-level feasibility score and episode filtering decision."""

    convergence_ratio: float
    mean_position_error_m: float
    max_position_error_m: float
    feasibility_score: float
    is_valid: bool
    rejection_reasons: tuple[str, ...]


class KinematicVerificationStage(PipelineStage):
    """Run smoothing/IK verification and export task- and joint-space metadata."""

    def __init__(self, config: Stage4KinematicsConfig | None = None) -> None:
        self._config = config or Stage4KinematicsConfig()
        self._runtime: KinematicRuntime | None = None

    @property
    def name(self) -> str:
        return "s4_kinematic_verification"

    def load_model(self) -> None:
        self._runtime = initialize_headless_mink(self._config.mjcf_path)

    def run(self, inputs: dict[str, object]) -> dict[str, object]:
        if self._runtime is None:
            raise RuntimeError("KinematicVerificationStage.load_model() must be called first.")
        if "transforms_robot_ee" not in inputs:
            raise ValueError("Missing required Stage 4 input: transforms_robot_ee.")

        transforms = np.asarray(inputs["transforms_robot_ee"])
        if transforms.ndim != 3 or transforms.shape[0] == 0 or transforms.shape[1:] != (4, 4):
            raise ValueError(
                f"transforms_robot_ee must have shape (T>=1, 4, 4), got {transforms.shape}"
            )
        timestamps = np.asarray(
            inputs.get("timestamps_s", np.arange(len(transforms), dtype=np.float64))
        )
        ik = solve_trajectory_ik(self._runtime, transforms, timestamps)
        collision = validate_trajectory_collisions(
            self._runtime,
            ik.joint_positions_rad,
        )
        feasibility = evaluate_ik_feasibility(
            ik,
            collision,
            self._config,
        )
        episode_id = str(inputs.get("episode_id", "episode"))
        source_video = str(inputs.get("source_video", ""))
        fps_value = inputs.get("fps", 30.0)
        if not isinstance(fps_value, (int, float, np.floating)):
            raise ValueError("fps must be a positive numeric value.")
        fps = float(fps_value)
        positions = np.asarray([transform[:3, 3] for transform in transforms], dtype=np.float32)
        orientations = np.stack(
            [
                rotation_matrix_to_quaternion(transform[:3, :3])
                for transform in transforms
            ]
        ).astype(np.float32)
        gripper = np.asarray(
            inputs.get("gripper_openness", np.ones(len(transforms))),
            dtype=np.float32,
        )
        trajectory = SE3Trajectory(
            timestamps_s=timestamps.astype(np.float64),
            positions_m=positions,
            orientations_xyzw=orientations,
            gripper_openness=gripper,
        )
        robot_action = RobotAction(
            proprio_state=np.asarray(
                ik.joint_positions_rad,
                dtype=np.float32,
            ),
            actions_7d=np.column_stack(
                (
                    trajectory.positions_m,
                    trajectory.orientations_xyzw,
                )
            ).astype(np.float32),
            joint_positions_rad=ik.joint_positions_rad.astype(np.float32),
        )
        metadata = EpisodeMetadata(
            episode_id=episode_id,
            source_video=source_video,
            fps=fps,
            num_frames=len(transforms),
            robot_embodiment=self._config.robot_embodiment,
            ik_convergence_ratio=feasibility.convergence_ratio,
            mean_position_error_m=feasibility.mean_position_error_m,
            has_self_collision=bool(np.any(collision.self_collision)),
            is_valid=feasibility.is_valid,
        )
        return {
            "task_space_trajectory": trajectory,
            "robot_action": robot_action,
            "ik_trajectory": ik,
            "collision_validation": collision,
            "feasibility_report": feasibility,
            "episode_metadata": metadata,
        }

    def unload(self) -> None:
        self._runtime = None


def compute_adaptive_ik_damping(
    jacobian: NDArray[np.floating],
    *,
    minimum_damping: float = 1e-4,
    maximum_damping: float = 0.1,
    singularity_threshold: float = 0.1,
) -> float:
    """Increase bounded LM damping as the task Jacobian approaches singularity."""
    matrix = np.asarray(jacobian)
    if matrix.ndim != 2 or min(matrix.shape) == 0:
        raise ValueError(f"jacobian must be a non-empty 2D array, got {matrix.shape}")
    if not np.issubdtype(matrix.dtype, np.number) or not np.isfinite(matrix).all():
        raise ValueError("jacobian must contain only finite numeric values.")
    if (
        not np.isfinite(minimum_damping)
        or not np.isfinite(maximum_damping)
        or minimum_damping <= 0
        or maximum_damping < minimum_damping
    ):
        raise ValueError("damping bounds must be finite, positive, and ordered.")
    if not np.isfinite(singularity_threshold) or singularity_threshold <= 0:
        raise ValueError("singularity_threshold must be a finite positive value.")

    smallest_singular_value = float(np.linalg.svd(matrix, compute_uv=False)[-1])
    singularity = float(
        np.clip(1.0 - smallest_singular_value / singularity_threshold, 0.0, 1.0)
    )
    return float(minimum_damping + singularity * (maximum_damping - minimum_damping))


def align_human_workspace_to_robot(
    transforms_human_ee: NDArray[np.floating],
    transform_robot_human: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Express human-frame end-effector poses in the robot-base frame."""
    transforms = np.asarray(transforms_human_ee)
    if transforms.ndim != 3 or transforms.shape[0] == 0 or transforms.shape[1:] != (4, 4):
        raise ValueError(
            f"transforms_human_ee must have shape (T>=1, 4, 4), got {transforms.shape}"
        )
    return np.stack(
        [compose_transforms(transform_robot_human, transform) for transform in transforms]
    )


def evaluate_ik_feasibility(
    ik_trajectory: IKTrajectory,
    collisions: CollisionValidation,
    config: Stage4KinematicsConfig | None = None,
) -> IKFeasibilityReport:
    """Score and reject IK episodes that miss convergence or safety thresholds."""
    settings = config or Stage4KinematicsConfig()
    converged = np.asarray(ik_trajectory.converged)
    position_errors = np.asarray(ik_trajectory.position_errors_m)
    self_collisions = np.asarray(collisions.self_collision)
    table_penetrations = np.asarray(collisions.table_penetration)
    contact_counts = np.asarray(collisions.contact_count)
    frame_count = len(converged)
    if frame_count == 0 or converged.shape != (frame_count,):
        raise ValueError("IK trajectory must contain at least one convergence result.")
    if position_errors.shape != (frame_count,):
        raise ValueError("Position errors must have one value per IK frame.")
    if (
        self_collisions.shape != (frame_count,)
        or table_penetrations.shape != (frame_count,)
        or contact_counts.shape != (frame_count,)
    ):
        raise ValueError("Collision report must contain one result per IK frame.")
    if (
        not np.issubdtype(converged.dtype, np.bool_)
        or not np.issubdtype(self_collisions.dtype, np.bool_)
        or not np.issubdtype(table_penetrations.dtype, np.bool_)
    ):
        raise ValueError("Convergence and collision masks must be boolean arrays.")
    if (
        not np.issubdtype(position_errors.dtype, np.number)
        or not np.isfinite(position_errors).all()
        or np.any(position_errors < 0)
    ):
        raise ValueError("Position errors must contain finite non-negative values.")

    convergence_ratio = float(np.mean(converged))
    mean_position_error = float(np.mean(position_errors))
    max_position_error = float(np.max(position_errors))
    reasons: list[str] = []
    if convergence_ratio < settings.min_ik_convergence_ratio:
        reasons.append("ik_convergence_below_threshold")
    if max_position_error > settings.max_position_error_m:
        reasons.append("position_error_above_threshold")
    if np.any(table_penetrations):
        reasons.append("table_penetration")
    if settings.reject_self_collision and np.any(self_collisions):
        reasons.append("self_collision")

    score = convergence_ratio * max(
        0.0, 1.0 - mean_position_error / settings.max_position_error_m
    )
    if reasons:
        score = 0.0
    return IKFeasibilityReport(
        convergence_ratio=convergence_ratio,
        mean_position_error_m=mean_position_error,
        max_position_error_m=max_position_error,
        feasibility_score=float(score),
        is_valid=not reasons,
        rejection_reasons=tuple(reasons),
    )


def validate_trajectory_collisions(
    runtime: KinematicRuntime,
    joint_positions_rad: NDArray[np.floating],
    *,
    floor_geom_name: str = "floor",
    penetration_tolerance_m: float = 1e-4,
) -> CollisionValidation:
    """Check Panda self-collision and floor penetration for each arm configuration."""
    joints = np.asarray(joint_positions_rad)
    if joints.ndim != 2 or joints.shape[0] == 0 or joints.shape[1] != 7:
        raise ValueError(f"joint_positions_rad must have shape (T>=1, 7), got {joints.shape}")
    if not np.issubdtype(joints.dtype, np.number) or not np.isfinite(joints).all():
        raise ValueError("joint_positions_rad must contain only finite numeric values.")
    if (
        isinstance(penetration_tolerance_m, bool)
        or not np.isfinite(penetration_tolerance_m)
        or penetration_tolerance_m < 0
    ):
        raise ValueError("penetration_tolerance_m must be a finite non-negative number.")
    floor_geom_id = mujoco.mj_name2id(
        runtime.model,
        mujoco.mjtObj.mjOBJ_GEOM,
        floor_geom_name,
    )
    if floor_geom_id < 0:
        raise ValueError(f"MuJoCo model does not define floor geometry {floor_geom_name!r}.")

    self_collision = np.zeros(len(joints), dtype=np.bool_)
    table_penetration = np.zeros(len(joints), dtype=np.bool_)
    contact_count = np.zeros(len(joints), dtype=np.int64)
    for frame_index, arm_joints in enumerate(joints):
        runtime.data.qpos[:7] = arm_joints
        mujoco.mj_forward(runtime.model, runtime.data)
        contact_count[frame_index] = runtime.data.ncon
        for contact_index in range(runtime.data.ncon):
            contact = runtime.data.contact[contact_index]
            if contact.dist >= -penetration_tolerance_m:
                continue
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)
            if floor_geom_id in (geom1, geom2):
                table_penetration[frame_index] = True
            elif (
                runtime.model.geom_group[geom1] == 3
                and runtime.model.geom_group[geom2] == 3
            ):
                self_collision[frame_index] = True

    return CollisionValidation(
        self_collision=self_collision,
        table_penetration=table_penetration,
        contact_count=contact_count,
    )


def solve_trajectory_ik(
    runtime: KinematicRuntime,
    transforms_robot_ee: NDArray[np.floating],
    timestamps_s: NDArray[np.floating],
    *,
    max_iterations: int = 30,
    position_tolerance_m: float = 0.01,
    orientation_tolerance_rad: float = 0.1,
    solver: str = "daqp",
) -> IKTrajectory:
    """Solve a trajectory with warm-started differential IK at each frame."""
    transforms = np.asarray(transforms_robot_ee)
    if transforms.ndim != 3 or transforms.shape[0] == 0 or transforms.shape[1:] != (4, 4):
        raise ValueError(
            f"transforms_robot_ee must have shape (T>=1, 4, 4), got {transforms.shape}"
        )
    times = np.asarray(timestamps_s)
    if times.shape != (transforms.shape[0],) or not np.issubdtype(times.dtype, np.number):
        raise ValueError(
            f"timestamps_s must have shape ({transforms.shape[0]},), got {times.shape}"
        )
    times = times.astype(np.float64, copy=False)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("timestamps_s must contain finite strictly increasing values.")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, (int, np.integer)):
        raise ValueError("max_iterations must be a positive integer.")
    if max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")
    if (
        not np.isfinite(position_tolerance_m)
        or position_tolerance_m <= 0
        or not np.isfinite(orientation_tolerance_rad)
        or orientation_tolerance_rad <= 0
    ):
        raise ValueError("IK tolerances must be finite positive values.")

    validated_transforms = np.stack([compose_transforms(transform) for transform in transforms])
    intervals = np.diff(times)
    default_dt = float(np.median(intervals)) if intervals.size else 1.0 / 30.0
    joint_positions = np.empty((len(times), 7), dtype=np.float64)
    position_errors = np.empty(len(times), dtype=np.float64)
    orientation_errors = np.empty(len(times), dtype=np.float64)
    converged = np.zeros(len(times), dtype=np.bool_)
    runtime.posture_task.set_target_from_configuration(runtime.configuration)
    limits = [
        runtime.configuration_limit,
        runtime.velocity_limit,
        runtime.collision_limit,
    ]

    for frame_index, target in enumerate(validated_transforms):
        runtime.frame_task.set_target(mink.SE3.from_matrix(target))
        dt = float(times[frame_index] - times[frame_index - 1]) if frame_index else default_dt
        for _ in range(int(max_iterations)):
            actual = runtime.configuration.get_transform_frame_to_world("hand", "body").as_matrix()
            position_error = float(np.linalg.norm(target[:3, 3] - actual[:3, 3]))
            relative_rotation = actual[:3, :3].T @ target[:3, :3]
            orientation_error = float(Rotation.from_matrix(relative_rotation).magnitude())
            if (
                position_error <= position_tolerance_m
                and orientation_error <= orientation_tolerance_rad
            ):
                converged[frame_index] = True
                break
            arm_jacobian = runtime.configuration.get_frame_jacobian("hand", "body")[:, :7]
            damping = compute_adaptive_ik_damping(arm_jacobian)
            try:
                velocity = mink.solve_ik(
                    runtime.configuration,
                    [runtime.frame_task, runtime.posture_task],
                    dt,
                    solver=solver,
                    damping=damping,
                    limits=limits,
                )
            except mink.NoSolutionFound:
                break
            runtime.configuration.integrate_inplace(velocity, dt)
        actual = runtime.configuration.get_transform_frame_to_world("hand", "body").as_matrix()
        position_errors[frame_index] = float(np.linalg.norm(target[:3, 3] - actual[:3, 3]))
        relative_rotation = actual[:3, :3].T @ target[:3, :3]
        orientation_errors[frame_index] = float(Rotation.from_matrix(relative_rotation).magnitude())
        converged[frame_index] = (
            position_errors[frame_index] <= position_tolerance_m
            and orientation_errors[frame_index] <= orientation_tolerance_rad
        )
        joint_positions[frame_index] = runtime.data.qpos[:7]

    return IKTrajectory(
        joint_positions_rad=joint_positions,
        position_errors_m=position_errors,
        orientation_errors_rad=orientation_errors,
        converged=converged,
    )


def smooth_positions_bspline(
    positions_m: NDArray[np.floating],
    timestamps_s: NDArray[np.floating] | None = None,
    *,
    smoothing_factor: float = 0.002,
) -> NDArray[np.float64]:
    """Smooth a 3D trajectory with a cubic smoothing spline."""
    positions = np.asarray(positions_m)
    if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] < 2:
        raise ValueError(f"positions_m must have shape (T>=2, 3), got {positions.shape}")
    if not np.issubdtype(positions.dtype, np.number) or not np.isfinite(positions).all():
        raise ValueError("positions_m must contain only finite numeric values.")
    if (
        isinstance(smoothing_factor, bool)
        or not np.isfinite(smoothing_factor)
        or smoothing_factor < 0
    ):
        raise ValueError("smoothing_factor must be a finite non-negative number.")

    num_steps = positions.shape[0]
    if timestamps_s is None:
        times = np.arange(num_steps, dtype=np.float64)
    else:
        times = np.asarray(timestamps_s)
        if times.shape != (num_steps,) or not np.issubdtype(times.dtype, np.number):
            raise ValueError(f"timestamps_s must have shape ({num_steps},), got {times.shape}")
        times = times.astype(np.float64, copy=False)
        if not np.isfinite(times).all():
            raise ValueError("timestamps_s must contain only finite values.")
        if np.any(np.diff(times) <= 0):
            raise ValueError("timestamps_s must be strictly increasing.")

    lam = float(smoothing_factor) * 5e-4
    return np.asarray(
        make_smoothing_spline(times, positions.astype(np.float64, copy=False), lam=lam)(times),
        dtype=np.float64,
    )


def smooth_positions_savgol(
    positions_m: NDArray[np.floating],
    *,
    window_length: int = 5,
    polyorder: int = 2,
) -> NDArray[np.float64]:
    """Smooth a 3D trajectory using Savitzky-Golay filtering."""
    positions = np.asarray(positions_m)
    if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] < 2:
        raise ValueError(f"positions_m must have shape (T>=2, 3), got {positions.shape}")
    if not np.issubdtype(positions.dtype, np.number) or not np.isfinite(positions).all():
        raise ValueError("positions_m must contain only finite numeric values.")
    if isinstance(window_length, bool) or not isinstance(window_length, (int, np.integer)):
        raise ValueError("window_length must be an integer.")
    if isinstance(polyorder, bool) or not isinstance(polyorder, (int, np.integer)):
        raise ValueError("polyorder must be an integer.")
    window = int(window_length)
    order = int(polyorder)
    if window % 2 == 0:
        raise ValueError("window_length must be odd.")
    if window > positions.shape[0]:
        window = positions.shape[0] if positions.shape[0] % 2 else positions.shape[0] - 1
    if window < 3:
        window = 3
    if order >= window:
        order = window - 1
    return np.asarray(
        savgol_filter(
            positions.astype(np.float64, copy=False),
            window_length=window,
            polyorder=order,
            axis=0,
            mode="interp",
        ),
        dtype=np.float64,
    )


def smooth_quaternions_slerp(
    quaternions_xyzw: NDArray[np.floating],
    timestamps_s: NDArray[np.floating] | None = None,
    *,
    cutoff_hz: float = 6.0,
) -> NDArray[np.float64]:
    """Apply a low-pass SLERP filter to adjacent orientation quaternions."""
    quaternions = np.asarray(quaternions_xyzw)
    if quaternions.ndim != 2 or quaternions.shape[1] != 4 or quaternions.shape[0] < 2:
        raise ValueError(
            f"quaternions_xyzw must have shape (T>=2, 4), got {quaternions.shape}"
        )
    if not np.issubdtype(quaternions.dtype, np.number) or not np.isfinite(quaternions).all():
        raise ValueError("quaternions_xyzw must contain only finite numeric values.")
    if isinstance(cutoff_hz, bool) or not np.isfinite(cutoff_hz) or cutoff_hz <= 0:
        raise ValueError("cutoff_hz must be a finite positive number.")

    num_steps = quaternions.shape[0]
    if timestamps_s is None:
        times = np.arange(num_steps, dtype=np.float64)
    else:
        times = np.asarray(timestamps_s)
        if times.shape != (num_steps,) or not np.issubdtype(times.dtype, np.number):
            raise ValueError(f"timestamps_s must have shape ({num_steps},), got {times.shape}")
        times = times.astype(np.float64, copy=False)
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("timestamps_s must contain finite strictly increasing values.")

    continuous = make_quaternion_sequence_continuous(quaternions)
    norms = np.linalg.norm(continuous, axis=1)
    continuous = continuous / norms[:, np.newaxis]
    filtered = continuous.copy()
    for frame_index in range(1, num_steps):
        dt = float(times[frame_index] - times[frame_index - 1])
        if dt <= 0:
            raise ValueError("timestamps_s must be strictly increasing.")
        alpha = 1.0 - np.exp(-2.0 * np.pi * float(cutoff_hz) * dt)
        alpha = float(np.clip(alpha, 0.0, 1.0))
        slerp = Slerp(
            np.array([0.0, 1.0]),
            Rotation.from_quat(
                np.stack([filtered[frame_index - 1], continuous[frame_index]])
            ),
        )
        filtered[frame_index] = slerp([alpha])[0].as_quat()

    return make_quaternion_sequence_continuous(filtered)


def compute_smoothness_metrics(
    positions_m: NDArray[np.floating],
    timestamps_s: NDArray[np.floating],
) -> SmoothnessMetrics:
    """Compute RMS velocity, acceleration, and jerk for a 3D trajectory."""
    positions = np.asarray(positions_m)
    times = np.asarray(timestamps_s)
    if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] < 2:
        raise ValueError(f"positions_m must have shape (T>=2, 3), got {positions.shape}")
    if times.shape != (positions.shape[0],) or not np.issubdtype(times.dtype, np.number):
        raise ValueError(f"timestamps_s must have shape ({positions.shape[0]},), got {times.shape}")
    if not np.issubdtype(positions.dtype, np.number) or not np.isfinite(positions).all():
        raise ValueError("positions_m must contain only finite numeric values.")
    times = times.astype(np.float64, copy=False)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("timestamps_s must contain finite strictly increasing values.")

    coordinates = positions.astype(np.float64, copy=False)
    velocity = np.gradient(coordinates, times, axis=0, edge_order=1)
    acceleration = np.gradient(velocity, times, axis=0, edge_order=1)
    jerk = np.gradient(acceleration, times, axis=0, edge_order=1)

    def rms(vector: NDArray[np.float64]) -> float:
        magnitudes = np.linalg.norm(vector, axis=1)
        return float(np.sqrt(np.mean(magnitudes * magnitudes)))

    return SmoothnessMetrics(
        velocity_rms_m_s=rms(velocity),
        acceleration_rms_m_s2=rms(acceleration),
        jerk_rms_m_s3=rms(jerk),
    )


def jitter_reduction_percent(
    noisy_metrics: SmoothnessMetrics,
    smoothed_metrics: SmoothnessMetrics,
) -> float:
    """Calculate acceleration-derivative jitter reduction between two trajectories."""
    if noisy_metrics.acceleration_rms_m_s2 <= 0:
        raise ValueError("noisy acceleration RMS must be positive.")
    return float(
        100.0
        * (1.0 - smoothed_metrics.acceleration_rms_m_s2 / noisy_metrics.acceleration_rms_m_s2)
    )


@lru_cache(maxsize=16)
def get_cached_mujoco_model(mjcf_path: Path) -> mujoco.MjModel:
    """Compile and cache a MuJoCo model by resolved MJCF path."""
    path = mjcf_path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"MuJoCo MJCF model not found: {path}")
    return mujoco.MjModel.from_xml_path(str(path))


def initialize_headless_mink(
    mjcf_path: str | Path,
) -> KinematicRuntime:
    """Load a Panda MJCF and initialize a headless Mink configuration."""
    path = Path(mjcf_path)
    if not path.is_file():
        raise FileNotFoundError(f"MuJoCo MJCF model not found: {path}")
    model = get_cached_mujoco_model(path)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id < 0:
        raise ValueError("MuJoCo model must define a 'home' keyframe.")

    configuration = mink.Configuration(model)
    configuration.update_from_keyframe("home")
    frame_task = mink.FrameTask(
        "hand",
        frame_type="body",
        position_cost=1.0,
        orientation_cost=0.5,
    )
    posture_task = mink.PostureTask(model, cost=0.1)
    configuration_limit = mink.ConfigurationLimit(model, gain=0.95)
    velocity_limit = mink.VelocityLimit(
        model,
        velocities={
            **{f"joint{joint}": 2.175 for joint in range(1, 8)},
            "finger_joint1": 0.2,
            "finger_joint2": 0.2,
        },
    )
    collision_geom_ids = [
        geom_id for geom_id in range(model.ngeom) if model.geom_group[geom_id] == 3
    ]
    if not collision_geom_ids:
        raise ValueError("MuJoCo model must define collision geometries in group 3.")
    collision_limit = mink.CollisionAvoidanceLimit(
        model,
        geom_pairs=[(collision_geom_ids, collision_geom_ids)],
    )
    return KinematicRuntime(
        model=model,
        data=configuration.data,
        configuration=configuration,
        frame_task=frame_task,
        posture_task=posture_task,
        configuration_limit=configuration_limit,
        velocity_limit=velocity_limit,
        collision_limit=collision_limit,
    )
