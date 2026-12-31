"""Tests for Stage 4 trajectory smoothing and MuJoCo/Mink initialization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ego2act.stages.s4_kinematic_solver import (
    CollisionValidation,
    IKTrajectory,
    KinematicVerificationStage,
    align_human_workspace_to_robot,
    compute_adaptive_ik_damping,
    compute_smoothness_metrics,
    evaluate_ik_feasibility,
    get_cached_mujoco_model,
    initialize_headless_mink,
    jitter_reduction_percent,
    smooth_positions_bspline,
    smooth_positions_savgol,
    smooth_quaternions_slerp,
    solve_trajectory_ik,
    validate_trajectory_collisions,
)


def test_mujoco_model_cache_reuses_compiled_model_across_runtimes() -> None:
    scene_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "robot_embodiments"
        / "franka_emika_panda"
        / "scene.xml"
    )
    get_cached_mujoco_model.cache_clear()

    first = initialize_headless_mink(scene_path)
    second = initialize_headless_mink(scene_path)

    assert first.model is second.model
    assert first.data is not second.data
    assert get_cached_mujoco_model.cache_info().hits >= 1
    assert get_cached_mujoco_model.cache_info().misses == 1


def test_adaptive_ik_damping_clamps_and_increases_near_singularity() -> None:
    well_conditioned = np.diag([1.0, 0.8, 0.6, 0.4, 0.2, 0.15])
    near_singular = np.diag([1.0, 0.8, 0.6, 0.4, 0.2, 0.01])

    regular_damping = compute_adaptive_ik_damping(well_conditioned)
    singular_damping = compute_adaptive_ik_damping(near_singular)
    maximum_damping = compute_adaptive_ik_damping(np.zeros((6, 7)))

    assert regular_damping == pytest.approx(1e-4)
    assert regular_damping < singular_damping < maximum_damping
    assert maximum_damping == pytest.approx(0.1)


def test_adaptive_ik_damping_rejects_non_finite_jacobian() -> None:
    with pytest.raises(ValueError, match="finite numeric"):
        compute_adaptive_ik_damping(np.array([[np.nan]]))


def test_align_human_workspace_to_robot_composes_base_transform() -> None:
    human_poses = np.repeat(np.eye(4)[np.newaxis, :, :], 2, axis=0)
    human_poses[:, :3, 3] = [[0.1, 0.2, 0.3], [0.2, 0.1, 0.4]]
    robot_from_human = np.eye(4)
    robot_from_human[:3, 3] = [0.4, -0.2, 0.1]

    aligned = align_human_workspace_to_robot(human_poses, robot_from_human)

    np.testing.assert_allclose(
        aligned[:, :3, 3],
        [[0.5, 0.0, 0.4], [0.6, -0.1, 0.5]],
    )
    np.testing.assert_allclose(aligned[:, 3, :], np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)))


def test_align_human_workspace_rejects_malformed_trajectory() -> None:
    with pytest.raises(ValueError, match="T>=1"):
        align_human_workspace_to_robot(np.empty((0, 4, 4)), np.eye(4))


def test_bspline_smooths_positions_and_preserves_endpoint_accuracy() -> None:
    times = np.linspace(0.0, 1.0, 60)
    clean = np.column_stack(
        (
            np.sin(2.0 * np.pi * times),
            np.cos(2.0 * np.pi * times),
            0.1 * times,
        )
    )
    rng = np.random.default_rng(45)
    noisy = clean + rng.normal(0.0, 0.003, size=clean.shape)

    smoothed = smooth_positions_bspline(
        noisy,
        times,
        smoothing_factor=0.002,
    )

    assert smoothed.shape == (60, 3)
    assert smoothed.dtype == np.float64
    assert np.max(np.abs(smoothed - clean)) < 0.005
    np.testing.assert_allclose(smoothed[0], clean[0], atol=0.01)
    np.testing.assert_allclose(smoothed[-1], clean[-1], atol=0.01)


def test_savgol_fallback_handles_short_episode() -> None:
    positions = np.linspace([0.0, 0.0, 0.0], [0.1, 0.2, 0.3], 12)
    positions[5] += [0.01, -0.01, 0.02]

    smoothed = smooth_positions_savgol(
        positions,
        window_length=5,
        polyorder=2,
    )

    assert smoothed.shape == (12, 3)
    assert smoothed.dtype == np.float64
    assert np.isfinite(smoothed).all()
    assert np.max(np.abs(smoothed - positions)) < 0.02


def test_slerp_low_pass_smooths_quaternion_sequence() -> None:
    times = np.linspace(0.0, 2.0, 30)
    angles = 0.25 * np.sin(times)
    quaternions = np.column_stack(
        (
            np.zeros(30),
            np.zeros(30),
            np.sin(angles / 2.0),
            np.cos(angles / 2.0),
        )
    )

    smoothed = smooth_quaternions_slerp(
        quaternions,
        times,
        cutoff_hz=6.0,
    )

    assert smoothed.shape == (30, 4)
    assert smoothed.dtype == np.float64
    np.testing.assert_allclose(np.linalg.norm(smoothed, axis=1), 1.0, atol=1e-12)


def test_smoothness_metrics_and_jitter_reduction() -> None:
    times = np.linspace(0.0, 2.0, 200)
    clean = np.column_stack(
        (
            np.sin(times),
            np.cos(times),
            0.05 * times,
        )
    )
    rng = np.random.default_rng(49)
    noisy = clean + rng.normal(0.0, 0.003, size=clean.shape)
    smoothed = smooth_positions_bspline(noisy, times, smoothing_factor=0.005)

    noisy_metrics = compute_smoothness_metrics(noisy, times)
    smoothed_metrics = compute_smoothness_metrics(smoothed, times)
    reduction = jitter_reduction_percent(noisy_metrics, smoothed_metrics)
    deviation = float(np.max(np.linalg.norm(smoothed - clean, axis=1)))

    assert noisy_metrics.acceleration_rms_m_s2 >= 0.0
    assert smoothed_metrics.acceleration_rms_m_s2 >= 0.0
    assert reduction > 70.0
    assert deviation < 0.005


def test_headless_mink_runtime_initializes_panda_home_keyframe() -> None:
    scene_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "robot_embodiments"
        / "franka_emika_panda"
        / "scene.xml"
    )

    runtime = initialize_headless_mink(scene_path)

    assert runtime.model.njnt == 9
    assert runtime.model.nu == 8
    assert runtime.configuration.model is runtime.model
    assert runtime.configuration.data is runtime.data
    assert runtime.frame_task.frame_name == "hand"
    assert runtime.frame_task.frame_type == "body"
    assert len(runtime.collision_limit.geom_id_pairs) > 0
    assert np.isfinite(runtime.configuration.data.qpos).all()


def test_kinematic_verification_stage_exports_task_and_joint_metadata() -> None:
    stage = KinematicVerificationStage()
    stage.load_model()
    assert stage._runtime is not None
    home_pose = (
        stage._runtime.configuration.get_transform_frame_to_world("hand", "body").as_matrix()
    )
    targets = np.repeat(home_pose[np.newaxis, :, :], 2, axis=0)

    outputs = stage.run(
        {
            "episode_id": "episode-57",
            "source_video": "sample.mp4",
            "fps": 30.0,
            "timestamps_s": np.array([0.0, 1.0 / 30.0]),
            "transforms_robot_ee": targets,
        }
    )

    assert outputs["task_space_trajectory"].timestamps_s.shape == (2,)
    assert outputs["robot_action"].joint_positions_rad.shape == (2, 7)
    assert outputs["ik_trajectory"].joint_positions_rad.shape == (2, 7)
    assert outputs["episode_metadata"].episode_id == "episode-57"
    assert outputs["episode_metadata"].robot_embodiment == "franka_emika_panda"
    stage.unload()
    assert stage._runtime is None


def test_iterative_ik_warm_starts_each_frame_and_tracks_pose() -> None:
    scene_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "robot_embodiments"
        / "franka_emika_panda"
        / "scene.xml"
    )
    runtime = initialize_headless_mink(scene_path)
    home_pose = runtime.configuration.get_transform_frame_to_world("hand", "body").as_matrix()
    targets = np.repeat(home_pose[np.newaxis, :, :], 3, axis=0)
    targets[1:, 0, 3] += [0.01, 0.02]

    result = solve_trajectory_ik(runtime, targets, np.array([0.0, 0.1, 0.2]))

    assert result.joint_positions_rad.shape == (3, 7)
    assert result.position_errors_m.shape == (3,)
    assert result.converged.all()
    assert np.max(result.position_errors_m) <= 0.01
    assert not np.array_equal(result.joint_positions_rad[0], result.joint_positions_rad[-1])


def test_adaptive_ik_damping_increases_for_near_singular_panda_pose() -> None:
    scene_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "robot_embodiments"
        / "franka_emika_panda"
        / "scene.xml"
    )
    runtime = initialize_headless_mink(scene_path)
    home_jacobian = runtime.configuration.get_frame_jacobian("hand", "body")[:, :7]
    home_damping = compute_adaptive_ik_damping(home_jacobian)

    near_singular_q = runtime.data.qpos.copy()
    near_singular_q[:7] = [-2.00195, -0.34756, -0.97109, -0.45998, -0.07696, 0.83526, -1.22381]
    runtime.configuration.update(near_singular_q)
    near_singular_jacobian = runtime.configuration.get_frame_jacobian("hand", "body")[:, :7]
    near_singular_damping = compute_adaptive_ik_damping(near_singular_jacobian)

    assert near_singular_damping > home_damping
    assert near_singular_damping <= 0.1


def test_iterative_ik_rejects_non_increasing_timestamps() -> None:
    scene_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "robot_embodiments"
        / "franka_emika_panda"
        / "scene.xml"
    )
    runtime = initialize_headless_mink(scene_path)

    with pytest.raises(ValueError, match="strictly increasing"):
        solve_trajectory_ik(
            runtime,
            np.repeat(np.eye(4)[np.newaxis, :, :], 2, axis=0),
            np.array([0.0, 0.0]),
        )


def test_collision_validator_classifies_home_self_and_floor_contacts() -> None:
    scene_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "robot_embodiments"
        / "franka_emika_panda"
        / "scene.xml"
    )
    runtime = initialize_headless_mink(scene_path)
    home = runtime.data.qpos[:7].copy()
    self_collision_pose = np.array(
        [1.53556, 0.47496, 0.31047, -1.39306, -1.13603, 0.09868, -0.36670]
    )
    floor_penetration_pose = np.array(
        [-1.05961, 1.59674, -1.21155, -1.52560, -1.41408, 3.51138, -1.94346]
    )

    report = validate_trajectory_collisions(
        runtime,
        np.stack([home, self_collision_pose, floor_penetration_pose]),
    )

    assert report.contact_count.shape == (3,)
    assert not report.self_collision[0]
    assert not report.table_penetration[0]
    assert report.self_collision[1]
    assert not report.table_penetration[1]
    assert not report.self_collision[2]
    assert report.table_penetration[2]
    assert not report.is_valid


def test_ik_feasibility_scores_episode_at_configured_thresholds() -> None:
    ik = IKTrajectory(
        joint_positions_rad=np.zeros((10, 7)),
        position_errors_m=np.full(10, 0.001),
        orientation_errors_rad=np.zeros(10),
        converged=np.array([True] * 9 + [False]),
    )
    collisions = CollisionValidation(
        self_collision=np.zeros(10, dtype=np.bool_),
        table_penetration=np.zeros(10, dtype=np.bool_),
        contact_count=np.zeros(10, dtype=np.int64),
    )

    report = evaluate_ik_feasibility(ik, collisions)

    assert report.convergence_ratio == 0.9
    assert report.is_valid
    assert report.feasibility_score > 0.8
    assert report.rejection_reasons == ()


@pytest.mark.parametrize(
    ("converged_count", "position_error_m", "expected_reason"),
    [
        (8, 0.001, "ik_convergence_below_threshold"),
        (10, 0.016, "position_error_above_threshold"),
    ],
)
def test_ik_feasibility_rejects_low_convergence_or_high_error(
    converged_count: int,
    position_error_m: float,
    expected_reason: str,
) -> None:
    frame_count = 10
    ik = IKTrajectory(
        joint_positions_rad=np.zeros((frame_count, 7)),
        position_errors_m=np.full(frame_count, position_error_m),
        orientation_errors_rad=np.zeros(frame_count),
        converged=np.array([True] * converged_count + [False] * (frame_count - converged_count)),
    )
    collisions = CollisionValidation(
        self_collision=np.zeros(frame_count, dtype=np.bool_),
        table_penetration=np.zeros(frame_count, dtype=np.bool_),
        contact_count=np.zeros(frame_count, dtype=np.int64),
    )

    report = evaluate_ik_feasibility(ik, collisions)

    assert not report.is_valid
    assert report.feasibility_score == 0.0
    assert expected_reason in report.rejection_reasons


@pytest.mark.parametrize(
    ("positions", "message"),
    [
        (np.zeros((1, 3)), "T>=2"),
        (np.zeros((2, 2)), "T>=2"),
        (np.array([[0.0, 0.0, np.nan], [1.0, 0.0, 0.0]]), "finite"),
    ],
)
def test_smooth_positions_rejects_invalid_input(
    positions: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        smooth_positions_bspline(positions)
    with pytest.raises(ValueError, match=message):
        smooth_positions_savgol(positions)
