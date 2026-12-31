"""Convergence tests for reachable and out-of-reach Stage 4 trajectories."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ego2act.stages.s4_kinematic_solver import (
    evaluate_ik_feasibility,
    initialize_headless_mink,
    solve_trajectory_ik,
    validate_trajectory_collisions,
)


def _scene_path() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "robot_embodiments"
        / "franka_emika_panda"
        / "scene.xml"
    )


def test_reachable_panda_path_converges_over_ninety_five_percent() -> None:
    runtime = initialize_headless_mink(_scene_path())
    home_pose = runtime.configuration.get_transform_frame_to_world("hand", "body").as_matrix()
    targets = np.repeat(home_pose[np.newaxis, :, :], 20, axis=0)
    targets[:, :3, 3] += np.linspace(0.0, 0.02, 20)[:, np.newaxis] * np.array([1.0, 0.0, 0.0])

    result = solve_trajectory_ik(
        runtime,
        targets,
        np.arange(20, dtype=np.float64) / 30.0,
        max_iterations=30,
    )
    collision = validate_trajectory_collisions(runtime, result.joint_positions_rad)
    feasibility = evaluate_ik_feasibility(result, collision)

    assert float(np.mean(result.converged)) >= 0.95
    assert feasibility.is_valid


def test_out_of_reach_panda_path_is_rejected() -> None:
    runtime = initialize_headless_mink(_scene_path())
    home_pose = runtime.configuration.get_transform_frame_to_world("hand", "body").as_matrix()
    targets = np.repeat(home_pose[np.newaxis, :, :], 20, axis=0)
    targets[:, :3, 3] += np.array([2.0, 2.0, 2.0])

    result = solve_trajectory_ik(
        runtime,
        targets,
        np.arange(20, dtype=np.float64) / 30.0,
        max_iterations=30,
    )
    collision = validate_trajectory_collisions(runtime, result.joint_positions_rad)
    feasibility = evaluate_ik_feasibility(result, collision)

    assert float(np.mean(result.converged)) < 0.90
    assert not feasibility.is_valid
