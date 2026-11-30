"""Tests for the deterministic synthetic pick-and-place episode generator."""

from __future__ import annotations

import numpy as np
import pytest

from ego2act.simulation import generate_synthetic_pick_and_place


def test_synthetic_episode_contains_camera_motion_and_grasp_sequence() -> None:
    episode = generate_synthetic_pick_and_place(num_frames=60, fps=20.0)

    assert len(episode.frames) == len(episode.hand_observations) == 60
    assert episode.frames[-1].timestamp_s == pytest.approx(59 / 20.0)
    assert all(frame.camera_pose is not None for frame in episode.frames)
    assert any(hand.in_contact for hand in episode.hand_observations)
    assert not episode.hand_observations[0].in_contact
    assert not episode.hand_observations[-1].in_contact

    camera_poses = np.stack([frame.camera_pose.transform_world_cam for frame in episode.frames])
    assert np.std(camera_poses[:, 0, 3]) > 0.0
    assert np.std(camera_poses[:, 0, 2]) > 0.0
    assert all(hand.joints_3d_cam.shape == (21, 3) for hand in episode.hand_observations)


def test_synthetic_episode_is_deterministic() -> None:
    first = generate_synthetic_pick_and_place(num_frames=12)
    second = generate_synthetic_pick_and_place(num_frames=12)

    np.testing.assert_array_equal(
        first.hand_observations[5].joints_3d_cam,
        second.hand_observations[5].joints_3d_cam,
    )
    np.testing.assert_array_equal(
        first.frames[5].camera_pose.transform_world_cam,
        second.frames[5].camera_pose.transform_world_cam,
    )


@pytest.mark.parametrize(
    ("num_frames", "fps"),
    [(1, 30.0), (0, 30.0), (10, 0.0), (10, float("nan")), (10, float("inf"))],
)
def test_synthetic_episode_rejects_invalid_parameters(num_frames: int, fps: float) -> None:
    with pytest.raises(ValueError):
        generate_synthetic_pick_and_place(num_frames=num_frames, fps=fps)
