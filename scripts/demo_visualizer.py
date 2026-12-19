"""Generate a synthetic episode and inspect it in Rerun."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import rerun as rr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ego2act.simulation import (  # noqa: E402
    SyntheticEpisode,
    generate_synthetic_pick_and_place,
)
from ego2act.stages.s3_retargeting import CoordinateStabilizationStage  # noqa: E402
from ego2act.visualizer.coordinates import rdf_pose_to_rub, rdf_to_rub  # noqa: E402
from ego2act.visualizer.rerun import RerunLogger  # noqa: E402

_FINGER_PATHS = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (0, 9, 10, 11, 12),
    (0, 13, 14, 15, 16),
    (0, 17, 18, 19, 20),
)


def _log_episode(episode: SyntheticEpisode) -> None:
    rr.log("world", rr.ViewCoordinates.RUB, static=True)
    world_wrist_positions: list[np.ndarray] = []
    camera_fixed_wrist_positions: list[np.ndarray] = []
    joints_camera_rub: list[np.ndarray] = []
    camera_poses_rub: list[np.ndarray] = []
    contact_flags: list[bool] = []
    initial_camera_pose = episode.frames[0].camera_pose
    if initial_camera_pose is None:
        raise ValueError("Synthetic episode frame is missing its camera pose.")

    initial_transform = rdf_pose_to_rub(initial_camera_pose.transform_world_cam)
    for frame, hand in zip(episode.frames, episode.hand_observations, strict=True):
        camera_pose = frame.camera_pose
        if camera_pose is None:
            raise ValueError(f"Frame {frame.frame_index} is missing its camera pose.")

        transform_world_cam = rdf_pose_to_rub(camera_pose.transform_world_cam)
        rotation_world_cam = transform_world_cam[:3, :3]
        translation_world_cam = transform_world_cam[:3, 3]
        joints_cam = rdf_to_rub(hand.joints_3d_cam)
        joints_camera_rub.append(joints_cam)
        camera_poses_rub.append(transform_world_cam)
        contact_flags.append(hand.in_contact)
        joints_world = joints_cam @ rotation_world_cam.T + translation_world_cam
        world_wrist_positions.append(joints_world[0])

        camera_fixed_wrist = joints_cam[0] @ initial_transform[:3, :3].T + initial_transform[:3, 3]
        camera_fixed_wrist_positions.append(camera_fixed_wrist)

        rr.set_time("frame", sequence=frame.frame_index)
        rr.log(
            "world/camera",
            rr.Transform3D(
                mat3x3=rotation_world_cam,
                translation=translation_world_cam,
                relation=rr.TransformRelation.ParentFromChild,
            ),
        )
        rr.log(
            "world/hand/joints",
            rr.Points3D(
                positions=joints_world,
                colors=[(60, 170, 230)] * len(joints_world),
                radii=0.006,
            ),
        )
        rr.log(
            "world/hand/skeleton",
            rr.LineStrips3D(
                strips=[joints_world[list(path)] for path in _FINGER_PATHS],
                colors=[(245, 175, 70)] * len(_FINGER_PATHS),
                radii=0.003,
            ),
        )
        rr.log("world/hand/contact", rr.Scalars(float(hand.in_contact)))

    stage = CoordinateStabilizationStage()
    stage.load_model()
    try:
        stage_outputs = stage.run(
            {
                "joints_3d_cam": np.stack(joints_camera_rub),
                "transform_world_cam": np.stack(camera_poses_rub),
                "visible_joints": np.ones((len(episode.frames), 21), dtype=np.bool_),
                "contact_detected": np.asarray(contact_flags, dtype=np.bool_),
            }
        )
    finally:
        stage.unload()
    stabilized_positions = np.asarray(stage_outputs["positions_m"], dtype=np.float32)

    for frame_index, frame in enumerate(episode.frames):
        rr.set_time("frame", sequence=frame.frame_index)
        rr.log(
            "world/hand/stabilized_tcp",
            rr.Points3D(
                positions=[stabilized_positions[frame_index]],
                colors=[(255, 215, 70)],
                radii=0.012,
                labels=["Stage 3 stabilized TCP"],
            ),
        )
        rr.log(
            "world/hand/stabilized_end_effector",
            rr.Transform3D(
                mat3x3=np.asarray(stage_outputs["transforms_world_ee"])[frame_index, :3, :3],
                translation=stabilized_positions[frame_index],
                relation=rr.TransformRelation.ParentFromChild,
            ),
        )
        rr.log(
            "world/hand/stabilized_gripper",
            rr.Scalars(float(np.asarray(stage_outputs["gripper_openness"])[frame_index])),
        )

    rr.log(
        "world/hand/wrist_trajectory/camera_fixed_assumption",
        rr.LineStrips3D(
            strips=[np.asarray(camera_fixed_wrist_positions, dtype=np.float32)],
            colors=[(240, 110, 70)],
            radii=0.003,
            labels=["Camera fixed"],
        ),
    )
    rr.log(
        "world/hand/wrist_trajectory/ego_motion_compensated",
        rr.LineStrips3D(
            strips=[np.asarray(world_wrist_positions, dtype=np.float32)],
            colors=[(40, 170, 210)],
            radii=0.005,
            labels=["Ego-motion compensated"],
        ),
    )
    rr.log(
        "world/hand/tcp_trajectory/stabilized_stage3",
        rr.LineStrips3D(
            strips=[stabilized_positions],
            colors=[(255, 215, 70)],
            radii=0.006,
            labels=["Stage 3 stabilized TCP"],
        ),
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/synthetic_pick_and_place.rrd"),
        help="Path for the Rerun recording file.",
    )
    parser.add_argument(
        "--no-spawn",
        action="store_true",
        help="Save the recording without launching the Rerun Viewer.",
    )
    parser.add_argument("--frames", type=int, default=90, help="Number of synthetic frames.")
    parser.add_argument("--fps", type=float, default=30.0, help="Synthetic episode frame rate.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    episode = generate_synthetic_pick_and_place(num_frames=args.frames, fps=args.fps)
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger = RerunLogger(
        "ego2act_demo_visualizer",
        spawn=not args.no_spawn,
        recording_path=output_path,
    )
    logger.start()
    try:
        _log_episode(episode)
        logger.save()
    finally:
        logger.close()

    print(f"Saved {len(episode.frames)} frames to {output_path}")


if __name__ == "__main__":
    main()
