"""Core domain entities, configuration schemas, stage interfaces, and IO utilities."""

from ego2act.core.config import PipelineConfig, load_pipeline_config
from ego2act.core.entities import (
    CameraPose,
    EpisodeMetadata,
    FrameState,
    HandObservation,
    RobotAction,
    SE3Trajectory,
)
from ego2act.core.interfaces import PipelineStage
from ego2act.core.io import load_stage_cache, save_stage_cache, verify_cache_shapes
from ego2act.core.rotations import (
    make_quaternion_sequence_continuous,
    quaternion_to_rotation_matrix,
    rotation_6d_to_rotation_matrix,
    rotation_matrix_to_quaternion,
    rotation_matrix_to_rotation_6d,
)
from ego2act.core.se3 import compose_transforms, invert_transform, make_transform

__all__ = [
    "CameraPose",
    "EpisodeMetadata",
    "FrameState",
    "HandObservation",
    "PipelineConfig",
    "PipelineStage",
    "RobotAction",
    "SE3Trajectory",
    "compose_transforms",
    "invert_transform",
    "load_pipeline_config",
    "load_stage_cache",
    "make_transform",
    "make_quaternion_sequence_continuous",
    "quaternion_to_rotation_matrix",
    "rotation_6d_to_rotation_matrix",
    "rotation_matrix_to_quaternion",
    "rotation_matrix_to_rotation_6d",
    "save_stage_cache",
    "verify_cache_shapes",
]
