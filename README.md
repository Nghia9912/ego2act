# Ego2Act

**Egocentric Video-to-Action Extraction Engine** — A staged data compiler that transforms monocular first-person (POV) RGB videos into standardized robot manipulation trajectories in Hugging Face `LeRobotDataset` format.

## Overview

Training imitation learning policies (e.g., ACT, Diffusion Policy) and Vision-Language-Action (VLA) models (e.g., OpenVLA) typically requires expensive teleoperation data.

**Ego2Act** aims to bridge this gap by extracting metric 3D hand trajectories from egocentric human videos and converting them into robot-executable manipulation data.

The pipeline compensates for camera ego-motion, retargets 21-joint MANO hand representations into a parallel-jaw end-effector pose in `SE(3)`, validates kinematic feasibility through headless MuJoCo simulation, and exports structured episodes in Parquet and MP4 formats.

### Target Specifications

| Metric | Target |
|---|---|
| Spatial Accuracy | `< 1.5 cm` relative end-effector error against a static workspace frame |
| Kinematic Feasibility | `>= 90%` episode convergence on 6-DoF / 7-DoF robotic arms (e.g., Franka Emika Panda), without joint-limit violations or self-collision |
| Hardware Requirements | Single GPU with `8 GB VRAM`, using sequential model loading/unloading and `.safetensors` intermediate caching |

## Pipeline Architecture

Ego2Act consists of five sequential processing stages:

```text
[Raw POV Video (MP4)]
        |
        v
STAGE 1: Visual Odometry & Metric Depth
  - UniDepth / Depth Anything V2 (Metric)
      -> Metric Depth Maps
  - DROID-SLAM / LightGlue
      -> Camera Poses T_W^{C_t}
        |
        v
STAGE 2: 3D Hand & Object Perception
  - HaMeR (Hand Mesh Recovery)
      -> 21 MANO Joints
  - Hand-Object Contact Detector
      -> Contact States
        |
        v
STAGE 3: Coordinate Stabilization & Kinematic Retargeting
  - Camera-to-world ego-motion compensation
  - 5-Finger Hand -> Parallel-Jaw Gripper
      -> SE(3) Pose & Aperture g_t
        |
        v
STAGE 4: Trajectory Optimization & MuJoCo Verification
  - Cubic B-Spline / SLERP smoothing
  - Differential IK (Mink / MuJoCo)
  - Collision filtering
        |
        v
STAGE 5: Dataset Serialization
  - Hugging Face LeRobotDataset
      -> Apache Parquet + MP4
```

### Stage Descriptions

| Stage | Description | Output |
|---|---|---|
| 1. Visual Odometry & Metric Depth | Estimates metric depth and camera poses from monocular POV footage. | Metric depth maps and camera poses |
| 2. Hand & Object Perception | Reconstructs 3D hand geometry and detects hand-object interactions. | MANO joints and contact states |
| 3. Coordinate Stabilization & Retargeting | Compensates for camera motion and maps human hand movements to robot gripper poses. | End-effector `SE(3)` poses and gripper aperture |
| 4. Trajectory Optimization & Verification | Smooths trajectories, solves inverse kinematics, and filters physically infeasible movements. | Validated robot trajectories |
| 5. Dataset Serialization | Converts validated trajectories into the standardized LeRobot dataset format. | Parquet data and MP4 episodes |

**Memory Management:** Heavy vision models are loaded and unloaded sequentially. Intermediate outputs are cached using `.safetensors` to reduce GPU memory consumption.

## Development Setup

Ego2Act uses [`uv`](https://docs.astral.sh/uv/) for Python dependency management and requires Python 3.11 or later.

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/ego2act.git

# Navigate to the project directory
cd ego2act

# Install dependencies
uv sync
```

### Code Quality & Testing

Run linting with Ruff:

```bash
uv run ruff check .
```

Run the test suite with Pytest:

```bash
uv run pytest
```

### Synthetic Pick-and-Place Episodes

Generate a deterministic, geometry-only episode for developing and testing downstream stages without a GPU:

```python
from ego2act.simulation import generate_synthetic_pick_and_place

episode = generate_synthetic_pick_and_place(num_frames=90, fps=30.0)
frame = episode.frames[0]
hand = episode.hand_observations[0]
```

Each frame includes a moving camera pose and a matching 21-joint hand observation in camera coordinates.
The sequence simulates a pick-and-place motion, head movement, and contact labels; RGB frames and depth maps
are intentionally not generated.

### Rotation Representations

The core math utilities convert validated `SO(3)` matrices to and from unit quaternions in `(x, y, z, w)`
order and a 6D representation. The 6D form stores the first two matrix columns, flattened column by column;
decoding uses Gram-Schmidt to recover a right-handed rotation. Quaternion sequences can be adjusted to keep
adjacent frames in the same hemisphere without changing their represented rotations.
`Stage3RetargetingConfig.orientation_representation` selects `"quaternion"` or `"rot6d"` for pipeline configuration.

### Camera Ego-Motion Compensation

Stage 3 transforms camera-frame hand joints into the world frame with the camera-to-world homogeneous pose:

```python
from ego2act.stages.s3_retargeting import compensate_ego_motion

joints_world = compensate_ego_motion(joints_3d_cam, transform_world_cam)
```

The helper accepts either one `(21, 3)` hand pose with a `(4, 4)` transform or batches shaped `(T, 21, 3)`
and `(T, 4, 4)`. It validates finite data and proper orthonormal rotations before homogeneous multiplication.

### Metric Depth Wrist Alignment

Stage 3 can align camera-frame hand joints to a metric depth map by sampling a square patch around the wrist:

```python
from ego2act.stages.s3_retargeting import align_metric_depth_for_wrist

joints_aligned = align_metric_depth_for_wrist(
    joints_3d_cam,
    wrist_uv=(u_wrist, v_wrist),
    depth_metric_m=depth_metric_m,
    patch_radius_px=3,
)
```

The patch median is used to reduce flying-pixel outliers. The function preserves each joint's relative Z offset
and shifts the full hand skeleton to place the wrist at the median metric depth.

### Parallel-Jaw TCP Midpoint

Compute the gripper TCP from the thumb and index fingertips (MANO joints 4 and 8):

```python
from ego2act.stages.s3_retargeting import compute_tcp_midpoint

tcp_world = compute_tcp_midpoint(joints_world, visible_joints=joint_visibility)
```

`visible_joints` is an optional boolean mask with one entry per joint. If either fingertip is occluded, the
function raises `ValueError` rather than silently estimating an inaccurate TCP from a single tip.

### End-Effector Orientation

Build a right-handed end-effector pose using the fingertip closing axis and a Gram-Schmidt-orthogonalized
palm-forward axis:

```python
from ego2act.stages.s3_retargeting import compute_ee_pose

transform_world_ee = compute_ee_pose(joints_world)
```

The pose uses joints 4 and 8 for TCP, joints 5 and 9 for palm direction, and joint 0 for wrist origin.
For near-closed or otherwise degenerate hand geometry, pass the prior frame's rotation as
`previous_rotation`; without it, the helper raises `ValueError` rather than inventing an orientation.

### Normalized Gripper Aperture

Map the distance between thumb and index tips to a normalized gripper command. The default aperture
bounds match `Stage3RetargetingConfig` (`0.015`–`0.085` m); a contact detection conservatively sets
openness to zero:

```python
from ego2act.stages.s3_retargeting import compute_gripper_openness

openness = compute_gripper_openness(joints_world, contact_detected=contact_detected)
```

### Relative SE(3) Actions

Convert a sequence of world-frame end-effector transforms to per-transition 6D twists:

```python
from ego2act.stages.s3_retargeting import compute_relative_se3_actions

actions_se3 = compute_relative_se3_actions(transforms_world_ee)
```

For each consecutive pair, the helper computes `log(T_t^-1 @ T_(t+1))` in the frame at `t`, returning
`[rho_x, rho_y, rho_z, phi_x, phi_y, phi_z]`. The result has `T - 1` rows; gripper openness remains a
separate signal. A one-pose sequence returns an empty `(0, 6)` array.

### Coordinate Stabilization Pipeline Stage

Run the Stage 3 geometry as a `PipelineStage` using batched camera-frame joints and camera-to-world poses:

```python
from ego2act.stages import CoordinateStabilizationStage

stage = CoordinateStabilizationStage()
outputs = stage.run(
    {
        "joints_3d_cam": joints_camera,  # (T, 21, 3)
        "transform_world_cam": camera_poses,  # (T, 4, 4)
        "visible_joints": visibility,  # optional, (T, 21) bool
        "contact_detected": contacts,  # optional, (T,) bool
    }
)
```

The stage returns world-frame joints, end-effector transforms and position/quaternion trajectory arrays,
normalized gripper openness, and `(T - 1, 6)` relative SE(3) actions. It uses no model resources, so its
`load_model()` and `unload()` lifecycle hooks are no-ops.

Run the Rerun demo to inspect the hand skeleton, camera motion, contact state, and camera-fixed versus
ego-motion-compensated wrist paths. It opens the Viewer and saves a recording by default:

```bash
uv run python scripts/demo_visualizer.py
```

For headless recording generation, use `--no-spawn` and choose an output path with `--output`.
The visualizer converts OpenCV camera coordinates (RDF: right-down-forward) to Rerun world coordinates
(RUB: right-up-back) before logging 3D points and poses.
The synthetic demo also runs `CoordinateStabilizationStage` to overlay the stabilized TCP trajectory,
end-effector transform, and gripper-openness scalar alongside wrist and camera-motion trails.
See the [Rerun visualizer guide](docs/rerun-visualizer.md) for Viewer controls,
coordinate conventions, and demo color meanings.

### MuJoCo Panda Model

Stage 4's default MJCF scene is bundled at
[`configs/robot_embodiments/franka_emika_panda/scene.xml`](configs/robot_embodiments/franka_emika_panda/scene.xml).
The Franka model and referenced mesh assets are from MuJoCo Menagerie and are licensed under Apache-2.0;
see its [source and license notes](configs/robot_embodiments/franka_emika_panda/SOURCE.md).
The runtime dependencies include MuJoCo, Mink, qpsolvers, and the DAQP QP backend.

### Stage 4 Trajectory Smoothing

Use the Stage 4 helpers to smooth 3D positions and SO(3) orientations:

```python
from ego2act.stages.s4_kinematic_solver import (
    compute_smoothness_metrics,
    initialize_headless_mink,
    smooth_positions_bspline,
    smooth_positions_savgol,
    smooth_quaternions_slerp,
    solve_trajectory_ik,
    validate_trajectory_collisions,
    evaluate_ik_feasibility,
)

positions_smooth = smooth_positions_bspline(positions, timestamps)
positions_smooth = smooth_positions_savgol(positions)
quaternions_smooth = smooth_quaternions_slerp(quaternions, timestamps)
metrics = compute_smoothness_metrics(positions_smooth, timestamps)
runtime = initialize_headless_mink("configs/robot_embodiments/franka_emika_panda/scene.xml")
ik_result = solve_trajectory_ik(runtime, poses_robot_ee, timestamps)
collision_report = validate_trajectory_collisions(runtime, ik_result.joint_positions_rad)
feasibility = evaluate_ik_feasibility(ik_result, collision_report)
```

Episode feasibility defaults to at least 90% converged frames, no position error above 1.5 cm,
and no table penetration or self-collision. The returned report includes a score and rejection
reasons for downstream filtering.

For short episodes, `smooth_positions_savgol` automatically reduces the odd window or polynomial
order to fit the available frame count. The SLERP helper uses the configured cutoff frequency
between adjacent unit quaternions and preserves quaternion continuity.
The iterative Mink IK solver adapts Levenberg-Marquardt damping to the Panda arm Jacobian and
clamps it between `1e-4` and `0.1` to reduce joint oscillation near singular configurations.
Compiled Panda `MjModel` objects are cached by resolved MJCF path, while each
`initialize_headless_mink` call still creates independent MuJoCo data and Mink configuration objects
for batch episode isolation.

Map end-effector poses into the robot-base frame by supplying the calibrated rigid transform
from the human workspace to the robot base:

```python
from ego2act.stages.s4_kinematic_solver import align_human_workspace_to_robot

poses_robot_ee = align_human_workspace_to_robot(poses_human_ee, transform_robot_human)
```

## References & Technologies

The project builds upon the following research and open-source tools:

| Technology | Purpose | Reference |
|---|---|---|
| HaMeR | 3D hand mesh recovery | [CVPR 2024 Paper](https://geopavlakos.github.io/hamer/) |
| UniDepth | Monocular metric depth estimation | [CVPR 2024 Paper](https://lpiccinelli-eth.github.io/UniDepth/) |
| DROID-SLAM | Visual SLAM and camera pose estimation | [GitHub](https://github.com/princeton-vl/DROID-SLAM) |
| Mink | Differential inverse kinematics using MuJoCo | [GitHub](https://github.com/kevinzakka/mink) |
| Hugging Face LeRobot | Robot learning datasets and policy framework | [GitHub](https://github.com/huggingface/lerobot) |
| Rerun SDK | Multimodal 3D spatial visualization | [Documentation](https://rerun.io/) |

## License

This project is released under the [MIT License](LICENSE).