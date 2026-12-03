# Rerun Visualizer Guide

## Open the synthetic recording

Generate and open the demo in the Rerun Viewer:

```bash
uv run python scripts/demo_visualizer.py
```

The script saves `data/synthetic_pick_and_place.rrd` by default. To create a
recording without launching a window, pass `--no-spawn` and an output path:

```bash
uv run python scripts/demo_visualizer.py --no-spawn --output data/demo.rrd
```

Open an existing recording from a terminal with:

```bash
rerun data/demo.rrd
```

## Viewer controls

- Use the timeline at the bottom of the Viewer to scrub through frames or select
  the playback controls to play and pause the recording.
- In the 3D view, drag to orbit, use the pan gesture to move the view, and use
  the scroll wheel to zoom. The exact mouse gesture for panning depends on the
  platform and input device.
- Use the entity tree to show or hide logged entities, such as the camera,
  hand joints, skeleton, contact signal, or wrist trajectories.
- Rerun's keyboard bindings can change between Viewer versions. Open the
  keyboard-shortcut reference from the Viewer Help menu to see the bindings
  supported by the installed version rather than relying on a fixed key map.

## Coordinate conventions

The pipeline uses two right-handed coordinate conventions:

| Frame | X | Y | Z |
|---|---|---|---|
| OpenCV camera (RDF) | Right | Down | Forward |
| Rerun world (RUB) | Right | Up | Back |

The basis conversion is `B = diag(1, -1, -1)`. A point is converted by
`p_RUB = B p_RDF`; the Y and Z signs change while X remains unchanged. For a
homogeneous pose expressed using RDF bases on both sides, the equivalent pose
is `T_RUB = B4 T_RDF B4`, where `B4 = diag(1, -1, -1, 1)`. This is a 180-degree
rotation about X, not a reflection, so handedness is preserved.

The demo applies these conversions before logging camera poses and hand joints.
The Rerun world is explicitly declared as RUB. Keep points, transforms, and
their parent/child frames in the same convention; converting only the point
cloud or only the camera pose will make the scene inconsistent.

## Demo colors and signals

- The hand skeleton is orange, and the 3D joints are cyan.
- The orange-red wrist path shows the camera-fixed assumption.
- The cyan wrist path shows the path after camera ego-motion compensation.
- The contact signal is `1` while the synthetic hand is grasping and `0`
  otherwise.
- When drawing coordinate triads, use the conventional axis colors: X red,
  Y green, and Z blue. The current demo does not draw an end-effector triad.
