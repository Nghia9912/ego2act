"""Unit tests for raw and smoothed trajectory visualization."""

from __future__ import annotations

import numpy as np
import pytest

from ego2act.visualizer import trajectory
from ego2act.visualizer.trajectory import log_trajectory_comparison


def test_log_trajectory_comparison_logs_distinct_colored_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged: list[tuple[str, object]] = []

    def fake_line_strips3d(**components: object) -> dict[str, object]:
        return components

    def fake_log(entity_path: str, line: object) -> None:
        logged.append((entity_path, line))

    monkeypatch.setattr(trajectory.rr, "LineStrips3D", fake_line_strips3d)
    monkeypatch.setattr(trajectory.rr, "log", fake_log)

    raw = np.array([[0, 0, 0], [1, 1, 0], [2, 0, 0]], dtype=np.float64)
    smoothed = np.array([[0, 0, 0], [1, 0.5, 0], [2, 0, 0]], dtype=np.float64)

    log_trajectory_comparison(raw, smoothed, entity_path="episode/tcp")

    assert [path for path, _ in logged] == [
        "episode/tcp/raw",
        "episode/tcp/smoothed",
    ]
    raw_components = logged[0][1]
    smoothed_components = logged[1][1]
    np.testing.assert_array_equal(raw_components["strips"][0], raw.astype(np.float32))
    np.testing.assert_array_equal(smoothed_components["strips"][0], smoothed.astype(np.float32))
    assert raw_components["colors"] != smoothed_components["colors"]


@pytest.mark.parametrize(
    ("raw", "smoothed", "message"),
    [
        (np.zeros((1, 3)), np.zeros((1, 3)), "T>=2"),
        (np.zeros((2, 2)), np.zeros((2, 2)), "T>=2"),
        (np.zeros((2, 3)), np.zeros((3, 3)), "same shape"),
        (
            np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0]]),
            np.zeros((2, 3)),
            "finite",
        ),
    ],
)
def test_log_trajectory_comparison_rejects_invalid_positions(
    raw: np.ndarray,
    smoothed: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        log_trajectory_comparison(raw, smoothed)
