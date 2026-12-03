"""Headless integration test for Rerun recording generation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_demo_visualizer_generates_rrd_headlessly(tmp_path: Path) -> None:
    repository_root = Path(__file__).resolve().parents[1]
    script_path = repository_root / "scripts" / "demo_visualizer.py"
    recording_path = tmp_path / "synthetic_episode.rrd"

    result = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--no-spawn",
            "--frames",
            "6",
            "--output",
            str(recording_path),
        ],
        capture_output=True,
        check=False,
        cwd=repository_root,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert recording_path.is_file()
    assert recording_path.stat().st_size > 0
    assert "Saved 6 frames" in result.stdout
