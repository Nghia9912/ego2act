"""Abstract base classes defining the stage contract for the Ego2Act pipeline."""

from __future__ import annotations

import abc
import hashlib
import re
from pathlib import Path, PureWindowsPath
from typing import Any


class PipelineStage(abc.ABC):
    """Base class every pipeline stage must implement.

    Each concrete stage follows a strict lifecycle:
      1. ``load_model()``  — acquire GPU/CPU resources and load weights.
      2. ``run()``         — process one episode and return typed output.
      3. ``unload()``      — release all resources so the next stage can reclaim VRAM.

    The :class:`StagedRunner` orchestrator enforces this order and
    guarantees ``unload()`` is called even when ``run()`` raises.
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Human-readable identifier used in logs and cache keys."""

    @abc.abstractmethod
    def load_model(self) -> None:
        """Load model weights and allocate device memory."""

    @abc.abstractmethod
    def run(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Execute the stage logic on *inputs* and return typed results.

        Parameters
        ----------
        inputs:
            Dictionary of named tensors / entities produced by upstream stages.

        Returns
        -------
        dict[str, Any]
            Dictionary of outputs that downstream stages or the cache layer
            will consume.
        """

    @abc.abstractmethod
    def unload(self) -> None:
        """Free all GPU/CPU resources acquired by :meth:`load_model`."""

    # ------------------------------------------------------------------
    # Optional hooks with sensible defaults
    # ------------------------------------------------------------------

    def cache_key(self, episode_id: str) -> str:
        """Return the stem of the cache file for a given *episode_id*.

        Simple identifiers retain the ``<episode_id>_<stage_name>`` form.
        Path-like or otherwise unsafe identifiers use a sanitized name and a
        stable digest so they cannot create nested paths or collide.
        """
        stage_name = self.name
        if _is_safe_cache_component(episode_id) and _is_safe_cache_component(stage_name):
            return f"{episode_id}_{stage_name}"

        normalized_id = PureWindowsPath(episode_id).as_posix()
        identifier = _safe_cache_component(PureWindowsPath(normalized_id).name)
        safe_stage = _safe_cache_component(PureWindowsPath(stage_name).name)
        digest = hashlib.sha256(f"{normalized_id}\0{stage_name}".encode()).hexdigest()[:12]
        return f"{identifier}-{digest}_{safe_stage}"

    def cache_path(self, cache_dir: Path, episode_id: str) -> Path:
        """Return the full path of the cache file for *episode_id*."""
        return cache_dir / f"{self.cache_key(episode_id)}.safetensors"


def _is_safe_cache_component(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value)) and value not in {".", ".."}


def _safe_cache_component(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return sanitized or "episode"
