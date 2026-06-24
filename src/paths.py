"""Resolve project resources regardless of current working directory."""

from __future__ import annotations

import os
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parent
_PROJECT_ROOT = _PACKAGE_ROOT.parent

DEFAULT_MODEL_NAME = "VballNetV1c_seq9_grayscale_best.onnx"


def project_root() -> Path:
    """Repository / install root (parent of src/)."""
    env = os.environ.get("VOLLEYBALL_CLIP_HOME")
    if env:
        return Path(env).resolve()
    return _PROJECT_ROOT


def resource_path(relative: str | Path) -> Path:
    """Resolve a path relative to project root."""
    return project_root() / relative


def default_model_path() -> Path:
    return resource_path("models") / DEFAULT_MODEL_NAME


def default_demo_path() -> Path:
    return resource_path("example") / "demo.mp4"
