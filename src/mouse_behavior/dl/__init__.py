"""Self-contained deep learning backends for mouse collective group behaviors.

Top-level imports intentionally stay free of ``torch`` and ``sklearn`` so
non-DL code paths and base Python environments without working PyTorch DLLs
never fail on package import.
"""
from __future__ import annotations

import os
from pathlib import Path

DL_GROUP_V3_BACKEND = "dl_group_v3_1"
DL_COLLECTIVE_GROUP_BEHAVIORS: tuple[str, ...] = (
    "huddle",
    "social_clustering",
    "group_locomotion",
    "dispersal",
)
DEFAULT_GROUP_V3_MODEL_DIR = Path(
    os.environ.get(
        "MOUSE_BEHAVIOR_GROUP_V3_MODEL_DIR",
        r"F:\deeplearn mouse\runs\group_v3_1",
    )
)


def resolve_group_v3_model_dir(model_dir: str | Path | None = None) -> Path:
    from .group_v3_adapter import resolve_group_v3_model_dir as _resolve

    return _resolve(model_dir)


def group_v3_model_manifest_sha256(model_dir: str | Path | None = None) -> dict[str, str]:
    from .group_v3_adapter import group_v3_model_manifest_sha256 as _manifest

    return _manifest(model_dir)


__all__ = (
    "DEFAULT_GROUP_V3_MODEL_DIR",
    "DL_COLLECTIVE_GROUP_BEHAVIORS",
    "DL_GROUP_V3_BACKEND",
    "group_v3_model_manifest_sha256",
    "resolve_group_v3_model_dir",
)
