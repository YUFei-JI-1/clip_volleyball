"""Cache validation helpers for detection masks."""

import json
import warnings
from pathlib import Path

import numpy as np


def _meta_path(cache_path: str) -> Path:
    return Path(cache_path).with_suffix(".meta.json")


def save_mask_cache(
    cache_path: str,
    mask: np.ndarray,
    meta: dict | None = None,
) -> None:
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, mask)
    if meta is not None:
        with open(_meta_path(cache_path), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)


def load_mask_cache(
    cache_path: str,
    total_frames: int,
    label: str = "mask",
    expected_meta: dict | None = None,
) -> np.ndarray | None:
    """
    Load .npy cache if it exists and matches video frame count and optional meta.
    Returns None if cache is missing or invalid (caller should re-detect).
    """
    path = Path(cache_path)
    if not path.exists():
        return None

    mask = np.load(path)
    if len(mask) != total_frames:
        warnings.warn(
            f"Cache {cache_path} has {len(mask)} frames but video has "
            f"{total_frames}; re-running detection.",
            stacklevel=2,
        )
        return None

    meta_path = _meta_path(cache_path)
    if expected_meta is not None and meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            stored = json.load(f)
        for key, value in expected_meta.items():
            if stored.get(key) != value:
                warnings.warn(
                    f"Cache {cache_path} meta mismatch on '{key}' "
                    f"(stored={stored.get(key)}, expected={value}); re-running detection.",
                    stacklevel=2,
                )
                return None

    if mask.dtype != bool:
        mask = mask.astype(bool)

    print(f"Loaded {label} cache: {cache_path}")
    return mask
