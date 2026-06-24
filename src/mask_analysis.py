"""Mask analysis helpers for clip pipelines and comparison."""

import numpy as np

from segments import expand_mask, merge_segments, segments_to_seconds


def mask_to_final_keep_mask(
    mask: np.ndarray,
    padding: int,
    min_keep_frames: int,
) -> np.ndarray:
    """Boolean mask: True if frame is kept in final export."""
    expanded = expand_mask(mask, padding)
    segments = merge_segments(expanded, min_keep_frames=min_keep_frames)
    keep = np.zeros(len(mask), dtype=bool)
    for start, end in segments:
        keep[start:end + 1] = True
    return keep


def compute_clip_stats(
    mask: np.ndarray,
    fps: float,
    padding: int,
    min_keep_frames: int,
) -> dict:
    expanded = expand_mask(mask, padding)
    segments = merge_segments(expanded, min_keep_frames=min_keep_frames)
    total_frames = len(mask)
    kept_frames = sum(end - start + 1 for start, end in segments)
    return {
        "total_frames": total_frames,
        "total_duration_sec": round(total_frames / fps, 3),
        "kept_frames": kept_frames,
        "kept_duration_sec": round(kept_frames / fps, 3),
        "removed_frames": total_frames - kept_frames,
        "removed_duration_sec": round((total_frames - kept_frames) / fps, 3),
        "segment_count": len(segments),
        "segments": segments_to_seconds(segments, fps),
    }


def compute_stats_from_keep_mask(
    keep: np.ndarray,
    fps: float,
    min_keep_frames: int = 1,
) -> dict:
    """Stats from an already-resolved per-frame keep mask."""
    segments = merge_segments(keep, min_keep_frames=min_keep_frames)
    total_frames = len(keep)
    kept_frames = sum(end - start + 1 for start, end in segments)
    return {
        "total_frames": total_frames,
        "total_duration_sec": round(total_frames / fps, 3),
        "kept_frames": kept_frames,
        "kept_duration_sec": round(kept_frames / fps, 3),
        "removed_frames": total_frames - kept_frames,
        "removed_duration_sec": round((total_frames - kept_frames) / fps, 3),
        "segment_count": len(segments),
        "segments": segments_to_seconds(segments, fps),
    }


def mask_diff_segments(
    keep_a: np.ndarray,
    keep_b: np.ndarray,
    fps: float,
) -> list[dict]:
    """Segments where A is kept but B is not (on same timeline)."""
    extra = keep_a & ~keep_b
    return segments_to_seconds(merge_segments(extra, min_keep_frames=1), fps)


def segments_from_keep_mask(keep: np.ndarray, fps: float) -> list[dict]:
    segments = merge_segments(keep, min_keep_frames=1)
    return segments_to_seconds(segments, fps)
