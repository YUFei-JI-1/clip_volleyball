"""Frame mask expansion and segment merging."""

import json
from pathlib import Path

import numpy as np


def _mark_inclusive(mask: np.ndarray, start: int, end: int) -> None:
    mask[start:end + 1] = True


def _sample_true_runs(raw_detected: np.ndarray, stride: int) -> list[tuple[int, int]]:
    """Inclusive [start, end] runs on the stride sample grid where raw is True."""
    n = len(raw_detected)
    sample_indices = list(range(0, n, stride))
    runs: list[tuple[int, int]] = []
    i = 0
    while i < len(sample_indices):
        idx = sample_indices[i]
        if not raw_detected[idx]:
            i += 1
            continue
        j = i + 1
        while j < len(sample_indices) and raw_detected[sample_indices[j]]:
            j += 1
        runs.append((sample_indices[i], sample_indices[j - 1]))
        i = j
    return runs


def fill_stride_gaps(
    raw_detected: np.ndarray,
    stride: int,
    mode: str = "symmetric",
) -> np.ndarray:
    """
    Propagate sparse stride detections to a full-length mask.

    mode="symmetric": each True sample expands by ±(stride//2) frames.
    mode="bridge":
      stride=2  — pair of True samples fills the middle frame only;
                  isolated True sample fills [a, a+1].
      stride>2  — run of >=2 True samples fills [a-1, b+1];
                  isolated True sample fills [a, a+1].
    """
    if stride <= 1:
        return raw_detected.copy()

    n = len(raw_detected)
    mask = np.zeros(n, dtype=bool)

    if mode == "symmetric":
        half = stride // 2
        for detect_idx in range(0, n, stride):
            if raw_detected[detect_idx]:
                _mark_inclusive(
                    mask,
                    max(0, detect_idx - half),
                    min(n - 1, detect_idx + half),
                )
        return mask

    if mode != "bridge":
        raise ValueError(f"Unknown stride gap fill mode: {mode}")

    sample_indices = list(range(0, n, stride))
    for a, b in _sample_true_runs(raw_detected, stride):
        if stride == 2:
            if a == b:
                _mark_inclusive(mask, a, min(a + 1, n - 1))
            else:
                run_samples = [idx for idx in sample_indices if a <= idx <= b]
                for sample_idx in run_samples:
                    mask[sample_idx] = True
                for k in range(len(run_samples) - 1):
                    mid = (run_samples[k] + run_samples[k + 1]) // 2
                    mask[mid] = True
        else:
            if a == b:
                _mark_inclusive(mask, a, min(a + 1, n - 1))
            else:
                _mark_inclusive(mask, max(0, a - 1), min(n - 1, b + 1))

    return mask


def expand_mask(mask: np.ndarray, padding: int) -> np.ndarray:
    """Expand True regions by padding frames before and after."""
    if padding <= 0:
        return mask.copy()
    expanded = mask.copy()
    true_indices = np.where(mask)[0]
    for idx in true_indices:
        start = max(0, idx - padding)
        end = min(len(mask) - 1, idx + padding)
        expanded[start:end + 1] = True
    return expanded


def merge_segments(
    mask: np.ndarray,
    min_keep_frames: int = 50,
) -> list[tuple[int, int]]:
    """
    Convert boolean mask to list of inclusive frame ranges [start, end].
    Filters out segments shorter than min_keep_frames.
    """
    segments: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        start = i
        while i < n and mask[i]:
            i += 1
        end = i - 1
        if end - start + 1 >= min_keep_frames:
            segments.append((start, end))
    return segments


def segments_to_seconds(
    segments: list[tuple[int, int]],
    fps: float,
) -> list[dict]:
    """Convert frame segments to time info for preview/export."""
    result = []
    for start, end in segments:
        start_sec = start / fps
        end_sec = (end + 1) / fps
        duration_sec = end_sec - start_sec
        result.append({
            "start_frame": start,
            "end_frame": end,
            "start_sec": round(start_sec, 3),
            "end_sec": round(end_sec, 3),
            "duration_sec": round(duration_sec, 3),
            "frame_count": end - start + 1,
        })
    return result


def write_preview(
    segments: list[tuple[int, int]],
    fps: float,
    total_frames: int,
    output_path: str,
) -> None:
    """Write segment preview JSON."""
    info = segments_to_seconds(segments, fps)
    total_keep = sum(s["frame_count"] for s in info)
    payload = {
        "fps": fps,
        "total_frames": total_frames,
        "total_duration_sec": round(total_frames / fps, 3),
        "kept_frames": total_keep,
        "kept_duration_sec": round(total_keep / fps, 3),
        "removed_frames": total_frames - total_keep,
        "removed_duration_sec": round((total_frames - total_keep) / fps, 3),
        "segment_count": len(info),
        "segments": info,
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
