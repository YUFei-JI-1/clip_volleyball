"""Person∩ball intersection on the original video timeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from exporter import export_segments
from mask_analysis import compute_stats_from_keep_mask, mask_to_final_keep_mask
from opencv_exporter import export_segments_opencv
from segments import merge_segments, write_preview


def build_intersect_keep_mask(
    person_mask: np.ndarray,
    ball_mask: np.ndarray,
    person_padding: int,
    person_min_keep_frames: int,
    ball_padding: int,
    ball_min_keep_frames: int,
) -> np.ndarray:
    """Each mask is padded/filtered independently, then ANDed on raw timeline."""
    if len(person_mask) != len(ball_mask):
        raise ValueError(
            f"Mask length mismatch: person={len(person_mask)} ball={len(ball_mask)}"
        )
    keep_person = mask_to_final_keep_mask(
        person_mask, person_padding, person_min_keep_frames,
    )
    keep_ball = mask_to_final_keep_mask(
        ball_mask, ball_padding, ball_min_keep_frames,
    )
    return keep_person & keep_ball


def export_intersect_video(
    input_path: str,
    output_path: str,
    person_mask: np.ndarray,
    ball_mask: np.ndarray,
    fps: float,
    *,
    person_padding: int,
    person_min_keep_frames: int,
    ball_padding: int,
    ball_min_keep_frames: int,
    threshold: float | None = None,
    preview_path: str | None = None,
    ffmpeg_path: str | None = None,
    no_audio: bool = False,
    opencv_only: bool = False,
    metadata: dict[str, Any] | None = None,
) -> dict:
    """
    Export person∩ball clip from original video.
    Returns stats dict (kept duration, segment count, etc.).
    """
    keep = build_intersect_keep_mask(
        person_mask,
        ball_mask,
        person_padding,
        person_min_keep_frames,
        ball_padding,
        ball_min_keep_frames,
    )
    stats = compute_stats_from_keep_mask(keep, fps, min_keep_frames=1)
    segments = merge_segments(keep, min_keep_frames=1)

    preview = {
        "input": input_path,
        "method": "person_intersect_ball_on_raw_timeline",
        "person_padding": person_padding,
        "person_min_keep_frames": person_min_keep_frames,
        "ball_padding": ball_padding,
        "ball_min_keep_frames": ball_min_keep_frames,
        **stats,
    }
    if threshold is not None:
        preview["threshold"] = threshold
    if metadata:
        preview.update(metadata)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preview_json = out_path.parent / "segments.json"
    with open(preview_json, "w", encoding="utf-8") as f:
        json.dump(preview, f, indent=2, ensure_ascii=False)

    if preview_path:
        write_preview(segments, fps, len(person_mask), preview_path)

    if not segments:
        return stats

    if opencv_only:
        export_segments_opencv(input_path, str(out_path), segments, fps)
    else:
        export_segments(
            input_path,
            str(out_path),
            segments,
            fps,
            ffmpeg_path=ffmpeg_path,
            no_audio=no_audio,
        )
    return stats
