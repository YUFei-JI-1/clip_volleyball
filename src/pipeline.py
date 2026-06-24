"""Shared clip pipeline: mask expansion, segments, preview, export."""

import sys
from pathlib import Path
from typing import Any

from exporter import export_segments
from opencv_exporter import export_segments_opencv
from segments import expand_mask, merge_segments, write_preview


def run_clip_pipeline(
    mask,
    fps: float,
    total_frames: int,
    input_path: str,
    args: Any,
    empty_warning: str,
) -> int:
    """
    Expand mask, merge segments, optional preview, and export video.
    Returns process exit code.
    """
    expanded = expand_mask(mask, args.padding)
    segments = merge_segments(expanded, min_keep_frames=args.min_keep_frames)
    print(f"Segments to keep: {len(segments)}")

    if args.preview:
        write_preview(segments, fps, total_frames, args.preview)
        print(f"Preview written: {args.preview}")

    if not segments:
        print(empty_warning, file=sys.stderr)
        return 1

    if args.no_export:
        print("Skipping export (--no-export).")
        return 0

    output_path = str(Path(args.output))
    print(f"Exporting to: {output_path}")
    if getattr(args, "opencv_only", False):
        export_segments_opencv(input_path, output_path, segments, fps)
    else:
        export_segments(
            input_path,
            output_path,
            segments,
            fps,
            ffmpeg_path=getattr(args, "ffmpeg", None),
            no_audio=getattr(args, "no_audio", False),
        )
    print("Done.")
    return 0
