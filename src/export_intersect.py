"""Export person∩ball on raw timeline from cached masks."""

import argparse
import sys
from pathlib import Path

import numpy as np

from defaults import (
    BALL_THRESHOLD,
    BOTH_BALL_MIN_KEEP_FRAMES,
    BOTH_BALL_PADDING,
    BOTH_PERSON_MIN_KEEP_FRAMES,
    BOTH_PERSON_PADDING,
)
from detector import get_video_info
from intersect import export_intersect_video


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export person∩ball intersection on raw timeline.",
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--person-mask", required=True)
    parser.add_argument("--ball-mask", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=BALL_THRESHOLD)
    parser.add_argument("--ball-detect-stride", type=int, default=1)
    parser.add_argument("--person-padding", type=int, default=BOTH_PERSON_PADDING)
    parser.add_argument(
        "--person-min-keep-frames",
        type=int,
        default=BOTH_PERSON_MIN_KEEP_FRAMES,
    )
    parser.add_argument("--ball-padding", type=int, default=BOTH_BALL_PADDING)
    parser.add_argument(
        "--ball-min-keep-frames",
        type=int,
        default=BOTH_BALL_MIN_KEEP_FRAMES,
    )
    args = parser.parse_args()

    input_path = str(Path(args.input))
    person_mask = np.load(args.person_mask).astype(bool)
    ball_mask = np.load(args.ball_mask).astype(bool)
    total_frames, fps, _ = get_video_info(input_path)
    if len(person_mask) != total_frames or len(ball_mask) != total_frames:
        print("Error: mask length mismatch with video", file=sys.stderr)
        return 1

    stats = export_intersect_video(
        input_path,
        args.output,
        person_mask,
        ball_mask,
        fps,
        person_padding=args.person_padding,
        person_min_keep_frames=args.person_min_keep_frames,
        ball_padding=args.ball_padding,
        ball_min_keep_frames=args.ball_min_keep_frames,
        threshold=args.threshold,
        metadata={"ball_detect_stride": args.ball_detect_stride},
    )

    print(
        f"Intersect: {stats['kept_duration_sec']:.1f}s / "
        f"{stats['total_duration_sec']:.1f}s, {stats['segment_count']} segments"
    )
    if stats["segment_count"] == 0:
        print("No segments to export", file=sys.stderr)
        return 1

    print(f"Exported: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
