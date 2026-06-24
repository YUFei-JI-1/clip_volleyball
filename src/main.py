"""CLI entry point for volleyball video person-frame clipping."""

import argparse
import sys
from pathlib import Path

from debug_export import export_person_debug
from defaults import (
    PERSON_CONF,
    PERSON_DETECT_STRIDE,
    PERSON_IMGSZ,
    PERSON_MIN_KEEP_FRAMES,
    PERSON_PADDING,
)
from detector import detect_person_mask, get_video_info
from pipeline import run_clip_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clip volleyball training videos by removing frames without persons.",
    )
    parser.add_argument("--input", required=True, help="Input video path")
    parser.add_argument(
        "--output",
        default="output/clipped.mp4",
        help="Output video path (default: output/clipped.mp4)",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=PERSON_PADDING,
        help="Frames to keep before/after person frames (default: 15)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=PERSON_CONF,
        help="Person detection confidence threshold (default: 0.35)",
    )
    parser.add_argument(
        "--detect-stride",
        type=int,
        default=PERSON_DETECT_STRIDE,
        help="Detect every N frames (default: 1)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=PERSON_IMGSZ,
        help="YOLO inference size (default: 416)",
    )
    parser.add_argument(
        "--min-keep-frames",
        type=int,
        default=PERSON_MIN_KEEP_FRAMES,
        help="Minimum segment length in frames (default: 30)",
    )
    parser.add_argument(
        "--preview",
        default=None,
        help="Write segment preview JSON to this path",
    )
    parser.add_argument(
        "--cache",
        default=None,
        help="Path to save/load detection mask (.npy)",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Skip video export (useful with --preview)",
    )
    parser.add_argument(
        "--ffmpeg",
        default=None,
        help="Path to ffmpeg executable (auto-detects Gyan build if omitted)",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Export video without audio track",
    )
    parser.add_argument(
        "--opencv-only",
        action="store_true",
        help="Export with OpenCV only (no audio, skips FFmpeg)",
    )
    parser.add_argument(
        "--debug-dir",
        default=None,
        help="Write per-frame CSV and mask_timeline.png (works with --cache)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = str(Path(args.input))
    if not Path(input_path).exists():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1

    print(f"Input: {input_path}")
    total_frames, fps, _ = get_video_info(input_path)
    print(f"Video: {total_frames} frames, {fps:.2f} fps, {total_frames / fps:.1f}s")

    mask, fps = detect_person_mask(
        input_path,
        conf=args.conf,
        imgsz=args.imgsz,
        detect_stride=args.detect_stride,
        cache_path=args.cache,
    )

    person_frames = int(mask.sum())
    print(f"Frames with person detected: {person_frames} ({100 * person_frames / total_frames:.1f}%)")

    if args.debug_dir:
        export_person_debug(
            args.debug_dir,
            mask,
            fps,
            args.padding,
            args.min_keep_frames,
        )

    return run_clip_pipeline(
        mask,
        fps,
        total_frames,
        input_path,
        args,
        "Warning: no segments to export. Try lowering --conf or --min-keep-frames.",
    )


if __name__ == "__main__":
    sys.exit(main())
