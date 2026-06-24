"""CLI: clip video keeping frames with both person and ball on raw timeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ball_pipeline import detect_ball_for_clip, resolve_analyze_frames
from debug_export import export_ball_debug, export_person_debug
from defaults import (
    BALL_ON_SCREEN_MARGIN,
    BALL_TARGET_RAW_RATIO,
    BALL_THRESHOLD,
    BOTH_BALL_MIN_KEEP_FRAMES,
    BOTH_BALL_PADDING,
    BOTH_PERSON_MIN_KEEP_FRAMES,
    BOTH_PERSON_PADDING,
    PERSON_CONF,
    PERSON_DETECT_STRIDE,
    PERSON_IMGSZ,
)
from detector import detect_person_mask, get_video_info
from intersect import build_intersect_keep_mask, export_intersect_video
from mask_analysis import compute_stats_from_keep_mask
from paths import default_model_path
from segments import merge_segments, write_preview


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Clip video keeping segments where at least one person AND the ball "
            "are on screen (intersection on the original timeline)."
        ),
    )
    parser.add_argument("--input", required=True, help="Input video path")
    parser.add_argument(
        "--output",
        default="output/clipped_both.mp4",
        help="Output video path (default: output/clipped_both.mp4)",
    )
    parser.add_argument(
        "--model",
        default=str(default_model_path()),
        help="ONNX ball model path",
    )
    parser.add_argument("--person-padding", type=int, default=BOTH_PERSON_PADDING)
    parser.add_argument("--person-conf", type=float, default=PERSON_CONF)
    parser.add_argument("--person-detect-stride", type=int, default=PERSON_DETECT_STRIDE)
    parser.add_argument("--person-imgsz", type=int, default=PERSON_IMGSZ)
    parser.add_argument(
        "--person-min-keep-frames",
        type=int,
        default=BOTH_PERSON_MIN_KEEP_FRAMES,
    )
    parser.add_argument("--person-cache", default=None, help="Person mask .npy cache")
    parser.add_argument("--ball-padding", type=int, default=BOTH_BALL_PADDING)
    parser.add_argument("--threshold", type=float, default=BALL_THRESHOLD)
    parser.add_argument("--on-screen-margin", type=int, default=BALL_ON_SCREEN_MARGIN)
    parser.add_argument("--ball-detect-stride", type=int, default=1)
    parser.add_argument(
        "--ball-min-keep-frames",
        type=int,
        default=BOTH_BALL_MIN_KEEP_FRAMES,
    )
    parser.add_argument("--ball-cache", default=None, help="Ball mask .npy cache")
    parser.add_argument(
        "--auto-threshold",
        action="store_true",
        help="Pick ball threshold to match --target-raw-ratio",
    )
    parser.add_argument(
        "--target-raw-ratio",
        type=float,
        default=BALL_TARGET_RAW_RATIO,
    )
    parser.add_argument("--score-cache", default=None, help="Heatmap cache base path")
    parser.add_argument("--preview", default=None, help="Segment preview JSON path")
    parser.add_argument("--no-export", action="store_true")
    parser.add_argument("--ffmpeg", default=None)
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--opencv-only", action="store_true")
    parser.add_argument("--debug-dir", default=None, help="Debug CSV + timeline PNG")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--analyze-fraction", type=float, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = str(Path(args.input))
    if not Path(input_path).exists():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1

    model_path = str(Path(args.model))
    if not Path(model_path).exists():
        print(f"Error: model not found: {model_path}", file=sys.stderr)
        print("Run: python scripts/download_assets.py", file=sys.stderr)
        return 1

    print(f"Input: {input_path}")
    print(f"Model: {model_path}")
    total_frames, fps, _ = get_video_info(input_path)
    analyze_frames = resolve_analyze_frames(
        total_frames, args.max_frames, args.analyze_fraction,
    )
    max_frames_kw = analyze_frames if analyze_frames < total_frames else None
    if max_frames_kw is not None:
        print(f"Analyzing first {analyze_frames} / {total_frames} frames")

    person_mask, _ = detect_person_mask(
        input_path,
        conf=args.person_conf,
        imgsz=args.person_imgsz,
        detect_stride=args.person_detect_stride,
        cache_path=args.person_cache,
        max_frames=max_frames_kw,
    )
    print(
        f"Person frames: {int(person_mask.sum())} "
        f"({100 * person_mask.sum() / len(person_mask):.1f}%)"
    )

    ball_mask, ball_fps, chosen_threshold = detect_ball_for_clip(
        args, input_path, model_path, max_frames_kw,
    )
    print(
        f"Ball frames: {int(ball_mask.sum())} "
        f"({100 * ball_mask.sum() / len(ball_mask):.1f}%)"
    )

    if args.debug_dir:
        debug_root = Path(args.debug_dir)
        export_person_debug(
            str(debug_root / "person"),
            person_mask,
            ball_fps,
            args.person_padding,
            args.person_min_keep_frames,
        )
        export_ball_debug(
            str(debug_root / "ball"),
            ball_mask,
            ball_fps,
            args.ball_padding,
            args.ball_min_keep_frames,
        )

    if args.no_export:
        keep = build_intersect_keep_mask(
            person_mask,
            ball_mask,
            args.person_padding,
            args.person_min_keep_frames,
            args.ball_padding,
            args.ball_min_keep_frames,
        )
        stats = compute_stats_from_keep_mask(keep, ball_fps)
        print(
            f"Intersect preview: {stats['kept_duration_sec']:.1f}s / "
            f"{stats['total_duration_sec']:.1f}s, {stats['segment_count']} segments"
        )
        if args.preview:
            segments = merge_segments(keep, min_keep_frames=1)
            write_preview(segments, ball_fps, len(person_mask), args.preview)
            print(f"Preview written: {args.preview}")
        print("Skipping export (--no-export).")
        return 0

    stats = export_intersect_video(
        input_path,
        args.output,
        person_mask,
        ball_mask,
        ball_fps,
        person_padding=args.person_padding,
        person_min_keep_frames=args.person_min_keep_frames,
        ball_padding=args.ball_padding,
        ball_min_keep_frames=args.ball_min_keep_frames,
        threshold=chosen_threshold,
        preview_path=args.preview,
        ffmpeg_path=args.ffmpeg,
        no_audio=args.no_audio,
        opencv_only=args.opencv_only,
        metadata={
            "ball_detect_stride": args.ball_detect_stride,
            "person_detect_stride": args.person_detect_stride,
            "auto_threshold": args.auto_threshold,
        },
    )

    print(
        f"Intersect: {stats['kept_duration_sec']:.1f}s / "
        f"{stats['total_duration_sec']:.1f}s, {stats['segment_count']} segments"
    )
    if stats["segment_count"] == 0:
        print(
            "Warning: no segments to export. Try lowering thresholds or padding.",
            file=sys.stderr,
        )
        return 1

    print(f"Exported: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
