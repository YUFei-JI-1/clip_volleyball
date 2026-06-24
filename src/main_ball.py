"""CLI entry point for ball-based video clipping."""

import argparse
import sys
from pathlib import Path

from ball_detector import detect_ball_mask
from ball_pipeline import detect_ball_for_clip, resolve_analyze_frames
from debug_export import export_ball_debug, export_ball_overlay_video
from defaults import (
    BALL_MIN_KEEP_FRAMES,
    BALL_ON_SCREEN_MARGIN,
    BALL_PADDING,
    BALL_TARGET_RAW_RATIO,
    BALL_THRESHOLD,
)
from detector import get_video_info
from paths import default_model_path
from pipeline import run_clip_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clip videos by keeping frames where the ball is on screen.",
    )
    parser.add_argument("--input", required=True, help="Input video path")
    parser.add_argument(
        "--model",
        default=str(default_model_path()),
        help="Path to ONNX ball tracking model",
    )
    parser.add_argument(
        "--output",
        default="output/clipped_ball.mp4",
        help="Output video path (default: output/clipped_ball.mp4)",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=BALL_PADDING,
        help="Frames to keep before/after ball frames (default: 15)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=BALL_THRESHOLD,
        help="Ball heatmap detection threshold (default: 0.7)",
    )
    parser.add_argument(
        "--on-screen-margin",
        type=int,
        default=BALL_ON_SCREEN_MARGIN,
        help="Pixels from frame edge; ball must be inside (default: 0)",
    )
    parser.add_argument(
        "--min-keep-frames",
        type=int,
        default=BALL_MIN_KEEP_FRAMES,
        help="Minimum segment length in frames; drops short segments (default: 50)",
    )
    parser.add_argument(
        "--preview",
        default=None,
        help="Write segment preview JSON to this path",
    )
    parser.add_argument(
        "--cache",
        default=None,
        help="Path to save/load ball detection mask (.npy)",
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
        help="Write ball_frames.csv, mask_timeline.png (works with --cache)",
    )
    parser.add_argument(
        "--debug-overlay",
        action="store_true",
        help="With --debug-dir, also write debug_overlay.mp4",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Analyze/export only the first N frames",
    )
    parser.add_argument(
        "--analyze-fraction",
        type=float,
        default=None,
        help="Analyze/export only the first fraction of frames (e.g. 0.2)",
    )
    parser.add_argument(
        "--detect-stride",
        type=int,
        default=1,
        help="Run ball ONNX every N frames; gap-fill skipped frames (default: 1)",
    )
    parser.add_argument(
        "--auto-threshold",
        action="store_true",
        help="Pick threshold so raw ball hit ratio ≈ --target-raw-ratio (one ONNX pass + cache)",
    )
    parser.add_argument(
        "--target-raw-ratio",
        type=float,
        default=BALL_TARGET_RAW_RATIO,
        help="Target raw ball hit ratio for --auto-threshold (default: 0.12)",
    )
    parser.add_argument(
        "--score-cache",
        default=None,
        help="Base path for heatmap cache (.heatmaps.npy); default derived from --cache or output dir",
    )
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
    full_frames, fps, _ = get_video_info(input_path)
    analyze_frames = resolve_analyze_frames(
        full_frames, args.max_frames, args.analyze_fraction,
    )
    if analyze_frames < full_frames:
        print(
            f"Video: {full_frames} frames total; analyzing/exporting first "
            f"{analyze_frames} ({100 * analyze_frames / full_frames:.1f}%)"
        )
    else:
        print(f"Video: {full_frames} frames, {fps:.2f} fps, {full_frames / fps:.1f}s")

    max_frames_kw = analyze_frames if analyze_frames < full_frames else None
    details = None

    if args.auto_threshold:
        mask, fps, chosen_t = detect_ball_for_clip(
            args, input_path, model_path, max_frames_kw,
        )
        args.threshold = chosen_t
    elif args.debug_dir or args.debug_overlay:
        detect_kwargs = {
            "threshold": args.threshold,
            "on_screen_margin": args.on_screen_margin,
            "cache_path": args.cache,
            "max_frames": max_frames_kw,
            "detect_stride": args.detect_stride,
        }
        result = detect_ball_mask(
            input_path,
            model_path,
            return_details=True,
            **detect_kwargs,
        )
        mask, fps, details = result
    else:
        detect_kwargs = {
            "threshold": args.threshold,
            "on_screen_margin": args.on_screen_margin,
            "cache_path": args.cache,
            "max_frames": max_frames_kw,
            "detect_stride": args.detect_stride,
        }
        mask, fps = detect_ball_mask(input_path, model_path, **detect_kwargs)
        details = None

    total_frames = len(mask)
    ball_frames = int(mask.sum())
    print(
        f"Frames with ball on screen: {ball_frames} "
        f"({100 * ball_frames / total_frames:.1f}%)"
    )

    if args.debug_dir:
        export_ball_debug(
            args.debug_dir,
            mask,
            fps,
            args.padding,
            args.min_keep_frames,
            frame_details=details,
        )
        if args.debug_overlay:
            export_ball_overlay_video(
                input_path,
                args.debug_dir,
                mask,
                fps,
                args.padding,
                args.min_keep_frames,
                frame_details=details,
                threshold=args.threshold,
            )

    return run_clip_pipeline(
        mask,
        fps,
        total_frames,
        input_path,
        args,
        "Warning: no segments to export. Try lowering --threshold or increasing --padding.",
    )


if __name__ == "__main__":
    sys.exit(main())
