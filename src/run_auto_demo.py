"""Run auto-threshold demo: ball-only + person∩ball on selected videos."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from ball_pipeline import detect_ball_for_clip
from defaults import (
    BALL_TARGET_RAW_RATIO,
    BALL_THRESHOLD,
    BOTH_BALL_MIN_KEEP_FRAMES,
    BOTH_BALL_PADDING,
    PERSON_DETECT_STRIDE,
)
from detector import detect_person_mask
from intersect import export_intersect_video
from mask_analysis import compute_clip_stats
from paths import default_model_path, project_root
from pipeline import run_clip_pipeline


def _input_path(stem: str) -> Path:
    ex = project_root() / "example"
    for ext in (".mp4", ".mov"):
        p = ex / f"{stem}{ext}"
        if p.exists():
            return p
    if stem.isdigit():
        for p in sorted(ex.glob(f"*{stem}*")):
            if p.suffix.lower() in (".mp4", ".mov"):
                return p
    raise FileNotFoundError(f"No example video for stem {stem}")


class _BallArgs:
    """Minimal namespace for ball_pipeline.detect_ball_for_clip."""

    auto_threshold = True
    target_raw_ratio = BALL_TARGET_RAW_RATIO
    on_screen_margin = 0
    threshold = BALL_THRESHOLD
    detect_stride = 1
    ball_detect_stride = 1

    def __init__(
        self,
        *,
        target_raw_ratio: float,
        score_cache: str,
        ball_cache: str,
        output: str,
    ):
        self.target_raw_ratio = target_raw_ratio
        self.score_cache = score_cache
        self.ball_cache = ball_cache
        self.output = output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", default="demo")
    parser.add_argument("--target-raw-ratio", type=float, default=BALL_TARGET_RAW_RATIO)
    parser.add_argument("--padding", type=int, default=BOTH_BALL_PADDING)
    parser.add_argument("--min-keep-frames", type=int, default=BOTH_BALL_MIN_KEEP_FRAMES)
    parser.add_argument("--output-root", default="output")
    parser.add_argument(
        "--output-tag",
        default=None,
        help="Subfolder name under output/<video>/ (default: auto_target{ratio*100:.0f})",
    )
    args = parser.parse_args()

    ratio_tag = args.output_tag or f"auto_target{int(round(args.target_raw_ratio * 100))}"
    stems = [s.strip() for s in args.videos.split(",") if s.strip()]
    rows: list[dict] = []

    for stem in stems:
        input_path = _input_path(stem)
        root = Path(args.output_root) / stem / ratio_tag
        person_cache = str(root / "person" / "person_mask.npy")
        ball_dir = root / "ball"
        score_base = str(ball_dir / "ball_scores")
        root.mkdir(parents=True, exist_ok=True)

        person_mask, fps = detect_person_mask(
            str(input_path),
            detect_stride=PERSON_DETECT_STRIDE,
            cache_path=person_cache,
        )
        _ = person_mask  # cached for intersect

        ball_args = _BallArgs(
            target_raw_ratio=args.target_raw_ratio,
            score_cache=score_base,
            ball_cache=str(ball_dir / "ball_mask.npy"),
            output=str(ball_dir / "clipped_ball.mp4"),
        )
        ball_mask, ball_fps, chosen_t = detect_ball_for_clip(
            ball_args,
            str(input_path),
            str(default_model_path()),
            None,
        )
        ball_clip_args = argparse.Namespace(
            padding=args.padding,
            min_keep_frames=args.min_keep_frames,
            preview=None,
            no_export=False,
            output=str(ball_dir / "clipped_ball.mp4"),
            ffmpeg=None,
            no_audio=False,
            opencv_only=False,
        )
        run_clip_pipeline(
            ball_mask,
            ball_fps,
            len(ball_mask),
            str(input_path),
            ball_clip_args,
            "Warning: no ball segments.",
        )

        auto_info = json.loads(
            (ball_dir / "auto_threshold.json").read_text(encoding="utf-8"),
        )

        pball_out = root / "pball" / "clipped_both.mp4"
        export_intersect_video(
            str(input_path),
            str(pball_out),
            np.load(person_cache).astype(bool),
            ball_mask,
            fps,
            person_padding=args.padding,
            person_min_keep_frames=args.min_keep_frames,
            ball_padding=args.padding,
            ball_min_keep_frames=args.min_keep_frames,
            threshold=chosen_t,
        )

        ball_stats = compute_clip_stats(
            ball_mask, fps, args.padding, args.min_keep_frames,
        )
        pball_preview = json.loads(
            (pball_out.parent / "segments.json").read_text(encoding="utf-8"),
        )

        for pipeline, kept, segs in [
            ("ball_only", ball_stats["kept_duration_sec"], ball_stats["segment_count"]),
            (
                "person_intersect_ball",
                pball_preview["kept_duration_sec"],
                pball_preview["segment_count"],
            ),
        ]:
            rows.append({
                "video": stem,
                "pipeline": pipeline,
                "chosen_threshold": auto_info["chosen_threshold"],
                "target_raw_ratio_pct": round(100 * args.target_raw_ratio, 2),
                "actual_raw_ratio_pct": round(100 * auto_info["actual_raw_ratio"], 2),
                "kept_sec": kept,
                "segment_count": segs,
            })

    summary_path = Path(args.output_root) / f"{ratio_tag}_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSummary: {summary_path}")
    for row in rows:
        print(
            f"{row['video']} {row['pipeline']:22s} T={row['chosen_threshold']:.4f} "
            f"raw={row['actual_raw_ratio_pct']:.1f}% kept={row['kept_sec']:.1f}s"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
