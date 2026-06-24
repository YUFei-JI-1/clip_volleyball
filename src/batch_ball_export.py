"""Batch ball-only + person∩ball exports with raw ball hit-rate summary."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from ball_detector import detect_ball_mask
from defaults import BALL_THRESHOLD
from detector import detect_person_mask, get_video_info
from exporter import export_segments
from mask_analysis import compute_clip_stats, mask_to_final_keep_mask
from paths import default_model_path, project_root
from segments import expand_mask, merge_segments

_DEFAULT_MODEL = default_model_path()


def _thr_label(threshold: float) -> str:
    s = f"{threshold:.2f}".replace(".", "")
    return f"thr{s}"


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch ball / person∩ball exports.")
    parser.add_argument(
        "--videos",
        default="demo",
        help="Comma-separated stems under example/ (e.g. demo -> demo.mp4)",
    )
    parser.add_argument(
        "--thresholds",
        default=f"{BALL_THRESHOLD}",
        help="Comma-separated ball thresholds",
    )
    parser.add_argument("--output-root", default="output")
    parser.add_argument("--model", default=str(_DEFAULT_MODEL))
    parser.add_argument("--ball-padding", type=int, default=15)
    parser.add_argument("--ball-min-keep-frames", type=int, default=50)
    parser.add_argument("--ball-detect-stride", type=int, default=1)
    parser.add_argument("--person-padding", type=int, default=15)
    parser.add_argument("--person-min-keep-frames", type=int, default=30)
    parser.add_argument("--person-detect-stride", type=int, default=5)
    return parser.parse_args()


def _export_ball_only(
    input_path: str,
    ball_mask: np.ndarray,
    fps: float,
    out_mp4: Path,
    padding: int,
    min_keep_frames: int,
) -> dict:
    stats = compute_clip_stats(ball_mask, fps, padding, min_keep_frames)
    segments = merge_segments(
        expand_mask(ball_mask, padding),
        min_keep_frames=min_keep_frames,
    )
    if segments:
        export_segments(input_path, str(out_mp4), segments, fps)
    return stats


def _export_intersect(
    input_path: str,
    person_mask: np.ndarray,
    ball_mask: np.ndarray,
    fps: float,
    out_mp4: Path,
    person_padding: int,
    person_mk: int,
    ball_padding: int,
    ball_mk: int,
) -> dict:
    keep_person = mask_to_final_keep_mask(person_mask, person_padding, person_mk)
    keep_ball = mask_to_final_keep_mask(ball_mask, ball_padding, ball_mk)
    keep = keep_person & keep_ball
    segments = merge_segments(keep, min_keep_frames=1)
    kept_frames = sum(end - start + 1 for start, end in segments)
    total = len(keep)
    if segments:
        export_segments(input_path, str(out_mp4), segments, fps)
    return {
        "kept_frames": kept_frames,
        "kept_duration_sec": round(kept_frames / fps, 3),
        "segment_count": len(segments),
        "total_frames": total,
    }


def main() -> int:
    args = parse_args()
    model_path = str(Path(args.model))
    stems = [s.strip() for s in args.videos.split(",") if s.strip()]
    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]

    summary_rows: list[dict] = []

    for stem in stems:
        input_path = str(_input_path(stem))
        video_root = Path(args.output_root) / stem
        video_root.mkdir(parents=True, exist_ok=True)
        total_frames, fps, _ = get_video_info(input_path)
        print(f"\n{'='*60}\n{stem}: {total_frames} frames, {total_frames/fps:.1f}s\n{'='*60}")

        person_cache = str(video_root / "person" / "person_mask.npy")
        print("Person detection (once)...")
        person_mask, _ = detect_person_mask(
            input_path,
            detect_stride=args.person_detect_stride,
            cache_path=person_cache,
        )

        for threshold in thresholds:
            label = _thr_label(threshold)
            ball_dir = video_root / f"ball_{label}"
            pball_dir = video_root / f"pball_{label}_raw"
            ball_dir.mkdir(parents=True, exist_ok=True)
            pball_dir.mkdir(parents=True, exist_ok=True)
            ball_cache = str(ball_dir / "ball_mask.npy")

            print(f"\nBall detect threshold={threshold} stride={args.ball_detect_stride}...")
            ball_mask, _ = detect_ball_mask(
                input_path,
                model_path,
                threshold=threshold,
                cache_path=ball_cache,
                detect_stride=args.ball_detect_stride,
            )
            raw_frames = int(ball_mask.sum())
            raw_ratio = raw_frames / len(ball_mask)

            ball_mp4 = ball_dir / "clipped_ball.mp4"
            print(f"  Export ball-only -> {ball_mp4}")
            ball_stats = _export_ball_only(
                input_path,
                ball_mask,
                fps,
                ball_mp4,
                args.ball_padding,
                args.ball_min_keep_frames,
            )
            summary_rows.append({
                "video": stem,
                "threshold": threshold,
                "pipeline": "ball_only",
                "raw_ball_frames": raw_frames,
                "total_frames": total_frames,
                "raw_ball_ratio_pct": round(100 * raw_ratio, 2),
                "kept_sec": ball_stats["kept_duration_sec"],
                "segment_count": ball_stats["segment_count"],
                "output": str(ball_mp4),
            })

            pball_mp4 = pball_dir / "clipped_ball.mp4"
            print(f"  Export person∩ball -> {pball_mp4}")
            pball_stats = _export_intersect(
                input_path,
                person_mask,
                ball_mask,
                fps,
                pball_mp4,
                args.person_padding,
                args.person_min_keep_frames,
                args.ball_padding,
                args.ball_min_keep_frames,
            )
            summary_rows.append({
                "video": stem,
                "threshold": threshold,
                "pipeline": "person_intersect_ball",
                "raw_ball_frames": raw_frames,
                "total_frames": total_frames,
                "raw_ball_ratio_pct": round(100 * raw_ratio, 2),
                "kept_sec": pball_stats["kept_duration_sec"],
                "segment_count": pball_stats["segment_count"],
                "output": str(pball_mp4),
            })

    summary_path = Path(args.output_root) / "batch_ball_export_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    meta = {
        "ball_padding": args.ball_padding,
        "ball_min_keep_frames": args.ball_min_keep_frames,
        "ball_detect_stride": args.ball_detect_stride,
        "person_padding": args.person_padding,
        "person_min_keep_frames": args.person_min_keep_frames,
        "person_detect_stride": args.person_detect_stride,
        "thresholds": thresholds,
        "videos": stems,
    }
    with open(Path(args.output_root) / "batch_ball_export_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\n{'='*60}\nSummary: {summary_path}\n{'='*60}")
    for row in summary_rows:
        print(
            f"{row['video']} thr={row['threshold']} {row['pipeline']:22s} "
            f"raw_ball={row['raw_ball_ratio_pct']:5.1f}% kept={row['kept_sec']:.1f}s"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
