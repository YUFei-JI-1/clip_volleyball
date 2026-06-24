"""Benchmark ball detect_stride on one video; write summary CSV + per-stride debug."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from ball_detector import detect_ball_mask
from debug_export import export_ball_debug
from detector import get_video_info
from exporter import export_segments
from mask_analysis import compute_clip_stats, mask_to_final_keep_mask
from paths import default_model_path
from segments import expand_mask, merge_segments, write_preview

_DEFAULT_MODEL = default_model_path()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark ball detect_stride values.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="output/stride_bench")
    parser.add_argument("--model", default=str(_DEFAULT_MODEL))
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--padding", type=int, default=15)
    parser.add_argument("--min-keep-frames", type=int, default=50)
    parser.add_argument(
        "--strides",
        default="1,2,3,4",
        help="Comma-separated detect_stride values",
    )
    return parser.parse_args()


def _parse_int_list(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _mask_iou(a, b) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return 1.0 if union == 0 else inter / union


def main() -> int:
    args = parse_args()
    input_path = str(Path(args.input))
    if not Path(input_path).exists():
        print(f"Error: not found: {input_path}", file=sys.stderr)
        return 1

    strides = _parse_int_list(args.strides)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    model_path = str(Path(args.model))

    total_frames, fps, _ = get_video_info(input_path)
    print(f"Input: {input_path} ({total_frames} frames, {fps:.2f} fps)")

    rows = []
    ref_keep = None

    for stride in strides:
        stride_dir = out_root / f"str_{stride}"
        stride_dir.mkdir(parents=True, exist_ok=True)
        cache_path = str(stride_dir / "ball_mask.npy")

        print(f"\n=== stride={stride} ===")
        t0 = time.perf_counter()
        mask, fps, details = detect_ball_mask(
            input_path,
            model_path,
            threshold=args.threshold,
            cache_path=cache_path,
            return_details=True,
            detect_stride=stride,
        )
        detect_sec = time.perf_counter() - t0

        stats = compute_clip_stats(
            mask, fps, args.padding, args.min_keep_frames,
        )
        keep = mask_to_final_keep_mask(mask, args.padding, args.min_keep_frames)
        if ref_keep is None:
            ref_keep = keep
            iou = 1.0
        else:
            iou = _mask_iou(keep, ref_keep)

        export_ball_debug(
            str(stride_dir),
            mask,
            fps,
            args.padding,
            args.min_keep_frames,
            frame_details=details,
        )

        preview_path = stride_dir / "ball_segments.json"
        expanded = expand_mask(mask, args.padding)
        segments = merge_segments(expanded, min_keep_frames=args.min_keep_frames)
        write_preview(segments, fps, total_frames, str(preview_path))

        clip_path = stride_dir / "clipped_ball.mp4"
        if segments:
            print(f"  Exporting {clip_path}")
            export_segments(
                input_path,
                str(clip_path),
                segments,
                fps,
            )
        else:
            print("  No segments to export")

        row = {
            "detect_stride": stride,
            "detect_sec": round(detect_sec, 2),
            "detect_fps": round(len(mask) / detect_sec, 2),
            "raw_ball_frames": int(mask.sum()),
            "raw_ball_ratio": round(mask.sum() / len(mask), 4),
            "segment_count": stats["segment_count"],
            "kept_sec": stats["kept_duration_sec"],
            "kept_ratio": round(stats["kept_duration_sec"] / stats["total_duration_sec"], 4),
            "final_keep_iou_vs_stride1": round(iou, 4),
        }
        rows.append(row)

        report = {
            "input": input_path,
            "params": {
                "threshold": args.threshold,
                "padding": args.padding,
                "min_keep_frames": args.min_keep_frames,
                "detect_stride": stride,
                "stride_gap_fill": "bridge",
            },
            "timing": {
                "detect_sec": row["detect_sec"],
                "detect_fps": row["detect_fps"],
            },
            "ball_only": stats,
            "raw_ball_frames": row["raw_ball_frames"],
            "raw_ball_ratio": row["raw_ball_ratio"],
            "final_keep_iou_vs_stride1": row["final_keep_iou_vs_stride1"],
        }
        with open(stride_dir / "report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(
            f"  detect: {row['detect_sec']}s ({row['detect_fps']} fps) | "
            f"raw {100 * row['raw_ball_ratio']:.1f}% | "
            f"kept {row['kept_sec']}s ({100 * row['kept_ratio']:.1f}%) | "
            f"segments {row['segment_count']} | IoU vs str1 {row['final_keep_iou_vs_stride1']}"
        )

    summary_path = out_root / "summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSummary: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
