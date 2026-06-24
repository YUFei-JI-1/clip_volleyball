"""Batch threshold sweep: ball-only pipeline (optional person A/B compare)."""

import argparse
import csv
import json
import sys
from pathlib import Path

from ball_detector import detect_ball_mask
from compare_pipelines import _write_html_report
from debug_export import export_ball_debug
from detector import detect_person_mask, get_video_info
from mask_analysis import (
    compute_clip_stats,
    compute_stats_from_keep_mask,
    mask_diff_segments,
    mask_to_final_keep_mask,
)
from paths import default_model_path
from segments import expand_mask, merge_segments, write_preview

_DEFAULT_MODEL = default_model_path()


def _format_thr_dir(threshold: float) -> str:
    s = f"{threshold:.2f}"
    return f"thr_{s.replace('.', '_')}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep ball threshold; save CSV/JSON/HTML per value.",
    )
    parser.add_argument("--input", required=True, help="Source video (e.g. example/demo.mp4)")
    parser.add_argument(
        "--output-dir",
        default="output/threshold_sweep",
        help="Root output directory",
    )
    parser.add_argument("--model", default=str(_DEFAULT_MODEL))
    parser.add_argument("--padding", type=int, default=15)
    parser.add_argument("--min-keep-frames", type=int, default=50)
    parser.add_argument(
        "--thresholds",
        default="0.58,0.60,0.65,0.68",
        help="Comma-separated ball heatmap thresholds",
    )
    parser.add_argument("--detect-stride", type=int, default=5)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Analyze only the first N frames (for faster sweeps on long videos)",
    )
    parser.add_argument(
        "--analyze-fraction",
        type=float,
        default=None,
        help="Analyze only the first fraction of frames (e.g. 0.2 = first 1/5)",
    )
    parser.add_argument(
        "--ball-only",
        action="store_true",
        help="Skip YOLO person detection; sweep ball-only clip stats only",
    )
    return parser.parse_args()


def _parse_thresholds(s: str) -> list[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def resolve_analyze_frames(
    total_frames: int,
    max_frames: int | None,
    analyze_fraction: float | None,
) -> int:
    if max_frames is not None:
        return min(total_frames, max_frames)
    if analyze_fraction is not None:
        if not 0 < analyze_fraction <= 1:
            raise ValueError("--analyze-fraction must be in (0, 1]")
        return max(1, int(total_frames * analyze_fraction))
    return total_frames


def build_compare_report(
    input_path: str,
    fps: float,
    total_frames: int,
    full_total_frames: int,
    duration_sec: float,
    threshold: float,
    padding: int,
    min_keep_frames: int,
    detect_stride: int,
    analyze_fraction: float | None,
    stats_a: dict,
    keep_person,
    ball_mask_raw,
    stats_c: dict,
    keep_ball_raw,
    keep_sequential_raw,
    stats_b: dict,
) -> dict:
    return {
        "input": input_path,
        "fps": fps,
        "total_frames": total_frames,
        "full_total_frames": full_total_frames,
        "analyze_fraction": analyze_fraction,
        "total_duration_sec": round(duration_sec, 3),
        "full_duration_sec": round(full_total_frames / fps, 3),
        "params": {
            "padding": padding,
            "min_keep_frames": min_keep_frames,
            "threshold": threshold,
            "detect_stride": detect_stride,
            "person_then_ball_method": "approx_intersection_on_raw_timeline",
        },
        "paths": {
            "person_only": stats_a,
            "person_then_ball": stats_b,
            "ball_only": stats_c,
        },
        "diffs": {
            "ball_only_extra_vs_sequential": mask_diff_segments(
                keep_ball_raw, keep_sequential_raw, fps,
            ),
            "sequential_extra_vs_ball_only": mask_diff_segments(
                keep_sequential_raw, keep_ball_raw, fps,
            ),
            "person_only_extra_vs_ball_only": mask_diff_segments(
                keep_person, keep_ball_raw, fps,
            ),
        },
        "decision_hints": {
            "ball_vs_sequential_ratio": round(
                stats_c["kept_duration_sec"] / max(stats_b["kept_duration_sec"], 0.001),
                3,
            ),
        },
    }


def build_ball_only_report(
    input_path: str,
    fps: float,
    total_frames: int,
    full_total_frames: int,
    duration_sec: float,
    threshold: float,
    padding: int,
    min_keep_frames: int,
    analyze_fraction: float | None,
    ball_mask_raw,
    stats: dict,
) -> dict:
    raw_ball_frames = int(ball_mask_raw.sum())
    return {
        "input": input_path,
        "pipeline": "ball_only",
        "fps": fps,
        "total_frames": total_frames,
        "full_total_frames": full_total_frames,
        "analyze_fraction": analyze_fraction,
        "total_duration_sec": round(duration_sec, 3),
        "full_duration_sec": round(full_total_frames / fps, 3),
        "params": {
            "padding": padding,
            "min_keep_frames": min_keep_frames,
            "threshold": threshold,
        },
        "ball_only": stats,
        "raw_ball_frames": raw_ball_frames,
        "raw_ball_ratio": round(raw_ball_frames / max(total_frames, 1), 4),
    }


def run_one_threshold_ball_only(
    threshold: float,
    input_path: str,
    model_path: str,
    thr_dir: Path,
    fps: float,
    total_frames: int,
    full_total_frames: int,
    duration_sec: float,
    padding: int,
    min_keep_frames: int,
    analyze_fraction: float | None,
) -> dict:
    thr_dir.mkdir(parents=True, exist_ok=True)
    ball_cache = str(thr_dir / "ball_mask.npy")

    print(f"\n{'='*60}")
    print(f"Threshold {threshold} → {thr_dir}")
    print(f"{'='*60}")

    ball_mask_raw, _, details = detect_ball_mask(
        input_path,
        model_path,
        threshold=threshold,
        cache_path=ball_cache,
        return_details=True,
        max_frames=total_frames,
    )

    export_ball_debug(
        str(thr_dir),
        ball_mask_raw,
        fps,
        padding,
        min_keep_frames,
        frame_details=details,
    )

    ball_segments = merge_segments(
        expand_mask(ball_mask_raw, padding),
        min_keep_frames=min_keep_frames,
    )
    write_preview(
        ball_segments,
        fps,
        total_frames,
        str(thr_dir / "ball_segments.json"),
    )

    stats = compute_clip_stats(ball_mask_raw, fps, padding, min_keep_frames)
    report = build_ball_only_report(
        input_path,
        fps,
        total_frames,
        full_total_frames,
        duration_sec,
        threshold,
        padding,
        min_keep_frames,
        analyze_fraction,
        ball_mask_raw,
        stats,
    )

    json_path = thr_dir / "report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    raw_pct = 100 * report["raw_ball_ratio"]
    print(
        f"  raw ball: {report['raw_ball_frames']}/{total_frames} ({raw_pct:.1f}%), "
        f"kept: {stats['kept_duration_sec']:.1f}s / {duration_sec:.1f}s "
        f"({100 * stats['kept_duration_sec'] / max(duration_sec, 0.001):.1f}%), "
        f"segments: {stats['segment_count']}"
    )

    return {
        "threshold": threshold,
        "kept_sec": stats["kept_duration_sec"],
        "removed_sec": stats["removed_duration_sec"],
        "analyze_duration_sec": round(duration_sec, 3),
        "kept_ratio": round(stats["kept_duration_sec"] / max(duration_sec, 0.001), 4),
        "raw_ball_frames": report["raw_ball_frames"],
        "raw_ball_ratio": report["raw_ball_ratio"],
        "segment_count": stats["segment_count"],
        "output_dir": str(thr_dir),
    }


def run_one_threshold(
    threshold: float,
    input_path: str,
    model_path: str,
    thr_dir: Path,
    fps: float,
    total_frames: int,
    full_total_frames: int,
    duration_sec: float,
    padding: int,
    min_keep_frames: int,
    detect_stride: int,
    analyze_fraction: float | None,
    stats_a: dict,
    keep_person,
) -> dict:
    thr_dir.mkdir(parents=True, exist_ok=True)
    ball_cache = str(thr_dir / "ball_mask.npy")

    print(f"\n{'='*60}")
    print(f"Threshold {threshold} → {thr_dir}")
    print(f"{'='*60}")

    ball_mask_raw, _, details = detect_ball_mask(
        input_path,
        model_path,
        threshold=threshold,
        cache_path=ball_cache,
        return_details=True,
        max_frames=total_frames,
    )

    export_ball_debug(
        str(thr_dir),
        ball_mask_raw,
        fps,
        padding,
        min_keep_frames,
        frame_details=details,
    )

    expanded = expand_mask(ball_mask_raw, padding)
    ball_segments = merge_segments(expanded, min_keep_frames=min_keep_frames)
    write_preview(
        ball_segments,
        fps,
        total_frames,
        str(thr_dir / "ball_segments.json"),
    )

    stats_c = compute_clip_stats(ball_mask_raw, fps, padding, min_keep_frames)
    keep_ball_raw = mask_to_final_keep_mask(ball_mask_raw, padding, min_keep_frames)
    ball_keep_raw = keep_ball_raw
    keep_sequential_raw = keep_person & ball_keep_raw
    stats_b = compute_stats_from_keep_mask(keep_sequential_raw, fps)
    stats_b["note"] = "Approximated as person∩ball final keep on raw timeline."

    report = build_compare_report(
        input_path,
        fps,
        total_frames,
        full_total_frames,
        duration_sec,
        threshold,
        padding,
        min_keep_frames,
        detect_stride,
        analyze_fraction,
        stats_a,
        keep_person,
        ball_mask_raw,
        stats_c,
        keep_ball_raw,
        keep_sequential_raw,
        stats_b,
    )

    json_path = thr_dir / "report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    html_path = thr_dir / "report.html"
    _write_html_report(html_path, report, duration_sec)

    print(
        f"  ball only (C): {stats_c['kept_duration_sec']:.1f}s, "
        f"person→ball (B): {stats_b['kept_duration_sec']:.1f}s, "
        f"C/B={report['decision_hints']['ball_vs_sequential_ratio']}"
    )

    return {
        "threshold": threshold,
        "ball_only_kept_sec": stats_c["kept_duration_sec"],
        "person_then_ball_kept_sec": stats_b["kept_duration_sec"],
        "ball_only_segments": stats_c["segment_count"],
        "person_then_ball_segments": stats_b["segment_count"],
        "ball_vs_sequential_ratio": report["decision_hints"]["ball_vs_sequential_ratio"],
        "ball_only_extra_segment_count": len(
            report["diffs"]["ball_only_extra_vs_sequential"],
        ),
        "output_dir": str(thr_dir),
    }


def main() -> int:
    args = parse_args()
    input_path = str(Path(args.input))
    if not Path(input_path).exists():
        print(f"Error: not found: {input_path}", file=sys.stderr)
        return 1

    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    model_path = str(Path(args.model))
    thresholds = _parse_thresholds(args.thresholds)

    total_frames, fps, _ = get_video_info(input_path)
    full_total_frames = total_frames
    analyze_frames = resolve_analyze_frames(
        total_frames, args.max_frames, args.analyze_fraction,
    )
    duration_sec = analyze_frames / fps
    analyze_fraction = (
        args.analyze_fraction
        if args.analyze_fraction is not None
        else (analyze_frames / full_total_frames if analyze_frames < full_total_frames else None)
    )

    shared_meta = {
        "input": input_path,
        "pipeline": "ball_only" if args.ball_only else "compare",
        "padding": args.padding,
        "min_keep_frames": args.min_keep_frames,
        "detect_stride": args.detect_stride,
        "thresholds": thresholds,
        "analyze_frames": analyze_frames,
        "full_total_frames": full_total_frames,
        "analyze_fraction": analyze_fraction,
    }

    if args.ball_only:
        print("=== Ball-only threshold sweep (no person detection) ===")
        if analyze_frames < full_total_frames:
            print(
                f"Partial analysis: frames 0–{analyze_frames - 1} "
                f"({analyze_frames}/{full_total_frames}, "
                f"{100 * analyze_frames / full_total_frames:.1f}%)"
            )
    else:
        person_cache = str(root / "person_mask.npy")
        print("=== Shared person detection (once) ===")
        if analyze_frames < full_total_frames:
            print(
                f"Partial analysis: frames 0–{analyze_frames - 1} "
                f"({analyze_frames}/{full_total_frames}, "
                f"{100 * analyze_frames / full_total_frames:.1f}%)"
            )
        person_mask, _ = detect_person_mask(
            input_path,
            detect_stride=args.detect_stride,
            cache_path=person_cache,
            max_frames=analyze_frames,
        )
        stats_a = compute_clip_stats(
            person_mask, fps, args.padding, args.min_keep_frames,
        )
        keep_person = mask_to_final_keep_mask(
            person_mask, args.padding, args.min_keep_frames,
        )
        shared_meta["person_only_kept_sec"] = stats_a["kept_duration_sec"]
        shared_meta["person_mask_cache"] = person_cache

    with open(root / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(shared_meta, f, indent=2, ensure_ascii=False)

    summary_rows = []
    for thr in thresholds:
        thr_dir = root / _format_thr_dir(thr)
        if args.ball_only:
            row = run_one_threshold_ball_only(
                thr,
                input_path,
                model_path,
                thr_dir,
                fps,
                analyze_frames,
                full_total_frames,
                duration_sec,
                args.padding,
                args.min_keep_frames,
                analyze_fraction,
            )
        else:
            row = run_one_threshold(
                thr,
                input_path,
                model_path,
                thr_dir,
                fps,
                analyze_frames,
                full_total_frames,
                duration_sec,
                args.padding,
                args.min_keep_frames,
                args.detect_stride,
                analyze_fraction,
                stats_a,
                keep_person,
            )
        summary_rows.append(row)

    for row in summary_rows:
        row["analyze_frames"] = analyze_frames
        row["full_total_frames"] = full_total_frames
        row["analyze_fraction"] = analyze_fraction

    summary_path = root / "summary.csv"
    fields = list(summary_rows[0].keys())
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\n{'='*60}")
    print(f"Done. Summary: {summary_path}")
    print(f"Per-threshold dirs under: {root}")
    for row in summary_rows:
        if args.ball_only:
            print(
                f"  thr={row['threshold']}: kept={row['kept_sec']:.1f}s "
                f"({100 * row['kept_ratio']:.1f}%), "
                f"raw_ball={100 * row['raw_ball_ratio']:.1f}%, "
                f"segments={row['segment_count']}"
            )
        else:
            print(
                f"  thr={row['threshold']}: C={row['ball_only_kept_sec']:.1f}s "
                f"B={row['person_then_ball_kept_sec']:.1f}s "
                f"ratio={row['ball_vs_sequential_ratio']} "
                f"extra_segments={row['ball_only_extra_segment_count']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
