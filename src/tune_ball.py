"""Grid search ball clip parameters without exporting video."""

import argparse
import csv
import itertools
import sys
from pathlib import Path

from ball_detector import detect_ball_mask
from mask_analysis import compute_clip_stats
from paths import default_model_path

_DEFAULT_MODEL = default_model_path()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep ball clip parameters.")
    parser.add_argument("--input", required=True, help="Input video path")
    parser.add_argument(
        "--model",
        default=str(_DEFAULT_MODEL),
    )
    parser.add_argument("--cache", default=None, help="Ball mask cache path")
    parser.add_argument("--output", default="output/tune/sweep.csv")
    parser.add_argument(
        "--thresholds",
        default="0.50,0.55,0.60,0.65",
        help="Comma-separated thresholds",
    )
    parser.add_argument(
        "--paddings",
        default="10,15,20",
        help="Comma-separated padding values",
    )
    parser.add_argument(
        "--min-keeps",
        default="30,45",
        help="Comma-separated min_keep_frames",
    )
    return parser.parse_args()


def _parse_float_list(s: str) -> list[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _parse_int_list(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def main() -> int:
    args = parse_args()
    input_path = str(Path(args.input))
    if not Path(input_path).exists():
        print(f"Error: not found: {input_path}", file=sys.stderr)
        return 1

    thresholds = _parse_float_list(args.thresholds)
    paddings = _parse_int_list(args.paddings)
    min_keeps = _parse_int_list(args.min_keeps)
    model_path = str(Path(args.model))

    mask, fps = detect_ball_mask(
        input_path,
        model_path,
        threshold=thresholds[0],
        cache_path=args.cache,
    )

    rows = []
    for thr, pad, mk in itertools.product(thresholds, paddings, min_keeps):
        if thr != thresholds[0]:
            mask, fps = detect_ball_mask(
                input_path,
                model_path,
                threshold=thr,
            )
        stats = compute_clip_stats(mask, fps, pad, mk)
        rows.append({
            "threshold": thr,
            "padding": pad,
            "min_keep_frames": mk,
            "kept_sec": stats["kept_duration_sec"],
            "removed_sec": stats["removed_duration_sec"],
            "segment_count": stats["segment_count"],
            "is_default": int(thr == 0.55 and pad == 15 and mk == 30),
        })

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    rows.sort(key=lambda r: r["kept_sec"])
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Sweep written to {out} ({len(rows)} combinations)")
    print("Shortest kept (top 5):")
    for row in rows[:5]:
        print(
            f"  thr={row['threshold']} pad={row['padding']} mk={row['min_keep_frames']}"
            f" kept={row['kept_sec']}s segments={row['segment_count']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
