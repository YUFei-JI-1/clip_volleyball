"""Compare person-only, person→ball, and ball-only pipelines on one source video."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from ball_detector import detect_ball_mask
from defaults import BALL_THRESHOLD
from detector import detect_person_mask, get_video_info
from exporter import export_segments
from mask_analysis import (
    compute_clip_stats,
    compute_stats_from_keep_mask,
    mask_diff_segments,
    mask_to_final_keep_mask,
)
from paths import default_model_path
from segments import expand_mask, merge_segments

_DEFAULT_MODEL = default_model_path()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare clipping pipelines (person / person+ball / ball only).",
    )
    parser.add_argument("--input", required=True, help="Source video (e.g. example/demo.mp4)")
    parser.add_argument(
        "--output-dir",
        default="output/compare",
        help="Report output directory",
    )
    parser.add_argument(
        "--model",
        default=str(_DEFAULT_MODEL),
        help="ONNX ball model path",
    )
    parser.add_argument("--padding", type=int, default=15)
    parser.add_argument("--min-keep-frames", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=BALL_THRESHOLD)
    parser.add_argument("--detect-stride", type=int, default=5)
    parser.add_argument("--person-cache", default=None)
    parser.add_argument("--ball-cache", default=None)
    parser.add_argument(
        "--export-videos",
        action="store_true",
        help="Export intermediate videos for accurate person→ball path",
    )
    return parser.parse_args()


def _write_html_report(path: Path, report: dict, duration_sec: float) -> None:
    rows = [
        ("A: person only", report["paths"]["person_only"]["kept_duration_sec"], "#2ecc71"),
        ("B: person then ball", report["paths"]["person_then_ball"]["kept_duration_sec"], "#27ae60"),
        ("C: ball only", report["paths"]["ball_only"]["kept_duration_sec"], "#1e8449"),
    ]
    max_dur = max(duration_sec, 1)

    bars_html = ""
    for label, kept, color in rows:
        pct = min(100, 100 * kept / max_dur)
        bars_html += f"""
        <div class="row">
          <div class="label">{label}</div>
          <div class="bar-wrap">
            <div class="bar" style="width:{pct:.1f}%;background:{color}"></div>
          </div>
          <div class="time">{kept:.1f}s</div>
        </div>"""

    diff_html = ""
    for title, key in [
        ("Ball-only keeps MORE than person→ball (on raw timeline approx)", "ball_only_extra_vs_sequential"),
        ("Person→ball keeps MORE than ball-only", "sequential_extra_vs_ball_only"),
    ]:
        segs = report["diffs"].get(key, [])
        diff_html += f"<h3>{title}</h3><ul>"
        for s in segs[:20]:
            diff_html += (
                f"<li>{s['start_sec']:.1f}s – {s['end_sec']:.1f}s "
                f"({s['duration_sec']:.1f}s)</li>"
            )
        if len(segs) > 20:
            diff_html += f"<li>… and {len(segs) - 20} more</li>"
        diff_html += "</ul>"

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Pipeline Compare</title>
<style>
  body {{ font-family: sans-serif; margin: 24px; max-width: 900px; }}
  .row {{ display: flex; align-items: center; margin: 8px 0; }}
  .label {{ width: 200px; }}
  .bar-wrap {{ flex: 1; background: #eee; height: 22px; margin: 0 12px; }}
  .bar {{ height: 100%; }}
  .time {{ width: 60px; text-align: right; }}
  table {{ border-collapse: collapse; margin: 16px 0; }}
  td, th {{ border: 1px solid #ccc; padding: 6px 12px; }}
</style></head><body>
<h1>Pipeline comparison</h1>
<p>Source: {report["input"]} ({duration_sec:.1f}s)</p>
<h2>Kept duration</h2>
{bars_html}
<h2>Summary</h2>
<table>
<tr><th>Path</th><th>Kept (s)</th><th>Removed (s)</th><th>Segments</th></tr>
<tr><td>A person only</td><td>{report["paths"]["person_only"]["kept_duration_sec"]}</td>
<td>{report["paths"]["person_only"]["removed_duration_sec"]}</td>
<td>{report["paths"]["person_only"]["segment_count"]}</td></tr>
<tr><td>B person→ball</td><td>{report["paths"]["person_then_ball"]["kept_duration_sec"]}</td>
<td>{report["paths"]["person_then_ball"]["removed_duration_sec"]}</td>
<td>{report["paths"]["person_then_ball"]["segment_count"]}</td></tr>
<tr><td>C ball only</td><td>{report["paths"]["ball_only"]["kept_duration_sec"]}</td>
<td>{report["paths"]["ball_only"]["removed_duration_sec"]}</td>
<td>{report["paths"]["ball_only"]["segment_count"]}</td></tr>
</table>
<h2>Timeline diffs (raw timeline)</h2>
{diff_html}
<p><small>Sequential B uses exported person clip when --export-videos; otherwise approximated as person∩ball on raw.</small></p>
</body></html>"""
    path.write_text(html, encoding="utf-8")


def main() -> int:
    args = parse_args()
    input_path = str(Path(args.input))
    if not Path(input_path).exists():
        print(f"Error: not found: {input_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = str(Path(args.model))

    total_frames, fps, _ = get_video_info(input_path)
    duration_sec = total_frames / fps

    print("=== A: person only ===")
    person_mask, _ = detect_person_mask(
        input_path,
        detect_stride=args.detect_stride,
        cache_path=args.person_cache,
    )
    stats_a = compute_clip_stats(
        person_mask, fps, args.padding, args.min_keep_frames,
    )
    keep_person = mask_to_final_keep_mask(
        person_mask, args.padding, args.min_keep_frames,
    )

    print("=== C: ball only (on raw) ===")
    ball_mask_raw, _ = detect_ball_mask(
        input_path,
        model_path,
        threshold=args.threshold,
        cache_path=args.ball_cache,
    )
    stats_c = compute_clip_stats(
        ball_mask_raw, fps, args.padding, args.min_keep_frames,
    )
    keep_ball_raw = mask_to_final_keep_mask(
        ball_mask_raw, args.padding, args.min_keep_frames,
    )

    print("=== B: person then ball ===")
    ball_keep_raw = mask_to_final_keep_mask(
        ball_mask_raw, args.padding, args.min_keep_frames,
    )
    keep_sequential_raw = keep_person & ball_keep_raw

    if args.export_videos:
        person_segments = merge_segments(
            expand_mask(person_mask, args.padding),
            args.min_keep_frames,
        )
        with tempfile.TemporaryDirectory(prefix="vclip_cmp_") as tmp:
            person_mp4 = str(Path(tmp) / "person_only.mp4")
            export_segments(input_path, person_mp4, person_segments, fps)
            ball_mask_mid, fps_mid = detect_ball_mask(
                person_mp4,
                model_path,
                threshold=args.threshold,
            )
            stats_b_mid = compute_clip_stats(
                ball_mask_mid, fps_mid, args.padding, args.min_keep_frames,
            )
            stats_b = {
                **stats_b_mid,
                "note": "Duration on person-clipped timeline (not raw).",
                "approx_on_raw_sec": round(keep_sequential_raw.sum() / fps, 3),
            }
    else:
        stats_b = compute_stats_from_keep_mask(keep_sequential_raw, fps)
        stats_b["note"] = "Approximated as person∩ball final keep on raw timeline."

    report = {
        "input": input_path,
        "fps": fps,
        "total_frames": total_frames,
        "total_duration_sec": round(duration_sec, 3),
        "params": {
            "padding": args.padding,
            "min_keep_frames": args.min_keep_frames,
            "threshold": args.threshold,
            "detect_stride": args.detect_stride,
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
                stats_c["kept_duration_sec"] / max(
                    stats_b.get("approx_on_raw_sec", stats_b["kept_duration_sec"]),
                    0.001,
                ),
                3,
            ),
            "if_ratio_near_1_and_no_empty_court": (
                "Ball-only may replace person→ball if manual review shows no long empty-court segments."
            ),
        },
    }

    json_path = out_dir / "report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    html_path = out_dir / "report.html"
    _write_html_report(html_path, report, duration_sec)

    print(f"\nReport: {json_path}")
    print(f"HTML:   {html_path}")
    print(f"A person only:     {stats_a['kept_duration_sec']:.1f}s")
    print(f"B person→ball:     {stats_b['kept_duration_sec']:.1f}s")
    print(f"C ball only:       {stats_c['kept_duration_sec']:.1f}s")
    print(f"C/B duration ratio: {report['decision_hints']['ball_vs_sequential_ratio']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
