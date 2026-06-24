"""Debug exports: per-frame CSV, timeline PNG, overlay video."""

import csv
from pathlib import Path

import cv2
import numpy as np

from mask_analysis import mask_to_final_keep_mask
from segments import expand_mask


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def export_person_debug(
    debug_dir: str,
    mask: np.ndarray,
    fps: float,
    padding: int,
    min_keep_frames: int,
) -> None:
    out = Path(debug_dir)
    out.mkdir(parents=True, exist_ok=True)

    expanded = expand_mask(mask, padding)
    final_keep = mask_to_final_keep_mask(mask, padding, min_keep_frames)

    rows = []
    for i in range(len(mask)):
        rows.append({
            "frame": i,
            "time_sec": round(i / fps, 3),
            "has_person": int(mask[i]),
            "in_expanded_mask": int(expanded[i]),
            "in_final_mask": int(final_keep[i]),
        })
    _write_csv(out / "person_frames.csv", rows)

    _write_timeline_png(
        out / "mask_timeline.png",
        raw=mask,
        expanded=expanded,
        final_keep=final_keep,
        fps=fps,
        labels=("raw person", "after padding", "final keep"),
    )
    print(f"Person debug written to {debug_dir}")


def export_ball_debug(
    debug_dir: str,
    mask: np.ndarray,
    fps: float,
    padding: int,
    min_keep_frames: int,
    frame_details: list[dict] | None = None,
) -> None:
    out = Path(debug_dir)
    out.mkdir(parents=True, exist_ok=True)

    expanded = expand_mask(mask, padding)
    final_keep = mask_to_final_keep_mask(mask, padding, min_keep_frames)

    if frame_details:
        detail_by_frame = {d["frame"]: d for d in frame_details}
        rows = []
        for i in range(len(mask)):
            d = detail_by_frame.get(i, {})
            rows.append({
                "frame": i,
                "time_sec": round(i / fps, 3),
                "visibility": d.get("visibility", int(mask[i])),
                "x": d.get("x", -1),
                "y": d.get("y", -1),
                "heatmap_max": d.get("heatmap_max", ""),
                "on_screen": d.get("on_screen", ""),
                "has_ball": d.get("has_ball", int(mask[i])),
                "in_expanded_mask": int(expanded[i]),
                "in_final_mask": int(final_keep[i]),
            })
    else:
        rows = []
        for i in range(len(mask)):
            rows.append({
                "frame": i,
                "time_sec": round(i / fps, 3),
                "has_ball": int(mask[i]),
                "in_expanded_mask": int(expanded[i]),
                "in_final_mask": int(final_keep[i]),
            })

    _write_csv(out / "ball_frames.csv", rows)

    _write_timeline_png(
        out / "mask_timeline.png",
        raw=mask,
        expanded=expanded,
        final_keep=final_keep,
        fps=fps,
        labels=("raw ball", "after padding", "final keep"),
    )
    print(f"Ball debug written to {debug_dir}")


def export_ball_overlay_video(
    video_path: str,
    debug_dir: str,
    mask: np.ndarray,
    fps: float,
    padding: int,
    min_keep_frames: int,
    frame_details: list[dict] | None = None,
    threshold: float = 0.55,
    max_frames: int | None = None,
) -> None:
    out = Path(debug_dir)
    out.mkdir(parents=True, exist_ok=True)
    overlay_path = out / "debug_overlay.mp4"

    final_keep = mask_to_final_keep_mask(mask, padding, min_keep_frames)
    detail_by_frame = {d["frame"]: d for d in frame_details or []}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        total = min(total, max_frames)

    bar_height = 24
    out_h = height + bar_height
    writer = cv2.VideoWriter(
        str(overlay_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, out_h),
    )

    for frame_idx in range(total):
        ret, frame = cap.read()
        if not ret:
            break

        bar = np.zeros((bar_height, width, 3), dtype=np.uint8)
        color = (0, 180, 0) if final_keep[frame_idx] else (0, 0, 200)
        bar[:] = color

        vis = frame.copy()
        d = detail_by_frame.get(frame_idx)
        if d and d.get("visibility") and d.get("x", -1) >= 0:
            cv2.circle(vis, (d["x"], d["y"]), 8, (0, 255, 0), 2)
        elif mask[frame_idx]:
            cv2.putText(vis, "ball", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        hm = d.get("heatmap_max", "") if d else ""
        label = f"F{frame_idx} hm={hm} thr={threshold}"
        cv2.putText(vis, label, (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        combined = np.vstack([bar, vis])
        writer.write(combined)

    cap.release()
    writer.release()
    print(f"Overlay video written to {overlay_path}")


def _write_timeline_png(
    path: Path,
    raw: np.ndarray,
    expanded: np.ndarray,
    final_keep: np.ndarray,
    fps: float,
    labels: tuple[str, str, str],
) -> None:
    n = len(raw)
    max_width = 4000
    step = max(1, n // max_width)
    indices = np.arange(0, n, step)

    row_height = 36
    img = np.zeros((row_height * 3 + 20, len(indices), 3), dtype=np.uint8)
    rows = [raw, expanded, final_keep]
    colors = [(0, 200, 0), (0, 160, 0), (0, 120, 0)]

    for row_i, (row, color) in enumerate(zip(rows, colors)):
        y0 = row_i * row_height
        for col_i, frame_i in enumerate(indices):
            if row[frame_i]:
                img[y0:y0 + row_height, col_i] = color

    cv2.imwrite(str(path), img)
