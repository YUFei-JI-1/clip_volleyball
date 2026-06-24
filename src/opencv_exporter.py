"""OpenCV-based video export fallback (video only, no audio)."""

from pathlib import Path

import cv2
from tqdm import tqdm


def export_segments_opencv(
    input_path: str,
    output_path: str,
    segments: list[tuple[int, int]],
    fps: float,
) -> None:
    """Write kept frame ranges to a single video using OpenCV."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {input_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Invalid video dimensions")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open VideoWriter for: {output_path}")

    total_frames = sum(end - start + 1 for start, end in segments)
    with tqdm(total=total_frames, desc="Writing frames (OpenCV)", unit="frame") as pbar:
        for start, end in segments:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            for frame_idx in range(start, end + 1):
                ret, frame = cap.read()
                if not ret:
                    break
                writer.write(frame)
                pbar.update(1)

    writer.release()
    cap.release()
