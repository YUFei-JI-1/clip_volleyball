"""YOLO-based person detection per video frame."""


import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

from cache_utils import load_mask_cache, save_mask_cache
from segments import fill_stride_gaps

PERSON_CLASS_ID = 0


def get_video_info(video_path: str) -> tuple[int, float, int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if fps <= 0 or total_frames <= 0:
        raise ValueError(f"Invalid video metadata: fps={fps}, frames={total_frames}")
    return total_frames, fps, int(fps)


def detect_person_mask(
    video_path: str,
    conf: float = 0.35,
    imgsz: int = 416,
    detect_stride: int = 1,
    cache_path: str | None = None,
    max_frames: int | None = None,
) -> tuple[np.ndarray, float]:
    """
    Return boolean mask of length total_frames where True = person detected.
    Also returns fps.
    """
    total_frames, fps, _ = get_video_info(video_path)
    analyze_frames = (
        min(total_frames, max_frames) if max_frames is not None else total_frames
    )

    if cache_path:
        mask = load_mask_cache(
            cache_path,
            analyze_frames,
            label="person mask",
            expected_meta={
                "detect_stride": detect_stride,
                "max_frames": max_frames,
            },
        )
        if mask is not None:
            return mask, fps

    model = YOLO("yolov8n.pt")
    model.to("cpu")

    raw_detected = np.zeros(analyze_frames, dtype=bool)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    frame_indices = list(range(0, analyze_frames, detect_stride))
    with tqdm(total=len(frame_indices), desc="Detecting persons", unit="frame") as pbar:
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(
                frame,
                conf=conf,
                imgsz=imgsz,
                classes=[PERSON_CLASS_ID],
                verbose=False,
                device="cpu",
            )
            has_person = False
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                has_person = True
            raw_detected[frame_idx] = has_person
            pbar.update(1)

    cap.release()

    if detect_stride > 1:
        mask = fill_stride_gaps(raw_detected, detect_stride)
    else:
        mask = raw_detected

    if cache_path:
        save_mask_cache(
            cache_path,
            mask,
            meta={
                "detect_stride": detect_stride,
                "total_frames": analyze_frames,
                "max_frames": max_frames,
            },
        )

    return mask, fps
