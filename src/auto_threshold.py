"""Auto-select ball heatmap threshold to match a target raw hit rate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ball_detector import (
    INPUT_HEIGHT,
    INPUT_WIDTH,
    _is_on_screen,
    load_onnx_model,
    postprocess_output,
    preprocess_frames,
)
from detector import get_video_info
from segments import fill_stride_gaps

_HEATMAP_META_SUFFIX = ".heatmaps.meta.json"


def heatmap_cache_paths(base: str | Path) -> tuple[Path, Path]:
    base = Path(base)
    return base.with_suffix(".heatmaps.npy"), Path(str(base) + _HEATMAP_META_SUFFIX)


def _heatmap_meta_path(data_path: Path) -> Path:
    return Path(str(data_path) + _HEATMAP_META_SUFFIX)


def _write_heatmap_meta(meta_path: Path, meta: dict) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def _load_heatmap_meta(meta_path: Path) -> dict:
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)


def _meta_matches(stored: dict, expected: dict) -> bool:
    for key, value in expected.items():
        if stored.get(key) != value:
            return False
    return True


def build_ball_heatmap_cache(
    video_path: str,
    model_path: str,
    cache_base: str | Path,
    detect_stride: int = 1,
    max_frames: int | None = None,
    force: bool = False,
) -> Path:
    """Run ONNX once; store per-frame heatmaps (float16) for threshold search."""
    from collections import deque

    from tqdm import tqdm

    data_path, meta_path = heatmap_cache_paths(cache_base)
    total_frames, fps, _ = get_video_info(video_path)
    analyze_frames = (
        min(total_frames, max_frames) if max_frames is not None else total_frames
    )
    expected_meta = {
        "video_path": str(Path(video_path).resolve()),
        "model_path": str(Path(model_path).resolve()),
        "detect_stride": detect_stride,
        "analyze_frames": analyze_frames,
        "input_height": INPUT_HEIGHT,
        "input_width": INPUT_WIDTH,
    }

    if not force and data_path.exists() and meta_path.exists():
        stored = _load_heatmap_meta(meta_path)
        if _meta_matches(stored, expected_meta):
            print(f"Using heatmap cache: {data_path}")
            return data_path

    import cv2

    session, has_gru, out_dim, h0_shape, batch_size, hn_name = load_onnx_model(
        model_path,
    )
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    data_path.parent.mkdir(parents=True, exist_ok=True)
    heatmaps = np.lib.format.open_memmap(
        str(data_path),
        mode="w+",
        dtype=np.float16,
        shape=(analyze_frames, INPUT_HEIGHT, INPUT_WIDTH),
    )

    input_name = session.get_inputs()[0].name
    h0 = np.zeros(h0_shape, dtype=np.float32) if has_gru else None
    frame_buffer: deque = deque(maxlen=batch_size)
    blank = np.zeros((INPUT_HEIGHT, INPUT_WIDTH), dtype=np.float32)

    def run_batch(processed_frames: list[np.ndarray], out_start: int) -> None:
        nonlocal h0
        while len(frame_buffer) < batch_size:
            frame_buffer.append(processed_frames[0] if processed_frames else blank)
        for pf in processed_frames:
            frame_buffer.append(pf)

        input_tensor = np.stack(frame_buffer, axis=2)
        input_tensor = np.expand_dims(input_tensor, axis=0)
        input_tensor = np.transpose(input_tensor, (0, 3, 1, 2))
        feed = {input_name: input_tensor}
        if has_gru:
            feed["h0"] = h0
        run_outputs = session.run(None, feed)
        output = run_outputs[0]
        if has_gru and hn_name:
            h0 = run_outputs[1]

        for i in range(len(processed_frames)):
            idx = out_start + i
            if idx >= analyze_frames:
                break
            heatmaps[idx] = output[0, i, :, :].astype(np.float16)

    if detect_stride == 1:
        frame_index = 0
        with tqdm(total=analyze_frames, desc="Caching heatmaps", unit="frame") as pbar:
            while frame_index < analyze_frames:
                frames = []
                while len(frames) < batch_size:
                    if frame_index + len(frames) >= analyze_frames:
                        break
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frames.append(frame)
                if not frames:
                    break
                processed = preprocess_frames(frames)
                run_batch(processed, frame_index)
                pbar.update(len(frames))
                frame_index += len(frames)
    else:
        pending: list = []
        pending_idx: list[int] = []
        sample_count = (analyze_frames + detect_stride - 1) // detect_stride
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        with tqdm(total=sample_count, desc="Caching heatmaps (strided)", unit="frame") as pbar:
            for frame_idx in range(analyze_frames):
                if frame_idx % detect_stride == 0:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    pending.append(frame)
                    pending_idx.append(frame_idx)
                    pbar.update(1)
                    if len(pending) >= batch_size:
                        processed = preprocess_frames(pending)
                        run_batch(processed, pending_idx[0])
                        pending, pending_idx = [], []
                else:
                    if not cap.grab():
                        break
            if pending:
                processed = preprocess_frames(pending)
                run_batch(processed, pending_idx[0])

    cap.release()
    heatmaps.flush()
    meta = {
        **expected_meta,
        "fps": fps,
        "frame_width": frame_width,
        "frame_height": frame_height,
    }
    _write_heatmap_meta(meta_path, meta)
    print(f"Heatmap cache written: {data_path}")
    return data_path


def _raw_mask_from_heatmaps(
    heatmaps: np.ndarray,
    threshold: float,
    frame_width: int,
    frame_height: int,
    on_screen_margin: int,
    detect_stride: int,
) -> np.ndarray:
    n = len(heatmaps)
    if detect_stride <= 1:
        raw = np.zeros(n, dtype=bool)
        indices = range(n)
    else:
        raw = np.zeros(n, dtype=bool)
        indices = range(0, n, detect_stride)

    for idx in indices:
        hm = heatmaps[idx].astype(np.float32)
        output = hm.reshape(1, 1, INPUT_HEIGHT, INPUT_WIDTH)
        visibility, x, y, _ = postprocess_output(
            output, threshold=threshold, out_dim=1,
        )[0]
        if visibility and _is_on_screen(
            x, y, frame_width, frame_height,
            INPUT_WIDTH, INPUT_HEIGHT, on_screen_margin,
        ):
            raw[idx] = True

    if detect_stride > 1:
        return fill_stride_gaps(raw, detect_stride, mode="bridge")
    return raw


def raw_hit_ratio(
    cache_base: str | Path,
    threshold: float,
    on_screen_margin: int = 0,
) -> float:
    data_path, meta_path = heatmap_cache_paths(cache_base)
    meta = _load_heatmap_meta(meta_path)
    heatmaps = np.load(data_path, mmap_mode="r")
    mask = _raw_mask_from_heatmaps(
        heatmaps,
        threshold,
        meta["frame_width"],
        meta["frame_height"],
        on_screen_margin,
        meta["detect_stride"],
    )
    return float(mask.sum()) / len(mask)


def ball_mask_from_cache(
    cache_base: str | Path,
    threshold: float,
    on_screen_margin: int = 0,
) -> tuple[np.ndarray, float]:
    data_path, meta_path = heatmap_cache_paths(cache_base)
    meta = _load_heatmap_meta(meta_path)
    heatmaps = np.load(data_path, mmap_mode="r")
    mask = _raw_mask_from_heatmaps(
        heatmaps,
        threshold,
        meta["frame_width"],
        meta["frame_height"],
        on_screen_margin,
        meta["detect_stride"],
    )
    return mask, float(meta["fps"])


def auto_select_threshold(
    cache_base: str | Path,
    target_raw_ratio: float = 0.12,
    on_screen_margin: int = 0,
    threshold_min: float = 0.01,
    threshold_max: float = 0.99,
    tolerance: float = 0.002,
    max_iterations: int = 40,
) -> tuple[float, float]:
    """
    Binary-search threshold so raw ball hit ratio ≈ target_raw_ratio.
    Returns (chosen_threshold, actual_raw_ratio).
    """
    if not 0 < target_raw_ratio < 1:
        raise ValueError("target_raw_ratio must be in (0, 1)")

    ratio_min = raw_hit_ratio(cache_base, threshold_max, on_screen_margin)
    ratio_max = raw_hit_ratio(cache_base, threshold_min, on_screen_margin)

    if ratio_max < target_raw_ratio:
        print(
            f"Warning: max raw ratio {ratio_max:.1%} at T={threshold_min} "
            f"< target {target_raw_ratio:.1%}; using T={threshold_min}"
        )
        return threshold_min, ratio_max
    if ratio_min > target_raw_ratio:
        print(
            f"Warning: min raw ratio {ratio_min:.1%} at T={threshold_max} "
            f"> target {target_raw_ratio:.1%}; using T={threshold_max}"
        )
        return threshold_max, ratio_min

    lo, hi = threshold_min, threshold_max
    best_t = (lo + hi) / 2
    best_ratio = raw_hit_ratio(cache_base, best_t, on_screen_margin)
    best_err = abs(best_ratio - target_raw_ratio)

    for _ in range(max_iterations):
        mid = (lo + hi) / 2
        ratio = raw_hit_ratio(cache_base, mid, on_screen_margin)
        err = abs(ratio - target_raw_ratio)
        if err < best_err:
            best_t, best_ratio, best_err = mid, ratio, err
        if err <= tolerance:
            return mid, ratio
        if ratio < target_raw_ratio:
            hi = mid
        else:
            lo = mid

    return best_t, best_ratio
