"""ONNX-based volleyball ball detection for frame masking."""

from collections import deque
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from tqdm import tqdm

from cache_utils import load_mask_cache, save_mask_cache
from detector import get_video_info
from segments import fill_stride_gaps

INPUT_WIDTH = 512
INPUT_HEIGHT = 288


def load_onnx_model(model_path: str):
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(path), providers=providers)
    input_names = [inp.name for inp in session.get_inputs()]
    has_gru = "h0" in input_names
    h0_shape = _resolve_shape(session, "h0") if has_gru else None
    hn_name = None
    if has_gru:
        for out in session.get_outputs():
            if out.name in ("hn", "h1", "hidden"):
                hn_name = out.name
                break
        if hn_name is None and len(session.get_outputs()) > 1:
            hn_name = session.get_outputs()[1].name

    model_lower = str(path).lower()
    if "seq15" in model_lower:
        out_dim = 15
        batch_size = 15
    elif "seq9" in model_lower:
        out_dim = 9
        batch_size = 9
    else:
        out_dim = 3
        batch_size = 3

    return session, has_gru, out_dim, h0_shape, batch_size, hn_name


def _resolve_shape(session: ort.InferenceSession, name: str) -> tuple[int, ...]:
    for inp in session.get_inputs():
        if inp.name != name:
            continue
        resolved = []
        for dim in inp.shape:
            if isinstance(dim, str) or dim is None:
                resolved.append(1)
            else:
                resolved.append(int(dim))
        return tuple(resolved)
    raise ValueError(f"Input '{name}' not found in ONNX model.")


def preprocess_frames(
    frames: list,
    input_height: int = INPUT_HEIGHT,
    input_width: int = INPUT_WIDTH,
) -> list[np.ndarray]:
    processed = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (input_width, input_height))
        processed.append(gray.astype(np.float32) / 255.0)
    return processed


def postprocess_output(
    output: np.ndarray,
    threshold: float = 0.55,
    input_height: int = INPUT_HEIGHT,
    input_width: int = INPUT_WIDTH,
    out_dim: int = 9,
) -> list[tuple[int, int, int, float]]:
    """Return list of (visibility, x, y, heatmap_max) per heatmap."""
    results = []
    for frame_idx in range(out_dim):
        heatmap = output[0, frame_idx, :, :]
        heatmap_max = float(np.max(heatmap))
        _, binary = cv2.threshold(heatmap, threshold, 1.0, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(
            (binary * 255).astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            moments = cv2.moments(largest_contour)
            if moments["m00"] != 0:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])
                results.append((1, cx, cy, heatmap_max))
            else:
                results.append((0, 0, 0, heatmap_max))
        else:
            results.append((0, 0, 0, heatmap_max))
    return results


def _is_on_screen(
    x: int,
    y: int,
    frame_width: int,
    frame_height: int,
    input_width: int,
    input_height: int,
    margin: int,
) -> bool:
    x_orig = x * frame_width / input_width
    y_orig = y * frame_height / input_height
    return (
        margin <= x_orig < frame_width - margin
        and margin <= y_orig < frame_height - margin
    )


def _ball_cache_meta(
    threshold: float,
    on_screen_margin: int,
    model_path: str,
    analyze_frames: int,
    max_frames: int | None,
    detect_stride: int,
) -> dict:
    return {
        "threshold": threshold,
        "on_screen_margin": on_screen_margin,
        "model_path": str(Path(model_path).resolve()),
        "total_frames": analyze_frames,
        "max_frames": max_frames,
        "detect_stride": detect_stride,
        "stride_gap_fill": "bridge",
    }


def _record_ball_prediction(
    mask: np.ndarray,
    idx: int,
    visibility: int,
    x: int,
    y: int,
    heatmap_max: float,
    frame_width: int,
    frame_height: int,
    on_screen_margin: int,
    details: list[dict] | None,
) -> None:
    on_screen = False
    x_orig, y_orig = -1, -1
    if visibility:
        on_screen = _is_on_screen(
            x, y, frame_width, frame_height,
            INPUT_WIDTH, INPUT_HEIGHT, on_screen_margin,
        )
        x_orig = int(x * frame_width / INPUT_WIDTH)
        y_orig = int(y * frame_height / INPUT_HEIGHT)
        if on_screen:
            mask[idx] = True
    if details is not None:
        details.append({
            "frame": idx,
            "visibility": int(visibility),
            "x": x_orig,
            "y": y_orig,
            "heatmap_max": heatmap_max,
            "on_screen": int(on_screen),
            "has_ball": int(on_screen and visibility),
        })


def _run_ball_inference_batch(
    session,
    input_name: str,
    frame_buffer: deque,
    has_gru: bool,
    h0,
    hn_name: str | None,
    threshold: float,
    out_dim: int,
) -> tuple[list, object]:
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
    predictions = postprocess_output(
        output,
        threshold=threshold,
        out_dim=out_dim,
    )
    return predictions, h0


def _detect_ball_mask_stride1(
    cap,
    analyze_frames: int,
    batch_size: int,
    session,
    has_gru: bool,
    out_dim: int,
    h0_shape,
    hn_name: str | None,
    threshold: float,
    on_screen_margin: int,
    frame_width: int,
    frame_height: int,
    return_details: bool,
) -> tuple[np.ndarray, list[dict] | None]:
    mask = np.zeros(analyze_frames, dtype=bool)
    details: list[dict] | None = [] if return_details else None
    frame_buffer: deque = deque(maxlen=batch_size)
    frame_index = 0
    input_name = session.get_inputs()[0].name
    h0 = np.zeros(h0_shape, dtype=np.float32) if has_gru else None

    with tqdm(total=analyze_frames, desc="Detecting ball", unit="frame") as pbar:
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

            processed_frames = preprocess_frames(frames)
            while len(frame_buffer) < batch_size:
                frame_buffer.append(
                    processed_frames[0]
                    if processed_frames
                    else np.zeros((INPUT_HEIGHT, INPUT_WIDTH), dtype=np.float32)
                )
            for pf in processed_frames:
                frame_buffer.append(pf)

            predictions, h0 = _run_ball_inference_batch(
                session, input_name, frame_buffer, has_gru, h0, hn_name,
                threshold, out_dim,
            )

            for i, (visibility, x, y, heatmap_max) in enumerate(predictions[:len(frames)]):
                idx = frame_index + i
                if idx >= analyze_frames:
                    break
                _record_ball_prediction(
                    mask, idx, visibility, x, y, heatmap_max,
                    frame_width, frame_height, on_screen_margin, details,
                )
                pbar.update(1)

            frame_index += len(frames)

    return mask, details


def _detect_ball_mask_strided(
    cap,
    analyze_frames: int,
    detect_stride: int,
    batch_size: int,
    session,
    has_gru: bool,
    out_dim: int,
    h0_shape,
    hn_name: str | None,
    threshold: float,
    on_screen_margin: int,
    frame_width: int,
    frame_height: int,
    return_details: bool,
) -> tuple[np.ndarray, list[dict] | None]:
    sample_count = (analyze_frames + detect_stride - 1) // detect_stride
    raw_detected = np.zeros(analyze_frames, dtype=bool)
    details: list[dict] | None = [] if return_details else None
    frame_buffer: deque = deque(maxlen=batch_size)
    input_name = session.get_inputs()[0].name
    h0 = np.zeros(h0_shape, dtype=np.float32) if has_gru else None
    blank = np.zeros((INPUT_HEIGHT, INPUT_WIDTH), dtype=np.float32)

    pending_frames: list = []
    pending_indices: list[int] = []

    def flush_batch() -> None:
        nonlocal h0, pending_frames, pending_indices
        if not pending_frames:
            return
        processed_frames = preprocess_frames(pending_frames)
        while len(frame_buffer) < batch_size:
            frame_buffer.append(
                processed_frames[0] if processed_frames else blank
            )
        for pf in processed_frames:
            frame_buffer.append(pf)

        predictions, h0 = _run_ball_inference_batch(
            session, input_name, frame_buffer, has_gru, h0, hn_name,
            threshold, out_dim,
        )

        for i, (visibility, x, y, heatmap_max) in enumerate(
            predictions[: len(pending_frames)]
        ):
            idx = pending_indices[i]
            _record_ball_prediction(
                raw_detected, idx, visibility, x, y, heatmap_max,
                frame_width, frame_height, on_screen_margin, details,
            )
        pending_frames = []
        pending_indices = []

    desc = f"Detecting ball (stride={detect_stride})"
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    with tqdm(total=sample_count, desc=desc, unit="frame") as pbar:
        for frame_idx in range(analyze_frames):
            if frame_idx % detect_stride == 0:
                ret, frame = cap.read()
                if not ret:
                    break
                pending_frames.append(frame)
                pending_indices.append(frame_idx)
                pbar.update(1)
                if len(pending_frames) >= batch_size:
                    flush_batch()
            else:
                if not cap.grab():
                    break

        flush_batch()

    mask = fill_stride_gaps(raw_detected, detect_stride, mode="bridge")
    return mask, details


def detect_ball_mask(
    video_path: str,
    model_path: str,
    threshold: float = 0.55,
    on_screen_margin: int = 0,
    cache_path: str | None = None,
    return_details: bool = False,
    max_frames: int | None = None,
    detect_stride: int = 1,
) -> tuple[np.ndarray, float] | tuple[np.ndarray, float, list[dict]]:
    """
    Return boolean mask where True means ball is visible on screen.
    Also returns video fps.

    When detect_stride > 1, inference runs on every Nth frame only, then
    fill_stride_gaps() expands sparse hits before returning.
    """
    if detect_stride < 1:
        raise ValueError(f"detect_stride must be >= 1, got {detect_stride}")

    total_frames, fps, _ = get_video_info(video_path)
    analyze_frames = (
        min(total_frames, max_frames) if max_frames is not None else total_frames
    )

    cache_meta = _ball_cache_meta(
        threshold, on_screen_margin, model_path, analyze_frames,
        max_frames, detect_stride,
    )

    if cache_path:
        mask = load_mask_cache(
            cache_path,
            analyze_frames,
            label="ball mask",
            expected_meta=cache_meta,
        )
        if mask is not None:
            if return_details:
                print("Warning: cache hit; per-frame ball details unavailable. Re-run without --cache for full CSV.")
                return mask, fps, []
            return mask, fps

    session, has_gru, out_dim, h0_shape, batch_size, hn_name = load_onnx_model(
        model_path
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    detect_kwargs = dict(
        cap=cap,
        analyze_frames=analyze_frames,
        batch_size=batch_size,
        session=session,
        has_gru=has_gru,
        out_dim=out_dim,
        h0_shape=h0_shape,
        hn_name=hn_name,
        threshold=threshold,
        on_screen_margin=on_screen_margin,
        frame_width=frame_width,
        frame_height=frame_height,
        return_details=return_details,
    )

    if detect_stride == 1:
        mask, details = _detect_ball_mask_stride1(**detect_kwargs)
    else:
        mask, details = _detect_ball_mask_strided(
            detect_stride=detect_stride, **detect_kwargs,
        )

    cap.release()

    if cache_path:
        save_mask_cache(cache_path, mask, meta=cache_meta)

    if return_details:
        return mask, fps, details
    return mask, fps
