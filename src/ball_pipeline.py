"""Shared ball detection helpers for CLIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from auto_threshold import (
    auto_select_threshold,
    ball_mask_from_cache,
    build_ball_heatmap_cache,
    heatmap_cache_paths,
)
from ball_detector import detect_ball_mask
from cache_utils import save_mask_cache


def resolve_analyze_frames(
    full_frames: int,
    max_frames: int | None,
    analyze_fraction: float | None,
) -> int:
    if max_frames is not None:
        return min(full_frames, max_frames)
    if analyze_fraction is not None:
        if not 0 < analyze_fraction <= 1:
            raise ValueError("--analyze-fraction must be in (0, 1]")
        return max(1, int(full_frames * analyze_fraction))
    return full_frames


def detect_ball_for_clip(
    args: argparse.Namespace,
    input_path: str,
    model_path: str,
    max_frames_kw: int | None,
) -> tuple:
    """
    Run ball detection with optional auto-threshold.
    Returns (ball_mask, fps, chosen_threshold).
    """
    if args.auto_threshold:
        if args.score_cache:
            score_base = args.score_cache
        elif getattr(args, "cache", None) or getattr(args, "ball_cache", None):
            cache = getattr(args, "cache", None) or getattr(args, "ball_cache")
            score_base = str(Path(cache).with_name(Path(cache).stem + "_scores"))
        else:
            score_base = str(Path(args.output).parent / "ball_scores")
        build_ball_heatmap_cache(
            input_path,
            model_path,
            score_base,
            detect_stride=args.detect_stride
            if hasattr(args, "detect_stride")
            else args.ball_detect_stride,
            max_frames=max_frames_kw,
        )
        chosen_t, actual_ratio = auto_select_threshold(
            score_base,
            target_raw_ratio=args.target_raw_ratio,
            on_screen_margin=args.on_screen_margin,
        )
        print(
            f"Auto threshold: {chosen_t:.4f} "
            f"(target raw {100 * args.target_raw_ratio:.1f}%, "
            f"actual raw {100 * actual_ratio:.1f}%)"
        )
        mask, fps = ball_mask_from_cache(
            score_base, chosen_t, args.on_screen_margin,
        )
        cache_path = getattr(args, "cache", None) or getattr(args, "ball_cache", None)
        if cache_path:
            from ball_detector import _ball_cache_meta

            stride = (
                args.detect_stride
                if hasattr(args, "detect_stride")
                else args.ball_detect_stride
            )
            save_mask_cache(
                cache_path,
                mask,
                meta=_ball_cache_meta(
                    chosen_t,
                    args.on_screen_margin,
                    model_path,
                    len(mask),
                    max_frames_kw,
                    stride,
                ),
            )
        auto_meta_path = Path(args.output).parent / "auto_threshold.json"
        auto_meta_path.parent.mkdir(parents=True, exist_ok=True)
        with open(auto_meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "target_raw_ratio": args.target_raw_ratio,
                "chosen_threshold": chosen_t,
                "actual_raw_ratio": round(actual_ratio, 4),
                "score_cache": str(heatmap_cache_paths(score_base)[0]),
            }, f, indent=2)
        return mask, fps, chosen_t

    detect_stride = (
        args.detect_stride if hasattr(args, "detect_stride") else args.ball_detect_stride
    )
    cache_path = getattr(args, "cache", None) or getattr(args, "ball_cache", None)
    detect_kwargs = {
        "threshold": args.threshold,
        "on_screen_margin": args.on_screen_margin,
        "cache_path": cache_path,
        "max_frames": max_frames_kw,
        "detect_stride": detect_stride,
    }
    mask, fps = detect_ball_mask(input_path, model_path, **detect_kwargs)
    return mask, fps, args.threshold
