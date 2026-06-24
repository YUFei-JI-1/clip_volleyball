"""Tests for auto_threshold without ONNX."""

import json
from pathlib import Path

import numpy as np
import pytest

from auto_threshold import auto_select_threshold, heatmap_cache_paths, raw_hit_ratio
from ball_detector import INPUT_HEIGHT, INPUT_WIDTH


def _write_fake_heatmap_cache(tmp_path: Path, values: list[float]) -> Path:
    base = tmp_path / "scores"
    data_path, meta_path = heatmap_cache_paths(base)
    n = len(values)
    heatmaps = np.zeros((n, INPUT_HEIGHT, INPUT_WIDTH), dtype=np.float16)
    for i, v in enumerate(values):
        if v > 0:
            heatmaps[i, 140:150, 250:260] = v
    np.save(data_path, heatmaps)
    meta = {
        "frame_width": 640,
        "frame_height": 480,
        "detect_stride": 1,
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return base


def test_raw_hit_ratio_respects_threshold(tmp_path):
    base = _write_fake_heatmap_cache(tmp_path, [0.2, 0.4, 0.6, 0.8])
    low = raw_hit_ratio(base, threshold=0.5)
    high = raw_hit_ratio(base, threshold=0.7)
    assert low == 0.5
    assert high == 0.25


def test_auto_select_threshold_targets_ratio(tmp_path):
    values = [0.1] * 5 + [0.9] * 5
    base = _write_fake_heatmap_cache(tmp_path, values)
    chosen, actual = auto_select_threshold(base, target_raw_ratio=0.5)
    assert 0.01 <= chosen <= 0.99
    assert abs(actual - 0.5) <= 0.05


def test_auto_select_threshold_invalid_target(tmp_path):
    base = _write_fake_heatmap_cache(tmp_path, [0.5])
    with pytest.raises(ValueError):
        auto_select_threshold(base, target_raw_ratio=1.5)
