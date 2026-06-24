"""Tests for mask analysis helpers."""

import numpy as np

from mask_analysis import compute_clip_stats, mask_to_final_keep_mask


def test_mask_to_final_keep_mask_applies_padding_and_min_keep():
    mask = np.zeros(100, dtype=bool)
    mask[50] = True
    keep = mask_to_final_keep_mask(mask, padding=5, min_keep_frames=10)
    assert keep[45:56].all()
    assert not keep[0]


def test_compute_clip_stats_counts_segments():
    mask = np.zeros(60, dtype=bool)
    mask[10:40] = True
    stats = compute_clip_stats(mask, fps=30.0, padding=0, min_keep_frames=10)
    assert stats["kept_frames"] == 30
    assert stats["kept_duration_sec"] == 1.0
    assert stats["segment_count"] == 1
