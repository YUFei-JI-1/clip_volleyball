import numpy as np

from segments import expand_mask, merge_segments


def test_expand_mask_padding():
    mask = np.zeros(10, dtype=bool)
    mask[5] = True
    expanded = expand_mask(mask, padding=2)
    assert expanded[3:8].all()
    assert not expanded[0]
    assert not expanded[9]


def test_merge_segments_min_length():
    mask = np.zeros(100, dtype=bool)
    mask[10:20] = True  # 10 frames - below default 30
    mask[50:90] = True  # 40 frames
    segments = merge_segments(mask, min_keep_frames=30)
    assert len(segments) == 1
    assert segments[0] == (50, 89)


def test_merge_segments_adjacent():
    mask = np.zeros(50, dtype=bool)
    mask[0:20] = True
    mask[25:45] = True
    segments = merge_segments(mask, min_keep_frames=10)
    assert len(segments) == 2
