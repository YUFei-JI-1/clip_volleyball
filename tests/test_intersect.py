"""Tests for person∩ball intersection."""

import numpy as np

from intersect import build_intersect_keep_mask


def test_intersect_requires_both_signals():
    person = np.array([False, True, False, False, True])
    ball = np.array([True, False, True, False, True])
    keep = build_intersect_keep_mask(
        person, ball,
        person_padding=0,
        person_min_keep_frames=1,
        ball_padding=0,
        ball_min_keep_frames=1,
    )
    assert keep.tolist() == [False, False, False, False, True]


def test_intersect_independent_padding():
    person = np.array([True, False, False, False, False])
    ball = np.array([False, False, False, False, True])
    keep = build_intersect_keep_mask(
        person, ball,
        person_padding=1,
        person_min_keep_frames=1,
        ball_padding=1,
        ball_min_keep_frames=1,
    )
    # person expanded to [0,1]; ball expanded to [3,4]; overlap only at none -> empty
    assert not keep.any()

    person2 = np.array([False, True, False, False, False])
    ball2 = np.array([False, False, True, False, False])
    keep2 = build_intersect_keep_mask(
        person2, ball2,
        person_padding=1,
        person_min_keep_frames=1,
        ball_padding=1,
        ball_min_keep_frames=1,
    )
    assert keep2[1] and keep2[2]
