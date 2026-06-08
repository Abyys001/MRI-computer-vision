"""Tests for clinical metrics."""

import numpy as np

from src.metrics import ejection_fraction, mask_volume_ml, mean_foreground_dice


def test_ejection_fraction():
    ef = ejection_fraction(100.0, 40.0)
    assert abs(ef - 60.0) < 1e-6


def test_mask_volume_ml():
    mask = np.zeros((10, 10), dtype=np.int64)
    mask[2:5, 2:5] = 3  # 3x3 = 9 voxels
    volume = mask_volume_ml(mask, class_id=3, voxel_spacing=(1.0, 1.0, 1.0))
    assert abs(volume - 0.009) < 1e-6


def test_mean_foreground_dice():
    scores = {"background": 0.99, "rv": 0.9, "myocardium": 0.8, "lv": 0.95}
    mean = mean_foreground_dice(scores)
    assert abs(mean - 0.883333) < 1e-3
