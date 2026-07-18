from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "demo_py"))

from merge_corrected_scenes import weighted_voxel_downsample


def test_weighted_voxel_downsample_preserves_original_point_weighting() -> None:
    points = np.asarray(
        [[0.001, 0.0, 0.0], [0.002, 0.0, 0.0], [0.008, 0.0, 0.0]]
    )
    colors = np.asarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    weights = np.asarray([1.0, 1.0, 3.0])
    sampled_points, sampled_colors, sampled_weights = weighted_voxel_downsample(
        points, colors, weights, voxel_size_m=0.01
    )
    np.testing.assert_allclose(sampled_weights, [5.0])
    np.testing.assert_allclose(sampled_points, [[0.0054, 0.0, 0.0]])
    np.testing.assert_allclose(sampled_colors, [[0.4, 0.0, 0.6]])
