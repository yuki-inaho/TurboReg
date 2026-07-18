from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from demo_py.fuse_unmasked_vggt_rgbd import (
    normalize_camera_to_global,
    transform_points,
    unproject_full_rgbd,
    voxel_downsample,
)


def test_unproject_full_rgbd_uses_all_valid_aligned_pixels_and_rgb_colors() -> None:
    rgb = np.asarray([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [1, 2, 3]]], dtype=np.uint8)
    depth = np.asarray([[1000, 0], [65535, 2000]], dtype=np.uint16)
    points, colors = unproject_full_rgbd(rgb, depth, 2.0, 2.0, 0.0, 0.0, 0.1, 5.0)
    np.testing.assert_allclose(points, [[0.0, 0.0, 1.0], [1.0, 1.0, 2.0]])
    np.testing.assert_allclose(colors, [[1.0, 0.0, 0.0], [1 / 255, 2 / 255, 3 / 255]])


def test_normalized_vggt_pose_keeps_first_camera_at_origin() -> None:
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[0, :3, 3] = [1.0, 2.0, 3.0]
    poses[1, :3, 3] = [1.5, 2.0, 3.0]
    normalized = normalize_camera_to_global(poses)
    np.testing.assert_allclose(normalized[0], np.eye(4))
    np.testing.assert_allclose(normalized[1, :3, 3], [0.5, 0.0, 0.0])
    np.testing.assert_allclose(transform_points(np.zeros((1, 3)), normalized[1]), [[0.5, 0.0, 0.0]])


def test_voxel_downsample_averages_points_and_colors() -> None:
    points = np.asarray([[0.001, 0.0, 0.0], [0.002, 0.0, 0.0], [0.011, 0.0, 0.0]])
    colors = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    sampled_points, sampled_colors = voxel_downsample(points, colors, 0.01)
    np.testing.assert_allclose(sampled_points, [[0.0015, 0.0, 0.0], [0.011, 0.0, 0.0]])
    np.testing.assert_allclose(sampled_colors, [[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])


@pytest.mark.real_data
def test_real_data_two_frame_full_rgbd_smoke(tmp_path: Path) -> None:
    session_value = os.environ.get("VGGT_RGBD_FUSION_SMOKE_SESSION")
    pose_value = os.environ.get("VGGT_RGBD_FUSION_SMOKE_POSES")
    if not session_value or not pose_value:
        pytest.skip("Set VGGT_RGBD_FUSION_SMOKE_SESSION and VGGT_RGBD_FUSION_SMOKE_POSES")
    session = Path(session_value).resolve()
    pose_path = Path(pose_value).resolve()
    if not session.is_dir() or not pose_path.is_file():
        pytest.skip("Configured RGB-D session or pose archive does not exist")
    output = tmp_path / "fusion"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "demo_py" / "fuse_unmasked_vggt_rgbd.py"),
            "--session-dir",
            str(session),
            "--vggt-pose-npz",
            str(pose_path),
            "--output-dir",
            str(output),
            "--max-frames",
            "2",
        ],
        cwd=REPO_ROOT,
        check=True,
        timeout=180,
    )
    summary_path = output / "fused_unmasked_rgbd_vggt_initial_pose_voxel_0.0025m.summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["frame_count"] == 2
    assert summary["input_point_count"] > summary["fused_point_count"] > 0
    poses = np.load(output / "unmasked_rgbd_vggt_initial_poses.npz")
    np.testing.assert_allclose(poses["camera_to_global"][0], np.eye(4), atol=1e-12)
