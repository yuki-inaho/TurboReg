from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from demo_py.sequential_vggt_registration import (
    accept_correction,
    candidate_metrics,
    mutual_nearest_correspondences,
    trajectory_linearity,
    transform_points,
    write_camera_pose_outputs,
)


def test_mutual_correspondences_reject_nonreciprocal_and_distant_points() -> None:
    source = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [9.0, 0.0, 0.0]])
    target = np.asarray([[0.01, 0.0, 0.0], [1.01, 0.0, 0.0]])
    colors_source = np.zeros((3, 3))
    colors_target = np.zeros((2, 3))
    source_indices, target_indices, distances = mutual_nearest_correspondences(
        source, target, colors_source, colors_target, 0.05, 0.1
    )
    np.testing.assert_array_equal(source_indices, [0, 1])
    np.testing.assert_array_equal(target_indices, [0, 1])
    np.testing.assert_allclose(distances, [0.01, 0.01])


def test_candidate_metrics_and_guard_accept_a_small_improving_correction() -> None:
    source = np.asarray([[0.01, 0.0, 0.0], [0.01, 1.0, 0.0], [0.01, 0.0, 1.0]])
    target = source - np.asarray([0.01, 0.0, 0.0])
    correction = np.eye(4)
    correction[0, 3] = -0.01
    metrics = candidate_metrics(correction, source, target)
    accepted, reason = accept_correction(correction, metrics, 0.05, 3.0, 0.01)
    assert accepted
    assert reason == "accepted"
    assert metrics["rmse_after_m"] < 1e-12


def test_trajectory_linearity_reports_lateral_deviation() -> None:
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    poses[:, :3, 3] = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.01, 0.0], [2.0, -0.01, 0.0], [3.0, 0.0, 0.0]]
    )
    metrics = trajectory_linearity(poses)
    assert metrics["lateral_deviation_m_max"] < 0.011


def test_corrected_camera_pose_outputs_include_both_transform_directions(
    tmp_path: Path,
) -> None:
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, :3, 3] = [0.1, -0.2, 0.3]
    csv_path, json_path, inverse = write_camera_pose_outputs(
        tmp_path, ["frame0", "frame1"], poses
    )
    assert csv_path.read_text(encoding="utf-8").count("\n") == 3
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["pose_convention"] == "camera_to_global"
    assert payload["translation_unit"] == "m"
    np.testing.assert_allclose(inverse, np.linalg.inv(poses))
    np.testing.assert_allclose(
        payload["records"][1]["camera_center_m"], [0.1, -0.2, 0.3]
    )


@pytest.mark.real_data
def test_real_data_three_frame_sequential_smoke(tmp_path: Path) -> None:
    session_value = os.environ.get("TURBOREG_VGGT_SMOKE_SESSION")
    alignment_value = os.environ.get("TURBOREG_VGGT_SMOKE_ALIGNMENT")
    if not session_value or not alignment_value:
        pytest.skip(
            "Set TURBOREG_VGGT_SMOKE_SESSION and TURBOREG_VGGT_SMOKE_ALIGNMENT"
        )
    if not torch.cuda.is_available():
        pytest.skip("TurboRegGPU requires CUDA")
    session = Path(session_value).resolve()
    alignment = Path(alignment_value).resolve()
    if not session.is_dir() or not alignment.is_dir():
        pytest.skip("Configured real-data inputs do not exist")

    output = tmp_path / "sequential"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "demo_py" / "sequential_vggt_registration.py"),
            "--session-dir",
            str(session),
            "--vggt-alignment-dir",
            str(alignment),
            "--output-dir",
            str(output),
            "--max-frames",
            "3",
            "--max-correspondences",
            "512",
            "--num-pivot",
            "128",
        ],
        cwd=REPO_ROOT,
        check=True,
        timeout=180,
    )
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["frame_count"] == 3
    assert summary["edge_count"] == 2
    assert summary["accepted_edge_count"] + summary["fallback_edge_count"] == 2
    assert summary["fused_point_count"] > 0
    assert len(list((output / "aligned_masked_clouds").glob("*.ply"))) == 3
    assert (output / "corrected_camera_to_global.csv").is_file()
    assert (output / "corrected_camera_to_global.json").is_file()
    poses = np.load(output / "turboreg_sequential_poses.npz")
    assert np.isfinite(poses["turboreg_camera_to_global"]).all()
    np.testing.assert_allclose(
        poses["turboreg_global_to_camera"],
        np.linalg.inv(poses["turboreg_camera_to_global"]),
    )
    assert transform_points(np.zeros((1, 3)), poses["turboreg_camera_to_global"][0]).shape == (1, 3)
