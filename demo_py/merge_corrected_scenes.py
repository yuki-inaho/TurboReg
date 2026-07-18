#!/usr/bin/env python3
"""Merge sequentially corrected scene clouds into one voxelized PLY."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sequential_vggt_registration import read_binary_ply, write_binary_ply


def weighted_voxel_downsample(
    points: np.ndarray,
    colors: np.ndarray,
    weights: np.ndarray,
    voxel_size_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(points) != len(colors) or len(points) != len(weights):
        raise ValueError("points, colors, and weights must have the same length")
    keys = np.floor(points / voxel_size_m).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    sampled_weights = np.bincount(inverse, weights=weights)
    sampled_points = np.column_stack(
        [
            np.bincount(inverse, weights=points[:, axis] * weights)
            / sampled_weights
            for axis in range(3)
        ]
    )
    sampled_colors = np.column_stack(
        [
            np.bincount(inverse, weights=colors[:, axis] * weights)
            / sampled_weights
            for axis in range(3)
        ]
    )
    return sampled_points, sampled_colors, sampled_weights


def reduce_batch(
    point_batches: list[np.ndarray],
    color_batches: list[np.ndarray],
    voxel_size_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.concatenate(point_batches)
    colors = np.concatenate(color_batches)
    weights = np.ones(len(points), dtype=np.float64)
    return weighted_voxel_downsample(points, colors, weights, voxel_size_m)


def collect_aligned_clouds(registration_dirs: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for registration_dir in registration_dirs:
        pose_path = registration_dir / "turboreg_sequential_poses.npz"
        aligned_dir = registration_dir / "aligned_masked_clouds"
        if not pose_path.is_file() or not aligned_dir.is_dir():
            raise FileNotFoundError(
                f"Missing corrected poses or aligned clouds: {registration_dir}"
            )
        with np.load(pose_path) as poses:
            expected_count = len(poses["frame_stems"])
        scene_paths = sorted(aligned_dir.glob("*_turboreg_aligned.ply"))
        if len(scene_paths) != expected_count:
            raise RuntimeError(
                f"Pose/cloud count mismatch in {registration_dir}: "
                f"{expected_count} poses, {len(scene_paths)} clouds"
            )
        paths.extend(scene_paths)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registration-output-dir",
        type=Path,
        action="append",
        required=True,
        help="Repeat for each sequential TurboReg output directory, in scene order",
    )
    parser.add_argument("--output-ply", type=Path, required=True)
    parser.add_argument("--voxel-size-m", type=float, default=0.0025)
    parser.add_argument("--batch-point-limit", type=int, default=2_000_000)
    parser.add_argument(
        "--max-clouds",
        type=int,
        help="Merge only the first N corrected frame clouds across the given scenes",
    )
    args = parser.parse_args()
    if args.voxel_size_m <= 0 or args.batch_point_limit <= 0:
        raise ValueError("Voxel size and batch point limit must be positive")
    if args.max_clouds is not None and args.max_clouds <= 0:
        raise ValueError("--max-clouds must be positive")
    return args


def main() -> int:
    args = parse_args()
    cloud_paths = collect_aligned_clouds(args.registration_output_dir)
    if args.max_clouds is not None:
        cloud_paths = cloud_paths[: args.max_clouds]
    reduced_batches: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    point_batches: list[np.ndarray] = []
    color_batches: list[np.ndarray] = []
    pending_points = 0
    input_point_count = 0
    for index, path in enumerate(cloud_paths):
        points, colors = read_binary_ply(path)
        point_batches.append(points)
        color_batches.append(colors)
        pending_points += len(points)
        input_point_count += len(points)
        if pending_points >= args.batch_point_limit or index == len(cloud_paths) - 1:
            reduced = reduce_batch(point_batches, color_batches, args.voxel_size_m)
            reduced_batches.append(reduced)
            print(
                f"batch {len(reduced_batches)}: input={pending_points} "
                f"voxel_points={len(reduced[0])} clouds={index + 1}/{len(cloud_paths)}"
            )
            point_batches = []
            color_batches = []
            pending_points = 0

    merged_points, merged_colors, _ = weighted_voxel_downsample(
        np.concatenate([batch[0] for batch in reduced_batches]),
        np.concatenate([batch[1] for batch in reduced_batches]),
        np.concatenate([batch[2] for batch in reduced_batches]),
        args.voxel_size_m,
    )
    write_binary_ply(args.output_ply, merged_points, merged_colors)
    summary = {
        "mode": "merge_sequential_turboreg_scenes",
        "coordinate_frame": "shared_first_vggt_camera_assumption",
        "voxel_size_m": args.voxel_size_m,
        "registration_output_dirs": [str(path) for path in args.registration_output_dir],
        "cloud_count": len(cloud_paths),
        "max_clouds": args.max_clouds,
        "input_point_count": input_point_count,
        "merged_point_count": len(merged_points),
        "output_ply": str(args.output_ply),
    }
    summary_path = args.output_ply.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
