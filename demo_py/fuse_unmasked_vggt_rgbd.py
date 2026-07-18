#!/usr/bin/env python3
"""Fuse full-frame RGB-D clouds using VGGT initial camera poses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image


RGB_SUFFIX = "_rgb.png"
DEPTH_SUFFIX = "_depth.png"
DEFAULT_VOXEL_SIZE_M = 0.0025


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--vggt-pose-npz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=10)
    parser.add_argument("--voxel-size-m", type=float, default=DEFAULT_VOXEL_SIZE_M)
    parser.add_argument("--min-depth-m", type=float, default=0.10)
    parser.add_argument("--max-depth-m", type=float, default=5.00)
    args = parser.parse_args()
    if args.max_frames < 1:
        raise ValueError("--max-frames must be positive")
    if args.voxel_size_m <= 0:
        raise ValueError("--voxel-size-m must be positive")
    if not 0 < args.min_depth_m < args.max_depth_m:
        raise ValueError("Depth bounds must satisfy 0 < min < max")
    return args


def load_rgb_intrinsics(session_dir: Path) -> tuple[float, float, float, float]:
    path = session_dir / "camera_parameters" / "rgb_camera_param.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    matrix = np.asarray(payload["K"], dtype=np.float64).reshape(3, 3)
    return float(matrix[0, 0]), float(matrix[1, 1]), float(matrix[0, 2]), float(matrix[1, 2])


def load_rgb_depth_pairs(session_dir: Path, stems: list[str]) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for stem in stems:
        rgb = session_dir / "rgb" / f"{stem}{RGB_SUFFIX}"
        depth = session_dir / "mapped_depth_dense" / f"{stem}{DEPTH_SUFFIX}"
        if not rgb.is_file() or not depth.is_file():
            raise FileNotFoundError(f"Missing RGB or aligned depth for frame {stem}")
        pairs.append((rgb, depth))
    return pairs


def unproject_full_rgbd(
    rgb: np.ndarray,
    depth_mm: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    min_depth_m: float,
    max_depth_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image [H, W, 3], got {rgb.shape}")
    if depth_mm.shape != rgb.shape[:2] or depth_mm.dtype != np.uint16:
        raise ValueError("Depth must be uint16 and RGB-aligned")
    depth_m = depth_mm.astype(np.float64) * 0.001
    valid = (
        (depth_mm > 0)
        & (depth_mm < np.iinfo(np.uint16).max)
        & (depth_m >= min_depth_m)
        & (depth_m <= max_depth_m)
    )
    v, u = np.nonzero(valid)
    z = depth_m[valid]
    points = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))
    colors = rgb[valid].astype(np.float64) / 255.0
    return points, colors


def transform_points(points: np.ndarray, camera_to_global: np.ndarray) -> np.ndarray:
    return points @ camera_to_global[:3, :3].T + camera_to_global[:3, 3]


def normalize_camera_to_global(camera_to_global: np.ndarray) -> np.ndarray:
    if camera_to_global.ndim != 3 or camera_to_global.shape[1:] != (4, 4):
        raise ValueError("Expected camera_to_global shape [N, 4, 4]")
    return np.asarray([np.linalg.inv(camera_to_global[0]) @ pose for pose in camera_to_global])


def voxel_downsample(
    points: np.ndarray, colors: np.ndarray, voxel_size_m: float
) -> tuple[np.ndarray, np.ndarray]:
    if points.shape != colors.shape or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points and colors must both have shape [N, 3]")
    keys = np.floor(points / voxel_size_m).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(inverse).astype(np.float64)
    sampled_points = np.column_stack(
        [np.bincount(inverse, weights=points[:, axis]) / counts for axis in range(3)]
    )
    sampled_colors = np.column_stack(
        [np.bincount(inverse, weights=colors[:, axis]) / counts for axis in range(3)]
    )
    return sampled_points, sampled_colors


def write_binary_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    if points.shape != colors.shape or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points and colors must both have shape [N, 3]")
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment Created by full-frame RGB-D VGGT initial-pose fusion\n"
        f"element vertex {len(points)}\n"
        "property double x\n"
        "property double y\n"
        "property double z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    dtype = np.dtype(
        [
            ("x", "<f8"),
            ("y", "<f8"),
            ("z", "<f8"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    vertices = np.empty(len(points), dtype=dtype)
    for axis, name in enumerate(("x", "y", "z")):
        vertices[name] = points[:, axis]
    for channel, name in enumerate(("red", "green", "blue")):
        vertices[name] = np.clip(np.rint(colors[:, channel] * 255.0), 0, 255).astype(
            np.uint8
        )
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        vertices.tofile(handle)


def main() -> int:
    args = parse_args()
    with np.load(args.vggt_pose_npz) as pose_data:
        stems = [str(value) for value in pose_data["frame_stems"]]
        poses = pose_data["camera_to_global"].astype(np.float64)
    if len(stems) != len(poses):
        raise RuntimeError("VGGT frame stems and poses have different lengths")
    stems = stems[: args.max_frames]
    poses = normalize_camera_to_global(poses[: args.max_frames])
    pairs = load_rgb_depth_pairs(args.session_dir, stems)
    fx, fy, cx, cy = load_rgb_intrinsics(args.session_dir)

    transformed_batches: list[np.ndarray] = []
    color_batches: list[np.ndarray] = []
    records: list[dict[str, object]] = []
    for stem, (rgb_path, depth_path), pose in zip(stems, pairs, poses):
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        depth = np.asarray(Image.open(depth_path))
        points, colors = unproject_full_rgbd(
            rgb, depth, fx, fy, cx, cy, args.min_depth_m, args.max_depth_m
        )
        transformed_batches.append(transform_points(points, pose))
        color_batches.append(colors)
        records.append({"stem": stem, "valid_point_count": len(points)})

    input_point_count = sum(record["valid_point_count"] for record in records)
    fused_points, fused_colors = voxel_downsample(
        np.concatenate(transformed_batches), np.concatenate(color_batches), args.voxel_size_m
    )
    output_ply = args.output_dir / (
        f"fused_unmasked_rgbd_vggt_initial_pose_voxel_{args.voxel_size_m:.4f}m.ply"
    )
    write_binary_ply(output_ply, fused_points, fused_colors)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pose_path = args.output_dir / "unmasked_rgbd_vggt_initial_poses.npz"
    np.savez_compressed(
        pose_path,
        frame_stems=np.asarray(stems),
        camera_to_global=poses,
    )
    summary = {
        "mode": "full_frame_rgbd_vggt_initial_pose_fusion",
        "coordinate_frame": "first_vggt_camera",
        "depth_source": "mapped_depth_dense_rgb_aligned",
        "voxel_size_m": args.voxel_size_m,
        "frame_count": len(stems),
        "input_point_count": input_point_count,
        "fused_point_count": len(fused_points),
        "records": records,
        "outputs": {"fused_ply": str(output_ply), "poses": str(pose_path)},
    }
    summary_path = output_ply.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"summary": str(summary_path), **{key: summary[key] for key in ("frame_count", "input_point_count", "fused_point_count")}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
