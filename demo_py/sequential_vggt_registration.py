#!/usr/bin/env python3
"""Sequentially refine VGGT-initialized masked point clouds with TurboReg."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors


MASKED_CLOUD_DIR = "point_clouds_left_third_or_stem_foreground_voxel_0025m"
MASKED_CLOUD_SUFFIX = "_masked_voxel_0025m.ply"


@dataclass(frozen=True)
class Config:
    session_dir: Path
    vggt_alignment_dir: Path
    output_dir: Path
    max_frames: int | None
    registration_voxel_size_m: float
    fusion_voxel_size_m: float
    max_correspondence_distance_m: float
    max_color_distance: float
    max_correspondences: int
    min_correspondences: int
    min_relative_rmse_improvement: float
    tau_length_consis_m: float
    num_pivot: int
    radius_nms_m: float
    tau_inlier_m: float
    max_correction_translation_m: float
    max_correction_rotation_deg: float


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--vggt-alignment-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--registration-voxel-size-m", type=float, default=0.01)
    parser.add_argument("--fusion-voxel-size-m", type=float, default=0.005)
    parser.add_argument("--max-correspondence-distance-m", type=float, default=0.03)
    parser.add_argument("--max-color-distance", type=float, default=0.35)
    parser.add_argument("--max-correspondences", type=int, default=1500)
    parser.add_argument("--min-correspondences", type=int, default=128)
    parser.add_argument("--min-relative-rmse-improvement", type=float, default=0.01)
    parser.add_argument("--tau-length-consis-m", type=float, default=0.01)
    parser.add_argument("--num-pivot", type=int, default=512)
    parser.add_argument("--radius-nms-m", type=float, default=0.03)
    parser.add_argument("--tau-inlier-m", type=float, default=0.015)
    parser.add_argument("--max-correction-translation-m", type=float, default=0.03)
    parser.add_argument("--max-correction-rotation-deg", type=float, default=3.0)
    args = parser.parse_args()
    positive = {
        key: value
        for key, value in vars(args).items()
        if key.endswith("_m") or key in {"max_correspondences", "min_correspondences", "num_pivot"}
    }
    if any(value <= 0 for value in positive.values()):
        raise ValueError("Distance, count, and pivot parameters must be positive")
    if args.max_frames is not None and args.max_frames < 2:
        raise ValueError("--max-frames must be >= 2")
    if args.min_correspondences > args.max_correspondences:
        raise ValueError("--min-correspondences must not exceed --max-correspondences")
    if not 0 <= args.min_relative_rmse_improvement < 1:
        raise ValueError("--min-relative-rmse-improvement must be in [0, 1)")
    if not 0 <= args.max_color_distance <= np.sqrt(3):
        raise ValueError("--max-color-distance must be in [0, sqrt(3)]")
    if args.max_correction_rotation_deg <= 0:
        raise ValueError("--max-correction-rotation-deg must be positive")
    return Config(**vars(args))


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]


def rotation_angle_deg(rotation: np.ndarray) -> float:
    cosine = np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def mutual_nearest_correspondences(
    source: np.ndarray,
    target: np.ndarray,
    source_colors: np.ndarray,
    target_colors: np.ndarray,
    max_distance_m: float,
    max_color_distance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return reciprocal geometric nearest-neighbor correspondences."""
    target_search = NearestNeighbors(n_neighbors=1).fit(target)
    distances, target_indices_2d = target_search.kneighbors(source)
    target_indices = target_indices_2d[:, 0]
    source_search = NearestNeighbors(n_neighbors=1).fit(source)
    _, source_indices_2d = source_search.kneighbors(target)
    source_indices = np.arange(len(source))
    reciprocal = source_indices_2d[target_indices, 0] == source_indices
    keep = reciprocal & (distances[:, 0] <= max_distance_m)
    if len(source_colors) and len(target_colors):
        color_distance = np.linalg.norm(
            source_colors - target_colors[target_indices], axis=1
        )
        keep &= color_distance <= max_color_distance
    selected_source = source_indices[keep]
    selected_target = target_indices[keep]
    return selected_source, selected_target, distances[keep, 0]


def select_correspondences(
    source: np.ndarray,
    target: np.ndarray,
    max_count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(source) <= max_count:
        return source, target
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(source), max_count, replace=False))
    return source[indices], target[indices]


def candidate_metrics(
    correction: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
) -> dict[str, float]:
    before = np.linalg.norm(source - target, axis=1)
    after = np.linalg.norm(transform_points(source, correction) - target, axis=1)
    return {
        "rmse_before_m": float(np.sqrt(np.mean(before**2))),
        "rmse_after_m": float(np.sqrt(np.mean(after**2))),
        "median_before_m": float(np.median(before)),
        "median_after_m": float(np.median(after)),
        "correction_translation_m": float(np.linalg.norm(correction[:3, 3])),
        "correction_rotation_deg": rotation_angle_deg(correction[:3, :3]),
    }


def accept_correction(
    correction: np.ndarray,
    metrics: dict[str, float],
    max_translation_m: float,
    max_rotation_deg: float,
    min_relative_rmse_improvement: float,
) -> tuple[bool, str]:
    if not np.isfinite(correction).all():
        return False, "non_finite_transform"
    rotation = correction[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-3):
        return False, "non_rigid_rotation"
    if abs(np.linalg.det(rotation) - 1.0) > 2e-3:
        return False, "invalid_rotation_determinant"
    if metrics["correction_translation_m"] > max_translation_m:
        return False, "translation_guard"
    if metrics["correction_rotation_deg"] > max_rotation_deg:
        return False, "rotation_guard"
    if metrics["rmse_after_m"] >= metrics["rmse_before_m"]:
        return False, "no_rmse_improvement"
    relative_improvement = 1.0 - metrics["rmse_after_m"] / metrics["rmse_before_m"]
    if relative_improvement < min_relative_rmse_improvement:
        return False, "insufficient_rmse_improvement"
    return True, "accepted"


def trajectory_linearity(camera_to_global: np.ndarray) -> dict[str, float]:
    centers = camera_to_global[:, :3, 3]
    centered = centers - centers.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    direction = vh[0]
    lateral = centered - np.outer(centered @ direction, direction)
    distances = np.linalg.norm(lateral, axis=1)
    return {
        "lateral_deviation_m_p50": float(np.percentile(distances, 50)),
        "lateral_deviation_m_p95": float(np.percentile(distances, 95)),
        "lateral_deviation_m_max": float(np.max(distances)),
    }


def write_camera_pose_outputs(
    output_dir: Path,
    stems: list[str],
    camera_to_global: np.ndarray,
) -> tuple[Path, Path, np.ndarray]:
    """Write corrected camera poses in human- and machine-readable forms."""
    global_to_camera = np.linalg.inv(camera_to_global)
    csv_path = output_dir / "corrected_camera_to_global.csv"
    json_path = output_dir / "corrected_camera_to_global.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix_columns = [f"m{row}{column}" for row in range(4) for column in range(4)]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame_index", "frame_stem", *matrix_columns])
        for index, (stem, pose) in enumerate(zip(stems, camera_to_global)):
            writer.writerow([index, stem, *pose.reshape(-1).tolist()])
    payload = {
        "coordinate_frame": "first_vggt_camera",
        "pose_convention": "camera_to_global",
        "translation_unit": "m",
        "records": [
            {
                "frame_index": index,
                "frame_stem": stem,
                "camera_center_m": pose[:3, 3].tolist(),
                "camera_to_global": pose.tolist(),
                "global_to_camera": inverse.tolist(),
            }
            for index, (stem, pose, inverse) in enumerate(
                zip(stems, camera_to_global, global_to_camera)
            )
        ],
    }
    json_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    return csv_path, json_path, global_to_camera


def read_binary_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the fixed binary PLY layout produced by the RGB-D exporter."""
    expected_properties = [
        "property double x",
        "property double y",
        "property double z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
    ]
    with path.open("rb") as handle:
        header: list[str] = []
        while True:
            raw = handle.readline()
            if not raw:
                raise RuntimeError(f"Missing PLY end_header: {path}")
            line = raw.decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        if "format binary_little_endian 1.0" not in header:
            raise RuntimeError(f"Unsupported PLY format: {path}")
        properties = [line for line in header if line.startswith("property ")]
        if properties != expected_properties:
            raise RuntimeError(f"Unsupported PLY properties: {path}")
        vertex_line = next(
            (line for line in header if line.startswith("element vertex ")), None
        )
        if vertex_line is None:
            raise RuntimeError(f"Missing PLY vertex count: {path}")
        vertex_count = int(vertex_line.rsplit(" ", 1)[1])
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
        vertices = np.fromfile(handle, dtype=dtype, count=vertex_count)
    if len(vertices) != vertex_count:
        raise RuntimeError(f"Truncated PLY payload: {path}")
    points = np.column_stack((vertices["x"], vertices["y"], vertices["z"]))
    colors = (
        np.column_stack((vertices["red"], vertices["green"], vertices["blue"]))
        .astype(np.float64)
        / 255.0
    )
    return points, colors


def write_binary_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    if points.shape != colors.shape or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points and colors must both have shape [N, 3]")
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment Created by sequential TurboReg registration\n"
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


def voxel_downsample(
    points: np.ndarray, colors: np.ndarray, voxel_size_m: float
) -> tuple[np.ndarray, np.ndarray]:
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


def load_registration_cloud(path: Path, voxel_size_m: float) -> tuple[np.ndarray, np.ndarray]:
    points, colors = read_binary_ply(path)
    if not len(points):
        raise RuntimeError(f"Empty point cloud: {path}")
    return voxel_downsample(points, colors, voxel_size_m)


def run_turboreg(
    source: np.ndarray,
    target: np.ndarray,
    config: Config,
) -> np.ndarray:
    import turboreg_gpu

    pivot_count = min(config.num_pivot, max(1, len(source) * (len(source) - 1) // 2))
    estimator = turboreg_gpu.TurboRegGPU(
        len(source),
        config.tau_length_consis_m,
        pivot_count,
        config.radius_nms_m,
        config.tau_inlier_m,
        "IN",
    )
    source_tensor = torch.as_tensor(source, dtype=torch.float32, device="cuda")
    target_tensor = torch.as_tensor(target, dtype=torch.float32, device="cuda")
    result = estimator.run_reg(source_tensor, target_tensor)
    torch.cuda.synchronize()
    return result.numpy().astype(np.float64)


def main() -> int:
    config = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("TurboRegGPU requires CUDA")
    pose_path = config.vggt_alignment_dir / "vggt_initial_pose_alignment.npz"
    pose_data = np.load(pose_path)
    stems = [str(value) for value in pose_data["frame_stems"]]
    vggt_poses = pose_data["camera_to_global"].astype(np.float64)
    if config.max_frames is not None:
        stems = stems[: config.max_frames]
        vggt_poses = vggt_poses[: config.max_frames]
    if len(stems) < 2 or len(stems) != len(vggt_poses):
        raise RuntimeError("VGGT pose archive must contain at least two matching frames")

    vggt_poses = np.asarray([np.linalg.inv(vggt_poses[0]) @ pose for pose in vggt_poses])
    source_dir = config.session_dir / MASKED_CLOUD_DIR
    refined_poses = [np.eye(4, dtype=np.float64)]
    edges: list[dict[str, object]] = []

    previous_points, previous_colors = load_registration_cloud(
        source_dir / f"{stems[0]}{MASKED_CLOUD_SUFFIX}",
        config.registration_voxel_size_m,
    )
    for index in range(1, len(stems)):
        current_points, current_colors = load_registration_cloud(
            source_dir / f"{stems[index]}{MASKED_CLOUD_SUFFIX}",
            config.registration_voxel_size_m,
        )
        initial_previous_from_current = np.linalg.inv(vggt_poses[index - 1]) @ vggt_poses[index]
        initialized_points = transform_points(current_points, initial_previous_from_current)
        source_indices, target_indices, distances = mutual_nearest_correspondences(
            initialized_points,
            previous_points,
            current_colors,
            previous_colors,
            config.max_correspondence_distance_m,
            config.max_color_distance,
        )
        correspondence_count = len(source_indices)
        accepted = False
        reason = "insufficient_correspondences"
        correction = np.eye(4, dtype=np.float64)
        metrics: dict[str, float] = {
            "rmse_before_m": float(np.sqrt(np.mean(distances**2))) if len(distances) else float("nan"),
            "rmse_after_m": float("nan"),
            "median_before_m": float(np.median(distances)) if len(distances) else float("nan"),
            "median_after_m": float("nan"),
            "correction_translation_m": 0.0,
            "correction_rotation_deg": 0.0,
        }
        if correspondence_count >= config.min_correspondences:
            matched_source, matched_target = select_correspondences(
                initialized_points[source_indices],
                previous_points[target_indices],
                config.max_correspondences,
                seed=index,
            )
            try:
                candidate = run_turboreg(matched_source, matched_target, config)
                metrics = candidate_metrics(candidate, matched_source, matched_target)
                accepted, reason = accept_correction(
                    candidate,
                    metrics,
                    config.max_correction_translation_m,
                    config.max_correction_rotation_deg,
                    config.min_relative_rmse_improvement,
                )
                if accepted:
                    correction = candidate
            except RuntimeError as error:
                reason = f"turboreg_error: {error}"
        previous_from_current = correction @ initial_previous_from_current
        refined_poses.append(refined_poses[-1] @ previous_from_current)
        serializable_metrics = {
            key: value if np.isfinite(value) else None for key, value in metrics.items()
        }
        edges.append(
            {
                "source_frame": stems[index],
                "target_frame": stems[index - 1],
                "mutual_correspondence_count": correspondence_count,
                "used_correspondence_count": min(correspondence_count, config.max_correspondences),
                "accepted": accepted,
                "reason": reason,
                **serializable_metrics,
            }
        )
        print(
            f"edge {index - 1}->{index}: correspondences={correspondence_count} "
            f"accepted={accepted} reason={reason} "
            f"rmse={metrics['rmse_before_m']:.4f}->{metrics['rmse_after_m']:.4f}m"
        )
        previous_points, previous_colors = current_points, current_colors

    refined_array = np.stack(refined_poses)
    aligned_dir = config.output_dir / "aligned_masked_clouds"
    aligned_dir.mkdir(parents=True, exist_ok=True)
    fused_points: list[np.ndarray] = []
    fused_colors: list[np.ndarray] = []
    input_point_count = 0
    for stem, pose in zip(stems, refined_array):
        points, colors = read_binary_ply(source_dir / f"{stem}{MASKED_CLOUD_SUFFIX}")
        input_point_count += len(points)
        aligned = transform_points(points, pose)
        write_binary_ply(
            aligned_dir / f"{stem}_turboreg_aligned.ply", aligned, colors
        )
        fused_points.append(aligned)
        fused_colors.append(colors)
    sampled_points, sampled_colors = voxel_downsample(
        np.concatenate(fused_points),
        np.concatenate(fused_colors),
        config.fusion_voxel_size_m,
    )
    fused_path = config.output_dir / "fused_masked_turboreg_sequential.ply"
    write_binary_ply(fused_path, sampled_points, sampled_colors)
    pose_csv_path, pose_json_path, global_to_camera = write_camera_pose_outputs(
        config.output_dir, stems, refined_array
    )
    pose_npz_path = config.output_dir / "turboreg_sequential_poses.npz"
    np.savez_compressed(
        pose_npz_path,
        frame_stems=np.asarray(stems),
        vggt_camera_to_global=vggt_poses,
        turboreg_camera_to_global=refined_array,
        turboreg_global_to_camera=global_to_camera,
    )
    accepted_count = sum(bool(edge["accepted"]) for edge in edges)
    summary = {
        "mode": "sequential_turboreg_with_vggt_initial_pose",
        "session": config.session_dir.name,
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()},
        "frame_count": len(stems),
        "edge_count": len(edges),
        "accepted_edge_count": accepted_count,
        "fallback_edge_count": len(edges) - accepted_count,
        "input_point_count": input_point_count,
        "fused_point_count": len(sampled_points),
        "vggt_trajectory_linearity": trajectory_linearity(vggt_poses),
        "turboreg_trajectory_linearity": trajectory_linearity(refined_array),
        "edges": edges,
        "outputs": {
            "aligned_cloud_dir": str(aligned_dir),
            "fused_cloud": str(fused_path),
            "poses_npz": str(pose_npz_path),
            "corrected_camera_to_global_csv": str(pose_csv_path),
            "corrected_camera_to_global_json": str(pose_json_path),
        },
    }
    summary_path = config.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps({key: summary[key] for key in ("frame_count", "edge_count", "accepted_edge_count", "fallback_edge_count", "fused_point_count", "vggt_trajectory_linearity", "turboreg_trajectory_linearity")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
