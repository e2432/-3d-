"""E1 consistency check for one RGB-D Occluded Object Dataset case.

The check compares a metric depth image and an organized registered point cloud
from the same ROS bag. It also estimates effective pinhole intrinsics from the
organized point cloud and compares two XYZ/FIM paths on the annotated bbox.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from rosbags.highlevel import AnyReader


def stamp_ns(header: Any) -> int | None:
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return None
    sec = getattr(stamp, "sec", None)
    nanosec = getattr(stamp, "nanosec", None)
    if sec is None or nanosec is None:
        return None
    return int(sec) * 1_000_000_000 + int(nanosec)


def message_header_ns(message: Any) -> int | None:
    return stamp_ns(getattr(message, "header", None))


def decode_image(message: Any) -> np.ndarray:
    height = int(message.height)
    width = int(message.width)
    step = int(message.step)
    encoding = str(message.encoding).lower()
    raw = memoryview(message.data)

    if encoding == "32fc1":
        image = np.ndarray(
            (height, width), dtype="<f4", buffer=raw, strides=(step, 4)
        )
        return np.asarray(image, dtype=np.float32).copy()

    if encoding == "rgb8":
        image = np.ndarray(
            (height, width, 3), dtype=np.uint8, buffer=raw, strides=(step, 3, 1)
        )
        return np.asarray(image).copy()

    if encoding == "bgr8":
        image = np.ndarray(
            (height, width, 3), dtype=np.uint8, buffer=raw, strides=(step, 3, 1)
        )
        return np.asarray(image[..., ::-1]).copy()

    raise ValueError(f"unsupported image encoding: {message.encoding}")


def decode_xyz(message: Any) -> np.ndarray:
    height = int(message.height)
    width = int(message.width)
    row_step = int(message.row_step)
    point_step = int(message.point_step)
    raw = memoryview(message.data)
    offsets = {field.name: int(field.offset) for field in message.fields}
    required = {"x", "y", "z"}
    if not required.issubset(offsets):
        raise ValueError(f"point cloud has no x/y/z fields: {sorted(offsets)}")

    xyz = np.empty((height, width, 3), dtype=np.float32)
    for index, name in enumerate(("x", "y", "z")):
        values = np.ndarray(
            (height, width),
            dtype="<f4",
            buffer=raw,
            offset=offsets[name],
            strides=(row_step, point_step),
        )
        xyz[..., index] = values
    return xyz


def read_bbox(path: Path, target_id: int) -> dict[str, int]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if int(row["ID"]) != target_id:
            continue
        return {
            "id": target_id,
            "x1": int(row["Top-left x"]),
            "y1": int(row["Top-left y"]),
            "x2": int(row["Bottom-right x"]),
            "y2": int(row["Bottom-right y"]),
        }
    raise ValueError(f"target id {target_id} not found in {path}")


def find_rgb_frame(bag: Path, reference: np.ndarray) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    with AnyReader([bag]) as reader:
        for connection, timestamp, rawdata in reader.messages():
            if connection.topic != "/xtion/rgb/image_rect_color":
                continue
            message = reader.deserialize(rawdata, connection.msgtype)
            image = decode_image(message)
            if image.shape != reference.shape:
                continue
            error = np.abs(image.astype(np.int16) - reference.astype(np.int16))
            candidate = {
                "bag_timestamp_ns": int(timestamp),
                "header_timestamp_ns": message_header_ns(message),
                "mean_abs_error": float(error.mean()),
                "different_pixels": int(np.any(error != 0, axis=2).sum()),
            }
            if best is None or (candidate["different_pixels"], candidate["mean_abs_error"]) < (
                best["different_pixels"],
                best["mean_abs_error"],
            ):
                best = candidate
    if best is None:
        raise RuntimeError("no matching RGB frame found")
    if best["header_timestamp_ns"] is None:
        raise RuntimeError("matched RGB message has no header timestamp")
    return best


def find_nearest_frame(
    bag: Path,
    topic: str,
    target_header_ns: int,
    decoder,
) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    with AnyReader([bag]) as reader:
        for connection, timestamp, rawdata in reader.messages():
            if connection.topic != topic:
                continue
            message = reader.deserialize(rawdata, connection.msgtype)
            header_ns = message_header_ns(message)
            if header_ns is None:
                continue
            delta_ns = int(header_ns) - target_header_ns
            candidate = {
                "bag_timestamp_ns": int(timestamp),
                "header_timestamp_ns": int(header_ns),
                "delta_ns": delta_ns,
                "data": decoder(message),
                "frame_id": getattr(getattr(message, "header", None), "frame_id", None),
            }
            if best is None or abs(delta_ns) < abs(best["delta_ns"]):
                best = candidate
    if best is None:
        raise RuntimeError(f"no usable messages found for {topic}")
    return best


def estimate_intrinsics(xyz: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
    height, width, _ = xyz.shape
    v, u = np.indices((height, width), dtype=np.float64)
    x, y, z = (xyz[..., index].astype(np.float64) for index in range(3))
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (z > 0.1) & (z < 10.0)
    valid &= np.abs(x / z) < 3.0
    valid &= np.abs(y / z) < 3.0

    def fit(ratio: np.ndarray, coordinate: np.ndarray) -> tuple[float, float, float]:
        design = np.column_stack((coordinate[valid], np.ones(int(valid.sum()))))
        slope, intercept = np.linalg.lstsq(design, ratio[valid], rcond=None)[0]
        residual = ratio[valid] - (slope * coordinate[valid] + intercept)
        return float(slope), float(intercept), float(np.sqrt(np.mean(residual**2)))

    slope_x, intercept_x, fit_rmse_x = fit(x / z, u)
    slope_y, intercept_y, fit_rmse_y = fit(y / z, v)
    if slope_x <= 0.0 or slope_y <= 0.0:
        raise RuntimeError(f"invalid fitted focal lengths: slopes {slope_x}, {slope_y}")

    intrinsics = {
        "fx": 1.0 / slope_x,
        "fy": 1.0 / slope_y,
        "cx": -intercept_x / slope_x,
        "cy": -intercept_y / slope_y,
    }
    projected_u = intrinsics["fx"] * (x / z) + intrinsics["cx"]
    projected_v = intrinsics["fy"] * (y / z) + intrinsics["cy"]
    reprojection = np.sqrt((projected_u - u) ** 2 + (projected_v - v) ** 2)[valid]
    diagnostics = {
        "valid_point_count": int(valid.sum()),
        "fit_rmse_x_normalized": fit_rmse_x,
        "fit_rmse_y_normalized": fit_rmse_y,
        "reprojection_rms_px": float(np.sqrt(np.mean(reprojection**2))),
        "reprojection_p95_px": float(np.percentile(reprojection, 95.0)),
    }
    return intrinsics, diagnostics


def estimate_normals(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(xyz).all(axis=2) & (xyz[..., 2] > 0.1)
    normals = np.full_like(xyz, np.nan, dtype=np.float64)
    center = xyz[1:-1, 1:-1].astype(np.float64)
    dx = xyz[1:-1, 2:].astype(np.float64) - xyz[1:-1, :-2].astype(np.float64)
    dy = xyz[2:, 1:-1].astype(np.float64) - xyz[:-2, 1:-1].astype(np.float64)
    local_valid = valid[1:-1, 1:-1] & valid[1:-1, 2:] & valid[1:-1, :-2]
    local_valid &= valid[2:, 1:-1] & valid[:-2, 1:-1]
    cross = np.cross(dx, dy)
    length = np.linalg.norm(cross, axis=2)
    local_valid &= np.isfinite(length) & (length > 1e-8)
    cross[local_valid] /= length[local_valid, None]
    normals[1:-1, 1:-1] = cross
    return normals, valid


def bbox_slice(bbox: dict[str, int]) -> tuple[slice, slice]:
    return slice(bbox["y1"], bbox["y2"] + 1), slice(bbox["x1"], bbox["x2"] + 1)


def summarize_array(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"count": 0}
    return {
        "count": int(len(values)),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "p95": float(np.percentile(values, 95.0)),
        "max": float(np.max(values)),
    }


def compute_fim(xyz: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int]:
    normals, valid = estimate_normals(xyz)
    valid &= mask
    valid &= np.isfinite(normals).all(axis=2)
    points = xyz[valid].astype(np.float64)
    unit_normals = normals[valid]
    jacobian = np.concatenate([unit_normals, np.cross(points, unit_normals)], axis=1)
    fim = jacobian.T @ jacobian / 1e-4
    return 0.5 * (fim + fim.T), int(len(points))


def main() -> None:
    base = Path(os.environ["BASE"])
    data_root = Path(os.environ["DATA_ROOT"])
    bag = Path(os.environ["BAG"])
    target_id = int(os.environ.get("TARGET_ID", "1"))
    output = Path(os.environ.get("E1_OUTPUT", str(base / "e1_case_1")))
    output.mkdir(parents=True, exist_ok=True)

    mask_path_text = os.environ.get("MASK_PATH", "").strip()
    mask_path = Path(mask_path_text) if mask_path_text else None

    bbox = read_bbox(data_root / "bboxes" / "case_1.csv", target_id)
    reference = np.asarray(Image.open(data_root / "color" / "color_case_1.png").convert("RGB"), dtype=np.uint8)
    rgb = find_rgb_frame(bag, reference)
    depth = find_nearest_frame(
        bag, "/xtion/depth/image_rect", rgb["header_timestamp_ns"], decode_image
    )
    pointcloud = find_nearest_frame(
        bag, "/xtion/depth_registered/points", rgb["header_timestamp_ns"], decode_xyz
    )

    depth_image = depth["data"]
    cloud = pointcloud["data"]
    intrinsics, intrinsic_diagnostics = estimate_intrinsics(cloud)
    height, width = depth_image.shape
    v, u = np.indices((height, width), dtype=np.float32)
    z = depth_image
    depth_xyz = np.stack(
        [
            (u - intrinsics["cx"]) * z / intrinsics["fx"],
            (v - intrinsics["cy"]) * z / intrinsics["fy"],
            z,
        ],
        axis=-1,
    ).astype(np.float32)

    ys, xs = bbox_slice(bbox)
    depth_crop = depth_xyz[ys, xs]
    cloud_crop = cloud[ys, xs]
    depth_valid = np.isfinite(depth_crop).all(axis=2) & (depth_crop[..., 2] > 0.1)
    cloud_valid = np.isfinite(cloud_crop).all(axis=2) & (cloud_crop[..., 2] > 0.1)

    target_mask = None
    if mask_path is not None:
        target_mask = np.asarray(Image.open(mask_path).convert("L")) > 0
        if target_mask.shape != depth_image.shape:
            raise ValueError(
                f"mask shape {target_mask.shape} does not match depth shape {depth_image.shape}"
            )
        target_mask_crop = target_mask[ys, xs]
        depth_valid &= target_mask_crop
        cloud_valid &= target_mask_crop

    overlap = depth_valid & cloud_valid
    xyz_error = np.linalg.norm(depth_crop.astype(np.float64) - cloud_crop.astype(np.float64), axis=2)
    z_error = np.abs(depth_crop[..., 2].astype(np.float64) - cloud_crop[..., 2].astype(np.float64))

    depth_fim_mask = np.zeros((height, width), dtype=bool)
    depth_fim_mask[ys, xs] = depth_valid
    cloud_fim_mask = np.zeros((height, width), dtype=bool)
    cloud_fim_mask[ys, xs] = cloud_valid
    depth_fim, depth_fim_points = compute_fim(depth_xyz, depth_fim_mask)
    cloud_fim, cloud_fim_points = compute_fim(cloud, cloud_fim_mask)
    fim_denominator = float(np.linalg.norm(cloud_fim, ord="fro")) + 1e-12
    fim_relative_error = float(np.linalg.norm(depth_fim - cloud_fim, ord="fro") / fim_denominator)

    np.save(output / "depth_xyz_bbox.npy", depth_crop)
    np.save(output / "registered_xyz_bbox.npy", cloud_crop)
    np.save(output / "overlap_mask.npy", overlap)
    np.save(output / "depth_xyz_bbox_valid.npy", depth_crop[depth_valid])
    np.save(output / "registered_xyz_bbox_valid.npy", cloud_crop[cloud_valid])
    np.save(output / "depth_fim.npy", depth_fim)
    np.save(output / "registered_xyz_fim.npy", cloud_fim)

    summary = {
        "case": "case_1",
        "target_id": target_id,
        "bbox": bbox,
        "rgb": {key: value for key, value in rgb.items()},
        "depth": {
            "header_timestamp_ns": depth["header_timestamp_ns"],
            "rgb_depth_delta_ms": depth["delta_ns"] / 1e6,
            "frame_id": depth["frame_id"],
            "shape": list(depth_image.shape),
        },
        "pointcloud": {
            "header_timestamp_ns": pointcloud["header_timestamp_ns"],
            "rgb_pointcloud_delta_ms": pointcloud["delta_ns"] / 1e6,
            "frame_id": pointcloud["frame_id"],
            "shape": list(cloud.shape),
        },
        "estimated_intrinsics": intrinsics,
        "intrinsic_diagnostics": intrinsic_diagnostics,
        "bbox_valid_depth_points": int(depth_valid.sum()),
        "bbox_valid_pointcloud_points": int(cloud_valid.sum()),
        "bbox_overlap_points": int(overlap.sum()),
        "target_mask": {
            "provided": mask_path is not None,
            "path": str(mask_path) if mask_path is not None else None,
            "positive_pixels": int(target_mask.sum()) if target_mask is not None else None,
        },
        "xyz_error_m": summarize_array(xyz_error[overlap]),
        "z_error_m": summarize_array(z_error[overlap]),
        "fim": {
            "depth_path_points": depth_fim_points,
            "pointcloud_path_points": cloud_fim_points,
            "relative_frobenius_error": fim_relative_error,
            "depth_eigenvalues": np.linalg.eigvalsh(depth_fim).tolist(),
            "pointcloud_eigenvalues": np.linalg.eigvalsh(cloud_fim).tolist(),
        },
        "interpretation": {
            "pointcloud_time_is_strictly_synchronized": abs(pointcloud["delta_ns"]) <= 100_000_000,
            "static_scene_assumption_required": abs(pointcloud["delta_ns"]) > 100_000_000,
            "target_segmentation_available": mask_path is not None,
            "fim_scope": "target_masked_bbox" if mask_path is not None else "bbox_roi",
            "scope": "E1 data consistency only",
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
