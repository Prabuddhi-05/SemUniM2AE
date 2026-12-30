"""Raw AGHRI fisheye projection and box tests, independent of SAM 2."""

from __future__ import annotations

import itertools

import numpy as np


CAMERA_ORDER = ("cam_fish_front", "cam_fish_left", "cam_fish_right")


def camera_xyz(lidar_xyz: np.ndarray, camera: dict) -> np.ndarray:
    """PKL sensor2lidar rotation/translation use column-vector camera->LiDAR."""
    rotation = np.asarray(camera["sensor2lidar_rotation"], dtype=np.float64)
    translation = np.asarray(camera["sensor2lidar_translation"], dtype=np.float64)
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError("Invalid AGHRI camera-to-LiDAR calibration shape")
    return (np.asarray(lidar_xyz, dtype=np.float64) - translation) @ rotation


def project_fisheye(
    lidar_xyz: np.ndarray, camera: dict, image_size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project into raw pixels using the four-coefficient equidistant model.

    This matches the AGHRI UniM2AE pretraining helper: fx, fy, cx, cy and
    k1..k4 are used; the stored K[0,1] skew is not applied by that helper.
    """
    if camera.get("distortion_model") != "equidistant":
        raise ValueError("Expected equidistant AGHRI fisheye calibration")
    order = camera.get("distortion_coefficient_order", ["k1", "k2", "k3", "k4"])
    if list(order) != ["k1", "k2", "k3", "k4"]:
        raise ValueError("Unexpected fisheye coefficient order")
    intrinsic = np.asarray(camera.get("cam_intrinsic", camera.get("camera_intrinsics")), dtype=np.float64)
    distortion = np.asarray(camera["distortion_coefficients"], dtype=np.float64)
    if intrinsic.shape != (3, 3) or distortion.shape != (4,):
        raise ValueError("Invalid AGHRI fisheye intrinsics or coefficients")
    xyz = camera_xyz(lidar_xyz, camera)
    x, y, z = xyz.T
    radius = np.hypot(x, y)
    theta = np.arctan2(radius, np.maximum(z, 1e-6))
    t2 = theta * theta
    k1, k2, k3, k4 = distortion
    theta_d = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    scale = theta_d / np.maximum(radius, 1e-6)
    u = intrinsic[0, 0] * x * scale + intrinsic[0, 2]
    v = intrinsic[1, 1] * y * scale + intrinsic[1, 2]
    pixels = np.column_stack((u, v))
    width, height = image_size
    valid = (
        (z > 0.05) & np.isfinite(pixels).all(axis=1)
        & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    )
    return pixels, z, valid


def box_membership(points_xyz: np.ndarray, boxes: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """N x B membership for center-origin AGHRI boxes [x,y,z,dx,dy,dz,yaw]."""
    points = np.asarray(points_xyz, dtype=np.float64)
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    if not len(boxes):
        return np.zeros((len(points), 0), dtype=bool)
    dx = points[:, None, 0] - boxes[None, :, 0]
    dy = points[:, None, 1] - boxes[None, :, 1]
    dz = points[:, None, 2] - boxes[None, :, 2]
    c = np.cos(boxes[None, :, 6])
    s = np.sin(boxes[None, :, 6])
    local_x = dx * c + dy * s
    local_y = -dx * s + dy * c
    return (
        (np.abs(local_x) <= boxes[None, :, 3] / 2 + margin)
        & (np.abs(local_y) <= boxes[None, :, 4] / 2 + margin)
        & (np.abs(dz) <= boxes[None, :, 5] / 2 + margin)
    )


def box_corners(box: np.ndarray) -> np.ndarray:
    x, y, z, dx, dy, dz, yaw = map(float, box[:7])
    c, s = np.cos(yaw), np.sin(yaw)
    offsets = np.asarray(list(itertools.product((-1, 1), repeat=3)), dtype=np.float64)
    lx, ly, lz = (offsets * np.array([dx, dy, dz]) / 2).T
    return np.column_stack((x + c * lx - s * ly, y + s * lx + c * ly, z + lz))


def prompt_rectangle(
    box: np.ndarray,
    camera: dict,
    image_size: tuple[int, int],
    padding: float,
    fallback_points: np.ndarray | None = None,
) -> np.ndarray | None:
    """Projected 3D-box corners; use observed box points if a corner is behind camera."""
    corners = box_corners(box)
    pixels, depth, _ = project_fisheye(corners, camera, image_size)
    if np.any(depth <= 0.05):
        if fallback_points is None or len(fallback_points) < 3:
            return None
        pixels, depth, valid = project_fisheye(fallback_points, camera, image_size)
        pixels = pixels[valid]
        if len(pixels) < 3:
            return None
    width, height = image_size
    x0, y0 = pixels.min(axis=0) - padding
    x1, y1 = pixels.max(axis=0) + padding
    rect = np.array([
        np.clip(x0, 0, width - 1), np.clip(y0, 0, height - 1),
        np.clip(x1, 0, width - 1), np.clip(y1, 0, height - 1),
    ], dtype=np.float32)
    if rect[2] - rect[0] < 4 or rect[3] - rect[1] < 4:
        return None
    return rect


def visible_points(
    pixels: np.ndarray,
    depth: np.ndarray,
    valid: np.ndarray,
    image_size: tuple[int, int],
    tolerance_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use a per-pixel LiDAR depth buffer to reject obvious occluded points."""
    width, height = image_size
    coords = np.rint(pixels).astype(np.int64)
    x = np.clip(coords[:, 0], 0, width - 1)
    y = np.clip(coords[:, 1], 0, height - 1)
    valid = valid & (coords[:, 0] >= 0) & (coords[:, 0] < width)
    valid = valid & (coords[:, 1] >= 0) & (coords[:, 1] < height)
    linear = y * width + x
    nearest = np.full(width * height, np.inf, dtype=np.float64)
    np.minimum.at(nearest, linear[valid], depth[valid])
    visible = valid & (depth <= nearest[linear] + tolerance_m)
    return visible, x, y
