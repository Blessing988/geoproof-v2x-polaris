"""Geometry-preserving pinhole projection helpers."""

from __future__ import annotations

import numpy as np

from geoproof.exceptions import TransformGraphError
from geoproof.geometry.se3 import apply_transform


def project_points(
    points_source: np.ndarray,
    source_to_camera: np.ndarray,
    intrinsic: np.ndarray,
    *,
    minimum_depth: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    points_camera = apply_transform(source_to_camera, points_source)
    matrix = np.asarray(intrinsic, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise TransformGraphError("Camera intrinsic must have shape [3, 3]")
    valid = points_camera[:, 2] > minimum_depth
    pixels = np.full((len(points_camera), 2), np.nan, dtype=np.float64)
    projected = points_camera[valid] @ matrix.T
    pixels[valid] = projected[:, :2] / projected[:, 2:3]
    return pixels, valid


def update_intrinsic_for_affine(
    intrinsic: np.ndarray, post_transform: np.ndarray
) -> np.ndarray:
    matrix = np.asarray(intrinsic, dtype=np.float64)
    post = np.asarray(post_transform, dtype=np.float64)
    if matrix.shape != (3, 3) or post.shape != (3, 3):
        raise TransformGraphError("Intrinsic and post transform must be 3x3")
    return post @ matrix

