"""SE(3) utilities using the GeoProof column-vector transform convention."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from geoproof.contracts.v1_4_1 import Matrix4
from geoproof.exceptions import TransformGraphError


HOMOGENEOUS_ATOL = 1e-9
ROTATION_ATOL = 1e-6


def as_transform(matrix: np.ndarray | Iterable[Iterable[float]]) -> np.ndarray:
    result = np.asarray(matrix, dtype=np.float64)
    if result.shape != (4, 4):
        raise TransformGraphError(f"Expected a 4x4 transform, got {result.shape}")
    if not np.isfinite(result).all():
        raise TransformGraphError("Transform contains NaN or infinity")
    if not np.allclose(
        result[3],
        (0.0, 0.0, 0.0, 1.0),
        rtol=0.0,
        atol=HOMOGENEOUS_ATOL,
    ):
        raise TransformGraphError("Transform has an invalid homogeneous last row")
    rotation = result[:3, :3]
    if not np.allclose(
        rotation @ rotation.T,
        np.eye(3),
        rtol=0.0,
        atol=ROTATION_ATOL,
    ):
        raise TransformGraphError("Transform rotation is not orthonormal")
    if not np.isclose(
        np.linalg.det(rotation),
        1.0,
        rtol=0.0,
        atol=ROTATION_ATOL,
    ):
        raise TransformGraphError("Transform rotation determinant is not +1")
    return result


def identity_transform() -> np.ndarray:
    return np.eye(4, dtype=np.float64)


def invert_transform(source_to_target: np.ndarray) -> np.ndarray:
    transform = as_transform(source_to_target)
    result = np.eye(4, dtype=np.float64)
    rotation = transform[:3, :3]
    result[:3, :3] = rotation.T
    result[:3, 3] = -(rotation.T @ transform[:3, 3])
    return result


def compose_transforms(source_to_mid: np.ndarray, mid_to_target: np.ndarray) -> np.ndarray:
    """Return source->target for column-vector transforms."""

    return as_transform(as_transform(mid_to_target) @ as_transform(source_to_mid))


def apply_transform(source_to_target: np.ndarray, points_xyz: np.ndarray) -> np.ndarray:
    transform = as_transform(source_to_target)
    points = np.asarray(points_xyz, dtype=np.float64)
    if points.ndim == 1:
        if points.shape != (3,):
            raise TransformGraphError("A single point must have shape (3,)")
        return transform[:3, :3] @ points + transform[:3, 3]
    if points.ndim != 2 or points.shape[1] != 3:
        raise TransformGraphError("Point array must have shape [N, 3]")
    return points @ transform[:3, :3].T + transform[:3, 3]


def rpy_to_rotation(
    roll: float, pitch: float, yaw: float, *, degrees: bool = False
) -> np.ndarray:
    if degrees:
        roll, pitch, yaw = np.deg2rad((roll, pitch, yaw))
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    # Fixed-axis roll(X), pitch(Y), yaw(Z): Rz @ Ry @ Rx.
    return np.array(
        (
            (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr),
        ),
        dtype=np.float64,
    )


def opencood_pose_to_world(pose_xyz_roll_yaw_pitch: Iterable[float]) -> np.ndarray:
    """Reproduce OpenCOOD's CARLA pose convention exactly.

    OpenCOOD stores ``[x, y, z, roll, yaw, pitch]`` in degrees and uses a
    rotation matrix whose third row has the opposite pitch sign from the
    common ``Rz @ Ry @ Rx`` convention.  Keeping this named function prevents
    that source convention from leaking into generic GeoProof geometry.
    """

    pose = tuple(float(value) for value in pose_xyz_roll_yaw_pitch)
    if len(pose) != 6:
        raise TransformGraphError("OpenCOOD pose must contain six values")
    x, y, z, roll, yaw, pitch = pose
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, 3] = (x, y, z)
    matrix[:3, :3] = (
        (cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr),
        (sp, -cp * sr, cp * cr),
    )
    return as_transform(matrix)


def opencood_x1_to_x2(
    pose_x1: Iterable[float], pose_x2: Iterable[float]
) -> np.ndarray:
    return compose_transforms(
        opencood_pose_to_world(pose_x1),
        invert_transform(opencood_pose_to_world(pose_x2)),
    )


def quaternion_xyzw_to_rotation(quaternion: Iterable[float]) -> np.ndarray:
    x, y, z, w = (float(value) for value in quaternion)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-12:
        raise TransformGraphError("Quaternion norm is zero")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def rotation_to_quaternion_xyzw(rotation: np.ndarray) -> tuple[float, float, float, float]:
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise TransformGraphError("Rotation must have shape [3, 3]")
    trace = float(np.trace(matrix))
    if trace > 0:
        scale = math.sqrt(trace + 1.0) * 2
        w = 0.25 * scale
        x = (matrix[2, 1] - matrix[1, 2]) / scale
        y = (matrix[0, 2] - matrix[2, 0]) / scale
        z = (matrix[1, 0] - matrix[0, 1]) / scale
    else:
        index = int(np.argmax(np.diag(matrix)))
        if index == 0:
            scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2
            w = (matrix[2, 1] - matrix[1, 2]) / scale
            x = 0.25 * scale
            y = (matrix[0, 1] + matrix[1, 0]) / scale
            z = (matrix[0, 2] + matrix[2, 0]) / scale
        elif index == 1:
            scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2
            w = (matrix[0, 2] - matrix[2, 0]) / scale
            x = (matrix[0, 1] + matrix[1, 0]) / scale
            y = 0.25 * scale
            z = (matrix[1, 2] + matrix[2, 1]) / scale
        else:
            scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2
            w = (matrix[1, 0] - matrix[0, 1]) / scale
            x = (matrix[0, 2] + matrix[2, 0]) / scale
            y = (matrix[1, 2] + matrix[2, 1]) / scale
            z = 0.25 * scale
    quaternion = np.asarray((x, y, z, w), dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[3] < 0:
        quaternion *= -1
    return tuple(float(value) for value in quaternion)


def se3_adjoint(transform: np.ndarray) -> np.ndarray:
    transform = as_transform(transform)
    rotation = transform[:3, :3]
    x, y, z = transform[:3, 3]
    skew = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)), dtype=np.float64)
    result = np.zeros((6, 6), dtype=np.float64)
    result[:3, :3] = rotation
    result[:3, 3:] = skew @ rotation
    result[3:, 3:] = rotation
    return result


def matrix_to_tuple(matrix: np.ndarray) -> Matrix4:
    checked = as_transform(matrix)
    return tuple(tuple(float(value) for value in row) for row in checked)  # type: ignore[return-value]
