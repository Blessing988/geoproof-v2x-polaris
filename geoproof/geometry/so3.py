"""Auditable nearest-SO(3) projection primitives.

The projection in this module is intentionally separate from the strict SE(3)
validator.  Calling it is an explicit derivation; it never changes what
``as_transform`` accepts as native geometry.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geoproof.exceptions import TransformGraphError


SO3_PROJECTION_METHOD = "svd_nearest_proper_rotation_det_correction"
SO3_PROJECTION_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class SO3Projection:
    rotation: np.ndarray
    singular_values: tuple[float, float, float]
    determinant_before: float
    determinant_after: float
    determinant_correction: float
    distance_max_abs: float
    distance_frobenius: float
    distance_spectral: float


def nearest_proper_rotation(rotation: np.ndarray) -> SO3Projection:
    """Return the Frobenius-nearest proper rotation using SVD/polar projection."""

    source = np.asarray(rotation, dtype=np.float64)
    if source.shape != (3, 3):
        raise TransformGraphError(f"Expected a 3x3 rotation, got {source.shape}")
    if not np.isfinite(source).all():
        raise TransformGraphError("Rotation contains NaN or infinity")
    left, singular_values, right_transpose = np.linalg.svd(source)
    orientation = float(np.linalg.det(left @ right_transpose))
    correction = -1.0 if orientation < 0.0 else 1.0
    diagonal = np.diag((1.0, 1.0, correction))
    projected = left @ diagonal @ right_transpose
    difference = source - projected
    return SO3Projection(
        rotation=projected,
        singular_values=tuple(float(value) for value in singular_values),
        determinant_before=float(np.linalg.det(source)),
        determinant_after=float(np.linalg.det(projected)),
        determinant_correction=correction,
        distance_max_abs=float(np.max(np.abs(difference))),
        distance_frobenius=float(np.linalg.norm(difference, ord="fro")),
        distance_spectral=float(np.linalg.norm(difference, ord=2)),
    )

