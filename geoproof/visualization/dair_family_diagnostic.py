"""Fail-closed DAIR-family rendering for published non-SE(3) calibrations.

Some released infrastructure ``virtual_lidar_to_camera`` matrices are useful
direct projection maps but are not rigid transforms.  They must never enter
the physical TransformGraph.  This module authenticates the adapter-retained
raw matrix and uses it only for an explicitly unaccepted visual diagnostic.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from geoproof.adapters.dair_family import NativeImageBox2D
from geoproof.contracts.camera_geometry import camera_geometry_from_observation
from geoproof.contracts.v1_4_1 import ProvenanceRef, SensorObservation
from geoproof.exceptions import ContractValidationError
from geoproof.geometry.se3 import quaternion_xyzw_to_rotation
from geoproof.visualization.projection import (
    BOX_EDGE_INDICES,
    Box3DOverlay,
    box_corners_3d,
    clip_segment_to_viewport,
)


POLICY_ID = "dair-family-published-non-se3-direct-camera-diagnostic-v1"
NATIVE_2D_3D_COMPARISON_POLICY_ID = (
    "native-image-time-2d-vs-projected-3d-envelope-diagnostic-v1"
)
NATIVE_2D_3D_COMPARISON_INTERPRETATION = (
    "Diagnostic only: native 2D boxes describe visible image extents, while "
    "projected 3D envelopes include depth, occluded faces, and truncation; IoU "
    "is evidence for review, not an automatic calibration acceptance threshold."
)


@dataclass(frozen=True, slots=True)
class DairFamilyDirectProjection:
    lidar_to_optical_camera: np.ndarray
    provenance: ProvenanceRef
    determinant: float
    maximum_orthogonality_residual: float
    condition_number: float

    def evidence_payload(self) -> dict[str, Any]:
        return {
            "policy_id": POLICY_ID,
            "kind": "dair_family_published_non_se3_direct_diagnostic",
            "published_direction": "lidar_to_camera",
            "graph_eligible_se3": False,
            "training_eligible": False,
            "projection_accepted": False,
            "source_uri": self.provenance.uri,
            "source_sha256": self.provenance.sha256,
            "source_id": self.provenance.source_id,
            "rotation_determinant": self.determinant,
            "maximum_orthogonality_residual": (
                self.maximum_orthogonality_residual
            ),
            "rotation_condition_number": self.condition_number,
        }


@dataclass(frozen=True, slots=True)
class DairFamilyDiagnosticRender:
    image: Image.Image
    evidence: Mapping[str, Any]


def resolve_dair_family_direct_projection(
    camera: SensorObservation,
) -> DairFamilyDirectProjection | None:
    """Return the one authenticated non-SE(3) projection, when published."""

    candidates = tuple(
        item
        for item in camera.provenance
        if item.source_id.endswith(".non_se3_matrix")
    )
    if not candidates:
        return None
    if len(candidates) != 1:
        raise ContractValidationError(
            "DAIR-family camera has multiple non-SE(3) projection candidates"
        )
    if camera.extrinsic_sensor_to_agent is not None:
        raise ContractValidationError(
            "DAIR-family camera cannot publish both a graph calibration and a "
            "non-SE(3) direct projection"
        )
    provenance = candidates[0]
    if provenance.note is None or provenance.sha256 is None or provenance.uri is None:
        raise ContractValidationError(
            "DAIR-family direct projection lacks authenticated raw evidence"
        )
    try:
        payload = json.loads(provenance.note)
    except json.JSONDecodeError as error:
        raise ContractValidationError(
            "DAIR-family direct projection note is not canonical JSON"
        ) from error
    if not isinstance(payload, Mapping):
        raise ContractValidationError(
            "DAIR-family direct projection note is not a mapping"
        )
    if payload.get("published_direction") != "lidar_to_camera":
        raise ContractValidationError(
            "DAIR-family direct projection has an unsupported direction"
        )
    if payload.get("graph_eligible_se3") is not False:
        raise ContractValidationError(
            "DAIR-family diagnostic matrix is not explicitly graph-ineligible"
        )
    rotation = np.asarray(payload.get("rotation"), dtype=np.float64)
    translation = np.asarray(payload.get("translation"), dtype=np.float64)
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ContractValidationError(
            "DAIR-family direct projection must contain 3x3 rotation and 3-vector "
            "translation"
        )
    if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        raise ContractValidationError(
            "DAIR-family direct projection contains NaN or infinity"
        )
    determinant = float(np.linalg.det(rotation))
    condition_number = float(np.linalg.cond(rotation))
    if (
        not math.isfinite(determinant)
        or abs(determinant) <= 1.0e-8
        or not math.isfinite(condition_number)
        or condition_number > 1.0e4
    ):
        raise ContractValidationError(
            "DAIR-family direct projection linear map is singular or ill-conditioned"
        )
    geometry = camera_geometry_from_observation(camera)
    if not np.array_equal(
        np.asarray(geometry.optical_to_sensor_basis, dtype=np.float64),
        np.eye(3, dtype=np.float64),
    ):
        raise ContractValidationError(
            "DAIR-family direct projection requires the authenticated OpenCV "
            "optical identity basis"
        )
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    orthogonality_residual = float(
        np.max(np.abs(rotation @ rotation.T - np.eye(3, dtype=np.float64)))
    )
    return DairFamilyDirectProjection(
        lidar_to_optical_camera=matrix,
        provenance=provenance,
        determinant=determinant,
        maximum_orthogonality_residual=orthogonality_residual,
        condition_number=condition_number,
    )


def _camera_coordinates(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ContractValidationError(
            "DAIR-family diagnostic points must be finite with shape [N,3]"
        )
    result = values @ matrix[:3, :3].T + matrix[:3, 3]
    if not np.isfinite(result).all():
        raise ContractValidationError(
            "DAIR-family direct projection produced non-finite coordinates"
        )
    return result


def _project_camera_coordinates(
    points: np.ndarray,
    intrinsic: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    depth = points[:, 2]
    visible = depth > 1.0e-3
    pixels = np.full((len(points), 2), np.nan, dtype=np.float64)
    homogeneous = points[visible] @ intrinsic.T
    pixels[visible] = homogeneous[:, :2] / homogeneous[:, 2:3]
    return pixels, depth


def _near_plane_segment(
    start: np.ndarray,
    end: np.ndarray,
) -> np.ndarray | None:
    minimum_depth = 1.0e-3
    start_front = bool(start[2] > minimum_depth)
    end_front = bool(end[2] > minimum_depth)
    if not start_front and not end_front:
        return None
    if start_front and end_front:
        return np.stack((start, end))
    denominator = float(end[2] - start[2])
    if abs(denominator) <= np.finfo(np.float64).eps:
        return None
    boundary = np.nextafter(minimum_depth, math.inf)
    fraction = (boundary - float(start[2])) / denominator
    intersection = start + fraction * (end - start)
    return (
        np.stack((start, intersection))
        if start_front
        else np.stack((intersection, end))
    )


def _camera_inside_box(
    box: Box3DOverlay,
    matrix: np.ndarray,
) -> bool:
    camera_origin_source = np.linalg.solve(
        matrix[:3, :3], -matrix[:3, 3]
    )
    rotation = quaternion_xyzw_to_rotation(box.quaternion_xyzw)
    local = rotation.T @ (
        camera_origin_source - np.asarray(box.center_xyz, dtype=np.float64)
    )
    half = np.asarray(box.size_lwh, dtype=np.float64) * 0.5
    return bool(np.all(np.abs(local) <= half + 1.0e-6))


def _clipped_image_rectangle(
    bounds_xyxy: Sequence[float],
    image_size: tuple[int, int],
) -> tuple[float, float, float, float] | None:
    xmin, ymin, xmax, ymax = (float(value) for value in bounds_xyxy)
    width, height = image_size
    clipped = (
        max(0.0, min(float(width - 1), xmin)),
        max(0.0, min(float(height - 1), ymin)),
        max(0.0, min(float(width - 1), xmax)),
        max(0.0, min(float(height - 1), ymax)),
    )
    return clipped if clipped[2] > clipped[0] and clipped[3] > clipped[1] else None


def _rectangle_iou(first: Sequence[float], second: Sequence[float]) -> float:
    ax0, ay0, ax1, ay1 = (float(value) for value in first)
    bx0, by0, bx1, by1 = (float(value) for value in second)
    intersection = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(
        0.0, min(ay1, by1) - max(ay0, by0)
    )
    union = (
        max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
        + max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
        - intersection
    )
    return 0.0 if union <= 0.0 else float(intersection / union)


def render_dair_family_direct_diagnostic(
    *,
    image: Image.Image,
    intrinsic: np.ndarray,
    lidar_points: np.ndarray,
    boxes: Sequence[Box3DOverlay],
    native_image_boxes: Sequence[NativeImageBox2D] = (),
    source_frame_id: str,
    projection: DairFamilyDirectProjection,
) -> DairFamilyDiagnosticRender:
    """Render one watermarked, non-training direct-projection diagnostic."""

    if not source_frame_id:
        raise ContractValidationError(
            "DAIR-family diagnostic source frame must be non-empty"
        )
    matrix = np.asarray(projection.lidar_to_optical_camera, dtype=np.float64)
    camera_points = _camera_coordinates(lidar_points, matrix)
    intrinsic_matrix = np.asarray(intrinsic, dtype=np.float64)
    if intrinsic_matrix.shape != (3, 3) or not np.isfinite(intrinsic_matrix).all():
        raise ContractValidationError(
            "DAIR-family diagnostic intrinsic must be finite 3x3"
        )
    pixels, depths = _project_camera_coordinates(camera_points, intrinsic_matrix)
    in_image = (
        (depths > 1.0e-3)
        & np.isfinite(pixels).all(axis=1)
        & (pixels[:, 0] >= 0.0)
        & (pixels[:, 0] < image.width)
        & (pixels[:, 1] >= 0.0)
        & (pixels[:, 1] < image.height)
    )
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    visible_depths = depths[in_image]
    for pixel, depth in zip(pixels[in_image], visible_depths, strict=True):
        ratio = min(1.0, max(0.0, float(depth) / 80.0))
        color = (int(255 * (1.0 - ratio)), 190, int(255 * ratio))
        x, y = float(pixel[0]), float(pixel[1])
        draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=color)

    visible_boxes = 0
    projected_box_rectangles: dict[str, tuple[float, float, float, float]] = {}
    omitted_camera_containing: list[str | None] = []
    for box in boxes:
        if box.frame_id != source_frame_id:
            raise ContractValidationError(
                "DAIR-family direct diagnostic box frame differs from the "
                "published LiDAR calibration frame"
            )
        if _camera_inside_box(box, matrix):
            omitted_camera_containing.append(box.object_id)
            continue
        source_corners = box_corners_3d(
            box.center_xyz, box.size_lwh, box.quaternion_xyzw
        )
        camera_corners = _camera_coordinates(source_corners, matrix)
        segments: list[np.ndarray] = []
        for start_index, end_index in BOX_EDGE_INDICES:
            camera_segment = _near_plane_segment(
                camera_corners[start_index], camera_corners[end_index]
            )
            if camera_segment is None:
                continue
            projected, _depth = _project_camera_coordinates(
                camera_segment, intrinsic_matrix
            )
            clipped = clip_segment_to_viewport(projected, canvas.size)
            if clipped is None:
                continue
            segments.append(clipped)
            draw.line(
                [tuple(float(value) for value in point) for point in clipped],
                fill=(255, 0, 255),
                width=2,
            )
        if segments:
            visible_boxes += 1
            anchor_values = np.concatenate(segments, axis=0)
            anchor = (
                float(np.min(anchor_values[:, 0])),
                float(np.min(anchor_values[:, 1])),
            )
            if box.object_id is not None:
                projected_box_rectangles[box.object_id] = (
                    float(np.min(anchor_values[:, 0])),
                    float(np.min(anchor_values[:, 1])),
                    float(np.max(anchor_values[:, 0])),
                    float(np.max(anchor_values[:, 1])),
                )
            label = box.label if box.object_id is None else f"{box.label} {box.object_id}"
            text_box = draw.textbbox(anchor, label)
            draw.rectangle(text_box, fill=(0, 0, 0))
            draw.text(anchor, label, fill=(255, 0, 255))

    native_2d_visible = 0
    native_2d_iou_rows: list[dict[str, Any]] = []
    for native_box in native_image_boxes:
        clipped = _clipped_image_rectangle(native_box.bounds_xyxy, canvas.size)
        if clipped is None:
            continue
        native_2d_visible += 1
        draw.rectangle(clipped, outline=(0, 255, 0), width=3)
        label = f"2D:{native_box.raw_class}"
        label_anchor = (clipped[0], clipped[1])
        label_bounds = draw.textbbox(label_anchor, label)
        draw.rectangle(label_bounds, fill=(0, 0, 0))
        draw.text(label_anchor, label, fill=(0, 255, 0))
        projected_rectangle = projected_box_rectangles.get(native_box.object_id)
        if projected_rectangle is None:
            continue
        native_2d_iou_rows.append(
            {
                "source_row_index": native_box.source_row_index,
                "object_id": native_box.object_id,
                "raw_class": native_box.raw_class,
                "native_2d_bounds_xyxy": list(native_box.bounds_xyxy),
                "native_2d_clipped_bounds_xyxy": list(clipped),
                "projected_3d_clipped_bounds_xyxy": list(projected_rectangle),
                "iou": _rectangle_iou(clipped, projected_rectangle),
            }
        )

    draw.rectangle((0, 0, canvas.width, 32), fill=(145, 72, 0))
    draw.text(
        (7, 8),
        "DIAGNOSTIC ONLY: published non-SE(3) LiDAR->camera map; excluded from training",
        fill=(255, 255, 255),
    )
    if native_image_boxes:
        draw.rectangle((0, 32, min(canvas.width, 510), 56), fill=(0, 0, 0))
        draw.text(
            (7, 38),
            "GREEN=native image-time 2D | MAGENTA=projected LiDAR-frame 3D",
            fill=(255, 255, 255),
        )
    iou_values = [float(item["iou"]) for item in native_2d_iou_rows]
    evidence = {
        **projection.evidence_payload(),
        "source_frame_id": source_frame_id,
        "intrinsic_policy": "published_cam_K_direct_pinhole_diagnostic",
        "distortion_policy": "not_applied_pixel_domain_unresolved",
        "stats": {
            "lidar_points_submitted": int(len(lidar_points)),
            "lidar_points_in_image": int(in_image.sum()),
            "boxes_submitted": len(boxes),
            "boxes_visible": visible_boxes,
            "boxes_omitted_camera_origin_inside": len(
                omitted_camera_containing
            ),
            "omitted_camera_containing_object_ids": (
                omitted_camera_containing
            ),
            "native_2d_boxes": len(native_image_boxes),
            "native_2d_boxes_visible": native_2d_visible,
            "native_2d_projected_3d_matches": len(native_2d_iou_rows),
            "native_2d_projected_3d_iou_mean": (
                None if not iou_values else float(np.mean(iou_values))
            ),
            "native_2d_projected_3d_iou_median": (
                None if not iou_values else float(np.median(iou_values))
            ),
            "native_2d_projected_3d_iou_min": (
                None if not iou_values else float(np.min(iou_values))
            ),
            "native_2d_projected_3d_iou_max": (
                None if not iou_values else float(np.max(iou_values))
            ),
            "native_2d_projected_3d_iou_rows": native_2d_iou_rows,
            "native_2d_projected_3d_comparison_policy_id": (
                NATIVE_2D_3D_COMPARISON_POLICY_ID
            ),
            "native_2d_projected_3d_comparison_interpretation": (
                NATIVE_2D_3D_COMPARISON_INTERPRETATION
            ),
        },
    }
    return DairFamilyDiagnosticRender(image=canvas, evidence=evidence)


__all__ = [
    "DairFamilyDiagnosticRender",
    "DairFamilyDirectProjection",
    "NATIVE_2D_3D_COMPARISON_INTERPRETATION",
    "NATIVE_2D_3D_COMPARISON_POLICY_ID",
    "POLICY_ID",
    "render_dair_family_direct_diagnostic",
    "resolve_dair_family_direct_projection",
]
