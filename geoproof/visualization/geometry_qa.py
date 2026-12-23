"""Read-only visual QA over frozen production-catalog cooperative samples.

This module is intentionally orchestration-only: production sampling remains in
``geoproof.training.production_catalog`` and geometric drawing primitives remain
in :mod:`geoproof.visualization.projection`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from geoproof.adapters.dair_family import (
    NativeImageBox2D,
    audit_native_annotations_for_observation,
)
from geoproof.contracts.camera_distortion import (
    camera_distortion_from_observation,
)
from geoproof.contracts.native_annotation_stream import (
    NativeAnnotationTemporalBasis,
    NativeAnnotationUse,
    native_annotation_stream_from_observation,
)
from geoproof.contracts.v1_4_1 import SensorModality
from geoproof.exceptions import ContractValidationError, TransformGraphError
from geoproof.geometry.camera_projection import resolve_source_to_camera_optical
from geoproof.visualization.tumtraf_diagnostic import (
    render_tumtraf_direct_p_diagnostic,
)
from geoproof.visualization.dair_family_diagnostic import (
    NATIVE_2D_3D_COMPARISON_INTERPRETATION,
    NATIVE_2D_3D_COMPARISON_POLICY_ID,
    render_dair_family_direct_diagnostic,
    resolve_dair_family_direct_projection,
)
from geoproof.geometry.se3 import (
    apply_transform,
    quaternion_xyzw_to_rotation,
    rotation_to_quaternion_xyzw,
)
from geoproof.geometry.transform_graph import TransformGraph
from geoproof.model_input.ontology import canonical_class_id
from geoproof.model_input.payloads import (
    decode_camera,
    decode_lidar,
    payload_root_key,
    resolve_data_ref,
)
from geoproof.training.production_catalog import (
    PRODUCTION_COMPONENT_BINDINGS,
    PreparedProductionCatalog,
)
from geoproof.visualization.projection import (
    Box3DOverlay,
    camera_origin_box_containment,
    class_color,
    clip_segment_to_viewport,
    project_box_3d,
    project_points_to_image,
    render_bev_overlay,
)


SCHEMA_VERSION = "geoproof.dataset_geometry_qa.v5"
RENDERER_POLICY_ID = "canonical-scene-layered-exhaustive-camera-bev-read-only-v5"
CAMERA_CONTAINING_BOX_OMISSION_REASON = (
    "camera_origin_inside_annotation_cuboid_non_reviewable"
)
PROJECTION_BASIS_REVIEW_DATASETS = frozenset(
    ("V2XSet", "OPV2V", "DAIR-V2X", "V2X-Seq", "TUMTraf-V2X")
)
DAIR_FAMILY_DATASETS = frozenset(("DAIR-V2X", "V2X-Seq"))
_PHYSICAL_PAYLOAD_BINDINGS: dict[
    str, tuple[str, tuple[str, str, str]]
] = {
    "v2xset_multimodal_train": (
        "V2XSet",
        ("V2XSet", "v2xset.opencood.release.v1", "train"),
    ),
    "opv2v_multimodal_train": (
        "OPV2V",
        ("OPV2V", "opv2v.opencood.release.v1", "train"),
    ),
    "v2v4real_lidar_train": (
        "V2V4Real",
        ("V2V4Real", "v2v4real.opencood.lidar_only.observed.v1", "train"),
    ),
    "v2x_real_vc_train": (
        "V2X-Real-Lidar-Cameras",
        ("V2X-Real", "v2xreal.lidar_cameras.release.v1", "train"),
    ),
    "v2x_real_ic_train": (
        "V2X-Real-Lidar-Cameras",
        ("V2X-Real", "v2xreal.lidar_cameras.release.v1", "train"),
    ),
    "v2x_real_v2v_train": (
        "V2X-Real-Lidar-Cameras",
        ("V2X-Real", "v2xreal.lidar_cameras.release.v1", "train"),
    ),
    "v2x_real_i2i_train": (
        "V2X-Real-Lidar-Cameras",
        ("V2X-Real", "v2xreal.lidar_cameras.release.v1", "train"),
    ),
    "dair_c_lidar_train": (
        "DAIR-V2X/DAIR-V2X-C/Full Dataset (train&val)",
        (
            "DAIR-V2X",
            "dair_v2x.c.extracted_product.v1",
            "train&val_acquired_product",
        ),
    ),
    "dair_c_camera_train": (
        "DAIR-V2X/DAIR-V2X-C/Full Dataset (train&val)",
        (
            "DAIR-V2X",
            "dair_v2x.c.extracted_product.v1",
            "train&val_acquired_product",
        ),
    ),
    "dair_c_multimodal_train": (
        "DAIR-V2X/DAIR-V2X-C/Full Dataset (train&val)",
        (
            "DAIR-V2X",
            "dair_v2x.c.extracted_product.v1",
            "train&val_acquired_product",
        ),
    ),
    "dair_i_multimodal_train": (
        "DAIR-V2X/DAIR-V2X-I/Full Dataset (train&val)",
        (
            "DAIR-V2X",
            "dair_v2x.i.extracted_product.v1",
            "train&val_acquired_product",
        ),
    ),
    "dair_v_multimodal_train": (
        "DAIR-V2X/DAIR-V2X-V/Full Dataset (train&val)",
        (
            "DAIR-V2X",
            "dair_v2x.v.extracted_product.v1",
            "train&val_acquired_product",
        ),
    ),
    "spd_multimodal_train": (
        "V2X-Seq/Sequential-Perception-Dataset/Full Dataset (train & val)",
        (
            "V2X-Seq",
            "v2x_seq.spd.extracted_products.v1",
            "trainval_acquired_product",
        ),
    ),
    "tumtraf_multimodal_train": (
        "TUMTraf-V2X",
        (
            "TUMTraf-V2X",
            "tumtraf_v2x.r4.raw_openlabel_with_official_aux.v1",
            "train",
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class GeometryQAConfig:
    max_samples_per_component: int = 4
    max_cameras_per_sample: int = 64
    max_points_per_sample: int = 50_000
    require_all_cameras: bool = False
    include_cross_agent_overlays: bool = False
    bev_bounds: tuple[float, float, float, float] = (-50.0, 80.0, -50.0, 50.0)
    bev_image_size: tuple[int, int] = (900, 900)

    def __post_init__(self) -> None:
        for value, label in (
            (self.max_samples_per_component, "sample bound"),
            (self.max_cameras_per_sample, "camera bound"),
            (self.max_points_per_sample, "point bound"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ContractValidationError(f"Geometry QA {label} must be positive")
        x_min, x_max, y_min, y_max = self.bev_bounds
        if not all(math.isfinite(value) for value in self.bev_bounds):
            raise ContractValidationError("Geometry QA BEV bounds must be finite")
        if x_min >= x_max or y_min >= y_max:
            raise ContractValidationError("Geometry QA BEV bounds are unordered")
        if not isinstance(self.include_cross_agent_overlays, bool):
            raise ContractValidationError(
                "Geometry QA cross-agent overlay policy must be boolean"
            )


def _binding(component_id: str) -> Any:
    matches = [
        item for item in PRODUCTION_COMPONENT_BINDINGS if item.component_id == component_id
    ]
    if len(matches) != 1:
        raise ContractValidationError(f"Unknown production component {component_id!r}")
    return matches[0]


def component_payload_root(
    component_id: str, dataset_root: str | Path, scene: Any
) -> Path:
    """Return the exact extracted payload root used by the production adapter."""

    binding = _binding(component_id)
    root = Path(dataset_root).resolve()
    try:
        relative_root, expected_key = _PHYSICAL_PAYLOAD_BINDINGS[component_id]
    except KeyError as error:
        raise ContractValidationError(
            f"Component {component_id!r} has no physical payload-root mapping"
        ) from error
    selected = (root / relative_root).resolve()
    observed_key = payload_root_key(scene)
    if expected_key[0] != binding.dataset_id:
        raise ContractValidationError(
            f"Frozen payload selector disagrees with binding for {component_id!r}"
        )
    if observed_key != expected_key:
        raise ContractValidationError(
            "Production scene payload selector differs from component binding: "
            f"observed={observed_key!r} expected={expected_key!r}"
        )
    if not selected.is_dir():
        raise ContractValidationError(f"Geometry QA payload root is absent: {selected}")
    return selected


def _safe_name(value: str) -> str:
    # TUMTraf keeps long native timestamp/sensor identities.  Bound the
    # human-readable portion so a sample directory plus camera artifact still
    # fits legacy Windows paths; the digest suffix retains collision resistance.
    prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")[:32] or "sample"
    return f"{prefix}-{hashlib.sha256(value.encode('utf-8')).hexdigest()[:12]}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _file_state(path: Path) -> tuple[int, int, str]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, _sha256(path)


def _bounded_points(points: np.ndarray, limit: int) -> np.ndarray:
    if limit <= 0:
        return points[:0]
    if len(points) <= limit:
        return points
    stride = int(math.ceil(len(points) / limit))
    return points[::stride][:limit]


def _apply_projection_matrix(
    matrix: np.ndarray, points: np.ndarray, *, allow_reflection: bool
) -> np.ndarray:
    """Apply a proper transform or one explicitly declared camera reflection."""

    transform = np.asarray(matrix, dtype=np.float64)
    values = np.asarray(points, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise TransformGraphError("Projection convention matrix is not finite 4x4")
    if values.ndim != 2 or values.shape[1] != 3:
        raise TransformGraphError("Projection points must have shape [N, 3]")
    if not np.allclose(transform[3], (0.0, 0.0, 0.0, 1.0), atol=1e-9):
        raise TransformGraphError("Projection convention has invalid homogeneous row")
    rotation = transform[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6):
        raise TransformGraphError("Projection convention rotation is not orthonormal")
    determinant = float(np.linalg.det(rotation))
    if not np.isclose(determinant, 1.0, atol=1e-6) and not (
        allow_reflection and np.isclose(determinant, -1.0, atol=1e-6)
    ):
        raise TransformGraphError(
            "Projection convention determinant is not +1 or an explicitly allowed -1"
        )
    with np.errstate(over="ignore", invalid="ignore"):
        result = values @ transform[:3, :3].T + transform[:3, 3]
    if not np.isfinite(result).all():
        raise TransformGraphError(
            "Projection convention produced non-finite camera coordinates"
        )
    return result


def _source_to_camera(
    scene: Any, source_frame: str, camera: Any
) -> tuple[np.ndarray, dict[str, Any]]:
    resolved = resolve_source_to_camera_optical(
        scene,
        source_frame,
        camera,
        require_projection_ready=False,
    )
    evidence: dict[str, Any] = {
        "source_frame": source_frame,
        **resolved.evidence_payload(),
    }
    return resolved.source_to_optical, evidence


def _canonical_world_boxes(
    scene: Any,
) -> tuple[tuple[Box3DOverlay, str, str], ...]:
    """Return one canonical world box per dataset object identity.

    Canonical world objects and native per-agent annotation rows represent two
    different supervision layers.  Combining them in one image produces
    apparent duplicate/ghost boxes whenever agents report the same native ID
    with observation-specific geometry.
    """

    result: list[tuple[Box3DOverlay, str, str]] = []
    seen: set[str] = set()
    for item in scene.world_objects:
        object_id = item.dataset_object_id or item.object_uid
        if object_id in seen:
            continue
        seen.add(object_id)
        model_id = canonical_class_id(item.canonical_class)
        label = f"W:{item.raw_class}->{item.canonical_class}#{model_id}"
        result.append(
            (
                Box3DOverlay.from_box3d(
                    item.box3d,
                    label=label,
                    object_id=object_id,
                    color=class_color(item.canonical_class),
                ),
                item.raw_class,
                item.canonical_class,
            )
        )
    return tuple(result)


def _native_agent_boxes(
    scene: Any,
    agent_id: str,
    *,
    cross_agent: bool = False,
) -> tuple[tuple[Box3DOverlay, str, str], ...]:
    """Return a deduplicated native annotation layer for selected agents."""

    result: list[tuple[Box3DOverlay, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for agent in scene.agents:
        selected = (
            agent.agent_id != agent_id
            if cross_agent
            else agent.agent_id == agent_id
        )
        if not selected:
            continue
        for item in agent.local_objects:
            object_id = item.object_id or item.annotation_uid
            identity = (agent.agent_id, object_id)
            if identity in seen:
                continue
            seen.add(identity)
            model_id = canonical_class_id(item.canonical_class)
            prefix = f"X[{agent.agent_id}]" if cross_agent else f"N[{agent_id}]"
            label = f"{prefix}:{item.raw_class}->{item.canonical_class}#{model_id}"
            result.append(
                (
                    Box3DOverlay.from_box3d(
                        item.box3d,
                        label=label,
                        object_id=object_id,
                        color=class_color(item.canonical_class),
                    ),
                    item.raw_class,
                    item.canonical_class,
                )
            )
    return tuple(result)


def _native_rows_as_boxes(
    rows: Sequence[Any],
    *,
    label_prefix: str,
    overlay_color: tuple[int, int, int] | None = None,
) -> tuple[tuple[Box3DOverlay, str, str], ...]:
    result: list[tuple[Box3DOverlay, str, str]] = []
    seen: set[str] = set()
    for item in rows:
        object_id = item.object_id or item.annotation_uid
        if object_id in seen:
            continue
        seen.add(object_id)
        model_id = canonical_class_id(item.canonical_class)
        label = (
            f"{label_prefix}:{item.raw_class}->{item.canonical_class}#{model_id}"
        )
        result.append(
            (
                Box3DOverlay.from_box3d(
                    item.box3d,
                    label=label,
                    object_id=object_id,
                    color=(
                        overlay_color
                        if overlay_color is not None
                        else class_color(item.canonical_class)
                    ),
                ),
                item.raw_class,
                item.canonical_class,
            )
        )
    return tuple(result)


def _camera_native_annotation_layer(
    scene: Any,
    camera: Any,
    *,
    payload_root: Path,
) -> tuple[
    tuple[tuple[Box3DOverlay, str, str], ...],
    tuple[NativeImageBox2D, ...],
    dict[str, Any],
    Path | None,
]:
    """Return the temporally correct native box layer for one camera.

    DAIR-V2X and SPD publish separate image-time and point-cloud-time side
    annotations in the same side-LiDAR coordinate frame.  The camera layer
    must use the former; falling back to ``AgentFrame.local_objects`` would
    project temporally different LiDAR targets onto the image.
    """

    dataset_id = scene.provenance.dataset.dataset_id
    if dataset_id not in DAIR_FAMILY_DATASETS:
        return (
            _native_agent_boxes(scene, camera.agent_id),
            (),
            {
                "availability": "legacy_agent_local_objects",
                "temporal_basis": "scene_native_default",
            },
            None,
        )
    descriptor = native_annotation_stream_from_observation(camera)
    if descriptor.temporal_basis is not NativeAnnotationTemporalBasis.IMAGE_CAPTURE:
        raise ContractValidationError(
            "DAIR-family camera overlay is not bound to image-time annotations"
        )
    if descriptor.intended_use is not NativeAnnotationUse.CAMERA_OVERLAY:
        raise ContractValidationError(
            "DAIR-family camera annotation stream has the wrong intended use"
        )
    if descriptor.coordinate_frame_id not in scene.transform_graph.frames:
        raise ContractValidationError(
            "DAIR-family camera annotation stream references an unknown frame"
        )
    audit = audit_native_annotations_for_observation(
        camera,
        payload_root=payload_root,
        scene_key=scene.scene_uid,
    )
    if audit.total_row_count != descriptor.annotation_row_count:
        raise ContractValidationError(
            "DAIR-family camera annotation audit row count differs"
        )
    image_box_ids = [item.object_id for item in audit.image_boxes]
    if len(image_box_ids) != len(set(image_box_ids)):
        raise ContractValidationError(
            "DAIR-family camera annotation stream has duplicate native 2D identities"
        )
    evidence = {
        "availability": descriptor.ground_truth_state.value,
        "annotation_timestamp_native": descriptor.annotation_timestamp_native,
        "annotation_timestamp_seconds": descriptor.annotation_timestamp_seconds,
        "camera_timestamp_seconds": camera.synchronization.sensor_timestamp,
        "coordinate_frame_id": descriptor.coordinate_frame_id,
        "intended_use": descriptor.intended_use.value,
        "label_data_ref": descriptor.label_data_ref,
        "label_sha256": descriptor.label_sha256,
        "row_count": descriptor.annotation_row_count,
        "accepted_row_count": len(audit.annotations),
        "accepted_native_2d_box_count": len(audit.image_boxes),
        "quarantined_row_count": len(audit.rejected_rows),
        "quarantined_rows": [dict(item) for item in audit.rejected_rows],
        "quarantined_native_2d_box_count": len(audit.rejected_image_boxes),
        "quarantined_native_2d_boxes": [
            dict(item) for item in audit.rejected_image_boxes
        ],
        "native_2d_boxes": [
            item.evidence_payload() for item in audit.image_boxes
        ],
        "quarantined_raw_class_counts": dict(
            sorted(
                Counter(
                    str(item["raw_class"]) for item in audit.rejected_rows
                ).items()
            )
        ),
        "temporal_basis": descriptor.temporal_basis.value,
    }
    return (
        _native_rows_as_boxes(
            audit.annotations,
            label_prefix=f"C[{camera.agent_id}]",
            overlay_color=(255, 0, 255),
        ),
        audit.image_boxes,
        evidence,
        audit.label_path,
    )


def _select_cameras(scene: Any, limit: int) -> tuple[Any, ...]:
    """Select cameras receiver-first and round-robin across available agents."""

    agents = {agent.agent_id: agent for agent in scene.agents}
    ordered_agent_ids = (
        scene.receiver_id,
        *(
            agent.agent_id
            for agent in scene.agents
            if agent.agent_id != scene.receiver_id
        ),
    )
    grouped: dict[str, tuple[Any, ...]] = {}
    for agent_id in ordered_agent_ids:
        agent = agents[agent_id]
        grouped[agent_id] = tuple(
            sorted(
                (
                    sensor
                    for sensor in agent.sensors
                    if sensor.modality is SensorModality.CAMERA
                ),
                key=lambda item: (item.sensor_id, item.observation_id),
            )
        )
    selected: list[Any] = []
    camera_index = 0
    while len(selected) < limit:
        added = False
        for agent_id in ordered_agent_ids:
            cameras = grouped[agent_id]
            if camera_index >= len(cameras):
                continue
            selected.append(cameras[camera_index])
            added = True
            if len(selected) == limit:
                break
        if not added:
            break
        camera_index += 1
    return tuple(selected)


def _clipped_image_rectangle(
    bounds_xyxy: Sequence[float],
    image_size: tuple[int, int],
) -> tuple[float, float, float, float] | None:
    if len(bounds_xyxy) != 4:
        raise ContractValidationError("Native 2D rectangle must contain four values")
    values = tuple(float(value) for value in bounds_xyxy)
    if any(not math.isfinite(value) for value in values):
        raise ContractValidationError("Native 2D rectangle contains NaN or infinity")
    xmin, ymin, xmax, ymax = values
    if xmax <= xmin or ymax <= ymin:
        raise ContractValidationError("Native 2D rectangle has non-positive area")
    width, height = image_size
    clipped = (
        max(0.0, min(float(width - 1), xmin)),
        max(0.0, min(float(height - 1), ymin)),
        max(0.0, min(float(width - 1), xmax)),
        max(0.0, min(float(height - 1), ymax)),
    )
    return clipped if clipped[2] > clipped[0] and clipped[3] > clipped[1] else None


def _rectangle_iou(
    first: Sequence[float],
    second: Sequence[float],
) -> float:
    ax0, ay0, ax1, ay1 = (float(value) for value in first)
    bx0, by0, bx1, by1 = (float(value) for value in second)
    intersection_width = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    intersection_height = max(0.0, min(ay1, by1) - max(ay0, by0))
    intersection = intersection_width * intersection_height
    first_area = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    second_area = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = first_area + second_area - intersection
    return 0.0 if union <= 0.0 else float(intersection / union)


def _draw_camera(
    image: Image.Image,
    *,
    intrinsic: np.ndarray,
    camera_points: Sequence[np.ndarray],
    camera_boxes: Sequence[tuple[Box3DOverlay, np.ndarray, bool]],
    native_image_boxes: Sequence[NativeImageBox2D] = (),
) -> tuple[Image.Image, dict[str, Any]]:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    points = (
        np.concatenate(camera_points, axis=0)
        if camera_points
        else np.empty((0, 3), dtype=np.float64)
    )
    projected = project_points_to_image(points, np.eye(4), intrinsic, canvas.size)
    depths = projected.depth[projected.in_image]
    for pixel, depth in zip(
        projected.pixels[projected.in_image], depths, strict=True
    ):
        ratio = 0.0 if len(depths) == 0 else min(1.0, max(0.0, float(depth) / 80.0))
        color = (int(255 * (1 - ratio)), 200, int(255 * ratio))
        x, y = float(pixel[0]), float(pixel[1])
        draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=color)
    visible_boxes = 0
    projected_box_rectangles: dict[str, tuple[float, float, float, float]] = {}
    raster_omissions: list[dict[str, Any]] = []
    for submitted_box_index, (
        box,
        source_to_camera,
        allow_reflection,
    ) in enumerate(camera_boxes):
        containment = camera_origin_box_containment(
            box,
            source_to_camera,
            source_frame_id=box.frame_id,
            allow_reflection=allow_reflection,
        )
        if containment.contains_camera_origin:
            raster_omissions.append(
                {
                    "submitted_box_index": submitted_box_index,
                    "object_id": box.object_id,
                    "label": box.label,
                    "source_frame_id": box.frame_id,
                    "reason": CAMERA_CONTAINING_BOX_OMISSION_REASON,
                    "camera_origin_source_xyz": list(
                        containment.camera_origin_source_xyz
                    ),
                    "camera_origin_box_local_xyz": list(
                        containment.camera_origin_box_local_xyz
                    ),
                    "box_half_size_lwh": list(containment.box_half_size_lwh),
                    "containment_tolerance": containment.containment_tolerance,
                }
            )
            continue
        projected_box = project_box_3d(
            box,
            source_to_camera,
            intrinsic,
            canvas.size,
            source_frame_id=box.frame_id,
            allow_reflection=allow_reflection,
        )
        drew = False
        visible_segments: list[np.ndarray] = []
        for segment in projected_box.edge_segments:
            clipped = clip_segment_to_viewport(segment, canvas.size)
            if clipped is None:
                continue
            visible_segments.append(clipped)
            draw.line(
                [tuple(float(value) for value in point) for point in clipped],
                fill=box.color or class_color(box.label),
                width=2,
            )
            drew = True
        if drew:
            visible_boxes += 1
            visible = np.concatenate(visible_segments, axis=0)
            anchor = tuple(float(value) for value in np.min(visible, axis=0))
            if box.object_id is not None:
                projected_box_rectangles[box.object_id] = (
                    float(np.min(visible[:, 0])),
                    float(np.min(visible[:, 1])),
                    float(np.max(visible[:, 0])),
                    float(np.max(visible[:, 1])),
                )
            draw.text(
                anchor,
                box.label,
                fill=box.color or class_color(box.label),
                stroke_width=2,
                stroke_fill=(0, 0, 0),
            )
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
    if native_image_boxes:
        legend_y = max(0, canvas.height - 24)
        draw.rectangle((0, legend_y, min(canvas.width, 510), canvas.height), fill=(0, 0, 0))
        draw.text(
            (7, legend_y + 6),
            "GREEN=native image-time 2D | MAGENTA=projected LiDAR-frame 3D",
            fill=(255, 255, 255),
        )
    iou_values = [float(item["iou"]) for item in native_2d_iou_rows]
    return canvas, {
        "lidar_points": int(len(points)),
        "lidar_points_positive_depth": int(projected.in_front.sum()),
        "lidar_points_in_image": int(projected.in_image.sum()),
        "boxes": len(camera_boxes),
        "boxes_reviewable": len(camera_boxes) - len(raster_omissions),
        "boxes_visible": visible_boxes,
        "boxes_omitted_non_reviewable": len(raster_omissions),
        "boxes_omitted_camera_origin_inside": len(raster_omissions),
        "omitted_camera_containing_object_ids": [
            item["object_id"] for item in raster_omissions
        ],
        "box_raster_omission_reason_counts": {
            CAMERA_CONTAINING_BOX_OMISSION_REASON: len(raster_omissions)
        }
        if raster_omissions
        else {},
        "box_raster_omissions": raster_omissions,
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
    }


def _box_in_frame(
    box: Box3DOverlay, source_to_target: np.ndarray, target_frame: str
) -> Box3DOverlay:
    center = apply_transform(source_to_target, np.asarray(box.center_xyz))
    rotation = (
        source_to_target[:3, :3]
        @ quaternion_xyzw_to_rotation(box.quaternion_xyzw)
    )
    return Box3DOverlay(
        center_xyz=tuple(float(value) for value in center),
        size_lwh=box.size_lwh,
        quaternion_xyzw=rotation_to_quaternion_xyzw(rotation),
        label=box.label,
        object_id=box.object_id,
        frame_id=target_frame,
        color=box.color,
    )


def _dair_diagnostic_lidar_payload(
    *,
    component_id: str,
    camera: Any,
    source_frame_id: str,
    decoded_lidars: Sequence[tuple[Any, np.ndarray, str]],
) -> tuple[np.ndarray, str]:
    matching = tuple(
        xyz
        for lidar, xyz, _digest in decoded_lidars
        if lidar.agent_id == camera.agent_id
        and lidar.frame_id == source_frame_id
    )
    if matching:
        return (
            np.concatenate(matching, axis=0),
            "same_agent_lidar_payload_available",
        )
    if component_id == "dair_c_camera_train":
        return (
            np.empty((0, 3), dtype=np.float64),
            "absent_by_camera_only_component_contract",
        )
    raise ContractValidationError(
        "DAIR-family direct camera diagnostic has no same-agent LiDAR payload "
        "in its published calibration frame: "
        f"component_id={component_id!r}, "
        f"camera_observation_id={camera.observation_id!r}, "
        f"source_frame_id={source_frame_id!r}"
    )


def _render_sample(
    *,
    component_id: str,
    sample_uid: str,
    window: Any,
    dataset_root: Path,
    output_root: Path,
    config: GeometryQAConfig,
) -> dict[str, Any]:
    scene = window.scenes[-1]
    if scene is None:
        raise ContractValidationError("Production CooperativeWindow lacks final scene")
    payload_root = component_payload_root(component_id, dataset_root, scene)
    sample_root = output_root / component_id / _safe_name(scene.scene_uid)
    sample_root.mkdir(parents=True, exist_ok=True)
    graph = TransformGraph(scene.transform_graph)
    canonical_boxes = _canonical_world_boxes(scene)
    cameras = _select_cameras(scene, config.max_cameras_per_sample)
    available_camera_count = sum(
        sensor.modality is SensorModality.CAMERA
        for agent in scene.agents
        for sensor in agent.sensors
    )
    if config.require_all_cameras and len(cameras) != available_camera_count:
        raise ContractValidationError(
            f"Geometry QA camera bound selected {len(cameras)} of "
            f"{available_camera_count} available views"
        )
    lidars = sorted(
        (
            sensor
            for agent in scene.agents
            for sensor in agent.sensors
            if sensor.modality is SensorModality.LIDAR
        ),
        key=lambda item: (item.agent_id, item.sensor_id, item.observation_id),
    )
    file_states: dict[Path, tuple[int, int, str]] = {}
    decoded_lidars: list[tuple[Any, np.ndarray, str]] = []
    lidar_count = len(lidars)
    base_quota, extra = (
        divmod(config.max_points_per_sample, lidar_count)
        if lidar_count
        else (0, 0)
    )
    for lidar_index, lidar in enumerate(lidars):
        path = resolve_data_ref(payload_root, lidar.data_ref)
        file_states[path] = _file_state(path)
        decoded = decode_lidar(
            path,
            declared_feature_schema=lidar.descriptor.point_feature_schema,
        )
        xyz = decoded.values[:, decoded.xyz_column_indices]
        xyz = xyz[decoded.point_valid]
        quota = base_quota + int(lidar_index < extra)
        selected = _bounded_points(xyz, quota)
        decoded_lidars.append((lidar, selected, decoded.raw_sha256))

    warnings: list[str] = []
    artifacts: list[dict[str, Any]] = []
    convention_evidence: list[dict[str, Any]] = []
    camera_annotation_evidence: list[dict[str, Any]] = []
    camera_native_layer_counts: dict[str, int] = {}
    dataset_id = scene.provenance.dataset.dataset_id
    training_geometry_blockers: set[str] = set()
    if cameras and dataset_id in PROJECTION_BASIS_REVIEW_DATASETS:
        training_geometry_blockers.add(
            "dataset_specific_live_projection_acceptance_pending"
        )
    for camera_index, camera in enumerate(cameras):
        camera_path = resolve_data_ref(payload_root, camera.data_ref)
        file_states[camera_path] = _file_state(camera_path)
        decoded_camera = decode_camera(camera_path)
        image = Image.fromarray(
            decoded_camera.rgb_chw.permute(1, 2, 0).numpy(), mode="RGB"
        )
        if dataset_id == "TUMTraf-V2X":
            diagnostic = render_tumtraf_direct_p_diagnostic(
                scene=scene,
                camera=camera,
                image=image,
                lidar_points_by_frame={
                    lidar.frame_id: xyz for lidar, xyz, _digest in decoded_lidars
                },
                boxes=tuple(box for box, _raw, _canonical in canonical_boxes),
            )
            relative = Path(
                f"camera-{camera_index:02d}-{_safe_name(camera.sensor_id)}-"
                "tumtraf-r4-diagnostic.png"
            )
            target = sample_root / relative
            diagnostic.image.save(target, format="PNG")
            evidence = dict(diagnostic.evidence)
            artifacts.append(
                {
                    **evidence,
                    "path": target.relative_to(output_root).as_posix(),
                    "sha256": _sha256(target),
                    "camera_agent_id": camera.agent_id,
                    "camera_frame_id": camera.frame_id,
                    "raw_image_sha256": decoded_camera.raw_sha256,
                    "training_geometry_review_required": True,
                }
            )
            training_geometry_blockers.add(
                "tumtraf_r4_camera_projection_unaccepted"
            )
            camera_native_layer_counts[camera.observation_id] = 0
            # TUMTraf R4 publishes point-cloud-time canonical OpenLABEL boxes,
            # not a camera-time annotation stream. Four cameras receive those
            # boxes as inputs to the explicitly unaccepted direct-P diagnostic;
            # east has no accepted/pinned R4 projection and therefore renders
            # no boxes at all. Report the exact per-camera input population
            # instead of the former all-empty placeholder counts.
            diagnostic_boxes = (
                canonical_boxes if evidence["projection_available"] else ()
            )
            if evidence["stats"]["boxes"] != len(diagnostic_boxes) or not (
                0
                <= evidence["stats"]["boxes_visible"]
                <= len(diagnostic_boxes)
            ):
                raise ContractValidationError(
                    "TUMTraf diagnostic box evidence differs from renderer output"
                )
            camera_annotation_evidence.append(
                {
                    "policy_id": "tumtraf-r4-pointcloud-time-diagnostic-v1",
                    "camera_observation_id": camera.observation_id,
                    "disposition": (
                        "pointcloud_time_canonical_boxes_direct_p_diagnostic_only"
                        if evidence["projection_available"]
                        else "projection_unavailable_no_boxes_rendered"
                    ),
                    "annotation_temporal_basis": "pointcloud_reference_time",
                    "camera_time_alignment": "not_camera_time_aligned",
                    "annotation_scope": "canonical_world_boxes",
                    "class_count_basis": (
                        "boxes_submitted_to_direct_p_renderer"
                        if evidence["projection_available"]
                        else "no_projection_no_boxes_submitted"
                    ),
                    "training_eligible": False,
                    "supervision_eligible": False,
                    "submitted_box_count": len(diagnostic_boxes),
                    "visible_box_count": evidence["stats"]["boxes_visible"],
                    "raw_class_counts": dict(
                        sorted(
                            Counter(
                                raw
                                for _box, raw, _canonical in diagnostic_boxes
                            ).items()
                        )
                    ),
                    "canonical_class_counts": dict(
                        sorted(
                            Counter(
                                canonical
                                for _box, _raw, canonical in diagnostic_boxes
                            ).items()
                        )
                    ),
                }
            )
            convention_evidence.append(
                {
                    "camera_observation_id": camera.observation_id,
                    "artifact_kind": evidence["kind"],
                    "projection_available": evidence["projection_available"],
                    "training_eligible": False,
                    "transform_graph_eligible": False,
                    **(
                        {"candidate": evidence["candidate"]}
                        if "candidate" in evidence
                        else {"reason": evidence["reason"]}
                    ),
                }
            )
            warnings.append(
                f"camera {camera.observation_id}: TUMTraf R4 projection is "
                "diagnostic-only and excluded from training acceptance"
            )
            if (
                evidence["projection_available"]
                and evidence["stats"]["lidar_points_in_image"] == 0
            ):
                warnings.append(
                    f"camera {camera.observation_id}: TUMTraf R4 direct-P "
                    "candidate produced zero bounded LiDAR points in image"
                )
            continue
        direct_dair_projection = (
            resolve_dair_family_direct_projection(camera)
            if dataset_id in DAIR_FAMILY_DATASETS
            else None
        )
        camera_points_by_agent: dict[str, list[np.ndarray]] = {}
        for lidar, xyz, _digest in decoded_lidars:
            if (
                direct_dair_projection is not None
                and lidar.agent_id == camera.agent_id
            ):
                # The authenticated raw matrix is handled below by the
                # explicitly diagnostic non-SE(3) renderer. It must not be
                # routed through the physical TransformGraph.
                continue
            try:
                transform, evidence = _source_to_camera(scene, lidar.frame_id, camera)
            except TransformGraphError as error:
                warnings.append(
                    f"camera {camera.observation_id}: no graph-eligible transform "
                    f"from {lidar.observation_id}: {error}"
                )
                continue
            camera_points_by_agent.setdefault(lidar.agent_id, []).append(
                _apply_projection_matrix(
                    transform,
                    xyz,
                    allow_reflection=bool(
                        evidence["projection_allows_reflection"]
                    ),
                )
            )
            convention_evidence.append(evidence)
        same_agent_points = tuple(camera_points_by_agent.get(camera.agent_id, ()))
        all_camera_points = tuple(
            value
            for agent_id in sorted(camera_points_by_agent)
            for value in camera_points_by_agent[agent_id]
        )
        (
            native_camera_boxes,
            native_image_boxes,
            annotation_evidence,
            camera_label_path,
        ) = _camera_native_annotation_layer(
            scene,
            camera,
            payload_root=payload_root,
        )
        if camera_label_path is not None:
            file_states[camera_label_path] = _file_state(camera_label_path)
        camera_native_layer_counts[camera.observation_id] = len(native_camera_boxes)
        annotation_evidence = {
            **annotation_evidence,
            "camera_observation_id": camera.observation_id,
            "raw_class_counts": dict(
                sorted(Counter(raw for _box, raw, _canonical in native_camera_boxes).items())
            ),
            "canonical_class_counts": dict(
                sorted(
                    Counter(
                        canonical for _box, _raw, canonical in native_camera_boxes
                    ).items()
                )
            ),
        }
        quarantined_annotation_count = int(
            annotation_evidence.get("quarantined_row_count", 0)
        )
        quarantined_native_2d_count = int(
            annotation_evidence.get("quarantined_native_2d_box_count", 0)
        )
        if quarantined_annotation_count:
            training_geometry_blockers.add(
                "invalid_native_camera_annotation_rows"
            )
            warnings.append(
                f"camera {camera.observation_id}: quarantined "
                f"{quarantined_annotation_count} authenticated native "
                "annotation row(s) with invalid 3D geometry; exact row evidence "
                "is retained in camera_annotation_streams"
            )
        if quarantined_native_2d_count:
            training_geometry_blockers.add("invalid_native_camera_2d_boxes")
            warnings.append(
                f"camera {camera.observation_id}: quarantined "
                f"{quarantined_native_2d_count} authenticated native 2D "
                "box row(s); exact evidence is retained in "
                "camera_annotation_streams"
            )
        camera_annotation_evidence.append(annotation_evidence)
        distortion = camera_distortion_from_observation(camera)
        nonzero = any(abs(value) > 0.0 for value in distortion.coefficients)
        distortion_evidence: dict[str, Any] = {
            "model": distortion.distortion_model.value,
            "coefficient_names": list(distortion.coefficient_names),
            "coefficients": list(distortion.coefficients),
            "pixel_domain_state": distortion.pixel_domain_state.value,
            "correction_applied_by_adapter": (
                distortion.correction_applied_by_adapter
            ),
            "nonzero_coefficients": nonzero,
            "pinhole_projection_ready": distortion.pinhole_projection_ready,
            "overlay_projection_disposition": (
                "pinhole_projection_accepted"
                if distortion.pinhole_projection_ready
                else "diagnostic_pinhole_only_pixel_domain_unresolved"
            ),
        }
        if not distortion.pinhole_projection_ready:
            training_geometry_blockers.add(
                "camera_pixel_domain_or_distortion_unresolved"
            )
            warnings.append(
                f"camera {camera.observation_id}: native distortion/pixel-domain "
                "evidence is not pinhole-ready; overlay is diagnostic-only "
                "until pixel-domain acceptance"
            )
        if direct_dair_projection is not None:
            source_frame_id = str(annotation_evidence["coordinate_frame_id"])
            (
                diagnostic_lidar_points,
                lidar_payload_disposition,
            ) = _dair_diagnostic_lidar_payload(
                component_id=component_id,
                camera=camera,
                source_frame_id=source_frame_id,
                decoded_lidars=decoded_lidars,
            )
            if lidar_payload_disposition == (
                "absent_by_camera_only_component_contract"
            ):
                warnings.append(
                    f"camera {camera.observation_id}: camera-only DAIR-C "
                    "component has no LiDAR payload; direct diagnostic "
                    "contains authenticated image-time 2D and projected 3D "
                    "boxes without point overlays"
                )
            diagnostic = render_dair_family_direct_diagnostic(
                image=image,
                intrinsic=np.asarray(camera.intrinsic, dtype=np.float64),
                lidar_points=diagnostic_lidar_points,
                boxes=tuple(
                    box for box, _raw, _canonical in native_camera_boxes
                ),
                native_image_boxes=native_image_boxes,
                source_frame_id=source_frame_id,
                projection=direct_dair_projection,
            )
            evidence = dict(diagnostic.evidence)
            evidence["lidar_payload_disposition"] = lidar_payload_disposition
            relative = Path(
                f"camera-{camera_index:02d}-{_safe_name(camera.sensor_id)}-"
                "native_same_agent.png"
            )
            target = sample_root / relative
            diagnostic.image.save(target, format="PNG")
            artifacts.append(
                {
                    **evidence,
                    "kind": "camera_overlay_native_same_agent",
                    "box_layer": "native_same_agent",
                    "lidar_scope": (
                        "same_agent"
                        if lidar_payload_disposition
                        == "same_agent_lidar_payload_available"
                        else "none_camera_only_component"
                    ),
                    "path": target.relative_to(output_root).as_posix(),
                    "sha256": _sha256(target),
                    "camera_observation_id": camera.observation_id,
                    "camera_agent_id": camera.agent_id,
                    "camera_frame_id": camera.frame_id,
                    "intrinsic": camera.intrinsic,
                    "raw_image_sha256": decoded_camera.raw_sha256,
                    "native_annotation_stream": annotation_evidence,
                    "camera_distortion": distortion_evidence,
                    "training_geometry_review_required": True,
                }
            )
            convention_evidence.append(
                {
                    "camera_observation_id": camera.observation_id,
                    **direct_dair_projection.evidence_payload(),
                    "source_frame_id": source_frame_id,
                    "artifact_kind": evidence["kind"],
                    "transform_graph_eligible": False,
                }
            )
            training_geometry_blockers.add(
                "published_non_se3_camera_calibration_diagnostic_only"
            )
            warnings.append(
                f"camera {camera.observation_id}: published non-SE(3) "
                "LiDAR-to-camera matrix rendered as a watermarked diagnostic "
                "and excluded from training"
            )
            if evidence["stats"]["lidar_points_in_image"] == 0:
                warnings.append(
                    f"camera {camera.observation_id}: direct diagnostic "
                    "produced zero bounded LiDAR points in image"
                )
            if evidence["stats"]["boxes_visible"] == 0 and native_camera_boxes:
                warnings.append(
                    f"camera {camera.observation_id}: direct diagnostic "
                    "produced zero visible native camera-time boxes"
                )
            continue
        layer_specs: list[
            tuple[
                str,
                tuple[tuple[Box3DOverlay, str, str], ...],
                tuple[np.ndarray, ...],
                str,
            ]
        ] = [
            (
                "native_same_agent",
                native_camera_boxes,
                same_agent_points,
                "same_agent",
            ),
        ]
        if dataset_id not in DAIR_FAMILY_DATASETS:
            layer_specs.append(
                (
                    "canonical_world",
                    canonical_boxes,
                    same_agent_points,
                    "same_agent",
                )
            )
        else:
            warnings.append(
                f"camera {camera.observation_id}: canonical-world and cross-agent "
                "camera layers omitted because DAIR-family releases publish no "
                "image-time cooperative/fused annotation stream"
            )
        if (
            config.include_cross_agent_overlays
            and dataset_id not in DAIR_FAMILY_DATASETS
        ):
            layer_specs.append(
                (
                    "cross_agent_fused",
                    _native_agent_boxes(
                        scene, camera.agent_id, cross_agent=True
                    ),
                    all_camera_points,
                    "all_agents",
                )
            )
        for layer_id, layer_boxes, layer_points, lidar_scope in layer_specs:
            camera_boxes: list[tuple[Box3DOverlay, np.ndarray, bool]] = []
            for box, _raw_class, _canonical_class in layer_boxes:
                assert box.frame_id is not None
                try:
                    transform, evidence = _source_to_camera(
                        scene, box.frame_id, camera
                    )
                except TransformGraphError:
                    continue
                camera_boxes.append(
                    (
                        box,
                        transform,
                        bool(evidence["projection_allows_reflection"]),
                    )
                )
                convention_evidence.append(evidence)
            rendered, stats = _draw_camera(
                image,
                intrinsic=np.asarray(camera.intrinsic, dtype=np.float64),
                camera_points=layer_points,
                camera_boxes=camera_boxes,
                native_image_boxes=(
                    native_image_boxes if layer_id == "native_same_agent" else ()
                ),
            )
            if layer_id == "native_same_agent" and (
                quarantined_annotation_count or quarantined_native_2d_count
            ):
                banner = ImageDraw.Draw(rendered)
                banner.rectangle(
                    (0, 0, rendered.width, 28),
                    fill=(150, 0, 0),
                )
                banner.text(
                    (7, 7),
                    (
                        "DIAGNOSTIC: "
                        f"{quarantined_annotation_count} invalid 3D row(s), "
                        f"{quarantined_native_2d_count} invalid 2D box(es) "
                        "quarantined"
                    ),
                    fill=(255, 255, 255),
                )
            relative = Path(
                f"camera-{camera_index:02d}-{_safe_name(camera.sensor_id)}-"
                f"{layer_id}.png"
            )
            target = sample_root / relative
            rendered.save(target, format="PNG")
            artifacts.append(
                {
                    "kind": f"camera_overlay_{layer_id}",
                    "box_layer": layer_id,
                    "lidar_scope": lidar_scope,
                    "path": target.relative_to(output_root).as_posix(),
                    "sha256": _sha256(target),
                    "camera_observation_id": camera.observation_id,
                    "camera_agent_id": camera.agent_id,
                    "camera_frame_id": camera.frame_id,
                    "intrinsic": camera.intrinsic,
                    "raw_image_sha256": decoded_camera.raw_sha256,
                    "native_annotation_stream": annotation_evidence,
                    "camera_distortion": distortion_evidence,
                    "stats": stats,
                    "training_geometry_review_required": (
                        not distortion.pinhole_projection_ready
                        or dataset_id in PROJECTION_BASIS_REVIEW_DATASETS
                    ),
                }
            )
            if stats["boxes_omitted_camera_origin_inside"]:
                omitted_ids = ", ".join(
                    "<missing-object-id>" if value is None else str(value)
                    for value in stats["omitted_camera_containing_object_ids"]
                )
                warnings.append(
                    f"camera {camera.observation_id} layer {layer_id}: omitted "
                    f"{stats['boxes_omitted_camera_origin_inside']} non-reviewable "
                    "camera-containing annotation cuboid(s) from raster overlay; "
                    f"object IDs: {omitted_ids}"
                )
            if stats["lidar_points_in_image"] == 0:
                warnings.append(
                    f"camera {camera.observation_id} layer {layer_id}: zero "
                    "bounded LiDAR points in image"
                )

    receiver = next(agent for agent in scene.agents if agent.agent_id == scene.receiver_id)
    reference_frame = receiver.pose_frame_id
    bev_points: list[np.ndarray] = []
    for lidar, xyz, _digest in decoded_lidars:
        try:
            transform = graph.resolve(lidar.frame_id, reference_frame).matrix
        except TransformGraphError as error:
            warnings.append(f"BEV omitted lidar {lidar.observation_id}: {error}")
            continue
        bev_points.append(apply_transform(transform, xyz))
    bev_boxes: list[Box3DOverlay] = []
    for box, _raw_class, _canonical_class in canonical_boxes:
        assert box.frame_id is not None
        try:
            transform = graph.resolve(box.frame_id, reference_frame).matrix
            bev_boxes.append(_box_in_frame(box, transform, reference_frame))
        except TransformGraphError as error:
            warnings.append(f"BEV omitted box {box.object_id or box.label}: {error}")
    joined_bev = (
        np.concatenate(bev_points, axis=0)
        if bev_points
        else np.empty((0, 3), dtype=np.float64)
    )
    bev = render_bev_overlay(
        lidar_points_source=joined_bev,
        boxes=bev_boxes,
        bounds=config.bev_bounds,
        image_size=config.bev_image_size,
        source_frame_id=reference_frame,
    )
    bev_path = sample_root / "bev.png"
    bev.save(bev_path, format="PNG")
    artifacts.append(
        {
            "kind": "bev_overlay_canonical_world",
            "box_layer": "canonical_world",
            "path": bev_path.relative_to(output_root).as_posix(),
            "sha256": _sha256(bev_path),
            "reference_frame": reference_frame,
            "lidar_points": int(len(joined_bev)),
            "boxes": len(bev_boxes),
        }
    )

    final_file_states = {path: _file_state(path) for path in file_states}
    changed = [
        str(path)
        for path, state in file_states.items()
        if final_file_states[path] != state
    ]
    if changed:
        raise ContractValidationError(f"Geometry QA mutated raw inputs: {changed}")
    class_counts = Counter(
        canonical for _box, _raw, canonical in canonical_boxes
    )
    raw_class_counts = Counter(
        raw for _box, raw, _canonical in canonical_boxes
    )
    training_geometry_review_required = bool(cameras) and bool(
        training_geometry_blockers
    )
    if training_geometry_review_required:
        warnings.append(
            f"{dataset_id} camera geometry is blocked pending dataset-specific "
            "basis, pixel-domain/distortion, label-timing, and live-overlay "
            "acceptance"
        )
    return {
        "component_id": component_id,
        "sample_uid": sample_uid,
        "scene_uid": scene.scene_uid,
        "sequence_uid": scene.sequence_uid,
        "split": scene.split,
        "payload_root_key": list(payload_root_key(scene)),
        "payload_root": str(payload_root),
        "camera_count_available": available_camera_count,
        "camera_count_rendered": len(cameras),
        "camera_agents_rendered": [camera.agent_id for camera in cameras],
        "lidar_count_available": len(lidars),
        "box_layer_counts": {
            "canonical_world": len(canonical_boxes),
            "native_same_agent_by_camera": dict(
                sorted(camera_native_layer_counts.items())
            ),
        },
        "camera_annotation_streams": camera_annotation_evidence,
        "class_counts": dict(sorted(class_counts.items())),
        "raw_class_counts": dict(sorted(raw_class_counts.items())),
        "model_class_ids": {
            label: canonical_class_id(label) for label in sorted(class_counts)
        },
        "artifacts": artifacts,
        "projection_conventions": [
            json.loads(value)
            for value in sorted(
                {
                    json.dumps(item, sort_keys=True, separators=(",", ":"))
                    for item in convention_evidence
                }
            )
        ],
        "raw_inputs": [
            {
                "path": path.relative_to(payload_root).as_posix(),
                "size_bytes": before[0],
                "mtime_ns": before[1],
                "sha256_before": before[2],
                "sha256_after": final_file_states[path][2],
                "unchanged": before == final_file_states[path],
            }
            for path, before in sorted(
                file_states.items(), key=lambda item: item[0].as_posix()
            )
        ],
        "training_geometry_review_required": training_geometry_review_required,
        "training_geometry_blockers": sorted(training_geometry_blockers),
        "warnings": sorted(set(warnings)),
        "raw_input_mutation": False,
        "disposition": (
            "camera_unavailable"
            if not cameras
            else (
                "rendered_with_training_geometry_blocker"
                if training_geometry_review_required
                else "rendered"
            )
        ),
    }


def render_prepared_catalogs(
    catalogs: Sequence[PreparedProductionCatalog],
    *,
    dataset_root: str | Path,
    output_root: str | Path,
    config: GeometryQAConfig = GeometryQAConfig(),
    revision: str | None = None,
    implementation_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Render bounded deterministic samples and write report sidecars."""

    root = Path(dataset_root).resolve()
    output = Path(output_root).resolve()
    try:
        output.relative_to(root)
    except ValueError:
        pass
    else:
        raise ContractValidationError("Geometry QA output must be outside dataset root")
    output.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    for catalog in sorted(catalogs, key=lambda item: item.component_id):
        for ref in catalog.local_refs[: config.max_samples_per_component]:
            window = catalog.local_rows[ref.sample_uid]
            if not hasattr(window, "scenes"):
                raise ContractValidationError(
                    f"Geometry QA component is not cooperative: {catalog.component_id}"
                )
            samples.append(
                _render_sample(
                    component_id=catalog.component_id,
                    sample_uid=ref.sample_uid,
                    window=window,
                    dataset_root=root,
                    output_root=output,
                    config=config,
                )
            )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "renderer_policy_id": RENDERER_POLICY_ID,
        "revision": revision,
        "implementation_evidence": dict(implementation_evidence or {}),
        "configuration": asdict(config),
        "component_ids": sorted(catalog.component_id for catalog in catalogs),
        "samples": samples,
        "raw_dataset_mutation": False,
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_html(output, manifest)
    _write_review_csv(output, manifest)
    manifest["manifest_sha256"] = _sha256(manifest_path)
    return manifest


def _write_html(output: Path, manifest: Mapping[str, Any]) -> None:
    rows: list[str] = []
    for sample in manifest["samples"]:
        images = "".join(
            f'<figure><img loading="lazy" src="{html.escape(item["path"])}">'
            f'<figcaption>{html.escape(item["kind"])}</figcaption></figure>'
            for item in sample["artifacts"]
        )
        warnings = "".join(
            f"<li>{html.escape(value)}</li>" for value in sample["warnings"]
        )
        rows.append(
            f"<section><h2>{html.escape(sample['component_id'])}: "
            f"{html.escape(sample['scene_uid'])}</h2><div class=grid>{images}</div>"
            f"<ul>{warnings}</ul></section>"
        )
    document = """<!doctype html><meta charset=utf-8><title>GeoProof geometry QA</title>
<style>body{font-family:system-ui;margin:20px;background:#15181d;color:#eee}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px}figure{margin:0;background:#222;padding:8px}img{width:100%;height:auto}figcaption{font-size:.9rem}</style>
<h1>GeoProof dataset geometry QA</h1>""" + "".join(rows)
    (output / "index.html").write_text(document + "\n", encoding="utf-8")


def _write_review_csv(output: Path, manifest: Mapping[str, Any]) -> None:
    with (output / "review.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("component_id", "scene_uid", "artifact", "review_status", "issue", "notes")
        )
        for sample in manifest["samples"]:
            for artifact in sample["artifacts"]:
                writer.writerow(
                    (
                        sample["component_id"],
                        sample["scene_uid"],
                        artifact["path"],
                        "UNREVIEWED",
                        "",
                        "",
                    )
                )


__all__ = [
    "CAMERA_CONTAINING_BOX_OMISSION_REASON",
    "GeometryQAConfig",
    "PROJECTION_BASIS_REVIEW_DATASETS",
    "RENDERER_POLICY_ID",
    "SCHEMA_VERSION",
    "component_payload_root",
    "render_prepared_catalogs",
]
