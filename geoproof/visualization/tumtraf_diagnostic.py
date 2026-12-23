"""TUMTraf R4 direct-P visual diagnostics.

The official pinned CoopDet3D converter publishes four 3x4 LiDAR-to-image
matrices but omits the east camera, does not resolve the released JPEG pixel
domain, and carries inconsistent companion intrinsics for several views.  This
module therefore renders those matrices *directly* for read-only human QA.  It
never decomposes them into a camera transform, never adds a TransformGraph
edge, and never makes a training-readiness claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from geoproof.adapters.tumtraf_v2x import (
    CAMERAS,
    ProjectionDescriptor,
    tumtraf_r4_diagnostic_projection,
)
from geoproof.contracts.camera_distortion import (
    CameraPixelDomainState,
    camera_distortion_from_observation,
)
from geoproof.contracts.camera_geometry import camera_geometry_from_observation
from geoproof.exceptions import ContractValidationError, TransformGraphError
from geoproof.geometry.se3 import (
    apply_transform,
    quaternion_xyzw_to_rotation,
    rotation_to_quaternion_xyzw,
)
from geoproof.geometry.transform_graph import TransformGraph
from geoproof.visualization.projection import (
    BOX_EDGE_INDICES,
    Box3DOverlay,
    PointProjection,
    box_corners_3d,
    clip_segment_to_viewport,
)


TUMTRAF_DIAGNOSTIC_ARTIFACT_KIND = "tumtraf_r4_direct_p_diagnostic_unaccepted"
TUMTRAF_UNAVAILABLE_ARTIFACT_KIND = "tumtraf_r4_projection_unavailable"
_MINIMUM_DEPTH = 1.0e-6


@dataclass(frozen=True, slots=True)
class TUMTrafDiagnosticRender:
    image: Image.Image
    evidence: Mapping[str, Any]


def project_tumtraf_direct_p(
    points_source: np.ndarray,
    descriptor: ProjectionDescriptor,
    *,
    image_size: tuple[int, int],
    minimum_depth: float = _MINIMUM_DEPTH,
) -> PointProjection:
    """Apply one unaccepted pinned P directly to finite source-frame points."""

    if descriptor.training_eligible or descriptor.transform_graph_eligible:
        raise ContractValidationError(
            "TUMTraf direct-P diagnostic cannot accept a training/graph-eligible matrix"
        )
    if descriptor.pixel_domain_state != CameraPixelDomainState.UNKNOWN.value:
        raise ContractValidationError(
            "TUMTraf direct-P diagnostic requires unresolved pixel-domain evidence"
        )
    points = np.asarray(points_source, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ContractValidationError(
            "TUMTraf direct-P source points must be finite with shape [N,3]"
        )
    if len(image_size) != 2:
        raise ContractValidationError(
            "TUMTraf direct-P image size must contain width and height"
        )
    width, height = image_size
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, (int, np.integer))
        or not isinstance(height, (int, np.integer))
        or width <= 0
        or height <= 0
    ):
        raise ContractValidationError(
            "TUMTraf direct-P image size must contain positive integers"
        )
    if not np.isfinite(minimum_depth) or minimum_depth <= 0.0:
        raise ContractValidationError(
            "TUMTraf direct-P minimum depth must be finite and positive"
        )
    projection = np.asarray(descriptor.matrix_3x4, dtype=np.float64)
    homogeneous_source = np.column_stack((points, np.ones(len(points))))
    with np.errstate(over="ignore", invalid="ignore"):
        homogeneous_image = homogeneous_source @ projection.T
    if not np.isfinite(homogeneous_image).all():
        raise ContractValidationError(
            "TUMTraf direct-P projection produced a non-finite homogeneous value"
        )
    depth = homogeneous_image[:, 2]
    in_front = depth > minimum_depth
    pixels = np.full((len(points), 2), np.nan, dtype=np.float64)
    pixels[in_front] = (
        homogeneous_image[in_front, :2] / homogeneous_image[in_front, 2:3]
    )
    finite_pixels = np.isfinite(pixels).all(axis=1)
    in_image = (
        in_front
        & finite_pixels
        & (pixels[:, 0] >= 0.0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0.0)
        & (pixels[:, 1] < height)
    )
    return PointProjection(
        pixels=pixels,
        depth=depth,
        in_front=in_front,
        in_image=in_image,
    )


def _box_in_source_frame(
    box: Box3DOverlay,
    *,
    source_frame: str,
    graph: TransformGraph,
) -> Box3DOverlay:
    if box.frame_id is None:
        raise ContractValidationError(
            "TUMTraf direct-P box is missing its source-frame identity"
        )
    if box.frame_id == source_frame:
        return box
    try:
        transform = graph.resolve(box.frame_id, source_frame).matrix
    except TransformGraphError as error:
        raise ContractValidationError(
            f"TUMTraf direct-P cannot map box {box.object_id or box.label!r} "
            f"from {box.frame_id!r} to {source_frame!r}"
        ) from error
    center = apply_transform(transform, np.asarray(box.center_xyz, dtype=np.float64))
    rotation = (
        transform[:3, :3]
        @ quaternion_xyzw_to_rotation(box.quaternion_xyzw)
    )
    return Box3DOverlay(
        center_xyz=tuple(float(value) for value in center),
        size_lwh=box.size_lwh,
        quaternion_xyzw=rotation_to_quaternion_xyzw(rotation),
        label=box.label,
        object_id=box.object_id,
        frame_id=source_frame,
        color=box.color,
    )


def _edge_segment(
    first: np.ndarray,
    second: np.ndarray,
    descriptor: ProjectionDescriptor,
    *,
    image_size: tuple[int, int],
) -> np.ndarray | None:
    endpoints = np.stack((first, second))
    projected = project_tumtraf_direct_p(
        endpoints,
        descriptor,
        image_size=image_size,
    )
    depths = projected.depth.copy()
    if bool((depths <= _MINIMUM_DEPTH).all()):
        return None
    if bool((depths <= _MINIMUM_DEPTH).any()):
        behind = int(np.argmin(depths))
        ahead = 1 - behind
        denominator = depths[ahead] - depths[behind]
        if denominator <= 0.0:
            return None
        fraction = (_MINIMUM_DEPTH - depths[behind]) / denominator
        endpoints[behind] = endpoints[behind] + fraction * (
            endpoints[ahead] - endpoints[behind]
        )
        projected = project_tumtraf_direct_p(
            endpoints,
            descriptor,
            image_size=image_size,
            minimum_depth=_MINIMUM_DEPTH * 0.5,
        )
    if not np.isfinite(projected.pixels).all():
        return None
    return clip_segment_to_viewport(projected.pixels, image_size)


def _candidate_evidence(descriptor: ProjectionDescriptor) -> dict[str, Any]:
    source = descriptor.provenance
    return {
        "projection_id": descriptor.projection_id,
        "source_frame": descriptor.source_frame,
        "target_image_frame": descriptor.target_image_frame,
        "matrix_3x4": descriptor.matrix_3x4,
        "acceptance_state": descriptor.acceptance_state,
        "pixel_domain_state": descriptor.pixel_domain_state,
        "training_eligible": descriptor.training_eligible,
        "transform_graph_eligible": descriptor.transform_graph_eligible,
        "provenance": {
            "source_id": source.source_id,
            "uri": source.uri,
            "revision": source.revision,
            "sha256": source.sha256,
            "note": source.note,
        },
    }


def _map_segments_in_source_frame(
    scene: Any,
    *,
    source_frame: str,
    graph: TransformGraph,
    maximum_segments: int,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    context = scene.map_data
    if context is None:
        return ()
    if (
        isinstance(maximum_segments, bool)
        or not isinstance(maximum_segments, (int, np.integer))
        or maximum_segments <= 0
    ):
        raise ContractValidationError(
            "TUMTraf diagnostic map-segment bound must be positive"
        )
    try:
        transform = graph.resolve(
            context.coordinate_frame_id, source_frame
        ).matrix
    except TransformGraphError as error:
        raise ContractValidationError(
            "TUMTraf direct-P cannot map the official HD map into the candidate source frame"
        ) from error
    segments: list[tuple[np.ndarray, np.ndarray]] = []
    features = (
        *context.lanes,
        *context.lane_boundaries,
        *context.crosswalks,
    )
    for feature in features:
        geometry = np.asarray(feature.geometry_xyz, dtype=np.float64)
        if geometry.ndim != 2 or geometry.shape[1] != 3 or not np.isfinite(
            geometry
        ).all():
            raise ContractValidationError(
                f"TUMTraf map feature {feature.feature_id!r} is malformed"
            )
        source = apply_transform(transform, geometry)
        segments.extend(zip(source[:-1], source[1:]))
    if len(segments) <= maximum_segments:
        return tuple(segments)
    stride = int(np.ceil(len(segments) / maximum_segments))
    return tuple(segments[::stride][:maximum_segments])


def _banner(canvas: Image.Image, text: str, *, unavailable: bool) -> None:
    draw = ImageDraw.Draw(canvas)
    color = (160, 0, 0) if unavailable else (150, 82, 0)
    draw.rectangle((0, 0, canvas.width - 1, 31), fill=color)
    draw.text((8, 9), text, fill=(255, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0))


def render_tumtraf_direct_p_diagnostic(
    *,
    scene: Any,
    camera: Any,
    image: Image.Image,
    lidar_points_by_frame: Mapping[str, np.ndarray],
    boxes: Sequence[Box3DOverlay],
    maximum_map_segments: int = 20_000,
) -> TUMTrafDiagnosticRender:
    """Render one five-view R4 panel without accepting camera calibration.

    Four views use their exact pinned direct-P matrix.  East always emits an
    explicit projection-unavailable panel.  Canonical boxes may start in the
    infrastructure frame; only accepted LiDAR-to-LiDAR graph edges are used to
    move them into the direct-P source frame.
    """

    if scene.provenance.dataset.dataset_id != "TUMTraf-V2X":
        raise ContractValidationError(
            "TUMTraf direct-P renderer received another dataset"
        )
    if camera.sensor_id not in CAMERAS:
        raise ContractValidationError(
            f"TUMTraf direct-P renderer received unknown camera {camera.sensor_id!r}"
        )
    if image.mode != "RGB":
        canvas = image.convert("RGB")
    else:
        canvas = image.copy()
    distortion = camera_distortion_from_observation(camera)
    if (
        distortion.pixel_domain_state is not CameraPixelDomainState.UNKNOWN
        or distortion.pinhole_projection_ready
        or distortion.correction_applied_by_adapter
    ):
        raise ContractValidationError(
            "TUMTraf diagnostic expected unresolved, uncorrected camera pixels"
        )
    descriptor = tumtraf_r4_diagnostic_projection(camera.sensor_id)
    if descriptor is None:
        _banner(
            canvas,
            "TUMTraf R4 DIAGNOSTIC — EAST PROJECTION UNAVAILABLE",
            unavailable=True,
        )
        return TUMTrafDiagnosticRender(
            image=canvas,
            evidence={
                "kind": TUMTRAF_UNAVAILABLE_ARTIFACT_KIND,
                "camera_observation_id": camera.observation_id,
                "camera_sensor_id": camera.sensor_id,
                "projection_available": False,
                "reason": (
                    "pinned CoopDet3D R4 converter omits east; legacy/dev-kit "
                    "hard-coded matrices are not accepted as R4 calibration"
                ),
                "pixel_domain_state": distortion.pixel_domain_state.value,
                "training_eligible": False,
                "transform_graph_eligible": False,
                "stats": {
                    "lidar_points": 0,
                    "lidar_points_positive_depth": 0,
                    "lidar_points_in_image": 0,
                    "boxes": 0,
                    "boxes_visible": 0,
                    "map_segments": 0,
                    "map_segments_visible": 0,
                },
            },
        )

    matching_sources = tuple(
        source
        for source in camera.provenance
        if source.source_id == descriptor.provenance.source_id
    )
    if matching_sources != (descriptor.provenance,):
        raise ContractValidationError(
            "TUMTraf camera does not carry the exact pinned direct-P provenance"
        )
    geometry = camera_geometry_from_observation(camera)
    if (
        geometry.upstream_reference != descriptor.provenance
        or geometry.optical_to_sensor_basis
        != ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ):
        raise ContractValidationError(
            "TUMTraf direct-P optical-basis evidence differs from the pinned candidate"
        )
    try:
        points = np.asarray(
            lidar_points_by_frame[descriptor.source_frame], dtype=np.float64
        )
    except KeyError as error:
        raise ContractValidationError(
            f"TUMTraf direct-P source cloud {descriptor.source_frame!r} is absent"
        ) from error
    point_projection = project_tumtraf_direct_p(
        points,
        descriptor,
        image_size=canvas.size,
    )
    draw = ImageDraw.Draw(canvas)
    visible_pixels = point_projection.pixels[point_projection.in_image]
    visible_depth = point_projection.depth[point_projection.in_image]
    if len(visible_pixels):
        lower = float(np.min(visible_depth))
        span = max(float(np.max(visible_depth)) - lower, 1.0e-12)
        bins = np.clip(((visible_depth - lower) / span * 15.0).astype(int), 0, 15)
        for bin_index in range(16):
            selected = visible_pixels[bins == bin_index]
            if not len(selected):
                continue
            color = (
                int(255 * (1.0 - bin_index / 15.0)),
                int(255 * (bin_index / 15.0)),
                64,
            )
            draw.point(
                [tuple(int(round(value)) for value in pixel) for pixel in selected],
                fill=color,
            )

    graph = TransformGraph(scene.transform_graph)
    map_segments = _map_segments_in_source_frame(
        scene,
        source_frame=descriptor.source_frame,
        graph=graph,
        maximum_segments=maximum_map_segments,
    )
    visible_map_segments = 0
    for first, second in map_segments:
        segment = _edge_segment(
            first,
            second,
            descriptor,
            image_size=canvas.size,
        )
        if segment is not None:
            visible_map_segments += 1
            draw.line(
                [tuple(point) for point in segment],
                fill=(0, 220, 255),
                width=1,
            )
    visible_boxes = 0
    for original in boxes:
        box = _box_in_source_frame(
            original,
            source_frame=descriptor.source_frame,
            graph=graph,
        )
        corners = box_corners_3d(
            box.center_xyz,
            box.size_lwh,
            box.quaternion_xyzw,
        )
        segments: list[np.ndarray] = []
        for first, second in BOX_EDGE_INDICES:
            segment = _edge_segment(
                corners[first],
                corners[second],
                descriptor,
                image_size=canvas.size,
            )
            if segment is not None:
                segments.append(segment)
                draw.line(
                    [tuple(point) for point in segment],
                    fill=box.color or (255, 64, 64),
                    width=2,
                )
        if segments:
            visible_boxes += 1
            anchor = min(
                (point for segment in segments for point in segment),
                key=lambda point: (float(point[1]), float(point[0])),
            )
            identity = "" if box.object_id is None else f" @{box.object_id[:12]}"
            draw.text(
                (float(anchor[0]), float(anchor[1])),
                f"{box.label}{identity}",
                fill=box.color or (255, 64, 64),
                stroke_width=2,
                stroke_fill=(0, 0, 0),
            )
    _banner(
        canvas,
        "TUMTraf R4 DIRECT-P DIAGNOSTIC ONLY — UNACCEPTED PIXEL DOMAIN",
        unavailable=False,
    )
    return TUMTrafDiagnosticRender(
        image=canvas,
        evidence={
            "kind": TUMTRAF_DIAGNOSTIC_ARTIFACT_KIND,
            "camera_observation_id": camera.observation_id,
            "camera_sensor_id": camera.sensor_id,
            "projection_available": True,
            "projection_application": "direct_homogeneous_3x4_no_graph_camera_edge",
            "candidate": _candidate_evidence(descriptor),
            "pixel_domain_state": distortion.pixel_domain_state.value,
            "training_eligible": False,
            "transform_graph_eligible": False,
            "human_review_required": True,
            "stats": {
                "lidar_points": int(len(points)),
                "lidar_points_positive_depth": int(point_projection.in_front.sum()),
                "lidar_points_in_image": int(point_projection.in_image.sum()),
                "boxes": len(boxes),
                "boxes_visible": visible_boxes,
                "map_segments": len(map_segments),
                "map_segments_visible": visible_map_segments,
            },
        },
    )


__all__ = [
    "TUMTRAF_DIAGNOSTIC_ARTIFACT_KIND",
    "TUMTRAF_UNAVAILABLE_ARTIFACT_KIND",
    "TUMTrafDiagnosticRender",
    "project_tumtraf_direct_p",
    "render_tumtraf_direct_p_diagnostic",
]
