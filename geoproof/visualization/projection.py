"""Fail-closed camera and bird's-eye-view overlays for dataset QA.

The helpers in this module deliberately accept canonical geometry rather than
dataset-specific annotation rows.  A box is represented as center ``xyz``,
dimensions ``length, width, height`` along its local ``x, y, z`` axes, and an
``xyzw`` quaternion.  Transforms use GeoProof's column-vector
``source -> target`` convention.

Only NumPy and Pillow are required.  The module is suitable for deterministic
offline QA reports and is not part of the training forward path.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geoproof.exceptions import ContractValidationError, TransformGraphError
from geoproof.geometry.se3 import (
    quaternion_xyzw_to_rotation,
    rotation_to_quaternion_xyzw,
    rpy_to_rotation,
)

if TYPE_CHECKING:
    from geoproof.contracts.v1_4_1 import Box3D


Color = tuple[int, int, int]
ImageSize = tuple[int, int]
BevBounds = tuple[float, float, float, float]

# Corners 0..3 are the local -Z face, 4..7 the local +Z face.  Within each
# face the winding is (-X,-Y), (+X,-Y), (+X,+Y), (-X,+Y).
BOX_EDGE_INDICES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)

_CORNER_SIGNS = np.asarray(
    (
        (-1.0, -1.0, -1.0),
        (+1.0, -1.0, -1.0),
        (+1.0, +1.0, -1.0),
        (-1.0, +1.0, -1.0),
        (-1.0, -1.0, +1.0),
        (+1.0, -1.0, +1.0),
        (+1.0, +1.0, +1.0),
        (-1.0, +1.0, +1.0),
    ),
    dtype=np.float64,
)

_CLASS_PALETTE: tuple[Color, ...] = (
    (230, 57, 70),
    (29, 150, 255),
    (54, 190, 108),
    (255, 171, 38),
    (160, 92, 230),
    (0, 190, 190),
    (235, 91, 176),
    (196, 196, 52),
)


def _finite_vector(values: Iterable[float], size: int, label: str) -> np.ndarray:
    result = np.asarray(tuple(values), dtype=np.float64)
    if result.shape != (size,):
        raise ContractValidationError(f"{label} must have shape [{size}]")
    if not np.isfinite(result).all():
        raise ContractValidationError(f"{label} contains NaN or infinity")
    return result


def _finite_points(points_xyz: np.ndarray, label: str) -> np.ndarray:
    result = np.asarray(points_xyz, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 3:
        raise ContractValidationError(f"{label} must have shape [N, 3]")
    if not np.isfinite(result).all():
        raise ContractValidationError(f"{label} contains NaN or infinity")
    return result


def _checked_intrinsic(intrinsic: np.ndarray) -> np.ndarray:
    matrix = np.asarray(intrinsic, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise TransformGraphError("Camera intrinsic must have shape [3, 3]")
    if not np.isfinite(matrix).all():
        raise TransformGraphError("Camera intrinsic contains NaN or infinity")
    if matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0:
        raise TransformGraphError("Camera focal lengths must be positive")
    if not np.allclose(matrix[2], (0.0, 0.0, 1.0), rtol=0.0, atol=1.0e-9):
        raise TransformGraphError("Camera intrinsic has a non-canonical last row")
    return matrix


def _checked_projection_transform(
    source_to_camera: np.ndarray, *, allow_reflection: bool
) -> np.ndarray:
    """Validate a physical transform or an explicitly declared camera reflection.

    Most datasets expose a proper SE(3) source-to-camera transform.  A small
    number of upstream camera conventions (notably V2X-Real's pinned
    UE4-to-OpenCV conversion) add a documented handedness reflection.  Such a
    matrix is valid for point projection but must never be mistaken for a
    TransformGraph SE(3) edge, so accepting it requires an explicit flag.
    """

    matrix = np.asarray(source_to_camera, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise TransformGraphError(
            f"Expected a 4x4 projection transform, got {matrix.shape}"
        )
    if not np.isfinite(matrix).all():
        raise TransformGraphError("Projection transform contains NaN or infinity")
    if not np.allclose(
        matrix[3], (0.0, 0.0, 0.0, 1.0), rtol=0.0, atol=1.0e-9
    ):
        raise TransformGraphError(
            "Projection transform has an invalid homogeneous last row"
        )
    rotation = matrix[:3, :3]
    if not np.allclose(
        rotation @ rotation.T, np.eye(3), rtol=0.0, atol=1.0e-6
    ):
        raise TransformGraphError("Projection transform rotation is not orthonormal")
    determinant = float(np.linalg.det(rotation))
    if np.isclose(determinant, 1.0, rtol=0.0, atol=1.0e-6):
        return matrix
    if allow_reflection and np.isclose(
        determinant, -1.0, rtol=0.0, atol=1.0e-6
    ):
        return matrix
    qualifier = " +1 or explicitly allowed -1" if allow_reflection else " +1"
    raise TransformGraphError(
        f"Projection transform rotation determinant is not{qualifier}"
    )


def _apply_projection_transform(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        result = points @ transform[:3, :3].T + transform[:3, 3]
    if not np.isfinite(result).all():
        raise ContractValidationError(
            "Projection transform produced non-finite camera coordinates"
        )
    return result


def _clip_segment_to_viewport(
    segment: np.ndarray, image_size: ImageSize
) -> np.ndarray | None:
    """Liang-Barsky clip of one finite 2D segment to the image rectangle."""

    width, height = _checked_image_size(image_size)
    values = np.asarray(segment, dtype=np.float64)
    if values.shape != (2, 2) or not np.isfinite(values).all():
        raise ContractValidationError("Raster segment must be finite with shape [2, 2]")
    start = values[0]
    delta = values[1] - start
    lower = 0.0
    upper = 1.0
    for p, q in (
        (-delta[0], start[0]),
        (delta[0], (width - 1.0) - start[0]),
        (-delta[1], start[1]),
        (delta[1], (height - 1.0) - start[1]),
    ):
        if p == 0.0:
            if q < 0.0:
                return None
            continue
        ratio = q / p
        if p < 0.0:
            if ratio > upper:
                return None
            lower = max(lower, ratio)
        else:
            if ratio < lower:
                return None
            upper = min(upper, ratio)
    if lower > upper:
        return None
    clipped = np.stack((start + lower * delta, start + upper * delta))
    if not np.isfinite(clipped).all():
        raise ContractValidationError("Viewport clipping produced non-finite pixels")
    return clipped


def clip_segment_to_viewport(
    segment: np.ndarray, image_size: ImageSize
) -> np.ndarray | None:
    """Return the visible part of a 2D segment, or ``None`` when offscreen."""

    return _clip_segment_to_viewport(segment, image_size)


def _checked_image_size(image_size: ImageSize) -> ImageSize:
    if (
        len(image_size) != 2
        or isinstance(image_size[0], bool)
        or isinstance(image_size[1], bool)
        or not isinstance(image_size[0], (int, np.integer))
        or not isinstance(image_size[1], (int, np.integer))
        or image_size[0] <= 0
        or image_size[1] <= 0
    ):
        raise ContractValidationError("Image size must be positive integer (width, height)")
    return int(image_size[0]), int(image_size[1])


def _checked_color(color: Color, label: str = "color") -> Color:
    if len(color) != 3 or any(
        isinstance(channel, bool)
        or not isinstance(channel, (int, np.integer))
        or channel < 0
        or channel > 255
        for channel in color
    ):
        raise ContractValidationError(f"{label} must contain three uint8 channels")
    return tuple(int(channel) for channel in color)  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class Box3DOverlay:
    """Canonical box geometry plus the label rendered by QA overlays."""

    center_xyz: tuple[float, float, float]
    size_lwh: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]
    label: str
    object_id: str | None = None
    frame_id: str | None = None
    color: Color | None = None

    def __post_init__(self) -> None:
        _finite_vector(self.center_xyz, 3, "Box center")
        size = _finite_vector(self.size_lwh, 3, "Box size")
        if bool((size <= 0.0).any()):
            raise ContractValidationError("Box dimensions must be positive")
        quaternion = _finite_vector(self.quaternion_xyzw, 4, "Box quaternion")
        if not math.isclose(
            float(np.linalg.norm(quaternion)), 1.0, rel_tol=1.0e-5, abs_tol=1.0e-5
        ):
            raise ContractValidationError("Box quaternion must have unit norm")
        if not self.label:
            raise ContractValidationError("Box overlay label must be non-empty")
        if self.frame_id is not None and not self.frame_id:
            raise ContractValidationError("Box frame ID must be non-empty when supplied")
        if self.color is not None:
            _checked_color(self.color, "Box color")

    @classmethod
    def from_box3d(
        cls,
        box: Box3D,
        *,
        label: str,
        object_id: str | None = None,
        color: Color | None = None,
    ) -> Box3DOverlay:
        """Build an overlay from a canonical contract :class:`Box3D`."""

        quaternion = box.orientation.quaternion_xyzw
        if quaternion is None:
            rpy = box.orientation.roll_pitch_yaw
            if rpy is None:  # Defensive: the contract itself already rejects this.
                raise ContractValidationError("Box orientation is unavailable")
            quaternion = rotation_to_quaternion_xyzw(rpy_to_rotation(*rpy))
        return cls(
            center_xyz=box.center_xyz,
            size_lwh=box.size_lwh,
            quaternion_xyzw=quaternion,
            label=label,
            object_id=object_id,
            frame_id=box.frame_id,
            color=color,
        )


@dataclass(frozen=True, slots=True)
class PointProjection:
    """Projection result retaining explicit depth and visibility masks."""

    pixels: np.ndarray
    depth: np.ndarray
    in_front: np.ndarray
    in_image: np.ndarray


@dataclass(frozen=True, slots=True)
class ProjectedBox:
    """A projected cuboid, including near-plane-clipped drawable edges."""

    box: Box3DOverlay
    corners_source: np.ndarray
    corners_camera: np.ndarray
    corners: PointProjection
    edge_segments: np.ndarray


@dataclass(frozen=True, slots=True)
class CameraOriginBoxContainment:
    """Result of testing the camera center against one oriented cuboid.

    Coordinates are retained so visual-QA reports can explain an omission
    exactly instead of silently hiding an annotation whose raster projection
    is not reviewable.
    """

    contains_camera_origin: bool
    camera_origin_source_xyz: tuple[float, float, float]
    camera_origin_box_local_xyz: tuple[float, float, float]
    box_half_size_lwh: tuple[float, float, float]
    containment_tolerance: float


def camera_origin_box_containment(
    box: Box3DOverlay,
    source_to_camera: np.ndarray,
    *,
    source_frame_id: str | None = None,
    allow_reflection: bool = False,
    containment_tolerance: float = 1.0e-9,
) -> CameraOriginBoxContainment:
    """Test whether the camera origin lies inside ``box`` in box-local axes.

    This is deliberately separate from :func:`project_box_3d`: a cuboid that
    merely crosses the camera near plane remains valid projected geometry.
    Raster QA can use this result to omit only the non-reviewable case where
    the camera center itself is enclosed by the annotation.
    """

    if box.frame_id is not None and source_frame_id is None:
        raise ContractValidationError(
            "A source frame ID is required for a frame-bound box containment test"
        )
    if source_frame_id is not None:
        if not source_frame_id:
            raise ContractValidationError("Source frame ID must be non-empty")
        if box.frame_id is not None and box.frame_id != source_frame_id:
            raise ContractValidationError(
                f"Box frame {box.frame_id!r} does not match containment source "
                f"frame {source_frame_id!r}"
            )
    if (
        isinstance(containment_tolerance, bool)
        or not isinstance(containment_tolerance, (int, float, np.floating))
        or not math.isfinite(float(containment_tolerance))
        or containment_tolerance < 0.0
    ):
        raise ContractValidationError(
            "Camera-box containment tolerance must be finite and non-negative"
        )
    transform = _checked_projection_transform(
        source_to_camera, allow_reflection=allow_reflection
    )
    # ``source_to_camera`` may include an explicitly authenticated reflection,
    # but its orthonormal 3x3 block still has inverse R.T.
    camera_origin_source = -transform[:3, :3].T @ transform[:3, 3]
    box_rotation = quaternion_xyzw_to_rotation(box.quaternion_xyzw)
    camera_origin_local = box_rotation.T @ (
        camera_origin_source - np.asarray(box.center_xyz, dtype=np.float64)
    )
    half_size = np.asarray(box.size_lwh, dtype=np.float64) / 2.0
    tolerance = float(containment_tolerance)
    contains = bool((np.abs(camera_origin_local) <= half_size + tolerance).all())
    return CameraOriginBoxContainment(
        contains_camera_origin=contains,
        camera_origin_source_xyz=tuple(
            float(value) for value in camera_origin_source
        ),
        camera_origin_box_local_xyz=tuple(
            float(value) for value in camera_origin_local
        ),
        box_half_size_lwh=tuple(float(value) for value in half_size),
        containment_tolerance=tolerance,
    )


def class_color(label: str) -> Color:
    """Return a stable, process-independent color for a class label."""

    if not label:
        raise ContractValidationError("Class label must be non-empty")
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return _CLASS_PALETTE[int.from_bytes(digest[:2], "big") % len(_CLASS_PALETTE)]


def box_corners_3d(
    center_xyz: Iterable[float],
    size_lwh: Iterable[float],
    quaternion_xyzw: Iterable[float],
) -> np.ndarray:
    """Return eight cuboid corners under the canonical L/W/H convention."""

    center = _finite_vector(center_xyz, 3, "Box center")
    size = _finite_vector(size_lwh, 3, "Box size")
    if bool((size <= 0.0).any()):
        raise ContractValidationError("Box dimensions must be positive")
    quaternion = _finite_vector(quaternion_xyzw, 4, "Box quaternion")
    if not math.isclose(
        float(np.linalg.norm(quaternion)), 1.0, rel_tol=1.0e-5, abs_tol=1.0e-5
    ):
        raise ContractValidationError("Box quaternion must have unit norm")
    rotation = quaternion_xyzw_to_rotation(quaternion)
    local = _CORNER_SIGNS * (size / 2.0)
    return local @ rotation.T + center


def _project_camera_points(
    points_camera: np.ndarray,
    intrinsic: np.ndarray,
    image_size: ImageSize,
    minimum_depth: float,
) -> PointProjection:
    width, height = _checked_image_size(image_size)
    in_front = points_camera[:, 2] > minimum_depth
    pixels = np.full((len(points_camera), 2), np.nan, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        homogeneous = points_camera[in_front] @ intrinsic.T
    if not np.isfinite(homogeneous).all():
        raise ContractValidationError("Camera projection produced non-finite coordinates")
    pixels[in_front] = homogeneous[:, :2] / homogeneous[:, 2:3]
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
        depth=points_camera[:, 2].copy(),
        in_front=in_front,
        in_image=in_image,
    )


def project_points_to_image(
    points_source: np.ndarray,
    source_to_camera: np.ndarray,
    intrinsic: np.ndarray,
    image_size: ImageSize,
    *,
    minimum_depth: float = 1.0e-3,
    allow_reflection: bool = False,
) -> PointProjection:
    """Project source-frame points and distinguish front/image visibility."""

    points = _finite_points(points_source, "Projection points")
    if not isinstance(allow_reflection, bool):
        raise ContractValidationError("Projection reflection policy must be boolean")
    transform = _checked_projection_transform(
        source_to_camera, allow_reflection=allow_reflection
    )
    matrix = _checked_intrinsic(intrinsic)
    if not math.isfinite(minimum_depth) or minimum_depth <= 0.0:
        raise ContractValidationError("Minimum projection depth must be finite and positive")
    camera = _apply_projection_transform(transform, points)
    return _project_camera_points(camera, matrix, image_size, minimum_depth)


def _near_plane_segment(
    start: np.ndarray, end: np.ndarray, minimum_depth: float
) -> tuple[np.ndarray, np.ndarray] | None:
    start_front = bool(start[2] > minimum_depth)
    end_front = bool(end[2] > minimum_depth)
    if not start_front and not end_front:
        return None
    if start_front and end_front:
        return start, end
    denominator = float(end[2] - start[2])
    if abs(denominator) <= np.finfo(np.float64).eps:
        return None
    # Use the next representable depth above the strict visibility boundary.
    clipped_depth = np.nextafter(minimum_depth, math.inf)
    fraction = (clipped_depth - float(start[2])) / denominator
    intersection = start + fraction * (end - start)
    return (start, intersection) if start_front else (intersection, end)


def project_box_3d(
    box: Box3DOverlay,
    source_to_camera: np.ndarray,
    intrinsic: np.ndarray,
    image_size: ImageSize,
    *,
    source_frame_id: str | None = None,
    minimum_depth: float = 1.0e-3,
    allow_reflection: bool = False,
) -> ProjectedBox:
    """Project a cuboid and clip edges that cross the camera near plane."""

    if box.frame_id is not None and source_frame_id is None:
        raise ContractValidationError(
            "A source frame ID is required for a frame-bound box projection"
        )
    if source_frame_id is not None:
        if not source_frame_id:
            raise ContractValidationError("Source frame ID must be non-empty")
        if box.frame_id is not None and box.frame_id != source_frame_id:
            raise ContractValidationError(
                f"Box frame {box.frame_id!r} does not match projection source frame "
                f"{source_frame_id!r}"
            )
    if not isinstance(allow_reflection, bool):
        raise ContractValidationError("Projection reflection policy must be boolean")
    transform = _checked_projection_transform(
        source_to_camera, allow_reflection=allow_reflection
    )
    matrix = _checked_intrinsic(intrinsic)
    if not math.isfinite(minimum_depth) or minimum_depth <= 0.0:
        raise ContractValidationError("Minimum projection depth must be finite and positive")
    corners_source = box_corners_3d(
        box.center_xyz, box.size_lwh, box.quaternion_xyzw
    )
    if not np.isfinite(corners_source).all():
        raise ContractValidationError("Box corner construction overflowed")
    corners_camera = _apply_projection_transform(transform, corners_source)
    corners = _project_camera_points(
        corners_camera, matrix, image_size, minimum_depth
    )
    segments: list[np.ndarray] = []
    for start_index, end_index in BOX_EDGE_INDICES:
        clipped = _near_plane_segment(
            corners_camera[start_index], corners_camera[end_index], minimum_depth
        )
        if clipped is None:
            continue
        camera_segment = np.stack(clipped)
        projected = camera_segment @ matrix.T
        segment_pixels = projected[:, :2] / projected[:, 2:3]
        if np.isfinite(segment_pixels).all():
            segments.append(segment_pixels)
    edge_segments = (
        np.stack(segments)
        if segments
        else np.empty((0, 2, 2), dtype=np.float64)
    )
    return ProjectedBox(
        box=box,
        corners_source=corners_source,
        corners_camera=corners_camera,
        corners=corners,
        edge_segments=edge_segments,
    )


def _as_rgb_image(image: Image.Image | np.ndarray) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB").copy()
    pixels = np.asarray(image)
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
        raise ContractValidationError("Image array must have shape [H, W, 3|4]")
    if pixels.dtype != np.uint8:
        raise ContractValidationError("Image array must use uint8 pixels")
    if pixels.shape[0] <= 0 or pixels.shape[1] <= 0:
        raise ContractValidationError("Image array dimensions must be positive")
    mode = "RGB" if pixels.shape[2] == 3 else "RGBA"
    return Image.fromarray(pixels, mode=mode).convert("RGB")


def _depth_color(depth: float, near: float, far: float) -> Color:
    if far <= near:
        return (30, 220, 255)
    ratio = min(1.0, max(0.0, (depth - near) / (far - near)))
    return (
        int(round(255.0 * (1.0 - ratio))),
        int(round(220.0 * (1.0 - abs(2.0 * ratio - 1.0)))),
        int(round(255.0 * ratio)),
    )


def render_camera_overlay(
    image: Image.Image | np.ndarray,
    *,
    lidar_points_source: np.ndarray,
    boxes: Sequence[Box3DOverlay],
    source_to_camera: np.ndarray,
    intrinsic: np.ndarray,
    source_frame_id: str | None = None,
    minimum_depth: float = 1.0e-3,
    point_radius: int = 1,
    box_line_width: int = 2,
    label_font: ImageFont.ImageFont | None = None,
    class_colors: Mapping[str, Color] | None = None,
    allow_reflection: bool = False,
) -> Image.Image:
    """Render depth-colored LiDAR points and labeled 3D cuboids on an image."""

    canvas = _as_rgb_image(image)
    if isinstance(point_radius, bool) or not isinstance(point_radius, int) or point_radius < 0:
        raise ContractValidationError("Point radius must be a non-negative integer")
    if (
        isinstance(box_line_width, bool)
        or not isinstance(box_line_width, int)
        or box_line_width <= 0
    ):
        raise ContractValidationError("Box line width must be a positive integer")
    if source_frame_id is not None and not source_frame_id:
        raise ContractValidationError("Source frame ID must be non-empty")
    palette = dict(class_colors or {})
    for label, color in palette.items():
        if not label:
            raise ContractValidationError("Class-color labels must be non-empty")
        _checked_color(color, f"Color for class {label!r}")
    if boxes and source_frame_id is None:
        raise ContractValidationError(
            "A source frame ID is required when rendering frame-bound boxes"
        )

    projection = project_points_to_image(
        lidar_points_source,
        source_to_camera,
        intrinsic,
        canvas.size,
        minimum_depth=minimum_depth,
        allow_reflection=allow_reflection,
    )
    draw = ImageDraw.Draw(canvas)
    visible_depths = projection.depth[projection.in_image]
    if len(visible_depths):
        near, far = (
            float(np.min(visible_depths)),
            float(np.max(visible_depths)),
        )
        for pixel, depth in zip(
            projection.pixels[projection.in_image], visible_depths, strict=True
        ):
            x, y = (float(pixel[0]), float(pixel[1]))
            color = _depth_color(float(depth), near, far)
            draw.ellipse(
                (x - point_radius, y - point_radius, x + point_radius, y + point_radius),
                fill=color,
            )

    for box in boxes:
        projected = project_box_3d(
            box,
            source_to_camera,
            intrinsic,
            canvas.size,
            source_frame_id=source_frame_id,
            minimum_depth=minimum_depth,
            allow_reflection=allow_reflection,
        )
        color = box.color or palette.get(box.label) or class_color(box.label)
        color = _checked_color(color, f"Color for class {box.label!r}")
        visible_segments: list[np.ndarray] = []
        for segment in projected.edge_segments:
            clipped = _clip_segment_to_viewport(segment, canvas.size)
            if clipped is None:
                continue
            visible_segments.append(clipped)
            draw.line(
                [tuple(float(value) for value in point) for point in clipped],
                fill=color,
                width=box_line_width,
            )
        if visible_segments:
            visible_pixels = np.concatenate(visible_segments, axis=0)
            anchor = (
                float(np.min(visible_pixels[:, 0])),
                float(np.min(visible_pixels[:, 1])),
            )
            text = box.label if box.object_id is None else f"{box.label} {box.object_id}"
            text_box = draw.textbbox(anchor, text, font=label_font)
            draw.rectangle(text_box, fill=(0, 0, 0))
            draw.text(anchor, text, fill=color, font=label_font)
    return canvas


def _checked_bev_bounds(bounds: BevBounds) -> BevBounds:
    values = _finite_vector(bounds, 4, "BEV bounds")
    x_min, x_max, y_min, y_max = (float(value) for value in values)
    if x_min >= x_max or y_min >= y_max:
        raise ContractValidationError(
            "BEV bounds must be ordered (x_min, x_max, y_min, y_max)"
        )
    return x_min, x_max, y_min, y_max


def _bev_pixels(
    points_xy: np.ndarray, bounds: BevBounds, image_size: ImageSize
) -> tuple[np.ndarray, np.ndarray]:
    width, height = _checked_image_size(image_size)
    x_min, x_max, y_min, y_max = bounds
    # Canonical vehicle view: +X is screen-up and +Y is screen-left.
    u = (y_max - points_xy[:, 1]) / (y_max - y_min) * (width - 1)
    v = (x_max - points_xy[:, 0]) / (x_max - x_min) * (height - 1)
    pixels = np.stack((u, v), axis=1)
    valid = (
        (points_xy[:, 0] >= x_min)
        & (points_xy[:, 0] <= x_max)
        & (points_xy[:, 1] >= y_min)
        & (points_xy[:, 1] <= y_max)
    )
    return pixels, valid


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    color: Color,
    *,
    width: int = 2,
) -> None:
    draw.line((start, end), fill=color, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    length = 7.0
    for offset in (-0.55, +0.55):
        tip = (
            end[0] - length * math.cos(angle + offset),
            end[1] - length * math.sin(angle + offset),
        )
        draw.line((end, tip), fill=color, width=width)


def render_bev_overlay(
    *,
    lidar_points_source: np.ndarray,
    boxes: Sequence[Box3DOverlay],
    bounds: BevBounds,
    image_size: ImageSize = (900, 900),
    source_frame_id: str | None = None,
    label_font: ImageFont.ImageFont | None = None,
    class_colors: Mapping[str, Color] | None = None,
    background: Color = (20, 23, 28),
) -> Image.Image:
    """Render LiDAR, box footprints, labels, headings, grid, and +X/+Y axes."""

    points = _finite_points(lidar_points_source, "BEV LiDAR points")
    checked_bounds = _checked_bev_bounds(bounds)
    checked_size = _checked_image_size(image_size)
    checked_background = _checked_color(background, "BEV background")
    if source_frame_id is not None and not source_frame_id:
        raise ContractValidationError("Source frame ID must be non-empty")
    palette = dict(class_colors or {})
    for label, color in palette.items():
        if not label:
            raise ContractValidationError("Class-color labels must be non-empty")
        _checked_color(color, f"Color for class {label!r}")
    if boxes and source_frame_id is None:
        raise ContractValidationError(
            "A source frame ID is required when rendering frame-bound boxes"
        )

    canvas = Image.new("RGB", checked_size, checked_background)
    draw = ImageDraw.Draw(canvas)
    x_min, x_max, y_min, y_max = checked_bounds

    # A ten-metre grid makes scale and calibration flips apparent.
    grid_color = (48, 53, 61)
    for x in np.arange(math.ceil(x_min / 10.0) * 10.0, x_max + 1.0e-9, 10.0):
        pixels, _ = _bev_pixels(
            np.asarray(((x, y_min), (x, y_max))), checked_bounds, checked_size
        )
        draw.line([tuple(point) for point in pixels], fill=grid_color, width=1)
    for y in np.arange(math.ceil(y_min / 10.0) * 10.0, y_max + 1.0e-9, 10.0):
        pixels, _ = _bev_pixels(
            np.asarray(((x_min, y), (x_max, y))), checked_bounds, checked_size
        )
        draw.line([tuple(point) for point in pixels], fill=grid_color, width=1)

    point_pixels, point_valid = _bev_pixels(points[:, :2], checked_bounds, checked_size)
    for x, y in point_pixels[point_valid]:
        draw.point((float(x), float(y)), fill=(165, 172, 181))

    for box in boxes:
        if (
            source_frame_id is not None
            and box.frame_id is not None
            and box.frame_id != source_frame_id
        ):
            raise ContractValidationError(
                f"Box frame {box.frame_id!r} does not match BEV source frame "
                f"{source_frame_id!r}"
            )
        color = _checked_color(
            box.color or palette.get(box.label) or class_color(box.label),
            f"Color for class {box.label!r}",
        )
        corners = box_corners_3d(
            box.center_xyz, box.size_lwh, box.quaternion_xyzw
        )[:4, :2]
        box_pixels, _ = _bev_pixels(corners, checked_bounds, checked_size)
        visible_segments: list[np.ndarray] = []
        for start_index, end_index in ((0, 1), (1, 2), (2, 3), (3, 0)):
            clipped = _clip_segment_to_viewport(
                box_pixels[[start_index, end_index]], checked_size
            )
            if clipped is None:
                continue
            visible_segments.append(clipped)
            draw.line(
                [tuple(float(value) for value in point) for point in clipped],
                fill=color,
                width=2,
            )

        rotation = quaternion_xyzw_to_rotation(box.quaternion_xyzw)
        center = np.asarray(box.center_xyz[:2], dtype=np.float64)
        heading = center + rotation[:2, 0] * (box.size_lwh[0] / 2.0)
        heading_pixels, _ = _bev_pixels(
            np.stack((center, heading)), checked_bounds, checked_size
        )
        clipped_heading = _clip_segment_to_viewport(heading_pixels, checked_size)
        if clipped_heading is not None:
            _draw_arrow(
                draw,
                tuple(float(value) for value in clipped_heading[0]),
                tuple(float(value) for value in clipped_heading[1]),
                color,
            )
        if visible_segments:
            text = box.label if box.object_id is None else f"{box.label} {box.object_id}"
            visible_pixels = np.concatenate(visible_segments, axis=0)
            anchor_values = np.min(visible_pixels, axis=0)
            anchor = tuple(float(value) for value in anchor_values)
            draw.text(
                anchor,
                text,
                fill=color,
                font=label_font,
                stroke_width=2,
                stroke_fill=(0, 0, 0),
            )

    # Draw axes last.  If the origin is outside the view, draw a small key in
    # the lower-right corner rather than pretending an off-screen origin exists.
    axis_world = np.asarray(((0.0, 0.0), (5.0, 0.0), (0.0, 5.0)))
    axis_pixels, axis_valid = _bev_pixels(axis_world, checked_bounds, checked_size)
    if bool(axis_valid.all()):
        origin = tuple(float(value) for value in axis_pixels[0])
        x_end = tuple(float(value) for value in axis_pixels[1])
        y_end = tuple(float(value) for value in axis_pixels[2])
    else:
        width, height = checked_size
        origin = (width - 28.0, height - 28.0)
        x_end = (width - 28.0, height - 63.0)
        y_end = (width - 63.0, height - 28.0)
    _draw_arrow(draw, origin, x_end, (255, 90, 90), width=3)
    _draw_arrow(draw, origin, y_end, (90, 255, 120), width=3)
    draw.text(
        x_end,
        "+X",
        fill=(255, 90, 90),
        font=label_font,
        stroke_width=2,
        stroke_fill=(0, 0, 0),
    )
    draw.text(
        y_end,
        "+Y",
        fill=(90, 255, 120),
        font=label_font,
        stroke_width=2,
        stroke_fill=(0, 0, 0),
    )
    return canvas
