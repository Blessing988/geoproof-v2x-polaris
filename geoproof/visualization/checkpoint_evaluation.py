"""Task-aware checkpoint-evaluation dashboards.

The renderer deliberately follows the visual grammar used by the upstream
cooperative-perception development kits: point-cloud context, oriented
prediction/ground-truth cuboids, a metric BEV, a true 3-D wireframe view, and
calibrated camera projections when (and only when) the model input contains an
authenticated camera route.  The output is a self-contained SVG with an
embedded, byte-identical PNG dashboard so it remains easy to inspect and hash
on headless systems.
"""

from __future__ import annotations

from base64 import b64encode
from dataclasses import dataclass
from io import BytesIO
import html
import json
import math
from typing import Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from geoproof.exceptions import ContractValidationError
from geoproof.visualization.projection import (
    BOX_EDGE_INDICES,
    Box3DOverlay,
    box_corners_3d,
    render_bev_overlay,
    render_camera_overlay,
)


RENDERER_ID = "geoproof-checkpoint-evaluation-dashboard-v1"
PREDICTION_COLOR = (37, 99, 235)
TARGET_COLOR = (22, 163, 74)
HISTORY_COLOR = (14, 165, 233)
ASSOCIATION_COLOR = (250, 204, 21)
FORECAST_COLORS = (
    (239, 68, 68),
    (168, 85, 247),
    (249, 115, 22),
    (236, 72, 153),
)
TITLE_FONT = ImageFont.load_default(size=28)
HEADER_FONT = ImageFont.load_default(size=18)
PANEL_FONT = ImageFont.load_default(size=16)
LABEL_FONT = ImageFont.load_default(size=14)
SMALL_FONT = ImageFont.load_default(size=12)


@dataclass(frozen=True, slots=True)
class EvaluationPath:
    """One metric-space path rendered in the ledger frame."""

    points_xy: tuple[tuple[float, float], ...]
    color: tuple[int, int, int]
    label: str
    dashed: bool = False
    width: int = 3

    def __post_init__(self) -> None:
        if not self.label:
            raise ContractValidationError("Evaluation path label is empty")
        if len(self.points_xy) < 2:
            raise ContractValidationError("Evaluation path requires at least two points")
        values = np.asarray(self.points_xy, dtype=np.float64)
        if values.shape[1:] != (2,) or not np.isfinite(values).all():
            raise ContractValidationError("Evaluation path coordinates are invalid")
        if len(self.color) != 3 or any(
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 0
            or value > 255
            for value in self.color
        ):
            raise ContractValidationError("Evaluation path color is invalid")
        if isinstance(self.width, bool) or not isinstance(self.width, int) or self.width <= 0:
            raise ContractValidationError("Evaluation path width is invalid")


@dataclass(frozen=True, slots=True)
class EvaluationCameraView:
    """A preprocessed model image and its ledger-to-optical projection."""

    camera_id: str
    agent_id: str
    image_rgb: np.ndarray
    ledger_to_optical: np.ndarray
    intrinsic: np.ndarray
    allow_reflection: bool = False

    def __post_init__(self) -> None:
        if not self.camera_id or not self.agent_id:
            raise ContractValidationError("Evaluation camera identity is incomplete")
        image = np.asarray(self.image_rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ContractValidationError("Evaluation camera image must be uint8 RGB")
        transform = np.asarray(self.ledger_to_optical, dtype=np.float64)
        intrinsic = np.asarray(self.intrinsic, dtype=np.float64)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ContractValidationError("Evaluation camera transform is invalid")
        if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all():
            raise ContractValidationError("Evaluation camera intrinsic is invalid")


def _finite_points(points: np.ndarray) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ContractValidationError("Evaluation LiDAR points must have shape [N,3]")
    if len(values) and not np.isfinite(values).all():
        raise ContractValidationError("Evaluation LiDAR points contain non-finite values")
    return values


def _deterministic_subsample(points: np.ndarray, maximum: int) -> np.ndarray:
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum <= 0:
        raise ContractValidationError("Visualization point budget must be positive")
    if len(points) <= maximum:
        return points
    indices = np.linspace(0, len(points) - 1, maximum, dtype=np.int64)
    return points[indices]


def _content_bounds(
    points: np.ndarray,
    boxes: Sequence[Box3DOverlay],
    paths: Sequence[EvaluationPath],
) -> tuple[float, float, float, float]:
    robust: list[np.ndarray] = []
    if len(points):
        xy = points[:, :2]
        if len(xy) >= 20:
            low = np.quantile(xy, 0.01, axis=0)
            high = np.quantile(xy, 0.99, axis=0)
            robust.append(np.stack((low, high)))
        else:
            robust.append(xy)
    for box in boxes:
        robust.append(
            box_corners_3d(
                box.center_xyz, box.size_lwh, box.quaternion_xyzw
            )[:, :2]
        )
    for path in paths:
        robust.append(np.asarray(path.points_xy, dtype=np.float64))
    if not robust:
        return (-25.0, 25.0, -25.0, 25.0)
    all_xy = np.concatenate(robust, axis=0)
    minimum = np.min(all_xy, axis=0)
    maximum = np.max(all_xy, axis=0)
    center = (minimum + maximum) / 2.0
    span = np.maximum(maximum - minimum, 40.0)
    span *= 1.12
    # Square metric bounds make orientation and scale visually comparable.
    side = float(max(span))
    return (
        float(center[0] - side / 2.0),
        float(center[0] + side / 2.0),
        float(center[1] - side / 2.0),
        float(center[1] + side / 2.0),
    )


def _bev_pixel(
    point_xy: tuple[float, float],
    bounds: tuple[float, float, float, float],
    size: tuple[int, int],
) -> tuple[float, float]:
    x_min, x_max, y_min, y_max = bounds
    width, height = size
    x, y = point_xy
    return (
        (y_max - y) / (y_max - y_min) * (width - 1),
        (x_max - x) / (x_max - x_min) * (height - 1),
    )


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    points: Sequence[tuple[float, float]],
    *,
    fill: tuple[int, int, int],
    width: int,
    dash: float = 9.0,
) -> None:
    for start, end in zip(points, points[1:]):
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = math.hypot(dx, dy)
        if length <= 1.0e-9:
            continue
        steps = max(1, int(math.ceil(length / dash)))
        for index in range(steps):
            if index % 2:
                continue
            left = index / steps
            right = min(1.0, (index + 1) / steps)
            draw.line(
                (
                    (start[0] + left * dx, start[1] + left * dy),
                    (start[0] + right * dx, start[1] + right * dy),
                ),
                fill=fill,
                width=width,
            )


def _render_bev(
    *,
    points: np.ndarray,
    boxes: Sequence[Box3DOverlay],
    paths: Sequence[EvaluationPath],
    ledger_frame_id: str,
    size: tuple[int, int] = (720, 720),
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    bounds = _content_bounds(points, boxes, paths)
    canvas = render_bev_overlay(
        lidar_points_source=points,
        boxes=boxes,
        bounds=bounds,
        image_size=size,
        source_frame_id=ledger_frame_id,
        label_font=LABEL_FONT,
    )
    draw = ImageDraw.Draw(canvas)
    for path in paths:
        projected = [_bev_pixel(point, bounds, size) for point in path.points_xy]
        if path.dashed:
            _draw_dashed_line(
                draw, projected, fill=path.color, width=path.width
            )
        else:
            draw.line(projected, fill=path.color, width=path.width, joint="curve")
        start = projected[0]
        draw.text(
            (start[0] + 4.0, start[1] + 4.0),
            path.label,
            fill=path.color,
            font=SMALL_FONT,
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )
    return canvas, bounds


def _isometric_coordinates(points: np.ndarray) -> np.ndarray:
    # Orthographic isometric view: +X and +Y separate horizontally while +Z
    # remains visibly vertical.  Unlike a BEV footprint this preserves cuboid
    # height and all twelve physical edges.
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    return np.stack(
        (
            (x - y) * math.cos(math.pi / 6.0),
            -(x + y) * math.sin(math.pi / 6.0) + z,
        ),
        axis=1,
    )


def _render_isometric(
    *,
    points: np.ndarray,
    boxes: Sequence[Box3DOverlay],
    size: tuple[int, int] = (720, 720),
) -> Image.Image:
    canvas = Image.new("RGB", size, (13, 18, 27))
    draw = ImageDraw.Draw(canvas)
    sampled = _deterministic_subsample(points, 14_000)
    box_corners = [
        box_corners_3d(box.center_xyz, box.size_lwh, box.quaternion_xyzw)
        for box in boxes
    ]
    content = [sampled] if len(sampled) else []
    content.extend(box_corners)
    if content:
        projected_content = _isometric_coordinates(np.concatenate(content, axis=0))
        minimum = np.min(projected_content, axis=0)
        maximum = np.max(projected_content, axis=0)
    else:
        minimum = np.asarray((-10.0, -10.0))
        maximum = np.asarray((10.0, 10.0))
    center = (minimum + maximum) / 2.0
    span = np.maximum(maximum - minimum, 1.0)
    scale = 0.88 * min(size[0] / span[0], size[1] / span[1])

    def project(values: np.ndarray) -> np.ndarray:
        iso = _isometric_coordinates(values)
        pixels = (iso - center) * scale
        pixels[:, 0] += size[0] / 2.0
        pixels[:, 1] = size[1] / 2.0 - pixels[:, 1]
        return pixels

    if len(sampled):
        pixels = project(sampled)
        z = sampled[:, 2]
        near, far = float(np.min(z)), float(np.max(z))
        denominator = max(far - near, 1.0e-9)
        for (u, v), height in zip(pixels, z, strict=True):
            ratio = min(1.0, max(0.0, (float(height) - near) / denominator))
            color = (
                int(90 + 120 * ratio),
                int(120 + 100 * (1.0 - abs(2.0 * ratio - 1.0))),
                int(220 - 100 * ratio),
            )
            draw.point((float(u), float(v)), fill=color)

    for box, corners in zip(boxes, box_corners, strict=True):
        pixels = project(corners)
        color = box.color or PREDICTION_COLOR
        for start, end in BOX_EDGE_INDICES:
            draw.line(
                (
                    tuple(float(value) for value in pixels[start]),
                    tuple(float(value) for value in pixels[end]),
                ),
                fill=color,
                width=3,
            )
        center_pixel = project(np.asarray((box.center_xyz,), dtype=np.float64))[0]
        text = box.label if box.object_id is None else f"{box.label} {box.object_id}"
        draw.text(
            tuple(float(value) for value in center_pixel),
            text,
            fill=color,
            font=SMALL_FONT,
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )

    axis = np.asarray(
        ((0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 5.0)),
        dtype=np.float64,
    )
    axis_pixels = project(axis)
    origin = tuple(float(value) for value in axis_pixels[0])
    for endpoint, color, label in (
        (axis_pixels[1], (255, 90, 90), "+X"),
        (axis_pixels[2], (90, 255, 120), "+Y"),
        (axis_pixels[3], (90, 180, 255), "+Z"),
    ):
        end = tuple(float(value) for value in endpoint)
        draw.line((origin, end), fill=color, width=4)
        draw.text(
            end,
            label,
            fill=color,
            font=LABEL_FONT,
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )
    return canvas


def _fit_panel(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    contained = ImageOps.contain(image.convert("RGB"), size, method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (15, 23, 42))
    left = (size[0] - contained.width) // 2
    top = (size[1] - contained.height) // 2
    canvas.paste(contained, (left, top))
    return canvas


def _png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG", optimize=False, compress_level=6)
    return buffer.getvalue()


def render_checkpoint_evaluation_dashboard(
    *,
    title: str,
    component_id: str,
    split: str,
    sample_uid: str,
    ledger_frame_id: str,
    lidar_points_ledger: np.ndarray,
    prediction_boxes: Sequence[Box3DOverlay],
    target_boxes: Sequence[Box3DOverlay],
    history_boxes: Sequence[Box3DOverlay] = (),
    paths: Sequence[EvaluationPath] = (),
    camera_views: Sequence[EvaluationCameraView] = (),
    omitted_prediction_count: int = 0,
) -> tuple[bytes, bytes, Mapping[str, object]]:
    """Render one self-contained SVG/PNG evaluation dashboard.

    Camera panels are only created from supplied authenticated views.  An
    absent view is represented by an explicit unavailable panel, never by a
    fabricated projection.
    """

    if not all((title, component_id, split, sample_uid, ledger_frame_id)):
        raise ContractValidationError("Evaluation visualization identity is incomplete")
    if omitted_prediction_count < 0:
        raise ContractValidationError("Omitted prediction count is invalid")
    points = _finite_points(lidar_points_ledger)
    boxes = tuple(target_boxes) + tuple(prediction_boxes) + tuple(history_boxes)
    if any(box.frame_id != ledger_frame_id for box in boxes):
        raise ContractValidationError("Evaluation visualization box frame differs")

    bev, bounds = _render_bev(
        points=_deterministic_subsample(points, 35_000),
        boxes=boxes,
        paths=paths,
        ledger_frame_id=ledger_frame_id,
    )
    perspective = _render_isometric(points=points, boxes=boxes)

    camera_panels: list[tuple[str, Image.Image]] = []
    for camera in tuple(camera_views)[:2]:
        overlay = render_camera_overlay(
            camera.image_rgb,
            lidar_points_source=_deterministic_subsample(points, 18_000),
            boxes=boxes,
            source_to_camera=camera.ledger_to_optical,
            intrinsic=camera.intrinsic,
            source_frame_id=ledger_frame_id,
            point_radius=1,
            box_line_width=3,
            label_font=LABEL_FONT,
            allow_reflection=camera.allow_reflection,
        )
        camera_panels.append((f"{camera.agent_id} / {camera.camera_id}", overlay))

    width, height = 1600, 1300
    canvas = Image.new("RGB", (width, height), (241, 245, 249))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, width, 118), fill=(15, 23, 42))
    draw.text(
        (28, 14),
        title,
        fill=(248, 250, 252),
        font=TITLE_FONT,
        stroke_width=1,
    )
    draw.text(
        (28, 52),
        f"{component_id} | {split} | {sample_uid}",
        fill=(148, 163, 184),
        font=HEADER_FONT,
    )
    draw.text(
        (28, 82),
        (
            f"ledger={ledger_frame_id} | LiDAR points={len(points):,} | "
            f"GT boxes={len(target_boxes)} | prediction boxes={len(prediction_boxes)}"
            + (
                f" (+{omitted_prediction_count} lower-confidence omitted)"
                if omitted_prediction_count
                else ""
            )
        ),
        fill=(203, 213, 225),
        font=HEADER_FONT,
    )

    for left, label, panel in (
        (25, "Metric BEV: point cloud + oriented boxes + trajectories", bev),
        (815, "3-D isometric: point cloud + full cuboid wireframes", perspective),
    ):
        draw.text((left, 128), label, fill=(15, 23, 42), font=PANEL_FONT)
        canvas.paste(_fit_panel(panel, (760, 720)), (left, 154))

    camera_top = 930
    if camera_panels:
        panel_width = 760 if len(camera_panels) == 2 else 1550
        for index, (label, panel) in enumerate(camera_panels):
            left = 25 + index * 790
            draw.text(
                (left, camera_top - 24),
                f"Calibrated camera projection: {label}",
                fill=(15, 23, 42),
                font=PANEL_FONT,
            )
            canvas.paste(_fit_panel(panel, (panel_width, 320)), (left, camera_top))
    else:
        draw.rounded_rectangle(
            (25, camera_top, 1575, 1250),
            radius=12,
            fill=(226, 232, 240),
            outline=(148, 163, 184),
            width=2,
        )
        draw.text(
            (60, camera_top + 130),
            "Camera projection unavailable for this sample: no authenticated camera view entered the model input.",
            fill=(51, 65, 85),
            font=HEADER_FONT,
        )

    legend_y = 1270
    legend = (
        (TARGET_COLOR, "ground truth"),
        (PREDICTION_COLOR, "prediction"),
        (HISTORY_COLOR, "history/current state"),
        (ASSOCIATION_COLOR, "matched association"),
    )
    x = 28
    for color, label in legend:
        draw.rectangle((x, legend_y, x + 16, legend_y + 12), fill=color)
        draw.text(
            (x + 22, legend_y - 3),
            label,
            fill=(30, 41, 59),
            font=SMALL_FONT,
        )
        x += 185

    png = _png_bytes(canvas)
    metadata: Mapping[str, object] = {
        "renderer_id": RENDERER_ID,
        "component_id": component_id,
        "split": split,
        "sample_uid": sample_uid,
        "ledger_frame_id": ledger_frame_id,
        "panels": [
            "metric_bev_oriented_boxes",
            "isometric_point_cloud_full_3d_cuboids",
            *(
                ["calibrated_camera_projected_3d_cuboids"]
                if camera_panels
                else ["camera_projection_explicitly_unavailable"]
            ),
        ],
        "lidar_point_count": len(points),
        "prediction_box_count": len(prediction_boxes),
        "target_box_count": len(target_boxes),
        "history_box_count": len(history_boxes),
        "path_count": len(paths),
        "camera_view_count": len(camera_panels),
        "omitted_prediction_count": omitted_prediction_count,
        "bev_bounds_xy_meters": list(bounds),
        "full_3d_cuboids_rendered": True,
        "camera_evidence_synthesized": False,
        "upstream_visual_grammar": [
            "QuantV2X/OpenCOOD point-cloud plus prediction/ground-truth boxes",
            "DAIR-V2X image and point-cloud 3D label/prediction views",
            "TUMTraf box3d/point_cloud/track_history camera and LiDAR views",
        ],
    }
    metadata_json = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    encoded = b64encode(png).decode("ascii")
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">\n'
        f'<metadata id="geoproof-visualization-metadata">{html.escape(metadata_json)}</metadata>\n'
        f'<image x="0" y="0" width="{width}" height="{height}" '
        f'href="data:image/png;base64,{encoded}"/>\n'
        "</svg>\n"
    ).encode("utf-8")
    return svg, png, metadata


__all__ = [
    "ASSOCIATION_COLOR",
    "EvaluationCameraView",
    "EvaluationPath",
    "FORECAST_COLORS",
    "HISTORY_COLOR",
    "PREDICTION_COLOR",
    "RENDERER_ID",
    "TARGET_COLOR",
    "render_checkpoint_evaluation_dashboard",
]
