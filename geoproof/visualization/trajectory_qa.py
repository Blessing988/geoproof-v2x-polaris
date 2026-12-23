"""Deterministic, read-only visual QA for trajectory-native production rows."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
import hashlib
import html
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

from PIL import Image, ImageDraw

from geoproof.exceptions import ContractValidationError
from geoproof.task_heads.types import BatchRootType


SCHEMA_VERSION = "geoproof.trajectory_annotation_qa.v3"
POLICY_ID = "production-catalog-history-future-native-annotation-visual-qa-v3"
RAW_INPUT_IMMUTABILITY_POLICY_ID = (
    "selected-trajectory-provenance-before-after-sha256-v1"
)


@dataclass(frozen=True, slots=True)
class _SelectedTrajectoryRow:
    component_id: str
    ref: object
    history: object
    future: object


@dataclass(frozen=True, slots=True)
class _RawInputSpec:
    relative_path: str
    path: Path
    provenance_sha256: str
    source_ids: tuple[str, ...]
    roles: tuple[str, ...]
    selected_rows: tuple[tuple[str, str, str], ...]


@dataclass(frozen=True, slots=True)
class TrajectoryQAConfig:
    max_samples_per_component: int = 4
    image_size: tuple[int, int] = (1000, 1000)
    minimum_extent_metres: float = 20.0
    margin_fraction: float = 0.08

    def __post_init__(self) -> None:
        if self.max_samples_per_component <= 0:
            raise ContractValidationError("Trajectory QA sample cap must be positive")
        if min(self.image_size) < 320:
            raise ContractValidationError("Trajectory QA image is too small")
        if self.minimum_extent_metres <= 0:
            raise ContractValidationError("Trajectory QA minimum extent must be positive")
        if not 0.0 < self.margin_fraction < 0.4:
            raise ContractValidationError("Trajectory QA margin fraction is invalid")


def _json_value(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    fields = getattr(value, "__dataclass_fields__", None)
    if fields is not None:
        return {name: _json_value(getattr(value, name)) for name in fields}
    raise ContractValidationError(
        f"Trajectory QA cannot serialize {type(value).__name__}"
    )


def _canonical_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            _json_value(value),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ContractValidationError("Trajectory QA evidence is not canonical JSON") from error


def _raw_file_state(path: Path) -> dict[str, object]:
    """Capture one coherent bounded raw-file state without normalizing bytes."""

    try:
        first = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        final = path.stat()
    except OSError as error:
        raise ContractValidationError(
            f"Trajectory QA raw input is inaccessible: {path}"
        ) from error
    first_metadata = (first.st_size, first.st_mtime_ns)
    final_metadata = (final.st_size, final.st_mtime_ns)
    if first_metadata != final_metadata:
        raise ContractValidationError(
            f"Trajectory QA raw input changed while being hashed: {path}"
        )
    return {
        "size_bytes": int(final.st_size),
        "mtime_ns": int(final.st_mtime_ns),
        "sha256": digest.hexdigest(),
    }


def _reference_identity(reference: object) -> tuple[str, str, str]:
    source_id = getattr(reference, "source_id", None)
    uri = getattr(reference, "uri", None)
    sha256 = getattr(reference, "sha256", None)
    if not all(isinstance(value, str) and value for value in (source_id, uri, sha256)):
        raise ContractValidationError(
            "Trajectory QA native input provenance is incomplete"
        )
    if len(sha256) != 64 or any(value not in "0123456789abcdef" for value in sha256):
        raise ContractValidationError(
            "Trajectory QA native input provenance SHA-256 is invalid"
        )
    return source_id, uri, sha256


def _raw_input_specs(
    selected_rows: Sequence[_SelectedTrajectoryRow],
    *,
    trajectory_dataset_root: Path,
) -> tuple[_RawInputSpec, ...]:
    """Resolve the exact native files read for the selected materialized rows.

    The TFD adapter authenticates every ``source_files`` member (primary
    trajectory, auxiliary cooperative view, and signal table) and every
    ``map_sources`` member while materializing these scenes. The renderer reads
    the same map-source set. These frozen provenance surfaces therefore form an
    exact, bounded file census; no directory-wide content hashing is used.
    """

    root = trajectory_dataset_root.resolve()
    if not root.is_dir():
        raise ContractValidationError(
            f"Trajectory QA raw dataset root is absent: {root}"
        )
    accumulated: dict[str, dict[str, object]] = {}

    def add_reference(
        reference: object,
        *,
        role: str,
        row_identity: tuple[str, str, str],
    ) -> None:
        source_id, uri, expected_sha256 = _reference_identity(reference)
        relative = Path(uri)
        if relative.is_absolute():
            raise ContractValidationError(
                "Trajectory QA native input URI is not root-relative"
            )
        path = (root / relative).resolve()
        if root not in path.parents or not path.is_file():
            raise ContractValidationError(
                "Trajectory QA native input escapes its raw root or is absent"
            )
        resolved_relative = path.relative_to(root).as_posix()
        record = accumulated.get(resolved_relative)
        if record is None:
            record = {
                "path": path,
                "provenance_sha256": expected_sha256,
                "source_ids": set(),
                "roles": set(),
                "selected_rows": set(),
            }
            accumulated[resolved_relative] = record
        elif record["provenance_sha256"] != expected_sha256:
            raise ContractValidationError(
                "Trajectory QA provenance assigns conflicting digests to one raw input"
            )
        record["source_ids"].add(source_id)
        record["roles"].add(role)
        record["selected_rows"].add(row_identity)

    for selected in selected_rows:
        history_scene = getattr(selected.history, "scene", None)
        future_scene = getattr(selected.future, "scene", None)
        if history_scene is None or future_scene is not history_scene:
            raise ContractValidationError(
                "Trajectory history/future must share one scene object"
            )
        scene_uid = str(getattr(history_scene, "trajectory_scene_uid", ""))
        sample_uid = str(getattr(selected.ref, "sample_uid", ""))
        if not scene_uid or not sample_uid:
            raise ContractValidationError(
                "Trajectory QA selected row lacks stable scene/sample identity"
            )
        row_identity = (selected.component_id, sample_uid, scene_uid)
        provenance = getattr(history_scene, "provenance", None)
        if provenance is None:
            raise ContractValidationError(
                "Trajectory QA selected scene lacks native file provenance"
            )
        source_files = tuple(getattr(provenance, "source_files", ()))
        map_sources = tuple(getattr(provenance, "map_sources", ()))
        signal_sources = tuple(getattr(provenance, "signal_sources", ()))
        trajectory_manifest = getattr(provenance, "trajectory_manifest", None)
        if trajectory_manifest is None or not source_files:
            raise ContractValidationError(
                "Trajectory QA selected scene lacks trajectory source provenance"
            )
        source_identities = {_reference_identity(item) for item in source_files}
        primary_identity = _reference_identity(trajectory_manifest)
        signal_identities = {_reference_identity(item) for item in signal_sources}
        if primary_identity not in source_identities or not signal_identities.issubset(
            source_identities
        ):
            raise ContractValidationError(
                "Trajectory QA trajectory/signal provenance sets disagree"
            )
        map_data = getattr(history_scene, "map_data", None)
        scene_map_sources = (
            () if map_data is None else tuple(getattr(map_data, "native_map_sources", ()))
        )
        if {_reference_identity(item) for item in scene_map_sources} != {
            _reference_identity(item) for item in map_sources
        }:
            raise ContractValidationError(
                "Trajectory QA scene/provenance native map-source sets disagree"
            )
        for reference in source_files:
            identity = _reference_identity(reference)
            role = (
                "trajectory_manifest"
                if identity == primary_identity
                else (
                    "traffic_signal_table"
                    if identity in signal_identities
                    else "auxiliary_trajectory_table"
                )
            )
            add_reference(reference, role=role, row_identity=row_identity)
        for reference in map_sources:
            add_reference(
                reference,
                role="native_vector_map_shard",
                row_identity=row_identity,
            )

    return tuple(
        _RawInputSpec(
            relative_path=relative_path,
            path=record["path"],
            provenance_sha256=record["provenance_sha256"],
            source_ids=tuple(sorted(record["source_ids"])),
            roles=tuple(sorted(record["roles"])),
            selected_rows=tuple(sorted(record["selected_rows"])),
        )
        for relative_path, record in sorted(accumulated.items())
    )


def _raw_input_before_states(
    specs: Sequence[_RawInputSpec],
) -> dict[str, dict[str, object]]:
    states: dict[str, dict[str, object]] = {}
    for spec in specs:
        state = _raw_file_state(spec.path)
        if state["sha256"] != spec.provenance_sha256:
            raise ContractValidationError(
                "Trajectory QA raw input digest differs from selected-scene provenance: "
                f"{spec.relative_path}"
            )
        states[spec.relative_path] = state
    return states


def _complete_raw_input_attestation(
    specs: Sequence[_RawInputSpec],
    before_states: Mapping[str, Mapping[str, object]],
    *,
    selected_sample_count: int,
) -> dict[str, object]:
    inputs: list[dict[str, object]] = []
    changed: list[str] = []
    for spec in specs:
        before = dict(before_states[spec.relative_path])
        after = _raw_file_state(spec.path)
        unchanged = before == after
        if not unchanged:
            changed.append(spec.relative_path)
        inputs.append(
            {
                "relative_path": spec.relative_path,
                "source_ids": list(spec.source_ids),
                "roles": list(spec.roles),
                "selected_rows": [
                    {
                        "component_id": component_id,
                        "sample_uid": sample_uid,
                        "scene_uid": scene_uid,
                    }
                    for component_id, sample_uid, scene_uid in spec.selected_rows
                ],
                "provenance_sha256": spec.provenance_sha256,
                "before": before,
                "after": after,
                "unchanged": unchanged,
            }
        )
    if changed:
        raise ContractValidationError(
            f"Trajectory QA raw inputs changed during rendering: {changed}"
        )
    input_set_preimage = [
        {
            "relative_path": item["relative_path"],
            "source_ids": item["source_ids"],
            "roles": item["roles"],
            "selected_rows": item["selected_rows"],
            "provenance_sha256": item["provenance_sha256"],
        }
        for item in inputs
    ]
    return {
        "policy_id": RAW_INPUT_IMMUTABILITY_POLICY_ID,
        "scope": (
            "exact union of adapter-authenticated source_files and map_sources "
            "for bounded selected trajectory rows"
        ),
        "selection_bounded": True,
        "selected_sample_count": selected_sample_count,
        "raw_input_count": len(inputs),
        "raw_input_set_sha256": hashlib.sha256(
            _canonical_bytes(input_set_preimage)
        ).hexdigest(),
        "file_sha256_scheme": "sha256-raw-file-bytes-v1",
        "filesystem_metadata": ["size_bytes", "mtime_ns"],
        "inputs": inputs,
        "unchanged": True,
        "disposition": "pass",
    }


def _stable_color(identity: str) -> tuple[int, int, int]:
    digest = hashlib.sha256(identity.encode("utf-8")).digest()
    return tuple(70 + int(value) % 165 for value in digest[:3])


def _traffic_signal_display(signal: object) -> dict[str, object]:
    """Return an exact native-state label plus a deterministic visual style.

    V2X-Seq TFD preserves the signal state as a compact JSON string whose
    ``color_1`` member is the currently published primary phase. Keep the
    complete native string in both the label and report evidence; only use the
    primary phase to select the human-facing marker style. Unknown native
    encodings remain visible with a state-derived deterministic style rather
    than being silently collapsed to red.
    """

    signal_id = str(getattr(signal, "signal_id", ""))
    native_state = str(getattr(signal, "state", ""))
    if not signal_id or not native_state:
        raise ContractValidationError(
            "Trajectory traffic signal requires a stable ID and native state"
        )
    primary_state = native_state
    try:
        decoded = json.loads(native_state)
    except json.JSONDecodeError:
        decoded = None
    if isinstance(decoded, Mapping):
        for key in ("color_1", "state", "color", "phase"):
            value = decoded.get(key)
            if isinstance(value, str) and value.strip():
                primary_state = value.strip()
                break
    normalized = primary_state.strip().upper()
    known_styles: dict[str, tuple[str, tuple[int, int, int]]] = {
        "GREEN": ("circle", (45, 210, 95)),
        "GO": ("circle", (45, 210, 95)),
        "YELLOW": ("diamond", (255, 205, 45)),
        "AMBER": ("diamond", (255, 175, 35)),
        "RED": ("square", (235, 65, 75)),
        "STOP": ("square", (235, 65, 75)),
        "OFF": ("cross", (145, 150, 160)),
        "DARK": ("cross", (105, 110, 120)),
        "BLACK": ("cross", (105, 110, 120)),
    }
    if normalized in known_styles:
        shape, fill_rgb = known_styles[normalized]
    else:
        digest = hashlib.sha256(native_state.encode("utf-8")).digest()
        shape = ("triangle", "hexagon", "cross")[digest[0] % 3]
        fill_rgb = _stable_color(f"traffic-signal-state:{native_state}")
    return {
        "signal_id": signal_id,
        "native_state": native_state,
        "primary_state": primary_state,
        "shape": shape,
        "fill_rgb": fill_rgb,
        "label": f"{signal_id} | {native_state}",
    }


def _draw_traffic_signal(
    draw: ImageDraw.ImageDraw,
    point: tuple[float, float],
    display: Mapping[str, object],
) -> None:
    """Draw one state-specific signal marker and its stable-ID/state label."""

    x, y = point
    shape = str(display["shape"])
    color = tuple(int(value) for value in display["fill_rgb"])
    outline = (255, 255, 255)
    if shape == "circle":
        draw.ellipse(
            (x - 7, y - 7, x + 7, y + 7),
            fill=color,
            outline=outline,
            width=2,
        )
    elif shape == "diamond":
        draw.polygon(
            ((x, y - 9), (x + 9, y), (x, y + 9), (x - 9, y)),
            fill=color,
            outline=outline,
        )
    elif shape == "square":
        draw.rectangle(
            (x - 7, y - 7, x + 7, y + 7),
            fill=color,
            outline=outline,
            width=2,
        )
    elif shape == "hexagon":
        draw.polygon(
            (
                (x - 7, y - 8),
                (x + 7, y - 8),
                (x + 10, y),
                (x + 7, y + 8),
                (x - 7, y + 8),
                (x - 10, y),
            ),
            fill=color,
            outline=outline,
        )
    elif shape == "triangle":
        draw.polygon(
            ((x, y - 9), (x + 9, y + 8), (x - 9, y + 8)),
            fill=color,
            outline=outline,
        )
    elif shape == "cross":
        draw.line((x - 8, y - 8, x + 8, y + 8), fill=color, width=4)
        draw.line((x - 8, y + 8, x + 8, y - 8), fill=color, width=4)
    else:
        raise ContractValidationError(
            f"Trajectory traffic-signal marker shape {shape!r} is unsupported"
        )
    draw.text(
        (x + 11, y - 9),
        str(display["label"]),
        fill=(245, 245, 245),
        stroke_width=2,
        stroke_fill=(0, 0, 0),
    )


def _reject_duplicate_json_members(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ContractValidationError(
                f"Trajectory map repeats JSON member {key!r}"
            )
        result[key] = value
    return result


def _map_point(value: object) -> tuple[float, float]:
    """Decode the two native TFD map point encodings used by the release/devkit."""

    if isinstance(value, (tuple, list)) and len(value) >= 2:
        raw_x, raw_y = value[0], value[1]
    elif isinstance(value, str):
        # This is the exact public V2X-Seq ``maps_merge.py`` decoding rule.
        if len(value) < 30:
            raise ContractValidationError("TFD encoded map point is too short")
        raw_x, raw_y = value[1:14], value[-15:-1]
    else:
        raise ContractValidationError("TFD map point has an unknown encoding")
    if isinstance(raw_x, bool) or isinstance(raw_y, bool):
        raise ContractValidationError("TFD map coordinate cannot be boolean")
    try:
        point = (float(raw_x), float(raw_y))
    except (TypeError, ValueError) as error:
        raise ContractValidationError("TFD map coordinate is not numeric") from error
    if not all(math.isfinite(item) for item in point):
        raise ContractValidationError("TFD map coordinate is non-finite")
    return point


def _map_lines(
    scene: object,
    *,
    trajectory_dataset_root: Path | None,
    view_bounds: tuple[float, float, float, float],
) -> tuple[list[tuple[str, list[tuple[float, float]]]], list[dict[str, object]]]:
    map_data = getattr(scene, "map_data", None)
    if map_data is None or trajectory_dataset_root is None:
        return [], []
    root = Path(trajectory_dataset_root).resolve()
    x_min, x_max, y_min, y_max = view_bounds
    x_pad = 0.2 * (x_max - x_min)
    y_pad = 0.2 * (y_max - y_min)
    selected: list[tuple[str, list[tuple[float, float]]]] = []
    source_evidence: list[dict[str, object]] = []
    for source in map_data.native_map_sources:
        if source.uri is None or Path(source.uri).is_absolute():
            raise ContractValidationError("TFD map source URI is not root-relative")
        path = (root / source.uri).resolve()
        if root not in path.parents or not path.is_file():
            raise ContractValidationError("TFD map source escapes or is absent")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if source.sha256 is None or digest != source.sha256:
            raise ContractValidationError("TFD map source digest differs from provenance")
        try:
            payload = json.loads(
                raw.decode("utf-8-sig"),
                object_pairs_hook=_reject_duplicate_json_members,
                parse_constant=lambda token: (_ for _ in ()).throw(
                    ContractValidationError(
                        f"TFD map contains non-finite JSON constant {token}"
                    )
                ),
            )
        except ContractValidationError:
            raise
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ContractValidationError("TFD map source is not valid JSON") from error
        if not isinstance(payload, Mapping):
            raise ContractValidationError("TFD map source root is not an object")
        source_evidence.append(
            {
                "source_id": source.source_id,
                "relative_path": source.uri,
                "sha256": digest,
                "size_bytes": len(raw),
            }
        )
        for category, geometry_key in (
            ("lane", "centerline"),
            ("stopline", "centerline"),
            ("crosswalk", "polygon"),
        ):
            native_key = {
                "lane": "LANE",
                "stopline": "STOPLINE",
                "crosswalk": "CROSSWALK",
            }[category]
            rows = payload.get(native_key, {})
            if not isinstance(rows, Mapping):
                raise ContractValidationError(
                    f"TFD map {native_key} collection is not an object"
                )
            for row in rows.values():
                if not isinstance(row, Mapping) or geometry_key not in row:
                    raise ContractValidationError(
                        f"TFD map {native_key} row lacks {geometry_key}"
                    )
                raw_points = row[geometry_key]
                if not isinstance(raw_points, (tuple, list)):
                    raise ContractValidationError("TFD map geometry is not an array")
                points = [_map_point(value) for value in raw_points]
                if len(points) < 2:
                    continue
                if any(
                    x_min - x_pad <= point[0] <= x_max + x_pad
                    and y_min - y_pad <= point[1] <= y_max + y_pad
                    for point in points
                ):
                    selected.append((category, points))
    return selected, source_evidence


def _bounds(
    positions: Sequence[tuple[float, float]], config: TrajectoryQAConfig
) -> tuple[float, float, float, float]:
    if not positions:
        raise ContractValidationError("Trajectory QA sample has no selected track positions")
    if not all(math.isfinite(value) for point in positions for value in point):
        raise ContractValidationError("Trajectory QA position is non-finite")
    x_min = min(point[0] for point in positions)
    x_max = max(point[0] for point in positions)
    y_min = min(point[1] for point in positions)
    y_max = max(point[1] for point in positions)
    x_extent = max(x_max - x_min, config.minimum_extent_metres)
    y_extent = max(y_max - y_min, config.minimum_extent_metres)
    x_mid = 0.5 * (x_min + x_max)
    y_mid = 0.5 * (y_min + y_max)
    x_extent *= 1.0 + 2.0 * config.margin_fraction
    y_extent *= 1.0 + 2.0 * config.margin_fraction
    return (
        x_mid - 0.5 * x_extent,
        x_mid + 0.5 * x_extent,
        y_mid - 0.5 * y_extent,
        y_mid + 0.5 * y_extent,
    )


def _projector(
    bounds: tuple[float, float, float, float], size: tuple[int, int]
):
    x_min, x_max, y_min, y_max = bounds
    width, height = size

    def project(point: tuple[float, float]) -> tuple[float, float]:
        x, y = point
        return (
            (x - x_min) / (x_max - x_min) * (width - 1),
            (y_max - y) / (y_max - y_min) * (height - 1),
        )

    return project


def _yaw(state: object) -> float | None:
    orientation = getattr(state, "orientation", None)
    if orientation is None:
        return None
    rpy = getattr(orientation, "roll_pitch_yaw", None)
    if rpy is None:
        return None
    value = float(rpy[2])
    if not math.isfinite(value):
        raise ContractValidationError("Trajectory QA orientation is non-finite")
    return value


def _footprint(
    state: object,
    project,
) -> list[tuple[float, float]] | None:
    dimensions = getattr(state, "dimensions_lwh", None)
    yaw = _yaw(state)
    if dimensions is None or yaw is None:
        return None
    length, width, height = (float(value) for value in dimensions)
    if not all(math.isfinite(value) and value > 0 for value in (length, width, height)):
        raise ContractValidationError("Trajectory QA dimensions are invalid")
    x, y = (float(value) for value in state.position_xyz[:2])
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    corners: list[tuple[float, float]] = []
    for local_x, local_y in (
        (length / 2.0, width / 2.0),
        (length / 2.0, -width / 2.0),
        (-length / 2.0, -width / 2.0),
        (-length / 2.0, width / 2.0),
    ):
        corners.append(
            project(
                (
                    x + cosine * local_x - sine * local_y,
                    y + sine * local_x + cosine * local_y,
                )
            )
        )
    return corners


def _draw_grid(
    draw: ImageDraw.ImageDraw,
    project,
    bounds: tuple[float, float, float, float],
    size: tuple[int, int],
) -> None:
    x_min, x_max, y_min, y_max = bounds
    span = max(x_max - x_min, y_max - y_min)
    magnitude = 10.0 ** math.floor(math.log10(max(span / 10.0, 1e-6)))
    candidates = (1.0, 2.0, 5.0, 10.0)
    step = next(value * magnitude for value in candidates if value * magnitude >= span / 12.0)
    x = math.floor(x_min / step) * step
    while x <= x_max:
        px, _ = project((x, 0.0))
        draw.line((px, 0, px, size[1] - 1), fill=(42, 48, 58), width=1)
        x += step
    y = math.floor(y_min / step) * step
    while y <= y_max:
        _, py = project((0.0, y))
        draw.line((0, py, size[0] - 1, py), fill=(42, 48, 58), width=1)
        y += step
    if x_min <= 0.0 <= x_max:
        px, _ = project((0.0, 0.0))
        draw.line((px, 0, px, size[1] - 1), fill=(105, 115, 130), width=2)
    if y_min <= 0.0 <= y_max:
        _, py = project((0.0, 0.0))
        draw.line((0, py, size[0] - 1, py), fill=(105, 115, 130), width=2)


def _render_sample(
    component_id: str,
    sample_uid: str,
    history: object,
    future: object,
    output_path: Path,
    config: TrajectoryQAConfig,
    trajectory_dataset_root: Path | None,
) -> dict[str, object]:
    history_scene = getattr(history, "scene", None)
    future_scene = getattr(future, "scene", None)
    if history_scene is None or future_scene is not history_scene:
        raise ContractValidationError("Trajectory history/future must share one scene object")
    scene = history_scene
    history_indices = tuple(int(value) for value in history.selected_timestamp_indices)
    future_indices = tuple(int(value) for value in future.selected_timestamp_indices)
    if set(history_indices) & set(future_indices):
        raise ContractValidationError("Trajectory history and future selections overlap")
    if not history_indices or not future_indices or max(history_indices) >= min(future_indices):
        raise ContractValidationError("Trajectory future must strictly follow history")
    axis = tuple(scene.native_timestamp_identities)
    history_ids = {axis[index] for index in history_indices}
    future_ids = {axis[index] for index in future_indices}

    selected_by_track: list[tuple[object, list[object], list[object]]] = []
    all_positions: list[tuple[float, float]] = []
    class_counts: Counter[str] = Counter()
    source_view_counts: Counter[str] = Counter()
    history_state_count = 0
    future_state_count = 0
    for track in scene.trajectory_data.tracks:
        history_states = [
            state for state in track.states if state.native_timestamp_identity in history_ids
        ]
        future_states = [
            state for state in track.states if state.native_timestamp_identity in future_ids
        ]
        if not history_states and not future_states:
            continue
        if track.coordinate_frame_id != scene.coordinate_frame_id:
            raise ContractValidationError("Trajectory track/scene frames differ during QA")
        selected_by_track.append((track, history_states, future_states))
        source_view = getattr(track.source_view, "value", str(track.source_view))
        source_view_counts[source_view] += 1
        for state in history_states + future_states:
            all_positions.append(
                (float(state.position_xyz[0]), float(state.position_xyz[1]))
            )
            class_counts[str(state.native_type)] += 1
        history_state_count += len(history_states)
        future_state_count += len(future_states)

    selected_signals = [
        signal
        for signal in scene.traffic_signals
        if signal.native_timestamp_identity in history_ids | future_ids
    ]
    missing_signal_positions = [
        str(signal.signal_id)
        for signal in selected_signals
        if signal.position_xyz is None
    ]
    if missing_signal_positions:
        raise ContractValidationError(
            "Trajectory QA cannot render selected traffic signals without "
            f"positions: {sorted(missing_signal_positions)}"
        )
    matching_signals = sorted(
        selected_signals,
        key=lambda signal: (
            float(signal.timestamp_seconds),
            str(signal.native_timestamp_identity),
            str(signal.signal_id),
        ),
    )
    signal_ids = [str(signal.signal_id) for signal in matching_signals]
    if len(signal_ids) != len(set(signal_ids)):
        raise ContractValidationError(
            "Trajectory QA selected duplicate traffic-signal stable IDs"
        )
    all_positions.extend(
        (float(signal.position_xyz[0]), float(signal.position_xyz[1]))
        for signal in matching_signals
    )
    bounds = _bounds(all_positions, config)
    project = _projector(bounds, config.image_size)
    canvas = Image.new("RGB", config.image_size, (20, 24, 31))
    draw = ImageDraw.Draw(canvas)
    _draw_grid(draw, project, bounds, config.image_size)

    map_context = (
        None if scene.map_data is None else scene.map_data.inline_feature_context
    )
    map_feature_count = 0
    if map_context is not None:
        if map_context.coordinate_frame_id != scene.coordinate_frame_id:
            raise ContractValidationError("Trajectory map and scene frames differ")
        for feature in (
            map_context.lanes
            + map_context.lane_boundaries
            + map_context.crosswalks
            + map_context.stop_lines
            + map_context.intersections
        ):
            points = [project((float(row[0]), float(row[1]))) for row in feature.geometry_xyz]
            if len(points) >= 2:
                draw.line(points, fill=(85, 95, 105), width=2)
            map_feature_count += 1
    native_map_lines, native_map_sources = _map_lines(
        scene,
        trajectory_dataset_root=trajectory_dataset_root,
        view_bounds=bounds,
    )
    map_colors = {
        "lane": (95, 105, 118),
        "stopline": (230, 90, 90),
        "crosswalk": (190, 190, 110),
    }
    for kind, points in native_map_lines:
        draw.line([project(point) for point in points], fill=map_colors[kind], width=2)
        if kind == "crosswalk":
            draw.line(
                [project(point) for point in points + [points[0]]],
                fill=map_colors[kind],
                width=2,
            )
    map_feature_count += len(native_map_lines)

    for track, history_states, future_states in selected_by_track:
        track_id = str(track.native_track_id)
        color = _stable_color(
            f"{getattr(track.source_view, 'value', track.source_view)}:{track_id}"
        )
        history_pixels = [
            project((float(state.position_xyz[0]), float(state.position_xyz[1])))
            for state in history_states
        ]
        future_pixels = [
            project((float(state.position_xyz[0]), float(state.position_xyz[1])))
            for state in future_states
        ]
        if len(history_pixels) >= 2:
            draw.line(history_pixels, fill=color, width=4)
        for point in history_pixels:
            draw.ellipse(
                (point[0] - 4, point[1] - 4, point[0] + 4, point[1] + 4),
                fill=color,
            )
        if history_pixels and future_pixels:
            draw.line((history_pixels[-1], future_pixels[0]), fill=(255, 225, 80), width=3)
        if len(future_pixels) >= 2:
            draw.line(future_pixels, fill=(255, 225, 80), width=4)
        for state, point in zip(future_states, future_pixels, strict=True):
            draw.ellipse(
                (point[0] - 7, point[1] - 7, point[0] + 7, point[1] + 7),
                outline=(255, 255, 255),
                fill=(255, 225, 80),
                width=2,
            )
            draw.text(
                (point[0] + 9, point[1] - 10),
                f"{state.native_type}:{track_id}",
                fill=(240, 240, 240),
            )
        for state in history_states + future_states:
            footprint = _footprint(state, project)
            if footprint is not None:
                draw.line(footprint + [footprint[0]], fill=color, width=2)
            velocity = state.velocity_xy
            if velocity is not None:
                start = project((float(state.position_xyz[0]), float(state.position_xyz[1])))
                end = project(
                    (
                        float(state.position_xyz[0]) + float(velocity[0]),
                        float(state.position_xyz[1]) + float(velocity[1]),
                    )
                )
                draw.line((start, end), fill=(120, 255, 210), width=2)

    signal_position_counts = Counter(
        (float(signal.position_xyz[0]), float(signal.position_xyz[1]))
        for signal in matching_signals
    )
    signal_position_indices: Counter[tuple[float, float]] = Counter()
    signal_records: list[dict[str, object]] = []
    for signal in matching_signals:
        native_position = (
            float(signal.position_xyz[0]),
            float(signal.position_xyz[1]),
        )
        base_point = project(native_position)
        position_index = signal_position_indices[native_position]
        signal_position_indices[native_position] += 1
        position_count = signal_position_counts[native_position]
        # Native signal rows at successive timestamps commonly share the exact
        # same intersection coordinate. A deterministic fan-out keeps every
        # selected state marker visible instead of allowing later rows to
        # overwrite earlier rows.
        offset_x = (position_index - 0.5 * (position_count - 1)) * 22.0
        point = (base_point[0] + offset_x, base_point[1])
        display = _traffic_signal_display(signal)
        _draw_traffic_signal(draw, point, display)
        signal_records.append(
            {
                "signal_id": display["signal_id"],
                "native_timestamp_identity": str(
                    signal.native_timestamp_identity
                ),
                "timestamp_seconds": float(signal.timestamp_seconds),
                "native_state": display["native_state"],
                "primary_display_state": display["primary_state"],
                "position_xyz": _json_value(signal.position_xyz),
                "marker_shape": display["shape"],
                "marker_fill_rgb": list(display["fill_rgb"]),
                "coincident_position_index": position_index,
                "coincident_position_count": position_count,
            }
        )

    draw.rectangle((0, 0, config.image_size[0] - 1, 56), fill=(8, 10, 14))
    draw.text(
        (12, 8),
        f"{component_id} | {scene.product.value} | history blue/multi, future yellow",
        fill=(245, 245, 245),
    )
    draw.text(
        (12, 29),
        f"scene={scene.trajectory_scene_uid}  sample={sample_uid}",
        fill=(205, 215, 225),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=False)
    output_sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest()

    return {
        "component_id": component_id,
        "sample_uid": sample_uid,
        "scene_uid": scene.trajectory_scene_uid,
        "product": scene.product.value,
        "coordinate_frame_id": scene.coordinate_frame_id,
        "history_timestamp_indices": list(history_indices),
        "future_timestamp_indices": list(future_indices),
        "history_native_timestamp_identities": [axis[index] for index in history_indices],
        "future_native_timestamp_identities": [axis[index] for index in future_indices],
        "selected_track_count": len(selected_by_track),
        "history_state_count": history_state_count,
        "future_state_count": future_state_count,
        "native_class_state_counts": dict(sorted(class_counts.items())),
        "source_view_track_counts": dict(sorted(source_view_counts.items())),
        "traffic_signal_state_count": len(matching_signals),
        "traffic_signal_ids": signal_ids,
        "traffic_signal_native_state_counts": dict(
            sorted(
                Counter(
                    str(signal.state) for signal in matching_signals
                ).items()
            )
        ),
        "traffic_signal_primary_display_state_counts": dict(
            sorted(
                Counter(
                    str(record["primary_display_state"])
                    for record in signal_records
                ).items()
            )
        ),
        "traffic_signal_records": signal_records,
        "map_disposition": (
            "inline_features_rendered"
            if map_context is not None
            else (
                "native_map_sources_rendered"
                if native_map_lines
                else (
                    "native_map_sources_retained_no_local_features"
                    if scene.map_data is not None and native_map_sources
                    else "native_map_sources_retained_no_inline_geometry"
                )
                if scene.map_data is not None
                else "map_unavailable"
            )
        ),
        "map_feature_count": map_feature_count,
        "map_source_evidence": native_map_sources,
        "annotation_counts": _json_value(scene.annotation_counts),
        "capabilities": _json_value(scene.capabilities),
        "bounds_xy_metres": list(bounds),
        "image_relative_path": output_path.name,
        "image_sha256": output_sha256,
    }


def render_trajectory_catalogs(
    catalogs: Sequence[object],
    *,
    output_root: Path,
    config: TrajectoryQAConfig = TrajectoryQAConfig(),
    revision: str | None = None,
    implementation_evidence: Mapping[str, object] | None = None,
    trajectory_dataset_root: Path | None = None,
) -> dict[str, object]:
    """Render exact prepared production rows and publish a canonical manifest."""

    output_root = Path(output_root).resolve()
    resolved_dataset_root = (
        None
        if trajectory_dataset_root is None
        else Path(trajectory_dataset_root).resolve()
    )
    if resolved_dataset_root is not None:
        try:
            output_root.relative_to(resolved_dataset_root)
        except ValueError:
            pass
        else:
            raise ContractValidationError(
                "Trajectory QA output must be outside raw dataset root"
            )

    component_ids: list[str] = []
    selected_rows: list[_SelectedTrajectoryRow] = []
    for catalog in catalogs:
        if catalog.root_type is not BatchRootType.TRAJECTORY_NATIVE:
            raise ContractValidationError("Trajectory QA received a physical catalog")
        if catalog.component_id in component_ids:
            raise ContractValidationError("Trajectory QA component is duplicated")
        component_ids.append(catalog.component_id)
        for ref in catalog.local_refs[: config.max_samples_per_component]:
            row = catalog.local_rows[ref.sample_uid]
            if not isinstance(row, tuple) or len(row) != 2:
                raise ContractValidationError("Trajectory production row is not history/future")
            selected_rows.append(
                _SelectedTrajectoryRow(
                    component_id=catalog.component_id,
                    ref=ref,
                    history=row[0],
                    future=row[1],
                )
            )
    if not selected_rows:
        raise ContractValidationError("Trajectory QA selected no samples")

    raw_specs: tuple[_RawInputSpec, ...] = ()
    before_states: dict[str, dict[str, object]] = {}
    if resolved_dataset_root is not None:
        raw_specs = _raw_input_specs(
            selected_rows,
            trajectory_dataset_root=resolved_dataset_root,
        )
        if not raw_specs:
            raise ContractValidationError(
                "Trajectory QA selected rows resolve to no native raw inputs"
            )
        before_states = _raw_input_before_states(raw_specs)

    output_root.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, object]] = []
    for selected in selected_rows:
        ref = selected.ref
        safe_uid = hashlib.sha256(ref.sample_uid.encode("utf-8")).hexdigest()[:12]
        component_dir = output_root / selected.component_id
        image_path = component_dir / f"trajectory-{safe_uid}.png"
        rendered = _render_sample(
            selected.component_id,
            ref.sample_uid,
            selected.history,
            selected.future,
            image_path,
            config,
            resolved_dataset_root,
        )
        rendered["image_relative_path"] = image_path.relative_to(output_root).as_posix()
        rendered["sequence_uid"] = ref.sequence_uid
        rendered["chronological_index"] = ref.chronological_index
        samples.append(rendered)

    if resolved_dataset_root is None:
        raw_input_immutability: dict[str, object] = {
            "policy_id": RAW_INPUT_IMMUTABILITY_POLICY_ID,
            "scope": (
                "exact union of adapter-authenticated source_files and map_sources "
                "for bounded selected trajectory rows"
            ),
            "selection_bounded": True,
            "selected_sample_count": len(selected_rows),
            "raw_input_count": 0,
            "raw_input_set_sha256": hashlib.sha256(
                _canonical_bytes([])
            ).hexdigest(),
            "file_sha256_scheme": "sha256-raw-file-bytes-v1",
            "filesystem_metadata": ["size_bytes", "mtime_ns"],
            "inputs": [],
            "unchanged": None,
            "disposition": "not_evaluated_without_trajectory_dataset_root",
        }
    else:
        raw_input_immutability = _complete_raw_input_attestation(
            raw_specs,
            before_states,
            selected_sample_count=len(selected_rows),
        )
        raw_input_immutability["dataset_root"] = str(resolved_dataset_root)

    manifest: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "policy_id": POLICY_ID,
        "revision": revision,
        "component_ids": component_ids,
        "config": _json_value(config),
        "implementation_evidence": dict(implementation_evidence or {}),
        "samples": samples,
        "raw_input_immutability": raw_input_immutability,
        "raw_dataset_mutation": (
            False
            if raw_input_immutability["disposition"] == "pass"
            else None
        ),
        "human_review_required": True,
        "review_decision": None,
        "manifest_digest_scheme": "canonical-json-self-null-sha256-v1",
        "manifest_sha256": None,
    }
    manifest["manifest_sha256"] = hashlib.sha256(_canonical_bytes(manifest)).hexdigest()
    manifest_path = output_root / "trajectory_manifest.json"
    manifest_path.write_bytes(_canonical_bytes(manifest) + b"\n")

    review_lines = ["component_id,sample_uid,decision,reviewer,notes"]
    for sample in samples:
        review_lines.append(
            f"{sample['component_id']},{sample['sample_uid']},pending,,"
        )
    (output_root / "trajectory_review.csv").write_text(
        "\n".join(review_lines) + "\n", encoding="utf-8", newline=""
    )
    rows = []
    for sample in samples:
        image = html.escape(str(sample["image_relative_path"]), quote=True)
        title = html.escape(
            f"{sample['component_id']} | {sample['scene_uid']} | {sample['sample_uid']}"
        )
        rows.append(f"<section><h2>{title}</h2><img src=\"{image}\" loading=\"lazy\"></section>")
    (output_root / "trajectory_index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>GeoProof trajectory QA</title>"
        "<style>body{font-family:sans-serif;background:#111;color:#eee}"
        "img{max-width:100%;border:1px solid #555}section{margin:2rem 0}</style>"
        "<h1>GeoProof trajectory annotation QA</h1>"
        "<p>History is track-colored; forecast targets are yellow. Human review is required.</p>"
        + "".join(rows),
        encoding="utf-8",
    )
    return manifest


__all__ = [
    "POLICY_ID",
    "RAW_INPUT_IMMUTABILITY_POLICY_ID",
    "SCHEMA_VERSION",
    "TrajectoryQAConfig",
    "render_trajectory_catalogs",
]
