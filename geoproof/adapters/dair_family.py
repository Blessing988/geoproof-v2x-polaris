"""Model-free primitives shared only by DAIR-V2X and V2X-Seq SPD.

The two releases share metadata and calibration encodings, but not indexing,
split, tracking, map, or ground-truth semantics.  Those remain in their
dataset-specific adapters.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from geoproof.adapters.opencood_family import raw_ref, require_payload
from geoproof.contracts.camera_distortion import (
    CameraDistortionDescriptor,
    CameraDistortionModel,
    CameraPixelDomainState,
    camera_distortion_provenance,
)
from geoproof.contracts.camera_geometry import (
    CameraGeometryDescriptor,
    CameraOpticalConvention,
    camera_geometry_provenance,
)
from geoproof.contracts.native_annotation_stream import (
    NativeAnnotationStreamDescriptor,
    NativeAnnotationTemporalBasis,
    NativeAnnotationUse,
    native_annotation_stream_from_observation,
    native_annotation_stream_provenance,
)
from geoproof.contracts.serialization import file_sha256
from geoproof.contracts.v1_4_1 import (
    Box3D,
    CalibrationDescriptor,
    GroundTruthState,
    LocalObjectAnnotation,
    Orientation3D,
    ProvenanceRef,
    SensorDescriptor,
    SensorModality,
    SensorObservation,
    SupervisionOrigin,
    SynchronizationDescriptor,
    TemporalRegime,
    VisibilityState,
    WorldObject,
)
from geoproof.exceptions import AdapterValidationError, TransformGraphError
from geoproof.geometry.se3 import (
    as_transform,
    invert_transform,
    matrix_to_tuple,
    rotation_to_quaternion_xyzw,
)

DAIR_REFERENCE_URL = "https://github.com/AIR-THU/DAIR-V2X"
DAIR_REFERENCE_COMMIT = "c885c54af0c34bc515fa9ca8b5e8fda76a15462c"
DAIR_SEQ_REFERENCE_URL = "https://github.com/AIR-THU/DAIR-V2X-Seq"
DAIR_SEQ_REFERENCE_COMMIT = "8a5b4f82da5ab5c6eeacbf961aafbf2c883f437c"

# Raw rotations within this small residual are treated as bounded decimal
# serialization error and deterministically projected to SO(3). Larger errors
# are retained as non-SE(3) provenance and never become graph edges.
BOUNDED_ROTATION_SINGULAR_VALUE_RESIDUAL = 1e-4


@dataclass(frozen=True, slots=True)
class JSONRecord:
    value: Any
    provenance: ProvenanceRef


@dataclass(frozen=True, slots=True)
class RigidTransformResult:
    matrix: np.ndarray
    supervision_origin: SupervisionOrigin
    method: str
    raw_provenance: ProvenanceRef
    max_singular_value_residual: float


@dataclass(frozen=True, slots=True)
class NativeAnnotationAudit:
    """Verified camera-time rows split into renderable and quarantined sets."""

    annotations: tuple[LocalObjectAnnotation, ...]
    image_boxes: tuple["NativeImageBox2D", ...]
    rejected_rows: tuple[Mapping[str, Any], ...]
    rejected_image_boxes: tuple[Mapping[str, Any], ...]
    total_row_count: int
    label_path: Path


@dataclass(frozen=True, slots=True)
class NativeImageBox2D:
    """One authenticated image-time 2D rectangle linked to its 3D row."""

    source_row_index: int
    annotation_uid: str
    object_id: str
    raw_class: str
    canonical_class: str
    bounds_xyxy: tuple[float, float, float, float]
    occluded_state: Any
    truncated_state: Any

    def __post_init__(self) -> None:
        if self.source_row_index < 0:
            raise AdapterValidationError(
                "Native image box row index must be non-negative"
            )
        if not all(
            (self.annotation_uid, self.object_id, self.raw_class, self.canonical_class)
        ):
            raise AdapterValidationError(
                "Native image box identity/taxonomy is incomplete"
            )
        if len(self.bounds_xyxy) != 4 or any(
            not math.isfinite(value) for value in self.bounds_xyxy
        ):
            raise AdapterValidationError(
                "Native image box bounds must be four finite values"
            )
        xmin, ymin, xmax, ymax = self.bounds_xyxy
        if xmax <= xmin or ymax <= ymin:
            raise AdapterValidationError("Native image box bounds have non-positive area")

    def evidence_payload(self) -> dict[str, Any]:
        return {
            "source_row_index": self.source_row_index,
            "annotation_uid": self.annotation_uid,
            "object_id": self.object_id,
            "raw_class": self.raw_class,
            "canonical_class": self.canonical_class,
            "bounds_xyxy": list(self.bounds_xyxy),
            "occluded_state": _json_safe_native_field(self.occluded_state),
            "truncated_state": _json_safe_native_field(self.truncated_state),
        }


def load_json_record(
    path: str | Path,
    *,
    dataset_root: Path,
    dataset_id: str,
    source_id: str,
) -> JSONRecord:
    source = Path(path)
    if not source.is_file() or source.stat().st_size <= 0:
        raise AdapterValidationError(f"Missing/empty {dataset_id} JSON metadata: {source}")
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise AdapterValidationError(f"Cannot parse {dataset_id} JSON {source}") from error
    return JSONRecord(
        value=value,
        provenance=ProvenanceRef(
            source_id=source_id,
            uri=raw_ref(dataset_root, source, dataset_id=dataset_id),
            sha256=file_sha256(source),
        ),
    )


def require_mapping(value: Any, *, description: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise AdapterValidationError(f"{description} must be a JSON object")
    return value


def require_list(value: Any, *, description: str) -> list[Any]:
    if not isinstance(value, list):
        raise AdapterValidationError(f"{description} must be a JSON array")
    return value


def frame_id_from_side_record(record: Mapping[str, Any]) -> str:
    explicit = record.get("frame_id")
    if explicit is not None:
        result = str(explicit)
    else:
        pointcloud_path = record.get("pointcloud_path")
        if not isinstance(pointcloud_path, str):
            raise AdapterValidationError("DAIR side record lacks pointcloud_path/frame_id")
        result = Path(pointcloud_path).stem
    if not result:
        raise AdapterValidationError("DAIR side frame identity is empty")
    return result


def index_side_records(records: Sequence[Any], *, side: str) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    for raw in records:
        record = require_mapping(raw, description=f"{side} data_info row")
        frame_id = frame_id_from_side_record(record)
        if frame_id in result:
            raise AdapterValidationError(f"Duplicate {side} frame_id {frame_id!r}")
        result[frame_id] = record
    return result


def timestamp_identity(record: Mapping[str, Any], modality: SensorModality) -> str | None:
    keys = (
        ("pointcloud_timestamp", "point_cloud_stamp", "timestamp")
        if modality is SensorModality.LIDAR
        else ("image_timestamp", "timestamp")
    )
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return str(value)
    return None


def published_timestamp_seconds(identity: str | None) -> float | None:
    """Convert DAIR's published integer microsecond identity to SI seconds.

    The original string is always retained separately in scene provenance.
    """

    if identity is None:
        return None
    try:
        integer = int(identity)
    except ValueError as error:
        raise AdapterValidationError(f"DAIR timestamp is not an integer: {identity!r}") from error
    result = integer / 1_000_000.0
    if not math.isfinite(result):
        raise AdapterValidationError(f"Non-finite DAIR timestamp: {identity!r}")
    return result


def synchronization_descriptor(
    *,
    sensor_timestamp: float | None,
    annotation_timestamp: float | None,
    reference_timestamp: float | None,
    temporal_regime: TemporalRegime,
    posthoc_matched: bool,
    frame_offset: int | None,
) -> SynchronizationDescriptor:
    delta = (
        reference_timestamp - sensor_timestamp
        if reference_timestamp is not None and sensor_timestamp is not None
        else None
    )
    return SynchronizationDescriptor(
        reference_clock="DAIR published sensor clock" if sensor_timestamp is not None else None,
        temporal_regime=temporal_regime,
        hardware_synced=None,
        posthoc_matched=posthoc_matched,
        nominal_rate_hz=None,
        sensor_timestamp=sensor_timestamp,
        annotation_timestamp=annotation_timestamp,
        reference_timestamp=reference_timestamp,
        delta_t_seconds=delta,
        pairing_time_error_seconds=abs(delta) if delta is not None else None,
        frame_offset=frame_offset,
        sync_quality=None,
    )


def _finite_rotation_translation(
    rotation: Any, translation: Any, *, description: str
) -> tuple[np.ndarray, np.ndarray]:
    raw_rotation = np.asarray(rotation, dtype=np.float64)
    raw_translation = np.asarray(translation, dtype=np.float64).reshape(-1)
    if raw_rotation.shape != (3, 3) or raw_translation.shape != (3,):
        raise AdapterValidationError(f"{description} is not a 3x3 + 3-vector transform")
    if not np.isfinite(raw_rotation).all() or not np.isfinite(raw_translation).all():
        raise AdapterValidationError(f"{description} contains NaN or infinity")
    return raw_rotation, raw_translation


def rigid_transform_from_raw(
    rotation: Any,
    translation: Any,
    *,
    description: str,
    raw_provenance: ProvenanceRef,
) -> RigidTransformResult:
    raw_rotation, raw_translation = _finite_rotation_translation(
        rotation, translation, description=description
    )
    raw_matrix = np.eye(4, dtype=np.float64)
    raw_matrix[:3, :3] = raw_rotation
    raw_matrix[:3, 3] = raw_translation
    singular_values = np.linalg.svd(raw_rotation, compute_uv=False)
    residual = float(np.max(np.abs(singular_values - 1.0)))
    try:
        matrix = as_transform(raw_matrix)
    except TransformGraphError as error:
        if residual > BOUNDED_ROTATION_SINGULAR_VALUE_RESIDUAL:
            raise AdapterValidationError(
                f"{description} is qualitatively non-rigid (max singular-value "
                f"residual={residual:.9g}); it cannot become an SE(3) edge"
            ) from error
        left, _singular, right_t = np.linalg.svd(raw_rotation)
        projected = left @ right_t
        if np.linalg.det(projected) < 0:
            left[:, -1] *= -1.0
            projected = left @ right_t
        raw_matrix[:3, :3] = projected
        matrix = as_transform(raw_matrix)
        return RigidTransformResult(
            matrix=matrix,
            supervision_origin=SupervisionOrigin.DERIVED_GEOMETRY,
            method=(
                "deterministic nearest-SO(3) SVD projection of bounded decimal "
                f"serialization error; raw JSON retained; max_sv_residual={residual:.9g}"
            ),
            raw_provenance=raw_provenance,
            max_singular_value_residual=residual,
        )
    return RigidTransformResult(
        matrix=matrix,
        supervision_origin=SupervisionOrigin.NATIVE,
        method="native published rigid transform",
        raw_provenance=raw_provenance,
        max_singular_value_residual=residual,
    )


def transform_fields(record: Mapping[str, Any]) -> tuple[Any, Any]:
    value = record.get("transform", record)
    mapping = require_mapping(value, description="DAIR calibration transform")
    if "rotation" not in mapping or "translation" not in mapping:
        raise AdapterValidationError("DAIR calibration lacks rotation/translation")
    return mapping["rotation"], mapping["translation"]


def calibration_from_json(
    json_record: JSONRecord,
    *,
    calibration_id: str,
    source_frame: str,
    target_frame: str,
    is_static: bool | None,
) -> tuple[CalibrationDescriptor, SupervisionOrigin]:
    mapping = require_mapping(json_record.value, description=calibration_id)
    rotation, translation = transform_fields(mapping)
    result = rigid_transform_from_raw(
        rotation,
        translation,
        description=calibration_id,
        raw_provenance=json_record.provenance,
    )
    descriptor = CalibrationDescriptor(
        calibration_id=calibration_id,
        source_frame=source_frame,
        target_frame=target_frame,
        transform_4x4=matrix_to_tuple(result.matrix),
        calibration_method=result.method,
        calibration_timestamp=None,
        is_static=is_static,
        nominal_accuracy=None,
        covariance_6x6=None,
        covariance_known=False,
        source_reference=json_record.provenance,
    )
    return descriptor, result.supervision_origin


def camera_to_agent_calibration(
    json_record: JSONRecord,
    *,
    calibration_id: str,
    camera_frame: str,
    agent_frame: str,
) -> tuple[CalibrationDescriptor, SupervisionOrigin]:
    mapping = require_mapping(json_record.value, description=calibration_id)
    rotation, translation = transform_fields(mapping)
    lidar_to_camera = rigid_transform_from_raw(
        rotation,
        translation,
        description=f"{calibration_id}:published_lidar_to_camera",
        raw_provenance=json_record.provenance,
    )
    camera_to_lidar = invert_transform(lidar_to_camera.matrix)
    descriptor = CalibrationDescriptor(
        calibration_id=calibration_id,
        source_frame=camera_frame,
        target_frame=agent_frame,
        transform_4x4=matrix_to_tuple(camera_to_lidar),
        calibration_method=(
            f"inverse of {lidar_to_camera.method}; published direction is lidar->camera"
        ),
        calibration_timestamp=None,
        is_static=True,
        nominal_accuracy=None,
        covariance_6x6=None,
        covariance_known=False,
        source_reference=json_record.provenance,
    )
    return descriptor, lidar_to_camera.supervision_origin


def non_se3_calibration_provenance(
    json_record: JSONRecord, *, description: str
) -> ProvenanceRef:
    mapping = require_mapping(json_record.value, description=description)
    rotation, translation = transform_fields(mapping)
    raw_rotation, raw_translation = _finite_rotation_translation(
        rotation, translation, description=description
    )
    singular_values = np.linalg.svd(raw_rotation, compute_uv=False)
    note = json.dumps(
        {
            "description": description,
            "determinant": float(np.linalg.det(raw_rotation)),
            "graph_eligible_se3": False,
            "max_singular_value_residual": float(
                np.max(np.abs(singular_values - 1.0))
            ),
            "published_direction": "lidar_to_camera",
            "rotation": raw_rotation.tolist(),
            "translation": raw_translation.tolist(),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return ProvenanceRef(
        source_id=f"{json_record.provenance.source_id}.non_se3_matrix",
        uri=json_record.provenance.uri,
        revision=json_record.provenance.revision,
        sha256=json_record.provenance.sha256,
        note=note,
    )


def camera_intrinsic(json_record: JSONRecord) -> tuple[tuple[float, float, float], ...]:
    mapping = require_mapping(json_record.value, description="DAIR camera intrinsic")
    matrix = np.asarray(mapping.get("cam_K"), dtype=np.float64)
    if matrix.shape == (9,):
        matrix = matrix.reshape(3, 3)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise AdapterValidationError("DAIR cam_K is not a finite 3x3 intrinsic")
    return tuple(tuple(float(value) for value in row) for row in matrix)


def camera_distortion_sidecar(
    json_record: JSONRecord,
    *,
    observation_id: str,
) -> ProvenanceRef:
    """Preserve DAIR ``cam_D`` without assuming a raw/rectified pixel domain."""

    mapping = require_mapping(json_record.value, description="DAIR camera intrinsic")
    raw = mapping.get("cam_D")
    if raw is None:
        model = CameraDistortionModel.NOT_PUBLISHED
        coefficients: tuple[float, ...] = ()
        names: tuple[str, ...] = ()
    else:
        values = np.asarray(raw, dtype=np.float64).reshape(-1)
        if values.shape != (5,) or not np.isfinite(values).all():
            raise AdapterValidationError(
                "DAIR cam_D must be five finite OpenCV coefficients"
            )
        model = CameraDistortionModel.OPENCV_BROWN_CONRADY_5
        coefficients = tuple(float(value) for value in values)
        names = ("k1", "k2", "p1", "p2", "k3")
    return camera_distortion_provenance(
        CameraDistortionDescriptor(
            observation_id=observation_id,
            distortion_model=model,
            coefficients=coefficients,
            coefficient_names=names,
            pixel_domain_state=CameraPixelDomainState.UNKNOWN,
            correction_applied_by_adapter=False,
            upstream_reference=json_record.provenance,
        )
    )


def camera_geometry_sidecar(
    extrinsic_record: JSONRecord,
    *,
    observation_id: str,
    camera_frame_id: str,
) -> ProvenanceRef:
    """Declare the official DAIR LiDAR-to-OpenCV-optical camera basis."""

    return camera_geometry_provenance(
        CameraGeometryDescriptor(
            observation_id=observation_id,
            optical_convention=CameraOpticalConvention.OPENCV_PINHOLE_XYZ,
            optical_to_sensor_basis=(
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 1.0),
            ),
            physical_sensor_frame_id=camera_frame_id,
            derivation_method=(
                "identity basis: the official DAIR-family lidar_to_camera or "
                "virtuallidar_to_camera calibration targets OpenCV optical "
                "coordinates (x right, y down, z forward)"
            ),
            upstream_reference=extrinsic_record.provenance,
        )
    )


def native_annotation_stream_sidecar(
    *,
    metadata_root: Path,
    dataset_root: Path,
    dataset_id: str,
    record: Mapping[str, Any],
    label_path_key: str,
    source_id: str,
    observation_id: str,
    source_agent_id: str,
    source_sensor_id: str,
    modality: SensorModality,
    coordinate_frame_id: str,
    annotation_timestamp_native: str | None,
    annotation_timestamp_seconds: float | None,
    ground_truth_state: GroundTruthState = GroundTruthState.AVAILABLE,
    unavailable_reference: ProvenanceRef | None = None,
) -> ProvenanceRef:
    """Build one observation-bound native label-stream reference.

    Available streams are opened while adapting so the sidecar authenticates
    the exact label bytes and row count. Hidden/unreleased streams remain
    explicit but never expose or invent a payload reference.
    """

    if ground_truth_state is GroundTruthState.AVAILABLE:
        relative = record.get(label_path_key)
        if not isinstance(relative, str) or not relative:
            raise AdapterValidationError(
                f"DAIR-family record lacks {label_path_key} for selected "
                f"{modality.value} observation"
            )
        label_record = load_json_record(
            metadata_root / relative,
            dataset_root=dataset_root,
            dataset_id=dataset_id,
            source_id=source_id,
        )
        rows = require_list(
            label_record.value,
            description=f"{dataset_id} {modality.value}-time native labels",
        )
        upstream = label_record.provenance
        label_data_ref = upstream.uri
        label_sha256 = upstream.sha256
        row_count = len(rows)
    else:
        if unavailable_reference is None:
            raise AdapterValidationError(
                "Unavailable native annotation stream requires provenance"
            )
        upstream = unavailable_reference
        label_data_ref = None
        label_sha256 = None
        row_count = None
    temporal_basis = (
        NativeAnnotationTemporalBasis.IMAGE_CAPTURE
        if modality is SensorModality.CAMERA
        else NativeAnnotationTemporalBasis.POINT_CLOUD_CAPTURE
    )
    intended_use = (
        NativeAnnotationUse.CAMERA_OVERLAY
        if modality is SensorModality.CAMERA
        else NativeAnnotationUse.DEFAULT_MODEL_TARGET
    )
    return native_annotation_stream_provenance(
        NativeAnnotationStreamDescriptor(
            observation_id=observation_id,
            dataset_id=dataset_id,
            source_agent_id=source_agent_id,
            source_sensor_id=source_sensor_id,
            modality=modality,
            coordinate_frame_id=coordinate_frame_id,
            annotation_timestamp_native=annotation_timestamp_native,
            annotation_timestamp_seconds=annotation_timestamp_seconds,
            temporal_basis=temporal_basis,
            intended_use=intended_use,
            ground_truth_state=ground_truth_state,
            label_data_ref=label_data_ref,
            label_sha256=label_sha256,
            annotation_row_count=row_count,
            upstream_reference=upstream,
        )
    )


def _verified_native_annotation_rows(
    observation: SensorObservation,
    *,
    payload_root: Path,
) -> tuple[NativeAnnotationStreamDescriptor, Path, list[Any]]:
    descriptor = native_annotation_stream_from_observation(observation)
    if descriptor.ground_truth_state is not GroundTruthState.AVAILABLE:
        raise AdapterValidationError(
            "Native annotation stream is unavailable: "
            f"{descriptor.ground_truth_state.value}"
        )
    assert descriptor.label_data_ref is not None
    assert descriptor.label_sha256 is not None
    root = Path(payload_root).resolve()
    relative = Path(*descriptor.label_data_ref.split("/"))
    if relative.is_absolute() or not descriptor.label_data_ref:
        raise AdapterValidationError(
            "Native annotation stream label reference is not root-relative"
        )
    label_path = (root / relative).resolve()
    try:
        label_path.relative_to(root)
    except ValueError as error:
        raise AdapterValidationError(
            "Native annotation stream label reference escapes the payload root"
        ) from error
    if not label_path.is_file() or label_path.stat().st_size <= 0:
        raise AdapterValidationError(
            f"Native annotation stream label payload is absent/empty: {label_path}"
        )
    if file_sha256(label_path) != descriptor.label_sha256:
        raise AdapterValidationError(
            "Native annotation stream label bytes differ from the authenticated sidecar"
        )
    try:
        raw_value = json.loads(label_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise AdapterValidationError(
            f"Cannot parse native annotation stream {label_path}"
        ) from error
    rows = require_list(raw_value, description="native annotation stream labels")
    if len(rows) != descriptor.annotation_row_count:
        raise AdapterValidationError(
            "Native annotation row count differs from the authenticated sidecar"
        )
    return descriptor, label_path, rows


def _native_local_annotation(
    row: Mapping[str, Any],
    *,
    descriptor: NativeAnnotationStreamDescriptor,
    scene_key: str,
    row_index: int,
) -> LocalObjectAnnotation:
    track_id = row.get("track_id")
    return local_annotation_from_row(
        row,
        dataset_id=descriptor.dataset_id,
        scene_key=f"{scene_key}:{descriptor.temporal_basis.value}",
        row_index=row_index,
        frame_id=descriptor.coordinate_frame_id,
        timestamp=descriptor.annotation_timestamp_seconds,
        source_agent_id=descriptor.source_agent_id,
        source_sensor_id=descriptor.source_sensor_id,
        source=descriptor.upstream_reference,
        track_id=(
            str(track_id)
            if track_id not in (None, "", "-1", -1)
            else None
        ),
    )


def native_annotations_for_observation(
    observation: SensorObservation,
    *,
    payload_root: Path,
    scene_key: str,
) -> tuple[LocalObjectAnnotation, ...]:
    """Load and strictly verify native labels bound to one DAIR-family sensor.

    This remains the fail-closed accessor for supervision.  The separate
    visual-QA audit accessor can quarantine malformed rows, but never promotes
    them into camera supervision or ``AgentFrame.local_objects``.
    """

    descriptor, _label_path, rows = _verified_native_annotation_rows(
        observation,
        payload_root=payload_root,
    )
    labels: list[LocalObjectAnnotation] = []
    for row_index, raw in enumerate(rows):
        row = require_mapping(raw, description="native annotation stream row")
        labels.append(
            _native_local_annotation(
                row,
                descriptor=descriptor,
                scene_key=scene_key,
                row_index=row_index,
            )
        )
    return tuple(labels)


def _json_safe_native_field(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe_native_field(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe_native_field(item) for item in value]
    return str(value)


def _native_image_box_2d(
    row: Mapping[str, Any],
    *,
    annotation: LocalObjectAnnotation,
    row_index: int,
) -> NativeImageBox2D:
    raw_box = require_mapping(
        row.get("2d_box"), description="native camera annotation 2d_box"
    )
    try:
        bounds = tuple(
            float(raw_box[key]) for key in ("xmin", "ymin", "xmax", "ymax")
        )
    except (KeyError, TypeError, ValueError) as error:
        raise AdapterValidationError(
            "Malformed native camera annotation 2d_box"
        ) from error
    if any(not math.isfinite(value) for value in bounds):
        raise AdapterValidationError(
            "Native camera annotation 2d_box contains NaN or infinity"
        )
    xmin, ymin, xmax, ymax = bounds
    if xmax <= xmin or ymax <= ymin:
        raise AdapterValidationError(
            "Native camera annotation 2d_box has non-positive area"
        )
    object_id = annotation.object_id or annotation.annotation_uid
    return NativeImageBox2D(
        source_row_index=row_index,
        annotation_uid=annotation.annotation_uid,
        object_id=object_id,
        raw_class=annotation.raw_class,
        canonical_class=annotation.canonical_class,
        bounds_xyxy=(xmin, ymin, xmax, ymax),
        occluded_state=row.get("occluded_state"),
        truncated_state=row.get("truncated_state"),
    )


def audit_native_annotations_for_observation(
    observation: SensorObservation,
    *,
    payload_root: Path,
    scene_key: str,
) -> NativeAnnotationAudit:
    """Audit an authenticated camera stream without hiding invalid raw rows.

    File, digest, row-count, and sidecar failures remain fatal.  Only an
    individually malformed annotation row is quarantined from the diagnostic
    raster and returned as explicit evidence.  This function is visual-QA
    only; the strict supervision accessor above retains its original behavior.
    """

    descriptor, label_path, rows = _verified_native_annotation_rows(
        observation,
        payload_root=payload_root,
    )
    accepted: list[LocalObjectAnnotation] = []
    accepted_image_boxes: list[NativeImageBox2D] = []
    rejected: list[Mapping[str, Any]] = []
    rejected_image_boxes: list[Mapping[str, Any]] = []
    for row_index, raw in enumerate(rows):
        try:
            row = require_mapping(raw, description="native annotation stream row")
            annotation = _native_local_annotation(
                row,
                descriptor=descriptor,
                scene_key=scene_key,
                row_index=row_index,
            )
            accepted.append(annotation)
        except AdapterValidationError as error:
            row = raw if isinstance(raw, Mapping) else {}
            source_uri = descriptor.upstream_reference.uri
            rejected.append(
                {
                    "code": "invalid_native_camera_annotation_row",
                    "source_row_index": row_index,
                    "source_uri": (
                        None if source_uri is None else f"{source_uri}#/{row_index}"
                    ),
                    "raw_class": str(row.get("type", "unknown")),
                    "native_id": _json_safe_native_field(
                        row.get("id", row.get("token"))
                    ),
                    "track_id": _json_safe_native_field(row.get("track_id")),
                    "3d_dimensions": _json_safe_native_field(
                        row.get("3d_dimensions")
                    ),
                    "3d_location": _json_safe_native_field(
                        row.get("3d_location")
                    ),
                    "rotation": _json_safe_native_field(row.get("rotation")),
                    "reason": str(error),
                    "disposition": "quarantined_from_visual_overlay_and_training",
                    "training_eligible": False,
                }
            )
            continue
        try:
            accepted_image_boxes.append(
                _native_image_box_2d(
                    row,
                    annotation=annotation,
                    row_index=row_index,
                )
            )
        except AdapterValidationError as error:
            source_uri = descriptor.upstream_reference.uri
            rejected_image_boxes.append(
                {
                    "code": "invalid_native_camera_2d_box",
                    "source_row_index": row_index,
                    "source_uri": (
                        None if source_uri is None else f"{source_uri}#/{row_index}"
                    ),
                    "annotation_uid": annotation.annotation_uid,
                    "object_id": annotation.object_id or annotation.annotation_uid,
                    "raw_class": annotation.raw_class,
                    "2d_box": _json_safe_native_field(row.get("2d_box")),
                    "reason": str(error),
                    "disposition": "quarantined_from_native_2d_overlay",
                    "training_eligible": False,
                }
            )
    if len(accepted) + len(rejected) != len(rows):
        raise AdapterValidationError(
            "Native annotation audit did not account for every authenticated row"
        )
    return NativeAnnotationAudit(
        annotations=tuple(accepted),
        image_boxes=tuple(accepted_image_boxes),
        rejected_rows=tuple(rejected),
        rejected_image_boxes=tuple(rejected_image_boxes),
        total_row_count=len(rows),
        label_path=label_path,
    )


def sensor_observation(
    *,
    dataset_root: Path,
    dataset_id: str,
    observation_id: str,
    sensor_id: str,
    agent_id: str,
    modality: SensorModality,
    payload_path: Path,
    frame_id: str,
    synchronization: SynchronizationDescriptor,
    metadata_provenance: ProvenanceRef,
    intrinsic: tuple[tuple[float, float, float], ...] | None = None,
    extrinsic: CalibrationDescriptor | None = None,
    additional_provenance: tuple[ProvenanceRef, ...] = (),
    image_size: tuple[int | None, int | None] = (None, None),
    metadata_mask_updates: Mapping[str, bool] | None = None,
) -> SensorObservation:
    require_payload(payload_path, modality.value, dataset_id=dataset_id)
    height, width = image_size
    payload = ProvenanceRef(
        source_id=f"{dataset_id}.raw_{modality.value}",
        uri=raw_ref(dataset_root, payload_path, dataset_id=dataset_id),
    )
    metadata_mask = {
        "native_timestamp_identity_retained_in_scene_provenance": True,
        "payload_bytes_loaded_by_adapter": False,
        "calibration_covariance_known": False,
    }
    if metadata_mask_updates:
        metadata_mask.update(metadata_mask_updates)
    return SensorObservation(
        observation_id=observation_id,
        sensor_id=sensor_id,
        agent_id=agent_id,
        modality=modality,
        data_ref=raw_ref(dataset_root, payload_path, dataset_id=dataset_id),
        frame_id=frame_id,
        synchronization=synchronization,
        descriptor=SensorDescriptor(
            image_height=height,
            image_width=width,
            point_feature_schema=None,
            metadata_mask=metadata_mask,
        ),
        intrinsic=intrinsic,
        extrinsic_sensor_to_agent=extrinsic,
        unsafe_or_opaque_metadata_encoding=None,
        provenance=(payload, metadata_provenance) + additional_provenance,
    )


_CANONICAL_CLASSES = {
    "car": "vehicle.car",
    "van": "vehicle.van",
    "truck": "vehicle.truck",
    "bus": "vehicle.bus",
    "pedestrian": "vulnerable_road_user.pedestrian",
    "cyclist": "vulnerable_road_user.cyclist",
    "motorcyclist": "vulnerable_road_user.motorcyclist",
    "tricyclist": "vulnerable_road_user.tricyclist",
    "barrowlist": "vulnerable_road_user.barrowlist",
    "unknowns_movable": "dynamic_object.unknown_movable",
}


def canonical_class(raw_class: str) -> str:
    return _CANONICAL_CLASSES.get(raw_class.lower(), f"unmapped.{raw_class.lower()}")


def annotation_box(record: Mapping[str, Any], *, frame_id: str) -> Box3D:
    if record.get("rotation") is not None:
        dimensions = require_mapping(record.get("3d_dimensions"), description="3d_dimensions")
        location = require_mapping(record.get("3d_location"), description="3d_location")
        try:
            size = tuple(float(dimensions[key]) for key in ("l", "w", "h"))
            center = tuple(float(location[key]) for key in ("x", "y", "z"))
        except (KeyError, TypeError, ValueError) as error:
            raise AdapterValidationError("Malformed DAIR 3D annotation row") from error
        try:
            yaw = float(record["rotation"])
        except (TypeError, ValueError) as error:
            raise AdapterValidationError("Malformed DAIR rotation value") from error
    else:
        # The released cooperative world labels contain native boxes for which
        # the scalar yaw is absent but all eight world corners are present.
        # The pinned DAIR Label oracle treats world_8_points as authoritative.
        # Recover only the observed Z-yaw from the two length-direction edges;
        # do not invent roll/pitch from small corner serialization noise.
        corners = np.asarray(record.get("world_8_points"), dtype=np.float64)
        if corners.shape != (8, 3) or not np.isfinite(corners).all():
            raise AdapterValidationError(
                "DAIR annotation lacks both scalar rotation and valid world_8_points"
            )
        length_vectors = np.stack(
            (
                corners[0] - corners[3],
                corners[1] - corners[2],
                corners[4] - corners[7],
                corners[5] - corners[6],
            )
        )
        width_vectors = np.stack(
            (
                corners[0] - corners[1],
                corners[3] - corners[2],
                corners[4] - corners[5],
                corners[7] - corners[6],
            )
        )
        height_vectors = corners[4:8] - corners[:4]
        vector = np.mean(length_vectors, axis=0)
        if np.linalg.norm(vector[:2]) <= 1e-9:
            raise AdapterValidationError(
                "DAIR world_8_points have no recoverable horizontal length direction"
            )
        size = (
            float(np.mean(np.linalg.norm(length_vectors, axis=1))),
            float(np.mean(np.linalg.norm(width_vectors, axis=1))),
            float(np.mean(np.linalg.norm(height_vectors, axis=1))),
        )
        center = tuple(float(value) for value in np.mean(corners, axis=0))
        yaw = math.atan2(float(vector[1]), float(vector[0]))
    if any(not math.isfinite(value) for value in (*size, *center, yaw)):
        raise AdapterValidationError("DAIR annotation contains NaN or infinity")
    if any(value <= 0 for value in size):
        raise AdapterValidationError("DAIR annotation has non-positive dimensions")
    half = yaw / 2.0
    return Box3D(
        center_xyz=center,
        size_lwh=size,
        orientation=Orientation3D(
            quaternion_xyzw=(0.0, 0.0, math.sin(half), math.cos(half)),
            roll_pitch_yaw=(0.0, 0.0, yaw),
            observed_dof_mask=(False, False, True),
        ),
        frame_id=frame_id,
    )


def annotation_supervision_origin(record: Mapping[str, Any]) -> SupervisionOrigin:
    return (
        SupervisionOrigin.NATIVE
        if record.get("rotation") is not None
        else SupervisionOrigin.DERIVED_GEOMETRY
    )


def annotation_row_provenance(
    source: ProvenanceRef,
    *,
    row_index: int,
    record: Mapping[str, Any],
    source_agent_id: str,
) -> ProvenanceRef:
    uri = None if source.uri is None else f"{source.uri}#/{row_index}"
    retained = {
        key: record[key]
        for key in (
            "type",
            "occluded_state",
            "truncated_state",
            "alpha",
            "track_id",
            "token",
        )
        if key in record
    }
    retained["source_agent_id"] = source_agent_id
    retained["source_row_index"] = row_index
    retained["orientation_source"] = (
        "native_rotation"
        if record.get("rotation") is not None
        else "deterministic_center_size_yaw_from_native_world_8_points"
    )
    return ProvenanceRef(
        source_id=f"{source.source_id}.row",
        uri=uri,
        revision=source.revision,
        sha256=source.sha256,
        note=json.dumps(retained, sort_keys=True, separators=(",", ":")),
    )


def world_object_from_annotation(
    record: Mapping[str, Any],
    *,
    dataset_id: str,
    scene_key: str,
    row_index: int,
    frame_id: str,
    timestamp: float | None,
    source_agent_id: str,
    source: ProvenanceRef,
    track_id: str | None = None,
) -> WorldObject:
    raw_class = str(record.get("type", "unknown"))
    row_source = annotation_row_provenance(
        source,
        row_index=row_index,
        record=record,
        source_agent_id=source_agent_id,
    )
    occluded_raw = record.get("occluded_state")
    truncated_raw = record.get("truncated_state")
    try:
        occluded = int(occluded_raw) > 0 if occluded_raw is not None else None
    except (TypeError, ValueError):
        occluded = None
    return WorldObject(
        object_uid=f"{dataset_id}:object:{scene_key}:{source_agent_id}:{row_index}",
        dataset_object_id=(
            str(record.get("id", record.get("token")))
            if record.get("id", record.get("token")) is not None
            else None
        ),
        track_id=track_id,
        raw_class=raw_class,
        canonical_class=canonical_class(raw_class),
        canonical_parent="dynamic_object",
        box3d=annotation_box(record, frame_id=frame_id),
        box_timestamp=timestamp,
        velocity=None,
        acceleration=None,
        state={
            "raw_occluded_state": str(occluded_raw) if occluded_raw is not None else None,
            "raw_truncated_state": str(truncated_raw) if truncated_raw is not None else None,
            "raw_alpha": str(record["alpha"]) if record.get("alpha") is not None else None,
            "source_agent_id": source_agent_id,
            "source_row_index": row_index,
            "raw_world_8_points": record.get("world_8_points"),
            "native_tracking_fields": {
                key: record[key]
                for key in (
                    "token",
                    "track_id",
                    "from_side",
                    "veh_frame_id",
                    "veh_pointcloud_timestamp",
                    "veh_token",
                    "veh_track_id",
                    "inf_frame_id",
                    "inf_pointcloud_timestamp",
                    "inf_token",
                    "inf_track_id",
                )
                if key in record
            },
        },
        visibility={
            source_agent_id: VisibilityState(occluded=occluded)
        } if occluded is not None else {},
        annotation_quality=None,
        source_annotation_id=str(row_index),
        supervision_origin=annotation_supervision_origin(record),
        provenance=(row_source,),
    )


def local_annotation_from_row(
    record: Mapping[str, Any],
    *,
    dataset_id: str,
    scene_key: str,
    row_index: int,
    frame_id: str,
    timestamp: float | None,
    source_agent_id: str,
    source_sensor_id: str,
    source: ProvenanceRef,
    track_id: str | None = None,
) -> LocalObjectAnnotation:
    raw_class = str(record.get("type", "unknown"))
    row_source = annotation_row_provenance(
        source,
        row_index=row_index,
        record=record,
        source_agent_id=source_agent_id,
    )
    native_id = record.get("id", record.get("token"))
    return LocalObjectAnnotation(
        annotation_uid=f"{dataset_id}:local:{scene_key}:{source_agent_id}:{row_index}",
        source_agent_id=source_agent_id,
        object_id=str(native_id) if native_id is not None else None,
        track_id=track_id,
        raw_class=raw_class,
        canonical_class=canonical_class(raw_class),
        box3d=annotation_box(record, frame_id=frame_id),
        timestamp=timestamp,
        source_sensor_id=source_sensor_id,
        source_annotation_id=str(row_index),
        supervision_origin=annotation_supervision_origin(record),
        provenance=(row_source,),
    )


def intrinsic_image_size(json_record: JSONRecord) -> tuple[int | None, int | None]:
    mapping = require_mapping(json_record.value, description="DAIR camera intrinsic")
    height = mapping.get("height")
    width = mapping.get("width")
    return (
        int(height) if isinstance(height, int) and height > 0 else None,
        int(width) if isinstance(width, int) and width > 0 else None,
    )


__all__ = [
    "BOUNDED_ROTATION_SINGULAR_VALUE_RESIDUAL",
    "DAIR_REFERENCE_COMMIT",
    "DAIR_REFERENCE_URL",
    "DAIR_SEQ_REFERENCE_COMMIT",
    "DAIR_SEQ_REFERENCE_URL",
    "JSONRecord",
    "NativeAnnotationAudit",
    "NativeImageBox2D",
    "RigidTransformResult",
    "annotation_box",
    "annotation_supervision_origin",
    "audit_native_annotations_for_observation",
    "calibration_from_json",
    "camera_distortion_sidecar",
    "camera_geometry_sidecar",
    "camera_intrinsic",
    "camera_to_agent_calibration",
    "canonical_class",
    "frame_id_from_side_record",
    "index_side_records",
    "intrinsic_image_size",
    "load_json_record",
    "local_annotation_from_row",
    "native_annotation_stream_sidecar",
    "native_annotations_for_observation",
    "non_se3_calibration_provenance",
    "published_timestamp_seconds",
    "require_list",
    "require_mapping",
    "rigid_transform_from_raw",
    "sensor_observation",
    "synchronization_descriptor",
    "timestamp_identity",
    "transform_fields",
    "world_object_from_annotation",
]
