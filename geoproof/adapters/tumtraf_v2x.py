"""Dataset Contract v1.5 adapter for the frozen v1.4.1 TUMTraf scene payload."""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence
from zipfile import ZipFile

import numpy as np

from geoproof.adapters.dair_family import rigid_transform_from_raw
from geoproof.adapters.opencood_family import derive_capabilities, raw_ref, require_payload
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
from geoproof.contracts.serialization import canonical_json_bytes, file_sha256
from geoproof.contracts.v1_4_1 import (
    AgentAvailability,
    AgentFrame,
    AgentRole,
    AnnotationCount,
    AnnotationPolicy,
    AnnotationScope,
    AnnotationUnit,
    Box3D,
    CalibrationDescriptor,
    ClassScope,
    ClassScopeStatus,
    CooperationMode,
    CooperativeScene,
    DatasetVariantProvenance,
    DerivedObservation,
    EvaluationProtocol,
    GroundTruthAvailability,
    GroundTruthState,
    IntegrityClassification,
    IntegrityException,
    ManifestRecordGranularity,
    MapContext,
    MapFeature,
    Orientation3D,
    PayloadRootOverride,
    ProvenanceRef,
    RawLayoutVariant,
    ReceiverSourceKind,
    ReviewStatus,
    SceneProvenance,
    SensorDescriptor,
    SensorModality,
    SensorObservation,
    SupervisionOrigin,
    SynchronizationDescriptor,
    TemporalRegime,
    TransformEdge,
    TransformGraphSnapshot,
    VisibilityState,
    WorldObject,
)
from geoproof.data.layouts import RawLayoutRegistry
from geoproof.data.receivers import select_explicit_receiver
from geoproof.data.splits import native_directory_split
from geoproof.exceptions import AdapterValidationError
from geoproof.geometry.se3 import (
    as_transform,
    compose_transforms,
    matrix_to_tuple,
)
from geoproof.overlays.engine import OverlayBundle

ADAPTER_ID = "geoproof.adapters.tumtraf_v2x.TUMTrafV2XAdapter"
ADAPTER_VERSION = "1.3.0"
IDENTITY_POLICY_MINIMUM_ADAPTER_VERSION = "1.1.0"
EMPTY_NATIVE_OBJECT_KEY_POLICY_ID = (
    "geoproof-tumtraf-empty-native-object-key-nullable-identity-v1"
)
LITERAL_SLASH_P_NATIVE_OBJECT_KEY_POLICY_ID = (
    "geoproof-tumtraf-literal-slash-p-native-object-key-nullable-identity-v1"
)
IDENTITY_COMPATIBILITY_POLICY_IMPLEMENTATION_VERSION = "1.0.0"
EMPTY_NATIVE_OBJECT_KEY_POLICY_SHA256 = (
    "8d45434eaa1a4f42e193fe2583f1079b561415d45b55ef9aeb453088a1938054"
)
LITERAL_SLASH_P_NATIVE_OBJECT_KEY_POLICY_SHA256 = (
    "dc968f6cad0f7c0ed3ffe1110dc1777c16e1f19a093d6d0ee4841ac03c0fb769"
)
IMPOSSIBLE_CUBOID_QUARANTINE_POLICY_ID = (
    "geoproof-tumtraf-impossible-cuboid-quarantine-v1"
)
IMPOSSIBLE_CUBOID_QUARANTINE_POLICY_SHA256 = (
    "3707f983b776fcbeda6efd665873a0697f10635bdc73e8a48c7df57b18927bac"
)
IMPOSSIBLE_CUBOID_QUARANTINE_IMPLEMENTATION_VERSION = "1.0.0"
IMPOSSIBLE_CUBOID_QUARANTINE_MINIMUM_ADAPTER_VERSION = "1.3.0"
LAYOUT_ID = "tumtraf_v2x.r4.raw_openlabel_with_official_aux.v1"
VARIANT = "full_raw_openlabel"
DEVKIT_URL = "https://github.com/tum-traffic-dataset/tum-traffic-dataset-dev-kit"
DEVKIT_COMMIT = "efa1963dd64277ac9de9251e449bdc1f47e765b1"
COOPDET3D_URL = "https://github.com/tum-traffic-dataset/coopdet3d"
COOPDET3D_COMMIT = "85d1216d7d6930a33d78f89d8a69dddedf8ee15f"
COOPDET3D_CONVERTER_PATH = "tools/data_converter/tumtraf_v2x_converter.py"
COOPDET3D_CONVERTER_SHA256 = (
    "e5ebec607681e7c569a96b9a3d46105e45457fb73c4412fbe207a1848666be48"
)

INFRASTRUCTURE_AGENT = "s110_infrastructure"
VEHICLE_AGENT = "vehicle"
INFRASTRUCTURE_LIDAR = "s110_lidar_ouster_south"
VEHICLE_LIDAR = "vehicle_lidar_robosense"
REGISTERED_LIDAR = "s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered"
S110_BASE_FRAME = "s110_base"
CAMERAS = (
    "s110_camera_basler_south1_8mm",
    "s110_camera_basler_south2_8mm",
    "s110_camera_basler_north_8mm",
    "s110_camera_basler_east_8mm",
    "vehicle_camera_basler_16mm",
)
INFRASTRUCTURE_CAMERAS = CAMERAS[:4]
PHYSICAL_LIDARS = (VEHICLE_LIDAR, INFRASTRUCTURE_LIDAR)
EXPECTED_POINT_CLOUDS = frozenset((*PHYSICAL_LIDARS, REGISTERED_LIDAR))
LABEL_STREAM = REGISTERED_LIDAR

# These four matrices are copied exactly from the R4 converter at the pinned
# CoopDet3D commit.  They are intentionally *not* TransformGraph edges or
# accepted training calibration.  The converter omits the east camera, mixes
# inconsistent intrinsic matrices for three infrastructure views, and does not
# establish whether the released JPEGs are raw or rectified.  They therefore
# exist only to drive labelled live A/B diagnostic panels.
_COOPDET3D_R4_DIAGNOSTIC_PROJECTIONS = {
    "s110_camera_basler_south1_8mm": (
        "infralidar2s1image",
        INFRASTRUCTURE_LIDAR,
        (
            (1279.275240545117, -862.9254609474538, -443.6558546306608, -16164.33175985643),
            (-57.00793327192514, -67.92432779187584, -1461.785310749125, -806.9258947569469),
            (0.7901272773742676, 0.3428181111812592, -0.508108913898468, 3.678680419921875),
        ),
    ),
    "s110_camera_basler_south2_8mm": (
        "infralidar2s2image",
        INFRASTRUCTURE_LIDAR,
        (
            (1546.63215008, -436.92407115, -295.58362676, 1319.79271737),
            (93.20805656, 47.90351592, -1482.13403199, 687.84781276),
            (0.73326062, 0.59708904, -0.32528854, -1.30114325),
        ),
    ),
    "s110_camera_basler_north_8mm": (
        "infralidar2n1image",
        INFRASTRUCTURE_LIDAR,
        (
            (-185.2891049687059, -1504.063395597006, -525.9215327879701, -23336.12843138125),
            (-240.2665682659353, 220.6722195428702, -1567.287260600104, 6362.243306159624),
            (0.6863989233970642, -0.4493367969989777, -0.5717979669570923, -6.750176429748535),
        ),
    ),
    "vehicle_camera_basler_16mm": (
        "vehiclelidar2image",
        VEHICLE_LIDAR,
        (
            (1019.929965441548, -2613.286262078907, 184.6794570200418, 370.7180273597151),
            (589.8963703919744, -24.09642935106967, -2623.908527352794, -139.3143336725661),
            (0.9841844439506531, 0.1303769648075104, 0.1199281811714172, -0.1664766669273376),
        ),
    ),
}

_AUXILIARY_FILES = {
    "s110_camera_basler_south1_8mm": "calib/s110_camera_basler_south1_8mm_R4.json",
    "s110_camera_basler_south2_8mm": "calib/s110_camera_basler_south2_8mm.json",
    "s110_camera_basler_east_8mm": "calib/s110_camera_basler_east_8mm.json",
    "s110_camera_basler_north_8mm": "calib/s110_camera_basler_north_8mm.json",
    "vehicle_camera_basler_16mm": "calib/vehicle_camera_basler_16mm.json",
    "s110_lidar_ouster_south": "calib/s110_lidar_ouster_south.json",
    "vehicle_lidar_robosense": "calib/vehicle_lidar_robosense.json",
}
_TIMESTAMPED_NAME = re.compile(
    r"^(?P<seconds>\d+)_(?P<nanoseconds>\d{9})_(?P<sensor>.+)\.(?P<suffix>jpg|pcd|json)$"
)
_NATIVE_OBJECT_UUID = re.compile(
    r"^[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$"
)
_NATIVE_OBJECT_UNSIGNED_INTEGER = re.compile(r"^(?:0|[1-9][0-9]*)$")
_CANONICAL_ANNOTATION_ROW_BOOKKEEPING_UID = re.compile(
    r"^.+:canonical-annotation-row:[0-9a-f]{64}$"
)
_LITERAL_SLASH_P_SOURCE_PATH = (
    "train/labels_point_clouds/"
    "s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered/"
    "1688626665_840824028_"
    "s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered.json"
)
_LITERAL_SLASH_P_SOURCE_SHA256 = (
    "83e869de87ef27563abba1130cdb75c988529c2be6c76fbaeb412de9cd40057d"
)
_LITERAL_SLASH_P_FRAME_KEY = "28"
_LITERAL_SLASH_P_NATIVE_NAME = "TRAILER_/p"
_IMPOSSIBLE_CUBOID_ROW_SELECTORS = (
    {
        "dataset_root_relative_source_artifact": (
            "train/labels_point_clouds/"
            "s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered/"
            "1688626046_047552884_"
            "s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered.json"
        ),
        "raw_file_sha256": (
            "a9c67b4aef0cd2bea136f027c5b4961b15a5498d58c91fcaa1831d981cb82c25"
        ),
        "openlabel_frame_key": "0",
        "native_object_map_key_exact_lexeme": (
            "b9ad18be-ef11-406e-b9b0-f21bdae0ba95"
        ),
        "native_class": "TRAILER",
        "native_name": "TRAILER_b9ad18be",
        "native_cuboid_val": (
            30.994583488943846,
            -44.48804341342995,
            -42161.55170829992,
            0.0,
            0.0,
            -0.6131168519734338,
            0.7899922314973651,
            5.53,
            2.06,
            1.85,
        ),
    },
    {
        "dataset_root_relative_source_artifact": (
            "train/labels_point_clouds/"
            "s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered/"
            "1688626890_140238582_"
            "s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered.json"
        ),
        "raw_file_sha256": (
            "ed2b0242a449f305ec1ee104555f03116787dd3993dd0db653605c5836a7fed1"
        ),
        "openlabel_frame_key": "1",
        "native_object_map_key_exact_lexeme": (
            "f431be72-83ee-49d5-bb53-6131074b622b"
        ),
        "native_class": "TRAILER",
        "native_name": "TRAILER_f431be72",
        "native_cuboid_val": (
            19.295567574220524,
            52.08625734061135,
            -27012.081887149154,
            0.0,
            0.0,
            -0.9966256565032349,
            0.08208106236822245,
            8.63,
            3.0918586254119873,
            2.6549556255340576,
        ),
    },
    {
        "dataset_root_relative_source_artifact": (
            "train/labels_point_clouds/"
            "s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered/"
            "1688626890_140238582_"
            "s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered.json"
        ),
        "raw_file_sha256": (
            "ed2b0242a449f305ec1ee104555f03116787dd3993dd0db653605c5836a7fed1"
        ),
        "openlabel_frame_key": "1",
        "native_object_map_key_exact_lexeme": (
            "e7c2037d-2d39-40ad-b956-e9bae67a2ed5"
        ),
        "native_class": "VAN",
        "native_name": "VAN_e7c2037d",
        "native_cuboid_val": (
            19.171565832987163,
            50.161264922232064,
            -9382.821562635958,
            0.0,
            0.0,
            -0.7446431199708593,
            0.6674628258413081,
            4.19,
            2.36,
            2.88,
        ),
    },
)
_MAP_TO_S110_BASE = np.asarray(
    (
        (0.0, 1.0, 0.0, -854.96568588),
        (-1.0, 0.0, 0.0, -631.98486299),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ),
    dtype=np.float64,
)


@dataclass(frozen=True, slots=True)
class TUMTrafAdapterConfig:
    dataset_root: Path
    auxiliary_root: Path
    dataset_root_identity: str
    auxiliary_root_identity: str
    overlays: OverlayBundle

    def __post_init__(self) -> None:
        object.__setattr__(self, "dataset_root", Path(self.dataset_root).resolve())
        object.__setattr__(self, "auxiliary_root", Path(self.auxiliary_root).resolve())
        if not self.dataset_root_identity or not self.auxiliary_root_identity:
            raise AdapterValidationError("TUMTraf raw and auxiliary root identities are mandatory")


@dataclass(frozen=True, slots=True)
class ProjectionDescriptor:
    """An unaccepted non-SE(3) image-projection candidate.

    TUMTraf R4 candidates may be used only for explicitly labelled visual A/B
    diagnostics.  They cannot authorize model input or enter TransformGraph.
    """

    projection_id: str
    source_frame: str
    target_image_frame: str
    matrix_3x4: tuple[tuple[float, float, float, float], ...]
    provenance: ProvenanceRef
    acceptance_state: str = "diagnostic_unaccepted_pending_five_view_live_ab"
    pixel_domain_state: str = CameraPixelDomainState.UNKNOWN.value
    training_eligible: bool = False
    transform_graph_eligible: bool = False

    def __post_init__(self) -> None:
        matrix = np.asarray(self.matrix_3x4, dtype=np.float64)
        if matrix.shape != (3, 4) or not np.isfinite(matrix).all():
            raise AdapterValidationError("TUMTraf projection must be a finite 3x4 matrix")
        if (
            self.acceptance_state
            != "diagnostic_unaccepted_pending_five_view_live_ab"
            or self.pixel_domain_state != CameraPixelDomainState.UNKNOWN.value
            or self.training_eligible
            or self.transform_graph_eligible
        ):
            raise AdapterValidationError(
                "TUMTraf R4 projection candidates must remain diagnostic and unaccepted"
            )


def _coopdet_projection_provenance(sensor_id: str) -> ProvenanceRef:
    try:
        field, source_frame, matrix = _COOPDET3D_R4_DIAGNOSTIC_PROJECTIONS[
            sensor_id
        ]
    except KeyError as error:
        raise AdapterValidationError(
            f"No pinned CoopDet3D R4 projection candidate exists for {sensor_id}"
        ) from error
    note = canonical_json_bytes(
        {
            "acceptance_state": (
                "diagnostic_unaccepted_pending_five_view_live_ab"
            ),
            "dataset_release": "TUMTraf-V2X R4",
            "field": field,
            "matrix_3x4_source_numeric_literals": matrix,
            "source_numpy_dtype": "float32",
            "pixel_domain_state": CameraPixelDomainState.UNKNOWN.value,
            "source_frame": source_frame,
            "source_path": COOPDET3D_CONVERTER_PATH,
            "target_image_frame": sensor_id,
            "training_eligible": False,
            "transform_graph_eligible": False,
        }
    ).decode("utf-8")
    return ProvenanceRef(
        source_id=f"tum-traffic-dataset/coopdet3d.R4.diagnostic_projection.{sensor_id}",
        uri=(
            f"{COOPDET3D_URL}/blob/{COOPDET3D_COMMIT}/"
            f"{COOPDET3D_CONVERTER_PATH}"
        ),
        revision=COOPDET3D_COMMIT,
        sha256=COOPDET3D_CONVERTER_SHA256,
        note=note,
    )


def tumtraf_r4_diagnostic_projection(
    sensor_id: str,
) -> ProjectionDescriptor | None:
    """Return one pinned R4 direct-P diagnostic, or ``None`` for east.

    This is deliberately not a calibration lookup: returned matrices remain
    unaccepted, training-ineligible, and excluded from TransformGraph.
    """

    if sensor_id not in CAMERAS:
        raise AdapterValidationError(f"Unknown TUMTraf R4 camera {sensor_id!r}")
    candidate = _COOPDET3D_R4_DIAGNOSTIC_PROJECTIONS.get(sensor_id)
    if candidate is None:
        return None
    _field, source_frame, matrix = candidate
    return ProjectionDescriptor(
        projection_id=f"{source_frame}_to_{sensor_id}_image",
        source_frame=source_frame,
        target_image_frame=sensor_id,
        matrix_3x4=matrix,
        provenance=_coopdet_projection_provenance(sensor_id),
    )


@dataclass(frozen=True, slots=True)
class _RecordKey:
    split: str
    index: int
    label_path: Path
    reference_filename_timestamp: Decimal
    sequence_uid: str
    frame_index: int


@dataclass(frozen=True, slots=True)
class _AuxiliaryAsset:
    relative_path: str
    path: Path
    sha256: str
    provenance: ProvenanceRef
    value: Mapping[str, Any] | None


@dataclass(frozen=True, slots=True)
class OpenLABELPredictionReadback:
    frame_key: str
    object_id: str
    raw_class: str
    center_xyz: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]
    size_lwh: tuple[float, float, float]
    coordinate_frame_id: str
    reference_timestamp_identity: str


class _DuplicateJSONMemberError(ValueError):
    def __init__(self, key: str) -> None:
        super().__init__(f"duplicate JSON member {key!r}")
        self.key = key


def tumtraf_layout_descriptor() -> RawLayoutVariant:
    return RawLayoutVariant(
        layout_id=LAYOUT_ID,
        dataset_id="TUMTraf-V2X",
        release_id="Release R4 full",
        description=(
            "Immutable R4 split OpenLABEL/named sensor trees supplemented by "
            "digest-pinned official dev-kit calibration and HD-map assets"
        ),
        native_format="ASAM OpenLABEL JSON + named PCD/JPEG streams + official dev-kit JSON/ZIP",
        authoritative_root_roles=("r4_raw_split_tree", "official_auxiliary_calibration_map"),
        detector_version="1.0.0",
        source_reference=ProvenanceRef(
            source_id="tum-traffic-dataset/tum-traffic-dataset-dev-kit",
            uri=DEVKIT_URL,
            revision=DEVKIT_COMMIT,
            note="Raw R4 remains observation/annotation authority; dev-kit supplies only auxiliary calibration/map context",
        ),
    )


def _canonical_class(raw_class: str) -> str:
    return {
        "CAR": "vehicle.car",
        "VAN": "vehicle.van",
        "TRUCK": "vehicle.truck",
        "TRAILER": "vehicle.trailer",
        "BUS": "vehicle.bus",
        "EMERGENCY_VEHICLE": "vehicle.emergency",
        "MOTORCYCLE": "vulnerable_road_user.motorcycle",
        "BICYCLE": "vulnerable_road_user.bicycle",
        "PEDESTRIAN": "vulnerable_road_user.pedestrian",
    }.get(raw_class, f"unmapped.{raw_class.lower()}")


def _scope() -> AnnotationScope:
    raw_classes = (
        "BICYCLE",
        "BUS",
        "CAR",
        "EMERGENCY_VEHICLE",
        "MOTORCYCLE",
        "PEDESTRIAN",
        "TRAILER",
        "TRUCK",
        "VAN",
    )
    classes = tuple(_canonical_class(item) for item in raw_classes)
    return AnnotationScope(
        classes={
            item: ClassScope(
                canonical_class=item,
                status=ClassScopeStatus.EXHAUSTIVE,
                range_m=None,
                notes="Native R4 class string remains separately preserved",
            )
            for item in classes
        },
        ontology_version="geoproof-tumtraf-r4-native-granular-map-v1",
    )


def _timestamp_from_filename(name: str, *, expected_sensor: str | None = None) -> Decimal:
    match = _TIMESTAMPED_NAME.fullmatch(name)
    if match is None:
        raise AdapterValidationError(f"Malformed TUMTraf timestamped filename {name!r}")
    if expected_sensor is not None and match.group("sensor") != expected_sensor:
        raise AdapterValidationError(
            f"TUMTraf filename sensor {match.group('sensor')!r} != {expected_sensor!r}"
        )
    return Decimal(match.group("seconds")) + Decimal(match.group("nanoseconds")) / Decimal(
        1_000_000_000
    )


def _decimal_text(value: Decimal) -> str:
    return format(value, "f")


def _to_builtin(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, Mapping):
        return {str(key): _to_builtin(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_builtin(item) for item in value]
    return value


def _require_mapping(value: Any, description: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise AdapterValidationError(f"{description} must be a JSON object")
    return value


def _require_list(value: Any, description: str) -> list[Any]:
    if not isinstance(value, list):
        raise AdapterValidationError(f"{description} must be a JSON array")
    return value


def _reject_duplicate_json_members(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    """Construct a JSON object only when every exact member name is unique."""

    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJSONMemberError(key)
        result[key] = value
    return result


def _auxiliary_artifact_sha256(path: Path) -> str:
    """Hash pinned text assets with repository-stable LF bytes."""

    raw = Path(path).read_bytes()
    if Path(path).suffix.lower() != ".json":
        return hashlib.sha256(raw).hexdigest()
    normalized = raw.replace(b"\r\n", b"\n")
    if b"\r" in normalized:
        raise AdapterValidationError(
            f"TUMTraf auxiliary JSON has unsupported bare-CR line endings: {path}"
        )
    return hashlib.sha256(normalized).hexdigest()


def _attribute_maps(attributes: Any) -> tuple[dict[str, Any], Mapping[str, Any]]:
    raw = _require_mapping(attributes, "TUMTraf cuboid attributes")
    flattened: dict[str, Any] = {}
    for family in ("text", "num", "boolean"):
        for entry in _require_list(raw.get(family, []), f"TUMTraf {family} attributes"):
            item = _require_mapping(entry, f"TUMTraf {family} attribute")
            name = item.get("name")
            if isinstance(name, str) and name:
                flattened[name] = _to_builtin(item.get("val"))
    return flattened, _to_builtin(raw)


def _provenance_with_note(source: ProvenanceRef, *, source_id: str, note: Mapping[str, Any]) -> ProvenanceRef:
    return ProvenanceRef(
        source_id=source_id,
        uri=source.uri,
        revision=source.revision,
        sha256=source.sha256,
        note=json.dumps(note, sort_keys=True, separators=(",", ":")),
    )


def _json_pointer_token(raw: str) -> str:
    """Encode one exact RFC 6901 reference token without changing its raw lexeme."""

    return raw.replace("~", "~0").replace("/", "~1")


def _object_member_pointer(frame_key: str, raw_object_key: str) -> str:
    return (
        "#/openlabel/frames/"
        f"{_json_pointer_token(frame_key)}/objects/{_json_pointer_token(raw_object_key)}"
    )


def _dataset_relative_source_path(source: ProvenanceRef) -> str:
    if source.uri is None:
        raise AdapterValidationError("TUMTraf object provenance requires a source artifact URI")
    return source.uri


def _bookkeeping_object_uid(
    *,
    scene_uid: str,
    source: ProvenanceRef,
    member_pointer: str,
    raw_object_key: str,
) -> str:
    """Build a scene-local row address without using geometry or chronology."""

    if source.sha256 is None:
        raise AdapterValidationError(
            "TUMTraf canonical bookkeeping identity requires the complete raw-file SHA-256"
        )
    evidence = {
        "identity_kind": "canonical_annotation_row_bookkeeping",
        "dataset_id": "TUMTraf-V2X",
        "release_id": "R4",
        "dataset_variant": VARIANT,
        "scene_uid": scene_uid,
        "source_artifact": _dataset_relative_source_path(source),
        "source_artifact_sha256": source.sha256,
        "json_member_location": member_pointer,
        "raw_native_object_key": raw_object_key,
    }
    digest = hashlib.sha256(canonical_json_bytes(evidence)).hexdigest()
    return f"{scene_uid}:canonical-annotation-row:{digest}"


def _nullable_native_identity_policy(
    *,
    raw_object_key: str,
    raw_class: str,
    native_name: Any,
    frame_key: str,
    source: ProvenanceRef,
) -> str | None:
    """Classify only the two owner-approved R4 native-identity exceptions."""

    if raw_object_key == "":
        return EMPTY_NATIVE_OBJECT_KEY_POLICY_ID
    if (
        _NATIVE_OBJECT_UUID.fullmatch(raw_object_key) is not None
        or _NATIVE_OBJECT_UNSIGNED_INTEGER.fullmatch(raw_object_key) is not None
    ):
        return None
    if raw_object_key == "/p":
        observed_path = _dataset_relative_source_path(source)
        expected_member = "#/openlabel/frames/28/objects/~1p"
        observed_member = _object_member_pointer(frame_key, raw_object_key)
        selector_matches = (
            observed_path == _LITERAL_SLASH_P_SOURCE_PATH
            and source.sha256 == _LITERAL_SLASH_P_SOURCE_SHA256
            and frame_key == _LITERAL_SLASH_P_FRAME_KEY
            and observed_member == expected_member
            and raw_class == "TRAILER"
            and native_name == _LITERAL_SLASH_P_NATIVE_NAME
        )
        if selector_matches:
            return LITERAL_SLASH_P_NATIVE_OBJECT_KEY_POLICY_ID
        raise AdapterValidationError(
            "TUMTraf literal '/p' object key does not match the owner-approved "
            "source/member/digest/class/name singleton selector"
        )
    raise AdapterValidationError(
        f"TUMTraf object-map key {raw_object_key!r} is neither a canonical native "
        "unsigned-decimal/UUID identity nor an owner-approved nullable-identity exception"
    )


def _validate_impossible_cuboid_source(source: ProvenanceRef) -> None:
    """Fail closed if one quarantined release artifact changes byte identity."""

    source_path = _dataset_relative_source_path(source)
    expected_digests = {
        str(row["raw_file_sha256"])
        for row in _IMPOSSIBLE_CUBOID_ROW_SELECTORS
        if row["dataset_root_relative_source_artifact"] == source_path
    }
    if expected_digests and source.sha256 not in expected_digests:
        raise AdapterValidationError(
            "TUMTraf impossible-cuboid quarantine source digest differs for "
            f"{source_path}: observed={source.sha256!r}; "
            f"expected={sorted(expected_digests)}"
        )


def _impossible_cuboid_integrity_exception(
    *,
    object_id: str,
    raw_object: Mapping[str, Any],
    frame_key: str,
    source: ProvenanceRef,
) -> IntegrityException | None:
    """Quarantine only an exact, evidence-pinned impossible native cuboid row."""

    source_path = _dataset_relative_source_path(source)
    candidates = tuple(
        row
        for row in _IMPOSSIBLE_CUBOID_ROW_SELECTORS
        if row["dataset_root_relative_source_artifact"] == source_path
        and row["openlabel_frame_key"] == frame_key
        and row["native_object_map_key_exact_lexeme"] == object_id
    )
    if not candidates:
        return None
    if len(candidates) != 1:
        raise AdapterValidationError(
            "TUMTraf impossible-cuboid quarantine selector is ambiguous"
        )
    expected = candidates[0]
    data = _require_mapping(raw_object.get("object_data"), "TUMTraf object_data")
    cuboid = _require_mapping(data.get("cuboid"), "TUMTraf cuboid")
    values = _require_list(cuboid.get("val"), "TUMTraf cuboid val")
    try:
        observed_values = tuple(float(value) for value in values)
    except (TypeError, ValueError) as error:
        raise AdapterValidationError(
            "TUMTraf quarantined cuboid row no longer has numeric values"
        ) from error
    observed = {
        "raw_file_sha256": source.sha256,
        "native_class": data.get("type"),
        "native_name": data.get("name"),
        "native_cuboid_val": observed_values,
    }
    required = {
        key: expected[key]
        for key in (
            "raw_file_sha256",
            "native_class",
            "native_name",
            "native_cuboid_val",
        )
    }
    if observed != required:
        raise AdapterValidationError(
            "TUMTraf impossible-cuboid row differs from its exact approved "
            f"quarantine selector: path={source_path!r}, frame={frame_key!r}, "
            f"object={object_id!r}"
        )
    member_pointer = _object_member_pointer(frame_key, object_id)
    row_source = ProvenanceRef(
        source_id=f"{source.source_id}.quarantined_object",
        uri=f"{source_path}{member_pointer}",
        sha256=source.sha256,
        note=json.dumps(
            {
                "native_object": _to_builtin(raw_object),
                "policy_id": IMPOSSIBLE_CUBOID_QUARANTINE_POLICY_ID,
                "raw_dataset_mutation": False,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ),
    )
    return IntegrityException(
        exception_id=(
            f"tumtraf_integrity_v1:impossible_cuboid:{frame_key}:{object_id}"
        ),
        selector={
            **{
                key: list(value) if isinstance(value, tuple) else value
                for key, value in expected.items()
            },
            "json_member_location_rfc6901_uri_fragment": member_pointer,
        },
        classification=IntegrityClassification.QUARANTINED,
        evidence=(
            row_source,
            ProvenanceRef(
                source_id="GeoProof.M2FA.coordinate_forensics.job-8815816.log",
                revision="8815816.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov",
                sha256=(
                    "cc0a1b3c6f0653f37e826a78d2bf333d191f90ff7d39d4d714df50bfbd7f7a3f"
                ),
                note="Eight no-update forward/backward passes isolated impossible target geometry.",
            ),
            ProvenanceRef(
                source_id="GeoProof.M2FA.coordinate_forensics.job-8815816.json",
                revision="geoproof-m2fa-training-forensics-v1",
                sha256=(
                    "e2fd08bb0b20d1708299dcc3751d482966eac8b9436926d4932868a4b17c42cc"
                ),
                note="Authenticated target, match, objective, and no-mutation evidence.",
            ),
        ),
        rationale=(
            "The native row is byte-authenticated but its cuboid z coordinate is "
            "physically impossible for the declared cooperative LiDAR frame. No "
            "authoritative correction exists, so the exact row cannot supervise geometry."
        ),
        allowed_uses=(
            "raw_release_audit",
            "integrity_forensics",
            "scene_sensor_training",
            "scene_pose_and_transform_training",
            "other_valid_annotation_training",
        ),
        blocked_uses=(
            "detection_target",
            "semantic_target",
            "tracking_target",
            "matching_target",
            "uncertainty_nll_target",
            "masked_geometry_target",
            "denoising_geometry_target",
            "canonical_evaluation_ground_truth",
        ),
        action=(
            "Preserve the raw row and exact provenance; omit only this row from "
            "canonical WorldObject geometry and all dependent supervision."
        ),
        review_status=ReviewStatus.APPROVED,
        supersedes=None,
    )


class TUMTrafV2XAdapter:
    def __init__(self, config: TUMTrafAdapterConfig) -> None:
        self.config = config
        self._registry = RawLayoutRegistry()
        self._registry.register(tumtraf_layout_descriptor(), adapter_id=ADAPTER_ID)
        self._layout = self._registry.require(LAYOUT_ID, adapter_id=ADAPTER_ID).descriptor
        (
            self._auxiliary_overlay,
            self._ground_truth_overlay,
            self._impossible_cuboid_overlay,
        ) = self._required_overlays()
        self._assets = self._load_and_verify_auxiliary_assets()
        self._records = {split: self._index_split(split) for split in ("train", "val", "test")}
        self._map_context_cache: MapContext | None = None
        self._projection_descriptors = self._load_projection_descriptors()

    def _required_overlays(self):
        documents = self.config.overlays.documents_for("TUMTraf-V2X", VARIANT)
        by_id = {item.overlay_id: item for item in documents}
        required = {
            EMPTY_NATIVE_OBJECT_KEY_POLICY_ID,
            IMPOSSIBLE_CUBOID_QUARANTINE_POLICY_ID,
            LITERAL_SLASH_P_NATIVE_OBJECT_KEY_POLICY_ID,
            "tumtraf_official_auxiliary_assets_v1",
            "release_ground_truth_availability_v1",
        }
        if not required.issubset(by_id):
            raise AdapterValidationError(
                f"TUMTraf requires approved overlays {sorted(required)}; observed {sorted(by_id)}"
            )
        auxiliary = by_id["tumtraf_official_auxiliary_assets_v1"]
        root = _require_mapping(auxiliary.payload.get("official_auxiliary_root"), "TUMTraf auxiliary root policy")
        if root.get("commit") != DEVKIT_COMMIT:
            raise AdapterValidationError("TUMTraf auxiliary overlay does not pin the approved dev-kit commit")
        for policy_id in (
            EMPTY_NATIVE_OBJECT_KEY_POLICY_ID,
            LITERAL_SLASH_P_NATIVE_OBJECT_KEY_POLICY_ID,
        ):
            document = by_id[policy_id]
            payload = document.payload
            if (
                payload.get("policy_id") != policy_id
                or payload.get("implementation_version")
                != IDENTITY_COMPATIBILITY_POLICY_IMPLEMENTATION_VERSION
                or payload.get("minimum_adapter_version")
                != IDENTITY_POLICY_MINIMUM_ADAPTER_VERSION
                or payload.get("raw_dataset_mutation") is not False
            ):
                raise AdapterValidationError(
                    f"TUMTraf identity policy overlay {policy_id!r} is not bound to "
                    f"the supported adapter floor {IDENTITY_POLICY_MINIMUM_ADAPTER_VERSION}"
                )
            action = _require_mapping(
                payload.get("canonical_action"),
                f"TUMTraf identity policy action {policy_id}",
            )
            if (
                action.get("dataset_object_id") is not None
                or action.get("track_id") is not None
                or action.get("source_annotation_id") is not None
                or action.get("retain_detection_geometry") is not True
                or action.get("retain_semantic_class") is not True
            ):
                raise AdapterValidationError(
                    f"TUMTraf identity policy {policy_id!r} weakens nullable identity or valid supervision"
                )
            bookkeeping = _require_mapping(
                action.get("canonical_bookkeeping_uid"),
                f"TUMTraf bookkeeping identity policy {policy_id}",
            )
            if any(
                bookkeeping.get(key) != value
                for key, value in {
                    "native": False,
                    "scope": "scene-local",
                    "persistent": False,
                    "is_track_id": False,
                    "is_dataset_object_id": False,
                }.items()
            ):
                raise AdapterValidationError(
                    f"TUMTraf identity policy {policy_id!r} promotes bookkeeping identity"
                )
            supervision = _require_mapping(
                payload.get("supervision_semantics"),
                f"TUMTraf supervision policy {policy_id}",
            )
            if (
                supervision.get("detection_and_semantic")
                != "retained when independently valid"
                or supervision.get("tracking_identity_and_persistence")
                != "masked for this row only"
                or supervision.get("bookkeeping_uid_promotion_to_native_identity")
                is not False
            ):
                raise AdapterValidationError(
                    f"TUMTraf identity policy {policy_id!r} changes approved supervision semantics"
                )
        empty_selector = _require_mapping(
            by_id[EMPTY_NATIVE_OBJECT_KEY_POLICY_ID].payload.get("selector"),
            "TUMTraf empty-key identity selector",
        )
        if dict(empty_selector) != {
            "native_object_map_key_exact_lexeme": "",
            "requires_independently_valid_10_value_cuboid": True,
            "requires_native_class": True,
        }:
            raise AdapterValidationError("TUMTraf empty-key policy selector is not exact")
        slash_p_selector = _require_mapping(
            by_id[LITERAL_SLASH_P_NATIVE_OBJECT_KEY_POLICY_ID].payload.get("selector"),
            "TUMTraf literal-/p identity selector",
        )
        expected_slash_p_selector = {
            "native_object_map_key_exact_lexeme": "/p",
            "dataset_root_relative_source_artifact": _LITERAL_SLASH_P_SOURCE_PATH,
            "raw_file_sha256": _LITERAL_SLASH_P_SOURCE_SHA256,
            "openlabel_frame_key": _LITERAL_SLASH_P_FRAME_KEY,
            "json_member_location_rfc6901_uri_fragment": (
                "#/openlabel/frames/28/objects/~1p"
            ),
            "native_class": "TRAILER",
            "native_name": _LITERAL_SLASH_P_NATIVE_NAME,
        }
        if dict(slash_p_selector) != expected_slash_p_selector:
            raise AdapterValidationError("TUMTraf literal-/p policy selector is not exact")
        for policy_id, expected_digest in {
            EMPTY_NATIVE_OBJECT_KEY_POLICY_ID: EMPTY_NATIVE_OBJECT_KEY_POLICY_SHA256,
            LITERAL_SLASH_P_NATIVE_OBJECT_KEY_POLICY_ID: (
                LITERAL_SLASH_P_NATIVE_OBJECT_KEY_POLICY_SHA256
            ),
        }.items():
            if by_id[policy_id].digest.sha256 != expected_digest:
                raise AdapterValidationError(
                    f"TUMTraf identity policy overlay {policy_id!r} digest is not exact"
                )
        quarantine = by_id[IMPOSSIBLE_CUBOID_QUARANTINE_POLICY_ID]
        quarantine_payload = quarantine.payload
        if (
            quarantine_payload.get("policy_id")
            != IMPOSSIBLE_CUBOID_QUARANTINE_POLICY_ID
            or quarantine_payload.get("implementation_version")
            != IMPOSSIBLE_CUBOID_QUARANTINE_IMPLEMENTATION_VERSION
            or quarantine_payload.get("minimum_adapter_version")
            != IMPOSSIBLE_CUBOID_QUARANTINE_MINIMUM_ADAPTER_VERSION
            or quarantine_payload.get("status") != "owner_approved"
            or quarantine_payload.get("raw_dataset_mutation") is not False
            or quarantine.digest.sha256
            != IMPOSSIBLE_CUBOID_QUARANTINE_POLICY_SHA256
        ):
            raise AdapterValidationError(
                "TUMTraf impossible-cuboid quarantine policy binding differs"
            )
        quarantine_selector = _require_mapping(
            quarantine_payload.get("selector"),
            "TUMTraf impossible-cuboid quarantine selector",
        )
        rows = quarantine_selector.get("rows")
        if not isinstance(rows, tuple) or tuple(dict(row) for row in rows) != (
            _IMPOSSIBLE_CUBOID_ROW_SELECTORS
        ):
            raise AdapterValidationError(
                "TUMTraf impossible-cuboid quarantine row selectors are not exact"
            )
        action = _require_mapping(
            quarantine_payload.get("canonical_action"),
            "TUMTraf impossible-cuboid quarantine action",
        )
        if (
            action.get("invalid_row_disposition")
            != (
                "emit one exact row-level IntegrityException and omit the row "
                "from canonical WorldObject geometry"
            )
            or action.get("scene_disposition")
            != (
                "retain the scene, every sensor payload, all poses and transforms, "
                "and every independently valid annotation row"
            )
        ):
            raise AdapterValidationError(
                "TUMTraf impossible-cuboid quarantine action changed"
            )
        return (
            auxiliary,
            by_id["release_ground_truth_availability_v1"],
            quarantine,
        )

    def _load_and_verify_auxiliary_assets(self) -> Mapping[str, _AuxiliaryAsset]:
        payload = self._auxiliary_overlay.payload
        declared: dict[str, str] = {}
        for row in payload.get("camera_calibration_assets", ()):
            item = _require_mapping(row, "TUMTraf auxiliary asset")
            declared[str(item.get("path"))] = str(item.get("sha256"))
        map_row = _require_mapping(payload.get("hd_map_asset"), "TUMTraf HD-map asset")
        map_path = str(map_row.get("path"))
        declared[map_path] = str(map_row.get("sha256"))
        expected = set(_AUXILIARY_FILES.values()) | {"src/map/map.zip"}
        if set(declared) != expected:
            raise AdapterValidationError("TUMTraf auxiliary overlay asset set is incomplete or unexpected")
        assets: dict[str, _AuxiliaryAsset] = {}
        for relative, expected_digest in declared.items():
            if re.fullmatch(r"[0-9a-f]{64}", expected_digest) is None:
                raise AdapterValidationError(f"Invalid TUMTraf auxiliary digest for {relative}")
            path = self.config.auxiliary_root / relative
            if not path.is_file() or path.stat().st_size <= 0:
                raise AdapterValidationError(f"Required TUMTraf auxiliary asset is missing: {path}")
            observed = _auxiliary_artifact_sha256(path)
            if observed != expected_digest:
                raise AdapterValidationError(
                    f"TUMTraf auxiliary digest mismatch for {relative}: {observed} != {expected_digest}"
                )
            source = ProvenanceRef(
                source_id="tum-traffic-dataset/tum-traffic-dataset-dev-kit",
                uri=relative,
                revision=DEVKIT_COMMIT,
                sha256=observed,
            )
            value = None
            if path.suffix == ".json":
                value = _require_mapping(
                    json.loads(path.read_text(encoding="utf-8")),
                    f"TUMTraf auxiliary JSON {relative}",
                )
            assets[relative] = _AuxiliaryAsset(relative, path, observed, source, value)
        return assets

    def _index_split(self, split: str) -> tuple[_RecordKey, ...]:
        split_root = self.config.dataset_root / split
        label_root = split_root / "labels_point_clouds" / LABEL_STREAM
        if not label_root.is_dir():
            raise AdapterValidationError(f"Missing TUMTraf {split} OpenLABEL stream: {label_root}")
        paths = sorted(label_root.glob("*.json"))
        if not paths:
            raise AdapterValidationError(f"TUMTraf {split} has no OpenLABEL frame records")
        records: list[_RecordKey] = []
        sequence_index = -1
        frame_index = 0
        previous: Decimal | None = None
        sequence_first = ""
        for index, path in enumerate(paths):
            timestamp = _timestamp_from_filename(path.name, expected_sensor=LABEL_STREAM)
            if previous is None or timestamp - previous > Decimal(10):
                sequence_index += 1
                frame_index = 0
                sequence_first = _decimal_text(timestamp)
            else:
                frame_index += 1
            records.append(
                _RecordKey(
                    split=split,
                    index=index,
                    label_path=path,
                    reference_filename_timestamp=timestamp,
                    sequence_uid=f"TUMTraf-V2X:R4:{split}:sequence-{sequence_index:04d}:{sequence_first}",
                    frame_index=frame_index,
                )
            )
            previous = timestamp
        return tuple(records)

    def iter_scene_keys(self, *, splits: Iterable[str] | None = None) -> Iterable[tuple[str, int, str]]:
        requested = tuple(splits or ("train", "val", "test"))
        unknown = set(requested) - set(self._records)
        if unknown:
            raise AdapterValidationError(f"Unknown TUMTraf splits: {sorted(unknown)}")
        for split in requested:
            for record in self._records[split]:
                yield split, record.index, record.label_path.stem

    @property
    def projection_descriptors(self) -> tuple[ProjectionDescriptor, ...]:
        return self._projection_descriptors

    def _read_openlabel(self, record: _RecordKey) -> tuple[Mapping[str, Any], str, ProvenanceRef]:
        text = record.label_path.read_text(encoding="utf-8")
        try:
            parsed = json.loads(
                text,
                parse_float=Decimal,
                object_pairs_hook=_reject_duplicate_json_members,
            )
        except _DuplicateJSONMemberError as error:
            raise AdapterValidationError(
                f"Duplicate TUMTraf OpenLABEL JSON member {error.key!r} in "
                f"{record.label_path}"
            ) from error
        except (json.JSONDecodeError, InvalidOperation) as error:
            raise AdapterValidationError(f"Malformed TUMTraf OpenLABEL {record.label_path}") from error
        openlabel = _require_mapping(_require_mapping(parsed, "TUMTraf root").get("openlabel"), "TUMTraf openlabel")
        frames = _require_mapping(openlabel.get("frames"), "TUMTraf OpenLABEL frames")
        if len(frames) != 1:
            raise AdapterValidationError("Each TUMTraf R4 OpenLABEL file must contain exactly one frame")
        frame_key, frame_raw = next(iter(frames.items()))
        frame = _require_mapping(frame_raw, "TUMTraf OpenLABEL frame")
        source = ProvenanceRef(
            source_id=f"TUMTraf-V2X.R4.{record.split}.openlabel",
            uri=raw_ref(self.config.dataset_root, record.label_path, dataset_id="TUMTraf-V2X"),
            sha256=file_sha256(record.label_path),
        )
        return frame, str(frame_key), source

    def load_scene(self, split: str, index: int) -> CooperativeScene:
        try:
            record = self._records[split][index]
        except (KeyError, IndexError) as error:
            raise AdapterValidationError(f"Unknown TUMTraf scene {split}:{index}") from error
        frame_decimal, frame_key, label_source = self._read_openlabel(record)
        frame = _to_builtin(frame_decimal)
        properties_decimal = _require_mapping(frame_decimal.get("frame_properties"), "TUMTraf frame_properties")
        timestamp_value = properties_decimal.get("timestamp")
        if not isinstance(timestamp_value, (Decimal, int)):
            raise AdapterValidationError("TUMTraf OpenLABEL reference timestamp is missing")
        reference_identity = _decimal_text(Decimal(timestamp_value))
        reference_decimal = Decimal(timestamp_value)
        reference_timestamp = float(reference_decimal)
        properties = _require_mapping(frame.get("frame_properties"), "TUMTraf frame_properties")
        images = self._associated_names(properties, "image_file_names", set(CAMERAS))
        clouds = self._associated_names(properties, "point_cloud_file_names", set(EXPECTED_POINT_CLOUDS))

        scene_token = record.label_path.stem
        scene_uid = f"TUMTraf-V2X:R4:{split}:{scene_token}"
        vehicle_to_infrastructure, vehicle_transform_edge = self._vehicle_transform(
            properties, label_source, scene_uid
        )
        infrastructure_to_base, infrastructure_edge = self._infrastructure_transform(scene_uid)
        vehicle_to_base = compose_transforms(vehicle_to_infrastructure, infrastructure_to_base)
        frames = {VEHICLE_LIDAR, INFRASTRUCTURE_LIDAR, S110_BASE_FRAME, *CAMERAS}
        edges = [vehicle_transform_edge, infrastructure_edge]
        timestamp_evidence: dict[str, str] = {}

        vehicle_lidar_observation = self._sensor_observation(
            split=split,
            scene_uid=scene_uid,
            sensor_id=VEHICLE_LIDAR,
            filename=clouds[VEHICLE_LIDAR],
            agent_id=VEHICLE_AGENT,
            modality=SensorModality.LIDAR,
            reference_decimal=reference_decimal,
            reference_timestamp=reference_timestamp,
            association_source=label_source,
            intrinsic=None,
            extrinsic=None,
            calibration_sources=(),
            timestamp_evidence=timestamp_evidence,
        )
        infrastructure_lidar_observation = self._sensor_observation(
            split=split,
            scene_uid=scene_uid,
            sensor_id=INFRASTRUCTURE_LIDAR,
            filename=clouds[INFRASTRUCTURE_LIDAR],
            agent_id=INFRASTRUCTURE_AGENT,
            modality=SensorModality.LIDAR,
            reference_decimal=reference_decimal,
            reference_timestamp=reference_timestamp,
            association_source=label_source,
            intrinsic=None,
            extrinsic=None,
            calibration_sources=(),
            timestamp_evidence=timestamp_evidence,
        )

        vehicle_camera_sources = self._camera_source_references(
            "vehicle_camera_basler_16mm"
        )
        vehicle_camera = self._sensor_observation(
            split=split,
            scene_uid=scene_uid,
            sensor_id="vehicle_camera_basler_16mm",
            filename=images["vehicle_camera_basler_16mm"],
            agent_id=VEHICLE_AGENT,
            modality=SensorModality.CAMERA,
            reference_decimal=reference_decimal,
            reference_timestamp=reference_timestamp,
            association_source=label_source,
            intrinsic=self._camera_intrinsic_candidate(
                "vehicle_camera_basler_16mm"
            ),
            extrinsic=None,
            calibration_sources=vehicle_camera_sources,
            timestamp_evidence=timestamp_evidence,
        )
        infrastructure_cameras: list[SensorObservation] = []
        for camera in INFRASTRUCTURE_CAMERAS:
            sources = self._camera_source_references(camera)
            infrastructure_cameras.append(
                self._sensor_observation(
                    split=split,
                    scene_uid=scene_uid,
                    sensor_id=camera,
                    filename=images[camera],
                    agent_id=INFRASTRUCTURE_AGENT,
                    modality=SensorModality.CAMERA,
                    reference_decimal=reference_decimal,
                    reference_timestamp=reference_timestamp,
                    association_source=label_source,
                    intrinsic=self._camera_intrinsic_candidate(camera),
                    extrinsic=None,
                    calibration_sources=sources,
                    timestamp_evidence=timestamp_evidence,
                )
            )

        gt_state = GroundTruthState.HIDDEN if split == "test" else GroundTruthState.AVAILABLE
        raw_objects = _require_mapping(frame.get("objects", {}), "TUMTraf OpenLABEL objects")
        integrity_exceptions: list[IntegrityException] = []
        _validate_impossible_cuboid_source(label_source)
        if gt_state is GroundTruthState.HIDDEN:
            if raw_objects:
                raise AdapterValidationError("TUMTraf test objects conflict with approved hidden-GT policy")
            objects: tuple[WorldObject, ...] = ()
        else:
            accepted_objects: list[WorldObject] = []
            for object_id, raw_object in raw_objects.items():
                object_key = str(object_id)
                raw_mapping = _require_mapping(
                    raw_object, "TUMTraf OpenLABEL object"
                )
                exception = _impossible_cuboid_integrity_exception(
                    object_id=object_key,
                    raw_object=raw_mapping,
                    frame_key=frame_key,
                    source=label_source,
                )
                if exception is not None:
                    integrity_exceptions.append(exception)
                    continue
                accepted_objects.append(
                    self._world_object(
                        scene_uid=scene_uid,
                        object_id=object_key,
                        raw_object=raw_mapping,
                        frame_key=frame_key,
                        reference_timestamp=reference_timestamp,
                        source=label_source,
                    )
                )
            objects = tuple(accepted_objects)

        receiver = select_explicit_receiver(
            {VEHICLE_AGENT: AgentRole.VEHICLE, INFRASTRUCTURE_AGENT: AgentRole.INFRASTRUCTURE},
            receiver_id=INFRASTRUCTURE_AGENT,
            cooperation_mode=CooperationMode.V2I,
            source_kind=ReceiverSourceKind.OFFICIAL_EVALUATION_PROTOCOL,
            source_reference=ProvenanceRef(
                source_id="TUMTraf-V2X R4 OpenLABEL cooperative reference",
                uri=COOPDET3D_URL,
                revision=COOPDET3D_COMMIT,
                note="R4 labels/registered cloud are expressed in the S110 south-LiDAR cooperative reference",
            ),
            selector_description="static S110 installation as official cooperative-reference receiver",
        )
        agents = (
            AgentFrame(
                agent_id=VEHICLE_AGENT,
                role=AgentRole.VEHICLE,
                is_receiver=False,
                agent_timestamp=vehicle_lidar_observation.synchronization.sensor_timestamp,
                pose_frame_id=VEHICLE_LIDAR,
                pose_world=matrix_to_tuple(vehicle_to_base),
                pose_covariance=None,
                pose_covariance_known=False,
                sensors=(vehicle_lidar_observation, vehicle_camera),
                local_objects=(),
                availability=AgentAvailability(
                    available=True,
                    reason=None,
                    intentional_absent_modalities=(),
                ),
                provenance=(label_source, vehicle_transform_edge.calibration.source_reference),
            ),
            AgentFrame(
                agent_id=INFRASTRUCTURE_AGENT,
                role=AgentRole.INFRASTRUCTURE,
                is_receiver=True,
                agent_timestamp=infrastructure_lidar_observation.synchronization.sensor_timestamp,
                pose_frame_id=INFRASTRUCTURE_LIDAR,
                pose_world=matrix_to_tuple(infrastructure_to_base),
                pose_covariance=None,
                pose_covariance_known=False,
                sensors=(infrastructure_lidar_observation, *infrastructure_cameras),
                local_objects=(),
                availability=AgentAvailability(
                    available=True,
                    reason=None,
                    intentional_absent_modalities=(),
                ),
                provenance=(label_source, infrastructure_edge.calibration.source_reference),
            ),
        )
        registered_filename = clouds[REGISTERED_LIDAR]
        registered_path = self.config.dataset_root / split / "point_clouds" / REGISTERED_LIDAR / registered_filename
        require_payload(registered_path, "registered cooperative LiDAR", dataset_id="TUMTraf-V2X")
        registered_source = ProvenanceRef(
            source_id="TUMTraf-V2X.R4.registered_cooperative_cloud",
            uri=raw_ref(self.config.dataset_root, registered_path, dataset_id="TUMTraf-V2X"),
            note=(
                "Native registered product; derived from the two physical raw LiDAR observations; "
                "registration provenance follows the R4 release"
            ),
        )
        derived = DerivedObservation(
            observation_id=f"{scene_uid}:derived:{REGISTERED_LIDAR}",
            modality="registered_cooperative_lidar",
            data_ref=registered_source.uri,
            coordinate_frame_id=INFRASTRUCTURE_LIDAR,
            reference_timestamp=reference_timestamp,
            parent_observation_ids=(
                vehicle_lidar_observation.observation_id,
                infrastructure_lidar_observation.observation_id,
            ),
            derivation_name="TUMTraf R4 native coarse-GPS/correspondence/ICP/temporal-registration product",
            derivation_version="R4",
            derivation_parameters={
                "native_registered_product": True,
                "physical_agent_count_added": 0,
                "raw_registered_filename": registered_filename,
            },
            transform_chain_ids=(vehicle_transform_edge.edge_id,),
            provenance=registered_source,
            payload_digest=None,
            is_physical_agent=False,
        )
        scope = _scope()
        capabilities = replace(
            derive_capabilities(
                agents=agents,
                world_objects=objects,
                roles={VEHICLE_AGENT: AgentRole.VEHICLE, INFRASTRUCTURE_AGENT: AgentRole.INFRASTRUCTURE},
                has_precise_timestamps=True,
                has_track_ids=(
                    gt_state is GroundTruthState.AVAILABLE
                    and any(item.track_id is not None for item in objects)
                ),
                has_persistent_dataset_object_ids=(
                    gt_state is GroundTruthState.AVAILABLE
                    and any(item.dataset_object_id is not None for item in objects)
                ),
                can_derive_visibility=gt_state is GroundTruthState.AVAILABLE,
            ),
            has_vector_map=True,
        )
        assignment = native_directory_split(
            raw_split=split,
            granularity=ManifestRecordGranularity.LOGICAL_FRAME,
            assignment_key="immutable_r4_split_directory/openlabel_filename",
        )
        return CooperativeScene(
            scene_uid=scene_uid,
            split=split,
            sequence_uid=record.sequence_uid,
            frame_index=record.frame_index,
            reference_timestamp=reference_timestamp,
            receiver_id=receiver.receiver_id,
            receiver_role=receiver.receiver_role,
            cooperation_mode=CooperationMode.V2I,
            agents=agents,
            world_objects=objects,
            transform_graph=TransformGraphSnapshot(frames=tuple(sorted(frames)), edges=tuple(edges)),
            derived_observations=(derived,),
            map_data=self._map_context(),
            traffic_signals=(),
            trajectories=None,
            annotation_scope=scope,
            annotation_policy=AnnotationPolicy(
                exhaustive_classes=tuple(sorted(scope.classes)),
                class_mapping_version="geoproof-tumtraf-r4-native-granular-map-v1",
                min_visibility_requirement="R4 native multimodal annotation policy",
                min_lidar_points_requirement=0,
                camera_visible_zero_lidar_allowed=True,
                occlusion_annotated=True,
                truncation_annotated=False,
                full_orientation_annotated=True,
                annotation_coordinate_frame=INFRASTRUCTURE_LIDAR,
                selection_regime="R4 OpenLABEL cooperative 3D cuboids including valid zero-LiDAR-support objects",
            ),
            annotation_counts=(
                AnnotationCount(
                    value=len(raw_objects),
                    unit=AnnotationUnit.ANNOTATION_ROWS,
                    task="multi_class_3d_object_detection_and_tracking",
                    scope="native R4 cooperative OpenLABEL cuboid rows",
                    coordinate_frame_id=INFRASTRUCTURE_LIDAR,
                    temporal_basis="one R4 OpenLABEL logical frame",
                    supervision_origin=SupervisionOrigin.NATIVE,
                    ground_truth_state=(
                        GroundTruthState.PARTIAL
                        if integrity_exceptions
                        else gt_state
                    ),
                    deduplication_key="canonical_annotation_row_uid",
                ),
                AnnotationCount(
                    value=len({item.track_id for item in objects if item.track_id}),
                    unit=AnnotationUnit.UNIQUE_TRACK_IDS,
                    task="multi_object_tracking",
                    scope="authoritative native OpenLABEL object UIDs in one frame",
                    coordinate_frame_id=INFRASTRUCTURE_LIDAR,
                    temporal_basis="one frame within derived >10-second-gap recording sequence",
                    supervision_origin=SupervisionOrigin.NATIVE,
                    ground_truth_state=gt_state,
                    deduplication_key="native_openlabel_object_uid",
                ),
            ),
            capabilities=capabilities,
            ground_truth_availability=(
                GroundTruthAvailability(
                    state=gt_state,
                    task="multi_class_3d_object_detection_and_tracking",
                    scope=scope if gt_state is GroundTruthState.AVAILABLE else None,
                    modalities=(SensorModality.LIDAR, SensorModality.CAMERA),
                    source_reference=label_source,
                    evaluation_route=(
                        "official local R4 train/validation dev-kit evaluation"
                        if gt_state is GroundTruthState.AVAILABLE
                        else "OpenLABEL prediction export and authorized official hidden-test evaluation only"
                    ),
                ),
            ),
            missing_raw_assets=(),
            integrity_exceptions=tuple(integrity_exceptions),
            evaluation_protocol=EvaluationProtocol(
                protocol_name="TUMTraf-V2X-3D",
                evaluation_frame=INFRASTRUCTURE_LIDAR,
                evaluation_roi=None,
                model_roi=None,
                official_metric="TUMTrafficDevKit",
                output_format="OpenLABEL",
                hidden_test_gt=gt_state is GroundTruthState.HIDDEN,
                requires_external_submission=gt_state is GroundTruthState.HIDDEN,
                evaluator_reference=f"{COOPDET3D_URL}@{COOPDET3D_COMMIT}",
            ),
            provenance=SceneProvenance(
                dataset=DatasetVariantProvenance(
                    dataset_id="TUMTraf-V2X",
                    source_family="TUMTraf/OpenLABEL",
                    dataset_version="full",
                    release_version="R4",
                    dataset_variant=VARIANT,
                    sequence_id=record.sequence_uid,
                    raw_split=split,
                    raw_sample_id=scene_token,
                    raw_layout_variant=self._layout,
                    payload_root_overrides=(
                        PayloadRootOverride(
                            logical_role="official_calibration_and_hd_map_auxiliary",
                            physical_root="reference_checkouts/m1c/tum_devkit",
                            applies_to_split=None,
                            applies_to_variant=VARIANT,
                            reason="approved provenance-pinned official dev-kit supplement; raw R4 remains authoritative",
                            priority=100,
                            provenance=ProvenanceRef(
                                source_id="tum-traffic-dataset/tum-traffic-dataset-dev-kit",
                                uri=DEVKIT_URL,
                                revision=DEVKIT_COMMIT,
                                note=f"logical_root_identity={self.config.auxiliary_root_identity}",
                            ),
                            expected_inventory_digest=None,
                        ),
                    ),
                    split_assignment_provenance=assignment,
                    dataset_root_identity=self.config.dataset_root_identity,
                ),
                receiver_selection=receiver.provenance,
                applied_overlays=self.config.overlays.digests_for("TUMTraf-V2X", VARIANT),
                raw_record_ids={
                    "openlabel_frame_key": frame_key,
                    "openlabel_reference_timestamp_native": reference_identity,
                    "label_filename_timestamp_native": _decimal_text(record.reference_filename_timestamp),
                    "label_filename": record.label_path.name,
                    "sequence_boundary_rule": "new sequence iff adjacent sorted label timestamp gap > 10 seconds",
                    "registered_cloud_is_physical_agent": "false",
                    "physical_agent_count": "2",
                    "projection_descriptors_in_transform_graph": "false",
                    **timestamp_evidence,
                },
                adapter_id=ADAPTER_ID,
                adapter_version=ADAPTER_VERSION,
                decoder_policy_digest=None,
            ),
        )

    @staticmethod
    def _associated_names(
        properties: Mapping[str, Any], key: str, expected_sensors: set[str]
    ) -> Mapping[str, str]:
        result: dict[str, str] = {}
        for raw_name in _require_list(properties.get(key), f"TUMTraf {key}"):
            if not isinstance(raw_name, str):
                raise AdapterValidationError(f"TUMTraf {key} contains a non-string filename")
            match = _TIMESTAMPED_NAME.fullmatch(raw_name)
            if match is None:
                raise AdapterValidationError(f"Malformed TUMTraf associated filename {raw_name!r}")
            sensor = match.group("sensor")
            if sensor in result:
                raise AdapterValidationError(f"Duplicate TUMTraf {key} sensor {sensor}")
            result[sensor] = raw_name
        if set(result) != expected_sensors:
            raise AdapterValidationError(
                f"TUMTraf {key} sensors {sorted(result)} != expected {sorted(expected_sensors)}"
            )
        return result

    def _vehicle_transform(
        self, properties: Mapping[str, Any], source: ProvenanceRef, scene_uid: str
    ) -> tuple[np.ndarray, TransformEdge]:
        transforms = _require_mapping(properties.get("transforms"), "TUMTraf frame transforms")
        name = f"{VEHICLE_LIDAR}_to_{INFRASTRUCTURE_LIDAR}"
        row = _require_mapping(transforms.get(name), f"TUMTraf transform {name}")
        if row.get("src") != VEHICLE_LIDAR or row.get("dst") != INFRASTRUCTURE_LIDAR:
            raise AdapterValidationError("TUMTraf vehicle/S110 transform direction is ambiguous")
        transform = _require_mapping(row.get("transform_src_to_dst"), "TUMTraf source-to-destination transform")
        matrix = np.asarray(transform.get("matrix4x4"), dtype=np.float64)
        if matrix.shape != (4, 4):
            raise AdapterValidationError("TUMTraf per-frame LiDAR transform is not 4x4")
        result = rigid_transform_from_raw(
            matrix[:3, :3], matrix[:3, 3], description=name, raw_provenance=source
        )
        calibration = CalibrationDescriptor(
            calibration_id=f"{scene_uid}:{name}",
            source_frame=VEHICLE_LIDAR,
            target_frame=INFRASTRUCTURE_LIDAR,
            transform_4x4=matrix_to_tuple(result.matrix),
            calibration_method=result.method,
            calibration_timestamp=None,
            is_static=False,
            nominal_accuracy=None,
            covariance_6x6=None,
            covariance_known=False,
            source_reference=source,
        )
        return result.matrix, TransformEdge(
            edge_id=calibration.calibration_id,
            calibration=calibration,
            timestamp=None,
            is_nominal=False,
            supervision_origin=result.supervision_origin,
        )

    def _infrastructure_transform(self, scene_uid: str) -> tuple[np.ndarray, TransformEdge]:
        asset = self._assets[_AUXILIARY_FILES[INFRASTRUCTURE_LIDAR]]
        assert asset.value is not None
        matrix = np.asarray(
            asset.value.get("transformation_matrix_s110_lidar_ouster_south_to_s110_base"),
            dtype=np.float64,
        )
        if matrix.shape != (4, 4):
            raise AdapterValidationError("Official S110 LiDAR-to-base calibration is not 4x4")
        result = rigid_transform_from_raw(
            matrix[:3, :3],
            matrix[:3, 3],
            description="s110_lidar_ouster_south_to_s110_base",
            raw_provenance=asset.provenance,
        )
        calibration = CalibrationDescriptor(
            calibration_id=f"{scene_uid}:{INFRASTRUCTURE_LIDAR}_to_{S110_BASE_FRAME}",
            source_frame=INFRASTRUCTURE_LIDAR,
            target_frame=S110_BASE_FRAME,
            transform_4x4=matrix_to_tuple(result.matrix),
            calibration_method=result.method,
            calibration_timestamp=None,
            is_static=True,
            nominal_accuracy=None,
            covariance_6x6=None,
            covariance_known=False,
            source_reference=asset.provenance,
        )
        return result.matrix, TransformEdge(
            edge_id=calibration.calibration_id,
            calibration=calibration,
            timestamp=None,
            is_nominal=False,
            supervision_origin=result.supervision_origin,
        )

    def _camera_intrinsic_candidate(
        self, sensor_id: str
    ) -> tuple[tuple[float, float, float], ...]:
        """Preserve the native calibration-file K without accepting its domain.

        Dataset Contract v1.4.1 requires every camera payload to carry a 3x3
        intrinsic.  R4 does not publish whether the released JPEG addresses
        the raw, optimal, or another calibrated domain, so selecting the old
        adapter's per-view mix of those matrices was not defensible.  The
        literal ``intrinsic_camera_matrix`` is retained as the least-derived
        candidate while the authenticated UNKNOWN-domain sidecar and metadata
        prevent training use.
        """

        asset = self._assets[_AUXILIARY_FILES[sensor_id]]
        assert asset.value is not None
        matrix = np.asarray(
            asset.value.get("intrinsic_camera_matrix"), dtype=np.float64
        )
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise AdapterValidationError(
                f"Official native intrinsic candidate is malformed for {sensor_id}"
            )
        return tuple(tuple(float(value) for value in row) for row in matrix)

    def _coopdet_projection_source(self, sensor_id: str) -> ProvenanceRef:
        return _coopdet_projection_provenance(sensor_id)

    def _camera_source_references(
        self, sensor_id: str
    ) -> tuple[ProvenanceRef, ...]:
        """Return provenance without claiming an accepted camera transform.

        The official dev-kit camera JSON is retained because it carries the
        published image dimensions, intrinsics, and distortion coefficients.
        Four cameras additionally carry the exact pinned CoopDet3D 3x4 matrix
        as an explicitly unaccepted diagnostic candidate.  East intentionally
        has no projection candidate.
        """

        camera_asset = self._assets[_AUXILIARY_FILES[sensor_id]]
        assert camera_asset.value is not None
        sources = [camera_asset.provenance]
        if sensor_id in _COOPDET3D_R4_DIAGNOSTIC_PROJECTIONS:
            sources.append(self._coopdet_projection_source(sensor_id))
        return tuple(sources)

    def _camera_distortion_sidecar(
        self, sensor_id: str, observation_id: str
    ) -> ProvenanceRef:
        asset = self._assets[_AUXILIARY_FILES[sensor_id]]
        assert asset.value is not None
        raw = asset.value.get("dist_coefficients")
        try:
            coefficients = tuple(float(value) for value in raw)
        except (TypeError, ValueError) as error:
            raise AdapterValidationError(
                f"Official TUMTraf distortion coefficients are missing for {sensor_id}"
            ) from error
        if len(coefficients) != 5 or not all(
            math.isfinite(value) for value in coefficients
        ):
            raise AdapterValidationError(
                f"Official TUMTraf distortion coefficients are malformed for {sensor_id}"
            )
        descriptor = CameraDistortionDescriptor(
            observation_id=observation_id,
            distortion_model=CameraDistortionModel.OPENCV_BROWN_CONRADY_5,
            coefficients=coefficients,
            coefficient_names=("k1", "k2", "p1", "p2", "k3"),
            pixel_domain_state=CameraPixelDomainState.UNKNOWN,
            correction_applied_by_adapter=False,
            upstream_reference=asset.provenance,
        )
        return camera_distortion_provenance(descriptor)

    def _camera_geometry_sidecars(
        self, sensor_id: str, observation_id: str
    ) -> tuple[ProvenanceRef, ...]:
        if sensor_id not in _COOPDET3D_R4_DIAGNOSTIC_PROJECTIONS:
            # The pinned converter publishes no R4 east projection, so even an
            # optical-basis claim would exceed the available evidence.
            return ()
        upstream = self._coopdet_projection_source(sensor_id)
        descriptor = CameraGeometryDescriptor(
            observation_id=observation_id,
            optical_convention=CameraOpticalConvention.OPENCV_PINHOLE_XYZ,
            optical_to_sensor_basis=(
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 1.0),
            ),
            physical_sensor_frame_id=sensor_id,
            derivation_method=(
                "identity optical basis bound only to the pinned CoopDet3D "
                "direct lidar2image OpenCV homogeneous-projection candidate; "
                "it does not accept the candidate calibration or pixel domain"
            ),
            upstream_reference=upstream,
        )
        return (camera_geometry_provenance(descriptor),)

    def _sensor_observation(
        self,
        *,
        split: str,
        scene_uid: str,
        sensor_id: str,
        filename: str,
        agent_id: str,
        modality: SensorModality,
        reference_decimal: Decimal,
        reference_timestamp: float,
        association_source: ProvenanceRef,
        intrinsic: tuple[tuple[float, float, float], ...] | None,
        extrinsic: CalibrationDescriptor | None,
        calibration_sources: tuple[ProvenanceRef, ...],
        timestamp_evidence: dict[str, str],
    ) -> SensorObservation:
        category = "images" if modality is SensorModality.CAMERA else "point_clouds"
        path = self.config.dataset_root / split / category / sensor_id / filename
        require_payload(path, f"{sensor_id} observation", dataset_id="TUMTraf-V2X")
        native_timestamp = _timestamp_from_filename(filename, expected_sensor=sensor_id)
        sensor_timestamp = float(native_timestamp)
        delta = reference_timestamp - sensor_timestamp
        exact_delta = reference_decimal - native_timestamp
        timestamp_evidence[f"sensor_timestamp_native:{sensor_id}"] = _decimal_text(native_timestamp)
        timestamp_evidence[f"signed_delta_seconds_exact:{sensor_id}"] = _decimal_text(exact_delta)
        payload = ProvenanceRef(
            source_id=f"TUMTraf-V2X.R4.{split}.{sensor_id}",
            uri=raw_ref(self.config.dataset_root, path, dataset_id="TUMTraf-V2X"),
        )
        observation_id = f"{scene_uid}:native:{sensor_id}"
        camera_sidecars: tuple[ProvenanceRef, ...] = ()
        camera_metadata: dict[str, bool] = {}
        if modality is SensorModality.CAMERA:
            camera_sidecars = (
                self._camera_distortion_sidecar(sensor_id, observation_id),
                *self._camera_geometry_sidecars(sensor_id, observation_id),
            )
            camera_metadata = {
                "native_camera_distortion_parameters_preserved": True,
                "native_camera_intrinsic_candidates_preserved_in_provenance": True,
                "camera_intrinsic_candidate_accepted": False,
                "camera_pixel_domain_rectification_state_known": False,
                "camera_calibration_training_eligible": False,
                "camera_projection_candidate_available": (
                    sensor_id in _COOPDET3D_R4_DIAGNOSTIC_PROJECTIONS
                ),
                "camera_projection_candidate_accepted": False,
                "camera_projection_candidate_transform_graph_eligible": False,
            }
        descriptor = SensorDescriptor(
            image_height=(
                int(self._assets[_AUXILIARY_FILES[sensor_id]].value["image_height"])
                if modality is SensorModality.CAMERA
                else None
            ),
            image_width=(
                int(self._assets[_AUXILIARY_FILES[sensor_id]].value["image_width"])
                if modality is SensorModality.CAMERA
                else None
            ),
            point_feature_schema=None,
            metadata_mask={
                "native_filename_timestamp_retained_in_scene_provenance": True,
                "payload_bytes_loaded_by_adapter": False,
                "calibration_covariance_known": False,
                **camera_metadata,
            },
        )
        return SensorObservation(
            observation_id=observation_id,
            sensor_id=sensor_id,
            agent_id=agent_id,
            modality=modality,
            data_ref=payload.uri or "",
            frame_id=sensor_id,
            synchronization=SynchronizationDescriptor(
                reference_clock="TUMTraf R4 ROS/native filename clock",
                temporal_regime=TemporalRegime.NEAR_SYNCHRONOUS_PAIR,
                hardware_synced=None,
                posthoc_matched=True,
                nominal_rate_hz=None,
                sensor_timestamp=sensor_timestamp,
                annotation_timestamp=reference_timestamp,
                reference_timestamp=reference_timestamp,
                delta_t_seconds=delta,
                pairing_time_error_seconds=abs(delta),
                frame_offset=None,
                sync_quality=None,
            ),
            descriptor=descriptor,
            intrinsic=intrinsic,
            extrinsic_sensor_to_agent=extrinsic,
            unsafe_or_opaque_metadata_encoding=None,
            provenance=(
                payload,
                association_source,
                *calibration_sources,
                *camera_sidecars,
            ),
        )

    def _world_object(
        self,
        *,
        scene_uid: str,
        object_id: str,
        raw_object: Mapping[str, Any],
        frame_key: str,
        reference_timestamp: float,
        source: ProvenanceRef,
    ) -> WorldObject:
        data = _require_mapping(raw_object.get("object_data"), "TUMTraf object_data")
        cuboid = _require_mapping(data.get("cuboid"), "TUMTraf cuboid")
        values = _require_list(cuboid.get("val"), "TUMTraf cuboid val")
        if len(values) != 10:
            raise AdapterValidationError("TUMTraf 3D cuboid must have 10 values")
        try:
            numeric = tuple(float(value) for value in values)
        except (TypeError, ValueError) as error:
            raise AdapterValidationError("TUMTraf cuboid contains non-numeric values") from error
        if not all(math.isfinite(value) for value in numeric):
            raise AdapterValidationError("TUMTraf cuboid contains NaN or infinity")
        quaternion = numeric[3:7]
        if abs(math.sqrt(sum(value * value for value in quaternion)) - 1.0) > 1e-5:
            raise AdapterValidationError("TUMTraf native cuboid quaternion is not unit length")
        if any(value <= 0 for value in numeric[7:10]):
            raise AdapterValidationError("TUMTraf cuboid has non-positive dimensions")
        raw_class = str(data.get("type", ""))
        if not raw_class:
            raise AdapterValidationError("TUMTraf object has no native class")
        native_name = data.get("name")
        member_pointer = _object_member_pointer(frame_key, object_id)
        identity_policy_id = _nullable_native_identity_policy(
            raw_object_key=object_id,
            raw_class=raw_class,
            native_name=native_name,
            frame_key=frame_key,
            source=source,
        )
        attributes, raw_attributes = _attribute_maps(cuboid.get("attributes", {}))
        sensor_id = str(attributes.get("sensor_id", INFRASTRUCTURE_LIDAR))
        point_count_raw = attributes.get("num_points")
        point_count = int(point_count_raw) if isinstance(point_count_raw, (int, float)) else None
        occlusion = attributes.get("occlusion_level")
        occluded = None
        if isinstance(occlusion, str) and occlusion:
            occluded = occlusion.upper() not in {"NOT_OCCLUDED", "NONE"}
        if identity_policy_id is None:
            object_uid = f"{scene_uid}:object:{object_id}"
            dataset_object_id: str | None = object_id
            track_id: str | None = object_id
            source_annotation_id: str | None = object_id
            object_state: dict[str, Any] = {
                "native_openlabel_name": native_name,
                "native_cuboid_name": cuboid.get("name"),
                "native_cuboid_attributes": raw_attributes,
                "native_coordinate_frame": INFRASTRUCTURE_LIDAR,
            }
            provenance_note: Mapping[str, Any] = {
                "raw_native_object_key": object_id,
                "native_identity_available": True,
                "native_name": native_name,
            }
        else:
            object_uid = _bookkeeping_object_uid(
                scene_uid=scene_uid,
                source=source,
                member_pointer=member_pointer,
                raw_object_key=object_id,
            )
            dataset_object_id = None
            track_id = None
            source_annotation_id = None
            uid_classification = {
                "kind": "canonical bookkeeping identity",
                "native": False,
                "scope": "scene-local",
                "persistent": False,
                "is_track_id": False,
                "is_dataset_object_id": False,
            }
            object_state = {
                "native_openlabel_name": native_name,
                "native_cuboid_name": cuboid.get("name"),
                "native_cuboid_attributes": raw_attributes,
                "native_coordinate_frame": INFRASTRUCTURE_LIDAR,
                "raw_native_object_key": object_id,
                "native_identity_available": False,
                "tracking_identity_valid": False,
                "canonical_annotation_uid": object_uid,
                "canonical_annotation_uid_classification": uid_classification,
                "identity_compatibility_policy_id": identity_policy_id,
                "identity_compatibility_policy_implementation_version": (
                    IDENTITY_COMPATIBILITY_POLICY_IMPLEMENTATION_VERSION
                ),
            }
            provenance_note = {
                "compatibility_policy_id": identity_policy_id,
                "compatibility_policy_implementation_version": (
                    IDENTITY_COMPATIBILITY_POLICY_IMPLEMENTATION_VERSION
                ),
                "compatibility_interpretation": (
                    "valid native geometry/semantics with unavailable authoritative "
                    "native object identity"
                ),
                "raw_dataset_mutation": False,
                "raw_native_object_key": object_id,
                "native_identity_available": False,
                "canonical_annotation_uid": object_uid,
                "canonical_annotation_uid_classification": uid_classification,
                "source_json": {
                    "dataset_id": "TUMTraf-V2X",
                    "dataset_root_relative_path": _dataset_relative_source_path(source),
                    "raw_file_sha256": source.sha256,
                    "openlabel_frame_key": frame_key,
                    "json_member_location": member_pointer,
                },
                "native_object": _to_builtin(raw_object),
            }
        row_source = ProvenanceRef(
            source_id=f"{source.source_id}.object",
            uri=None if source.uri is None else f"{source.uri}{member_pointer}",
            sha256=source.sha256,
            note=json.dumps(provenance_note, sort_keys=True, separators=(",", ":")),
        )
        return WorldObject(
            object_uid=object_uid,
            dataset_object_id=dataset_object_id,
            track_id=track_id,
            raw_class=raw_class,
            canonical_class=_canonical_class(raw_class),
            canonical_parent="dynamic_object",
            box3d=Box3D(
                center_xyz=numeric[:3],
                size_lwh=numeric[7:10],
                orientation=Orientation3D(
                    quaternion_xyzw=quaternion,
                    roll_pitch_yaw=None,
                    observed_dof_mask=(True, True, True),
                ),
                frame_id=INFRASTRUCTURE_LIDAR,
            ),
            box_timestamp=reference_timestamp,
            velocity=None,
            acceleration=None,
            state=object_state,
            visibility={
                sensor_id: VisibilityState(
                    in_fov=None,
                    visible=None,
                    occluded=occluded,
                    lidar_supported=point_count > 0 if point_count is not None else None,
                    point_count=point_count,
                    derivation_method="native R4 cuboid attributes",
                )
            },
            annotation_quality=None,
            source_annotation_id=source_annotation_id,
            supervision_origin=SupervisionOrigin.NATIVE,
            provenance=(row_source,),
        )

    def _load_projection_descriptors(self) -> tuple[ProjectionDescriptor, ...]:
        descriptors: list[ProjectionDescriptor] = []
        for sensor_id in CAMERAS:
            descriptor = tumtraf_r4_diagnostic_projection(sensor_id)
            if descriptor is None:
                # The pinned R4 converter never publishes an east-camera
                # matrix.  Do not substitute an R02 dev-kit placeholder.
                continue
            descriptors.append(descriptor)
        return tuple(descriptors)

    def _map_context(self) -> MapContext:
        if self._map_context_cache is not None:
            return self._map_context_cache
        asset = self._assets["src/map/map.zip"]
        with ZipFile(asset.path, "r") as archive:
            names = archive.namelist()
            if names != ["lane_samples.json"]:
                raise AdapterValidationError(f"Unexpected official TUMTraf map members: {names}")
            with archive.open("lane_samples.json") as handle:
                value = json.load(handle)
        root = _require_mapping(value, "TUMTraf lane_samples map")
        provenance = _provenance_with_note(
            asset.provenance,
            source_id="tum-traffic-dataset.dev-kit.hd_map",
            note={
                "member": "lane_samples.json",
                "official_loader": f"src/map/hd_map.py::load_map_for_local_frame@{DEVKIT_COMMIT}",
                "local_frame": "s110_base",
                "zero_plane": True,
            },
        )
        lanes: list[MapFeature] = []
        for road_row in _require_list(root.get("roads"), "TUMTraf map roads"):
            road = _require_mapping(road_row, "TUMTraf map road")
            road_id = road.get("road")
            for section_row in _require_list(road.get("laneSections"), "TUMTraf lane sections"):
                section = _require_mapping(section_row, "TUMTraf lane section")
                section_id = section.get("laneSection")
                for lane_row in _require_list(section.get("lanes"), "TUMTraf lanes"):
                    lane = _require_mapping(lane_row, "TUMTraf lane")
                    samples = np.asarray(lane.get("samples"), dtype=np.float64)
                    if samples.ndim != 2 or samples.shape[1] != 3 or not np.isfinite(samples).all():
                        raise AdapterValidationError("TUMTraf HD-map lane samples are malformed")
                    if len(samples) <= 1:
                        continue
                    homogeneous = np.column_stack((samples, np.ones(len(samples))))
                    transformed = (_MAP_TO_S110_BASE @ homogeneous.T).T[:, :3]
                    transformed[:, 2] = 0.0
                    lane_index = lane.get("lane")
                    lane_native_id = lane.get("laneId")
                    lanes.append(
                        MapFeature(
                            feature_id=f"road:{road_id}:section:{section_id}:lane:{lane_index}:id:{lane_native_id}",
                            feature_kind="lane_centerline",
                            geometry_xyz=tuple(tuple(float(x) for x in point) for point in transformed),
                            attributes={
                                "road_id": road_id,
                                "lane_section": section_id,
                                "lane_index": lane_index,
                                "native_lane_id": lane_native_id,
                                "native_z_zeroed_by_official_loader": True,
                            },
                            supervision_origin=SupervisionOrigin.DERIVED_GEOMETRY,
                            provenance=(provenance,),
                        )
                    )
        self._map_context_cache = MapContext(
            map_id=str(root.get("mapFilename", "TUMTraf-R4-official-HD-map")),
            coordinate_frame_id=S110_BASE_FRAME,
            lanes=tuple(lanes),
            lane_boundaries=(),
            crosswalks=(),
            stop_lines=(),
            intersections=(),
            provenance=(provenance,),
        )
        return self._map_context_cache


class TUMTrafOpenLABELExporter:
    """Minimal deterministic official-format prediction exporter/readback helper."""

    @staticmethod
    def payload(
        scene: CooperativeScene, predictions: Sequence[WorldObject]
    ) -> Mapping[str, Any]:
        if scene.evaluation_protocol.output_format != "OpenLABEL":
            raise AdapterValidationError("Scene is not configured for OpenLABEL output")
        frame_key = scene.provenance.raw_record_ids.get("openlabel_frame_key")
        timestamp_identity = scene.provenance.raw_record_ids.get(
            "openlabel_reference_timestamp_native"
        )
        if not frame_key or not timestamp_identity:
            raise AdapterValidationError("TUMTraf scene lacks native frame/timestamp identity")
        objects: dict[str, Any] = {}
        for prediction in predictions:
            if prediction.box3d.frame_id != scene.evaluation_protocol.evaluation_frame:
                raise AdapterValidationError("TUMTraf prediction is not in the official evaluation frame")
            identity_policy_id = prediction.state.get(
                "identity_compatibility_policy_id"
            )
            bookkeeping_classification = prediction.state.get(
                "canonical_annotation_uid_classification"
            )
            has_nonnative_bookkeeping_identity = (
                isinstance(bookkeeping_classification, Mapping)
                and bookkeeping_classification.get("native") is False
            )
            has_policy_provenance = False
            for source in prediction.provenance:
                if source.note is None:
                    continue
                try:
                    note = json.loads(source.note)
                except (json.JSONDecodeError, TypeError):
                    continue
                if not isinstance(note, Mapping):
                    continue
                note_classification = note.get(
                    "canonical_annotation_uid_classification"
                )
                if (
                    note.get("compatibility_policy_id")
                    in {
                        EMPTY_NATIVE_OBJECT_KEY_POLICY_ID,
                        LITERAL_SLASH_P_NATIVE_OBJECT_KEY_POLICY_ID,
                    }
                    or (
                        isinstance(note_classification, Mapping)
                        and note_classification.get("native") is False
                    )
                ):
                    has_policy_provenance = True
                    break
            has_bookkeeping_uid_namespace = (
                _CANONICAL_ANNOTATION_ROW_BOOKKEEPING_UID.fullmatch(
                    prediction.object_uid
                )
                is not None
            )
            if (
                identity_policy_id is not None
                or has_nonnative_bookkeeping_identity
                or has_policy_provenance
                or has_bookkeeping_uid_namespace
            ):
                raise AdapterValidationError(
                    "TUMTraf export cannot promote a nonnative scene-local canonical "
                    "bookkeeping UID into an OpenLABEL object identity"
                )
            object_id = prediction.dataset_object_id or prediction.object_uid
            quaternion = prediction.box3d.orientation.quaternion_xyzw
            if quaternion is None:
                raise AdapterValidationError("TUMTraf export requires a prediction quaternion")
            score = prediction.state.get("prediction_score")
            numeric_attributes = []
            if isinstance(score, (int, float)):
                numeric_attributes.append({"name": "score", "val": float(score)})
            objects[object_id] = {
                "object_data": {
                    "name": str(
                        prediction.state.get(
                            "native_openlabel_name", f"{prediction.raw_class}_{object_id[:8]}"
                        )
                    ),
                    "type": prediction.raw_class,
                    "cuboid": {
                        "name": "shape3D",
                        "val": [
                            *prediction.box3d.center_xyz,
                            *quaternion,
                            *prediction.box3d.size_lwh,
                        ],
                        "attributes": {
                            "text": [
                                {"name": "sensor_id", "val": scene.evaluation_protocol.evaluation_frame}
                            ],
                            "num": numeric_attributes,
                            "boolean": [],
                        },
                    },
                }
            }
        return {
            "openlabel": {
                "metadata": {"schema_version": "1.0.0"},
                "coordinate_systems": {},
                "frames": {
                    frame_key: {
                        "frame_properties": {"timestamp": float(Decimal(timestamp_identity))},
                        "objects": objects,
                    }
                },
            }
        }

    @classmethod
    def write(
        cls, scene: CooperativeScene, predictions: Sequence[WorldObject], destination: Path
    ) -> str:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = cls.payload(scene, predictions)
        path.write_bytes(canonical_json_bytes(payload))
        return file_sha256(path)

    @staticmethod
    def readback(path: Path, *, coordinate_frame_id: str) -> tuple[OpenLABELPredictionReadback, ...]:
        value = _require_mapping(json.loads(Path(path).read_text(encoding="utf-8")), "prediction root")
        openlabel = _require_mapping(value.get("openlabel"), "prediction openlabel")
        frames = _require_mapping(openlabel.get("frames"), "prediction frames")
        if len(frames) != 1:
            raise AdapterValidationError("Prediction OpenLABEL must contain exactly one frame")
        frame_key, frame = next(iter(frames.items()))
        frame = _require_mapping(frame, "prediction frame")
        properties = _require_mapping(frame.get("frame_properties"), "prediction frame properties")
        timestamp = str(properties.get("timestamp"))
        objects = _require_mapping(frame.get("objects", {}), "prediction objects")
        result: list[OpenLABELPredictionReadback] = []
        for object_id, raw in objects.items():
            data = _require_mapping(_require_mapping(raw, "prediction object").get("object_data"), "prediction object_data")
            cuboid = _require_mapping(data.get("cuboid"), "prediction cuboid")
            values = tuple(float(item) for item in _require_list(cuboid.get("val"), "prediction cuboid values"))
            if len(values) != 10:
                raise AdapterValidationError("Prediction cuboid must contain 10 values")
            result.append(
                OpenLABELPredictionReadback(
                    frame_key=str(frame_key),
                    object_id=str(object_id),
                    raw_class=str(data.get("type")),
                    center_xyz=values[:3],
                    quaternion_xyzw=values[3:7],
                    size_lwh=values[7:10],
                    coordinate_frame_id=coordinate_frame_id,
                    reference_timestamp_identity=timestamp,
                )
            )
        return tuple(result)


__all__ = [
    "ADAPTER_ID",
    "ADAPTER_VERSION",
    "CAMERAS",
    "COOPDET3D_COMMIT",
    "COOPDET3D_CONVERTER_PATH",
    "COOPDET3D_CONVERTER_SHA256",
    "DEVKIT_COMMIT",
    "EMPTY_NATIVE_OBJECT_KEY_POLICY_ID",
    "EMPTY_NATIVE_OBJECT_KEY_POLICY_SHA256",
    "IDENTITY_COMPATIBILITY_POLICY_IMPLEMENTATION_VERSION",
    "IDENTITY_POLICY_MINIMUM_ADAPTER_VERSION",
    "IMPOSSIBLE_CUBOID_QUARANTINE_IMPLEMENTATION_VERSION",
    "IMPOSSIBLE_CUBOID_QUARANTINE_MINIMUM_ADAPTER_VERSION",
    "IMPOSSIBLE_CUBOID_QUARANTINE_POLICY_ID",
    "IMPOSSIBLE_CUBOID_QUARANTINE_POLICY_SHA256",
    "INFRASTRUCTURE_LIDAR",
    "LAYOUT_ID",
    "LITERAL_SLASH_P_NATIVE_OBJECT_KEY_POLICY_ID",
    "LITERAL_SLASH_P_NATIVE_OBJECT_KEY_POLICY_SHA256",
    "OpenLABELPredictionReadback",
    "ProjectionDescriptor",
    "REGISTERED_LIDAR",
    "TUMTrafAdapterConfig",
    "TUMTrafOpenLABELExporter",
    "TUMTrafV2XAdapter",
    "VARIANT",
    "VEHICLE_LIDAR",
    "tumtraf_r4_diagnostic_projection",
    "tumtraf_layout_descriptor",
]
