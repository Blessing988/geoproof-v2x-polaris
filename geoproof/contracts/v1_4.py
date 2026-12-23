"""Frozen GeoProof-V2X Dataset Contract v1.4 domain types.

The types in this module are deliberately free of raw-dataset loader logic and
neural-framework dependencies.  Geometry is serialized as immutable tuples;
runtime NumPy conversion belongs in :mod:`geoproof.geometry`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Literal, Mapping, TypeAlias

from pydantic import JsonValue as PydanticJsonValue

from geoproof.exceptions import ContractValidationError, HiddenGroundTruthError

CONTRACT_VERSION = "1.4"

JSONScalar: TypeAlias = str | int | float | bool | None
JSONValue: TypeAlias = PydanticJsonValue

Vector2: TypeAlias = tuple[float, float]
Vector3: TypeAlias = tuple[float, float, float]
Vector6: TypeAlias = tuple[float, float, float, float, float, float]
Matrix3: TypeAlias = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]
Matrix4: TypeAlias = tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]
Matrix6: TypeAlias = tuple[
    tuple[float, float, float, float, float, float],
    tuple[float, float, float, float, float, float],
    tuple[float, float, float, float, float, float],
    tuple[float, float, float, float, float, float],
    tuple[float, float, float, float, float, float],
    tuple[float, float, float, float, float, float],
]


def freeze_json(value: JSONValue) -> JSONValue:
    """Return a recursively immutable JSON-compatible value."""

    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): freeze_json(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(freeze_json(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ContractValidationError(
        f"Value of type {type(value).__name__} is not JSON-compatible"
    )


def _freeze_field(instance: object, name: str) -> None:
    object.__setattr__(instance, name, freeze_json(getattr(instance, name)))


def _require_sha256(value: str | None, field_name: str) -> None:
    if value is not None and re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ContractValidationError(f"{field_name} must be lowercase SHA-256")


def _require_finite(values: tuple[float, ...], field_name: str) -> None:
    if not all(math.isfinite(float(value)) for value in values):
        raise ContractValidationError(f"{field_name} contains a non-finite value")


def _validate_matrix4(matrix: Matrix4, field_name: str) -> None:
    flat = tuple(value for row in matrix for value in row)
    _require_finite(flat, field_name)
    if any(abs(float(a) - float(b)) > 1e-9 for a, b in zip(matrix[3], (0, 0, 0, 1))):
        raise ContractValidationError(
            f"{field_name} is not homogeneous: last row must be [0, 0, 0, 1]"
        )
    rotation = matrix[:3]
    for row_index in range(3):
        for column_index in range(3):
            dot = sum(
                float(rotation[row_index][axis])
                * float(rotation[column_index][axis])
                for axis in range(3)
            )
            expected = 1.0 if row_index == column_index else 0.0
            if abs(dot - expected) > 1e-6:
                raise ContractValidationError(
                    f"{field_name} rotation is not orthonormal"
                )
    determinant = (
        rotation[0][0]
        * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
        - rotation[0][1]
        * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
        + rotation[0][2]
        * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0])
    )
    if abs(float(determinant) - 1.0) > 1e-6:
        raise ContractValidationError(f"{field_name} rotation determinant is not +1")


def _validate_covariance6(matrix: Matrix6, field_name: str) -> None:
    flat = tuple(float(value) for row in matrix for value in row)
    _require_finite(flat, field_name)
    for row in range(6):
        if float(matrix[row][row]) < 0:
            raise ContractValidationError(f"{field_name} has negative diagonal variance")
        for column in range(row + 1, 6):
            if abs(float(matrix[row][column]) - float(matrix[column][row])) > 1e-9:
                raise ContractValidationError(f"{field_name} is not symmetric")


class AgentRole(str, Enum):
    VEHICLE = "vehicle"
    INFRASTRUCTURE = "infrastructure"


class SensorModality(str, Enum):
    CAMERA = "camera"
    LIDAR = "lidar"
    RADAR = "radar"
    OTHER = "other"


class CooperationMode(str, Enum):
    SOLO_V = "solo_v"
    SOLO_I = "solo_i"
    V2V = "v2v"
    I2V = "i2v"
    V2I = "v2i"
    I2I = "i2i"
    VC = "vc"
    IC = "ic"
    MIXED = "mixed"


class TemporalRegime(str, Enum):
    EXACT_SIMULATION = "exact_simulation"
    CLOCK_SYNCHRONIZED = "clock_synchronized"
    NEAREST_MATCH = "nearest_match"
    NEAR_SYNCHRONOUS_PAIR = "near_synchronous_pair"
    ASYNCHRONOUS = "asynchronous"
    SEQUENTIAL = "sequential"
    UNKNOWN = "unknown"


class SupervisionOrigin(str, Enum):
    NATIVE = "native"
    DERIVED_GEOMETRY = "derived_geometry"
    DERIVED_MATCHING = "derived_matching"
    SYNTHETIC_INTERVENTION = "synthetic_intervention"
    PSEUDO_LABEL = "pseudo_label"


class SplitSourceKind(str, Enum):
    DOWNLOAD_DIRECTORY = "download_directory"
    OFFICIAL_MANIFEST = "official_manifest"
    OFFICIAL_PROTOCOL = "official_protocol"
    DOCUMENTED_EXPERIMENT = "documented_experiment"


class ReceiverSourceKind(str, Enum):
    NATIVE_METADATA = "native_metadata"
    OFFICIAL_EVALUATION_PROTOCOL = "official_evaluation_protocol"
    OFFICIAL_MANIFEST = "official_manifest"
    EXPERIMENTAL_POLICY = "experimental_policy"
    UNKNOWN = "unknown"


class ManifestRecordGranularity(str, Enum):
    DATASET = "dataset"
    SPLIT = "split"
    SCENE = "scene"
    SEQUENCE = "sequence"
    COOPERATIVE_PAIR_RECORD = "cooperative_pair_record"
    LOGICAL_FRAME = "logical_frame"
    AGENT_FRAME = "agent_frame"
    SENSOR_OBSERVATION = "sensor_observation"
    TRAJECTORY_SCENE_MANIFEST = "trajectory_scene_manifest"


class GroundTruthState(str, Enum):
    AVAILABLE = "available"
    PARTIAL = "partial"
    HIDDEN = "hidden"
    UNRELEASED = "unreleased"
    NOT_APPLICABLE = "not_applicable"
    UNKNOWN = "unknown"


class MissingAssetState(str, Enum):
    ABSENT = "absent"
    ZERO_BYTE = "zero_byte"
    CORRUPT = "corrupt"
    UNREADABLE = "unreadable"


class IntegrityClassification(str, Enum):
    RESOLVED = "resolved"
    EXPECTED_RELEASE_BEHAVIOR = "expected release behavior"
    RECOVERABLE_ACQUISITION_DEFECT = "recoverable acquisition defect"
    QUARANTINED = "quarantined"
    SAFE_TO_MASK_DURING_TRAINING = "safe to mask during training"
    BLOCKS_TRAINING = "blocks training"
    BLOCKS_EVALUATION = "blocks evaluation"
    STILL_UNRESOLVED = "still unresolved"


class ReviewStatus(str, Enum):
    PROPOSED = "proposed"
    APPROVED = "approved"
    SUPERSEDED = "superseded"


class ClassScopeStatus(str, Enum):
    EXHAUSTIVE = "exhaustive"
    PARTIAL = "partial"
    OUT_OF_SCOPE = "out_of_scope"
    UNKNOWN = "unknown"


class AnnotationUnit(str, Enum):
    ANNOTATION_ROWS = "annotation_rows"
    BOXES = "boxes"
    UNIQUE_OBJECT_IDS = "unique_object_ids"
    UNIQUE_TRACK_IDS = "unique_track_ids"
    TRAJECTORIES = "trajectories"
    TRAJECTORY_STATES = "trajectory_states"
    SCENE_MANIFESTS = "scene_manifests"


@dataclass(frozen=True, slots=True)
class ProvenanceRef:
    source_id: str
    uri: str | None = None
    revision: str | None = None
    sha256: str | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        if not self.source_id:
            raise ContractValidationError("ProvenanceRef.source_id is required")
        _require_sha256(self.sha256, "ProvenanceRef.sha256")


@dataclass(frozen=True, slots=True)
class OverlayDigest:
    overlay_id: str
    schema_version: str
    sha256: str
    source_path: str | None = None

    def __post_init__(self) -> None:
        if not self.overlay_id or not self.schema_version:
            raise ContractValidationError("Overlay ID and schema version are required")
        _require_sha256(self.sha256, "OverlayDigest.sha256")


@dataclass(frozen=True, slots=True)
class RawLayoutVariant:
    layout_id: str
    dataset_id: str
    release_id: str
    description: str
    native_format: str
    authoritative_root_roles: tuple[str, ...]
    detector_version: str | None
    source_reference: ProvenanceRef

    def __post_init__(self) -> None:
        if not all((self.layout_id, self.dataset_id, self.release_id, self.native_format)):
            raise ContractValidationError("Raw layout identity fields are required")
        if not self.authoritative_root_roles:
            raise ContractValidationError("A raw layout must declare root roles")
        if len(set(self.authoritative_root_roles)) != len(self.authoritative_root_roles):
            raise ContractValidationError("Raw layout root roles must be unique")


@dataclass(frozen=True, slots=True)
class PayloadRootOverride:
    logical_role: str
    physical_root: str
    applies_to_split: str | None
    applies_to_variant: str | None
    reason: str
    priority: int
    provenance: ProvenanceRef
    expected_inventory_digest: str | None = None

    def __post_init__(self) -> None:
        if not self.logical_role or not self.physical_root or not self.reason:
            raise ContractValidationError("Payload root role, path, and reason are required")
        _require_sha256(
            self.expected_inventory_digest,
            "PayloadRootOverride.expected_inventory_digest",
        )


@dataclass(frozen=True, slots=True)
class SplitAssignmentProvenance:
    # None is the only legal representation of an official-manifest miss.
    assigned_split: str | None
    raw_split: str
    source_kind: SplitSourceKind
    manifest_ref: ProvenanceRef | None
    manifest_sha256: str | None
    assignment_key: str
    manifest_record_granularity: ManifestRecordGranularity
    assignment_rule: str
    official: bool
    official_subset_memberships: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.raw_split or not self.assignment_key or not self.assignment_rule:
            raise ContractValidationError("Split assignment provenance is incomplete")
        if self.source_kind is SplitSourceKind.OFFICIAL_MANIFEST:
            if self.manifest_ref is None or self.manifest_sha256 is None:
                raise ContractValidationError(
                    "Official manifest assignments require reference and SHA-256"
                )
        _require_sha256(self.manifest_sha256, "manifest_sha256")
        if len(set(self.official_subset_memberships)) != len(
            self.official_subset_memberships
        ):
            raise ContractValidationError("Official split subset memberships must be unique")
        if self.assigned_split is None and self.official_subset_memberships:
            raise ContractValidationError(
                "An unassigned record cannot have official subset memberships"
            )

    @property
    def is_unassigned(self) -> bool:
        return self.assigned_split is None


@dataclass(frozen=True, slots=True)
class ReceiverSelectionProvenance:
    source_kind: ReceiverSourceKind
    cooperation_mode: CooperationMode
    selector: str
    source_reference: ProvenanceRef | None
    stable_under_agent_reordering: bool
    training_receiver_randomized: bool

    def __post_init__(self) -> None:
        if not self.selector:
            raise ContractValidationError("Receiver selector is required")
        if not self.stable_under_agent_reordering:
            raise ContractValidationError(
                "Receiver selection must be stable under agent reordering"
            )


@dataclass(frozen=True, slots=True)
class DatasetVariantProvenance:
    dataset_id: str
    source_family: str
    dataset_version: str | None
    release_version: str | None
    dataset_variant: str | None
    sequence_id: str | None
    raw_split: str
    raw_sample_id: str
    raw_layout_variant: RawLayoutVariant
    payload_root_overrides: tuple[PayloadRootOverride, ...]
    split_assignment_provenance: SplitAssignmentProvenance
    dataset_root_identity: str

    def __post_init__(self) -> None:
        if self.dataset_id != self.raw_layout_variant.dataset_id:
            raise ContractValidationError("Dataset and raw-layout IDs disagree")
        if not all(
            (
                self.dataset_id,
                self.source_family,
                self.raw_split,
                self.raw_sample_id,
                self.dataset_root_identity,
            )
        ):
            raise ContractValidationError("Dataset provenance identity is incomplete")


@dataclass(frozen=True, slots=True)
class SynchronizationDescriptor:
    reference_clock: str | None
    temporal_regime: TemporalRegime
    hardware_synced: bool | None
    posthoc_matched: bool
    nominal_rate_hz: float | None
    sensor_timestamp: float | None
    annotation_timestamp: float | None
    reference_timestamp: float | None
    delta_t_seconds: float | None
    pairing_time_error_seconds: float | None
    frame_offset: int | None
    sync_quality: float | None

    def __post_init__(self) -> None:
        for name in (
            "nominal_rate_hz",
            "sensor_timestamp",
            "annotation_timestamp",
            "reference_timestamp",
            "delta_t_seconds",
            "pairing_time_error_seconds",
            "sync_quality",
        ):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ContractValidationError(f"{name} must be finite when known")
        if self.nominal_rate_hz is not None and self.nominal_rate_hz <= 0:
            raise ContractValidationError("nominal_rate_hz must be positive")
        if self.sync_quality is not None and not 0 <= self.sync_quality <= 1:
            raise ContractValidationError("sync_quality must be in [0, 1]")
        if (
            self.sensor_timestamp is not None
            and self.reference_timestamp is not None
            and self.delta_t_seconds is not None
        ):
            expected = self.reference_timestamp - self.sensor_timestamp
            if abs(expected - self.delta_t_seconds) > 1e-9:
                raise ContractValidationError(
                    "delta_t_seconds must equal reference minus sensor time"
                )


@dataclass(frozen=True, slots=True)
class CalibrationDescriptor:
    calibration_id: str
    source_frame: str
    target_frame: str
    transform_4x4: Matrix4
    calibration_method: str | None
    calibration_timestamp: float | None
    is_static: bool | None
    nominal_accuracy: Vector6 | None
    covariance_6x6: Matrix6 | None
    covariance_known: bool
    source_reference: ProvenanceRef

    def __post_init__(self) -> None:
        if not self.calibration_id or not self.source_frame or not self.target_frame:
            raise ContractValidationError("Calibration frame identity is required")
        if self.source_frame == self.target_frame:
            raise ContractValidationError("Calibration edge cannot be a self edge")
        _validate_matrix4(self.transform_4x4, "transform_4x4")
        if self.covariance_known != (self.covariance_6x6 is not None):
            raise ContractValidationError(
                "covariance_known must exactly reflect covariance_6x6 availability"
            )
        if self.covariance_6x6 is not None:
            _validate_covariance6(self.covariance_6x6, "covariance_6x6")


@dataclass(frozen=True, slots=True)
class TransformEdge:
    edge_id: str
    calibration: CalibrationDescriptor
    timestamp: float | None
    is_nominal: bool
    supervision_origin: SupervisionOrigin


@dataclass(frozen=True, slots=True)
class TransformGraphSnapshot:
    frames: tuple[str, ...]
    edges: tuple[TransformEdge, ...]

    def __post_init__(self) -> None:
        if len(set(self.frames)) != len(self.frames):
            raise ContractValidationError("Transform graph frames must be unique")
        frame_set = set(self.frames)
        edge_ids: set[str] = set()
        for edge in self.edges:
            if edge.edge_id in edge_ids:
                raise ContractValidationError("Transform edge IDs must be unique")
            edge_ids.add(edge.edge_id)
            if (
                edge.calibration.source_frame not in frame_set
                or edge.calibration.target_frame not in frame_set
            ):
                raise ContractValidationError(
                    f"Transform edge {edge.edge_id} references an unknown frame"
                )


@dataclass(frozen=True, slots=True)
class MetadataEncodingDescriptor:
    format: str
    encoding_id: str
    observed_tags_or_types: tuple[str, ...]
    decoder_id: str | None
    decoder_version: str | None
    decoder_policy_digest: str | None
    unknown_tag_behavior: Literal["fail"]
    source_digest: str | None
    decoded: bool

    def __post_init__(self) -> None:
        _require_sha256(self.decoder_policy_digest, "decoder_policy_digest")
        _require_sha256(self.source_digest, "source_digest")
        if self.decoded and (self.decoder_id is None or self.decoder_version is None):
            raise ContractValidationError(
                "Decoded opaque metadata requires decoder identity and version"
            )


@dataclass(frozen=True, slots=True)
class SensorDescriptor:
    model: str | None = None
    manufacturer: str | None = None
    image_height: int | None = None
    image_width: int | None = None
    horizontal_fov_deg: float | None = None
    vertical_fov_deg: float | None = None
    lidar_beam_count: int | None = None
    max_range_m: float | None = None
    point_feature_schema: tuple[str, ...] | None = None
    nominal_rate_hz: float | None = None
    sensor_height_m: float | None = None
    calibration_quality: float | None = None
    metadata_mask: Mapping[str, bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _freeze_field(self, "metadata_mask")
        for name in ("image_height", "image_width", "lidar_beam_count"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ContractValidationError(f"{name} must be positive")
        for name in ("max_range_m", "nominal_rate_hz", "sensor_height_m"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ContractValidationError(f"{name} must be finite and positive")


@dataclass(frozen=True, slots=True)
class SensorObservation:
    observation_id: str
    sensor_id: str
    agent_id: str
    modality: SensorModality
    data_ref: str
    frame_id: str
    synchronization: SynchronizationDescriptor
    descriptor: SensorDescriptor
    intrinsic: Matrix3 | None
    extrinsic_sensor_to_agent: CalibrationDescriptor | None
    unsafe_or_opaque_metadata_encoding: MetadataEncodingDescriptor | None
    provenance: tuple[ProvenanceRef, ...]

    def __post_init__(self) -> None:
        if not all(
            (self.observation_id, self.sensor_id, self.agent_id, self.data_ref, self.frame_id)
        ):
            raise ContractValidationError("Sensor observation identity is incomplete")
        if self.modality is SensorModality.CAMERA and self.intrinsic is None:
            raise ContractValidationError("Camera observations require intrinsics")
        if self.intrinsic is not None:
            _require_finite(
                tuple(value for row in self.intrinsic for value in row), "intrinsic"
            )
        if not self.provenance:
            raise ContractValidationError("Sensor observations require provenance")


@dataclass(frozen=True, slots=True)
class Orientation3D:
    quaternion_xyzw: tuple[float, float, float, float] | None
    roll_pitch_yaw: Vector3 | None
    observed_dof_mask: tuple[bool, bool, bool]

    def __post_init__(self) -> None:
        if self.quaternion_xyzw is None and self.roll_pitch_yaw is None:
            raise ContractValidationError("At least one orientation representation is required")
        if self.quaternion_xyzw is not None:
            _require_finite(self.quaternion_xyzw, "orientation quaternion")
            norm = math.sqrt(sum(float(value) ** 2 for value in self.quaternion_xyzw))
            if abs(norm - 1.0) > 1e-5:
                raise ContractValidationError("Orientation quaternion must have unit norm")
        if self.roll_pitch_yaw is not None:
            _require_finite(self.roll_pitch_yaw, "orientation roll-pitch-yaw")


@dataclass(frozen=True, slots=True)
class Box3D:
    center_xyz: Vector3
    size_lwh: Vector3
    orientation: Orientation3D
    frame_id: str

    def __post_init__(self) -> None:
        _require_finite(self.center_xyz, "box center")
        _require_finite(self.size_lwh, "box size")
        if any(size <= 0 for size in self.size_lwh):
            raise ContractValidationError("Box dimensions must be positive")
        if not self.frame_id:
            raise ContractValidationError("Box frame ID is required")


@dataclass(frozen=True, slots=True)
class VisibilityState:
    in_fov: bool | None = None
    visible: bool | None = None
    occluded: bool | None = None
    lidar_supported: bool | None = None
    projected_area_px: float | None = None
    point_count: int | None = None
    confidence: float | None = None
    derivation_method: str | None = None


@dataclass(frozen=True, slots=True)
class WorldObject:
    object_uid: str
    dataset_object_id: str | None
    track_id: str | None
    raw_class: str
    canonical_class: str
    canonical_parent: str | None
    box3d: Box3D
    box_timestamp: float | None
    velocity: Vector3 | None
    acceleration: Vector3 | None
    state: Mapping[str, JSONValue]
    visibility: Mapping[str, VisibilityState]
    annotation_quality: float | None
    source_annotation_id: str | None
    supervision_origin: SupervisionOrigin
    provenance: tuple[ProvenanceRef, ...]

    def __post_init__(self) -> None:
        _freeze_field(self, "state")
        object.__setattr__(self, "visibility", MappingProxyType(dict(self.visibility)))
        if not self.object_uid or not self.raw_class or not self.canonical_class:
            raise ContractValidationError("World object identity/taxonomy is incomplete")
        if not self.provenance:
            raise ContractValidationError("World objects require annotation provenance")


@dataclass(frozen=True, slots=True)
class LocalObjectAnnotation:
    annotation_uid: str
    source_agent_id: str
    object_id: str | None
    track_id: str | None
    raw_class: str
    canonical_class: str
    box3d: Box3D
    timestamp: float | None
    source_sensor_id: str | None
    source_annotation_id: str | None
    supervision_origin: SupervisionOrigin
    provenance: tuple[ProvenanceRef, ...]

    def __post_init__(self) -> None:
        if not self.annotation_uid or not self.source_agent_id:
            raise ContractValidationError(
                "Local annotation identity and source agent are required"
            )
        if not self.raw_class or not self.canonical_class:
            raise ContractValidationError("Local annotation taxonomy is incomplete")
        if not self.provenance:
            raise ContractValidationError("Local annotations require row provenance")


@dataclass(frozen=True, slots=True)
class AgentAvailability:
    available: bool
    reason: str | None
    intentional_absent_modalities: tuple[SensorModality, ...] = ()


@dataclass(frozen=True, slots=True)
class AgentFrame:
    agent_id: str
    role: AgentRole
    is_receiver: bool
    agent_timestamp: float | None
    pose_frame_id: str
    pose_world: Matrix4 | None
    pose_covariance: Matrix6 | None
    pose_covariance_known: bool
    sensors: tuple[SensorObservation, ...]
    local_objects: tuple[LocalObjectAnnotation, ...]
    availability: AgentAvailability
    provenance: tuple[ProvenanceRef, ...]

    def __post_init__(self) -> None:
        if not self.agent_id or not self.pose_frame_id:
            raise ContractValidationError("Agent identity and pose frame are required")
        if self.pose_world is not None:
            _validate_matrix4(self.pose_world, "pose_world")
        if self.pose_covariance_known != (self.pose_covariance is not None):
            raise ContractValidationError(
                "pose_covariance_known must reflect pose_covariance availability"
            )
        if self.pose_covariance is not None:
            _validate_covariance6(self.pose_covariance, "pose_covariance")
        if any(sensor.agent_id != self.agent_id for sensor in self.sensors):
            raise ContractValidationError("Sensor owner does not match AgentFrame")
        sensor_ids = [sensor.observation_id for sensor in self.sensors]
        if len(sensor_ids) != len(set(sensor_ids)):
            raise ContractValidationError("Sensor observation IDs must be unique per agent")
        if any(item.source_agent_id != self.agent_id for item in self.local_objects):
            raise ContractValidationError(
                "Local annotation source agent does not match AgentFrame"
            )


@dataclass(frozen=True, slots=True)
class ClassScope:
    canonical_class: str
    status: ClassScopeStatus
    range_m: tuple[float, float] | None
    notes: str | None


@dataclass(frozen=True, slots=True)
class AnnotationScope:
    classes: Mapping[str, ClassScope]
    ontology_version: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "classes", MappingProxyType(dict(self.classes)))
        if not self.ontology_version:
            raise ContractValidationError("Annotation ontology version is required")


@dataclass(frozen=True, slots=True)
class AnnotationPolicy:
    exhaustive_classes: tuple[str, ...]
    class_mapping_version: str
    min_visibility_requirement: str | None
    min_lidar_points_requirement: int | None
    camera_visible_zero_lidar_allowed: bool | None
    occlusion_annotated: bool
    truncation_annotated: bool
    full_orientation_annotated: bool
    annotation_coordinate_frame: str
    selection_regime: str | None

    def allows_unlabeled_negative(
        self,
        *,
        lidar_point_count: int | None,
        camera_visible: bool | None,
    ) -> bool:
        """Return whether an unlabeled object is inside the declared label regime.

        Unknown evidence never establishes negative eligibility. A dataset that
        requires LiDAR support cannot use a camera-visible zero-hit object as a
        negative unless its policy explicitly permits that exception.
        """

        if lidar_point_count is not None and lidar_point_count < 0:
            raise ContractValidationError("LiDAR point count cannot be negative")
        if self.min_lidar_points_requirement is not None:
            if lidar_point_count is None:
                return False
            if lidar_point_count < self.min_lidar_points_requirement:
                return bool(
                    lidar_point_count == 0
                    and camera_visible is True
                    and self.camera_visible_zero_lidar_allowed is True
                )
        if (
            lidar_point_count == 0
            and camera_visible is True
            and self.camera_visible_zero_lidar_allowed is False
        ):
            return False
        return True


@dataclass(frozen=True, slots=True)
class GroundTruthAvailability:
    state: GroundTruthState
    task: str
    scope: AnnotationScope | None
    modalities: tuple[SensorModality, ...]
    source_reference: ProvenanceRef
    evaluation_route: str | None

    @property
    def allows_negative_targets(self) -> bool:
        return self.state is GroundTruthState.AVAILABLE

    @property
    def allows_local_evaluation(self) -> bool:
        return self.state is GroundTruthState.AVAILABLE

    def require_local_evaluation(self) -> None:
        if not self.allows_local_evaluation:
            raise HiddenGroundTruthError(
                f"Local evaluation for task {self.task!r} is forbidden: {self.state.value}"
            )


@dataclass(frozen=True, slots=True)
class IntegrityException:
    exception_id: str
    selector: Mapping[str, JSONValue]
    classification: IntegrityClassification
    evidence: tuple[ProvenanceRef, ...]
    rationale: str
    allowed_uses: tuple[str, ...]
    blocked_uses: tuple[str, ...]
    action: str
    review_status: ReviewStatus
    supersedes: str | None

    def __post_init__(self) -> None:
        _freeze_field(self, "selector")
        if not self.exception_id or not self.selector or not self.rationale or not self.action:
            raise ContractValidationError("Integrity exception is incomplete")
        if self.review_status is ReviewStatus.APPROVED and not self.evidence:
            raise ContractValidationError("Approved integrity exceptions require evidence")


@dataclass(frozen=True, slots=True)
class MissingRawAsset:
    expected_ref: str
    asset_kind: str
    state: MissingAssetState
    record_selector: Mapping[str, JSONValue]
    expectation_provenance: ProvenanceRef
    detection_method: str
    recovery_status: str
    integrity_exception_id: str | None

    def __post_init__(self) -> None:
        _freeze_field(self, "record_selector")
        if not all(
            (
                self.expected_ref,
                self.asset_kind,
                self.record_selector,
                self.detection_method,
                self.recovery_status,
            )
        ):
            raise ContractValidationError("Missing asset record is incomplete")


@dataclass(frozen=True, slots=True)
class AnnotationCount:
    value: int
    unit: AnnotationUnit
    task: str
    scope: str
    coordinate_frame_id: str | None
    temporal_basis: str
    supervision_origin: SupervisionOrigin
    ground_truth_state: GroundTruthState
    deduplication_key: str | None

    def __post_init__(self) -> None:
        if self.value < 0:
            raise ContractValidationError("Annotation count cannot be negative")
        if not self.task or not self.scope or not self.temporal_basis:
            raise ContractValidationError("Annotation count semantics are incomplete")
        if self.ground_truth_state in {
            GroundTruthState.HIDDEN,
            GroundTruthState.UNRELEASED,
            GroundTruthState.UNKNOWN,
        } and self.value != 0:
            raise ContractValidationError(
                "Unavailable ground truth cannot contribute an observed annotation count"
            )


@dataclass(frozen=True, slots=True)
class DerivedObservation:
    observation_id: str
    modality: str
    data_ref: str | None
    coordinate_frame_id: str
    reference_timestamp: float | None
    parent_observation_ids: tuple[str, ...]
    derivation_name: str
    derivation_version: str
    derivation_parameters: Mapping[str, JSONValue]
    transform_chain_ids: tuple[str, ...]
    provenance: ProvenanceRef
    payload_digest: str | None
    is_physical_agent: Literal[False] = False

    def __post_init__(self) -> None:
        _freeze_field(self, "derivation_parameters")
        _require_sha256(self.payload_digest, "DerivedObservation.payload_digest")
        if self.is_physical_agent is not False:
            raise ContractValidationError("Derived observations cannot be physical agents")
        if not self.parent_observation_ids:
            raise ContractValidationError("Derived observations require parent evidence")


@dataclass(frozen=True, slots=True)
class MapFeature:
    feature_id: str
    feature_kind: str
    geometry_xyz: tuple[Vector3, ...]
    attributes: Mapping[str, JSONValue]
    supervision_origin: SupervisionOrigin
    provenance: tuple[ProvenanceRef, ...]

    def __post_init__(self) -> None:
        _freeze_field(self, "attributes")
        if not self.feature_id or not self.feature_kind or not self.geometry_xyz:
            raise ContractValidationError("Map feature identity/geometry is incomplete")
        for point in self.geometry_xyz:
            _require_finite(point, "map feature geometry")
        if not self.provenance:
            raise ContractValidationError("Map features require provenance")


@dataclass(frozen=True, slots=True)
class MapContext:
    map_id: str
    coordinate_frame_id: str
    lanes: tuple[MapFeature, ...]
    lane_boundaries: tuple[MapFeature, ...]
    crosswalks: tuple[MapFeature, ...]
    stop_lines: tuple[MapFeature, ...]
    intersections: tuple[MapFeature, ...]
    provenance: tuple[ProvenanceRef, ...]

    def __post_init__(self) -> None:
        if not self.map_id or not self.coordinate_frame_id or not self.provenance:
            raise ContractValidationError("Map context identity/frame/provenance is required")
        features = (
            self.lanes
            + self.lane_boundaries
            + self.crosswalks
            + self.stop_lines
            + self.intersections
        )
        feature_ids = [feature.feature_id for feature in features]
        if len(feature_ids) != len(set(feature_ids)):
            raise ContractValidationError("Map feature IDs must be unique within a context")


@dataclass(frozen=True, slots=True)
class TrafficSignalState:
    signal_id: str
    state: str
    position_xyz: Vector3 | None
    timestamp: float | None
    frame_id: str
    attributes: Mapping[str, JSONValue]
    supervision_origin: SupervisionOrigin
    provenance: tuple[ProvenanceRef, ...]

    def __post_init__(self) -> None:
        _freeze_field(self, "attributes")
        if not self.signal_id or not self.state or not self.frame_id or not self.provenance:
            raise ContractValidationError("Traffic signal identity/state/frame/provenance is required")
        if self.position_xyz is not None:
            _require_finite(self.position_xyz, "traffic signal position")
        if self.timestamp is not None and not math.isfinite(self.timestamp):
            raise ContractValidationError("Traffic signal timestamp must be finite")


@dataclass(frozen=True, slots=True)
class TrajectoryState:
    timestamp: float
    position_xyz: Vector3
    orientation: Orientation3D | None
    velocity: Vector3 | None
    acceleration: Vector3 | None
    attributes: Mapping[str, JSONValue]

    def __post_init__(self) -> None:
        _freeze_field(self, "attributes")
        if not math.isfinite(self.timestamp):
            raise ContractValidationError("Trajectory timestamp must be finite")
        _require_finite(self.position_xyz, "trajectory position")
        if self.velocity is not None:
            _require_finite(self.velocity, "trajectory velocity")
        if self.acceleration is not None:
            _require_finite(self.acceleration, "trajectory acceleration")


@dataclass(frozen=True, slots=True)
class ObjectTrajectory:
    trajectory_id: str
    entity_id: str
    entity_kind: str
    history: tuple[TrajectoryState, ...]
    future: tuple[TrajectoryState, ...] | None
    frame_id: str
    supervision_origin: SupervisionOrigin
    provenance: tuple[ProvenanceRef, ...]

    def __post_init__(self) -> None:
        if not all((self.trajectory_id, self.entity_id, self.entity_kind, self.frame_id)):
            raise ContractValidationError("Trajectory identity/entity/frame is incomplete")
        if not self.history or not self.provenance:
            raise ContractValidationError("Trajectory history and provenance are required")
        _require_strictly_increasing_timestamps(self.history, "trajectory history")
        if self.future is not None:
            _require_strictly_increasing_timestamps(self.future, "trajectory future")
            if self.future and self.future[0].timestamp <= self.history[-1].timestamp:
                raise ContractValidationError("Trajectory future must follow history")


def _require_strictly_increasing_timestamps(
    states: tuple[TrajectoryState, ...], field_name: str
) -> None:
    timestamps = tuple(state.timestamp for state in states)
    if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
        raise ContractValidationError(f"{field_name} timestamps are not strictly increasing")


@dataclass(frozen=True, slots=True)
class TrajectoryContext:
    trajectories: tuple[ObjectTrajectory, ...]
    reference_timestamp: float
    state_schema: tuple[str, ...]
    frame_id: str
    provenance: tuple[ProvenanceRef, ...]

    def __post_init__(self) -> None:
        if not math.isfinite(self.reference_timestamp):
            raise ContractValidationError("Trajectory reference timestamp must be finite")
        if not self.state_schema or not self.frame_id or not self.provenance:
            raise ContractValidationError("Trajectory context schema/frame/provenance is required")
        trajectory_ids = [item.trajectory_id for item in self.trajectories]
        if len(trajectory_ids) != len(set(trajectory_ids)):
            raise ContractValidationError("Trajectory IDs must be unique")


@dataclass(frozen=True, slots=True)
class CapabilityMask:
    has_camera: bool = False
    has_lidar: bool = False
    has_camera_intrinsics: bool = False
    has_sensor_extrinsics: bool = False
    has_agent_pose: bool = False
    has_precise_timestamps: bool = False
    has_3d_boxes: bool = False
    has_local_boxes: bool = False
    has_world_boxes: bool = False
    has_track_ids: bool = False
    has_persistent_dataset_object_ids: bool = False
    has_velocity: bool = False
    has_future_trajectories: bool = False
    has_vector_map: bool = False
    has_traffic_signals: bool = False
    has_language: bool = False
    can_derive_visibility: bool = False
    can_derive_cross_agent_correspondence: bool = False
    can_derive_geometric_claims: bool = False
    supports_v2v: bool = False
    supports_v2i: bool = False
    supports_i2i: bool = False
    supports_mixed_agents: bool = False


@dataclass(frozen=True, slots=True)
class EvaluationProtocol:
    protocol_name: str
    evaluation_frame: str | None
    evaluation_roi: tuple[float, float, float, float, float, float] | None
    model_roi: tuple[float, float, float, float, float, float] | None
    official_metric: str | None
    output_format: str | None
    hidden_test_gt: bool
    requires_external_submission: bool
    evaluator_reference: str | None


@dataclass(frozen=True, slots=True)
class SceneProvenance:
    dataset: DatasetVariantProvenance
    receiver_selection: ReceiverSelectionProvenance
    applied_overlays: tuple[OverlayDigest, ...]
    raw_record_ids: Mapping[str, str]
    adapter_id: str
    adapter_version: str
    decoder_policy_digest: str | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_record_ids", MappingProxyType(dict(self.raw_record_ids)))
        _require_sha256(self.decoder_policy_digest, "decoder_policy_digest")
        overlay_ids = [overlay.overlay_id for overlay in self.applied_overlays]
        if len(overlay_ids) != len(set(overlay_ids)):
            raise ContractValidationError("Applied overlay IDs must be unique")
        if not self.adapter_id or not self.adapter_version:
            raise ContractValidationError("Adapter identity is required")


@dataclass(frozen=True, slots=True)
class CooperativeScene:
    scene_uid: str
    split: str | None
    sequence_uid: str | None
    frame_index: int | None
    reference_timestamp: float | None
    receiver_id: str
    receiver_role: AgentRole
    cooperation_mode: CooperationMode
    agents: tuple[AgentFrame, ...]
    world_objects: tuple[WorldObject, ...]
    transform_graph: TransformGraphSnapshot
    derived_observations: tuple[DerivedObservation, ...]
    map_data: MapContext | None
    traffic_signals: tuple[TrafficSignalState, ...]
    trajectories: TrajectoryContext | None
    annotation_scope: AnnotationScope
    annotation_policy: AnnotationPolicy
    annotation_counts: tuple[AnnotationCount, ...]
    capabilities: CapabilityMask
    ground_truth_availability: tuple[GroundTruthAvailability, ...]
    missing_raw_assets: tuple[MissingRawAsset, ...]
    integrity_exceptions: tuple[IntegrityException, ...]
    evaluation_protocol: EvaluationProtocol
    provenance: SceneProvenance

    def __post_init__(self) -> None:
        if not self.scene_uid or not self.receiver_id:
            raise ContractValidationError("Scene and receiver identity are required")
        if not self.agents:
            raise ContractValidationError("A cooperative scene requires at least one agent")
        agent_ids = [agent.agent_id for agent in self.agents]
        if len(agent_ids) != len(set(agent_ids)):
            raise ContractValidationError("Agent IDs must be unique")
        receivers = [agent for agent in self.agents if agent.is_receiver]
        if len(receivers) != 1 or receivers[0].agent_id != self.receiver_id:
            raise ContractValidationError(
                "Exactly one AgentFrame must match the explicit receiver ID"
            )
        if receivers[0].role is not self.receiver_role:
            raise ContractValidationError("Receiver role conflicts with AgentFrame role")
        if self.split != self.provenance.dataset.split_assignment_provenance.assigned_split:
            raise ContractValidationError(
                "Scene split must exactly match split-assignment provenance"
            )
        native_observation_ids = {
            sensor.observation_id for agent in self.agents for sensor in agent.sensors
        }
        known_derived: set[str] = set()
        for derived in self.derived_observations:
            known_parents = native_observation_ids | known_derived
            if any(parent not in known_parents for parent in derived.parent_observation_ids):
                raise ContractValidationError(
                    f"Derived observation {derived.observation_id} has an unknown parent"
                )
            known_derived.add(derived.observation_id)
        signal_ids = [signal.signal_id for signal in self.traffic_signals]
        if len(signal_ids) != len(set(signal_ids)):
            raise ContractValidationError("Traffic signal IDs must be unique per scene")
        graph_frames = set(self.transform_graph.frames)
        contextual_frames = [signal.frame_id for signal in self.traffic_signals]
        if self.map_data is not None:
            contextual_frames.append(self.map_data.coordinate_frame_id)
        if self.trajectories is not None:
            contextual_frames.append(self.trajectories.frame_id)
        if any(frame not in graph_frames for frame in contextual_frames):
            raise ContractValidationError(
                "Map/traffic/trajectory context references an unknown transform frame"
            )
        approved_ids = {
            exception.exception_id
            for exception in self.integrity_exceptions
            if exception.review_status is ReviewStatus.APPROVED
        }
        for missing in self.missing_raw_assets:
            if (
                missing.integrity_exception_id is not None
                and missing.integrity_exception_id not in approved_ids
            ):
                raise ContractValidationError(
                    "Missing asset references a non-approved integrity exception"
                )

    def ground_truth_for_task(self, task: str) -> GroundTruthAvailability:
        matches = [item for item in self.ground_truth_availability if item.task == task]
        if len(matches) != 1:
            raise ContractValidationError(
                f"Expected exactly one ground-truth declaration for task {task!r}"
            )
        return matches[0]

    def require_local_evaluation(self, task: str) -> None:
        self.ground_truth_for_task(task).require_local_evaluation()

    def allows_negative_targets(self, task: str) -> bool:
        return self.ground_truth_for_task(task).allows_negative_targets

    def allows_unlabeled_negative_target(
        self,
        task: str,
        *,
        lidar_point_count: int | None,
        camera_visible: bool | None,
    ) -> bool:
        return self.allows_negative_targets(
            task
        ) and self.annotation_policy.allows_unlabeled_negative(
            lidar_point_count=lidar_point_count,
            camera_visible=camera_visible,
        )


__all__ = [
    "CONTRACT_VERSION",
    "AgentAvailability",
    "AgentFrame",
    "AgentRole",
    "AnnotationCount",
    "AnnotationPolicy",
    "AnnotationScope",
    "AnnotationUnit",
    "Box3D",
    "CalibrationDescriptor",
    "CapabilityMask",
    "ClassScope",
    "ClassScopeStatus",
    "CooperationMode",
    "CooperativeScene",
    "DatasetVariantProvenance",
    "DerivedObservation",
    "EvaluationProtocol",
    "GroundTruthAvailability",
    "GroundTruthState",
    "IntegrityClassification",
    "IntegrityException",
    "LocalObjectAnnotation",
    "MapContext",
    "MapFeature",
    "ManifestRecordGranularity",
    "MetadataEncodingDescriptor",
    "MissingAssetState",
    "MissingRawAsset",
    "Orientation3D",
    "ObjectTrajectory",
    "OverlayDigest",
    "PayloadRootOverride",
    "ProvenanceRef",
    "RawLayoutVariant",
    "ReceiverSelectionProvenance",
    "ReceiverSourceKind",
    "ReviewStatus",
    "SceneProvenance",
    "SensorDescriptor",
    "SensorModality",
    "SensorObservation",
    "SplitAssignmentProvenance",
    "SplitSourceKind",
    "SupervisionOrigin",
    "SynchronizationDescriptor",
    "TemporalRegime",
    "TrafficSignalState",
    "TrajectoryContext",
    "TrajectoryState",
    "TransformEdge",
    "TransformGraphSnapshot",
    "VisibilityState",
    "WorldObject",
    "freeze_json",
]
