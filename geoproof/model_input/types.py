"""Versioned model-input tensor types for the pre-neural GeoProof boundary."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import IntEnum
from pathlib import Path
from typing import TypeAlias, TypeVar

import torch

from geoproof.contracts.v1_5 import CooperativeScene, TrajectoryScene
from geoproof.exceptions import ContractValidationError


MODEL_INPUT_VERSION_V1_0_0 = "1.0.0"
MODEL_INPUT_VERSION_V1_0_1 = "1.0.1"
MODEL_INPUT_VERSION_V1_0_2 = "1.0.2"
MODEL_INPUT_VERSION_V1_1_0 = "1.1.0"
MODEL_INPUT_VERSION = MODEL_INPUT_VERSION_V1_1_0
COORDINATE_FRAME_ORDERING_POLICY_ID = (
    "geoproof-coordinate-frame-exact-string-codepoint-order-v1"
)
DEFAULT_T_HIST = 5
DEFAULT_A_MAX = 8
DEFAULT_C_MAX = 4
PCD_ZERO_TAIL_POLICY_ID = "geoproof-pcd-declared-payload-zero-tail-v1"
PCD_EXACT_BOUNDARY_DISPOSITION = "conforming_exact_declared_boundary"
PCD_ZERO_TAIL_DISPOSITION = "accepted_undeclared_zero_valued_transport_tail"


class ObservationStatus(IntEnum):
    """A status code is never interchangeable with a validity boolean."""

    PADDING = 0
    VALID = 1
    INTENTIONAL_ABSENCE = 2
    MISSING_RAW_ASSET = 3
    INTEGRITY_QUARANTINED = 4
    DECODER_FAILURE = 5


class AgentRoleCode(IntEnum):
    PADDING = 0
    VEHICLE = 1
    INFRASTRUCTURE = 2


class ModalityCode(IntEnum):
    PADDING = 0
    CAMERA = 1
    LIDAR = 2
    RADAR = 3
    OTHER = 4


class SupervisionOriginCode(IntEnum):
    UNKNOWN = 0
    NATIVE = 1
    DERIVED_GEOMETRY = 2
    DERIVED_MATCHING = 3
    SYNTHETIC_INTERVENTION = 4
    PSEUDO_LABEL = 5


@dataclass(frozen=True, slots=True)
class CameraPreprocessingPolicy:
    """Deterministic geometry-only image preprocessing; no augmentation."""

    policy_id: str = "geoproof-camera-rgb-letterbox-v1"
    output_height: int = 256
    output_width: int = 384
    resize_mode: str = "letterbox"
    interpolation: str = "bilinear"
    pad_value: int = 0

    def __post_init__(self) -> None:
        if not self.policy_id:
            raise ContractValidationError("Camera preprocessing policy ID is required")
        if self.output_height <= 0 or self.output_width <= 0:
            raise ContractValidationError("Camera output dimensions must be positive")
        if self.resize_mode != "letterbox" or self.interpolation != "bilinear":
            raise ContractValidationError(
                "Model-input v1 supports only deterministic bilinear letterboxing"
            )
        if not 0 <= self.pad_value <= 255:
            raise ContractValidationError("Camera uint8 pad value must be in [0,255]")


@dataclass(frozen=True, slots=True)
class CooperativeWindowPolicy:
    policy_id: str = "geoproof-cooperative-history-v1"
    t_hist: int = DEFAULT_T_HIST

    def __post_init__(self) -> None:
        if not self.policy_id or self.t_hist <= 0:
            raise ContractValidationError("Temporal policy requires an ID and positive T_hist")


@dataclass(frozen=True, slots=True)
class TrajectoryWindowPolicy:
    """The default retains the full native axis and performs no interpolation."""

    policy_id: str = "geoproof-trajectory-full-native-axis-v1"
    history_steps: int | None = None
    future_steps: int | None = None
    anchor_stride: int = 1
    interpolation: bool = False

    def __post_init__(self) -> None:
        if not self.policy_id or self.anchor_stride <= 0:
            raise ContractValidationError("Trajectory policy is incomplete")
        if self.history_steps is not None and self.history_steps <= 0:
            raise ContractValidationError("history_steps must be positive when selected")
        if self.future_steps is not None and self.future_steps <= 0:
            raise ContractValidationError("future_steps must be positive when selected")
        if (self.history_steps is None) != (self.future_steps is None):
            raise ContractValidationError(
                "Derived trajectory slicing requires both history and future lengths"
            )
        if self.interpolation:
            raise ContractValidationError(
                "Model-input v1 deterministic validation forbids interpolation"
            )


@dataclass(frozen=True, slots=True)
class ModelInputConfig:
    interface_version: str = MODEL_INPUT_VERSION
    a_max: int = DEFAULT_A_MAX
    c_max: int = DEFAULT_C_MAX
    cooperative_window: CooperativeWindowPolicy = CooperativeWindowPolicy()
    trajectory_window: TrajectoryWindowPolicy = TrajectoryWindowPolicy()
    camera_preprocessing: CameraPreprocessingPolicy = CameraPreprocessingPolicy()
    ontology_policy_id: str = "geoproof-model-ontology-v1"

    def __post_init__(self) -> None:
        if self.interface_version not in {
            MODEL_INPUT_VERSION_V1_0_0,
            MODEL_INPUT_VERSION_V1_0_1,
            MODEL_INPUT_VERSION_V1_0_2,
            MODEL_INPUT_VERSION_V1_1_0,
        }:
            raise ContractValidationError(
                f"Unsupported model-input interface {self.interface_version!r}"
            )
        if self.a_max <= 0 or self.c_max <= 0:
            raise ContractValidationError("Agent/camera capacities must be positive")
        if not self.ontology_policy_id:
            raise ContractValidationError("Ontology policy ID is required")


@dataclass(frozen=True, slots=True)
class CooperativeWindow:
    """A left-padded authoritative history ending in one current scene."""

    scenes: tuple[CooperativeScene | None, ...]
    policy_id: str
    sample_uid: str

    def __post_init__(self) -> None:
        if not self.scenes or self.scenes[-1] is None:
            raise ContractValidationError("A cooperative window must end in a real scene")
        seen_real = False
        for scene in self.scenes:
            if scene is None and seen_real:
                raise ContractValidationError("Temporal padding is permitted only on the left")
            seen_real = seen_real or scene is not None


@dataclass(frozen=True, slots=True)
class TrajectoryTaskWindow:
    scene: TrajectoryScene
    selected_timestamp_indices: tuple[int, ...]
    history_indices: tuple[int, ...]
    future_indices: tuple[int, ...]
    policy_id: str
    interpolation_occurred: bool
    sample_uid: str

    def __post_init__(self) -> None:
        if not self.selected_timestamp_indices:
            raise ContractValidationError("Trajectory task window cannot be empty")
        if self.interpolation_occurred:
            raise ContractValidationError("Deterministic trajectory windows cannot interpolate")
        axis_size = len(self.scene.native_timestamp_identities)
        if any(index < 0 or index >= axis_size for index in self.selected_timestamp_indices):
            raise ContractValidationError("Trajectory timestamp selection is out of bounds")
        if tuple(sorted(set(self.selected_timestamp_indices))) != self.selected_timestamp_indices:
            raise ContractValidationError("Trajectory timestamp indices must be unique and sorted")


@dataclass(frozen=True, slots=True)
class PayloadCompatibilityProvenance:
    policy_id: str
    storage_format: str
    disposition: str
    raw_data_ref: str
    raw_sha256: str
    raw_file_size_bytes: int
    declared_compressed_size: int
    declared_uncompressed_size: int
    tail_length: int

    def __post_init__(self) -> None:
        if self.policy_id != PCD_ZERO_TAIL_POLICY_ID:
            raise ContractValidationError("Unknown payload compatibility policy")
        if self.storage_format != "pcd:binary_compressed":
            raise ContractValidationError("PCD tail policy requires binary_compressed storage")
        if not self.raw_data_ref or Path(self.raw_data_ref).is_absolute():
            raise ContractValidationError("Payload compatibility requires a root-relative data_ref")
        if len(self.raw_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.raw_sha256
        ):
            raise ContractValidationError("Payload compatibility requires lowercase SHA-256")
        if min(
            self.raw_file_size_bytes,
            self.declared_compressed_size,
            self.declared_uncompressed_size,
        ) <= 0 or self.tail_length < 0:
            raise ContractValidationError("Payload compatibility sizes are invalid")
        expected = (
            PCD_EXACT_BOUNDARY_DISPOSITION
            if self.tail_length == 0
            else PCD_ZERO_TAIL_DISPOSITION
        )
        if self.disposition != expected:
            raise ContractValidationError(
                "Payload compatibility disposition disagrees with tail length"
            )


@dataclass(frozen=True, slots=True)
class ProvenanceRecord:
    canonical_uid: str
    dataset_id: str
    split: str
    root_uid: str
    time_identity: str | None
    time_seconds: float | None
    agent_id: str | None
    sensor_id: str | None
    source_annotation_id: str | None
    raw_artifacts: tuple[str, ...]
    source_ids: tuple[str, ...]
    integrity_dispositions: tuple[str, ...]
    supervision_origin: str | None
    payload_compatibility: PayloadCompatibilityProvenance | None


@dataclass(frozen=True, slots=True)
class ProvenanceTable:
    table_uid: str
    records: tuple[ProvenanceRecord, ...]


@dataclass(frozen=True, slots=True)
class OntologyEntry:
    model_class_id: int
    canonical_class: str
    open_vocabulary_eligible: bool


@dataclass(frozen=True, slots=True)
class ClassMappingRecord:
    dataset_id: str
    raw_class: str
    canonical_class: str
    model_class_id: int
    source_mapping_policy: str
    model_mapping_policy: str


@dataclass(frozen=True, slots=True)
class OntologyTable:
    policy_id: str
    unknown_class_id: int
    entries: tuple[OntologyEntry, ...]
    observed_mappings: tuple[ClassMappingRecord, ...]


@dataclass(frozen=True, slots=True)
class TemporalTensors:
    valid: torch.Tensor
    precise_time_valid: torch.Tensor
    reference_timestamp: torch.Tensor
    ordinal_valid: torch.Tensor
    ordinal_position: torch.Tensor
    scene_uid_table: tuple[tuple[str | None, ...], ...]
    native_time_identity_table: tuple[tuple[str | None, ...], ...]
    synchronization_regime_table: tuple[tuple[str | None, ...], ...]


@dataclass(frozen=True, slots=True)
class AgentTensors:
    valid: torch.Tensor
    role: torch.Tensor
    receiver: torch.Tensor
    physical: torch.Tensor
    intentional_absence: torch.Tensor
    uid_table: tuple[tuple[str | None, ...], ...]


@dataclass(frozen=True, slots=True)
class TransformTensors:
    agent_to_world: torch.Tensor
    agent_to_world_valid: torch.Tensor
    world_to_agent: torch.Tensor
    world_to_agent_valid: torch.Tensor
    pairwise_transform: torch.Tensor
    pairwise_transform_valid: torch.Tensor
    direction_convention: str


@dataclass(frozen=True, slots=True)
class ObservationRecord:
    observation_uid: str
    batch_index: int
    time_index: int
    agent_index: int
    sensor_slot: int
    sensor_id: str
    modality: str
    status: ObservationStatus
    data_ref: str
    frame_id: str
    native_timestamp: float | None
    reference_timestamp: float | None
    signed_sensor_reference_delta: float | None
    calibration_id: str | None
    raw_sha256: str | None
    provenance_index: int


@dataclass(frozen=True, slots=True)
class CameraRecord:
    observation_index: int
    original_height: int
    original_width: int
    output_height: int
    output_width: int
    resize_scale_y: float
    resize_scale_x: float
    crop_top: int
    crop_left: int
    pad_top: int
    pad_bottom: int
    pad_left: int
    pad_right: int
    preprocessing_policy_id: str
    optical_convention: str
    camera_geometry_descriptor_version: str
    camera_geometry_sha256: str
    camera_geometry_payload_json: str
    distortion_model: str
    pixel_domain_state: str
    camera_distortion_descriptor_version: str
    camera_distortion_sha256: str
    camera_distortion_payload_json: str


@dataclass(frozen=True, slots=True)
class CameraTensors:
    images: torch.Tensor
    index: torch.Tensor
    raw_intrinsics: torch.Tensor
    model_intrinsics: torch.Tensor
    intrinsic_valid: torch.Tensor
    optical_to_sensor_basis: torch.Tensor
    optical_to_sensor_basis_valid: torch.Tensor
    sensor_to_agent: torch.Tensor
    sensor_to_agent_valid: torch.Tensor
    sensor_to_world: torch.Tensor
    sensor_to_world_valid: torch.Tensor
    records: tuple[CameraRecord, ...]


@dataclass(frozen=True, slots=True)
class LidarRecord:
    observation_index: int
    point_start: int
    point_count: int
    native_feature_schema: tuple[str, ...]
    native_feature_dtypes: tuple[str, ...]
    invalid_xyz_count: int


@dataclass(frozen=True, slots=True)
class LidarTensors:
    xyz: torch.Tensor
    point_valid: torch.Tensor
    point_observation_index: torch.Tensor
    native_feature_values: torch.Tensor
    native_feature_point_index: torch.Tensor
    native_feature_name_index: torch.Tensor
    native_feature_name_table: tuple[str, ...]
    observation_index: torch.Tensor
    sensor_to_agent: torch.Tensor
    sensor_to_agent_valid: torch.Tensor
    sensor_to_world: torch.Tensor
    sensor_to_world_valid: torch.Tensor
    records: tuple[LidarRecord, ...]


@dataclass(frozen=True, slots=True)
class TrackRecord:
    batch_index: int
    packed_track_index: int
    canonical_track_uid: str
    native_track_uid: str
    authoritative: bool


@dataclass(frozen=True, slots=True)
class ObjectTensors:
    boxes_center_size_quaternion: torch.Tensor
    valid: torch.Tensor
    index: torch.Tensor
    coordinate_frame_index: torch.Tensor
    model_class_id: torch.Tensor
    class_mapping_index: torch.Tensor
    track_index: torch.Tensor
    track_valid: torch.Tensor
    supervision_origin: torch.Tensor
    provenance_index: torch.Tensor
    canonical_uid_table: tuple[str, ...]
    tracks: tuple[TrackRecord, ...]


@dataclass(frozen=True, slots=True)
class MapFeatureRecord:
    feature_uid: str
    native_type: str
    canonical_type: str
    coordinate_frame: str
    batch_index: int
    time_index: int
    point_start: int
    point_count: int
    provenance_index: int


@dataclass(frozen=True, slots=True)
class MapTensors:
    geometry_xyz: torch.Tensor
    point_feature_index: torch.Tensor
    feature_type_index: torch.Tensor
    feature_type_table: tuple[str, ...]
    records: tuple[MapFeatureRecord, ...]
    reference_only: torch.Tensor


@dataclass(frozen=True, slots=True)
class CoordinateFrameTable:
    """Exact canonical frame identities interned in deterministic code-point order."""

    frame_ids: tuple[str, ...]
    ordering_policy_id: str = COORDINATE_FRAME_ORDERING_POLICY_ID

    def __post_init__(self) -> None:
        if self.ordering_policy_id != COORDINATE_FRAME_ORDERING_POLICY_ID:
            raise ContractValidationError("Unknown coordinate-frame ordering policy")
        if any(not isinstance(frame_id, str) or not frame_id for frame_id in self.frame_ids):
            raise ContractValidationError(
                "Coordinate-frame table entries must be non-empty exact strings"
            )
        expected = tuple(sorted(set(self.frame_ids)))
        if self.frame_ids != expected:
            raise ContractValidationError(
                "Coordinate-frame table must contain unique exact strings in "
                "Unicode code-point order"
            )

    @classmethod
    def from_frame_ids(cls, frame_ids: Iterable[str]) -> "CoordinateFrameTable":
        values = tuple(frame_ids)
        if any(not isinstance(frame_id, str) or not frame_id for frame_id in values):
            raise ContractValidationError(
                "An authoritative non-empty canonical coordinate frame is required"
            )
        return cls(frame_ids=tuple(sorted(set(values))))

    def index_by_frame_id(self) -> dict[str, int]:
        return {frame_id: index for index, frame_id in enumerate(self.frame_ids)}

    def resolve(self, index: int) -> str:
        if index < 0:
            raise ContractValidationError(
                f"Coordinate-frame index {index} is out of range"
            )
        try:
            return self.frame_ids[index]
        except IndexError as error:
            raise ContractValidationError(
                f"Coordinate-frame index {index} is out of range"
            ) from error


@dataclass(frozen=True, slots=True)
class SignalRecord:
    signal_uid: str
    state: str
    batch_index: int
    time_index: int
    timestamp_identity: str | None
    provenance_index: int


@dataclass(frozen=True, slots=True)
class SignalTensors:
    position_xyz: torch.Tensor
    xy_valid: torch.Tensor
    z_valid: torch.Tensor
    timestamp: torch.Tensor
    timestamp_valid: torch.Tensor
    coordinate_frame_index: torch.Tensor
    state_index: torch.Tensor
    state_table: tuple[str, ...]
    records: tuple[SignalRecord, ...]


@dataclass(frozen=True, slots=True)
class TrajectoryStateTensors:
    scene_offsets: torch.Tensor
    timestamp_axis_offsets: torch.Tensor
    timestamp_axis_seconds: torch.Tensor
    state_scene_index: torch.Tensor
    state_track_index: torch.Tensor
    state_timestamp_index: torch.Tensor
    state_timestamp_seconds: torch.Tensor
    coordinate_frame_index: torch.Tensor
    xy: torch.Tensor
    z: torch.Tensor
    z_valid: torch.Tensor
    dimensions_lwh: torch.Tensor
    dimensions_valid: torch.Tensor
    heading: torch.Tensor
    heading_valid: torch.Tensor
    velocity_xy: torch.Tensor
    velocity_valid: torch.Tensor
    acceleration_xyz: torch.Tensor
    acceleration_valid: torch.Tensor
    model_class_id: torch.Tensor
    class_mapping_index: torch.Tensor
    provenance_index: torch.Tensor
    source_row_number: torch.Tensor
    native_timestamp_identity_table: tuple[str, ...]
    native_sub_type_table: tuple[str | None, ...]
    tracks: tuple[TrackRecord, ...]


@dataclass(frozen=True, slots=True)
class BatchIdentity:
    sample_uids: tuple[str, ...]
    batch_uid: str
    interface_version: str
    source_root_uids: tuple[str, ...]
    sampling_policy_id: str
    preprocessing_policy_id: str | None
    camera_geometry_descriptor_version: str | None = None
    camera_distortion_descriptor_version: str | None = None


@dataclass(frozen=True, slots=True)
class CooperativeBatch:
    identity: BatchIdentity
    coordinate_frames: CoordinateFrameTable
    temporal: TemporalTensors
    agents: AgentTensors
    transforms: TransformTensors
    observations: tuple[ObservationRecord, ...]
    cameras: CameraTensors
    lidars: LidarTensors
    objects: ObjectTensors
    maps: MapTensors
    signals: SignalTensors
    provenance: ProvenanceTable
    ontology: OntologyTable


@dataclass(frozen=True, slots=True)
class TrajectoryBatch:
    identity: BatchIdentity
    coordinate_frames: CoordinateFrameTable
    trajectories: TrajectoryStateTensors
    maps: MapTensors
    signals: SignalTensors
    provenance: ProvenanceTable
    ontology: OntologyTable


GeoProofBatch: TypeAlias = CooperativeBatch | TrajectoryBatch


T = TypeVar("T")


def move_tensors(value: T, device: torch.device | str) -> T:
    """Return an isomorphic batch with every tensor moved portably."""

    if isinstance(value, torch.Tensor):
        return value.to(device=device)  # type: ignore[return-value]
    if is_dataclass(value) and not isinstance(value, type):
        updates = {
            item.name: move_tensors(getattr(value, item.name), device)
            for item in fields(value)
        }
        return replace(value, **updates)
    if isinstance(value, tuple):
        return tuple(move_tensors(item, device) for item in value)  # type: ignore[return-value]
    if isinstance(value, list):
        return [move_tensors(item, device) for item in value]  # type: ignore[return-value]
    if isinstance(value, dict):
        return {
            key: move_tensors(item, device) for key, item in value.items()
        }  # type: ignore[return-value]
    return value


def validate_capacity(*, observed: int, configured: int, label: str) -> None:
    if observed > configured:
        raise ContractValidationError(
            f"{label} capacity exceeded: observed={observed}, configured={configured}; "
            "silent truncation is forbidden"
        )


def require_dataset_root(roots: dict[str, Path], dataset_id: str) -> Path:
    try:
        return roots[dataset_id]
    except KeyError as error:
        raise ContractValidationError(
            f"No payload root registered for canonical dataset {dataset_id!r}"
        ) from error


__all__ = [name for name in globals() if not name.startswith("_")]
