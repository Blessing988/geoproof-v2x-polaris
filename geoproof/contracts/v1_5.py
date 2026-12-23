"""GeoProof-V2X Dataset Contract v1.5 trajectory-root extension.

Contract v1.4.1 remains the frozen definition of :class:`CooperativeScene`.
This module re-exports that payload type unchanged and adds only the types
needed by trajectory-native releases that have no physical sensor agent or
authoritative receiver.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
import math
from types import MappingProxyType
from typing import Annotated, Literal, Mapping, TypeAlias

from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass as pydantic_dataclass

from geoproof.contracts.v1_4_1 import *  # noqa: F403
from geoproof.contracts.v1_4_1 import (
    CONTRACT_VERSION as _V1_4_1_CONTRACT_VERSION,
    JSONValue,
    MapContext,
    Orientation3D,
    OverlayDigest,
    ProvenanceRef,
    SupervisionOrigin,
    __all__ as _V1_4_1_EXPORTS,
    freeze_json,
)
from geoproof.exceptions import ContractValidationError

CONTRACT_VERSION = "1.5"
COOPERATIVE_SCENE_PAYLOAD_VERSION = _V1_4_1_CONTRACT_VERSION


class CanonicalRootKind(str, Enum):
    COOPERATIVE_SCENE = "cooperative_scene"
    TRAJECTORY_SCENE = "trajectory_scene"


class TrajectoryProduct(str, Enum):
    COOPERATIVE = "cooperative"
    SINGLE_VEHICLE = "single_vehicle"
    SINGLE_INFRASTRUCTURE = "single_infrastructure"


class TrajectorySourceView(str, Enum):
    COOPERATIVE = "cooperative"
    VEHICLE = "vehicle"
    INFRASTRUCTURE = "infrastructure"


class TrajectoryAnnotationUnit(str, Enum):
    SCENE_MANIFESTS = "scene_manifests"
    TEMPORAL_SAMPLES = "temporal_samples"
    TRAJECTORIES = "trajectories"
    TRAJECTORY_STATES = "trajectory_states"
    UNIQUE_NATIVE_TRACKS = "unique_native_tracks"


class TrajectoryMapMergePolicy(str, Enum):
    OFFICIAL_GLOBAL_MERGE = "official_global_merge"


class TrajectoryMapLookupPolicy(str, Enum):
    POSITION_BASED = "position_based"


def _finite(value: float, field_name: str) -> None:
    if not math.isfinite(float(value)):
        raise ContractValidationError(f"{field_name} must be finite")


def _finite_vector(values: tuple[float, ...], field_name: str) -> None:
    if not all(math.isfinite(float(value)) for value in values):
        raise ContractValidationError(f"{field_name} contains a non-finite value")


def _require_sha256(value: str | None, field_name: str) -> None:
    if value is not None and (
        len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ContractValidationError(f"{field_name} must be lowercase SHA-256")


def timestamp_identity_to_seconds(identity: str) -> float:
    """Deterministically derive binary seconds without replacing source identity."""

    if not identity or identity != identity.strip():
        raise ContractValidationError(
            "Native timestamp identities must be non-empty and whitespace-exact"
        )
    try:
        decimal_value = Decimal(identity)
    except InvalidOperation as error:
        raise ContractValidationError(
            f"Invalid native timestamp identity {identity!r}"
        ) from error
    if not decimal_value.is_finite():
        raise ContractValidationError("Native timestamp identities must be finite")
    seconds = float(decimal_value)
    _finite(seconds, "derived timestamp")
    return seconds


@dataclass(frozen=True, slots=True)
class NativeTrajectoryState:
    native_timestamp_identity: str
    timestamp_seconds: float
    position_xyz: tuple[float, float, float | None]
    dimensions_lwh: tuple[float, float, float] | None
    orientation: Orientation3D | None
    velocity_xy: tuple[float, float] | None
    acceleration_xyz: tuple[float, float, float] | None
    native_type: str
    native_sub_type: str | None
    source_row_number: int
    attributes: Mapping[str, JSONValue]

    def __post_init__(self) -> None:
        object.__setattr__(self, "attributes", freeze_json(self.attributes))
        expected = timestamp_identity_to_seconds(self.native_timestamp_identity)
        if expected != self.timestamp_seconds:
            raise ContractValidationError(
                "Trajectory-state timestamp conversion is not deterministic"
            )
        _finite_vector(self.position_xyz[:2], "trajectory-state planar position")
        if self.position_xyz[2] is not None:
            _finite(float(self.position_xyz[2]), "trajectory-state z position")
        if self.dimensions_lwh is not None:
            _finite_vector(self.dimensions_lwh, "trajectory-state dimensions")
        if self.velocity_xy is not None:
            _finite_vector(self.velocity_xy, "trajectory-state planar velocity")
        if self.acceleration_xyz is not None:
            _finite_vector(self.acceleration_xyz, "trajectory-state acceleration")
        if not self.native_type or self.source_row_number < 2:
            raise ContractValidationError(
                "Trajectory state requires native class and one-based CSV data-row provenance"
            )


@dataclass(frozen=True, slots=True)
class NativeTrajectoryTrack:
    native_track_id: str
    source_view: TrajectorySourceView
    coordinate_frame_id: str
    states: tuple[NativeTrajectoryState, ...]
    supervision_origin: SupervisionOrigin
    provenance: tuple[ProvenanceRef, ...]

    def __post_init__(self) -> None:
        if not self.native_track_id or not self.coordinate_frame_id:
            raise ContractValidationError("Native trajectory-track identity is incomplete")
        if not self.states or not self.provenance:
            raise ContractValidationError(
                "Native trajectory tracks require states and source provenance"
            )
        keys = tuple(
            (state.timestamp_seconds, state.native_timestamp_identity)
            for state in self.states
        )
        if any(right[0] <= left[0] for left, right in zip(keys, keys[1:])):
            raise ContractValidationError(
                "Native trajectory-track timestamps must be strictly increasing"
            )


@dataclass(frozen=True, slots=True)
class NativeTrajectoryData:
    tracks: tuple[NativeTrajectoryTrack, ...]
    coordinate_frame_id: str
    state_schema: tuple[str, ...]
    provenance: tuple[ProvenanceRef, ...]

    def __post_init__(self) -> None:
        if not self.coordinate_frame_id or not self.state_schema or not self.provenance:
            raise ContractValidationError(
                "Trajectory data requires frame, native state schema and provenance"
            )
        identities = [
            (track.source_view.value, track.native_track_id) for track in self.tracks
        ]
        if len(identities) != len(set(identities)):
            raise ContractValidationError(
                "Native track IDs must be unique within each source view"
            )
        if any(track.coordinate_frame_id != self.coordinate_frame_id for track in self.tracks):
            raise ContractValidationError("Trajectory track/data coordinate frames disagree")


@dataclass(frozen=True, slots=True)
class NativeTrafficSignalState:
    signal_id: str
    product: TrajectoryProduct
    native_timestamp_identity: str
    timestamp_seconds: float
    state: str
    position_xyz: tuple[float, float, float | None] | None
    frame_id: str
    source_row_number: int
    attributes: Mapping[str, JSONValue]
    supervision_origin: SupervisionOrigin
    provenance: tuple[ProvenanceRef, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "attributes", freeze_json(self.attributes))
        if not self.signal_id or not self.state or not self.frame_id or not self.provenance:
            raise ContractValidationError("Native signal identity/state/frame/provenance is required")
        if self.source_row_number < 2:
            raise ContractValidationError("Native signal requires CSV source-row provenance")
        if timestamp_identity_to_seconds(self.native_timestamp_identity) != self.timestamp_seconds:
            raise ContractValidationError("Native signal timestamp conversion is not deterministic")
        if self.position_xyz is not None:
            _finite_vector(self.position_xyz[:2], "native signal planar position")
            if self.position_xyz[2] is not None:
                _finite(float(self.position_xyz[2]), "native signal z position")


@dataclass(frozen=True, slots=True)
class TrajectoryMapData:
    map_id: str
    coordinate_frame_id: str
    native_map_sources: tuple[ProvenanceRef, ...]
    merge_policy: TrajectoryMapMergePolicy
    lookup_policy: TrajectoryMapLookupPolicy
    upstream_reference: ProvenanceRef
    inline_feature_context: MapContext | None = None

    def __post_init__(self) -> None:
        if not self.map_id or not self.coordinate_frame_id or not self.native_map_sources:
            raise ContractValidationError("Trajectory map identity/frame/sources are required")
        source_ids = [source.source_id for source in self.native_map_sources]
        if len(source_ids) != len(set(source_ids)):
            raise ContractValidationError("Trajectory map source identities must be unique")
        if self.inline_feature_context is not None and (
            self.inline_feature_context.coordinate_frame_id != self.coordinate_frame_id
        ):
            raise ContractValidationError("Inline map and trajectory map frames disagree")


@dataclass(frozen=True, slots=True)
class TrajectoryAnnotationCount:
    value: int
    unit: TrajectoryAnnotationUnit
    task: str
    scope: str
    coordinate_frame_id: str | None
    temporal_basis: str
    supervision_origin: SupervisionOrigin

    def __post_init__(self) -> None:
        if self.value < 0 or not self.task or not self.scope or not self.temporal_basis:
            raise ContractValidationError("Trajectory annotation count is incomplete")


@dataclass(frozen=True, slots=True)
class TrajectoryCapabilityMask:
    has_trajectories: Literal[True] = True
    has_exact_native_timestamps: Literal[True] = True
    has_native_track_ids: Literal[True] = True
    has_velocity: bool = False
    has_dimensions: bool = False
    has_orientation: bool = False
    has_vector_map: bool = False
    has_traffic_signals: bool = False
    has_physical_sensor_agents: Literal[False] = False
    has_camera: Literal[False] = False
    has_lidar: Literal[False] = False

    def __post_init__(self) -> None:
        if not (
            self.has_trajectories
            and self.has_exact_native_timestamps
            and self.has_native_track_ids
        ):
            raise ContractValidationError("Trajectory-root core capabilities are mandatory")
        if self.has_physical_sensor_agents or self.has_camera or self.has_lidar:
            raise ContractValidationError(
                "TrajectoryScene capabilities cannot claim physical sensor evidence"
            )


@dataclass(frozen=True, slots=True)
class TrajectoryGroundTruthAvailability:
    task: str
    state: GroundTruthState  # noqa: F405
    scope: str
    source_reference: ProvenanceRef
    evaluation_route: str | None
    supervision_origin: SupervisionOrigin
    missing_context_is_negative: Literal[False] = False

    def __post_init__(self) -> None:
        if not self.task or not self.scope:
            raise ContractValidationError("Trajectory ground-truth scope is incomplete")
        if self.missing_context_is_negative is not False:
            raise ContractValidationError("Missing trajectory context is never a negative target")


@dataclass(frozen=True, slots=True)
class TimestampConversionProvenance:
    method: str
    implementation: str
    native_identities_authoritative: Literal[True] = True
    resampled: Literal[False] = False
    interpolated: Literal[False] = False
    cadence_assumed: Literal[False] = False

    def __post_init__(self) -> None:
        if not self.method or not self.implementation:
            raise ContractValidationError("Timestamp conversion provenance is incomplete")
        if (
            not self.native_identities_authoritative
            or self.resampled
            or self.interpolated
            or self.cadence_assumed
        ):
            raise ContractValidationError("Trajectory timestamp semantics were altered")


@dataclass(frozen=True, slots=True)
class TrajectorySceneProvenance:
    dataset_id: str
    product: TrajectoryProduct
    release_version: str
    raw_split: str
    canonical_split: str
    dataset_root_identity: str
    trajectory_manifest: ProvenanceRef
    source_files: tuple[ProvenanceRef, ...]
    map_sources: tuple[ProvenanceRef, ...]
    signal_sources: tuple[ProvenanceRef, ...]
    source_record_ids: Mapping[str, str]
    applied_overlays: tuple[OverlayDigest, ...]
    adapter_id: str
    adapter_version: str
    dataset_contract_version: Literal["1.5"]
    upstream_reference: ProvenanceRef
    timestamp_conversion: TimestampConversionProvenance

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "source_record_ids", MappingProxyType(dict(self.source_record_ids))
        )
        if not all(
            (
                self.dataset_id,
                self.release_version,
                self.raw_split,
                self.canonical_split,
                self.dataset_root_identity,
                self.source_record_ids,
                self.adapter_id,
                self.adapter_version,
            )
        ):
            raise ContractValidationError("Trajectory-scene provenance is incomplete")
        if self.raw_split != self.canonical_split:
            raise ContractValidationError(
                "TFD native and canonical split must remain identical"
            )
        if self.dataset_contract_version != CONTRACT_VERSION:
            raise ContractValidationError("Trajectory provenance contract version is not 1.5")
        if self.trajectory_manifest not in self.source_files:
            raise ContractValidationError(
                "Trajectory manifest must be retained among source files"
            )
        overlay_ids = [overlay.overlay_id for overlay in self.applied_overlays]
        if len(overlay_ids) != len(set(overlay_ids)):
            raise ContractValidationError("Applied overlay IDs must be unique")


@dataclass(frozen=True, slots=True)
class TrajectoryScene:
    trajectory_scene_uid: str
    split: str
    product: TrajectoryProduct
    manifest_record_granularity: ManifestRecordGranularity  # noqa: F405
    native_timestamp_identities: tuple[str, ...]
    timestamps_seconds: tuple[float, ...]
    trajectory_data: NativeTrajectoryData
    map_data: TrajectoryMapData | None
    traffic_signals: tuple[NativeTrafficSignalState, ...]
    coordinate_frame_id: str
    annotation_counts: tuple[TrajectoryAnnotationCount, ...]
    capabilities: TrajectoryCapabilityMask
    ground_truth_availability: tuple[TrajectoryGroundTruthAvailability, ...]
    integrity_exceptions: tuple[IntegrityException, ...]  # noqa: F405
    evaluation_protocol: EvaluationProtocol  # noqa: F405
    provenance: TrajectorySceneProvenance

    def __post_init__(self) -> None:
        if not self.trajectory_scene_uid or not self.split or not self.coordinate_frame_id:
            raise ContractValidationError("Trajectory-scene identity/split/frame is required")
        if self.manifest_record_granularity is not ManifestRecordGranularity.TRAJECTORY_SCENE_MANIFEST:  # noqa: F405
            raise ContractValidationError(
                "TrajectoryScene granularity must be trajectory_scene_manifest"
            )
        if not self.native_timestamp_identities:
            raise ContractValidationError("TrajectoryScene requires a native timestamp axis")
        if len(self.native_timestamp_identities) != len(self.timestamps_seconds):
            raise ContractValidationError("Native and numeric timestamp arrays must align 1:1")
        if len(set(self.native_timestamp_identities)) != len(
            self.native_timestamp_identities
        ):
            raise ContractValidationError("Native timestamp identities must be unique")
        expected_seconds = tuple(
            timestamp_identity_to_seconds(identity)
            for identity in self.native_timestamp_identities
        )
        if expected_seconds != self.timestamps_seconds:
            raise ContractValidationError("Scene timestamp conversion is not deterministic")
        if any(
            right <= left
            for left, right in zip(self.timestamps_seconds, self.timestamps_seconds[1:])
        ):
            raise ContractValidationError("Scene timestamps must be strictly increasing")
        if self.split != self.provenance.canonical_split:
            raise ContractValidationError("Scene split and provenance split disagree")
        if self.product is not self.provenance.product:
            raise ContractValidationError("Scene product and provenance product disagree")
        if self.trajectory_data.coordinate_frame_id != self.coordinate_frame_id:
            raise ContractValidationError("Scene and trajectory coordinate frames disagree")
        if self.map_data is not None and self.map_data.coordinate_frame_id != self.coordinate_frame_id:
            raise ContractValidationError("Scene and map coordinate frames disagree")
        if any(signal.frame_id != self.coordinate_frame_id for signal in self.traffic_signals):
            raise ContractValidationError("Scene and signal coordinate frames disagree")
        if any(signal.product is not self.product for signal in self.traffic_signals):
            raise ContractValidationError("Scene and signal native products disagree")
        axis = dict(zip(self.native_timestamp_identities, self.timestamps_seconds))
        for track in self.trajectory_data.tracks:
            for state in track.states:
                if axis.get(state.native_timestamp_identity) != state.timestamp_seconds:
                    raise ContractValidationError(
                        "Trajectory state is not associated with the scene timestamp axis"
                    )
        signal_ids = [signal.signal_id for signal in self.traffic_signals]
        if len(signal_ids) != len(set(signal_ids)):
            raise ContractValidationError("Traffic signal IDs must be unique per scene")
        expected_counts = {
            TrajectoryAnnotationUnit.SCENE_MANIFESTS: 1,
            TrajectoryAnnotationUnit.TEMPORAL_SAMPLES: len(self.timestamps_seconds),
            TrajectoryAnnotationUnit.TRAJECTORIES: len(self.trajectory_data.tracks),
            TrajectoryAnnotationUnit.TRAJECTORY_STATES: sum(
                len(track.states) for track in self.trajectory_data.tracks
            ),
            TrajectoryAnnotationUnit.UNIQUE_NATIVE_TRACKS: len(
                self.trajectory_data.tracks
            ),
        }
        observed = {count.unit: count.value for count in self.annotation_counts}
        if len(observed) != len(self.annotation_counts) or observed != expected_counts:
            raise ContractValidationError(
                "Trajectory annotation counts do not exactly match scene contents"
            )
        if self.capabilities.has_vector_map != (self.map_data is not None):
            raise ContractValidationError("Map capability and map evidence disagree")
        if self.capabilities.has_traffic_signals != bool(self.traffic_signals):
            raise ContractValidationError("Signal capability and signal evidence disagree")
        if self.map_data is None and not self.integrity_exceptions:
            raise ContractValidationError(
                "Absent trajectory map evidence requires an explicit integrity disposition"
            )


@pydantic_dataclass(
    frozen=True, slots=True, config=ConfigDict(extra="forbid")
)
class CooperativeCanonicalSample:
    root_kind: Literal[CanonicalRootKind.COOPERATIVE_SCENE]
    payload: CooperativeScene  # noqa: F405


@pydantic_dataclass(
    frozen=True, slots=True, config=ConfigDict(extra="forbid")
)
class TrajectoryCanonicalSample:
    root_kind: Literal[CanonicalRootKind.TRAJECTORY_SCENE]
    payload: TrajectoryScene


CanonicalSample: TypeAlias = Annotated[
    CooperativeCanonicalSample | TrajectoryCanonicalSample,
    Field(discriminator="root_kind"),
]


def canonical_sample(
    payload: CooperativeScene | TrajectoryScene,  # noqa: F405
) -> CooperativeCanonicalSample | TrajectoryCanonicalSample:
    if isinstance(payload, CooperativeScene):  # noqa: F405
        return CooperativeCanonicalSample(CanonicalRootKind.COOPERATIVE_SCENE, payload)
    if isinstance(payload, TrajectoryScene):
        return TrajectoryCanonicalSample(CanonicalRootKind.TRAJECTORY_SCENE, payload)
    raise ContractValidationError(f"Unsupported canonical payload {type(payload).__name__}")


__all__ = (
    *_V1_4_1_EXPORTS,
    "CONTRACT_VERSION",
    "COOPERATIVE_SCENE_PAYLOAD_VERSION",
    "CanonicalRootKind",
    "CanonicalSample",
    "CooperativeCanonicalSample",
    "NativeTrajectoryData",
    "NativeTrajectoryState",
    "NativeTrajectoryTrack",
    "NativeTrafficSignalState",
    "TimestampConversionProvenance",
    "TrajectoryAnnotationCount",
    "TrajectoryAnnotationUnit",
    "TrajectoryCanonicalSample",
    "TrajectoryCapabilityMask",
    "TrajectoryGroundTruthAvailability",
    "TrajectoryMapData",
    "TrajectoryMapLookupPolicy",
    "TrajectoryMapMergePolicy",
    "TrajectoryProduct",
    "TrajectoryScene",
    "TrajectorySceneProvenance",
    "TrajectorySourceView",
    "canonical_sample",
    "timestamp_identity_to_seconds",
)
