"""Typed local evidence-token interface for GeoProof neural milestone 2A."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from enum import IntEnum
import math
from typing import TypeAlias, TypeVar

import torch

from geoproof.exceptions import ContractValidationError
from geoproof.model_input.types import ObservationStatus, ProvenanceTable


EVIDENCE_TOKEN_INTERFACE_VERSION = "0.1.1"
DEFAULT_EVIDENCE_DIM = 512
DEFAULT_CAMERA_TOKEN_BUDGET = 32
DEFAULT_LIDAR_TOKEN_BUDGET = 128
DEFAULT_SENSOR_DESCRIPTOR_DIM = 128


class EvidenceModalityCode(IntEnum):
    CAMERA = 1
    LIDAR = 2
    TRAJECTORY = 3
    MAP = 4
    TRAFFIC_SIGNAL = 5


class EvidenceTokenTypeCode(IntEnum):
    CAMERA_SPATIAL_REGION = 1
    LIDAR_BEV_REGION = 2
    TRAJECTORY_STATE = 3
    MAP_FEATURE = 4
    TRAFFIC_SIGNAL_STATE = 5


class EvidenceSourceAvailabilityCode(IntEnum):
    """Availability of a source at the neural boundary, independent of sensors."""

    VALID = 1


class EvidenceEffectiveSupportScopeCode(IntEnum):
    """How an emitted token resolves authoritative evidence beyond direct CSR support."""

    DIRECT_CSR_EXACT = 1
    SOURCE_ENCODED_UNION_EXACT = 2
    SOURCE_ENCODED_UNION_CONSERVATIVE = 3
    PROVENANCE_ONLY = 4


class GeometryKindCode(IntEnum):
    CAMERA_IMAGE_REGION = 1
    LIDAR_METRIC_REGION = 2
    TRAJECTORY_POINT_STATE = 3
    MAP_GEOMETRY_BOUNDS = 4
    MAP_REFERENCE_ONLY = 5
    TRAFFIC_SIGNAL_POINT = 6


@dataclass(frozen=True, slots=True)
class EvidenceEncoderConfig:
    """Neural-only defaults; none of these values belong to the data contract."""

    interface_version: str = EVIDENCE_TOKEN_INTERFACE_VERSION
    evidence_dim: int = DEFAULT_EVIDENCE_DIM
    sensor_descriptor_dim: int = DEFAULT_SENSOR_DESCRIPTOR_DIM
    camera_token_budget: int = DEFAULT_CAMERA_TOKEN_BUDGET
    lidar_token_budget: int = DEFAULT_LIDAR_TOKEN_BUDGET
    camera_resampler_layers: int = 4
    lidar_query_layers: int = 4
    attention_heads: int = 8
    attention_ffn_dim: int = 2048
    attention_dropout: float = 0.1
    lidar_roi_xyzxyz: tuple[float, float, float, float, float, float] = (
        -128.0,
        -128.0,
        -5.0,
        128.0,
        128.0,
        5.0,
    )
    lidar_pillar_size_xy: tuple[float, float] = (0.5, 0.5)
    lidar_max_points_per_pillar: int = 32
    max_nonempty_pillars: int = 32_768

    @property
    def lidar_grid_shape_xy(self) -> tuple[int, int]:
        """Return the exact integral ``(columns, rows)`` LiDAR BEV grid."""

        xmin, ymin, _, xmax, ymax, _ = self.lidar_roi_xyzxyz
        pillar_x_size, pillar_y_size = self.lidar_pillar_size_xy
        axis_cells: list[int] = []
        for label, extent, pillar_size in (
            ("x", xmax - xmin, pillar_x_size),
            ("y", ymax - ymin, pillar_y_size),
        ):
            ratio = extent / pillar_size
            rounded = int(round(ratio))
            if rounded <= 0 or not math.isclose(
                ratio, float(rounded), rel_tol=0.0, abs_tol=1.0e-9
            ):
                raise ContractValidationError(
                    "LiDAR BEV grid extent must be an exact positive multiple of "
                    f"pillar size on axis {label!r}"
                )
            axis_cells.append(rounded)
        return axis_cells[0], axis_cells[1]

    @property
    def lidar_grid_cell_capacity(self) -> int:
        """Maximum possible non-empty pillars inside the configured XY ROI."""

        columns, rows = self.lidar_grid_shape_xy
        return columns * rows

    def __post_init__(self) -> None:
        if self.interface_version != EVIDENCE_TOKEN_INTERFACE_VERSION:
            raise ContractValidationError(
                f"Unsupported evidence-token interface {self.interface_version!r}"
            )
        if self.evidence_dim <= 0:
            raise ContractValidationError("Evidence embedding width must be positive")
        if self.sensor_descriptor_dim <= 0:
            raise ContractValidationError("Sensor descriptor width must be positive")
        if self.evidence_dim % self.attention_heads:
            raise ContractValidationError(
                "Evidence embedding width must divide evenly across attention heads"
            )
        if (
            self.camera_resampler_layers <= 0
            or self.lidar_query_layers <= 0
            or self.attention_heads <= 0
            or self.attention_ffn_dim < self.evidence_dim
            or not 0.0 <= self.attention_dropout < 1.0
        ):
            raise ContractValidationError("Evidence attention configuration is invalid")
        if self.camera_token_budget not in (16, 32, 64):
            raise ContractValidationError("Camera token budget must be one of 16/32/64")
        if self.lidar_token_budget not in (64, 128, 256):
            raise ContractValidationError("LiDAR token budget must be one of 64/128/256")
        xmin, ymin, zmin, xmax, ymax, zmax = self.lidar_roi_xyzxyz
        if not (xmin < xmax and ymin < ymax and zmin < zmax):
            raise ContractValidationError("LiDAR neural ROI must have positive extent")
        if (
            not all(math.isfinite(value) for value in self.lidar_pillar_size_xy)
            or min(self.lidar_pillar_size_xy) <= 0
            or self.lidar_max_points_per_pillar <= 0
            or self.max_nonempty_pillars <= 0
        ):
            raise ContractValidationError("LiDAR pillar configuration is invalid")
        # Reject silently rounded grids. The non-empty-pillar guard itself may
        # intentionally be lower than this geometric ceiling for bounded tests.
        _ = self.lidar_grid_shape_xy


@dataclass(frozen=True, slots=True)
class EvidenceSourceRecord:
    """One canonical source that independently generated local neural tokens."""

    source_uid: str
    canonical_source_uid: str
    canonical_root_uid: str
    sample_index: int
    time_index: int
    time_seconds: float | None
    agent_index: int
    source_record_index: int
    observation_index: int
    modality: EvidenceModalityCode
    availability: EvidenceSourceAvailabilityCode
    effective_support_scope: EvidenceEffectiveSupportScopeCode
    observation_status: ObservationStatus | None
    coordinate_frame: str
    provenance_index: int
    source_element_count: int
    encoded_element_count: int
    selection_policy_id: str | None = None

    def __post_init__(self) -> None:
        if (
            not self.source_uid
            or not self.canonical_source_uid
            or not self.canonical_root_uid
            or not self.coordinate_frame
        ):
            raise ContractValidationError("Evidence source identity/frame is incomplete")
        if self.sample_index < 0 or self.source_record_index < 0:
            raise ContractValidationError("Evidence source indices must be non-negative")
        if self.time_index < -1 or self.agent_index < -1 or self.observation_index < -1:
            raise ContractValidationError("Optional evidence source indices may use only -1")
        if self.provenance_index < 0:
            raise ContractValidationError("Evidence source provenance index is invalid")
        if self.availability is not EvidenceSourceAvailabilityCode.VALID:
            raise ContractValidationError("Milestone 2A may emit only valid evidence sources")
        if not isinstance(
            self.effective_support_scope, EvidenceEffectiveSupportScopeCode
        ):
            raise ContractValidationError("Evidence effective-support scope is invalid")
        if (
            self.observation_status is not None
            and self.observation_status is not ObservationStatus.VALID
        ):
            raise ContractValidationError(
                "A non-valid sensor observation cannot emit evidence tokens"
            )
        if self.source_element_count < 0 or self.encoded_element_count < 0:
            raise ContractValidationError("Evidence source element counts are invalid")
        if self.encoded_element_count > self.source_element_count:
            raise ContractValidationError("Encoded source count exceeds the canonical source")
        if (
            self.effective_support_scope
            is not EvidenceEffectiveSupportScopeCode.PROVENANCE_ONLY
            and self.encoded_element_count == 0
        ):
            raise ContractValidationError(
                "An emitted element-supported source requires encoded evidence"
            )
        if self.selection_policy_id is not None and not self.selection_policy_id:
            raise ContractValidationError("Evidence selection policy ID cannot be empty")


@dataclass(frozen=True, slots=True)
class EvidenceGeometry:
    """Structured geometry kept outside the learned embedding."""

    kind: torch.Tensor
    coordinate_frame_index: torch.Tensor
    descriptor: torch.Tensor
    descriptor_valid: torch.Tensor
    coordinate_frame_table: tuple[str, ...]

    def __post_init__(self) -> None:
        expected = tuple(sorted(set(self.coordinate_frame_table)))
        if self.coordinate_frame_table != expected or any(
            not frame for frame in self.coordinate_frame_table
        ):
            raise ContractValidationError(
                "Evidence coordinate-frame table must contain exact unique strings "
                "in deterministic code-point order"
            )


@dataclass(frozen=True, slots=True)
class EvidenceSourceGeometry:
    """Source-level calibration routes kept once per source rather than per token."""

    source_to_agent: torch.Tensor
    source_to_agent_valid: torch.Tensor
    source_to_world: torch.Tensor
    source_to_world_valid: torch.Tensor
    calibration_id_table: tuple[str | None, ...]


@dataclass(frozen=True, slots=True)
class EvidenceTokenSet:
    """Independent tokens from one modality family; this object performs no fusion."""

    interface_version: str
    embedding_dim: int
    embeddings: torch.Tensor
    valid: torch.Tensor
    sample_index: torch.Tensor
    source_root_index: torch.Tensor
    time_index: torch.Tensor
    time_index_valid: torch.Tensor
    time_seconds: torch.Tensor
    time_valid: torch.Tensor
    agent_index: torch.Tensor
    agent_valid: torch.Tensor
    source_index: torch.Tensor
    source_modality: torch.Tensor
    token_type: torch.Tensor
    source_availability: torch.Tensor
    provenance_index: torch.Tensor
    geometry: EvidenceGeometry
    source_geometry: EvidenceSourceGeometry
    support_offsets: torch.Tensor
    support_element_index: torch.Tensor
    token_uid_table: tuple[str, ...]
    source_root_uid_table: tuple[str, ...]
    sources: tuple[EvidenceSourceRecord, ...]
    input_provenance: ProvenanceTable

    @property
    def token_count(self) -> int:
        return int(self.embeddings.shape[0])


@dataclass(frozen=True, slots=True)
class CooperativeLocalEvidence:
    """Unfused local outputs for a CooperativeBatch."""

    cameras: EvidenceTokenSet
    lidars: EvidenceTokenSet
    maps: EvidenceTokenSet
    traffic_signals: EvidenceTokenSet


@dataclass(frozen=True, slots=True)
class TrajectoryLocalEvidence:
    """Unfused local outputs for a TrajectoryBatch."""

    trajectories: EvidenceTokenSet
    maps: EvidenceTokenSet
    traffic_signals: EvidenceTokenSet


GeoProofLocalEvidence: TypeAlias = CooperativeLocalEvidence | TrajectoryLocalEvidence


T = TypeVar("T")


def move_neural_tensors(value: T, device: torch.device | str) -> T:
    """Move only tensors while retaining immutable token/provenance tables."""

    if isinstance(value, torch.Tensor):
        return value.to(device=device)  # type: ignore[return-value]
    if is_dataclass(value) and not isinstance(value, type):
        updates = {
            item.name: move_neural_tensors(getattr(value, item.name), device)
            for item in fields(value)
        }
        return replace(value, **updates)
    if isinstance(value, tuple):
        return tuple(move_neural_tensors(item, device) for item in value)  # type: ignore[return-value]
    return value


__all__ = [
    "DEFAULT_CAMERA_TOKEN_BUDGET",
    "DEFAULT_EVIDENCE_DIM",
    "DEFAULT_LIDAR_TOKEN_BUDGET",
    "DEFAULT_SENSOR_DESCRIPTOR_DIM",
    "EVIDENCE_TOKEN_INTERFACE_VERSION",
    "CooperativeLocalEvidence",
    "EvidenceEncoderConfig",
    "EvidenceEffectiveSupportScopeCode",
    "EvidenceGeometry",
    "EvidenceModalityCode",
    "EvidenceSourceRecord",
    "EvidenceSourceAvailabilityCode",
    "EvidenceSourceGeometry",
    "EvidenceTokenSet",
    "EvidenceTokenTypeCode",
    "GeoProofLocalEvidence",
    "GeometryKindCode",
    "TrajectoryLocalEvidence",
    "move_neural_tensors",
]
