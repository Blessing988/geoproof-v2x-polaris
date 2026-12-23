"""Typed Milestone 2B composed-evidence interface.

The structures in this module deliberately keep learned features, physical
meaning, uncertainty, and evidence provenance in separate fields.  A composed
token is valid only when its CSR support resolves to at least one frozen
Milestone 2A token.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from enum import IntEnum
from typing import TypeAlias, TypeVar

import torch

from geoproof.exceptions import ContractValidationError
from geoproof.neural.types import EvidenceTokenSet


COMPOSED_EVIDENCE_INTERFACE_VERSION = "0.1.0"
DEFAULT_PHYSICAL_EVIDENCE_CAPACITY = 128
DEFAULT_TRAJECTORY_EVIDENCE_CAPACITY = 256
DEFAULT_COMPOSED_EVIDENCE_DIM = 512
DEFAULT_SEMANTIC_DIM = 256
GEOMETRY_PARAMETER_WIDTH = 16
UNCERTAINTY_PARAMETER_WIDTH = 12


class ComposedEvidenceTypeCode(IntEnum):
    CAMERA_OBSERVATION = 1
    LIDAR_OBSERVATION = 2
    MULTIMODAL_OBSERVATION = 3
    MAP_CONTEXT = 4
    SIGNAL_CONTEXT = 5
    MIXED_CONTEXT = 6
    TRACK_TEMPORAL = 7
    TRAJECTORY_SCENE = 8


class ComposedGeometryKindCode(IntEnum):
    CAMERA_FRUSTUM = 1
    CARTESIAN_REGION = 2
    TRAJECTORY_POINT_STATE = 3
    MAP_SPATIAL_REGION = 4
    SIGNAL_POINT = 5
    REFERENCE_ONLY_CONTEXT = 6


class ComposedUncertaintyKindCode(IntEnum):
    CAMERA_RAY_DEPTH = 1
    CARTESIAN_GAUSSIAN_3D = 2
    TRAJECTORY_STATE_2P5D = 3
    SPATIAL_REGION = 4
    SIGNAL_POINT_2P5D = 5
    CONTEXT_NO_METRIC_GEOMETRY = 6


class EvidenceTimeKindCode(IntEnum):
    PRECISE_SECONDS = 1
    ORDINAL_ONLY = 2
    MISSING = 3


class CandidateSupportRelationCode(IntEnum):
    """Meaning of an edge in the deterministic candidate/support graph."""

    EXACT_ROUTED_CANDIDATE = 1
    CONSERVATIVE_GEOMETRIC_CANDIDATE = 2
    TRANSITIVE_EXACT_COMPUTATIONAL = 3


class CandidateRoutingStrategyCode(IntEnum):
    ALL_LOCAL = 1
    GEOMETRY_GATED = 2
    GEOMETRY_GATED_TOPK_AUGMENTED = 3


@dataclass(frozen=True, slots=True)
class ComposedEvidenceConfig:
    interface_version: str = COMPOSED_EVIDENCE_INTERFACE_VERSION
    evidence_dim: int = DEFAULT_COMPOSED_EVIDENCE_DIM
    semantic_dim: int = DEFAULT_SEMANTIC_DIM
    physical_capacity: int = DEFAULT_PHYSICAL_EVIDENCE_CAPACITY
    trajectory_capacity: int = DEFAULT_TRAJECTORY_EVIDENCE_CAPACITY
    local_transformer_layers: int = 6
    trajectory_transformer_layers: int = 2
    attention_heads: int = 8
    attention_ffn_dim: int = 2048
    attention_dropout: float = 0.1
    routing_strategy: CandidateRoutingStrategyCode = (
        CandidateRoutingStrategyCode.GEOMETRY_GATED
    )
    routed_optional_topk: int = 64
    max_track_segments: int = 4
    max_signal_segments: int = 2
    covariance_epsilon: float = 1.0e-4
    camera_lidar_angular_margin_radians: float = 0.12

    def __post_init__(self) -> None:
        if self.interface_version != COMPOSED_EVIDENCE_INTERFACE_VERSION:
            raise ContractValidationError(
                f"Unsupported composed-evidence interface {self.interface_version!r}"
            )
        if self.evidence_dim <= 0 or self.semantic_dim <= 0:
            raise ContractValidationError("Composed-evidence dimensions must be positive")
        if self.evidence_dim % self.attention_heads:
            raise ContractValidationError(
                "Composed-evidence width must divide evenly across attention heads"
            )
        if self.physical_capacity not in (64, 128, 256):
            raise ContractValidationError("Physical evidence capacity must be 64/128/256")
        if self.trajectory_capacity not in (128, 256, 512):
            raise ContractValidationError("Trajectory evidence capacity must be 128/256/512")
        if (
            self.local_transformer_layers <= 0
            or self.trajectory_transformer_layers <= 0
            or self.attention_heads <= 0
            or self.attention_ffn_dim < self.evidence_dim
            or not 0.0 <= self.attention_dropout < 1.0
        ):
            raise ContractValidationError("Composed-evidence attention configuration is invalid")
        if self.routed_optional_topk <= 0:
            raise ContractValidationError("Routed optional top-k must be positive")
        if self.max_track_segments <= 0 or self.max_signal_segments <= 0:
            raise ContractValidationError("Temporal segment capacities must be positive")
        if self.covariance_epsilon <= 0.0:
            raise ContractValidationError("Covariance epsilon must be positive")
        if not 0.0 < self.camera_lidar_angular_margin_radians < 1.5707963267948966:
            raise ContractValidationError("Camera/LiDAR angular margin is invalid")


@dataclass(frozen=True, slots=True)
class ComposedGeometryBelief:
    """Typed geometry; parameters are interpreted only through ``kind``."""

    kind: torch.Tensor
    parameters: torch.Tensor
    parameter_valid: torch.Tensor
    composition_frame_index: torch.Tensor
    transformed_to_composition_frame: torch.Tensor
    composition_frame_table: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ComposedUncertainty:
    """Source-known and learned uncertainty are intentionally non-interchangeable."""

    kind: torch.Tensor
    source_physical_known: torch.Tensor
    source_parameters: torch.Tensor
    source_parameter_valid: torch.Tensor
    learned_parameters: torch.Tensor
    learned_parameter_valid: torch.Tensor
    calibration_transform_valid: torch.Tensor


@dataclass(frozen=True, slots=True)
class ComposedEvidenceSet:
    """Packed valid composed tokens plus complete CSR routes to M2A evidence."""

    interface_version: str
    embedding_dim: int
    semantic_dim: int
    embeddings: torch.Tensor
    semantic: torch.Tensor
    valid: torch.Tensor
    root_index: torch.Tensor
    evidence_type: torch.Tensor
    source_modality_mask: torch.Tensor
    time_kind: torch.Tensor
    time_index: torch.Tensor
    time_index_valid: torch.Tensor
    time_seconds: torch.Tensor
    time_valid: torch.Tensor
    physical_agent_index: torch.Tensor
    physical_agent_valid: torch.Tensor
    geometry: ComposedGeometryBelief
    uncertainty: ComposedUncertainty
    evidence_strength: torch.Tensor
    agreement_score: torch.Tensor
    conflict_score: torch.Tensor
    support_count: torch.Tensor
    source_diversity: torch.Tensor
    support_offsets: torch.Tensor
    support_set_index: torch.Tensor
    support_token_index: torch.Tensor
    support_relation: torch.Tensor
    attention_weight: torch.Tensor
    attention_weight_valid: torch.Tensor
    token_uid_table: tuple[str, ...]
    upstream_set_names: tuple[str, ...]
    upstream_sets: tuple[EvidenceTokenSet, ...]

    @property
    def token_count(self) -> int:
        return int(self.embeddings.shape[0])


@dataclass(frozen=True, slots=True)
class AgentEvidenceRootRecord:
    root_uid: str
    sample_index: int
    time_index: int
    time_kind: EvidenceTimeKindCode
    time_seconds: float | None
    agent_index: int
    physical_agent_uid: str
    role_code: int
    receiver: bool
    composition_frame: str
    capacity: int
    token_start: int
    token_count: int


@dataclass(frozen=True, slots=True)
class ContextEvidenceRootRecord:
    root_uid: str
    sample_index: int
    time_index: int
    time_kind: EvidenceTimeKindCode
    time_seconds: float | None
    composition_frame: str
    capacity: int
    token_start: int
    token_count: int


@dataclass(frozen=True, slots=True)
class TrackEvidenceRootRecord:
    root_uid: str
    sample_index: int
    packed_track_index: int
    canonical_track_uid: str
    native_track_uid: str
    authoritative: bool
    coordinate_frame: str
    capacity: int
    token_start: int
    token_count: int


@dataclass(frozen=True, slots=True)
class TrajectoryEvidenceRootRecord:
    root_uid: str
    sample_index: int
    source_root_uid: str
    composition_frame: str
    capacity: int
    token_start: int
    token_count: int


@dataclass(frozen=True, slots=True)
class TrajectoryHierarchySupport:
    """Exact scene-token routes to learned track/context intermediate tokens."""

    offsets: torch.Tensor
    parent_set_index: torch.Tensor
    parent_token_index: torch.Tensor
    relation: torch.Tensor
    attention_weight: torch.Tensor


@dataclass(frozen=True, slots=True)
class AgentEvidenceSet:
    """Physical-agent roots plus non-agent scene/time context roots."""

    interface_version: str
    agent_roots: tuple[AgentEvidenceRootRecord, ...]
    agent_evidence: ComposedEvidenceSet
    context_roots: tuple[ContextEvidenceRootRecord, ...]
    context_evidence: ComposedEvidenceSet


@dataclass(frozen=True, slots=True)
class TrajectoryEvidenceSet:
    """Track-first hierarchy and final bounded trajectory-scene evidence."""

    interface_version: str
    track_roots: tuple[TrackEvidenceRootRecord, ...]
    track_evidence: ComposedEvidenceSet
    context_roots: tuple[ContextEvidenceRootRecord, ...]
    context_evidence: ComposedEvidenceSet
    scene_roots: tuple[TrajectoryEvidenceRootRecord, ...]
    scene_evidence: ComposedEvidenceSet
    scene_intermediate_support: TrajectoryHierarchySupport


GeoProofComposedEvidence: TypeAlias = AgentEvidenceSet | TrajectoryEvidenceSet


T = TypeVar("T")


def move_composed_tensors(value: T, device: torch.device | str) -> T:
    """Move tensors without altering immutable identity/provenance tables."""

    if isinstance(value, torch.Tensor):
        return value.to(device=device)  # type: ignore[return-value]
    if is_dataclass(value) and not isinstance(value, type):
        updates = {
            item.name: move_composed_tensors(getattr(value, item.name), device)
            for item in fields(value)
        }
        return replace(value, **updates)
    if isinstance(value, tuple):
        return tuple(move_composed_tensors(item, device) for item in value)  # type: ignore[return-value]
    return value


__all__ = [
    "COMPOSED_EVIDENCE_INTERFACE_VERSION",
    "DEFAULT_COMPOSED_EVIDENCE_DIM",
    "DEFAULT_PHYSICAL_EVIDENCE_CAPACITY",
    "DEFAULT_SEMANTIC_DIM",
    "DEFAULT_TRAJECTORY_EVIDENCE_CAPACITY",
    "GEOMETRY_PARAMETER_WIDTH",
    "UNCERTAINTY_PARAMETER_WIDTH",
    "AgentEvidenceRootRecord",
    "AgentEvidenceSet",
    "CandidateRoutingStrategyCode",
    "CandidateSupportRelationCode",
    "ComposedEvidenceConfig",
    "ComposedEvidenceSet",
    "ComposedEvidenceTypeCode",
    "ComposedGeometryBelief",
    "ComposedGeometryKindCode",
    "ComposedUncertainty",
    "ComposedUncertaintyKindCode",
    "ContextEvidenceRootRecord",
    "EvidenceTimeKindCode",
    "GeoProofComposedEvidence",
    "TrackEvidenceRootRecord",
    "TrajectoryEvidenceRootRecord",
    "TrajectoryEvidenceSet",
    "TrajectoryHierarchySupport",
    "move_composed_tensors",
]
