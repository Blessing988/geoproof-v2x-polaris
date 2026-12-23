"""Typed Milestone 2C world-ledger interface.

The public state deliberately separates learned features from geometry,
uncertainty, lifecycle, and source lineage.  Array position is storage only;
sequence-qualified string identities are the persistent world identities.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from enum import IntEnum, StrEnum
import math
from typing import TypeAlias, TypeVar

import torch

from geoproof.exceptions import ContractValidationError


WORLD_LEDGER_LEGACY_INTERFACE_VERSION = "0.1.0"
WORLD_LEDGER_LEGACY_SNAPSHOT_VERSION = "0.1.0"
WORLD_LEDGER_GENERATION_SAFE_INTERFACE_VERSION = "0.1.1"
WORLD_LEDGER_GENERATION_SAFE_SNAPSHOT_VERSION = "0.1.1"
WORLD_LEDGER_INTERFACE_VERSION = "0.1.2"
WORLD_LEDGER_SNAPSHOT_VERSION = "0.1.2"
DEFAULT_WORLD_SLOT_CAPACITY = 512
DEFAULT_HYPOTHESIS_CAPACITY = 3
DEFAULT_WORLD_EMBEDDING_DIM = 512
DEFAULT_WORLD_SEMANTIC_DIM = 256
WORLD_GEOMETRY_PARAMETER_WIDTH = 16


class LedgerFrameSource(StrEnum):
    AUTHORITATIVE_GLOBAL = "authoritative_global"
    AUTHORITATIVE_SEQUENCE_LOCAL = "authoritative_sequence_local_global"
    CANONICAL_GRAPH_STABLE = "canonical_transform_graph_stable"
    DERIVED_SCENE_LOCAL_ANCHOR = "derived_scene_local_anchor"
    TRAJECTORY_NATIVE = "trajectory_native"


class EvidenceOriginCode(IntEnum):
    SENSOR_OBSERVATION = 1
    TRAJECTORY_NATIVE = 2


class WorldGeometryKindCode(IntEnum):
    CAMERA_FRUSTUM = 1
    CARTESIAN_REGION = 2
    TRAJECTORY_POINT_STATE = 3
    NONMETRIC_UNRESOLVED = 4
    MAP_SPATIAL_REGION = 5
    SIGNAL_POINT = 6
    REFERENCE_ONLY_CONTEXT = 7


class WorldUncertaintyKindCode(IntEnum):
    CAMERA_RAY_DEPTH = 1
    CARTESIAN_MODEL_COVARIANCE = 2
    TRAJECTORY_STATE_2P5D = 3
    NONMETRIC = 4


class CandidateRelationCode(IntEnum):
    CARTESIAN_COMPATIBLE = 1
    CARTESIAN_CONFLICT = 2
    CAMERA_CONSTRAINS_CARTESIAN = 3
    FRUSTUM_COMPATIBLE = 4
    TRAJECTORY_NATIVE_IDENTITY = 5


class AssignmentRouteCode(IntEnum):
    EXISTING_HYPOTHESIS = 1
    NEW_BIRTH = 2
    UNMATCHED_DUSTBIN = 3
    DUPLICATE_SUPPRESSED = 4
    CONTEXT_ONLY = 5


class HypothesisLifecycleCode(IntEnum):
    NEW = 1
    ACTIVE = 2
    TEMPORARILY_UNOBSERVED = 3
    DORMANT = 4
    TERMINATED = 5


class ConflictStateCode(IntEnum):
    NONE = 0
    COMPATIBLE_MULTI_SOURCE = 1
    UNRESOLVED = 2
    SPLIT_ALTERNATIVE = 3
    MERGED_COMPATIBLE = 4


class MotionOriginCode(IntEnum):
    UNKNOWN = 0
    SOURCE_PUBLISHED = 1
    LEARNED_MODEL = 2
    DERIVED_FINITE_DIFFERENCE = 3


class MotionTimeBasisCode(IntEnum):
    UNKNOWN = 0
    PRECISE_SECONDS = 1
    ORDINAL_STEPS = 2


class ContextKindCode(IntEnum):
    MAP = 1
    TRAFFIC_SIGNAL = 2
    TRAJECTORY_SCENE_SUMMARY = 3


class UpdateEventCode(IntEnum):
    BIRTH = 1
    UPDATE = 2
    SPLIT = 3
    MERGE = 4
    MISSED = 5
    DORMANT = 6
    TERMINATED = 7
    CONTEXT_UPDATE = 8


class CandidateStrategyCode(IntEnum):
    ALL_TYPE_COMPATIBLE = 1
    GEOMETRY_TIME_GATED = 2
    GEOMETRY_TIME_UNCERTAINTY_GATED = 3
    TYPED_SPARSE = 4


@dataclass(frozen=True, slots=True)
class WorldLedgerConfig:
    interface_version: str = WORLD_LEDGER_INTERFACE_VERSION
    world_slot_capacity: int = DEFAULT_WORLD_SLOT_CAPACITY
    hypothesis_capacity: int = DEFAULT_HYPOTHESIS_CAPACITY
    input_evidence_dim: int = 512
    world_embedding_dim: int = DEFAULT_WORLD_EMBEDDING_DIM
    semantic_dim: int = DEFAULT_WORLD_SEMANTIC_DIM
    candidate_strategy: CandidateStrategyCode = CandidateStrategyCode.TYPED_SPARSE
    association_hidden_dim: int = 256
    sinkhorn_iterations: int = 64
    sinkhorn_temperature: float = 0.2
    cartesian_match_radius_m: float = 4.0
    cartesian_conflict_radius_m: float = 12.0
    cartesian_merge_radius_m: float = 1.0
    camera_ray_angle_radians: float = 0.20
    precise_time_gate_seconds: float = 1.0
    semantic_conflict_cosine: float = -0.25
    semantic_merge_cosine: float = 0.5
    temporarily_unobserved_after_steps: int = 1
    dormant_after_steps: int = 3
    terminate_after_steps: int = 10
    covariance_epsilon: float = 1.0e-4
    strict_capacity: bool = True
    world_slot_capacity_ceiling: int | None = None
    capacity_growth_policy: str = "fixed_strict_capacity_v1"
    hypothesis_capacity_ceiling: int | None = None
    hypothesis_capacity_growth_policy: str = (
        "fixed_strict_hypothesis_capacity_v1"
    )

    @property
    def effective_world_slot_capacity_ceiling(self) -> int:
        return (
            self.world_slot_capacity
            if self.world_slot_capacity_ceiling is None
            else self.world_slot_capacity_ceiling
        )

    @property
    def effective_hypothesis_capacity_ceiling(self) -> int:
        return (
            self.hypothesis_capacity
            if self.hypothesis_capacity_ceiling is None
            else self.hypothesis_capacity_ceiling
        )

    def __post_init__(self) -> None:
        if self.interface_version != WORLD_LEDGER_INTERFACE_VERSION:
            raise ContractValidationError(
                f"Unsupported world-ledger interface {self.interface_version!r}"
            )
        if self.world_slot_capacity not in (128, 256, 512):
            raise ContractValidationError("World-slot capacity must be 128/256/512")
        ceiling = self.effective_world_slot_capacity_ceiling
        if ceiling not in (128, 256, 512, 1024):
            raise ContractValidationError(
                "World-slot capacity ceiling must be 128/256/512/1024"
            )
        if ceiling < self.world_slot_capacity or (
            ceiling % self.world_slot_capacity != 0
            or (ceiling // self.world_slot_capacity) & (
                ceiling // self.world_slot_capacity - 1
            )
        ):
            raise ContractValidationError(
                "World-slot capacity ceiling must be a power-of-two multiple "
                "of the initial capacity"
            )
        expected_growth_policy = (
            "fixed_strict_capacity_v1"
            if ceiling == self.world_slot_capacity
            else "deterministic_double_to_strict_ceiling_v1"
        )
        if self.capacity_growth_policy != expected_growth_policy:
            raise ContractValidationError(
                "World-slot capacity growth policy disagrees with its strict ceiling"
            )
        approved_hypothesis_capacities = (1, 3, 5)
        if self.hypothesis_capacity not in approved_hypothesis_capacities:
            raise ContractValidationError("Hypothesis capacity must be 1/3/5")
        hypothesis_ceiling = self.effective_hypothesis_capacity_ceiling
        if hypothesis_ceiling not in approved_hypothesis_capacities:
            raise ContractValidationError(
                "Hypothesis capacity ceiling must be 1/3/5"
            )
        if hypothesis_ceiling < self.hypothesis_capacity:
            raise ContractValidationError(
                "Hypothesis capacity ceiling cannot be smaller than its initial tier"
            )
        expected_hypothesis_growth_policy = (
            "fixed_strict_hypothesis_capacity_v1"
            if hypothesis_ceiling == self.hypothesis_capacity
            else "deterministic_next_approved_to_strict_ceiling_v1"
        )
        if (
            self.hypothesis_capacity_growth_policy
            != expected_hypothesis_growth_policy
        ):
            raise ContractValidationError(
                "Hypothesis-capacity growth policy disagrees with its strict ceiling"
            )
        if not self.strict_capacity:
            raise ContractValidationError(
                "M2C v0.1 has no approved non-strict overflow disposition"
            )
        if self.input_evidence_dim <= 0 or self.world_embedding_dim <= 0 or self.semantic_dim <= 0:
            raise ContractValidationError("World feature dimensions must be positive")
        if self.association_hidden_dim <= 0 or self.sinkhorn_iterations <= 0:
            raise ContractValidationError("Association configuration is invalid")
        positive = (
            self.sinkhorn_temperature,
            self.cartesian_match_radius_m,
            self.cartesian_conflict_radius_m,
            self.cartesian_merge_radius_m,
            self.camera_ray_angle_radians,
            self.precise_time_gate_seconds,
            self.covariance_epsilon,
        )
        if min(positive) <= 0.0:
            raise ContractValidationError("World-ledger numerical thresholds must be positive")
        if self.cartesian_conflict_radius_m < self.cartesian_match_radius_m:
            raise ContractValidationError("Conflict radius cannot be smaller than match radius")
        if not -1.0 <= self.semantic_conflict_cosine <= 1.0:
            raise ContractValidationError("Semantic conflict cosine is outside [-1,1]")
        if not -1.0 <= self.semantic_merge_cosine <= 1.0:
            raise ContractValidationError("Semantic merge cosine is outside [-1,1]")
        if not (
            1
            <= self.temporarily_unobserved_after_steps
            <= self.dormant_after_steps
            < self.terminate_after_steps
        ):
            raise ContractValidationError("Lifecycle step ordering is invalid")


@dataclass(frozen=True, slots=True)
class LedgerFrameTransform:
    """One exact M2B/source frame route into a persistent ledger frame."""

    scene_uid: str
    time_index: int
    source_frame_id: str
    canonical_source_frame_id: str
    target_frame_id: str
    transform_4x4: tuple[tuple[float, float, float, float], ...]
    transform_valid: bool
    covariance_6x6: tuple[tuple[float, ...], ...] | None
    covariance_known: bool
    edge_ids: tuple[str, ...]
    derivation: str

    def __post_init__(self) -> None:
        if not all(
            (
                self.scene_uid,
                self.source_frame_id,
                self.canonical_source_frame_id,
                self.target_frame_id,
                self.derivation,
            )
        ):
            raise ContractValidationError("Ledger-frame transform identity is incomplete")
        if self.time_index < -1:
            raise ContractValidationError("Ledger-frame transform time index is invalid")
        if len(self.transform_4x4) != 4 or any(len(row) != 4 for row in self.transform_4x4):
            raise ContractValidationError("Ledger-frame transform must be 4x4")
        if self.covariance_known != (self.covariance_6x6 is not None):
            raise ContractValidationError(
                "Ledger-frame transform covariance availability is inconsistent"
            )


@dataclass(frozen=True, slots=True)
class LedgerSampleDescriptor:
    """Canonical sidecar needed because frozen M1D omits the world-frame ID."""

    sample_uid: str
    sequence_uid: str
    dataset_id: str
    split: str
    origin: EvidenceOriginCode
    ledger_frame_id: str
    ledger_frame_source: LedgerFrameSource
    ledger_frame_valid: bool
    frame_derivation: str
    scene_uid_table: tuple[str | None, ...]
    native_time_identity_table: tuple[str | None, ...]
    transforms: tuple[LedgerFrameTransform, ...]

    def __post_init__(self) -> None:
        if not all(
            (
                self.sample_uid,
                self.sequence_uid,
                self.dataset_id,
                self.split,
                self.ledger_frame_id,
                self.frame_derivation,
            )
        ):
            raise ContractValidationError("Ledger descriptor identity is incomplete")
        if not self.ledger_frame_valid:
            raise ContractValidationError("An invalid frame cannot create a public ledger")
        keys = [
            (item.time_index, item.source_frame_id)
            for item in self.transforms
        ]
        if len(keys) != len(set(keys)):
            raise ContractValidationError("Ledger descriptor has duplicate frame routes")
        if any(item.target_frame_id != self.ledger_frame_id for item in self.transforms):
            raise ContractValidationError("Ledger descriptor transform target changed")


@dataclass(frozen=True, slots=True)
class TypedWorldGeometry:
    kind: torch.Tensor
    parameters: torch.Tensor
    parameter_valid: torch.Tensor
    frame_index: torch.Tensor
    frame_table: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AlignedWorldUncertainty:
    kind: torch.Tensor
    source_physical_known: torch.Tensor
    original_source_parameters: torch.Tensor
    original_source_parameter_valid: torch.Tensor
    ledger_source_parameters: torch.Tensor
    ledger_source_parameter_valid: torch.Tensor
    original_learned_parameters: torch.Tensor
    original_learned_parameter_valid: torch.Tensor
    ledger_learned_parameters: torch.Tensor
    ledger_learned_parameter_valid: torch.Tensor
    alignment_covariance_known: torch.Tensor
    alignment_covariance: torch.Tensor


@dataclass(frozen=True, slots=True)
class LeafSourceLineage:
    upstream_set_name: str
    m2a_token_uid: str
    canonical_source_uid: str
    canonical_root_uid: str
    modality_code: int
    provenance_table_uid: str
    canonical_uid: str
    dataset_id: str
    split: str
    time_identity: str | None
    time_seconds: float | None
    agent_id: str | None
    sensor_id: str | None
    native_state: str | None
    raw_artifacts: tuple[str, ...]
    source_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EvidenceLineageRecord:
    stable_evidence_uid: str
    execution_evidence_uid: str
    origin: EvidenceOriginCode
    scene_uid: str
    m2b_root_uid: str
    m2b_root_local_index: int
    time_index: int
    source_time_seconds: float | None
    source_agent_uid: str | None
    native_track_uid: str | None
    source_modality_mask: int
    original_frame_id: str
    ledger_frame_id: str
    original_geometry_kind: int
    original_geometry_parameters: tuple[float, ...]
    original_geometry_parameter_valid: tuple[bool, ...]
    ledger_geometry_kind: int
    ledger_geometry_parameters: tuple[float, ...]
    ledger_geometry_parameter_valid: tuple[bool, ...]
    source_physical_uncertainty_known: bool
    original_source_uncertainty_parameters: tuple[float, ...]
    original_source_uncertainty_valid: tuple[bool, ...]
    ledger_source_uncertainty_parameters: tuple[float, ...]
    ledger_source_uncertainty_valid: tuple[bool, ...]
    original_learned_uncertainty_parameters: tuple[float, ...]
    original_learned_uncertainty_valid: tuple[bool, ...]
    ledger_learned_uncertainty_parameters: tuple[float, ...]
    ledger_learned_uncertainty_valid: tuple[bool, ...]
    transform_edge_ids: tuple[str, ...]
    transform_derivation: str
    leaf_sources: tuple[LeafSourceLineage, ...]


@dataclass(frozen=True, slots=True)
class AlignedEvidenceSet:
    origin: EvidenceOriginCode
    sample_index: int
    sequence_uid: str
    ledger_frame_id: str
    embeddings: torch.Tensor
    semantic: torch.Tensor
    evidence_strength: torch.Tensor
    agreement_score: torch.Tensor
    conflict_score: torch.Tensor
    source_modality_mask: torch.Tensor
    source_agent_index: torch.Tensor
    source_agent_valid: torch.Tensor
    source_time_kind: torch.Tensor
    source_time_index: torch.Tensor
    source_time_seconds: torch.Tensor
    source_time_valid: torch.Tensor
    ledger_time_seconds: torch.Tensor
    ledger_time_valid: torch.Tensor
    signed_time_offset_seconds: torch.Tensor
    precise_offset_valid: torch.Tensor
    evidence_age_steps: torch.Tensor
    original_geometry: TypedWorldGeometry
    ledger_geometry: TypedWorldGeometry
    uncertainty: AlignedWorldUncertainty
    transform_valid: torch.Tensor
    lineage: tuple[EvidenceLineageRecord, ...]

    @property
    def evidence_count(self) -> int:
        return int(self.embeddings.shape[0])


@dataclass(frozen=True, slots=True)
class CandidateGraph:
    evidence_count: int
    hypothesis_count: int
    hypothesis_slot_index: torch.Tensor
    hypothesis_local_index: torch.Tensor
    candidate_offsets: torch.Tensor
    candidate_hypothesis_index: torch.Tensor
    candidate_relation: torch.Tensor
    deterministic_cost: torch.Tensor
    geometry_distance: torch.Tensor
    geometry_distance_valid: torch.Tensor
    time_delta_seconds: torch.Tensor
    time_delta_valid: torch.Tensor


@dataclass(frozen=True, slots=True)
class AssociationEdgeRecord:
    evidence_uid: str
    hypothesis_uid: str | None
    relation: CandidateRelationCode | None
    deterministic_cost: float | None
    learned_logit: float
    assignment_weight: float
    selected_route: AssignmentRouteCode


@dataclass(frozen=True, slots=True)
class AssociationResult:
    weights: torch.Tensor
    logits: torch.Tensor
    candidate_mask: torch.Tensor
    selected_route: torch.Tensor
    selected_hypothesis_index: torch.Tensor
    edges: tuple[AssociationEdgeRecord, ...]
    candidate_graph: CandidateGraph
    real_column_capacity_group_index: torch.Tensor
    real_column_capacity_group_table: tuple[tuple[str, ...], ...]
    stage_latency_seconds: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class UpdateLineageRecord:
    event_uid: str
    event: UpdateEventCode
    step_index: int
    prior_hypothesis_uids: tuple[str, ...]
    evidence_uids: tuple[str, ...]
    result_hypothesis_uids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class WorldSupportGraph:
    offsets: torch.Tensor
    evidence_lineage_index: torch.Tensor
    association_edge_index: torch.Tensor
    evidence_lineage: tuple[EvidenceLineageRecord, ...]
    association_edges: tuple[AssociationEdgeRecord, ...]
    update_events: tuple[UpdateLineageRecord, ...]


@dataclass(frozen=True, slots=True)
class ContextMemoryRecord:
    context_uid: str
    entity_key: str
    kind: ContextKindCode
    state_identity: str | None
    source_time_seconds: float | None
    source_time_valid: bool
    geometry_kind: int
    geometry_parameters: tuple[float, ...]
    geometry_parameter_valid: tuple[bool, ...]
    frame_id: str
    evidence_uid: str
    lineage_index: int


@dataclass(frozen=True, slots=True)
class WorldContextMemory:
    embeddings: torch.Tensor
    semantic: torch.Tensor
    records: tuple[ContextMemoryRecord, ...]
    entity_key_table: tuple[str, ...]
    current_record_index: torch.Tensor
    consumed_evidence_uids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class WorldEntityReference:
    """Generation-qualified handle; dense slot index alone is never identity."""

    entity_uid: str
    dense_slot_index: int
    slot_generation: int

    def __post_init__(self) -> None:
        if not self.entity_uid:
            raise ContractValidationError("World-entity reference UID is empty")
        if self.dense_slot_index < 0 or self.slot_generation < 0:
            raise ContractValidationError("World-entity reference index/generation is invalid")


@dataclass(frozen=True, slots=True)
class WorldHypothesisReference:
    """Generation-qualified handle for one hypothesis within an entity slot."""

    entity_uid: str
    hypothesis_uid: str
    dense_slot_index: int
    local_hypothesis_index: int
    slot_generation: int

    def __post_init__(self) -> None:
        if not self.entity_uid or not self.hypothesis_uid:
            raise ContractValidationError("World-hypothesis reference UID is empty")
        if min(
            self.dense_slot_index,
            self.local_hypothesis_index,
            self.slot_generation,
        ) < 0:
            raise ContractValidationError(
                "World-hypothesis reference index/generation is invalid"
            )


@dataclass(frozen=True, slots=True)
class RetiredWorldHypothesis:
    """Compact immutable final-state summary for one retired hypothesis.

    The archive intentionally contains Python scalars/tuples and stable
    evidence/event identities, never retained tensors or autograd graphs.
    """

    hypothesis_uid: str
    native_track_uid: str | None
    final_lifecycle: HypothesisLifecycleCode
    belief_logit: float
    semantic_belief: tuple[float, ...]
    geometry_kind: int
    geometry_parameters: tuple[float, ...]
    geometry_parameter_valid: tuple[bool, ...]
    uncertainty_kind: int
    model_uncertainty_parameters: tuple[float, ...]
    model_uncertainty_parameter_valid: tuple[bool, ...]
    model_covariance: tuple[float, ...]
    model_covariance_valid: bool
    source_physical_covariance: tuple[float, ...]
    source_physical_covariance_known: bool
    motion: tuple[float, ...]
    motion_valid: tuple[bool, ...]
    motion_origin: MotionOriginCode
    motion_time_basis: MotionTimeBasisCode
    last_update_step: int
    last_update_time_seconds: float
    last_update_time_valid: bool
    supporting_evidence_uids: tuple[str, ...]
    source_agent_uids: tuple[str, ...]
    supporting_modality_mask: int
    update_event_uids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.hypothesis_uid:
            raise ContractValidationError("Retired hypothesis identity is empty")
        if self.final_lifecycle is not HypothesisLifecycleCode.TERMINATED:
            raise ContractValidationError("Only terminated hypotheses may be archived")
        if len(self.geometry_parameters) != WORLD_GEOMETRY_PARAMETER_WIDTH or len(
            self.geometry_parameter_valid
        ) != WORLD_GEOMETRY_PARAMETER_WIDTH:
            raise ContractValidationError("Retired hypothesis geometry width changed")
        if len(self.motion) != 3 or len(self.motion_valid) != 3:
            raise ContractValidationError("Retired hypothesis motion width changed")
        if len(self.model_uncertainty_parameters) != 12 or len(
            self.model_uncertainty_parameter_valid
        ) != 12:
            raise ContractValidationError("Retired hypothesis uncertainty width changed")
        if len(self.model_covariance) != 9 or len(
            self.source_physical_covariance
        ) != 9:
            raise ContractValidationError("Retired hypothesis covariance width changed")
        if not self.semantic_belief:
            raise ContractValidationError("Retired hypothesis semantic summary is empty")
        numeric_values = (
            self.belief_logit,
            self.last_update_time_seconds,
            *self.semantic_belief,
            *self.geometry_parameters,
            *self.model_uncertainty_parameters,
            *self.model_covariance,
            *self.source_physical_covariance,
            *self.motion,
        )
        if not all(math.isfinite(value) for value in numeric_values):
            raise ContractValidationError("Retired hypothesis summary contains NaN/Inf")
        for values, label in (
            (self.supporting_evidence_uids, "support evidence"),
            (self.source_agent_uids, "source agents"),
            (self.update_event_uids, "update events"),
        ):
            if values != tuple(sorted(set(values))):
                raise ContractValidationError(
                    f"Retired hypothesis {label} are not canonical"
                )


@dataclass(frozen=True, slots=True)
class RetiredWorldEntity:
    """Immutable archive record emitted before a dense slot is recycled."""

    entity_uid: str
    dense_slot_index: int
    slot_generation: int
    sequence_uid: str
    birth_step: int
    birth_time_seconds: float
    birth_time_valid: bool
    termination_step: int
    termination_time_seconds: float
    termination_time_valid: bool
    final_lifecycle: HypothesisLifecycleCode
    hypotheses: tuple[RetiredWorldHypothesis, ...]
    supporting_evidence_uids: tuple[str, ...]
    source_agent_uids: tuple[str, ...]
    supporting_modality_mask: int
    update_event_uids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.entity_uid or not self.sequence_uid:
            raise ContractValidationError("Retired entity identity is incomplete")
        if self.dense_slot_index < 0 or self.slot_generation < 0:
            raise ContractValidationError("Retired entity slot/generation is invalid")
        if self.birth_step < 0 or self.termination_step < self.birth_step:
            raise ContractValidationError("Retired entity lifecycle interval is invalid")
        if self.final_lifecycle is not HypothesisLifecycleCode.TERMINATED:
            raise ContractValidationError("Only terminated entities may be archived")
        if not self.hypotheses:
            raise ContractValidationError("Retired entity has no hypotheses")
        if not math.isfinite(self.birth_time_seconds) or not math.isfinite(
            self.termination_time_seconds
        ):
            raise ContractValidationError("Retired entity time summary contains NaN/Inf")
        hypothesis_uids = tuple(item.hypothesis_uid for item in self.hypotheses)
        if hypothesis_uids != tuple(sorted(set(hypothesis_uids))):
            raise ContractValidationError("Retired hypotheses are not canonical")
        for values, label in (
            (self.supporting_evidence_uids, "support evidence"),
            (self.source_agent_uids, "source agents"),
            (self.update_event_uids, "update events"),
        ):
            if values != tuple(sorted(set(values))):
                raise ContractValidationError(
                    f"Retired entity {label} are not canonical"
                )


@dataclass(frozen=True, slots=True)
class WorldLedgerState:
    interface_version: str
    sequence_uid: str
    dataset_id: str
    split: str
    origin: EvidenceOriginCode
    ledger_frame_id: str
    ledger_frame_source: LedgerFrameSource
    frame_derivation: str
    step_index: int
    latest_time_seconds: float
    latest_time_valid: bool
    latest_ordinal_index: int
    slot_uid_table: tuple[str | None, ...]
    slot_generation: torch.Tensor
    slot_birth_step: torch.Tensor
    slot_birth_time_seconds: torch.Tensor
    slot_birth_time_valid: torch.Tensor
    hypothesis_uid_table: tuple[tuple[str | None, ...], ...]
    native_track_uid_table: tuple[tuple[str | None, ...], ...]
    slot_valid: torch.Tensor
    hypothesis_valid: torch.Tensor
    lifecycle: torch.Tensor
    belief_logits: torch.Tensor
    embeddings: torch.Tensor
    semantic: torch.Tensor
    geometry: TypedWorldGeometry
    uncertainty_kind: torch.Tensor
    model_uncertainty_parameters: torch.Tensor
    model_uncertainty_parameter_valid: torch.Tensor
    model_covariance: torch.Tensor
    model_covariance_valid: torch.Tensor
    source_physical_covariance: torch.Tensor
    source_physical_covariance_known: torch.Tensor
    motion: torch.Tensor
    motion_valid: torch.Tensor
    motion_origin: torch.Tensor
    motion_time_basis: torch.Tensor
    last_update_time_seconds: torch.Tensor
    last_update_time_valid: torch.Tensor
    last_update_step: torch.Tensor
    age_steps: torch.Tensor
    conflict_state: torch.Tensor
    support_count: torch.Tensor
    supporting_agent_count: torch.Tensor
    supporting_modality_mask: torch.Tensor
    temporal_support_span_seconds: torch.Tensor
    temporal_support_span_valid: torch.Tensor
    support_graph: WorldSupportGraph
    context_memory: WorldContextMemory
    consumed_evidence_uids: tuple[str, ...]
    retired_generation_count: int
    slot_reuse_count: int
    retired_entities: tuple[RetiredWorldEntity, ...]


@dataclass(frozen=True, slots=True)
class WorldLedgerBatchState:
    interface_version: str
    states: tuple[WorldLedgerState, ...]


@dataclass(frozen=True, slots=True)
class WorldLedgerStepDiagnostics:
    sequence_uid: str
    input_evidence_count: int
    duplicate_evidence_count: int
    candidate_edge_count: int
    candidate_graph_bytes: int
    assignment_bytes: int
    birth_count: int
    update_count: int
    split_count: int
    merge_count: int
    reuse_count: int
    dustbin_count: int
    valid_slot_count: int
    valid_hypothesis_count: int
    unresolved_conflict_count: int
    stage_latency_seconds: tuple[tuple[str, float], ...]


GeoProofWorldInput: TypeAlias = AlignedEvidenceSet


T = TypeVar("T")


def move_world_tensors(value: T, device: torch.device | str) -> T:
    """Move tensor state without changing stable identities or provenance."""

    if isinstance(value, torch.Tensor):
        return value.to(device=device)  # type: ignore[return-value]
    if is_dataclass(value) and not isinstance(value, type):
        updates = {
            item.name: move_world_tensors(getattr(value, item.name), device)
            for item in fields(value)
        }
        return replace(value, **updates)
    if isinstance(value, tuple):
        return tuple(move_world_tensors(item, device) for item in value)  # type: ignore[return-value]
    return value


__all__ = [
    "WORLD_LEDGER_LEGACY_INTERFACE_VERSION",
    "WORLD_LEDGER_LEGACY_SNAPSHOT_VERSION",
    "WORLD_LEDGER_GENERATION_SAFE_INTERFACE_VERSION",
    "WORLD_LEDGER_GENERATION_SAFE_SNAPSHOT_VERSION",
    "WORLD_LEDGER_INTERFACE_VERSION",
    "WORLD_LEDGER_SNAPSHOT_VERSION",
    "DEFAULT_WORLD_SLOT_CAPACITY",
    "DEFAULT_HYPOTHESIS_CAPACITY",
    "DEFAULT_WORLD_EMBEDDING_DIM",
    "DEFAULT_WORLD_SEMANTIC_DIM",
    "WORLD_GEOMETRY_PARAMETER_WIDTH",
    "AlignedEvidenceSet",
    "AlignedWorldUncertainty",
    "AssignmentRouteCode",
    "AssociationEdgeRecord",
    "AssociationResult",
    "CandidateGraph",
    "CandidateRelationCode",
    "CandidateStrategyCode",
    "ConflictStateCode",
    "ContextKindCode",
    "ContextMemoryRecord",
    "EvidenceLineageRecord",
    "EvidenceOriginCode",
    "GeoProofWorldInput",
    "HypothesisLifecycleCode",
    "LeafSourceLineage",
    "LedgerFrameSource",
    "LedgerFrameTransform",
    "LedgerSampleDescriptor",
    "MotionOriginCode",
    "MotionTimeBasisCode",
    "RetiredWorldEntity",
    "RetiredWorldHypothesis",
    "TypedWorldGeometry",
    "UpdateEventCode",
    "UpdateLineageRecord",
    "WorldContextMemory",
    "WorldGeometryKindCode",
    "WorldLedgerBatchState",
    "WorldLedgerConfig",
    "WorldLedgerState",
    "WorldLedgerStepDiagnostics",
    "WorldEntityReference",
    "WorldHypothesisReference",
    "WorldSupportGraph",
    "WorldUncertaintyKindCode",
    "move_world_tensors",
]
