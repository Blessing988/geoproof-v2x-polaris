"""Typed training-readiness interfaces for Milestone 2D."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math
from typing import Mapping

import torch

from geoproof.composed_evidence.types import AgentEvidenceSet, TrajectoryEvidenceSet
from geoproof.exceptions import ContractValidationError
from geoproof.task_heads.types import (
    SupervisionMatches,
    TaskSupervision,
    WorldTaskHeadOutput,
)
from geoproof.world_ledger.types import AlignedEvidenceSet, WorldLedgerBatchState


OBJECTIVE_REGISTRY_VERSION = "0.1.0"
TRAINING_INTERFACE_VERSION = "0.1.0"
TRAINING_CHECKPOINT_VERSION = "0.1.0"
DATASET_MIXTURE_VERSION = "0.1.0"
ORDINAL_CROSS_CALL_MONOTONE_PROOF_VERSION = "1.0.0"
ORDINAL_CROSS_CALL_MONOTONE_PROOF_SCHEME = (
    "exact_profile_scoped_stream_cursor_and_chronological_index_v1"
)


class TrainingMaskUnit(StrEnum):
    EVIDENCE_TOKEN = "evidence_token"
    CAMERA_OBSERVATION = "camera_observation"
    LIDAR_OBSERVATION = "lidar_observation"
    MODALITY = "modality"
    AGENT = "agent"
    TEMPORAL_EVIDENCE = "temporal_evidence"


class LossDisposition(StrEnum):
    ACTIVE = "active"
    NO_VALID_TARGET = "no_valid_target"
    NATIVE_UNAVAILABLE = "native_unavailable"
    TRAINING_MASK_REQUIRED = "training_mask_required"
    INPUT_TYPE_UNAVAILABLE = "input_type_unavailable"


class PrecisionRequirement(StrEnum):
    BF16_ELIGIBLE = "bf16_eligible"
    FP32_REQUIRED = "fp32_required"


class TransitionTimingBasis(StrEnum):
    """Mutually exclusive timing regimes for an observed world transition."""

    PRECISE_SECONDS = "precise_seconds"
    ORDINAL_STEPS = "ordinal_steps"


@dataclass(frozen=True, slots=True)
class OrdinalCrossCallMonotoneProof:
    """Typed authorization for one strictly ordered ordinal recurrence.

    This proof never assigns seconds to ordinal data.  It binds the current
    sample to the exact profile-scoped persistence stream, its immediately
    preceding cursor/index, and the supplied prior ledger state.
    """

    sample_uid: str
    dataset_id: str
    product_id: str
    split: str
    native_sequence_uid: str
    training_component_id: str
    observation_profile_id: str
    previous_chronological_index: int
    current_chronological_index: int
    previous_cursor: int
    current_cursor: int
    prior_state_step_index: int
    proof_version: str = ORDINAL_CROSS_CALL_MONOTONE_PROOF_VERSION
    proof_scheme: str = ORDINAL_CROSS_CALL_MONOTONE_PROOF_SCHEME

    def __post_init__(self) -> None:
        if self.proof_version != ORDINAL_CROSS_CALL_MONOTONE_PROOF_VERSION:
            raise ContractValidationError(
                "Ordinal cross-call proof version is unsupported"
            )
        if self.proof_scheme != ORDINAL_CROSS_CALL_MONOTONE_PROOF_SCHEME:
            raise ContractValidationError(
                "Ordinal cross-call proof scheme is unsupported"
            )
        for value, label in (
            (self.sample_uid, "sample"),
            (self.dataset_id, "dataset"),
            (self.product_id, "product"),
            (self.split, "split"),
            (self.native_sequence_uid, "native sequence"),
            (self.training_component_id, "training component"),
            (self.observation_profile_id, "observation profile"),
        ):
            if (
                not isinstance(value, str)
                or not value
                or value != value.strip()
                or "\x00" in value
            ):
                raise ContractValidationError(
                    f"Ordinal cross-call proof {label} identity is incomplete"
                )
        for value, label in (
            (self.previous_chronological_index, "previous chronological index"),
            (self.current_chronological_index, "current chronological index"),
            (self.previous_cursor, "previous cursor"),
            (self.current_cursor, "current cursor"),
            (self.prior_state_step_index, "prior state step index"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ContractValidationError(
                    f"Ordinal cross-call proof {label} is invalid"
                )
        if self.current_chronological_index <= self.previous_chronological_index:
            raise ContractValidationError(
                "Ordinal cross-call proof is not strictly chronological"
            )
        if (
            self.previous_cursor <= 0
            or self.current_cursor != self.previous_cursor + 1
        ):
            raise ContractValidationError(
                "Ordinal cross-call proof cursor transition is not consecutive"
            )


@dataclass(frozen=True, slots=True)
class ObjectiveDeclaration:
    objective_id: str
    objective_version: str
    required_input_types: tuple[str, ...]
    required_supervision: tuple[str, ...]
    output_terms: tuple[str, ...]
    validity_mask_source: str
    reduction_policy: str
    normalization_unit: str
    default_weight: float
    precision_requirement: PrecisionRequirement
    term_weights: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if not self.objective_id or not self.objective_version:
            raise ContractValidationError("Objective identity is incomplete")
        if not self.required_input_types or not self.output_terms:
            raise ContractValidationError("Objective declaration is incomplete")
        if not self.validity_mask_source or not self.reduction_policy:
            raise ContractValidationError("Objective reduction/mask declaration is incomplete")
        if (
            not self.normalization_unit
            or not math.isfinite(self.default_weight)
            or self.default_weight < 0.0
        ):
            raise ContractValidationError("Objective normalization/weight is invalid")
        term_names = {name for name, _ in self.term_weights}
        if len(term_names) != len(self.term_weights) or not term_names <= set(
            self.output_terms
        ):
            raise ContractValidationError("Objective term-weight identities are invalid")
        if any(
            not math.isfinite(weight) or weight < 0.0
            for _, weight in self.term_weights
        ):
            raise ContractValidationError(
                "Objective term weights must be finite and nonnegative"
            )


@dataclass(frozen=True, slots=True)
class TrainingMaskRecord:
    sequence_uid: str
    stable_evidence_uid: str
    unit: TrainingMaskUnit
    source_modality_mask: int
    source_agent_index: int | None
    source_time_index: int
    native_source_was_valid: bool


@dataclass(frozen=True, slots=True)
class SyntheticInterventionRecord:
    sequence_uid: str
    intervention_type: str
    target_uid: str
    magnitude: float
    deterministic_seed: int

    def __post_init__(self) -> None:
        if not self.sequence_uid or not self.intervention_type or not self.target_uid:
            raise ContractValidationError("Training intervention identity is incomplete")
        if not math.isfinite(self.magnitude) or self.magnitude < 0.0:
            raise ContractValidationError("Training intervention magnitude is invalid")
        if self.deterministic_seed < 0:
            raise ContractValidationError("Training intervention seed must be non-negative")


@dataclass(frozen=True, slots=True)
class TemporalTransitionDescriptor:
    """Typed transition timing; seconds are never reinterpreted as step counts."""

    sequence_uid: str
    timing_basis: TransitionTimingBasis
    delta_seconds: float | None = None
    delta_steps: int | None = None

    def __post_init__(self) -> None:
        if not self.sequence_uid:
            raise ContractValidationError("Temporal transition sequence identity is empty")
        if self.timing_basis is TransitionTimingBasis.PRECISE_SECONDS:
            if (
                self.delta_seconds is None
                or not math.isfinite(self.delta_seconds)
                or self.delta_seconds <= 0.0
                or self.delta_steps is not None
            ):
                raise ContractValidationError(
                    "Precise transition requires only a positive finite seconds delta"
                )
        elif self.timing_basis is TransitionTimingBasis.ORDINAL_STEPS:
            if (
                self.delta_steps is None
                or self.delta_steps <= 0
                or self.delta_seconds is not None
            ):
                raise ContractValidationError(
                    "Ordinal transition requires only a positive integer step delta"
                )
        else:  # pragma: no cover - closed enum, defensive for untyped callers
            raise ContractValidationError("Temporal transition timing basis is unsupported")


@dataclass(frozen=True, slots=True)
class WorldTrainingView:
    dynamic: tuple[AlignedEvidenceSet, ...]
    context: tuple[AlignedEvidenceSet, ...]
    summary: tuple[AlignedEvidenceSet | None, ...]
    world: WorldLedgerBatchState
    # The immutable M2B value retains exact CSR routes back to the raw M2A
    # evidence.  Objectives whose registry contract names CameraEvidence or
    # LidarEvidence must consume this provenance boundary rather than infer a
    # correspondence from the later M2C association graph.
    composed_evidence: AgentEvidenceSet | TrajectoryEvidenceSet | None = None


@dataclass(frozen=True, slots=True)
class ObjectiveContext:
    full_view: WorldTrainingView
    partial_view: WorldTrainingView | None
    previous_world: WorldLedgerBatchState | None
    predictions: WorldTaskHeadOutput
    supervision: TaskSupervision
    detection_matches: SupervisionMatches | None
    semantic_matches: SupervisionMatches | None
    mask_records: tuple[TrainingMaskRecord, ...]
    interventions: tuple[SyntheticInterventionRecord, ...]
    temporal_transitions: tuple[TemporalTransitionDescriptor, ...] = ()


@dataclass(frozen=True, slots=True)
class ObjectiveResult:
    objective_id: str
    numerator: torch.Tensor
    denominator: torch.Tensor
    normalized_loss: torch.Tensor
    valid_count: int
    disposition: LossDisposition
    consumed_uids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LossAccounting:
    objective_id: str
    raw_numerator: float
    denominator: float
    normalized_loss: float
    configured_weight: float
    weighted_loss: float
    valid_count: int
    normalization_unit: str
    precision_requirement: str
    disposition: str
    gradient_norm: float | None = None


@dataclass(frozen=True, slots=True)
class TrainingStepResult:
    interface_version: str
    full_world: WorldLedgerBatchState
    partial_world: WorldLedgerBatchState | None
    predictions: WorldTaskHeadOutput
    objective_results: Mapping[str, ObjectiveResult]
    weighted_losses: Mapping[str, torch.Tensor]
    total_loss: torch.Tensor
    mask_records: tuple[TrainingMaskRecord, ...]
    interventions: tuple[SyntheticInterventionRecord, ...]
    dynamic_evidence_count: int
    # Optional tensor-free observation of an already-built training graph.
    # Production and inference behavior are unchanged when this is absent.
    training_forensics: Mapping[str, object] | None = None


@dataclass(frozen=True, slots=True)
class TrainingPrecisionPolicy:
    policy_id: str = "geoproof-m2d-bf16-fp32-islands-v1"
    general_compute: str = "bf16_on_xpu_fp32_on_cpu"
    sinkhorn: str = "fp32"
    covariance: str = "fp32"
    uncertainty_losses: str = "fp32"
    reductions: str = "fp32"
    gradient_accounting: str = "fp32"


@dataclass(frozen=True, slots=True)
class OptimizerConfig:
    optimizer: str = "adamw"
    learning_rate: float = 1.0e-4
    backbone_learning_rate: float = 2.0e-5
    head_learning_rate: float = 2.0e-4
    betas: tuple[float, float] = (0.9, 0.95)
    epsilon: float = 1.0e-8
    weight_decay: float = 0.05

    def __post_init__(self) -> None:
        if self.optimizer != "adamw":
            raise ContractValidationError("M2D currently validates AdamW only")
        if min(self.learning_rate, self.backbone_learning_rate, self.head_learning_rate) <= 0:
            raise ContractValidationError("Optimizer learning rates must be positive")
        if self.epsilon <= 0 or self.weight_decay < 0:
            raise ContractValidationError("Optimizer epsilon/weight decay is invalid")
        if not all(0.0 <= value < 1.0 for value in self.betas):
            raise ContractValidationError("Optimizer betas are invalid")


@dataclass(frozen=True, slots=True)
class ScheduleConfig:
    schedule: str = "warmup_cosine"
    warmup_steps: int = 1000
    total_steps: int = 100_000
    minimum_learning_rate_ratio: float = 0.05

    def __post_init__(self) -> None:
        if self.schedule not in {"warmup_cosine", "constant"}:
            raise ContractValidationError("Training schedule is unsupported")
        if self.warmup_steps < 0 or self.total_steps <= self.warmup_steps:
            raise ContractValidationError("Training schedule step counts are invalid")
        if not 0.0 <= self.minimum_learning_rate_ratio <= 1.0:
            raise ContractValidationError("Minimum LR ratio is invalid")


__all__ = [
    "DATASET_MIXTURE_VERSION",
    "OBJECTIVE_REGISTRY_VERSION",
    "ORDINAL_CROSS_CALL_MONOTONE_PROOF_SCHEME",
    "ORDINAL_CROSS_CALL_MONOTONE_PROOF_VERSION",
    "TRAINING_CHECKPOINT_VERSION",
    "TRAINING_INTERFACE_VERSION",
    "LossAccounting",
    "LossDisposition",
    "ObjectiveContext",
    "ObjectiveDeclaration",
    "ObjectiveResult",
    "OrdinalCrossCallMonotoneProof",
    "OptimizerConfig",
    "PrecisionRequirement",
    "ScheduleConfig",
    "TrainingMaskRecord",
    "SyntheticInterventionRecord",
    "TemporalTransitionDescriptor",
    "TransitionTimingBasis",
    "TrainingMaskUnit",
    "TrainingPrecisionPolicy",
    "TrainingStepResult",
    "WorldTrainingView",
]
