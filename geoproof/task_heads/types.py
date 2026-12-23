"""Typed Milestone 2D task-head and supervision interfaces.

Task-head inputs are world-ledger state plus explicit forecast queries.  Ground
truth is deliberately represented by separate sidecars so it cannot become an
inference association input by accident.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
import math
from typing import Mapping

import torch

from geoproof.exceptions import ContractValidationError
from geoproof.model_input.identity import trajectory_sample_uid
from geoproof.model_input.types import (
    MODEL_INPUT_VERSION_V1_0_0,
    MODEL_INPUT_VERSION_V1_0_1,
    MODEL_INPUT_VERSION_V1_0_2,
    MODEL_INPUT_VERSION_V1_1_0,
    TrajectoryBatch,
    TrajectoryTaskWindow,
)


TASK_HEAD_INTERFACE_VERSION = "0.1.0"
PHYSICAL_ANNOTATION_SCOPE_POLICY_ID = (
    "geoproof-physical-world-preferred-annotation-scope-v1"
)
HISTORY_ONLY_TRAJECTORY_INPUT_VERSION = "0.1.0"
DEFAULT_CANONICAL_CLASS_COUNT = 19
DEFAULT_TRAJECTORY_MODE_COUNT = 3
DEFAULT_TRACKING_EMBEDDING_DIM = 128


# Capability token used to prevent callers from self-attesting that an
# arbitrary TrajectoryBatch is history-only.  The exported wrapper can only be
# constructed by the checked factory in supervision.py; move_tensors preserves
# this exact opaque object when rebuilding the frozen dataclass.
_HISTORY_ONLY_FACTORY_TOKEN = object()


class TargetAvailabilityCode(IntEnum):
    """Why a target is or is not legal for one sample/objective."""

    VALID = 1
    NOT_ANNOTATED = 2
    HIDDEN = 3
    UNRELEASED = 4
    NOT_APPLICABLE = 5
    QUARANTINED = 6
    UNKNOWN = 7


class TrainingMaskCode(IntEnum):
    """Synthetic intervention state, orthogonal to native availability."""

    UNMASKED = 0
    MASKED_FOR_PRETRAINING = 1


class TemporalTargetBasisCode(IntEnum):
    PRECISE_SECONDS = 1
    ORDINAL_STEPS = 2


class BatchRootType(StrEnum):
    COOPERATIVE_PHYSICAL = "cooperative_physical"
    TRAJECTORY_NATIVE = "trajectory_native"


@dataclass(frozen=True, slots=True)
class HistoryOnlyTrajectoryWindow:
    """Factory-issued role proof derived from an unsplit trajectory window."""

    interface_version: str
    window: TrajectoryTaskWindow
    source_sample_uid: str
    source_selected_timestamp_indices: tuple[int, ...]
    excluded_future_timestamp_indices: tuple[int, ...]
    _factory_token: object = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.interface_version != HISTORY_ONLY_TRAJECTORY_INPUT_VERSION:
            raise ContractValidationError("History-only window proof version mismatch")
        if self._factory_token is not _HISTORY_ONLY_FACTORY_TOKEN:
            raise ContractValidationError(
                "History-only trajectory window must be created by the verified factory"
            )
        history = tuple(self.window.history_indices)
        source_selected = tuple(self.source_selected_timestamp_indices)
        excluded_future = tuple(self.excluded_future_timestamp_indices)
        axis_size = len(self.window.scene.native_timestamp_identities)
        if (
            not self.source_sample_uid
            or not history
            or tuple(self.window.selected_timestamp_indices) != history
            or self.window.future_indices
            or set(history) & set(excluded_future)
            or (*history, *excluded_future) != source_selected
            or tuple(sorted(set(source_selected))) != source_selected
            or any(index < 0 or index >= axis_size for index in source_selected)
        ):
            raise ContractValidationError(
                "History-only trajectory window proof is inconsistent with its source partition"
            )
        supported_model_input_versions = (
            MODEL_INPUT_VERSION_V1_0_0,
            MODEL_INPUT_VERSION_V1_0_1,
            MODEL_INPUT_VERSION_V1_0_2,
            MODEL_INPUT_VERSION_V1_1_0,
        )
        identities_match_one_supported_interface = any(
            self.window.sample_uid
            == trajectory_sample_uid(
                self.window.scene,
                history,
                window_policy_id=self.window.policy_id,
                interface_version=interface_version,
            )
            and self.source_sample_uid
            == trajectory_sample_uid(
                self.window.scene,
                source_selected,
                window_policy_id=self.window.policy_id,
                interface_version=interface_version,
            )
            for interface_version in supported_model_input_versions
        )
        if not identities_match_one_supported_interface:
            raise ContractValidationError(
                "History-only trajectory window proof has a forged sample identity"
            )

    def __getattr__(self, name: str):
        # The model-input collator reads immutable TrajectoryTaskWindow fields;
        # delegation lets it consume this capability without weakening the
        # production marker back to a raw window type.
        return getattr(self.window, name)


@dataclass(frozen=True, slots=True)
class HistoryOnlyTrajectoryInput:
    """Auditable proof that a trajectory inference batch contains history only."""

    interface_version: str
    batch: TrajectoryBatch
    sample_uids: tuple[str, ...]
    selected_timestamp_indices: tuple[tuple[int, ...], ...]
    history_timestamp_indices: tuple[tuple[int, ...], ...]
    future_timestamp_indices: tuple[tuple[int, ...], ...]
    source_root_uids: tuple[str, ...]
    source_window_sample_uids: tuple[str, ...]
    source_selected_timestamp_indices: tuple[tuple[int, ...], ...]
    excluded_future_timestamp_indices: tuple[tuple[int, ...], ...]
    selected_native_timestamp_identities: tuple[tuple[str, ...], ...]
    timestamp_axis_lengths: tuple[int, ...]
    _factory_token: object = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.interface_version != HISTORY_ONLY_TRAJECTORY_INPUT_VERSION:
            raise ContractValidationError("History-only trajectory marker version mismatch")
        if self._factory_token is not _HISTORY_ONLY_FACTORY_TOKEN:
            raise ContractValidationError(
                "History-only trajectory input must be created by the verified factory"
            )
        if self.sample_uids != self.batch.identity.sample_uids:
            raise ContractValidationError(
                "History-only trajectory marker and batch identities disagree"
            )
        count = len(self.sample_uids)
        if not (
            len(self.selected_timestamp_indices)
            == len(self.history_timestamp_indices)
            == len(self.future_timestamp_indices)
            == len(self.source_root_uids)
            == len(self.source_window_sample_uids)
            == len(self.source_selected_timestamp_indices)
            == len(self.excluded_future_timestamp_indices)
            == len(self.selected_native_timestamp_identities)
            == len(self.timestamp_axis_lengths)
            == count
        ):
            raise ContractValidationError(
                "History-only trajectory marker sample counts disagree"
            )
        if (
            self.source_root_uids != self.batch.identity.source_root_uids
            or len(set(self.sample_uids)) != count
            or len(set(self.source_window_sample_uids)) != count
        ):
            raise ContractValidationError(
                "History-only trajectory input source identities disagree"
            )
        for (
            selected,
            history,
            future,
            source_uid,
            source_selected,
            excluded_future,
            native_timestamp_identities,
            axis_length,
        ) in zip(
            self.selected_timestamp_indices,
            self.history_timestamp_indices,
            self.future_timestamp_indices,
            self.source_window_sample_uids,
            self.source_selected_timestamp_indices,
            self.excluded_future_timestamp_indices,
            self.selected_native_timestamp_identities,
            self.timestamp_axis_lengths,
            strict=True,
        ):
            if (
                not history
                or selected != history
                or future
                or axis_length != len(selected)
                or not source_uid
                or set(history) & set(excluded_future)
                or (*history, *excluded_future) != source_selected
                or len(native_timestamp_identities) != axis_length
                or any(not value for value in native_timestamp_identities)
            ):
                raise ContractValidationError(
                    "Trajectory inference input must contain explicit history only"
                )
        offsets = tuple(
            int(value)
            for value in self.batch.trajectories.timestamp_axis_offsets.detach()
            .cpu()
            .tolist()
        )
        if len(offsets) != count + 1:
            raise ContractValidationError(
                "History-only trajectory timestamp-axis offsets are malformed"
            )
        packed_identities = self.batch.trajectories.native_timestamp_identity_table
        if (
            not offsets
            or offsets[0] != 0
            or offsets[-1] != len(packed_identities)
            or offsets[-1]
            != int(self.batch.trajectories.timestamp_axis_seconds.shape[0])
            or tuple(
                offsets[index + 1] - offsets[index] for index in range(count)
            )
            != self.timestamp_axis_lengths
        ):
            raise ContractValidationError(
                "History-only trajectory timestamp-axis packing disagrees"
            )
        for index, expected_identities in enumerate(
            self.selected_native_timestamp_identities
        ):
            observed = tuple(packed_identities[offsets[index] : offsets[index + 1]])
            if observed != expected_identities:
                raise ContractValidationError(
                    "History-only trajectory native timestamp identities disagree"
                )


@dataclass(frozen=True, slots=True)
class TaskHeadConfig:
    interface_version: str = TASK_HEAD_INTERFACE_VERSION
    world_embedding_dim: int = 512
    world_semantic_dim: int = 256
    canonical_class_count: int = DEFAULT_CANONICAL_CLASS_COUNT
    unknown_class_index: int = 0
    tracking_embedding_dim: int = DEFAULT_TRACKING_EMBEDDING_DIM
    trajectory_mode_count: int = DEFAULT_TRAJECTORY_MODE_COUNT
    horizon_embedding_dim: int = 64
    hidden_dim: int = 256
    minimum_dimension_m: float = 1.0e-3
    covariance_epsilon: float = 1.0e-4

    def __post_init__(self) -> None:
        if self.interface_version != TASK_HEAD_INTERFACE_VERSION:
            raise ContractValidationError(
                f"Unsupported task-head interface {self.interface_version!r}"
            )
        positive_ints = (
            self.world_embedding_dim,
            self.world_semantic_dim,
            self.canonical_class_count,
            self.tracking_embedding_dim,
            self.trajectory_mode_count,
            self.horizon_embedding_dim,
            self.hidden_dim,
        )
        if min(positive_ints) <= 0:
            raise ContractValidationError("Task-head dimensions must be positive")
        if not 0 <= self.unknown_class_index < self.canonical_class_count:
            raise ContractValidationError("Unknown class index is outside the ontology")
        floors = (self.minimum_dimension_m, self.covariance_epsilon)
        if any(not math.isfinite(value) or value <= 0.0 for value in floors):
            raise ContractValidationError(
                "Task-head numerical floors must be finite and positive"
            )


@dataclass(frozen=True, slots=True)
class ForecastQuery:
    """Per-sample requested horizons; no dataset-independent fixed axis is assumed."""

    horizon_values: torch.Tensor
    horizon_valid: torch.Tensor
    time_basis: torch.Tensor

    def validate(self, batch_size: int) -> None:
        if self.horizon_values.ndim != 2 or self.horizon_values.shape[0] != batch_size:
            raise ContractValidationError("Forecast horizons must have shape [B,H]")
        if self.horizon_valid.shape != self.horizon_values.shape:
            raise ContractValidationError("Forecast horizon validity shape mismatch")
        if self.time_basis.shape != self.horizon_values.shape:
            raise ContractValidationError("Forecast time-basis shape mismatch")
        if self.horizon_valid.dtype is not torch.bool:
            raise ContractValidationError("Forecast horizon validity must be boolean")
        if not torch.is_floating_point(self.horizon_values):
            raise ContractValidationError("Forecast horizon values must be floating point")
        if not bool(torch.isfinite(self.horizon_values[self.horizon_valid]).all().item()):
            raise ContractValidationError("Valid forecast horizons must be finite")
        if bool((self.horizon_values[self.horizon_valid] <= 0).any().item()):
            raise ContractValidationError("Valid forecast horizons must be positive")
        observed = self.time_basis[self.horizon_valid]
        allowed = (observed == int(TemporalTargetBasisCode.PRECISE_SECONDS)) | (
            observed == int(TemporalTargetBasisCode.ORDINAL_STEPS)
        )
        if not bool(allowed.all().item()):
            raise ContractValidationError("Forecast time basis is unsupported")


@dataclass(frozen=True, slots=True)
class WorldTaskHeadOutput:
    """Current readouts with generation-safe identities for persisted exports.

    Dense indices remain valid only for this exact output.  Any consumer that
    persists a prediction must carry the stable entity/hypothesis UID or the
    validated ``(slot_index, slot_generation)`` pair.
    """

    interface_version: str
    sequence_uids: tuple[str, ...]
    ledger_frame_ids: tuple[str, ...]
    slot_generation: torch.Tensor
    slot_uid_table: tuple[tuple[str | None, ...], ...]
    hypothesis_uid_table: tuple[
        tuple[tuple[str | None, ...], ...], ...
    ]
    hypothesis_valid: torch.Tensor
    lifecycle: torch.Tensor
    objectness_logits: torch.Tensor
    center_xyz: torch.Tensor
    dimensions_lwh: torch.Tensor
    orientation_quaternion_xyzw: torch.Tensor
    semantic_logits: torch.Tensor
    semantic_embedding: torch.Tensor
    tracking_embedding: torch.Tensor
    persistence_logit: torch.Tensor
    lifecycle_logits: torch.Tensor
    trajectory_mode_logits: torch.Tensor
    trajectory_mean_xy: torch.Tensor
    trajectory_cholesky_xy: torch.Tensor
    forecast_query: ForecastQuery


@dataclass(frozen=True, slots=True)
class SupervisionMatches:
    """Prediction-to-target assignment used only by losses/evaluation."""

    sample_index: torch.Tensor
    slot_index: torch.Tensor
    hypothesis_index: torch.Tensor
    target_index: torch.Tensor
    detached_cost: torch.Tensor

    @property
    def match_count(self) -> int:
        return int(self.target_index.shape[0])


@dataclass(frozen=True, slots=True)
class PhysicalAnnotationScopeAccounting:
    """Exact latest-time world/local target selection and source provenance."""

    sample_index: int
    time_index: int
    selected_scope: str
    world_candidate_count: int
    local_candidate_count: int
    selected_source_uids: tuple[str, ...]
    discarded_source_uids: tuple[str, ...]
    selected_provenance_indices: tuple[int, ...]
    discarded_provenance_indices: tuple[int, ...]
    policy_id: str = PHYSICAL_ANNOTATION_SCOPE_POLICY_ID

    def __post_init__(self) -> None:
        if self.sample_index < 0 or self.time_index < 0:
            raise ContractValidationError(
                "Physical annotation-scope accounting index is invalid"
            )
        if self.policy_id != PHYSICAL_ANNOTATION_SCOPE_POLICY_ID:
            raise ContractValidationError(
                "Physical annotation-scope accounting policy is unknown"
            )
        if self.selected_scope not in {"world", "local", "none"}:
            raise ContractValidationError(
                "Physical annotation-scope selection is invalid"
            )
        if min(self.world_candidate_count, self.local_candidate_count) < 0:
            raise ContractValidationError(
                "Physical annotation-scope candidate count is invalid"
            )
        if len(self.selected_source_uids) != len(
            self.selected_provenance_indices
        ) or len(self.discarded_source_uids) != len(
            self.discarded_provenance_indices
        ):
            raise ContractValidationError(
                "Physical annotation-scope provenance rows do not align"
            )
        if any(not uid for uid in (*self.selected_source_uids, *self.discarded_source_uids)):
            raise ContractValidationError(
                "Physical annotation-scope source UID is empty"
            )
        if any(
            index < 0
            for index in (
                *self.selected_provenance_indices,
                *self.discarded_provenance_indices,
            )
        ):
            raise ContractValidationError(
                "Physical annotation-scope provenance index is invalid"
            )


@dataclass(frozen=True, slots=True)
class DetectionTargets:
    """Packed canonical target boxes, always separate from inference state."""

    sample_index: torch.Tensor
    boxes_center_size_quaternion: torch.Tensor
    coordinate_frame_index: torch.Tensor
    model_class_id: torch.Tensor
    track_index: torch.Tensor
    track_valid: torch.Tensor
    target_uid_table: tuple[str, ...]
    track_uid_table: tuple[str, ...]
    coordinate_frame_id_table: tuple[str, ...]
    complete_annotation_by_sample: torch.Tensor
    annotation_scope_accounting: tuple[PhysicalAnnotationScopeAccounting, ...]

    @property
    def target_count(self) -> int:
        return int(self.sample_index.shape[0])


@dataclass(frozen=True, slots=True)
class TrackingTargets:
    sample_index: torch.Tensor
    target_index: torch.Tensor
    authoritative_track_index: torch.Tensor
    persistence_target: torch.Tensor
    lifecycle_target: torch.Tensor
    track_uid_table: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SemanticTargets:
    sample_index: torch.Tensor
    position_xyz: torch.Tensor
    # Component validity has shape [N,3].  In particular, trajectory-native z
    # may be tensor-padded while remaining semantically absent.
    position_valid: torch.Tensor
    coordinate_frame_index: torch.Tensor
    model_class_id: torch.Tensor
    target_uid_table: tuple[str, ...]
    coordinate_frame_id_table: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ForecastTargets:
    """Future-only sidecar built independently from the history inference batch."""

    sample_index: torch.Tensor
    current_position_xy: torch.Tensor
    current_position_valid: torch.Tensor
    target_position_xy: torch.Tensor
    target_valid: torch.Tensor
    horizon_values: torch.Tensor
    time_basis: torch.Tensor
    authoritative_track_index: torch.Tensor
    track_valid: torch.Tensor
    coordinate_frame_index: torch.Tensor
    track_uid_table: tuple[str, ...]
    coordinate_frame_id_table: tuple[str, ...]
    # A history track remains a semantic/tracking target even when it has no
    # later native state in this future sidecar.  Such an all-invalid forecast
    # row has no source target to identify and is represented by None, never a
    # fabricated or empty-string identity.
    source_target_uids: tuple[str | None, ...]

    @property
    def target_count(self) -> int:
        return int(self.sample_index.shape[0])


@dataclass(frozen=True, slots=True)
class TaskSupervision:
    """Loss-side data and explicit sample/objective availability."""

    sample_uids: tuple[str, ...]
    root_type: BatchRootType
    native_availability: Mapping[str, torch.Tensor]
    training_mask: Mapping[str, torch.Tensor]
    detection: DetectionTargets | None = None
    semantic: SemanticTargets | None = None
    tracking: TrackingTargets | None = None
    forecasting: ForecastTargets | None = None


__all__ = [
    "TASK_HEAD_INTERFACE_VERSION",
    "DEFAULT_CANONICAL_CLASS_COUNT",
    "DEFAULT_TRAJECTORY_MODE_COUNT",
    "DEFAULT_TRACKING_EMBEDDING_DIM",
    "BatchRootType",
    "DetectionTargets",
    "ForecastQuery",
    "ForecastTargets",
    "HISTORY_ONLY_TRAJECTORY_INPUT_VERSION",
    "PHYSICAL_ANNOTATION_SCOPE_POLICY_ID",
    "HistoryOnlyTrajectoryInput",
    "HistoryOnlyTrajectoryWindow",
    "PhysicalAnnotationScopeAccounting",
    "SemanticTargets",
    "SupervisionMatches",
    "TargetAvailabilityCode",
    "TrainingMaskCode",
    "TaskHeadConfig",
    "TaskSupervision",
    "TemporalTargetBasisCode",
    "TrackingTargets",
    "WorldTaskHeadOutput",
]
