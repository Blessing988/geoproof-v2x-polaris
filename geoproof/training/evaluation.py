"""Dataset-independent evaluation records for Milestone 2D.

This module deliberately evaluates only canonical task-head outputs and
post-forward target sidecars.  It does not know dataset names, invoke official
benchmark code, or alter inference association state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import torch
import torch.nn.functional as F

from geoproof.exceptions import ContractValidationError
from geoproof.neural.functional import vector_dot
from geoproof.task_heads.types import (
    BatchRootType,
    ForecastTargets,
    SupervisionMatches,
    TargetAvailabilityCode,
    TaskSupervision,
    TemporalTargetBasisCode,
    WorldTaskHeadOutput,
)


CANONICAL_DETECTION_EXPORT_VERSION = "0.1.1"
EVALUATION_INTERFACE_VERSION = "0.1.0"


class EvaluationDisposition(StrEnum):
    """Whether a metric is scientifically computable from native targets."""

    AVAILABLE = "available"
    NATIVE_UNAVAILABLE = "native_unavailable"
    NO_AUTHORITATIVE_TARGETS = "no_authoritative_targets"
    NO_MATCHED_TARGETS = "no_matched_targets"


@dataclass(frozen=True, slots=True)
class CanonicalDetectionRecord:
    """One prediction in its unchanged canonical ledger coordinate frame."""

    sample_uid: str
    sequence_uid: str
    coordinate_frame_id: str
    slot_index: int
    slot_generation: int
    hypothesis_index: int
    world_entity_uid: str
    world_hypothesis_uid: str
    lifecycle_code: int
    objectness_probability: float
    semantic_probability: float
    joint_confidence: float
    model_class_id: int
    center_xyz: tuple[float, float, float]
    dimensions_lwh: tuple[float, float, float]
    orientation_quaternion_xyzw: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if (
            not self.sample_uid
            or not self.sequence_uid
            or not self.coordinate_frame_id
            or not self.world_entity_uid
            or not self.world_hypothesis_uid
        ):
            raise ContractValidationError("Canonical detection identity is incomplete")
        if (
            self.slot_index < 0
            or self.slot_generation < 0
            or self.hypothesis_index < 0
            or self.model_class_id < 0
        ):
            raise ContractValidationError("Canonical detection indices are invalid")
        probabilities = (
            self.objectness_probability,
            self.semantic_probability,
            self.joint_confidence,
        )
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in probabilities):
            raise ContractValidationError("Canonical detection confidence is invalid")
        geometry = (*self.center_xyz, *self.dimensions_lwh, *self.orientation_quaternion_xyzw)
        if not all(math.isfinite(value) for value in geometry):
            raise ContractValidationError("Canonical detection geometry is non-finite")
        if not all(value > 0.0 for value in self.dimensions_lwh):
            raise ContractValidationError("Canonical detection dimensions must be positive")
        quaternion_norm = math.sqrt(
            sum(value * value for value in self.orientation_quaternion_xyzw)
        )
        if not math.isclose(quaternion_norm, 1.0, abs_tol=1.0e-5, rel_tol=1.0e-5):
            raise ContractValidationError("Canonical detection quaternion is not unit length")


@dataclass(frozen=True, slots=True)
class CanonicalDetectionExport:
    interface_version: str
    records: tuple[CanonicalDetectionRecord, ...]
    sample_uids: tuple[str, ...]
    coordinate_frame_ids: tuple[str, ...]
    confidence_threshold: float

    def __post_init__(self) -> None:
        if self.interface_version != CANONICAL_DETECTION_EXPORT_VERSION:
            raise ContractValidationError("Canonical detection export version mismatch")
        if len(self.sample_uids) != len(self.coordinate_frame_ids):
            raise ContractValidationError("Detection export sample/frame tables disagree")
        if len(set(self.sample_uids)) != len(self.sample_uids):
            raise ContractValidationError("Detection export contains duplicate sample UIDs")
        if not math.isfinite(self.confidence_threshold) or not (
            0.0 <= self.confidence_threshold <= 1.0
        ):
            raise ContractValidationError("Detection export threshold is invalid")


@dataclass(frozen=True, slots=True)
class TrackingEvaluation:
    interface_version: str
    disposition: EvaluationDisposition
    reason: str
    authoritative_target_count: int
    matched_target_count: int
    unmatched_target_count: int
    lifecycle_accuracy: float | None
    positive_pair_cosine_mean: float | None
    negative_pair_cosine_mean: float | None
    nearest_neighbor_accuracy: float | None
    association_query_count: int

    @property
    def available(self) -> bool:
        return self.disposition is EvaluationDisposition.AVAILABLE

    def __post_init__(self) -> None:
        if self.interface_version != EVALUATION_INTERFACE_VERSION or not self.reason:
            raise ContractValidationError("Tracking evaluation identity is incomplete")
        counts = (
            self.authoritative_target_count,
            self.matched_target_count,
            self.unmatched_target_count,
            self.association_query_count,
        )
        if any(value < 0 for value in counts):
            raise ContractValidationError("Tracking evaluation counts are invalid")
        for value in (
            self.lifecycle_accuracy,
            self.nearest_neighbor_accuracy,
        ):
            if value is not None and (not math.isfinite(value) or not 0.0 <= value <= 1.0):
                raise ContractValidationError("Tracking accuracy is invalid")
        for value in (self.positive_pair_cosine_mean, self.negative_pair_cosine_mean):
            if value is not None and (not math.isfinite(value) or not -1.0 <= value <= 1.0):
                raise ContractValidationError("Tracking cosine statistic is invalid")


@dataclass(frozen=True, slots=True)
class PerTargetForecastEvaluation:
    sample_uid: str
    source_target_uid: str
    track_uid: str
    coordinate_frame_id: str
    time_basis: TemporalTargetBasisCode
    horizon_values: tuple[float, ...]
    min_ade: float
    min_fde: float
    best_ade_mode_index: int
    best_fde_mode_index: int

    def __post_init__(self) -> None:
        if (
            not self.sample_uid
            or not self.source_target_uid
            or not self.track_uid
            or not self.coordinate_frame_id
        ):
            raise ContractValidationError("Forecast evaluation target identity is incomplete")
        if not self.horizon_values or any(
            not math.isfinite(value) or value <= 0.0 for value in self.horizon_values
        ):
            raise ContractValidationError("Forecast evaluation horizons are invalid")
        if any(
            right <= left
            for left, right in zip(self.horizon_values, self.horizon_values[1:])
        ):
            raise ContractValidationError("Forecast horizons must be strictly increasing")
        if not all(math.isfinite(value) and value >= 0.0 for value in (self.min_ade, self.min_fde)):
            raise ContractValidationError("Forecast displacement error is invalid")
        if self.best_ade_mode_index < 0 or self.best_fde_mode_index < 0:
            raise ContractValidationError("Forecast best-mode index is invalid")


@dataclass(frozen=True, slots=True)
class ForecastEvaluation:
    interface_version: str
    disposition: EvaluationDisposition
    reason: str
    native_target_count: int
    evaluated_target_count: int
    unmatched_target_count: int
    evaluated_horizon_count: int
    mean_min_ade: float | None
    mean_min_fde: float | None
    per_target: tuple[PerTargetForecastEvaluation, ...]

    @property
    def available(self) -> bool:
        return self.disposition is EvaluationDisposition.AVAILABLE

    def __post_init__(self) -> None:
        if self.interface_version != EVALUATION_INTERFACE_VERSION or not self.reason:
            raise ContractValidationError("Forecast evaluation identity is incomplete")
        counts = (
            self.native_target_count,
            self.evaluated_target_count,
            self.unmatched_target_count,
            self.evaluated_horizon_count,
        )
        if any(value < 0 for value in counts):
            raise ContractValidationError("Forecast evaluation counts are invalid")
        if self.evaluated_target_count != len(self.per_target):
            raise ContractValidationError("Forecast target accounting disagrees")
        for value in (self.mean_min_ade, self.mean_min_fde):
            if value is not None and (not math.isfinite(value) or value < 0.0):
                raise ContractValidationError("Forecast aggregate metric is invalid")


def export_canonical_detections(
    output: WorldTaskHeadOutput,
    *,
    sample_uids: tuple[str, ...],
    coordinate_frame_ids: tuple[str, ...] | None = None,
    confidence_threshold: float = 0.0,
) -> CanonicalDetectionExport:
    """Export valid ledger-frame hypotheses without native conversions or NMS.

    ``coordinate_frame_ids`` is retained only as a caller-side assertion for
    compatibility.  The authoritative frame strings come from the world state
    carried through ``WorldTaskHeadOutput`` and a mismatch fails closed.
    """

    valid = output.hypothesis_valid
    if valid.ndim != 3 or valid.dtype is not torch.bool:
        raise ContractValidationError("Detection export requires a boolean [B,M,K] mask")
    batch_size = valid.shape[0]
    if (
        len(sample_uids) != batch_size
        or len(output.sequence_uids) != batch_size
        or len(output.ledger_frame_ids) != batch_size
    ):
        raise ContractValidationError("Detection export batch identity is inconsistent")
    if (
        output.slot_generation.shape != valid.shape[:2]
        or output.slot_generation.dtype is not torch.int64
        or len(output.slot_uid_table) != batch_size
        or len(output.hypothesis_uid_table) != batch_size
    ):
        raise ContractValidationError(
            "Detection export generation-safe identity tables are inconsistent"
        )
    authoritative_frame_ids = output.ledger_frame_ids
    if coordinate_frame_ids is not None and coordinate_frame_ids != authoritative_frame_ids:
        raise ContractValidationError(
            "Detection export caller frames disagree with authoritative ledger frames"
        )
    if len(set(sample_uids)) != batch_size or any(
        not value for value in authoritative_frame_ids
    ):
        raise ContractValidationError("Detection export sample/frame identity is invalid")
    if not math.isfinite(confidence_threshold) or not 0.0 <= confidence_threshold <= 1.0:
        raise ContractValidationError("Detection confidence threshold is invalid")

    expected_prefix = valid.shape
    tensors = (
        (output.lifecycle, expected_prefix, "lifecycle"),
        (output.objectness_logits, expected_prefix, "objectness"),
        (output.center_xyz, (*expected_prefix, 3), "center"),
        (output.dimensions_lwh, (*expected_prefix, 3), "dimensions"),
        (output.orientation_quaternion_xyzw, (*expected_prefix, 4), "orientation"),
    )
    for values, expected, label in tensors:
        if values.shape != expected:
            raise ContractValidationError(f"Detection export {label} shape mismatch")
    if output.semantic_logits.ndim != 4 or output.semantic_logits.shape[:3] != expected_prefix:
        raise ContractValidationError("Detection export semantic-logit shape mismatch")

    objectness = torch.sigmoid(output.objectness_logits.detach().to(torch.float32))
    semantic = torch.softmax(output.semantic_logits.detach().to(torch.float32), dim=-1)
    semantic_probability, model_class_id = semantic.max(dim=-1)
    records: list[CanonicalDetectionRecord] = []
    for sample, slot, hypothesis in torch.nonzero(valid, as_tuple=False).tolist():
        try:
            entity_uid = output.slot_uid_table[sample][slot]
            hypothesis_uid = output.hypothesis_uid_table[sample][slot][hypothesis]
        except (IndexError, TypeError) as error:
            raise ContractValidationError(
                "Detection export generation-safe identity route is malformed"
            ) from error
        if not isinstance(entity_uid, str) or not entity_uid or not isinstance(
            hypothesis_uid, str
        ) or not hypothesis_uid:
            raise ContractValidationError(
                "Detection export cannot persist a bare recycled slot reference"
            )
        score = float(objectness[sample, slot, hypothesis].item())
        if not math.isfinite(score):
            raise ContractValidationError("Detection objectness is non-finite")
        if score < confidence_threshold:
            continue
        class_probability = float(semantic_probability[sample, slot, hypothesis].item())
        center = tuple(
            float(value)
            for value in output.center_xyz[sample, slot, hypothesis].detach().cpu().tolist()
        )
        dimensions = tuple(
            float(value)
            for value in output.dimensions_lwh[sample, slot, hypothesis]
            .detach()
            .cpu()
            .tolist()
        )
        quaternion = tuple(
            float(value)
            for value in output.orientation_quaternion_xyzw[sample, slot, hypothesis]
            .detach()
            .cpu()
            .tolist()
        )
        records.append(
            CanonicalDetectionRecord(
                sample_uid=sample_uids[sample],
                sequence_uid=output.sequence_uids[sample],
                coordinate_frame_id=authoritative_frame_ids[sample],
                slot_index=int(slot),
                slot_generation=int(output.slot_generation[sample, slot].item()),
                hypothesis_index=int(hypothesis),
                world_entity_uid=entity_uid,
                world_hypothesis_uid=hypothesis_uid,
                lifecycle_code=int(output.lifecycle[sample, slot, hypothesis].item()),
                objectness_probability=score,
                semantic_probability=class_probability,
                joint_confidence=score * class_probability,
                model_class_id=int(model_class_id[sample, slot, hypothesis].item()),
                center_xyz=center,  # type: ignore[arg-type]
                dimensions_lwh=dimensions,  # type: ignore[arg-type]
                orientation_quaternion_xyzw=quaternion,  # type: ignore[arg-type]
            )
        )
    return CanonicalDetectionExport(
        interface_version=CANONICAL_DETECTION_EXPORT_VERSION,
        records=tuple(records),
        sample_uids=sample_uids,
        coordinate_frame_ids=authoritative_frame_ids,
        confidence_threshold=float(confidence_threshold),
    )


def _availability_mask(
    supervision: TaskSupervision, objective_id: str
) -> torch.Tensor | None:
    values = supervision.native_availability.get(objective_id)
    if values is None:
        return None
    if values.shape != (len(supervision.sample_uids),):
        raise ContractValidationError("Evaluation availability shape mismatch")
    allowed = torch.tensor(
        [int(value) for value in TargetAvailabilityCode],
        dtype=torch.int64,
        device=values.device,
    )
    legal = (values.to(torch.int64).unsqueeze(-1) == allowed).any(dim=-1)
    if not bool(legal.all().item()):
        raise ContractValidationError("Evaluation availability code is invalid")
    return values == int(TargetAvailabilityCode.VALID)


def _unavailable_tracking(
    disposition: EvaluationDisposition,
    reason: str,
    *,
    authoritative_target_count: int = 0,
    unmatched_target_count: int = 0,
) -> TrackingEvaluation:
    return TrackingEvaluation(
        interface_version=EVALUATION_INTERFACE_VERSION,
        disposition=disposition,
        reason=reason,
        authoritative_target_count=authoritative_target_count,
        matched_target_count=0,
        unmatched_target_count=unmatched_target_count,
        lifecycle_accuracy=None,
        positive_pair_cosine_mean=None,
        negative_pair_cosine_mean=None,
        nearest_neighbor_accuracy=None,
        association_query_count=0,
    )


def evaluate_authoritative_tracking(
    output: WorldTaskHeadOutput,
    supervision: TaskSupervision,
    matches: SupervisionMatches | None,
    *,
    availability_objective_id: str = "tracking_persistence",
) -> TrackingEvaluation:
    """Evaluate only matched native authoritative tracks inside current states.

    A missing availability declaration, sidecar, authoritative row, or match is
    returned as an explicit unavailable result.  It is never interpreted as a
    negative track or as permission to create pseudo-identities.  The M2C batch
    invariant permits one current state per sequence, so pair metrics are
    within-state relations and never synthetic cross-time comparisons.
    """

    if len(set(output.sequence_uids)) != len(output.sequence_uids):
        raise ContractValidationError(
            "Tracking evaluation requires one current state per sequence"
        )

    eligible = _availability_mask(supervision, availability_objective_id)
    if eligible is None or not bool(eligible.any().item()):
        return _unavailable_tracking(
            EvaluationDisposition.NATIVE_UNAVAILABLE,
            "no sample declares native authoritative tracking supervision",
        )
    targets = supervision.tracking
    if targets is None or targets.target_index.numel() == 0:
        return _unavailable_tracking(
            EvaluationDisposition.NO_AUTHORITATIVE_TARGETS,
            "native tracking is declared but no authoritative target rows are present",
        )
    row_count = int(targets.target_index.shape[0])
    shapes = (
        targets.sample_index.shape,
        targets.authoritative_track_index.shape,
        targets.lifecycle_target.shape,
        targets.persistence_target.shape,
    )
    if any(shape != (row_count,) for shape in shapes):
        raise ContractValidationError("Authoritative tracking target shapes disagree")
    if output.hypothesis_valid.shape[0] != len(supervision.sample_uids):
        raise ContractValidationError("Tracking output/supervision batch mismatch")

    if supervision.root_type is BatchRootType.COOPERATIVE_PHYSICAL:
        detection = supervision.detection
        if detection is None:
            raise ContractValidationError(
                "Physical tracking evaluation requires detection identity rows"
            )
        if tuple(targets.track_uid_table) != tuple(detection.track_uid_table):
            raise ContractValidationError(
                "Physical tracking and detection identity tables disagree"
            )
        selected_target = targets.target_index.to(detection.track_valid.device)
        if not bool(
            (
                (selected_target >= 0)
                & (selected_target < detection.target_count)
            ).all().item()
        ):
            raise ContractValidationError(
                "Physical tracking target mapping is out of detection range"
            )
        if not bool(detection.track_valid[selected_target].all().item()):
            raise ContractValidationError(
                "Physical tracking target maps an identity-unavailable detection row"
            )
        if not torch.equal(
            detection.track_index[selected_target],
            targets.authoritative_track_index.to(detection.track_index.device),
        ):
            raise ContractValidationError(
                "Physical tracking identity disagrees with its detection row"
            )

    eligible_cpu = eligible.detach().cpu()
    authoritative_rows: dict[int, int] = {}
    for row in range(row_count):
        sample = int(targets.sample_index[row].item())
        if not 0 <= sample < len(supervision.sample_uids):
            raise ContractValidationError("Tracking target sample index is invalid")
        track = int(targets.authoritative_track_index[row].item())
        if not 0 <= track < len(targets.track_uid_table):
            raise ContractValidationError("Authoritative track index is invalid")
        target = int(targets.target_index[row].item())
        if target < 0 or target in authoritative_rows:
            raise ContractValidationError("Tracking target mapping is invalid or duplicated")
        if bool(eligible_cpu[sample].item()):
            authoritative_rows[target] = row
    authoritative_count = len(authoritative_rows)
    if authoritative_count == 0:
        return _unavailable_tracking(
            EvaluationDisposition.NO_AUTHORITATIVE_TARGETS,
            "eligible samples contain no authoritative target rows",
        )
    if matches is None or matches.match_count == 0:
        return _unavailable_tracking(
            EvaluationDisposition.NO_MATCHED_TARGETS,
            "authoritative targets are present but no post-forward matches are available",
            authoritative_target_count=authoritative_count,
            unmatched_target_count=authoritative_count,
        )

    selected: list[tuple[torch.Tensor, int, int, str]] = []
    lifecycle_correct = 0
    seen_targets: set[int] = set()
    for match_row in range(matches.match_count):
        target_index = int(matches.target_index[match_row].item())
        tracking_row = authoritative_rows.get(target_index)
        if tracking_row is None:
            continue
        if target_index in seen_targets:
            raise ContractValidationError("An authoritative target was matched more than once")
        seen_targets.add(target_index)
        sample = int(matches.sample_index[match_row].item())
        if sample != int(targets.sample_index[tracking_row].item()):
            raise ContractValidationError("Tracking match crosses supervision samples")
        slot = int(matches.slot_index[match_row].item())
        hypothesis = int(matches.hypothesis_index[match_row].item())
        if not (
            0 <= sample < output.hypothesis_valid.shape[0]
            and 0 <= slot < output.hypothesis_valid.shape[1]
            and 0 <= hypothesis < output.hypothesis_valid.shape[2]
            and bool(output.hypothesis_valid[sample, slot, hypothesis].item())
        ):
            raise ContractValidationError("Tracking match selects an invalid hypothesis")
        embedding = output.tracking_embedding[sample, slot, hypothesis].to(torch.float32)
        if embedding.ndim != 1 or not bool(torch.isfinite(embedding).all().item()):
            raise ContractValidationError("Tracking embedding is invalid")
        track = int(targets.authoritative_track_index[tracking_row].item())
        selected.append(
            (
                F.normalize(embedding, dim=0),
                track,
                tracking_row,
                output.sequence_uids[sample],
            )
        )
        predicted_lifecycle = int(
            torch.argmax(output.lifecycle_logits[sample, slot, hypothesis]).item()
        ) + 1
        expected_lifecycle = int(targets.lifecycle_target[tracking_row].item())
        lifecycle_correct += int(predicted_lifecycle == expected_lifecycle)
    if not selected:
        return _unavailable_tracking(
            EvaluationDisposition.NO_MATCHED_TARGETS,
            "no match selects an eligible authoritative target",
            authoritative_target_count=authoritative_count,
            unmatched_target_count=authoritative_count,
        )

    positive: list[float] = []
    negative: list[float] = []
    nearest_correct = 0
    association_queries = 0
    for left_index, (left, left_track, _, left_sequence) in enumerate(selected):
        candidate_scores: list[tuple[float, int]] = []
        has_positive = False
        for right_index, (right, right_track, _, right_sequence) in enumerate(selected):
            if right_index == left_index or right_sequence != left_sequence:
                continue
            cosine = float(vector_dot(left, right).clamp(-1.0, 1.0).item())
            candidate_scores.append((cosine, right_track))
            if right_track == left_track:
                has_positive = True
                if right_index > left_index:
                    positive.append(cosine)
            elif right_index > left_index:
                negative.append(cosine)
        if has_positive and candidate_scores:
            association_queries += 1
            nearest_track = max(candidate_scores, key=lambda item: item[0])[1]
            nearest_correct += int(nearest_track == left_track)

    matched_count = len(selected)
    return TrackingEvaluation(
        interface_version=EVALUATION_INTERFACE_VERSION,
        disposition=EvaluationDisposition.AVAILABLE,
        reason=(
            "metrics use only within-state matched native authoritative track "
            "identities"
        ),
        authoritative_target_count=authoritative_count,
        matched_target_count=matched_count,
        unmatched_target_count=authoritative_count - matched_count,
        lifecycle_accuracy=lifecycle_correct / matched_count,
        positive_pair_cosine_mean=(sum(positive) / len(positive) if positive else None),
        negative_pair_cosine_mean=(sum(negative) / len(negative) if negative else None),
        nearest_neighbor_accuracy=(
            nearest_correct / association_queries if association_queries else None
        ),
        association_query_count=association_queries,
    )


def _unavailable_forecast(
    disposition: EvaluationDisposition,
    reason: str,
    *,
    native_target_count: int = 0,
    unmatched_target_count: int = 0,
) -> ForecastEvaluation:
    return ForecastEvaluation(
        interface_version=EVALUATION_INTERFACE_VERSION,
        disposition=disposition,
        reason=reason,
        native_target_count=native_target_count,
        evaluated_target_count=0,
        unmatched_target_count=unmatched_target_count,
        evaluated_horizon_count=0,
        mean_min_ade=None,
        mean_min_fde=None,
        per_target=(),
    )


def _forecast_query_index(
    output: WorldTaskHeadOutput,
    *,
    sample_index: int,
    horizon_value: float,
    time_basis: int,
) -> int | None:
    query = output.forecast_query
    if not 0 <= sample_index < query.horizon_values.shape[0]:
        raise ContractValidationError("Forecast target sample index is invalid")
    basis_match = query.time_basis[sample_index].to(torch.int64) == time_basis
    value = query.horizon_values[sample_index].to(torch.float64)
    tolerance = 1.0e-7 if time_basis == int(TemporalTargetBasisCode.PRECISE_SECONDS) else 0.0
    value_match = torch.isclose(
        value,
        torch.tensor(horizon_value, dtype=torch.float64, device=value.device),
        atol=tolerance,
        rtol=tolerance,
    )
    indices = torch.nonzero(
        query.horizon_valid[sample_index] & basis_match & value_match,
        as_tuple=False,
    ).flatten()
    if indices.numel() == 0:
        return None
    if indices.numel() != 1:
        raise ContractValidationError(
            "A native forecast horizon maps to more than one query horizon"
        )
    return int(indices[0].item())


def _validate_forecast_targets(targets: ForecastTargets, batch_size: int) -> None:
    count = targets.target_count
    if targets.sample_index.shape != (count,):
        raise ContractValidationError("Forecast sample-index shape mismatch")
    if targets.target_position_xy.ndim != 3 or targets.target_position_xy.shape[-1] != 2:
        raise ContractValidationError("Forecast target positions must have shape [N,H,2]")
    if targets.target_position_xy.shape[0] != count:
        raise ContractValidationError("Forecast target count mismatch")
    expected = targets.target_position_xy.shape[:2]
    if (
        targets.target_valid.shape != expected
        or targets.horizon_values.shape != expected
        or targets.time_basis.shape != expected
    ):
        raise ContractValidationError("Forecast horizon metadata shapes disagree")
    if targets.track_valid.shape != (count,) or targets.authoritative_track_index.shape != (count,):
        raise ContractValidationError("Forecast track metadata shapes disagree")
    if (
        targets.coordinate_frame_index.shape != (count,)
        or targets.coordinate_frame_index.dtype is not torch.int64
    ):
        raise ContractValidationError("Forecast coordinate-frame metadata is invalid")
    if len(targets.source_target_uids) != count:
        raise ContractValidationError("Forecast target UID table length mismatch")
    if any(
        not isinstance(value, str) or not value
        for value in targets.coordinate_frame_id_table
    ):
        raise ContractValidationError("Forecast coordinate-frame table is invalid")
    expected_frame_table = tuple(sorted(set(targets.coordinate_frame_id_table)))
    if (
        targets.coordinate_frame_id_table != expected_frame_table
        or any(not value for value in targets.coordinate_frame_id_table)
    ):
        raise ContractValidationError("Forecast coordinate-frame table is invalid")
    if count and not bool(
        (
            (targets.coordinate_frame_index >= 0)
            & (targets.coordinate_frame_index < len(targets.coordinate_frame_id_table))
        )
        .all()
        .item()
    ):
        raise ContractValidationError("Forecast coordinate-frame index is invalid")
    for row in range(count):
        sample = int(targets.sample_index[row].item())
        if not 0 <= sample < batch_size:
            raise ContractValidationError("Forecast target sample index is invalid")
        has_native_future = bool(targets.target_valid[row].any().item())
        source_target_uid = targets.source_target_uids[row]
        if not (
            (
                isinstance(source_target_uid, str)
                and bool(source_target_uid)
                and has_native_future
            )
            or (source_target_uid is None and not has_native_future)
        ):
            raise ContractValidationError(
                "Forecast source target UID presence disagrees with native horizons"
            )
    valid = targets.target_valid
    if valid.dtype is not torch.bool:
        raise ContractValidationError("Forecast target-valid mask must be boolean")
    if bool(valid.any().item()):
        if not bool(torch.isfinite(targets.target_position_xy[valid]).all().item()):
            raise ContractValidationError("Valid forecast target positions are non-finite")
        if not bool(torch.isfinite(targets.horizon_values[valid]).all().item()):
            raise ContractValidationError("Valid forecast horizons are non-finite")
        if not bool((targets.horizon_values[valid] > 0.0).all().item()):
            raise ContractValidationError("Valid forecast horizons must be positive")


def evaluate_forecasting(
    output: WorldTaskHeadOutput,
    supervision: TaskSupervision,
    matches: SupervisionMatches | None,
    *,
    availability_objective_id: str = "trajectory_forecasting",
) -> ForecastEvaluation:
    """Compute per-target oracle minADE/minFDE on native valid horizons.

    Each target retains its own horizon count and time basis.  No global fixed
    horizon, resampling interval, or inferred future timestamp is introduced.
    """

    eligible = _availability_mask(supervision, availability_objective_id)
    if eligible is None or not bool(eligible.any().item()):
        return _unavailable_forecast(
            EvaluationDisposition.NATIVE_UNAVAILABLE,
            "no sample declares native trajectory-forecast supervision",
        )
    targets = supervision.forecasting
    if targets is None or targets.target_count == 0:
        return _unavailable_forecast(
            EvaluationDisposition.NO_AUTHORITATIVE_TARGETS,
            "forecasting is declared but no native future target rows are present",
        )
    batch_size = len(supervision.sample_uids)
    if output.hypothesis_valid.shape[0] != batch_size:
        raise ContractValidationError("Forecast output/supervision batch mismatch")
    _validate_forecast_targets(targets, batch_size)
    eligible_cpu = eligible.detach().cpu()
    native_rows = [
        row
        for row in range(targets.target_count)
        if bool(eligible_cpu[int(targets.sample_index[row].item())].item())
        and bool(targets.track_valid[row].item())
        and bool(targets.target_valid[row].any().item())
    ]
    native_count = len(native_rows)
    if native_count == 0:
        return _unavailable_forecast(
            EvaluationDisposition.NO_AUTHORITATIVE_TARGETS,
            "eligible samples contain no track-valid future target with a native horizon",
        )
    if matches is None or matches.match_count == 0:
        return _unavailable_forecast(
            EvaluationDisposition.NO_MATCHED_TARGETS,
            "native forecast targets are present but no post-forward matches are available",
            native_target_count=native_count,
            unmatched_target_count=native_count,
        )

    matches_by_target: dict[int, int] = {}
    native_set = set(native_rows)
    for row in range(matches.match_count):
        target = int(matches.target_index[row].item())
        if target not in native_set:
            continue
        if target in matches_by_target:
            raise ContractValidationError("A forecast target was matched more than once")
        matches_by_target[target] = row

    per_target: list[PerTargetForecastEvaluation] = []
    horizon_total = 0
    for target_index in native_rows:
        match_row = matches_by_target.get(target_index)
        if match_row is None:
            continue
        sample = int(targets.sample_index[target_index].item())
        if int(matches.sample_index[match_row].item()) != sample:
            raise ContractValidationError("Forecast match crosses supervision samples")
        slot = int(matches.slot_index[match_row].item())
        hypothesis = int(matches.hypothesis_index[match_row].item())
        if not (
            0 <= slot < output.hypothesis_valid.shape[1]
            and 0 <= hypothesis < output.hypothesis_valid.shape[2]
            and bool(output.hypothesis_valid[sample, slot, hypothesis].item())
        ):
            raise ContractValidationError("Forecast match selects an invalid hypothesis")

        native_horizon_indices = torch.nonzero(
            targets.target_valid[target_index], as_tuple=False
        ).flatten().tolist()
        basis_values = {
            int(targets.time_basis[target_index, index].item())
            for index in native_horizon_indices
        }
        if len(basis_values) != 1:
            raise ContractValidationError(
                "One forecast target cannot mix incomparable native time bases"
            )
        basis_value = next(iter(basis_values))
        try:
            basis = TemporalTargetBasisCode(basis_value)
        except ValueError as error:
            raise ContractValidationError("Forecast target time basis is unsupported") from error
        horizons = tuple(
            float(targets.horizon_values[target_index, index].item())
            for index in native_horizon_indices
        )
        if any(right <= left for left, right in zip(horizons, horizons[1:])):
            raise ContractValidationError(
                "Native valid forecast horizons must be strictly increasing per target"
            )
        query_indices = [
            _forecast_query_index(
                output,
                sample_index=sample,
                horizon_value=horizon,
                time_basis=basis_value,
            )
            for horizon in horizons
        ]
        if any(index is None for index in query_indices):
            # A sparse track can be stale relative to the sample anchor.  Its
            # target-relative native horizon is then outside the target-free
            # per-sample query schedule.  Preserve it in native/unmatched
            # accounting instead of widening the inference query from future
            # target rows.
            continue
        resolved_query_indices = [int(index) for index in query_indices]
        prediction = output.trajectory_mean_xy[
            sample, slot, hypothesis, :, resolved_query_indices, :
        ].to(torch.float32)
        target_xy = targets.target_position_xy[
            target_index, native_horizon_indices, :
        ].to(device=prediction.device, dtype=torch.float32)
        if prediction.ndim != 3 or prediction.shape[1:] != target_xy.shape:
            raise ContractValidationError("Forecast prediction/target shapes disagree")
        if not bool(torch.isfinite(prediction).all().item()):
            raise ContractValidationError("Forecast prediction contains NaN/Inf")
        displacement = torch.linalg.vector_norm(
            prediction - target_xy.unsqueeze(0), dim=-1
        )
        ade_by_mode = displacement.mean(dim=-1)
        fde_by_mode = displacement[:, -1]
        min_ade, best_ade = torch.min(ade_by_mode, dim=0)
        min_fde, best_fde = torch.min(fde_by_mode, dim=0)
        track_index = int(targets.authoritative_track_index[target_index].item())
        if not 0 <= track_index < len(targets.track_uid_table):
            raise ContractValidationError("Forecast authoritative track index is invalid")
        frame_index = int(targets.coordinate_frame_index[target_index].item())
        coordinate_frame_id = targets.coordinate_frame_id_table[frame_index]
        source_target_uid = targets.source_target_uids[target_index]
        if not isinstance(source_target_uid, str) or not source_target_uid:
            raise ContractValidationError(
                "Evaluated forecast target lacks an authoritative source UID"
            )
        per_target.append(
            PerTargetForecastEvaluation(
                sample_uid=supervision.sample_uids[sample],
                source_target_uid=source_target_uid,
                track_uid=targets.track_uid_table[track_index],
                coordinate_frame_id=coordinate_frame_id,
                time_basis=basis,
                horizon_values=horizons,
                min_ade=float(min_ade.item()),
                min_fde=float(min_fde.item()),
                best_ade_mode_index=int(best_ade.item()),
                best_fde_mode_index=int(best_fde.item()),
            )
        )
        horizon_total += len(horizons)

    if not per_target:
        return _unavailable_forecast(
            EvaluationDisposition.NO_MATCHED_TARGETS,
            "no post-forward match selects an eligible native forecast target",
            native_target_count=native_count,
            unmatched_target_count=native_count,
        )
    return ForecastEvaluation(
        interface_version=EVALUATION_INTERFACE_VERSION,
        disposition=EvaluationDisposition.AVAILABLE,
        reason=(
            "metrics preserve each target's exact coordinate frame, native valid "
            "horizons, and time basis; horizons outside the target-free query "
            "schedule remain explicit unmatched native targets"
        ),
        native_target_count=native_count,
        evaluated_target_count=len(per_target),
        unmatched_target_count=native_count - len(per_target),
        evaluated_horizon_count=horizon_total,
        mean_min_ade=sum(item.min_ade for item in per_target) / len(per_target),
        mean_min_fde=sum(item.min_fde for item in per_target) / len(per_target),
        per_target=tuple(per_target),
    )


__all__ = [
    "CANONICAL_DETECTION_EXPORT_VERSION",
    "EVALUATION_INTERFACE_VERSION",
    "CanonicalDetectionExport",
    "CanonicalDetectionRecord",
    "EvaluationDisposition",
    "ForecastEvaluation",
    "PerTargetForecastEvaluation",
    "TrackingEvaluation",
    "evaluate_authoritative_tracking",
    "evaluate_forecasting",
    "export_canonical_detections",
]
