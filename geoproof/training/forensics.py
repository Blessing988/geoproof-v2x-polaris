"""Detached, target-side diagnostics for bounded M2F-A learning forensics.

The helpers in this module observe an already constructed training graph.  They
never select samples, alter matching, change a loss, or retain a live autograd
tensor.  This makes the resulting JSON suitable for diagnosing scale and
assignment pathologies without changing the experiment being measured.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math

import torch
import torch.nn.functional as F

from geoproof.exceptions import ContractValidationError
from geoproof.task_heads.matching import (
    MAXIMUM_SUPERVISION_CENTER_DISTANCE_M,
    SUPERVISION_MATCHING_POLICY_ID,
)
from geoproof.task_heads.types import (
    SupervisionMatches,
    TargetAvailabilityCode,
    TrainingMaskCode,
)
from geoproof.training.types import ObjectiveContext, ObjectiveResult
from geoproof.world_ledger.types import TypedWorldGeometry, WorldGeometryKindCode


M2FA_TRAINING_FORENSICS_POLICY_ID = "geoproof-m2fa-training-forensics-v2"
M2FA_FORENSIC_WORST_MATCH_LIMIT = 16


def _finite_float(value: torch.Tensor, *, label: str) -> float:
    result = float(value.detach().to(dtype=torch.float32, device="cpu").item())
    if not math.isfinite(result):
        raise ContractValidationError(f"M2F-A forensic {label} is non-finite")
    return 0.0 if result == 0.0 else result


def _distribution(
    values: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
) -> Mapping[str, object]:
    detached = values.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
    if valid is not None:
        detached_valid = valid.detach().to(dtype=torch.bool, device="cpu").reshape(-1)
        if detached_valid.shape != detached.shape:
            raise ContractValidationError(
                "M2F-A forensic value and validity shapes differ"
            )
        detached = detached[detached_valid]
    selected_count = int(detached.numel())
    finite = torch.isfinite(detached)
    finite_values = detached[finite]
    finite_count = int(finite_values.numel())
    base: dict[str, object] = {
        "selected_count": selected_count,
        "finite_count": finite_count,
        "nonfinite_count": selected_count - finite_count,
    }
    if finite_count == 0:
        return {
            **base,
            "minimum": None,
            "maximum": None,
            "mean": None,
            "mean_absolute": None,
            "maximum_absolute": None,
            "p50": None,
            "p90": None,
            "p99": None,
        }
    absolute = finite_values.abs()
    quantiles = torch.quantile(
        finite_values,
        torch.tensor((0.50, 0.90, 0.99), dtype=torch.float32),
    )
    return {
        **base,
        "minimum": _finite_float(finite_values.min(), label="minimum"),
        "maximum": _finite_float(finite_values.max(), label="maximum"),
        "mean": _finite_float(finite_values.mean(), label="mean"),
        "mean_absolute": _finite_float(absolute.mean(), label="mean absolute"),
        "maximum_absolute": _finite_float(
            absolute.max(), label="maximum absolute"
        ),
        "p50": _finite_float(quantiles[0], label="p50"),
        "p90": _finite_float(quantiles[1], label="p90"),
        "p99": _finite_float(quantiles[2], label="p99"),
    }


def _coordinate_distribution(
    values: torch.Tensor,
    *,
    valid: torch.Tensor,
) -> Mapping[str, object]:
    if values.shape != valid.shape or values.shape[-1] != 3:
        raise ContractValidationError(
            "M2F-A forensic coordinate value and validity shapes differ"
        )
    return {
        "all_components": _distribution(values, valid=valid),
        "x": _distribution(values[..., 0], valid=valid[..., 0]),
        "y": _distribution(values[..., 1], valid=valid[..., 1]),
        "z": _distribution(values[..., 2], valid=valid[..., 2]),
        "fully_valid_row_count": int(valid.all(dim=-1).sum().item()),
        "partially_valid_row_count": int(valid.any(dim=-1).sum().item()),
    }


def _geometry_summary(
    geometry: TypedWorldGeometry,
    *,
    row_valid: torch.Tensor | None = None,
) -> Mapping[str, object]:
    parameters = geometry.parameters[..., :3]
    valid = geometry.parameter_valid[..., :3]
    kinds = geometry.kind
    if parameters.shape != valid.shape or parameters.shape[:-1] != kinds.shape:
        raise ContractValidationError("M2F-A forensic typed geometry shape differs")
    if row_valid is not None:
        if row_valid.shape != kinds.shape:
            raise ContractValidationError(
                "M2F-A forensic geometry row validity shape differs"
            )
        valid = valid & row_valid.unsqueeze(-1)
    flattened_values = parameters.reshape(-1, 3)
    flattened_valid = valid.reshape(-1, 3)
    flattened_kinds = kinds.reshape(-1)
    by_kind: dict[str, object] = {}
    for kind in WorldGeometryKindCode:
        selected = flattened_kinds == int(kind)
        selected_valid = flattened_valid & selected.unsqueeze(-1)
        if bool(selected_valid.any().item()):
            by_kind[kind.name.lower()] = {
                "kind_code": int(kind),
                "row_count": int(selected.sum().item()),
                "coordinates": _coordinate_distribution(
                    flattened_values,
                    valid=selected_valid,
                ),
            }
    return {
        "row_count": int(kinds.numel()),
        "coordinates": _coordinate_distribution(parameters, valid=valid),
        "by_kind": by_kind,
    }


def _aligned_role_summary(values: Sequence[object]) -> list[Mapping[str, object]]:
    rows: list[Mapping[str, object]] = []
    for sample, value in enumerate(values):
        if value is None:
            rows.append({"sample_index": sample, "present": False})
            continue
        geometry = getattr(value, "ledger_geometry", None)
        evidence_count = getattr(value, "evidence_count", None)
        if not isinstance(geometry, TypedWorldGeometry) or not isinstance(
            evidence_count, int
        ):
            raise ContractValidationError(
                "M2F-A forensic aligned evidence is malformed"
            )
        rows.append(
            {
                "sample_index": sample,
                "present": True,
                "evidence_count": evidence_count,
                "ledger_geometry": _geometry_summary(geometry),
            }
        )
    return rows


def _world_summaries(context: ObjectiveContext) -> list[Mapping[str, object]]:
    rows: list[Mapping[str, object]] = []
    for sample, state in enumerate(context.full_view.world.states):
        valid = state.hypothesis_valid
        parameters = state.model_uncertainty_parameters[..., :6]
        parameter_valid = state.model_uncertainty_parameter_valid[..., :6]
        diagonal_indices = torch.tensor(
            (0, 2, 5), dtype=torch.int64, device=parameters.device
        )
        diagonal = parameters.index_select(-1, diagonal_indices)
        diagonal_valid = parameter_valid.index_select(-1, diagonal_indices)
        diagonal_valid = diagonal_valid & valid.unsqueeze(-1)
        covariance_diagonal = state.model_covariance.diagonal(dim1=-2, dim2=-1)
        covariance_valid = state.model_covariance_valid.unsqueeze(-1) & valid.unsqueeze(
            -1
        )
        rows.append(
            {
                "sample_index": sample,
                "sample_uid": context.supervision.sample_uids[sample],
                "sequence_uid": state.sequence_uid,
                "ledger_frame_id": state.ledger_frame_id,
                "valid_slot_count": int(state.slot_valid.sum().item()),
                "valid_hypothesis_count": int(valid.sum().item()),
                "geometry": _geometry_summary(state.geometry, row_valid=valid),
                "model_uncertainty_cholesky_diagonal": _distribution(
                    diagonal,
                    valid=diagonal_valid,
                ),
                "model_covariance_diagonal": _distribution(
                    covariance_diagonal,
                    valid=covariance_valid.expand_as(covariance_diagonal),
                ),
            }
        )
    return rows


def _prediction_summary(context: ObjectiveContext) -> Mapping[str, object]:
    valid = context.predictions.hypothesis_valid
    coordinate_valid = valid.unsqueeze(-1).expand_as(context.predictions.center_xyz)
    return {
        "valid_hypothesis_count": int(valid.sum().item()),
        "center_xyz": _coordinate_distribution(
            context.predictions.center_xyz,
            valid=coordinate_valid,
        ),
        "dimensions_lwh": _coordinate_distribution(
            context.predictions.dimensions_lwh,
            valid=coordinate_valid,
        ),
    }


def _target_summary(context: ObjectiveContext) -> Mapping[str, object]:
    detection = context.supervision.detection
    semantic = context.supervision.semantic
    result: dict[str, object] = {
        "detection": None,
        "semantic": None,
    }
    if detection is not None:
        boxes = detection.boxes_center_size_quaternion
        valid = torch.ones_like(boxes[:, :3], dtype=torch.bool)
        result["detection"] = {
            "target_count": detection.target_count,
            "center_xyz": _coordinate_distribution(boxes[:, :3], valid=valid),
            "dimensions_lwh": _coordinate_distribution(boxes[:, 3:6], valid=valid),
            "complete_annotation_sample_count": int(
                detection.complete_annotation_by_sample.sum().item()
            ),
        }
    if semantic is not None:
        result["semantic"] = {
            "target_count": int(semantic.sample_index.shape[0]),
            "position_xyz": _coordinate_distribution(
                semantic.position_xyz,
                valid=semantic.position_valid,
            ),
        }
    return result


def _world_detection_learning_summary(
    context: ObjectiveContext,
    result: ObjectiveResult,
) -> Mapping[str, object] | None:
    """Separate matched-positive, proven-negative, and ignored objectness rows."""

    detection = context.supervision.detection
    matches = context.detection_matches
    if detection is None or matches is None:
        return None
    native = context.supervision.native_availability["world_detection"]
    training_mask = context.supervision.training_mask["world_detection"]
    active = (
        (native == int(TargetAvailabilityCode.VALID))
        & (training_mask == int(TrainingMaskCode.UNMASKED))
    ).to(device=context.predictions.hypothesis_valid.device)
    complete = detection.complete_annotation_by_sample.to(
        device=active.device, dtype=torch.bool
    )
    batch_size = len(context.supervision.sample_uids)
    if active.shape != (batch_size,) or complete.shape != (batch_size,):
        raise ContractValidationError(
            "M2F-A objectness forensic sample masks differ"
        )

    matched_predictions: set[tuple[int, int, int]] = set()
    matched_targets: set[int] = set()
    positive_logits: list[torch.Tensor] = []
    sample_positive_counts = [0] * batch_size
    for row in range(matches.match_count):
        sample = int(matches.sample_index[row].item())
        if not bool(active[sample].item()):
            continue
        key = (
            sample,
            int(matches.slot_index[row].item()),
            int(matches.hypothesis_index[row].item()),
        )
        target = int(matches.target_index[row].item())
        if key in matched_predictions or target in matched_targets:
            raise ContractValidationError(
                "M2F-A objectness forensic matching is not one-to-one"
            )
        if int(detection.sample_index[target].item()) != sample:
            raise ContractValidationError(
                "M2F-A objectness forensic match crosses samples"
            )
        matched_predictions.add(key)
        matched_targets.add(target)
        positive_logits.append(
            context.predictions.objectness_logits[key].to(torch.float32)
        )
        sample_positive_counts[sample] += 1

    negative_logits: list[torch.Tensor] = []
    ignored_logits: list[torch.Tensor] = []
    sample_negative_counts = [0] * batch_size
    sample_ignored_counts = [0] * batch_size
    sample_valid_counts = [0] * batch_size
    for sample in range(batch_size):
        if not bool(active[sample].item()):
            continue
        for slot, hypothesis in torch.nonzero(
            context.predictions.hypothesis_valid[sample], as_tuple=False
        ):
            key = (sample, int(slot.item()), int(hypothesis.item()))
            sample_valid_counts[sample] += 1
            if key in matched_predictions:
                continue
            logit = context.predictions.objectness_logits[key].to(torch.float32)
            if bool(complete[sample].item()):
                negative_logits.append(logit)
                sample_negative_counts[sample] += 1
            else:
                ignored_logits.append(logit)
                sample_ignored_counts[sample] += 1

    target_counts = [
        int(
            (
                detection.sample_index.to(device=active.device) == sample
            ).sum().item()
        )
        if bool(active[sample].item())
        else 0
        for sample in range(batch_size)
    ]
    sample_rows = [
        {
            "sample_uid": context.supervision.sample_uids[sample],
            "active": bool(active[sample].item()),
            "complete_annotation": bool(complete[sample].item()),
            "target_count": target_counts[sample],
            "matched_positive_count": sample_positive_counts[sample],
            "proven_negative_count": sample_negative_counts[sample],
            "ignored_unknown_count": sample_ignored_counts[sample],
            "valid_hypothesis_count": sample_valid_counts[sample],
        }
        for sample in range(batch_size)
    ]
    label_contract_rows = [
        {
            "sample_uid": row["sample_uid"],
            "active": row["active"],
            "complete_annotation": row["complete_annotation"],
            "target_count": row["target_count"],
        }
        for row in sample_rows
    ]
    contract_payload = json.dumps(
        label_contract_rows, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")

    def stacked(values: list[torch.Tensor]) -> torch.Tensor:
        if values:
            return torch.stack(values)
        return torch.empty(
            (0,),
            dtype=torch.float32,
            device=context.predictions.objectness_logits.device,
        )

    positive = stacked(positive_logits)
    negative = stacked(negative_logits)
    ignored = stacked(ignored_logits)
    positive_bce = F.softplus(-positive)
    negative_bce = F.softplus(negative)
    positive_probability = torch.sigmoid(positive)
    negative_probability = torch.sigmoid(negative)
    eligible_count = int(positive.numel() + negative.numel())
    if result.valid_count != eligible_count:
        raise ContractValidationError(
            "M2F-A objectness objective and forensic valid counts differ"
        )
    active_target_count = sum(target_counts)
    matched_target_count = len(matched_targets)
    return {
        "policy_id": "geoproof-objectness-label-and-learning-forensics-v1",
        "label_contract_sha256": hashlib.sha256(contract_payload).hexdigest(),
        "sample_rows": sample_rows,
        "active_sample_count": int(active.sum().item()),
        "complete_annotation_sample_count": int((active & complete).sum().item()),
        "target_count": active_target_count,
        "matched_target_count": matched_target_count,
        "unmatched_target_count": active_target_count - matched_target_count,
        "matched_positive_count": int(positive.numel()),
        "proven_negative_count": int(negative.numel()),
        "ignored_unknown_count": int(ignored.numel()),
        "eligible_objectness_count": eligible_count,
        "match_recall": (
            matched_target_count / active_target_count
            if active_target_count
            else None
        ),
        "positive_bce": _distribution(positive_bce),
        "negative_bce": _distribution(negative_bce),
        "positive_probability": _distribution(positive_probability),
        "negative_probability": _distribution(negative_probability),
        "ignored_probability": _distribution(torch.sigmoid(ignored)),
    }


def _match_summary(
    context: ObjectiveContext,
    matches: SupervisionMatches | None,
) -> Mapping[str, object] | None:
    if matches is None:
        return None
    detection = context.supervision.detection
    semantic = context.supervision.semantic
    prediction_count_by_sample = [
        int(value.sum().item()) for value in context.predictions.hypothesis_valid
    ]
    if detection is not None:
        target_count_by_sample = [
            int((detection.sample_index == sample).sum().item())
            for sample in range(len(context.supervision.sample_uids))
        ]
        target_positions = detection.boxes_center_size_quaternion[:, :3]
        target_uids = detection.target_uid_table
        target_valid = torch.ones_like(target_positions, dtype=torch.bool)
        target_kind = "detection"
    elif semantic is not None:
        target_count_by_sample = [
            int((semantic.sample_index == sample).sum().item())
            for sample in range(len(context.supervision.sample_uids))
        ]
        target_positions = semantic.position_xyz
        target_uids = semantic.target_uid_table
        target_valid = semantic.position_valid
        target_kind = "semantic"
    else:
        raise ContractValidationError(
            "M2F-A forensic supervision matches lack target sidecars"
        )

    match_rows: list[dict[str, object]] = []
    residual_values: list[torch.Tensor] = []
    residual_valid: list[torch.Tensor] = []
    for row in range(matches.match_count):
        sample = int(matches.sample_index[row].item())
        slot = int(matches.slot_index[row].item())
        hypothesis = int(matches.hypothesis_index[row].item())
        target = int(matches.target_index[row].item())
        predicted = context.predictions.center_xyz[sample, slot, hypothesis].detach()
        expected = target_positions[target].to(device=predicted.device).detach()
        component_valid = target_valid[target].to(device=predicted.device).detach()
        residual = predicted.to(torch.float32) - expected.to(torch.float32)
        valid_residual = residual[component_valid]
        residual_norm = (
            float(torch.linalg.vector_norm(valid_residual).to(device="cpu").item())
            if valid_residual.numel()
            else 0.0
        )
        if not math.isfinite(residual_norm):
            raise ContractValidationError(
                "M2F-A forensic matched residual norm is non-finite"
            )
        uid = context.predictions.hypothesis_uid_table[sample][slot][hypothesis]
        if uid is None:
            raise ContractValidationError(
                "M2F-A forensic valid matched hypothesis lacks a stable UID"
            )
        match_rows.append(
            {
                "sample_index": sample,
                "sample_uid": context.supervision.sample_uids[sample],
                "slot_index": slot,
                "hypothesis_index": hypothesis,
                "hypothesis_uid": uid,
                "target_index": target,
                "target_uid": target_uids[target],
                "detached_match_cost": _finite_float(
                    matches.detached_cost[row], label="detached match cost"
                ),
                "prediction_center_xyz": [
                    float(value) for value in predicted.to("cpu", torch.float32).tolist()
                ],
                "target_center_xyz": [
                    float(value) if component_is_valid else None
                    for value, component_is_valid in zip(
                        expected.to("cpu", torch.float32).tolist(),
                        component_valid.to("cpu").tolist(),
                        strict=True,
                    )
                ],
                "target_component_valid": [
                    bool(value) for value in component_valid.to("cpu").tolist()
                ],
                "residual_xyz": [
                    float(value) if component_is_valid else None
                    for value, component_is_valid in zip(
                        residual.to("cpu", torch.float32).tolist(),
                        component_valid.to("cpu").tolist(),
                        strict=True,
                    )
                ],
                "residual_norm": 0.0 if residual_norm == 0.0 else residual_norm,
            }
        )
        residual_values.append(residual)
        residual_valid.append(component_valid)
    match_rows.sort(
        key=lambda value: (
            -float(value["residual_norm"]),
            int(value["sample_index"]),
            int(value["target_index"]),
        )
    )
    expected_forced_count = sum(
        min(predictions, targets)
        for predictions, targets in zip(
            prediction_count_by_sample, target_count_by_sample, strict=True
        )
    )
    if residual_values:
        stacked_residuals = torch.stack(residual_values)
        stacked_valid = torch.stack(residual_valid)
        residual_distribution: Mapping[str, object] | None = (
            _coordinate_distribution(stacked_residuals, valid=stacked_valid)
        )
    else:
        residual_distribution = None
    matched_target_indices = {
        int(value) for value in matches.target_index.detach().to("cpu").tolist()
    }
    unmatched_target_uids = [
        uid for index, uid in enumerate(target_uids) if index not in matched_target_indices
    ]
    return {
        "target_kind": target_kind,
        "matching_policy_id": SUPERVISION_MATCHING_POLICY_ID,
        "maximum_supervision_center_distance_m": (
            MAXIMUM_SUPERVISION_CENTER_DISTANCE_M
        ),
        "match_count": matches.match_count,
        "prediction_count_by_sample": prediction_count_by_sample,
        "target_count_by_sample": target_count_by_sample,
        "expected_ungated_rectangular_assignment_count": expected_forced_count,
        "all_possible_rows_forcibly_assigned": matches.match_count
        == expected_forced_count,
        "unmatched_prediction_count": sum(prediction_count_by_sample)
        - matches.match_count,
        "unmatched_target_count": sum(target_count_by_sample) - matches.match_count,
        "unmatched_target_uids": unmatched_target_uids,
        "detached_cost": _distribution(matches.detached_cost),
        "residual_xyz": residual_distribution,
        "worst_residual_matches": match_rows[:M2FA_FORENSIC_WORST_MATCH_LIMIT],
    }


def training_step_forensics(
    context: ObjectiveContext,
    results: Mapping[str, ObjectiveResult],
    *,
    objective_diagnostics: Mapping[str, object] | None = None,
) -> Mapping[str, object]:
    """Materialize one tensor-free local training-forensics record."""

    objective_rows: dict[str, object] = {}
    for objective_id in sorted(results):
        result = results[objective_id]
        objective_rows[objective_id] = {
            "numerator": _finite_float(
                result.numerator, label=f"{objective_id} numerator"
            ),
            "denominator": _finite_float(
                result.denominator, label=f"{objective_id} denominator"
            ),
            "normalized_loss": _finite_float(
                result.normalized_loss, label=f"{objective_id} normalized loss"
            ),
            "valid_count": result.valid_count,
            "disposition": result.disposition.value,
            "consumed_uid_count": len(result.consumed_uids),
        }
    selected_matches = (
        context.detection_matches
        if context.detection_matches is not None
        else context.semantic_matches
    )
    return {
        "policy_id": M2FA_TRAINING_FORENSICS_POLICY_ID,
        "sample_uids": list(context.supervision.sample_uids),
        "aligned_input_geometry": {
            "dynamic": _aligned_role_summary(context.full_view.dynamic),
            "context": _aligned_role_summary(context.full_view.context),
            "summary": _aligned_role_summary(context.full_view.summary),
        },
        "world_state": _world_summaries(context),
        "predictions": _prediction_summary(context),
        "targets": _target_summary(context),
        "detection_or_semantic_matching": _match_summary(
            context, selected_matches
        ),
        "world_detection_learning": _world_detection_learning_summary(
            context, results["world_detection"]
        ),
        "objectives": objective_rows,
        "objective_internal_diagnostics": dict(objective_diagnostics or {}),
        "mutated_training_state": False,
    }


__all__ = [
    "M2FA_TRAINING_FORENSICS_POLICY_ID",
    "training_step_forensics",
]
