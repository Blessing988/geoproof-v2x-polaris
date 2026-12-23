"""Clearly separated world-prediction to GT supervision matching.

This module never updates M2C and never returns an inference association.  Its
indices are consumed only by loss and evaluation code.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from geoproof.exceptions import ContractValidationError
from geoproof.task_heads.types import (
    DetectionTargets,
    SemanticTargets,
    SupervisionMatches,
    WorldTaskHeadOutput,
)


SUPERVISION_MATCHING_POLICY_ID = "geoproof-world-supervision-distance-gate-v1"
MAXIMUM_SUPERVISION_CENTER_DISTANCE_M = 256.0


def _validated_distance_gate(value: float) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ContractValidationError(
            "Supervision matching center-distance gate must be finite and positive"
        )
    return result


def _greedy_rectangular(cost: torch.Tensor) -> list[tuple[int, int]]:
    """Deterministic detached one-to-one assignment for bounded smoke training."""

    if cost.ndim != 2:
        raise ContractValidationError("Supervision cost must be rectangular")
    if cost.numel() == 0:
        return []
    # Assignment is intentionally nondifferentiable and target-side.  Losses on
    # the selected predictions remain differentiable.
    values = cost.detach().to(dtype=torch.float32).clone()
    selected: list[tuple[int, int]] = []
    target_count = values.shape[1]
    for _ in range(min(values.shape)):
        flat = int(torch.argmin(values).item())
        prediction, target = divmod(flat, target_count)
        if not bool(torch.isfinite(values[prediction, target]).item()):
            break
        selected.append((prediction, target))
        values[prediction, :] = torch.inf
        values[:, target] = torch.inf
    selected.sort(key=lambda item: (item[1], item[0]))
    return selected


def _pack(
    rows: list[tuple[int, int, int, int, float]], device: torch.device
) -> SupervisionMatches:
    return SupervisionMatches(
        sample_index=torch.tensor([row[0] for row in rows], dtype=torch.int64, device=device),
        slot_index=torch.tensor([row[1] for row in rows], dtype=torch.int64, device=device),
        hypothesis_index=torch.tensor([row[2] for row in rows], dtype=torch.int64, device=device),
        target_index=torch.tensor([row[3] for row in rows], dtype=torch.int64, device=device),
        detached_cost=torch.tensor([row[4] for row in rows], dtype=torch.float32, device=device),
    )


def match_detection_supervision(
    output: WorldTaskHeadOutput,
    targets: DetectionTargets,
    *,
    center_weight: float = 1.0,
    dimension_weight: float = 0.25,
    semantic_weight: float = 0.25,
    maximum_center_distance_m: float = MAXIMUM_SUPERVISION_CENTER_DISTANCE_M,
) -> SupervisionMatches:
    """Match physically admissible world hypotheses to canonical boxes."""

    device = output.center_xyz.device
    distance_gate = _validated_distance_gate(maximum_center_distance_m)
    boxes = targets.boxes_center_size_quaternion
    if (
        boxes.shape != (targets.target_count, 10)
        or not boxes.is_floating_point()
        or not bool(torch.isfinite(boxes).all().item())
        or not bool((boxes[:, 3:6] > 0.0).all().item())
    ):
        raise ContractValidationError(
            "Detection supervision contains invalid canonical target geometry"
        )
    quaternion_norm = torch.linalg.vector_norm(
        boxes[:, 6:10].to(torch.float32), dim=-1
    )
    if not bool(
        torch.allclose(
            quaternion_norm,
            torch.ones_like(quaternion_norm),
            atol=1.0e-5,
            rtol=1.0e-5,
        )
    ):
        raise ContractValidationError(
            "Detection supervision contains invalid canonical target orientation"
        )
    if len(output.ledger_frame_ids) != output.hypothesis_valid.shape[0]:
        raise ContractValidationError(
            "Detection matching requires one exact ledger frame per sample"
        )
    if (
        targets.coordinate_frame_index.shape != (targets.target_count,)
        or targets.coordinate_frame_index.dtype is not torch.int64
        or any(not frame_id for frame_id in targets.coordinate_frame_id_table)
        or (
            targets.coordinate_frame_index.numel() > 0
            and not bool(
                (
                    (targets.coordinate_frame_index >= 0)
                    & (
                        targets.coordinate_frame_index
                        < len(targets.coordinate_frame_id_table)
                    )
                ).all().item()
            )
        )
    ):
        raise ContractValidationError(
            "Detection matching target coordinate-frame binding is invalid"
        )
    target_frames = tuple(
        targets.coordinate_frame_id_table[int(frame_index)]
        for frame_index in targets.coordinate_frame_index.tolist()
    )
    if any(
        target_frames[row] != output.ledger_frame_ids[int(sample)]
        for row, sample in enumerate(targets.sample_index.tolist())
    ):
        raise ContractValidationError(
            "Detection target and prediction ledger frames disagree"
        )
    rows: list[tuple[int, int, int, int, float]] = []
    for sample in range(output.hypothesis_valid.shape[0]):
        prediction_indices = torch.nonzero(
            output.hypothesis_valid[sample], as_tuple=False
        )
        target_indices = torch.nonzero(
            targets.sample_index.to(device=device) == sample, as_tuple=False
        ).flatten()
        if prediction_indices.numel() == 0 or target_indices.numel() == 0:
            continue
        predicted_center = output.center_xyz[
            sample, prediction_indices[:, 0], prediction_indices[:, 1]
        ].to(torch.float32)
        predicted_dimensions = output.dimensions_lwh[
            sample, prediction_indices[:, 0], prediction_indices[:, 1]
        ].to(torch.float32)
        target_boxes = boxes.to(device=device)[target_indices]
        center_cost = torch.cdist(predicted_center, target_boxes[:, :3].to(torch.float32), p=1)
        center_distance = torch.cdist(
            predicted_center, target_boxes[:, :3].to(torch.float32), p=2
        )
        dimension_cost = torch.cdist(
            predicted_dimensions, target_boxes[:, 3:6].to(torch.float32), p=1
        )
        logits = output.semantic_logits[
            sample, prediction_indices[:, 0], prediction_indices[:, 1]
        ].to(torch.float32)
        target_class = targets.model_class_id.to(device=device)[target_indices]
        semantic_cost = -F.log_softmax(logits, dim=-1)[:, target_class]
        cost = (
            center_weight * center_cost
            + dimension_weight * dimension_cost
            + semantic_weight * semantic_cost
        )
        admissible = (
            torch.isfinite(cost)
            & torch.isfinite(center_distance)
            & (center_distance <= distance_gate)
        )
        cost = cost.masked_fill(~admissible, torch.inf)
        for prediction, target in _greedy_rectangular(cost):
            slot, hypothesis = prediction_indices[prediction].tolist()
            rows.append(
                (
                    sample,
                    int(slot),
                    int(hypothesis),
                    int(target_indices[target].item()),
                    float(cost[prediction, target].detach().item()),
                )
            )
    return _pack(rows, device)


def match_semantic_supervision(
    output: WorldTaskHeadOutput,
    targets: SemanticTargets,
    *,
    maximum_center_distance_m: float = MAXIMUM_SUPERVISION_CENTER_DISTANCE_M,
) -> SupervisionMatches:
    """Geometry-only matcher for physically admissible semantic target points."""

    device = output.center_xyz.device
    distance_gate = _validated_distance_gate(maximum_center_distance_m)
    rows: list[tuple[int, int, int, int, float]] = []
    sample_targets = targets.sample_index.to(device=device)
    positions = targets.position_xyz.to(device=device, dtype=torch.float32)
    position_valid = targets.position_valid.to(device=device)
    if position_valid.shape != positions.shape:
        raise ContractValidationError(
            "Semantic target position validity must be component-wise [N,3]"
        )
    if position_valid.dtype is not torch.bool or not bool(
        torch.isfinite(positions[position_valid]).all().item()
    ):
        raise ContractValidationError(
            "Semantic supervision contains invalid canonical target geometry"
        )
    if (
        len(output.ledger_frame_ids) != output.hypothesis_valid.shape[0]
        or targets.coordinate_frame_index.shape != (positions.shape[0],)
        or targets.coordinate_frame_index.dtype is not torch.int64
        or any(not frame_id for frame_id in targets.coordinate_frame_id_table)
        or (
            targets.coordinate_frame_index.numel() > 0
            and not bool(
                (
                    (targets.coordinate_frame_index >= 0)
                    & (
                        targets.coordinate_frame_index
                        < len(targets.coordinate_frame_id_table)
                    )
                ).all().item()
            )
        )
    ):
        raise ContractValidationError(
            "Semantic matching target coordinate-frame binding is invalid"
        )
    target_frames = tuple(
        targets.coordinate_frame_id_table[int(frame_index)]
        for frame_index in targets.coordinate_frame_index.tolist()
    )
    if any(
        target_frames[row] != output.ledger_frame_ids[int(sample)]
        for row, sample in enumerate(targets.sample_index.tolist())
    ):
        raise ContractValidationError(
            "Semantic target and prediction ledger frames disagree"
        )
    for sample in range(output.hypothesis_valid.shape[0]):
        prediction_indices = torch.nonzero(output.hypothesis_valid[sample], as_tuple=False)
        target_indices = torch.nonzero(
            (sample_targets == sample) & position_valid[:, :2].all(dim=-1),
            as_tuple=False,
        ).flatten()
        if prediction_indices.numel() == 0 or target_indices.numel() == 0:
            continue
        predicted = output.center_xyz[
            sample, prediction_indices[:, 0], prediction_indices[:, 1]
        ].to(torch.float32)
        target_positions = positions[target_indices]
        component_valid = position_valid[target_indices]
        pairwise = torch.abs(predicted[:, None, :] - target_positions[None, :, :])
        component_count = component_valid.sum(dim=-1).clamp_min(1).to(pairwise.dtype)
        valid_pairwise = torch.where(
            component_valid[None, :, :], pairwise, torch.zeros_like(pairwise)
        )
        cost = valid_pairwise.sum(dim=-1) / component_count[None, :]
        center_distance = torch.sqrt(valid_pairwise.square().sum(dim=-1))
        admissible = (
            torch.isfinite(cost)
            & torch.isfinite(center_distance)
            & (center_distance <= distance_gate)
        )
        cost = cost.masked_fill(~admissible, torch.inf)
        for prediction, target in _greedy_rectangular(cost):
            slot, hypothesis = prediction_indices[prediction].tolist()
            rows.append(
                (
                    sample,
                    int(slot),
                    int(hypothesis),
                    int(target_indices[target].item()),
                    float(cost[prediction, target].detach().item()),
                )
            )
    return _pack(rows, device)


__all__ = [
    "MAXIMUM_SUPERVISION_CENTER_DISTANCE_M",
    "SUPERVISION_MATCHING_POLICY_ID",
    "match_detection_supervision",
    "match_semantic_supervision",
]
