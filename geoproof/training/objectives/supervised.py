"""Capability-masked supervised readout losses."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from geoproof.exceptions import ContractValidationError
from geoproof.neural.functional import vector_dot
from geoproof.task_heads.types import BatchRootType
from geoproof.training.objectives.base import FoundationObjective
from geoproof.training.types import LossDisposition, ObjectiveContext, ObjectiveDeclaration


TRACKING_NEGATIVE_IDENTITY_COSINE_MARGIN = 0.2
FORECAST_TERMINAL_DIVERSITY_MARGIN = 0.5


def _exact_term_weights(
    declaration: ObjectiveDeclaration,
    expected_defaults: dict[str, float],
) -> dict[str, float]:
    """Bind one implementation to exactly one versioned declaration term set."""

    expected = set(expected_defaults)
    declared = set(declaration.output_terms)
    configured = dict(declaration.term_weights)
    configured_names = set(configured)
    if declared != expected or configured_names != expected:
        raise ContractValidationError(
            f"{declaration.objective_id} supervised term-set mismatch; "
            f"expected={sorted(expected)}, declared={sorted(declared)}, "
            f"configured={sorted(configured_names)}"
        )
    return configured


def _require_prediction_frame_binding(
    context: ObjectiveContext,
    *,
    sample_index: torch.Tensor,
    coordinate_frame_index: torch.Tensor,
    coordinate_frame_id_table: tuple[str, ...],
    label: str,
) -> None:
    """Fail before any geometric loss can compare values across frames."""

    output = context.predictions
    batch_size = output.hypothesis_valid.shape[0]
    count = int(sample_index.shape[0])
    if (
        len(output.ledger_frame_ids) != batch_size
        or sample_index.shape != (count,)
        or sample_index.dtype is not torch.int64
        or coordinate_frame_index.shape != (count,)
        or coordinate_frame_index.dtype is not torch.int64
        or any(not frame_id for frame_id in coordinate_frame_id_table)
        or (
            count > 0
            and not bool(
                (
                    (sample_index >= 0)
                    & (sample_index < batch_size)
                    & (coordinate_frame_index >= 0)
                    & (coordinate_frame_index < len(coordinate_frame_id_table))
                ).all().item()
            )
        )
    ):
        raise ContractValidationError(
            f"{label} objective coordinate-frame binding is invalid"
        )
    if any(
        coordinate_frame_id_table[int(coordinate_frame_index[row].item())]
        != output.ledger_frame_ids[int(sample_index[row].item())]
        for row in range(count)
    ):
        raise ContractValidationError(
            f"{label} target and prediction ledger frames disagree"
        )


class WorldDetectionObjective(FoundationObjective):
    _DEFAULT_TERM_WEIGHTS = {
        "objectness": 1.0,
        "center_3d": 1.0,
        "dimensions_3d": 1.0,
        "orientation": 1.0,
    }

    def __init__(self, declaration: ObjectiveDeclaration) -> None:
        super().__init__(declaration)
        self.term_weights = _exact_term_weights(
            declaration, self._DEFAULT_TERM_WEIGHTS
        )

    def forward(self, context: ObjectiveContext):
        matches = context.detection_matches
        targets = context.supervision.detection
        if matches is None or targets is None:
            return self.inactive(context, LossDisposition.NO_VALID_TARGET)
        _require_prediction_frame_binding(
            context,
            sample_index=targets.sample_index,
            coordinate_frame_index=targets.coordinate_frame_index,
            coordinate_frame_id_table=targets.coordinate_frame_id_table,
            label="Detection",
        )
        active = self.active_sample_mask(context)
        output = context.predictions
        device = output.center_xyz.device
        boxes = targets.boxes_center_size_quaternion.to(device=device, dtype=torch.float32)
        scene_components: dict[int, dict[str, list[torch.Tensor]]] = {}

        def components(sample: int) -> dict[str, list[torch.Tensor]]:
            return scene_components.setdefault(
                sample,
                {
                    "objectness": [],
                    "center_3d": [],
                    "dimensions_3d": [],
                    "orientation": [],
                },
            )

        count = 0
        matched_predictions: set[tuple[int, int, int]] = set()
        consumed: list[str] = []
        for row in range(matches.match_count):
            sample = int(matches.sample_index[row].item())
            if not bool(active[sample].item()):
                continue
            slot = int(matches.slot_index[row].item())
            hypothesis = int(matches.hypothesis_index[row].item())
            target = int(matches.target_index[row].item())
            matched_predictions.add((sample, slot, hypothesis))
            objectness = F.binary_cross_entropy_with_logits(
                output.objectness_logits[sample, slot, hypothesis].to(torch.float32),
                torch.ones((), dtype=torch.float32, device=device),
                reduction="sum",
            )
            center = F.smooth_l1_loss(
                output.center_xyz[sample, slot, hypothesis].to(torch.float32),
                boxes[target, :3],
                reduction="mean",
            )
            dimensions = F.smooth_l1_loss(
                output.dimensions_lwh[sample, slot, hypothesis].to(torch.float32),
                boxes[target, 3:6],
                reduction="mean",
            )
            quaternion = output.orientation_quaternion_xyzw[
                sample, slot, hypothesis
            ].to(torch.float32)
            target_quaternion = F.normalize(boxes[target, 6:10], dim=-1)
            orientation = 1.0 - torch.abs(
                vector_dot(quaternion, target_quaternion)
            )
            scene = components(sample)
            scene["objectness"].append(objectness)
            scene["center_3d"].append(center)
            scene["dimensions_3d"].append(dimensions)
            scene["orientation"].append(orientation)
            count += 1
            consumed.append(targets.target_uid_table[target])

        complete = targets.complete_annotation_by_sample.to(device=device)
        for sample in range(output.hypothesis_valid.shape[0]):
            if not bool(active[sample].item()) or not bool(complete[sample].item()):
                continue
            for slot, hypothesis in torch.nonzero(
                output.hypothesis_valid[sample], as_tuple=False
            ):
                key = (sample, int(slot.item()), int(hypothesis.item()))
                if key in matched_predictions:
                    continue
                objectness = F.binary_cross_entropy_with_logits(
                    output.objectness_logits[sample, key[1], key[2]].to(torch.float32),
                    torch.zeros((), dtype=torch.float32, device=device),
                    reduction="sum",
                )
                components(sample)["objectness"].append(objectness)
                count += 1
        scene_losses = [
            torch.stack(
                [
                    self.term_weights[term] * torch.stack(values).mean()
                    for term, values in scene.items()
                    if values
                ]
            ).sum()
            for scene in scene_components.values()
        ]
        return self.hierarchical_result(
            context,
            scene_losses,
            valid_count=count,
            consumed_uids=tuple(consumed),
        )


class WorldSemanticObjective(FoundationObjective):
    _DEFAULT_TERM_WEIGHTS = {"semantic_closed_set_logits": 1.0}

    def __init__(self, declaration: ObjectiveDeclaration) -> None:
        super().__init__(declaration)
        self.term_weights = _exact_term_weights(
            declaration, self._DEFAULT_TERM_WEIGHTS
        )

    def forward(self, context: ObjectiveContext):
        matches = context.detection_matches or context.semantic_matches
        if matches is None:
            return self.inactive(context, LossDisposition.NO_VALID_TARGET)
        if context.supervision.detection is not None and context.detection_matches is matches:
            target_sidecar = context.supervision.detection
            class_targets = target_sidecar.model_class_id
            uid_table = target_sidecar.target_uid_table
        elif context.supervision.semantic is not None:
            target_sidecar = context.supervision.semantic
            class_targets = target_sidecar.model_class_id
            uid_table = target_sidecar.target_uid_table
        else:
            return self.inactive(context, LossDisposition.NO_VALID_TARGET)
        _require_prediction_frame_binding(
            context,
            sample_index=target_sidecar.sample_index,
            coordinate_frame_index=target_sidecar.coordinate_frame_index,
            coordinate_frame_id_table=target_sidecar.coordinate_frame_id_table,
            label="Semantic",
        )
        active = self.active_sample_mask(context)
        output = context.predictions
        target_classes = class_targets.to(device=output.semantic_logits.device)
        scene_entities: dict[int, list[torch.Tensor]] = {}
        count = 0
        consumed: list[str] = []
        for row in range(matches.match_count):
            sample = int(matches.sample_index[row].item())
            if not bool(active[sample].item()):
                continue
            slot = int(matches.slot_index[row].item())
            hypothesis = int(matches.hypothesis_index[row].item())
            target = int(matches.target_index[row].item())
            entity_loss = F.cross_entropy(
                output.semantic_logits[sample, slot, hypothesis]
                .to(torch.float32)
                .unsqueeze(0),
                target_classes[target].unsqueeze(0),
                reduction="sum",
            )
            scene_entities.setdefault(sample, []).append(
                self.term_weights["semantic_closed_set_logits"] * entity_loss
            )
            count += 1
            consumed.append(uid_table[target])
        scene_losses = [torch.stack(losses).mean() for losses in scene_entities.values()]
        return self.hierarchical_result(
            context,
            scene_losses,
            valid_count=count,
            consumed_uids=tuple(consumed),
        )


class WorldTrackingObjective(FoundationObjective):
    _DEFAULT_TERM_WEIGHTS = {
        "persistence": 1.0,
        "within_state_identity_metric": 1.0,
        "lifecycle": 1.0,
    }

    def __init__(self, declaration: ObjectiveDeclaration) -> None:
        super().__init__(declaration)
        self.term_weights = _exact_term_weights(
            declaration, self._DEFAULT_TERM_WEIGHTS
        )

    def forward(self, context: ObjectiveContext):
        targets = context.supervision.tracking
        matches = context.detection_matches or context.semantic_matches
        if targets is None or matches is None:
            return self.inactive(context, LossDisposition.NO_VALID_TARGET)
        if context.supervision.root_type is BatchRootType.COOPERATIVE_PHYSICAL:
            detection = context.supervision.detection
            if detection is not None:
                selected_target = targets.target_index.to(
                    detection.track_valid.device
                )
                if (
                    tuple(targets.track_uid_table)
                    != tuple(detection.track_uid_table)
                    or not bool(
                        (
                            (selected_target >= 0)
                            & (selected_target < detection.target_count)
                        ).all().item()
                    )
                ):
                    raise ContractValidationError(
                        "Physical tracking identity sidecars disagree"
                    )
                if not bool(detection.track_valid[selected_target].all().item()):
                    raise ContractValidationError(
                        "Physical tracking target maps an identity-unavailable detection row"
                    )
                if not torch.equal(
                    detection.track_index[selected_target],
                    targets.authoritative_track_index.to(
                        detection.track_index.device
                    ),
                ):
                    raise ContractValidationError(
                        "Physical tracking identity disagrees with its detection row"
                    )
        active = self.active_sample_mask(context)
        output = context.predictions
        if len(set(output.sequence_uids)) != len(output.sequence_uids):
            raise ContractValidationError(
                "Tracking objective requires one current state per sequence"
            )
        tracking_by_target = {
            int(targets.target_index[index].item()): index
            for index in range(targets.target_index.shape[0])
        }
        selected: dict[str, list[tuple[torch.Tensor, int]]] = {}
        transition_losses: dict[str, list[torch.Tensor]] = {}
        count = 0
        consumed: list[str] = []
        for row in range(matches.match_count):
            sample = int(matches.sample_index[row].item())
            target_index = int(matches.target_index[row].item())
            tracking_index = tracking_by_target.get(target_index)
            if tracking_index is None or not bool(active[sample].item()):
                continue
            slot = int(matches.slot_index[row].item())
            hypothesis = int(matches.hypothesis_index[row].item())
            track = int(targets.authoritative_track_index[tracking_index].item())
            embedding = output.tracking_embedding[sample, slot, hypothesis].to(torch.float32)
            lifecycle_target = int(targets.lifecycle_target[tracking_index].item()) - 1
            persistence_target = targets.persistence_target[tracking_index].to(
                device=embedding.device, dtype=torch.float32
            )
            persistence = F.binary_cross_entropy_with_logits(
                output.persistence_logit[sample, slot, hypothesis].to(torch.float32),
                persistence_target,
                reduction="sum",
            )
            lifecycle = F.cross_entropy(
                output.lifecycle_logits[sample, slot, hypothesis]
                .to(torch.float32)
                .unsqueeze(0),
                torch.tensor([lifecycle_target], device=embedding.device),
                reduction="sum",
            )
            sequence_uid = output.sequence_uids[sample]
            transition_losses.setdefault(sequence_uid, []).append(
                self.term_weights["persistence"] * persistence
                + self.term_weights["lifecycle"] * lifecycle
            )
            selected.setdefault(sequence_uid, []).append((embedding, track))
            count += 2
            consumed.append(targets.track_uid_table[track])
        sequence_losses: list[torch.Tensor] = []
        for sequence_uid, transitions in transition_losses.items():
            transition_mean = torch.stack(transitions).mean()
            identity_pairs: list[torch.Tensor] = []
            sequence_selected = selected[sequence_uid]
            for left_index, (left, left_track) in enumerate(sequence_selected):
                for right, right_track in sequence_selected[left_index + 1 :]:
                    cosine = F.cosine_similarity(
                        left.unsqueeze(0), right.unsqueeze(0)
                    )[0]
                    # Under the one-current-state-per-sequence contract, these
                    # are only relations published inside one canonical state:
                    # duplicate views/rows of one authoritative identity are
                    # positive; distinct sequence-scoped identities are negative.
                    if left_track == right_track:
                        identity_pairs.append(1.0 - cosine)
                    else:
                        identity_pairs.append(
                            F.relu(
                                cosine - TRACKING_NEGATIVE_IDENTITY_COSINE_MARGIN
                            )
                        )
            sequence_loss = transition_mean
            if identity_pairs:
                sequence_loss = sequence_loss + self.term_weights[
                    "within_state_identity_metric"
                ] * torch.stack(identity_pairs).mean()
                count += len(identity_pairs)
            sequence_losses.append(sequence_loss)
        return self.hierarchical_result(
            context,
            sequence_losses,
            valid_count=count,
            consumed_uids=tuple(consumed),
        )


def _query_index(
    context: ObjectiveContext,
    *,
    sample: int,
    horizon: torch.Tensor,
    basis: torch.Tensor,
) -> int | None:
    query = context.predictions.forecast_query
    valid = query.horizon_valid[sample]
    same_basis = query.time_basis[sample] == basis
    same_value = torch.isclose(
        query.horizon_values[sample].to(torch.float64),
        horizon.to(device=query.horizon_values.device, dtype=torch.float64),
        atol=1.0e-9,
        rtol=1.0e-9,
    )
    selected = torch.nonzero(valid & same_basis & same_value, as_tuple=False).flatten()
    return int(selected[0].item()) if selected.numel() else None


class WorldForecastObjective(FoundationObjective):
    _DEFAULT_TERM_WEIGHTS = {
        "trajectory_mode_logits": 1.0,
        "future_positions": 1.0,
        "future_uncertainty": 1.0,
        "mode_diversity": 0.05,
    }

    def __init__(self, declaration: ObjectiveDeclaration) -> None:
        super().__init__(declaration)
        self.term_weights = _exact_term_weights(
            declaration, self._DEFAULT_TERM_WEIGHTS
        )

    def forward(self, context: ObjectiveContext):
        targets = context.supervision.forecasting
        matches = context.semantic_matches
        if targets is None or matches is None:
            return self.inactive(context, LossDisposition.NO_VALID_TARGET)
        _require_prediction_frame_binding(
            context,
            sample_index=targets.sample_index,
            coordinate_frame_index=targets.coordinate_frame_index,
            coordinate_frame_id_table=targets.coordinate_frame_id_table,
            label="Forecast",
        )
        active = self.active_sample_mask(context)
        output = context.predictions
        device = output.trajectory_mean_xy.device
        target_xy = targets.target_position_xy.to(device=device, dtype=torch.float32)
        target_valid = targets.target_valid.to(device=device)
        horizons = targets.horizon_values.to(device=device)
        basis = targets.time_basis.to(device=device)
        connected_zero = output.trajectory_mean_xy.sum().to(torch.float32) * 0.0
        scene_losses: dict[int, list[torch.Tensor]] = {}
        consumed: list[str] = []
        for row in range(matches.match_count):
            sample = int(matches.sample_index[row].item())
            if not bool(active[sample].item()):
                continue
            slot = int(matches.slot_index[row].item())
            hypothesis = int(matches.hypothesis_index[row].item())
            target_index = int(matches.target_index[row].item())
            aligned: list[tuple[int, int]] = []
            for target_horizon in range(target_valid.shape[1]):
                if not bool(target_valid[target_index, target_horizon].item()):
                    continue
                query_index = _query_index(
                    context,
                    sample=sample,
                    horizon=horizons[target_index, target_horizon],
                    basis=basis[target_index, target_horizon],
                )
                if query_index is not None:
                    aligned.append((target_horizon, query_index))
            if not aligned:
                continue
            # Mode selection, NLL, covariance solves, and every reduction are
            # explicit FP32 islands even when the readout ran under BF16.
            with torch.autocast(device_type=device.type, enabled=False):
                per_mode: list[torch.Tensor] = []
                for mode in range(output.trajectory_mean_xy.shape[3]):
                    horizon_losses = [
                        F.smooth_l1_loss(
                            output.trajectory_mean_xy[
                                sample, slot, hypothesis, mode, query_index
                            ].to(torch.float32),
                            target_xy[target_index, target_horizon],
                            reduction="sum",
                        )
                        for target_horizon, query_index in aligned
                    ]
                    per_mode.append(torch.stack(horizon_losses).mean())
                mode_losses = torch.stack(per_mode)
                best_mode = int(torch.argmin(mode_losses.detach()).item())
                mode_classification = F.cross_entropy(
                    output.trajectory_mode_logits[sample, slot, hypothesis]
                    .to(torch.float32)
                    .unsqueeze(0),
                    torch.tensor([best_mode], device=device),
                    reduction="sum",
                )
                nll_terms: list[torch.Tensor] = []
                for target_horizon, query_index in aligned:
                    residual = (
                        output.trajectory_mean_xy[
                            sample, slot, hypothesis, best_mode, query_index
                        ].to(torch.float32)
                        - target_xy[target_index, target_horizon]
                    )
                    l00, l10, l11 = output.trajectory_cholesky_xy[
                        sample, slot, hypothesis, best_mode, query_index
                    ].to(torch.float32)
                    y0 = residual[0] / l00
                    y1 = (residual[1] - l10 * y0) / l11
                    nll_terms.append(
                        0.5
                        * (
                            y0.square()
                            + y1.square()
                            + 2.0 * (torch.log(l00) + torch.log(l11))
                            + 2.0 * math.log(2.0 * math.pi)
                        )
                    )
                uncertainty_nll = torch.stack(nll_terms).mean()
                terminal = torch.stack(
                    [
                        output.trajectory_mean_xy[
                            sample, slot, hypothesis, mode, aligned[-1][1]
                        ].to(torch.float32)
                        for mode in range(output.trajectory_mean_xy.shape[3])
                    ]
                )
                diversity = connected_zero
                if terminal.shape[0] > 1:
                    diversity = F.relu(
                        FORECAST_TERMINAL_DIVERSITY_MARGIN - torch.pdist(terminal)
                    ).mean()
                track_loss = (
                    self.term_weights["future_positions"] * mode_losses[best_mode]
                    + self.term_weights["trajectory_mode_logits"]
                    * mode_classification
                    + self.term_weights["future_uncertainty"] * uncertainty_nll
                    + self.term_weights["mode_diversity"] * diversity
                )
            scene_losses.setdefault(sample, []).append(track_loss)
            source_target_uid = targets.source_target_uids[target_index]
            if not isinstance(source_target_uid, str) or not source_target_uid:
                raise ContractValidationError(
                    "Aligned forecast target lacks an authoritative source UID"
                )
            consumed.append(source_target_uid)
        with torch.autocast(device_type=device.type, enabled=False):
            scene_means = [
                torch.stack(losses).to(torch.float32).mean()
                for losses in scene_losses.values()
            ]
        return self.hierarchical_result(
            context,
            scene_means,
            valid_count=sum(len(losses) for losses in scene_losses.values()),
            consumed_uids=tuple(consumed),
        )


__all__ = [
    "WorldDetectionObjective",
    "WorldForecastObjective",
    "WorldSemanticObjective",
    "WorldTrackingObjective",
]
