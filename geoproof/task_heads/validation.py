"""Fail-closed validation for task-head outputs and supervision sidecars."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from geoproof.exceptions import ContractValidationError
from geoproof.task_heads.types import (
    BatchRootType,
    DEFAULT_CANONICAL_CLASS_COUNT,
    TASK_HEAD_INTERFACE_VERSION,
    ForecastTargets,
    TargetAvailabilityCode,
    TaskHeadConfig,
    TaskSupervision,
    TrainingMaskCode,
    WorldTaskHeadOutput,
)
from geoproof.world_ledger.types import HypothesisLifecycleCode


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractValidationError(message)


def _finite_valid(values: torch.Tensor, mask: torch.Tensor) -> bool:
    expanded = mask
    while expanded.ndim < values.ndim:
        expanded = expanded.unsqueeze(-1)
    return bool(torch.isfinite(values[expanded.expand_as(values)]).all().item())


def validate_task_head_output(
    output: WorldTaskHeadOutput, config: TaskHeadConfig
) -> None:
    _require(
        output.interface_version == TASK_HEAD_INTERFACE_VERSION,
        "Task-head interface version mismatch",
    )
    valid = output.hypothesis_valid
    _require(valid.ndim == 3 and valid.dtype is torch.bool, "Hypothesis mask must be [B,M,K]")
    batch, slots, hypotheses = valid.shape
    _require(len(output.sequence_uids) == batch, "Task-head sequence table mismatch")
    _require(
        len(set(output.sequence_uids)) == batch,
        "Task-head output requires at most one current state per sequence",
    )
    _require(
        len(output.ledger_frame_ids) == batch
        and all(
            isinstance(frame_id, str) and frame_id
            for frame_id in output.ledger_frame_ids
        ),
        "Task-head ledger-frame table mismatch",
    )
    _require(
        output.slot_generation.shape == (batch, slots)
        and output.slot_generation.dtype is torch.int64
        and bool((output.slot_generation >= 0).all().item()),
        "Task-head slot-generation table mismatch",
    )
    _require(
        len(output.slot_uid_table) == batch
        and all(len(row) == slots for row in output.slot_uid_table)
        and len(output.hypothesis_uid_table) == batch
        and all(
            len(sample) == slots
            and all(len(row) == hypotheses for row in sample)
            for sample in output.hypothesis_uid_table
        ),
        "Task-head stable-identity table shape mismatch",
    )
    for sample in range(batch):
        valid_slots = valid[sample].any(dim=1)
        entity_uids = [
            output.slot_uid_table[sample][slot]
            for slot in range(slots)
            if bool(valid_slots[slot].item())
        ]
        hypothesis_uids = [
            output.hypothesis_uid_table[sample][slot][local]
            for slot in range(slots)
            for local in range(hypotheses)
            if bool(valid[sample, slot, local].item())
        ]
        _require(
            all(isinstance(uid, str) and uid for uid in entity_uids)
            and len(entity_uids) == len(set(entity_uids)),
            "Task-head stable entity identities are missing or duplicated",
        )
        _require(
            all(isinstance(uid, str) and uid for uid in hypothesis_uids)
            and len(hypothesis_uids) == len(set(hypothesis_uids)),
            "Task-head stable hypothesis identities are missing or duplicated",
        )
        _require(
            all(
                output.slot_uid_table[sample][slot] is None
                for slot in range(slots)
                if not bool(valid_slots[slot].item())
            )
            and all(
                output.hypothesis_uid_table[sample][slot][local] is None
                for slot in range(slots)
                for local in range(hypotheses)
                if not bool(valid[sample, slot, local].item())
            ),
            "Task-head invalid storage retains a stale stable identity",
        )
    _require(output.lifecycle.shape == valid.shape, "Lifecycle shape mismatch")
    _require(output.objectness_logits.shape == valid.shape, "Objectness shape mismatch")
    # Unused hypothesis capacity is not universally inert: the conflict-
    # preservation objective gives those logits an explicit no-object target
    # when a slot contains structural alternatives.  Validate the complete
    # tensor so a non-finite value cannot bypass the public boundary merely by
    # residing under ``~hypothesis_valid`` and then poison that objective.
    _require(
        bool(torch.isfinite(output.objectness_logits).all().item()),
        "Objectness logits contain NaN/Inf",
    )
    shaped = (
        (output.center_xyz, (batch, slots, hypotheses, 3), "center"),
        (output.dimensions_lwh, (batch, slots, hypotheses, 3), "dimensions"),
        (
            output.orientation_quaternion_xyzw,
            (batch, slots, hypotheses, 4),
            "orientation",
        ),
        (
            output.semantic_logits,
            (batch, slots, hypotheses, config.canonical_class_count),
            "semantic logits",
        ),
        (
            output.semantic_embedding,
            (batch, slots, hypotheses, config.world_semantic_dim),
            "semantic embedding",
        ),
        (
            output.tracking_embedding,
            (batch, slots, hypotheses, config.tracking_embedding_dim),
            "tracking embedding",
        ),
        (output.persistence_logit, (batch, slots, hypotheses), "persistence"),
        (output.lifecycle_logits, (batch, slots, hypotheses, 5), "lifecycle logits"),
        (
            output.trajectory_mode_logits,
            (batch, slots, hypotheses, config.trajectory_mode_count),
            "trajectory mode",
        ),
    )
    for values, expected, label in shaped:
        _require(values.shape == expected, f"{label} shape mismatch")
        _require(_finite_valid(values, valid), f"{label} contains NaN/Inf")
    query = output.forecast_query
    query.validate(batch)
    horizon_count = query.horizon_values.shape[1]
    forecast_shape = (
        batch,
        slots,
        hypotheses,
        config.trajectory_mode_count,
        horizon_count,
    )
    _require(
        output.trajectory_mean_xy.shape == (*forecast_shape, 2),
        "Forecast mean shape mismatch",
    )
    _require(
        output.trajectory_cholesky_xy.shape == (*forecast_shape, 3),
        "Forecast Cholesky shape mismatch",
    )
    forecast_valid = (
        valid[:, :, :, None, None]
        & query.horizon_valid[:, None, None, None, :]
    ).expand(
        batch,
        slots,
        hypotheses,
        config.trajectory_mode_count,
        horizon_count,
    )
    _require(
        _finite_valid(output.trajectory_mean_xy, forecast_valid)
        and _finite_valid(output.trajectory_cholesky_xy, forecast_valid),
        "Valid forecasts contain NaN/Inf",
    )
    _require(
        bool((output.dimensions_lwh[valid] > 0).all().item()),
        "Valid dimensions must be positive",
    )
    if bool(valid.any().item()):
        quaternion_norm = torch.linalg.vector_norm(
            output.orientation_quaternion_xyzw[valid].to(torch.float32), dim=-1
        )
        _require(
            bool(torch.allclose(quaternion_norm, torch.ones_like(quaternion_norm), atol=1e-5, rtol=1e-5)),
            "Valid orientations must be unit quaternions",
        )
    if bool(forecast_valid.any().item()):
        diagonal = output.trajectory_cholesky_xy[forecast_valid][:, (0, 2)]
        _require(bool((diagonal > 0).all().item()), "Forecast covariance diagonal is invalid")


def _validate_availability(
    values: Mapping[str, torch.Tensor], batch_size: int
) -> None:
    allowed = torch.tensor(
        [int(item) for item in TargetAvailabilityCode], dtype=torch.int16
    )
    for objective_id, states in values.items():
        _require(bool(objective_id), "Objective availability key is empty")
        _require(states.shape == (batch_size,), "Objective availability shape mismatch")
        legal = (states.to(dtype=torch.int16).unsqueeze(-1) == allowed.to(states.device)).any(dim=-1)
        _require(bool(legal.all().item()), "Objective availability code is invalid")


def _validate_forecast_targets(targets: ForecastTargets) -> None:
    count = targets.target_count
    _require(targets.sample_index.shape == (count,), "Forecast sample index shape mismatch")
    _require(targets.current_position_xy.shape == (count, 2), "Forecast current-position shape mismatch")
    _require(targets.current_position_valid.shape == (count,), "Forecast current mask mismatch")
    _require(targets.target_position_xy.ndim == 3 and targets.target_position_xy.shape[:1] == (count,), "Forecast target shape mismatch")
    _require(targets.target_position_xy.shape[-1] == 2, "Forecast target must be XY")
    _require(targets.target_valid.shape == targets.target_position_xy.shape[:2], "Forecast validity shape mismatch")
    _require(targets.horizon_values.shape == targets.target_valid.shape, "Forecast horizon shape mismatch")
    _require(targets.time_basis.shape == targets.target_valid.shape, "Forecast basis shape mismatch")
    _require(targets.authoritative_track_index.shape == (count,), "Forecast track index shape mismatch")
    _require(targets.track_valid.shape == (count,), "Forecast track validity shape mismatch")
    _require(
        targets.coordinate_frame_index.shape == (count,),
        "Forecast coordinate-frame index shape mismatch",
    )
    _require(
        len(targets.source_target_uids) == count,
        "Forecast target UID count mismatch",
    )
    _require(targets.sample_index.dtype is torch.int64, "Forecast sample index must be int64")
    _require(
        targets.current_position_xy.is_floating_point(),
        "Forecast current positions must be floating point",
    )
    _require(
        targets.target_position_xy.is_floating_point(),
        "Forecast target positions must be floating point",
    )
    _require(
        targets.horizon_values.is_floating_point(),
        "Forecast horizons must be floating point",
    )
    _require(targets.current_position_valid.dtype is torch.bool, "Forecast current mask must be boolean")
    _require(targets.target_valid.dtype is torch.bool, "Forecast target mask must be boolean")
    _require(targets.track_valid.dtype is torch.bool, "Forecast track mask must be boolean")
    _require(
        targets.coordinate_frame_index.dtype is torch.int64,
        "Forecast coordinate-frame index must be int64",
    )
    _require(targets.time_basis.dtype is torch.int8, "Forecast time basis must be int8")
    _require(
        targets.authoritative_track_index.dtype is torch.int64,
        "Forecast authoritative track index must be int64",
    )
    _require(
        len(set(targets.track_uid_table)) == len(targets.track_uid_table)
        and all(targets.track_uid_table),
        "Forecast track UID table is invalid",
    )
    _validate_uid_table(
        targets.coordinate_frame_id_table, "Forecast coordinate-frame table"
    )
    _require(
        all(
            isinstance(frame_id, str) and frame_id
            for frame_id in targets.coordinate_frame_id_table
        )
        and
        targets.coordinate_frame_id_table
        == tuple(sorted(set(targets.coordinate_frame_id_table))),
        "Forecast coordinate-frame table must use canonical exact ordering",
    )
    _require(
        bool(
            (
                (targets.coordinate_frame_index >= 0)
                & (
                    targets.coordinate_frame_index
                    < len(targets.coordinate_frame_id_table)
                )
            ).all().item()
        ),
        "Forecast coordinate-frame index is invalid",
    )
    _require(
        bool(torch.isfinite(targets.current_position_xy[targets.current_position_valid]).all().item()),
        "Valid forecast current positions contain NaN/Inf",
    )
    _require(
        _finite_valid(targets.target_position_xy, targets.target_valid),
        "Valid forecast targets contain NaN/Inf",
    )
    _require(
        bool(torch.isfinite(targets.horizon_values[targets.target_valid]).all().item()),
        "Valid future horizons contain NaN/Inf",
    )
    _require(
        bool((targets.horizon_values[targets.target_valid] > 0).all().item()),
        "Valid future horizons must be positive",
    )
    allowed_basis = torch.tensor(
        [1, 2], dtype=targets.time_basis.dtype, device=targets.time_basis.device
    )
    observed_basis = targets.time_basis[targets.target_valid]
    _require(
        bool((observed_basis.unsqueeze(-1) == allowed_basis).any(dim=-1).all().item()),
        "Valid forecast time basis is unsupported",
    )
    for row in range(count):
        valid_horizons = targets.horizon_values[row, targets.target_valid[row]]
        if valid_horizons.numel() > 1:
            _require(
                bool((valid_horizons[1:] > valid_horizons[:-1]).all().item()),
                "Valid forecast horizons must be strictly increasing",
            )
        has_native_future = bool(targets.target_valid[row].any().item())
        source_target_uid = targets.source_target_uids[row]
        _require(
            (
                isinstance(source_target_uid, str)
                and bool(source_target_uid)
                and has_native_future
            )
            or (source_target_uid is None and not has_native_future),
            "Forecast source target UID presence disagrees with native horizons",
        )
    valid_source_uids = tuple(
        targets.source_target_uids[row]
        for row in range(count)
        if bool(targets.target_valid[row].any().item())
        and isinstance(targets.source_target_uids[row], str)
    )
    _validate_uid_table(valid_source_uids, "Forecast source target UIDs")


def _validate_sample_indices(
    values: torch.Tensor, batch_size: int, label: str
) -> None:
    _require(values.dtype is torch.int64, f"{label} must be int64")
    _require(
        bool(((values >= 0) & (values < batch_size)).all().item()),
        f"{label} is outside the supervision batch",
    )


def _validate_uid_table(values: tuple[str, ...], label: str) -> None:
    _require(
        all(values) and len(values) == len(set(values)),
        f"{label} must contain unique nonempty identities",
    )


def _validate_classes(values: torch.Tensor, class_count: int, label: str) -> None:
    _require(values.dtype is torch.int64, f"{label} must be int64")
    _require(
        bool(((values >= 0) & (values < class_count)).all().item()),
        f"{label} is outside the configured ontology",
    )


def _require_native_valid_for_rows(
    supervision: TaskSupervision,
    *,
    objective_id: str,
    sample_indices: torch.Tensor,
    label: str,
) -> None:
    states = supervision.native_availability.get(objective_id)
    _require(states is not None, f"{label} availability declaration is missing")
    if sample_indices.numel() == 0:
        return
    selected = states.to(sample_indices.device)[sample_indices]
    _require(
        bool((selected == int(TargetAvailabilityCode.VALID)).all().item()),
        f"{label} sidecar exists for non-VALID native availability",
    )


def validate_task_supervision(
    supervision: TaskSupervision,
    canonical_class_count: int = DEFAULT_CANONICAL_CLASS_COUNT,
) -> None:
    batch_size = len(supervision.sample_uids)
    _require(batch_size > 0, "Task supervision cannot be empty")
    _require(canonical_class_count > 0, "Canonical class count must be positive")
    _require(len(set(supervision.sample_uids)) == batch_size, "Duplicate supervision sample UID")
    _validate_availability(supervision.native_availability, batch_size)
    _require(
        set(supervision.training_mask) == set(supervision.native_availability),
        "Native availability and training-mask objective sets differ",
    )
    allowed_training = torch.tensor(
        [int(item) for item in TrainingMaskCode], dtype=torch.int8
    )
    for states in supervision.training_mask.values():
        _require(states.shape == (batch_size,), "Training-mask shape mismatch")
        legal = (
            states.to(dtype=torch.int8).unsqueeze(-1)
            == allowed_training.to(states.device)
        ).any(dim=-1)
        _require(bool(legal.all().item()), "Training-mask code is invalid")
    if supervision.detection is not None:
        targets = supervision.detection
        count = targets.target_count
        _require(targets.sample_index.shape == (count,), "Detection sample index shape mismatch")
        _require(targets.boxes_center_size_quaternion.shape == (count, 10), "Detection box shape mismatch")
        _require(
            targets.coordinate_frame_index.shape == (count,),
            "Detection coordinate-frame index shape mismatch",
        )
        _require(targets.model_class_id.shape == (count,), "Detection class shape mismatch")
        _require(targets.track_index.shape == (count,), "Detection track shape mismatch")
        _require(targets.track_valid.shape == (count,), "Detection track mask mismatch")
        _require(len(targets.target_uid_table) == count, "Detection UID count mismatch")
        _require(targets.complete_annotation_by_sample.shape == (batch_size,), "Detection completeness shape mismatch")
        _require(bool(torch.isfinite(targets.boxes_center_size_quaternion).all().item()), "Detection boxes contain NaN/Inf")
        _require(
            targets.boxes_center_size_quaternion.is_floating_point(),
            "Detection boxes must be floating point",
        )
        _validate_sample_indices(targets.sample_index, batch_size, "Detection sample index")
        _require_native_valid_for_rows(
            supervision,
            objective_id="world_detection",
            sample_indices=targets.sample_index,
            label="Detection",
        )
        _validate_classes(targets.model_class_id, canonical_class_count, "Detection class")
        _validate_uid_table(targets.target_uid_table, "Detection target UID table")
        _validate_uid_table(targets.track_uid_table, "Detection track UID table")
        _validate_uid_table(
            targets.coordinate_frame_id_table,
            "Detection coordinate-frame table",
        )
        _require(
            targets.coordinate_frame_id_table
            == tuple(sorted(set(targets.coordinate_frame_id_table))),
            "Detection coordinate-frame table must use canonical exact ordering",
        )
        _require(
            targets.coordinate_frame_index.dtype is torch.int64,
            "Detection coordinate-frame index must be int64",
        )
        _require(
            bool(
                (
                    (targets.coordinate_frame_index >= 0)
                    & (
                        targets.coordinate_frame_index
                        < len(targets.coordinate_frame_id_table)
                    )
                ).all().item()
            ),
            "Detection coordinate-frame index is invalid",
        )
        _require(targets.track_valid.dtype is torch.bool, "Detection track mask must be boolean")
        _require(targets.track_index.dtype is torch.int64, "Detection track index must be int64")
        _require(
            targets.complete_annotation_by_sample.dtype is torch.bool,
            "Detection completeness mask must be boolean",
        )
        accounting = targets.annotation_scope_accounting
        _require(
            len(accounting) == batch_size
            and tuple(item.sample_index for item in accounting)
            == tuple(range(batch_size)),
            "Detection annotation-scope accounting must cover every sample",
        )
        selected_uids: list[str] = []
        for item in accounting:
            if item.world_candidate_count > 0:
                _require(
                    item.selected_scope == "world"
                    and len(item.selected_source_uids)
                    == item.world_candidate_count
                    and len(item.discarded_source_uids)
                    == item.local_candidate_count,
                    "Detection world-preferred scope accounting is inconsistent",
                )
            elif item.local_candidate_count > 0:
                _require(
                    item.selected_scope == "local"
                    and len(item.selected_source_uids)
                    == item.local_candidate_count
                    and not item.discarded_source_uids,
                    "Detection local-fallback scope accounting is inconsistent",
                )
            else:
                _require(
                    item.selected_scope == "none"
                    and not item.selected_source_uids
                    and not item.discarded_source_uids,
                    "Detection empty scope accounting is inconsistent",
                )
            selected_uids.extend(item.selected_source_uids)
        _require(
            tuple(selected_uids) == targets.target_uid_table,
            "Detection selected-scope identities disagree with target rows",
        )
        _require(
            bool((targets.boxes_center_size_quaternion[:, 3:6] > 0).all().item()),
            "Detection target dimensions must be positive",
        )
        quaternion_norm = torch.linalg.vector_norm(
            targets.boxes_center_size_quaternion[:, 6:10].to(torch.float32), dim=-1
        )
        _require(
            bool(
                torch.allclose(
                    quaternion_norm,
                    torch.ones_like(quaternion_norm),
                    atol=1.0e-5,
                    rtol=1.0e-5,
                )
            ),
            "Detection target quaternion must be unit length",
        )
        valid_track = targets.track_valid
        if bool(valid_track.any().item()):
            selected = targets.track_index[valid_track]
            _require(
                bool(((selected >= 0) & (selected < len(targets.track_uid_table))).all().item()),
                "Detection authoritative track index is invalid",
            )
        _require(
            bool((targets.track_index[~valid_track] == -1).all().item()),
            "Detection unavailable track indices must use -1",
        )
    if supervision.semantic is not None:
        targets = supervision.semantic
        count = int(targets.sample_index.shape[0])
        _require(targets.position_xyz.shape == (count, 3), "Semantic position shape mismatch")
        _require(targets.position_valid.shape == (count, 3), "Semantic component mask mismatch")
        _require(
            targets.coordinate_frame_index.shape == (count,),
            "Semantic coordinate-frame index shape mismatch",
        )
        _require(targets.model_class_id.shape == (count,), "Semantic class shape mismatch")
        _require(len(targets.target_uid_table) == count, "Semantic UID count mismatch")
        _require(
            targets.position_xyz.is_floating_point(),
            "Semantic positions must be floating point",
        )
        _require(targets.position_valid.dtype is torch.bool, "Semantic component mask must be boolean")
        _require(
            targets.coordinate_frame_index.dtype is torch.int64,
            "Semantic coordinate-frame index must be int64",
        )
        _validate_uid_table(
            targets.coordinate_frame_id_table,
            "Semantic coordinate-frame table",
        )
        _require(
            targets.coordinate_frame_id_table
            == tuple(sorted(set(targets.coordinate_frame_id_table))),
            "Semantic coordinate-frame table must use canonical exact ordering",
        )
        _require(
            bool(
                (
                    (targets.coordinate_frame_index >= 0)
                    & (
                        targets.coordinate_frame_index
                        < len(targets.coordinate_frame_id_table)
                    )
                ).all().item()
            ),
            "Semantic coordinate-frame index is invalid",
        )
        _require(_finite_valid(targets.position_xyz, targets.position_valid), "Semantic positions contain NaN/Inf")
        _validate_sample_indices(targets.sample_index, batch_size, "Semantic sample index")
        _require_native_valid_for_rows(
            supervision,
            objective_id="semantic_classification",
            sample_indices=targets.sample_index,
            label="Semantic",
        )
        _validate_classes(targets.model_class_id, canonical_class_count, "Semantic class")
        _validate_uid_table(targets.target_uid_table, "Semantic target UID table")
        if supervision.detection is not None:
            detection = supervision.detection
            _require(
                count == detection.target_count
                and torch.equal(
                    targets.sample_index.to(detection.sample_index.device),
                    detection.sample_index,
                )
                and targets.target_uid_table == detection.target_uid_table,
                "Physical semantic and detection target rows are not aligned",
            )
            _require(
                targets.coordinate_frame_id_table
                == detection.coordinate_frame_id_table
                and torch.equal(
                    targets.coordinate_frame_index.to(
                        detection.coordinate_frame_index.device
                    ),
                    detection.coordinate_frame_index,
                ),
                "Physical semantic and detection coordinate frames disagree",
            )
            _require(
                bool(
                    torch.allclose(
                        targets.position_xyz.to(
                            device=detection.boxes_center_size_quaternion.device,
                            dtype=torch.float32,
                        ),
                        detection.boxes_center_size_quaternion[:, :3].to(
                            torch.float32
                        ),
                        atol=0.0,
                        rtol=0.0,
                    )
                )
                and bool(targets.position_valid.all().item()),
                "Physical semantic positions must inherit detection geometry",
            )
    if supervision.tracking is not None:
        targets = supervision.tracking
        count = int(targets.target_index.shape[0])
        for values, label in (
            (targets.sample_index, "Tracking sample index"),
            (targets.authoritative_track_index, "Tracking authoritative track index"),
            (targets.persistence_target, "Tracking persistence target"),
            (targets.lifecycle_target, "Tracking lifecycle target"),
        ):
            _require(values.shape == (count,), f"{label} shape mismatch")
        _require(targets.target_index.dtype is torch.int64, "Tracking target index must be int64")
        _validate_sample_indices(targets.sample_index, batch_size, "Tracking sample index")
        _require_native_valid_for_rows(
            supervision,
            objective_id="tracking_persistence",
            sample_indices=targets.sample_index,
            label="Tracking",
        )
        _require(
            targets.authoritative_track_index.dtype is torch.int64,
            "Tracking authoritative track index must be int64",
        )
        _require(targets.persistence_target.dtype is torch.bool, "Tracking persistence target must be boolean")
        _require(targets.lifecycle_target.dtype is torch.int64, "Tracking lifecycle target must be int64")
        _validate_uid_table(targets.track_uid_table, "Tracking track UID table")
        _require(
            bool(
                (
                    (targets.authoritative_track_index >= 0)
                    & (targets.authoritative_track_index < len(targets.track_uid_table))
                ).all().item()
            ),
            "Tracking authoritative track index is invalid",
        )
        # M2D persistence sidecars expose only the backward-looking NEW/ACTIVE
        # supervision contract.  Other five-way ledger lifecycle states remain
        # valid inference outputs, but are not authorized training targets here.
        allowed_lifecycle = torch.tensor(
            [
                int(HypothesisLifecycleCode.NEW),
                int(HypothesisLifecycleCode.ACTIVE),
            ],
            dtype=torch.int64,
            device=targets.lifecycle_target.device,
        )
        _require(
            bool(
                (
                    targets.lifecycle_target.unsqueeze(-1) == allowed_lifecycle
                ).any(dim=-1).all().item()
            ),
            "Tracking lifecycle target must be NEW or ACTIVE",
        )
        _require(
            len(set(targets.target_index.tolist())) == count,
            "Tracking target mapping must be one-to-one",
        )
        reference = supervision.detection or supervision.semantic
        _require(reference is not None, "Tracking supervision requires a matched target sidecar")
        reference_count = int(reference.sample_index.shape[0])
        _require(
            bool(((targets.target_index >= 0) & (targets.target_index < reference_count)).all().item()),
            "Tracking target mapping is out of range",
        )
        _require(
            bool(
                (
                    reference.sample_index[targets.target_index]
                    == targets.sample_index.to(reference.sample_index.device)
                ).all().item()
            ),
            "Tracking target mapping crosses samples",
        )
        if supervision.root_type is BatchRootType.COOPERATIVE_PHYSICAL:
            detection = supervision.detection
            _require(
                detection is not None,
                "Physical tracking supervision requires detection identity rows",
            )
            assert detection is not None
            _require(
                tuple(targets.track_uid_table) == tuple(detection.track_uid_table),
                "Physical tracking and detection identity tables disagree",
            )
            selected_target = targets.target_index.to(detection.track_valid.device)
            selected_track = targets.authoritative_track_index.to(
                detection.track_index.device
            )
            _require(
                bool(detection.track_valid[selected_target].all().item()),
                "Physical tracking target maps an identity-unavailable detection row",
            )
            _require(
                bool(
                    torch.equal(
                        detection.track_index[selected_target],
                        selected_track,
                    )
                ),
                "Physical tracking identity disagrees with its detection row",
            )
    if supervision.forecasting is not None:
        _validate_forecast_targets(supervision.forecasting)
        targets = supervision.forecasting
        _validate_sample_indices(targets.sample_index, batch_size, "Forecast sample index")
        _require_native_valid_for_rows(
            supervision,
            objective_id="trajectory_forecasting",
            sample_indices=targets.sample_index,
            label="Forecast",
        )
        valid_track = targets.track_valid
        _require(
            bool((~targets.target_valid.any(dim=1) | valid_track).all().item()),
            "Valid forecast targets require an authoritative track identity",
        )
        if bool(valid_track.any().item()):
            selected = targets.authoritative_track_index[valid_track]
            _require(
                bool(((selected >= 0) & (selected < len(targets.track_uid_table))).all().item()),
                "Forecast authoritative track index is invalid",
            )
        _require(
            bool((targets.authoritative_track_index[~valid_track] == -1).all().item()),
            "Forecast unavailable track indices must use -1",
        )
        semantic = supervision.semantic
        tracking = supervision.tracking
        _require(
            semantic is not None and tracking is not None,
            "Forecast supervision requires aligned semantic and tracking sidecars",
        )
        _require(
            targets.target_count == int(semantic.sample_index.shape[0])
            and torch.equal(
                targets.sample_index.to(semantic.sample_index.device),
                semantic.sample_index,
            ),
            "Forecast and semantic target rows are not aligned",
        )
        _require(
            targets.coordinate_frame_id_table
            == semantic.coordinate_frame_id_table
            and torch.equal(
                targets.coordinate_frame_index.to(
                    semantic.coordinate_frame_index.device
                ),
                semantic.coordinate_frame_index,
            ),
            "Forecast and semantic coordinate frames disagree",
        )
        _require(
            bool(
                torch.allclose(
                    targets.current_position_xy.to(
                        device=semantic.position_xyz.device, dtype=torch.float32
                    ),
                    semantic.position_xyz[:, :2].to(torch.float32),
                    atol=0.0,
                    rtol=0.0,
                )
            ),
            "Forecast and semantic current positions disagree",
        )
        _require(
            tuple(targets.track_uid_table) == tuple(tracking.track_uid_table),
            "Forecast and tracking identity tables disagree",
        )
        tracking_by_target = {
            int(target_index): row
            for row, target_index in enumerate(tracking.target_index.tolist())
        }
        for target_index in range(targets.target_count):
            tracking_row = tracking_by_target.get(target_index)
            _require(
                tracking_row is not None,
                "Forecast target lacks aligned tracking supervision",
            )
            assert tracking_row is not None
            _require(
                int(targets.sample_index[target_index].item())
                == int(tracking.sample_index[tracking_row].item())
                and int(targets.authoritative_track_index[target_index].item())
                == int(tracking.authoritative_track_index[tracking_row].item()),
                "Forecast and tracking target rows disagree",
            )


__all__ = ["validate_task_head_output", "validate_task_supervision"]
