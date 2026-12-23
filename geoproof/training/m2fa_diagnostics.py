"""Bounded, non-mutating diagnostics for M2F-A pilot training."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
import math
from types import MappingProxyType
from typing import Mapping, Sequence

import torch
import torch.distributed as dist
from torch import nn
from torch.func import functional_call

from geoproof.composed_evidence.types import ComposedEvidenceSet
from geoproof.exceptions import ContractValidationError
from geoproof.neural.types import EvidenceTokenSet
from geoproof.task_heads.types import BatchRootType, TaskSupervision
from geoproof.training.distributed import (
    CanonicalMicrobatchForward,
    FOUNDATION_OBJECTIVE_IDS,
    build_empty_local_objective_results,
    merge_local_objective_results,
    reduce_objective_results,
)
from geoproof.training.types import TrainingStepResult
from geoproof.world_ledger.types import WorldLedgerBatchState
from geoproof.world_ledger.snapshot import load_world_ledger_snapshot
from geoproof.world_ledger.types import (
    HypothesisLifecycleCode,
    UpdateEventCode,
    WorldLedgerConfig,
)


GRADIENT_BLOCK_PREFIXES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "M2A": ("local_encoders.",),
        "M2B": ("evidence_composer.",),
        "M2C": ("world_ledger.",),
        "shared_task_trunk": ("task_heads.world_trunk.",),
    }
)
REPRESENTATION_BLOCKS = ("M2A", "M2B", "M2C", "camera_projection")


def _flatten_representation(value: object) -> list[torch.Tensor]:
    rows: list[torch.Tensor] = []
    if isinstance(value, EvidenceTokenSet):
        valid = value.valid.reshape(-1)
        embeddings = value.embeddings.reshape(-1, value.embedding_dim)
        if valid.shape[0] == embeddings.shape[0]:
            rows.append(embeddings[valid])
        return rows
    if isinstance(value, ComposedEvidenceSet):
        valid = value.valid.reshape(-1)
        embeddings = value.embeddings.reshape(-1, value.embedding_dim)
        if valid.shape[0] == embeddings.shape[0]:
            rows.append(embeddings[valid])
        return rows
    if isinstance(value, WorldLedgerBatchState):
        for state in value.states:
            valid = state.hypothesis_valid.reshape(-1)
            embeddings = state.embeddings.reshape(-1, state.embeddings.shape[-1])
            if valid.shape[0] == embeddings.shape[0]:
                rows.append(embeddings[valid])
        return rows
    if is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            rows.extend(_flatten_representation(getattr(value, field.name)))
    elif isinstance(value, Mapping):
        for child in value.values():
            rows.extend(_flatten_representation(child))
    elif isinstance(value, (tuple, list)):
        for child in value:
            rows.extend(_flatten_representation(child))
    return rows


class RepresentationCapture:
    """Capture only public valid 512-wide representations during one forward."""

    def __init__(self, model: nn.Module, *, maximum_rows_per_block: int = 8192) -> None:
        if maximum_rows_per_block <= 0:
            raise ContractValidationError("Representation row bound must be positive")
        self.maximum_rows_per_block = maximum_rows_per_block
        self.rows: dict[str, list[torch.Tensor]] = {
            key: [] for key in REPRESENTATION_BLOCKS
        }
        self._handles = [
            model.local_encoders.register_forward_hook(self._hook("M2A")),
            model.evidence_composer.register_forward_hook(self._hook("M2B")),
            model.world_ledger.register_forward_hook(self._hook("M2C")),
            model.local_encoders.camera.register_forward_hook(
                self._hook("camera_projection")
            ),
        ]

    def _hook(self, block: str):
        def capture(_module: nn.Module, _inputs: object, output: object) -> None:
            current = sum(row.shape[0] for row in self.rows[block])
            remaining = self.maximum_rows_per_block - current
            if remaining <= 0:
                return
            for tensor in _flatten_representation(output):
                if tensor.ndim != 2 or tensor.shape[-1] != 512 or tensor.numel() == 0:
                    continue
                selected = tensor.detach()[:remaining].to(torch.float32)
                if not bool(torch.isfinite(selected).all().item()):
                    raise ContractValidationError(
                        f"M2F-A {block} representation contains NaN/Inf"
                    )
                self.rows[block].append(selected)
                remaining -= selected.shape[0]
                if remaining <= 0:
                    break

        return capture

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def _distributed_representation_health(
    rows_by_block: Mapping[str, Sequence[torch.Tensor]],
    *,
    device: torch.device,
) -> Mapping[str, object]:
    result: dict[str, object] = {}
    for block in REPRESENTATION_BLOCKS:
        selected = tuple(rows_by_block.get(block, ()))
        local = (
            torch.cat(selected, dim=0)
            if selected
            else torch.empty((0, 512), dtype=torch.float32, device=device)
        )
        local = local.to(device=device, dtype=torch.float32)
        count = torch.tensor([local.shape[0]], dtype=torch.float32, device=device)
        component_sum = local.sum(dim=0) if local.numel() else torch.zeros(512, device=device)
        component_square_sum = (
            local.square().sum(dim=0) if local.numel() else torch.zeros(512, device=device)
        )
        gram = (
            local.transpose(0, 1) @ local
            if local.numel()
            else torch.zeros((512, 512), dtype=torch.float32, device=device)
        )
        norms = torch.linalg.vector_norm(local, dim=1) if local.numel() else torch.empty(0, device=device)
        normalized_sum = (
            (local / norms.clamp_min(1.0e-12).unsqueeze(1)).sum(dim=0)
            if local.numel()
            else torch.zeros(512, device=device)
        )
        norm_stats = torch.tensor(
            [
                float(norms.sum().item()) if norms.numel() else 0.0,
                float(norms.square().sum().item()) if norms.numel() else 0.0,
                float(norms.min().item()) if norms.numel() else float("inf"),
                float(norms.max().item()) if norms.numel() else float("-inf"),
            ],
            dtype=torch.float32,
            device=device,
        )
        for tensor in (
            count,
            component_sum,
            component_square_sum,
            gram,
            normalized_sum,
        ):
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(norm_stats[:2], op=dist.ReduceOp.SUM)
            dist.all_reduce(norm_stats[2:3], op=dist.ReduceOp.MIN)
            dist.all_reduce(norm_stats[3:4], op=dist.ReduceOp.MAX)
        global_count = int(count.item())
        if global_count <= 0:
            result[block] = {
                "sampled_valid_embedding_count": 0,
                "available": False,
            }
            continue
        mean = component_sum / float(global_count)
        variance = (component_square_sum / float(global_count) - mean.square()).clamp_min(0.0)
        covariance = (
            gram / float(global_count) - torch.outer(mean, mean)
        ).detach().cpu()
        covariance = (covariance + covariance.transpose(0, 1)) * 0.5
        eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0.0)
        eigenvalue_sum = float(eigenvalues.sum().item())
        if eigenvalue_sum > 0.0:
            probabilities = eigenvalues / eigenvalue_sum
            positive = probabilities[probabilities > 0.0]
            effective_rank = float(torch.exp(-(positive * positive.log()).sum()).item())
        else:
            effective_rank = 0.0
        norm_mean = float(norm_stats[0].item()) / global_count
        norm_variance = max(
            float(norm_stats[1].item()) / global_count - norm_mean**2,
            0.0,
        )
        normalized_sum_squared = float(normalized_sum.square().sum().item())
        mean_pairwise_cosine = (
            (normalized_sum_squared - global_count)
            / (global_count * (global_count - 1))
            if global_count > 1
            else None
        )
        result[block] = {
            "sampled_valid_embedding_count": global_count,
            "available": True,
            "embedding_width": 512,
            "component_variance_mean": float(variance.mean().item()),
            "component_variance_minimum": float(variance.min().item()),
            "component_variance_maximum": float(variance.max().item()),
            "dead_dimension_count_at_variance_le_1e-12": int(
                (variance <= 1.0e-12).sum().item()
            ),
            "feature_norm_mean": norm_mean,
            "feature_norm_standard_deviation": math.sqrt(norm_variance),
            "feature_norm_minimum": float(norm_stats[2].item()),
            "feature_norm_maximum": float(norm_stats[3].item()),
            "mean_pairwise_cosine": mean_pairwise_cosine,
            "covariance_effective_rank": effective_rank,
            "covariance_positive_eigenvalue_count": int((eigenvalues > 1.0e-12).sum().item()),
            "largest_covariance_eigenvalues": [
                float(value) for value in eigenvalues[-16:].flip(0).tolist()
            ],
            "finite": True,
        }
    return MappingProxyType(result)


def distributed_representation_health(
    capture: RepresentationCapture,
    *,
    device: torch.device,
) -> Mapping[str, object]:
    """Collectively summarize one closed, non-mutating representation capture."""

    if capture._handles:
        raise ContractValidationError(
            "M2F-A representation capture must be closed before reduction"
        )
    return _distributed_representation_health(capture.rows, device=device)


def _block_parameter_names(model: nn.Module) -> Mapping[str, tuple[str, ...]]:
    names: dict[str, tuple[str, ...]] = {}
    all_named = tuple(
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    )
    selected: set[str] = set()
    for block, prefixes in GRADIENT_BLOCK_PREFIXES.items():
        block_names = tuple(
            name for name, _ in all_named if any(name.startswith(prefix) for prefix in prefixes)
        )
        if not block_names or selected.intersection(block_names):
            raise ContractValidationError("M2F-A gradient blocks are empty or overlap")
        selected.update(block_names)
        names[block] = block_names
    return MappingProxyType(names)


def _selected_surface_gradients(
    loss: torch.Tensor,
    parameters: tuple[torch.Tensor, ...],
    *,
    retain_graph: bool,
) -> tuple[torch.Tensor | None, ...]:
    """Differentiate one objective only across the selected diagnostic surface.

    Functional diagnostics deliberately detach parameters outside the four
    selected blocks.  A valid rank-local objective can therefore depend only
    on those detached parameters and have no ``grad_fn``.  Its contribution on
    the selected surface is the exact zero vector, represented by ``None`` for
    every selected parameter.  ``allow_unused`` alone cannot express this case
    because PyTorch rejects an output tensor that does not require gradients.
    """

    if not loss.requires_grad:
        return (None,) * len(parameters)
    return torch.autograd.grad(
        loss,
        parameters,
        retain_graph=retain_graph,
        allow_unused=True,
    )


def _aggregate_gradient_geometry(
    gradients: Mapping[str, Mapping[str, tuple[torch.Tensor | None, ...]]],
    *,
    objective_weights: Mapping[str, float],
    device: torch.device,
) -> Mapping[str, object]:
    objectives = tuple(FOUNDATION_OBJECTIVE_IDS)
    pairs = tuple(
        (left, right)
        for left_index, left in enumerate(objectives)
        for right in objectives[left_index:]
    )
    block_rows: dict[str, object] = {}
    combined_norms = {objective: 0.0 for objective in objectives}
    combined_dots = {pair: 0.0 for pair in pairs}
    for block in GRADIENT_BLOCK_PREFIXES:
        local_norms: dict[str, float] = {}
        local_dots: dict[tuple[str, str], float] = {}
        for objective in objectives:
            local_norms[objective] = sum(
                float(value.to(torch.float32).square().sum().item())
                for value in gradients[objective][block]
                if value is not None
            )
        for left, right in pairs:
            local_dots[(left, right)] = sum(
                float((a.to(torch.float32) * b.to(torch.float32)).sum().item())
                for a, b in zip(
                    gradients[left][block], gradients[right][block], strict=True
                )
                if a is not None and b is not None
            )
        packed = torch.tensor(
            [local_norms[key] for key in objectives]
            + [local_dots[key] for key in pairs],
            dtype=torch.float32,
            device=device,
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        norm_values = {
            objective: max(float(packed[index].item()), 0.0)
            for index, objective in enumerate(objectives)
        }
        dot_offset = len(objectives)
        dot_values = {
            pair: float(packed[dot_offset + index].item())
            for index, pair in enumerate(pairs)
        }
        for objective in objectives:
            combined_norms[objective] += norm_values[objective]
        for pair in pairs:
            combined_dots[pair] += dot_values[pair]
        block_rows[block] = _gradient_block_payload(
            norm_values,
            dot_values,
            objective_weights=objective_weights,
        )
    block_rows["combined_shared_surface"] = _gradient_block_payload(
        combined_norms,
        combined_dots,
        objective_weights=objective_weights,
    )
    return MappingProxyType(block_rows)


def _gradient_block_payload(
    weighted_norm_squares: Mapping[str, float],
    weighted_dots: Mapping[tuple[str, str], float],
    *,
    objective_weights: Mapping[str, float],
) -> Mapping[str, object]:
    objectives = tuple(FOUNDATION_OBJECTIVE_IDS)
    weighted_norms = {
        objective: math.sqrt(max(weighted_norm_squares[objective], 0.0))
        for objective in objectives
    }
    raw_norms = {
        objective: weighted_norms[objective] / float(objective_weights[objective])
        for objective in objectives
    }
    matrix: list[list[float | None]] = []
    negative = 0
    comparable = 0
    strong: list[Mapping[str, object]] = []
    for left in objectives:
        row: list[float | None] = []
        for right in objectives:
            pair = (left, right) if objectives.index(left) <= objectives.index(right) else (right, left)
            denominator = weighted_norms[left] * weighted_norms[right]
            cosine = (
                max(-1.0, min(1.0, weighted_dots[pair] / denominator))
                if denominator > 0.0
                else None
            )
            row.append(cosine)
            if objectives.index(left) < objectives.index(right) and cosine is not None:
                comparable += 1
                negative += int(cosine < 0.0)
                if cosine <= -0.25:
                    strong.append(
                        {"left": left, "right": right, "cosine": cosine}
                    )
        matrix.append(row)
    off_diagonal = [
        value
        for row_index, row in enumerate(matrix)
        for column_index, value in enumerate(row)
        if row_index < column_index and value is not None
    ]
    return MappingProxyType(
        {
            "semantics": (
                "cosine_of_rank_concatenated_exact_global_denominator_"
                "objective_gradient_contributions_v1"
            ),
            "objective_order": list(objectives),
            "raw_objective_gradient_l2_norms": raw_norms,
            "weighted_objective_gradient_l2_norms": weighted_norms,
            "cosine_matrix": matrix,
            "mean_off_diagonal_cosine": (
                sum(off_diagonal) / len(off_diagonal) if off_diagonal else None
            ),
            "comparable_pair_count": comparable,
            "negative_pair_fraction": negative / comparable if comparable else None,
            "strongly_negative_pairs_at_cosine_le_minus_0_25": strong,
        }
    )


def functional_diagnostic_pass(
    model: nn.Module,
    *,
    args: tuple[object, ...] | None,
    kwargs: Mapping[str, object] | None,
    microbatches: tuple[CanonicalMicrobatchForward, ...] | None = None,
    root_type: BatchRootType,
    objective_weights: Mapping[str, float],
    device: torch.device,
) -> Mapping[str, object]:
    """Measure selected-step gradients/representations without touching training state.

    Functional parameter leaves share immutable storage with the live model but
    have no DDP reducer hooks and never receive an optimizer update.  Pairwise
    cosines use exact rank-concatenated local contributions after the frozen
    global denominator reduction; they are not mislabeled as network-averaged
    parameter vectors.
    """

    if set(objective_weights) != set(FOUNDATION_OBJECTIVE_IDS):
        raise ContractValidationError("M2F-A diagnostic objective surface differs")
    if args is not None and microbatches is not None:
        raise ContractValidationError(
            "M2F-A functional diagnostic call modes overlap"
        )
    if microbatches is not None and (
        not microbatches
        or any(
            not isinstance(value, CanonicalMicrobatchForward)
            for value in microbatches
        )
    ):
        raise ContractValidationError(
            "M2F-A functional diagnostic microbatch plan differs"
        )
    block_names = _block_parameter_names(model)
    parameters: dict[str, torch.Tensor] = {}
    selected_names = {name for names in block_names.values() for name in names}
    for name, parameter in model.named_parameters():
        proxy = parameter.detach()
        if name in selected_names:
            proxy = proxy.requires_grad_(True)
        parameters[name] = proxy
    buffers = {
        name: value.detach().clone() for name, value in model.named_buffers()
    }
    capture = RepresentationCapture(model)
    try:
        diagnostic_microbatch_count = 0
        if args is None and microbatches is None:
            anchor = torch.stack(
                [parameters[name].reshape(-1)[0].to(torch.float32) for name in sorted(selected_names)]
            ).sum() * 0.0
            results = build_empty_local_objective_results(anchor)
        elif microbatches is not None:
            diagnostic_steps: list[TrainingStepResult] = []
            for microbatch in microbatches:
                step = functional_call(
                    model,
                    (parameters, buffers),
                    microbatch.args,
                    dict(microbatch.kwargs),
                    strict=True,
                )
                if not isinstance(step, TrainingStepResult):
                    raise ContractValidationError(
                        "M2F-A functional diagnostic output differs"
                    )
                diagnostic_steps.append(step)
            diagnostic_microbatch_count = len(diagnostic_steps)
            results = (
                diagnostic_steps[0].objective_results
                if len(diagnostic_steps) == 1
                else merge_local_objective_results(tuple(diagnostic_steps))
            )
        else:
            assert args is not None
            step = functional_call(
                model,
                (parameters, buffers),
                args,
                {} if kwargs is None else dict(kwargs),
                strict=True,
            )
            if not isinstance(step, TrainingStepResult):
                raise ContractValidationError("M2F-A functional diagnostic output differs")
            diagnostic_microbatch_count = 1
            results = step.objective_results
        reduced = reduce_objective_results(
            results,
            objective_weights,
            root_type=root_type,
        )
        ordered_names = tuple(name for names in block_names.values() for name in names)
        ordered_parameters = tuple(parameters[name] for name in ordered_names)
        block_offsets: dict[str, tuple[int, int]] = {}
        cursor = 0
        for block, names in block_names.items():
            block_offsets[block] = (cursor, cursor + len(names))
            cursor += len(names)
        gradients: dict[str, dict[str, tuple[torch.Tensor | None, ...]]] = {}
        objectives = tuple(FOUNDATION_OBJECTIVE_IDS)
        for objective_index, objective_id in enumerate(objectives):
            values = _selected_surface_gradients(
                reduced.weighted_losses[objective_id],
                ordered_parameters,
                retain_graph=objective_index < len(objectives) - 1,
            )
            gradients[objective_id] = {
                block: tuple(
                    None if value is None else value.detach().to(device="cpu", dtype=torch.float32)
                    for value in values[start:end]
                )
                for block, (start, end) in block_offsets.items()
            }
        gradient_payload = _aggregate_gradient_geometry(
            gradients,
            objective_weights=objective_weights,
            device=device,
        )
        representation_payload = _distributed_representation_health(
            capture.rows,
            device=device,
        )
    finally:
        capture.close()
    return {
        "gradient_blocks": gradient_payload,
        "representation_health": representation_payload,
        "functional_parameters_share_storage_but_not_ddp_hooks": True,
        "training_parameter_gradients_or_optimizer_state_modified": False,
        "functional_diagnostic_microbatch_count": diagnostic_microbatch_count,
        "functional_diagnostic_covers_all_realized_microbatches": True,
    }


def supervision_exposure(
    supervisions: Sequence[TaskSupervision],
    batches: Sequence[object],
) -> Mapping[str, object]:
    """Count loss-side targets and inference-side modalities for one local step."""

    from geoproof.model_input import CooperativeBatch
    from geoproof.task_heads.types import HistoryOnlyTrajectoryInput

    if len(supervisions) != len(batches):
        raise ContractValidationError("M2F-A supervision/batch exposure differs")
    semantic_classes: dict[int, int] = {}
    ontology_entries: dict[int, str] = {}
    observed_class_mappings: set[tuple[str, str, str, int, str, str]] = set()
    result = {
        "sample_count": 0,
        "detection_target_count": 0,
        "semantic_target_count": 0,
        "tracking_target_count": 0,
        "forecast_target_count": 0,
        "forecast_valid_position_count": 0,
        "valid_agent_count": 0,
        "camera_observation_count": 0,
        "lidar_observation_count": 0,
        "trajectory_state_count": 0,
        "map_feature_count": 0,
        "signal_count": 0,
    }
    for supervision, batch in zip(supervisions, batches, strict=True):
        result["sample_count"] += len(supervision.sample_uids)
        if supervision.detection is not None:
            result["detection_target_count"] += supervision.detection.target_count
        if supervision.semantic is not None:
            labels = supervision.semantic.model_class_id.detach().cpu().tolist()
            result["semantic_target_count"] += len(labels)
            for label in labels:
                semantic_classes[int(label)] = semantic_classes.get(int(label), 0) + 1
        if supervision.tracking is not None:
            result["tracking_target_count"] += int(
                supervision.tracking.target_index.numel()
            )
        if supervision.forecasting is not None:
            result["forecast_target_count"] += supervision.forecasting.target_count
            result["forecast_valid_position_count"] += int(
                supervision.forecasting.target_valid.sum().item()
            )
        source = batch.batch if isinstance(batch, HistoryOnlyTrajectoryInput) else batch
        ontology = source.ontology
        for entry in ontology.entries:
            existing = ontology_entries.get(int(entry.model_class_id))
            if existing is not None and existing != entry.canonical_class:
                raise ContractValidationError(
                    "M2F-A canonical ontology identities disagree"
                )
            ontology_entries[int(entry.model_class_id)] = entry.canonical_class
        observed_class_mappings.update(
            (
                mapping.dataset_id,
                mapping.raw_class,
                mapping.canonical_class,
                int(mapping.model_class_id),
                mapping.source_mapping_policy,
                mapping.model_mapping_policy,
            )
            for mapping in ontology.observed_mappings
        )
        if isinstance(source, CooperativeBatch):
            result["valid_agent_count"] += int(source.agents.valid.sum().item())
            result["camera_observation_count"] += len(source.cameras.records)
            result["lidar_observation_count"] += len(source.lidars.records)
            result["map_feature_count"] += len(source.maps.records)
            result["signal_count"] += len(source.signals.records)
        else:
            result["trajectory_state_count"] += int(
                source.trajectories.state_scene_index.numel()
            )
            result["map_feature_count"] += len(source.maps.records)
            result["signal_count"] += len(source.signals.records)
    return {
        **result,
        "semantic_model_class_counts": {
            str(key): value for key, value in sorted(semantic_classes.items())
        },
        "canonical_ontology_entries": [
            {"model_class_id": key, "canonical_class": value}
            for key, value in sorted(ontology_entries.items())
        ],
        "observed_class_mappings": [
            {
                "dataset_id": dataset_id,
                "raw_class": raw_class,
                "canonical_class": canonical_class,
                "model_class_id": model_class_id,
                "source_mapping_policy": source_policy,
                "model_mapping_policy": model_policy,
            }
            for (
                dataset_id,
                raw_class,
                canonical_class,
                model_class_id,
                source_policy,
                model_policy,
            ) in sorted(observed_class_mappings)
        ],
    }


def world_ledger_pilot_diagnostics(
    payload: bytes,
    *,
    ledger_config: WorldLedgerConfig,
    device: torch.device,
) -> tuple[Mapping[str, object], ...]:
    """Summarize lifecycle, support, conflict, and association health."""

    state_batch = load_world_ledger_snapshot(payload, ledger_config, device=device)
    rows: list[Mapping[str, object]] = []
    for state in state_batch.states:
        state_hypothesis_capacity = int(state.hypothesis_valid.shape[1])
        lifecycle_counts: dict[str, int] = {}
        hypotheses_per_occupied_slot: dict[int, int] = {}
        support_counts: list[int] = []
        source_agent_counts: list[int] = []
        ages: list[int] = []
        unresolved_conflicts = 0
        active_hypotheses = 0
        for slot, uid in enumerate(state.slot_uid_table):
            if uid is None:
                continue
            slot_count = 0
            for hypothesis in range(state_hypothesis_capacity):
                if not bool(state.hypothesis_valid[slot, hypothesis].item()):
                    continue
                lifecycle = HypothesisLifecycleCode(
                    int(state.lifecycle[slot, hypothesis].item())
                )
                lifecycle_counts[lifecycle.name] = (
                    lifecycle_counts.get(lifecycle.name, 0) + 1
                )
                if lifecycle is HypothesisLifecycleCode.TERMINATED:
                    continue
                active_hypotheses += 1
                slot_count += 1
                support_counts.append(int(state.support_count[slot, hypothesis].item()))
                source_agent_counts.append(
                    int(state.supporting_agent_count[slot, hypothesis].item())
                )
                ages.append(int(state.age_steps[slot, hypothesis].item()))
                unresolved_conflicts += int(
                    int(state.conflict_state[slot, hypothesis].item()) != 0
                )
            hypotheses_per_occupied_slot[slot_count] = (
                hypotheses_per_occupied_slot.get(slot_count, 0) + 1
            )
        event_counts: dict[str, int] = {}
        for event in state.support_graph.update_events:
            if event.step_index != state.step_index:
                continue
            name = UpdateEventCode(event.event).name
            event_counts[name] = event_counts.get(name, 0) + 1
        weights_by_evidence: dict[str, list[float]] = {}
        for edge in state.support_graph.association_edges:
            if edge.assignment_weight <= 0.0:
                continue
            weights_by_evidence.setdefault(edge.evidence_uid, []).append(
                float(edge.assignment_weight)
            )
        entropies: list[float] = []
        for weights in weights_by_evidence.values():
            total = sum(weights)
            if total <= 0.0:
                continue
            probabilities = [value / total for value in weights if value > 0.0]
            entropies.append(-sum(value * math.log(value) for value in probabilities))
        rows.append(
            MappingProxyType(
                {
                    "dataset_id": state.dataset_id,
                    "sequence_uid": state.sequence_uid,
                    "ledger_step_index": state.step_index,
                    "occupied_slot_count": sum(
                        uid is not None for uid in state.slot_uid_table
                    ),
                    "active_hypothesis_count": active_hypotheses,
                    "lifecycle_counts": dict(sorted(lifecycle_counts.items())),
                    "hypotheses_per_occupied_slot_histogram": {
                        str(key): value
                        for key, value in sorted(
                            hypotheses_per_occupied_slot.items()
                        )
                    },
                    "current_step_event_counts": dict(sorted(event_counts.items())),
                    "birth_count": event_counts.get("BIRTH", 0),
                    "update_count": event_counts.get("UPDATE", 0),
                    "termination_count": event_counts.get("TERMINATED", 0),
                    "split_count": event_counts.get("SPLIT", 0),
                    "merge_count": event_counts.get("MERGE", 0),
                    "unresolved_conflict_count": unresolved_conflicts,
                    "mean_evidence_support_size": (
                        sum(support_counts) / len(support_counts)
                        if support_counts
                        else 0.0
                    ),
                    "mean_source_agent_count_per_hypothesis": (
                        sum(source_agent_counts) / len(source_agent_counts)
                        if source_agent_counts
                        else 0.0
                    ),
                    "mean_time_since_support_steps": (
                        sum(ages) / len(ages) if ages else 0.0
                    ),
                    "association_entropy_mean_cumulative_graph": (
                        sum(entropies) / len(entropies) if entropies else None
                    ),
                    "association_entropy_observation_count": len(entropies),
                    "retired_entity_count": len(state.retired_entities),
                    "retired_generation_count": state.retired_generation_count,
                    "slot_reuse_count": state.slot_reuse_count,
                    "strict_world_slot_capacity": len(state.slot_uid_table),
                    "initial_world_slot_capacity": (
                        ledger_config.world_slot_capacity
                    ),
                    "strict_world_slot_capacity_ceiling": (
                        ledger_config.effective_world_slot_capacity_ceiling
                    ),
                    "world_slot_capacity_growth_policy": (
                        ledger_config.capacity_growth_policy
                    ),
                    "world_slot_capacity_growth_occurred": (
                        len(state.slot_uid_table)
                        > ledger_config.world_slot_capacity
                    ),
                    "remaining_world_slot_count": (
                        len(state.slot_uid_table)
                        - sum(uid is not None for uid in state.slot_uid_table)
                    ),
                    "world_slot_utilization_fraction": (
                        sum(uid is not None for uid in state.slot_uid_table)
                        / len(state.slot_uid_table)
                    ),
                    "hypothesis_capacity": state_hypothesis_capacity,
                    "initial_hypothesis_capacity": (
                        ledger_config.hypothesis_capacity
                    ),
                    "strict_hypothesis_capacity_ceiling": (
                        ledger_config.effective_hypothesis_capacity_ceiling
                    ),
                    "hypothesis_capacity_growth_policy": (
                        ledger_config.hypothesis_capacity_growth_policy
                    ),
                    "hypothesis_capacity_growth_occurred": (
                        state_hypothesis_capacity
                        > ledger_config.hypothesis_capacity
                    ),
                }
            )
        )
    return tuple(rows)


__all__ = [
    "GRADIENT_BLOCK_PREFIXES",
    "REPRESENTATION_BLOCKS",
    "RepresentationCapture",
    "distributed_representation_health",
    "functional_diagnostic_pass",
    "supervision_exposure",
    "world_ledger_pilot_diagnostics",
]
