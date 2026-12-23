"""Resolve versioned dataset/task capability into loss-side masks only."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping, Sequence

import torch

from geoproof.exceptions import ContractValidationError
from geoproof.task_heads.types import TargetAvailabilityCode, TrainingMaskCode
from geoproof.training.types import DATASET_MIXTURE_VERSION, OBJECTIVE_REGISTRY_VERSION


TASK_AVAILABILITY_MATRIX_VERSION = "0.1.0"

_SUPERVISED_TASK_BY_OBJECTIVE = {
    "learned_uncertainty_nll": "world_state_3d_detection",
    "world_detection": "world_state_3d_detection",
    "semantic_classification": "semantic_class",
    "tracking_persistence": "tracking_identity",
    "trajectory_forecasting": "trajectory_forecasting",
    "temporal_world_prediction": "temporal_persistence",
}


@dataclass(frozen=True, slots=True)
class ResolvedObjectiveMasks:
    component_id: str
    matrix_id: str
    split: str
    sample_uids: tuple[str, ...]
    native_availability: Mapping[str, torch.Tensor]
    training_mask: Mapping[str, torch.Tensor]


def _load(path: str | Path, *, label: str) -> Mapping[str, object]:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractValidationError(
            f"{label} must be bounded JSON-subset YAML: {source}"
        ) from error
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} root must be a mapping")
    return value


def _unique_by(
    entries: object, *, key: str, value: str, label: str
) -> Mapping[str, object]:
    if not isinstance(entries, list):
        raise ContractValidationError(f"{label} entries are missing")
    selected = [item for item in entries if isinstance(item, Mapping) and item.get(key) == value]
    if len(selected) != 1:
        raise ContractValidationError(
            f"Expected exactly one {label} {key}={value!r}, observed {len(selected)}"
        )
    return selected[0]


def _availability(value: object) -> TargetAvailabilityCode:
    try:
        resolved = TargetAvailabilityCode[str(value)]
    except KeyError as error:
        raise ContractValidationError(
            f"Unknown native target-availability code {value!r}"
        ) from error
    if resolved is TargetAvailabilityCode.UNKNOWN:
        raise ContractValidationError("UNKNOWN native availability must fail closed")
    return resolved


def _resolve_masks(
    *,
    task_matrix_path: str | Path,
    mixture_path: str | Path,
    objective_registry_path: str | Path,
    component_id: str,
    split: str,
    sample_uids: Sequence[str],
    intentionally_masked_objectives: Sequence[str] = (),
    sample_overrides: Mapping[
        str, Mapping[str, TargetAvailabilityCode]
    ] | None = None,
    evaluation: bool = False,
) -> ResolvedObjectiveMasks:
    """Resolve loss masks without changing or branching the neural architecture.

    ``sample_overrides`` is only for already-approved integrity dispositions. It
    cannot promote a non-VALID product/split capability into valid supervision.
    """

    samples = tuple(sample_uids)
    if not samples or len(samples) != len(set(samples)):
        raise ContractValidationError("Objective-mask sample identities are invalid")
    matrix = _load(task_matrix_path, label="Task-availability matrix")
    mixture = _load(mixture_path, label="Dataset mixture")
    registry = _load(objective_registry_path, label="Objective registry")
    if matrix.get("matrix_version") != TASK_AVAILABILITY_MATRIX_VERSION:
        raise ContractValidationError("Task-availability matrix version mismatch")
    if mixture.get("mixture_version") != DATASET_MIXTURE_VERSION:
        raise ContractValidationError("Dataset-mixture version mismatch")
    if registry.get("registry_version") != OBJECTIVE_REGISTRY_VERSION:
        raise ContractValidationError("Objective-registry version mismatch")

    component = _unique_by(
        mixture.get("components"),
        key="component_id",
        value=component_id,
        label="mixture component",
    )
    matrix_id = str(component.get("task_matrix_ref", ""))
    entry = _unique_by(
        matrix.get("entries"),
        key="matrix_id",
        value=matrix_id,
        label="task matrix",
    )
    if (
        entry.get("dataset_id") != component.get("dataset_id")
        or entry.get("product") != component.get("product")
    ):
        raise ContractValidationError("Mixture and task-matrix product identities disagree")
    component_splits = component.get(
        "evaluation_only_splits" if evaluation else "splits"
    )
    split_records = entry.get("splits")
    if (
        not isinstance(component_splits, list)
        or split not in component_splits
        or not isinstance(split_records, Mapping)
        or split not in split_records
    ):
        raise ContractValidationError(
            f"Split {split!r} is not a declared "
            f"{'evaluation' if evaluation else 'training'} split for {component_id!r}"
        )
    split_policy = split_records[split]
    # This flag is a safety boundary, not a truthy configuration convenience.
    # In particular, a malformed JSON string such as ``"false"`` must never
    # promote an evaluation/hidden split into training eligibility.
    if not isinstance(split_policy, Mapping):
        raise ContractValidationError("Split policy is malformed")
    if evaluation:
        regime = split_policy.get("ground_truth_regime")
        if (
            split_policy.get("training_eligible") is not False
            or split_policy.get("evaluation_eligible") is not True
            or split_policy.get("inference_eligible") is not True
            or not isinstance(regime, str)
            or not regime.startswith("published")
        ):
            raise ContractValidationError(
                "Hidden/unreleased/non-evaluation splits cannot construct evaluation masks"
            )
    elif split_policy.get("training_eligible") is not True:
        raise ContractValidationError(
            "Hidden/evaluation/unreleased splits cannot construct training masks"
        )

    registry_entries = registry.get("objectives")
    if not isinstance(registry_entries, list):
        raise ContractValidationError("Objective-registry entries are missing")
    objective_ids = tuple(str(item.get("objective_id", "")) for item in registry_entries)
    if not all(objective_ids) or len(objective_ids) != len(set(objective_ids)):
        raise ContractValidationError("Objective-registry identities are invalid")
    enabled_raw = component.get("enabled_objectives")
    if not isinstance(enabled_raw, list):
        raise ContractValidationError("Mixture enabled-objective list is missing")
    enabled = {str(value) for value in enabled_raw}
    if not enabled <= set(objective_ids):
        raise ContractValidationError("Mixture references an unknown objective")
    tasks = entry.get("tasks")
    if not isinstance(tasks, Mapping):
        raise ContractValidationError("Task-matrix task declarations are missing")

    base_native: dict[str, TargetAvailabilityCode] = {}
    for objective_id in objective_ids:
        if objective_id not in enabled:
            base_native[objective_id] = TargetAvailabilityCode.NOT_APPLICABLE
            continue
        task_id = _SUPERVISED_TASK_BY_OBJECTIVE.get(objective_id)
        if task_id is None:
            base_native[objective_id] = TargetAvailabilityCode.VALID
            continue
        task = tasks.get(task_id)
        if not isinstance(task, Mapping):
            raise ContractValidationError(
                f"Task matrix lacks {task_id!r} for objective {objective_id!r}"
            )
        base_native[objective_id] = _availability(task.get("native_availability"))

    masked = set(intentionally_masked_objectives)
    if not masked <= enabled:
        raise ContractValidationError(
            "Intentional masking may select only enabled component objectives"
        )
    native_rows = {
        objective_id: [code] * len(samples)
        for objective_id, code in base_native.items()
    }
    for sample_uid, overrides in (sample_overrides or {}).items():
        if sample_uid not in samples:
            raise ContractValidationError(
                f"Integrity override refers to unknown sample {sample_uid!r}"
            )
        row = samples.index(sample_uid)
        for objective_id, disposition in overrides.items():
            if objective_id not in native_rows:
                raise ContractValidationError(
                    f"Integrity override refers to unknown objective {objective_id!r}"
                )
            if disposition in {
                TargetAvailabilityCode.VALID,
                TargetAvailabilityCode.UNKNOWN,
            }:
                raise ContractValidationError(
                    "Sample overrides cannot promote supervision or introduce UNKNOWN"
                )
            native_rows[objective_id][row] = disposition

    native_tensors = {
        objective_id: torch.tensor(
            [int(value) for value in values], dtype=torch.int8
        )
        for objective_id, values in native_rows.items()
    }
    training_tensors = {
        objective_id: torch.full(
            (len(samples),),
            int(
                TrainingMaskCode.MASKED_FOR_PRETRAINING
                if objective_id in masked
                else TrainingMaskCode.UNMASKED
            ),
            dtype=torch.int8,
        )
        for objective_id in objective_ids
    }
    return ResolvedObjectiveMasks(
        component_id=component_id,
        matrix_id=matrix_id,
        split=split,
        sample_uids=samples,
        native_availability=native_tensors,
        training_mask=training_tensors,
    )


def resolve_objective_masks(
    *,
    task_matrix_path: str | Path,
    mixture_path: str | Path,
    objective_registry_path: str | Path,
    component_id: str,
    split: str,
    sample_uids: Sequence[str],
    intentionally_masked_objectives: Sequence[str] = (),
    sample_overrides: Mapping[
        str, Mapping[str, TargetAvailabilityCode]
    ] | None = None,
) -> ResolvedObjectiveMasks:
    """Resolve training loss masks without changing the neural architecture."""

    return _resolve_masks(
        task_matrix_path=task_matrix_path,
        mixture_path=mixture_path,
        objective_registry_path=objective_registry_path,
        component_id=component_id,
        split=split,
        sample_uids=sample_uids,
        intentionally_masked_objectives=intentionally_masked_objectives,
        sample_overrides=sample_overrides,
        evaluation=False,
    )


def resolve_evaluation_masks(
    *,
    task_matrix_path: str | Path,
    mixture_path: str | Path,
    objective_registry_path: str | Path,
    component_id: str,
    split: str,
    sample_uids: Sequence[str],
    sample_overrides: Mapping[
        str, Mapping[str, TargetAvailabilityCode]
    ] | None = None,
) -> ResolvedObjectiveMasks:
    """Resolve native target availability for a published evaluation split.

    The returned ``training_mask`` tensors exist only because the immutable
    target-sidecar interface carries both mask axes.  The checkpoint evaluator
    calls ``model.infer`` under ``torch.inference_mode`` and never consumes
    these tensors as loss authorization.
    """

    return _resolve_masks(
        task_matrix_path=task_matrix_path,
        mixture_path=mixture_path,
        objective_registry_path=objective_registry_path,
        component_id=component_id,
        split=split,
        sample_uids=sample_uids,
        sample_overrides=sample_overrides,
        evaluation=True,
    )


__all__ = [
    "TASK_AVAILABILITY_MATRIX_VERSION",
    "ResolvedObjectiveMasks",
    "resolve_evaluation_masks",
    "resolve_objective_masks",
]
