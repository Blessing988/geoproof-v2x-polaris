"""Bind an authenticated coverage recipe to the production optimizer horizon."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import hashlib
from pathlib import Path
from typing import Mapping

from geoproof.contracts.serialization import canonical_json_bytes, file_sha256
from geoproof.exceptions import ContractValidationError
from geoproof.training.full_training_recipe import FULL_TRAINING_RECIPE_FORMAT_ID
from geoproof.training.m2fa import M2FA_OWNER_SEED
from geoproof.training.mixture import TypedRootMixtureScheduler
from geoproof.training.production_catalog import DEFAULT_MIXTURE_PATH
from geoproof.training.telemetry_journal import (
    TRAINING_TELEMETRY_FILENAME,
    TRAINING_TELEMETRY_FORMAT_ID,
)
from geoproof.training.types import OptimizerConfig, ScheduleConfig


FULL_TRAINING_PLAN_FORMAT_ID = "geoproof.m2fa_full_training_plan.v0.1"
VALIDATION_SPLIT_POLICY_ID = (
    "official_held_out_split_then_sha256_sample_uid_mod_10_"
    "calibration_0_3_evaluation_4_9_v1"
)


def _sha(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} must be an object")
    return value


def _validate_recipe(recipe: Mapping[str, object], *, raw_sha256: str) -> None:
    claimed = recipe.get("recipe_sha256")
    payload = dict(recipe)
    payload.pop("recipe_sha256", None)
    if (
        recipe.get("format_id") != FULL_TRAINING_RECIPE_FORMAT_ID
        or recipe.get("status")
        != "frozen_recipe_requires_dress_rehearsal_before_training_launch"
        or not isinstance(claimed, str)
        or claimed != _sha(payload)
        or not isinstance(raw_sha256, str)
        or len(raw_sha256) != 64
        or recipe.get("raw_dataset_mutated") is not False
        or recipe.get("full_training_started") is not False
        or recipe.get("full_training_authorized_by_this_artifact") is not False
    ):
        raise ContractValidationError("Frozen coverage recipe identity differs")


def bind_w24_b2_full_training_plan(
    recipe: Mapping[str, object],
    *,
    recipe_raw_sha256: str,
    mixture_path: str | Path = DEFAULT_MIXTURE_PATH,
) -> Mapping[str, object]:
    """Freeze the exact 100k optimizer and component-selection horizon.

    The first ownership-complete coverage cycle remains distinct from an IID
    epoch.  This plan extends the same deterministic task-balanced scheduler to
    the already-settled 100,000-step horizon and records how many complete
    owner-lane traversals that horizon guarantees.
    """

    _validate_recipe(recipe, raw_sha256=recipe_raw_sha256)
    topology = _mapping(recipe.get("topology"), "Recipe topology")
    coverage = _mapping(recipe.get("coverage"), "Recipe coverage")
    schedule = _mapping(recipe.get("schedule"), "Recipe schedule")
    validation = _mapping(recipe.get("validation"), "Recipe validation")
    retention = _mapping(recipe.get("retention"), "Recipe retention")
    probabilities = _mapping(
        schedule.get("component_probabilities"), "Component probabilities"
    )
    minimum = _mapping(
        coverage.get("minimum_component_occurrences_per_cycle"),
        "Minimum component occurrences",
    )
    prefix = schedule.get("schedule")
    if (
        topology
        != {
            "world_size": 24,
            "rank_local_batch_size": 2,
            "sequential_singleton_microbatches": 2,
            "gradient_accumulation_steps": 1,
            "nominal_global_batch_capacity": 48,
            "precision": "bf16",
        }
        or schedule.get("deterministic_seed") != M2FA_OWNER_SEED
        or schedule.get("mixture_policy_id") != "task_balanced_v0_1"
        or schedule.get("mixture_raw_sha256") != file_sha256(Path(mixture_path))
        or not isinstance(prefix, list)
        or len(prefix) != coverage.get("optimizer_steps")
        or set(probabilities) != set(minimum)
    ):
        raise ContractValidationError("Frozen coverage scheduler binding differs")

    scheduler = TypedRootMixtureScheduler.from_config(
        mixture_path,
        deterministic_seed=M2FA_OWNER_SEED,
        policy_id="task_balanced_v0_1",
    )
    eligible = tuple(sorted(str(key) for key in probabilities))
    if scheduler.probabilities(eligible_component_ids=eligible) != dict(probabilities):
        raise ContractValidationError("Frozen component probabilities differ")

    optimizer = OptimizerConfig()
    lr_schedule = ScheduleConfig()
    component_schedule = [
        scheduler.select(step, eligible_component_ids=eligible).component.component_id
        for step in range(lr_schedule.total_steps)
    ]
    if component_schedule[: len(prefix)] != prefix:
        raise ContractValidationError("Production schedule does not preserve recipe prefix")
    counts = Counter(component_schedule)
    guaranteed_cycles = min(
        counts[component_id] // int(minimum[component_id])
        for component_id in eligible
    )
    if guaranteed_cycles < 1:
        raise ContractValidationError("Production horizon lacks one complete coverage cycle")

    result = {
        "format_id": FULL_TRAINING_PLAN_FORMAT_ID,
        "status": "frozen_plan_requires_passing_production_dress_rehearsal_before_launch",
        "recipe_binding": {
            "raw_sha256": recipe_raw_sha256,
            "recipe_sha256": recipe["recipe_sha256"],
            "coverage_cycle_optimizer_steps": coverage["optimizer_steps"],
        },
        "topology": dict(topology),
        "optimizer": asdict(optimizer),
        "learning_rate_schedule": asdict(lr_schedule),
        "training_horizon": {
            "optimizer_steps": lr_schedule.total_steps,
            "component_schedule_sha256": _sha(component_schedule),
            "component_occurrence_counts": dict(sorted(counts.items())),
            "guaranteed_complete_owner_lane_coverage_cycles": guaranteed_cycles,
            "coverage_cycle_is_iid_epoch": False,
            "automatic_learning_rate_scaling": False,
        },
        "validation": {
            "lightweight_interval": validation["lightweight_interval"],
            "full_interval": validation["full_interval"],
            "recovery_checkpoint_interval": validation[
                "recovery_checkpoint_interval"
            ],
            "split_policy_id": VALIDATION_SPLIT_POLICY_ID,
            "official_held_out_splits_only": True,
            "test_or_deep_ood_consumed": False,
        },
        "retention": dict(retention),
        "training_telemetry": {
            "format_id": TRAINING_TELEMETRY_FORMAT_ID,
            "filename": TRAINING_TELEMETRY_FILENAME,
            "rank_zero_only": True,
            "optimizer_step_interval": 1,
            "canonical_jsonl": True,
            "hash_chained": True,
            "append_only_per_attempt": True,
            "resume_boundary_bound": True,
            "duplicate_optimizer_steps_after_resume_allowed": False,
            "retained_independently_from_checkpoint_reclamation": True,
        },
        "segmentation": {
            **dict(_mapping(recipe.get("segmentation"), "Recipe segmentation")),
            "steps_per_segment_requires_measured_dress_throughput": True,
        },
        "raw_dataset_mutated": False,
        "full_training_started": False,
        "full_training_authorized_by_this_artifact": False,
    }
    return {**result, "plan_sha256": _sha(result)}


__all__ = [
    "FULL_TRAINING_PLAN_FORMAT_ID",
    "VALIDATION_SPLIT_POLICY_ID",
    "bind_w24_b2_full_training_plan",
]
