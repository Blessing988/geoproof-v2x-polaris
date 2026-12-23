"""Freeze a recipe-aware W24-B2 M2F-A coverage schedule from a fresh census."""

from __future__ import annotations

from collections import Counter
import hashlib
import math
from pathlib import Path
from typing import Mapping, Sequence

from geoproof.contracts.serialization import canonical_json_bytes, file_sha256
from geoproof.exceptions import ContractValidationError
from geoproof.training.m2fa import (
    M2FA_EXCLUDED_COMPONENTS,
    M2FA_OWNER_SEED,
    M2FA_WORLD_SIZE,
)
from geoproof.training.mixture import TypedRootMixtureScheduler
from geoproof.training.production_catalog import (
    DEFAULT_MIXTURE_PATH,
    PRODUCTION_COMPONENT_BINDINGS,
)
from geoproof.training.validation_cadence import ValidationCadence


FULL_TRAINING_RECIPE_FORMAT_ID = "geoproof.m2fa_full_training_recipe.v0.1"
FULL_TRAINING_SCHEDULE_POLICY_ID = (
    "task_balanced_shortest_prefix_covering_fresh_w24_owner_census_v1"
)
RANK_LOCAL_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 1
NOMINAL_GLOBAL_BATCH_CAPACITY = 48
_SHA256_LENGTH = 64


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} must be an object")
    return value


def _nonnegative(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractValidationError(f"{label} must be a nonnegative integer")
    return value


def _sha(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _validate_self_digest(census: Mapping[str, object]) -> None:
    claimed = census.get("payload_sha256")
    if not isinstance(claimed, str) or len(claimed) != _SHA256_LENGTH:
        raise ContractValidationError("Census payload digest is absent")
    payload = dict(census)
    payload.pop("payload_sha256")
    if claimed != _sha(payload):
        raise ContractValidationError("Census payload digest differs")


def _component_rows(census: Mapping[str, object]) -> dict[str, dict[str, object]]:
    raw = census.get("components")
    if not isinstance(raw, list):
        raise ContractValidationError("Census component table is absent")
    expected_all = {item.component_id for item in PRODUCTION_COMPONENT_BINDINGS}
    rows: dict[str, dict[str, object]] = {}
    for item in raw:
        row = _mapping(item, "Census component")
        component_id = row.get("component_id")
        ownership = row.get("rank_ownership")
        inventory = _mapping(row.get("inventory"), "Census inventory")
        inventory_sha = row.get("inventory_sha256")
        if (
            not isinstance(component_id, str)
            or component_id in rows
            or not isinstance(ownership, list)
            or len(ownership) != M2FA_WORLD_SIZE
            or not isinstance(inventory_sha, str)
            or len(inventory_sha) != _SHA256_LENGTH
            or inventory_sha != _sha(inventory)
        ):
            raise ContractValidationError("Census component identity differs")
        ordered = sorted(ownership, key=lambda value: int(value.get("rank", -1)))
        if [value.get("rank") for value in ordered] != list(range(M2FA_WORLD_SIZE)):
            raise ContractValidationError("Census rank ownership is incomplete")
        rank_rows: list[int] = []
        rank_streams: list[int] = []
        for value in ordered:
            owner = _mapping(value, "Census rank ownership")
            rank_rows.append(
                _nonnegative(owner.get("owned_native_row_count"), "Owned row count")
            )
            rank_streams.append(
                _nonnegative(owner.get("owned_stream_count"), "Owned stream count")
            )
        sequence_count = _nonnegative(
            inventory.get("native_sequence_count"), "Native sequence count"
        )
        if sum(rank_streams) != sequence_count:
            raise ContractValidationError("Census stream ownership is not exhaustive")
        rows[component_id] = {
            "component_id": component_id,
            "inventory_sha256": inventory_sha,
            "native_sequence_count": sequence_count,
            "native_row_count": sum(rank_rows),
            "maximum_rank_native_row_count": max(rank_rows),
            "rank_native_row_counts": rank_rows,
        }
    if set(rows) != expected_all or census.get("component_count") != len(expected_all):
        raise ContractValidationError("Census does not cover the frozen component surface")
    return rows


def freeze_w24_b2_full_training_recipe(
    census: Mapping[str, object],
    *,
    census_raw_sha256: str,
    mixture_path: str | Path = DEFAULT_MIXTURE_PATH,
    coverage_cycles: int = 1,
    cadence: ValidationCadence | None = None,
) -> Mapping[str, object]:
    """Produce an immutable one-or-more-cycle schedule from exact ownership counts.

    A coverage cycle is not claimed to be an IID epoch.  It is the shortest
    deterministic task-balanced schedule prefix that gives every owner rank
    enough component-local B2 slots to traverse its complete frozen catalog at
    least once.  Smaller components can therefore receive repeat exposure while
    the limiting owner lane finishes; that exposure is measured explicitly.
    """

    if (
        census.get("outcome") != "pass"
        or census.get("optimizer_steps_executed") != 0
        or census.get("raw_dataset_mutated") is not False
        or census.get("pretraining_campaign_started") is not False
        or census.get("m2f_a_started") is not False
    ):
        raise ContractValidationError("Census is not a read-only passing census")
    _validate_self_digest(census)
    if not isinstance(census_raw_sha256, str) or len(census_raw_sha256) != 64:
        raise ContractValidationError("Census raw digest is invalid")
    selected_stage = _mapping(census.get("selected_stage"), "Census stage")
    if (
        selected_stage.get("stage_id") != "w24_ownership_census"
        or selected_stage.get("kind") != "ownership_census"
        or selected_stage.get("world_size") != M2FA_WORLD_SIZE
    ):
        raise ContractValidationError("Census topology or stage differs")
    if isinstance(coverage_cycles, bool) or not isinstance(coverage_cycles, int) or coverage_cycles <= 0:
        raise ContractValidationError("Coverage cycles must be a positive integer")

    component_rows = _component_rows(census)
    excluded = set(M2FA_EXCLUDED_COMPONENTS)
    eligible = tuple(sorted(set(component_rows) - excluded))
    scheduler = TypedRootMixtureScheduler.from_config(
        mixture_path,
        deterministic_seed=M2FA_OWNER_SEED,
        policy_id="task_balanced_v0_1",
    )
    probabilities = scheduler.probabilities(eligible_component_ids=eligible)
    required_occurrences = {
        component_id: math.ceil(
            component_rows[component_id]["maximum_rank_native_row_count"]
            / RANK_LOCAL_BATCH_SIZE
        )
        for component_id in eligible
    }
    if any(value <= 0 for value in required_occurrences.values()):
        raise ContractValidationError("Eligible census component is empty")
    target_occurrences = {
        component_id: count * coverage_cycles
        for component_id, count in required_occurrences.items()
    }
    expected_bound = max(
        math.ceil(target_occurrences[component_id] / probabilities[component_id])
        for component_id in eligible
    )
    hard_limit = max(10_000, expected_bound * 4)
    schedule: list[str] = []
    counts: Counter[str] = Counter()
    for step in range(hard_limit):
        selected = scheduler.select(
            step, eligible_component_ids=eligible
        ).component.component_id
        schedule.append(selected)
        counts[selected] += 1
        if all(counts[key] >= target_occurrences[key] for key in eligible):
            break
    else:
        raise ContractValidationError("Task-balanced coverage schedule did not converge")

    schedule_counts = {key: counts[key] for key in eligible}
    census_rows = sum(int(row["native_row_count"]) for row in component_rows.values())
    eligible_rows = sum(
        int(component_rows[key]["native_row_count"]) for key in eligible
    )
    capacity_slots = {
        key: schedule_counts[key]
        * M2FA_WORLD_SIZE
        * RANK_LOCAL_BATCH_SIZE
        for key in eligible
    }
    selected_cadence = cadence or ValidationCadence()
    validation_events = []
    for step in range(1, len(schedule) + 1):
        event = selected_cadence.event(step, terminal_step=len(schedule))
        if event["validation_tier"] != "none":
            validation_events.append(event)
    result = {
        "format_id": FULL_TRAINING_RECIPE_FORMAT_ID,
        "schedule_policy_id": FULL_TRAINING_SCHEDULE_POLICY_ID,
        "status": "frozen_recipe_requires_dress_rehearsal_before_training_launch",
        "census": {
            "raw_sha256": census_raw_sha256,
            "payload_sha256": census["payload_sha256"],
            "canonical_row_count": census_rows,
            "eligible_canonical_row_count": eligible_rows,
            "component_count": len(component_rows),
            "eligible_component_count": len(eligible),
            "excluded_components": sorted(excluded),
            "rows_are_not_declared_to_be_iid_epoch": True,
        },
        "topology": {
            "world_size": M2FA_WORLD_SIZE,
            "rank_local_batch_size": RANK_LOCAL_BATCH_SIZE,
            "sequential_singleton_microbatches": RANK_LOCAL_BATCH_SIZE,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "nominal_global_batch_capacity": NOMINAL_GLOBAL_BATCH_CAPACITY,
            "precision": "bf16",
        },
        "coverage": {
            "coverage_cycles": coverage_cycles,
            "coverage_cycle_is_iid_epoch": False,
            "optimizer_steps": len(schedule),
            "minimum_component_occurrences_per_cycle": required_occurrences,
            "scheduled_component_occurrences": schedule_counts,
            "scheduled_nominal_capacity_slots": capacity_slots,
            "component_rows": [component_rows[key] for key in sorted(component_rows)],
            "all_eligible_owner_lanes_have_complete_traversal_capacity": True,
            "repeat_exposure_is_expected_and_measured": True,
            "padding_or_cross_rank_migration_allowed": False,
        },
        "schedule": {
            "deterministic_seed": M2FA_OWNER_SEED,
            "mixture_policy_id": "task_balanced_v0_1",
            "mixture_raw_sha256": file_sha256(Path(mixture_path)),
            "component_probabilities": dict(sorted(probabilities.items())),
            "component_occurrence_counts": schedule_counts,
            "schedule_sha256": _sha(schedule),
            "schedule": schedule,
        },
        "validation": {
            "lightweight_interval": selected_cadence.lightweight_interval,
            "full_interval": selected_cadence.full_interval,
            "recovery_checkpoint_interval": selected_cadence.recovery_checkpoint_interval,
            "event_count": len(validation_events),
            "full_event_steps": [
                row["optimizer_step"]
                for row in validation_events
                if row["validation_tier"] == "full"
            ],
            "lightweight_event_steps": [
                row["optimizer_step"]
                for row in validation_events
                if row["validation_tier"] == "lightweight"
            ],
            "test_or_deep_ood_consumed": False,
        },
        "segmentation": {
            "maximum_queue_walltime_hours": 168,
            "planned_segment_walltime_hours": 144,
            "walltime_buffer_hours": 24,
            "exact_steps_per_segment_requires_dress_rehearsal_throughput": True,
        },
        "retention": {
            "best": 1,
            "last": 1,
            "rolling_recovery": 2,
            "full_validation_required_to_change_best": True,
        },
        "raw_dataset_mutated": False,
        "full_training_started": False,
        "full_training_authorized_by_this_artifact": False,
    }
    return {**result, "recipe_sha256": _sha(result)}


__all__ = [
    "FULL_TRAINING_RECIPE_FORMAT_ID",
    "FULL_TRAINING_SCHEDULE_POLICY_ID",
    "freeze_w24_b2_full_training_recipe",
]
