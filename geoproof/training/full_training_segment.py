"""Fail-closed binding for one segmented M2F-A production-training attempt."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Mapping

from geoproof.contracts.serialization import canonical_json_bytes, file_sha256
from geoproof.exceptions import ContractValidationError
from geoproof.training.full_training_plan import FULL_TRAINING_PLAN_FORMAT_ID
from geoproof.training.m2fa import M2FA_OWNER_SEED
from geoproof.training.mixture import TypedRootMixtureScheduler
from geoproof.training.production_catalog import DEFAULT_MIXTURE_PATH


FULL_TRAINING_SEGMENT_FORMAT_ID = "geoproof.m2fa_full_training_segment.v0.1"
EXPECTED_RECIPE_RAW_SHA256 = (
    "a80679afae4869dcd326b6eeb27be2eeb4cb421d4325bd022ef6dd78469013d5"
)
EXPECTED_PLAN_RAW_SHA256 = (
    "c6014f04e555625584b2e250b797c75ef4392dd09a312dab92ac67a05463d81a"
)
EXPECTED_PLAN_SHA256 = (
    "f296d558fb63f9c017304fee7dddd314c767d18783ba7b4e25efdd74ba54cefc"
)
EXPECTED_SCHEDULE_SHA256 = (
    "11dc8032fdef50bf62ed7362ed75f8531b845b00276cf9f292cbfb8e03e80b09"
)
EXPECTED_DRESS_REPORT_RAW_SHA256 = (
    "972e3d0f07b89cea88cf1c2f73e6d75c4f955da90327f2d0e5640a6abe7ff47d"
)
EXPECTED_DRESS_REPORT_SHA256 = (
    "d539fbab74180168d455444fc685301d03a47f766ec8a4654be649ccfdcfda5e"
)
TOTAL_OPTIMIZER_STEPS = 100_000
BOOTSTRAP_RECOVERY_CHECKPOINT_STEP = 10
RECOVERY_CHECKPOINT_INTERVAL = 250
FULL_VALIDATION_INTERVAL = 1_000
FULL_TRAINING_RUN_ID_PATTERN = re.compile(
    r"^m2fa-foundation-full-training-w24-b(?:1|2)-ga1-[A-Za-z0-9._-]+$"
)


def _sha(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def is_full_training_segment_run_id(value: object) -> bool:
    """Return whether *value* is in the production full-training namespace."""

    return (
        isinstance(value, str)
        and FULL_TRAINING_RUN_ID_PATTERN.fullmatch(value) is not None
    )


def _object(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} must be an object")
    return value


def _read_json(path: Path, label: str) -> Mapping[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractValidationError(f"{label} cannot be read") from error
    return _object(value, label)


def load_full_training_segment_contract(
    plan_path: str | Path,
    *,
    plan_raw_sha256: str,
    dress_report_path: str | Path,
    dress_report_raw_sha256: str,
    segment_index: int,
    start_optimizer_step: int,
    stop_optimizer_step: int,
    mixture_path: str | Path = DEFAULT_MIXTURE_PATH,
) -> Mapping[str, object]:
    """Authenticate the frozen plan and materialize one exact schedule prefix."""

    plan_source = Path(plan_path)
    dress_source = Path(dress_report_path)
    if (
        plan_raw_sha256 != EXPECTED_PLAN_RAW_SHA256
        or file_sha256(plan_source) != EXPECTED_PLAN_RAW_SHA256
        or dress_report_raw_sha256 != EXPECTED_DRESS_REPORT_RAW_SHA256
        or file_sha256(dress_source) != EXPECTED_DRESS_REPORT_RAW_SHA256
    ):
        raise ContractValidationError("Full-training predecessor file identity differs")

    plan = _read_json(plan_source, "Full-training plan")
    claimed_plan_sha = plan.get("plan_sha256")
    plan_payload = dict(plan)
    plan_payload.pop("plan_sha256", None)
    topology = _object(plan.get("topology"), "Full-training topology")
    horizon = _object(plan.get("training_horizon"), "Training horizon")
    schedule_config = _object(
        plan.get("learning_rate_schedule"), "Learning-rate schedule"
    )
    validation = _object(plan.get("validation"), "Validation cadence")
    recipe = _object(plan.get("recipe_binding"), "Recipe binding")
    counts = _object(
        horizon.get("component_occurrence_counts"), "Component occurrence counts"
    )
    if (
        plan.get("format_id") != FULL_TRAINING_PLAN_FORMAT_ID
        or claimed_plan_sha != EXPECTED_PLAN_SHA256
        or claimed_plan_sha != _sha(plan_payload)
        or recipe.get("raw_sha256") != EXPECTED_RECIPE_RAW_SHA256
        or topology
        != {
            "world_size": 24,
            "rank_local_batch_size": 2,
            "sequential_singleton_microbatches": 2,
            "gradient_accumulation_steps": 1,
            "nominal_global_batch_capacity": 48,
            "precision": "bf16",
        }
        or schedule_config
        != {
            "schedule": "warmup_cosine",
            "warmup_steps": 1000,
            "total_steps": TOTAL_OPTIMIZER_STEPS,
            "minimum_learning_rate_ratio": 0.05,
        }
        or horizon.get("optimizer_steps") != TOTAL_OPTIMIZER_STEPS
        or horizon.get("component_schedule_sha256")
        != EXPECTED_SCHEDULE_SHA256
        or validation.get("recovery_checkpoint_interval")
        != RECOVERY_CHECKPOINT_INTERVAL
        or validation.get("full_interval") != FULL_VALIDATION_INTERVAL
        or plan.get("raw_dataset_mutated") is not False
    ):
        raise ContractValidationError("Frozen full-training plan identity differs")

    scheduler = TypedRootMixtureScheduler.from_config(
        mixture_path,
        deterministic_seed=M2FA_OWNER_SEED,
        policy_id="task_balanced_v0_1",
    )
    eligible = tuple(sorted(str(component_id) for component_id in counts))
    schedule = tuple(
        scheduler.select(step, eligible_component_ids=eligible).component.component_id
        for step in range(TOTAL_OPTIMIZER_STEPS)
    )
    observed_counts = dict(sorted(Counter(schedule).items()))
    if (
        _sha(list(schedule)) != EXPECTED_SCHEDULE_SHA256
        or observed_counts != {str(key): int(value) for key, value in counts.items()}
    ):
        raise ContractValidationError("Reconstructed production schedule differs")

    dress = _read_json(dress_source, "Production dress report")
    dress_payload = dict(dress)
    claimed_dress_sha = dress_payload.pop("report_sha256", None)
    dress_plan = _object(dress.get("training_plan"), "Dress plan binding")
    if (
        dress.get("outcome") != "pass"
        or claimed_dress_sha != EXPECTED_DRESS_REPORT_SHA256
        or claimed_dress_sha != _sha(dress_payload)
        or dress.get("xpu_cpu_fallback_markers_observed") != []
        or dress_plan.get("raw_sha256") != EXPECTED_PLAN_RAW_SHA256
        or dress_plan.get("plan_sha256") != EXPECTED_PLAN_SHA256
        or dress.get("raw_dataset_mutated") is not False
        or dress.get("full_training_started") is not False
    ):
        raise ContractValidationError("Production dress-rehearsal gate differs")

    if (
        isinstance(segment_index, bool)
        or not isinstance(segment_index, int)
        or segment_index <= 0
        or isinstance(start_optimizer_step, bool)
        or not isinstance(start_optimizer_step, int)
        or isinstance(stop_optimizer_step, bool)
        or not isinstance(stop_optimizer_step, int)
        or not 0 <= start_optimizer_step < stop_optimizer_step <= TOTAL_OPTIMIZER_STEPS
        or start_optimizer_step % RECOVERY_CHECKPOINT_INTERVAL != 0
        or stop_optimizer_step % RECOVERY_CHECKPOINT_INTERVAL != 0
        or (segment_index == 1) != (start_optimizer_step == 0)
    ):
        raise ContractValidationError("Full-training segment bounds differ")
    periodic_checkpoint_steps = tuple(
        range(
            start_optimizer_step + RECOVERY_CHECKPOINT_INTERVAL,
            stop_optimizer_step + 1,
            RECOVERY_CHECKPOINT_INTERVAL,
        )
    )
    checkpoint_steps = (
        (BOOTSTRAP_RECOVERY_CHECKPOINT_STEP, *periodic_checkpoint_steps)
        if start_optimizer_step == 0
        and BOOTSTRAP_RECOVERY_CHECKPOINT_STEP < stop_optimizer_step
        else periodic_checkpoint_steps
    )
    if not checkpoint_steps or checkpoint_steps[-1] != stop_optimizer_step:
        raise ContractValidationError("Full-training checkpoint boundary differs")

    return {
        "format_id": FULL_TRAINING_SEGMENT_FORMAT_ID,
        "segment_index": segment_index,
        "start_optimizer_step": start_optimizer_step,
        "stop_optimizer_step": stop_optimizer_step,
        "new_optimizer_updates": stop_optimizer_step - start_optimizer_step,
        "checkpoint_steps": checkpoint_steps,
        "full_schedule": schedule,
        "full_schedule_sha256": EXPECTED_SCHEDULE_SHA256,
        "plan_raw_sha256": EXPECTED_PLAN_RAW_SHA256,
        "plan_sha256": EXPECTED_PLAN_SHA256,
        "dress_report_raw_sha256": EXPECTED_DRESS_REPORT_RAW_SHA256,
        "dress_report_sha256": EXPECTED_DRESS_REPORT_SHA256,
        "topology": dict(topology),
        "learning_rate_schedule": dict(schedule_config),
        "validation": dict(validation),
        "full_training_started": True,
        "raw_dataset_mutated": False,
    }


__all__ = [
    "BOOTSTRAP_RECOVERY_CHECKPOINT_STEP",
    "EXPECTED_DRESS_REPORT_RAW_SHA256",
    "EXPECTED_DRESS_REPORT_SHA256",
    "EXPECTED_PLAN_RAW_SHA256",
    "EXPECTED_PLAN_SHA256",
    "EXPECTED_RECIPE_RAW_SHA256",
    "EXPECTED_SCHEDULE_SHA256",
    "FULL_TRAINING_SEGMENT_FORMAT_ID",
    "FULL_TRAINING_RUN_ID_PATTERN",
    "FULL_VALIDATION_INTERVAL",
    "RECOVERY_CHECKPOINT_INTERVAL",
    "TOTAL_OPTIMIZER_STEPS",
    "is_full_training_segment_run_id",
    "load_full_training_segment_contract",
]
