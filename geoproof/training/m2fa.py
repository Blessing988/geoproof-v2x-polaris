"""Fail-closed configuration and evidence helpers for M2F-A Pilot A.

M2F-A is recipe discovery, not the full pretraining campaign.  This module
binds the owner-approved 100-step entry recipe to the immutable M2E.1 closure
and derives its deterministic task-balanced component schedule without adding
dataset-dependent model behavior.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from types import MappingProxyType
from typing import Mapping, Sequence

from geoproof.contracts.serialization import canonical_json_bytes, file_sha256
from geoproof.exceptions import ContractValidationError
from geoproof.training.camera_eligibility import (
    load_camera_training_eligibility_policy,
)
from geoproof.training.mixture import TypedRootMixtureScheduler
from geoproof.training.types import OptimizerConfig, ScheduleConfig


_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_M2FA_PROFILE_PATH = (
    _ROOT / "configs/training/geoproof_m2fa_pilot_v0_1.yaml"
)
M2FA_MANIFEST_SCHEMA_PATH = (
    _ROOT / "schemas/geoproof_m2fa_training_manifest_v0_1.schema.json"
)
M2FA_CHECKPOINT_CONFIG_PATH = (
    _ROOT / "configs/training/geoproof_m2fa_distributed_checkpoint_v0_1.yaml"
)
M2FA_FORMAT_ID = "geoproof.m2fa_training_pilot.v0.1"
M2FA_POLICY_ID = "m2fa-pilot-a-task-balanced-w24-b1-learning-health-v2"
M2FA_PILOT_A_STAGE_ID = "m2fa_pilot_a_learning_health_preflight"
M2FA_OWNER_SEED = 2_032_000
M2FA_PERSISTENCE_OWNER_SEED = 2_031_000
M2FA_MODEL_SEED = 2_032_100
M2FA_DIAGNOSTIC_SEED_BASE = 2_032_200
M2FA_WORLD_SIZE = 24
M2FA_LOCAL_BATCH_SIZE = 1
M2FA_OPTIMIZER_STEPS = 100
M2FA_CONFIGURED_COMPONENT_COUNT = 17
M2FA_EFFECTIVE_COMPONENT_COUNT = 16
M2FA_EXCLUDED_COMPONENTS = ("dair_c_camera_train",)
M2FA_REDISTRIBUTION_POSITIONS = (29, 51, 93)
M2FA_REDISTRIBUTION_TARGETS = (
    "dair_c_multimodal_train",
    "dair_i_multimodal_train",
    "dair_v_multimodal_train",
)
M2FA_SCHEDULE_POLICY_ID = (
    "exclude-ineligible-dair-c-camera-only-round-robin-approved-dair-multimodal-v1"
)
M2FA_EXCLUSION_BASIS = (
    "owner_approved_fail_closed_alignment_with_camera_training_eligibility_v0_1"
)
M2FA_SOURCE_SCHEDULE_SHA256 = (
    "28949d8f1f5af723be951786330c33e42a15b6ffefb1d58bc3d6848a5bc3212f"
)
M2FA_EXPECTED_SCHEDULE_SHA256 = (
    "3f985a900750bbe1ac8615948a952997f073482b6c76eba7c044a3e7bf01dc68"
)
M2FA_CHECKPOINT_INTERVAL = 20
M2FA_CHECKPOINT_STEPS = (20, 40, 60, 80, 100)
M2FA_CHECKPOINT_RESUME_POLICY = (
    "exact_same_commit_same_world_size_authenticated_latest_v1"
)
M2FA_CHECKPOINT_RESUME_MODES = ("latest-or-fresh", "require-latest", "fresh")


@dataclass(frozen=True, slots=True)
class M2FAPilotA:
    stage_id: str
    world_size: int
    aurora_nodes: int
    ranks_per_node: int
    local_batch_size: int
    optimizer_steps: int
    schedule: tuple[str, ...]
    schedule_sha256: str
    diagnostic_steps: tuple[int, ...]
    objective_gradient_steps: tuple[int, ...]
    checkpoint_publication_interval_optimizer_steps: int
    checkpoint_publication_completed_optimizer_steps: tuple[int, ...]
    checkpoint_config_repository_relative_path: str
    checkpoint_config_raw_sha256: str
    checkpoint_resume_policy: str
    checkpoint_resume_modes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class M2FAProfile:
    profile_version: str
    profile_id: str
    raw_sha256: str
    canonical_json_sha256: str
    predecessor: Mapping[str, object]
    objective_weights: Mapping[str, float]
    mixture_probabilities: Mapping[str, float]
    pilot_a: M2FAPilotA
    payload: Mapping[str, object]

    def evidence_payload(self) -> Mapping[str, object]:
        return {
            "m2fa_profile_version": self.profile_version,
            "m2fa_profile_id": self.profile_id,
            "m2fa_profile_raw_sha256": self.raw_sha256,
            "m2fa_profile_canonical_json_sha256": self.canonical_json_sha256,
            "m2fa_profile_repository_relative_path": (
                DEFAULT_M2FA_PROFILE_PATH.relative_to(_ROOT).as_posix()
            ),
            "objective_registry_version": "0.1.0",
            "mixture_version": "0.1.0",
            "mixture_policy_id": "task_balanced_v0_1",
            "mixture_draw_seed": M2FA_OWNER_SEED,
            "persistence_owner_seed": M2FA_PERSISTENCE_OWNER_SEED,
            "model_initialization_seed": M2FA_MODEL_SEED,
            "diagnostic_seed_base": M2FA_DIAGNOSTIC_SEED_BASE,
            "configured_mixture_component_count": M2FA_CONFIGURED_COMPONENT_COUNT,
            "pilot_a_effective_component_count": M2FA_EFFECTIVE_COMPONENT_COUNT,
            "pilot_a_excluded_components": list(M2FA_EXCLUDED_COMPONENTS),
            "pilot_a_redistribution_positions_zero_based": list(
                M2FA_REDISTRIBUTION_POSITIONS
            ),
            "pilot_a_redistribution_targets_in_occurrence_order": list(
                M2FA_REDISTRIBUTION_TARGETS
            ),
            "pilot_a_schedule_policy_id": M2FA_SCHEDULE_POLICY_ID,
            "pilot_a_exclusion_basis": M2FA_EXCLUSION_BASIS,
            "source_schedule_sha256": M2FA_SOURCE_SCHEDULE_SHA256,
            "schedule_sha256": self.pilot_a.schedule_sha256,
            "checkpoint_publication_interval_optimizer_steps": (
                self.pilot_a.checkpoint_publication_interval_optimizer_steps
            ),
            "checkpoint_publication_completed_optimizer_steps": list(
                self.pilot_a.checkpoint_publication_completed_optimizer_steps
            ),
            "checkpoint_config_repository_relative_path": (
                self.pilot_a.checkpoint_config_repository_relative_path
            ),
            "checkpoint_config_raw_sha256": (
                self.pilot_a.checkpoint_config_raw_sha256
            ),
            "checkpoint_resume_policy": self.pilot_a.checkpoint_resume_policy,
            "checkpoint_resume_modes": list(self.pilot_a.checkpoint_resume_modes),
        }


def _load_json(path: Path, *, label: str) -> Mapping[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(f"{label} is not bounded JSON-subset YAML") from error
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} must be a JSON object")
    return value


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} must be an object")
    return value


def _repository_file(path_value: object, sha_value: object, label: str) -> Path:
    if (
        not isinstance(path_value, str)
        or path_value.startswith("/")
        or ".." in Path(path_value).parts
        or not isinstance(sha_value, str)
        or len(sha_value) != 64
    ):
        raise ContractValidationError(f"{label} identity is invalid")
    path = (_ROOT / path_value).resolve()
    try:
        path.relative_to(_ROOT.resolve())
    except ValueError as error:
        raise ContractValidationError(f"{label} escapes the repository") from error
    if not path.is_file() or file_sha256(path) != sha_value:
        raise ContractValidationError(f"{label} raw identity differs")
    return path


def _schedule(scheduler: TypedRootMixtureScheduler) -> tuple[str, ...]:
    source_rows = tuple(
        scheduler.select(step).component.component_id
        for step in range(M2FA_OPTIMIZER_STEPS)
    )
    if len(source_rows) != M2FA_OPTIMIZER_STEPS:
        raise ContractValidationError("M2F-A Pilot A schedule length differs")
    source_schedule_sha256 = hashlib.sha256(
        canonical_json_bytes(list(source_rows))
    ).hexdigest()
    if source_schedule_sha256 != M2FA_SOURCE_SCHEDULE_SHA256:
        raise ContractValidationError("M2F-A Pilot A source schedule identity differs")
    excluded_positions = tuple(
        index
        for index, component_id in enumerate(source_rows)
        if component_id in M2FA_EXCLUDED_COMPONENTS
    )
    if excluded_positions != M2FA_REDISTRIBUTION_POSITIONS:
        raise ContractValidationError(
            "M2F-A Pilot A excluded-component occurrence positions differ"
        )
    rows = list(source_rows)
    for position, target in zip(
        M2FA_REDISTRIBUTION_POSITIONS,
        M2FA_REDISTRIBUTION_TARGETS,
        strict=True,
    ):
        rows[position] = target
    if any(component_id in M2FA_EXCLUDED_COMPONENTS for component_id in rows):
        raise ContractValidationError(
            "M2F-A Pilot A excluded component remains scheduled"
        )
    schedule_sha256 = hashlib.sha256(canonical_json_bytes(rows)).hexdigest()
    if schedule_sha256 != M2FA_EXPECTED_SCHEDULE_SHA256:
        raise ContractValidationError("M2F-A Pilot A effective schedule identity differs")
    return tuple(rows)


def load_m2fa_profile(
    path: str | Path = DEFAULT_M2FA_PROFILE_PATH,
) -> M2FAProfile:
    """Load and fully bind the owner-approved Pilot A entry profile."""

    source = Path(path).resolve()
    payload = _load_json(source, label="M2F-A profile")
    if set(payload) != {
        "schema_version",
        "profile_version",
        "profile_id",
        "status",
        "scope",
        "predecessor",
        "frozen_scientific_boundary",
        "objective_recipe",
        "dataset_recipe",
        "random_seeds",
        "optimizer",
        "scheduler",
        "precision_and_camera",
        "pilot_ladder",
        "diagnostics",
        "stopping_policy",
        "nonclaims",
    }:
        raise ContractValidationError("M2F-A profile fields differ")
    if (
        payload["schema_version"] != "geoproof.m2fa_pilot_profile.v0.1"
        or payload["profile_version"] != "0.1.2"
        or payload["profile_id"]
        != "geoproof-m2fa-foundation-pretraining-pilot-v0.1.2"
        or payload["status"] != "owner_authorized_pilot_a_only"
        or payload["scope"]
        != "foundation_pretraining_recipe_discovery_not_full_pretraining"
    ):
        raise ContractValidationError("M2F-A profile identity differs")

    predecessor = _mapping(payload["predecessor"], "M2F-A predecessor")
    if (
        predecessor.get("milestone") != "M2E.1"
        or predecessor.get("outcome") != "pass"
        or predecessor.get("formally_closed") is not True
        or predecessor.get("closure_commit_sha")
        != "ca2676b7c7bb0179e3e33105c834d02020c49a01"
        or predecessor.get("accepted_m2e_result_modified") is not False
    ):
        raise ContractValidationError("M2F-A predecessor closure differs")
    report = _repository_file(
        predecessor.get("report_repository_relative_path"),
        predecessor.get("report_raw_sha256"),
        "M2E.1 closure report",
    )
    try:
        report_blob = hashlib.sha1(b"blob " + str(report.stat().st_size).encode() + b"\0" + report.read_bytes()).hexdigest()
    except OSError as error:
        raise ContractValidationError("M2E.1 closure report is unreadable") from error
    if report_blob != predecessor.get("report_git_blob_sha1"):
        raise ContractValidationError("M2E.1 closure report Git blob differs")

    boundary = _mapping(
        payload["frozen_scientific_boundary"], "M2F-A scientific boundary"
    )
    if (
        boundary.get("architecture_changed") is not False
        or boundary.get("dataset_specific_neural_branches") is not False
        or boundary.get("raw_dataset_mutation_allowed") is not False
        or boundary.get("target_side_data_allowed_in_inference") is not False
        or boundary.get("fabricated_modalities_allowed") is not False
        or boundary.get("world_slot_capacity") != 512
        or boundary.get("hypotheses_per_entity") != 3
        or boundary.get("evidence_width") != 512
        or boundary.get("world_width") != 512
        or boundary.get("model_input_interface_version") != "1.1.0"
        or boundary.get("world_ledger_interface_version") != "0.1.2"
        or boundary.get("world_ledger_snapshot_version") != "0.1.2"
        or boundary.get("source_grouped_association_policy_id")
        != "authenticated-source-grouped-real-column-capacity-v1"
    ):
        raise ContractValidationError("M2F-A frozen scientific boundary differs")

    objective_recipe = _mapping(payload["objective_recipe"], "objective recipe")
    objective_path = _repository_file(
        objective_recipe.get("registry_repository_relative_path"),
        objective_recipe.get("registry_raw_sha256"),
        "M2F-A objective registry",
    )
    objective_source = _load_json(objective_path, label="Objective registry")
    source_objectives = objective_source.get("objectives")
    profile_objectives = objective_recipe.get("objectives")
    if not isinstance(source_objectives, list) or not isinstance(profile_objectives, list):
        raise ContractValidationError("M2F-A objective tables are absent")
    source_weights = {
        str(row.get("objective_id")): float(row.get("default_weight", -1.0))
        for row in source_objectives
        if isinstance(row, Mapping)
    }
    profile_weights = {
        str(row.get("objective_id")): float(row.get("weight", -1.0))
        for row in profile_objectives
        if isinstance(row, Mapping)
    }
    if (
        len(source_weights) != 14
        or source_weights != profile_weights
        or objective_recipe.get("registry_version") != "0.1.0"
        or objective_recipe.get("objective_count") != 14
        or objective_recipe.get("weighting_policy")
        != "registered_default_weights_without_dynamic_reweighting"
        or any(
            objective_recipe.get(field) is not False
            for field in (
                "pcgrad_enabled",
                "gradnorm_enabled",
                "ema_normalization_enabled",
            )
        )
    ):
        raise ContractValidationError("M2F-A objective recipe differs")

    dataset_recipe = _mapping(payload["dataset_recipe"], "dataset recipe")
    mixture_path = _repository_file(
        dataset_recipe.get("mixture_repository_relative_path"),
        dataset_recipe.get("mixture_raw_sha256"),
        "M2F-A dataset mixture",
    )
    _repository_file(
        dataset_recipe.get("task_availability_repository_relative_path"),
        dataset_recipe.get("task_availability_raw_sha256"),
        "M2F-A task availability matrix",
    )
    camera_eligibility_path = _repository_file(
        dataset_recipe.get("camera_eligibility_repository_relative_path"),
        dataset_recipe.get("camera_eligibility_raw_sha256"),
        "M2F-A camera eligibility profile",
    )
    if (
        dataset_recipe.get("mixture_version") != "0.1.0"
        or dataset_recipe.get("policy_id") != "task_balanced_v0_1"
        or dataset_recipe.get("component_count")
        != M2FA_CONFIGURED_COMPONENT_COUNT
        or dataset_recipe.get("pilot_a_effective_component_count")
        != M2FA_EFFECTIVE_COMPONENT_COUNT
        or dataset_recipe.get("pilot_a_source_schedule_sha256")
        != M2FA_SOURCE_SCHEDULE_SHA256
        or dataset_recipe.get("pilot_a_effective_schedule_policy_id")
        != M2FA_SCHEDULE_POLICY_ID
        or dataset_recipe.get("pilot_a_excluded_components")
        != list(M2FA_EXCLUDED_COMPONENTS)
        or dataset_recipe.get(
            "pilot_a_redistribution_targets_in_occurrence_order"
        )
        != list(M2FA_REDISTRIBUTION_TARGETS)
        or dataset_recipe.get("pilot_a_exclusion_basis") != M2FA_EXCLUSION_BASIS
        or dataset_recipe.get("deterministic_seed") != M2FA_OWNER_SEED
        or dataset_recipe.get("selection_algorithm")
        != "sha256_seed_global_step_policy_draw_v1"
        or dataset_recipe.get("raw_record_proportional") is not False
        or dataset_recipe.get("padding_repetition_drop_or_stream_migration_allowed")
        is not False
    ):
        raise ContractValidationError("M2F-A dataset recipe differs")
    mixture = TypedRootMixtureScheduler.from_config(
        mixture_path,
        deterministic_seed=M2FA_OWNER_SEED,
        policy_id="task_balanced_v0_1",
    )
    probabilities = mixture.probabilities()
    if len(probabilities) != M2FA_CONFIGURED_COMPONENT_COUNT or not math.isclose(
        sum(probabilities.values()), 1.0
    ):
        raise ContractValidationError("M2F-A mixture probability surface differs")
    camera_policy = load_camera_training_eligibility_policy(camera_eligibility_path)
    camera_components = camera_policy.by_component_id
    if set(camera_components) != set(probabilities):
        raise ContractValidationError(
            "M2F-A camera-eligibility component surface differs from the mixture"
        )
    eligible_components = {
        component_id
        for component_id, row in camera_components.items()
        if row.component_training_eligible
    }
    if (
        set(probabilities) - eligible_components != set(M2FA_EXCLUDED_COMPONENTS)
        or len(eligible_components) != M2FA_EFFECTIVE_COMPONENT_COUNT
        or camera_components[M2FA_EXCLUDED_COMPONENTS[0]].camera_action
        != "exclude_component"
        or any(target not in eligible_components for target in M2FA_REDISTRIBUTION_TARGETS)
    ):
        raise ContractValidationError(
            "M2F-A effective schedule eligibility surface differs"
        )
    schedule = _schedule(mixture)
    if set(schedule) != eligible_components:
        raise ContractValidationError(
            "M2F-A Pilot A schedule does not expose every eligible frozen component"
        )

    seeds = _mapping(payload["random_seeds"], "M2F-A random seeds")
    if dict(seeds) != {
        "persistence_owner_seed": M2FA_PERSISTENCE_OWNER_SEED,
        "mixture_draw_seed": M2FA_OWNER_SEED,
        "model_initialization_seed": M2FA_MODEL_SEED,
        "diagnostic_seed_base": M2FA_DIAGNOSTIC_SEED_BASE,
        "rank_independent_step_seed_policy_id": (
            "geoproof.m2fa.rank-independent-step-seed.v1"
        ),
    }:
        raise ContractValidationError("M2F-A random-seed domains differ")

    optimizer = _mapping(payload["optimizer"], "M2F-A optimizer")
    optimizer_defaults = OptimizerConfig()
    if dict(optimizer) != {
        "optimizer_id": "adamw",
        "learning_rate": optimizer_defaults.learning_rate,
        "backbone_learning_rate": optimizer_defaults.backbone_learning_rate,
        "head_learning_rate": optimizer_defaults.head_learning_rate,
        "betas": list(optimizer_defaults.betas),
        "epsilon": optimizer_defaults.epsilon,
        "weight_decay": optimizer_defaults.weight_decay,
        "automatic_learning_rate_scaling": False,
        "gradient_accumulation_steps": 1,
    }:
        raise ContractValidationError("M2F-A AdamW defaults differ")
    scheduler = _mapping(payload["scheduler"], "M2F-A scheduler")
    schedule_defaults = ScheduleConfig()
    if dict(scheduler) != {
        "scheduler_id": "geoproof-warmup-cosine-total-step-v1",
        "schedule": schedule_defaults.schedule,
        "warmup_steps": schedule_defaults.warmup_steps,
        "total_steps": schedule_defaults.total_steps,
        "minimum_learning_rate_ratio": schedule_defaults.minimum_learning_rate_ratio,
    }:
        raise ContractValidationError("M2F-A scheduler defaults differ")

    precision = _mapping(payload["precision_and_camera"], "precision and camera")
    if dict(precision) != {
        "general_arithmetic": "bf16",
        "sensitive_operations": "existing_registered_fp32_islands",
        "distributed_backend": "xccl",
        "distributed_wrapper": "ddp",
        "fsdp_enabled": False,
        "camera_backbone": "SigLIP2-so400m-patch14-384",
        "siglip2_frozen": True,
        "camera_path_may_be_silently_disabled": False,
    }:
        raise ContractValidationError("M2F-A precision/camera recipe differs")

    ladder = _mapping(payload["pilot_ladder"], "M2F-A pilot ladder")
    pilot_a_row = _mapping(ladder.get("pilot_a"), "Pilot A")
    if (
        pilot_a_row.get("authorized") is not True
        or pilot_a_row.get("purpose") != "learning_health_preflight"
        or pilot_a_row.get("world_size") != M2FA_WORLD_SIZE
        or pilot_a_row.get("aurora_nodes") != 2
        or pilot_a_row.get("ranks_per_node") != 12
        or pilot_a_row.get("local_batch_size") != M2FA_LOCAL_BATCH_SIZE
        or pilot_a_row.get("optimizer_steps") != M2FA_OPTIMIZER_STEPS
        or pilot_a_row.get("global_batch_semantics")
        != "exact_owner_affine_uneven_w24_b1"
        or pilot_a_row.get("configured_mixture_component_count")
        != M2FA_CONFIGURED_COMPONENT_COUNT
        or pilot_a_row.get("effective_component_count")
        != M2FA_EFFECTIVE_COMPONENT_COUNT
        or pilot_a_row.get("source_schedule_sha256")
        != M2FA_SOURCE_SCHEDULE_SHA256
        or pilot_a_row.get("effective_schedule_policy_id")
        != M2FA_SCHEDULE_POLICY_ID
        or pilot_a_row.get("excluded_components")
        != list(M2FA_EXCLUDED_COMPONENTS)
        or pilot_a_row.get("redistribution_positions_zero_based")
        != list(M2FA_REDISTRIBUTION_POSITIONS)
        or pilot_a_row.get("redistribution_targets_in_occurrence_order")
        != list(M2FA_REDISTRIBUTION_TARGETS)
        or pilot_a_row.get("exclusion_basis") != M2FA_EXCLUSION_BASIS
        or pilot_a_row.get("schedule_sha256") != M2FA_EXPECTED_SCHEDULE_SHA256
        or pilot_a_row.get("checkpoint_publication_interval_optimizer_steps")
        != M2FA_CHECKPOINT_INTERVAL
        or tuple(
            pilot_a_row.get("checkpoint_publication_completed_optimizer_steps", ())
        )
        != M2FA_CHECKPOINT_STEPS
        or pilot_a_row.get("checkpoint_resume_policy")
        != M2FA_CHECKPOINT_RESUME_POLICY
        or tuple(pilot_a_row.get("checkpoint_resume_modes", ()))
        != M2FA_CHECKPOINT_RESUME_MODES
        or pilot_a_row.get("automatically_authorizes_pilot_b") is not False
    ):
        raise ContractValidationError("M2F-A Pilot A bounds differ")
    diagnostics = tuple(pilot_a_row.get("diagnostic_steps_zero_based", ()))
    gradient_steps = tuple(
        pilot_a_row.get("objective_gradient_steps_zero_based", ())
    )
    if (
        diagnostics != (0, 24, 49, 74, 99)
        or gradient_steps != (0, 49, 99)
        or not set(gradient_steps) <= set(diagnostics)
        or any(
            _mapping(ladder.get(key), key).get("authorized") is not False
            for key in ("pilot_b", "pilot_c", "pilot_d")
        )
    ):
        raise ContractValidationError("M2F-A diagnostic/continuation bounds differ")

    checkpoint_path = _repository_file(
        pilot_a_row.get("checkpoint_config_repository_relative_path"),
        pilot_a_row.get("checkpoint_config_raw_sha256"),
        "M2F-A distributed checkpoint config",
    )
    if checkpoint_path != M2FA_CHECKPOINT_CONFIG_PATH.resolve():
        raise ContractValidationError("M2F-A checkpoint config path differs")
    checkpoint_config = _load_json(
        checkpoint_path, label="M2F-A distributed checkpoint config"
    )
    checkpoint_publication = _mapping(
        checkpoint_config.get("periodic_publication"),
        "M2F-A checkpoint periodic publication",
    )
    checkpoint_resume = _mapping(
        checkpoint_config.get("resume"), "M2F-A checkpoint resume"
    )
    if (
        checkpoint_config.get("config_version") != "0.1.0"
        or checkpoint_config.get("policy_id")
        != "geoproof-m2fa-periodic-exact-resume-v1"
        or checkpoint_publication.get("world_size") != M2FA_WORLD_SIZE
        or checkpoint_publication.get("total_optimizer_steps")
        != M2FA_OPTIMIZER_STEPS
        or checkpoint_publication.get("checkpoint_interval_optimizer_steps")
        != M2FA_CHECKPOINT_INTERVAL
        or tuple(
            checkpoint_publication.get("checkpoint_completed_optimizer_steps", ())
        )
        != M2FA_CHECKPOINT_STEPS
        or checkpoint_publication.get("effective_schedule_sha256")
        != M2FA_EXPECTED_SCHEDULE_SHA256
        or checkpoint_resume.get("same_git_commit_required") is not True
        or checkpoint_resume.get("same_world_size_required") is not True
        or checkpoint_resume.get("cross_commit_resume_allowed") is not False
    ):
        raise ContractValidationError("M2F-A checkpoint contract differs")

    return M2FAProfile(
        profile_version="0.1.2",
        profile_id="geoproof-m2fa-foundation-pretraining-pilot-v0.1.2",
        raw_sha256=file_sha256(source),
        canonical_json_sha256=hashlib.sha256(canonical_json_bytes(payload)).hexdigest(),
        predecessor=MappingProxyType(dict(predecessor)),
        objective_weights=MappingProxyType(dict(sorted(source_weights.items()))),
        mixture_probabilities=MappingProxyType(dict(sorted(probabilities.items()))),
        pilot_a=M2FAPilotA(
            stage_id=M2FA_PILOT_A_STAGE_ID,
            world_size=M2FA_WORLD_SIZE,
            aurora_nodes=2,
            ranks_per_node=12,
            local_batch_size=M2FA_LOCAL_BATCH_SIZE,
            optimizer_steps=M2FA_OPTIMIZER_STEPS,
            schedule=schedule,
            schedule_sha256=M2FA_EXPECTED_SCHEDULE_SHA256,
            diagnostic_steps=diagnostics,
            objective_gradient_steps=gradient_steps,
            checkpoint_publication_interval_optimizer_steps=(
                M2FA_CHECKPOINT_INTERVAL
            ),
            checkpoint_publication_completed_optimizer_steps=(
                M2FA_CHECKPOINT_STEPS
            ),
            checkpoint_config_repository_relative_path=(
                M2FA_CHECKPOINT_CONFIG_PATH.relative_to(_ROOT).as_posix()
            ),
            checkpoint_config_raw_sha256=file_sha256(M2FA_CHECKPOINT_CONFIG_PATH),
            checkpoint_resume_policy=M2FA_CHECKPOINT_RESUME_POLICY,
            checkpoint_resume_modes=M2FA_CHECKPOINT_RESUME_MODES,
        ),
        payload=MappingProxyType(dict(payload)),
    )


def validate_m2e1_predecessor(
    path: str | Path, profile: M2FAProfile
) -> Mapping[str, object]:
    """Authenticate the final accepted M2E.1 global artifact on Aurora."""

    resolved = Path(path).resolve()
    expected = profile.predecessor
    if (
        resolved.as_posix() != expected["final_global_artifact_absolute_path"]
        or not resolved.is_file()
        or file_sha256(resolved) != expected["final_global_raw_sha256"]
    ):
        raise ContractValidationError("M2F-A M2E.1 predecessor raw identity differs")
    payload = dict(_load_json(resolved, label="M2E.1 final global artifact"))
    claimed = payload.pop("payload_sha256", None)
    selected = payload.get("selected_stage")
    git = payload.get("git")
    if (
        claimed != expected["final_global_payload_sha256"]
        or claimed != hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
        or payload.get("format_id") != "geoproof.m2e1_training_qualification.v0.2"
        or payload.get("outcome") != "pass"
        or not isinstance(selected, Mapping)
        or selected.get("stage_id") != "w24_scaled_batch_measurement"
        or selected.get("world_size") != 24
        or selected.get("optimizer_steps") != 6
        or not isinstance(git, Mapping)
        or git.get("commit_sha") != expected["final_evidence_commit_sha"]
        or payload.get("rank_count") != 24
        or payload.get("replicated_trainable_and_optimizer_state_consensus") is not True
        or payload.get("pretraining_campaign_started") is not False
        or payload.get("m2f_a_started") is not False
        or payload.get("raw_dataset_mutated") is not False
    ):
        raise ContractValidationError("M2F-A M2E.1 predecessor semantics differ")
    return {
        "milestone": "M2E.1",
        "absolute_path": resolved.as_posix(),
        "raw_sha256": expected["final_global_raw_sha256"],
        "payload_sha256": claimed,
        "git_commit_sha": git["commit_sha"],
        "job_id": expected["final_job_id"],
        "formal_closure_commit_sha": expected["closure_commit_sha"],
        "formal_closure_report_raw_sha256": expected["report_raw_sha256"],
        "accepted_and_not_modified": True,
    }


def summarize_objective_exposure(
    steps: Sequence[Mapping[str, object]],
    *,
    objective_weights: Mapping[str, float],
    total_steps: int = M2FA_OPTIMIZER_STEPS,
) -> tuple[Mapping[str, object], ...]:
    """Build the mandatory observed-distribution 14-objective table."""

    if len(steps) != total_steps or len(objective_weights) != 14:
        raise ContractValidationError("M2F-A objective exposure input differs")
    rows: dict[str, dict[str, object]] = {}
    for objective_id in sorted(objective_weights):
        observations: list[tuple[int, Mapping[str, object]]] = []
        for index, step in enumerate(steps):
            table = step.get("objective_accounting")
            if not isinstance(table, Mapping) or not isinstance(
                table.get(objective_id), Mapping
            ):
                raise ContractValidationError(
                    "M2F-A step objective accounting is incomplete"
                )
            row = table[objective_id]
            assert isinstance(row, Mapping)
            if row.get("globally_active") is True:
                observations.append((index, row))
        losses = [float(row["global_normalized_loss"]) for _, row in observations]
        weighted = [float(row["weighted_loss"]) for _, row in observations]
        if any(not math.isfinite(value) for value in (*losses, *weighted)):
            raise ContractValidationError("M2F-A objective exposure is non-finite")
        slope: float | None = None
        if len(losses) >= 2:
            xs = [float(index) for index, _ in observations]
            x_mean = sum(xs) / len(xs)
            y_mean = sum(losses) / len(losses)
            denominator = sum((value - x_mean) ** 2 for value in xs)
            slope = (
                sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, losses, strict=True))
                / denominator
                if denominator > 0.0
                else 0.0
            )
        rows[objective_id] = {
            "objective_id": objective_id,
            "registry_weight": float(objective_weights[objective_id]),
            "globally_valid_steps": len(observations),
            "total_valid_units": sum(
                int(row["global_valid_count"]) for _, row in observations
            ),
            "total_denominator": sum(
                float(row["global_denominator"]) for _, row in observations
            ),
            "mean_loss_when_valid": (
                sum(losses) / len(losses) if losses else None
            ),
            "median_loss_when_valid": median(losses) if losses else None,
            "loss_trend_slope": slope,
            "effective_weighted_contribution": sum(weighted),
            "flags": [],
        }

    positive_exposure = sorted(
        int(row["globally_valid_steps"])
        for row in rows.values()
        if int(row["globally_valid_steps"]) > 0
    )
    exposure_q1 = (
        positive_exposure[max(0, math.ceil(len(positive_exposure) * 0.25) - 1)]
        if positive_exposure
        else 0
    )
    median_exposure = median(positive_exposure) if positive_exposure else 0.0
    positive_contributions = sorted(
        abs(float(row["effective_weighted_contribution"]))
        for row in rows.values()
        if abs(float(row["effective_weighted_contribution"])) > 0.0
    )
    median_contribution = (
        median(positive_contributions) if positive_contributions else 0.0
    )
    for row in rows.values():
        count = int(row["globally_valid_steps"])
        contribution = abs(float(row["effective_weighted_contribution"]))
        flags: list[str] = []
        if count == 0:
            flags.append("inactive")
        elif count < math.ceil(0.10 * total_steps):
            flags.append("starved")
        if 0 < count < max(math.ceil(0.25 * total_steps), exposure_q1):
            flags.append("rare")
        if (
            median_exposure > 0.0
            and count > 1.5 * median_exposure
            and median_contribution > 0.0
            and contribution > 1.5 * median_contribution
        ):
            flags.append("overrepresented")
        row["flags"] = flags
    return tuple(MappingProxyType(dict(rows[key])) for key in sorted(rows))


def component_occurrence_counts(profile: M2FAProfile) -> Mapping[str, int]:
    return MappingProxyType(dict(sorted(Counter(profile.pilot_a.schedule).items())))


__all__ = [
    "DEFAULT_M2FA_PROFILE_PATH",
    "M2FA_CHECKPOINT_CONFIG_PATH",
    "M2FA_CHECKPOINT_INTERVAL",
    "M2FA_CHECKPOINT_RESUME_MODES",
    "M2FA_CHECKPOINT_RESUME_POLICY",
    "M2FA_CHECKPOINT_STEPS",
    "M2FA_CONFIGURED_COMPONENT_COUNT",
    "M2FA_EFFECTIVE_COMPONENT_COUNT",
    "M2FA_EXCLUDED_COMPONENTS",
    "M2FA_EXCLUSION_BASIS",
    "M2FA_EXPECTED_SCHEDULE_SHA256",
    "M2FA_FORMAT_ID",
    "M2FA_LOCAL_BATCH_SIZE",
    "M2FA_MANIFEST_SCHEMA_PATH",
    "M2FA_OPTIMIZER_STEPS",
    "M2FA_OWNER_SEED",
    "M2FA_PERSISTENCE_OWNER_SEED",
    "M2FA_MODEL_SEED",
    "M2FA_DIAGNOSTIC_SEED_BASE",
    "M2FA_PILOT_A_STAGE_ID",
    "M2FA_POLICY_ID",
    "M2FA_REDISTRIBUTION_POSITIONS",
    "M2FA_REDISTRIBUTION_TARGETS",
    "M2FA_SCHEDULE_POLICY_ID",
    "M2FA_SOURCE_SCHEDULE_SHA256",
    "M2FA_WORLD_SIZE",
    "M2FAPilotA",
    "M2FAProfile",
    "component_occurrence_counts",
    "load_m2fa_profile",
    "summarize_objective_exposure",
    "validate_m2e1_predecessor",
]
