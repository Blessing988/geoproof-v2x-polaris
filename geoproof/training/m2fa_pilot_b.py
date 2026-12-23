"""Fail-closed exact profile support for the bounded M2F-A Pilot B trial.

Pilot B extends the accepted Pilot-A scientific recipe to the existing
1,000-step warmup boundary.  It is a fresh persistence lineage: no Pilot-A
checkpoint may be loaded, copied, or migrated.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
from types import MappingProxyType
from typing import Mapping

from geoproof.contracts.serialization import canonical_json_bytes, file_sha256
from geoproof.exceptions import ContractValidationError
from geoproof.training.m2fa import (
    M2FA_CHECKPOINT_RESUME_MODES,
    M2FA_CHECKPOINT_RESUME_POLICY,
    M2FA_CONFIGURED_COMPONENT_COUNT,
    M2FA_DIAGNOSTIC_SEED_BASE,
    M2FA_EFFECTIVE_COMPONENT_COUNT,
    M2FA_EXCLUDED_COMPONENTS,
    M2FA_LOCAL_BATCH_SIZE,
    M2FA_MODEL_SEED,
    M2FA_OWNER_SEED,
    M2FA_PERSISTENCE_OWNER_SEED,
    M2FA_REDISTRIBUTION_TARGETS,
    M2FA_SCHEDULE_POLICY_ID,
    M2FA_WORLD_SIZE,
    M2FAPilotA,
    load_m2fa_profile,
)
from geoproof.training.mixture import TypedRootMixtureScheduler


_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_M2FA_PILOT_B_PROFILE_PATH = (
    _ROOT / "configs/training/geoproof_m2fa_pilot_b_v0_1.yaml"
)
M2FA_PILOT_B_MANIFEST_SCHEMA_PATH = (
    _ROOT / "schemas/geoproof_m2fa_pilot_b_training_manifest_v0_1.schema.json"
)
M2FA_PILOT_B_CHECKPOINT_CONFIG_PATH = (
    _ROOT / "configs/training/geoproof_m2fa_pilot_b_distributed_checkpoint_v0_1.yaml"
)
M2FA_PILOT_B_FORMAT_ID = "geoproof.m2fa_training_pilot_b.v0.1"
M2FA_PILOT_B_POLICY_ID = "m2fa-pilot-b-task-balanced-w24-b1-warmup-boundary-v1"
M2FA_PILOT_B_STAGE_ID = "m2fa_pilot_b_warmup_boundary_stability_trial"
M2FA_PILOT_B_DISPOSITION = "pilot_b_warmup_boundary_stability_trial"
M2FA_PILOT_B_OPTIMIZER_STEPS = 1_000
# The historical 32,768 guard was bounded from the M2A fixture census rather
# than the Pilot-B population. Pilot-B uses the exact 512 x 512 geometric
# ceiling, so every valid in-ROI pillar is retained and overflow still fails
# closed if the geometry or configuration ever disagrees.
M2FA_PILOT_B_MAX_NONEMPTY_PILLARS = 262_144
M2FA_PILOT_B_SOURCE_SCHEDULE_SHA256 = (
    "6dea7bdd7e205ca3c1c3bbe80bee0d9e970dffd83de7afa2e4e23d57c00e7410"
)
M2FA_PILOT_B_SCHEDULE_SHA256 = (
    "963081d876baef186583905d40d2d70f6af6e8697a4e582b69744da3853daa67"
)
M2FA_PILOT_A_PREFIX_SCHEDULE_SHA256 = (
    "3f985a900750bbe1ac8615948a952997f073482b6c76eba7c044a3e7bf01dc68"
)
M2FA_PILOT_B_REDISTRIBUTION_POSITIONS = (
    29, 51, 93, 202, 249, 342, 399, 480, 550, 555, 564, 574, 606, 622,
    643, 656, 663, 681, 702, 761, 779, 821, 822, 834, 866, 941, 985,
)
M2FA_PILOT_B_DIAGNOSTIC_STEPS = (
    0, 99, 199, 299, 399, 499, 599, 699, 799, 899, 999,
)
M2FA_PILOT_B_GRADIENT_STEPS = (0, 199, 399, 599, 799, 999)
M2FA_PILOT_B_CHECKPOINT_INTERVAL = 20
M2FA_PILOT_B_CHECKPOINT_STEPS = tuple(range(20, 1_001, 20))
M2FA_PILOT_B_EXPECTED_COUNTS = MappingProxyType(
    {
        "dair_c_lidar_train": 43,
        "dair_c_multimodal_train": 31,
        "dair_i_multimodal_train": 62,
        "dair_v_multimodal_train": 46,
        "opv2v_multimodal_train": 71,
        "spd_multimodal_train": 100,
        "tfd_cooperative_train": 115,
        "tfd_single_infrastructure_train": 69,
        "tfd_single_vehicle_train": 111,
        "tumtraf_multimodal_train": 78,
        "v2v4real_lidar_train": 71,
        "v2x_real_i2i_train": 36,
        "v2x_real_ic_train": 46,
        "v2x_real_v2v_train": 33,
        "v2x_real_vc_train": 33,
        "v2xset_multimodal_train": 55,
    }
)


@dataclass(frozen=True, slots=True)
class M2FAPilotBProfile:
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
        schedule = self.payload["schedule"]
        assert isinstance(schedule, Mapping)
        predecessor = self.payload["pilot_a_predecessor"]
        assert isinstance(predecessor, Mapping)
        return {
            "m2fa_profile_version": self.profile_version,
            "m2fa_profile_id": self.profile_id,
            "m2fa_profile_raw_sha256": self.raw_sha256,
            "m2fa_profile_canonical_json_sha256": self.canonical_json_sha256,
            "m2fa_profile_repository_relative_path": (
                DEFAULT_M2FA_PILOT_B_PROFILE_PATH.relative_to(_ROOT).as_posix()
            ),
            "pilot_id": "b",
            "pilot_a_predecessor_run_id": predecessor["run_id"],
            "pilot_a_predecessor_raw_sha256": predecessor["global_raw_sha256"],
            "objective_registry_version": "0.1.0",
            "mixture_version": "0.1.0",
            "mixture_policy_id": "task_balanced_v0_1",
            "mixture_draw_seed": M2FA_OWNER_SEED,
            "persistence_owner_seed": M2FA_PERSISTENCE_OWNER_SEED,
            "model_initialization_seed": M2FA_MODEL_SEED,
            "diagnostic_seed_base": M2FA_DIAGNOSTIC_SEED_BASE,
            "configured_mixture_component_count": M2FA_CONFIGURED_COMPONENT_COUNT,
            "pilot_b_effective_component_count": M2FA_EFFECTIVE_COMPONENT_COUNT,
            "pilot_b_excluded_components": list(M2FA_EXCLUDED_COMPONENTS),
            "pilot_b_redistribution_positions_zero_based": list(
                M2FA_PILOT_B_REDISTRIBUTION_POSITIONS
            ),
            "pilot_b_redistribution_targets_round_robin": list(
                M2FA_REDISTRIBUTION_TARGETS
            ),
            "pilot_b_schedule_policy_id": M2FA_SCHEDULE_POLICY_ID,
            "source_schedule_sha256": schedule["source_schedule_sha256"],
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
            "pilot_a_checkpoint_migration_allowed": False,
        }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractValidationError(message)


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} must be an object")
    return value


def _load_json(path: Path, label: str) -> Mapping[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(f"{label} is unreadable") from error
    return _mapping(value, label)


def _repository_for_history() -> Path:
    if _ROOT.parent.name == "worktrees" and _ROOT.parent.parent.name == ".codex":
        return _ROOT.parent.parent.parent
    return _ROOT


def _git_blob(commit: str, path: str) -> bytes:
    repository = _repository_for_history()
    completed = subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={repository.as_posix()}",
            "show",
            f"{commit}:{path}",
        ],
        cwd=repository,
        check=False,
        capture_output=True,
    )
    if completed.returncode != 0:
        raise ContractValidationError(
            completed.stderr.decode("utf-8", errors="replace")
        )
    return completed.stdout


def _authenticate_git_blob(row: Mapping[str, object], label: str) -> None:
    path = row.get("repository_relative_path")
    commit = row.get("commit_sha", row.get("target_commit_sha"))
    expected = row.get("git_blob_sha256")
    _require(
        isinstance(path, str)
        and isinstance(commit, str)
        and len(commit) == 40
        and isinstance(expected, str)
        and len(expected) == 64,
        f"{label} Git binding is malformed",
    )
    _require(
        hashlib.sha256(_git_blob(commit, path)).hexdigest() == expected,
        f"{label} Git blob differs",
    )


def _build_schedule(base_profile: object) -> tuple[str, ...]:
    payload = getattr(base_profile, "payload")
    dataset_recipe = _mapping(payload["dataset_recipe"], "Pilot-A dataset recipe")
    mixture_path = _ROOT / str(dataset_recipe["mixture_repository_relative_path"])
    scheduler = TypedRootMixtureScheduler.from_config(
        mixture_path,
        deterministic_seed=M2FA_OWNER_SEED,
        policy_id="task_balanced_v0_1",
    )
    source = tuple(
        scheduler.select(step).component.component_id
        for step in range(M2FA_PILOT_B_OPTIMIZER_STEPS)
    )
    _require(
        hashlib.sha256(canonical_json_bytes(list(source))).hexdigest()
        == M2FA_PILOT_B_SOURCE_SCHEDULE_SHA256,
        "Pilot-B source schedule differs",
    )
    excluded = tuple(
        index for index, component_id in enumerate(source)
        if component_id in M2FA_EXCLUDED_COMPONENTS
    )
    _require(
        excluded == M2FA_PILOT_B_REDISTRIBUTION_POSITIONS,
        "Pilot-B excluded-component positions differ",
    )
    effective = list(source)
    for occurrence_index, position in enumerate(excluded):
        effective[position] = M2FA_REDISTRIBUTION_TARGETS[
            occurrence_index % len(M2FA_REDISTRIBUTION_TARGETS)
        ]
    _require(
        hashlib.sha256(canonical_json_bytes(effective)).hexdigest()
        == M2FA_PILOT_B_SCHEDULE_SHA256,
        "Pilot-B effective schedule differs",
    )
    _require(
        hashlib.sha256(canonical_json_bytes(effective[:100])).hexdigest()
        == M2FA_PILOT_A_PREFIX_SCHEDULE_SHA256,
        "Pilot-B first 100-step recipe prefix differs from Pilot A",
    )
    _require(
        dict(sorted(Counter(effective).items())) == dict(M2FA_PILOT_B_EXPECTED_COUNTS),
        "Pilot-B component occurrence counts differ",
    )
    return tuple(effective)


def load_m2fa_pilot_b_profile(
    path: str | Path = DEFAULT_M2FA_PILOT_B_PROFILE_PATH,
) -> M2FAPilotBProfile:
    """Load the exact owner-authorized Pilot-B warmup-boundary profile."""

    source = Path(path).resolve()
    payload = _load_json(source, "Pilot-B profile")
    expected_fields = {
        "schema_version", "profile_version", "profile_id", "status", "scope",
        "authorization", "pilot_a_predecessor", "pilot_a_recipe_basis", "runtime",
        "fresh_lineage", "scientific_recipe", "schedule", "diagnostics",
        "checkpointing", "stopping_policy", "nonclaims",
    }
    _require(set(payload) == expected_fields, "Pilot-B profile fields differ")
    _require(
        payload["schema_version"] == "geoproof.m2fa_pilot_b_profile.v0.1"
        and payload["profile_version"] == "0.1.0"
        and payload["profile_id"] == "geoproof-m2fa-pilot-b-w24-b1-n1000-v0.1"
        and payload["status"] == "owner_authorized_exact_profile_frozen"
        and payload["scope"] == "m2fa_bounded_recipe_stability_trial_not_m2f_b",
        "Pilot-B profile identity differs",
    )
    authorization = _mapping(payload["authorization"], "Pilot-B authorization")
    _authenticate_git_blob(authorization, "Pilot-B owner authorization")
    _require(
        authorization.get("decision") == "authorized_as_next_bounded_m2fa_pilot",
        "Pilot-B authorization decision differs",
    )
    basis = _mapping(payload["pilot_a_recipe_basis"], "Pilot-A recipe basis")
    _authenticate_git_blob(basis, "Pilot-A recipe basis")
    predecessor = _mapping(payload["pilot_a_predecessor"], "Pilot-A predecessor")
    for path_field, hash_field, label in (
        ("audit_repository_relative_path", "audit_git_blob_sha256", "Pilot-A audit"),
        (
            "checkpoint_erratum_repository_relative_path",
            "checkpoint_erratum_git_blob_sha256",
            "Pilot-A checkpoint erratum",
        ),
    ):
        _require(
            hashlib.sha256(
                _git_blob(str(authorization["commit_sha"]), str(predecessor[path_field]))
            ).hexdigest()
            == predecessor[hash_field],
            f"{label} Git blob differs",
        )
    _require(
        predecessor.get("outcome") == "pass"
        and predecessor.get("accepted_target_commit_sha")
        == "cfd2d886ed89b043798a1b49128de452bcd1fc31"
        and predecessor.get("run_id") == "m2fa-pilot-a-w24-b1-n100-cfd2d88",
        "Pilot-A predecessor binding differs",
    )

    runtime = _mapping(payload["runtime"], "Pilot-B runtime")
    fresh = _mapping(payload["fresh_lineage"], "Pilot-B fresh lineage")
    science = _mapping(payload["scientific_recipe"], "Pilot-B science")
    _require(
        runtime.get("stage_id") == M2FA_PILOT_B_STAGE_ID
        and runtime.get("world_size") == M2FA_WORLD_SIZE
        and runtime.get("aurora_nodes") == 2
        and runtime.get("ranks_per_node") == 12
        and runtime.get("local_batch_size") == M2FA_LOCAL_BATCH_SIZE
        and runtime.get("optimizer_steps") == M2FA_PILOT_B_OPTIMIZER_STEPS
        and runtime.get("pbs_queue") == "capacity"
        and runtime.get("pbs_select") == "select=2:ncpus=208"
        and runtime.get("pbs_walltime") == "12:00:00",
        "Pilot-B runtime bounds differ",
    )
    _require(
        fresh.get("fresh_model_optimizer_scheduler_rng_state_required") is True
        and fresh.get("pilot_a_checkpoint_reuse_or_migration_allowed") is False
        and fresh.get("cross_commit_checkpoint_resume_allowed") is False
        and fresh.get("same_commit_same_run_id_resume_required") is True
        and fresh.get("new_run_id_required") is True
        and fresh.get("new_checkpoint_root_required") is True,
        "Pilot-B fresh-lineage contract differs",
    )
    _require(
        science.get("warmup_steps") == M2FA_PILOT_B_OPTIMIZER_STEPS
        and science.get("pilot_b_ends_at_warmup_boundary") is True
        and science.get("architecture_or_interface_changed") is False
        and science.get("target_side_inference_input_allowed") is False
        and science.get("raw_dataset_mutation_allowed") is False,
        "Pilot-B scientific boundary differs",
    )

    base = load_m2fa_profile()
    effective = _build_schedule(base)
    schedule = _mapping(payload["schedule"], "Pilot-B schedule")
    _require(
        schedule.get("source_schedule_sha256") == M2FA_PILOT_B_SOURCE_SCHEDULE_SHA256
        and schedule.get("effective_schedule_sha256") == M2FA_PILOT_B_SCHEDULE_SHA256
        and tuple(schedule.get("excluded_positions_zero_based", ()))
        == M2FA_PILOT_B_REDISTRIBUTION_POSITIONS
        and schedule.get("effective_occurrence_counts")
        == dict(M2FA_PILOT_B_EXPECTED_COUNTS)
        and schedule.get("padding_repetition_drop_or_stream_migration_allowed")
        is False,
        "Pilot-B frozen schedule binding differs",
    )
    diagnostics = _mapping(payload["diagnostics"], "Pilot-B diagnostics")
    _require(
        tuple(diagnostics.get("representation_steps_zero_based", ()))
        == M2FA_PILOT_B_DIAGNOSTIC_STEPS
        and tuple(diagnostics.get("objective_gradient_steps_zero_based", ()))
        == M2FA_PILOT_B_GRADIENT_STEPS,
        "Pilot-B diagnostic cadence differs",
    )
    checkpointing = _mapping(payload["checkpointing"], "Pilot-B checkpointing")
    checkpoint_config = _load_json(
        M2FA_PILOT_B_CHECKPOINT_CONFIG_PATH, "Pilot-B checkpoint config"
    )
    publication = _mapping(
        checkpoint_config.get("periodic_publication"),
        "Pilot-B checkpoint publication",
    )
    resume = _mapping(checkpoint_config.get("resume"), "Pilot-B checkpoint resume")
    _require(
        checkpointing.get("config_repository_relative_path")
        == M2FA_PILOT_B_CHECKPOINT_CONFIG_PATH.relative_to(_ROOT).as_posix()
        and checkpointing.get("checkpoint_interval_optimizer_steps")
        == M2FA_PILOT_B_CHECKPOINT_INTERVAL
        and tuple(checkpointing.get("checkpoint_completed_optimizer_steps", ()))
        == M2FA_PILOT_B_CHECKPOINT_STEPS
        and checkpointing.get("resume_mode") == "latest-or-fresh"
        and publication.get("total_optimizer_steps")
        == M2FA_PILOT_B_OPTIMIZER_STEPS
        and tuple(publication.get("checkpoint_completed_optimizer_steps", ()))
        == M2FA_PILOT_B_CHECKPOINT_STEPS
        and publication.get("effective_schedule_sha256")
        == M2FA_PILOT_B_SCHEDULE_SHA256
        and resume.get("cross_commit_resume_allowed") is False
        and resume.get("cross_pilot_checkpoint_migration_allowed") is False,
        "Pilot-B checkpoint contract differs",
    )
    nonclaims = _mapping(payload["nonclaims"], "Pilot-B nonclaims")
    _require(
        nonclaims.get("m2f_a_closed") is False
        and nonclaims.get("m2f_b_started") is False
        and nonclaims.get("full_foundation_pretraining_started") is False,
        "Pilot-B nonclaims differ",
    )

    return M2FAPilotBProfile(
        profile_version="0.1.0",
        profile_id="geoproof-m2fa-pilot-b-w24-b1-n1000-v0.1",
        raw_sha256=file_sha256(source),
        canonical_json_sha256=hashlib.sha256(canonical_json_bytes(payload)).hexdigest(),
        predecessor=base.predecessor,
        objective_weights=base.objective_weights,
        mixture_probabilities=base.mixture_probabilities,
        pilot_a=M2FAPilotA(
            stage_id=M2FA_PILOT_B_STAGE_ID,
            world_size=M2FA_WORLD_SIZE,
            aurora_nodes=2,
            ranks_per_node=12,
            local_batch_size=M2FA_LOCAL_BATCH_SIZE,
            optimizer_steps=M2FA_PILOT_B_OPTIMIZER_STEPS,
            schedule=effective,
            schedule_sha256=M2FA_PILOT_B_SCHEDULE_SHA256,
            diagnostic_steps=M2FA_PILOT_B_DIAGNOSTIC_STEPS,
            objective_gradient_steps=M2FA_PILOT_B_GRADIENT_STEPS,
            checkpoint_publication_interval_optimizer_steps=(
                M2FA_PILOT_B_CHECKPOINT_INTERVAL
            ),
            checkpoint_publication_completed_optimizer_steps=(
                M2FA_PILOT_B_CHECKPOINT_STEPS
            ),
            checkpoint_config_repository_relative_path=(
                M2FA_PILOT_B_CHECKPOINT_CONFIG_PATH.relative_to(_ROOT).as_posix()
            ),
            checkpoint_config_raw_sha256=file_sha256(
                M2FA_PILOT_B_CHECKPOINT_CONFIG_PATH
            ),
            checkpoint_resume_policy=M2FA_CHECKPOINT_RESUME_POLICY,
            checkpoint_resume_modes=M2FA_CHECKPOINT_RESUME_MODES,
        ),
        payload=MappingProxyType(dict(payload)),
    )


def validate_pilot_a_predecessor(
    path: str | Path,
    profile: M2FAPilotBProfile,
) -> Mapping[str, object]:
    """Authenticate the accepted Pilot-A global report used by Pilot B."""

    resolved = Path(path).resolve()
    expected = _mapping(profile.payload["pilot_a_predecessor"], "Pilot-A predecessor")
    _require(
        resolved.as_posix() == expected["global_artifact_absolute_path"]
        and resolved.is_file()
        and file_sha256(resolved) == expected["global_raw_sha256"],
        "Pilot-A predecessor raw identity differs",
    )
    payload = dict(_load_json(resolved, "Pilot-A global evidence"))
    claimed = payload.pop("payload_sha256", None)
    git = payload.get("git")
    _require(
        claimed == expected["global_payload_sha256"]
        and claimed == hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
        and payload.get("format_id") == "geoproof.m2fa_training_pilot.v0.1"
        and payload.get("outcome") == "pass"
        and payload.get("optimizer_steps_executed") == 100
        and payload.get("rank_count") == 24
        and payload.get("replicated_trainable_and_optimizer_state_consensus") is True
        and payload.get("m2f_a_started") is True
        and payload.get("m2f_b_started") is False
        and payload.get("pilot_b_authorized") is False
        and payload.get("raw_dataset_mutated") is False
        and isinstance(git, Mapping)
        and git.get("commit_sha") == expected["accepted_target_commit_sha"],
        "Pilot-A predecessor semantics differ",
    )
    return {
        "milestone": "M2F-A Pilot A",
        "absolute_path": resolved.as_posix(),
        "raw_sha256": expected["global_raw_sha256"],
        "payload_sha256": claimed,
        "git_commit_sha": git["commit_sha"],
        "job_id": expected["terminal_job_id"],
        "run_id": expected["run_id"],
        "independent_erratum_audit_passed": True,
        "accepted_and_not_modified": True,
    }


__all__ = [
    "DEFAULT_M2FA_PILOT_B_PROFILE_PATH",
    "M2FA_PILOT_B_CHECKPOINT_CONFIG_PATH",
    "M2FA_PILOT_B_CHECKPOINT_INTERVAL",
    "M2FA_PILOT_B_CHECKPOINT_STEPS",
    "M2FA_PILOT_B_DIAGNOSTIC_STEPS",
    "M2FA_PILOT_B_DISPOSITION",
    "M2FA_PILOT_B_FORMAT_ID",
    "M2FA_PILOT_B_GRADIENT_STEPS",
    "M2FA_PILOT_B_MANIFEST_SCHEMA_PATH",
    "M2FA_PILOT_B_MAX_NONEMPTY_PILLARS",
    "M2FA_PILOT_B_OPTIMIZER_STEPS",
    "M2FA_PILOT_B_POLICY_ID",
    "M2FA_PILOT_B_SCHEDULE_SHA256",
    "M2FA_PILOT_B_SOURCE_SCHEDULE_SHA256",
    "M2FA_PILOT_B_STAGE_ID",
    "M2FAPilotBProfile",
    "load_m2fa_pilot_b_profile",
    "validate_pilot_a_predecessor",
]
