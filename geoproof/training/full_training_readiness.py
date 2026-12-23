"""Fail-closed planning contract for M2F-A full-training readiness.

This module validates systems and scientific gates only.  Loading the profile
does not authorize an Aurora submission, a medium-scale pilot, or full
foundation-model training.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

from geoproof.contracts.serialization import file_sha256
from geoproof.exceptions import ContractValidationError
from geoproof.training.m2fa import (
    M2FA_LOCAL_BATCH_SIZE,
    M2FA_OPTIMIZER_STEPS,
    M2FA_WORLD_SIZE,
)


_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FULL_TRAINING_READINESS_PROFILE_PATH = (
    _ROOT / "configs/training/geoproof_m2fa_full_training_readiness_v0_1.yaml"
)
FULL_TRAINING_READINESS_PROFILE_ID = "geoproof-m2fa-full-training-readiness-v0.1"
FULL_TRAINING_READINESS_POLICY_ID = "m2fa-real-workload-warmup1-measured5-v1"
FULL_TRAINING_RETENTION_POLICY_ID = "rolling_recovery_two_plus_best_plus_last-v1"
M2FA_SCALING_RUNTIME_AUDIT_FORMAT_ID = (
    "geoproof.m2fa_full_training_scaling_runtime_audit.v0.1"
)
_M2FA_RUNNER_PATH = _ROOT / "tools/run_m2fa_pilot.py"
_M2FA_PILOT_B_PROFILE_PATH = _ROOT / "geoproof/training/m2fa_pilot_b.py"
_M2FA_W24_B2_SCALING_RUNNER_PATH = (
    _ROOT / "tools/run_m2fa_w24_b2_scaling.py"
)
_PILOT_B_OPTIMIZER_STEPS = 1000


@dataclass(frozen=True, slots=True)
class ScalingCandidate:
    candidate_id: str
    aurora_nodes: int
    world_size: int
    ranks_per_node: int
    rank_local_microbatch_size: int
    gradient_accumulation_steps: int
    nominal_global_batch_capacity: int
    role: str

    def __post_init__(self) -> None:
        for value, label in (
            (self.aurora_nodes, "Aurora nodes"),
            (self.world_size, "world size"),
            (self.ranks_per_node, "ranks per node"),
            (self.rank_local_microbatch_size, "rank-local microbatch size"),
            (self.gradient_accumulation_steps, "gradient accumulation steps"),
            (self.nominal_global_batch_capacity, "nominal global batch capacity"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ContractValidationError(f"{label} must be a positive integer")
        if self.world_size != self.aurora_nodes * self.ranks_per_node:
            raise ContractValidationError("Scaling candidate topology is inconsistent")
        expected_batch = (
            self.world_size
            * self.rank_local_microbatch_size
            * self.gradient_accumulation_steps
        )
        if self.nominal_global_batch_capacity != expected_batch:
            raise ContractValidationError(
                "Scaling candidate nominal global batch capacity is inconsistent"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "aurora_nodes": self.aurora_nodes,
            "world_size": self.world_size,
            "ranks_per_node": self.ranks_per_node,
            "rank_local_microbatch_size": self.rank_local_microbatch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "nominal_global_batch_capacity": self.nominal_global_batch_capacity,
            "role": self.role,
        }


@dataclass(frozen=True, slots=True)
class FullTrainingReadinessProfile:
    profile_version: str
    profile_id: str
    candidates: tuple[ScalingCandidate, ...]
    payload: Mapping[str, object]

    def planning_summary(self) -> Mapping[str, object]:
        scaling = _mapping(self.payload["scaling_measurement"], "scaling measurement")
        medium = _mapping(self.payload["medium_scale_pilot"], "medium-scale pilot")
        gates = _mapping(self.payload["decision_gates"], "decision gates")
        return MappingProxyType(
            {
                "format_id": "geoproof.m2fa_full_training_readiness_summary.v0.1",
                "profile_id": self.profile_id,
                "status": self.payload["status"],
                "full_training_authorized": gates["full_training_authorized"],
                "medium_scale_pilot_authorized": medium["authorized"],
                "warmup_optimizer_steps": scaling["warmup_optimizer_steps"],
                "measured_optimizer_steps": scaling["measured_optimizer_steps"],
                "scaling_candidates": [row.to_dict() for row in self.candidates],
                "checkpoint_retention_policy_id": self.payload[
                    "checkpoint_retention"
                ]["policy_id"],
                "validation_policy_id": self.payload["validation_policy"][
                    "policy_id"
                ],
                "next_gate": "execute_bounded_real_workload_scaling_measurements",
            }
        )


@dataclass(frozen=True, slots=True)
class ScalingRuntimeQualification:
    candidate_id: str
    launch_ready: bool
    topology_ready: bool
    local_microbatch_ready: bool
    gradient_accumulation_ready: bool
    bounded_measurement_schedule_ready: bool
    blockers: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "launch_ready": self.launch_ready,
            "topology_ready": self.topology_ready,
            "local_microbatch_ready": self.local_microbatch_ready,
            "gradient_accumulation_ready": self.gradient_accumulation_ready,
            "bounded_measurement_schedule_ready": (
                self.bounded_measurement_schedule_ready
            ),
            "blockers": list(self.blockers),
        }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractValidationError(message)


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} must be an object")
    return value


def _load_json(path: Path) -> Mapping[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ContractValidationError("Full-training readiness profile is unreadable") from error
    return _mapping(value, "full-training readiness profile")


def _candidate(value: object) -> ScalingCandidate:
    row = _mapping(value, "scaling candidate")
    expected = {
        "candidate_id",
        "aurora_nodes",
        "world_size",
        "ranks_per_node",
        "rank_local_microbatch_size",
        "gradient_accumulation_steps",
        "nominal_global_batch_capacity",
        "role",
    }
    _require(set(row) == expected, "Scaling candidate fields differ")
    return ScalingCandidate(**dict(row))


def load_full_training_readiness_profile(
    path: str | Path = DEFAULT_FULL_TRAINING_READINESS_PROFILE_PATH,
) -> FullTrainingReadinessProfile:
    """Load and validate the non-authorizing readiness profile."""

    payload = _load_json(Path(path).resolve())
    expected_fields = {
        "schema_version",
        "profile_version",
        "profile_id",
        "status",
        "scope",
        "accepted_diagnostic_evidence",
        "scientific_boundary",
        "planning_census",
        "scaling_measurement",
        "validation_policy",
        "checkpoint_retention",
        "finalization",
        "medium_scale_pilot",
        "decision_gates",
    }
    _require(set(payload) == expected_fields, "Readiness profile fields differ")
    _require(
        payload["schema_version"] == "geoproof.m2fa_full_training_readiness.v0.1"
        and payload["profile_version"] == "0.1.0"
        and payload["profile_id"] == FULL_TRAINING_READINESS_PROFILE_ID
        and payload["status"]
        == "owner_requested_preparation_no_training_authorization",
        "Readiness profile identity differs",
    )

    evidence = _mapping(
        payload["accepted_diagnostic_evidence"], "accepted diagnostic evidence"
    )
    _require(
        evidence.get("outcome") == "pass"
        and evidence.get("checkpoint_screen_job_id")
        == "8841115.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov"
        and evidence.get("checkpoint_screen_commit_sha")
        == "35df8d3d63e35a1ef1d5a2f2c9846dc92f9ccbae"
        and evidence.get("screened_checkpoint_steps") == [100, 140, 180, 220, 240]
        and evidence.get("selected_diagnostic_checkpoint_steps") == [220, 180]
        and evidence.get("selected_checkpoints_are_full_training_initializers")
        is False
        and evidence.get("generalization_established") is False,
        "Accepted diagnostic evidence binding differs",
    )

    boundary = _mapping(payload["scientific_boundary"], "scientific boundary")
    _require(
        boundary.get("architecture_changed") is False
        and boundary.get("objective_recipe_changed") is False
        and boundary.get("dataset_mixture_changed") is False
        and boundary.get("raw_dataset_mutation_allowed") is False
        and boundary.get("full_training_authorized") is False
        and boundary.get("deep_ood_evaluation_authorized") is False,
        "Readiness scientific boundary differs",
    )

    scaling = _mapping(payload["scaling_measurement"], "scaling measurement")
    _require(
        scaling.get("policy_id") == FULL_TRAINING_READINESS_POLICY_ID
        and scaling.get("warmup_optimizer_steps") == 1
        and scaling.get("measured_optimizer_steps") == 5
        and scaling.get("checkpoint_during_timed_window") is False
        and scaling.get("full_m2fa_forward_backward_optimizer_required") is True
        and scaling.get("separate_authenticated_checkpoint_timing_required") is True
        and scaling.get("separate_restartable_finalization_timing_required") is True,
        "Scaling measurement policy differs",
    )
    raw_candidates = scaling.get("candidates")
    _require(isinstance(raw_candidates, list), "Scaling candidates must be a list")
    candidates = tuple(_candidate(row) for row in raw_candidates)
    _require(
        tuple(row.candidate_id for row in candidates)
        == (
            "w24-b1-ga1",
            "w24-b2-ga1",
            "w24-b1-ga2",
            "w48-b1-ga1",
            "w48-b2-ga1",
        ),
        "Scaling candidate order differs",
    )
    _require(
        sum(row.nominal_global_batch_capacity == 48 for row in candidates) == 3,
        "Scaling matrix must contain three nominal-capacity-48 comparisons",
    )

    validation = _mapping(payload["validation_policy"], "validation policy")
    _require(
        validation.get("training_split_may_not_select_checkpoints") is True
        and validation.get("test_and_deep_ood_splits_untouched_until_recipe_freeze")
        is True
        and validation.get("validation_runs_as_separate_restartable_read_only_stage")
        is True
        and validation.get("validation_loss_only_selection_allowed") is False
        and validation.get("candidate_validation_intervals_optimizer_steps")
        == [250, 500, 1000],
        "Validation policy differs",
    )

    retention = _mapping(payload["checkpoint_retention"], "checkpoint retention")
    _require(
        retention.get("policy_id") == FULL_TRAINING_RETENTION_POLICY_ID
        and retention.get("rolling_recovery_generations") == 2
        and retention.get("retained_best_model_checkpoints") == 1
        and retention.get("retained_terminal_last_model_checkpoints") == 1
        and retention.get("periodic_archival_model_checkpoints") == 0
        and retention.get(
            "successor_must_be_authenticated_before_reclaiming_older_recovery_generation"
        )
        is True
        and retention.get("active_or_only_recovery_generation_may_be_deleted") is False
        and retention.get("best_or_last_checkpoint_may_be_overwritten") is False,
        "Checkpoint retention policy differs",
    )

    finalization = _mapping(payload["finalization"], "finalization")
    _require(
        finalization.get("separate_from_training_allocation") is True
        and finalization.get("read_only") is True
        and finalization.get("restartable_from_completed_rank_evidence") is True
        and finalization.get("idempotent") is True
        and finalization.get("training_reexecution_allowed") is False
        and finalization.get("checkpoint_payload_mutation_allowed") is False,
        "Finalization policy differs",
    )

    medium = _mapping(payload["medium_scale_pilot"], "medium-scale pilot")
    gates = _mapping(payload["decision_gates"], "decision gates")
    _require(
        medium.get("authorized") is False
        and medium.get("minimum_optimizer_steps") == 2000
        and medium.get("maximum_optimizer_steps") == 5000
        and medium.get("minimum_validation_events") == 5
        and medium.get("minimum_authenticated_resume_boundaries") == 2
        and medium.get("full_deep_ood_evaluation") is False
        and all(value is False for value in gates.values()),
        "Medium-pilot or decision-gate boundary differs",
    )

    return FullTrainingReadinessProfile(
        profile_version="0.1.0",
        profile_id=FULL_TRAINING_READINESS_PROFILE_ID,
        candidates=candidates,
        payload=MappingProxyType(dict(payload)),
    )


def _qualify_scaling_candidate(
    candidate: ScalingCandidate,
    *,
    bounded_measurement_schedule_ready: bool,
) -> ScalingRuntimeQualification:
    topology_ready = candidate.world_size == M2FA_WORLD_SIZE
    local_microbatch_ready = candidate.rank_local_microbatch_size in {1, 2}
    gradient_accumulation_ready = candidate.gradient_accumulation_steps == 1
    blockers: list[str] = []
    if not topology_ready:
        blockers.append("runtime_world_size_is_fixed_at_24")
    if not local_microbatch_ready:
        blockers.append("rank_local_microbatch_size_is_not_implemented")
    if not gradient_accumulation_ready:
        blockers.append("gradient_accumulation_is_not_implemented_or_qualified")
    if not bounded_measurement_schedule_ready:
        blockers.append("six_step_warmup1_measured5_profile_is_not_implemented")
    return ScalingRuntimeQualification(
        candidate_id=candidate.candidate_id,
        launch_ready=not blockers,
        topology_ready=topology_ready,
        local_microbatch_ready=local_microbatch_ready,
        gradient_accumulation_ready=gradient_accumulation_ready,
        bounded_measurement_schedule_ready=bounded_measurement_schedule_ready,
        blockers=tuple(blockers),
    )


def audit_current_scaling_runtime(
    profile: FullTrainingReadinessProfile | None = None,
) -> Mapping[str, object]:
    """Audit launchability against the current real M2F-A training runtime.

    The audit is deliberately non-authorizing. It authenticates the source
    files that establish the current W24/B1/GA1 bounds and reports every
    missing implementation separately from the scientific readiness plan.
    """

    selected = profile or load_full_training_readiness_profile()
    try:
        runner_source = _M2FA_RUNNER_PATH.read_text(encoding="utf-8")
        pilot_b_source = _M2FA_PILOT_B_PROFILE_PATH.read_text(encoding="utf-8")
        scaling_source = _M2FA_W24_B2_SCALING_RUNNER_PATH.read_text(
            encoding="utf-8"
        )
    except (OSError, UnicodeError) as error:
        raise ContractValidationError(
            "M2F-A scaling runtime source is unreadable"
        ) from error
    required_runner_markers: Sequence[str] = (
        "SequentialCanonicalMicrobatchForward",
        "advance_sequential_microbatch",
        "M2FA_SCALING_MEASUREMENT_STOP_STEP",
        "expected_world_size=M2FA_WORLD_SIZE",
    )
    _require(
        all(marker in runner_source for marker in required_runner_markers),
        "M2F-A runner bounds changed; scaling audit must be refrozen",
    )
    _require(
        "M2FA_PILOT_B_OPTIMIZER_STEPS = 1_000" in pilot_b_source,
        "M2F-A Pilot-B step bound changed; scaling audit must be refrozen",
    )
    required_scaling_markers: Sequence[str] = (
        "runtime.M2FA_LOCAL_BATCH_SIZE = 2",
        "runtime.M2FA_CHECKPOINT_STEPS = ()",
        "runtime.M2FA_SCALING_MEASUREMENT_STOP_STEP = 6",
        '"warmup_optimizer_steps": 1',
        '"measured_optimizer_steps": 5',
    )
    _require(
        all(marker in scaling_source for marker in required_scaling_markers),
        "M2F-A W24-B2 scaling runner changed; audit must be refrozen",
    )
    qualifications = tuple(
        _qualify_scaling_candidate(
            candidate,
            bounded_measurement_schedule_ready=(
                candidate.candidate_id == "w24-b2-ga1"
            ),
        )
        for candidate in selected.candidates
    )
    launch_ready = tuple(
        row.candidate_id for row in qualifications if row.launch_ready
    )
    return MappingProxyType(
        {
            "format_id": M2FA_SCALING_RUNTIME_AUDIT_FORMAT_ID,
            "profile_id": selected.profile_id,
            "audit_scope": "local_source_capability_only",
            "submission_authorized": False,
            "full_training_authorized": False,
            "current_runtime": {
                "world_size": M2FA_WORLD_SIZE,
                "rank_local_microbatch_size": M2FA_LOCAL_BATCH_SIZE,
                "qualified_scaling_rank_local_microbatch_sizes": [1, 2],
                "gradient_accumulation_steps": 1,
                "pilot_a_optimizer_steps": M2FA_OPTIMIZER_STEPS,
                "pilot_b_optimizer_steps": _PILOT_B_OPTIMIZER_STEPS,
                "runner_source_sha256": file_sha256(_M2FA_RUNNER_PATH),
                "pilot_b_profile_source_sha256": file_sha256(
                    _M2FA_PILOT_B_PROFILE_PATH
                ),
                "w24_b2_scaling_runner_source_sha256": file_sha256(
                    _M2FA_W24_B2_SCALING_RUNNER_PATH
                ),
            },
            "candidate_qualifications": [
                row.to_dict() for row in qualifications
            ],
            "launch_ready_candidate_ids": list(launch_ready),
            "implementation_order": [
                "execute_and_authenticate_w24_b2_real_workload_measurement",
                "implement_accumulation_with_no_sync_and_resume_equivalence",
                "generalize_world_size_checkpoint_ownership_and_ledger_to_w48",
                "execute_authenticated_scaling_matrix_only_after_each_gate_passes",
            ],
            "next_gate": (
                "implement_next_scaling_candidate"
                if not launch_ready
                else "request_separate_owner_approval_for_exact_aurora_submission"
            ),
        }
    )


__all__ = [
    "DEFAULT_FULL_TRAINING_READINESS_PROFILE_PATH",
    "FULL_TRAINING_READINESS_POLICY_ID",
    "FULL_TRAINING_READINESS_PROFILE_ID",
    "FULL_TRAINING_RETENTION_POLICY_ID",
    "M2FA_SCALING_RUNTIME_AUDIT_FORMAT_ID",
    "FullTrainingReadinessProfile",
    "ScalingCandidate",
    "ScalingRuntimeQualification",
    "audit_current_scaling_runtime",
    "load_full_training_readiness_profile",
]
