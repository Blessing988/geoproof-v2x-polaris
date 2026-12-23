"""Ordered W24 Model Input 1.1 correctness, stability, and resume qualification.

This is bounded validation infrastructure, not a pretraining entry point.  It
accepts the frozen correctness and checkpoint-equivalence stages in the
qualification profile, requires the immediate predecessor artifact, preserves
owner-affine persistence streams without padding or migration, and publishes
immutable rank/global JSON evidence.  Accepted Milestone 2E is never loaded or
modified.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Callable, Mapping, Sequence

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geoproof.contracts.serialization import canonical_json_bytes, file_sha256  # noqa: E402
from geoproof.exceptions import ContractValidationError  # noqa: E402
from geoproof.model_input import (  # noqa: E402
    CooperativeBatch,
    ModelInputConfig,
    build_trajectory_batch,
    collect_payload_timing,
    move_tensors,
    target_free_inference_view,
    validate_batch,
)
from geoproof.model_input.types import MODEL_INPUT_VERSION_V1_1_0  # noqa: E402
from geoproof.task_heads.supervision import (  # noqa: E402
    build_physical_task_supervision,
    build_trajectory_task_supervision,
    empty_forecast_query,
    forecast_query_from_history_windows,
    mark_history_only_trajectory_batch,
)
from geoproof.task_heads.types import (  # noqa: E402
    BatchRootType,
    HistoryOnlyTrajectoryInput,
    TargetAvailabilityCode,
)
from geoproof.training.availability import resolve_objective_masks  # noqa: E402
from geoproof.training.distributed import (  # noqa: E402
    CanonicalMicrobatchForward,
    DistributedObjectiveModel,
    EmptyLocalRankForward,
    SequentialCanonicalMicrobatchForward,
    distributed_gradient_diagnostics,
    objective_ddp_kwargs,
)
from geoproof.training.checkpoint import (  # noqa: E402
    REQUIRED_INTERFACE_IDENTITIES,
    TrainingCheckpointIdentity,
    TrainingProgress,
)
from geoproof.training.distributed_checkpoint import (  # noqa: E402
    DistributedCheckpointIdentity,
    DistributedRankShardDescriptor,
    M2E1_DISTRIBUTED_CHECKPOINT_CONFIG_VERSION,
    M2E1_DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION,
    M2E1_DISTRIBUTED_TRAINING_CONFIG_VERSION,
    M2E1_DISTRIBUTED_TRAINING_RUN_MANIFEST_VERSION,
    distributed_rank_local_rng_state_digest,
    load_distributed_checkpoint,
    publish_distributed_checkpoint_manifest,
    save_distributed_rank_shard,
    write_immutable_distributed_artifact,
)
from geoproof.training.distributed_runtime import (  # noqa: E402
    all_gather_canonical_json,
    assert_rank_digest_consensus,
    canonical_sha256,
    ddp_logging_data,
    initialize_distributed_runtime,
    sampled_parameter_digest,
    synchronize_device,
)
from geoproof.training.distributed_sampling import (  # noqa: E402
    DISTRIBUTED_SAMPLING_POLICY_ID,
    OWNER_RANK_SCHEME,
    RankLocalBatch,
    SequenceStateAction,
    SequenceStateBoundary,
    stable_owner_rank,
)
from geoproof.training.m2e1_multinode import (  # noqa: E402
    DEFAULT_M2E1_PROFILE_PATH,
    M2E1_OWNER_SEED,
    M2E1_WORLD_SIZE,
    build_m2e1_cooperative_batch,
    load_m2e1_profile,
    nonnegative_distribution_statistics,
    prepare_m2e1_training_component,
    validate_m2e1_topology,
)
from geoproof.training.optimizer import build_adamw  # noqa: E402
from geoproof.training.production_catalog import (  # noqa: E402
    DEFAULT_MIXTURE_PATH,
    TFD_TRAINING_POLICY,
)
from geoproof.training.persistence_stream import (  # noqa: E402
    PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID,
    PERSISTENCE_STREAM_CURSOR_POLICY_ID,
    PERSISTENCE_STREAM_POLICY_ID,
    PersistenceStreamKey,
    persistence_stream_owner_assignment_digest,
)
from geoproof.training.provenance import (  # noqa: E402
    PretrainedArtifactIdentity,
    SchemaIdentity,
    capture_rng_state,
    seed_reproducibly,
)
from geoproof.training.types import (  # noqa: E402
    DATASET_MIXTURE_VERSION,
    OBJECTIVE_REGISTRY_VERSION,
    TRAINING_INTERFACE_VERSION,
    OptimizerConfig,
    TrainingMaskUnit,
)
from geoproof.world_ledger.frame import (  # noqa: E402
    build_cooperative_ledger_descriptors,
    build_trajectory_ledger_descriptors,
)
from geoproof.world_ledger.snapshot import (  # noqa: E402
    load_world_ledger_snapshot,
    serialize_world_ledger_snapshot,
)
from geoproof.world_ledger.types import (  # noqa: E402
    WORLD_LEDGER_INTERFACE_VERSION,
    HypothesisLifecycleCode,
    WorldGeometryKindCode,
    WorldLedgerBatchState,
    WorldLedgerConfig,
)
from geoproof.neural.camera import (  # noqa: E402
    SIGLIP2_MODEL_ID,
    SIGLIP2_REVISION,
    SIGLIP2_WEIGHT_SHA256,
    SIGLIP2_WEIGHT_SIZE_BYTES,
)
from tools.measure_m2d_training_profiles import (  # noqa: E402
    _build_model,
    _gradient_accounting,
    _json_safe,
    _module_map,
)
from tools.validate_camera_training_activation import (  # noqa: E402
    _compact_full_state_evidence,
)
from tools.validate_camera_training_distributed import (  # noqa: E402
    _named_trainable_state,
    _objective_weights,
    _publish_json,
    _snapshot_state,
)
from tools.validate_camera_training_preflight import (  # noqa: E402
    INTENTIONALLY_MASKED_OBJECTIVES,
    MIXTURE_CONFIG,
    OBJECTIVE_CONFIG,
    TASK_MATRIX,
    _git_identity,
    _payload_root,
)
from tools.validate_m2e_distributed_training import (  # noqa: E402
    CachedPersistenceState,
    _CommTiming,
    _checkpoint_model_state,
    _checkpoint_topology,
    _load_checkpoint_model_state,
    _logical_tensor_bytes,
    _restore_persistence_cache,
    _sampler_checkpoint_state,
    _prepare_prior_state,
    _state_cache_summary,
    _timed_allreduce_hook,
    _update_sequence_cache,
)
from tools.validate_m2e1_multinode import (  # noqa: E402
    FORMAT_ID as CENSUS_FORMAT_ID,
    POLICY_ID as CENSUS_POLICY_ID,
)


LEGACY_M2E1_FORMAT_ID = "geoproof.m2e1_training_qualification.v0.1"
LEGACY_M2E1_POLICY_ID = "ordered-w24-owner-affine-empty-rank-ddp-validation-v1"
FORMAT_ID = "geoproof.m2e1_training_qualification.v0.2"
POLICY_ID = (
    "ordered-w24-owner-affine-source-grouped-empty-rank-ddp-validation-v2"
)
ASSOCIATION_REPLAY_DIAGNOSTIC_POLICY_ID = (
    "source-grouped-association-exact-w12-b2-replay-diagnostic-v1"
)
ASSOCIATION_REPLAY_SOURCE_RAW_SHA256 = (
    "44bcc511d371e7da1d51b4349490becc68240bd0dcc77f87f2d97b2b136ad802"
)
ASSOCIATION_REPLAY_SOURCE_PAYLOAD_SHA256 = (
    "703dd422086351c9066dc854f61982fcfdccf384332648e380b8325e8dda6d82"
)
ASSOCIATION_REPLAY_SOURCE_PROFILE_SHA256 = (
    "265cab75c37fc1a5e8e6f73989551519a0f74e7fa045fa612047a59e368a555b"
)
ASSOCIATION_REPLAY_SOURCE_COMMIT_SHA = (
    "6694a5b9965eca64b1a981c78bd20c2246c7954d"
)
BASE_SEED = 2_031_000
TRAINING_STAGE_IDS = (
    "w24_physical_multimodal_correctness",
    "w24_trajectory_correctness",
    "w24_mixed_component_stability",
    "w24_checkpoint_control",
    "w24_checkpoint_split_save",
    "w24_checkpoint_resume",
    "w12_strong_scaling_reference",
    "w24_strong_scaling_measurement",
    "w24_scaled_batch_measurement",
)
_PREDECESSOR_STAGE = {
    "w24_physical_multimodal_correctness": "w24_ownership_census",
    "w24_trajectory_correctness": "w24_physical_multimodal_correctness",
    "w24_mixed_component_stability": "w24_trajectory_correctness",
    "w24_checkpoint_control": "w24_mixed_component_stability",
    "w24_checkpoint_split_save": "w24_checkpoint_control",
    "w24_checkpoint_resume": "w24_checkpoint_split_save",
    "w12_strong_scaling_reference": "w24_checkpoint_resume",
    "w24_strong_scaling_measurement": "w12_strong_scaling_reference",
    "w24_scaled_batch_measurement": "w24_strong_scaling_measurement",
}
_REQUIRED_ACTIVE_OBJECTIVES = {
    "w24_physical_multimodal_correctness": frozenset(
        {"cross_modal_local_consistency"}
    ),
    "w24_trajectory_correctness": frozenset({"trajectory_forecasting"}),
    "w24_mixed_component_stability": frozenset(
        {"cross_modal_local_consistency", "trajectory_forecasting"}
    ),
    "w24_checkpoint_control": frozenset(
        {"cross_modal_local_consistency", "trajectory_forecasting"}
    ),
    "w24_checkpoint_split_save": frozenset(
        {"cross_modal_local_consistency", "trajectory_forecasting"}
    ),
    "w24_checkpoint_resume": frozenset(
        {"cross_modal_local_consistency", "trajectory_forecasting"}
    ),
    "w12_strong_scaling_reference": frozenset(
        {"cross_modal_local_consistency"}
    ),
    "w24_strong_scaling_measurement": frozenset(
        {"cross_modal_local_consistency"}
    ),
    "w24_scaled_batch_measurement": frozenset(
        {"cross_modal_local_consistency"}
    ),
}
CHECKPOINT_STAGE_IDS = frozenset(
    {
        "w24_checkpoint_control",
        "w24_checkpoint_split_save",
        "w24_checkpoint_resume",
    }
)
CHECKPOINT_CONTROL_STAGE_ID = "w24_checkpoint_control"
CHECKPOINT_SPLIT_STAGE_ID = "w24_checkpoint_split_save"
CHECKPOINT_RESUME_STAGE_ID = "w24_checkpoint_resume"
CHECKPOINT_CONFIG = (
    ROOT / "configs/training/geoproof_m2e1_distributed_checkpoint_v0_2.yaml"
)
CHECKPOINT_IDENTITY_INTERFACES = (
    ("dataset_contract", "1.5", "schemas/geoproof_dataset_contract_v1_5.schema.json"),
    ("model_input_interface", "1.1.0", "schemas/geoproof_model_input_v1_1_0.schema.json"),
    ("evidence_token_interface", "0.1.1", "schemas/geoproof_evidence_token_interface_v0_1_1.schema.json"),
    ("composed_evidence_interface", "0.1.0", "schemas/geoproof_composed_evidence_interface_v0_1.schema.json"),
    ("world_ledger_interface", "0.1.2", "schemas/geoproof_world_ledger_interface_v0_1_2.schema.json"),
    ("world_ledger_snapshot", "0.1.2", "schemas/geoproof_world_ledger_snapshot_v0_1_2.schema.json"),
    ("task_head_interface", "0.1.0", "schemas/geoproof_task_head_interface_v0_1.schema.json"),
    ("objective_registry_interface", "0.1.0", "schemas/geoproof_objective_registry_v0_1.schema.json"),
    ("training_checkpoint", "0.1.0", "schemas/geoproof_training_checkpoint_v0_1.schema.json"),
)
CHECKPOINT_SEED_DOMAIN = "geoproof.m2e1.w24_checkpoint_equivalence.v1"
CHECKPOINT_RUN_DOMAIN = "m2e1-w24-checkpoint-equivalence"
CHECKPOINT_COMPLETED_STEP = 4
CHECKPOINT_TOTAL_STEPS = 8
SCALING_STAGE_IDS = frozenset(
    {
        "w12_strong_scaling_reference",
        "w24_strong_scaling_measurement",
        "w24_scaled_batch_measurement",
    }
)
STRONG_SCALING_REFERENCE_STAGE_ID = "w12_strong_scaling_reference"
STRONG_SCALING_MEASUREMENT_STAGE_ID = "w24_strong_scaling_measurement"
SCALED_BATCH_MEASUREMENT_STAGE_ID = "w24_scaled_batch_measurement"
SCALING_TIMING_SURFACES = (
    "payload_decode",
    "batch_preparation",
    "host_to_xpu",
    "persistent_state_preparation",
    "forward",
    "backward",
    "ddp_bucket_synchronization",
    "optimizer",
    "barrier_and_straggler",
)
SCALING_MEMORY_SURFACES = (
    "xpu_allocated",
    "xpu_reserved",
    "xpu_peak_allocated",
    "host_rss",
    "persistence_cache",
    "active_world_ledger",
    "archived_generations",
    "temporary_prior_state",
    "camera_preprocessing",
)


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=TRAINING_STAGE_IDS, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--predecessor-evidence", type=Path, required=True)
    parser.add_argument("--backend", choices=("xccl",), required=True)
    parser.add_argument("--device", choices=("xpu",), required=True)
    parser.add_argument("--precision", choices=("bf16",), required=True)
    parser.add_argument("--camera-backbone", choices=("siglip2",), required=True)
    parser.add_argument("--siglip2-cache-dir", type=Path, required=True)
    parser.add_argument("--siglip2-local-files-only", action="store_true")
    parser.add_argument(
        "--diagnostic-association-replay",
        action="store_true",
        help=(
            "Replay only the exact authenticated pre-v0.1.2 W12-B2 workload; "
            "the resulting evidence is diagnostic and cannot satisfy a gate"
        ),
    )
    return parser


def _training_schedule(stage: object) -> tuple[str, ...]:
    components = tuple(stage.components)
    if len(components) == 1:
        return components * int(stage.optimizer_steps)
    if len(components) != int(stage.optimizer_steps):
        raise ContractValidationError("M2E.1 training schedule cardinality differs")
    return components


def _validate_predecessor(
    path: Path,
    *,
    profile: object,
    selected_stage_id: str,
) -> Mapping[str, object]:
    """Authenticate the immediate ordered predecessor without rewriting it."""

    expected_stage = _PREDECESSOR_STAGE[selected_stage_id]
    resolved = path.resolve()
    if not resolved.is_file():
        raise ContractValidationError("M2E.1 predecessor evidence is missing")
    try:
        parsed = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(
            "M2E.1 predecessor evidence is not valid JSON"
        ) from error
    if not isinstance(parsed, Mapping):
        raise ContractValidationError("M2E.1 predecessor must be a JSON object")
    payload = dict(parsed)
    claimed = payload.pop("payload_sha256", None)
    selected = payload.get("selected_stage")
    bound_profile = payload.get("profile")
    git = payload.get("git")
    optimizer_steps = payload.get(
        "optimizer_steps_executed", payload.get("optimizer_steps")
    )
    expected_format = (
        CENSUS_FORMAT_ID if expected_stage == "w24_ownership_census" else FORMAT_ID
    )
    expected_policy = (
        CENSUS_POLICY_ID if expected_stage == "w24_ownership_census" else POLICY_ID
    )
    predecessor_publishes_checkpoint = expected_stage == CHECKPOINT_SPLIT_STAGE_ID
    predecessor_carries_checkpoint = expected_stage in {
        CHECKPOINT_SPLIT_STAGE_ID,
        CHECKPOINT_RESUME_STAGE_ID,
    }
    if (
        not isinstance(claimed, str)
        or claimed != _canonical_sha256(payload)
        or payload.get("format_id") != expected_format
        or payload.get("policy_id") != expected_policy
        or payload.get("outcome") != "pass"
        or not isinstance(selected, Mapping)
        or selected.get("stage_id") != expected_stage
        or not isinstance(selected.get("world_size"), int)
        or not isinstance(optimizer_steps, int)
        or optimizer_steps != selected.get("optimizer_steps")
        or not isinstance(bound_profile, Mapping)
        or bound_profile.get("m2e1_profile_sha256")
        != profile.canonical_json_sha256
        or not isinstance(git, Mapping)
        or not isinstance(git.get("commit_sha"), str)
        or git.get("tracked_worktree_clean") is not True
        or payload.get("pretraining_campaign_started") is not False
        or payload.get("m2f_a_started") is not False
        or payload.get("checkpoint_published") is not predecessor_publishes_checkpoint
        or payload.get("raw_dataset_mutated") is not False
    ):
        raise ContractValidationError("M2E.1 predecessor contract differs")
    previous = profile.by_stage_id[expected_stage]
    if (
        selected.get("world_size") != previous.world_size
        or selected.get("optimizer_steps") != previous.optimizer_steps
        or selected.get("local_batch_size") != previous.local_batch_size
    ):
        raise ContractValidationError("M2E.1 predecessor stage bounds differ")
    checkpoint_binding = payload.get("checkpoint_binding")
    if predecessor_carries_checkpoint:
        if not isinstance(checkpoint_binding, Mapping):
            raise ContractValidationError(
                "M2E.1 checkpoint predecessor lacks its immutable binding"
            )
    elif checkpoint_binding is not None:
        raise ContractValidationError(
            "M2E.1 non-checkpoint predecessor fabricates a checkpoint binding"
        )
    return {
        "absolute_path": resolved.as_posix(),
        "raw_sha256": file_sha256(resolved),
        "payload_sha256": claimed,
        "stage_id": expected_stage,
        "git_commit_sha": git["commit_sha"],
        "checkpoint_binding": (
            dict(checkpoint_binding) if checkpoint_binding is not None else None
        ),
    }


def _validate_association_replay_source(path: Path) -> Mapping[str, object]:
    """Authenticate the passed v0.1 checkpoint-resume result as workload input only."""

    resolved = path.resolve()
    if not resolved.is_file() or file_sha256(resolved) != (
        ASSOCIATION_REPLAY_SOURCE_RAW_SHA256
    ):
        raise ContractValidationError(
            "M2E.1 association replay source raw identity differs"
        )
    try:
        parsed = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(
            "M2E.1 association replay source is not valid JSON"
        ) from error
    if not isinstance(parsed, Mapping):
        raise ContractValidationError(
            "M2E.1 association replay source is not an object"
        )
    payload = dict(parsed)
    claimed = payload.pop("payload_sha256", None)
    selected = payload.get("selected_stage")
    profile = payload.get("profile")
    git = payload.get("git")
    resume = payload.get("resume_equivalence")
    if (
        claimed != ASSOCIATION_REPLAY_SOURCE_PAYLOAD_SHA256
        or claimed != _canonical_sha256(payload)
        or payload.get("format_id") != LEGACY_M2E1_FORMAT_ID
        or payload.get("policy_id") != LEGACY_M2E1_POLICY_ID
        or payload.get("outcome") != "pass"
        or not isinstance(selected, Mapping)
        or selected.get("stage_id") != CHECKPOINT_RESUME_STAGE_ID
        or selected.get("world_size") != M2E1_WORLD_SIZE
        or selected.get("optimizer_steps")
        != CHECKPOINT_TOTAL_STEPS - CHECKPOINT_COMPLETED_STEP
        or selected.get("local_batch_size") != 1
        or payload.get("rank_count") != M2E1_WORLD_SIZE
        or payload.get("logical_optimizer_steps_completed")
        != CHECKPOINT_TOTAL_STEPS
        or not isinstance(profile, Mapping)
        or profile.get("m2e1_profile_version") != "0.1.0"
        or profile.get("m2e1_profile_id")
        != "geoproof-m2e1-multinode-qualification-v0.1"
        or profile.get("m2e1_profile_sha256")
        != ASSOCIATION_REPLAY_SOURCE_PROFILE_SHA256
        or not isinstance(git, Mapping)
        or git.get("commit_sha") != ASSOCIATION_REPLAY_SOURCE_COMMIT_SHA
        or git.get("tracked_worktree_clean") is not True
        or not isinstance(resume, Mapping)
        or resume.get("all_rank_equivalence_pass") is not True
        or payload.get("replicated_trainable_and_optimizer_state_consensus")
        is not True
        or payload.get("pretraining_campaign_started") is not False
        or payload.get("m2f_a_started") is not False
        or payload.get("raw_dataset_mutated") is not False
    ):
        raise ContractValidationError(
            "M2E.1 association replay source semantic identity differs"
        )
    return {
        "absolute_path": resolved.as_posix(),
        "raw_sha256": ASSOCIATION_REPLAY_SOURCE_RAW_SHA256,
        "payload_sha256": claimed,
        "stage_id": CHECKPOINT_RESUME_STAGE_ID,
        "git_commit_sha": ASSOCIATION_REPLAY_SOURCE_COMMIT_SHA,
        "source_profile_sha256": ASSOCIATION_REPLAY_SOURCE_PROFILE_SHA256,
        "checkpoint_binding": None,
        "diagnostic_workload_source_only": True,
        "formal_predecessor_accepted": False,
    }


def _component_occurrence_counts(schedule: Sequence[str]) -> Mapping[str, int]:
    return dict(sorted(Counter(schedule).items()))


def _checkpoint_execution_plan(
    profile: object, stage: object
) -> tuple[tuple[str, ...], int, int, object]:
    if stage.stage_id not in CHECKPOINT_STAGE_IDS:
        schedule = _training_schedule(stage)
        return schedule, 0, len(schedule), stage
    control = profile.by_stage_id[CHECKPOINT_CONTROL_STAGE_ID]
    schedule = _training_schedule(control)
    if len(schedule) != CHECKPOINT_TOTAL_STEPS:
        raise ContractValidationError("M2E.1 checkpoint control length differs")
    if stage.stage_id == CHECKPOINT_CONTROL_STAGE_ID:
        start, end = 0, CHECKPOINT_TOTAL_STEPS
    elif stage.stage_id == CHECKPOINT_SPLIT_STAGE_ID:
        start, end = 0, CHECKPOINT_COMPLETED_STEP
    else:
        start, end = CHECKPOINT_COMPLETED_STEP, CHECKPOINT_TOTAL_STEPS
    if tuple(stage.components) != schedule[start:end]:
        raise ContractValidationError("M2E.1 checkpoint split schedule differs")
    return schedule, start, end, control


def _checkpoint_component_cursors(
    schedule: Sequence[str], completed_steps: int, local_batch_size: int
) -> dict[str, int]:
    prior = Counter(schedule[:completed_steps])
    return {
        component_id: int(prior.get(component_id, 0)) * local_batch_size
        for component_id in sorted(set(schedule))
    }


def _checkpoint_mixture_state(
    schedule: Sequence[str], completed_steps: int
) -> Mapping[str, object]:
    if not 0 <= completed_steps <= len(schedule):
        raise ContractValidationError("M2E.1 checkpoint mixture cursor is invalid")
    return {
        "policy_id": "m2e1_frozen_eight_step_checkpoint_schedule_v1",
        "schedule_sha256": canonical_sha256(list(schedule)),
        "total_optimizer_steps": len(schedule),
        "completed_optimizer_steps": completed_steps,
        "next_component_id": (
            schedule[completed_steps] if completed_steps < len(schedule) else None
        ),
    }


def _checkpoint_scheduler_state(completed_steps: int) -> Mapping[str, object]:
    return {
        "policy_id": "m2e1_constant_optimizer_no_scheduler_v1",
        "completed_optimizer_steps": completed_steps,
        "learning_rate_schedule_changed": False,
    }


def _checkpoint_identity(
    git: Mapping[str, object], profile: object
) -> DistributedCheckpointIdentity:
    if git.get("tracked_worktree_clean") is not True:
        raise ContractValidationError("M2E.1 checkpoint Git identity is dirty")
    interfaces = tuple(
        SchemaIdentity(
            name=name,
            version=version,
            schema_repository_relative_path=path,
            schema_sha256=file_sha256(ROOT / path),
        )
        for name, version, path in CHECKPOINT_IDENTITY_INTERFACES
    )
    if tuple(item.name for item in interfaces) != REQUIRED_INTERFACE_IDENTITIES:
        raise ContractValidationError("M2E.1 checkpoint interface order differs")
    profile_relative = DEFAULT_M2E1_PROFILE_PATH.relative_to(ROOT).as_posix()
    profile_raw_sha256 = file_sha256(DEFAULT_M2E1_PROFILE_PATH)
    checkpoint_relative = CHECKPOINT_CONFIG.relative_to(ROOT).as_posix()
    training = TrainingCheckpointIdentity(
        architecture_config_repository_relative_path=profile_relative,
        architecture_config_sha256=profile_raw_sha256,
        training_interface_version=TRAINING_INTERFACE_VERSION,
        precision_policy_id="geoproof-m2e1-xpu-bf16-fp32-islands-v1",
        interfaces=interfaces,
        objective_registry_version=OBJECTIVE_REGISTRY_VERSION,
        objective_registry_config_repository_relative_path=(
            OBJECTIVE_CONFIG.relative_to(ROOT).as_posix()
        ),
        objective_registry_config_sha256=file_sha256(OBJECTIVE_CONFIG),
        dataset_mixture_version=DATASET_MIXTURE_VERSION,
        dataset_mixture_config_repository_relative_path=(
            MIXTURE_CONFIG.relative_to(ROOT).as_posix()
        ),
        dataset_mixture_config_sha256=file_sha256(MIXTURE_CONFIG),
        git_commit_sha=str(git["commit_sha"]),
        git_dirty=False,
        repository_identity="GeoProof-V2X",
        pretrained_artifacts=(
            PretrainedArtifactIdentity(
                artifact_id=SIGLIP2_MODEL_ID,
                revision=SIGLIP2_REVISION,
                content_sha256=SIGLIP2_WEIGHT_SHA256,
                size_bytes=SIGLIP2_WEIGHT_SIZE_BYTES,
            ),
        ),
    )
    return DistributedCheckpointIdentity(
        training=training,
        distributed_training_manifest_schema=SchemaIdentity(
            name="distributed_training_manifest",
            version=M2E1_DISTRIBUTED_TRAINING_RUN_MANIFEST_VERSION,
            schema_repository_relative_path=(
                "schemas/geoproof_m2e1_training_manifest_v0_2.schema.json"
            ),
            schema_sha256=file_sha256(
                ROOT
                / "schemas/geoproof_m2e1_training_manifest_v0_2.schema.json"
            ),
        ),
        distributed_training_config_repository_relative_path=profile_relative,
        distributed_training_config_sha256=profile_raw_sha256,
        distributed_checkpoint_manifest_schema=SchemaIdentity(
            name="distributed_checkpoint_manifest",
            version=M2E1_DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION,
            schema_repository_relative_path=(
                "schemas/geoproof_distributed_checkpoint_manifest_v0_2.schema.json"
            ),
            schema_sha256=file_sha256(
                ROOT
                / "schemas/geoproof_distributed_checkpoint_manifest_v0_2.schema.json"
            ),
        ),
        distributed_checkpoint_schema=SchemaIdentity(
            name="distributed_checkpoint",
            version="0.1.0",
            schema_repository_relative_path=(
                "schemas/geoproof_distributed_checkpoint_v0_1.schema.json"
            ),
            schema_sha256=file_sha256(
                ROOT / "schemas/geoproof_distributed_checkpoint_v0_1.schema.json"
            ),
        ),
        distributed_checkpoint_config_repository_relative_path=checkpoint_relative,
        distributed_checkpoint_config_sha256=file_sha256(CHECKPOINT_CONFIG),
        distributed_training_config_version=(
            M2E1_DISTRIBUTED_TRAINING_CONFIG_VERSION
        ),
        distributed_checkpoint_config_version=(
            M2E1_DISTRIBUTED_CHECKPOINT_CONFIG_VERSION
        ),
    )


def _checkpoint_ownership_state(
    prepared_by_component: Mapping[str, object],
    *,
    device: torch.device,
) -> Mapping[str, object]:
    catalog_digests: dict[str, str] = {}
    stream_keys: set[PersistenceStreamKey] = set()
    for component_id in sorted(prepared_by_component):
        local_payloads = [
            dict(reference.canonical_payload())
            for reference in prepared_by_component[component_id].local_refs
        ]
        gathered = all_gather_canonical_json(
            {
                "rank": dist.get_rank(),
                "component_id": component_id,
                "references": local_payloads,
            },
            device=device,
        )
        if [int(row["rank"]) for row in gathered] != list(range(dist.get_world_size())):
            raise ContractValidationError("M2E.1 checkpoint catalog ranks differ")
        flattened: list[Mapping[str, object]] = []
        sample_uids: set[str] = set()
        for row in gathered:
            if row.get("component_id") != component_id or not isinstance(
                row.get("references"), list
            ):
                raise ContractValidationError(
                    "M2E.1 checkpoint catalog component differs"
                )
            owner_rank = int(row["rank"])
            for payload in row["references"]:
                if not isinstance(payload, Mapping):
                    raise ContractValidationError(
                        "M2E.1 checkpoint catalog row is malformed"
                    )
                uid = payload.get("sample_uid")
                key_payload = payload.get("persistence_stream_key")
                if not isinstance(uid, str) or not isinstance(key_payload, Mapping):
                    raise ContractValidationError(
                        "M2E.1 checkpoint catalog identity is malformed"
                    )
                key = PersistenceStreamKey.from_payload(key_payload)
                if uid in sample_uids or stable_owner_rank(
                    key,
                    world_size=dist.get_world_size(),
                    owner_seed=M2E1_OWNER_SEED,
                ) != owner_rank:
                    raise ContractValidationError(
                        "M2E.1 checkpoint catalog ownership or uniqueness differs"
                    )
                sample_uids.add(uid)
                stream_keys.add(key)
                flattened.append(dict(payload))
        ordered = sorted(
            flattened,
            key=lambda row: canonical_json_bytes(row),
        )
        catalog_digests[component_id] = canonical_sha256(ordered)
    owner_rows = [
        {
            "persistence_stream_key": key.canonical_payload(),
            "owner_rank": stable_owner_rank(
                key,
                world_size=dist.get_world_size(),
                owner_seed=M2E1_OWNER_SEED,
            ),
        }
        for key in sorted(stream_keys)
    ]
    return {
        "persistence_stream_policy_id": PERSISTENCE_STREAM_POLICY_ID,
        "ownership_policy_id": OWNER_RANK_SCHEME,
        "owner_seed": M2E1_OWNER_SEED,
        "order_seed": BASE_SEED,
        "world_size": dist.get_world_size(),
        "catalog_digests": dict(sorted(catalog_digests.items())),
        "stream_owners": owner_rows,
        "stream_owner_assignment_digest": (
            persistence_stream_owner_assignment_digest(owner_rows)
        ),
    }


def _checkpoint_cache_identity(
    state_cache: Mapping[PersistenceStreamKey, CachedPersistenceState],
) -> list[Mapping[str, object]]:
    return [
        {
            "persistence_stream_key": key.canonical_payload(),
            "current_cursor": cached.current_cursor,
            "last_chronological_index": cached.chronological_index,
            "canonical_snapshot_sha256": hashlib.sha256(
                cached.canonical_snapshot
            ).hexdigest(),
            "canonical_snapshot_size_bytes": len(cached.canonical_snapshot),
        }
        for key, cached in sorted(state_cache.items())
    ]


def _checkpoint_snapshot_bytes(
    state_cache: Mapping[PersistenceStreamKey, CachedPersistenceState],
    *,
    ledger_config: object,
    device: torch.device,
) -> bytes:
    states = []
    for key, cached in sorted(state_cache.items()):
        if cached.persistence_stream_key != key:
            raise ContractValidationError("M2E.1 checkpoint cache key differs")
        loaded = load_world_ledger_snapshot(
            cached.canonical_snapshot, ledger_config, device=device
        )
        if len(loaded.states) != 1:
            raise ContractValidationError(
                "M2E.1 checkpoint cache entry is not singular"
            )
        state = loaded.states[0]
        if (state.dataset_id, state.split, state.sequence_uid) != (
            key.dataset_id,
            key.split,
            key.native_sequence_uid,
        ):
            raise ContractValidationError(
                "M2E.1 checkpoint cache native identity differs"
            )
        states.append(state)
    payload = serialize_world_ledger_snapshot(
        WorldLedgerBatchState(
            interface_version=WORLD_LEDGER_INTERFACE_VERSION,
            states=tuple(states),
        )
    )
    load_world_ledger_snapshot(payload, ledger_config, device=device)
    return payload


def _world_snapshot_diagnostic_rows(
    payload: bytes,
    *,
    ledger_config: WorldLedgerConfig,
    device: torch.device,
) -> list[Mapping[str, object]]:
    """Summarize immutable post-step state without changing recurrence."""

    loaded = load_world_ledger_snapshot(payload, ledger_config, device=device)
    rows: list[Mapping[str, object]] = []
    for state in loaded.states:
        lifecycle_counts: Counter[str] = Counter()
        age_step_counts: Counter[int] = Counter()
        geometry_kind_counts: Counter[str] = Counter()
        for slot, uid in enumerate(state.slot_uid_table):
            if uid is None:
                continue
            for local in range(ledger_config.hypothesis_capacity):
                if not bool(state.hypothesis_valid[slot, local].item()):
                    continue
                lifecycle = HypothesisLifecycleCode(
                    int(state.lifecycle[slot, local].item())
                )
                lifecycle_counts[lifecycle.name] += 1
                age_step_counts[int(state.age_steps[slot, local].item())] += 1
                if lifecycle is not HypothesisLifecycleCode.TERMINATED:
                    geometry_kind = WorldGeometryKindCode(
                        int(state.geometry.kind[slot, local].item())
                    )
                    geometry_kind_counts[geometry_kind.name] += 1
        current_event_counts = Counter(
            item.event.name
            for item in state.support_graph.update_events
            if item.step_index == state.step_index
        )
        rows.append(
            {
                "dataset_id": state.dataset_id,
                "sequence_uid": state.sequence_uid,
                "ledger_step_index": state.step_index,
                "latest_ordinal_index": state.latest_ordinal_index,
                "occupied_slot_count": sum(
                    uid is not None for uid in state.slot_uid_table
                ),
                "valid_hypothesis_count": int(
                    state.hypothesis_valid.sum().item()
                ),
                "lifecycle_counts": dict(sorted(lifecycle_counts.items())),
                "hypothesis_age_step_counts": {
                    str(key): value for key, value in sorted(age_step_counts.items())
                },
                "active_geometry_kind_counts": dict(
                    sorted(geometry_kind_counts.items())
                ),
                "current_step_event_counts": dict(
                    sorted(current_event_counts.items())
                ),
                "retired_entity_count": len(state.retired_entities),
                "retired_generation_count": state.retired_generation_count,
                "slot_reuse_count": state.slot_reuse_count,
            }
        )
    return rows


def _checkpoint_paths(git: Mapping[str, object]) -> tuple[str, Path, str]:
    commit = str(git["commit_sha"])
    run_id = f"{CHECKPOINT_RUN_DOMAIN}-{commit[:12]}"
    relative_root = f"logs/experiments/m2e1/.checkpoints/{run_id}"
    checkpoint_root = (ROOT / relative_root).resolve()
    if not checkpoint_root.is_relative_to(ROOT.resolve()):
        raise ContractValidationError("M2E.1 checkpoint root escapes the repository")
    return run_id, checkpoint_root, relative_root


def _rank_local_batch(
    *,
    batch_index: int,
    references: Sequence[object],
    previous_indices: dict[object, int],
) -> RankLocalBatch:
    boundaries: list[SequenceStateBoundary] = []
    for reference in references:
        key = reference.persistence_stream_key
        previous = previous_indices.get(key)
        current = int(reference.chronological_index)
        if previous is not None and current <= previous:
            raise ContractValidationError(
                "M2E.1 persistence stream is not strictly chronological"
            )
        boundaries.append(
            SequenceStateBoundary(
                sample_uid=reference.sample_uid,
                persistence_stream_key=key,
                chronological_index=current,
                action=(
                    SequenceStateAction.RESET
                    if previous is None
                    else SequenceStateAction.CONTINUE
                ),
                previous_chronological_index=previous,
            )
        )
        previous_indices[key] = current
    return RankLocalBatch(
        batch_index=batch_index,
        samples=tuple(references),
        state_boundaries=tuple(boundaries),
    )


def _prepared_references_for_step(
    prepared: object,
    *,
    step_index: int,
    cursor: int,
    local_batch_size: int,
    optimizer_steps: int,
) -> tuple[tuple[object, ...], int]:
    """Select a runtime step while preserving explicit empty virtual lanes."""

    preparation = prepared.preparation
    plan = preparation.get("rank_local_step_sample_uids")
    plan_digest = preparation.get(
        "rank_local_step_sample_uids_canonical_sha256"
    )
    if plan is None:
        plan = preparation.get("strong_scaling_step_sample_uids")
        plan_digest = preparation.get(
            "strong_scaling_step_sample_uids_canonical_sha256"
        )
    if plan is None:
        return (
            tuple(prepared.local_refs[cursor : cursor + local_batch_size]),
            cursor + local_batch_size,
        )
    if (
        not isinstance(plan, list)
        or len(plan) != optimizer_steps
        or any(
            not isinstance(row, list)
            or len(row) > local_batch_size
            or len(row) != len(set(row))
            or any(not isinstance(uid, str) or not uid for uid in row)
            for row in plan
        )
        or plan_digest != hashlib.sha256(canonical_json_bytes(plan)).hexdigest()
    ):
        raise ContractValidationError(
            "M2E.1 rank-local runtime step plan differs"
        )
    flattened = [uid for row in plan for uid in row]
    references_by_uid = {
        reference.sample_uid: reference for reference in prepared.local_refs
    }
    if (
        flattened != [reference.sample_uid for reference in prepared.local_refs]
        or len(flattened) != len(set(flattened))
        or set(flattened) != set(references_by_uid)
    ):
        raise ContractValidationError(
            "M2E.1 rank-local runtime reference closure differs"
        )
    selected_uids = plan[step_index]
    selected = tuple(references_by_uid[uid] for uid in selected_uids)
    if len({reference.persistence_stream_key for reference in selected}) != len(
        selected
    ):
        raise ContractValidationError(
            "M2E.1 rank-local runtime step reuses a persistent stream"
        )
    return selected, cursor


def _prepared_microbatch_references_for_step(
    prepared: object,
    *,
    step_index: int,
    cursor: int,
    local_batch_size: int,
    optimizer_steps: int,
) -> tuple[tuple[tuple[object, ...], ...], int]:
    """Resolve one logical step into one or more stream-unique microbatches."""

    preparation = prepared.preparation
    plan = preparation.get("rank_local_sequential_microbatch_sample_uids")
    if plan is None:
        selected, next_cursor = _prepared_references_for_step(
            prepared,
            step_index=step_index,
            cursor=cursor,
            local_batch_size=local_batch_size,
            optimizer_steps=optimizer_steps,
        )
        return (selected,), next_cursor
    if (
        not isinstance(plan, list)
        or len(plan) != optimizer_steps
        or local_batch_size != 2
        or any(
            not isinstance(step, list)
            or len(step) != local_batch_size
            or any(
                not isinstance(row, list)
                or len(row) > 1
                or len(row) != len(set(row))
                or any(not isinstance(uid, str) or not uid for uid in row)
                for row in step
            )
            for step in plan
        )
        or preparation.get(
            "rank_local_sequential_microbatch_sample_uids_canonical_sha256"
        )
        != hashlib.sha256(canonical_json_bytes(plan)).hexdigest()
        or preparation.get("rank_local_microbatch_size") != 1
        or preparation.get("rank_local_microbatches_per_optimizer_step")
        != local_batch_size
        or preparation.get("rank_local_microbatch_stream_uniqueness_enforced")
        is not True
    ):
        raise ContractValidationError(
            "M2E.1 sequential runtime microbatch plan differs"
        )
    flattened = [uid for step in plan for row in step for uid in row]
    references_by_uid = {
        reference.sample_uid: reference for reference in prepared.local_refs
    }
    if (
        flattened != [reference.sample_uid for reference in prepared.local_refs]
        or len(flattened) != len(set(flattened))
        or set(flattened) != set(references_by_uid)
    ):
        raise ContractValidationError(
            "M2E.1 sequential runtime reference closure differs"
        )
    selected = tuple(
        tuple(references_by_uid[uid] for uid in row)
        for row in plan[step_index]
    )
    if any(
        len({reference.persistence_stream_key for reference in row}) != len(row)
        for row in selected
    ):
        raise ContractValidationError(
            "M2E.1 sequential runtime microbatch reuses a persistent stream"
        )
    local_count = sum(len(row) for row in selected)
    if local_count < 0 or local_count > local_batch_size:
        raise ContractValidationError(
            "M2E.1 sequential runtime owner lane exceeds its capacity"
        )
    return selected, cursor


def _disabled_objective_overrides(
    prepared: object, sample_uids: Sequence[str]
) -> Mapping[str, Mapping[str, TargetAvailabilityCode]]:
    disabled = prepared.preparation.get("camera_training_disabled_objectives", ())
    if not isinstance(disabled, (tuple, list)) or any(
        not isinstance(value, str) or not value for value in disabled
    ):
        raise ContractValidationError("M2E.1 disabled-objective policy is malformed")
    return {
        uid: {
            objective_id: TargetAvailabilityCode.NOT_APPLICABLE
            for objective_id in disabled
        }
        for uid in sample_uids
        if disabled
    }


def _target_free_evidence(batch: object, supervision: object) -> Mapping[str, object]:
    sample_uids = tuple(supervision.sample_uids)
    if isinstance(batch, CooperativeBatch):
        projected = target_free_inference_view(batch)
        if (
            not isinstance(projected, CooperativeBatch)
            or projected.identity.interface_version != MODEL_INPUT_VERSION_V1_1_0
            or projected.identity.sample_uids != sample_uids
            or projected.objects.valid.numel() != 0
            or projected.objects.canonical_uid_table
            or projected.ontology.observed_mappings
        ):
            raise ContractValidationError(
                "M2E.1 physical target-free projection differs"
            )
        detection = getattr(supervision, "detection", None)
        return {
            "model_input_interface_version": MODEL_INPUT_VERSION_V1_1_0,
            "root_type": BatchRootType.COOPERATIVE_PHYSICAL.value,
            "sample_uids": list(sample_uids),
            "full_batch_target_object_row_count": int(
                batch.objects.valid.sum().item()
            ),
            "projected_inference_object_row_count": 0,
            "projected_observed_ontology_mapping_count": 0,
            "loss_side_detection_target_count": (
                int(detection.target_count) if detection is not None else 0
            ),
            "future_target_rows_entering_m2a": 0,
            "ground_truth_identity_used_as_inference_or_association_input": False,
            "policy": "model_input_v1_1_target_free_projection_v1",
        }
    if isinstance(batch, HistoryOnlyTrajectoryInput):
        if (
            batch.sample_uids != sample_uids
            or any(batch.future_timestamp_indices)
            or any(
                selected != history
                for selected, history in zip(
                    batch.selected_timestamp_indices,
                    batch.history_timestamp_indices,
                    strict=True,
                )
            )
        ):
            raise ContractValidationError("M2E.1 trajectory input is not history-only")
        forecasting = getattr(supervision, "forecasting", None)
        return {
            "model_input_interface_version": MODEL_INPUT_VERSION_V1_1_0,
            "root_type": BatchRootType.TRAJECTORY_NATIVE.value,
            "sample_uids": list(sample_uids),
            "selected_history_timestamp_count": sum(
                len(indices) for indices in batch.history_timestamp_indices
            ),
            "excluded_future_timestamp_count": sum(
                len(indices) for indices in batch.excluded_future_timestamp_indices
            ),
            "future_target_rows_entering_m2a": 0,
            "loss_side_forecast_target_count": (
                int(forecasting.target_count) if forecasting is not None else 0
            ),
            "ground_truth_identity_used_as_inference_or_association_input": False,
            "policy": "model_input_v1_1_history_only_trajectory_boundary_v1",
        }
    raise ContractValidationError("M2E.1 target-free batch type is unknown")


def _prepare_inputs(
    prepared: object,
    references: Sequence[object],
    *,
    dataset_root: Path,
    objective_ids: Sequence[str],
    physical_batch_builder: Callable[..., object] | None = None,
) -> tuple[object, tuple[object, ...], object, object, Mapping[str, object]]:
    started = time.perf_counter()
    cpu_started = time.process_time()
    sample_uids = tuple(str(item.sample_uid) for item in references)
    if not sample_uids or len(sample_uids) != len(set(sample_uids)):
        raise ContractValidationError("M2E.1 local sample identities differ")
    split = str(references[0].split)
    if any(str(item.split) != split for item in references):
        raise ContractValidationError("M2E.1 local batch mixes splits")
    overrides = _disabled_objective_overrides(prepared, sample_uids)
    if prepared.root_type is BatchRootType.COOPERATIVE_PHYSICAL:
        windows = tuple(prepared.local_rows[uid] for uid in sample_uids)
        dataset_ids = {
            scene.provenance.dataset.dataset_id
            for window in windows
            for scene in window.scenes
            if scene is not None
        }
        if len(dataset_ids) != 1:
            raise ContractValidationError("M2E.1 physical dataset identity differs")
        dataset_id = next(iter(dataset_ids))
        with collect_payload_timing() as payload_timing:
            selected_builder = (
                build_m2e1_cooperative_batch
                if physical_batch_builder is None
                else physical_batch_builder
            )
            batch = selected_builder(
                prepared,
                dataset_roots={
                    dataset_id: _payload_root(prepared.component_id, dataset_root)
                },
                sample_uids=sample_uids,
            )
        descriptors = build_cooperative_ledger_descriptors(windows, batch)
        masks = resolve_objective_masks(
            task_matrix_path=TASK_MATRIX,
            mixture_path=MIXTURE_CONFIG,
            objective_registry_path=OBJECTIVE_CONFIG,
            component_id=prepared.component_id,
            split=split,
            sample_uids=sample_uids,
            intentionally_masked_objectives=INTENTIONALLY_MASKED_OBJECTIVES,
            sample_overrides=overrides,
        )
        supervision = build_physical_task_supervision(
            batch,
            descriptors,
            windows=windows,
            native_availability=masks.native_availability,
            training_mask=masks.training_mask,
        )
        query = empty_forecast_query(batch_size=len(sample_uids))
        payload_timing_evidence: Mapping[str, object] = (
            payload_timing.snapshot().to_dict()
        )
    elif prepared.root_type is BatchRootType.TRAJECTORY_NATIVE:
        pairs = tuple(prepared.local_rows[uid] for uid in sample_uids)
        histories = tuple(pair[0] for pair in pairs)
        futures = tuple(pair[1] for pair in pairs)
        config = ModelInputConfig(trajectory_window=TFD_TRAINING_POLICY)
        history_batch = build_trajectory_batch(histories, config=config)
        future_batch = build_trajectory_batch(futures, config=config)
        validate_batch(history_batch)
        validate_batch(future_batch)
        if (
            history_batch.identity.interface_version != MODEL_INPUT_VERSION_V1_1_0
            or future_batch.identity.interface_version != MODEL_INPUT_VERSION_V1_1_0
        ):
            raise ContractValidationError("M2E.1 trajectory batch is not Model Input 1.1")
        descriptors = build_trajectory_ledger_descriptors(histories, history_batch)
        masks = resolve_objective_masks(
            task_matrix_path=TASK_MATRIX,
            mixture_path=MIXTURE_CONFIG,
            objective_registry_path=OBJECTIVE_CONFIG,
            component_id=prepared.component_id,
            split=split,
            sample_uids=sample_uids,
            intentionally_masked_objectives=INTENTIONALLY_MASKED_OBJECTIVES,
            sample_overrides=overrides,
        )
        supervision = build_trajectory_task_supervision(
            history_batch,
            future_batch,
            native_availability=masks.native_availability,
            training_mask=masks.training_mask,
        )
        query = forecast_query_from_history_windows(histories)
        batch = mark_history_only_trajectory_batch(history_batch, histories)
        payload_timing_evidence = {
            "format": "trajectory_tensorization_has_no_deferred_payload_reads",
            "stages": {},
        }
    else:
        raise ContractValidationError("M2E.1 component root type is unknown")
    if set(masks.native_availability) != set(objective_ids):
        raise ContractValidationError("M2E.1 objective registry surface differs")
    separation = _target_free_evidence(batch, supervision)
    return (
        batch,
        tuple(descriptors),
        supervision,
        query,
        {
            "wall_seconds": time.perf_counter() - started,
            "main_process_cpu_seconds": max(0.0, time.process_time() - cpu_started),
            "payload_timing": payload_timing_evidence,
            "target_free_inference": separation,
        },
    )


def _combine_microbatch_input_evidence(
    rows: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    """Combine ordered input preparation without hiding repeated payload work."""

    selected = tuple(rows)
    if len(selected) < 2:
        raise ContractValidationError(
            "M2E.1 sequential input evidence requires multiple microbatches"
        )
    payloads = tuple(row.get("payload_timing") for row in selected)
    if any(
        not isinstance(payload, Mapping)
        or not isinstance(payload.get("stages"), Mapping)
        for payload in payloads
    ):
        raise ContractValidationError(
            "M2E.1 sequential payload timing evidence is malformed"
        )
    first_payload = payloads[0]
    assert isinstance(first_payload, Mapping)
    first_stages = first_payload["stages"]
    assert isinstance(first_stages, Mapping)
    stage_names = set(first_stages)
    combined_stages: dict[str, Mapping[str, int]] = {}
    for stage_name in sorted(stage_names):
        stage_rows = tuple(
            payload["stages"][stage_name]  # type: ignore[index]
            for payload in payloads
            if isinstance(payload, Mapping)
        )
        metric_names = set(stage_rows[0]) if isinstance(stage_rows[0], Mapping) else set()
        if (
            any(
                not isinstance(payload, Mapping)
                or payload.get("format") != first_payload.get("format")
                or set(payload.get("stages", {})) != stage_names
                for payload in payloads
            )
            or not metric_names
            or any(
                not isinstance(stage, Mapping)
                or set(stage) != metric_names
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                    for value in stage.values()
                )
                for stage in stage_rows
            )
        ):
            raise ContractValidationError(
                "M2E.1 sequential payload timing stage differs"
            )
        combined_stages[stage_name] = {
            metric: sum(int(stage[metric]) for stage in stage_rows)
            for metric in sorted(metric_names)
        }

    combined_payload: dict[str, object] = {
        key: value
        for key, value in first_payload.items()
        if key not in {"stages", "decoded_payload_count", "raw_file_hash_bytes_read"}
    }
    combined_payload["stages"] = combined_stages
    for field in ("decoded_payload_count", "raw_file_hash_bytes_read"):
        values = tuple(payload.get(field) for payload in payloads)
        if all(isinstance(value, Mapping) for value in values):
            keys = set(values[0])  # type: ignore[arg-type]
            if any(set(value) != keys for value in values if isinstance(value, Mapping)):
                raise ContractValidationError(
                    "M2E.1 sequential payload count surface differs"
                )
            combined_payload[field] = {
                key: sum(int(value[key]) for value in values)  # type: ignore[index]
                for key in sorted(keys)
            }
        elif any(value is not None for value in values):
            raise ContractValidationError(
                "M2E.1 sequential payload count evidence differs"
            )

    target_rows = tuple(row.get("target_free_inference") for row in selected)
    if any(not isinstance(row, Mapping) for row in target_rows):
        raise ContractValidationError(
            "M2E.1 sequential target-free evidence is malformed"
        )
    first_target = target_rows[0]
    assert isinstance(first_target, Mapping)
    if any(
        set(row) != set(first_target)
        for row in target_rows
        if isinstance(row, Mapping)
    ):
        raise ContractValidationError(
            "M2E.1 sequential target-free evidence surface differs"
        )
    combined_target: dict[str, object] = {}
    for field, first_value in first_target.items():
        values = tuple(row[field] for row in target_rows if isinstance(row, Mapping))
        if field == "sample_uids":
            if any(not isinstance(value, list) for value in values):
                raise ContractValidationError(
                    "M2E.1 sequential target-free sample identities differ"
                )
            combined = [uid for value in values for uid in value]
            if len(combined) != len(set(combined)):
                raise ContractValidationError(
                    "M2E.1 sequential target-free samples are duplicated"
                )
            combined_target[field] = combined
        elif isinstance(first_value, (int, float)) and not isinstance(
            first_value, bool
        ):
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                for value in values
            ):
                raise ContractValidationError(
                    "M2E.1 sequential target-free count differs"
                )
            combined_target[field] = sum(values)
        elif any(value != first_value for value in values):
            raise ContractValidationError(
                "M2E.1 sequential target-free policy differs"
            )
        else:
            combined_target[field] = first_value

    wall_seconds = sum(float(row.get("wall_seconds", -1.0)) for row in selected)
    cpu_seconds = sum(
        float(row.get("main_process_cpu_seconds", -1.0)) for row in selected
    )
    if any(
        not math.isfinite(value) or value < 0.0
        for value in (wall_seconds, cpu_seconds)
    ):
        raise ContractValidationError(
            "M2E.1 sequential input duration differs"
        )
    return {
        "wall_seconds": wall_seconds,
        "main_process_cpu_seconds": cpu_seconds,
        "payload_timing": combined_payload,
        "target_free_inference": combined_target,
        "microbatch_policy_id": (
            "owner_affine_chronological_sequential_microbatch_accumulation_v1"
        ),
        "microbatch_count": len(selected),
    }


def _objective_rows(accounting: object) -> Mapping[str, object]:
    objectives = getattr(accounting, "objectives", None)
    if not isinstance(objectives, Mapping):
        raise ContractValidationError("M2E.1 objective accounting is unavailable")
    return {
        objective_id: {
            "globally_active": value.globally_active,
            "global_valid_count": value.global_valid_count,
            "global_denominator": value.global_denominator,
            "global_normalized_loss": value.global_normalized_loss,
            "weighted_loss": value.weighted_loss,
            "local_valid_count": value.local_valid_count,
            "local_disposition": value.local_disposition,
            "local_consumed_uid_count": len(value.local_consumed_uids),
        }
        for objective_id, value in sorted(objectives.items())
    }


def _global_objective_rows(rows: Mapping[str, object]) -> Mapping[str, object]:
    def canonical_global_value(field: str, value: object) -> object:
        if (
            field
            in {
                "global_numerator",
                "global_denominator",
                "global_normalized_loss",
                "weighted_loss",
            }
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and float(value) == 0.0
        ):
            return 0.0
        return value

    return {
        objective_id: {
            key: canonical_global_value(key, value)
            for key, value in row.items()
            if key.startswith("global_") or key in {"globally_active", "weighted_loss"}
        }
        for objective_id, row in rows.items()
    }


def _canonical_global_loss(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _camera_gradient_evidence(model: torch.nn.Module) -> Mapping[str, object]:
    rows = [
        (name, parameter.grad)
        for name, parameter in model.named_parameters()
        if name.startswith("local_encoders.camera.")
        and parameter.requires_grad
        and parameter.grad is not None
    ]
    nonfinite = [
        name for name, gradient in rows if not bool(torch.isfinite(gradient).all().item())
    ]
    nonzero = [
        name for name, gradient in rows if bool(gradient.abs().sum().item() > 0.0)
    ]
    if nonfinite:
        raise ContractValidationError("M2E.1 camera gradients are non-finite")
    return {
        "materialized_tensor_count": len(rows),
        "nonzero_tensor_count": len(nonzero),
        "nonfinite_parameter_names": nonfinite,
        "finite_nonzero": bool(nonzero),
    }


def _memory_evidence(device: torch.device) -> Mapping[str, object]:
    if device.type != "xpu":
        raise ContractValidationError("M2E.1 memory evidence requires XPU")
    host_rss: int | None = None
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                host_rss = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        host_rss = None
    if host_rss is None or host_rss <= 0:
        raise ContractValidationError("M2E.1 host RSS evidence is unavailable")
    return {
        "xpu_allocated_bytes": int(torch.xpu.memory_allocated(device)),
        "xpu_reserved_bytes": int(torch.xpu.memory_reserved(device)),
        "xpu_peak_allocated_bytes": int(torch.xpu.max_memory_allocated(device)),
        "xpu_peak_reserved_bytes": int(torch.xpu.max_memory_reserved(device)),
        "host_rss_bytes": host_rss,
    }


def _payload_decode_and_batch_preparation_seconds(
    input_evidence: Mapping[str, object],
) -> tuple[float, float]:
    wall_seconds = input_evidence.get("wall_seconds")
    payload = input_evidence.get("payload_timing")
    stages = payload.get("stages") if isinstance(payload, Mapping) else None
    if (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not math.isfinite(float(wall_seconds))
        or float(wall_seconds) < 0.0
        or not isinstance(stages, Mapping)
    ):
        raise ContractValidationError("M2E.1 input timing evidence is malformed")
    duration_ns = 0
    for stage_name, row in stages.items():
        if (
            not isinstance(row, Mapping)
            or isinstance(row.get("duration_ns"), bool)
            or not isinstance(row.get("duration_ns"), int)
            or int(row["duration_ns"]) < 0
        ):
            raise ContractValidationError(
                "M2E.1 payload timing stage is malformed"
            )
        if stage_name not in {"canonical_collation", "camera_preprocess"}:
            duration_ns += int(row["duration_ns"])
    payload_seconds = duration_ns / 1.0e9
    wall = float(wall_seconds)
    if payload_seconds > wall + 1.0e-6:
        raise ContractValidationError(
            "M2E.1 exclusive payload timing exceeds input preparation wall time"
        )
    return payload_seconds, max(0.0, wall - payload_seconds)


def _scaling_memory_evidence(
    *,
    device: torch.device,
    state_cache: Mapping[PersistenceStreamKey, CachedPersistenceState],
    ledger_config: object,
    transient_prior_tensor_bytes: int,
    cpu_batch: object | None,
) -> Mapping[str, object]:
    base = dict(_memory_evidence(device))
    cache_rows = _state_cache_summary(
        state_cache, ledger_config=ledger_config, device=device
    )
    cpu_batches = (
        tuple(cpu_batch)
        if isinstance(cpu_batch, (tuple, list))
        else (() if cpu_batch is None else (cpu_batch,))
    )
    camera_images = tuple(
        batch.cameras.images
        for batch in cpu_batches
        if isinstance(batch, CooperativeBatch)
    )
    surfaces: dict[str, Mapping[str, object]] = {
        "xpu_allocated": {
            "bytes": int(base["xpu_allocated_bytes"]),
            "semantics": "torch_xpu_memory_allocated_after_optimizer_v1",
        },
        "xpu_reserved": {
            "bytes": int(base["xpu_reserved_bytes"]),
            "semantics": "torch_xpu_memory_reserved_after_optimizer_v1",
        },
        "xpu_peak_allocated": {
            "bytes": int(base["xpu_peak_allocated_bytes"]),
            "semantics": "torch_xpu_peak_allocated_current_step_v1",
        },
        "host_rss": {
            "bytes": int(base["host_rss_bytes"]),
            "semantics": "proc_self_status_vmrss_v1",
        },
        "persistence_cache": {
            "bytes": sum(
                int(row["canonical_snapshot_size_bytes"])
                for row in cache_rows
            ),
            "active_stream_count": len(cache_rows),
            "semantics": "canonical_host_snapshot_bytes_v1",
        },
        "active_world_ledger": {
            "bytes": sum(
                int(row["active_ledger_tensor_bytes"])
                for row in cache_rows
            ),
            "semantics": "logical_active_ledger_tensor_bytes_v1",
        },
        "archived_generations": {
            "bytes": sum(int(row["archive_bytes"]) for row in cache_rows),
            "semantics": "logical_world_ledger_archive_bytes_v1",
        },
        "temporary_prior_state": {
            "bytes": transient_prior_tensor_bytes,
            "semantics": "logical_transient_xpu_prior_tensor_bytes_v1",
        },
        "camera_preprocessing": {
            "bytes": sum(_logical_tensor_bytes(value) for value in camera_images),
            "camera_observation_count": sum(
                int(value.shape[0])
                for value in camera_images
                if isinstance(value, torch.Tensor) and value.ndim > 0
            ),
            "semantics": "preprocessed_cpu_camera_image_tensor_bytes_v1",
        },
    }
    if tuple(surfaces) != SCALING_MEMORY_SURFACES:
        raise ContractValidationError("M2E.1 scaling memory surfaces differ")
    return {**base, "required_surfaces": surfaces}


def _nonnegative_float_distribution_statistics(
    values: Sequence[float], *, label: str
) -> Mapping[str, object]:
    selected = tuple(float(value) for value in values)
    if not selected or any(not math.isfinite(value) or value < 0.0 for value in selected):
        raise ContractValidationError(f"M2E.1 {label} distribution is invalid")
    mean = math.fsum(selected) / len(selected)
    variance = math.fsum((value - mean) ** 2 for value in selected) / len(selected)
    return {
        "minimum": min(selected),
        "mean": mean,
        "maximum": max(selected),
        "coefficient_of_variation": (
            0.0 if mean == 0.0 else math.sqrt(variance) / mean
        ),
        "sum": math.fsum(selected),
        "rank_count": len(selected),
    }


def _scaling_measurement_summary(
    gathered: Sequence[Mapping[str, object]], *, stage: object
) -> Mapping[str, object]:
    ordered = sorted(gathered, key=lambda row: int(row.get("rank", -1)))
    if (
        len(ordered) != int(stage.world_size)
        or [int(row.get("rank", -1)) for row in ordered]
        != list(range(int(stage.world_size)))
    ):
        raise ContractValidationError("M2E.1 scaling rank set differs")
    rank_steps = tuple(row.get("scaling_steps") for row in ordered)
    if any(
        not isinstance(rows, list) or len(rows) != int(stage.optimizer_steps)
        for rows in rank_steps
    ):
        raise ContractValidationError("M2E.1 scaling rank timing rows differ")

    global_steps: list[Mapping[str, object]] = []
    measured_primary_seconds: list[float] = []
    measured_sample_count = 0
    measured_rank_sample_totals = [0 for _ in ordered]
    per_step_sample_sha256: list[str] = []
    for index in range(int(stage.optimizer_steps)):
        rows = [values[index] for values in rank_steps]
        if any(not isinstance(row, Mapping) for row in rows):
            raise ContractValidationError("M2E.1 scaling step row is malformed")
        expected_role = (
            "warmup_interval"
            if index < int(stage.warmup_steps)
            else "measured_scaling_interval"
        )
        if any(
            row.get("optimizer_step") != index + 1
            or row.get("timing_interval_role") != expected_role
            for row in rows
        ):
            raise ContractValidationError("M2E.1 scaling timing window differs")
        sample_shas = {
            str(row.get("global_sample_uids_sha256")) for row in rows
        }
        sample_counts = {
            int(row.get("realized_global_batch_size", -1)) for row in rows
        }
        nominal_batch_capacity = int(stage.world_size) * int(stage.local_batch_size)
        local_sample_counts = [
            int(row.get("local_sample_count", -1)) for row in rows
        ]
        if (
            len(sample_shas) != 1
            or len(sample_counts) != 1
            or not 0 < next(iter(sample_counts)) <= nominal_batch_capacity
            or any(
                count < 0 or count > int(stage.local_batch_size)
                for count in local_sample_counts
            )
            or sum(local_sample_counts) != next(iter(sample_counts))
        ):
            raise ContractValidationError(
                "M2E.1 scaling global sample surface lacks consensus"
            )
        realized_batch = next(iter(sample_counts))
        timing_rows = tuple(row.get("timing_surfaces_seconds") for row in rows)
        memory_rows = tuple(row.get("memory_surfaces") for row in rows)
        communication_rows = tuple(row.get("communication") for row in rows)
        if any(
            not isinstance(value, Mapping)
            or set(value) != set(SCALING_TIMING_SURFACES)
            for value in timing_rows
        ) or any(
            not isinstance(value, Mapping)
            or set(value) != set(SCALING_MEMORY_SURFACES)
            for value in memory_rows
        ) or any(not isinstance(value, Mapping) for value in communication_rows):
            raise ContractValidationError("M2E.1 scaling evidence surfaces differ")
        timing_statistics = {
            surface: _nonnegative_float_distribution_statistics(
                [float(value[surface]) for value in timing_rows], label=surface
            )
            for surface in SCALING_TIMING_SURFACES
        }
        primary_values = [float(row.get("primary_step_seconds", -1.0)) for row in rows]
        if any(not math.isfinite(value) or value <= 0.0 for value in primary_values):
            raise ContractValidationError("M2E.1 primary scaling timing is invalid")
        if any(
            int(value.get("ddp_bucket_collective_calls", 0)) <= 0
            or int(value.get("ddp_bucket_logical_tensor_bytes", 0)) <= 0
            or value.get("network_wire_bytes_estimated") is not False
            for value in communication_rows
        ):
            raise ContractValidationError("M2E.1 DDP scaling evidence is invalid")
        memory_maximums: dict[str, int] = {}
        for surface in SCALING_MEMORY_SURFACES:
            values = [value[surface] for value in memory_rows]
            if any(
                not isinstance(value, Mapping)
                or isinstance(value.get("bytes"), bool)
                or not isinstance(value.get("bytes"), int)
                or int(value["bytes"]) < 0
                for value in values
            ):
                raise ContractValidationError("M2E.1 scaling memory value differs")
            memory_maximums[surface] = max(int(value["bytes"]) for value in values)
        primary_global = max(primary_values)
        sample_sha = next(iter(sample_shas))
        per_step_sample_sha256.append(sample_sha)
        if expected_role == "measured_scaling_interval":
            measured_primary_seconds.append(primary_global)
            measured_sample_count += realized_batch
            for rank_index, row in enumerate(rows):
                measured_rank_sample_totals[rank_index] += int(
                    row.get("local_sample_count", -1)
                )
        global_steps.append(
            {
                "optimizer_step": index + 1,
                "timing_interval_role": expected_role,
                "global_sample_uids_sha256": sample_sha,
                "realized_global_batch_size": realized_batch,
                "nominal_global_batch_capacity": nominal_batch_capacity,
                "primary_synchronized_global_step_seconds": primary_global,
                "primary_global_samples_per_second": (
                    realized_batch / primary_global
                    if expected_role == "measured_scaling_interval"
                    else None
                ),
                "timing_surface_rank_statistics": timing_statistics,
                "memory_surface_maximum_bytes": memory_maximums,
                "ddp_bucket_collective_calls_rank_statistics": (
                    nonnegative_distribution_statistics(
                        [
                            int(value["ddp_bucket_collective_calls"])
                            for value in communication_rows
                        ],
                        label="ddp bucket calls",
                    )
                ),
                "ddp_bucket_logical_tensor_bytes_rank_statistics": (
                    nonnegative_distribution_statistics(
                        [
                            int(value["ddp_bucket_logical_tensor_bytes"])
                            for value in communication_rows
                        ],
                        label="ddp bucket bytes",
                    )
                ),
            }
        )
    if len(measured_primary_seconds) != int(stage.measured_steps):
        raise ContractValidationError("M2E.1 measured scaling step count differs")
    total_primary = math.fsum(measured_primary_seconds)
    return {
        "policy_id": "m2e1_max_rank_input_to_optimizer_scaling_measurement_v1",
        "warmup_step_count": int(stage.warmup_steps),
        "measured_step_count": int(stage.measured_steps),
        "required_timing_surfaces": list(SCALING_TIMING_SURFACES),
        "required_memory_surfaces": list(SCALING_MEMORY_SURFACES),
        "global_steps": global_steps,
        "per_step_global_sample_uids_sha256": per_step_sample_sha256,
        "per_step_global_sample_sequence_sha256": _canonical_sha256(
            per_step_sample_sha256
        ),
        "measured_global_sample_count": measured_sample_count,
        "measured_primary_seconds_sum": total_primary,
        "aggregate_global_samples_per_second": (
            measured_sample_count / max(total_primary, 1.0e-12)
        ),
        "rank_measured_sample_ownership": nonnegative_distribution_statistics(
            measured_rank_sample_totals, label="measured sample ownership"
        ),
        "throughput_timing_policy": (
            "max_rank_input_boundary_to_synchronized_optimizer_completion_v1"
        ),
        "logical_collective_tensor_bytes_are_not_network_wire_bytes": True,
        "linear_scaling_claimed": False,
    }


def _scaling_predecessor_comparison(
    *,
    stage_id: str,
    current: Mapping[str, object],
    predecessor_path: Path,
    authenticated_predecessor: Mapping[str, object],
) -> Mapping[str, object] | None:
    if stage_id == STRONG_SCALING_REFERENCE_STAGE_ID:
        return None
    predecessor, binding = _read_self_bound_json(
        predecessor_path,
        authenticated_predecessor=authenticated_predecessor,
    )
    selected = predecessor.get("selected_stage")
    reference = predecessor.get("scaling_measurement")
    expected_stage = _PREDECESSOR_STAGE[stage_id]
    if (
        predecessor.get("outcome") != "pass"
        or not isinstance(selected, Mapping)
        or selected.get("stage_id") != expected_stage
        or not isinstance(reference, Mapping)
    ):
        raise ContractValidationError("M2E.1 scaling predecessor differs")
    current_throughput = float(current["aggregate_global_samples_per_second"])
    reference_throughput = float(reference["aggregate_global_samples_per_second"])
    if min(current_throughput, reference_throughput) <= 0.0:
        raise ContractValidationError("M2E.1 scaling throughput is invalid")
    if stage_id == STRONG_SCALING_MEASUREMENT_STAGE_ID:
        exact_samples = (
            current.get("per_step_global_sample_uids_sha256")
            == reference.get("per_step_global_sample_uids_sha256")
            and current.get("measured_global_sample_count")
            == reference.get("measured_global_sample_count")
        )
        if not exact_samples:
            raise ContractValidationError(
                "M2E.1 strong-scaling samples differ from W12-B2"
            )
        speedup = current_throughput / reference_throughput
        return {
            "comparison_kind": "strong_scaling_w12_b2_to_w24_b1",
            "predecessor_binding": binding,
            "same_global_samples_per_step": True,
            "global_batch_size_held_constant": True,
            "throughput_speedup": speedup,
            "parallel_efficiency": speedup / 2.0,
            "acceptance_threshold_applied": False,
            "linear_scaling_claimed": False,
        }
    if stage_id == SCALED_BATCH_MEASUREMENT_STAGE_ID:
        current_steps = current.get("global_steps")
        reference_steps = reference.get("global_steps")
        if (
            not isinstance(current_steps, list)
            or not isinstance(reference_steps, list)
            or len(current_steps) != len(reference_steps)
            or any(
                not isinstance(current_row, Mapping)
                or not isinstance(reference_row, Mapping)
                or int(current_row.get("realized_global_batch_size", -1))
                != 2 * int(reference_row.get("realized_global_batch_size", -1))
                for current_row, reference_row in zip(
                    current_steps, reference_steps, strict=True
                )
            )
            or int(current.get("measured_global_sample_count", -1))
            != 2 * int(reference.get("measured_global_sample_count", -1))
        ):
            raise ContractValidationError(
                "M2E.1 scaled-batch realized workload is not exactly doubled"
            )
        return {
            "comparison_kind": "scaled_batch_w24_b1_to_w24_b2",
            "predecessor_binding": binding,
            "same_world_size": True,
            "local_and_global_batch_factor": 2.0,
            "realized_global_batch_factor": 2.0,
            "throughput_ratio": current_throughput / reference_throughput,
            "acceptance_threshold_applied": False,
            "linear_scaling_claimed": False,
        }
    raise ContractValidationError("M2E.1 scaling stage is unknown")


def _step_seed(stage_id: str, step_index: int, sample_uids: Sequence[str]) -> int:
    if not sample_uids:
        raise ContractValidationError("M2E.1 step seed has no global sample")
    if stage_id in CHECKPOINT_STAGE_IDS:
        seed_stage_domain = CHECKPOINT_SEED_DOMAIN
    elif stage_id in {
        STRONG_SCALING_REFERENCE_STAGE_ID,
        STRONG_SCALING_MEASUREMENT_STAGE_ID,
    }:
        seed_stage_domain = "geoproof.m2e1.strong_scaling_fixed_workload.v1"
    else:
        seed_stage_domain = stage_id
    payload = canonical_json_bytes(
        {
            "domain": "geoproof.m2e1.rank_independent_step_seed.v1",
            "stage_id": seed_stage_domain,
            "step_index": step_index,
            "sample_uids": sorted(sample_uids),
        }
    )
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & (
        (1 << 63) - 1
    )


def _compact_optimizer_state(optimizer: torch.optim.Optimizer) -> Mapping[str, object]:
    evidence = _snapshot_state(optimizer.state_dict())["evidence"]
    return {
        "scheme": evidence["scheme"],
        "aggregate_sha256": evidence["aggregate_sha256"],
        "tensor_count": len(evidence["tensors"]),
        "structure_row_count": len(evidence["structure"]),
    }


def _publish_checkpoint(
    *,
    git: Mapping[str, object],
    profile: object,
    rank: int,
    topology: object,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    sampler_state: Mapping[str, object],
    ownership_state: Mapping[str, object],
    state_cache: Mapping[PersistenceStreamKey, CachedPersistenceState],
    ledger_config: object,
    device: torch.device,
) -> tuple[Mapping[str, object], Mapping[str, object]]:
    run_id, checkpoint_root, relative_root = _checkpoint_paths(git)
    pbs_job_id = os.environ.get("PBS_JOBID")
    if not isinstance(pbs_job_id, str) or not pbs_job_id:
        raise ContractValidationError("M2E.1 checkpoint requires a PBS job ID")
    job_numeric = pbs_job_id.split(".", 1)[0]
    if not job_numeric.isdigit():
        raise ContractValidationError("M2E.1 checkpoint PBS job ID is malformed")
    checkpoint_id = f"step-{CHECKPOINT_COMPLETED_STEP:06d}-attempt-{job_numeric}"
    identity = _checkpoint_identity(git, profile)
    progress = TrainingProgress(
        CHECKPOINT_COMPLETED_STEP,
        CHECKPOINT_COMPLETED_STEP,
        CHECKPOINT_COMPLETED_STEP,
        0,
    )
    snapshot_bytes = _checkpoint_snapshot_bytes(
        state_cache, ledger_config=ledger_config, device=device
    )
    snapshot = write_immutable_distributed_artifact(
        checkpoint_root,
        f"artifacts/{checkpoint_id}/rank-{rank:05d}/world-ledger-snapshot.json",
        snapshot_bytes,
        kind="world_ledger_snapshot",
        encoding="geoproof_world_ledger_snapshot_v0_1_2",
    )
    archive = write_immutable_distributed_artifact(
        checkpoint_root,
        f"artifacts/{checkpoint_id}/rank-{rank:05d}/world-ledger-archive.json",
        snapshot_bytes,
        kind="world_ledger_archive",
        encoding=(
            "geoproof_full_world_ledger_snapshot_containing_source_grouped_archive_v0_1_2"
        ),
    )
    model_state, model_state_identity = _checkpoint_model_state(model)
    captured_rng = capture_rng_state()
    rank_local_rng = distributed_rank_local_rng_state_digest(
        captured_rng, topology=topology, rank=rank
    )
    saved = save_distributed_rank_shard(
        checkpoint_root,
        f"shards/{checkpoint_id}/rank-{rank:05d}.pt",
        run_id=run_id,
        checkpoint_id=checkpoint_id,
        base_seed=BASE_SEED,
        rank=rank,
        topology=topology,
        identity=identity,
        progress=progress,
        model_state=model_state,
        optimizer_state=optimizer.state_dict(),
        scheduler_state=_checkpoint_scheduler_state(CHECKPOINT_COMPLETED_STEP),
        sampler_policy_id=DISTRIBUTED_SAMPLING_POLICY_ID,
        sampler_state=sampler_state,
        ownership_policy_id=OWNER_RANK_SCHEME,
        ownership_state=ownership_state,
        world_ledger_snapshot=snapshot,
        world_ledger_archive=archive,
        rng_state=captured_rng,
    )
    descriptors = all_gather_canonical_json(
        {"rank": rank, "descriptor": saved.descriptor.to_dict()}, device=device
    )
    runtime_descriptors = tuple(
        DistributedRankShardDescriptor.from_dict(row["descriptor"])
        for row in descriptors
    )
    if tuple(item.rank for item in runtime_descriptors) != tuple(
        range(topology.world_size)
    ):
        raise ContractValidationError("M2E.1 checkpoint shard ranks differ")
    dist.barrier()
    publication: Mapping[str, object] = {}
    if rank == 0:
        published = publish_distributed_checkpoint_manifest(
            checkpoint_root,
            f"manifests/{checkpoint_id}.json",
            run_id=run_id,
            checkpoint_id=checkpoint_id,
            base_seed=BASE_SEED,
            topology=topology,
            identity=identity,
            progress=progress,
            rank_shards=runtime_descriptors,
        )
        publication = {
            "manifest_sha256": published.sha256,
            "manifest_size_bytes": published.size_bytes,
            "manifest_digest": published.manifest_digest,
        }
    publications = all_gather_canonical_json(
        {"rank": rank, "publication": publication}, device=device
    )
    root_publication = publications[0]["publication"]
    if not isinstance(root_publication, Mapping) or set(root_publication) != {
        "manifest_sha256",
        "manifest_size_bytes",
        "manifest_digest",
    }:
        raise ContractValidationError("M2E.1 checkpoint manifest was not published")
    before_model = _compact_full_state_evidence(
        _named_trainable_state(model, gradients=False)
    )
    before_optimizer = _compact_optimizer_state(optimizer)
    before_cache = _checkpoint_cache_identity(state_cache)
    loaded = load_distributed_checkpoint(
        checkpoint_root,
        f"manifests/{checkpoint_id}.json",
        expected_world_size=topology.world_size,
        expected_rank=rank,
        expected_identity=identity,
        expected_run_id=run_id,
        expected_checkpoint_id=checkpoint_id,
        expected_base_seed=BASE_SEED,
        expected_manifest_sha256=str(root_publication["manifest_sha256"]),
        restore_rank_rng=False,
        verification_process_group=dist.group.WORLD,
    )
    restored_model_identity = _load_checkpoint_model_state(model, loaded.model_state)
    optimizer.load_state_dict(loaded.optimizer_state)
    if loaded.scheduler_state != _checkpoint_scheduler_state(
        CHECKPOINT_COMPLETED_STEP
    ):
        raise ContractValidationError("M2E.1 checkpoint scheduler state differs")
    if loaded.sampler_state != dict(sampler_state):
        raise ContractValidationError("M2E.1 checkpoint sampler state differs")
    if loaded.ownership_state != dict(ownership_state):
        raise ContractValidationError("M2E.1 checkpoint ownership state differs")
    if loaded.world_ledger_snapshot_bytes != loaded.world_ledger_archive_bytes:
        raise ContractValidationError("M2E.1 checkpoint ledger archive differs")
    restored_batch = load_world_ledger_snapshot(
        loaded.world_ledger_snapshot_bytes, ledger_config, device=device
    )
    restored_cache = _restore_persistence_cache(restored_batch, loaded.sampler_state)
    after_model = _compact_full_state_evidence(
        _named_trainable_state(model, gradients=False)
    )
    after_optimizer = _compact_optimizer_state(optimizer)
    if (
        restored_model_identity != model_state_identity
        or after_model != before_model
        or after_optimizer != before_optimizer
        or _checkpoint_cache_identity(restored_cache) != before_cache
        or distributed_rank_local_rng_state_digest(
            capture_rng_state(), topology=topology, rank=rank
        )
        != rank_local_rng
    ):
        raise ContractValidationError(
            "M2E.1 checkpoint same-process independent reopen differs"
        )
    binding = {
        "policy_id": "m2e1_w24_step4_immutable_checkpoint_binding_v1",
        "checkpoint_root_repository_relative_path": relative_root,
        "run_id": run_id,
        "checkpoint_id": checkpoint_id,
        "manifest_relative_path": f"manifests/{checkpoint_id}.json",
        "manifest_sha256": root_publication["manifest_sha256"],
        "manifest_size_bytes": root_publication["manifest_size_bytes"],
        "manifest_digest": root_publication["manifest_digest"],
        "completed_optimizer_steps": CHECKPOINT_COMPLETED_STEP,
        "world_size": topology.world_size,
        "frozen_identity_sha256": identity.semantic_sha256,
        "saved_topology_sha256": topology.semantic_sha256,
        "publication_order": "rank_artifacts_then_global_manifest_last",
    }
    rank_evidence = {
        "phase": "step4_save_and_same_process_collective_reopen",
        "rank_shard_sha256": saved.descriptor.sha256,
        "rank_shard_size_bytes": saved.descriptor.size_bytes,
        "snapshot_sha256": snapshot.sha256,
        "snapshot_size_bytes": snapshot.size_bytes,
        "archive_sha256": archive.sha256,
        "archive_size_bytes": archive.size_bytes,
        "rank_local_rng_state": rank_local_rng,
        "mutable_model_state": model_state_identity,
        "sampler_state_sha256": canonical_sha256(dict(sampler_state)),
        "ownership_state_sha256": canonical_sha256(dict(ownership_state)),
        "persistence_state_cache_sha256": canonical_sha256(before_cache),
        "independent_collective_reopen_pass": True,
        "restore_rank_rng_during_same_process_reopen": False,
    }
    return binding, rank_evidence


def _validate_checkpoint_binding(
    value: object,
    *,
    git: Mapping[str, object],
    profile: object,
) -> tuple[Mapping[str, object], Path]:
    required = {
        "policy_id",
        "checkpoint_root_repository_relative_path",
        "run_id",
        "checkpoint_id",
        "manifest_relative_path",
        "manifest_sha256",
        "manifest_size_bytes",
        "manifest_digest",
        "completed_optimizer_steps",
        "world_size",
        "frozen_identity_sha256",
        "saved_topology_sha256",
        "publication_order",
    }
    if not isinstance(value, Mapping) or set(value) != required:
        raise ContractValidationError("M2E.1 checkpoint binding fields differ")
    identity = _checkpoint_identity(git, profile)
    expected_run_id, _expected_root, expected_relative_root = _checkpoint_paths(git)
    checkpoint_id = value["checkpoint_id"]
    expected_manifest_relative = (
        f"manifests/{checkpoint_id}.json"
        if isinstance(checkpoint_id, str)
        else None
    )
    lower_sha_fields = (
        value["manifest_sha256"],
        value["manifest_digest"],
        value["saved_topology_sha256"],
        value["frozen_identity_sha256"],
    )
    if (
        value["policy_id"] != "m2e1_w24_step4_immutable_checkpoint_binding_v1"
        or value["checkpoint_root_repository_relative_path"]
        != expected_relative_root
        or value["run_id"] != expected_run_id
        or not isinstance(checkpoint_id, str)
        or not checkpoint_id.startswith("step-000004-attempt-")
        or not checkpoint_id.removeprefix("step-000004-attempt-").isdigit()
        or value["manifest_relative_path"] != expected_manifest_relative
        or value["completed_optimizer_steps"] != CHECKPOINT_COMPLETED_STEP
        or value["world_size"] != M2E1_WORLD_SIZE
        or value["frozen_identity_sha256"] != identity.semantic_sha256
        or value["publication_order"]
        != "rank_artifacts_then_global_manifest_last"
        or any(
            not isinstance(item, str)
            or len(item) != 64
            or any(character not in "0123456789abcdef" for character in item)
            for item in lower_sha_fields
        )
        or isinstance(value["manifest_size_bytes"], bool)
        or not isinstance(value["manifest_size_bytes"], int)
        or value["manifest_size_bytes"] <= 0
    ):
        raise ContractValidationError("M2E.1 checkpoint binding identity differs")
    relative = value["checkpoint_root_repository_relative_path"]
    manifest_relative = value["manifest_relative_path"]
    if (
        not isinstance(relative, str)
        or not isinstance(manifest_relative, str)
        or "\\" in relative
        or "\\" in manifest_relative
        or any(part in {"", ".", ".."} for part in relative.split("/"))
        or any(part in {"", ".", ".."} for part in manifest_relative.split("/"))
    ):
        raise ContractValidationError("M2E.1 checkpoint binding path is unsafe")
    root = (ROOT / Path(*relative.split("/"))).resolve()
    if not root.is_relative_to(ROOT.resolve()):
        raise ContractValidationError("M2E.1 checkpoint binding escapes repository")
    return dict(value), root


def _load_checkpoint_fresh(
    *,
    binding_value: object,
    git: Mapping[str, object],
    profile: object,
    rank: int,
    topology: object,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    ownership_state: Mapping[str, object],
    schedule: Sequence[str],
    ledger_config: object,
    device: torch.device,
) -> tuple[
    dict[PersistenceStreamKey, CachedPersistenceState],
    Mapping[str, object],
]:
    binding, checkpoint_root = _validate_checkpoint_binding(
        binding_value, git=git, profile=profile
    )
    identity = _checkpoint_identity(git, profile)
    loaded = load_distributed_checkpoint(
        checkpoint_root,
        str(binding["manifest_relative_path"]),
        expected_world_size=M2E1_WORLD_SIZE,
        expected_rank=rank,
        expected_identity=identity,
        expected_run_id=str(binding["run_id"]),
        expected_checkpoint_id=str(binding["checkpoint_id"]),
        expected_base_seed=BASE_SEED,
        expected_manifest_sha256=str(binding["manifest_sha256"]),
        restore_rank_rng=True,
        verification_process_group=dist.group.WORLD,
    )
    if loaded.progress != TrainingProgress(4, 4, 4, 0):
        raise ContractValidationError("M2E.1 resumed checkpoint progress differs")
    _load_checkpoint_model_state(model, loaded.model_state)
    optimizer.load_state_dict(loaded.optimizer_state)
    if loaded.scheduler_state != _checkpoint_scheduler_state(4):
        raise ContractValidationError("M2E.1 resumed scheduler state differs")
    if loaded.ownership_state != dict(ownership_state):
        raise ContractValidationError("M2E.1 resumed ownership state differs")
    if loaded.world_ledger_snapshot_bytes != loaded.world_ledger_archive_bytes:
        raise ContractValidationError("M2E.1 resumed ledger archive differs")
    restored_batch = load_world_ledger_snapshot(
        loaded.world_ledger_snapshot_bytes, ledger_config, device=device
    )
    state_cache = _restore_persistence_cache(restored_batch, loaded.sampler_state)
    expected_sampler = _sampler_checkpoint_state(
        next_global_step=CHECKPOINT_COMPLETED_STEP,
        component_occurrences=dict(Counter(schedule[:CHECKPOINT_COMPLETED_STEP])),
        mixture_state=_checkpoint_mixture_state(
            schedule, CHECKPOINT_COMPLETED_STEP
        ),
        state_cache=state_cache,
    )
    if loaded.sampler_state != expected_sampler:
        raise ContractValidationError("M2E.1 resumed sampler state differs")
    rank_local_rng = distributed_rank_local_rng_state_digest(
        capture_rng_state(), topology=topology, rank=rank
    )
    return state_cache, {
        "phase": "fresh_process_same_w24_resume_from_step4",
        "checkpoint_binding": binding,
        "rank_shard_sha256": loaded.shard_sha256,
        "rank_shard_size_bytes": loaded.shard_size_bytes,
        "rank_local_rng_state_after_restore": rank_local_rng,
        "restored_progress": loaded.progress.to_dict(),
        "restored_sampler_state_sha256": canonical_sha256(
            dict(loaded.sampler_state)
        ),
        "restored_ownership_state_sha256": canonical_sha256(
            dict(loaded.ownership_state)
        ),
        "restored_persistence_state_cache_sha256": canonical_sha256(
            _checkpoint_cache_identity(state_cache)
        ),
        "fresh_process_resume": True,
        "same_world_size": loaded.world_size == M2E1_WORLD_SIZE,
        "same_rank": loaded.rank == rank,
    }


def _read_self_bound_json(
    path: Path,
    *,
    authenticated_predecessor: Mapping[str, object] | None = None,
) -> tuple[Mapping[str, object], Mapping[str, str]]:
    resolved = path.resolve()
    inside_current_repository = resolved.is_relative_to(ROOT.resolve())
    if authenticated_predecessor is None:
        authorized_external_path = False
    else:
        absolute_path = authenticated_predecessor.get("absolute_path")
        raw_sha256 = authenticated_predecessor.get("raw_sha256")
        payload_sha256 = authenticated_predecessor.get("payload_sha256")
        authorized_external_path = (
            isinstance(absolute_path, str)
            and Path(absolute_path).resolve() == resolved
            and isinstance(raw_sha256, str)
            and len(raw_sha256) == 64
            and isinstance(payload_sha256, str)
            and len(payload_sha256) == 64
        )
    path_is_authorized = (
        inside_current_repository
        if authenticated_predecessor is None
        else authorized_external_path
    )
    if not resolved.is_file() or not path_is_authorized:
        raise ContractValidationError("M2E.1 equivalence artifact path is invalid")
    try:
        complete = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(
            "M2E.1 equivalence artifact is not valid JSON"
        ) from error
    if not isinstance(complete, Mapping):
        raise ContractValidationError("M2E.1 equivalence artifact is not an object")
    payload = dict(complete)
    claimed = payload.pop("payload_sha256", None)
    if not isinstance(claimed, str) or claimed != _canonical_sha256(payload):
        raise ContractValidationError("M2E.1 equivalence artifact digest differs")
    binding = {
        "raw_sha256": file_sha256(resolved),
        "payload_sha256": claimed,
    }
    if authenticated_predecessor is not None and (
        binding["raw_sha256"] != authenticated_predecessor.get("raw_sha256")
        or binding["payload_sha256"]
        != authenticated_predecessor.get("payload_sha256")
    ):
        raise ContractValidationError(
            "M2E.1 authenticated predecessor binding changed before comparison"
        )
    return payload, binding


def _bound_rank_payload(
    global_path: Path, *, rank: int, expected_stage_id: str
) -> tuple[Mapping[str, object], Mapping[str, object]]:
    global_payload, _global_binding = _read_self_bound_json(global_path)
    selected = global_payload.get("selected_stage")
    summaries = global_payload.get("rank_summaries")
    if (
        global_payload.get("outcome") != "pass"
        or not isinstance(selected, Mapping)
        or selected.get("stage_id") != expected_stage_id
        or not isinstance(summaries, list)
        or len(summaries) != M2E1_WORLD_SIZE
    ):
        raise ContractValidationError("M2E.1 equivalence global artifact differs")
    summary = summaries[rank]
    if not isinstance(summary, Mapping) or summary.get("rank") != rank:
        raise ContractValidationError("M2E.1 equivalence rank summary differs")
    rank_path = global_path.resolve().parent / f"rank-{rank:05d}.json"
    rank_payload, rank_binding = _read_self_bound_json(rank_path)
    if summary.get("binding") != rank_binding:
        raise ContractValidationError("M2E.1 equivalence rank binding differs")
    rank_stage = rank_payload.get("selected_stage")
    if (
        rank_payload.get("outcome") != "pass"
        or rank_payload.get("rank") != rank
        or not isinstance(rank_stage, Mapping)
        or rank_stage.get("stage_id") != expected_stage_id
    ):
        raise ContractValidationError("M2E.1 equivalence rank artifact differs")
    return global_payload, rank_payload


def _step_equivalence_surface(row: Mapping[str, object]) -> Mapping[str, object]:
    input_pipeline = row.get("input_pipeline")
    collectives = row.get("forward_collectives")
    if not isinstance(input_pipeline, Mapping) or not isinstance(
        collectives, list
    ) or not all(isinstance(item, Mapping) for item in collectives):
        raise ContractValidationError("M2E.1 equivalence input evidence is missing")
    fields = (
        "optimizer_step",
        "component_id",
        "root_type",
        "local_rank_empty",
        "local_sample_uids",
        "global_sample_uids",
        "realized_global_batch_size",
        "nominal_global_batch_capacity",
        "rank_realized_sample_counts",
        "sequence_state_boundaries",
        "deterministic_step_seed",
        "total_loss",
        "objective_accounting",
        "active_graph_parameter_rank_counts",
        "gradient_diagnostics",
        "gradient_module_accounting",
        "camera_gradient_accounting",
        "sampled_parameter_state",
    )
    if any(field not in row for field in fields):
        raise ContractValidationError("M2E.1 equivalence step fields are incomplete")
    return {
        **{field: row[field] for field in fields},
        "forward_collectives": [
            {
                key: value
                for key, value in collective.items()
                if key != "host_blocking_seconds"
            }
            for collective in collectives
        ],
        "target_free_inference": input_pipeline.get("target_free_inference"),
    }


def _validate_resume_equivalence(
    *,
    split_global_path: Path,
    rank: int,
    rank_payload: Mapping[str, object],
    git: Mapping[str, object],
) -> Mapping[str, object]:
    split_global, split_rank = _bound_rank_payload(
        split_global_path,
        rank=rank,
        expected_stage_id=CHECKPOINT_SPLIT_STAGE_ID,
    )
    split_predecessor = split_global.get("predecessor_evidence")
    if not isinstance(split_predecessor, Mapping) or not isinstance(
        split_predecessor.get("absolute_path"), str
    ):
        raise ContractValidationError("M2E.1 split lacks control predecessor")
    control_path = Path(str(split_predecessor["absolute_path"]))
    control_global, control_rank = _bound_rank_payload(
        control_path,
        rank=rank,
        expected_stage_id=CHECKPOINT_CONTROL_STAGE_ID,
    )
    current_steps = rank_payload.get("steps")
    split_steps = split_rank.get("steps")
    control_steps = control_rank.get("steps")
    if (
        not isinstance(current_steps, list)
        or not isinstance(split_steps, list)
        or not isinstance(control_steps, list)
        or len(current_steps) != 4
        or len(split_steps) != 4
        or len(control_steps) != 8
    ):
        raise ContractValidationError("M2E.1 equivalence step histories differ")
    split_surfaces = [_step_equivalence_surface(row) for row in split_steps]
    resumed_surfaces = [_step_equivalence_surface(row) for row in current_steps]
    control_surfaces = [_step_equivalence_surface(row) for row in control_steps]
    if split_surfaces != control_surfaces[:4]:
        raise ContractValidationError(
            "M2E.1 split first half differs from uninterrupted control"
        )
    if resumed_surfaces != control_surfaces[4:]:
        raise ContractValidationError(
            "M2E.1 resumed second half differs from uninterrupted control"
        )
    checkpoint_load = rank_payload.get("checkpoint_load_evidence")
    split_checkpoint = split_rank.get("checkpoint_evidence")
    if not isinstance(checkpoint_load, Mapping) or not isinstance(
        split_checkpoint, Mapping
    ):
        raise ContractValidationError("M2E.1 equivalence checkpoint evidence is missing")
    comparisons = {
        "same_git_commit": (
            control_rank.get("git")
            == split_rank.get("git")
            == rank_payload.get("git")
            == dict(git)
        ),
        "split_checkpoint_binding_reopened_exactly": (
            split_rank.get("checkpoint_binding")
            == rank_payload.get("checkpoint_binding")
        ),
        "restored_trainable_state_equals_split_final": (
            rank_payload.get("initial_trainable_state")
            == split_rank.get("final_trainable_state")
        ),
        "restored_optimizer_state_equals_split_final": (
            rank_payload.get("initial_optimizer_state")
            == split_rank.get("final_optimizer_state")
        ),
        "restored_rank_local_rng_equals_split_saved": (
            checkpoint_load.get("rank_local_rng_state_after_restore")
            == split_checkpoint.get("rank_local_rng_state")
        ),
        "final_trainable_state_equals_control": (
            rank_payload.get("final_trainable_state")
            == control_rank.get("final_trainable_state")
        ),
        "final_optimizer_state_equals_control": (
            rank_payload.get("final_optimizer_state")
            == control_rank.get("final_optimizer_state")
        ),
        "final_persistence_state_equals_control": (
            rank_payload.get("persistence_state_cache")
            == control_rank.get("persistence_state_cache")
        ),
        "final_rank_local_rng_equals_control": (
            rank_payload.get("final_rank_local_rng_state")
            == control_rank.get("final_rank_local_rng_state")
        ),
        "split_steps_equal_control_prefix": True,
        "resumed_steps_equal_control_suffix": True,
    }
    failed = [name for name, passed in comparisons.items() if passed is not True]
    if failed:
        raise ContractValidationError(
            "M2E.1 resume equivalence differs: " + ",".join(failed)
        )
    return {
        "policy_id": "exact_w24_uninterrupted_vs_fresh_process_resume_v1",
        "control_global_path": control_path.resolve().as_posix(),
        "control_global_raw_sha256": file_sha256(control_path.resolve()),
        "split_global_path": split_global_path.resolve().as_posix(),
        "split_global_raw_sha256": file_sha256(split_global_path.resolve()),
        "comparisons": comparisons,
        "rank_equivalence_pass": True,
    }


def run(arguments: argparse.Namespace) -> Mapping[str, object] | None:
    profile = load_m2e1_profile()
    stage = profile.by_stage_id[arguments.stage]
    diagnostic_association_replay = bool(
        getattr(arguments, "diagnostic_association_replay", False)
    )
    if diagnostic_association_replay and (
        stage.stage_id != STRONG_SCALING_REFERENCE_STAGE_ID
    ):
        raise ContractValidationError(
            "Association replay diagnostic is restricted to exact W12-B2"
        )
    result_outcome = (
        "diagnostic_pass" if diagnostic_association_replay else "pass"
    )
    result_policy_id = (
        ASSOCIATION_REPLAY_DIAGNOSTIC_POLICY_ID
        if diagnostic_association_replay
        else POLICY_ID
    )
    profile.require_stage(
        arguments.stage,
        world_size=stage.world_size,
        optimizer_steps=stage.optimizer_steps,
        local_batch_size=stage.local_batch_size,
    )
    if (
        stage.kind
        not in {
            "training_correctness",
            "checkpoint_control",
            "checkpoint_split_save",
            "checkpoint_resume",
            "scaling_measurement",
        }
        or arguments.precision != "bf16"
        or arguments.camera_backbone != "siglip2"
        or not arguments.siglip2_local_files_only
    ):
        raise ContractValidationError("M2E.1 correctness runner bounds differ")
    git = _git_identity()
    predecessor = (
        _validate_association_replay_source(arguments.predecessor_evidence)
        if diagnostic_association_replay
        else _validate_predecessor(
            arguments.predecessor_evidence,
            profile=profile,
            selected_stage_id=stage.stage_id,
        )
    )
    if stage.stage_id in {CHECKPOINT_SPLIT_STAGE_ID, CHECKPOINT_RESUME_STAGE_ID} and (
        predecessor["git_commit_sha"] != git["commit_sha"]
    ):
        raise ContractValidationError(
            "M2E.1 checkpoint stages require one exact Git identity"
        )
    schedule, execution_start, execution_end, catalog_stage = (
        _checkpoint_execution_plan(profile, stage)
    )
    occurrence_counts = _component_occurrence_counts(schedule)
    runtime = initialize_distributed_runtime(
        backend=arguments.backend,
        device_type=arguments.device,
        expected_world_size=stage.world_size,
    )
    rank = runtime.topology.rank
    device = runtime.device
    output_root = arguments.output_root.resolve()
    try:
        output_root.relative_to(ROOT.resolve())
    except ValueError as error:
        runtime.close()
        raise ContractValidationError(
            "M2E.1 training output must remain inside the repository"
        ) from error
    started = time.perf_counter()
    try:
        topology = validate_m2e1_topology(
            runtime.gathered_topology, expected_world_size=stage.world_size
        )
        dataset_root = arguments.dataset_root.resolve()
        reference_root = arguments.reference_root.resolve()
        prepared_by_component: dict[str, object] = {}
        preparation_seconds: dict[str, float] = {}
        for component_id, count in occurrence_counts.items():
            preparation_started = time.perf_counter()
            prepared_by_component[component_id] = prepare_m2e1_training_component(
                component_id,
                dataset_root=dataset_root,
                reference_root=reference_root,
                rank=rank,
                world_size=stage.world_size,
                required_local_samples=count * stage.local_batch_size,
                local_batch_size=stage.local_batch_size,
                owner_seed=M2E1_OWNER_SEED,
                stage_id=catalog_stage.stage_id,
                stage_optimizer_steps=catalog_stage.optimizer_steps,
                mixture_path=DEFAULT_MIXTURE_PATH,
                allow_uneven_owner_partition=True,
            )
            preparation_seconds[component_id] = (
                time.perf_counter() - preparation_started
            )

        checkpoint_ownership_state = (
            _checkpoint_ownership_state(prepared_by_component, device=device)
            if stage.stage_id in CHECKPOINT_STAGE_IDS
            else None
        )

        seed_reproducibly(BASE_SEED)
        model, camera_identity, construction = _build_model(
            device=device,
            camera_backbone_kind="siglip2",
            siglip2_cache_dir=arguments.siglip2_cache_dir,
            siglip2_local_files_only=True,
            allow_interface_smoke_fallback=False,
        )
        model.train()
        if construction["fallback"]["used"]:
            raise ContractValidationError("M2E.1 cannot use a camera fallback")
        if any(
            parameter.requires_grad
            for parameter in model.local_encoders.camera.backbone.parameters()
        ):
            raise ContractValidationError("M2E.1 pinned SigLIP2 must remain frozen")
        adapter = DistributedObjectiveModel(model, _objective_weights(model))
        ddp = DistributedDataParallel(
            adapter,
            **objective_ddp_kwargs(),
            gradient_as_bucket_view=True,
            broadcast_buffers=True,
            device_ids=[runtime.topology.local_rank],
            output_device=runtime.topology.local_rank,
        )
        comm = (
            _CommTiming(world_size=stage.world_size)
            if stage.stage_id in SCALING_STAGE_IDS
            else None
        )
        if comm is not None:
            ddp.register_comm_hook(comm, _timed_allreduce_hook)
        optimizer = build_adamw(model, OptimizerConfig()).optimizer
        constructed_initial_state = _compact_full_state_evidence(
            _named_trainable_state(model, gradients=False)
        )
        checkpoint_topology = (
            _checkpoint_topology(runtime.gathered_topology)
            if stage.stage_id in CHECKPOINT_STAGE_IDS
            else None
        )
        checkpoint_binding: Mapping[str, object] | None = None
        checkpoint_evidence: Mapping[str, object] | None = None
        checkpoint_load_evidence: Mapping[str, object] | None = None
        state_cache: dict[PersistenceStreamKey, CachedPersistenceState] = {}
        if stage.stage_id == CHECKPOINT_RESUME_STAGE_ID:
            if checkpoint_topology is None or checkpoint_ownership_state is None:
                raise ContractValidationError("M2E.1 resume checkpoint plan is missing")
            checkpoint_binding = predecessor["checkpoint_binding"]
            state_cache, checkpoint_load_evidence = _load_checkpoint_fresh(
                binding_value=checkpoint_binding,
                git=git,
                profile=profile,
                rank=rank,
                topology=checkpoint_topology,
                model=model,
                optimizer=optimizer,
                ownership_state=checkpoint_ownership_state,
                schedule=schedule,
                ledger_config=model.world_ledger.config,
                device=device,
            )
        initial_state = _compact_full_state_evidence(
            _named_trainable_state(model, gradients=False)
        )
        initial_optimizer = _compact_optimizer_state(optimizer)
        assert_rank_digest_consensus(
            str(initial_state["aggregate_sha256"]),
            label=f"m2e1_{stage.stage_id}_initial_trainable_state",
            device=device,
        )
        assert_rank_digest_consensus(
            str(initial_optimizer["aggregate_sha256"]),
            label=f"m2e1_{stage.stage_id}_initial_optimizer_state",
            device=device,
        )

        component_cursors = _checkpoint_component_cursors(
            schedule, execution_start, stage.local_batch_size
        )
        previous_indices: dict[object, int] = {
            key: cached.chronological_index for key, cached in state_cache.items()
        }
        seen_global_samples: set[str] = set()
        cumulative_active: set[str] = set()
        camera_gradient_step_count = 0
        step_rows: list[Mapping[str, object]] = []
        for step_index in range(execution_start, execution_end):
            component_id = schedule[step_index]
            if device.type == "xpu":
                torch.xpu.reset_peak_memory_stats(device)
            pre_step_barrier_seconds = runtime.barrier()
            prepared = prepared_by_component[component_id]
            cursor = component_cursors[component_id]
            microbatch_references, next_cursor = (
                _prepared_microbatch_references_for_step(
                    prepared,
                    step_index=step_index,
                    cursor=cursor,
                    local_batch_size=stage.local_batch_size,
                    optimizer_steps=stage.optimizer_steps,
                )
            )
            component_cursors[component_id] = next_cursor
            references = tuple(
                reference
                for microbatch in microbatch_references
                for reference in microbatch
            )
            if any(
                stable_owner_rank(
                    reference.persistence_stream_key,
                    world_size=stage.world_size,
                    owner_seed=M2E1_OWNER_SEED,
                )
                != rank
                for reference in references
            ):
                raise ContractValidationError(
                    "M2E.1 local batch contains a non-owner persistence stream"
                )
            local_batches = tuple(
                _rank_local_batch(
                    batch_index=(step_index * stage.local_batch_size) + index,
                    references=microbatch,
                    previous_indices=previous_indices,
                )
                for index, microbatch in enumerate(microbatch_references)
            )
            sample_rows = all_gather_canonical_json(
                {
                    "rank": rank,
                    "component_id": component_id,
                    "sample_uids": [item.sample_uid for item in references],
                    "persistence_stream_keys": [
                        item.persistence_stream_key.canonical_payload()
                        for item in references
                    ],
                    "microbatch_sample_uids": [
                        [item.sample_uid for item in microbatch]
                        for microbatch in microbatch_references
                    ],
                },
                device=device,
            )
            if [int(row["rank"]) for row in sample_rows] != list(
                range(stage.world_size)
            ) or any(row["component_id"] != component_id for row in sample_rows):
                raise ContractValidationError("M2E.1 global sample rank rows differ")
            global_sample_uids = tuple(
                str(uid) for row in sample_rows for uid in row["sample_uids"]
            )
            if (
                not global_sample_uids
                or len(global_sample_uids) != len(set(global_sample_uids))
                or seen_global_samples.intersection(global_sample_uids)
                or len(global_sample_uids)
                > stage.world_size * stage.local_batch_size
            ):
                raise ContractValidationError(
                    "M2E.1 global samples are empty, duplicated, or repeated"
                )
            seen_global_samples.update(global_sample_uids)
            deterministic_seed = _step_seed(
                stage.stage_id, step_index, global_sample_uids
            )
            print(
                json.dumps(
                    {
                        "event": "m2e1_rank_step_started",
                        "stage_id": stage.stage_id,
                        "rank": rank,
                        "logical_step_index": step_index,
                        "local_sample_uids": [
                            item.sample_uid for item in references
                        ],
                        "local_persistence_stream_keys": [
                            item.persistence_stream_key.canonical_payload()
                            for item in references
                        ],
                        "local_chronological_indices": [
                            int(item.chronological_index) for item in references
                        ],
                        "local_microbatch_sample_uids": [
                            [item.sample_uid for item in microbatch]
                            for microbatch in microbatch_references
                        ],
                        "global_sample_uid_count": len(global_sample_uids),
                        "global_sample_uids_sha256": canonical_sha256(
                            list(global_sample_uids)
                        ),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            primary_step_started = time.perf_counter()
            local_empty = not references
            intermediate_snapshots: list[bytes] = []
            boundaries_by_microbatch: list[list[dict[str, object]]] = []
            prior_tensor_bytes_by_microbatch: list[int] = []
            prior_preparation_seconds_by_microbatch: list[float] = []
            if local_empty:
                cpu_batch = None
                cpu_calls: tuple[
                    tuple[object, tuple[object, ...], object, object], ...
                ] = ()
                input_evidence: Mapping[str, object] = {
                    "wall_seconds": 0.0,
                    "main_process_cpu_seconds": 0.0,
                    "payload_timing": {
                        "format": "explicit_empty_owner_rank_zero_io",
                        "stages": {},
                    },
                    "target_free_inference": {
                        "model_input_interface_version": MODEL_INPUT_VERSION_V1_1_0,
                        "root_type": prepared.root_type.value,
                        "sample_uids": [],
                        "future_target_rows_entering_m2a": 0,
                        "ground_truth_identity_used_as_inference_or_association_input": False,
                        "policy": "explicit_empty_owner_rank_no_local_model_input_v1",
                    },
                }
                boundaries: list[dict[str, object]] = []
                persistent_state_preparation_seconds = 0.0
                transient_prior_tensor_bytes = 0
            else:
                prepared_calls = tuple(
                    _prepare_inputs(
                        prepared,
                        microbatch,
                        dataset_root=dataset_root,
                        objective_ids=tuple(
                            sorted(model.objectives.declarations)
                        ),
                    )
                    for microbatch in microbatch_references
                )
                cpu_calls = tuple(
                    (batch, descriptors, supervision, query)
                    for batch, descriptors, supervision, query, _ in prepared_calls
                )
                cpu_batch = (
                    cpu_calls[0][0]
                    if len(cpu_calls) == 1
                    else tuple(call[0] for call in cpu_calls)
                )
                input_evidence = (
                    prepared_calls[0][4]
                    if len(prepared_calls) == 1
                    else _combine_microbatch_input_evidence(
                        tuple(call[4] for call in prepared_calls)
                    )
                )
                prior_started = time.perf_counter()
                first_prior, first_proofs, first_boundaries = _prepare_prior_state(
                    local_batches[0],
                    state_cache,
                    ledger_config=model.world_ledger.config,
                    device=device,
                )
                synchronize_device(device)
                prior_preparation_seconds_by_microbatch.append(
                    time.perf_counter() - prior_started
                )
                prior_tensor_bytes_by_microbatch.append(
                    _logical_tensor_bytes(first_prior)
                )
                boundaries_by_microbatch.append(first_boundaries)
                boundaries = list(first_boundaries)
                persistent_state_preparation_seconds = sum(
                    prior_preparation_seconds_by_microbatch
                )
                transient_prior_tensor_bytes = sum(
                    prior_tensor_bytes_by_microbatch
                )

            payload_decode_seconds, batch_preparation_seconds = (
                _payload_decode_and_batch_preparation_seconds(input_evidence)
            )

            optimizer.zero_grad(set_to_none=True)
            h2d_started = time.perf_counter()
            if local_empty:
                device_calls: tuple[
                    tuple[object, tuple[object, ...], object, object], ...
                ] = ()
            else:
                device_calls = tuple(
                    (
                        move_tensors(batch, device),
                        descriptors,
                        move_tensors(supervision, device),
                        move_tensors(query, device),
                    )
                    for batch, descriptors, supervision, query in cpu_calls
                )
            synchronize_device(device)
            host_to_device_seconds = time.perf_counter() - h2d_started
            pre_forward_barrier_seconds = runtime.barrier()
            if comm is not None:
                comm.reset()
            forward_started = time.perf_counter()
            if local_empty:
                loss = ddp(
                    empty_local_rank=EmptyLocalRankForward(
                        component_id=component_id,
                        root_type=prepared.root_type,
                        global_step=step_index,
                        local_batch_index=step_index,
                    )
                )
            elif len(device_calls) == 1:
                device_batch, descriptors, device_supervision, device_query = (
                    device_calls[0]
                )
                loss = ddp(
                    device_batch,
                    descriptors,
                    device_supervision,
                    device_query,
                    prior=first_prior,
                    ordinal_cross_call_proofs=first_proofs,
                    mask_unit=TrainingMaskUnit.EVIDENCE_TOKEN,
                    mask_fraction=0.25,
                    deterministic_seed=deterministic_seed,
                    bf16=True,
                )
            else:
                templates = tuple(
                    CanonicalMicrobatchForward(
                        args=(batch, descriptors, supervision, query),
                        kwargs={
                            "prior": first_prior if index == 0 else None,
                            "ordinal_cross_call_proofs": (
                                first_proofs if index == 0 else ()
                            ),
                            "mask_unit": TrainingMaskUnit.EVIDENCE_TOKEN,
                            "mask_fraction": 0.25,
                            "deterministic_seed": deterministic_seed,
                            "bf16": True,
                        },
                    )
                    for index, (
                        batch,
                        descriptors,
                        supervision,
                        query,
                    ) in enumerate(device_calls)
                )

                def advance_sequential_microbatch(
                    microbatch_index: int,
                    previous_step: object,
                    template: CanonicalMicrobatchForward,
                ) -> CanonicalMicrobatchForward:
                    previous_world = getattr(previous_step, "full_world", None)
                    if not isinstance(previous_world, WorldLedgerBatchState):
                        raise ContractValidationError(
                            "M2E.1 sequential microbatch lacks World-Ledger state"
                        )
                    previous_snapshot = serialize_world_ledger_snapshot(
                        previous_world
                    )
                    intermediate_snapshots.append(previous_snapshot)
                    _update_sequence_cache(
                        previous_snapshot,
                        microbatch_references[microbatch_index - 1],
                        state_cache,
                        ledger_config=model.world_ledger.config,
                        device=device,
                    )
                    prior_started = time.perf_counter()
                    next_prior, next_proofs, next_boundaries = (
                        _prepare_prior_state(
                            local_batches[microbatch_index],
                            state_cache,
                            ledger_config=model.world_ledger.config,
                            device=device,
                        )
                    )
                    synchronize_device(device)
                    prior_preparation_seconds_by_microbatch.append(
                        time.perf_counter() - prior_started
                    )
                    prior_tensor_bytes_by_microbatch.append(
                        _logical_tensor_bytes(next_prior)
                    )
                    boundaries_by_microbatch.append(next_boundaries)
                    next_kwargs = dict(template.kwargs)
                    next_kwargs.update(
                        {
                            "prior": next_prior,
                            "ordinal_cross_call_proofs": next_proofs,
                        }
                    )
                    return CanonicalMicrobatchForward(
                        args=template.args,
                        kwargs=next_kwargs,
                    )

                loss = ddp(
                    sequential_canonical_microbatches=(
                        SequentialCanonicalMicrobatchForward(
                            microbatches=templates,
                            transition=advance_sequential_microbatch,
                        )
                    )
                )
            synchronize_device(device)
            forward_seconds = time.perf_counter() - forward_started
            if not local_empty:
                if len(boundaries_by_microbatch) != len(microbatch_references):
                    raise ContractValidationError(
                        "M2E.1 sequential persistence boundary evidence differs"
                    )
                boundaries = [
                    row for rows in boundaries_by_microbatch for row in rows
                ]
                persistent_state_preparation_seconds = sum(
                    prior_preparation_seconds_by_microbatch
                )
                transient_prior_tensor_bytes = sum(
                    prior_tensor_bytes_by_microbatch
                )
            if not bool(torch.isfinite(loss.detach()).item()):
                raise ContractValidationError("M2E.1 distributed loss is non-finite")
            backward_started = time.perf_counter()
            loss.backward()
            synchronize_device(device)
            backward_seconds = time.perf_counter() - backward_started
            diagnostics = distributed_gradient_diagnostics(model)
            if diagnostics.nonfinite_parameters or diagnostics.partially_present_parameters:
                raise ContractValidationError(
                    "M2E.1 gradient rank coverage is inconsistent"
                )
            gradient_modules = _gradient_accounting(_module_map(model))
            if any(
                int(row["nonfinite_gradient_values"]) != 0
                for row in gradient_modules.values()
            ):
                raise ContractValidationError("M2E.1 module gradients are non-finite")
            camera_gradients = _camera_gradient_evidence(model)
            camera_gradient_step_count += int(camera_gradients["finite_nonzero"])
            optimizer_started = time.perf_counter()
            optimizer.step()
            synchronize_device(device)
            optimizer_seconds = time.perf_counter() - optimizer_started
            primary_step_seconds = time.perf_counter() - primary_step_started
            post_step_barrier_seconds = runtime.barrier()

            snapshot = adapter.consume_world_snapshot_bytes()
            if not local_empty:
                _update_sequence_cache(
                    snapshot,
                    microbatch_references[-1],
                    state_cache,
                    ledger_config=model.world_ledger.config,
                    device=device,
                )
                if stage.stage_id in SCALING_STAGE_IDS:
                    print(
                        json.dumps(
                            {
                                "event": "m2e1_world_ledger_step_diagnostic",
                                "stage_id": stage.stage_id,
                                "rank": rank,
                                "logical_step_index": step_index,
                                "microbatch_policy_id": (
                                    "owner_affine_chronological_sequential_microbatch_accumulation_v1"
                                    if len(microbatch_references) > 1
                                    else "single_rank_local_batch_v1"
                                ),
                                "microbatches": [
                                    {
                                        "microbatch_index": index,
                                        "sample_uids": [
                                            item.sample_uid
                                            for item in microbatch_references[index]
                                        ],
                                        "states": _world_snapshot_diagnostic_rows(
                                            microbatch_snapshot,
                                            ledger_config=model.world_ledger.config,
                                            device=device,
                                        ),
                                    }
                                    for index, microbatch_snapshot in enumerate(
                                        (*intermediate_snapshots, snapshot)
                                    )
                                ],
                                "states": _world_snapshot_diagnostic_rows(
                                    snapshot,
                                    ledger_config=model.world_ledger.config,
                                    device=device,
                                ),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
            accounting = adapter.last_accounting
            objective_rows = _objective_rows(accounting)
            global_objectives = _global_objective_rows(objective_rows)
            objective_digest = canonical_sha256(global_objectives)
            cumulative_active.update(
                objective_id
                for objective_id, row in objective_rows.items()
                if row["globally_active"] is True
            )
            parameter_state = sampled_parameter_digest(model)
            assert_rank_digest_consensus(
                str(parameter_state["digest"]),
                label=f"m2e1_{stage.stage_id}_step_{step_index + 1}_parameters",
                device=device,
            )
            step_consensus = all_gather_canonical_json(
                {
                    "rank": rank,
                    "step": step_index + 1,
                    "total_loss": _canonical_global_loss(
                        float(accounting.total_loss)
                    ),
                    "objective_global_sha256": objective_digest,
                    "parameter_sha256": parameter_state["digest"],
                    "local_empty": local_empty,
                    "local_sample_count": len(references),
                },
                device=device,
            )
            divergent_surfaces = [
                field
                for field in (
                    "total_loss",
                    "objective_global_sha256",
                    "parameter_sha256",
                )
                if len({row[field] for row in step_consensus}) != 1
            ]
            if divergent_surfaces:
                raise ContractValidationError(
                    "M2E.1 step replicas diverged: "
                    + ",".join(divergent_surfaces)
                )
            timing_interval_role = (
                (
                    "warmup_interval"
                    if step_index - execution_start < int(stage.warmup_steps)
                    else "measured_scaling_interval"
                )
                if stage.stage_id in SCALING_STAGE_IDS
                else "correctness_only_not_throughput"
            )
            timing_surfaces = {
                "payload_decode": payload_decode_seconds,
                "batch_preparation": batch_preparation_seconds,
                "host_to_xpu": host_to_device_seconds,
                "persistent_state_preparation": (
                    persistent_state_preparation_seconds
                ),
                "forward": forward_seconds,
                "backward": backward_seconds,
                "ddp_bucket_synchronization": (
                    comm.first_hook_to_last_callback_span_seconds
                    if comm is not None
                    else 0.0
                ),
                "optimizer": optimizer_seconds,
                "barrier_and_straggler": (
                    pre_step_barrier_seconds
                    + pre_forward_barrier_seconds
                    + post_step_barrier_seconds
                ),
            }
            if tuple(timing_surfaces) != SCALING_TIMING_SURFACES:
                raise ContractValidationError("M2E.1 scaling timing surfaces differ")
            memory = (
                _scaling_memory_evidence(
                    device=device,
                    state_cache=state_cache,
                    ledger_config=model.world_ledger.config,
                    transient_prior_tensor_bytes=transient_prior_tensor_bytes,
                    cpu_batch=cpu_batch,
                )
                if stage.stage_id in SCALING_STAGE_IDS
                else _memory_evidence(device)
            )
            communication = {
                "ddp_bucket_collective_calls": comm.calls if comm is not None else 0,
                "ddp_bucket_logical_tensor_bytes": comm.bytes if comm is not None else 0,
                "sum_bucket_completion_latency_seconds": (
                    comm.sum_bucket_completion_latency_seconds
                    if comm is not None
                    else 0.0
                ),
                "first_hook_to_last_callback_span_seconds": (
                    comm.first_hook_to_last_callback_span_seconds
                    if comm is not None
                    else 0.0
                ),
                "network_wire_bytes_estimated": False,
                "callbacks_synchronized_before_read": True,
                "logical_byte_semantics": (
                    "sum_of_local_ddp_gradient_bucket_tensor_payload_bytes_v1"
                ),
            }
            step_rows.append(
                {
                    "optimizer_step": step_index + 1,
                    "component_id": component_id,
                    "root_type": prepared.root_type.value,
                    "local_rank_empty": local_empty,
                    "local_sample_uids": [item.sample_uid for item in references],
                    "local_microbatch_sample_uids": [
                        [item.sample_uid for item in microbatch]
                        for microbatch in microbatch_references
                    ],
                    "microbatch_execution": {
                        "microbatch_count": len(microbatch_references),
                        "maximum_local_microbatch_size": max(
                            len(microbatch) for microbatch in microbatch_references
                        ),
                        "objective_reduction_semantics": (
                            "objective_numerator_denominator_merge_before_one_ddp_reduction_v1"
                            if len(microbatch_references) > 1
                            else "single_rank_local_batch_v1"
                        ),
                        "persistence_transition_semantics": (
                            "detached_world_state_advanced_between_ordered_microbatches_v1"
                            if len(microbatch_references) > 1
                            else "single_rank_local_batch_v1"
                        ),
                        "optimizer_step_count": 1,
                    },
                    "global_sample_uids": sorted(global_sample_uids),
                    "realized_global_batch_size": len(global_sample_uids),
                    "nominal_global_batch_capacity": (
                        stage.world_size * stage.local_batch_size
                    ),
                    "rank_realized_sample_counts": [
                        len(row["sample_uids"]) for row in sample_rows
                    ],
                    "sequence_state_boundaries": boundaries,
                    "deterministic_step_seed": deterministic_seed,
                    "total_loss": _canonical_global_loss(
                        float(accounting.total_loss)
                    ),
                    "objective_accounting": objective_rows,
                    "forward_collectives": [
                        asdict(row) for row in accounting.forward_collectives
                    ],
                    "active_graph_parameter_rank_counts": dict(
                        adapter.last_active_graph_parameter_rank_counts
                    ),
                    "gradient_diagnostics": {
                        "globally_unused_parameters": list(
                            diagnostics.globally_unused_parameters
                        ),
                        "partially_present_parameters": list(
                            diagnostics.partially_present_parameters
                        ),
                        "nonfinite_parameters": list(
                            diagnostics.nonfinite_parameters
                        ),
                    },
                    "gradient_module_accounting": gradient_modules,
                    "camera_gradient_accounting": camera_gradients,
                    "sampled_parameter_state": parameter_state,
                    "input_pipeline": input_evidence,
                    "timing_interval_role": timing_interval_role,
                    "primary_step_seconds": primary_step_seconds,
                    "timing_surfaces_seconds": timing_surfaces,
                    "communication": communication,
                    "timing_seconds": {
                        "pre_step_barrier_idle": pre_step_barrier_seconds,
                        "primary_input_to_synchronized_optimizer_completion": (
                            primary_step_seconds
                        ),
                        "payload_decode": payload_decode_seconds,
                        "batch_preparation": batch_preparation_seconds,
                        "persistent_state_preparation": (
                            persistent_state_preparation_seconds
                        ),
                        "host_to_xpu": host_to_device_seconds,
                        "forward_including_objective_collectives": forward_seconds,
                        "backward_including_ddp_collectives": backward_seconds,
                        "ddp_bucket_synchronization": timing_surfaces[
                            "ddp_bucket_synchronization"
                        ],
                        "optimizer": optimizer_seconds,
                        "post_step_barrier_idle": post_step_barrier_seconds,
                    },
                    "memory": memory,
                }
            )

        required_active = _REQUIRED_ACTIVE_OBJECTIVES[stage.stage_id]
        if not required_active.issubset(cumulative_active):
            raise ContractValidationError(
                "M2E.1 stage did not activate its required objectives"
            )
        if stage.stage_id in (
            {"w24_physical_multimodal_correctness"}
            | CHECKPOINT_STAGE_IDS
            | SCALING_STAGE_IDS
        ) and camera_gradient_step_count <= 0:
            raise ContractValidationError(
                "M2E.1 camera-bearing stage lacks a finite nonzero camera gradient"
            )
        final_state = _compact_full_state_evidence(
            _named_trainable_state(model, gradients=False)
        )
        final_optimizer = _compact_optimizer_state(optimizer)
        assert_rank_digest_consensus(
            str(final_state["aggregate_sha256"]),
            label=f"m2e1_{stage.stage_id}_final_trainable_state",
            device=device,
        )
        assert_rank_digest_consensus(
            str(final_optimizer["aggregate_sha256"]),
            label=f"m2e1_{stage.stage_id}_final_optimizer_state",
            device=device,
        )
        cache_rows = _state_cache_summary(
            state_cache,
            ledger_config=model.world_ledger.config,
            device=device,
        )
        final_rank_local_rng_state = (
            distributed_rank_local_rng_state_digest(
                capture_rng_state(), topology=checkpoint_topology, rank=rank
            )
            if checkpoint_topology is not None
            else None
        )
        if stage.stage_id == CHECKPOINT_SPLIT_STAGE_ID:
            if checkpoint_topology is None or checkpoint_ownership_state is None:
                raise ContractValidationError("M2E.1 split checkpoint plan is missing")
            sampler_state = _sampler_checkpoint_state(
                next_global_step=CHECKPOINT_COMPLETED_STEP,
                component_occurrences=dict(
                    Counter(schedule[:CHECKPOINT_COMPLETED_STEP])
                ),
                mixture_state=_checkpoint_mixture_state(
                    schedule, CHECKPOINT_COMPLETED_STEP
                ),
                state_cache=state_cache,
            )
            checkpoint_binding, checkpoint_evidence = _publish_checkpoint(
                git=git,
                profile=profile,
                rank=rank,
                topology=checkpoint_topology,
                model=model,
                optimizer=optimizer,
                sampler_state=sampler_state,
                ownership_state=checkpoint_ownership_state,
                state_cache=state_cache,
                ledger_config=model.world_ledger.config,
                device=device,
            )
        rank_payload: dict[str, object] = {
            "format_id": FORMAT_ID,
            "policy_id": result_policy_id,
            "outcome": result_outcome,
            "qualification_disposition": (
                "diagnostic_only_not_a_m2e1_gate"
                if diagnostic_association_replay
                else "formal_ordered_m2e1_gate"
            ),
            "git": dict(git),
            "profile": profile.evidence_payload(),
            "selected_stage": {
                "stage_id": stage.stage_id,
                "kind": stage.kind,
                "world_size": stage.world_size,
                "optimizer_steps": stage.optimizer_steps,
                "local_batch_size": stage.local_batch_size,
            },
            "predecessor_evidence": predecessor,
            "rank": rank,
            "topology": runtime.topology.to_dict(),
            "schedule": list(schedule),
            "component_occurrence_counts": occurrence_counts,
            "logical_execution_range": {
                "start_optimizer_step_inclusive": execution_start,
                "end_optimizer_step_exclusive": execution_end,
                "full_schedule_optimizer_steps": len(schedule),
            },
            "catalog_plan_stage_id": catalog_stage.stage_id,
            "component_preparation_seconds": preparation_seconds,
            "component_preparation": _json_safe({
                component_id: dict(prepared.preparation)
                for component_id, prepared in prepared_by_component.items()
            }),
            "camera_backbone": _json_safe(camera_identity),
            "model_construction": _json_safe(construction),
            "required_active_objectives": sorted(required_active),
            "cumulative_active_objectives": sorted(cumulative_active),
            "camera_gradient_step_count": camera_gradient_step_count,
            "constructed_initial_trainable_state": constructed_initial_state,
            "initial_trainable_state": initial_state,
            "initial_optimizer_state": initial_optimizer,
            "final_trainable_state": final_state,
            "final_optimizer_state": final_optimizer,
            "final_rank_local_rng_state": final_rank_local_rng_state,
            "steps": step_rows,
            "persistence_state_cache": list(cache_rows),
            "persistence_state_cache_sha256": canonical_sha256(list(cache_rows)),
            "ddp_logging": ddp_logging_data(ddp),
            "optimizer_steps_executed": execution_end - execution_start,
            "logical_optimizer_steps_completed": execution_end,
            "elapsed_seconds": time.perf_counter() - started,
            "pretraining_campaign_started": False,
            "m2f_a_started": False,
            "checkpoint_published": stage.stage_id == CHECKPOINT_SPLIT_STAGE_ID,
            "checkpoint_binding": checkpoint_binding,
            "checkpoint_evidence": checkpoint_evidence,
            "checkpoint_load_evidence": checkpoint_load_evidence,
            "raw_dataset_mutated": False,
            "source_sha256": {
                path.relative_to(ROOT).as_posix(): file_sha256(path)
                for path in (
                    DEFAULT_M2E1_PROFILE_PATH,
                    Path(__file__).resolve(),
                    ROOT / "geoproof/training/m2e1_multinode.py",
                    ROOT / "configs/training/geoproof_camera_training_eligibility_v0_1.yaml",
                    CHECKPOINT_CONFIG,
                )
            },
        }
        if stage.stage_id == CHECKPOINT_RESUME_STAGE_ID:
            rank_payload["resume_equivalence"] = _validate_resume_equivalence(
                split_global_path=arguments.predecessor_evidence,
                rank=rank,
                rank_payload=rank_payload,
                git=git,
            )
        rank_binding = _publish_json(
            output_root / f"rank-{rank:05d}.json", rank_payload
        )
        compact = {
            "rank": rank,
            "outcome": result_outcome,
            "binding": rank_binding,
            "final_trainable_state_sha256": final_state["aggregate_sha256"],
            "final_optimizer_state_sha256": final_optimizer["aggregate_sha256"],
            "local_sample_count": sum(
                len(row["local_sample_uids"]) for row in step_rows
            ),
            "empty_step_count": sum(
                bool(row["local_rank_empty"]) for row in step_rows
            ),
            "persistence_state_cache_sha256": rank_payload[
                "persistence_state_cache_sha256"
            ],
            "cumulative_active_objectives": sorted(cumulative_active),
            "camera_gradient_step_count": camera_gradient_step_count,
            "checkpoint_published": rank_payload["checkpoint_published"],
            "checkpoint_binding": checkpoint_binding,
            "resume_equivalence_pass": (
                rank_payload.get("resume_equivalence", {}).get(
                    "rank_equivalence_pass"
                )
                if isinstance(rank_payload.get("resume_equivalence"), Mapping)
                else None
            ),
            "scaling_steps": [
                {
                    "optimizer_step": row["optimizer_step"],
                    "timing_interval_role": row["timing_interval_role"],
                    "local_sample_count": len(row["local_sample_uids"]),
                    "global_sample_uids_sha256": _canonical_sha256(
                        row["global_sample_uids"]
                    ),
                    "realized_global_batch_size": row[
                        "realized_global_batch_size"
                    ],
                    "primary_step_seconds": row["primary_step_seconds"],
                    "timing_surfaces_seconds": row[
                        "timing_surfaces_seconds"
                    ],
                    "communication": row["communication"],
                    "memory_surfaces": row["memory"].get(
                        "required_surfaces", {}
                    ),
                }
                for row in step_rows
            ],
            "maximum_xpu_peak_allocated_bytes": max(
                int(row["memory"]["xpu_peak_allocated_bytes"])
                for row in step_rows
            ),
            "maximum_host_rss_bytes": max(
                int(row["memory"]["host_rss_bytes"]) for row in step_rows
            ),
            "elapsed_seconds": rank_payload["elapsed_seconds"],
        }
        gathered = all_gather_canonical_json(compact, device=device)
        if (
            [int(row["rank"]) for row in gathered]
            != list(range(stage.world_size))
            or any(row["outcome"] != result_outcome for row in gathered)
            or len({row["final_trainable_state_sha256"] for row in gathered}) != 1
            or len({row["final_optimizer_state_sha256"] for row in gathered}) != 1
        ):
            raise ContractValidationError("M2E.1 rank evidence lacks consensus")
        if stage.stage_id == CHECKPOINT_SPLIT_STAGE_ID and (
            any(row["checkpoint_published"] is not True for row in gathered)
            or any(row["checkpoint_binding"] != checkpoint_binding for row in gathered)
        ):
            raise ContractValidationError("M2E.1 checkpoint rank bindings disagree")
        if stage.stage_id == CHECKPOINT_RESUME_STAGE_ID and any(
            row["resume_equivalence_pass"] is not True for row in gathered
        ):
            raise ContractValidationError("M2E.1 resume equivalence lacks rank consensus")
        scaling_measurement = (
            _scaling_measurement_summary(gathered, stage=stage)
            if stage.stage_id in SCALING_STAGE_IDS
            else None
        )
        scaling_comparison = (
            _scaling_predecessor_comparison(
                stage_id=stage.stage_id,
                current=scaling_measurement,
                predecessor_path=arguments.predecessor_evidence,
                authenticated_predecessor=predecessor,
            )
            if scaling_measurement is not None
            else None
        )
        global_payload: Mapping[str, object] | None = None
        if rank == 0:
            global_payload = {
                "format_id": FORMAT_ID,
                "policy_id": result_policy_id,
                "outcome": result_outcome,
                "qualification_disposition": (
                    "diagnostic_only_not_a_m2e1_gate"
                    if diagnostic_association_replay
                    else "formal_ordered_m2e1_gate"
                ),
                "git": dict(git),
                "profile": profile.evidence_payload(),
                "selected_stage": rank_payload["selected_stage"],
                "predecessor_evidence": predecessor,
                "topology": topology,
                "schedule": list(schedule),
                "component_occurrence_counts": occurrence_counts,
                "logical_execution_range": rank_payload[
                    "logical_execution_range"
                ],
                "catalog_plan_stage_id": catalog_stage.stage_id,
                "rank_count": stage.world_size,
                "rank_summaries": list(gathered),
                "global_unique_sample_count": len(seen_global_samples),
                "global_unique_sample_uids_sha256": canonical_sha256(
                    sorted(seen_global_samples)
                ),
                "required_active_objectives": sorted(required_active),
                "cumulative_active_objectives": sorted(
                    set().union(
                        *(
                            set(row["cumulative_active_objectives"])
                            for row in gathered
                        )
                    )
                ),
                "replicated_trainable_and_optimizer_state_consensus": True,
                "optimizer_steps_executed": execution_end - execution_start,
                "logical_optimizer_steps_completed": execution_end,
                "checkpoint_published": (
                    stage.stage_id == CHECKPOINT_SPLIT_STAGE_ID
                ),
                "checkpoint_binding": checkpoint_binding,
                "scaling_measurement": scaling_measurement,
                "scaling_predecessor_comparison": scaling_comparison,
                "resume_equivalence": (
                    {
                        "policy_id": (
                            "exact_w24_uninterrupted_vs_fresh_process_resume_v1"
                        ),
                        "all_rank_equivalence_pass": True,
                        "rank_count": M2E1_WORLD_SIZE,
                        "control_global_path": rank_payload[
                            "resume_equivalence"
                        ]["control_global_path"],
                        "control_global_raw_sha256": rank_payload[
                            "resume_equivalence"
                        ]["control_global_raw_sha256"],
                        "split_global_path": rank_payload[
                            "resume_equivalence"
                        ]["split_global_path"],
                        "split_global_raw_sha256": rank_payload[
                            "resume_equivalence"
                        ]["split_global_raw_sha256"],
                    }
                    if stage.stage_id == CHECKPOINT_RESUME_STAGE_ID
                    else None
                ),
                "pretraining_campaign_started": False,
                "m2f_a_started": False,
                "raw_dataset_mutated": False,
                "elapsed_seconds_maximum": max(
                    float(row["elapsed_seconds"]) for row in gathered
                ),
            }
            binding = _publish_json(output_root / "global.json", global_payload)
            print(
                json.dumps(
                    {
                        "event": (
                            "m2e1_association_replay_diagnostic_completed"
                            if diagnostic_association_replay
                            else "m2e1_training_stage_completed"
                        ),
                        "stage_id": stage.stage_id,
                        "output": str((output_root / "global.json").resolve()),
                        **binding,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        runtime.barrier()
        return global_payload
    finally:
        runtime.close()


def main() -> None:
    run(_parser().parse_args())


if __name__ == "__main__":
    main()
