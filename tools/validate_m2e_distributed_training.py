"""Bounded M2E DDP correctness, scaling, stability, and resume validation.

This is validation infrastructure, not a pretraining entry point.  The same
production path is used for one, two, twelve, and twenty-four processes:
``torch.distributed`` is initialized first, the frozen M2D model is wrapped by
the exact global numerator/denominator adapter, and DDP owns every backward.
Aurora uses XCCL/XPU; focused host tests use Gloo/CPU.

The evidence bounds are intentionally hard.  Reference, equivalence, scale,
and resume runs may execute at most ten optimizer steps.  Stability runs may
execute at most one hundred.  No option in this tool starts a pretraining
schedule or changes the frozen scientific interfaces.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, fields, is_dataclass
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

PRIOR_STATE_PREPARATION_SCOPE = (
    "sequence_boundary_validation_and_host_snapshot_deserialize_to_"
    "step_device_synchronized_v1"
)
RUNNER_INVOCATION_IDENTITY_SCHEME = (
    "canonical_compact_json_runner_sys_argv_tail_sha256_v1"
)
PER_STEP_REQUIRED_POSITIVE_GRADIENT_MODULE_GROUPS = ("M2A", "M2B")
STAGE_REQUIRED_POSITIVE_GRADIENT_MODULE_GROUPS = ("M2A", "M2B", "M2C")
STAGE_AGGREGATED_SELECTION_DEPENDENT_GRADIENT_MODULE_GROUPS = ("M2C",)
STABILITY_CHECKPOINT_INTERVAL_STEPS = 20
STABILITY_CHECKPOINT_ROOT_POLICY_ID = (
    "study_scoped_run_id_latest_complete_plus_active_restart_source_v1"
)
STABILITY_CHECKPOINT_MIGRATION_POLICY_ID = (
    "verified_source_identity_load_then_current_identity_republication_v1"
)
STABILITY_CHECKPOINT_MIGRATION_ATTESTATION_FORMAT_ID = (
    "geoproof-m2e-stability-checkpoint-migration-attestation-v1"
)
STABILITY_CHECKPOINT_MIGRATION_ALLOWED_CHANGED_PATHS = frozenset(
    {
        "geoproof/training/distributed_checkpoint.py",
        "geoproof/training/distributed_runtime.py",
        "jobs/aurora/m2e_distributed_training.pbs",
        "tests/test_m2e_distributed_runtime.py",
        "tests/test_m2e_distributed_training_tool.py",
        "tests/test_m2e_run_manifest.py",
        "tools/capture_m2e_run_manifest.py",
        "tools/validate_m2e_distributed_training.py",
    }
)
M2E_PROGRESS_JOURNAL_FORMAT_ID = "geoproof-m2e-progress-journal-v1"
M2E_PROGRESS_RECORD_DIGEST_SCHEME = "canonical_compact_json_self_null_sha256_v1"

from geoproof.adapters.opencood_family import (  # noqa: E402
    opencood_reference_receiver_id,
)
from geoproof.adapters.opv2v import (  # noqa: E402
    OPV2VAdapter,
    OPV2VAdapterConfig,
    OPV2VReceiverPolicy,
)
from geoproof.adapters.v2x_seq_tfd import (  # noqa: E402
    TFDAdapterConfig,
    V2XSeqTFDAdapter,
)
from geoproof.contracts.v1_5 import TrajectoryProduct  # noqa: E402
from geoproof.exceptions import ContractValidationError  # noqa: E402
from geoproof.model_input import (  # noqa: E402
    CooperativeBatch,
    CooperativeWindow,
    ModelInputConfig,
    build_cooperative_batch,
    build_cooperative_windows,
    build_trajectory_batch,
    collect_payload_timing,
    move_tensors,
    target_free_inference_view,
    validate_batch,
)
from geoproof.model_input.identity import cooperative_sample_uid  # noqa: E402
from geoproof.overlays.engine import OverlayBundle  # noqa: E402
from geoproof.task_heads.supervision import (  # noqa: E402
    build_physical_task_supervision,
    build_trajectory_task_supervision,
    forecast_query_from_history_windows,
    mark_history_only_trajectory_batch,
)
from geoproof.task_heads.heads import WorldStateTaskHeads  # noqa: E402
from geoproof.task_heads.types import (  # noqa: E402
    BatchRootType,
    HistoryOnlyTrajectoryInput,
    TrainingMaskCode,
)
from geoproof.training.checkpoint import (  # noqa: E402
    REQUIRED_INTERFACE_IDENTITIES,
    TrainingCheckpointIdentity,
    TrainingProgress,
)
from geoproof.training.availability import resolve_objective_masks  # noqa: E402
from geoproof.training.distributed import (  # noqa: E402
    CanonicalMicrobatchForward,
    DistributedObjectiveModel,
    EmptyLocalRankForward,
    build_empty_local_objective_results,
    distributed_gradient_diagnostics,
    objective_ddp_kwargs,
    reduce_objective_results,
)
from geoproof.training.distributed_checkpoint import (  # noqa: E402
    DistributedCheckpointIdentity,
    DistributedRankPlacement,
    DistributedRankShardDescriptor,
    DistributedTopology as CheckpointTopology,
    M2E_RANK_VALIDATION_CONTINUATION_DIGEST_SCHEME,
    M2E_RANK_VALIDATION_CONTINUATION_FORMAT_ID,
    PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME,
    MANIFEST_DIGEST_SCHEME as CHECKPOINT_MANIFEST_DIGEST_SCHEME,
    _fsync_parent as _fsync_checkpoint_parent,
    _load_manifest as _load_distributed_checkpoint_manifest,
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
    sampled_gradient_digest,
    sampled_parameter_digest,
    synchronize_device,
)
from geoproof.training.distributed_sampling import (  # noqa: E402
    DISTRIBUTED_SAMPLING_POLICY_ID,
    DistributedSampleRef,
    DistributedSequenceKey,
    LastBatchPolicy,
    OWNER_RANK_SCHEME,
    build_rank_epoch_plan,
    deterministic_intervention_seed,
    draw_global_component,
    stable_owner_rank,
)
from geoproof.training.persistence_stream import (  # noqa: E402
    PERSISTENCE_COLLISION_AUDIT_POLICY_ID,
    PERSISTENCE_OCCURRENCE_REFERENCE_SCHEME,
    PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID,
    PERSISTENCE_STREAM_CURSOR_POLICY_ID,
    PERSISTENCE_STREAM_KEY_SCHEME,
    PERSISTENCE_STREAM_KEY_VERSION,
    PERSISTENCE_STREAM_POLICY_ID,
    ComponentPersistenceInventory,
    PersistenceOccurrenceRef,
    PersistenceReferenceKind,
    PersistenceStreamCursor,
    PersistenceStreamKey,
    assert_same_persistence_stream,
    audit_component_persistence_collisions,
    persistence_stream_owner_assignment_digest,
)
from geoproof.training.mixture import TypedRootMixtureScheduler  # noqa: E402
from geoproof.training.objectives.foundation import (  # noqa: E402
    ConflictPreservationObjective,
)
from geoproof.training.optimizer import (  # noqa: E402
    build_adamw,
    parameter_group_identity,
)
from geoproof.training.provenance import (  # noqa: E402
    PretrainedArtifactIdentity,
    SchemaIdentity,
    capture_rng_state,
    restore_rng_state,
    seed_reproducibly,
)
from geoproof.training.production_catalog import (  # noqa: E402
    PRODUCTION_COMPONENT_BINDINGS,
    canonicalize_global_catalog,
    enumerate_complete_persistence_inventories,
    prepare_owned_training_component,
)
from geoproof.training.schedule import build_scheduler  # noqa: E402
from geoproof.training.types import (  # noqa: E402
    DATASET_MIXTURE_VERSION,
    OBJECTIVE_REGISTRY_VERSION,
    TRAINING_INTERFACE_VERSION,
    OrdinalCrossCallMonotoneProof,
    OptimizerConfig,
    ScheduleConfig,
    TrainingMaskUnit,
)
from geoproof.world_ledger.frame import (  # noqa: E402
    build_cooperative_ledger_descriptors,
    build_trajectory_ledger_descriptors,
)
from geoproof.world_ledger.snapshot import (  # noqa: E402
    load_world_ledger_snapshot,
    serialize_world_ledger_snapshot,
    world_ledger_active_tensor_bytes,
    world_ledger_archive_bytes,
)
from geoproof.world_ledger.types import WorldLedgerBatchState  # noqa: E402
from geoproof.world_ledger.types import HypothesisLifecycleCode  # noqa: E402
from geoproof.neural.camera import (  # noqa: E402
    SIGLIP2_MODEL_ID,
    SIGLIP2_REVISION,
    SIGLIP2_WEIGHT_SHA256,
    SIGLIP2_WEIGHT_SIZE_BYTES,
)
from tools.measure_m2d_training_profiles import (  # noqa: E402
    _build_model,
    _empty_forecast_query,
    _gradient_accounting,
    _module_map,
    _physical_training_windows,
    _trajectory_training_window_pairs,
)
from tools.audit_m1d_windows import (  # noqa: E402
    TargetIdentity,
    _m1c_target,
)
from tools.capture_m2e_run_manifest import (  # noqa: E402
    _conditional_scale_gate as _capture_conditional_scale_gate,
    _git_identity as _capture_git_identity,
    _json_artifact_identity as _capture_json_artifact_identity,
    _verify_manifest_closure as _capture_verify_manifest_closure,
    verify_manifest_digest,
)


FORMAT_ID = "geoproof.m2e.distributed_validation.v0.1"
EQUIVALENCE_ORACLE_FORMAT_ID = (
    "geoproof.m2e.full_tensor_equivalence_oracle.v1"
)
EQUIVALENCE_ORACLE_POLICY_ID = (
    "full_elementwise_w1_b2_vs_w2_b1_equivalence_v1"
)
EQUIVALENCE_ORACLE_INDEX_VERSION = "1.2.0"
EQUIVALENCE_ORACLE_INDEX_RAW_SHA256_SCHEME = (
    "sha256_raw_equivalence_tensor_bundle_index_file_bytes_v1"
)
EQUIVALENCE_ORACLE_MEMBER_RAW_SHA256_SCHEME = (
    "sha256_raw_little_endian_contiguous_tensor_member_file_bytes_v1"
)
EQUIVALENCE_ORACLE_LOADER_POLICY_ID = (
    "canonical_json_index_raw_tensor_members_no_pickle_v1"
)
EQUIVALENCE_ORACLE_RAW_TENSOR_ENCODING_SCHEME = (
    "torch_dtype_shape_c_contiguous_little_endian_bytes_v1"
)
EQUIVALENCE_ABSOLUTE_TOLERANCE = 1.0e-5
EQUIVALENCE_RELATIVE_TOLERANCE = 5.0e-5
EQUIVALENCE_RELATIVE_DENOMINATOR_EPSILON = 1.0e-12
CANONICAL_PAYLOAD_SCHEME = "canonical_json_compact_utf8_self_null_v1"
TOPOLOGY_DIGEST_SCHEME = "canonical_json_compact_utf8_v1"
CHECKPOINT_MANIFEST_RAW_SHA256_SCHEME = (
    "sha256_raw_distributed_checkpoint_manifest_file_bytes_v1"
)
OBJECTIVE_GRADIENT_SHARED_PARAMETER_NAMES = (
    "world_ledger.association.evidence_projection.0.weight",
    "world_ledger.association.evidence_projection.0.bias",
    "world_ledger.hypothesis_update.evidence_projection.0.weight",
    "world_ledger.hypothesis_update.evidence_projection.0.bias",
    "world_ledger.context_memory_update.0.weight",
    "world_ledger.context_memory_update.0.bias",
)
AUTHORIZED_WORLD_SIZES = (1, 2, 12, 24, 48, 96)
CONDITIONAL_WORLD_SIZES = (48, 96)
CORRECTNESS_STEP_MAXIMUM = 10
STABILITY_STEP_MAXIMUM = 100
CHECKPOINT_RANK_LOGICAL_BYTES_MAXIMUM = 8 * 1024**3
COLLECTIVE_JSON_PAYLOAD_BYTES_MAXIMUM = 1_048_576
OWNER_SEED = 8_102_026
ORDER_SEED = 8_112_026
MIXTURE_SEED = 2_026
BASE_SEED = 2_026
PHYSICAL_EQUIVALENCE_COMPONENT = "opv2v_multimodal_train"
PHYSICAL_SCALE_COMPONENT = "dair_c_multimodal_train"
TRAJECTORY_COMPONENT = "tfd_single_infrastructure_train"
MIXTURE_CONFIG = ROOT / "configs/training/geoproof_dataset_mixture_v0_1.yaml"
OBJECTIVE_CONFIG = ROOT / "configs/training/geoproof_pretraining_objectives_v0_1.yaml"
TASK_MATRIX_CONFIG = ROOT / "configs/training/geoproof_task_availability_v0_1.yaml"
TRAINING_CONFIG = ROOT / "configs/training/geoproof_distributed_training_v0_1.yaml"
CHECKPOINT_CONFIG = ROOT / "configs/training/geoproof_distributed_checkpoint_v0_1.yaml"
OBJECTIVE_REDUCTION_POLICY_ID = (
    "sum_rank_numerators_over_sum_rank_denominators_ddp_average_corrected_v1"
)
OBJECTIVE_TEMPORAL_STREAM_POLICY_ID = (
    "same_persistence_stream_only_fail_closed_v1"
)
PERSISTENCE_STATE_CACHE_POLICY_ID = (
    "resident_host_canonical_snapshot_per_persistence_stream_v1"
)
LAUNCHER_POLICY_ID = "mpiexec_pals_one_process_per_xpu_tile_v1"
RENDEZVOUS_INIT_METHOD = "env://"

INTERFACE_IDENTITIES = (
    ("dataset_contract", "1.5", "schemas/geoproof_dataset_contract_v1_5.schema.json"),
    ("model_input_interface", "1.0.2", "schemas/geoproof_model_input_v1_0_2.schema.json"),
    ("evidence_token_interface", "0.1.1", "schemas/geoproof_evidence_token_interface_v0_1_1.schema.json"),
    ("composed_evidence_interface", "0.1.0", "schemas/geoproof_composed_evidence_interface_v0_1.schema.json"),
    ("world_ledger_interface", "0.1.1", "schemas/geoproof_world_ledger_interface_v0_1_1.schema.json"),
    ("world_ledger_snapshot", "0.1.1", "schemas/geoproof_world_ledger_snapshot_v0_1_1.schema.json"),
    ("task_head_interface", "0.1.0", "schemas/geoproof_task_head_interface_v0_1.schema.json"),
    ("objective_registry_interface", "0.1.0", "schemas/geoproof_objective_registry_v0_1.schema.json"),
    ("training_checkpoint", "0.1.0", "schemas/geoproof_training_checkpoint_v0_1.schema.json"),
)
FROZEN_M2E_MODEL_INPUT_VERSION = next(
    version
    for name, version, _path in INTERFACE_IDENTITIES
    if name == "model_input_interface"
)

FIXED_PHYSICAL_REPRESENTATIVES = (
    ("test", "2021_08_18_19_48_05", "000068", "1045"),
    ("test", "2021_08_20_21_10_24", "000069", "1996"),
)
INTENTIONALLY_MASKED_OBJECTIVES = (
    "masked_evidence_reconstruction",
    "full_partial_world_consistency",
)
SEMANTIC_EXPOSURE_COUNT_FIELDS = (
    "sample_count",
    "camera_payload_count",
    "camera_tensor_image_count",
    "lidar_payload_count",
    "lidar_valid_point_count",
    "map_feature_record_count",
    "traffic_signal_record_count",
    "canonical_input_object_count",
    "canonical_input_track_count",
    "trajectory_state_count",
    "detection_target_count",
    "semantic_target_count",
    "tracking_target_count",
    "forecast_target_count",
    "forecast_valid_target_element_count",
    "forecast_query_valid_count",
    "world_ledger_consumed_evidence_uid_count",
)
MODEL_INPUT_EXPOSURE_COUNT_FIELDS = (
    "sample_count",
    "camera_payload_count",
    "camera_tensor_image_count",
    "lidar_payload_count",
    "lidar_valid_point_count",
    "map_feature_record_count",
    "traffic_signal_record_count",
    "canonical_input_object_count",
    "canonical_input_track_count",
    "trajectory_state_count",
    "forecast_query_valid_count",
    "world_ledger_consumed_evidence_uid_count",
)
LOSS_SIDE_EXPOSURE_COUNT_FIELDS = (
    "full_annotated_batch_object_count",
    "full_annotated_batch_track_count",
    "detection_target_count",
    "semantic_target_count",
    "tracking_target_count",
    "forecast_target_count",
    "forecast_valid_target_element_count",
)


@dataclass(frozen=True, slots=True)
class RunContract:
    run_id: str
    scaling_study_id: str
    mode: str
    root_family: str
    scaling_semantics: str
    world_size: int
    optimizer_steps: int
    per_rank_microbatch_size: int
    device_type: str
    backend: str
    precision: str
    conditional_scale_approval_id: str | None

    @property
    def step_maximum(self) -> int:
        return (
            STABILITY_STEP_MAXIMUM
            if self.mode == "stability"
            else CORRECTNESS_STEP_MAXIMUM
        )

    @property
    def global_batch_size(self) -> int:
        return self.world_size * self.per_rank_microbatch_size

    def validate(self) -> None:
        for label, value in (
            ("run ID", self.run_id),
            ("scaling study ID", self.scaling_study_id),
        ):
            if (
                not isinstance(value, str)
                or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value)
                is None
            ):
                raise ContractValidationError(f"M2E {label} is not stable")
        if self.mode not in {"reference", "equivalence", "scale", "stability", "resume"}:
            raise ContractValidationError("Unknown M2E validation mode")
        if self.root_family not in {"physical", "trajectory", "mixed"}:
            raise ContractValidationError("Unknown M2E root family")
        if self.scaling_semantics not in {
            "correctness",
            "strong_scaling",
            "scaled_batch",
            "bounded_stability",
        }:
            raise ContractValidationError("Unknown M2E scaling semantics")
        if self.world_size not in AUTHORIZED_WORLD_SIZES:
            raise ContractValidationError("M2E world size is outside the authorized ladder")
        if self.world_size in CONDITIONAL_WORLD_SIZES and (
            not isinstance(self.conditional_scale_approval_id, str)
            or not self.conditional_scale_approval_id
            or self.conditional_scale_approval_id.strip()
            != self.conditional_scale_approval_id
            or any(character.isspace() for character in self.conditional_scale_approval_id)
        ):
            raise ContractValidationError(
                "48/96-XPU validation requires a non-derived explicit approval ID"
            )
        if self.world_size in CONDITIONAL_WORLD_SIZES and self.mode != "scale":
            raise ContractValidationError("48/96-XPU authorization is scale-mode only")
        if (
            self.mode == "scale"
            and self.world_size >= 24
            and self.scaling_semantics != "scaled_batch"
        ):
            raise ContractValidationError(
                "W24+ XPU scale validation must be labeled scaled_batch"
            )
        if (
            self.world_size not in CONDITIONAL_WORLD_SIZES
            and self.conditional_scale_approval_id is not None
        ):
            raise ContractValidationError(
                "Non-conditional M2E stages cannot claim continuation approval"
            )
        if not 1 <= self.optimizer_steps <= self.step_maximum:
            raise ContractValidationError("M2E optimizer-step bound was exceeded")
        if not 1 <= self.per_rank_microbatch_size <= 4:
            raise ContractValidationError("M2E per-rank microbatch must be in [1,4]")
        if (self.backend, self.device_type) not in {("gloo", "cpu"), ("xccl", "xpu")}:
            raise ContractValidationError("M2E backend/device pairing is invalid")
        if self.precision == "bf16" and self.device_type != "xpu":
            raise ContractValidationError("BF16 validation is XPU-only")
        if self.precision not in {"fp32", "bf16"}:
            raise ContractValidationError("M2E precision is unsupported")
        if self.mode in {"reference", "equivalence"} and self.scaling_semantics != "strong_scaling":
            raise ContractValidationError(
                "The exact W1 B2 versus W2 B1 comparator is strong_scaling"
            )
        if (
            self.mode == "scale"
            and self.world_size in {12, 24, 48, 96}
            and self.scaling_semantics == "strong_scaling"
        ):
            raise ContractValidationError(
                "Growing-batch W12+ validation cannot be labeled strong_scaling"
            )
        if self.mode == "reference" and (
            self.world_size != 1
            or self.optimizer_steps != 1
            or self.per_rank_microbatch_size != 2
            or self.root_family == "mixed"
        ):
            raise ContractValidationError("Reference mode is the exact one-rank B=2 fixture")
        if self.mode == "equivalence" and (
            self.world_size != 2
            or self.optimizer_steps != 1
            or self.per_rank_microbatch_size != 1
            or self.root_family == "mixed"
        ):
            raise ContractValidationError("Equivalence mode is the exact two-rank B=1 fixture")
        if self.mode == "stability" and (
            self.scaling_semantics != "bounded_stability"
            or self.world_size != 12
            or self.root_family != "mixed"
            or self.optimizer_steps < 3
        ):
            raise ContractValidationError(
                "Bounded stability is authorized only for the W=12 full mixed "
                "route with one warmup and at least two measured optimizer intervals"
            )
        if self.root_family == "mixed" and self.per_rank_microbatch_size != 1:
            raise ContractValidationError(
                "Current exact uneven mixed validation requires per-rank microbatch one"
            )
        if self.mode != "stability" and self.scaling_semantics == "bounded_stability":
            raise ContractValidationError("Bounded-stability semantics require stability mode")
        if self.mode == "resume" and (
            self.root_family != "physical" or self.per_rank_microbatch_size != 1
        ):
            raise ContractValidationError(
                "Resume validation uses one sequence-capable OPV2V continuation per rank"
            )
        if self.mode == "resume" and self.world_size not in {1, 2, 12}:
            raise ContractValidationError(
                "Bounded v0.1 resume validation is authorized only at W=1, W=2, or W=12"
            )
        if self.mode == "resume" and (
            self.optimizer_steps < 2 or self.optimizer_steps % 2 != 0
        ):
            raise ContractValidationError(
                "Resume validation requires an even N >= 2 for exact N/2 phases"
            )


def _artifact_contract(
    contract: RunContract, *, resume_phase: str | None
) -> Mapping[str, object]:
    if resume_phase not in {None, "uninterrupted", "save_half", "load_half"}:
        raise ContractValidationError("Artifact resume phase is invalid")
    return {
        **asdict(contract),
        "resume_phase": resume_phase,
        "persistence_stream_policy_id": PERSISTENCE_STREAM_POLICY_ID,
        "persistence_stream_key_version": PERSISTENCE_STREAM_KEY_VERSION,
        "persistence_stream_key_scheme": PERSISTENCE_STREAM_KEY_SCHEME,
        "sequence_ownership_policy_id": OWNER_RANK_SCHEME,
        "persistence_stream_cursor_policy_id": (
            PERSISTENCE_STREAM_CURSOR_POLICY_ID
        ),
        "persistence_stream_checkpoint_policy_id": (
            PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID
        ),
        "persistence_occurrence_reference_scheme": (
            PERSISTENCE_OCCURRENCE_REFERENCE_SCHEME
        ),
        "objective_reduction_policy_id": OBJECTIVE_REDUCTION_POLICY_ID,
    }


def _runtime_evidence(contract: RunContract) -> Mapping[str, object]:
    master_addr = os.environ.get("MASTER_ADDR")
    raw_master_port = os.environ.get("MASTER_PORT")
    if not master_addr or not raw_master_port:
        raise ContractValidationError(
            "Distributed runtime lacks explicit rendezvous address/port"
        )
    try:
        master_port = int(raw_master_port)
    except ValueError as error:
        raise ContractValidationError("Rendezvous port is malformed") from error
    if not 1 <= master_port <= 65_535:
        raise ContractValidationError("Rendezvous port is outside TCP range")
    if contract.backend == "xccl":
        launcher_runtime = "pmi_mpiexec"
        launcher_policy_id = os.environ.get("GEOPROOF_LAUNCHER_POLICY_ID")
        master_addr_source = os.environ.get("GEOPROOF_MASTER_ADDR_SOURCE")
        master_port_policy_id = os.environ.get("GEOPROOF_MASTER_PORT_POLICY_ID")
        if (
            launcher_policy_id != LAUNCHER_POLICY_ID
            or master_addr_source != "pbs_nodefile_first_hostname_v1"
            or master_port_policy_id
            != "pbs_job_numeric_tail_plus_phase_steps_v1"
        ):
            raise ContractValidationError(
                "Aurora launcher/rendezvous policy attestation differs"
            )
    else:
        launcher_runtime = "torchrun_or_spawn"
        launcher_policy_id = os.environ.get(
            "GEOPROOF_LAUNCHER_POLICY_ID", "local_torch_distributed_test_v1"
        )
        master_addr_source = os.environ.get(
            "GEOPROOF_MASTER_ADDR_SOURCE", "local_explicit_environment_v1"
        )
        master_port_policy_id = os.environ.get(
            "GEOPROOF_MASTER_PORT_POLICY_ID", "local_explicit_port_v1"
        )
    return {
        "torch_version": torch.__version__,
        "torch_xpu_build": getattr(torch.version, "xpu", None),
        "backend": contract.backend,
        "device_type": contract.device_type,
        "launcher_runtime": launcher_runtime,
        "launcher_policy_id": launcher_policy_id,
        "pbs_job_id": os.environ.get("PBS_JOBID"),
        "pbs_queue": os.environ.get("GEOPROOF_PBS_QUEUE"),
        "pbs_select": os.environ.get("GEOPROOF_PBS_SELECT"),
        "pbs_place": os.environ.get("GEOPROOF_PBS_PLACE"),
        "cpu_binding": os.environ.get("GEOPROOF_CPU_BINDING"),
        "oneapi_device_selector": os.environ.get("ONEAPI_DEVICE_SELECTOR"),
        "ze_flat_device_hierarchy": os.environ.get("ZE_FLAT_DEVICE_HIERARCHY"),
        "rendezvous": {
            "backend": contract.backend,
            "init_method": RENDEZVOUS_INIT_METHOD,
            "master_addr": master_addr,
            "master_port": master_port,
            "master_addr_source": master_addr_source,
            "master_port_policy_id": master_port_policy_id,
        },
    }


def _persistence_stream_evidence(
    *,
    complete_collision_census: Mapping[str, object],
    selected_catalog_collision_audit: Mapping[str, object],
    schedule_preflight_by_rank: Sequence[Mapping[str, object]],
    ownership_state: Mapping[str, object],
) -> Mapping[str, object]:
    bindings = [
        {
            "training_component_id": binding.component_id,
            "dataset_id": binding.dataset_id,
            "product_id": binding.product,
            "split": "train",
            "observation_profile_id": binding.profile,
            "sequence_capable": binding.sequence_capable,
        }
        for binding in PRODUCTION_COMPONENT_BINDINGS
    ]
    if len(schedule_preflight_by_rank) != int(ownership_state["world_size"]):
        raise ContractValidationError(
            "Persistence schedule preflight rank cardinality differs"
        )
    return {
        "policy_id": PERSISTENCE_STREAM_POLICY_ID,
        "key_version": PERSISTENCE_STREAM_KEY_VERSION,
        "key_scheme": PERSISTENCE_STREAM_KEY_SCHEME,
        "key_fields": [
            "dataset_id",
            "product_id",
            "split",
            "native_sequence_uid",
            "training_component_id",
            "observation_profile_id",
        ],
        "native_sequence_identity_fields": [
            "dataset_id",
            "split",
            "native_sequence_uid",
        ],
        "ambiguous_sequence_id_field_present": False,
        "native_sequence_uid_rewritten": False,
        "component_profile_bindings": bindings,
        "component_profile_binding_sha256": canonical_sha256(bindings),
        "complete_collision_census": dict(complete_collision_census),
        "selected_catalog_collision_audit": dict(
            selected_catalog_collision_audit
        ),
        "schedule_preflight_by_rank": list(schedule_preflight_by_rank),
        "schedule_preflight_by_rank_sha256": canonical_sha256(
            list(schedule_preflight_by_rank)
        ),
        "sequence_ownership_policy_id": OWNER_RANK_SCHEME,
        "ownership_state_sha256": canonical_sha256(ownership_state),
        "cursor_policy_id": PERSISTENCE_STREAM_CURSOR_POLICY_ID,
        "checkpoint_policy_id": PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID,
        "persistence_stream_snapshot_binding_scheme": (
            PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME
        ),
        "state_cache_policy_id": PERSISTENCE_STATE_CACHE_POLICY_ID,
        "occurrence_reference_scheme": PERSISTENCE_OCCURRENCE_REFERENCE_SCHEME,
        "objective_temporal_transition_policy_id": (
            OBJECTIVE_TEMPORAL_STREAM_POLICY_ID
        ),
        "objective_reduction_policy_id": OBJECTIVE_REDUCTION_POLICY_ID,
        "consumed_evidence_scope_policy_id": (
            "generation_safe_dedup_within_one_persistence_stream_v1"
        ),
        "same_model_parameters_shared_across_streams": True,
        "persistence_stream_key_enters_neural_input": False,
        "implicit_profile_switch_reset": False,
        "cross_profile_mutable_ledger_sharing": False,
    }


@dataclass(frozen=True, slots=True)
class NativePhysicalKey:
    split: str
    scenario_id: str
    frame_token: str

    @property
    def sequence_uid(self) -> str:
        return f"OPV2V:{self.split}:{self.scenario_id}"


@dataclass(frozen=True, slots=True)
class NativeTrajectoryKey:
    product: TrajectoryProduct
    split: str
    scene_id: str

    @property
    def sequence_uid(self) -> str:
        return f"V2X-Seq-TFD:{self.product.value}:{self.split}:{self.scene_id}"


@dataclass(slots=True)
class PreparedCatalog:
    component_id: str
    root_type: BatchRootType
    global_refs: tuple[DistributedSampleRef, ...]
    local_rows: dict[str, object]
    preparation: Mapping[str, object]
    collision_inventory: ComponentPersistenceInventory | None = None


@dataclass(frozen=True, slots=True)
class CachedPersistenceState:
    """One host-resident canonical snapshot bound to its execution stream."""

    persistence_stream_key: PersistenceStreamKey
    current_cursor: int
    chronological_index: int
    canonical_snapshot: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.persistence_stream_key, PersistenceStreamKey):
            raise ContractValidationError(
                "Cached ledger state requires an exact persistence-stream key"
            )
        if (
            isinstance(self.current_cursor, bool)
            or not isinstance(self.current_cursor, int)
            or self.current_cursor <= 0
        ):
            raise ContractValidationError("Cached persistence cursor is invalid")
        if (
            isinstance(self.chronological_index, bool)
            or not isinstance(self.chronological_index, int)
            or self.chronological_index < 0
        ):
            raise ContractValidationError(
                "Cached ledger chronological index is invalid"
            )
        if not isinstance(self.canonical_snapshot, bytes) or not self.canonical_snapshot:
            raise ContractValidationError("Cached ledger snapshot is absent")


@dataclass(frozen=True, slots=True)
class ReopenedRunReference:
    manifest_identity: Mapping[str, object]
    global_result_identity: Mapping[str, object]
    global_result_payload: Mapping[str, Any]
    manifest_payload: Mapping[str, Any]
    manifest_arguments: argparse.Namespace


def _cross_component_sequence_identity_audit(
    catalogs: Mapping[str, PreparedCatalog],
) -> Mapping[str, object]:
    """Classify native-identity collisions without conflating mutable streams."""

    inventories: list[ComponentPersistenceInventory] = []
    by_native_sequence: dict[
        DistributedSequenceKey, dict[str, list[DistributedSampleRef]]
    ] = defaultdict(lambda: defaultdict(list))
    for component_id, catalog in sorted(catalogs.items()):
        if component_id != catalog.component_id:
            raise ContractValidationError(
                "Prepared catalog component identity differs from its mapping key"
            )
        sequence_capable = catalog.preparation.get("sequence_capable") is True
        if catalog.collision_inventory is not None:
            inventory = catalog.collision_inventory
            if inventory.component_id != component_id:
                raise ContractValidationError(
                    "Prepared collision inventory component identity differs"
                )
        else:
            refs = catalog.global_refs
            if not refs:
                raise ContractValidationError(
                    "Prepared catalog without collision inventory is empty"
                )
            identity_rows = {
                (
                    sample.dataset_id,
                    sample.product_id,
                    sample.observation_profile_id,
                    sample.split,
                )
                for sample in refs
            }
            if len(identity_rows) != 1:
                raise ContractValidationError(
                    "Prepared component crosses product/profile/split identities"
                )
            dataset_id, product_id, profile_id, split = next(iter(identity_rows))
            inventory = ComponentPersistenceInventory(
                component_id=component_id,
                dataset_id=dataset_id,
                product_id=product_id,
                observation_profile_id=profile_id,
                split=split,
                sequence_capable=sequence_capable,
                native_sequence_uids=tuple(
                    sorted({sample.sequence_uid for sample in refs})
                ),
            )
        inventories.append(inventory)
        if not sequence_capable:
            continue
        for sample in catalog.global_refs:
            if sample.component_id != component_id:
                raise ContractValidationError(
                    "Prepared catalog sample component identity differs"
                )
            if sample.persistence_stream_key.training_component_id != component_id:
                raise ContractValidationError(
                    "Prepared sample persistence-stream component differs"
                )
            by_native_sequence[sample.sequence_key][component_id].append(sample)

    census = audit_component_persistence_collisions(
        inventories, expected_component_ids=tuple(sorted(catalogs))
    )
    selected_collisions: list[dict[str, object]] = []
    for native_key, component_rows in sorted(by_native_sequence.items()):
        if len(component_rows) < 2:
            continue
        streams = tuple(
            sorted(
                {
                    sample.persistence_stream_key
                    for rows in component_rows.values()
                    for sample in rows
                }
            )
        )
        if len(streams) != len(component_rows):
            raise ContractValidationError(
                "One independently cursorized component resolved to multiple streams"
            )
        selected_collisions.append(
            {
                "native_sequence_identity": native_key.canonical_payload(),
                "persistence_stream_count": len(streams),
                "persistence_stream_keys": [
                    key.canonical_payload() for key in streams
                ],
                "components": {
                    component_id: {
                        "selected_sample_count": len(rows),
                        "selected_chronological_indices": sorted(
                            {int(row.chronological_index) for row in rows}
                        ),
                        "selected_sample_uid_canonical_sha256": canonical_sha256(
                            sorted(row.sample_uid for row in rows)
                        ),
                    }
                    for component_id, rows in sorted(component_rows.items())
                },
            }
        )
    selected_digest = canonical_sha256(selected_collisions)
    return {
        "audit_policy_id": PERSISTENCE_COLLISION_AUDIT_POLICY_ID,
        "persistence_stream_policy_id": PERSISTENCE_STREAM_POLICY_ID,
        "state_cache_key_fields": [
            "dataset_id",
            "product_id",
            "split",
            "native_sequence_uid",
            "training_component_id",
            "observation_profile_id",
        ],
        "native_sequence_identity_fields": [
            "dataset_id",
            "split",
            "native_sequence_uid",
        ],
        "native_sequence_uid_rewritten": False,
        "component_profile_scopes_mutable_state_only": True,
        "implicit_reset_added": False,
        "complete_component_collision_census": census.canonical_payload(),
        "selected_cross_component_shared_native_identity_count": len(
            selected_collisions
        ),
        "selected_cross_component_shared_native_identity_digest": selected_digest,
        "selected_collision_examples": selected_collisions[:16],
        "selected_collision_example_limit": 16,
        "all_selected_native_collisions_have_distinct_streams": True,
        "safe_for_component_profile_scoped_state_cache": census.safe_for_training,
        "owner_policy_review_required": not census.safe_for_training,
    }


def _require_cross_component_sequence_identity_safety(
    catalogs: Mapping[str, PreparedCatalog],
) -> Mapping[str, object]:
    audit = _cross_component_sequence_identity_audit(catalogs)
    if not bool(audit["safe_for_component_profile_scoped_state_cache"]):
        raise ContractValidationError(
            "Mixed persistent-state collision census requires owner review"
        )
    return audit


def _complete_persistence_collision_census(
    *, dataset_root: Path, reference_root: Path
) -> Mapping[str, object]:
    """Enumerate metadata for all 17 frozen components without tensorization."""

    expected = tuple(
        binding.component_id for binding in PRODUCTION_COMPONENT_BINDINGS
    )
    inventories = enumerate_complete_persistence_inventories(
        dataset_root=dataset_root,
        reference_root=reference_root,
        mixture_path=MIXTURE_CONFIG,
    )
    census = audit_component_persistence_collisions(
        inventories, expected_component_ids=expected
    )
    payload = census.canonical_payload()
    complete_collision_records = [
        record.canonical_payload() for record in census.collision_records
    ]
    if (
        payload["component_count"] != len(expected)
        or payload["component_count"] != 17
        or payload["owner_review_collision_count"] != 0
        or payload["safe_for_training"] is not True
    ):
        raise ContractValidationError(
            "Complete M2E persistence collision census is not training-safe"
        )
    return {
        **payload,
        # Bounded examples remain convenient for human inspection, but the
        # immutable result artifacts also carry the complete canonical record
        # set so manifest capture can independently recompute the census digest
        # even when the display examples are truncated.
        "complete_collision_records": complete_collision_records,
        "complete_collision_record_count": len(complete_collision_records),
        "complete_collision_records_sha256": canonical_sha256(
            complete_collision_records
        ),
        "complete_collision_records_embedded": True,
        "coverage": "complete_frozen_17_component_mixture_including_zero_draw_v1",
        "metadata_only_no_scene_tensorization": True,
        "expected_component_ids": list(expected),
        "ambiguous_sequence_id_field_present": False,
    }


def _preflight_persistence_stream_schedule(
    draws: Sequence[object],
    catalogs: Mapping[str, PreparedCatalog],
    *,
    rank: int,
    world_size: int,
    local_batch_size: int,
    last_batch_policy: LastBatchPolicy,
) -> Mapping[str, object]:
    """Resolve every bounded state transition before the first optimizer step."""

    occurrences: Counter[str] = Counter()
    prior_index_by_stream: dict[PersistenceStreamKey, int] = {}
    transition_rows: list[Mapping[str, object]] = []
    stream_components: Counter[str] = Counter()
    observed_steps = tuple(int(draw.global_step) for draw in draws)
    if observed_steps != tuple(range(len(draws))):
        raise ContractValidationError(
            "Persistence preflight draw global-step range is not exact"
        )
    for draw in draws:
        global_step = int(draw.global_step)
        catalog = catalogs.get(draw.component_id)
        if catalog is None:
            raise ContractValidationError(
                "Persistence preflight lacks the drawn component catalog"
            )
        plan = build_rank_epoch_plan(
            draw=draw,
            samples=catalog.global_refs,
            epoch=0,
            rank=rank,
            world_size=world_size,
            local_batch_size=local_batch_size,
            owner_seed=OWNER_SEED,
            order_seed=ORDER_SEED,
            last_batch_policy=last_batch_policy,
        )
        batch_index = occurrences[draw.component_id]
        occurrences[draw.component_id] += 1
        if batch_index >= len(plan.local_batches):
            raise ContractValidationError(
                "Persistence preflight exhausted a bounded component plan"
            )
        local_batch = plan.local_batches[batch_index]
        for sample, boundary in zip(
            local_batch.samples, local_batch.state_boundaries, strict=True
        ):
            stream = sample.persistence_stream_key
            assert_same_persistence_stream(boundary.persistence_stream_key, stream)
            previous = prior_index_by_stream.get(stream)
            action = boundary.action.value
            if action == "reset":
                if previous is not None or boundary.previous_chronological_index is not None:
                    raise ContractValidationError(
                        "Persistence preflight found an implicit stream reset"
                    )
            elif action == "continue":
                if previous is None or previous != boundary.previous_chronological_index:
                    raise ContractValidationError(
                        "Persistence preflight prior/current chronology differs"
                    )
            else:
                raise ContractValidationError(
                    "Persistence preflight found an unknown boundary action"
                )
            prior_index_by_stream[stream] = sample.chronological_index
            stream_components[stream.training_component_id] += 1
            transition_rows.append(
                {
                    "global_step": global_step,
                    "component_id": draw.component_id,
                    "sample_uid": sample.sample_uid,
                    "native_sequence_identity": (
                        stream.native_sequence_key.canonical_payload()
                    ),
                    "persistence_stream_key": stream.canonical_payload(),
                    "action": action,
                    "previous_chronological_index": (
                        boundary.previous_chronological_index
                    ),
                    "chronological_index": sample.chronological_index,
                    "same_stream_prior_required": action == "continue",
                    "implicit_profile_switch_reset": False,
                }
            )
    return {
        "guard_policy_id": "fail_closed_exact_persistence_stream_transition_preflight_v1",
        "optimizer_step_count": len(draws),
        "local_transition_count": len(transition_rows),
        "distinct_local_persistence_stream_count": len(prior_index_by_stream),
        "local_transition_count_by_component": dict(
            sorted(stream_components.items())
        ),
        "transition_canonical_sha256": canonical_sha256(transition_rows),
        "bounded_transition_examples": transition_rows[:32],
        "bounded_transition_example_limit": 32,
        "all_stateful_schedule_transitions_resolve_exactly_one_stream": True,
        "prior_current_persistence_stream_mismatch_count": 0,
        "profile_switch_causes_implicit_reset": False,
        "neural_input_contains_persistence_stream_key": False,
    }


@dataclass(slots=True)
class _CommTiming:
    world_size: int
    calls: int = 0
    bytes: int = 0
    sum_bucket_completion_latency_seconds: float = 0.0
    first_hook_started: float | None = None
    last_callback_completed: float | None = None

    def reset(self) -> None:
        self.calls = 0
        self.bytes = 0
        self.sum_bucket_completion_latency_seconds = 0.0
        self.first_hook_started = None
        self.last_callback_completed = None

    @property
    def first_hook_to_last_callback_span_seconds(self) -> float:
        if self.first_hook_started is None or self.last_callback_completed is None:
            return 0.0
        return max(0.0, self.last_callback_completed - self.first_hook_started)


def _timed_allreduce_hook(state: _CommTiming, bucket: dist.GradBucket) -> torch.futures.Future:
    tensor = bucket.buffer()
    started = time.perf_counter()
    if state.first_hook_started is None:
        state.first_hook_started = started
    state.calls += 1
    state.bytes += tensor.numel() * tensor.element_size()
    work = dist.all_reduce(tensor, op=dist.ReduceOp.SUM, async_op=True)

    def complete(_future: torch.futures.Future) -> torch.Tensor:
        tensor.div_(float(state.world_size))
        completed = time.perf_counter()
        state.sum_bucket_completion_latency_seconds += completed - started
        state.last_callback_completed = max(
            state.last_callback_completed or completed, completed
        )
        return tensor

    return work.get_future().then(complete)


# ``from __future__ import annotations`` stores the public hook annotations as
# strings.  PyTorch DDP validates these two annotations by runtime identity,
# including on Aurora's XCCL build, so materialize the exact objects before the
# hook can be registered.
_timed_allreduce_hook.__annotations__["bucket"] = dist.GradBucket
_timed_allreduce_hook.__annotations__["return"] = torch.futures.Future[torch.Tensor]


def rank_independent_step_seed(
    draw: object, samples: Sequence[DistributedSampleRef]
) -> tuple[int, str]:
    """Derive one model seed from the agreed global batch, never local rank data."""

    if not samples or len({item.sample_uid for item in samples}) != len(samples):
        raise ContractValidationError("Global step seed requires unique samples")
    anchor = min(samples, key=lambda item: item.sample_uid)
    seed = deterministic_intervention_seed(
        base_seed=BASE_SEED,
        draw=draw,
        sample=anchor,
        intervention_id="m2e-training-mask-and-denoising",
    )
    return seed, anchor.sample_uid


def _prepare_prior_state(
    local_batch: object,
    cache: dict[PersistenceStreamKey, CachedPersistenceState],
    *,
    ledger_config: object,
    device: torch.device,
) -> tuple[
    WorldLedgerBatchState | None,
    tuple[OrdinalCrossCallMonotoneProof, ...],
    list[dict[str, object]],
]:
    prior_states = []
    proofs: list[OrdinalCrossCallMonotoneProof] = []
    records: list[dict[str, object]] = []
    for sample, boundary in zip(
        local_batch.samples, local_batch.state_boundaries, strict=True
    ):
        key = sample.persistence_stream_key
        assert_same_persistence_stream(boundary.persistence_stream_key, key)
        if boundary.chronological_index != sample.chronological_index:
            raise ContractValidationError(
                "Sampler boundary/current chronological index differs"
            )
        cached = cache.get(key)
        action = boundary.action.value
        if action == "reset":
            if cached is not None:
                raise ContractValidationError(
                    "Sampler RESET would implicitly destroy a resident persistence stream"
                )
        elif action == "continue":
            if cached is None:
                raise ContractValidationError(
                    "Sampler CONTINUE boundary lacks exact prior persistence-stream state"
                )
            assert_same_persistence_stream(cached.persistence_stream_key, key)
            if cached.chronological_index != boundary.previous_chronological_index:
                raise ContractValidationError(
                    "Sampler CONTINUE boundary chronological index differs"
                )
            loaded = load_world_ledger_snapshot(
                cached.canonical_snapshot, ledger_config, device=device
            )
            if len(loaded.states) != 1:
                raise ContractValidationError("Per-sequence cache snapshot is not singular")
            state = loaded.states[0]
            if (
                state.dataset_id,
                state.split,
                state.sequence_uid,
            ) != (key.dataset_id, key.split, key.native_sequence_uid):
                raise ContractValidationError(
                    "Persistence-stream cache native provenance differs"
                )
            prior_states.append(state)
            proofs.append(
                OrdinalCrossCallMonotoneProof(
                    sample_uid=sample.sample_uid,
                    dataset_id=key.dataset_id,
                    product_id=key.product_id,
                    split=key.split,
                    native_sequence_uid=key.native_sequence_uid,
                    training_component_id=key.training_component_id,
                    observation_profile_id=key.observation_profile_id,
                    previous_chronological_index=cached.chronological_index,
                    current_chronological_index=sample.chronological_index,
                    previous_cursor=cached.current_cursor,
                    current_cursor=cached.current_cursor + 1,
                    prior_state_step_index=state.step_index,
                )
            )
        else:
            raise ContractValidationError("Unknown sampler state-boundary action")
        records.append(
            {
                "native_sequence_identity": key.native_sequence_key.canonical_payload(),
                "persistence_stream_key": key.canonical_payload(),
                "sample_uid": sample.sample_uid,
                "chronological_index": sample.chronological_index,
                "action": action,
                "previous_chronological_index": boundary.previous_chronological_index,
                "prior_present": cached is not None and action == "continue",
                "prior_persistence_stream_key": (
                    cached.persistence_stream_key.canonical_payload()
                    if cached is not None and action == "continue"
                    else None
                ),
                "prior_current_stream_match": (
                    cached is not None
                    and cached.persistence_stream_key == key
                    and action == "continue"
                ),
                "implicit_profile_switch_reset": False,
            }
        )
    if not prior_states:
        return None, (), records
    bare = [state.sequence_uid for state in prior_states]
    if len(bare) != len(set(bare)):
        raise ContractValidationError("Prior batch contains ambiguous sequence UIDs")
    if len(proofs) != len(prior_states):
        raise ContractValidationError(
            "Prior batch ordinal cross-call proof accounting differs"
        )
    return WorldLedgerBatchState(
        interface_version=prior_states[0].interface_version,
        states=tuple(prior_states),
    ), tuple(proofs), records


def _update_sequence_cache(
    snapshot: bytes,
    samples: Sequence[DistributedSampleRef],
    cache: dict[PersistenceStreamKey, CachedPersistenceState],
    *,
    ledger_config: object,
    device: torch.device,
) -> None:
    loaded = load_world_ledger_snapshot(snapshot, ledger_config, device=device)
    if len(loaded.states) != len(samples):
        raise ContractValidationError("World snapshot/sample batch cardinality differs")
    for sample, state in zip(samples, loaded.states, strict=True):
        key = sample.persistence_stream_key
        if (state.dataset_id, state.split, state.sequence_uid) != (
            key.dataset_id,
            key.split,
            key.native_sequence_uid,
        ):
            raise ContractValidationError(
                "World snapshot native sequence provenance differs"
            )
        singular = WorldLedgerBatchState(
            interface_version=loaded.interface_version, states=(state,)
        )
        previous = cache.get(key)
        if previous is not None:
            assert_same_persistence_stream(previous.persistence_stream_key, key)
            if sample.chronological_index <= previous.chronological_index:
                raise ContractValidationError(
                    "Persistence stream update is not strictly chronological"
                )
        cache[key] = CachedPersistenceState(
            persistence_stream_key=key,
            current_cursor=1 if previous is None else previous.current_cursor + 1,
            chronological_index=sample.chronological_index,
            canonical_snapshot=serialize_world_ledger_snapshot(singular),
        )


class AcosCallMonitor(AbstractContextManager["AcosCallMonitor"]):
    """Observe the existing ``torch.acos`` path without changing its result."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.calls = 0
        self.seconds = 0.0
        self.callers: Counter[str] = Counter()
        self._original: Any | None = None

    def __enter__(self) -> "AcosCallMonitor":
        self._original = torch.acos

        def measured(value: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            assert self._original is not None
            caller = "unknown"
            for frame in inspect.stack()[1:8]:
                path = Path(frame.filename)
                try:
                    relative = path.resolve().relative_to(ROOT.resolve()).as_posix()
                except ValueError:
                    continue
                if relative != Path(__file__).resolve().relative_to(ROOT.resolve()).as_posix():
                    caller = f"{relative}:{frame.lineno}:{frame.function}"
                    break
            synchronize_device(self.device)
            started = time.perf_counter()
            result = self._original(value, *args, **kwargs)
            synchronize_device(self.device)
            self.seconds += time.perf_counter() - started
            self.calls += 1
            self.callers[caller] += 1
            return result

        torch.acos = measured  # type: ignore[assignment]
        return self

    def __exit__(self, *exc: object) -> None:
        assert self._original is not None
        torch.acos = self._original  # type: ignore[assignment]

    def to_dict(self) -> Mapping[str, object]:
        return {
            "call_count": self.calls,
            "measured_synchronized_seconds": self.seconds,
            "callers": dict(sorted(self.callers.items())),
            "instrumentation_changes_math": False,
        }


class ModuleOutputMemoryMonitor(
    AbstractContextManager["ModuleOutputMemoryMonitor"]
):
    """Record bounded logical output bytes without retaining tensors/graphs."""

    def __init__(self, model: nn.Module, *, enabled: bool) -> None:
        self.enabled = enabled
        self._handles: list[object] = []
        self._records: dict[str, dict[str, int]] = {
            name: {
                "call_count": 0,
                "sum_output_logical_tensor_bytes": 0,
                "maximum_output_logical_tensor_bytes": 0,
            }
            for name in ("M2A", "M2B", "M2C", "task_heads", "objectives")
        }
        self._modules = {
            "M2A": model.local_encoders,
            "M2B": model.evidence_composer,
            "M2C": model.world_ledger,
            "task_heads": model.task_heads,
            "objectives": model.objectives,
        }

    def __enter__(self) -> "ModuleOutputMemoryMonitor":
        if not self.enabled:
            return self
        for name, module in self._modules.items():
            def hook(
                _module: nn.Module,
                _args: tuple[object, ...],
                output: object,
                *,
                group: str = name,
            ) -> None:
                logical_bytes = _logical_tensor_bytes(output)
                row = self._records[group]
                row["call_count"] += 1
                row["sum_output_logical_tensor_bytes"] += logical_bytes
                row["maximum_output_logical_tensor_bytes"] = max(
                    row["maximum_output_logical_tensor_bytes"], logical_bytes
                )

            self._handles.append(module.register_forward_hook(hook))
        return self

    def __exit__(self, *exc: object) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def to_dict(self) -> Mapping[str, object]:
        return {
            "status": (
                "measured_without_tensor_retention"
                if self.enabled
                else "not_measured_on_this_step"
            ),
            "module_output_logical_tensor_bytes": {
                name: dict(values) for name, values in self._records.items()
            },
            "measurement": (
                "forward_hook_output_logical_tensor_bytes; not allocator bytes, "
                "not saved-for-backward bytes, and categories may overlap"
            ),
            "retained_tensor_or_graph_references": False,
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _bounded_collective_payload(
    payload: Mapping[str, object], *, label: str
) -> Mapping[str, object]:
    """Attach and enforce an explicit per-rank collective JSON size bound."""

    value = dict(payload)
    value["collective_payload_bound"] = {
        "policy_id": "canonical_json_per_rank_payload_maximum_v1",
        "maximum_bytes": COLLECTIVE_JSON_PAYLOAD_BYTES_MAXIMUM,
        "canonical_size_bytes": 0,
        "label": label,
    }
    for _ in range(4):
        size = len(_canonical_bytes(value))
        evidence = dict(value["collective_payload_bound"])
        if evidence["canonical_size_bytes"] == size:
            break
        evidence["canonical_size_bytes"] = size
        value["collective_payload_bound"] = evidence
    final_size = len(_canonical_bytes(value))
    if value["collective_payload_bound"]["canonical_size_bytes"] != final_size:
        raise ContractValidationError(
            f"{label} collective payload size evidence did not converge"
        )
    if final_size > COLLECTIVE_JSON_PAYLOAD_BYTES_MAXIMUM:
        raise ContractValidationError(
            f"{label} collective payload exceeds the explicit "
            f"{COLLECTIVE_JSON_PAYLOAD_BYTES_MAXIMUM}-byte bound"
        )
    return value


def _attach_payload_digest(payload: dict[str, object]) -> dict[str, object]:
    value = dict(payload)
    value["canonical_payload_sha256"] = None
    value["canonical_payload_sha256_scheme"] = CANONICAL_PAYLOAD_SCHEME
    digest = hashlib.sha256(_canonical_bytes(value)).hexdigest()
    value["canonical_payload_sha256"] = digest
    return value


def _write_artifact(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ContractValidationError(f"M2E artifact is immutable: {path.name}")
    encoded = _canonical_bytes(payload) + b"\n"
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            raise ContractValidationError(
                f"M2E artifact is immutable: {path.name}"
            ) from error
        temporary.unlink()
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _git_identity() -> Mapping[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
        check=True,
        capture_output=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=ROOT,
            text=True,
            check=True,
            capture_output=True,
        ).stdout.strip()
    )
    if len(commit) != 40:
        raise ContractValidationError("M2E Git identity is not a full commit")
    return {"commit_sha": commit, "dirty": dirty, "repository_identity": "GeoProof-V2X"}


def _require_ignored_repository_output(path: Path, *, label: str) -> Path:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ContractValidationError(f"{label} must be inside the repository") from error
    probe = relative if path.suffix else relative / ".m2e-output-probe"
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", "--", probe.as_posix()],
        cwd=ROOT,
        check=False,
    ).returncode == 0
    if not ignored:
        raise ContractValidationError(f"{label} must use a repository-relative ignored path")
    return resolved


def _conditional_predecessor(
    contract: RunContract,
    path: Path | None,
    *,
    implementation: Mapping[str, object],
    scaling_reference_manifest: Path | None,
) -> Mapping[str, object] | None:
    # Reuse the publication tool's complete verifier so execution cannot drift
    # from capture policy.  This verifies the manifest self-null digest, clean
    # implementation candidate, contiguous topology/rank artifacts, frozen
    # Model Input/SigLIP identities, policy ID, and the 24 -> 48 -> 96 chain.
    reference_digest: str | None = None
    if scaling_reference_manifest is not None:
        _reference_record, reference_payload = _capture_json_artifact_identity(
            scaling_reference_manifest
        )
        verify_manifest_digest(reference_payload)
        reference_digest = str(reference_payload["manifest_digest"])
    gate = _capture_conditional_scale_gate(
        SimpleNamespace(
            world_size=contract.world_size,
            conditional_scale_approval_id=(
                contract.conditional_scale_approval_id
            ),
            conditional_predecessor_manifest=path,
            scaling_study_id=contract.scaling_study_id,
            last_batch_policy=(
                LastBatchPolicy.EXACT_DENOMINATOR_AWARE_UNEVEN.value
                if contract.root_family == "mixed"
                else LastBatchPolicy.DROP_SYNCHRONIZED_TAIL.value
            ),
        ),
        implementation=implementation,
        scaling_evidence={"reference_manifest_digest": reference_digest},
    )
    if not gate["required"]:
        return None
    return gate


def _producer_identity(git: Mapping[str, object]) -> Mapping[str, object]:
    value = {
        "repository_identity": git.get("repository_identity"),
        "git_commit_sha": git.get("commit_sha"),
        "git_dirty": git.get("dirty"),
    }
    commit = value["git_commit_sha"]
    if (
        value["repository_identity"] != "GeoProof-V2X"
        or not isinstance(commit, str)
        or len(commit) != 40
        or any(character not in "0123456789abcdef" for character in commit)
        or value["git_dirty"] is not False
    ):
        raise ContractValidationError("M2E producer Git identity is malformed")
    return value


def _runner_invocation_identity(argv: Sequence[str]) -> Mapping[str, object]:
    values = list(argv)
    if not values or any(
        not isinstance(value, str) or not value or "\x00" in value
        for value in values
    ):
        raise ContractValidationError("M2E runner argv tail is malformed")
    return {
        "scheme": RUNNER_INVOCATION_IDENTITY_SCHEME,
        "argv_sha256": canonical_sha256(values),
        "argument_count": len(values),
    }


def _manifest_contract_steps(arguments: argparse.Namespace) -> int:
    value = getattr(arguments, "contract_optimizer_steps", None)
    return int(arguments.optimizer_steps if value is None else value)


def _reopen_run_reference(
    path: Path,
    *,
    role: str,
    implementation: Mapping[str, object],
    scaling_study_id: str,
    expected_world_size: int,
) -> ReopenedRunReference:
    record, manifest, manifest_arguments, global_payloads = (
        _capture_verify_manifest_closure(
            path,
            implementation=implementation,
            scaling_study_id=scaling_study_id,
            expected_world_size=expected_world_size,
        )
    )
    declared_globals = manifest.get("result_artifacts")
    if (
        len(global_payloads) != 1
        or not isinstance(declared_globals, list)
        or len(declared_globals) != 1
        or not isinstance(declared_globals[0], Mapping)
    ):
        raise ContractValidationError(
            f"{role} must bind exactly one global result artifact"
        )
    global_payload = global_payloads[0]
    declared_global = declared_globals[0]
    resume_phase = getattr(manifest_arguments, "resume_phase", None)
    manifest_identity = {
        "role": role,
        "path": record["path"],
        "size_bytes": record["size_bytes"],
        "raw_artifact_sha256": record["raw_artifact_sha256"],
        "raw_artifact_sha256_scheme": record[
            "raw_artifact_sha256_scheme"
        ],
        "manifest_digest": manifest["manifest_digest"],
        "manifest_digest_scheme": manifest["manifest_digest_scheme"],
        "run_id": manifest["run_id"],
        "scaling_study_id": manifest["scaling_study_id"],
        "world_size": manifest_arguments.world_size,
        "mode": manifest_arguments.mode,
        "resume_phase": resume_phase,
    }
    global_identity = {
        "role": role,
        "path": declared_global["path"],
        "payload_schema_id": declared_global["payload_schema_id"],
        "artifact_kind": global_payload.get("artifact_kind"),
        "size_bytes": declared_global["size_bytes"],
        "raw_artifact_sha256": declared_global["raw_artifact_sha256"],
        "raw_artifact_sha256_scheme": declared_global[
            "raw_artifact_sha256_scheme"
        ],
        "canonical_json_sha256": declared_global["canonical_json_sha256"],
        "canonical_json_sha256_scheme": declared_global[
            "canonical_json_sha256_scheme"
        ],
        "run_id": global_payload.get("run_id"),
        "scaling_study_id": global_payload.get("scaling_study_id"),
        "world_size": global_payload.get("world_size"),
        "mode": manifest_arguments.mode,
        "resume_phase": global_payload.get("resume_phase"),
    }
    if (
        global_identity["artifact_kind"] != "global_result"
        or global_identity["run_id"] != manifest_identity["run_id"]
        or global_identity["scaling_study_id"]
        != manifest_identity["scaling_study_id"]
        or global_identity["world_size"] != expected_world_size
        or global_identity["resume_phase"] != resume_phase
    ):
        raise ContractValidationError(
            f"{role} global result identity differs from its reverified manifest"
        )
    return ReopenedRunReference(
        manifest_identity=manifest_identity,
        global_result_identity=global_identity,
        global_result_payload=global_payload,
        manifest_payload=manifest,
        manifest_arguments=manifest_arguments,
    )


def _expected_manifest_precision(contract: RunContract) -> str:
    return (
        "bf16_with_declared_fp32_islands"
        if contract.precision == "bf16"
        else "fp32"
    )


def _require_reference_contract(
    reference: ReopenedRunReference,
    *,
    contract: RunContract,
    expected_mode: str,
    expected_resume_phase: str | None,
    expected_root_family: str,
    expected_scaling_semantics: str | Sequence[str],
    expected_microbatch: int,
    expected_contract_steps: int | range,
    expected_run_id: str | None = None,
) -> None:
    arguments = reference.manifest_arguments
    steps = _manifest_contract_steps(arguments)
    scaling_semantics_match = (
        arguments.scaling_semantics in expected_scaling_semantics
        if not isinstance(expected_scaling_semantics, str)
        else arguments.scaling_semantics == expected_scaling_semantics
    )
    steps_match = (
        steps in expected_contract_steps
        if isinstance(expected_contract_steps, range)
        else steps == expected_contract_steps
    )
    if (
        arguments.mode != expected_mode
        or getattr(arguments, "resume_phase", None) != expected_resume_phase
        or arguments.root_family != expected_root_family
        or not scaling_semantics_match
        or arguments.per_rank_microbatch_size != expected_microbatch
        or arguments.backend != contract.backend
        or arguments.precision != _expected_manifest_precision(contract)
        or not steps_match
        or (
            expected_run_id is not None
            and reference.manifest_payload.get("run_id") != expected_run_id
        )
    ):
        raise ContractValidationError(
            f"{reference.manifest_identity['role']} contract differs from the exact "
            "mode prerequisite"
        )


def _checkpoint_manifest_binding(
    *,
    checkpoint_root: Path,
    checkpoint_record: Mapping[str, object],
) -> Mapping[str, object]:
    relative = checkpoint_record.get("manifest_relative_path")
    if (
        not isinstance(relative, str)
        or Path(relative).is_absolute()
        or "\\" in relative
        or any(part in {"", ".", ".."} for part in relative.split("/"))
    ):
        raise ContractValidationError(
            "Resume checkpoint manifest relative path is unsafe"
        )
    execution_path = (checkpoint_root / relative).resolve()
    try:
        execution_path.relative_to(checkpoint_root.resolve())
        repository_relative = execution_path.relative_to(ROOT.resolve()).as_posix()
    except ValueError as error:
        raise ContractValidationError(
            "Resume checkpoint manifest escapes its authorized roots"
        ) from error
    manifest, raw_sha256 = _load_distributed_checkpoint_manifest(execution_path)
    raw = execution_path.read_bytes()
    if (
        checkpoint_record.get("manifest_sha256") != raw_sha256
        or checkpoint_record.get("manifest_digest") != manifest["manifest_digest"]
        or checkpoint_record.get("checkpoint_id") != manifest["checkpoint_id"]
    ):
        raise ContractValidationError(
            "Resume checkpoint binding differs from the reopened save artifact"
        )
    return {
        "repository_relative_path": repository_relative,
        "size_bytes": len(raw),
        "raw_artifact_sha256": raw_sha256,
        "raw_artifact_sha256_scheme": CHECKPOINT_MANIFEST_RAW_SHA256_SCHEME,
        "manifest_digest": manifest["manifest_digest"],
        "manifest_digest_scheme": CHECKPOINT_MANIFEST_DIGEST_SCHEME,
        "checkpoint_id": manifest["checkpoint_id"],
    }


def _mode_gate(
    *,
    gate_kind: str,
    required: bool,
    references: Sequence[ReopenedRunReference] = (),
    checkpoint_binding: Mapping[str, object] | None = None,
) -> Mapping[str, object]:
    return {
        "gate_kind": gate_kind,
        "required": required,
        "artifact_closure_reverified": bool(references),
        "reference_manifests": [
            dict(reference.manifest_identity) for reference in references
        ],
        "reference_global_results": [
            dict(reference.global_result_identity) for reference in references
        ],
        "checkpoint_binding": (
            None if checkpoint_binding is None else dict(checkpoint_binding)
        ),
    }


def _prepare_mode_gate(
    contract: RunContract,
    arguments: argparse.Namespace,
    *,
    implementation: Mapping[str, object],
) -> tuple[
    Mapping[str, object],
    Mapping[str, Any] | None,
    Mapping[str, object] | None,
]:
    if contract.mode == "reference":
        return _mode_gate(gate_kind="none", required=False), None, None
    if contract.mode == "scale":
        if contract.world_size in {1, 2, 12}:
            role, expected_world_size, expected_mode, expected_microbatch = {
                1: ("scale_w1_reference_predecessor", 1, "reference", 2),
                2: ("scale_w2_equivalence_predecessor", 2, "equivalence", 1),
                12: ("scale_w2_equivalence_predecessor", 2, "equivalence", 1),
            }[contract.world_size]
            reference = _reopen_run_reference(
                arguments.scale_predecessor_manifest,
                role=role,
                implementation=implementation,
                scaling_study_id=contract.scaling_study_id,
                expected_world_size=expected_world_size,
            )
            _require_reference_contract(
                reference,
                contract=contract,
                expected_mode=expected_mode,
                expected_resume_phase=None,
                expected_root_family=contract.root_family,
                expected_scaling_semantics="strong_scaling",
                expected_microbatch=expected_microbatch,
                expected_contract_steps=1,
            )
            return (
                _mode_gate(
                    gate_kind="scale_stage_predecessor",
                    required=True,
                    references=(reference,),
                ),
                None,
                None,
            )
        if contract.world_size >= 24:
            expected_lower_world = {24: 12, 48: 24, 96: 48}[
                contract.world_size
            ]
            reference = _reopen_run_reference(
                arguments.scaling_reference_manifest,
                role="scale_lower_world_reference",
                implementation=implementation,
                scaling_study_id=contract.scaling_study_id,
                expected_world_size=expected_lower_world,
            )
            _require_reference_contract(
                reference,
                contract=contract,
                expected_mode="scale",
                expected_resume_phase=None,
                expected_root_family=contract.root_family,
                expected_scaling_semantics=contract.scaling_semantics,
                expected_microbatch=contract.per_rank_microbatch_size,
                expected_contract_steps=contract.optimizer_steps,
            )
            if (
                contract.world_size in CONDITIONAL_WORLD_SIZES
                and arguments.conditional_predecessor_manifest.resolve()
                != arguments.scaling_reference_manifest.resolve()
            ):
                raise ContractValidationError(
                    "Conditional scale predecessor must be the same reopened lower-W "
                    "scaling reference"
                )
            return (
                _mode_gate(
                    gate_kind="scale_stage_predecessor",
                    required=True,
                    references=(reference,),
                ),
                None,
                None,
            )
        return _mode_gate(gate_kind="none", required=False), None, None
    if contract.mode == "equivalence":
        reference = _reopen_run_reference(
            arguments.equivalence_reference_manifest,
            role="equivalence_w1_reference",
            implementation=implementation,
            scaling_study_id=contract.scaling_study_id,
            expected_world_size=1,
        )
        _require_reference_contract(
            reference,
            contract=contract,
            expected_mode="reference",
            expected_resume_phase=None,
            expected_root_family=contract.root_family,
            expected_scaling_semantics="strong_scaling",
            expected_microbatch=2,
            expected_contract_steps=1,
        )
        return (
            _mode_gate(
                gate_kind="equivalence_reference",
                required=True,
                references=(reference,),
            ),
            reference.global_result_payload,
            None,
        )
    if contract.mode == "stability":
        paths = (
            arguments.stability_physical_predecessor_manifest,
            arguments.stability_trajectory_predecessor_manifest,
        )
        if paths[0].resolve() == paths[1].resolve():
            raise ContractValidationError(
                "Stability physical and trajectory predecessor manifests must be "
                "distinct artifacts"
            )
        references = tuple(
            _reopen_run_reference(
                path,
                role=role,
                implementation=implementation,
                scaling_study_id=contract.scaling_study_id,
                expected_world_size=12,
            )
            for path, role in zip(
                paths,
                (
                    "stability_w12_physical_correctness_predecessor",
                    "stability_w12_trajectory_correctness_predecessor",
                ),
                strict=True,
            )
        )
        for reference, root_family in zip(
            references, ("physical", "trajectory"), strict=True
        ):
            _require_reference_contract(
                reference,
                contract=contract,
                expected_mode="scale",
                expected_resume_phase=None,
                expected_root_family=root_family,
                expected_scaling_semantics="correctness",
                expected_microbatch=1,
                expected_contract_steps=range(3, 11),
            )
        return (
            _mode_gate(
                gate_kind="stability_correctness",
                required=True,
                references=references,
            ),
            None,
            None,
        )
    phase = arguments.resume_phase
    if phase == "uninterrupted":
        resume_predecessor_spec = {
            1: (
                "resume_w1_reference_predecessor",
                "reference",
                "strong_scaling",
                2,
                1,
            ),
            2: (
                "resume_w2_equivalence_predecessor",
                "equivalence",
                "strong_scaling",
                1,
                1,
            ),
            12: (
                "resume_w12_physical_correctness_predecessor",
                "scale",
                "correctness",
                1,
                range(3, 11),
            ),
        }
        role, mode, semantics, microbatch, steps = resume_predecessor_spec[
            contract.world_size
        ]
        predecessor = _reopen_run_reference(
            arguments.resume_correctness_predecessor_manifest,
            role=role,
            implementation=implementation,
            scaling_study_id=contract.scaling_study_id,
            expected_world_size=contract.world_size,
        )
        _require_reference_contract(
            predecessor,
            contract=contract,
            expected_mode=mode,
            expected_resume_phase=None,
            expected_root_family="physical",
            expected_scaling_semantics=semantics,
            expected_microbatch=microbatch,
            expected_contract_steps=steps,
        )
        return (
            _mode_gate(
                gate_kind="resume_uninterrupted",
                required=True,
                references=(predecessor,),
            ),
            None,
            None,
        )
    uninterrupted = _reopen_run_reference(
        arguments.resume_uninterrupted_manifest,
        role="resume_uninterrupted_reference",
        implementation=implementation,
        scaling_study_id=contract.scaling_study_id,
        expected_world_size=contract.world_size,
    )
    _require_reference_contract(
        uninterrupted,
        contract=contract,
        expected_mode="resume",
        expected_resume_phase="uninterrupted",
        expected_root_family=contract.root_family,
        expected_scaling_semantics=contract.scaling_semantics,
        expected_microbatch=contract.per_rank_microbatch_size,
        expected_contract_steps=contract.optimizer_steps,
        expected_run_id=contract.run_id,
    )
    if phase == "save_half":
        return (
            _mode_gate(
                gate_kind="resume_save_half",
                required=True,
                references=(uninterrupted,),
            ),
            None,
            None,
        )
    save = _reopen_run_reference(
        arguments.resume_save_manifest,
        role="resume_save_half_predecessor",
        implementation=implementation,
        scaling_study_id=contract.scaling_study_id,
        expected_world_size=contract.world_size,
    )
    _require_reference_contract(
        save,
        contract=contract,
        expected_mode="resume",
        expected_resume_phase="save_half",
        expected_root_family=contract.root_family,
        expected_scaling_semantics=contract.scaling_semantics,
        expected_microbatch=contract.per_rank_microbatch_size,
        expected_contract_steps=contract.optimizer_steps,
        expected_run_id=contract.run_id,
    )
    checkpoint = save.global_result_payload.get("checkpoint")
    if not isinstance(checkpoint, Mapping):
        raise ContractValidationError(
            "Resume save-half global result lacks its checkpoint binding"
        )
    checkpoint_binding = _checkpoint_manifest_binding(
        checkpoint_root=arguments.checkpoint_root,
        checkpoint_record=checkpoint,
    )
    return (
        _mode_gate(
            gate_kind="resume_load_half",
            required=True,
            references=(uninterrupted, save),
            checkpoint_binding=checkpoint_binding,
        ),
        uninterrupted.global_result_payload,
        checkpoint,
    )


def _receivers(root: Path, splits: Sequence[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for split in splits:
        split_root = root / split
        if not split_root.is_dir():
            continue
        for scenario in sorted(path for path in split_root.iterdir() if path.is_dir()):
            agents = tuple(path.name for path in scenario.iterdir() if path.is_dir())
            if not agents:
                continue
            selected = opencood_reference_receiver_id(agents)
            previous = result.setdefault(scenario.name, selected)
            if previous != selected:
                raise ContractValidationError("OPV2V receiver identity changed across splits")
    if not result:
        raise ContractValidationError("OPV2V receiver census is empty")
    return result


def _opv2v_adapter(dataset_root: Path, splits: Sequence[str]) -> OPV2VAdapter:
    root = dataset_root / "OPV2V"
    integrity = ROOT / "metadata/integrity_overrides"
    return OPV2VAdapter(
        OPV2VAdapterConfig(
            dataset_root=root,
            dataset_root_identity="phase0d-audited:OPV2V:full-72-scenarios",
            receiver_by_scenario=_receivers(root, splits),
            overlays=OverlayBundle.from_paths(
                (
                    integrity / "python_tagged_yaml_policy_v1.json",
                    integrity / "opv2v_integrity_v1.json",
                ),
                provenance_root=ROOT,
            ),
            receiver_policy=(
                OPV2VReceiverPolicy.GEOPROOF_EXPERIMENTAL
                if "train" in splits
                else OPV2VReceiverPolicy.OPENCOOD_REFERENCE
            ),
            sensor_mode="multimodal",
        )
    )


def _tfd_adapter(dataset_root: Path) -> V2XSeqTFDAdapter:
    root = (
        dataset_root
        / "V2X-Seq/Trajectory-Forecasting-Dataset/Full Dataset (train & val)/V2X-Seq-TFD"
    )
    integrity = ROOT / "metadata/integrity_overrides"
    return V2XSeqTFDAdapter(
        TFDAdapterConfig(
            dataset_root=root,
            dataset_root_identity="aurora:v2x-seq-tfd:official-release",
            overlays=OverlayBundle.from_paths(
                (
                    integrity / "v2x_seq_integrity_v1.json",
                    integrity / "v2x_seq_tfd_duplicate_state_identity_collisions_v1.json",
                ),
                provenance_root=ROOT,
            ),
        )
    )


def _owner_selected_physical_keys(
    adapter: OPV2VAdapter,
    *,
    rank: int,
    world_size: int,
    sample_count: int,
    local_batch_size: int,
    require_continuation: bool = False,
) -> tuple[NativePhysicalKey, ...]:
    grouped: dict[str, list[NativePhysicalKey]] = defaultdict(list)
    for split, scenario, frame in adapter.iter_scene_keys(splits=("train",)):
        key = NativePhysicalKey(split, scenario, frame)
        stream = PersistenceStreamKey(
            "OPV2V",
            "full_observed_72_scenarios",
            split,
            key.sequence_uid,
            PHYSICAL_EQUIVALENCE_COMPONENT,
            "multimodal_detection",
        )
        if stable_owner_rank(stream, world_size=world_size, owner_seed=OWNER_SEED) == rank:
            grouped[key.sequence_uid].append(key)
    sequences = tuple(sorted(grouped))
    if len(sequences) < local_batch_size:
        raise ContractValidationError(
            "The approved OPV2V train component has too few owner-affine distinct "
            f"sequences on rank {rank} for local batch {local_batch_size}"
        )
    if require_continuation:
        eligible = tuple(
            sequence for sequence in sequences if len(grouped[sequence]) >= sample_count
        )
        if not eligible:
            raise ContractValidationError(
                "OPV2V owner partition lacks one complete chronological resume sequence"
            )
        return tuple(grouped[eligible[0]][:sample_count])
    selected_sequences = sequences[: max(local_batch_size, min(len(sequences), sample_count))]
    positions = {key: 0 for key in selected_sequences}
    selected: list[NativePhysicalKey] = []
    queue = list(selected_sequences)
    while queue and len(selected) < sample_count:
        sequence_uid = queue.pop(0)
        position = positions[sequence_uid]
        rows = grouped[sequence_uid]
        if position < len(rows):
            selected.append(rows[position])
            positions[sequence_uid] += 1
        if positions[sequence_uid] < len(rows):
            queue.append(sequence_uid)
    if len(selected) != sample_count:
        raise ContractValidationError("OPV2V owner partition cannot satisfy bounded steps")
    return tuple(selected)


def _owner_selected_trajectory_keys(
    adapter: V2XSeqTFDAdapter,
    *,
    rank: int,
    world_size: int,
    sample_count: int,
) -> tuple[NativeTrajectoryKey, ...]:
    selected: list[NativeTrajectoryKey] = []
    for product, split, scene_id in adapter.iter_scene_keys(
        products=(TrajectoryProduct.SINGLE_INFRASTRUCTURE,), splits=("train",)
    ):
        key = NativeTrajectoryKey(product, split, scene_id)
        stream = PersistenceStreamKey(
            "V2X-Seq",
            "TFD_single_infrastructure",
            split,
            key.sequence_uid,
            TRAJECTORY_COMPONENT,
            "tfd_single_infrastructure",
        )
        if stable_owner_rank(stream, world_size=world_size, owner_seed=OWNER_SEED) == rank:
            selected.append(key)
            if len(selected) == sample_count:
                break
    if len(selected) != sample_count:
        raise ContractValidationError("TFD owner partition cannot satisfy bounded steps")
    return tuple(selected)


def _fixed_physical_ref(
    split: str, scenario: str, frame: str
) -> DistributedSampleRef:
    config = ModelInputConfig()
    scene = SimpleNamespace(scene_uid=f"OPV2V:{split}:{scenario}:{frame}")
    selected = (None,) * (config.cooperative_window.t_hist - 1) + (scene,)
    sample_uid = cooperative_sample_uid(
        selected,
        window_policy_id=config.cooperative_window.policy_id,
        preprocessing_policy_id=config.camera_preprocessing.policy_id,
    )
    return DistributedSampleRef(
        component_id=PHYSICAL_EQUIVALENCE_COMPONENT,
        root_type=BatchRootType.COOPERATIVE_PHYSICAL,
        dataset_id="OPV2V",
        product_id="full_observed_72_scenarios",
        observation_profile_id="multimodal_detection",
        split=split,
        sequence_uid=f"OPV2V:{split}:{scenario}",
        sample_uid=sample_uid,
        chronological_index=int(frame),
    )


def _ref_to_dict(value: DistributedSampleRef) -> dict[str, object]:
    return dict(value.canonical_payload())


def _ref_from_dict(value: Mapping[str, object]) -> DistributedSampleRef:
    root = {
        BatchRootType.COOPERATIVE_PHYSICAL.value: BatchRootType.COOPERATIVE_PHYSICAL,
        BatchRootType.TRAJECTORY_NATIVE.value: BatchRootType.TRAJECTORY_NATIVE,
    }.get(str(value.get("root_type")))
    if root is None:
        raise ContractValidationError("Gathered sample root type is invalid")
    ref = DistributedSampleRef(
        component_id=str(value["component_id"]),
        root_type=root,
        dataset_id=str(value["dataset_id"]),
        product_id=str(value["product_id"]),
        observation_profile_id=str(value["observation_profile_id"]),
        split=str(value["split"]),
        sequence_uid=str(value["native_sequence_uid"]),
        sample_uid=str(value["sample_uid"]),
        chronological_index=int(value["chronological_index"]),
    )
    if (
        value.get("persistence_stream_policy_id")
        != PERSISTENCE_STREAM_POLICY_ID
        or value.get("persistence_stream_key")
        != ref.persistence_stream_key.canonical_payload()
    ):
        raise ContractValidationError(
            "Gathered sample persistence-stream identity differs"
        )
    return ref


def _gather_catalog(
    local_refs: Sequence[DistributedSampleRef], *, device: torch.device
) -> tuple[DistributedSampleRef, ...]:
    rows = all_gather_canonical_json(
        {"rank": dist.get_rank(), "samples": [_ref_to_dict(item) for item in local_refs]},
        device=device,
    )
    gathered = tuple(
        _ref_from_dict(item)
        for row in rows
        for item in row.get("samples", [])
        if isinstance(item, Mapping)
    )
    if len(gathered) != len({item.sample_uid for item in gathered}):
        raise ContractValidationError("Gathered distributed sample catalog is not unique")
    return gathered


def _prepare_physical_catalog(
    dataset_root: Path,
    *,
    rank: int,
    world_size: int,
    required_local_samples: int,
    local_batch_size: int,
    exact_fixture: bool,
    require_continuation: bool = False,
    device: torch.device,
) -> PreparedCatalog:
    started = time.perf_counter()
    local_rows: dict[str, object] = {}
    if exact_fixture:
        adapter = _opv2v_adapter(dataset_root, ("train",))
        by_owner: dict[int, NativePhysicalKey] = {}
        observed_sequences: set[str] = set()
        for split, scenario, frame in adapter.iter_scene_keys(splits=("train",)):
            key = NativePhysicalKey(split, scenario, frame)
            if key.sequence_uid in observed_sequences:
                continue
            observed_sequences.add(key.sequence_uid)
            owner = stable_owner_rank(
                PersistenceStreamKey(
                    "OPV2V",
                    "full_observed_72_scenarios",
                    split,
                    key.sequence_uid,
                    PHYSICAL_EQUIVALENCE_COMPONENT,
                    "multimodal_detection",
                ),
                world_size=2,
                owner_seed=OWNER_SEED,
            )
            by_owner.setdefault(owner, key)
            if set(by_owner) == {0, 1}:
                break
        if set(by_owner) != {0, 1}:
            raise ContractValidationError(
                "OPV2V cannot supply one deterministic exact fixture per W=2 owner"
            )
        exact_keys = tuple(by_owner[owner] for owner in (0, 1))
        fixed_refs = tuple(
            _fixed_physical_ref(key.split, key.scenario_id, key.frame_token)
            for key in exact_keys
        )
        selected_keys = exact_keys if world_size == 1 else (by_owner[rank],)
        selected_refs = fixed_refs if world_size == 1 else (fixed_refs[rank],)
        scenes = tuple(
            adapter.load_scene(
                split=key.split,
                scenario_id=key.scenario_id,
                frame_token=key.frame_token,
            )
            for key in selected_keys
        )
        windows = build_cooperative_windows(scenes)
        if len(windows) != len(selected_refs):
            raise ContractValidationError("Exact OPV2V fixture window cardinality differs")
        for ref, window in zip(selected_refs, windows, strict=True):
            if ref.sample_uid != window.sample_uid:
                raise ContractValidationError("Exact OPV2V fixture identity changed")
            local_rows[ref.sample_uid] = window
        local_refs = selected_refs
        global_refs = fixed_refs
        split = "train"
    else:
        adapter = _opv2v_adapter(dataset_root, ("train",))
        keys = _owner_selected_physical_keys(
            adapter,
            rank=rank,
            world_size=world_size,
            sample_count=required_local_samples,
            local_batch_size=local_batch_size,
            require_continuation=require_continuation,
        )
        scenes = tuple(
            adapter.load_scene(
                split=key.split,
                scenario_id=key.scenario_id,
                frame_token=key.frame_token,
            )
            for key in keys
        )
        windows = build_cooperative_windows(scenes)
        window_by_current = {
            window.scenes[-1].scene_uid: window for window in windows if window.scenes[-1] is not None
        }
        refs: list[DistributedSampleRef] = []
        for key in keys:
            scene_uid = f"OPV2V:{key.split}:{key.scenario_id}:{key.frame_token}"
            window = window_by_current[scene_uid]
            ref = DistributedSampleRef(
                component_id=PHYSICAL_EQUIVALENCE_COMPONENT,
                root_type=BatchRootType.COOPERATIVE_PHYSICAL,
                dataset_id="OPV2V",
                product_id="full_observed_72_scenarios",
                observation_profile_id="multimodal_detection",
                split=key.split,
                sequence_uid=key.sequence_uid,
                sample_uid=window.sample_uid,
                chronological_index=int(key.frame_token),
            )
            refs.append(ref)
            local_rows[ref.sample_uid] = window
        local_refs = tuple(refs)
        global_refs = _gather_catalog(local_refs, device=device)
        split = "train"
    elapsed = time.perf_counter() - started
    return PreparedCatalog(
        component_id=PHYSICAL_EQUIVALENCE_COMPONENT,
        root_type=BatchRootType.COOPERATIVE_PHYSICAL,
        global_refs=global_refs,
        local_rows=local_rows,
        preparation={
            "dataset_id": "OPV2V",
            "product_id": "full_observed_72_scenarios",
            "observation_profile_id": "multimodal_detection",
            "split": split,
            "component_id": PHYSICAL_EQUIVALENCE_COMPONENT,
            "sequence_capable": True,
            "local_loaded_sample_count": len(local_rows),
            "global_catalog_sample_count": len(global_refs),
            "global_catalog_sequence_count": len({item.sequence_key for item in global_refs}),
            "adapter_catalog_and_owned_record_load_seconds": elapsed,
            "encoder_payload_file_open_decode_seconds": None,
            "encoder_payload_decode_measurement_status": (
                "measured_per_step_by_payload_timing_collector_during_canonical_collation"
            ),
            "raw_payload_mutated": False,
        },
    )


def _prepare_dair_physical_catalog(
    dataset_root: Path,
    reference_root: Path,
    *,
    rank: int,
    world_size: int,
    required_local_samples: int,
    device: torch.device,
) -> PreparedCatalog:
    """Load only owner-selected DAIR-C multimodal stateless training rows.

    DAIR-C is an approved physical mixture component whose native records have
    no declared sequence relationship.  Each exact canonical scene therefore
    forms its own sampler state namespace; no temporal relationship is
    fabricated.  The reusable M1D target owns every overlay and split rule.
    """

    started = time.perf_counter()
    identity = TargetIdentity("m1c", "DAIR-V2X", "c_multimodal")
    keys, loader = _m1c_target(dataset_root, reference_root, identity)
    selected: list[tuple[str, int, str, str]] = []
    for raw in keys:
        split, index, vehicle_id, infrastructure_id = raw
        if split != "train":
            continue
        scene_uid = f"DAIR-V2X-C:{split}:{index}:{vehicle_id}:{infrastructure_id}"
        stream = PersistenceStreamKey(
            "DAIR-V2X",
            "C_cooperative",
            split,
            scene_uid,
            PHYSICAL_SCALE_COMPONENT,
            "c_multimodal",
        )
        if stable_owner_rank(
            stream, world_size=world_size, owner_seed=OWNER_SEED
        ) == rank:
            selected.append((split, index, vehicle_id, infrastructure_id))
            if len(selected) == required_local_samples:
                break
    if len(selected) != required_local_samples:
        raise ContractValidationError(
            "Approved DAIR-C multimodal owner partition cannot satisfy bounded steps"
        )
    local_rows: dict[str, object] = {}
    local_refs: list[DistributedSampleRef] = []
    for key in selected:
        scene = loader(key)
        if scene.sequence_uid is not None:
            raise ContractValidationError(
                "DAIR-C stateless mixture record unexpectedly acquired a sequence"
            )
        (window,) = build_cooperative_windows((scene,))
        ref = DistributedSampleRef(
            component_id=PHYSICAL_SCALE_COMPONENT,
            root_type=BatchRootType.COOPERATIVE_PHYSICAL,
            dataset_id="DAIR-V2X",
            product_id="C_cooperative",
            observation_profile_id="c_multimodal",
            split=key[0],
            sequence_uid=scene.scene_uid,
            sample_uid=window.sample_uid,
            chronological_index=int(key[1]),
        )
        local_refs.append(ref)
        local_rows[ref.sample_uid] = window
    global_refs = _gather_catalog(local_refs, device=device)
    return PreparedCatalog(
        component_id=PHYSICAL_SCALE_COMPONENT,
        root_type=BatchRootType.COOPERATIVE_PHYSICAL,
        global_refs=global_refs,
        local_rows=local_rows,
        preparation={
            "dataset_id": "DAIR-V2X",
            "product_id": "C_cooperative",
            "observation_profile_id": "c_multimodal",
            "profile": "c_multimodal",
            "split": "train",
            "component_id": PHYSICAL_SCALE_COMPONENT,
            "sequence_capable": False,
            "stateless_namespace_is_exact_scene_uid": True,
            "local_loaded_sample_count": len(local_rows),
            "global_catalog_sample_count": len(global_refs),
            "global_catalog_sequence_count": len(
                {item.sequence_key for item in global_refs}
            ),
            "adapter_catalog_and_owned_record_load_seconds": time.perf_counter()
            - started,
            "encoder_payload_file_open_decode_seconds": None,
            "encoder_payload_decode_measurement_status": (
                "measured_per_step_by_payload_timing_collector_during_canonical_collation"
            ),
            "raw_payload_mutated": False,
        },
    )


def _prepare_trajectory_catalog(
    dataset_root: Path,
    *,
    rank: int,
    world_size: int,
    required_local_samples: int,
    exact_fixture: bool,
    device: torch.device,
) -> PreparedCatalog:
    started = time.perf_counter()
    local_rows: dict[str, object] = {}
    adapter = _tfd_adapter(dataset_root)
    if exact_fixture:
        # Pick one deterministic sequence for each owner in the canonical W=2
        # partition.  W=1 loads this exact same ordered pair; W=2 loads its one
        # owned member.  Taking the first two native keys is insufficient because
        # both may hash to the same owner and would invalidate B2 <-> 2xB1.
        by_owner: dict[int, NativeTrajectoryKey] = {}
        for product, split, scene_id in adapter.iter_scene_keys(
            products=(TrajectoryProduct.SINGLE_INFRASTRUCTURE,),
            splits=("train",),
        ):
            key = NativeTrajectoryKey(product, split, scene_id)
            owner = stable_owner_rank(
                PersistenceStreamKey(
                    "V2X-Seq",
                    "TFD_single_infrastructure",
                    key.split,
                    key.sequence_uid,
                    TRAJECTORY_COMPONENT,
                    "tfd_single_infrastructure",
                ),
                world_size=2,
                owner_seed=OWNER_SEED,
            )
            by_owner.setdefault(owner, key)
            if set(by_owner) == {0, 1}:
                break
        if set(by_owner) != {0, 1}:
            raise ContractValidationError(
                "TFD cannot supply one deterministic exact fixture per W=2 owner"
            )
        exact_keys = tuple(by_owner[owner] for owner in (0, 1))
        native_keys = exact_keys if world_size == 1 else (by_owner[rank],)
    else:
        native_keys = _owner_selected_trajectory_keys(
            adapter,
            rank=rank,
            world_size=world_size,
            sample_count=required_local_samples,
        )
    selected_scenes = tuple(
        adapter.load_scene(product=key.product, split=key.split, scene_id=key.scene_id)
        for key in native_keys
    )
    refs: list[DistributedSampleRef] = []
    for scene in selected_scenes:
        _policy, pairs = _trajectory_training_window_pairs(scene, count=1)
        history, future = pairs[0]
        ref = DistributedSampleRef(
            component_id=TRAJECTORY_COMPONENT,
            root_type=BatchRootType.TRAJECTORY_NATIVE,
            dataset_id="V2X-Seq",
            product_id="TFD_single_infrastructure",
            observation_profile_id="tfd_single_infrastructure",
            split=scene.split,
            sequence_uid=scene.trajectory_scene_uid,
            sample_uid=history.sample_uid,
            chronological_index=int(history.selected_timestamp_indices[-1]),
        )
        refs.append(ref)
        local_rows[ref.sample_uid] = (history, future)
    local_refs = tuple(refs)
    global_refs = (
        local_refs if exact_fixture and world_size == 1 else _gather_catalog(local_refs, device=device)
    )
    if exact_fixture and len(global_refs) != 2:
        raise ContractValidationError("Trajectory equivalence fixture is not B=2")
    elapsed = time.perf_counter() - started
    return PreparedCatalog(
        component_id=TRAJECTORY_COMPONENT,
        root_type=BatchRootType.TRAJECTORY_NATIVE,
        global_refs=global_refs,
        local_rows=local_rows,
        preparation={
            "dataset_id": "V2X-Seq",
            "product_id": "TFD_single_infrastructure",
            "observation_profile_id": "tfd_single_infrastructure",
            "split": "train",
            "product": TrajectoryProduct.SINGLE_INFRASTRUCTURE.value,
            "component_id": TRAJECTORY_COMPONENT,
            "sequence_capable": True,
            "local_loaded_sample_count": len(local_rows),
            "global_catalog_sample_count": len(global_refs),
            "global_catalog_sequence_count": len({item.sequence_key for item in global_refs}),
            "adapter_catalog_and_owned_record_load_seconds": elapsed,
            "encoder_payload_file_open_decode_seconds": None,
            "encoder_payload_decode_measurement_status": (
                "measured_per_step_by_payload_timing_collector_during_canonical_collation"
            ),
            "raw_payload_mutated": False,
        },
    )


def _cooperative_dataset_id(windows: Sequence[CooperativeWindow]) -> str:
    if not windows or any(
        not any(scene is not None for scene in window.scenes) for window in windows
    ):
        raise ContractValidationError(
            "Every physical window must contain at least one cooperative scene"
        )
    dataset_ids = {
        scene.provenance.dataset.dataset_id
        for window in windows
        for scene in window.scenes
        if scene is not None
    }
    if len(dataset_ids) != 1:
        raise ContractValidationError(
            "One physical batch must carry exactly one provenance-bound dataset ID"
        )
    return next(iter(dataset_ids))


def _require_frozen_m2e_model_input_interface(batch: object) -> None:
    """Reject active Model Input batches at the frozen M2E boundary.

    Milestone 2E, World Ledger v0.1.1, and the existing checkpoint identities
    are frozen against Model Input v1.0.2.  Model Input v1.1.0 changes camera
    ray geometry and therefore requires separately versioned downstream
    interfaces and fresh scientific validation; it must never be relabelled as
    the historical v1.0.2 surface.
    """

    identity = getattr(batch, "identity", None)
    observed = getattr(identity, "interface_version", None)
    if observed != FROZEN_M2E_MODEL_INPUT_VERSION:
        raise ContractValidationError(
            "Frozen Milestone 2E requires Model Input "
            f"{FROZEN_M2E_MODEL_INPUT_VERSION}, but the prepared batch uses "
            f"{observed!r}; Model Input 1.1.0 requires a versioned downstream "
            "World Ledger/training/M2E interface and fresh scientific validation"
        )


def _prepare_case(
    catalog: PreparedCatalog,
    samples: Sequence[DistributedSampleRef],
    *,
    dataset_root: Path,
    objective_ids: Sequence[str],
) -> tuple[object, tuple[object, ...], object, object, Mapping[str, object]]:
    started = time.perf_counter()
    process_cpu_started = time.process_time()
    if not samples or len({item.split for item in samples}) != 1:
        raise ContractValidationError(
            "One local batch must contain a nonempty single declared training split"
        )
    if catalog.root_type is BatchRootType.COOPERATIVE_PHYSICAL:
        windows = tuple(catalog.local_rows[item.sample_uid] for item in samples)
        component_id = catalog.component_id
        if component_id == "v2xset_multimodal_train":
            payload_root = dataset_root / "V2XSet"
        elif component_id == "opv2v_multimodal_train":
            payload_root = dataset_root / "OPV2V"
        elif component_id == "v2v4real_lidar_train":
            payload_root = dataset_root / "V2V4Real"
        elif component_id.startswith("v2x_real_"):
            payload_root = dataset_root / "V2X-Real-Lidar-Cameras"
        elif component_id.startswith("dair_c_"):
            payload_root = (
                dataset_root / "DAIR-V2X/DAIR-V2X-C/Full Dataset (train&val)"
            )
        elif component_id == "dair_i_multimodal_train":
            payload_root = (
                dataset_root / "DAIR-V2X/DAIR-V2X-I/Full Dataset (train&val)"
            )
        elif component_id == "dair_v_multimodal_train":
            payload_root = (
                dataset_root / "DAIR-V2X/DAIR-V2X-V/Full Dataset (train&val)"
            )
        elif component_id == "spd_multimodal_train":
            payload_root = (
                dataset_root
                / "V2X-Seq/Sequential-Perception-Dataset/Full Dataset (train & val)"
            )
        elif component_id == "tumtraf_multimodal_train":
            payload_root = dataset_root / "TUMTraf-V2X"
        else:
            raise ContractValidationError(
                f"No frozen payload root route for {component_id!r}"
            )
        dataset_id = _cooperative_dataset_id(windows)
        if (
            catalog.preparation.get("dataset_id") != dataset_id
            or any(item.dataset_id != dataset_id for item in samples)
        ):
            raise ContractValidationError(
                "Physical catalog/sample dataset identity differs from scene provenance"
            )
        with collect_payload_timing() as payload_timing:
            batch = build_cooperative_batch(
                windows,
                dataset_roots={dataset_id: payload_root},
            )
        _require_frozen_m2e_model_input_interface(batch)
        validate_batch(batch)
        descriptors = build_cooperative_ledger_descriptors(windows, batch)
        masks = resolve_objective_masks(
            task_matrix_path=TASK_MATRIX_CONFIG,
            mixture_path=MIXTURE_CONFIG,
            objective_registry_path=OBJECTIVE_CONFIG,
            component_id=catalog.component_id,
            split=samples[0].split,
            sample_uids=tuple(item.sample_uid for item in samples),
            intentionally_masked_objectives=INTENTIONALLY_MASKED_OBJECTIVES,
        )
        if set(masks.native_availability) != set(objective_ids):
            raise ContractValidationError("Resolved physical objective set differs")
        supervision = build_physical_task_supervision(
            batch,
            descriptors,
            windows=windows,
            native_availability=masks.native_availability,
            training_mask=masks.training_mask,
        )
        query = _empty_forecast_query(len(samples))
        input_timing = {
            "input_pipeline_total_seconds": time.perf_counter() - started,
            "payload_and_collation_stage_timing": payload_timing.snapshot().to_dict(),
            "payload_timing_instrumentation_scope": (
                "current_step_build_cooperative_batch_only"
            ),
        }
    else:
        pairs = tuple(catalog.local_rows[item.sample_uid] for item in samples)
        histories = tuple(item[0] for item in pairs)
        futures = tuple(item[1] for item in pairs)
        policy = ModelInputConfig().trajectory_window
        # Every frozen M2D pair carries the same explicit history-2/future-1 policy.
        if histories:
            policy, _unused = _trajectory_training_window_pairs(histories[0].scene, count=1)
        config = ModelInputConfig(trajectory_window=policy)
        with collect_payload_timing() as payload_timing:
            history_batch = build_trajectory_batch(histories, config=config)
            future_batch = build_trajectory_batch(futures, config=config)
        _require_frozen_m2e_model_input_interface(history_batch)
        _require_frozen_m2e_model_input_interface(future_batch)
        validate_batch(history_batch)
        validate_batch(future_batch)
        descriptors = build_trajectory_ledger_descriptors(histories, history_batch)
        masks = resolve_objective_masks(
            task_matrix_path=TASK_MATRIX_CONFIG,
            mixture_path=MIXTURE_CONFIG,
            objective_registry_path=OBJECTIVE_CONFIG,
            component_id=catalog.component_id,
            split=samples[0].split,
            sample_uids=tuple(item.sample_uid for item in samples),
            intentionally_masked_objectives=INTENTIONALLY_MASKED_OBJECTIVES,
        )
        if set(masks.native_availability) != set(objective_ids):
            raise ContractValidationError("Resolved trajectory objective set differs")
        supervision = build_trajectory_task_supervision(
            history_batch,
            future_batch,
            native_availability=masks.native_availability,
            training_mask=masks.training_mask,
        )
        query = forecast_query_from_history_windows(histories)
        batch = mark_history_only_trajectory_batch(history_batch, histories)
        input_timing = {
            "input_pipeline_total_seconds": time.perf_counter() - started,
            "payload_and_collation_stage_timing": payload_timing.snapshot().to_dict(),
            "payload_timing_instrumentation_scope": (
                "not_applicable_trajectory_tensorization_all_stage_counts_zero"
            ),
        }
    input_timing = dict(input_timing)
    input_wall_seconds = float(input_timing["input_pipeline_total_seconds"])
    input_cpu_seconds = max(0.0, time.process_time() - process_cpu_started)
    snapshot = input_timing["payload_and_collation_stage_timing"]
    if not isinstance(snapshot, Mapping) or not isinstance(
        snapshot.get("stages"), Mapping
    ):
        raise ContractValidationError("Payload timing snapshot is malformed")
    stages = snapshot["stages"]
    hash_rows = [
        stages.get("camera_raw_file_hash_read"),
        stages.get("lidar_raw_file_hash_read"),
    ]
    if not all(isinstance(row, Mapping) for row in hash_rows):
        raise ContractValidationError("Payload hash-read timing stages are absent")
    hash_bytes = sum(int(row["bytes_read"]) for row in hash_rows)
    hash_seconds = sum(int(row["duration_ns"]) for row in hash_rows) / 1.0e9
    input_timing.update(
        {
            "main_process_cpu_seconds": input_cpu_seconds,
            "main_process_cpu_utilization_ratio_over_input_wall": (
                input_cpu_seconds / max(input_wall_seconds, 1.0e-12)
            ),
            "data_loader_worker_count": 0,
            "prefetch_enabled": False,
            "persistent_workers_enabled": False,
            "logical_flare_hash_read_bytes": hash_bytes,
            "logical_flare_hash_read_seconds": hash_seconds,
            "logical_flare_hash_read_bytes_per_second": (
                hash_bytes / hash_seconds if hash_seconds > 0.0 else None
            ),
            "logical_read_throughput_interpretation": (
                "sequential logical raw-hash bytes over measured hash-read self-time; "
                "not total physical filesystem bandwidth and may include cache effects"
            ),
        }
    )
    return (
        batch,
        tuple(descriptors),
        supervision,
        query,
        input_timing,
    )


def _combine_input_timings(
    rows: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    """Combine nonoverlapping preparation calls without hiding repeated I/O."""

    expected_fields = {
        "input_pipeline_total_seconds",
        "payload_and_collation_stage_timing",
        "payload_timing_instrumentation_scope",
        "main_process_cpu_seconds",
        "main_process_cpu_utilization_ratio_over_input_wall",
        "data_loader_worker_count",
        "prefetch_enabled",
        "persistent_workers_enabled",
        "logical_flare_hash_read_bytes",
        "logical_flare_hash_read_seconds",
        "logical_flare_hash_read_bytes_per_second",
        "logical_read_throughput_interpretation",
    }
    if len(rows) < 2 or any(set(row) != expected_fields for row in rows):
        raise ContractValidationError(
            "Canonical microbatch input timing rows are incomplete"
        )
    snapshots = tuple(row["payload_and_collation_stage_timing"] for row in rows)
    if any(not isinstance(snapshot, Mapping) for snapshot in snapshots):
        raise ContractValidationError(
            "Canonical microbatch payload timing snapshots are malformed"
        )
    first_snapshot = snapshots[0]
    assert isinstance(first_snapshot, Mapping)
    snapshot_fields = {
        "format",
        "clock",
        "duration_semantics",
        "stages",
        "decoded_payload_count",
        "raw_file_hash_bytes_read",
    }
    if any(
        set(snapshot) != snapshot_fields
        or snapshot.get("format") != first_snapshot.get("format")
        or snapshot.get("clock") != first_snapshot.get("clock")
        or snapshot.get("duration_semantics")
        != first_snapshot.get("duration_semantics")
        for snapshot in snapshots
        if isinstance(snapshot, Mapping)
    ):
        raise ContractValidationError(
            "Canonical microbatch payload timing metadata differs"
        )
    stage_maps = tuple(snapshot["stages"] for snapshot in snapshots)
    if any(not isinstance(stages, Mapping) for stages in stage_maps):
        raise ContractValidationError(
            "Canonical microbatch payload timing stages are malformed"
        )
    first_stages = stage_maps[0]
    assert isinstance(first_stages, Mapping)
    stage_names = set(first_stages)
    metric_names = {"calls", "succeeded", "failed", "duration_ns", "bytes_read"}
    combined_stages: dict[str, Mapping[str, int]] = {}
    for stage_name in sorted(stage_names):
        stage_rows = tuple(stages[stage_name] for stages in stage_maps)
        if any(
            not isinstance(stage, Mapping)
            or set(stage) != metric_names
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in stage.values()
            )
            for stage in stage_rows
        ) or any(set(stages) != stage_names for stages in stage_maps):
            raise ContractValidationError(
                "Canonical microbatch payload timing stage surfaces differ"
            )
        combined = {
            metric: sum(int(stage[metric]) for stage in stage_rows)
            for metric in sorted(metric_names)
        }
        if combined["calls"] != combined["succeeded"] + combined["failed"]:
            raise ContractValidationError(
                "Canonical microbatch payload timing stage counts differ"
            )
        combined_stages[stage_name] = combined
    decoded_rows = tuple(snapshot["decoded_payload_count"] for snapshot in snapshots)
    if any(
        not isinstance(row, Mapping) or set(row) != {"camera", "lidar"}
        for row in decoded_rows
    ):
        raise ContractValidationError(
            "Canonical microbatch decoded payload counts are malformed"
        )
    combined_decoded = {
        kind: sum(int(row[kind]) for row in decoded_rows)
        for kind in ("camera", "lidar")
    }
    hash_bytes = sum(
        combined_stages[name]["bytes_read"]
        for name in ("camera_raw_file_hash_read", "lidar_raw_file_hash_read")
    )
    hash_seconds = sum(
        combined_stages[name]["duration_ns"]
        for name in ("camera_raw_file_hash_read", "lidar_raw_file_hash_read")
    ) / 1.0e9
    wall_seconds = sum(float(row["input_pipeline_total_seconds"]) for row in rows)
    cpu_seconds = sum(float(row["main_process_cpu_seconds"]) for row in rows)
    if (
        any(
            not math.isfinite(value) or value < 0.0
            for value in (wall_seconds, cpu_seconds, hash_seconds)
        )
        or any(row["data_loader_worker_count"] != 0 for row in rows)
        or any(row["prefetch_enabled"] is not False for row in rows)
        or any(row["persistent_workers_enabled"] is not False for row in rows)
        or len(
            {str(row["logical_read_throughput_interpretation"]) for row in rows}
        )
        != 1
    ):
        raise ContractValidationError(
            "Canonical microbatch input timing semantics differ"
        )
    return {
        "input_pipeline_total_seconds": wall_seconds,
        "payload_and_collation_stage_timing": {
            "format": first_snapshot["format"],
            "clock": first_snapshot["clock"],
            "duration_semantics": first_snapshot["duration_semantics"],
            "stages": combined_stages,
            "decoded_payload_count": combined_decoded,
            "raw_file_hash_bytes_read": {
                "camera": combined_stages["camera_raw_file_hash_read"]["bytes_read"],
                "lidar": combined_stages["lidar_raw_file_hash_read"]["bytes_read"],
            },
        },
        "payload_timing_instrumentation_scope": (
            "combined_artifact_batch_plus_canonical_sample_local_compute_"
            "preparations_v1"
        ),
        "main_process_cpu_seconds": cpu_seconds,
        "main_process_cpu_utilization_ratio_over_input_wall": (
            cpu_seconds / max(wall_seconds, 1.0e-12)
        ),
        "data_loader_worker_count": 0,
        "prefetch_enabled": False,
        "persistent_workers_enabled": False,
        "logical_flare_hash_read_bytes": hash_bytes,
        "logical_flare_hash_read_seconds": hash_seconds,
        "logical_flare_hash_read_bytes_per_second": (
            hash_bytes / hash_seconds if hash_seconds > 0.0 else None
        ),
        "logical_read_throughput_interpretation": rows[0][
            "logical_read_throughput_interpretation"
        ],
    }


def _empty_rank_input_timing() -> Mapping[str, object]:
    """Explicit zero-I/O record for one synchronized empty owner rank."""

    with collect_payload_timing() as payload_timing:
        pass
    snapshot = payload_timing.snapshot().to_dict()
    return {
        "input_pipeline_total_seconds": 0.0,
        "current_batch_preparation_seconds": 0.0,
        "prior_state_preparation_seconds": 0.0,
        "prior_state_preparation_scope": PRIOR_STATE_PREPARATION_SCOPE,
        "payload_and_collation_stage_timing": snapshot,
        "payload_timing_instrumentation_scope": (
            "not_applicable_explicit_empty_owner_rank_all_stage_counts_zero"
        ),
        "main_process_cpu_seconds": 0.0,
        "main_process_cpu_utilization_ratio_over_input_wall": 0.0,
        "data_loader_worker_count": 0,
        "prefetch_enabled": False,
        "persistent_workers_enabled": False,
        "logical_flare_hash_read_bytes": 0,
        "logical_flare_hash_read_seconds": 0.0,
        "logical_flare_hash_read_bytes_per_second": None,
        "logical_read_throughput_interpretation": (
            "not_applicable_on_explicit_empty_owner_rank; no payload was opened"
        ),
    }


def _input_timing_with_prior_state(
    input_timing: Mapping[str, object],
    *,
    prior_wall_seconds: float,
    prior_cpu_seconds: float,
) -> Mapping[str, object]:
    current_wall = float(input_timing["input_pipeline_total_seconds"])
    current_cpu = float(input_timing["main_process_cpu_seconds"])
    values = (current_wall, current_cpu, prior_wall_seconds, prior_cpu_seconds)
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ContractValidationError(
            "Input/prior-state timing requires finite nonnegative durations"
        )
    combined_wall = current_wall + prior_wall_seconds
    combined_cpu = current_cpu + prior_cpu_seconds
    return {
        **dict(input_timing),
        "input_pipeline_total_seconds": combined_wall,
        "current_batch_preparation_seconds": current_wall,
        "prior_state_preparation_seconds": prior_wall_seconds,
        "prior_state_preparation_scope": PRIOR_STATE_PREPARATION_SCOPE,
        "main_process_cpu_seconds": combined_cpu,
        "main_process_cpu_utilization_ratio_over_input_wall": (
            combined_cpu / max(combined_wall, 1.0e-12)
        ),
    }


def _empty_rank_exposure() -> Mapping[str, object]:
    return {
        "tensor_count": 0,
        "tensor_elements": 0,
        "boolean_true_elements": 0,
        "component_batch_count": 1,
        **{field: 0 for field in SEMANTIC_EXPOSURE_COUNT_FIELDS},
        "evidence_token_count_interpretation": (
            "explicit empty owner rank consumed no local evidence"
        ),
    }


def _empty_rank_loss_side_exposure() -> Mapping[str, object]:
    return {
        "tensor_count": 0,
        "tensor_elements": 0,
        "boolean_true_elements": 0,
        **{field: 0 for field in LOSS_SIDE_EXPOSURE_COUNT_FIELDS},
        "supervision_sidecar_is_never_a_neural_input": True,
        "ground_truth_identity_used_for_association": False,
        "local_rank_empty": True,
    }


def _tensor_exposure(value: object) -> Mapping[str, int]:
    tensors: list[torch.Tensor] = []

    def visit(item: object) -> None:
        if isinstance(item, torch.Tensor):
            tensors.append(item)
        elif hasattr(item, "__dataclass_fields__"):
            for name in item.__dataclass_fields__:  # type: ignore[attr-defined]
                visit(getattr(item, name))
        elif isinstance(item, Mapping):
            for nested in item.values():
                visit(nested)
        elif isinstance(item, (tuple, list)):
            for nested in item:
                visit(nested)

    visit(value)
    return {
        "tensor_count": len(tensors),
        "tensor_elements": sum(item.numel() for item in tensors),
        "boolean_true_elements": sum(
            int(item.detach().to(torch.int64).sum().item())
            for item in tensors
            if item.dtype == torch.bool
        ),
    }


def _logical_tensor_bytes(value: object) -> int:
    seen: set[int] = set()
    total = 0

    def visit(item: object) -> None:
        nonlocal total
        if isinstance(item, torch.Tensor):
            if id(item) not in seen:
                seen.add(id(item))
                total += item.numel() * item.element_size()
        elif hasattr(item, "__dataclass_fields__"):
            for name in item.__dataclass_fields__:  # type: ignore[attr-defined]
                visit(getattr(item, name))
        elif isinstance(item, Mapping):
            for nested in item.values():
                visit(nested)
        elif isinstance(item, (tuple, list)):
            for nested in item:
                visit(nested)

    visit(value)
    return total


def _memory_category_evidence(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    model_input: object | None,
    supervision: object | None,
    query: object | None,
    world_snapshot_size_bytes: int,
    module_output_memory: Mapping[str, object],
) -> Mapping[str, object]:
    parameters = tuple(model.parameters())
    module_output_rows = module_output_memory.get(
        "module_output_logical_tensor_bytes"
    )
    if not isinstance(module_output_rows, Mapping):
        raise ContractValidationError("Module-output memory accounting is malformed")
    modules = {
        "M2A": model.local_encoders,
        "M2B": model.evidence_composer,
        "M2C": model.world_ledger,
        "task_heads": model.task_heads,
        "objectives": model.objectives,
    }
    optimizer_state_tensors = tuple(
        value
        for state in optimizer.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    )
    return {
        "parameter_storage": {
            "trainable_bytes": sum(
                value.numel() * value.element_size()
                for value in parameters
                if value.requires_grad
            ),
            "frozen_bytes": sum(
                value.numel() * value.element_size()
                for value in parameters
                if not value.requires_grad
            ),
            "measurement": "exact_tensor_logical_storage_bytes",
        },
        "gradient_storage": {
            "materialized_bytes": sum(
                value.grad.numel() * value.grad.element_size()
                for value in parameters
                if value.grad is not None
            ),
            "measurement": "exact_materialized_gradient_tensor_logical_bytes",
        },
        "module_parameter_and_gradient_logical_bytes": {
            name: {
                "parameter_bytes": sum(
                    value.numel() * value.element_size()
                    for value in module.parameters()
                ),
                "gradient_bytes": sum(
                    value.grad.numel() * value.grad.element_size()
                    for value in module.parameters()
                    if value.grad is not None
                ),
            }
            for name, module in modules.items()
        },
        "optimizer_tensor_state": {
            "materialized_bytes": sum(
                value.numel() * value.element_size()
                for value in optimizer_state_tensors
            ),
            "measurement": "exact_optimizer_state_tensor_logical_bytes",
        },
        "model_input_tensors": {
            "logical_bytes": _logical_tensor_bytes(model_input),
            "measurement": "deduplicated_logical_tensor_bytes_neural_entry_view",
        },
        "loss_side_supervision_tensors": {
            "logical_bytes": _logical_tensor_bytes(supervision),
            "measurement": "deduplicated_logical_tensor_bytes_separate_sidecar",
        },
        "forecast_query_tensors": {
            "logical_bytes": _logical_tensor_bytes(query),
            "measurement": "deduplicated_logical_tensor_bytes",
        },
        "m2a_m2b_activation_state": {
            "M2A": module_output_rows["M2A"],
            "M2B": module_output_rows["M2B"],
            "measurement": (
                "bounded_forward_hook_logical_output_tensor_bytes; not allocator "
                "or saved_for_backward bytes"
            ),
        },
        "m2c_world_state": {
            "canonical_snapshot_bytes": world_snapshot_size_bytes,
            "bounded_forward_output": module_output_rows["M2C"],
            "measurement": (
                "forward-hook logical output plus serialized canonical snapshot; "
                "neither is a live allocator attribution"
            ),
        },
        "task_head_and_objective_state": {
            "task_heads": module_output_rows["task_heads"],
            "objectives": module_output_rows["objectives"],
            "measurement": (
                "bounded_forward_hook_logical_output_tensor_bytes; nonadditive"
            ),
        },
        "provenance_and_support_state": {
            "bytes": None,
            "measurement": (
                "included_in_input_and_canonical_snapshot_but_not_separably_encoded"
            ),
        },
        "temporary_workspace": {
            "bytes": None,
            "measurement": (
                "allocator_peak_residual_not_safely_attributable_to_one_module"
            ),
        },
        "additivity": (
            "logical and serialized categories overlap and must not be summed into RSS "
            "or XPU allocator peaks"
        ),
        "allocator_total_is_reported_separately": True,
        "module_hook_instrumentation": {
            "status": module_output_memory["status"],
            "retained_tensor_or_graph_references": module_output_memory[
                "retained_tensor_or_graph_references"
            ],
        },
    }


def _typed_training_exposure(
    batch: object,
    supervision: object,
    query: object,
    ledger_capacity: Mapping[str, object],
) -> Mapping[str, object]:
    """Semantic counts kept separate from generic tensor-element accounting."""

    canonical = getattr(batch, "batch", batch)
    cameras = getattr(canonical, "cameras", None)
    lidars = getattr(canonical, "lidars", None)
    maps = getattr(canonical, "maps", None)
    signals = getattr(canonical, "signals", None)
    objects = getattr(canonical, "objects", None)
    trajectories = getattr(canonical, "trajectories", None)
    detection = getattr(supervision, "detection", None)
    semantic = getattr(supervision, "semantic", None)
    tracking = getattr(supervision, "tracking", None)
    forecasting = getattr(supervision, "forecasting", None)
    ledger_rows = ledger_capacity.get("sequences")
    if not isinstance(ledger_rows, list):
        raise ContractValidationError("Ledger exposure rows are malformed")
    return {
        "component_batch_count": 1,
        "sample_count": len(canonical.identity.sample_uids),
        "camera_payload_count": len(cameras.records) if cameras is not None else 0,
        "camera_tensor_image_count": (
            int(cameras.images.shape[0]) if cameras is not None else 0
        ),
        "lidar_payload_count": len(lidars.records) if lidars is not None else 0,
        "lidar_valid_point_count": (
            int(lidars.point_valid.to(torch.int64).sum().item())
            if lidars is not None
            else 0
        ),
        "map_feature_record_count": (
            len(maps.records) if maps is not None else 0
        ),
        "traffic_signal_record_count": (
            len(signals.records) if signals is not None else 0
        ),
        "canonical_input_object_count": (
            int(objects.valid.to(torch.int64).sum().item())
            if objects is not None
            else 0
        ),
        "canonical_input_track_count": (
            len(objects.tracks)
            if objects is not None
            else len(trajectories.tracks) if trajectories is not None else 0
        ),
        "trajectory_state_count": (
            int(trajectories.xy.shape[0]) if trajectories is not None else 0
        ),
        "detection_target_count": (
            int(detection.target_count) if detection is not None else 0
        ),
        "semantic_target_count": (
            int(semantic.sample_index.shape[0]) if semantic is not None else 0
        ),
        "tracking_target_count": (
            int(tracking.target_index.shape[0]) if tracking is not None else 0
        ),
        "forecast_target_count": (
            int(forecasting.target_count) if forecasting is not None else 0
        ),
        "forecast_valid_target_element_count": (
            int(forecasting.target_valid.to(torch.int64).sum().item())
            if forecasting is not None
            else 0
        ),
        "forecast_query_valid_count": int(
            query.horizon_valid.to(torch.int64).sum().item()
        ),
        "world_ledger_consumed_evidence_uid_count": sum(
            int(row["consumed_evidence_uid_count"])
            for row in ledger_rows
            if isinstance(row, Mapping)
        ),
        "evidence_token_count_interpretation": (
            "cumulative generation-safe consumed evidence UIDs in post-step World Ledger; "
            "internal aligned-token cardinality is not exposed by the frozen forward API"
        ),
    }


def _separated_training_exposure(
    batch: object,
    supervision: object,
    query: object,
    ledger_capacity: Mapping[str, object],
) -> tuple[Mapping[str, object], Mapping[str, object]]:
    """Separate the actual neural-entry view from target-side annotation."""

    full = _typed_training_exposure(batch, supervision, query, ledger_capacity)
    if isinstance(batch, CooperativeBatch):
        model_input = target_free_inference_view(batch)
    elif isinstance(batch, HistoryOnlyTrajectoryInput):
        model_input = batch.batch
    else:
        raise ContractValidationError("Unknown model-input exposure boundary")
    projected = _typed_training_exposure(
        model_input, supervision, query, ledger_capacity
    )
    model_input_exposure = {
        **_tensor_exposure(model_input),
        **{
            field: int(projected[field])
            for field in MODEL_INPUT_EXPOSURE_COUNT_FIELDS
        },
        "model_boundary": (
            "GeoProofFoundationModel._encode_and_align_validated_inference_view_v1"
        ),
        "physical_target_rows_projected_before_m2a_m2b_m2c": True,
        "future_trajectory_rows_projected_before_m2a_m2b_m2c": True,
        "evidence_token_count_interpretation": projected[
            "evidence_token_count_interpretation"
        ],
    }
    loss_side_exposure = {
        **_tensor_exposure(supervision),
        "full_annotated_batch_object_count": int(
            full["canonical_input_object_count"]
        ),
        "full_annotated_batch_track_count": int(
            full["canonical_input_track_count"]
        ),
        **{
            field: int(full[field])
            for field in LOSS_SIDE_EXPOSURE_COUNT_FIELDS
            if field in full
        },
        "supervision_sidecar_is_never_a_neural_input": True,
        "ground_truth_identity_used_for_association": False,
    }
    return model_input_exposure, loss_side_exposure


def _equivalence_logical_tensor_id(
    surface: str, tensor_name: str, *, sample_uid: str | None = None
) -> str:
    return _canonical_bytes(
        {
            "surface": surface,
            "sample_uid": sample_uid,
            "tensor_name": tensor_name,
        }
    ).decode("utf-8")


def _equivalence_prediction_tensors(
    predictions: object,
    sample_uids: Sequence[str],
) -> dict[str, torch.Tensor]:
    if not is_dataclass(predictions) or isinstance(predictions, type):
        raise ContractValidationError(
            "Equivalence prediction output is not a typed dataclass"
        )
    result: dict[str, torch.Tensor] = {}
    for field in fields(predictions):
        tensor = getattr(predictions, field.name)
        if not isinstance(tensor, torch.Tensor):
            continue
        if tensor.ndim < 1 or tensor.shape[0] != len(sample_uids):
            raise ContractValidationError(
                f"Equivalence prediction tensor {field.name!r} lacks the batch axis"
            )
        for sample_index, sample_uid in enumerate(sample_uids):
            logical_id = _equivalence_logical_tensor_id(
                "predictions", field.name, sample_uid=sample_uid
            )
            result[logical_id] = (
                tensor[sample_index].detach().to(device="cpu").contiguous().clone()
            )
    if not result:
        raise ContractValidationError(
            "Equivalence prediction surface has no tensors"
        )
    return result


def _equivalence_prediction_identity(
    predictions: object,
    sample_uids: Sequence[str],
) -> list[Mapping[str, object]]:
    """Bind non-tensor output identity and classify the nested input query."""

    required = (
        "interface_version",
        "sequence_uids",
        "ledger_frame_ids",
        "slot_uid_table",
        "hypothesis_uid_table",
        "forecast_query",
    )
    if not is_dataclass(predictions) or any(
        not hasattr(predictions, name) for name in required
    ):
        raise ContractValidationError(
            "Equivalence prediction identity surface is incomplete"
        )
    batch_size = len(sample_uids)
    sequence_uids = tuple(predictions.sequence_uids)
    ledger_frame_ids = tuple(predictions.ledger_frame_ids)
    slot_uid_table = tuple(predictions.slot_uid_table)
    hypothesis_uid_table = tuple(predictions.hypothesis_uid_table)
    if any(
        len(value) != batch_size
        for value in (
            sequence_uids,
            ledger_frame_ids,
            slot_uid_table,
            hypothesis_uid_table,
        )
    ):
        raise ContractValidationError(
            "Equivalence prediction identity lacks the batch axis"
        )
    query = predictions.forecast_query
    if not is_dataclass(query) or any(
        not isinstance(getattr(query, name, None), torch.Tensor)
        for name in ("horizon_values", "horizon_valid", "time_basis")
    ):
        raise ContractValidationError(
            "Equivalence forecast-query identity is malformed"
        )
    query_tensors = {
        name: getattr(query, name).detach().to(device="cpu").contiguous()
        for name in ("horizon_values", "horizon_valid", "time_basis")
    }
    if any(tensor.ndim < 1 or tensor.shape[0] != batch_size for tensor in query_tensors.values()):
        raise ContractValidationError(
            "Equivalence forecast-query identity lacks the batch axis"
        )
    rows: list[Mapping[str, object]] = []
    for sample_index, sample_uid in enumerate(sample_uids):
        query_row: dict[str, Mapping[str, object]] = {}
        for name, tensor in query_tensors.items():
            value = tensor[sample_index].contiguous()
            dtype = _EQUIVALENCE_DTYPES.get(value.dtype)
            if dtype is None:
                raise ContractValidationError(
                    "Equivalence forecast-query dtype is unsupported"
                )
            query_row[name] = {
                "dtype": dtype[0],
                "shape": list(value.shape),
                "element_count": value.numel(),
                "canonical_values": _equivalence_portable_value(
                    value.tolist()
                ),
                "raw_sha256": _tensor_raw_sha256(value),
                "raw_sha256_scheme": (
                    EQUIVALENCE_ORACLE_MEMBER_RAW_SHA256_SCHEME
                ),
            }
        rows.append(
            {
                "sample_uid": sample_uid,
                "output_interface_version": predictions.interface_version,
                "output_sequence_uid": sequence_uids[sample_index],
                "ledger_frame_id": ledger_frame_ids[sample_index],
                "slot_uid_table": list(slot_uid_table[sample_index]),
                "hypothesis_uid_table": [
                    list(value) for value in hypothesis_uid_table[sample_index]
                ],
                "forecast_query_classification": (
                    "invariant_input_query_not_prediction_surface_v1"
                ),
                "forecast_query_tensors": query_row,
            }
        )
    return sorted(rows, key=lambda row: str(row["sample_uid"]))


def _equivalence_portable_value(value: object) -> object:
    if isinstance(value, torch.Tensor):
        raise ContractValidationError(
            "Optimizer tensor escaped the equivalence tensor surface"
        )
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float) and not math.isfinite(value):
            raise ContractValidationError(
                "Optimizer structure contains a non-finite scalar"
            )
        return value
    if isinstance(value, (tuple, list)):
        return [_equivalence_portable_value(item) for item in value]
    if isinstance(value, Mapping):
        return {
            str(key): _equivalence_portable_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    raise ContractValidationError(
        "Optimizer structure contains an unsupported equivalence value"
    )


def _equivalence_portable_scalar_count(value: object) -> int:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return 1
    if isinstance(value, list):
        return sum(_equivalence_portable_scalar_count(item) for item in value)
    raise ContractValidationError(
        "Equivalence canonical tensor values are malformed"
    )


def _validate_equivalence_optimizer_structure(
    value: object,
    *,
    trainable_names: set[str],
    optimizer_logical_ids: set[str],
) -> None:
    if not isinstance(value, Mapping) or set(value) != {
        "parameter_groups",
        "non_tensor_state",
        "state_dict_parameter_id_by_name",
        "state_dict_param_groups",
        "state_dict_structure",
    }:
        raise ContractValidationError(
            "Equivalence optimizer structure fields are not exact"
        )
    groups = value["parameter_groups"]
    non_tensor = value["non_tensor_state"]
    state_ids = value["state_dict_parameter_id_by_name"]
    packed_groups = value["state_dict_param_groups"]
    state_structure = value["state_dict_structure"]
    if (
        not isinstance(groups, list)
        or not isinstance(non_tensor, Mapping)
        or not isinstance(state_ids, Mapping)
        or not isinstance(packed_groups, list)
        or not isinstance(state_structure, Mapping)
        or len(groups) != len(packed_groups)
    ):
        raise ContractValidationError(
            "Equivalence optimizer packed structure is malformed"
        )
    names_seen: list[str] = []
    for group_index, (group, packed_group) in enumerate(
        zip(groups, packed_groups, strict=True)
    ):
        if (
            not isinstance(group, Mapping)
            or set(group) != {"group_index", "parameter_names", "options"}
            or group.get("group_index") != group_index
            or not isinstance(group.get("parameter_names"), list)
            or not isinstance(group.get("options"), Mapping)
            or not isinstance(packed_group, Mapping)
            or not isinstance(packed_group.get("params"), list)
        ):
            raise ContractValidationError(
                "Equivalence optimizer parameter group is malformed"
            )
        names = group["parameter_names"]
        packed_ids = packed_group["params"]
        packed_options = {
            str(key): _equivalence_portable_value(item)
            for key, item in sorted(packed_group.items())
            if key != "params"
        }
        if (
            len(names) != len(packed_ids)
            or packed_options != group["options"]
            or any(
                not isinstance(name, str)
                or not name
                or name in names_seen
                or isinstance(state_id, bool)
                or not isinstance(state_id, int)
                or state_id < 0
                or state_ids.get(name) != state_id
                for name, state_id in zip(names, packed_ids, strict=True)
            )
        ):
            raise ContractValidationError(
                "Equivalence optimizer packed parameter group differs"
            )
        names_seen.extend(names)
    if (
        set(names_seen) != trainable_names
        or set(non_tensor) != trainable_names
        or set(state_ids) != trainable_names
        or len(set(state_ids.values())) != len(state_ids)
        or any(
            not isinstance(row, Mapping)
            or _equivalence_portable_value(row) != row
            for row in non_tensor.values()
        )
    ):
        raise ContractValidationError(
            "Equivalence optimizer trainable/state identity differs"
        )
    tensor_state_by_name: dict[str, dict[str, Mapping[str, str]]] = defaultdict(dict)
    for logical_id in optimizer_logical_ids:
        try:
            identity = json.loads(logical_id)
        except json.JSONDecodeError as error:
            raise ContractValidationError(
                "Equivalence optimizer state logical identity is malformed"
            ) from error
        tensor_name = identity.get("tensor_name") if isinstance(identity, Mapping) else None
        if (
            not isinstance(identity, Mapping)
            or set(identity) != {"surface", "sample_uid", "tensor_name"}
            or identity.get("surface") != "optimizer"
            or identity.get("sample_uid") is not None
            or not isinstance(tensor_name, str)
            or ":" not in tensor_name
            or logical_id
            != _equivalence_logical_tensor_id("optimizer", tensor_name)
        ):
            raise ContractValidationError(
                "Equivalence optimizer state logical identity is malformed"
            )
        name, state_name = tensor_name.rsplit(":", 1)
        if (
            name not in trainable_names
            or not state_name
            or state_name in tensor_state_by_name[name]
        ):
            raise ContractValidationError(
                "Equivalence optimizer tensor-state identity is ambiguous"
            )
        tensor_state_by_name[name][state_name] = {
            "optimizer_member_logical_id": logical_id
        }
    expected_state: dict[str, object] = {}
    for name, state_id in state_ids.items():
        scalar_state = non_tensor[name]
        tensor_state = tensor_state_by_name.get(str(name), {})
        if set(scalar_state) & set(tensor_state):
            raise ContractValidationError(
                "Equivalence optimizer tensor/scalar state overlaps"
            )
        row = {**dict(scalar_state), **tensor_state}
        if row:
            expected_state[str(state_id)] = row
    expected_structure = {
        "param_groups": packed_groups,
        "state": expected_state,
    }
    if state_structure != expected_structure:
        raise ContractValidationError(
            "Equivalence optimizer exact state-dict structure differs"
        )


def _equivalence_full_optimizer_digest_from_structure(
    structure: Mapping[str, object],
    tensors: Mapping[str, torch.Tensor],
) -> Mapping[str, object]:
    tensor_count = 0
    tensor_bytes = 0
    used_logical_ids: set[str] = set()

    def visit(item: object, path: str) -> object:
        nonlocal tensor_count, tensor_bytes
        if isinstance(item, Mapping) and set(item) == {
            "optimizer_member_logical_id"
        }:
            logical_id = item["optimizer_member_logical_id"]
            if (
                not isinstance(logical_id, str)
                or logical_id in used_logical_ids
                or logical_id not in tensors
            ):
                raise ContractValidationError(
                    "Equivalence optimizer structure member reference is invalid"
                )
            tensor = tensors[logical_id].detach().contiguous().cpu()
            raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
            used_logical_ids.add(logical_id)
            tensor_count += 1
            tensor_bytes += len(raw)
            return {
                "path": path,
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
                "raw_tensor_sha256": hashlib.sha256(raw).hexdigest(),
                "size_bytes": len(raw),
            }
        if isinstance(item, Mapping):
            return {
                str(key): visit(nested, f"{path}.{key}")
                for key, nested in sorted(item.items(), key=lambda pair: str(pair[0]))
            }
        if isinstance(item, list):
            return [
                visit(nested, f"{path}.{index}")
                for index, nested in enumerate(item)
            ]
        if isinstance(item, (str, int, float, bool)) or item is None:
            return item
        raise ContractValidationError(
            "Equivalence optimizer exact structure is not portable"
        )

    resolved = visit(structure, "optimizer_state")
    expected_logical_ids = {
        logical_id
        for logical_id in tensors
        if json.loads(logical_id).get("surface") == "optimizer"
    }
    if used_logical_ids != expected_logical_ids:
        raise ContractValidationError(
            "Equivalence optimizer structure does not cover every tensor member"
        )
    return {
        "scheme": "canonical_structure_with_every_tensor_full_raw_bytes_sha256_v1",
        "state_kind": "optimizer_state",
        "canonical_sha256": canonical_sha256(resolved),
        "tensor_count": tensor_count,
        "tensor_bytes": tensor_bytes,
        "full_tensor_scan_performed": True,
        "frozen_siglip_parameter_bytes_included": False,
    }


def _equivalence_tensor_bundle(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    prediction_tensors: Mapping[str, torch.Tensor],
    prediction_identity_by_sample: Sequence[Mapping[str, object]],
    global_sample_uids: Sequence[str],
) -> tuple[dict[str, torch.Tensor], Mapping[str, object]]:
    tensors: dict[str, torch.Tensor] = {
        key: value.detach().to(device="cpu").contiguous().clone()
        for key, value in prediction_tensors.items()
    }
    global_uids = tuple(global_sample_uids)
    if (
        not global_uids
        or tuple(sorted(global_uids)) != global_uids
        or len(set(global_uids)) != len(global_uids)
    ):
        raise ContractValidationError(
            "Equivalence bundle global sample identities are not sorted and unique"
        )
    for logical_id in tensors:
        try:
            identity = json.loads(logical_id)
        except json.JSONDecodeError as error:
            raise ContractValidationError(
                "Equivalence prediction logical identity is malformed"
            ) from error
        if (
            not isinstance(identity, Mapping)
            or set(identity) != {"surface", "sample_uid", "tensor_name"}
            or identity["surface"] != "predictions"
            or identity["sample_uid"] not in global_uids
            or not isinstance(identity["tensor_name"], str)
            or not identity["tensor_name"]
        ):
            raise ContractValidationError(
                "Equivalence prediction logical identity is outside the global batch"
            )
    local_identity_rows = [dict(row) for row in prediction_identity_by_sample]
    local_identity_uids = [row.get("sample_uid") for row in local_identity_rows]
    if (
        not local_identity_rows
        or any(uid not in global_uids for uid in local_identity_uids)
        or len(set(local_identity_uids)) != len(local_identity_uids)
        or local_identity_uids != sorted(local_identity_uids)
        or set(local_identity_uids)
        != {
            json.loads(logical_id)["sample_uid"]
            for logical_id in tensors
            if json.loads(logical_id)["surface"] == "predictions"
        }
    ):
        raise ContractValidationError(
            "Equivalence prediction identity rows do not cover local predictions"
        )
    trainable = tuple(
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    )
    if not trainable:
        raise ContractValidationError("Equivalence oracle has no trainable parameters")
    gradient_presence: dict[str, bool] = {}
    for name, parameter in trainable:
        parameter_id = _equivalence_logical_tensor_id("parameters", name)
        if parameter_id in tensors:
            raise ContractValidationError("Equivalence tensor identity is duplicated")
        tensors[parameter_id] = (
            parameter.detach().to(device="cpu").contiguous().clone()
        )
        gradient_presence[name] = parameter.grad is not None
        if parameter.grad is not None:
            gradient_id = _equivalence_logical_tensor_id("gradients", name)
            if gradient_id in tensors:
                raise ContractValidationError("Equivalence tensor identity is duplicated")
            tensors[gradient_id] = (
                parameter.grad.detach().to(device="cpu").contiguous().clone()
            )

    parameter_name_by_identity = {
        id(parameter): name for name, parameter in model.named_parameters()
    }
    trainable_names = {name for name, _parameter in trainable}
    optimizer_parameter_identities: list[int] = []
    optimizer_groups: list[Mapping[str, object]] = []
    optimizer_non_tensor_state: dict[str, Mapping[str, object]] = {}
    for group_index, group in enumerate(optimizer.param_groups):
        parameters = group.get("params")
        if not isinstance(parameters, list):
            raise ContractValidationError(
                "Optimizer parameter group is malformed for equivalence"
            )
        names: list[str] = []
        for parameter in parameters:
            optimizer_parameter_identities.append(id(parameter))
            name = parameter_name_by_identity.get(id(parameter))
            if name is None:
                raise ContractValidationError(
                    "Optimizer references a parameter outside the named model"
                )
            names.append(name)
            state = optimizer.state.get(parameter, {})
            if not isinstance(state, Mapping):
                raise ContractValidationError(
                    "Optimizer parameter state is malformed for equivalence"
                )
            non_tensor: dict[str, object] = {}
            for state_name, state_value in sorted(
                state.items(), key=lambda pair: str(pair[0])
            ):
                if isinstance(state_value, torch.Tensor):
                    logical_id = _equivalence_logical_tensor_id(
                        "optimizer", f"{name}:{state_name}"
                    )
                    if logical_id in tensors:
                        raise ContractValidationError(
                            "Equivalence optimizer tensor identity is duplicated"
                        )
                    tensors[logical_id] = (
                        state_value.detach()
                        .to(device="cpu")
                        .contiguous()
                        .clone()
                    )
                else:
                    non_tensor[str(state_name)] = _equivalence_portable_value(
                        state_value
                    )
            optimizer_non_tensor_state[name] = non_tensor
        optimizer_groups.append(
            {
                "group_index": group_index,
                "parameter_names": names,
                "options": {
                    str(key): _equivalence_portable_value(value)
                    for key, value in sorted(group.items())
                    if key != "params"
                },
            }
        )
    optimizer_parameter_names = [
        parameter_name_by_identity[identity]
        for identity in optimizer_parameter_identities
    ]
    if (
        len(optimizer_parameter_identities)
        != len(set(optimizer_parameter_identities))
        or set(optimizer_parameter_names) != trainable_names
        or any(
            id(parameter) not in set(optimizer_parameter_identities)
            for parameter in optimizer.state
        )
    ):
        raise ContractValidationError(
            "Equivalence optimizer groups must cover every trainable parameter "
            "exactly once and no other parameter"
        )
    packed_optimizer = optimizer.state_dict()
    packed_groups = packed_optimizer.get("param_groups")
    packed_state = packed_optimizer.get("state")
    if (
        not isinstance(packed_groups, list)
        or len(packed_groups) != len(optimizer_groups)
        or not isinstance(packed_state, Mapping)
    ):
        raise ContractValidationError(
            "Equivalence optimizer packed state is malformed"
        )
    state_dict_parameter_id_by_name: dict[str, int] = {}
    portable_packed_groups: list[object] = []
    for named_group, packed_group in zip(
        optimizer_groups, packed_groups, strict=True
    ):
        names = named_group["parameter_names"]
        packed_ids = (
            packed_group.get("params")
            if isinstance(packed_group, Mapping)
            else None
        )
        packed_options = (
            {
                str(key): _equivalence_portable_value(value)
                for key, value in sorted(packed_group.items())
                if key != "params"
            }
            if isinstance(packed_group, Mapping)
            else None
        )
        if (
            not isinstance(names, list)
            or not isinstance(packed_ids, list)
            or len(names) != len(packed_ids)
            or packed_options != named_group["options"]
            or any(
                not isinstance(name, str)
                or not name
                or isinstance(state_id, bool)
                or not isinstance(state_id, int)
                or state_id < 0
                or name in state_dict_parameter_id_by_name
                or state_id in state_dict_parameter_id_by_name.values()
                for name, state_id in zip(names, packed_ids, strict=True)
            )
        ):
            raise ContractValidationError(
                "Equivalence optimizer packed parameter identity differs"
            )
        state_dict_parameter_id_by_name.update(
            zip(names, packed_ids, strict=True)
        )
        portable_packed_groups.append(
            _equivalence_portable_value(packed_group)
        )
    if (
        set(state_dict_parameter_id_by_name) != trainable_names
        or any(
            isinstance(state_id, bool)
            or not isinstance(state_id, int)
            or state_id not in state_dict_parameter_id_by_name.values()
            for state_id in packed_state
        )
    ):
        raise ContractValidationError(
            "Equivalence optimizer packed state IDs differ from trainables"
        )
    name_by_state_dict_parameter_id = {
        state_id: name
        for name, state_id in state_dict_parameter_id_by_name.items()
    }
    state_dict_state_structure: dict[str, object] = {}
    for state_id, state_row in sorted(
        packed_state.items(), key=lambda pair: str(pair[0])
    ):
        if (
            isinstance(state_id, bool)
            or not isinstance(state_id, int)
            or state_id not in name_by_state_dict_parameter_id
            or not isinstance(state_row, Mapping)
        ):
            raise ContractValidationError(
                "Equivalence optimizer packed state row is malformed"
            )
        parameter_name = name_by_state_dict_parameter_id[state_id]
        portable_state_row: dict[str, object] = {}
        for state_name, state_value in sorted(
            state_row.items(), key=lambda pair: str(pair[0])
        ):
            state_name_text = str(state_name)
            if isinstance(state_value, torch.Tensor):
                logical_id = _equivalence_logical_tensor_id(
                    "optimizer", f"{parameter_name}:{state_name_text}"
                )
                if logical_id not in tensors:
                    raise ContractValidationError(
                        "Equivalence optimizer packed tensor lacks a raw member"
                    )
                portable_state_row[state_name_text] = {
                    "optimizer_member_logical_id": logical_id
                }
            else:
                portable_state_row[state_name_text] = (
                    _equivalence_portable_value(state_value)
                )
        if not portable_state_row:
            raise ContractValidationError(
                "Equivalence optimizer packed state row is unexpectedly empty"
            )
        state_dict_state_structure[str(state_id)] = portable_state_row
    state_dict_structure = {
        "param_groups": portable_packed_groups,
        "state": state_dict_state_structure,
    }
    structure_digest = _equivalence_full_optimizer_digest_from_structure(
        state_dict_structure, tensors
    )
    direct_digest = _full_tensor_state_digest(
        packed_optimizer, state_kind="optimizer_state"
    )
    if structure_digest != direct_digest:
        raise ContractValidationError(
            "Equivalence optimizer exact structure does not reproduce its state dict"
        )

    metadata = {
        "format_id": EQUIVALENCE_ORACLE_FORMAT_ID,
        "policy_id": EQUIVALENCE_ORACLE_POLICY_ID,
        "index_version": EQUIVALENCE_ORACLE_INDEX_VERSION,
        "loader_policy_id": EQUIVALENCE_ORACLE_LOADER_POLICY_ID,
        "raw_tensor_encoding_scheme": (
            EQUIVALENCE_ORACLE_RAW_TENSOR_ENCODING_SCHEME
        ),
        "global_sample_uids": list(global_uids),
        "prediction_identity_by_sample": local_identity_rows,
        "forecast_query_classification": (
            "invariant_input_query_not_prediction_surface_v1"
        ),
        "prediction_capture_phase": (
            "post_optimizer_step_no_grad_eval_with_rng_and_buffers_restored_v1"
        ),
        "gradient_presence": dict(sorted(gradient_presence.items())),
        "absent_gradient_parameter_names": sorted(
            name for name, present in gradient_presence.items() if not present
        ),
        "optimizer_structure": {
            "parameter_groups": optimizer_groups,
            "non_tensor_state": dict(sorted(optimizer_non_tensor_state.items())),
            "state_dict_parameter_id_by_name": dict(
                sorted(state_dict_parameter_id_by_name.items())
            ),
            "state_dict_param_groups": portable_packed_groups,
            "state_dict_structure": state_dict_structure,
        },
        "frozen_siglip2_excluded": True,
        "siglip2_identity": {
            "model_id": SIGLIP2_MODEL_ID,
            "revision": SIGLIP2_REVISION,
            "weight_sha256": SIGLIP2_WEIGHT_SHA256,
            "weight_size_bytes": SIGLIP2_WEIGHT_SIZE_BYTES,
        },
    }
    _validate_equivalence_optimizer_structure(
        metadata["optimizer_structure"],
        trainable_names=trainable_names,
        optimizer_logical_ids={
            logical_id
            for logical_id in tensors
            if json.loads(logical_id).get("surface") == "optimizer"
        },
    )
    return dict(sorted(tensors.items())), metadata


_EQUIVALENCE_DTYPES: Mapping[torch.dtype, tuple[str, int]] = {
    torch.bool: ("bool", 1),
    torch.uint8: ("uint8", 1),
    torch.int8: ("int8", 1),
    torch.int16: ("int16", 2),
    torch.int32: ("int32", 4),
    torch.int64: ("int64", 8),
    torch.float16: ("float16", 2),
    torch.bfloat16: ("bfloat16", 2),
    torch.float32: ("float32", 4),
    torch.float64: ("float64", 8),
}
_EQUIVALENCE_DTYPE_BY_NAME: Mapping[str, tuple[torch.dtype, int]] = {
    name: (dtype, width) for dtype, (name, width) in _EQUIVALENCE_DTYPES.items()
}


def _equivalence_member_path(
    index_path: Path, logical_id: str, *, source_rank: int, global_step: int
) -> Path:
    digest = hashlib.sha256(logical_id.encode("utf-8")).hexdigest()[:32]
    return (
        Path(f"{index_path}.members")
        / f"rank-{source_rank:05d}"
        / f"step-{global_step:05d}-tensor-{digest}.bin"
    )


def _repository_relative_artifact_path(path: Path, *, label: str) -> str:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError as error:
        raise ContractValidationError(f"{label} must remain inside the repository") from error
    if any(part in {"", ".", ".."} for part in relative.split("/")):
        raise ContractValidationError(f"{label} repository-relative path is malformed")
    return relative


def _tensor_raw_sha256(tensor: torch.Tensor) -> str:
    contiguous = tensor.detach().to(device="cpu").contiguous()
    raw = memoryview(contiguous.reshape(-1).view(torch.uint8).numpy()).cast("B")
    digest = hashlib.sha256()
    for start in range(0, len(raw), 16 * 1024 * 1024):
        digest.update(raw[start : start + 16 * 1024 * 1024])
    return digest.hexdigest()


def _write_immutable_raw_tensor(path: Path, tensor: torch.Tensor) -> None:
    if sys.byteorder != "little":
        raise ContractValidationError(
            "Equivalence raw tensor encoding requires a little-endian host"
        )
    if path.exists():
        raise ContractValidationError("Equivalence tensor member is immutable")
    path.parent.mkdir(parents=True, exist_ok=True)
    contiguous = tensor.detach().to(device="cpu").contiguous()
    raw = memoryview(contiguous.reshape(-1).view(torch.uint8).numpy()).cast("B")
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            dir=path.parent,
            prefix=".tensor-member.",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            for start in range(0, len(raw), 16 * 1024 * 1024):
                stream.write(raw[start : start + 16 * 1024 * 1024])
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            raise ContractValidationError(
                "Equivalence tensor member is immutable"
            ) from error
        temporary.unlink()
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _equivalence_member_row(
    index_path: Path,
    logical_id: str,
    tensor: torch.Tensor,
    *,
    source_rank: int,
    global_step: int,
) -> Mapping[str, object]:
    try:
        identity = json.loads(logical_id)
    except json.JSONDecodeError as error:
        raise ContractValidationError(
            "Equivalence tensor logical identity is malformed"
        ) from error
    if (
        not isinstance(identity, Mapping)
        or set(identity) != {"surface", "sample_uid", "tensor_name"}
        or identity["surface"]
        not in {"predictions", "gradients", "parameters", "optimizer"}
        or not isinstance(identity["tensor_name"], str)
        or not identity["tensor_name"]
        or (
            identity["surface"] == "predictions"
            and not isinstance(identity["sample_uid"], str)
        )
        or (
            identity["surface"] != "predictions"
            and identity["sample_uid"] is not None
        )
        or logical_id
        != _equivalence_logical_tensor_id(
            str(identity["surface"]),
            str(identity["tensor_name"]),
            sample_uid=identity["sample_uid"],
        )
    ):
        raise ContractValidationError(
            "Equivalence tensor logical identity is not canonical"
        )
    dtype = _EQUIVALENCE_DTYPES.get(tensor.dtype)
    if dtype is None:
        raise ContractValidationError(
            f"Equivalence tensor dtype is unsupported: {tensor.dtype}"
        )
    path = _equivalence_member_path(
        index_path,
        logical_id,
        source_rank=source_rank,
        global_step=global_step,
    )
    return {
        "logical_id": logical_id,
        "source_rank": source_rank,
        "global_step": global_step,
        "surface": identity["surface"],
        "sample_uid": identity["sample_uid"],
        "tensor_name": identity["tensor_name"],
        "dtype": dtype[0],
        "shape": list(tensor.shape),
        "element_count": tensor.numel(),
        "repository_relative_path": _repository_relative_artifact_path(
            path, label="Equivalence tensor member"
        ),
        "size_bytes": tensor.numel() * dtype[1],
        "raw_sha256": _tensor_raw_sha256(tensor),
        "raw_sha256_scheme": EQUIVALENCE_ORACLE_MEMBER_RAW_SHA256_SCHEME,
    }


def _equivalence_surface_counts(
    members: Sequence[Mapping[str, object]],
) -> Mapping[str, Mapping[str, int]]:
    return {
        surface: {
            "tensor_count": sum(row.get("surface") == surface for row in members),
            "element_count": sum(
                int(row["element_count"])
                for row in members
                if row.get("surface") == surface
            ),
        }
        for surface in ("predictions", "gradients", "parameters", "optimizer")
    }


def _equivalence_rank_gather_payload(
    local_rows: Mapping[str, Mapping[str, object]],
    *,
    prediction_identity_by_sample: object,
    rank: int,
    world_size: int,
) -> Mapping[str, object]:
    """Bound the collective to rank-owned prediction metadata only.

    Shared gradient, parameter, and optimizer member metadata is already
    protected by the exact rank-consensus digest before this payload is built.
    Sending another complete copy from every rank needlessly exceeds the
    general one-MiB diagnostic collective bound for the production model.
    """

    prediction_members = sorted(
        (
            dict(row)
            for row in local_rows.values()
            if row.get("surface") == "predictions"
        ),
        key=lambda row: str(row["logical_id"]),
    )
    if any(row.get("source_rank") != rank for row in prediction_members):
        raise ContractValidationError(
            "Equivalence prediction member source rank differs from its owner"
        )
    return {
        "rank": rank,
        "world_size": world_size,
        "prediction_members": prediction_members,
        "prediction_identity_by_sample": prediction_identity_by_sample,
    }


def _equivalence_shared_rows_for_world(
    index_path: Path,
    local_rows: Mapping[str, Mapping[str, object]],
    *,
    world_size: int,
) -> list[Mapping[str, object]]:
    """Expand one consensus-bound shared inventory to deterministic rank paths."""

    shared: list[Mapping[str, object]] = []
    for logical_id, row in sorted(local_rows.items()):
        if row.get("surface") == "predictions":
            continue
        global_step = row.get("global_step")
        if isinstance(global_step, bool) or not isinstance(global_step, int):
            raise ContractValidationError(
                "Equivalence shared member global step is malformed"
            )
        for source_rank in range(world_size):
            member = dict(row)
            member["source_rank"] = source_rank
            member["repository_relative_path"] = _repository_relative_artifact_path(
                _equivalence_member_path(
                    index_path,
                    logical_id,
                    source_rank=source_rank,
                    global_step=global_step,
                ),
                label="Equivalence tensor member",
            )
            shared.append(member)
    return shared


def _equivalence_bundle_binding(
    path: Path, index: Mapping[str, object]
) -> Mapping[str, object]:
    members = index.get("members")
    if not isinstance(members, list):
        raise ContractValidationError("Equivalence bundle index lacks members")
    return {
        "format_id": EQUIVALENCE_ORACLE_FORMAT_ID,
        "policy_id": EQUIVALENCE_ORACLE_POLICY_ID,
        "run_id": index["run_id"],
        "scaling_study_id": index["scaling_study_id"],
        "bundle_role": index["bundle_role"],
        "producer_identity": dict(index["producer_identity"]),
        "artifact_contract": dict(index["artifact_contract"]),
        "producer_tool_repository_relative_path": (
            "tools/validate_m2e_distributed_training.py"
        ),
        "world_size": index["world_size"],
        "optimizer_steps": index["optimizer_steps"],
        "captured_global_steps": list(index["captured_global_steps"]),
        "repository_relative_index_path": _repository_relative_artifact_path(
            path, label="Equivalence bundle index"
        ),
        "index_size_bytes": path.stat().st_size,
        "index_raw_sha256": _sha256(path),
        "index_raw_sha256_scheme": EQUIVALENCE_ORACLE_INDEX_RAW_SHA256_SCHEME,
        "index_canonical_sha256": canonical_sha256(index),
        "index_canonical_sha256_scheme": "canonical_json_compact_utf8_v1",
        "member_count": len(members),
        "member_element_count": sum(
            int(row["element_count"])
            for row in members
            if isinstance(row, Mapping)
        ),
        "member_total_size_bytes": sum(
            int(row["size_bytes"])
            for row in members
            if isinstance(row, Mapping)
        ),
        "member_inventory_canonical_sha256": canonical_sha256(members),
        "member_inventory_canonical_sha256_scheme": (
            "canonical_json_compact_utf8_v1"
        ),
        "surface_counts": dict(index["surface_counts"]),
        "loader_policy_id": EQUIVALENCE_ORACLE_LOADER_POLICY_ID,
        "raw_tensor_encoding_scheme": (
            EQUIVALENCE_ORACLE_RAW_TENSOR_ENCODING_SCHEME
        ),
        "frozen_siglip2_excluded": True,
        "siglip2_identity": dict(index["siglip2_identity"]),
    }


def _validate_equivalence_bundle_index(
    path: Path,
    index: Mapping[str, object],
) -> None:
    expected_index_fields = {
        "format_id",
        "policy_id",
        "run_id",
        "scaling_study_id",
        "bundle_role",
        "producer_identity",
        "artifact_contract",
        "producer_tool_repository_relative_path",
        "index_version",
        "loader_policy_id",
        "raw_tensor_encoding_scheme",
        "world_size",
        "optimizer_steps",
        "captured_global_steps",
        "global_sample_uids",
        "prediction_identity_by_sample",
        "forecast_query_classification",
        "prediction_capture_phase",
        "members",
        "surface_counts",
        "gradient_presence",
        "absent_gradient_parameter_names",
        "optimizer_structure",
        "frozen_siglip2_excluded",
        "siglip2_identity",
        "member_inventory_canonical_sha256",
        "member_inventory_canonical_sha256_scheme",
    }
    if (
        set(index) != expected_index_fields
        or index.get("format_id") != EQUIVALENCE_ORACLE_FORMAT_ID
        or index.get("policy_id") != EQUIVALENCE_ORACLE_POLICY_ID
        or not isinstance(index.get("run_id"), str)
        or not index.get("run_id")
        or not isinstance(index.get("scaling_study_id"), str)
        or not index.get("scaling_study_id")
        or index.get("bundle_role") not in {"w1_reference", "w2_observed"}
        or not isinstance(index.get("producer_identity"), Mapping)
        or set(index["producer_identity"])
        != {"repository_identity", "git_commit_sha", "git_dirty"}
        or index["producer_identity"].get("repository_identity") != "GeoProof-V2X"
        or not isinstance(index["producer_identity"].get("git_commit_sha"), str)
        or len(str(index["producer_identity"]["git_commit_sha"])) != 40
        or any(
            character not in "0123456789abcdef"
            for character in str(index["producer_identity"]["git_commit_sha"])
        )
        or index["producer_identity"].get("git_dirty") is not False
        or not isinstance(index.get("artifact_contract"), Mapping)
        or index["artifact_contract"].get("run_id") != index.get("run_id")
        or index["artifact_contract"].get("scaling_study_id")
        != index.get("scaling_study_id")
        or index["artifact_contract"].get("mode")
        != ("reference" if index.get("bundle_role") == "w1_reference" else "equivalence")
        or index["artifact_contract"].get("world_size")
        != (1 if index.get("bundle_role") == "w1_reference" else 2)
        or index.get("producer_tool_repository_relative_path")
        != "tools/validate_m2e_distributed_training.py"
        or index.get("index_version") != EQUIVALENCE_ORACLE_INDEX_VERSION
        or index.get("loader_policy_id") != EQUIVALENCE_ORACLE_LOADER_POLICY_ID
        or index.get("raw_tensor_encoding_scheme")
        != EQUIVALENCE_ORACLE_RAW_TENSOR_ENCODING_SCHEME
        or index.get("optimizer_steps") != 1
        or index.get("captured_global_steps") != [0]
        or index.get("forecast_query_classification")
        != "invariant_input_query_not_prediction_surface_v1"
        or index.get("prediction_capture_phase")
        != "post_optimizer_step_no_grad_eval_with_rng_and_buffers_restored_v1"
        or index.get("frozen_siglip2_excluded") is not True
        or index.get("member_inventory_canonical_sha256_scheme")
        != "canonical_json_compact_utf8_v1"
    ):
        raise ContractValidationError("Equivalence bundle index is malformed")
    global_uids = index.get("global_sample_uids")
    prediction_identity = index.get("prediction_identity_by_sample")
    members = index.get("members")
    gradient_presence = index.get("gradient_presence")
    absent = index.get("absent_gradient_parameter_names")
    optimizer_structure = index.get("optimizer_structure")
    siglip = index.get("siglip2_identity")
    if (
        not isinstance(global_uids, list)
        or not global_uids
        or not all(isinstance(uid, str) and uid for uid in global_uids)
        or global_uids != sorted(global_uids)
        or len(set(global_uids)) != len(global_uids)
        or isinstance(index.get("world_size"), bool)
        or not isinstance(index.get("world_size"), int)
        or int(index["world_size"]) <= 0
        or not isinstance(prediction_identity, list)
        or [row.get("sample_uid") for row in prediction_identity]
        != global_uids
        or not isinstance(members, list)
        or not members
        or not isinstance(gradient_presence, Mapping)
        or not gradient_presence
        or not all(
            isinstance(name, str) and name and isinstance(present, bool)
            for name, present in gradient_presence.items()
        )
        or not isinstance(absent, list)
        or absent
        != sorted(name for name, present in gradient_presence.items() if not present)
        or not isinstance(optimizer_structure, Mapping)
        or siglip
        != {
            "model_id": SIGLIP2_MODEL_ID,
            "revision": SIGLIP2_REVISION,
            "weight_sha256": SIGLIP2_WEIGHT_SHA256,
            "weight_size_bytes": SIGLIP2_WEIGHT_SIZE_BYTES,
        }
    ):
        raise ContractValidationError(
            "Equivalence bundle semantic metadata is malformed"
        )
    _validate_equivalence_optimizer_structure(
        optimizer_structure,
        trainable_names=set(gradient_presence),
        optimizer_logical_ids={
            str(row.get("logical_id"))
            for row in members
            if isinstance(row, Mapping) and row.get("surface") == "optimizer"
        },
    )
    prediction_identity_fields = {
        "sample_uid",
        "output_interface_version",
        "output_sequence_uid",
        "ledger_frame_id",
        "slot_uid_table",
        "hypothesis_uid_table",
        "forecast_query_classification",
        "forecast_query_tensors",
    }
    forecast_tensor_fields = {
        "dtype",
        "shape",
        "element_count",
        "canonical_values",
        "raw_sha256",
        "raw_sha256_scheme",
    }
    for identity in prediction_identity:
        query_rows = (
            identity.get("forecast_query_tensors")
            if isinstance(identity, Mapping)
            else None
        )
        if (
            not isinstance(identity, Mapping)
            or set(identity) != prediction_identity_fields
            or not all(
                isinstance(identity.get(field), str) and identity.get(field)
                for field in (
                    "sample_uid",
                    "output_interface_version",
                    "output_sequence_uid",
                    "ledger_frame_id",
                )
            )
            or not isinstance(identity.get("slot_uid_table"), list)
            or not isinstance(identity.get("hypothesis_uid_table"), list)
            or identity.get("forecast_query_classification")
            != "invariant_input_query_not_prediction_surface_v1"
            or not isinstance(query_rows, Mapping)
            or set(query_rows) != {"horizon_values", "horizon_valid", "time_basis"}
        ):
            raise ContractValidationError(
                "Equivalence non-tensor prediction identity is malformed"
            )
        for query_row in query_rows.values():
            canonical_values = (
                query_row.get("canonical_values")
                if isinstance(query_row, Mapping)
                else None
            )
            portable_values = _equivalence_portable_value(canonical_values)
            if (
                not isinstance(query_row, Mapping)
                or set(query_row) != forecast_tensor_fields
                or query_row.get("dtype") not in _EQUIVALENCE_DTYPE_BY_NAME
                or not isinstance(query_row.get("shape"), list)
                or not all(
                    isinstance(value, int) and value >= 0
                    for value in query_row["shape"]
                )
                or isinstance(query_row.get("element_count"), bool)
                or not isinstance(query_row.get("element_count"), int)
                or int(query_row["element_count"]) < 0
                or math.prod(query_row["shape"])
                != int(query_row["element_count"])
                or portable_values != canonical_values
                or _equivalence_portable_scalar_count(canonical_values)
                != int(query_row["element_count"])
                or not isinstance(query_row.get("raw_sha256"), str)
                or len(str(query_row["raw_sha256"])) != 64
                or query_row.get("raw_sha256_scheme")
                != EQUIVALENCE_ORACLE_MEMBER_RAW_SHA256_SCHEME
            ):
                raise ContractValidationError(
                    "Equivalence forecast-query identity is malformed"
                )
    expected_member_fields = {
        "logical_id",
        "source_rank",
        "global_step",
        "surface",
        "sample_uid",
        "tensor_name",
        "dtype",
        "shape",
        "element_count",
        "repository_relative_path",
        "size_bytes",
        "raw_sha256",
        "raw_sha256_scheme",
    }
    logical_ids: list[str] = []
    paths: list[str] = []
    prediction_names: dict[str, set[str]] = defaultdict(set)
    gradient_names: set[str] = set()
    parameter_names: set[str] = set()
    for row in members:
        if not isinstance(row, Mapping) or set(row) != expected_member_fields:
            raise ContractValidationError("Equivalence tensor member row is malformed")
        logical_id = row.get("logical_id")
        source_rank = row.get("source_rank")
        global_step = row.get("global_step")
        surface = row.get("surface")
        sample_uid = row.get("sample_uid")
        tensor_name = row.get("tensor_name")
        dtype_name = row.get("dtype")
        shape = row.get("shape")
        element_count = row.get("element_count")
        size_bytes = row.get("size_bytes")
        relative = row.get("repository_relative_path")
        if (
            not isinstance(logical_id, str)
            or isinstance(source_rank, bool)
            or not isinstance(source_rank, int)
            or not 0 <= source_rank < int(index["world_size"])
            or global_step != 0
            or surface not in {"predictions", "gradients", "parameters", "optimizer"}
            or not isinstance(tensor_name, str)
            or not tensor_name
            or dtype_name not in _EQUIVALENCE_DTYPE_BY_NAME
            or not isinstance(shape, list)
            or not all(isinstance(value, int) and value >= 0 for value in shape)
            or isinstance(element_count, bool)
            or not isinstance(element_count, int)
            or element_count < 0
            or math.prod(shape) != element_count
            or isinstance(size_bytes, bool)
            or not isinstance(size_bytes, int)
            or size_bytes
            != element_count * _EQUIVALENCE_DTYPE_BY_NAME[str(dtype_name)][1]
            or not isinstance(relative, str)
            or Path(relative).is_absolute()
            or "\\" in relative
            or any(part in {"", ".", ".."} for part in relative.split("/"))
            or row.get("raw_sha256_scheme")
            != EQUIVALENCE_ORACLE_MEMBER_RAW_SHA256_SCHEME
            or not isinstance(row.get("raw_sha256"), str)
            or len(str(row["raw_sha256"])) != 64
            or logical_id
            != _equivalence_logical_tensor_id(
                str(surface), str(tensor_name), sample_uid=sample_uid
            )
        ):
            raise ContractValidationError(
                "Equivalence tensor member metadata is malformed"
            )
        if surface == "predictions":
            if sample_uid not in global_uids:
                raise ContractValidationError(
                    "Equivalence prediction member is outside the global batch"
                )
            prediction_names[str(sample_uid)].add(str(tensor_name))
        elif sample_uid is not None:
            raise ContractValidationError(
                "Shared equivalence tensor member has a sample identity"
            )
        if surface == "gradients":
            gradient_names.add(str(tensor_name))
        if surface == "parameters":
            parameter_names.add(str(tensor_name))
        member_path = (ROOT / str(relative)).resolve()
        try:
            member_path.relative_to(ROOT.resolve())
        except ValueError as error:
            raise ContractValidationError(
                "Equivalence tensor member path escapes the repository"
            ) from error
        if (
            not member_path.is_file()
            or member_path.stat().st_size != size_bytes
            or _sha256(member_path) != row["raw_sha256"]
        ):
            raise ContractValidationError(
                "Equivalence tensor member raw binding differs"
            )
        logical_ids.append(logical_id)
        paths.append(str(relative))
    composite_ids = [
        (int(row["global_step"]), str(row["logical_id"]), int(row["source_rank"]))
        for row in members
    ]
    shared_sources: dict[str, set[int]] = defaultdict(set)
    prediction_sources: dict[str, set[int]] = defaultdict(set)
    for row in members:
        target = (
            prediction_sources
            if row["surface"] == "predictions"
            else shared_sources
        )
        target[str(row["logical_id"])].add(int(row["source_rank"]))
    if (
        composite_ids != sorted(composite_ids)
        or len(set(composite_ids)) != len(composite_ids)
        or len(set(paths)) != len(paths)
        or set(prediction_names) != set(global_uids)
        or len({tuple(sorted(names)) for names in prediction_names.values()}) != 1
        or any(len(sources) != 1 for sources in prediction_sources.values())
        or any(
            sources != set(range(int(index["world_size"])))
            for sources in shared_sources.values()
        )
        or parameter_names != set(gradient_presence)
        or gradient_names
        != {name for name, present in gradient_presence.items() if present}
        or index.get("surface_counts") != _equivalence_surface_counts(members)
        or index.get("member_inventory_canonical_sha256")
        != canonical_sha256(members)
    ):
        raise ContractValidationError(
            "Equivalence bundle tensor inventory is incomplete or noncanonical"
        )
    expected_index_relative = _repository_relative_artifact_path(
        path, label="Equivalence bundle index"
    )
    if any(
        not str(row["repository_relative_path"]).startswith(
            f"{expected_index_relative}.members/"
        )
        for row in members
    ):
        raise ContractValidationError(
            "Equivalence tensor members are outside the bound bundle namespace"
        )


def _load_equivalence_bundle(
    binding: Mapping[str, object],
) -> tuple[Path, Mapping[str, object]]:
    expected_binding_fields = {
        "format_id",
        "policy_id",
        "run_id",
        "scaling_study_id",
        "bundle_role",
        "producer_identity",
        "artifact_contract",
        "producer_tool_repository_relative_path",
        "world_size",
        "optimizer_steps",
        "captured_global_steps",
        "repository_relative_index_path",
        "index_size_bytes",
        "index_raw_sha256",
        "index_raw_sha256_scheme",
        "index_canonical_sha256",
        "index_canonical_sha256_scheme",
        "member_count",
        "member_element_count",
        "member_total_size_bytes",
        "member_inventory_canonical_sha256",
        "member_inventory_canonical_sha256_scheme",
        "surface_counts",
        "loader_policy_id",
        "raw_tensor_encoding_scheme",
        "frozen_siglip2_excluded",
        "siglip2_identity",
    }
    relative = binding.get("repository_relative_index_path")
    if (
        set(binding) != expected_binding_fields
        or not isinstance(relative, str)
        or Path(relative).is_absolute()
        or "\\" in relative
        or any(part in {"", ".", ".."} for part in relative.split("/"))
        or binding.get("format_id") != EQUIVALENCE_ORACLE_FORMAT_ID
        or binding.get("policy_id") != EQUIVALENCE_ORACLE_POLICY_ID
        or not isinstance(binding.get("run_id"), str)
        or not binding.get("run_id")
        or not isinstance(binding.get("scaling_study_id"), str)
        or not binding.get("scaling_study_id")
        or binding.get("bundle_role") not in {"w1_reference", "w2_observed"}
        or not isinstance(binding.get("producer_identity"), Mapping)
        or not isinstance(binding.get("artifact_contract"), Mapping)
        or binding.get("producer_tool_repository_relative_path")
        != "tools/validate_m2e_distributed_training.py"
        or isinstance(binding.get("world_size"), bool)
        or not isinstance(binding.get("world_size"), int)
        or int(binding["world_size"]) <= 0
        or binding.get("optimizer_steps") != 1
        or binding.get("captured_global_steps") != [0]
        or binding.get("index_raw_sha256_scheme")
        != EQUIVALENCE_ORACLE_INDEX_RAW_SHA256_SCHEME
        or binding.get("index_canonical_sha256_scheme")
        != "canonical_json_compact_utf8_v1"
        or binding.get("member_inventory_canonical_sha256_scheme")
        != "canonical_json_compact_utf8_v1"
        or binding.get("loader_policy_id")
        != EQUIVALENCE_ORACLE_LOADER_POLICY_ID
        or binding.get("raw_tensor_encoding_scheme")
        != EQUIVALENCE_ORACLE_RAW_TENSOR_ENCODING_SCHEME
        or binding.get("frozen_siglip2_excluded") is not True
    ):
        raise ContractValidationError("Equivalence bundle binding is malformed")
    path = (ROOT / relative).resolve()
    try:
        path.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ContractValidationError(
            "Equivalence bundle index path escapes the repository"
        ) from error
    if (
        not path.is_file()
        or path.stat().st_size != binding.get("index_size_bytes")
        or _sha256(path) != binding.get("index_raw_sha256")
    ):
        raise ContractValidationError("Equivalence bundle index raw binding differs")
    try:
        index = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ContractValidationError("Equivalence bundle index is unreadable") from error
    if not isinstance(index, Mapping):
        raise ContractValidationError("Equivalence bundle index is not an object")
    _validate_equivalence_bundle_index(path, index)
    expected = _equivalence_bundle_binding(path, index)
    if dict(expected) != dict(binding):
        raise ContractValidationError("Equivalence bundle semantic binding differs")
    return path, index


def _write_equivalence_bundle(
    path: Path,
    *,
    tensors: Mapping[str, torch.Tensor],
    metadata: Mapping[str, object],
    artifact_contract: Mapping[str, object],
    producer_identity: Mapping[str, object],
    bundle_role: str,
    rank: int,
    world_size: int,
    device: torch.device,
) -> Mapping[str, object]:
    if world_size not in {1, 2} or rank not in range(world_size):
        raise ContractValidationError(
            "Equivalence bundle requires contiguous W1/W2 rank identity"
        )
    expected_role = "w1_reference" if world_size == 1 else "w2_observed"
    if (
        bundle_role != expected_role
        or artifact_contract.get("mode")
        != ("reference" if world_size == 1 else "equivalence")
        or artifact_contract.get("world_size") != world_size
        or artifact_contract.get("resume_phase") is not None
    ):
        raise ContractValidationError(
            "Equivalence bundle role and artifact contract differ"
        )
    if path.exists():
        raise ContractValidationError("M2E equivalence bundle index is immutable")
    members_root = Path(f"{path}.members")
    if rank == 0:
        if members_root.exists():
            raise ContractValidationError(
                "M2E equivalence bundle member namespace is immutable"
            )
        members_root.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    local_rows = {
        logical_id: _equivalence_member_row(
            path,
            logical_id,
            tensor,
            source_rank=rank,
            global_step=0,
        )
        for logical_id, tensor in tensors.items()
    }
    shared_inventory_without_rank = [
        {
            key: value
            for key, value in row.items()
            if key not in {"source_rank", "repository_relative_path"}
        }
        for row in local_rows.values()
        if row["surface"] != "predictions"
    ]
    assert_rank_digest_consensus(
        canonical_sha256(
            {
                "shared_inventory_without_rank": shared_inventory_without_rank,
                "gradient_presence": metadata["gradient_presence"],
                "absent_gradient_parameter_names": metadata[
                    "absent_gradient_parameter_names"
                ],
                "optimizer_structure": metadata["optimizer_structure"],
                "siglip2_identity": metadata["siglip2_identity"],
            }
        ),
        label="equivalence_shared_tensor_inventory",
        device=device,
    )
    for logical_id in sorted(local_rows):
        _write_immutable_raw_tensor(
            ROOT / str(local_rows[logical_id]["repository_relative_path"]),
            tensors[logical_id],
        )
    gathered_rank_bundles = all_gather_canonical_json(
        _equivalence_rank_gather_payload(
            local_rows,
            prediction_identity_by_sample=metadata[
                "prediction_identity_by_sample"
            ],
            rank=rank,
            world_size=world_size,
        ),
        device=device,
    )
    dist.barrier()
    if rank == 0:
        if tuple(int(row["rank"]) for row in gathered_rank_bundles) != tuple(
            range(world_size)
        ) or any(int(row["world_size"]) != world_size for row in gathered_rank_bundles):
            raise ContractValidationError(
                "Equivalence bundle member inventory lacks contiguous ranks"
            )
        if any(
            not isinstance(row.get("prediction_members"), list)
            or any(
                not isinstance(member, Mapping)
                or member.get("surface") != "predictions"
                or member.get("source_rank") != row.get("rank")
                for member in row["prediction_members"]
            )
            for row in gathered_rank_bundles
        ):
            raise ContractValidationError(
                "Equivalence rank prediction inventory is malformed"
            )
        members = sorted(
            _equivalence_shared_rows_for_world(
                path,
                local_rows,
                world_size=world_size,
            )
            + [
                member
                for row in gathered_rank_bundles
                for member in row["prediction_members"]
            ],
            key=lambda row: (
                int(row["global_step"]),
                str(row["logical_id"]),
                int(row["source_rank"]),
            ),
        )
        prediction_identity = sorted(
            [
                identity
                for row in gathered_rank_bundles
                for identity in row["prediction_identity_by_sample"]
            ],
            key=lambda row: str(row["sample_uid"]),
        )
        index = {
            **{
                key: value
                for key, value in metadata.items()
                if key != "prediction_identity_by_sample"
            },
            "run_id": artifact_contract["run_id"],
            "scaling_study_id": artifact_contract["scaling_study_id"],
            "bundle_role": bundle_role,
            "producer_identity": dict(producer_identity),
            "artifact_contract": dict(artifact_contract),
            "producer_tool_repository_relative_path": (
                "tools/validate_m2e_distributed_training.py"
            ),
            "world_size": world_size,
            "optimizer_steps": 1,
            "captured_global_steps": [0],
            "prediction_identity_by_sample": prediction_identity,
            "members": members,
            "surface_counts": _equivalence_surface_counts(members),
            "member_inventory_canonical_sha256": canonical_sha256(members),
            "member_inventory_canonical_sha256_scheme": (
                "canonical_json_compact_utf8_v1"
            ),
        }
        _validate_equivalence_bundle_index(path, index)
        _write_artifact(path, index)
    dist.barrier()
    try:
        index = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(
            "Published equivalence bundle index is unreadable"
        ) from error
    if not isinstance(index, Mapping):
        raise ContractValidationError("Published equivalence bundle index is malformed")
    _validate_equivalence_bundle_index(path, index)
    binding = _equivalence_bundle_binding(path, index)
    assert_rank_digest_consensus(
        canonical_sha256(binding), label="equivalence_bundle_binding", device=device
    )
    return binding


def _full_tensor_max_errors(
    expected: torch.Tensor,
    observed: torch.Tensor,
    *,
    chunk_elements: int = 1_048_576,
) -> tuple[float, float, int]:
    if (
        expected.dtype != observed.dtype
        or tuple(expected.shape) != tuple(observed.shape)
        or expected.numel() != observed.numel()
    ):
        raise ContractValidationError("Full equivalence tensor metadata differs")
    expected_flat = expected.detach().to(device="cpu").contiguous().view(-1)
    observed_flat = observed.detach().to(device="cpu").contiguous().view(-1)
    maximum_absolute = 0.0
    maximum_relative = 0.0
    violation_count = 0
    for start in range(0, expected_flat.numel(), chunk_elements):
        left = expected_flat[start : start + chunk_elements]
        right = observed_flat[start : start + chunk_elements]
        if left.is_floating_point():
            left_numeric = left.to(torch.float64)
            right_numeric = right.to(torch.float64)
            if not (
                torch.isfinite(left_numeric).all()
                and torch.isfinite(right_numeric).all()
            ):
                raise ContractValidationError(
                    "Full equivalence tensor contains non-finite values"
                )
            absolute = (left_numeric - right_numeric).abs()
            denominator = torch.maximum(
                torch.maximum(left_numeric.abs(), right_numeric.abs()),
                torch.full_like(
                    left_numeric, EQUIVALENCE_RELATIVE_DENOMINATOR_EPSILON
                ),
            )
            if absolute.numel():
                relative = absolute / denominator
                maximum_absolute = max(
                    maximum_absolute, float(absolute.max().item())
                )
                maximum_relative = max(
                    maximum_relative, float(relative.max().item())
                )
                violation_count += int(
                    (
                        (absolute > EQUIVALENCE_ABSOLUTE_TOLERANCE)
                        & (relative > EQUIVALENCE_RELATIVE_TOLERANCE)
                    )
                    .sum()
                    .item()
                )
        else:
            different = left != right
            count = int(different.sum().item())
            violation_count += count
            if count:
                maximum_absolute = max(maximum_absolute, 1.0)
                maximum_relative = max(maximum_relative, 1.0)
    return maximum_absolute, maximum_relative, violation_count


def _compare_raw_equivalence_members(
    expected: Mapping[str, object],
    observed: Mapping[str, object],
    *,
    chunk_elements: int = 1_048_576,
) -> tuple[float, float, int]:
    for field in ("logical_id", "surface", "sample_uid", "tensor_name", "dtype", "shape", "element_count"):
        if expected.get(field) != observed.get(field):
            raise ContractValidationError(
                f"Full equivalence tensor inventory differs for {field}"
            )
    dtype, width = _EQUIVALENCE_DTYPE_BY_NAME[str(expected["dtype"])]
    expected_path = ROOT / str(expected["repository_relative_path"])
    observed_path = ROOT / str(observed["repository_relative_path"])
    maximum_absolute = 0.0
    maximum_relative = 0.0
    violation_count = 0
    remaining = int(expected["element_count"])
    with expected_path.open("rb") as left_stream, observed_path.open("rb") as right_stream:
        while remaining:
            count = min(remaining, chunk_elements)
            left_raw = left_stream.read(count * width)
            right_raw = right_stream.read(count * width)
            if len(left_raw) != count * width or len(right_raw) != count * width:
                raise ContractValidationError(
                    "Full equivalence tensor member ended before its declared size"
                )
            left = torch.frombuffer(bytearray(left_raw), dtype=dtype)
            right = torch.frombuffer(bytearray(right_raw), dtype=dtype)
            errors = _full_tensor_max_errors(
                left, right, chunk_elements=chunk_elements
            )
            maximum_absolute = max(maximum_absolute, errors[0])
            maximum_relative = max(maximum_relative, errors[1])
            violation_count += errors[2]
            remaining -= count
        if left_stream.read(1) or right_stream.read(1):
            raise ContractValidationError(
                "Full equivalence tensor member exceeds its declared size"
            )
    return maximum_absolute, maximum_relative, violation_count


def _compare_equivalence_oracle(
    *,
    reference_binding: Mapping[str, object],
    observed_binding: Mapping[str, object],
) -> Mapping[str, object]:
    _reference_path, oracle_metadata = _load_equivalence_bundle(reference_binding)
    _observed_path, current_metadata = _load_equivalence_bundle(observed_binding)
    if (
        current_metadata.get("optimizer_structure")
        != oracle_metadata.get("optimizer_structure")
        or current_metadata.get("gradient_presence")
        != oracle_metadata.get("gradient_presence")
        or current_metadata.get("absent_gradient_parameter_names")
        != oracle_metadata.get("absent_gradient_parameter_names")
        or current_metadata.get("global_sample_uids")
        != oracle_metadata.get("global_sample_uids")
        or current_metadata.get("prediction_identity_by_sample")
        != oracle_metadata.get("prediction_identity_by_sample")
        or current_metadata.get("forecast_query_classification")
        != oracle_metadata.get("forecast_query_classification")
        or current_metadata.get("prediction_capture_phase")
        != oracle_metadata.get("prediction_capture_phase")
        or current_metadata.get("siglip2_identity")
        != oracle_metadata.get("siglip2_identity")
        or oracle_metadata.get("bundle_role") != "w1_reference"
        or current_metadata.get("bundle_role") != "w2_observed"
        or current_metadata.get("scaling_study_id")
        != oracle_metadata.get("scaling_study_id")
        or current_metadata.get("producer_identity")
        != oracle_metadata.get("producer_identity")
        or any(
            current_metadata["artifact_contract"].get(field)
            != oracle_metadata["artifact_contract"].get(field)
            for field in (
                "root_family",
                "scaling_semantics",
                "optimizer_steps",
                "device_type",
                "backend",
                "precision",
                "persistence_stream_policy_id",
                "persistence_stream_key_version",
                "persistence_stream_key_scheme",
                "sequence_ownership_policy_id",
                "objective_reduction_policy_id",
            )
        )
        or oracle_metadata.get("world_size") != 1
        or current_metadata.get("world_size") != 2
        or oracle_metadata.get("captured_global_steps") != [0]
        or current_metadata.get("captured_global_steps") != [0]
    ):
        raise ContractValidationError(
            "Full equivalence structure, gradient presence, or sample identity differs"
        )
    oracle_members = list(oracle_metadata["members"])
    current_members = list(current_metadata["members"])
    oracle_by_logical: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    current_by_logical: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in oracle_members:
        oracle_by_logical[str(row["logical_id"])].append(row)
    for row in current_members:
        current_by_logical[str(row["logical_id"])].append(row)
    if set(oracle_by_logical) != set(current_by_logical):
        raise ContractValidationError("Full equivalence logical coverage differs")
    surfaces: dict[str, Mapping[str, object]] = {}
    for surface in ("predictions", "gradients", "parameters", "optimizer"):
        identities = sorted(
            logical_id
            for logical_id, rows in oracle_by_logical.items()
            if rows[0]["surface"] == surface
        )
        maximum_absolute = 0.0
        maximum_relative = 0.0
        violation_count = 0
        reference_tensor_count = 0
        reference_element_count = 0
        observed_tensor_count = 0
        observed_element_count = 0
        comparison_tensor_count = 0
        comparison_element_count = 0
        for logical_id in identities:
            oracle_rows = oracle_by_logical[logical_id]
            current_rows = current_by_logical[logical_id]
            if len(oracle_rows) != 1 or int(oracle_rows[0]["source_rank"]) != 0:
                raise ContractValidationError(
                    "W1 equivalence tensor does not have one rank-0 source"
                )
            oracle_row = oracle_rows[0]
            expected_observed_sources = (
                1 if surface == "predictions" else 2
            )
            if (
                len(current_rows) != expected_observed_sources
                or (
                    surface != "predictions"
                    and {int(row["source_rank"]) for row in current_rows}
                    != {0, 1}
                )
            ):
                raise ContractValidationError(
                    f"W2 equivalence {surface} rank coverage differs"
                )
            if surface != "predictions" and len(
                {str(row["raw_sha256"]) for row in current_rows}
            ) != 1:
                raise ContractValidationError(
                    f"W2 equivalence {surface} tensors lack exact rank consensus"
                )
            reference_tensor_count += 1
            reference_element_count += int(oracle_row["element_count"])
            observed_tensor_count += len(current_rows)
            observed_element_count += sum(
                int(row["element_count"]) for row in current_rows
            )
            for current_row in current_rows:
                errors = _compare_raw_equivalence_members(
                    oracle_row, current_row
                )
                maximum_absolute = max(maximum_absolute, errors[0])
                maximum_relative = max(maximum_relative, errors[1])
                violation_count += errors[2]
                comparison_tensor_count += 1
                comparison_element_count += int(oracle_row["element_count"])
        surfaces[surface] = {
            "reference_tensor_count": reference_tensor_count,
            "reference_element_count": reference_element_count,
            "observed_tensor_count": observed_tensor_count,
            "observed_element_count": observed_element_count,
            "comparison_tensor_count": comparison_tensor_count,
            "comparison_element_count": comparison_element_count,
            "violation_count": violation_count,
            "maximum_absolute_error": maximum_absolute,
            "maximum_relative_error": maximum_relative,
            "passed": violation_count == 0,
        }
        if violation_count:
            raise ContractValidationError(
                f"Full elementwise equivalence failed for {surface}"
            )
    return {
        "policy_id": EQUIVALENCE_ORACLE_POLICY_ID,
        "status": "pass",
        "reference_index_raw_sha256": reference_binding["index_raw_sha256"],
        "observed_index_raw_sha256": observed_binding["index_raw_sha256"],
        "full_tensor_scan_performed": True,
        "logical_tensor_coverage_exact": True,
        "shared_tensor_rank_coverage_exact": True,
        "shared_tensor_rank_consensus": True,
        "prediction_global_sample_coverage_exact": True,
        "prediction_identity_equal": True,
        "prediction_capture_phase": (
            "post_optimizer_step_no_grad_eval_with_rng_and_buffers_restored_v1"
        ),
        "optimizer_structure_equal": True,
        "gradient_presence_equal": True,
        "frozen_siglip2_excluded": True,
        "raw_tensor_encoding_scheme": (
            EQUIVALENCE_ORACLE_RAW_TENSOR_ENCODING_SCHEME
        ),
        "comparison_chunk_element_maximum": 1_048_576,
        "absolute_tolerance": EQUIVALENCE_ABSOLUTE_TOLERANCE,
        "relative_tolerance": EQUIVALENCE_RELATIVE_TOLERANCE,
        "relative_denominator_epsilon": (
            EQUIVALENCE_RELATIVE_DENOMINATOR_EPSILON
        ),
        "relative_denominator_policy": (
            "max_abs_expected_observed_or_epsilon_v1"
        ),
        "element_pass_policy": (
            "absolute_within_tolerance_or_relative_within_tolerance_v1"
        ),
        "surfaces": surfaces,
        "total_comparison_tensor_count": sum(
            int(row["comparison_tensor_count"]) for row in surfaces.values()
        ),
        "total_comparison_element_count": sum(
            int(row["comparison_element_count"]) for row in surfaces.values()
        ),
        "total_violation_count": sum(
            int(row["violation_count"]) for row in surfaces.values()
        ),
    }


def _numeric_tensor_summary(
    named: Iterable[tuple[str, torch.Tensor]], *, values_per_tensor: int = 8
) -> Mapping[str, object]:
    """Bounded prefix/suffix numeric evidence without scanning full tensors."""

    if values_per_tensor <= 0:
        raise ContractValidationError("Numeric tensor sample bound must be positive")
    rows: list[dict[str, object]] = []
    for name, tensor in sorted(named, key=lambda item: item[0]):
        flat = tensor.detach().reshape(-1)
        count = min(values_per_tensor, flat.numel())
        if count == 0:
            sample = flat
        elif flat.numel() <= count:
            sample = flat
        else:
            prefix = count // 2
            suffix = count - prefix
            sample = torch.cat((flat[:prefix], flat[-suffix:]))
        if count == 0:
            indices: list[int] = []
        elif flat.numel() <= count:
            indices = list(range(flat.numel()))
        else:
            prefix = count // 2
            suffix = count - prefix
            indices = list(range(prefix)) + list(
                range(flat.numel() - suffix, flat.numel())
            )
        value = sample.to(dtype=torch.float64, device="cpu")
        rows.append(
            {
                "name": name,
                "element_count": flat.numel(),
                "sampled_element_count": value.numel(),
                "sample_indices": indices,
                "sample_values_fp64": [float(item) for item in value.tolist()],
                "sum": float(value.sum().cpu().item()),
                "squared_l2": float(value.square().sum().cpu().item()),
                "abs_max": float(value.abs().max().cpu().item()) if value.numel() else 0.0,
                "finite": bool(torch.isfinite(value).all().cpu().item()),
            }
        )
    return {
        "scheme": "sorted_tensor_bounded_prefix_suffix_fp64_statistics_v1",
        "values_per_tensor_maximum": values_per_tensor,
        "full_tensor_scan_performed": False,
        "tensors": rows,
    }


def _compact_step_record(item: Mapping[str, object]) -> Mapping[str, object]:
    """Bound one rank's cross-rank step evidence to one collective occurrence.

    Stability retains the complete immutable rank artifact locally.  Only this
    compact per-step projection crosses the process group, preventing the
    100-step gate from accumulating an unbounded JSON payload before gather.
    """

    objective_accounting = item["objective_accounting"]
    if not isinstance(objective_accounting, Mapping):
        raise ContractValidationError("Step objective accounting is not a mapping")
    return {
        "global_step": item["global_step"],
        "timing_interval_role": item["timing_interval_role"],
        "component_id": item["component_id"],
        "root_type": item["root_type"],
        "draw_digest": item["draw_digest"],
        "sample_uids": item["sample_uids"],
        "native_sequence_uids": item["native_sequence_uids"],
        "persistence_stream_keys": item["persistence_stream_keys"],
        "sequence_state_boundaries": item["sequence_state_boundaries"],
        "global_batch_sample_uids": item["global_batch_sample_uids"],
        "nominal_global_batch_capacity": item["nominal_global_batch_capacity"],
        "realized_global_batch_size": item["realized_global_batch_size"],
        "rank_realized_sample_counts": item["rank_realized_sample_counts"],
        "active_rank_ids": item["active_rank_ids"],
        "empty_rank_ids": item["empty_rank_ids"],
        "active_rank_count": item["active_rank_count"],
        "empty_rank_count": item["empty_rank_count"],
        "rank_independent_model_seed": item["rank_independent_model_seed"],
        "objective_accounting": {
            objective_id: {
                key: values[key]
                for key in (
                    "global_numerator",
                    "global_denominator",
                    "global_normalized_loss",
                    "global_valid_count",
                    "globally_active",
                    "active_disposition",
                    "configured_weight",
                    "weighted_loss",
                    "local_numerator",
                    "local_denominator",
                    "local_valid_count",
                    "local_disposition",
                )
            }
            for objective_id, values in objective_accounting.items()
        },
        "total_loss": item["total_loss"],
        "prediction_summary": item["prediction_summary"],
        "per_sample_target_free_prediction_summary": item[
            "per_sample_target_free_prediction_summary"
        ],
        "supervision_identity": item["supervision_identity"],
        "target_inference_separation": item["target_inference_separation"],
        "per_sample_world_state": item["per_sample_world_state"],
        "world_ledger_capacity_and_archive": item[
            "world_ledger_capacity_and_archive"
        ],
        "active_graph_parameter_reachability": item[
            "active_graph_parameter_reachability"
        ],
        "gradient_numeric_summary": item["gradient_numeric_summary"],
        "parameter_numeric_summary_after_step": item[
            "parameter_numeric_summary_after_step"
        ],
        "optimizer_state_summary": item["optimizer_state_summary"],
        "scheduler_state": item["scheduler_state"],
        "learning_rates": item["learning_rates"],
        "timing_seconds": item["timing_seconds"],
        "input_pipeline": item["input_pipeline"],
        "communication": item["communication"],
        "input_exposure": item["input_exposure"],
        "route_input_state_availability": item[
            "route_input_state_availability"
        ],
        "loss_side_supervision_exposure": item[
            "loss_side_supervision_exposure"
        ],
        "supervision_exposure": item["supervision_exposure"],
        "memory": item["memory"],
        "acos_fallback": item["acos_fallback"],
        "fixed_weight_objective_gradient_diagnostic": item[
            "fixed_weight_objective_gradient_diagnostic"
        ],
        "local_rank_empty": item.get("local_rank_empty", False),
    }


def _measured_workload_schedule_evidence(
    gathered_steps: Sequence[Sequence[Mapping[str, object]]],
    *,
    mode: str,
) -> Mapping[str, object]:
    intervals: list[Mapping[str, object]] = []
    if mode in {"scale", "stability"}:
        valid_roots = {
            BatchRootType.COOPERATIVE_PHYSICAL.value,
            BatchRootType.TRAJECTORY_NATIVE.value,
        }
        for rank_rows in gathered_steps:
            if not rank_rows:
                raise ContractValidationError(
                    "Measured workload schedule lacks rank step records"
                )
            steps = {int(row["global_step"]) for row in rank_rows}
            components = {str(row["component_id"]) for row in rank_rows}
            roots = {str(row["root_type"]) for row in rank_rows}
            roles = {str(row["timing_interval_role"]) for row in rank_rows}
            if len(steps) != 1 or len(components) != 1 or len(roots) != 1:
                raise ContractValidationError(
                    "Measured workload schedule differs across ranks"
                )
            if "memory_diagnostic_primary_interval_not_scaling_throughput" in roles:
                continue
            if roles == {"measured_scaling_interval"}:
                root = next(iter(roots))
                if root not in valid_roots:
                    raise ContractValidationError(
                        "Measured workload schedule root type is unknown"
                    )
                intervals.append(
                    {
                        "global_step": next(iter(steps)),
                        "component_id": next(iter(components)),
                        "root_type": root,
                    }
                )
            elif roles != {"warmup_interval"}:
                raise ContractValidationError(
                    "Scale/stability timing roles do not define one measured schedule"
                )
    return {
        "scheme": "ordered_post_warmup_measured_component_root_intervals_v1",
        "measured_interval_count": len(intervals),
        "ordered_intervals": intervals,
        "canonical_json_sha256": canonical_sha256(intervals),
    }


def _rank_exposure_summary(
    records: Sequence[Mapping[str, object]],
    *,
    nominal_local_batch_capacity: int,
) -> Mapping[str, object]:
    """Reconcile one rank's sample, persistence, and objective exposure."""

    component_counts: Counter[str] = Counter()
    boundary_counts: Counter[str] = Counter()
    exposure_totals = {field: 0 for field in SEMANTIC_EXPOSURE_COUNT_FIELDS}
    loss_side_totals = {field: 0 for field in LOSS_SIDE_EXPOSURE_COUNT_FIELDS}
    objective_rows: dict[str, dict[str, object]] = {}
    realized: list[int] = []
    persistence_stream_by_json: dict[str, Mapping[str, object]] = {}
    peak_resident_streams = 0
    peak_state_cache_bytes = 0
    peak_archive_bytes = 0
    peak_resident_ledger_bytes = 0
    peak_host_rss_bytes: int | None = None
    peak_transient_xpu_prior_bytes = 0
    for record in records:
        component_counts[str(record["component_id"])] += 1
        sample_uids = record["sample_uids"]
        if not isinstance(sample_uids, list):
            raise ContractValidationError("Rank exposure sample identities are malformed")
        realized.append(len(sample_uids))
        native_uids = record.get("native_sequence_uids")
        stream_keys = record.get("persistence_stream_keys")
        if (
            not isinstance(native_uids, list)
            or not isinstance(stream_keys, list)
            or len(native_uids) != len(sample_uids)
            or len(stream_keys) != len(sample_uids)
        ):
            raise ContractValidationError(
                "Rank persistence-stream occurrence accounting is malformed"
            )
        for raw_key in stream_keys:
            key = PersistenceStreamKey.from_payload(raw_key)
            persistence_stream_by_json[key.canonical_json()] = key.canonical_payload()
        if bool(record.get("local_rank_empty", not sample_uids)) != (not sample_uids):
            raise ContractValidationError("Rank empty-batch identity is inconsistent")
        boundaries = record["sequence_state_boundaries"]
        if not isinstance(boundaries, list):
            raise ContractValidationError("Rank persistence boundaries are malformed")
        for boundary in boundaries:
            if not isinstance(boundary, Mapping):
                raise ContractValidationError("Rank persistence boundary is malformed")
            boundary_counts[str(boundary["action"])] += 1
        exposure = record["input_exposure"]
        if not isinstance(exposure, Mapping):
            raise ContractValidationError("Rank input exposure is malformed")
        for field in SEMANTIC_EXPOSURE_COUNT_FIELDS:
            exposure_totals[field] += int(exposure.get(field, 0))
        loss_side = record["loss_side_supervision_exposure"]
        if not isinstance(loss_side, Mapping):
            raise ContractValidationError("Rank loss-side exposure is malformed")
        for field in LOSS_SIDE_EXPOSURE_COUNT_FIELDS:
            loss_side_totals[field] += int(loss_side.get(field, 0))
        accounting = record["objective_accounting"]
        if not isinstance(accounting, Mapping):
            raise ContractValidationError("Rank objective exposure is malformed")
        for objective_id, value in accounting.items():
            if not isinstance(value, Mapping):
                raise ContractValidationError("Rank objective exposure row is malformed")
            row = objective_rows.setdefault(
                str(objective_id),
                {
                    "global_active_step_count": 0,
                    "global_inactive_step_count": 0,
                    "local_positive_valid_step_count": 0,
                    "local_zero_valid_step_count": 0,
                    "local_disposition_count": Counter(),
                },
            )
            active_key = (
                "global_active_step_count"
                if bool(value["globally_active"])
                else "global_inactive_step_count"
            )
            row[active_key] = int(row[active_key]) + 1
            valid_key = (
                "local_positive_valid_step_count"
                if int(value["local_valid_count"]) > 0
                else "local_zero_valid_step_count"
            )
            row[valid_key] = int(row[valid_key]) + 1
            disposition = row["local_disposition_count"]
            if not isinstance(disposition, Counter):
                raise ContractValidationError(
                    "Objective disposition counter is malformed"
                )
            disposition[str(value["local_disposition"])] += 1
        memory = record.get("memory")
        cache_memory = (
            memory.get("persistence_state_cache")
            if isinstance(memory, Mapping)
            else None
        )
        if isinstance(cache_memory, Mapping):
            peak_resident_streams = max(
                peak_resident_streams,
                int(cache_memory["active_persistence_stream_count"]),
            )
            peak_state_cache_bytes = max(
                peak_state_cache_bytes,
                int(cache_memory["state_cache_canonical_snapshot_bytes"]),
            )
            peak_archive_bytes = max(
                peak_archive_bytes, int(cache_memory["archive_bytes"])
            )
            peak_resident_ledger_bytes = max(
                peak_resident_ledger_bytes,
                int(cache_memory["resident_ledger_tensor_bytes"]),
            )
            peak_transient_xpu_prior_bytes = max(
                peak_transient_xpu_prior_bytes,
                int(cache_memory["transient_xpu_prior_tensor_bytes"]),
            )
            rss = cache_memory.get("host_rss_bytes_at_measurement")
            if isinstance(rss, int) and not isinstance(rss, bool):
                peak_host_rss_bytes = max(peak_host_rss_bytes or 0, rss)
    empty_count = sum(count == 0 for count in realized)
    return {
        "optimizer_step_record_count": len(records),
        "component_draw_count_by_id": dict(sorted(component_counts.items())),
        "nominal_local_batch_capacity": nominal_local_batch_capacity,
        "realized_local_batch_size_by_step": realized,
        "realized_local_batch_size_minimum": min(realized, default=0),
        "realized_local_batch_size_maximum": max(realized, default=0),
        "realized_local_sample_total": sum(realized),
        "active_local_batch_occurrence_count": len(realized) - empty_count,
        "empty_local_batch_occurrence_count": empty_count,
        "sequence_boundary_action_count": dict(sorted(boundary_counts.items())),
        "distinct_persistence_stream_count": len(persistence_stream_by_json),
        "distinct_persistence_stream_key_sha256": canonical_sha256(
            [
                persistence_stream_by_json[key]
                for key in sorted(persistence_stream_by_json)
            ]
        ),
        "persistence_state_cache_peaks": {
            "active_persistence_stream_count": peak_resident_streams,
            "resident_ledger_tensor_bytes": peak_resident_ledger_bytes,
            "archive_bytes": peak_archive_bytes,
            "state_cache_canonical_snapshot_bytes": peak_state_cache_bytes,
            "host_rss_bytes": peak_host_rss_bytes,
            "transient_xpu_prior_tensor_bytes": peak_transient_xpu_prior_bytes,
            "xpu_resident_persistent_state_bytes_between_steps": 0,
            "semantic_eviction_performed": False,
        },
        "semantic_input_exposure_totals": exposure_totals,
        "loss_side_supervision_exposure_totals": loss_side_totals,
        "objective_exposure": {
            objective_id: {
                **{
                    key: value
                    for key, value in row.items()
                    if key != "local_disposition_count"
                },
                "local_disposition_count": dict(
                    sorted(row["local_disposition_count"].items())
                ),
            }
            for objective_id, row in sorted(objective_rows.items())
        },
        "evidence_token_total_interpretation": (
            "sum_of_post_step_cumulative_generation_safe_consumed_evidence_uid_counts; "
            "not a distinct internal aligned-token cardinality"
        ),
        "reconciles_to_step_records": True,
    }


def _global_exposure_summary(
    gathered_steps: Sequence[Sequence[Mapping[str, object]]],
    *,
    world_size: int,
    nominal_global_batch_capacity: int,
) -> Mapping[str, object]:
    """Reconcile exact rank partitions and aggregate uneven-batch exposure."""

    component_counts: Counter[str] = Counter()
    objective_global: dict[str, Counter[str]] = {}
    realized: list[int] = []
    active_by_rank = [0] * world_size
    empty_by_rank = [0] * world_size
    flattened: list[Mapping[str, object]] = []
    for rank_rows in gathered_steps:
        if len(rank_rows) != world_size:
            raise ContractValidationError("Global exposure rank set is incomplete")
        components = {str(row["component_id"]) for row in rank_rows}
        if len(components) != 1:
            raise ContractValidationError("Global exposure component differs across ranks")
        component_counts[next(iter(components))] += 1
        batches = {tuple(row["global_batch_sample_uids"]) for row in rank_rows}
        if len(batches) != 1:
            raise ContractValidationError("Global exposure batch differs across ranks")
        global_batch = next(iter(batches))
        local_samples = [str(uid) for row in rank_rows for uid in row["sample_uids"]]
        if len(local_samples) != len(set(local_samples)) or set(local_samples) != set(global_batch):
            raise ContractValidationError(
                "Rank sample lists do not partition the exact global batch"
            )
        if not 1 <= len(global_batch) <= nominal_global_batch_capacity:
            raise ContractValidationError("Realized global batch is outside nominal capacity")
        realized.append(len(global_batch))
        for rank, row in enumerate(rank_rows):
            samples = row["sample_uids"]
            if samples:
                active_by_rank[rank] += 1
            else:
                empty_by_rank[rank] += 1
            flattened.append(row)
        accounting = rank_rows[0]["objective_accounting"]
        if not isinstance(accounting, Mapping):
            raise ContractValidationError("Global objective exposure is malformed")
        for objective_id, value in accounting.items():
            if not isinstance(value, Mapping):
                raise ContractValidationError("Global objective exposure row is malformed")
            counter = objective_global.setdefault(str(objective_id), Counter())
            counter[
                "globally_active_step_count"
                if bool(value["globally_active"])
                else "globally_inactive_step_count"
            ] += 1
            counter[
                "global_positive_valid_step_count"
                if int(value["global_valid_count"]) > 0
                else "global_zero_valid_step_count"
            ] += 1
    rank_occurrences = _rank_exposure_summary(
        flattened,
        nominal_local_batch_capacity=nominal_global_batch_capacity,
    )
    rank_objectives = rank_occurrences["objective_exposure"]
    if not isinstance(rank_objectives, Mapping):
        raise ContractValidationError("Rank objective aggregate is malformed")
    controlled_conflict_probe_count = 0
    for rank_rows in gathered_steps:
        diagnostics = [
            row.get("fixed_weight_objective_gradient_diagnostic")
            for row in rank_rows
        ]
        if not diagnostics or any(not isinstance(value, Mapping) for value in diagnostics):
            raise ContractValidationError(
                "Global exposure lacks objective-gradient diagnostics"
            )
        first_diagnostic = diagnostics[0]
        if any(value != first_diagnostic for value in diagnostics[1:]):
            # Timing and local-empty fields are rank-local, so compare only the
            # controlled proof when it is present.
            first_probe = first_diagnostic.get("controlled_conflict_gradient_probe")
            rank_probes = [
                value.get("controlled_conflict_gradient_probe")
                for value in diagnostics
            ]
            if any(value != first_probe for value in rank_probes[1:]):
                raise ContractValidationError(
                    "Controlled conflict proof lacks exact rank consensus"
                )
        probe = first_diagnostic.get("controlled_conflict_gradient_probe")
        if isinstance(probe, Mapping):
            if (
                probe.get("policy")
                != "registry_authorized_controlled_conflict_gradient_probe_v1"
                or probe.get("objective_id") != "conflict_preservation"
                or probe.get("finite_positive_loss_and_input_gradients") is not True
                or probe.get("synthetic_conflict_inserted_into_training_or_ledger")
                is not False
            ):
                raise ContractValidationError(
                    "Controlled conflict proof is malformed"
                )
            controlled_conflict_probe_count += 1
    objective_coverage: dict[str, Mapping[str, object]] = {}
    for objective_id, counter in sorted(objective_global.items()):
        natural_count = int(counter["globally_active_step_count"])
        controlled_count = (
            controlled_conflict_probe_count
            if objective_id == "conflict_preservation"
            else 0
        )
        if natural_count > 0:
            source = "native_training_exposure"
        elif controlled_count > 0:
            source = "registry_authorized_controlled_fixture"
        else:
            source = "unsatisfied"
        objective_coverage[objective_id] = {
            "native_globally_active_step_count": natural_count,
            "controlled_fixture_probe_pass_count": controlled_count,
            "satisfaction_source": source,
            "satisfied": source != "unsatisfied",
        }
    return {
        "optimizer_step_record_count": len(gathered_steps),
        "component_draw_count_by_id": dict(sorted(component_counts.items())),
        "nominal_global_batch_capacity": nominal_global_batch_capacity,
        "realized_global_batch_size_by_step": realized,
        "realized_global_batch_size_minimum": min(realized, default=0),
        "realized_global_batch_size_maximum": max(realized, default=0),
        "realized_global_sample_total": sum(realized),
        "active_local_batch_occurrence_count": sum(active_by_rank),
        "empty_local_batch_occurrence_count": sum(empty_by_rank),
        "active_local_batch_occurrence_count_by_rank": active_by_rank,
        "empty_local_batch_occurrence_count_by_rank": empty_by_rank,
        "sequence_boundary_action_count": rank_occurrences[
            "sequence_boundary_action_count"
        ],
        "distinct_persistence_stream_count": rank_occurrences[
            "distinct_persistence_stream_count"
        ],
        "distinct_persistence_stream_key_sha256": rank_occurrences[
            "distinct_persistence_stream_key_sha256"
        ],
        "persistence_state_cache_peaks_across_rank_occurrences": rank_occurrences[
            "persistence_state_cache_peaks"
        ],
        "semantic_input_exposure_totals": rank_occurrences[
            "semantic_input_exposure_totals"
        ],
        "loss_side_supervision_exposure_totals": rank_occurrences[
            "loss_side_supervision_exposure_totals"
        ],
        "objective_exposure": {
            objective_id: {
                **dict(sorted(counter.items())),
                **dict(rank_objectives[objective_id]),
            }
            for objective_id, counter in sorted(objective_global.items())
        },
        "objective_coverage_requirement": {
            "policy": (
                "native_training_activation_or_registry_authorized_"
                "controlled_fixture_v1"
            ),
            "by_objective": objective_coverage,
            "all_objectives_satisfied": all(
                bool(value["satisfied"]) for value in objective_coverage.values()
            ),
            "controlled_fixture_authorized_objective_ids": [
                "conflict_preservation"
            ],
            "natural_training_exposure_is_reported_without_rewriting": True,
        },
        "evidence_token_total_interpretation": (
            "sum_of_rank_post_step_cumulative_generation_safe_consumed_evidence_uid_counts; "
            "not a distinct internal aligned-token cardinality"
        ),
        "rank_sample_lists_partition_global_batch_exactly": True,
        "reconciles_to_rank_step_records": True,
    }


def _per_sample_prediction_summary(
    predictions: object,
    sample_uids: Sequence[str],
    *,
    values_per_tensor: int = 64,
) -> tuple[Mapping[str, object], ...]:
    """Finite per-sample prediction evidence independent of rank partitioning."""

    if values_per_tensor <= 0:
        raise ContractValidationError("Prediction sample bound must be positive")
    if not is_dataclass(predictions) or isinstance(predictions, type):
        raise ContractValidationError("Prediction output is not a typed dataclass")
    tensors = tuple(
        (field.name, value)
        for field in fields(predictions)
        if isinstance((value := getattr(predictions, field.name)), torch.Tensor)
    )
    if not tensors:
        raise ContractValidationError("Prediction output has no tensors")
    rows: list[Mapping[str, object]] = []
    for sample_index, sample_uid in enumerate(sample_uids):
        records: list[dict[str, object]] = []
        for name, tensor in tensors:
            if tensor.ndim < 1 or tensor.shape[0] != len(sample_uids):
                raise ContractValidationError(
                    f"Prediction tensor {name!r} lacks the exact batch axis"
                )
            value = tensor[sample_index].detach()
            flat = value.reshape(-1)
            numeric = flat.to(dtype=torch.float64, device="cpu")
            sample_count = min(values_per_tensor, flat.numel())
            if sample_count == 0:
                sample_indices: list[int] = []
                sampled_values = numeric
            elif flat.numel() <= sample_count:
                sample_indices = list(range(flat.numel()))
                sampled_values = numeric
            else:
                prefix = sample_count // 2
                suffix = sample_count - prefix
                sample_indices = list(range(prefix)) + list(
                    range(flat.numel() - suffix, flat.numel())
                )
                sampled_values = torch.cat((numeric[:prefix], numeric[-suffix:]))
            raw = value.contiguous().view(torch.uint8).cpu().numpy().tobytes()
            records.append(
                {
                    "name": name,
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                    "element_count": value.numel(),
                    "finite": bool(torch.isfinite(numeric).all().item()),
                    "pointwise_sample_scheme": (
                        "bounded_prefix_suffix_indices_values_fp64_v1"
                    ),
                    "sample_indices": sample_indices,
                    "sample_values_fp64": [
                        float(item) for item in sampled_values.tolist()
                    ],
                    "sum": float(numeric.sum().item()),
                    "squared_l2": float(numeric.square().sum().item()),
                    "abs_max": float(numeric.abs().max().item()) if numeric.numel() else 0.0,
                    "raw_tensor_sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
        rows.append(
            {
                "sample_uid": sample_uid,
                "target_side_input_used": False,
                "tensors": records,
                "numeric_digest": canonical_sha256(
                    [
                        {
                            key: value
                            for key, value in record.items()
                            if key != "raw_tensor_sha256"
                        }
                        for record in records
                    ]
                ),
            }
        )
    return tuple(rows)


def _shared_gradient_parameter_subset(
    model: nn.Module,
    *,
    maximum_elements: int = 65_536,
) -> tuple[tuple[str, torch.Tensor], ...]:
    """Choose a deterministic bounded M2C subset shared by every objective."""

    by_name = dict(model.named_parameters())
    if any(name not in by_name for name in OBJECTIVE_GRADIENT_SHARED_PARAMETER_NAMES):
        raise ContractValidationError(
            "Objective-gradient reviewed shared M2C parameter subset changed"
        )
    selected = tuple(
        (name, by_name[name]) for name in OBJECTIVE_GRADIENT_SHARED_PARAMETER_NAMES
    )
    if (
        sum(parameter.numel() for _name, parameter in selected) > maximum_elements
        or any(
            not parameter.requires_grad or not parameter.is_floating_point()
            for _name, parameter in selected
        )
    ):
        raise ContractValidationError(
            "Objective-gradient reviewed shared M2C subset is no longer bounded/trainable"
        )
    return selected


def _distributed_fixed_weight_gradient_diagnostics(
    weighted_losses: Mapping[str, torch.Tensor],
    shared_named_parameters: Sequence[tuple[str, torch.Tensor]],
    *,
    globally_active: Mapping[str, bool],
    process_group: dist.ProcessGroup | None = None,
) -> Mapping[str, object]:
    """Globally combine DDP-corrected per-objective gradients without mutation."""

    objective_ids = tuple(sorted(weighted_losses))
    if not objective_ids or set(objective_ids) != set(globally_active):
        raise ContractValidationError(
            "Objective-gradient diagnostic identities are incomplete"
        )
    names = tuple(name for name, _parameter in shared_named_parameters)
    parameters = tuple(parameter for _name, parameter in shared_named_parameters)
    if (
        not parameters
        or len(names) != len(set(names))
        or len({id(parameter) for parameter in parameters}) != len(parameters)
        or any(not parameter.requires_grad for parameter in parameters)
        or len({parameter.device for parameter in parameters}) != 1
    ):
        raise ContractValidationError(
            "Objective-gradient shared-parameter subset is malformed"
        )
    world_size = (
        dist.get_world_size(group=process_group)
        if dist.is_available() and dist.is_initialized()
        else 1
    )
    active_ids = tuple(
        objective_id for objective_id in objective_ids if globally_active[objective_id]
    )
    flat_size = sum(parameter.numel() for parameter in parameters)
    gradients: dict[str, torch.Tensor] = {}
    for active_index, objective_id in enumerate(active_ids):
        loss = weighted_losses[objective_id]
        if not isinstance(loss, torch.Tensor) or loss.numel() != 1:
            raise ContractValidationError(
                f"Objective-gradient loss is not scalar: {objective_id}"
            )
        parts = torch.autograd.grad(
            loss,
            parameters,
            allow_unused=True,
            create_graph=False,
            retain_graph=active_index < len(active_ids) - 1,
        )
        flat = torch.cat(
            tuple(
                (
                    torch.zeros_like(parameter, dtype=torch.float32)
                    if part is None
                    else (
                        part.coalesce().to_dense()
                        if part.is_sparse
                        else part
                    ).detach().to(torch.float32)
                ).reshape(-1)
                for parameter, part in zip(parameters, parts, strict=True)
            )
        )
        if flat.numel() != flat_size or not bool(torch.isfinite(flat).all().item()):
            raise ContractValidationError(
                f"Objective-gradient vector is invalid: {objective_id}"
            )
        if world_size > 1:
            dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=process_group)
            flat.div_(float(world_size))
        gradients[objective_id] = flat
    zero = torch.zeros(
        flat_size, dtype=torch.float32, device=parameters[0].device
    )
    for objective_id in objective_ids:
        gradients.setdefault(objective_id, zero)
    norms = {
        objective_id: float(
            gradients[objective_id].square().sum().clamp_min(0.0).sqrt().item()
        )
        for objective_id in objective_ids
    }
    cosines: dict[str, float] = {}
    for left_index, left_id in enumerate(objective_ids):
        left = gradients[left_id]
        for right_id in objective_ids[left_index + 1 :]:
            right = gradients[right_id]
            denominator = norms[left_id] * norms[right_id]
            cosine = (
                0.0
                if denominator <= 1.0e-12
                else float((left * right).sum().item()) / denominator
            )
            cosines[f"{left_id}|{right_id}"] = cosine
    return {
        "policy": "fixed_configured_weight_ddp_corrected_shared_m2c_subset_v1",
        "shared_parameter_subset_scheme": (
            "pinned_association_update_context_m2c_layernorm_parameters_v1"
        ),
        "shared_parameter_names": list(names),
        "shared_parameter_tensor_count": len(parameters),
        "shared_parameter_element_count": flat_size,
        "world_size": world_size,
        "active_by_objective": {
            objective_id: bool(globally_active[objective_id])
            for objective_id in objective_ids
        },
        "zero_valid_by_objective": {
            objective_id: not bool(globally_active[objective_id])
            for objective_id in objective_ids
        },
        "weighted_loss_by_objective": {
            objective_id: float(weighted_losses[objective_id].detach().item())
            for objective_id in objective_ids
        },
        "global_gradient_l2_norm_by_objective": norms,
        "global_gradient_cosine_by_canonical_unordered_pair": cosines,
        "gradient_source": (
            "autograd_of_exact_fixed_configured_weight_distributed_loss_proxy; "
            "rank_vectors_sum_reduced_then_divided_by_world_size_to_match_DDP_average"
        ),
        "optimizer_weights_changed": False,
    }


def _controlled_conflict_gradient_probe(
    model: nn.Module,
    *,
    step: object | None,
    objective_weight: float,
    device: torch.device,
    local_rank_empty: bool,
) -> Mapping[str, object]:
    """Prove registry-authorized conflict math without altering training data."""

    if "conflict_preservation" not in model.objectives.objectives:
        raise ContractValidationError(
            "Controlled conflict probe cannot resolve the registered objective"
        )
    objective = model.objectives.objectives["conflict_preservation"]
    if not isinstance(objective, ConflictPreservationObjective):
        raise ContractValidationError(
            "Controlled conflict probe cannot resolve the registered objective"
        )
    local_active = 0
    local_relation_count = 0
    local_weighted_loss = torch.zeros((), dtype=torch.float32, device=device)
    world_gradient_square = torch.zeros((), dtype=torch.float32, device=device)
    objectness_gradient_square = torch.zeros(
        (), dtype=torch.float32, device=device
    )
    if not local_rank_empty:
        if step is None:
            raise ContractValidationError(
                "Controlled conflict probe is missing the post-optimizer step"
            )
        selected: tuple[int, int, int] | None = None
        for sample, state in enumerate(step.full_world.states):
            indices = torch.nonzero(state.hypothesis_valid, as_tuple=False)
            if indices.numel():
                slot, hypothesis = indices[0].tolist()
                selected = (sample, int(slot), int(hypothesis))
                break
        if selected is None:
            raise ContractValidationError(
                "Controlled conflict probe has no target-free world hypothesis"
            )
        sample, slot, hypothesis = selected
        world_embedding = step.full_world.states[sample].embeddings[slot, hypothesis]
        invalid = torch.nonzero(
            ~step.predictions.hypothesis_valid, as_tuple=False
        )
        if invalid.numel():
            invalid_sample, invalid_slot, invalid_hypothesis = invalid[0].tolist()
            unsupported_logit = step.predictions.objectness_logits[
                int(invalid_sample), int(invalid_slot), int(invalid_hypothesis)
            ]
        else:
            # The fixture semantics, not the live validity bit, declares this
            # scalar as unused capacity.  No World Ledger state is mutated.
            unsupported_logit = step.predictions.objectness_logits[
                sample, slot, hypothesis
            ]
        local_weighted_loss = objective.controlled_fixture_loss(
            world_embedding, unsupported_logit
        ) * float(objective_weight)
        world_gradient, objectness_gradient = torch.autograd.grad(
            local_weighted_loss,
            (world_embedding, unsupported_logit),
            allow_unused=False,
            create_graph=False,
            retain_graph=True,
        )
        if (
            not bool(torch.isfinite(local_weighted_loss).item())
            or not bool(torch.isfinite(world_gradient).all().item())
            or not bool(torch.isfinite(objectness_gradient).all().item())
        ):
            raise ContractValidationError(
                "Controlled conflict probe produced NaN/Inf"
            )
        world_gradient_square = world_gradient.to(torch.float32).square().sum()
        objectness_gradient_square = (
            objectness_gradient.to(torch.float32).square().sum()
        )
        if (
            float(local_weighted_loss.detach().item()) <= 0.0
            or float(world_gradient_square.detach().item()) <= 0.0
            or float(objectness_gradient_square.detach().item()) <= 0.0
        ):
            raise ContractValidationError(
                "Controlled conflict probe lacks positive loss/gradient coverage"
            )
        local_active = 1
        local_relation_count = 2
    reduced = torch.tensor(
        [
            float(local_active),
            float(local_relation_count),
            float(local_weighted_loss.detach().item()),
            float(world_gradient_square.detach().item()),
            float(objectness_gradient_square.detach().item()),
        ],
        dtype=torch.float32,
        device=device,
    )
    if dist.is_available() and dist.is_initialized():
        synchronize_device(device)
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        synchronize_device(device)
    active_rank_count = int(round(float(reduced[0].item())))
    valid_relation_count = int(round(float(reduced[1].item())))
    if (
        active_rank_count <= 0
        or valid_relation_count != 2 * active_rank_count
        or float(reduced[2].item()) <= 0.0
        or float(reduced[3].item()) <= 0.0
        or float(reduced[4].item()) <= 0.0
    ):
        raise ContractValidationError(
            "Controlled conflict probe lacks global positive coverage"
        )
    return {
        "policy": "registry_authorized_controlled_conflict_gradient_probe_v1",
        "objective_id": "conflict_preservation",
        "validity_source": "controlled_fixture_or_native_conflict_valid",
        "fixture_semantics": (
            "two_inside_margin_conflict_alternatives_plus_one_unsupported_capacity_v1"
        ),
        "active_rank_count": active_rank_count,
        "valid_relation_count": valid_relation_count,
        "global_mean_fixed_weight_loss": (
            float(reduced[2].item()) / float(active_rank_count)
        ),
        "global_world_embedding_input_gradient_l2_norm": math.sqrt(
            float(reduced[3].item())
        ),
        "global_unsupported_objectness_input_gradient_l2_norm": math.sqrt(
            float(reduced[4].item())
        ),
        "uses_post_optimizer_target_free_model_outputs": True,
        "synthetic_conflict_inserted_into_training_or_ledger": False,
        "optimizer_weights_changed": False,
        "finite_positive_loss_and_input_gradients": True,
    }


def _run_objective_gradient_diagnostic(
    model: nn.Module,
    *,
    batch: object,
    descriptors: tuple[object, ...],
    supervision: object,
    query: object,
    prior: WorldLedgerBatchState | None,
    ordinal_cross_call_proofs: tuple[OrdinalCrossCallMonotoneProof, ...],
    deterministic_seed: int,
    bf16: bool,
    objective_weights: Mapping[str, float],
    shared_named_parameters: Sequence[tuple[str, torch.Tensor]],
    component_id: str,
    global_step: int,
    device: torch.device,
    empty_local_rank: EmptyLocalRankForward | None = None,
) -> Mapping[str, object]:
    """Run one excluded post-step objective diagnostic and restore live state."""

    started = time.perf_counter()
    rng = capture_rng_state()
    buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
    parameter_before = sampled_parameter_digest(model)
    gradient_before = sampled_gradient_digest(model)
    training_mode = model.training
    synchronize_device(device)
    step = None
    try:
        if empty_local_rank is None:
            step = model(
                batch,
                descriptors,
                supervision,
                query,
                prior=prior,
                ordinal_cross_call_proofs=ordinal_cross_call_proofs,
                mask_unit=TrainingMaskUnit.EVIDENCE_TOKEN,
                mask_fraction=0.25,
                deterministic_seed=deterministic_seed,
                bf16=bf16,
            )
            local_results = step.objective_results
            root_type = supervision.root_type
        else:
            connected_zero = sum(
                (
                    parameter.reshape(-1)[0].to(torch.float32) * 0.0
                    for _name, parameter in shared_named_parameters
                ),
                torch.zeros((), dtype=torch.float32, device=device),
            )
            local_results = build_empty_local_objective_results(connected_zero)
            root_type = empty_local_rank.root_type
        controlled_conflict_probe = _controlled_conflict_gradient_probe(
            model,
            step=step,
            objective_weight=float(objective_weights["conflict_preservation"]),
            device=device,
            local_rank_empty=empty_local_rank is not None,
        )
        reduced = reduce_objective_results(
            local_results,
            objective_weights,
            root_type=root_type,
        )
        payload = _distributed_fixed_weight_gradient_diagnostics(
            reduced.weighted_losses,
            shared_named_parameters,
            globally_active={
                objective_id: value.globally_active
                for objective_id, value in reduced.objectives.items()
            },
        )
        valid_counts = {
            objective_id: value.valid_count
            for objective_id, value in reduced.objectives.items()
        }
    finally:
        with torch.no_grad():
            current_buffers = dict(model.named_buffers())
            if set(current_buffers) != set(buffers):
                raise ContractValidationError(
                    "Objective-gradient diagnostic changed model buffer identities"
                )
            for name, value in buffers.items():
                current_buffers[name].copy_(value)
        model.train(training_mode)
        restore_rng_state(rng)
    synchronize_device(device)
    parameter_after = sampled_parameter_digest(model)
    gradient_after = sampled_gradient_digest(model)
    if parameter_before != parameter_after or gradient_before != gradient_after:
        raise ContractValidationError(
            "Objective-gradient diagnostic mutated parameters or live gradients"
        )
    return {
        **payload,
        "controlled_conflict_gradient_probe": controlled_conflict_probe,
        "component_id": component_id,
        "global_step": global_step,
        "global_valid_count_by_objective": valid_counts,
        "local_rank_empty": empty_local_rank is not None,
        "frequency_policy": "first_executed_occurrence_per_component_v1",
        "diagnostic_total_seconds": time.perf_counter() - started,
        "excluded_from_primary_step_timing_and_scaling_throughput": True,
        "post_optimizer_parameter_point": True,
        "model_training_mode_preserved": True,
        "rng_buffers_parameters_and_live_gradients_restored_or_unchanged": True,
    }


def _supervision_identity(supervision: object) -> Mapping[str, object]:
    sample_uids = tuple(supervision.sample_uids)
    native = supervision.native_availability
    training = supervision.training_mask
    if set(native) != set(training):
        raise ContractValidationError("Supervision mask objective identities differ")
    rows = []
    for index, sample_uid in enumerate(sample_uids):
        objectives = {
            objective_id: {
                "native_availability_code": int(native[objective_id][index].item()),
                "training_mask_code": int(training[objective_id][index].item()),
            }
            for objective_id in sorted(native)
        }
        rows.append({"sample_uid": sample_uid, "objectives": objectives})
    return {
        "root_type": supervision.root_type.value,
        "samples": rows,
        "identity_digest": canonical_sha256(rows),
    }


def _target_inference_separation_evidence(
    batch: object,
    supervision: object,
) -> Mapping[str, object]:
    """Bind the v1.0.2 target-free model surface to its loss-side sidecar."""

    sample_uids = tuple(supervision.sample_uids)
    if isinstance(batch, CooperativeBatch):
        projected = target_free_inference_view(batch)
        if (
            not isinstance(projected, CooperativeBatch)
            or projected.identity.sample_uids != sample_uids
            or projected.objects.valid.numel() != 0
            or projected.objects.canonical_uid_table
            or projected.ontology.observed_mappings
        ):
            raise ContractValidationError(
                "Physical target-free Model Input projection is invalid"
            )
        detection = getattr(supervision, "detection", None)
        return {
            "model_input_interface_version": "1.0.2",
            "root_type": BatchRootType.COOPERATIVE_PHYSICAL.value,
            "sample_uids": list(sample_uids),
            "target_free_projection_applied_inside_frozen_model": True,
            # Count authoritative annotated targets, not padded allocation rows.
            # The latter varies with per-sample cardinality and would make a
            # correct B>1 batch disagree with the loss-side exposure record.
            "full_batch_target_object_row_count": int(
                batch.objects.valid.sum().item()
            ),
            "projected_inference_object_row_count": 0,
            "projected_observed_ontology_mapping_count": 0,
            "loss_side_detection_target_count": (
                int(detection.target_count) if detection is not None else 0
            ),
            "supervision_sidecar_is_separate_from_model_input": True,
            "ground_truth_identity_used_as_inference_or_association_input": False,
            "future_target_rows_entering_m2a": 0,
            "policy": "model_input_v1_0_2_target_free_projection_v1",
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
            raise ContractValidationError(
                "Trajectory inference input is not the exact history-only surface"
            )
        forecasting = getattr(supervision, "forecasting", None)
        excluded_future_count = sum(
            len(indices) for indices in batch.excluded_future_timestamp_indices
        )
        return {
            "model_input_interface_version": "1.0.2",
            "root_type": BatchRootType.TRAJECTORY_NATIVE.value,
            "sample_uids": list(sample_uids),
            "target_free_projection_applied_inside_frozen_model": True,
            "history_only_factory_marker_version": batch.interface_version,
            "selected_history_timestamp_count": sum(
                len(indices) for indices in batch.history_timestamp_indices
            ),
            "excluded_future_timestamp_count": excluded_future_count,
            "future_target_rows_entering_m2a": 0,
            "loss_side_forecast_target_count": (
                int(forecasting.target_count) if forecasting is not None else 0
            ),
            "supervision_sidecar_is_separate_from_model_input": True,
            "ground_truth_identity_used_as_inference_or_association_input": False,
            "policy": "history_only_trajectory_capability_boundary_v1",
        }
    raise ContractValidationError("Unknown batch type at target/inference boundary")


def _state_cache_summary(
    state_cache: Mapping[PersistenceStreamKey, CachedPersistenceState],
    *,
    ledger_config: object,
    device: torch.device,
) -> tuple[Mapping[str, object], ...]:
    rows: list[Mapping[str, object]] = []
    for key, cached in sorted(state_cache.items()):
        assert_same_persistence_stream(cached.persistence_stream_key, key)
        loaded = load_world_ledger_snapshot(
            cached.canonical_snapshot, ledger_config, device=device
        )
        if len(loaded.states) != 1:
            raise ContractValidationError(
                "Persistence-stream cache snapshot is not singular"
            )
        state = loaded.states[0]
        if (state.dataset_id, state.split, state.sequence_uid) != (
            key.dataset_id,
            key.split,
            key.native_sequence_uid,
        ):
            raise ContractValidationError(
                "Persistence-stream summary native provenance differs"
            )
        references: list[PersistenceOccurrenceRef] = []
        references.extend(
            PersistenceOccurrenceRef(key, PersistenceReferenceKind.WORLD_ENTITY, uid)
            for uid in state.slot_uid_table
            if uid is not None
        )
        references.extend(
            PersistenceOccurrenceRef(key, PersistenceReferenceKind.HYPOTHESIS, uid)
            for row in state.hypothesis_uid_table
            for uid in row
            if uid is not None
        )
        references.extend(
            PersistenceOccurrenceRef(key, PersistenceReferenceKind.NATIVE_TRACK, uid)
            for row in state.native_track_uid_table
            for uid in row
            if uid is not None
        )
        references.extend(
            PersistenceOccurrenceRef(key, PersistenceReferenceKind.EVIDENCE, uid)
            for uid in state.consumed_evidence_uids
        )
        for retired in state.retired_entities:
            references.append(
                PersistenceOccurrenceRef(
                    key, PersistenceReferenceKind.WORLD_ENTITY, retired.entity_uid
                )
            )
            for hypothesis in retired.hypotheses:
                references.append(
                    PersistenceOccurrenceRef(
                        key,
                        PersistenceReferenceKind.HYPOTHESIS,
                        hypothesis.hypothesis_uid,
                    )
                )
                if hypothesis.native_track_uid is not None:
                    references.append(
                        PersistenceOccurrenceRef(
                            key,
                            PersistenceReferenceKind.NATIVE_TRACK,
                            hypothesis.native_track_uid,
                        )
                    )
        occurrence_payloads = [
            item.canonical_payload() for item in sorted(set(references))
        ]
        kind_counts = Counter(
            item.reference_kind.value for item in set(references)
        )
        rows.append(
            {
                "persistence_stream_key": key.canonical_payload(),
                "persistence_stream_sha256": key.semantic_sha256,
                "native_sequence_identity": key.native_sequence_key.canonical_payload(),
                "native_sequence_uid_rewritten": False,
                "current_cursor": cached.current_cursor,
                "last_chronological_index": cached.chronological_index,
                "canonical_snapshot_sha256": hashlib.sha256(
                    cached.canonical_snapshot
                ).hexdigest(),
                "canonical_snapshot_size_bytes": len(cached.canonical_snapshot),
                "active_ledger_tensor_bytes": world_ledger_active_tensor_bytes(state),
                "archive_bytes": world_ledger_archive_bytes(state),
                "consumed_evidence_uid_count": len(state.consumed_evidence_uids),
                "consumed_evidence_uid_canonical_sha256": canonical_sha256(
                    list(state.consumed_evidence_uids)
                ),
                "qualified_occurrence_reference_count_by_kind": dict(
                    sorted(kind_counts.items())
                ),
                "qualified_occurrence_reference_sha256": canonical_sha256(
                    occurrence_payloads
                ),
                "qualified_occurrence_reference_examples": occurrence_payloads[:8],
                "qualified_occurrence_reference_example_limit": 8,
                "occurrence_reference_scheme": (
                    PERSISTENCE_OCCURRENCE_REFERENCE_SCHEME
                ),
                "native_entity_track_and_evidence_uids_rewritten": False,
            }
        )
    return tuple(rows)


def _state_cache_memory_summary(
    rows: Sequence[Mapping[str, object]],
    *,
    host_rss_bytes: int | None,
    transient_xpu_prior_tensor_bytes: int,
) -> Mapping[str, object]:
    by_component = Counter(
        str(row["persistence_stream_key"]["training_component_id"])
        for row in rows
        if isinstance(row.get("persistence_stream_key"), Mapping)
    )
    return {
        "state_cache_policy_id": PERSISTENCE_STATE_CACHE_POLICY_ID,
        "active_persistence_stream_count": len(rows),
        "resident_ledger_tensor_bytes": sum(
            int(row["active_ledger_tensor_bytes"]) for row in rows
        ),
        "archive_bytes": sum(int(row["archive_bytes"]) for row in rows),
        "state_cache_canonical_snapshot_bytes": sum(
            int(row["canonical_snapshot_size_bytes"]) for row in rows
        ),
        "resident_stream_count_by_component": dict(sorted(by_component.items())),
        "host_rss_bytes_at_measurement": host_rss_bytes,
        "transient_xpu_prior_tensor_bytes": transient_xpu_prior_tensor_bytes,
        "xpu_resident_persistent_state_bytes_between_steps": 0,
        "residency_semantics": (
            "host_canonical_snapshot_cache_with_transient_current_step_xpu_prior_v1"
        ),
        "semantic_eviction_performed": False,
    }


def _persistence_stream_cursor_rows(
    state_cache: Mapping[PersistenceStreamKey, CachedPersistenceState],
) -> list[Mapping[str, object]]:
    return [
        PersistenceStreamCursor(
            persistence_stream_key=key,
            current_cursor=cached.current_cursor,
            last_chronological_index=cached.chronological_index,
        ).canonical_payload()
        for key, cached in sorted(state_cache.items())
    ]


def _snapshot_stream_binding_rows(
    state_cache: Mapping[PersistenceStreamKey, CachedPersistenceState],
) -> list[Mapping[str, object]]:
    return [
        {
            "persistence_stream_key": key.canonical_payload(),
            "canonical_singular_snapshot_sha256": hashlib.sha256(
                state_cache[key].canonical_snapshot
            ).hexdigest(),
            "canonical_singular_snapshot_size_bytes": len(
                state_cache[key].canonical_snapshot
            ),
        }
        for key in sorted(state_cache)
    ]


def _sampler_checkpoint_state(
    *,
    next_global_step: int,
    component_occurrences: Mapping[str, int],
    mixture_state: Mapping[str, object],
    state_cache: Mapping[PersistenceStreamKey, CachedPersistenceState],
) -> Mapping[str, object]:
    if isinstance(next_global_step, bool) or next_global_step < 0:
        raise ContractValidationError("Checkpoint next global step is invalid")
    return {
        "next_global_step": next_global_step,
        "component_occurrences": dict(component_occurrences),
        "mixture_state": dict(mixture_state),
        "persistence_stream_policy_id": PERSISTENCE_STREAM_POLICY_ID,
        "cursor_policy_id": PERSISTENCE_STREAM_CURSOR_POLICY_ID,
        "checkpoint_policy_id": PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID,
        "stream_cursors": _persistence_stream_cursor_rows(state_cache),
        "world_ledger_snapshot_stream_order": [
            key.canonical_json() for key in sorted(state_cache)
        ],
        "world_ledger_snapshot_stream_binding_scheme": (
            PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME
        ),
        "world_ledger_snapshot_stream_bindings": (
            _snapshot_stream_binding_rows(state_cache)
        ),
    }


def _rank_validation_continuation(
    *,
    rank: int,
    world_size: int,
    step_records: Sequence[Mapping[str, object]],
    objective_diagnostic_components_seen: set[str],
    acos_diagnostic_completed: bool,
    memory_module_diagnostic_completed: bool,
    stage_gradient_module_coverage: Mapping[BatchRootType, set[str]],
    executed_gradient_roots: set[BatchRootType],
    initial_boundary: Mapping[str, object],
) -> Mapping[str, object]:
    completed = len(step_records)
    if [row.get("global_step") for row in step_records] != list(range(completed)):
        raise ContractValidationError(
            "Rank validation continuation step history is not complete and ordered"
        )
    payload: dict[str, object] = {
        "format_id": M2E_RANK_VALIDATION_CONTINUATION_FORMAT_ID,
        "digest_scheme": M2E_RANK_VALIDATION_CONTINUATION_DIGEST_SCHEME,
        "payload_sha256": None,
        "rank": rank,
        "world_size": world_size,
        "completed_global_steps": completed,
        "step_records": [dict(row) for row in step_records],
        "diagnostic_state": {
            "objective_diagnostic_components_seen": sorted(
                objective_diagnostic_components_seen
            ),
            "acos_diagnostic_completed": acos_diagnostic_completed,
            "memory_module_diagnostic_completed": (
                memory_module_diagnostic_completed
            ),
            "stage_gradient_module_coverage": {
                root.value: sorted(names)
                for root, names in sorted(
                    stage_gradient_module_coverage.items(),
                    key=lambda item: item[0].value,
                )
            },
            "executed_gradient_roots": sorted(
                root.value for root in executed_gradient_roots
            ),
        },
        "initial_boundary": dict(initial_boundary),
    }
    payload["payload_sha256"] = canonical_sha256(payload)
    return payload


def _validate_rank_validation_continuation(
    value: object,
    *,
    rank: int,
    world_size: int,
    completed_global_steps: int,
) -> Mapping[str, object]:
    required = {
        "format_id",
        "digest_scheme",
        "payload_sha256",
        "rank",
        "world_size",
        "completed_global_steps",
        "step_records",
        "diagnostic_state",
        "initial_boundary",
    }
    if not isinstance(value, Mapping) or set(value) != required:
        raise ContractValidationError(
            "Loaded rank validation continuation envelope is not exact"
        )
    recorded_digest = value.get("payload_sha256")
    digest_input = dict(value)
    digest_input["payload_sha256"] = None
    if (
        value.get("format_id") != M2E_RANK_VALIDATION_CONTINUATION_FORMAT_ID
        or value.get("digest_scheme")
        != M2E_RANK_VALIDATION_CONTINUATION_DIGEST_SCHEME
        or value.get("rank") != rank
        or value.get("world_size") != world_size
        or value.get("completed_global_steps") != completed_global_steps
        or recorded_digest != canonical_sha256(digest_input)
    ):
        raise ContractValidationError(
            "Loaded rank validation continuation identity/digest differs"
        )
    records = value.get("step_records")
    if (
        not isinstance(records, list)
        or len(records) != completed_global_steps
        or any(not isinstance(row, Mapping) for row in records)
        or [row.get("global_step") for row in records]
        != list(range(completed_global_steps))
    ):
        raise ContractValidationError(
            "Loaded rank validation continuation history is incomplete"
        )
    diagnostics = value.get("diagnostic_state")
    diagnostic_fields = {
        "objective_diagnostic_components_seen",
        "acos_diagnostic_completed",
        "memory_module_diagnostic_completed",
        "stage_gradient_module_coverage",
        "executed_gradient_roots",
    }
    if not isinstance(diagnostics, Mapping) or set(diagnostics) != diagnostic_fields:
        raise ContractValidationError(
            "Loaded rank validation diagnostic continuation is not exact"
        )
    components = diagnostics["objective_diagnostic_components_seen"]
    expected_components = sorted({str(row["component_id"]) for row in records})
    if components != expected_components:
        raise ContractValidationError(
            "Loaded objective diagnostic continuation differs from step history"
        )
    if not isinstance(diagnostics["acos_diagnostic_completed"], bool) or not isinstance(
        diagnostics["memory_module_diagnostic_completed"], bool
    ):
        raise ContractValidationError(
            "Loaded bounded diagnostic completion flags are malformed"
        )
    coverage = diagnostics["stage_gradient_module_coverage"]
    executed = diagnostics["executed_gradient_roots"]
    valid_roots = {item.value for item in BatchRootType}
    if (
        not isinstance(coverage, Mapping)
        or any(key not in valid_roots for key in coverage)
        or any(
            not isinstance(names, list)
            or names != sorted(set(names))
            or any(not isinstance(name, str) or not name for name in names)
            for names in coverage.values()
        )
        or not isinstance(executed, list)
        or executed != sorted(set(executed))
        or any(root not in valid_roots for root in executed)
    ):
        raise ContractValidationError(
            "Loaded gradient coverage continuation is malformed"
        )
    initial = value.get("initial_boundary")
    initial_fields = {
        "initial_parameter_digest",
        "initial_full_trainable_state_digest",
        "initial_full_checkpoint_model_state_digest",
        "initial_full_optimizer_state_digest",
        "initial_scheduler_state",
        "initial_rng_state",
        "initial_sampler_state",
    }
    if not isinstance(initial, Mapping) or set(initial) != initial_fields:
        raise ContractValidationError(
            "Loaded validation initial boundary is not exact"
        )
    return value


def _stability_checkpoint_root(arguments: argparse.Namespace) -> Path:
    return (
        arguments.output.parent.parent
        / ".m2e-stability-checkpoints"
        / arguments.run_id
    )


def _is_lower_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and value == value.lower()
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_migration_relative_path(value: object, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or value.startswith("/")
        or value.endswith("/")
        or any(part in {"", ".", ".."} for part in value.split("/"))
        or ":" in value.split("/", 1)[0]
        or any(ord(character) < 32 or ord(character) == 127 for character in value)
    ):
        raise ContractValidationError(f"{label} is not a canonical relative path")
    return value


def _validate_stability_migration_attestation(
    value: object,
    *,
    selected_checkpoint: Mapping[str, object],
    target_run_id: str,
) -> Mapping[str, object]:
    required = {
        "format_id",
        "migration_policy_id",
        "source_git_commit_sha",
        "target_git_commit_sha",
        "source_to_target_git_diff",
        "source_checkpoint",
        "target_checkpoint",
        "rank_state_migration",
        "scientific_state_changed",
        "pretraining_optimizer_steps_executed",
        "canonical_payload_sha256",
        "canonical_payload_sha256_scheme",
    }
    if not isinstance(value, Mapping) or set(value) != required:
        raise ContractValidationError(
            "Stability checkpoint migration attestation is malformed"
        )
    attestation = dict(value)
    claimed_digest = attestation.get("canonical_payload_sha256")
    digest_input = dict(attestation)
    digest_input["canonical_payload_sha256"] = None
    source_git = attestation.get("source_git_commit_sha")
    target_git = attestation.get("target_git_commit_sha")
    if (
        attestation.get("format_id")
        != STABILITY_CHECKPOINT_MIGRATION_ATTESTATION_FORMAT_ID
        or attestation.get("migration_policy_id")
        != STABILITY_CHECKPOINT_MIGRATION_POLICY_ID
        or attestation.get("canonical_payload_sha256_scheme")
        != CANONICAL_PAYLOAD_SCHEME
        or not _is_lower_sha256(claimed_digest)
        or claimed_digest != hashlib.sha256(_canonical_bytes(digest_input)).hexdigest()
        or not isinstance(source_git, str)
        or len(source_git) != 40
        or source_git != source_git.lower()
        or any(character not in "0123456789abcdef" for character in source_git)
        or not isinstance(target_git, str)
        or len(target_git) != 40
        or target_git != target_git.lower()
        or any(character not in "0123456789abcdef" for character in target_git)
        or source_git == target_git
        or attestation.get("scientific_state_changed") is not False
        or attestation.get("pretraining_optimizer_steps_executed") != 0
    ):
        raise ContractValidationError(
            "Stability checkpoint migration attestation is malformed"
        )

    git_diff = attestation.get("source_to_target_git_diff")
    git_diff_fields = {
        "scheme",
        "source_is_ancestor_of_target",
        "changed_paths",
        "allowed_changed_paths",
        "diff_sha256",
        "diff_size_bytes",
        "frozen_checkpoint_schema_config_model_objective_and_data_modules_changed",
    }
    if not isinstance(git_diff, Mapping) or set(git_diff) != git_diff_fields:
        raise ContractValidationError("Stability migration Git-diff evidence is malformed")
    changed_paths = git_diff.get("changed_paths")
    allowed_paths = git_diff.get("allowed_changed_paths")
    if (
        git_diff.get("scheme") != "git_binary_diff_raw_stdout_sha256_v1"
        or git_diff.get("source_is_ancestor_of_target") is not True
        or not isinstance(changed_paths, list)
        or not changed_paths
        or changed_paths != sorted(set(changed_paths))
        or any(not isinstance(path, str) for path in changed_paths)
        or not set(changed_paths).issubset(
            STABILITY_CHECKPOINT_MIGRATION_ALLOWED_CHANGED_PATHS
        )
        or allowed_paths
        != sorted(STABILITY_CHECKPOINT_MIGRATION_ALLOWED_CHANGED_PATHS)
        or not _is_lower_sha256(git_diff.get("diff_sha256"))
        or isinstance(git_diff.get("diff_size_bytes"), bool)
        or not isinstance(git_diff.get("diff_size_bytes"), int)
        or int(git_diff["diff_size_bytes"]) <= 0
        or git_diff.get(
            "frozen_checkpoint_schema_config_model_objective_and_data_modules_changed"
        )
        is not False
    ):
        raise ContractValidationError("Stability migration Git-diff evidence is malformed")

    checkpoint_fields = {
        "checkpoint_root_repository_relative_path",
        "run_id",
        "completed_global_steps",
        "checkpoint_id",
        "manifest_relative_path",
        "manifest_sha256",
    }
    source = attestation.get("source_checkpoint")
    target = attestation.get("target_checkpoint")
    if (
        not isinstance(source, Mapping)
        or set(source) != checkpoint_fields
        or not isinstance(target, Mapping)
        or set(target) != checkpoint_fields
    ):
        raise ContractValidationError(
            "Stability migration checkpoint bindings are malformed"
        )
    for checkpoint, label in ((source, "source"), (target, "target")):
        _validate_migration_relative_path(
            checkpoint.get("checkpoint_root_repository_relative_path"),
            label=f"Stability migration {label} checkpoint root",
        )
        _validate_migration_relative_path(
            checkpoint.get("manifest_relative_path"),
            label=f"Stability migration {label} manifest path",
        )
        if (
            not isinstance(checkpoint.get("run_id"), str)
            or not checkpoint.get("run_id")
            or not isinstance(checkpoint.get("checkpoint_id"), str)
            or not checkpoint.get("checkpoint_id")
            or isinstance(checkpoint.get("completed_global_steps"), bool)
            or not isinstance(checkpoint.get("completed_global_steps"), int)
            or int(checkpoint["completed_global_steps"]) <= 0
            or not _is_lower_sha256(checkpoint.get("manifest_sha256"))
        ):
            raise ContractValidationError(
                "Stability migration checkpoint bindings are malformed"
            )
    if (
        target.get("run_id") != target_run_id
        or any(
            target.get(field) != selected_checkpoint.get(field)
            for field in (
                "completed_global_steps",
                "checkpoint_id",
                "manifest_relative_path",
                "manifest_sha256",
            )
        )
        or source.get("completed_global_steps")
        != target.get("completed_global_steps")
        or "-migrated-" not in str(target.get("checkpoint_id"))
    ):
        raise ContractValidationError(
            "Migration attestation differs from the selected target checkpoint"
        )

    rank_rows = attestation.get("rank_state_migration")
    saved_topology = selected_checkpoint.get("saved_topology")
    world_size = (
        saved_topology.get("world_size")
        if isinstance(saved_topology, Mapping)
        else None
    )
    row_fields = {
        "rank",
        "source_rank_shard_sha256",
        "target_rank_shard_sha256",
        "scientific_state_boundary_sha256",
        "source_and_target_scientific_state_equal",
        "collective_payload_bound",
    }
    bound_fields = {
        "policy_id",
        "maximum_bytes",
        "canonical_size_bytes",
        "label",
    }

    def migration_rank_row_is_valid(row: object) -> bool:
        if not isinstance(row, Mapping) or set(row) != row_fields:
            return False
        bound = row.get("collective_payload_bound")
        if (
            not isinstance(bound, Mapping)
            or set(bound) != bound_fields
            or bound.get("policy_id")
            != "canonical_json_per_rank_payload_maximum_v1"
            or bound.get("maximum_bytes") != COLLECTIVE_JSON_PAYLOAD_BYTES_MAXIMUM
            or bound.get("label")
            != "stability_checkpoint_migration_rank_binding"
            or isinstance(bound.get("canonical_size_bytes"), bool)
            or not isinstance(bound.get("canonical_size_bytes"), int)
            or int(bound["canonical_size_bytes"]) != len(_canonical_bytes(row))
            or int(bound["canonical_size_bytes"])
            > COLLECTIVE_JSON_PAYLOAD_BYTES_MAXIMUM
        ):
            return False
        return (
            row.get("source_and_target_scientific_state_equal") is True
            and _is_lower_sha256(row.get("source_rank_shard_sha256"))
            and _is_lower_sha256(row.get("target_rank_shard_sha256"))
            and _is_lower_sha256(row.get("scientific_state_boundary_sha256"))
        )

    if (
        isinstance(world_size, bool)
        or not isinstance(world_size, int)
        or world_size <= 0
        or not isinstance(rank_rows, list)
        or len(rank_rows) != world_size
        or any(not migration_rank_row_is_valid(row) for row in rank_rows)
        or [row.get("rank") for row in rank_rows] != list(range(world_size))
    ):
        raise ContractValidationError(
            "Stability migration rank-state evidence is malformed"
        )
    return attestation


def _discover_stability_checkpoint(
    checkpoint_root: Path,
    *,
    run_id: str,
    optimizer_steps: int,
) -> Mapping[str, object] | None:
    manifest_dir = checkpoint_root / "manifests"
    if not manifest_dir.exists():
        return None
    candidates: list[Mapping[str, object]] = []
    for path in sorted(manifest_dir.glob("*.json")):
        manifest, raw_sha256 = _load_distributed_checkpoint_manifest(path)
        progress = manifest.get("progress")
        if (
            manifest.get("run_id") != run_id
            or not isinstance(progress, Mapping)
            or isinstance(progress.get("global_step"), bool)
            or not isinstance(progress.get("global_step"), int)
            or not 0 < int(progress["global_step"]) <= optimizer_steps
        ):
            raise ContractValidationError(
                "Stability checkpoint discovery found an incompatible manifest"
            )
        candidates.append(
            {
                "completed_global_steps": int(progress["global_step"]),
                "checkpoint_id": manifest.get("checkpoint_id"),
                "manifest_relative_path": path.relative_to(
                    checkpoint_root
                ).as_posix(),
                "manifest_sha256": raw_sha256,
                "saved_topology": manifest.get("topology"),
            }
        )
    if not candidates:
        return None
    selected = dict(max(
        candidates,
        key=lambda row: (
            int(row["completed_global_steps"]),
            str(row["checkpoint_id"]),
        ),
    ))
    attestation_path = checkpoint_root / "migration-attestation.json"
    checkpoint_id = str(selected["checkpoint_id"])
    if "-migrated-" in checkpoint_id and attestation_path.exists():
        try:
            attestation = json.loads(attestation_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ContractValidationError(
                "Stability checkpoint migration attestation cannot be reopened"
            ) from error
        attestation = _validate_stability_migration_attestation(
            attestation,
            selected_checkpoint=selected,
            target_run_id=run_id,
        )
        claimed_digest = attestation["canonical_payload_sha256"]
        selected["migration_attestation"] = {
            "checkpoint_relative_path": "migration-attestation.json",
            "file_sha256": _sha256(attestation_path),
            "canonical_payload_sha256": claimed_digest,
            "payload": dict(attestation),
        }
    elif "-migrated-" in checkpoint_id:
        raise ContractValidationError(
            "Migrated stability checkpoint lacks its immutable attestation"
        )
    else:
        selected["migration_attestation"] = None
    return selected


def _stability_migration_git_attestation(
    *, source_git_commit_sha: str, target_git_commit_sha: str
) -> Mapping[str, object]:
    for value, label in (
        (source_git_commit_sha, "source"),
        (target_git_commit_sha, "target"),
    ):
        if (
            len(value) != 40
            or value != value.lower()
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ContractValidationError(
                f"Stability migration {label} Git commit is malformed"
            )
    if source_git_commit_sha == target_git_commit_sha:
        raise ContractValidationError(
            "Stability checkpoint migration requires distinct Git commits"
        )
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", source_git_commit_sha, target_git_commit_sha],
        cwd=ROOT,
        check=False,
    )
    if ancestor.returncode != 0:
        raise ContractValidationError(
            "Stability migration source is not an ancestor of the target"
        )
    changed_process = subprocess.run(
        [
            "git",
            "diff",
            "--name-only",
            "--diff-filter=ACDMRTUXB",
            source_git_commit_sha,
            target_git_commit_sha,
            "--",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    changed_paths = tuple(
        sorted(line for line in changed_process.stdout.splitlines() if line)
    )
    if not changed_paths or not set(changed_paths).issubset(
        STABILITY_CHECKPOINT_MIGRATION_ALLOWED_CHANGED_PATHS
    ):
        raise ContractValidationError(
            "Stability migration changes files outside the evidence/tooling allowlist"
        )
    diff_process = subprocess.run(
        [
            "git",
            "diff",
            "--binary",
            "--no-ext-diff",
            source_git_commit_sha,
            target_git_commit_sha,
            "--",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return {
        "scheme": "git_binary_diff_raw_stdout_sha256_v1",
        "source_is_ancestor_of_target": True,
        "changed_paths": list(changed_paths),
        "allowed_changed_paths": sorted(
            STABILITY_CHECKPOINT_MIGRATION_ALLOWED_CHANGED_PATHS
        ),
        "diff_sha256": hashlib.sha256(diff_process.stdout).hexdigest(),
        "diff_size_bytes": len(diff_process.stdout),
        "frozen_checkpoint_schema_config_model_objective_and_data_modules_changed": (
            False
        ),
    }


def _stability_migration_source_binding(
    arguments: argparse.Namespace,
) -> Mapping[str, object]:
    checkpoint_root = arguments.stability_migration_source_checkpoint_root
    assert checkpoint_root is not None
    relative_path = _validate_migration_relative_path(
        arguments.stability_migration_source_manifest_relative_path,
        label="Stability migration source manifest path",
    )
    manifest_path = (checkpoint_root / relative_path).resolve()
    try:
        manifest_path.relative_to(checkpoint_root.resolve())
    except ValueError as error:
        raise ContractValidationError(
            "Stability migration source manifest escapes its checkpoint root"
        ) from error
    manifest, raw_sha256 = _load_distributed_checkpoint_manifest(manifest_path)
    progress = manifest.get("progress")
    source_mismatches: list[str] = []
    for label, observed, expected in (
        (
            "manifest_sha256",
            raw_sha256,
            arguments.stability_migration_source_manifest_sha256,
        ),
        (
            "run_id",
            manifest.get("run_id"),
            arguments.stability_migration_source_run_id,
        ),
        (
            "checkpoint_id",
            manifest.get("checkpoint_id"),
            arguments.stability_migration_source_checkpoint_id,
        ),
    ):
        if observed != expected:
            source_mismatches.append(label)
    if not isinstance(progress, Mapping):
        source_mismatches.append("progress")
    else:
        for field, expected in (
            ("global_step", arguments.optimizer_steps),
            ("optimizer_step", arguments.optimizer_steps),
            ("scheduler_step", arguments.optimizer_steps),
            ("epoch_or_pass", 0),
            ("gradient_accumulation_position", 0),
        ):
            if progress.get(field) != expected:
                source_mismatches.append(f"progress.{field}")
    if source_mismatches:
        raise ContractValidationError(
            "Stability migration source checkpoint binding differs: "
            + ", ".join(source_mismatches)
        )
    frozen_identity = manifest.get("frozen_identity")
    training_identity = (
        frozen_identity.get("training_checkpoint_identity")
        if isinstance(frozen_identity, Mapping)
        else None
    )
    source_git_identity = (
        training_identity.get("git")
        if isinstance(training_identity, Mapping)
        else None
    )
    git_mismatches: list[str] = []
    if not isinstance(frozen_identity, Mapping):
        git_mismatches.append("frozen_identity")
    elif not isinstance(training_identity, Mapping):
        git_mismatches.append("frozen_identity.training_checkpoint_identity")
    elif not isinstance(source_git_identity, Mapping):
        git_mismatches.append("frozen_identity.training_checkpoint_identity.git")
    else:
        if (
            source_git_identity.get("commit_sha")
            != arguments.stability_migration_source_git_commit_sha
        ):
            git_mismatches.append(
                "frozen_identity.training_checkpoint_identity.git.commit_sha"
            )
        if source_git_identity.get("dirty") is not False:
            git_mismatches.append(
                "frozen_identity.training_checkpoint_identity.git.dirty"
            )
    if git_mismatches:
        raise ContractValidationError(
            "Stability migration source Git identity differs: "
            + ", ".join(git_mismatches)
        )
    return {
        "completed_global_steps": int(progress["global_step"]),
        "checkpoint_id": str(manifest["checkpoint_id"]),
        "manifest_relative_path": relative_path,
        "manifest_sha256": raw_sha256,
        "saved_topology": manifest.get("topology"),
        "migration_attestation": None,
    }


def _stability_migration_state_boundary(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: object,
    sampler_state: Mapping[str, object],
    ownership_state: Mapping[str, object],
    state_cache: Mapping[PersistenceStreamKey, CachedPersistenceState],
    topology: CheckpointTopology,
    rank: int,
) -> Mapping[str, object]:
    checkpoint_model_state, _identity = _checkpoint_model_state(model)
    value = {
        "full_trainable_state_digest": _full_tensor_state_digest(
            {
                name: parameter
                for name, parameter in model.named_parameters()
                if parameter.requires_grad
            },
            state_kind="model_trainable_parameters",
        ),
        "full_checkpoint_model_state_digest": _full_tensor_state_digest(
            checkpoint_model_state,
            state_kind="checkpoint_mutable_model_state",
        ),
        "full_optimizer_state_digest": _full_tensor_state_digest(
            optimizer.state_dict(), state_kind="optimizer_state"
        ),
        "scheduler_state_sha256": canonical_sha256(scheduler.state_dict()),
        "rng_state": distributed_rank_local_rng_state_digest(
            capture_rng_state(), topology=topology, rank=rank
        ),
        "sampler_state_sha256": canonical_sha256(sampler_state),
        "ownership_state_sha256": canonical_sha256(ownership_state),
        "state_cache": _stability_restart_cache_rows(state_cache),
    }
    return {
        **value,
        "canonical_boundary_sha256": canonical_sha256(value),
    }


def _stability_restart_cache_rows(
    state_cache: Mapping[PersistenceStreamKey, CachedPersistenceState],
) -> list[Mapping[str, object]]:
    """Canonical rank-local persistence state at a restart boundary."""

    return [
        {
            "persistence_stream_key": key.canonical_payload(),
            "current_cursor": cached.current_cursor,
            "last_chronological_index": cached.chronological_index,
            "canonical_singular_snapshot_sha256": hashlib.sha256(
                cached.canonical_snapshot
            ).hexdigest(),
            "canonical_singular_snapshot_size_bytes": len(
                cached.canonical_snapshot
            ),
        }
        for key, cached in sorted(state_cache.items())
    ]


def _prune_superseded_stability_checkpoints(
    checkpoint_root: Path,
    *,
    run_id: str,
    retained_manifest_relative_path: str,
    active_restart_source_manifest_relative_path: str | None = None,
) -> int:
    """Retain the latest closure plus the source loaded by this process."""

    root = checkpoint_root.resolve()
    retained = (root / retained_manifest_relative_path).resolve()
    try:
        retained.relative_to(root)
    except ValueError as error:
        raise ContractValidationError(
            "Retained stability checkpoint escapes its root"
        ) from error
    if not retained.is_file():
        raise ContractValidationError("Retained stability checkpoint is missing")
    preserved_paths = {retained}
    if active_restart_source_manifest_relative_path is not None:
        source = (root / active_restart_source_manifest_relative_path).resolve()
        try:
            source.relative_to(root)
        except ValueError as error:
            raise ContractValidationError(
                "Active restart source checkpoint escapes its root"
            ) from error
        if not source.is_file():
            raise ContractValidationError(
                "Active restart source checkpoint is missing"
            )
        preserved_paths.add(source)

    def referenced_artifacts(
        manifest: Mapping[str, object], *, label: str
    ) -> tuple[Path, ...]:
        entries = manifest.get("rank_entries")
        if not isinstance(entries, list):
            raise ContractValidationError(
                f"{label} stability checkpoint rank entries are malformed"
            )
        referenced: list[Path] = []
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise ContractValidationError(
                    f"{label} stability checkpoint rank entry is malformed"
                )
            for field in (
                "shard",
                "world_ledger_snapshot",
                "world_ledger_archive",
            ):
                binding = entry.get(field)
                if not isinstance(binding, Mapping) or not isinstance(
                    binding.get("checkpoint_relative_path"), str
                ):
                    raise ContractValidationError(
                        f"{label} stability checkpoint binding is malformed"
                    )
                candidate = (
                    root / str(binding["checkpoint_relative_path"])
                ).resolve()
                try:
                    candidate.relative_to(root)
                except ValueError as error:
                    raise ContractValidationError(
                        f"{label} stability checkpoint artifact escapes its root"
                    ) from error
                if not candidate.is_file():
                    raise ContractValidationError(
                        f"{label} stability checkpoint artifact is missing"
                    )
                referenced.append(candidate)
        if len(set(referenced)) != len(referenced):
            raise ContractValidationError(
                f"{label} stability checkpoint reuses an artifact path"
            )
        return tuple(referenced)

    retained_manifest, _retained_raw_sha256 = (
        _load_distributed_checkpoint_manifest(retained)
    )
    if retained_manifest.get("run_id") != run_id:
        raise ContractValidationError("Retained stability checkpoint belongs to another run")
    retained_progress = retained_manifest.get("progress")
    if (
        not isinstance(retained_progress, Mapping)
        or isinstance(retained_progress.get("global_step"), bool)
        or not isinstance(retained_progress.get("global_step"), int)
    ):
        raise ContractValidationError("Retained stability checkpoint progress is malformed")
    retained_artifacts = set(
        referenced_artifacts(retained_manifest, label="Retained")
    )
    preserved_artifacts = set(retained_artifacts)
    for preserved_path in sorted(preserved_paths - {retained}):
        preserved_manifest, _preserved_raw_sha256 = (
            _load_distributed_checkpoint_manifest(preserved_path)
        )
        if preserved_manifest.get("run_id") != run_id:
            raise ContractValidationError(
                "Active restart source checkpoint belongs to another run"
            )
        source_artifacts = set(
            referenced_artifacts(preserved_manifest, label="Active restart source")
        )
        if preserved_artifacts.intersection(source_artifacts):
            raise ContractValidationError(
                "Preserved stability checkpoints overlap artifact paths"
            )
        preserved_artifacts.update(source_artifacts)

    superseded: list[tuple[Path, tuple[Path, ...]]] = []
    for manifest_path in sorted((root / "manifests").glob("*.json")):
        if manifest_path.resolve() in preserved_paths:
            continue
        manifest, _raw_sha256 = _load_distributed_checkpoint_manifest(manifest_path)
        if manifest.get("run_id") != run_id:
            raise ContractValidationError(
                "Stability checkpoint retention encountered another run"
            )
        progress = manifest.get("progress")
        if (
            not isinstance(progress, Mapping)
            or isinstance(progress.get("global_step"), bool)
            or not isinstance(progress.get("global_step"), int)
            or int(progress["global_step"])
            > int(retained_progress["global_step"])
        ):
            raise ContractValidationError(
                "Superseded stability checkpoint progress is invalid"
            )
        referenced = referenced_artifacts(manifest, label="Superseded")
        if preserved_artifacts.intersection(referenced):
            raise ContractValidationError(
                "Superseded stability checkpoint overlaps a preserved checkpoint"
            )
        superseded.append((manifest_path, referenced))

    # Withdraw publication first.  A crash can leave harmless orphan files,
    # but must never leave a complete manifest pointing at partially deleted
    # artifacts.
    for manifest_path, _referenced in superseded:
        manifest_path.unlink()
    if superseded:
        _fsync_checkpoint_parent(superseded[0][0])
    for _manifest_path, referenced in superseded:
        for candidate in referenced:
            candidate.unlink()
            _fsync_checkpoint_parent(candidate)
    return len(superseded)


def _logical_checkpoint_topology(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ContractValidationError("Checkpoint topology is malformed")
    required = {
        "world_size",
        "node_count",
        "processes_per_node",
        "backend",
        "device_type",
        "execution_environment",
        "pbs",
        "placements",
    }
    if set(value) != required:
        raise ContractValidationError("Checkpoint topology fields are not exact")
    return {
        key: value[key]
        for key in (
            "world_size",
            "node_count",
            "processes_per_node",
            "backend",
            "device_type",
            "execution_environment",
            "placements",
        )
    }


def _stability_checkpoint_attempt_id(completed_global_steps: int) -> str:
    raw_attempt = os.environ.get("PBS_JOBID", f"local-{os.getpid()}").split(".", 1)[0]
    attempt = re.sub(r"[^A-Za-z0-9._-]", "-", raw_attempt).strip(".-")
    if not attempt:
        raise ContractValidationError("Stability checkpoint attempt ID is empty")
    return f"step-{completed_global_steps:06d}-attempt-{attempt}"


def _progress_journal_path(output: Path) -> Path:
    return output.with_name(f"{output.stem}.progress.jsonl")


def _append_progress_journal(
    path: Path,
    payload: Mapping[str, object],
    *,
    previous_record_sha256: str | None,
) -> str:
    record: dict[str, object] = {
        **dict(payload),
        "format_id": M2E_PROGRESS_JOURNAL_FORMAT_ID,
        "digest_scheme": M2E_PROGRESS_RECORD_DIGEST_SCHEME,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "previous_record_sha256": previous_record_sha256,
        "record_sha256": None,
    }
    record["record_sha256"] = canonical_sha256(record)
    encoded = (
        json.dumps(
            record,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "xb" if previous_record_sha256 is None else "ab"
    try:
        with path.open(mode) as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as error:
        raise ContractValidationError("M2E progress journal publication failed") from error
    return str(record["record_sha256"])


def _ownership_checkpoint_state(
    catalogs: Mapping[str, PreparedCatalog],
    *,
    world_size: int,
    catalog_digests: Mapping[str, str],
) -> Mapping[str, object]:
    stream_keys = tuple(
        sorted(
            {
                sample.persistence_stream_key
                for catalog in catalogs.values()
                for sample in catalog.global_refs
            }
        )
    )
    owner_rows = [
        {
            "persistence_stream_key": key.canonical_payload(),
            "owner_rank": stable_owner_rank(
                key, world_size=world_size, owner_seed=OWNER_SEED
            ),
        }
        for key in stream_keys
    ]
    return {
        "persistence_stream_policy_id": PERSISTENCE_STREAM_POLICY_ID,
        "ownership_policy_id": OWNER_RANK_SCHEME,
        "owner_seed": OWNER_SEED,
        "order_seed": ORDER_SEED,
        "world_size": world_size,
        "catalog_digests": dict(sorted(catalog_digests.items())),
        "stream_owners": owner_rows,
        "stream_owner_assignment_digest": (
            persistence_stream_owner_assignment_digest(owner_rows)
        ),
    }


def _world_ledger_capacity_summary(
    snapshot: bytes, *, ledger_config: object, device: torch.device
) -> Mapping[str, object]:
    batch = load_world_ledger_snapshot(snapshot, ledger_config, device=device)
    rows: list[dict[str, object]] = []
    approach_fraction = 0.80
    for state in batch.states:
        capacity = int(state.slot_valid.numel())
        threshold = int(math.ceil(capacity * approach_fraction))
        valid_slots = int(state.slot_valid.to(torch.int64).sum().item())
        valid_hypotheses = state.hypothesis_valid
        nonterminated_hypotheses = valid_hypotheses & (
            state.lifecycle != int(HypothesisLifecycleCode.TERMINATED)
        )
        nonterminated_slots = int(nonterminated_hypotheses.any(dim=1).sum().item())
        terminated_hypotheses = int(
            (
                valid_hypotheses
                & (state.lifecycle == int(HypothesisLifecycleCode.TERMINATED))
            )
            .sum()
            .item()
        )
        generations = state.slot_generation.detach().to(torch.int64)
        maximum_generation = int(generations.max().item()) if generations.numel() else 0
        archive_keys = tuple(
            (item.dense_slot_index, item.slot_generation, item.entity_uid)
            for item in state.retired_entities
        )
        if len(archive_keys) != len(set(archive_keys)):
            raise ContractValidationError("World Ledger retired archive identity repeats")
        if state.retired_generation_count != len(state.retired_entities):
            raise ContractValidationError("World Ledger retired archive count differs")
        approaches = nonterminated_slots >= threshold
        if nonterminated_slots > capacity or approaches:
            raise ContractValidationError(
                "World Ledger nonterminated demand reached the M=512 owner-review gate"
            )
        rows.append(
            {
                "dataset_id": state.dataset_id,
                "split": state.split,
                "sequence_uid": state.sequence_uid,
                "step_index": state.step_index,
                "world_slot_capacity": capacity,
                "approach_fraction": approach_fraction,
                "approach_threshold_slots": threshold,
                "valid_slot_count": valid_slots,
                "nonterminated_slot_count": nonterminated_slots,
                "headroom_to_capacity": capacity - nonterminated_slots,
                "headroom_to_approach_threshold": threshold - nonterminated_slots,
                "approaches_capacity": approaches,
                "valid_hypothesis_count": int(valid_hypotheses.sum().item()),
                "terminated_hypothesis_count": terminated_hypotheses,
                "retired_generation_count": state.retired_generation_count,
                "retired_archive_entity_count": len(state.retired_entities),
                "slot_reuse_count": state.slot_reuse_count,
                "maximum_slot_generation": maximum_generation,
                "support_evidence_lineage_count": len(
                    state.support_graph.evidence_lineage
                ),
                "support_association_edge_count": len(
                    state.support_graph.association_edges
                ),
                "support_update_event_count": len(state.support_graph.update_events),
                "consumed_evidence_uid_count": len(state.consumed_evidence_uids),
                "generation_safe_archive_identity_unique": True,
            }
        )
    return {
        "sequences": rows,
        "sequence_count": len(rows),
        "maximum_nonterminated_slot_count": max(
            (int(row["nonterminated_slot_count"]) for row in rows), default=0
        ),
        "minimum_headroom_to_capacity": min(
            (int(row["headroom_to_capacity"]) for row in rows), default=512
        ),
        "approaching_sequence_count": sum(
            int(bool(row["approaches_capacity"])) for row in rows
        ),
        "total_retired_archive_entities": sum(
            int(row["retired_archive_entity_count"]) for row in rows
        ),
        "total_slot_reuse_count": sum(int(row["slot_reuse_count"]) for row in rows),
        "maximum_slot_generation": max(
            (int(row["maximum_slot_generation"]) for row in rows), default=0
        ),
        "capacity_gate": "pass",
    }


def _optimizer_summary(optimizer: torch.optim.Optimizer) -> Mapping[str, object]:
    state = optimizer.state_dict()
    tensors: list[tuple[str, torch.Tensor]] = []

    def visit(value: object, prefix: str) -> object:
        if isinstance(value, torch.Tensor):
            tensors.append((prefix, value))
            return {"tensor": prefix, "shape": list(value.shape), "dtype": str(value.dtype)}
        if isinstance(value, Mapping):
            return {
                str(key): visit(item, f"{prefix}.{key}")
                for key, item in sorted(value.items(), key=lambda item: str(item[0]))
            }
        if isinstance(value, (tuple, list)):
            return [visit(item, f"{prefix}.{index}") for index, item in enumerate(value)]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        raise ContractValidationError("Optimizer state contains unsupported diagnostic value")

    structure = visit(state, "optimizer")
    return {
        "structure_digest": canonical_sha256(structure),
        "sampled_tensor_summary": _numeric_tensor_summary(tensors),
    }


def _full_tensor_state_digest(value: object, *, state_kind: str) -> Mapping[str, object]:
    """Hash every tensor byte in bounded mutable state without retaining copies."""

    tensor_count = 0
    tensor_bytes = 0

    def visit(item: object, path: str) -> object:
        nonlocal tensor_count, tensor_bytes
        if isinstance(item, torch.Tensor):
            tensor = item.detach().contiguous().cpu()
            # A scalar optimizer step is a legitimate 0-D tensor.  Flatten the
            # storage view before reinterpreting bytes so both scalar and
            # higher-rank state use the same complete raw-byte policy.
            raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
            tensor_count += 1
            tensor_bytes += len(raw)
            return {
                "path": path,
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
                "raw_tensor_sha256": hashlib.sha256(raw).hexdigest(),
                "size_bytes": len(raw),
            }
        if isinstance(item, Mapping):
            return {
                str(key): visit(nested, f"{path}.{key}")
                for key, nested in sorted(item.items(), key=lambda pair: str(pair[0]))
            }
        if isinstance(item, (tuple, list)):
            return [visit(nested, f"{path}.{index}") for index, nested in enumerate(item)]
        if isinstance(item, (str, int, float, bool)) or item is None:
            return item
        raise ContractValidationError(
            f"Unsupported value in full {state_kind} digest: {type(item).__name__}"
        )

    structure = visit(value, state_kind)
    return {
        "scheme": "canonical_structure_with_every_tensor_full_raw_bytes_sha256_v1",
        "state_kind": state_kind,
        "canonical_sha256": canonical_sha256(structure),
        "tensor_count": tensor_count,
        "tensor_bytes": tensor_bytes,
        "full_tensor_scan_performed": True,
        "frozen_siglip_parameter_bytes_included": False,
    }


def _checkpoint_model_state(
    model: nn.Module,
) -> tuple[Mapping[str, torch.Tensor], Mapping[str, object]]:
    state = model.state_dict()
    trainable = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    frozen = {
        name for name, parameter in model.named_parameters() if not parameter.requires_grad
    }
    if not frozen or any(
        not name.startswith("local_encoders.camera.backbone.") for name in frozen
    ):
        raise ContractValidationError(
            "Checkpoint may exclude only pinned frozen SigLIP2 backbone parameters"
        )
    buffers = {name for name, _buffer in model.named_buffers()}
    state_keys = set(state)
    persistent_buffers = buffers & state_keys
    nonpersistent_buffers = buffers - state_keys
    if any(
        not name.startswith("local_encoders.camera.backbone.")
        for name in nonpersistent_buffers
    ):
        raise ContractValidationError(
            "Checkpoint may exclude only reconstructible non-persistent "
            "SigLIP2 backbone buffers"
        )
    included = trainable | persistent_buffers
    if state_keys != trainable | frozen | persistent_buffers:
        raise ContractValidationError("Model state keys are not parameters/buffers exactly")
    filtered = {name: state[name] for name in sorted(included)}
    logical_bytes = sum(value.numel() * value.element_size() for value in filtered.values())
    if logical_bytes > CHECKPOINT_RANK_LOGICAL_BYTES_MAXIMUM:
        raise ContractValidationError(
            "Projected mutable rank checkpoint exceeds the bounded 8-GiB cap"
        )
    return filtered, {
        "encoding": (
            "all_trainable_parameters_plus_all_persistent_model_buffers_v1"
        ),
        "included_key_count": len(included),
        "included_key_set_sha256": canonical_sha256(sorted(included)),
        "excluded_reconstructible_frozen_parameter_key_count": len(frozen),
        "excluded_reconstructible_frozen_parameter_key_set_sha256": canonical_sha256(
            sorted(frozen)
        ),
        "excluded_reconstructible_nonpersistent_buffer_key_count": len(
            nonpersistent_buffers
        ),
        "excluded_reconstructible_nonpersistent_buffer_key_set_sha256": (
            canonical_sha256(sorted(nonpersistent_buffers))
        ),
        "logical_tensor_bytes": logical_bytes,
        "rank_logical_bytes_maximum": CHECKPOINT_RANK_LOGICAL_BYTES_MAXIMUM,
        "frozen_siglip_reconstruction_binding": {
            "model_id": SIGLIP2_MODEL_ID,
            "revision": SIGLIP2_REVISION,
            "weight_sha256": SIGLIP2_WEIGHT_SHA256,
            "weight_size_bytes": SIGLIP2_WEIGHT_SIZE_BYTES,
        },
    }


def _load_checkpoint_model_state(
    model: nn.Module,
    loaded_state: Mapping[str, object],
) -> Mapping[str, object]:
    expected, identity = _checkpoint_model_state(model)
    if set(loaded_state) != set(expected):
        raise ContractValidationError("Mutable checkpoint model-state key set differs")
    result = model.load_state_dict(loaded_state, strict=False)
    frozen = sorted(
        name for name, parameter in model.named_parameters() if not parameter.requires_grad
    )
    if sorted(result.missing_keys) != frozen or result.unexpected_keys:
        raise ContractValidationError(
            "Filtered checkpoint load did not exclude exactly frozen parameters"
        )
    return identity


def _rng_state_digest(
    state: Mapping[str, object] | None = None,
) -> Mapping[str, object]:
    state = capture_rng_state() if state is None else state

    def portable(value: object) -> object:
        if isinstance(value, torch.Tensor):
            raw = value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
            return {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "raw_sha256": hashlib.sha256(raw).hexdigest(),
            }
        if isinstance(value, Mapping):
            return {
                str(key): portable(item)
                for key, item in sorted(value.items(), key=lambda item: str(item[0]))
            }
        if isinstance(value, (tuple, list)):
            return [portable(item) for item in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        raise ContractValidationError("RNG diagnostic contains unsupported state")

    identity = portable(state)
    return {
        "scheme": "canonical_rng_envelope_with_raw_tensor_sha256_v1",
        "digest": canonical_sha256(identity),
    }


def _route_gradient_coverage(
    diagnostics: object,
    root_type: BatchRootType,
    *,
    globally_active_objective_ids: Sequence[str],
    global_input_channel_record_counts: Mapping[str, int],
    global_prior_state_sample_count: int,
    global_dynamic_evidence_count: int,
) -> Mapping[str, object]:
    route_inactive_prefixes = {
        BatchRootType.COOPERATIVE_PHYSICAL: (
            "local_encoders.trajectory.",
            "evidence_composer.trajectory.",
        ),
        BatchRootType.TRAJECTORY_NATIVE: (
            "local_encoders.camera.",
            "local_encoders.lidar.",
            "evidence_composer.physical.",
        ),
    }[root_type]
    active_objectives = frozenset(globally_active_objective_ids)
    expected_channel_fields = {
        "sample",
        "camera",
        "lidar",
        "trajectory",
        "map",
        "traffic_signal",
    }
    if (
        set(global_input_channel_record_counts) != expected_channel_fields
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in global_input_channel_record_counts.values()
        )
        or isinstance(global_prior_state_sample_count, bool)
        or not isinstance(global_prior_state_sample_count, int)
        or not 0
        <= global_prior_state_sample_count
        <= global_input_channel_record_counts["sample"]
        or isinstance(global_dynamic_evidence_count, bool)
        or not isinstance(global_dynamic_evidence_count, int)
        or global_dynamic_evidence_count < 0
    ):
        raise ContractValidationError(
            "Gradient coverage input/state availability evidence is invalid"
        )
    known_objectives = frozenset(
        (
            "masked_evidence_reconstruction",
            "full_partial_world_consistency",
            "cross_modal_local_consistency",
            "cross_agent_world_consistency",
            "temporal_world_prediction",
            "world_state_denoising",
            "evidence_support_consistency",
            "conflict_preservation",
            "evidence_strength_learning",
            "learned_uncertainty_nll",
            "world_detection",
            "semantic_classification",
            "tracking_persistence",
            "trajectory_forecasting",
        )
    )
    if not active_objectives <= known_objectives:
        raise ContractValidationError("Gradient coverage saw an unknown objective")
    inactive_objectives = known_objectives - active_objectives
    objective_inactive_prefixes = tuple(
        f"objectives.objectives.{objective_id}."
        for objective_id in sorted(inactive_objectives)
    )
    task_groups = {
        "detection_readout": (
            frozenset(("world_detection", "learned_uncertainty_nll")),
            (
                "task_heads.objectness.",
                "task_heads.center_residual.",
                "task_heads.dimensions.",
                "task_heads.orientation.",
            ),
        ),
        "semantic_readout": (
            frozenset(("semantic_classification",)),
            ("task_heads.semantic_projection.", "task_heads.semantic_classifier."),
        ),
        "tracking_readout": (
            frozenset(("tracking_persistence",)),
            (
                "task_heads.tracking_projection.",
                "task_heads.persistence.",
                "task_heads.lifecycle.",
            ),
        ),
        "forecasting_readout": (
            frozenset(("trajectory_forecasting",)),
            (
                "task_heads.time_basis_embedding.",
                "task_heads.horizon_projection.",
                "task_heads.forecast_decoder.",
                "task_heads.trajectory_mode.",
            ),
        ),
    }
    active_task_groups = tuple(
        name
        for name, (objective_ids, _prefixes) in task_groups.items()
        if objective_ids & active_objectives
    )
    inactive_task_prefixes = tuple(
        prefix
        for name, (_objective_ids, prefixes) in task_groups.items()
        if name not in active_task_groups
        for prefix in prefixes
    )
    if not active_task_groups:
        inactive_task_prefixes += ("task_heads.world_trunk.",)
    # Context-memory embeddings cross the explicit persistence boundary as
    # serialized ledger state.  They are not consumed by any current-step
    # objective, and the serialized state intentionally carries no autograd
    # graph into a later optimizer step.  Keep this exact persistence-only
    # trainable surface visible in the unused-gradient evidence rather than
    # misclassifying it as a failed active route.
    conditional_prefixes: list[str] = [
        "world_ledger.context_memory_update."
    ]
    channel_prefixes = {
        "camera": "local_encoders.camera.",
        "lidar": "local_encoders.lidar.",
        "trajectory": "local_encoders.trajectory.",
        "map": "local_encoders.map.",
        "traffic_signal": "local_encoders.traffic_signal.",
    }
    for channel, prefix in channel_prefixes.items():
        if global_input_channel_record_counts[channel] == 0:
            conditional_prefixes.append(prefix)
    if global_prior_state_sample_count == 0:
        conditional_prefixes.append("world_ledger.association.")
    if global_dynamic_evidence_count == 0:
        # Learned association scoring is entered only when at least one
        # aligned dynamic evidence item exists.  Context-only trajectory/map
        # occurrences still advance and persist the ledger, but cannot
        # exercise the score projections or dustbin/new-item heads.  Bind the
        # allowance to the exact post-alignment count rather than inferring it
        # from raw input records or the mere presence of prior state.
        conditional_prefixes.append("world_ledger.association.")
        conditional_prefixes.append(
            "evidence_composer.physical.heads."
            if root_type is BatchRootType.COOPERATIVE_PHYSICAL
            else "evidence_composer.trajectory.temporal_heads."
        )
    if "semantic_classification" not in active_objectives:
        conditional_prefixes.extend(
            (
                ("evidence_composer.physical.heads.semantic.",)
                if root_type is BatchRootType.COOPERATIVE_PHYSICAL
                else (
                    "evidence_composer.trajectory.temporal_heads.semantic.",
                    "evidence_composer.trajectory.scene_heads.semantic.",
                )
            )
        )
    elif root_type is BatchRootType.TRAJECTORY_NATIVE:
        # Trajectory scene semantics are retained in the M2C context-memory
        # record, but that context-only metadata is not an ancestor of the
        # current world/task semantic loss.  Temporal semantics remain active.
        conditional_prefixes.append(
            "evidence_composer.trajectory.scene_heads.semantic."
        )
    if "learned_uncertainty_nll" not in active_objectives:
        conditional_prefixes.extend(
            (
                ("evidence_composer.physical.heads.uncertainty.",)
                if root_type is BatchRootType.COOPERATIVE_PHYSICAL
                else (
                    "evidence_composer.trajectory.temporal_heads.uncertainty.",
                    "evidence_composer.trajectory.scene_heads.uncertainty.",
                )
            )
        )
    # These are exact, documented conditional sub-routes rather than required
    # participants in every otherwise-active objective/world update.
    # Association is differentiated only through the selected birth/update
    # weight that reaches a current loss ancestor.  Candidate masking, a
    # selected dustbin route, or a loss matched solely to a prior hypothesis
    # can therefore leave an individual scorer/updater branch outside the
    # exact graph even when aligned evidence and the containing objective are
    # globally present.  Likewise, a supervised semantic match can select a
    # prior hypothesis rather than one carrying the current composed semantic.
    # The independent active-graph union, post-DDP presence reconciliation,
    # and positive M2A/M2B/M2C module norms still prove the routes that did
    # participate and reject partial-rank or unknown unused parameters.
    # Geometry decoder terms execute only when selected evidence/world
    # geometry carries valid parameters.
    data_dependent_prefixes = [
        "world_ledger.association.evidence_projection.",
        "world_ledger.association.hypothesis_projection.",
        "world_ledger.association.pair_residual.",
        "world_ledger.association.new_head.",
        "world_ledger.association.dustbin_head.",
        "world_ledger.hypothesis_update.evidence_projection.",
        "world_ledger.hypothesis_update.slot_initialization.",
        "world_ledger.hypothesis_update.temporal_persistence.",
        "world_ledger.hypothesis_update.semantic_gate.",
        "world_ledger.hypothesis_update.belief_update.",
    ]
    if "semantic_classification" in active_objectives:
        data_dependent_prefixes.append(
            "evidence_composer.physical.heads.semantic."
            if root_type is BatchRootType.COOPERATIVE_PHYSICAL
            else "evidence_composer.trajectory.temporal_heads.semantic."
        )
    if "masked_evidence_reconstruction" in active_objectives:
        data_dependent_prefixes.append(
            "objectives.objectives.masked_evidence_reconstruction.geometry_decoder."
        )
    if "temporal_world_prediction" in active_objectives:
        data_dependent_prefixes.extend(
            (
                "objectives.objectives.temporal_world_prediction.precise_timing.",
                "objectives.objectives.temporal_world_prediction.ordinal_timing.",
                "objectives.objectives.temporal_world_prediction.geometry_predictor.",
            )
        )
    if "world_state_denoising" in active_objectives:
        data_dependent_prefixes.append(
            "objectives.objectives.world_state_denoising.geometry_decoder."
        )
    conditional_prefixes = list(
        dict.fromkeys(
            prefix
            for prefix in conditional_prefixes
            if prefix not in route_inactive_prefixes
        )
    )
    allowed_prefixes = (
        *route_inactive_prefixes,
        *conditional_prefixes,
        *data_dependent_prefixes,
        *objective_inactive_prefixes,
        *inactive_task_prefixes,
    )
    unused = tuple(diagnostics.globally_unused_parameters)
    allowed = tuple(
        name for name in unused if any(name.startswith(prefix) for prefix in allowed_prefixes)
    )
    unexpected = tuple(name for name in unused if name not in allowed)
    if diagnostics.partially_present_parameters:
        raise ContractValidationError(
            "DDP gradient presence differs across ranks for one synchronized route"
        )
    if unexpected:
        raise ContractValidationError(
            "Active route has unexpected globally unused trainable parameters: "
            + ", ".join(unexpected[:8])
        )
    return {
        "root_type": root_type.value,
        "globally_active_objective_ids": sorted(active_objectives),
        "globally_inactive_objective_ids": sorted(inactive_objectives),
        "expected_active_task_head_groups": list(active_task_groups),
        "global_input_channel_record_counts": dict(
            sorted(global_input_channel_record_counts.items())
        ),
        "global_prior_state_sample_count": global_prior_state_sample_count,
        "global_dynamic_evidence_count": global_dynamic_evidence_count,
        "route_inactive_allowed_prefixes": list(route_inactive_prefixes),
        "input_and_state_inactive_allowed_prefixes": conditional_prefixes,
        "data_dependent_inactive_allowed_prefixes": data_dependent_prefixes,
        "objective_and_task_inactive_allowed_prefixes": list(
            (*objective_inactive_prefixes, *inactive_task_prefixes)
        ),
        "route_inactive_parameters": list(allowed),
        "unexpected_globally_unused_parameters": [],
        "partially_present_parameters": [],
        "per_step_required_positive_gradient_module_groups": list(
            PER_STEP_REQUIRED_POSITIVE_GRADIENT_MODULE_GROUPS
        ),
        "stage_required_positive_gradient_module_groups": list(
            STAGE_REQUIRED_POSITIVE_GRADIENT_MODULE_GROUPS
        ),
        "stage_aggregated_selection_dependent_gradient_module_groups": list(
            STAGE_AGGREGATED_SELECTION_DEPENDENT_GRADIENT_MODULE_GROUPS
        ),
        "policy": (
            "resolved_objective_root_input_prior_dynamic_persistence_selection_match_data_dependent_per_step_and_stage_gradient_groups_v9"
        ),
    }


def _record_stage_gradient_module_coverage(
    module_gradients: Mapping[str, object],
    root_type: BatchRootType,
    stage_coverage: dict[BatchRootType, set[str]],
) -> None:
    """Require invariant per-step routes and retain selection-dependent coverage."""

    positive: set[str] = set()
    for module_name in STAGE_REQUIRED_POSITIVE_GRADIENT_MODULE_GROUPS:
        module_record = module_gradients.get(module_name)
        if not isinstance(module_record, Mapping):
            raise ContractValidationError(
                f"Active {root_type.value} route lacks {module_name} gradient accounting"
            )
        tensor_count = module_record.get("gradient_tensor_count")
        gradient_bytes = module_record.get("gradient_bytes")
        nonfinite = module_record.get("nonfinite_gradient_values")
        norm = module_record.get("gradient_l2_norm_fp32_accounting")
        if (
            isinstance(tensor_count, bool)
            or not isinstance(tensor_count, int)
            or tensor_count < 0
            or isinstance(gradient_bytes, bool)
            or not isinstance(gradient_bytes, int)
            or gradient_bytes < 0
            or isinstance(nonfinite, bool)
            or not isinstance(nonfinite, int)
            or nonfinite != 0
            or isinstance(norm, bool)
            or not isinstance(norm, (int, float))
            or not math.isfinite(float(norm))
            or float(norm) < 0.0
        ):
            raise ContractValidationError(
                f"Active {root_type.value} route has invalid {module_name} gradient accounting"
            )
        if tensor_count > 0 and gradient_bytes > 0 and float(norm) > 0.0:
            positive.add(module_name)
    missing_per_step = set(PER_STEP_REQUIRED_POSITIVE_GRADIENT_MODULE_GROUPS) - positive
    if missing_per_step:
        raise ContractValidationError(
            f"Active {root_type.value} route lacks finite nonzero per-step gradient "
            "coverage for required backbone module(s): "
            + ", ".join(sorted(missing_per_step))
        )
    stage_coverage.setdefault(root_type, set()).update(positive)


def _require_stage_gradient_module_coverage(
    stage_coverage: Mapping[BatchRootType, set[str]],
    executed_roots: Iterable[BatchRootType],
) -> None:
    """Fail unless every executed root exercises all backbone groups in-stage."""

    required = set(STAGE_REQUIRED_POSITIVE_GRADIENT_MODULE_GROUPS)
    roots = set(executed_roots)
    if not roots:
        raise ContractValidationError("Bounded stage executed no gradient-bearing root")
    for root_type in sorted(roots, key=lambda value: value.value):
        missing = required - set(stage_coverage.get(root_type, set()))
        if missing:
            raise ContractValidationError(
                f"Bounded {root_type.value} stage lacks finite nonzero aggregate "
                "gradient coverage for required backbone module(s): "
                + ", ".join(sorted(missing))
            )


def _route_input_channel_record_counts(batch: object | None) -> Mapping[str, int]:
    """Count canonical neural input channels that can activate trainable routes."""

    if batch is None:
        return {
            "sample": 0,
            "camera": 0,
            "lidar": 0,
            "trajectory": 0,
            "map": 0,
            "traffic_signal": 0,
        }
    canonical = getattr(batch, "batch", batch)
    identity = getattr(canonical, "identity", None)
    if identity is None or not isinstance(getattr(identity, "sample_uids", None), tuple):
        raise ContractValidationError("Route input batch identity is malformed")

    def record_count(field: str) -> int:
        value = getattr(canonical, field, None)
        records = getattr(value, "records", ())
        if not isinstance(records, tuple):
            raise ContractValidationError(
                f"Route input {field} record surface is malformed"
            )
        return len(records)

    trajectories = getattr(canonical, "trajectories", None)
    trajectory_count = (
        0 if trajectories is None else int(trajectories.xy.shape[0])
    )
    return {
        "sample": len(identity.sample_uids),
        "camera": record_count("cameras"),
        "lidar": record_count("lidars"),
        "trajectory": trajectory_count,
        "map": record_count("maps"),
        "traffic_signal": record_count("signals"),
    }


def _active_graph_reachability_summary(
    rank_counts: Mapping[str, int],
    diagnostics: object,
    *,
    world_size: int,
    forward_seconds: float,
    forward_collectives: Sequence[object],
) -> Mapping[str, object]:
    """Reconcile the compact active-graph union with post-DDP gradients."""

    present = diagnostics.gradient_present_rank_count
    if set(rank_counts) != set(present):
        raise ContractValidationError(
            "Active-graph reachability and trainable-parameter identities differ"
        )
    invalid_counts = {
        name: count
        for name, count in rank_counts.items()
        if isinstance(count, bool) or not 0 <= int(count) <= world_size
    }
    if invalid_counts:
        raise ContractValidationError("Active-graph rank counts are invalid")
    active = {name for name, count in rank_counts.items() if int(count) > 0}
    reachable_missing = sorted(
        name for name in active if int(present[name]) != world_size
    )
    unreachable_materialized = sorted(
        name
        for name, count in rank_counts.items()
        if int(count) == 0 and int(present[name]) != 0
    )
    if reachable_missing or unreachable_materialized:
        raise ContractValidationError(
            "DDP gradients disagree with synchronized active-graph reachability: "
            f"reachable_missing={reachable_missing[:8]!r}; "
            f"unreachable_materialized={unreachable_materialized[:8]!r}"
        )
    histogram = Counter(int(value) for value in rank_counts.values())
    by_module: dict[str, Counter[str]] = defaultdict(Counter)
    for name, count in rank_counts.items():
        module = name.split(".", 1)[0]
        by_module[module]["parameter_tensor_count"] += 1
        by_module[module][
            "globally_reachable_parameter_tensor_count"
            if int(count) > 0
            else "globally_unreachable_parameter_tensor_count"
        ] += 1
    names = tuple(sorted(rank_counts))
    bounded_names = tuple(
        dict.fromkeys(
            (*names[:8], *names[-8:])
        )
    )
    parameter_count = len(rank_counts)
    collective_rows = [asdict(value) for value in forward_collectives]
    expected_collective_ids = (
        "objective_active_parameter_usage_union",
        "root_family_consensus",
        "objective_numerator_denominator_sum",
        "objective_valid_count_weight_consensus",
    )
    if tuple(row["collective_id"] for row in collective_rows) != expected_collective_ids:
        raise ContractValidationError("Forward collective accounting order changed")
    expected_payloads = (8 * parameter_count, 8, 28 * 4, 28 * 8)
    if tuple(int(row["payload_bytes_per_rank"]) for row in collective_rows) != expected_payloads:
        raise ContractValidationError("Forward collective payload accounting changed")
    return {
        "canonical_rank_count_map_sha256": canonical_sha256(
            dict(sorted(rank_counts.items()))
        ),
        "trainable_parameter_tensor_count": parameter_count,
        "globally_reachable_parameter_tensor_count": len(active),
        "globally_unreachable_parameter_tensor_count": parameter_count - len(active),
        "active_rank_count_histogram": {
            str(key): value for key, value in sorted(histogram.items())
        },
        "module_tensor_count_summary": {
            module: dict(sorted(values.items()))
            for module, values in sorted(by_module.items())
        },
        "bounded_name_sample": [
            {"name": name, "active_rank_count": int(rank_counts[name])}
            for name in bounded_names
        ],
        "reachable_parameters_have_all_rank_finite_gradient_presence": True,
        "unreachable_parameters_have_no_materialized_optimizer_gradient": True,
        "forward_objective_collectives": {
            "events": collective_rows,
            "executed_collective_call_count": sum(
                bool(row["executed"]) for row in collective_rows
            ),
            "local_tensor_payload_bytes": sum(
                int(row["payload_bytes_per_rank"])
                for row in collective_rows
                if bool(row["executed"])
            ),
            "sum_host_blocking_seconds": sum(
                float(row["host_blocking_seconds"])
                for row in collective_rows
                if bool(row["executed"])
            ),
            "local_tensor_payload_bytes_interpretation": (
                "sum of one int64 trainable-parameter reachability vector, one "
                "int64 root-family scalar, 28 fp32 numerator/denominator scalars, "
                "and 28 int64 valid-count/weight-bit scalars; not network wire bytes"
            ),
            "enclosing_synchronized_forward_seconds": forward_seconds,
            "exclusive_collective_timing_available": False,
            "overlap_interpretation": (
                "forward wall encloses model compute plus these collectives; no "
                "exclusive communication or overlap fraction is claimed"
            ),
        },
        "full_parameter_name_map_repeated_in_step_artifact": False,
        "policy": "synchronized_exact_objective_graph_parameter_union_v1",
    }


def _host_memory_evidence() -> Mapping[str, object]:
    current_rss: int | None = None
    current_scheme: str | None = None
    try:
        import psutil  # type: ignore[import-not-found]

        current_rss = int(psutil.Process().memory_info().rss)
        current_scheme = "psutil_process_memory_info_rss_bytes_v1"
    except (ImportError, AttributeError, OSError):
        # Aurora exposes a Linux /proc view even when the optional psutil
        # package is absent.  This is still a point-in-time resident-set
        # measurement, not a peak claim.
        try:
            statm = (Path("/proc/self/statm")).read_text(encoding="ascii").split()
            if len(statm) < 2:
                raise OSError("/proc/self/statm lacks resident pages")
            current_rss = int(statm[1]) * int(os.sysconf("SC_PAGE_SIZE"))
            current_scheme = "linux_proc_self_statm_resident_pages_bytes_v1"
        except (OSError, ValueError, IndexError):
            current_rss = None
            current_scheme = None

    peak_rss: int | None = None
    peak_scheme: str | None = None
    try:
        import resource

        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        peak_rss = value if sys.platform == "darwin" else value * 1024
        peak_scheme = "resource_getrusage_ru_maxrss_normalized_bytes_v1"
    except (ImportError, AttributeError, OSError):
        peak_rss = None
        peak_scheme = None
    if (
        current_rss is not None
        and peak_rss is not None
        and peak_rss < current_rss
    ):
        raise ContractValidationError(
            "Process peak RSS is smaller than its current RSS measurement"
        )
    return {
        "host_current_rss_bytes": current_rss,
        "host_current_rss_measurement": current_scheme,
        "host_peak_rss_bytes": peak_rss,
        "host_peak_rss_measurement": peak_scheme,
    }


def _xpu_memory(device: torch.device) -> Mapping[str, object]:
    if device.type != "xpu":
        return {"available": False, "allocated_bytes": None, "reserved_bytes": None}
    return {
        "available": True,
        "allocated_bytes": int(torch.xpu.memory_allocated(device)),
        "reserved_bytes": int(torch.xpu.memory_reserved(device)),
        "max_allocated_bytes": int(torch.xpu.max_memory_allocated(device)),
        "max_reserved_bytes": int(torch.xpu.max_memory_reserved(device)),
    }


def _checkpoint_identity(git: Mapping[str, object]) -> DistributedCheckpointIdentity:
    interfaces = tuple(
        SchemaIdentity(
            name=name,
            version=version,
            schema_repository_relative_path=path,
            schema_sha256=_sha256(ROOT / path),
        )
        for name, version, path in INTERFACE_IDENTITIES
    )
    if tuple(item.name for item in interfaces) != REQUIRED_INTERFACE_IDENTITIES:
        raise ContractValidationError("Checkpoint interface identity order changed")
    training = TrainingCheckpointIdentity(
        architecture_config_repository_relative_path=TRAINING_CONFIG.relative_to(ROOT).as_posix(),
        architecture_config_sha256=_sha256(TRAINING_CONFIG),
        training_interface_version=TRAINING_INTERFACE_VERSION,
        precision_policy_id="geoproof-m2e-xpu-bf16-fp32-islands-v1",
        interfaces=interfaces,
        objective_registry_version=OBJECTIVE_REGISTRY_VERSION,
        objective_registry_config_repository_relative_path=OBJECTIVE_CONFIG.relative_to(ROOT).as_posix(),
        objective_registry_config_sha256=_sha256(OBJECTIVE_CONFIG),
        dataset_mixture_version=DATASET_MIXTURE_VERSION,
        dataset_mixture_config_repository_relative_path=MIXTURE_CONFIG.relative_to(ROOT).as_posix(),
        dataset_mixture_config_sha256=_sha256(MIXTURE_CONFIG),
        git_commit_sha=str(git["commit_sha"]),
        git_dirty=bool(git["dirty"]),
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
            version="0.1.0",
            schema_repository_relative_path="schemas/geoproof_distributed_training_manifest_v0_1.schema.json",
            schema_sha256=_sha256(ROOT / "schemas/geoproof_distributed_training_manifest_v0_1.schema.json"),
        ),
        distributed_training_config_repository_relative_path=TRAINING_CONFIG.relative_to(ROOT).as_posix(),
        distributed_training_config_sha256=_sha256(TRAINING_CONFIG),
        distributed_checkpoint_manifest_schema=SchemaIdentity(
            name="distributed_checkpoint_manifest",
            version="0.1.0",
            schema_repository_relative_path="schemas/geoproof_distributed_checkpoint_manifest_v0_1.schema.json",
            schema_sha256=_sha256(ROOT / "schemas/geoproof_distributed_checkpoint_manifest_v0_1.schema.json"),
        ),
        distributed_checkpoint_schema=SchemaIdentity(
            name="distributed_checkpoint",
            version="0.1.0",
            schema_repository_relative_path="schemas/geoproof_distributed_checkpoint_v0_1.schema.json",
            schema_sha256=_sha256(ROOT / "schemas/geoproof_distributed_checkpoint_v0_1.schema.json"),
        ),
        distributed_checkpoint_config_repository_relative_path=CHECKPOINT_CONFIG.relative_to(ROOT).as_posix(),
        distributed_checkpoint_config_sha256=_sha256(CHECKPOINT_CONFIG),
    )


def _checkpoint_topology(gathered: Sequence[Mapping[str, object]]) -> CheckpointTopology:
    hosts = tuple(sorted({str(item["hostname"]) for item in gathered}))
    host_index = {hostname: index for index, hostname in enumerate(hosts)}
    ppn_values = {int(item["local_world_size"]) for item in gathered}
    if len(ppn_values) != 1:
        raise ContractValidationError("Checkpoint topology has unequal processes per node")
    placements = tuple(
        DistributedRankPlacement(
            rank=int(item["rank"]),
            node_index=host_index[str(item["hostname"])],
            local_rank=int(item["local_rank"]),
            device_index=int(item.get("device_index") or item["local_rank"]),
        )
        for item in sorted(gathered, key=lambda row: int(row["rank"]))
    )
    backend = str(gathered[0]["backend"])
    if backend == "xccl":
        execution_environment = "pbs"
        pbs_job_id = os.environ.get("PBS_JOBID")
        pbs_queue = os.environ.get("GEOPROOF_PBS_QUEUE")
        pbs_select = os.environ.get("GEOPROOF_PBS_SELECT")
        pbs_place = os.environ.get("GEOPROOF_PBS_PLACE")
        if not all((pbs_job_id, pbs_queue, pbs_select, pbs_place)):
            raise ContractValidationError(
                "Aurora checkpoint requires authoritative PBS job/queue/select/place"
            )
    else:
        execution_environment = "local"
        pbs_job_id = None
        pbs_queue = None
        pbs_select = None
        pbs_place = None
    return CheckpointTopology(
        world_size=len(gathered),
        node_count=len(hosts),
        processes_per_node=next(iter(ppn_values)),
        backend=backend,
        device_type=str(gathered[0]["device_type"]),
        execution_environment=execution_environment,
        pbs_job_id=pbs_job_id,
        pbs_queue=pbs_queue,
        pbs_select=pbs_select,
        pbs_place=pbs_place,
        placements=placements,
    )


def _restore_persistence_cache(
    batch: WorldLedgerBatchState,
    sampler_state: Mapping[str, object],
) -> dict[PersistenceStreamKey, CachedPersistenceState]:
    if (
        sampler_state.get("persistence_stream_policy_id")
        != PERSISTENCE_STREAM_POLICY_ID
        or sampler_state.get("cursor_policy_id")
        != PERSISTENCE_STREAM_CURSOR_POLICY_ID
        or sampler_state.get("checkpoint_policy_id")
        != PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID
    ):
        raise ContractValidationError(
            "Checkpoint persistence-stream sampler policy differs"
        )
    order = sampler_state.get("world_ledger_snapshot_stream_order")
    cursor_rows = sampler_state.get("stream_cursors")
    binding_scheme = sampler_state.get(
        "world_ledger_snapshot_stream_binding_scheme"
    )
    binding_rows = sampler_state.get("world_ledger_snapshot_stream_bindings")
    if (
        not isinstance(order, list)
        or not isinstance(cursor_rows, list)
        or binding_scheme != PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME
        or not isinstance(binding_rows, list)
        or len(order) != len(batch.states)
        or len(cursor_rows) != len(batch.states)
        or len(binding_rows) != len(batch.states)
    ):
        raise ContractValidationError(
            "Checkpoint stream order/cursor/snapshot binding differs from ledger snapshot"
        )
    keys = tuple(PersistenceStreamKey.from_canonical_json(value) for value in order)
    if keys != tuple(sorted(set(keys))):
        raise ContractValidationError(
            "Checkpoint persistence-stream order is not sorted and unique"
        )
    cursors = tuple(PersistenceStreamCursor.from_payload(value) for value in cursor_rows)
    cursor_by_key = {value.persistence_stream_key: value for value in cursors}
    if len(cursor_by_key) != len(cursors) or set(cursor_by_key) != set(keys):
        raise ContractValidationError(
            "Checkpoint persistence-stream cursors differ from snapshot order"
        )
    parsed_bindings: list[tuple[PersistenceStreamKey, str, int]] = []
    for row in binding_rows:
        if not isinstance(row, Mapping) or set(row) != {
            "persistence_stream_key",
            "canonical_singular_snapshot_sha256",
            "canonical_singular_snapshot_size_bytes",
        }:
            raise ContractValidationError(
                "Checkpoint singular snapshot stream binding is not exact"
            )
        key = PersistenceStreamKey.from_payload(row["persistence_stream_key"])
        digest = row["canonical_singular_snapshot_sha256"]
        size = row["canonical_singular_snapshot_size_bytes"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size <= 0
        ):
            raise ContractValidationError(
                "Checkpoint singular snapshot stream binding is malformed"
            )
        parsed_bindings.append((key, digest, size))
    if tuple(row[0] for row in parsed_bindings) != keys:
        raise ContractValidationError(
            "Checkpoint singular snapshot bindings are not aligned to stream order"
        )
    restored: dict[PersistenceStreamKey, CachedPersistenceState] = {}
    for key, state, binding in zip(
        keys, batch.states, parsed_bindings, strict=True
    ):
        if (state.dataset_id, state.split, state.sequence_uid) != (
            key.dataset_id,
            key.split,
            key.native_sequence_uid,
        ):
            raise ContractValidationError(
                "Checkpoint stream/native ledger provenance differs"
            )
        cursor = cursor_by_key[key]
        singular_snapshot = serialize_world_ledger_snapshot(
            WorldLedgerBatchState(
                interface_version=batch.interface_version,
                states=(state,),
            )
        )
        if (
            hashlib.sha256(singular_snapshot).hexdigest() != binding[1]
            or len(singular_snapshot) != binding[2]
        ):
            raise ContractValidationError(
                "Checkpoint persistence-stream singular snapshot binding differs"
            )
        restored[key] = CachedPersistenceState(
            persistence_stream_key=key,
            current_cursor=cursor.current_cursor,
            chronological_index=int(cursor.last_chronological_index),
            canonical_snapshot=singular_snapshot,
        )
    return restored


def _checkpoint_and_reload(
    *,
    checkpoint_root: Path,
    run_id: str,
    rank: int,
    world_size: int,
    gathered_topology: Sequence[Mapping[str, object]],
    git: Mapping[str, object],
    progress: TrainingProgress,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: object,
    sampler_state: Mapping[str, object],
    ownership_state: Mapping[str, object],
    state_cache: Mapping[PersistenceStreamKey, CachedPersistenceState],
    ledger_config: object,
    device: torch.device,
    checkpoint_id: str | None = None,
) -> tuple[
    dict[PersistenceStreamKey, CachedPersistenceState],
    Mapping[str, object],
    Mapping[str, object],
]:
    topology = _checkpoint_topology(gathered_topology)
    identity = _checkpoint_identity(git)
    checkpoint_id = checkpoint_id or f"step-{progress.global_step:06d}"
    if not state_cache:
        raise ContractValidationError("Distributed checkpoint has no rank ledger state")
    ordered_cache = tuple(sorted(state_cache.items(), key=lambda item: item[0]))
    states = []
    declared_order = sampler_state.get("world_ledger_snapshot_stream_order")
    expected_order = [key.canonical_json() for key, _cached in ordered_cache]
    if declared_order != expected_order:
        raise ContractValidationError(
            "Checkpoint sampler stream order differs from resident cache"
        )
    if (
        sampler_state.get("world_ledger_snapshot_stream_binding_scheme")
        != PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME
        or sampler_state.get("world_ledger_snapshot_stream_bindings")
        != _snapshot_stream_binding_rows(state_cache)
    ):
        raise ContractValidationError(
            "Checkpoint sampler singular snapshot bindings differ from resident cache"
        )
    for key, cached in ordered_cache:
        assert_same_persistence_stream(cached.persistence_stream_key, key)
        loaded = load_world_ledger_snapshot(
            cached.canonical_snapshot, ledger_config, device=device
        )
        if len(loaded.states) != 1:
            raise ContractValidationError("Checkpoint cache entry is not singular")
        state = loaded.states[0]
        if (state.dataset_id, state.split, state.sequence_uid) != (
            key.dataset_id,
            key.split,
            key.native_sequence_uid,
        ):
            raise ContractValidationError("Checkpoint cache identity differs")
        states.append(state)
    snapshot_bytes = serialize_world_ledger_snapshot(
        WorldLedgerBatchState(
            interface_version=states[0].interface_version, states=tuple(states)
        )
    )
    # Public canonical load is the proof that the artifact is a complete v0.1.1
    # snapshot, including its generation-safe retired-entity archive.
    load_world_ledger_snapshot(snapshot_bytes, ledger_config, device=device)
    snapshot_write_started = time.perf_counter()
    snapshot = write_immutable_distributed_artifact(
        checkpoint_root,
        f"artifacts/{checkpoint_id}/rank-{rank:05d}/world-ledger-snapshots.json",
        snapshot_bytes,
        kind="world_ledger_snapshot",
        encoding="geoproof_world_ledger_snapshot_v0_1_1",
    )
    snapshot_write_seconds = time.perf_counter() - snapshot_write_started
    archive_write_started = time.perf_counter()
    archive = write_immutable_distributed_artifact(
        checkpoint_root,
        f"artifacts/{checkpoint_id}/rank-{rank:05d}/world-ledger-archive.json",
        snapshot_bytes,
        kind="world_ledger_archive",
        encoding="geoproof_full_world_ledger_snapshot_containing_generation_safe_archive_v0_1_1",
    )
    archive_write_seconds = time.perf_counter() - archive_write_started
    checkpoint_model_state, checkpoint_model_state_identity = _checkpoint_model_state(
        model
    )
    shard_write_started = time.perf_counter()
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
        model_state=checkpoint_model_state,
        optimizer_state=optimizer.state_dict(),
        scheduler_state=scheduler.state_dict(),
        sampler_policy_id=DISTRIBUTED_SAMPLING_POLICY_ID,
        sampler_state=sampler_state,
        ownership_policy_id=OWNER_RANK_SCHEME,
        ownership_state=ownership_state,
        world_ledger_snapshot=snapshot,
        world_ledger_archive=archive,
    )
    shard_write_seconds = time.perf_counter() - shard_write_started
    gathered = all_gather_canonical_json(
        {"rank": rank, "descriptor": saved.descriptor.to_dict()}, device=device
    )
    dist.barrier()
    publication: Mapping[str, object] = {}
    if rank == 0:
        descriptors = tuple(
            DistributedRankShardDescriptor.from_dict(row["descriptor"])
            for row in gathered
        )
        manifest_publish_started = time.perf_counter()
        published = publish_distributed_checkpoint_manifest(
            checkpoint_root,
            f"manifests/{checkpoint_id}.json",
            run_id=run_id,
            checkpoint_id=checkpoint_id,
            base_seed=BASE_SEED,
            topology=topology,
            identity=identity,
            progress=progress,
            rank_shards=descriptors,
        )
        manifest_publish_seconds = time.perf_counter() - manifest_publish_started
        publication = {
            "sha256": published.sha256,
            "manifest_digest": published.manifest_digest,
            "size_bytes": published.size_bytes,
            "publish_seconds": manifest_publish_seconds,
        }
    publications = all_gather_canonical_json(
        {"rank": rank, "publication": publication}, device=device
    )
    root_publication = publications[0]["publication"]
    if not isinstance(root_publication, Mapping) or not root_publication:
        raise ContractValidationError("Checkpoint global manifest was not published")
    load_verify_started = time.perf_counter()
    loaded = load_distributed_checkpoint(
        checkpoint_root,
        f"manifests/{checkpoint_id}.json",
        expected_world_size=world_size,
        expected_rank=rank,
        expected_identity=identity,
        expected_run_id=run_id,
        expected_checkpoint_id=checkpoint_id,
        expected_base_seed=BASE_SEED,
        expected_manifest_sha256=str(root_publication["sha256"]),
        verification_process_group=dist.group.WORLD,
    )
    load_verify_seconds = time.perf_counter() - load_verify_started
    restored_model_state_identity = _load_checkpoint_model_state(
        model, loaded.model_state
    )
    if restored_model_state_identity != checkpoint_model_state_identity:
        raise ContractValidationError("Checkpoint mutable model-state identity differs")
    optimizer.load_state_dict(loaded.optimizer_state)
    scheduler.load_state_dict(loaded.scheduler_state)
    ledger_read_started = time.perf_counter()
    restored_bytes = loaded.world_ledger_snapshot_bytes
    restored_batch = load_world_ledger_snapshot(
        restored_bytes, ledger_config, device=device
    )
    archive_bytes = loaded.world_ledger_archive_bytes
    ledger_read_seconds = time.perf_counter() - ledger_read_started
    if archive_bytes != restored_bytes:
        raise ContractValidationError("Redundant full-snapshot archive binding differs")
    restored_cache = _restore_persistence_cache(
        restored_batch, loaded.sampler_state
    )
    if set(restored_cache) != set(state_cache):
        raise ContractValidationError("Checkpoint restored sequence cache is incomplete")
    if loaded.sampler_state != dict(sampler_state):
        raise ContractValidationError("Checkpoint sampler state did not round-trip exactly")
    if loaded.ownership_state != dict(ownership_state):
        raise ContractValidationError("Checkpoint ownership state did not round-trip exactly")
    return restored_cache, {
        "phase": "save_half_then_same_process_serialization_round_trip_smoke",
        "checkpoint_id": checkpoint_id,
        "manifest_relative_path": f"manifests/{checkpoint_id}.json",
        "manifest_sha256": loaded.manifest_sha256,
        "manifest_digest": loaded.manifest_digest,
        "rank_shard_sha256": loaded.shard_sha256,
        "rank_shard_size_bytes": saved.descriptor.size_bytes,
        "mutable_model_state": checkpoint_model_state_identity,
        "io_timing": {
            "snapshot_write_seconds": snapshot_write_seconds,
            "archive_redundant_snapshot_write_seconds": archive_write_seconds,
            "rank_shard_write_seconds": shard_write_seconds,
            "global_manifest_publish_seconds_rank0": float(
                root_publication["publish_seconds"]
            ),
            "collective_load_and_verify_seconds": load_verify_seconds,
            "snapshot_and_archive_read_seconds": ledger_read_seconds,
            "excluded_from_primary_optimizer_throughput": True,
        },
        "io_bytes": {
            "snapshot_bytes": snapshot.size_bytes,
            "archive_redundant_snapshot_bytes": archive.size_bytes,
            "rank_shard_file_bytes": saved.descriptor.size_bytes,
            "global_manifest_file_bytes": int(root_publication["size_bytes"]),
            "byte_semantics": "immutable_artifact_file_bytes_not_network_wire_bytes",
        },
        "rank_shard_write_bytes_per_second": (
            saved.descriptor.size_bytes / max(shard_write_seconds, 1.0e-12)
        ),
        "collective_load_verify_rank_shard_bytes_per_second": (
            saved.descriptor.size_bytes / max(load_verify_seconds, 1.0e-12)
        ),
        "same_world_size": loaded.world_size == world_size,
        "restored_progress": loaded.progress.to_dict(),
        "publish_global_manifest_last": True,
        "archive_binding_semantics": (
            "byte-identical canonical v0.1.1 full snapshot containing the "
            "generation-safe retired-entity archive; not a bare archive encoding"
        ),
        "snapshot_archive_raw_bytes_identical": True,
        "sampler_state_restored_exactly": True,
        "ownership_state_restored_exactly": True,
        "persistence_stream_policy_id": PERSISTENCE_STREAM_POLICY_ID,
        "persistence_stream_checkpoint_policy_id": (
            PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID
        ),
        "restored_persistence_stream_count": len(restored_cache),
        "restored_persistence_stream_key_sha256": canonical_sha256(
            [key.canonical_payload() for key in sorted(restored_cache)]
        ),
        "native_sequence_uid_rewritten": False,
        "profile_state_restored_into_another_stream": False,
        "fresh_process_resume_claimed": False,
    }


def _load_checkpoint_fresh(
    *,
    checkpoint_root: Path,
    manifest_relative_path: str,
    manifest_sha256: str,
    run_id: str,
    checkpoint_id: str,
    rank: int,
    world_size: int,
    gathered_topology: Sequence[Mapping[str, object]],
    git: Mapping[str, object],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: object,
    expected_sampler_state: Mapping[str, object],
    expected_ownership_state: Mapping[str, object],
    ledger_config: object,
    device: torch.device,
) -> tuple[
    dict[PersistenceStreamKey, CachedPersistenceState],
    Mapping[str, object],
    Mapping[str, object],
]:
    """Restore a rank solely from a checkpoint in a newly launched process."""

    topology = _checkpoint_topology(gathered_topology)
    identity = _checkpoint_identity(git)
    try:
        manifest_payload = json.loads(
            (checkpoint_root / manifest_relative_path).read_text(encoding="utf-8")
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ContractValidationError("Fresh resume manifest cannot be inspected") from error
    if _logical_checkpoint_topology(manifest_payload.get("topology")) != (
        _logical_checkpoint_topology(topology.to_dict())
    ):
        raise ContractValidationError(
            "Fresh resume logical world/rank topology differs from the saved topology"
        )
    load_verify_started = time.perf_counter()
    loaded = load_distributed_checkpoint(
        checkpoint_root,
        manifest_relative_path,
        expected_world_size=world_size,
        expected_rank=rank,
        expected_identity=identity,
        expected_run_id=run_id,
        expected_checkpoint_id=checkpoint_id,
        expected_base_seed=BASE_SEED,
        expected_manifest_sha256=manifest_sha256,
        verification_process_group=dist.group.WORLD,
    )
    load_verify_seconds = time.perf_counter() - load_verify_started
    allowed_sampler_fields = set(expected_sampler_state) | {
        "world_ledger_snapshot_stream_bindings"
    }
    if "rank_validation_continuation" in loaded.sampler_state:
        allowed_sampler_fields.add("rank_validation_continuation")
    if set(loaded.sampler_state) != allowed_sampler_fields or any(
        loaded.sampler_state.get(field) != value
        for field, value in expected_sampler_state.items()
    ):
        raise ContractValidationError(
            "Fresh resume deterministic sampler state differs from expected plan"
        )
    if loaded.ownership_state != dict(expected_ownership_state):
        raise ContractValidationError("Fresh resume ownership state differs from catalog")
    restored_model_state_identity = _load_checkpoint_model_state(
        model, loaded.model_state
    )
    optimizer.load_state_dict(loaded.optimizer_state)
    scheduler.load_state_dict(loaded.scheduler_state)
    ledger_read_started = time.perf_counter()
    payload = loaded.world_ledger_snapshot_bytes
    archive_payload = loaded.world_ledger_archive_bytes
    ledger_read_seconds = time.perf_counter() - ledger_read_started
    if payload != archive_payload:
        raise ContractValidationError("Checkpoint archive binding is not snapshot-identical")
    batch = load_world_ledger_snapshot(payload, ledger_config, device=device)
    cache = _restore_persistence_cache(batch, loaded.sampler_state)
    if not cache:
        raise ContractValidationError("Fresh resume restored an empty sequence cache")
    return cache, {
        "phase": "load_half_fresh_process",
        "checkpoint_id": checkpoint_id,
        "manifest_relative_path": manifest_relative_path,
        "manifest_sha256": loaded.manifest_sha256,
        "manifest_digest": loaded.manifest_digest,
        "rank_shard_sha256": loaded.shard_sha256,
        "rank_shard_size_bytes": loaded.shard_size_bytes,
        "mutable_model_state": restored_model_state_identity,
        "io_timing": {
            "collective_load_and_verify_seconds": load_verify_seconds,
            "snapshot_and_archive_read_seconds": ledger_read_seconds,
            "excluded_from_primary_optimizer_throughput": True,
        },
        "io_bytes": {
            "snapshot_bytes": loaded.world_ledger_snapshot.size_bytes,
            "archive_redundant_snapshot_bytes": loaded.world_ledger_archive.size_bytes,
            "rank_shard_file_bytes": loaded.shard_size_bytes,
            "global_manifest_file_bytes": loaded.manifest_size_bytes,
            "byte_semantics": "immutable_artifact_file_bytes_not_network_wire_bytes",
        },
        "collective_load_verify_rank_shard_bytes_per_second": (
            loaded.shard_size_bytes
            / max(load_verify_seconds, 1.0e-12)
        ),
        "restored_progress": loaded.progress.to_dict(),
        "sampler_state_restored_exactly": True,
        "ownership_state_restored_exactly": True,
        "persistence_stream_policy_id": PERSISTENCE_STREAM_POLICY_ID,
        "persistence_stream_checkpoint_policy_id": (
            PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID
        ),
        "restored_persistence_stream_count": len(cache),
        "restored_persistence_stream_key_sha256": canonical_sha256(
            [key.canonical_payload() for key in sorted(cache)]
        ),
        "native_sequence_uid_rewritten": False,
        "profile_state_restored_into_another_stream": False,
        "publish_global_manifest_last": True,
        "rng_restored_from_rank_shard": True,
        "same_world_size": loaded.world_size == world_size,
        "fresh_process_required": True,
    }, dict(loaded.sampler_state)


def _aggregate_checkpoint_records(
    summaries: Sequence[Mapping[str, object]],
    *,
    world_size: int,
) -> Mapping[str, object] | None:
    """Produce one manifest-bound aggregate without double-counting global bytes."""

    if len(summaries) != world_size:
        raise ContractValidationError(
            "Checkpoint aggregate rank cardinality differs from world size"
        )
    records = [row.get("checkpoint") for row in summaries]
    if all(record is None for record in records):
        return None
    if any(not isinstance(record, Mapping) for record in records):
        raise ContractValidationError(
            "Checkpoint evidence must be present on every rank or no rank"
        )
    typed_records = [dict(record) for record in records if isinstance(record, Mapping)]
    required_rank_semantics = {
        "publish_global_manifest_last": True,
        "sampler_state_restored_exactly": True,
        "ownership_state_restored_exactly": True,
        "native_sequence_uid_rewritten": False,
        "profile_state_restored_into_another_stream": False,
        "same_world_size": True,
    }
    for record in typed_records:
        if any(
            record.get(field) is not expected
            for field, expected in required_rank_semantics.items()
        ):
            raise ContractValidationError(
                "Checkpoint rank semantic attestations are missing or false"
            )
    consensus_fields = (
        "phase",
        "checkpoint_id",
        "manifest_relative_path",
        "manifest_sha256",
        "manifest_digest",
        "persistence_stream_policy_id",
        "persistence_stream_checkpoint_policy_id",
    )
    consensus: dict[str, object] = {}
    for field in consensus_fields:
        values = [record.get(field) for record in typed_records]
        if len({json.dumps(value, sort_keys=True) for value in values}) != 1:
            raise ContractValidationError(
                f"Checkpoint rank records disagree on {field}"
            )
        consensus[field] = values[0]
    rank_rows: list[Mapping[str, object]] = []
    total_shard_bytes = 0
    total_snapshot_bytes = 0
    total_archive_bytes = 0
    operation_maximum_seconds: dict[str, float] = defaultdict(float)
    for expected_rank, (summary, record) in enumerate(
        zip(summaries, typed_records, strict=True)
    ):
        if summary.get("rank") != expected_rank:
            raise ContractValidationError(
                "Checkpoint aggregate rank summaries are not contiguous"
            )
        timing = record.get("io_timing")
        byte_counts = record.get("io_bytes")
        if not isinstance(timing, Mapping) or not isinstance(byte_counts, Mapping):
            raise ContractValidationError(
                "Checkpoint rank timing/byte evidence is incomplete"
            )
        if (
            timing.get("excluded_from_primary_optimizer_throughput") is not True
            or byte_counts.get("byte_semantics")
            != "immutable_artifact_file_bytes_not_network_wire_bytes"
        ):
            raise ContractValidationError(
                "Checkpoint rank timing/byte semantics differ"
            )
        shard_bytes = int(byte_counts["rank_shard_file_bytes"])
        snapshot_bytes = int(byte_counts["snapshot_bytes"])
        archive_bytes = int(byte_counts["archive_redundant_snapshot_bytes"])
        if min(shard_bytes, snapshot_bytes, archive_bytes) <= 0:
            raise ContractValidationError(
                "Checkpoint artifact byte counts must be positive"
            )
        total_shard_bytes += shard_bytes
        total_snapshot_bytes += snapshot_bytes
        total_archive_bytes += archive_bytes
        for name, value in timing.items():
            if name == "excluded_from_primary_optimizer_throughput":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ContractValidationError(
                    "Checkpoint timing evidence is not numeric"
                )
            seconds = float(value)
            if not math.isfinite(seconds) or seconds < 0.0:
                raise ContractValidationError(
                    "Checkpoint timing evidence is not finite/nonnegative"
                )
            operation_maximum_seconds[name] = max(
                operation_maximum_seconds[name], seconds
            )
        rank_rows.append(
            {
                "rank": expected_rank,
                "rank_shard_sha256": record.get("rank_shard_sha256"),
                "rank_shard_file_bytes": shard_bytes,
                "snapshot_bytes": snapshot_bytes,
                "archive_redundant_snapshot_bytes": archive_bytes,
                "io_timing": dict(timing),
                "rank_shard_write_bytes_per_second": record.get(
                    "rank_shard_write_bytes_per_second"
                ),
                "collective_load_verify_rank_shard_bytes_per_second": record.get(
                    "collective_load_verify_rank_shard_bytes_per_second"
                ),
                "restored_persistence_stream_count": record.get(
                    "restored_persistence_stream_count"
                ),
                "restored_persistence_stream_key_sha256": record.get(
                    "restored_persistence_stream_key_sha256"
                ),
            }
        )
    manifest_sizes = {
        int(record["io_bytes"]["global_manifest_file_bytes"])
        for record in typed_records
    }
    if len(manifest_sizes) != 1 or next(iter(manifest_sizes)) <= 0:
        raise ContractValidationError(
            "Checkpoint global manifest file-size evidence lacks consensus"
        )
    manifest_bytes = next(iter(manifest_sizes))
    return {
        **consensus,
        "world_size": world_size,
        "rank_records": rank_rows,
        "artifact_bytes": {
            "rank_shards_total_bytes": total_shard_bytes,
            "world_ledger_snapshots_total_bytes": total_snapshot_bytes,
            "world_ledger_archives_total_bytes": total_archive_bytes,
            "global_manifest_counted_once_bytes": manifest_bytes,
            "total_immutable_checkpoint_bytes": (
                total_shard_bytes
                + total_snapshot_bytes
                + total_archive_bytes
                + manifest_bytes
            ),
            "byte_semantics": (
                "actual_immutable_files; global_manifest_counted_once_v1"
            ),
        },
        "synchronized_operation_maximum_seconds": dict(
            sorted(operation_maximum_seconds.items())
        ),
        "excluded_from_primary_optimizer_throughput": True,
        "all_rank_records_present": True,
        "manifest_published_last": all(
            record.get("publish_global_manifest_last") is True
            for record in typed_records
        ),
        "sampler_state_restored_exactly_all_ranks": all(
            record.get("sampler_state_restored_exactly") is True
            for record in typed_records
        ),
        "ownership_state_restored_exactly_all_ranks": all(
            record.get("ownership_state_restored_exactly") is True
            for record in typed_records
        ),
        "same_world_size_all_ranks": all(
            record.get("same_world_size") is True for record in typed_records
        ),
        "native_sequence_uid_rewritten": False,
        "profile_state_restored_into_another_stream": False,
    }


def _objective_payload(
    accounting: object, *, objective_weights: Mapping[str, float]
) -> Mapping[str, object]:
    if set(accounting.objectives) != set(objective_weights):
        raise ContractValidationError("Objective accounting/weight identities differ")
    return {
        objective_id: {
            **asdict(value),
            "configured_weight": float(objective_weights[objective_id]),
            "active_disposition": (
                "globally_active" if value.globally_active else "globally_inactive"
            ),
        }
        for objective_id, value in sorted(accounting.objectives.items())
    }


def _global_objective_accounting_projection(
    payload: Mapping[str, object],
) -> Mapping[str, object]:
    fields = (
        "global_numerator",
        "global_denominator",
        "global_normalized_loss",
        "global_valid_count",
        "globally_active",
        "active_disposition",
        "configured_weight",
        "weighted_loss",
    )

    def canonical_global_value(field: str, value: object) -> object:
        if field in {
            "global_numerator",
            "global_denominator",
            "global_normalized_loss",
            "configured_weight",
            "weighted_loss",
        } and isinstance(value, (int, float)):
            numeric = float(value)
            if numeric == 0.0:
                return 0.0
        return value

    return {
        objective_id: {
            field: canonical_global_value(field, value[field]) for field in fields
        }
        for objective_id, value in sorted(payload.items())
        if isinstance(value, Mapping)
    }


def _validate_rank_global_step_consensus(
    gathered_step_records: Sequence[Sequence[Mapping[str, object]]],
) -> None:
    """Fail identically on every rank before rank-zero-only publication.

    Inactive differentiable objective branches may carry either IEEE ``-0.0``
    or ``0.0`` locally.  Their global evidence is semantically zero, so the
    projection above canonicalizes only that sign bit.  Every other mismatch
    remains fail-closed and is diagnosed before nonzero ranks enter the final
    barrier.
    """

    for local_index, gathered_record in enumerate(gathered_step_records):
        rank_records = list(gathered_record)
        if not rank_records:
            raise ContractValidationError(
                f"Global step reconstruction lacks rank evidence at local index {local_index}"
            )
        global_step = int(rank_records[0]["global_step"])
        global_objective_rows = [
            _global_objective_accounting_projection(row["objective_accounting"])
            for row in rank_records
        ]
        mismatch_fields: list[str] = []
        if len({canonical_sha256(row) for row in global_objective_rows}) != 1:
            mismatch_fields.append("objective_accounting")
        if len({float(row["total_loss"]) for row in rank_records}) != 1:
            mismatch_fields.append("total_loss")
        if (
            len({tuple(row["global_batch_sample_uids"]) for row in rank_records})
            != 1
        ):
            mismatch_fields.append("global_batch_sample_uids")
        if len({int(row["rank_independent_model_seed"]) for row in rank_records}) != 1:
            mismatch_fields.append("rank_independent_model_seed")
        if mismatch_fields:
            raise ContractValidationError(
                "Rank-global accounting lacks consensus at global step "
                f"{global_step}: {', '.join(mismatch_fields)}"
            )


def _global_objective_payload(accounting: object) -> Mapping[str, object]:
    return {
        objective_id: {
            "global_numerator": value.global_numerator,
            "global_denominator": value.global_denominator,
            "global_normalized_loss": value.global_normalized_loss,
            "global_valid_count": value.global_valid_count,
            "globally_active": value.globally_active,
            "weighted_loss": value.weighted_loss,
        }
        for objective_id, value in sorted(accounting.objectives.items())
    }


def _compare_numeric_summaries(
    reference: Mapping[str, object], current: Mapping[str, object]
) -> Mapping[str, object]:
    left = reference.get("final_parameter_numeric_summary")
    right = current.get("final_parameter_numeric_summary")
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        raise ContractValidationError("Resume comparison lacks final parameter summaries")
    maximum_absolute, maximum_relative = _sampled_summary_errors(left, right)
    passed = maximum_absolute <= 1.0e-7 or maximum_relative <= 1.0e-6
    if not passed:
        raise ContractValidationError("Fresh resumed and uninterrupted parameters differ")
    for field in (
        "final_full_trainable_state_digest_by_rank",
        "final_full_checkpoint_model_state_digest_by_rank",
        "final_full_optimizer_state_digest_by_rank",
    ):
        if reference.get(field) != current.get(field):
            raise ContractValidationError(
                f"Fresh resumed and uninterrupted exact {field} differ"
            )
    for field in (
        "final_scheduler_state_by_rank",
        "final_sequence_state_cache_by_rank",
        "final_rank_local_rng_state_digest_by_rank",
        "final_sampler_state_by_rank",
        "final_ownership_state_by_rank",
    ):
        if reference.get(field) != current.get(field):
            raise ContractValidationError(
                f"Fresh resumed and uninterrupted {field} differ"
            )
    left_optimizer = reference.get("final_optimizer_state_summary_by_rank")
    right_optimizer = current.get("final_optimizer_state_summary_by_rank")
    if not isinstance(left_optimizer, list) or not isinstance(right_optimizer, list):
        raise ContractValidationError("Resume comparison lacks optimizer summaries")
    if len(left_optimizer) != len(right_optimizer):
        raise ContractValidationError("Resume optimizer rank cardinality differs")
    optimizer_absolute = 0.0
    optimizer_relative = 0.0
    for left_rank, right_rank in zip(left_optimizer, right_optimizer, strict=True):
        if left_rank["structure_digest"] != right_rank["structure_digest"]:
            raise ContractValidationError("Resume optimizer structure differs")
        absolute, relative = _sampled_summary_errors(
            left_rank["sampled_tensor_summary"],
            right_rank["sampled_tensor_summary"],
        )
        optimizer_absolute = max(optimizer_absolute, absolute)
        optimizer_relative = max(optimizer_relative, relative)
    if not (optimizer_absolute <= 1.0e-7 or optimizer_relative <= 1.0e-6):
        raise ContractValidationError("Resume optimizer tensor state differs")

    reference_steps = reference.get("global_step_records")
    current_steps = current.get("global_step_records")
    if not isinstance(reference_steps, list) or not isinstance(current_steps, list):
        raise ContractValidationError("Resume comparison lacks step records")
    reference_by_step = {
        int(row["global_step"]): row
        for row in reference_steps
        if isinstance(row, Mapping)
    }
    for resumed in current_steps:
        if not isinstance(resumed, Mapping):
            raise ContractValidationError("Resume step record is malformed")
        uninterrupted = reference_by_step.get(int(resumed["global_step"]))
        if uninterrupted is None:
            raise ContractValidationError("Resume step is absent from uninterrupted run")
        for field in (
            "component_id",
            "root_type",
            "draw_digest",
            "global_batch_sample_uids",
            "rank_independent_model_seed",
            "rank_prediction_summary",
            "supervision_by_rank",
            "per_sample_world_state",
            "world_ledger_capacity_and_archive_by_rank",
            "scheduler_state_by_rank",
            "learning_rates_by_rank",
        ):
            if uninterrupted.get(field) != resumed.get(field):
                raise ContractValidationError(
                    f"Fresh resume step differs from uninterrupted for {field}"
                )
        if canonical_sha256(uninterrupted.get("objective_accounting")) != canonical_sha256(
            resumed.get("objective_accounting")
        ):
            raise ContractValidationError("Fresh resume objective accounting differs")
        if float(uninterrupted["total_loss"]) != float(resumed["total_loss"]):
            raise ContractValidationError("Fresh resume total loss differs")
    return {
        "status": "pass",
        "comparison": "fresh_process_resumed_vs_uninterrupted_final_parameters",
        "maximum_absolute_error": maximum_absolute,
        "maximum_relative_error": maximum_relative,
        "absolute_tolerance": 1.0e-7,
        "relative_tolerance": 1.0e-6,
        "optimizer_maximum_absolute_error": optimizer_absolute,
        "optimizer_maximum_relative_error": optimizer_relative,
        "full_trainable_parameter_bytes_match_exactly": True,
        "full_checkpoint_model_state_bytes_match_exactly": True,
        "full_optimizer_tensor_bytes_match_exactly": True,
        "full_state_rng_mask_objective_step_comparison": True,
    }


def _sampled_summary_errors(
    expected: Mapping[str, object], observed: Mapping[str, object]
) -> tuple[float, float]:
    if expected.get("scheme") != observed.get("scheme"):
        raise ContractValidationError("Sampled tensor summary schemes differ")
    left_rows = expected.get("tensors")
    right_rows = observed.get("tensors")
    if not isinstance(left_rows, list) or not isinstance(right_rows, list):
        raise ContractValidationError("Sampled tensor summary rows are invalid")
    left = {str(row["name"]): row for row in left_rows if isinstance(row, Mapping)}
    right = {str(row["name"]): row for row in right_rows if isinstance(row, Mapping)}
    if set(left) != set(right):
        raise ContractValidationError("Sampled tensor identities differ")
    maximum_absolute = 0.0
    maximum_relative = 0.0
    for name in left:
        left_row = left[name]
        right_row = right[name]
        for field in (
            "element_count",
            "sampled_element_count",
            "sample_indices",
            "finite",
        ):
            if left_row.get(field) != right_row.get(field):
                raise ContractValidationError(
                    f"Sampled tensor metadata differs for {name}:{field}"
                )
        expected_values = left_row.get("sample_values_fp64")
        observed_values = right_row.get("sample_values_fp64")
        if not isinstance(expected_values, list) or not isinstance(
            observed_values, list
        ) or len(expected_values) != len(observed_values):
            raise ContractValidationError(
                f"Sampled tensor pointwise values are malformed for {name}"
            )
        for expected_raw, observed_raw in zip(
            expected_values, observed_values, strict=True
        ):
            expected_value = float(expected_raw)
            observed_value = float(observed_raw)
            absolute = abs(expected_value - observed_value)
            relative = absolute / max(
                abs(expected_value), abs(observed_value), 1.0e-12
            )
            maximum_absolute = max(maximum_absolute, absolute)
            maximum_relative = max(maximum_relative, relative)
    return maximum_absolute, maximum_relative


def _flatten_supervision(rows: object) -> Mapping[str, object]:
    if not isinstance(rows, list):
        raise ContractValidationError("Equivalence supervision records are absent")
    result: dict[str, object] = {}
    for row in rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("samples"), list):
            raise ContractValidationError("Equivalence supervision record is malformed")
        for sample in row["samples"]:
            if not isinstance(sample, Mapping):
                raise ContractValidationError("Equivalence supervision sample is malformed")
            uid = str(sample["sample_uid"])
            if uid in result:
                raise ContractValidationError("Equivalence supervision duplicates a sample")
            result[uid] = sample["objectives"]
    return result


def _prediction_errors(
    expected_rows: object, observed_rows: object
) -> tuple[float, float]:
    if not isinstance(expected_rows, list) or not isinstance(observed_rows, list):
        raise ContractValidationError("Per-sample prediction summaries are absent")
    expected = {
        str(row["sample_uid"]): row
        for row in expected_rows
        if isinstance(row, Mapping)
    }
    observed = {
        str(row["sample_uid"]): row
        for row in observed_rows
        if isinstance(row, Mapping)
    }
    if set(expected) != set(observed):
        raise ContractValidationError("Per-sample prediction identities differ")
    maximum_absolute = 0.0
    maximum_relative = 0.0
    for uid in expected:
        left_tensors = {
            str(row["name"]): row
            for row in expected[uid]["tensors"]
            if isinstance(row, Mapping)
        }
        right_tensors = {
            str(row["name"]): row
            for row in observed[uid]["tensors"]
            if isinstance(row, Mapping)
        }
        if set(left_tensors) != set(right_tensors):
            raise ContractValidationError("Per-sample prediction tensor identities differ")
        for name in left_tensors:
            left_tensor = left_tensors[name]
            right_tensor = right_tensors[name]
            for field in (
                "dtype",
                "shape",
                "element_count",
                "finite",
                "pointwise_sample_scheme",
                "sample_indices",
            ):
                if left_tensor.get(field) != right_tensor.get(field):
                    raise ContractValidationError(
                        f"Per-sample prediction metadata differs for {uid}:{name}:{field}"
                    )
            left_values = left_tensor.get("sample_values_fp64")
            right_values = right_tensor.get("sample_values_fp64")
            if not isinstance(left_values, list) or not isinstance(
                right_values, list
            ) or len(left_values) != len(right_values):
                raise ContractValidationError(
                    f"Per-sample prediction pointwise values are malformed for {uid}:{name}"
                )
            for left_raw, right_raw in zip(left_values, right_values, strict=True):
                left = float(left_raw)
                right = float(right_raw)
                absolute = abs(left - right)
                relative = absolute / max(abs(left), abs(right), 1.0e-12)
                maximum_absolute = max(maximum_absolute, absolute)
                maximum_relative = max(maximum_relative, relative)
    return maximum_absolute, maximum_relative


def _equivalence_scalar_errors(
    expected: object, observed: object
) -> tuple[float, float, int]:
    left = float(expected)
    right = float(observed)
    if not math.isfinite(left) or not math.isfinite(right):
        raise ContractValidationError(
            "Equivalence objective accounting contains a non-finite scalar"
        )
    absolute = abs(left - right)
    relative = absolute / max(
        abs(left), abs(right), EQUIVALENCE_RELATIVE_DENOMINATOR_EPSILON
    )
    violation = int(
        absolute > EQUIVALENCE_ABSOLUTE_TOLERANCE
        and relative > EQUIVALENCE_RELATIVE_TOLERANCE
    )
    return absolute, relative, violation


def _compare_reference(
    reference: Mapping[str, object],
    current: Mapping[str, object],
    *,
    full_tensor_evidence: Mapping[str, object],
) -> Mapping[str, object]:
    expected_mode = "equivalence_only_eval_no_dropout_with_gradients_v1"
    if (
        reference.get("model_mode_policy") != expected_mode
        or current.get("model_mode_policy") != expected_mode
    ):
        raise ContractValidationError(
            "Exact equivalence requires the same explicit no-dropout model mode"
        )
    reference_steps = reference.get("global_step_records")
    current_steps = current.get("global_step_records")
    if not isinstance(reference_steps, list) or not isinstance(current_steps, list):
        raise ContractValidationError("Equivalence reference lacks global step records")
    if len(reference_steps) != len(current_steps):
        raise ContractValidationError("Equivalence step counts differ")
    tensor_surfaces = full_tensor_evidence.get("surfaces")
    if (
        full_tensor_evidence.get("status") != "pass"
        or full_tensor_evidence.get("full_tensor_scan_performed") is not True
        or full_tensor_evidence.get("total_violation_count") != 0
        or not isinstance(tensor_surfaces, Mapping)
        or set(tensor_surfaces)
        != {"predictions", "gradients", "parameters", "optimizer"}
        or any(
            not isinstance(row, Mapping)
            or row.get("passed") is not True
            or row.get("violation_count") != 0
            for row in tensor_surfaces.values()
        )
    ):
        raise ContractValidationError(
            "Equivalence lacks a complete passing full-tensor scan"
        )
    maximum_absolute = 0.0
    maximum_relative = 0.0
    objective_scalar_comparison_count = 0
    objective_scalar_violation_count = 0
    for expected, observed in zip(reference_steps, current_steps, strict=True):
        if not isinstance(expected, Mapping) or not isinstance(observed, Mapping):
            raise ContractValidationError("Equivalence step record is malformed")
        for field in (
            "global_step",
            "component_id",
            "root_type",
            "draw_digest",
            "global_batch_sample_uids",
            "rank_independent_model_seed",
        ):
            if expected.get(field) != observed.get(field):
                raise ContractValidationError(
                    f"Equivalence global step differs for {field}"
                )
        if _flatten_supervision(expected.get("supervision_by_rank")) != _flatten_supervision(
            observed.get("supervision_by_rank")
        ):
            raise ContractValidationError(
                "Equivalence native availability/training masks differ"
            )
        if expected.get("per_sample_world_state") != observed.get(
            "per_sample_world_state"
        ):
            raise ContractValidationError("Equivalence per-sample world states differ")
        expected_objectives = expected["objective_accounting"]
        observed_objectives = observed["objective_accounting"]
        if set(expected_objectives) != set(observed_objectives):
            raise ContractValidationError("Equivalence objective identities differ")
        for objective_id in expected_objectives:
            expected_objective = expected_objectives[objective_id]
            observed_objective = observed_objectives[objective_id]
            for field in (
                "global_valid_count",
                "globally_active",
                "active_disposition",
                "configured_weight",
            ):
                if expected_objective.get(field) != observed_objective.get(field):
                    raise ContractValidationError(
                        f"Equivalence objective {objective_id} differs for {field}"
                    )
            for field in (
                "global_numerator",
                "global_denominator",
                "global_normalized_loss",
                "weighted_loss",
            ):
                errors = _equivalence_scalar_errors(
                    expected_objective[field], observed_objective[field]
                )
                maximum_absolute = max(maximum_absolute, errors[0])
                maximum_relative = max(maximum_relative, errors[1])
                objective_scalar_comparison_count += 1
                objective_scalar_violation_count += errors[2]
        total_errors = _equivalence_scalar_errors(
            expected["total_loss"], observed["total_loss"]
        )
        maximum_absolute = max(maximum_absolute, total_errors[0])
        maximum_relative = max(maximum_relative, total_errors[1])
        objective_scalar_comparison_count += 1
        objective_scalar_violation_count += total_errors[2]
        for field in ("scheduler_state_by_rank", "learning_rates_by_rank"):
            left = expected.get(field)
            right = observed.get(field)
            if (
                not isinstance(left, list)
                or not left
                or not isinstance(right, list)
                or not right
                or any(candidate != left[0] for candidate in (*left[1:], *right))
            ):
                raise ContractValidationError(f"Equivalence {field} differs")
    if objective_scalar_violation_count:
        raise ContractValidationError("One-process and two-process objective accounting differs")
    return {
        "status": "pass",
        "objective_maximum_absolute_error": maximum_absolute,
        "objective_maximum_relative_error": maximum_relative,
        "objective_scalar_comparison_count": objective_scalar_comparison_count,
        "objective_scalar_violation_count": objective_scalar_violation_count,
        "objective_element_pass_policy": (
            "absolute_within_tolerance_or_relative_within_tolerance_v1"
        ),
        "prediction_maximum_absolute_error": tensor_surfaces["predictions"][
            "maximum_absolute_error"
        ],
        "prediction_maximum_relative_error": tensor_surfaces["predictions"][
            "maximum_relative_error"
        ],
        "gradient_maximum_absolute_error": tensor_surfaces["gradients"][
            "maximum_absolute_error"
        ],
        "gradient_maximum_relative_error": tensor_surfaces["gradients"][
            "maximum_relative_error"
        ],
        "parameter_maximum_absolute_error": tensor_surfaces["parameters"][
            "maximum_absolute_error"
        ],
        "parameter_maximum_relative_error": tensor_surfaces["parameters"][
            "maximum_relative_error"
        ],
        "optimizer_maximum_absolute_error": tensor_surfaces["optimizer"][
            "maximum_absolute_error"
        ],
        "optimizer_maximum_relative_error": tensor_surfaces["optimizer"][
            "maximum_relative_error"
        ],
        "full_tensor_scan_performed": True,
        "full_tensor_scan_evidence": dict(full_tensor_evidence),
        "sampled_tensor_summaries_are_diagnostic_only": True,
        "absolute_tolerance": EQUIVALENCE_ABSOLUTE_TOLERANCE,
        "relative_tolerance": EQUIVALENCE_RELATIVE_TOLERANCE,
        "same_global_batch_required": True,
        "same_component_root_supervision_world_sampler_mixture_required": True,
        "equivalence_model_mode_policy": (
            "equivalence_only_eval_no_dropout_with_gradients_v1"
        ),
    }


def run(arguments: argparse.Namespace) -> None:
    backend = arguments.backend or ("xccl" if arguments.device == "xpu" else "gloo")
    contract = RunContract(
        run_id=arguments.run_id,
        scaling_study_id=arguments.scaling_study_id,
        mode=arguments.mode,
        root_family=arguments.root_family,
        scaling_semantics=arguments.scaling_semantics,
        world_size=arguments.world_size,
        optimizer_steps=arguments.optimizer_steps,
        per_rank_microbatch_size=arguments.per_rank_microbatch_size,
        device_type=arguments.device,
        backend=backend,
        precision=arguments.precision,
        conditional_scale_approval_id=arguments.conditional_scale_approval_id,
    )
    contract.validate()
    git = _git_identity()
    if git["dirty"] and not arguments.allow_dirty_test_candidate:
        raise ContractValidationError("M2E execution requires a clean implementation candidate")
    closure_implementation = _capture_git_identity()
    if closure_implementation.get("git_commit_sha") != git.get("commit_sha"):
        raise ContractValidationError(
            "Execution and closure-verification Git candidates differ"
        )
    producer_identity = _producer_identity(git)
    runner_invocation_identity = _runner_invocation_identity(sys.argv[1:])
    arguments.output = _require_ignored_repository_output(
        arguments.output, label="global result"
    )
    arguments.topology_output = _require_ignored_repository_output(
        arguments.topology_output, label="topology result"
    )
    arguments.rank_output_dir = _require_ignored_repository_output(
        arguments.rank_output_dir, label="rank result directory"
    )
    if arguments.equivalence_oracle_output is not None:
        arguments.equivalence_oracle_output = _require_ignored_repository_output(
            arguments.equivalence_oracle_output,
            label="equivalence tensor bundle index",
        )
    if arguments.checkpoint_root is not None:
        arguments.checkpoint_root = _require_ignored_repository_output(
            arguments.checkpoint_root, label="checkpoint root"
        )
    stability_migration_git_attestation: Mapping[str, object] | None = None
    if arguments.stability_checkpoint_migration_only:
        assert arguments.stability_migration_source_checkpoint_root is not None
        arguments.stability_migration_source_checkpoint_root = (
            _require_ignored_repository_output(
                arguments.stability_migration_source_checkpoint_root,
                label="stability migration source checkpoint root",
            )
        )
        stability_migration_git_attestation = (
            _stability_migration_git_attestation(
                source_git_commit_sha=str(
                    arguments.stability_migration_source_git_commit_sha
                ),
                target_git_commit_sha=str(git["commit_sha"]),
            )
        )
    predecessor = _conditional_predecessor(
        contract,
        arguments.conditional_predecessor_manifest,
        implementation=closure_implementation,
        scaling_reference_manifest=arguments.scaling_reference_manifest,
    )
    (
        mode_gate_evidence,
        comparison_reference_payload,
        incoming_checkpoint_record,
    ) = _prepare_mode_gate(
        contract,
        arguments,
        implementation=closure_implementation,
    )
    runtime = initialize_distributed_runtime(
        backend=contract.backend,
        device_type=contract.device_type,
        expected_world_size=contract.world_size,
    )
    rank = runtime.topology.rank
    device = runtime.device
    if device.type == "xpu":
        if os.environ.get("ZE_FLAT_DEVICE_HIERARCHY") != "FLAT" or os.environ.get(
            "ONEAPI_DEVICE_SELECTOR"
        ) != "level_zero:gpu":
            raise ContractValidationError("Aurora XPU topology environment is not FLAT")
        torch.xpu.reset_peak_memory_stats(device)
    try:
        seed_reproducibly(BASE_SEED)
        if arguments.reference_root is None:
            raise ContractValidationError(
                "Complete 17-component persistence census requires the reference root"
            )
        complete_collision_census = _complete_persistence_collision_census(
            dataset_root=arguments.dataset_root.resolve(),
            reference_root=arguments.reference_root.resolve(),
        )
        assert_rank_digest_consensus(
            canonical_sha256(complete_collision_census),
            label="complete_persistence_collision_census",
            device=device,
        )
        exact = contract.mode in {"reference", "equivalence"}
        model, camera_identity, construction = _build_model(
            device=device,
            camera_backbone_kind=arguments.camera_backbone,
            siglip2_cache_dir=arguments.siglip2_cache_dir,
            siglip2_local_files_only=arguments.siglip2_local_files_only,
            allow_interface_smoke_fallback=arguments.allow_interface_smoke_fallback,
        )
        if arguments.camera_backbone == "siglip2" and construction["fallback"]["used"]:
            raise ContractValidationError("Pinned SigLIP2 evidence cannot use a fallback")
        if any(parameter.requires_grad for parameter in model.local_encoders.camera.backbone.parameters()):
            raise ContractValidationError("SigLIP2 Candidate A must remain frozen")
        shared_gradient_parameters = _shared_gradient_parameter_subset(model)
        if exact:
            # Attention dropout is partition-dependent for B2 versus two B1
            # processes.  Exact equivalence therefore uses the same explicit
            # deterministic no-dropout/eval policy on both sides while retaining
            # autograd, optimizer, and scheduler execution.
            model.eval()
            model_mode_policy = "equivalence_only_eval_no_dropout_with_gradients_v1"
        else:
            model.train()
            model_mode_policy = "normal_train_mode_v1"
        objective_weights = {
            key: value.default_weight for key, value in model.objectives.declarations.items()
        }
        adapter = DistributedObjectiveModel(model, objective_weights)
        ddp_kwargs: dict[str, object] = {
            **objective_ddp_kwargs(),
            "gradient_as_bucket_view": True,
            "broadcast_buffers": True,
        }
        if device.type == "xpu":
            ddp_kwargs.update(
                {"device_ids": [runtime.topology.local_rank], "output_device": runtime.topology.local_rank}
            )
        ddp = DistributedDataParallel(adapter, **ddp_kwargs)
        comm = _CommTiming(contract.world_size)
        ddp.register_comm_hook(comm, _timed_allreduce_hook)
        optimizer_config = OptimizerConfig()
        optimizer_build = build_adamw(model, optimizer_config)
        optimizer = optimizer_build.optimizer
        group_identity = parameter_group_identity(optimizer_build.declarations)
        scheduler = build_scheduler(
            optimizer,
            ScheduleConfig(warmup_steps=1_000, total_steps=100_000),
        )
        topology_digest = canonical_sha256(runtime.gathered_topology)
        scheduler_draws = TypedRootMixtureScheduler.from_config(
            MIXTURE_CONFIG, deterministic_seed=MIXTURE_SEED
        )
        physical_component = (
            PHYSICAL_EQUIVALENCE_COMPONENT
            if exact or contract.mode == "resume"
            else PHYSICAL_SCALE_COMPONENT
        )
        eligible = {
            "physical": (physical_component,),
            "trajectory": (TRAJECTORY_COMPONENT,),
            "mixed": tuple(
                binding.component_id for binding in PRODUCTION_COMPONENT_BINDINGS
            ),
        }[contract.root_family]
        draws = tuple(
            draw_global_component(
                scheduler_draws, step, eligible_component_ids=eligible
            )
            for step in range(contract.optimizer_steps)
        )
        draw_counts = Counter(item.component_id for item in draws)
        zero_occurrence_components = tuple(
            component_id for component_id in eligible if draw_counts[component_id] == 0
        )
        mixture_schedule_evidence = {
            "eligible_component_ids": list(eligible),
            "eligible_component_count": len(eligible),
            "draw_count_by_component": {
                component_id: draw_counts[component_id] for component_id in eligible
            },
            "drawn_component_ids": [
                component_id for component_id in eligible if draw_counts[component_id] > 0
            ],
            "drawn_component_count": sum(
                draw_counts[component_id] > 0 for component_id in eligible
            ),
            "deterministic_zero_occurrence_component_ids": list(
                zero_occurrence_components
            ),
            "declared_sampling_weight_by_component": {
                binding.component_id: str(binding.sampling_weight)
                for binding in PRODUCTION_COMPONENT_BINDINGS
                if binding.component_id in eligible
            },
            "full_frozen_task_balanced_component_set": (
                contract.root_family == "mixed"
                and tuple(eligible)
                == tuple(
                    binding.component_id
                    for binding in PRODUCTION_COMPONENT_BINDINGS
                )
            ),
            "scheduler_policy": "unchanged_m2d_typed_root_mixture_global_step_draw_v1",
            "silent_component_renormalization": False,
            "cross_stage_component_coverage": (
                {
                    "stability_zero_occurrence_component_ids": list(
                        zero_occurrence_components
                    ),
                    "separate_w12_physical_correctness_component_id": (
                        PHYSICAL_SCALE_COMPONENT
                    ),
                    "predecessor_manifest_required": True,
                    "interpretation": (
                        "seed_2026_steps_0_through_99_are_not_forced_or_rebalanced; "
                        "the separate passing W12 physical correctness stage supplies "
                        "the deterministic DAIR-C multimodal route evidence"
                    ),
                }
                if contract.mode == "stability"
                else None
            ),
        }
        if contract.mode == "stability" and zero_occurrence_components != (
            PHYSICAL_SCALE_COMPONENT,
        ):
            raise ContractValidationError(
                "Stability deterministic zero-occurrence component set changed"
            )
        catalogs: dict[str, PreparedCatalog] = {}
        if contract.root_family == "mixed":
            for component_id in eligible:
                required = draw_counts[component_id] * contract.per_rank_microbatch_size
                if required == 0:
                    continue
                prepared = prepare_owned_training_component(
                    component_id,
                    dataset_root=arguments.dataset_root.resolve(),
                    reference_root=arguments.reference_root.resolve(),
                    rank=rank,
                    world_size=contract.world_size,
                    required_local_samples=required,
                    local_batch_size=contract.per_rank_microbatch_size,
                    owner_seed=OWNER_SEED,
                    mixture_path=MIXTURE_CONFIG,
                    allow_uneven_owner_partition=True,
                )
                gathered = _gather_catalog(prepared.local_refs, device=device)
                gathered_preparations = all_gather_canonical_json(
                    {
                        "rank": rank,
                        "preparation": dict(prepared.preparation),
                    },
                    device=device,
                )
                global_refs = canonicalize_global_catalog(
                    gathered, component_id=component_id
                )
                catalogs[component_id] = PreparedCatalog(
                    component_id=component_id,
                    root_type=prepared.root_type,
                    global_refs=global_refs,
                    local_rows=dict(prepared.local_rows),
                    collision_inventory=prepared.collision_inventory,
                    preparation={
                        **dict(prepared.preparation),
                        "rank_preparations": list(gathered_preparations),
                        "global_selected_reset_candidate_count": sum(
                            int(row["preparation"]["selected_reset_candidate_count"])
                            for row in gathered_preparations
                        ),
                        "global_selected_continue_candidate_count": sum(
                            int(row["preparation"]["selected_continue_candidate_count"])
                            for row in gathered_preparations
                        ),
                        "global_selected_real_history_at_least_two_count": sum(
                            int(
                                row["preparation"][
                                    "selected_real_history_at_least_two_count"
                                ]
                            )
                            for row in gathered_preparations
                        ),
                        "global_empty_owner_rank_count": sum(
                            bool(row["preparation"]["owner_partition_empty"])
                            for row in gathered_preparations
                        ),
                        "global_underfilled_owner_rank_count": sum(
                            bool(row["preparation"]["owner_partition_underfilled"])
                            for row in gathered_preparations
                        ),
                        "global_catalog_sample_count": len(global_refs),
                        "global_catalog_sequence_count": len(
                            {item.sequence_key for item in global_refs}
                        ),
                        "global_catalog_digest": canonical_sha256(
                            [item.canonical_payload() for item in global_refs]
                        ),
                    },
                )
            continuation_preparation = {
                "selected_reset_candidate_count": sum(
                    int(value.preparation["global_selected_reset_candidate_count"])
                    for value in catalogs.values()
                ),
                "selected_continue_candidate_count": sum(
                    int(value.preparation["global_selected_continue_candidate_count"])
                    for value in catalogs.values()
                ),
                "selected_real_history_at_least_two_count": sum(
                    int(
                        value.preparation[
                            "global_selected_real_history_at_least_two_count"
                        ]
                    )
                    for value in catalogs.values()
                ),
                "policy": "owner_affine_unique_chronological_prefix_evidence_v1",
            }
            mixture_schedule_evidence["catalog_persistence_preparation"] = (
                continuation_preparation
            )
            if contract.mode == "stability" and (
                continuation_preparation["selected_reset_candidate_count"] <= 0
                or continuation_preparation["selected_continue_candidate_count"] <= 0
                or continuation_preparation[
                    "selected_real_history_at_least_two_count"
                ]
                <= 0
            ):
                raise ContractValidationError(
                    "Mixed stability catalogs lack RESET/CONTINUE real-history evidence"
                )
        elif draw_counts[physical_component]:
            if physical_component == PHYSICAL_EQUIVALENCE_COMPONENT:
                catalogs[physical_component] = _prepare_physical_catalog(
                    arguments.dataset_root.resolve(),
                    rank=rank,
                    world_size=contract.world_size,
                    required_local_samples=(
                        2
                        if contract.mode == "reference"
                        else draw_counts[physical_component]
                        * contract.per_rank_microbatch_size
                    ),
                    local_batch_size=contract.per_rank_microbatch_size,
                    exact_fixture=exact,
                    require_continuation=contract.mode == "resume",
                    device=device,
                )
            else:
                catalogs[physical_component] = _prepare_dair_physical_catalog(
                    arguments.dataset_root.resolve(),
                    arguments.reference_root.resolve(),
                    rank=rank,
                    world_size=contract.world_size,
                    required_local_samples=(
                        draw_counts[physical_component]
                        * contract.per_rank_microbatch_size
                    ),
                    device=device,
                )
        if contract.root_family != "mixed" and draw_counts[TRAJECTORY_COMPONENT]:
            catalogs[TRAJECTORY_COMPONENT] = _prepare_trajectory_catalog(
                arguments.dataset_root.resolve(),
                rank=rank,
                world_size=contract.world_size,
                required_local_samples=(
                    2 if contract.mode == "reference" else draw_counts[TRAJECTORY_COMPONENT] * contract.per_rank_microbatch_size
                ),
                exact_fixture=exact,
                device=device,
            )

        selected_catalog_collision_audit = (
            _require_cross_component_sequence_identity_safety(catalogs)
        )
        mixture_schedule_evidence["selected_catalog_collision_audit"] = (
            selected_catalog_collision_audit
        )

        catalog_digests = {
            key: canonical_sha256(
                [
                    item.canonical_payload()
                    for item in sorted(
                        value.global_refs,
                        key=lambda sample: (
                            sample.sequence_key,
                            sample.chronological_index,
                            sample.sample_uid,
                        ),
                    )
                ]
            )
            for key, value in catalogs.items()
        }
        last_batch_policy = (
            LastBatchPolicy.EXACT_DENOMINATOR_AWARE_UNEVEN
            if contract.root_family == "mixed"
            else LastBatchPolicy.DROP_SYNCHRONIZED_TAIL
        )
        mixture_schedule_evidence["last_batch_policy"] = last_batch_policy.value
        mixture_schedule_evidence["rank_batch_cardinality_policy"] = (
            "exact_denominator_aware_unique_uneven_v1"
            if last_batch_policy is LastBatchPolicy.EXACT_DENOMINATOR_AWARE_UNEVEN
            else "fixed_complete_rank_local_microbatch_v1"
        )
        ownership_state = _ownership_checkpoint_state(
            catalogs,
            world_size=contract.world_size,
            catalog_digests=catalog_digests,
        )
        local_schedule_preflight = _preflight_persistence_stream_schedule(
            draws,
            catalogs,
            rank=rank,
            world_size=contract.world_size,
            local_batch_size=contract.per_rank_microbatch_size,
            last_batch_policy=last_batch_policy,
        )
        schedule_preflight_by_rank = all_gather_canonical_json(
            local_schedule_preflight, device=device
        )
        persistence_stream_evidence = _persistence_stream_evidence(
            complete_collision_census=complete_collision_census,
            selected_catalog_collision_audit=selected_catalog_collision_audit,
            schedule_preflight_by_rank=schedule_preflight_by_rank,
            ownership_state=ownership_state,
        )
        checkpoint_split = max(1, contract.optimizer_steps // 2)
        resume_phase = arguments.resume_phase if contract.mode == "resume" else None
        stability_checkpoint_root: Path | None = None
        stability_resume_binding: Mapping[str, object] | None = None
        stability_checkpoint_load_root: Path | None = None
        stability_checkpoint_load_run_id = contract.run_id
        stability_checkpoint_load_git: Mapping[str, object] = git
        if resume_phase == "save_half":
            start_step, end_step = 0, checkpoint_split
        elif resume_phase == "load_half":
            start_step, end_step = checkpoint_split, contract.optimizer_steps
        else:
            start_step, end_step = 0, contract.optimizer_steps
        if contract.mode == "stability":
            stability_checkpoint_root = _stability_checkpoint_root(arguments)
            stability_checkpoint_load_root = stability_checkpoint_root
            if arguments.stability_checkpoint_migration_only:
                stability_resume_binding = _stability_migration_source_binding(
                    arguments
                )
                assert arguments.stability_migration_source_checkpoint_root is not None
                stability_checkpoint_load_root = (
                    arguments.stability_migration_source_checkpoint_root
                )
                stability_checkpoint_load_run_id = str(
                    arguments.stability_migration_source_run_id
                )
                stability_checkpoint_load_git = {
                    **dict(git),
                    "commit_sha": str(
                        arguments.stability_migration_source_git_commit_sha
                    ),
                    "dirty": False,
                }
            else:
                stability_resume_binding = _discover_stability_checkpoint(
                    stability_checkpoint_root,
                    run_id=contract.run_id,
                    optimizer_steps=contract.optimizer_steps,
                )
            if stability_resume_binding is not None:
                start_step = int(
                    stability_resume_binding["completed_global_steps"]
                )
        artifact_contract = _artifact_contract(
            contract,
            resume_phase=resume_phase,
        )
        runtime_evidence = _runtime_evidence(contract)

        def deterministic_progress(
            step_limit: int,
        ) -> tuple[
            Counter[str], dict[PersistenceStreamKey, tuple[int, int]]
        ]:
            counts: Counter[str] = Counter()
            cursors: dict[PersistenceStreamKey, tuple[int, int]] = {}
            for deterministic_step in range(step_limit):
                deterministic_draw = draws[deterministic_step]
                deterministic_catalog = catalogs[deterministic_draw.component_id]
                deterministic_plan = build_rank_epoch_plan(
                    draw=deterministic_draw,
                    samples=deterministic_catalog.global_refs,
                    epoch=0,
                    rank=rank,
                    world_size=contract.world_size,
                    local_batch_size=contract.per_rank_microbatch_size,
                    owner_seed=OWNER_SEED,
                    order_seed=ORDER_SEED,
                    last_batch_policy=last_batch_policy,
                )
                local_index = counts[deterministic_draw.component_id]
                counts[deterministic_draw.component_id] += 1
                deterministic_batch = deterministic_plan.local_batches[local_index]
                for sample, boundary in zip(
                    deterministic_batch.samples,
                    deterministic_batch.state_boundaries,
                    strict=True,
                ):
                    key = sample.persistence_stream_key
                    assert_same_persistence_stream(
                        boundary.persistence_stream_key, key
                    )
                    previous = cursors.get(key)
                    if boundary.action.value == "reset":
                        if previous is not None:
                            raise ContractValidationError(
                                "Deterministic resume plan resets a resident stream"
                            )
                        cursor = 1
                    elif boundary.action.value == "continue":
                        if (
                            previous is None
                            or previous[1]
                            != boundary.previous_chronological_index
                        ):
                            raise ContractValidationError(
                                "Deterministic resume plan stream prior differs"
                            )
                        cursor = previous[0] + 1
                    else:
                        raise ContractValidationError(
                            "Deterministic resume plan action is unknown"
                        )
                    cursors[key] = (cursor, sample.chronological_index)
            return counts, cursors

        expected_occurrences, expected_stream_cursors = deterministic_progress(
            start_step
        )
        occurrences: Counter[str] = Counter(expected_occurrences)
        state_cache: dict[PersistenceStreamKey, CachedPersistenceState] = {}
        step_records: list[dict[str, object]] = []
        gathered_step_records: list[tuple[Mapping[str, object], ...]] = []
        objective_diagnostic_components_seen: set[str] = set()
        acos_diagnostic_completed = False
        memory_module_diagnostic_completed = False
        checkpoint_record: Mapping[str, object] | None = None
        latest_stability_checkpoint_record: Mapping[str, object] | None = None
        equivalence_prediction_tensors: dict[str, torch.Tensor] = {}
        equivalence_prediction_identity: list[Mapping[str, object]] = []
        equivalence_global_sample_uids: tuple[str, ...] = ()
        loaded_initial_sampler_state: Mapping[str, object] | None = None
        loaded_validation_continuation: Mapping[str, object] | None = None
        stage_gradient_module_coverage: dict[BatchRootType, set[str]] = {}
        executed_gradient_roots: set[BatchRootType] = set()
        if resume_phase == "load_half" or stability_resume_binding is not None:
            checkpoint_source = (
                stability_resume_binding
                if stability_resume_binding is not None
                else incoming_checkpoint_record
            )
            if not isinstance(checkpoint_source, Mapping):
                raise ContractValidationError(
                    "Fresh continuation lacks its reverified checkpoint record"
                )
            expected_sampler_state = {
                "next_global_step": start_step,
                "component_occurrences": dict(expected_occurrences),
                "mixture_state": dict(
                    scheduler_draws.state_dict(global_step=start_step)
                ),
                "persistence_stream_policy_id": PERSISTENCE_STREAM_POLICY_ID,
                "cursor_policy_id": PERSISTENCE_STREAM_CURSOR_POLICY_ID,
                "checkpoint_policy_id": PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID,
                "stream_cursors": [
                    PersistenceStreamCursor(
                        key, current_cursor, chronological_index
                    ).canonical_payload()
                    for key, (
                        current_cursor,
                        chronological_index,
                    ) in sorted(expected_stream_cursors.items())
                ],
                "world_ledger_snapshot_stream_order": [
                    key.canonical_json() for key in sorted(expected_stream_cursors)
                ],
                "world_ledger_snapshot_stream_binding_scheme": (
                    PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME
                ),
            }
            (
                state_cache,
                checkpoint_record,
                loaded_initial_sampler_state,
            ) = _load_checkpoint_fresh(
                checkpoint_root=(
                    stability_checkpoint_load_root
                    if stability_checkpoint_root is not None
                    else arguments.checkpoint_root
                ),
                manifest_relative_path=str(
                    checkpoint_source["manifest_relative_path"]
                ),
                manifest_sha256=str(checkpoint_source["manifest_sha256"]),
                run_id=stability_checkpoint_load_run_id,
                checkpoint_id=str(
                    checkpoint_source.get(
                        "checkpoint_id", f"step-{start_step:06d}"
                    )
                ),
                rank=rank,
                world_size=contract.world_size,
                gathered_topology=runtime.gathered_topology,
                git=stability_checkpoint_load_git,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                expected_sampler_state=expected_sampler_state,
                expected_ownership_state=ownership_state,
                ledger_config=model.world_ledger.config,
                device=device,
            )
            if stability_resume_binding is not None:
                latest_stability_checkpoint_record = checkpoint_record
            if resume_phase != "load_half":
                loaded_validation_continuation = (
                    _validate_rank_validation_continuation(
                        loaded_initial_sampler_state.get(
                            "rank_validation_continuation"
                        ),
                        rank=rank,
                        world_size=contract.world_size,
                        completed_global_steps=start_step,
                    )
                )
                if arguments.stability_checkpoint_migration_only:
                    if (
                        stability_checkpoint_root is None
                        or stability_migration_git_attestation is None
                        or not isinstance(checkpoint_record, Mapping)
                        or loaded_initial_sampler_state is None
                    ):
                        raise ContractValidationError(
                            "Stability migration lacks its verified source state"
                        )
                    migration_checkpoint_topology = _checkpoint_topology(
                        runtime.gathered_topology
                    )
                    source_checkpoint_record = dict(checkpoint_record)
                    source_boundary = _stability_migration_state_boundary(
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        sampler_state=loaded_initial_sampler_state,
                        ownership_state=ownership_state,
                        state_cache=state_cache,
                        topology=migration_checkpoint_topology,
                        rank=rank,
                    )
                    migrated_checkpoint_id = _stability_checkpoint_attempt_id(
                        start_step
                    ).replace("-attempt-", "-migrated-", 1)
                    state_cache, target_checkpoint_record = _checkpoint_and_reload(
                        checkpoint_root=stability_checkpoint_root,
                        run_id=contract.run_id,
                        rank=rank,
                        world_size=contract.world_size,
                        gathered_topology=runtime.gathered_topology,
                        git=git,
                        progress=TrainingProgress(
                            start_step, start_step, start_step, 0
                        ),
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        sampler_state=loaded_initial_sampler_state,
                        ownership_state=ownership_state,
                        state_cache=state_cache,
                        ledger_config=model.world_ledger.config,
                        device=device,
                        checkpoint_id=migrated_checkpoint_id,
                    )
                    target_boundary = _stability_migration_state_boundary(
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        sampler_state=loaded_initial_sampler_state,
                        ownership_state=ownership_state,
                        state_cache=state_cache,
                        topology=migration_checkpoint_topology,
                        rank=rank,
                    )
                    if source_boundary != target_boundary:
                        raise ContractValidationError(
                            "Stability checkpoint migration changed scientific state"
                        )
                    migration_rank_rows = all_gather_canonical_json(
                        _bounded_collective_payload(
                            {
                                "rank": rank,
                                "source_rank_shard_sha256": source_checkpoint_record[
                                    "rank_shard_sha256"
                                ],
                                "target_rank_shard_sha256": target_checkpoint_record[
                                    "rank_shard_sha256"
                                ],
                                "scientific_state_boundary_sha256": source_boundary[
                                    "canonical_boundary_sha256"
                                ],
                                "source_and_target_scientific_state_equal": True,
                            },
                            label="stability_checkpoint_migration_rank_binding",
                        ),
                        device=device,
                    )
                    if (
                        [row["rank"] for row in migration_rank_rows]
                        != list(range(contract.world_size))
                        or any(
                            row.get("source_and_target_scientific_state_equal")
                            is not True
                            for row in migration_rank_rows
                        )
                    ):
                        raise ContractValidationError(
                            "Stability migration rank-state evidence is incomplete"
                        )
                    if rank == 0:
                        source_root = (
                            arguments.stability_migration_source_checkpoint_root
                        )
                        assert source_root is not None
                        attestation_payload = _attach_payload_digest(
                            {
                                "format_id": (
                                    STABILITY_CHECKPOINT_MIGRATION_ATTESTATION_FORMAT_ID
                                ),
                                "migration_policy_id": (
                                    STABILITY_CHECKPOINT_MIGRATION_POLICY_ID
                                ),
                                "source_git_commit_sha": str(
                                    arguments.stability_migration_source_git_commit_sha
                                ),
                                "target_git_commit_sha": str(git["commit_sha"]),
                                "source_to_target_git_diff": dict(
                                    stability_migration_git_attestation
                                ),
                                "source_checkpoint": {
                                    "checkpoint_root_repository_relative_path": (
                                        source_root.relative_to(ROOT.resolve()).as_posix()
                                    ),
                                    "run_id": str(
                                        arguments.stability_migration_source_run_id
                                    ),
                                    "completed_global_steps": start_step,
                                    "checkpoint_id": str(
                                        arguments.stability_migration_source_checkpoint_id
                                    ),
                                    "manifest_relative_path": str(
                                        arguments.stability_migration_source_manifest_relative_path
                                    ),
                                    "manifest_sha256": str(
                                        arguments.stability_migration_source_manifest_sha256
                                    ),
                                },
                                "target_checkpoint": {
                                    "checkpoint_root_repository_relative_path": (
                                        stability_checkpoint_root.relative_to(
                                            ROOT.resolve()
                                        ).as_posix()
                                    ),
                                    "run_id": contract.run_id,
                                    "completed_global_steps": start_step,
                                    "checkpoint_id": target_checkpoint_record[
                                        "checkpoint_id"
                                    ],
                                    "manifest_relative_path": target_checkpoint_record[
                                        "manifest_relative_path"
                                    ],
                                    "manifest_sha256": target_checkpoint_record[
                                        "manifest_sha256"
                                    ],
                                },
                                "rank_state_migration": list(migration_rank_rows),
                                "scientific_state_changed": False,
                                "pretraining_optimizer_steps_executed": 0,
                            }
                        )
                        attestation_path = (
                            stability_checkpoint_root / "migration-attestation.json"
                        )
                        _write_artifact(attestation_path, attestation_payload)
                        print(
                            "M2E_STABILITY_CHECKPOINT_MIGRATION "
                            + json.dumps(
                                {
                                    "event": "checkpoint_migration_completed",
                                    "run_id": contract.run_id,
                                    "completed_optimizer_steps": start_step,
                                    "source_checkpoint_id": str(
                                        arguments.stability_migration_source_checkpoint_id
                                    ),
                                    "target_checkpoint_id": target_checkpoint_record[
                                        "checkpoint_id"
                                    ],
                                    "attestation": str(attestation_path),
                                    "attestation_sha256": _sha256(attestation_path),
                                    "pretraining_optimizer_steps_executed": 0,
                                },
                                sort_keys=True,
                            ),
                            flush=True,
                        )
                    runtime.barrier()
                    return
                checkpoint_record = None
            if set(state_cache) != set(expected_stream_cursors):
                raise ContractValidationError("Fresh resume state-cache identities differ")

        execution_initial_sampler_state = _sampler_checkpoint_state(
            next_global_step=start_step,
            component_occurrences=dict(occurrences),
            mixture_state=dict(
                scheduler_draws.state_dict(global_step=start_step)
            ),
            state_cache=state_cache,
        )
        if loaded_initial_sampler_state is not None:
            comparable_loaded_sampler = dict(loaded_initial_sampler_state)
            comparable_loaded_sampler.pop("rank_validation_continuation", None)
            if comparable_loaded_sampler != dict(execution_initial_sampler_state):
                raise ContractValidationError(
                    "Fresh resume initial sampler state differs from loaded checkpoint"
                )
        initial_sampler_state = execution_initial_sampler_state
        if loaded_validation_continuation is not None:
            step_records = [
                dict(row)
                for row in loaded_validation_continuation["step_records"]
            ]
            if rank == 0:
                print(
                    "M2E_FINALIZATION_PROGRESS "
                    + json.dumps(
                        {
                            "event": "restored_history_gather_started",
                            "restored_step_count": len(step_records),
                            "run_id": contract.run_id,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
            diagnostics = loaded_validation_continuation["diagnostic_state"]
            assert isinstance(diagnostics, Mapping)
            objective_diagnostic_components_seen = set(
                diagnostics["objective_diagnostic_components_seen"]
            )
            acos_diagnostic_completed = bool(
                diagnostics["acos_diagnostic_completed"]
            )
            memory_module_diagnostic_completed = bool(
                diagnostics["memory_module_diagnostic_completed"]
            )
            stage_gradient_module_coverage = {
                BatchRootType(root): set(names)
                for root, names in diagnostics[
                    "stage_gradient_module_coverage"
                ].items()
            }
            executed_gradient_roots = {
                BatchRootType(root)
                for root in diagnostics["executed_gradient_roots"]
            }
            for history_index, historical_record in enumerate(step_records, start=1):
                gathered_step_records.append(
                    all_gather_canonical_json(
                        _bounded_collective_payload(
                            _compact_step_record(historical_record),
                            label="restored_compact_step_record",
                        ),
                        device=device,
                    )
                )
                if rank == 0 and (
                    history_index % 10 == 0 or history_index == len(step_records)
                ):
                    print(
                        "M2E_FINALIZATION_PROGRESS "
                        + json.dumps(
                            {
                                "event": "restored_history_gather_progress",
                                "restored_steps_gathered": history_index,
                                "restored_step_count": len(step_records),
                                "run_id": contract.run_id,
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
            initial_sampler_state = dict(
                loaded_validation_continuation["initial_boundary"]
            )["initial_sampler_state"]
        if start_step == 0 and (
            execution_initial_sampler_state["stream_cursors"]
            or execution_initial_sampler_state["world_ledger_snapshot_stream_order"]
            or execution_initial_sampler_state[
                "world_ledger_snapshot_stream_bindings"
            ]
        ):
            raise ContractValidationError(
                "Fresh M2E run begins with an impossible persistence cursor"
            )

        # This identity is the actual parameter state at the execution
        # boundary.  In load-half it must be sampled only after the immutable
        # checkpoint has restored the model, never from the throwaway fresh
        # initialization constructed earlier in this process.
        if rank == 0:
            print(
                "M2E_FINALIZATION_PROGRESS "
                + json.dumps(
                    {
                        "event": "initial_state_digest_started",
                        "run_id": contract.run_id,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        initial_parameter = sampled_parameter_digest(model)
        assert_rank_digest_consensus(
            str(initial_parameter["digest"]), label="initial_parameter", device=device
        )
        initial_full_trainable_state = _full_tensor_state_digest(
            {
                name: parameter
                for name, parameter in model.named_parameters()
                if parameter.requires_grad
            },
            state_kind="model_trainable_parameters",
        )
        initial_checkpoint_model_state, _initial_checkpoint_model_identity = (
            _checkpoint_model_state(model)
        )
        initial_full_checkpoint_model_state = _full_tensor_state_digest(
            initial_checkpoint_model_state,
            state_kind="checkpoint_mutable_model_state",
        )
        del initial_checkpoint_model_state
        initial_full_optimizer_state = _full_tensor_state_digest(
            optimizer.state_dict(), state_kind="optimizer_state"
        )
        initial_scheduler_state = scheduler.state_dict()
        initial_rng_envelope = capture_rng_state()
        initial_rng_state = _rng_state_digest(initial_rng_envelope)
        initial_rank_local_rng_state_digest = (
            distributed_rank_local_rng_state_digest(
                initial_rng_envelope,
                topology=_checkpoint_topology(runtime.gathered_topology),
                rank=rank,
            )
        )
        assert_rank_digest_consensus(
            str(initial_full_trainable_state["canonical_sha256"]),
            label="initial_full_trainable_state",
            device=device,
        )
        assert_rank_digest_consensus(
            str(initial_full_checkpoint_model_state["canonical_sha256"]),
            label="initial_full_checkpoint_model_state",
            device=device,
        )
        assert_rank_digest_consensus(
            str(initial_full_optimizer_state["canonical_sha256"]),
            label="initial_full_optimizer_state",
            device=device,
        )
        assert_rank_digest_consensus(
            canonical_sha256(initial_scheduler_state),
            label="initial_scheduler_state",
            device=device,
        )

        # Retain the state actually loaded by this process before a continued
        # stability run restores the original run-start boundary for the
        # logical N-step artifact.  This lets capture independently bind a
        # resumed process to the immutable checkpoint it actually loaded.
        process_start_state_boundaries_by_rank: list[Mapping[str, object]] = []
        if contract.mode == "stability":
            checkpoint_topology = _checkpoint_topology(runtime.gathered_topology)
            process_start_state_boundary = {
                "full_trainable_state_digest": initial_full_trainable_state,
                "full_checkpoint_model_state_digest": (
                    initial_full_checkpoint_model_state
                ),
                "full_optimizer_state_digest": initial_full_optimizer_state,
                "scheduler_state": initial_scheduler_state,
                "rank_local_rng_state_digest": (
                    distributed_rank_local_rng_state_digest(
                        capture_rng_state(),
                        topology=checkpoint_topology,
                        rank=rank,
                    )
                ),
                "sampler_state_sha256": canonical_sha256(
                    loaded_initial_sampler_state
                    if loaded_initial_sampler_state is not None
                    else execution_initial_sampler_state
                ),
                "ownership_state_sha256": canonical_sha256(ownership_state),
                "persistence_state_cache_sha256": canonical_sha256(
                    _stability_restart_cache_rows(state_cache)
                ),
            }
            gathered_process_boundaries = all_gather_canonical_json(
                _bounded_collective_payload(
                    {
                        "rank": rank,
                        "process_start_state_boundary": (
                            process_start_state_boundary
                        ),
                    },
                    label="stability_process_start_state_boundary",
                ),
                device=device,
            )
            if [row.get("rank") for row in gathered_process_boundaries] != list(
                range(contract.world_size)
            ) or any(
                not isinstance(row.get("process_start_state_boundary"), Mapping)
                for row in gathered_process_boundaries
            ):
                raise ContractValidationError(
                    "Stability process-start boundaries are not rank-complete"
                )
            process_start_state_boundaries_by_rank = [
                dict(row["process_start_state_boundary"])
                for row in gathered_process_boundaries
            ]

        if loaded_validation_continuation is not None:
            original_boundary = loaded_validation_continuation["initial_boundary"]
            assert isinstance(original_boundary, Mapping)
            initial_parameter = original_boundary["initial_parameter_digest"]
            initial_full_trainable_state = original_boundary[
                "initial_full_trainable_state_digest"
            ]
            initial_full_checkpoint_model_state = original_boundary[
                "initial_full_checkpoint_model_state_digest"
            ]
            initial_full_optimizer_state = original_boundary[
                "initial_full_optimizer_state_digest"
            ]
            initial_scheduler_state = original_boundary["initial_scheduler_state"]
            initial_rng_state = original_boundary["initial_rng_state"]
            initial_sampler_state = original_boundary["initial_sampler_state"]
            for label, value in (
                ("continued_initial_parameter", initial_parameter),
                (
                    "continued_initial_full_trainable_state",
                    initial_full_trainable_state,
                ),
                (
                    "continued_initial_full_checkpoint_model_state",
                    initial_full_checkpoint_model_state,
                ),
                (
                    "continued_initial_full_optimizer_state",
                    initial_full_optimizer_state,
                ),
                ("continued_initial_scheduler_state", initial_scheduler_state),
            ):
                assert_rank_digest_consensus(
                    canonical_sha256(value), label=label, device=device
                )

        if rank == 0:
            print(
                "M2E_FINALIZATION_PROGRESS "
                + json.dumps(
                    {
                        "event": "initial_state_digest_consensus_completed",
                        "run_id": contract.run_id,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

        initial_validation_boundary = {
            "initial_parameter_digest": initial_parameter,
            "initial_full_trainable_state_digest": initial_full_trainable_state,
            "initial_full_checkpoint_model_state_digest": (
                initial_full_checkpoint_model_state
            ),
            "initial_full_optimizer_state_digest": initial_full_optimizer_state,
            "initial_scheduler_state": initial_scheduler_state,
            "initial_rng_state": initial_rng_state,
            "initial_sampler_state": initial_sampler_state,
        }
        progress_journal = _progress_journal_path(arguments.output)
        progress_record_sha256: str | None = None
        if rank == 0:
            progress_record_sha256 = _append_progress_journal(
                progress_journal,
                {
                    "event": (
                        "validation_resumed"
                        if stability_resume_binding is not None
                        else "validation_started"
                    ),
                    "run_id": contract.run_id,
                    "scaling_study_id": contract.scaling_study_id,
                    "mode": contract.mode,
                    "root_family": contract.root_family,
                    "world_size": contract.world_size,
                    "start_global_step": start_step,
                    "contract_optimizer_steps": contract.optimizer_steps,
                    "checkpoint_interval_steps": (
                        STABILITY_CHECKPOINT_INTERVAL_STEPS
                        if contract.mode == "stability"
                        else None
                    ),
                    "resumed_checkpoint": stability_resume_binding,
                    "git_commit_sha": git["commit_sha"],
                },
                previous_record_sha256=None,
            )
            print(
                "M2E_PROGRESS "
                + json.dumps(
                    {
                        "event": (
                            "validation_resumed"
                            if stability_resume_binding is not None
                            else "validation_started"
                        ),
                        "start_global_step": start_step,
                        "contract_optimizer_steps": contract.optimizer_steps,
                        "journal": str(progress_journal),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

        for global_step in range(start_step, end_step):
            if device.type == "xpu":
                torch.xpu.reset_peak_memory_stats(device)
            draw = draws[global_step]
            catalog = catalogs[draw.component_id]
            plan = build_rank_epoch_plan(
                draw=draw,
                samples=catalog.global_refs,
                epoch=0,
                rank=rank,
                world_size=contract.world_size,
                local_batch_size=contract.per_rank_microbatch_size,
                owner_seed=OWNER_SEED,
                order_seed=ORDER_SEED,
                last_batch_policy=last_batch_policy,
            )
            batch_index = occurrences[draw.component_id]
            occurrences[draw.component_id] += 1
            if batch_index >= len(plan.local_batches):
                raise ContractValidationError("Distributed sampler exhausted before bounded run")
            local_batch = plan.local_batches[batch_index]
            local_rank_empty = local_batch.is_empty
            pre_step_barrier_seconds = runtime.barrier()
            primary_step_started = time.perf_counter()
            global_batch_rows = all_gather_canonical_json(
                {
                    "rank": rank,
                    "sample_uids": [item.sample_uid for item in local_batch.samples],
                },
                device=device,
            )
            if [int(row["rank"]) for row in global_batch_rows] != list(
                range(contract.world_size)
            ):
                raise ContractValidationError("Global batch rank identities are incomplete")
            rank_realized_sample_counts = tuple(
                len(row["sample_uids"]) for row in global_batch_rows
            )
            active_rank_ids = tuple(
                index
                for index, count in enumerate(rank_realized_sample_counts)
                if count > 0
            )
            empty_rank_ids = tuple(
                index
                for index, count in enumerate(rank_realized_sample_counts)
                if count == 0
            )
            global_sample_uids = tuple(
                str(uid)
                for row in global_batch_rows
                for uid in row["sample_uids"]
            )
            if (
                not global_sample_uids
                or len(global_sample_uids) > contract.global_batch_size
                or len(set(global_sample_uids)) != len(global_sample_uids)
            ):
                raise ContractValidationError("Global batch sample occurrence is not unique")
            if (
                last_batch_policy is not LastBatchPolicy.EXACT_DENOMINATOR_AWARE_UNEVEN
                and len(global_sample_uids) != contract.global_batch_size
            ):
                raise ContractValidationError(
                    "Fixed-cardinality global batch differs from nominal capacity"
                )
            global_sample_uids = tuple(sorted(global_sample_uids))
            if exact:
                if equivalence_global_sample_uids:
                    raise ContractValidationError(
                        "Exact equivalence attempted more than one captured optimizer step"
                    )
                equivalence_global_sample_uids = global_sample_uids
            ref_by_uid = {item.sample_uid: item for item in catalog.global_refs}
            try:
                global_samples = tuple(ref_by_uid[uid] for uid in global_sample_uids)
            except KeyError as error:
                raise ContractValidationError("Global batch sample is outside catalog") from error
            step_seed, step_seed_anchor = rank_independent_step_seed(
                draw, global_samples
            )
            empty_forward = (
                EmptyLocalRankForward(
                    component_id=draw.component_id,
                    root_type=draw.root_type,
                    global_step=global_step,
                    local_batch_index=local_batch.batch_index,
                )
                if local_rank_empty
                else None
            )
            if local_rank_empty:
                cpu_batch = None
                descriptors: tuple[object, ...] = ()
                cpu_supervision = None
                cpu_query = None
                cpu_microbatches: tuple[
                    tuple[object, tuple[object, ...], object, object], ...
                ] = ()
                input_timing = _empty_rank_input_timing()
                prior = None
                ordinal_cross_call_proofs: tuple[
                    OrdinalCrossCallMonotoneProof, ...
                ] = ()
                transient_xpu_prior_tensor_bytes = 0
                boundary_records: list[dict[str, object]] = []
                separation_evidence: Mapping[str, object] = {
                    "model_input_interface_version": "1.0.2",
                    "root_type": draw.root_type.value,
                    "sample_uids": [],
                    "target_free_projection_applied_inside_frozen_model": (
                        "not_applicable_explicit_empty_owner_rank"
                    ),
                    "supervision_sidecar_is_separate_from_model_input": True,
                    "ground_truth_identity_used_as_inference_or_association_input": False,
                    "future_target_rows_entering_m2a": 0,
                    "policy": "explicit_empty_owner_rank_no_local_model_input_v1",
                }
                supervision_identity: Mapping[str, object] = {
                    "root_type": draw.root_type.value,
                    "samples": [],
                    "identity_digest": canonical_sha256([]),
                    "local_rank_empty": True,
                }
            else:
                (
                    cpu_batch,
                    descriptors,
                    cpu_supervision,
                    cpu_query,
                    input_timing,
                ) = _prepare_case(
                    catalog,
                    local_batch.samples,
                    dataset_root=arguments.dataset_root.resolve(),
                    objective_ids=tuple(sorted(model.objectives.declarations)),
                )
                cpu_microbatches = ()
                if exact and len(local_batch.samples) > 1:
                    prepared_microbatches = tuple(
                        _prepare_case(
                            catalog,
                            (sample,),
                            dataset_root=arguments.dataset_root.resolve(),
                            objective_ids=tuple(
                                sorted(model.objectives.declarations)
                            ),
                        )
                        for sample in local_batch.samples
                    )
                    cpu_microbatches = tuple(
                        (batch, micro_descriptors, supervision, query)
                        for (
                            batch,
                            micro_descriptors,
                            supervision,
                            query,
                            _timing,
                        ) in prepared_microbatches
                    )
                    input_timing = _combine_input_timings(
                        (
                            input_timing,
                            *(timing for *_, timing in prepared_microbatches),
                        )
                    )
                input_timing = dict(input_timing)
                synchronize_device(device)
                prior_cpu_started = time.process_time()
                prior_started = time.perf_counter()
                (
                    prior,
                    ordinal_cross_call_proofs,
                    boundary_records,
                ) = _prepare_prior_state(
                    local_batch,
                    state_cache,
                    ledger_config=model.world_ledger.config,
                    device=device,
                )
                synchronize_device(device)
                prior_state_preparation_seconds = time.perf_counter() - prior_started
                prior_state_cpu_seconds = max(
                    0.0, time.process_time() - prior_cpu_started
                )
                input_timing = dict(
                    _input_timing_with_prior_state(
                        input_timing,
                        prior_wall_seconds=prior_state_preparation_seconds,
                        prior_cpu_seconds=prior_state_cpu_seconds,
                    )
                )
                transient_xpu_prior_tensor_bytes = _logical_tensor_bytes(prior)
                separation_evidence = None
                supervision_identity = None
            optimizer.zero_grad(set_to_none=True)
            h2d_started = time.perf_counter()
            device_batch = (
                None
                if local_rank_empty or cpu_microbatches
                else move_tensors(cpu_batch, device)
            )
            device_supervision = (
                None
                if local_rank_empty or cpu_microbatches
                else move_tensors(cpu_supervision, device)
            )
            device_query = (
                None
                if local_rank_empty or cpu_microbatches
                else move_tensors(cpu_query, device)
            )
            device_microbatches = tuple(
                (
                    move_tensors(micro_batch, device),
                    micro_descriptors,
                    move_tensors(micro_supervision, device),
                    move_tensors(micro_query, device),
                )
                for (
                    micro_batch,
                    micro_descriptors,
                    micro_supervision,
                    micro_query,
                ) in cpu_microbatches
            )
            synchronize_device(device)
            h2d_seconds = time.perf_counter() - h2d_started
            comm.reset()
            forward_started = time.perf_counter()
            memory_module_monitor = ModuleOutputMemoryMonitor(
                model,
                enabled=(
                    not local_rank_empty and not memory_module_diagnostic_completed
                ),
            )
            with memory_module_monitor:
                if empty_forward is not None:
                    loss = ddp(empty_local_rank=empty_forward)
                elif device_microbatches:
                    if prior is not None:
                        raise ContractValidationError(
                            "Exact sample-local accumulation does not accept prior state"
                        )
                    loss = ddp(
                        canonical_microbatches=tuple(
                            CanonicalMicrobatchForward(
                                args=(
                                    micro_batch,
                                    micro_descriptors,
                                    micro_supervision,
                                    micro_query,
                                ),
                                kwargs={
                                    "prior": None,
                                    "ordinal_cross_call_proofs": (),
                                    "mask_unit": TrainingMaskUnit.EVIDENCE_TOKEN,
                                    "mask_fraction": 0.25,
                                    "deterministic_seed": step_seed,
                                    "bf16": contract.precision == "bf16",
                                },
                            )
                            for (
                                micro_batch,
                                micro_descriptors,
                                micro_supervision,
                                micro_query,
                            ) in device_microbatches
                        )
                    )
                else:
                    loss = ddp(
                        device_batch,
                        descriptors,
                        device_supervision,
                        device_query,
                        prior=prior,
                        ordinal_cross_call_proofs=ordinal_cross_call_proofs,
                        mask_unit=TrainingMaskUnit.EVIDENCE_TOKEN,
                        mask_fraction=0.25,
                        deterministic_seed=step_seed,
                        bf16=contract.precision == "bf16",
                    )
            memory_module_output = memory_module_monitor.to_dict()
            if memory_module_monitor.enabled:
                memory_module_diagnostic_completed = True
            synchronize_device(device)
            forward_seconds = time.perf_counter() - forward_started
            if not bool(torch.isfinite(loss.detach()).item()):
                raise ContractValidationError("Distributed total loss is non-finite")
            backward_started = time.perf_counter()
            loss.backward()
            synchronize_device(device)
            backward_seconds = time.perf_counter() - backward_started
            optimizer_started = time.perf_counter()
            optimizer.step()
            scheduler.step()
            synchronize_device(device)
            optimizer_seconds = time.perf_counter() - optimizer_started
            primary_step_seconds = time.perf_counter() - primary_step_started
            # Preserve the primary optimizer-boundary allocator reading before
            # any excluded diagnostics.  Host RSS is sampled separately below,
            # only after the persistent host ledger cache has been materialized.
            primary_device_memory = _xpu_memory(device)
            snapshot_bytes = adapter.consume_world_snapshot_bytes()
            ledger_capacity = _world_ledger_capacity_summary(
                snapshot_bytes,
                ledger_config=model.world_ledger.config,
                device=device,
            )
            memory_model_input = (
                None
                if local_rank_empty
                else tuple(
                    target_free_inference_view(micro_batch)
                    if isinstance(micro_batch, CooperativeBatch)
                    else micro_batch.batch
                    for micro_batch, *_rest in cpu_microbatches
                )
                if cpu_microbatches
                else (
                    target_free_inference_view(cpu_batch)
                    if isinstance(cpu_batch, CooperativeBatch)
                    else cpu_batch.batch
                )
            )
            category_accounting = _memory_category_evidence(
                model,
                optimizer,
                model_input=memory_model_input,
                supervision=(
                    None
                    if local_rank_empty
                    else tuple(row[2] for row in cpu_microbatches)
                    if cpu_microbatches
                    else cpu_supervision
                ),
                query=(
                    None
                    if local_rank_empty
                    else tuple(row[3] for row in cpu_microbatches)
                    if cpu_microbatches
                    else cpu_query
                ),
                world_snapshot_size_bytes=len(snapshot_bytes),
                module_output_memory=memory_module_output,
            )
            if not local_rank_empty:
                _update_sequence_cache(
                    snapshot_bytes,
                    local_batch.samples,
                    state_cache,
                    ledger_config=model.world_ledger.config,
                    device=device,
                )
            state_cache_rows = _state_cache_summary(
                state_cache,
                ledger_config=model.world_ledger.config,
                device=device,
            )
            active_stream_json = {
                item.persistence_stream_key.canonical_json()
                for item in local_batch.samples
            }
            local_state_rows = tuple(
                row
                for row in state_cache_rows
                if _canonical_bytes(row["persistence_stream_key"]).decode("utf-8")
                in active_stream_json
            )
            host_memory = _host_memory_evidence()
            primary_memory = {
                **host_memory,
                "device": primary_device_memory,
                "captured_before_post_step_acos_diagnostic": True,
                "host_measurement_taken_after_persistence_cache_materialization": True,
                "category_accounting": category_accounting,
                "persistence_state_cache": _state_cache_memory_summary(
                    state_cache_rows,
                    host_rss_bytes=host_memory["host_current_rss_bytes"],
                    transient_xpu_prior_tensor_bytes=(
                        transient_xpu_prior_tensor_bytes
                    ),
                ),
            }
            diagnostics_started = time.perf_counter()
            if not local_rank_empty:
                separation_evidence = _target_inference_separation_evidence(
                    cpu_batch, cpu_supervision
                )
                supervision_identity = _supervision_identity(cpu_supervision)
            if separation_evidence is None or supervision_identity is None:
                raise ContractValidationError(
                    "Target/supervision boundary evidence was not captured"
                )
            accounting = adapter.last_accounting
            gradients = distributed_gradient_diagnostics(model)
            if gradients.nonfinite_parameters:
                raise ContractValidationError("Distributed gradients contain non-finite values")
            active_graph_reachability = _active_graph_reachability_summary(
                adapter.last_active_graph_parameter_rank_counts,
                gradients,
                world_size=contract.world_size,
                forward_seconds=forward_seconds,
                forward_collectives=accounting.forward_collectives,
            )
            local_route_input_counts = _route_input_channel_record_counts(cpu_batch)
            local_prior_state_sample_count = sum(
                boundary.get("prior_present") is True
                for boundary in boundary_records
                if isinstance(boundary, Mapping)
            )
            local_dynamic_evidence_count = adapter.last_dynamic_evidence_count
            local_route_availability = {
                "input_channel_record_counts": local_route_input_counts,
                "prior_state_sample_count": local_prior_state_sample_count,
                "dynamic_evidence_count": local_dynamic_evidence_count,
            }
            route_availability_rows = all_gather_canonical_json(
                {
                    "rank": rank,
                    **local_route_availability,
                },
                device=device,
            )
            route_count_fields = set(local_route_input_counts)
            if (
                [row.get("rank") for row in route_availability_rows]
                != list(range(contract.world_size))
                or any(
                    set(row) != {
                        "rank",
                        "input_channel_record_counts",
                        "prior_state_sample_count",
                        "dynamic_evidence_count",
                    }
                    or not isinstance(
                        row.get("input_channel_record_counts"), Mapping
                    )
                    or set(row["input_channel_record_counts"])
                    != route_count_fields
                    or any(
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or value < 0
                        for value in row["input_channel_record_counts"].values()
                    )
                    or isinstance(row.get("prior_state_sample_count"), bool)
                    or not isinstance(row.get("prior_state_sample_count"), int)
                    or int(row["prior_state_sample_count"]) < 0
                    or isinstance(row.get("dynamic_evidence_count"), bool)
                    or not isinstance(row.get("dynamic_evidence_count"), int)
                    or int(row["dynamic_evidence_count"]) < 0
                    for row in route_availability_rows
                )
            ):
                raise ContractValidationError(
                    "Route input/state availability rank evidence is incomplete"
                )
            global_route_input_counts = {
                field: sum(
                    int(row["input_channel_record_counts"][field])
                    for row in route_availability_rows
                )
                for field in local_route_input_counts
            }
            global_prior_state_sample_count = sum(
                int(row["prior_state_sample_count"])
                for row in route_availability_rows
            )
            global_dynamic_evidence_count = sum(
                int(row["dynamic_evidence_count"])
                for row in route_availability_rows
            )
            route_gradient_coverage = _route_gradient_coverage(
                gradients,
                draw.root_type,
                globally_active_objective_ids=tuple(
                    objective_id
                    for objective_id, value in accounting.objectives.items()
                    if value.globally_active
                ),
                global_input_channel_record_counts=global_route_input_counts,
                global_prior_state_sample_count=global_prior_state_sample_count,
                global_dynamic_evidence_count=global_dynamic_evidence_count,
            )
            module_gradients = _gradient_accounting(_module_map(model))
            _record_stage_gradient_module_coverage(
                module_gradients,
                draw.root_type,
                stage_gradient_module_coverage,
            )
            executed_gradient_roots.add(draw.root_type)
            gradient_digest = sampled_gradient_digest(model)
            assert_rank_digest_consensus(
                str(gradient_digest["digest"]), label=f"gradient_step_{global_step}", device=device
            )
            comparison_evidence = exact or contract.mode == "resume"
            gradient_numeric = (
                _numeric_tensor_summary(
                    (name, parameter.grad)
                    for name, parameter in model.named_parameters()
                    if parameter.grad is not None
                )
                if comparison_evidence
                else None
            )
            gradient_diagnostics_seconds = time.perf_counter() - diagnostics_started
            if draw.component_id not in objective_diagnostic_components_seen:
                if cpu_microbatches:
                    objective_diagnostic_batch = move_tensors(cpu_batch, device)
                    objective_diagnostic_supervision = move_tensors(
                        cpu_supervision, device
                    )
                    objective_diagnostic_query = move_tensors(cpu_query, device)
                    synchronize_device(device)
                else:
                    objective_diagnostic_batch = device_batch
                    objective_diagnostic_supervision = device_supervision
                    objective_diagnostic_query = device_query
                objective_gradient_diagnostic = _run_objective_gradient_diagnostic(
                    model,
                    batch=objective_diagnostic_batch,
                    descriptors=descriptors,
                    supervision=objective_diagnostic_supervision,
                    query=objective_diagnostic_query,
                    prior=prior,
                    ordinal_cross_call_proofs=ordinal_cross_call_proofs,
                    deterministic_seed=step_seed,
                    bf16=contract.precision == "bf16",
                    objective_weights=adapter.objective_weights,
                    shared_named_parameters=shared_gradient_parameters,
                    component_id=draw.component_id,
                    global_step=global_step,
                    device=device,
                    empty_local_rank=empty_forward,
                )
                del objective_diagnostic_batch
                del objective_diagnostic_supervision
                del objective_diagnostic_query
                objective_diagnostic_components_seen.add(draw.component_id)
            else:
                objective_gradient_diagnostic = {
                    "status": "not_repeated_for_component",
                    "component_id": draw.component_id,
                    "global_step": global_step,
                    "frequency_policy": "first_executed_occurrence_per_component_v1",
                    "excluded_from_primary_step_timing_and_scaling_throughput": True,
                }
            if not local_rank_empty and not acos_diagnostic_completed:
                diagnostic_started = time.perf_counter()
                diagnostic_rng = capture_rng_state()
                diagnostic_buffers = {
                    name: value.detach().clone()
                    for name, value in model.named_buffers()
                }
                training_mode = model.training
                model.eval()
                try:
                    with torch.no_grad(), AcosCallMonitor(device) as acos_monitor:
                        if device_microbatches:
                            diagnostic_steps = tuple(
                                model(
                                    micro_batch,
                                    micro_descriptors,
                                    micro_supervision,
                                    micro_query,
                                    prior=None,
                                    ordinal_cross_call_proofs=(),
                                    mask_unit=TrainingMaskUnit.EVIDENCE_TOKEN,
                                    mask_fraction=0.25,
                                    deterministic_seed=step_seed,
                                    bf16=contract.precision == "bf16",
                                )
                                for (
                                    micro_batch,
                                    micro_descriptors,
                                    micro_supervision,
                                    micro_query,
                                ) in device_microbatches
                            )
                            diagnostic_output = (
                                WorldStateTaskHeads._concatenate_sample_outputs(
                                    tuple(
                                        step.predictions for step in diagnostic_steps
                                    )
                                )
                            )
                        else:
                            diagnostic_step = model(
                                device_batch,
                                descriptors,
                                device_supervision,
                                device_query,
                                prior=prior,
                                ordinal_cross_call_proofs=ordinal_cross_call_proofs,
                                mask_unit=TrainingMaskUnit.EVIDENCE_TOKEN,
                                mask_fraction=0.25,
                                deterministic_seed=step_seed,
                                bf16=contract.precision == "bf16",
                            )
                            diagnostic_steps = (diagnostic_step,)
                            diagnostic_output = diagnostic_step.predictions
                        diagnostic_predictions = _per_sample_prediction_summary(
                            diagnostic_output,
                            tuple(item.sample_uid for item in local_batch.samples),
                        )
                        if exact:
                            local_uids = tuple(
                                item.sample_uid for item in local_batch.samples
                            )
                            equivalence_prediction_tensors.update(
                                _equivalence_prediction_tensors(
                                    diagnostic_output, local_uids
                                )
                            )
                            equivalence_prediction_identity.extend(
                                _equivalence_prediction_identity(
                                    diagnostic_output, local_uids
                                )
                            )
                finally:
                    with torch.no_grad():
                        current_buffers = dict(model.named_buffers())
                        if set(current_buffers) != set(diagnostic_buffers):
                            raise ContractValidationError(
                                "Acos diagnostic changed model buffer identities"
                            )
                        for name, value in diagnostic_buffers.items():
                            current_buffers[name].copy_(value)
                    model.train(training_mode)
                    restore_rng_state(diagnostic_rng)
                acos_payload: Mapping[str, object] = {
                    **acos_monitor.to_dict(),
                    "status": "measured_bounded_first_executed_step",
                    "diagnostic_total_seconds": time.perf_counter()
                    - diagnostic_started,
                    "excluded_from_scaling_throughput": True,
                    "ran_outside_ddp_and_optimizer_step": True,
                    "model_buffers_and_rng_restored_exactly": True,
                    "monitored_acos_seconds_over_actual_forward_seconds": (
                        acos_monitor.seconds / max(forward_seconds, 1.0e-12)
                    ),
                    "monitored_acos_seconds_over_primary_training_step_seconds": (
                        acos_monitor.seconds / max(primary_step_seconds, 1.0e-12)
                    ),
                    "fraction_interpretation": (
                        "instrumentation_synchronized_post_step_eval_upper_bound; "
                        "not an exact hot_path fraction"
                    ),
                }
                del diagnostic_output
                del diagnostic_steps
                del diagnostic_buffers
                acos_diagnostic_completed = True
            else:
                diagnostic_predictions = ()
                acos_payload = {
                    "status": (
                        "not_applicable_explicit_empty_owner_rank"
                        if local_rank_empty
                        else "not_repeated_bounded_first_locally_active_step_only"
                    ),
                    "call_count": None,
                    "measured_synchronized_seconds": None,
                    "callers": {},
                    "excluded_from_scaling_throughput": True,
                    "instrumentation_changes_math": False,
                }
            # Mutable ledger continuity is retained only as canonical host
            # snapshots.  Release the transient device prior before post-step
            # cache/memory evidence so it cannot silently become XPU-resident
            # persistent state between optimizer steps.
            prior = None
            parameter_digest = sampled_parameter_digest(model)
            assert_rank_digest_consensus(
                str(parameter_digest["digest"]), label=f"parameter_step_{global_step}", device=device
            )
            parameter_numeric = (
                _numeric_tensor_summary(
                    (name, parameter)
                    for name, parameter in model.named_parameters()
                    if parameter.requires_grad
                )
                if comparison_evidence
                else None
            )
            if local_rank_empty:
                input_exposure = _empty_rank_exposure()
                loss_side_exposure = _empty_rank_loss_side_exposure()
            else:
                input_exposure, loss_side_exposure = _separated_training_exposure(
                    cpu_batch,
                    cpu_supervision,
                    cpu_query,
                    ledger_capacity,
                )
            if memory_module_monitor.enabled:
                timing_interval_role = (
                    "memory_diagnostic_primary_interval_not_scaling_throughput"
                )
            elif contract.mode in {"scale", "stability"} and global_step > (
                0 if loaded_validation_continuation is not None else start_step
            ):
                timing_interval_role = "measured_scaling_interval"
            elif contract.mode in {"scale", "stability"}:
                timing_interval_role = "warmup_interval"
            else:
                timing_interval_role = "correctness_only_not_throughput"
            barrier_seconds = runtime.barrier()
            record = {
                "global_step": global_step,
                "timing_interval_role": timing_interval_role,
                "component_id": draw.component_id,
                "root_type": draw.root_type.value,
                "draw_digest": draw.draw_digest,
                "local_rank_empty": bool(accounting.local_rank_empty),
                "sample_uids": [item.sample_uid for item in local_batch.samples],
                "native_sequence_uids": [
                    item.sequence_uid for item in local_batch.samples
                ],
                "persistence_stream_keys": [
                    item.persistence_stream_key.canonical_payload()
                    for item in local_batch.samples
                ],
                "global_batch_sample_uids": list(global_sample_uids),
                "nominal_global_batch_capacity": contract.global_batch_size,
                "realized_global_batch_size": len(global_sample_uids),
                "rank_realized_sample_counts": list(rank_realized_sample_counts),
                "active_rank_ids": list(active_rank_ids),
                "empty_rank_ids": list(empty_rank_ids),
                "active_rank_count": len(active_rank_ids),
                "empty_rank_count": len(empty_rank_ids),
                "rank_independent_model_seed": step_seed,
                "rank_independent_seed_anchor_sample_uid": step_seed_anchor,
                "sequence_state_boundaries": boundary_records,
                "sampler_plan_digest": plan.diagnostics.plan_digest,
                "sampler_catalog_digest": plan.diagnostics.catalog_digest,
                "sampler_owner_assignment_digest": plan.diagnostics.owner_assignment_digest,
                "sampler_diagnostics": plan.diagnostics.as_dict(),
                "objective_accounting": _objective_payload(
                    accounting, objective_weights=adapter.objective_weights
                ),
                "total_loss": accounting.total_loss,
                "world_snapshot_sha256": accounting.world_snapshot_sha256,
                "world_snapshot_size_bytes": accounting.world_snapshot_size_bytes,
                "world_ledger_capacity_and_archive": ledger_capacity,
                "prediction_summary": asdict(accounting.prediction_summary) if accounting.prediction_summary else None,
                "per_sample_target_free_prediction_summary": list(
                    diagnostic_predictions
                ),
                "supervision_identity": supervision_identity,
                "target_inference_separation": separation_evidence,
                "per_sample_world_state": list(local_state_rows),
                "gradient_digest": gradient_digest,
                "gradient_numeric_summary": gradient_numeric,
                "parameter_digest_after_step": parameter_digest,
                "parameter_numeric_summary_after_step": parameter_numeric,
                "gradient_diagnostics": asdict(gradients),
                "route_gradient_coverage": route_gradient_coverage,
                "route_input_state_availability": local_route_availability,
                "active_graph_parameter_reachability": active_graph_reachability,
                "gradient_module_accounting": module_gradients,
                "fixed_weight_objective_gradient_diagnostic": (
                    objective_gradient_diagnostic
                ),
                "timing_seconds": {
                    "pre_step_barrier_idle": pre_step_barrier_seconds,
                    "primary_input_to_synchronized_optimizer_completion": primary_step_seconds,
                    "input_pipeline_total": input_timing[
                        "input_pipeline_total_seconds"
                    ],
                    "host_to_device": h2d_seconds,
                    "forward_including_global_objective_collectives": forward_seconds,
                    "backward_including_ddp_collectives": backward_seconds,
                    "ddp_sum_bucket_completion_latency": (
                        comm.sum_bucket_completion_latency_seconds
                    ),
                    "ddp_first_hook_to_last_callback_span": (
                        comm.first_hook_to_last_callback_span_seconds
                    ),
                    "optimizer_scheduler": optimizer_seconds,
                    "excluded_gradient_diagnostics": gradient_diagnostics_seconds,
                    "post_step_barrier_idle": barrier_seconds,
                },
                "input_pipeline": {
                    **input_timing,
                    "host_to_device_seconds": h2d_seconds,
                    "data_wait_seconds": None,
                    "data_wait_measurement_status": (
                        "bounded_synchronous_loader_has_no_prefetch_wait_boundary"
                    ),
                    "forward_measurement_includes_encoder_payload_io": False,
                    "catalog_preparation_repeated_per_step": False,
                },
                "communication": {
                    "ddp_bucket_collective_calls": comm.calls,
                    "ddp_bucket_bytes": comm.bytes,
                    "ddp_bucket_bytes_interpretation": (
                        "sum of local DDP gradient-bucket tensor payload bytes; "
                        "not a network-wire byte estimate"
                    ),
                    "network_wire_bytes_estimated": False,
                    "sum_bucket_completion_latency_seconds": (
                        comm.sum_bucket_completion_latency_seconds
                    ),
                    "first_hook_start_to_last_callback_end_span_seconds": (
                        comm.first_hook_to_last_callback_span_seconds
                    ),
                    "backward_wall_seconds": backward_seconds,
                    "callbacks_synchronized_before_read": True,
                    "overlap_observability": (
                        "bucket_latency_sum_may_double_count_overlapping_collectives; "
                        "hook_callback_span_includes_compute_overlap_and_is_not_exclusive_communication"
                    ),
                    "ddp_logging": ddp_logging_data(ddp),
                    "forward_objective_collectives": active_graph_reachability[
                        "forward_objective_collectives"
                    ],
                },
                "input_exposure": input_exposure,
                "loss_side_supervision_exposure": loss_side_exposure,
                "supervision_exposure": loss_side_exposure,
                "acos_fallback": acos_payload,
                "memory": primary_memory,
                "learning_rates": scheduler.get_last_lr(),
                "optimizer_state_summary": (
                    _optimizer_summary(optimizer) if comparison_evidence else None
                ),
                "scheduler_state": (
                    scheduler.state_dict() if comparison_evidence else None
                ),
            }
            step_records.append(record)
            gathered_step = all_gather_canonical_json(
                _bounded_collective_payload(
                    _compact_step_record(record),
                    label="compact_step_record",
                ),
                device=device,
            )
            gathered_step_records.append(gathered_step)
            if rank == 0:
                root_step = gathered_step[0]
                objective_rows = root_step["objective_accounting"]
                assert isinstance(objective_rows, Mapping)
                progress_payload = {
                    "event": "optimizer_step_completed",
                    "run_id": contract.run_id,
                    "global_step": global_step,
                    "completed_optimizer_steps": global_step + 1,
                    "contract_optimizer_steps": contract.optimizer_steps,
                    "component_id": root_step["component_id"],
                    "root_type": root_step["root_type"],
                    "realized_global_batch_size": root_step[
                        "realized_global_batch_size"
                    ],
                    "active_rank_count": root_step["active_rank_count"],
                    "total_loss": root_step["total_loss"],
                    "objective_losses": {
                        objective_id: {
                            "weighted_loss": values["weighted_loss"],
                            "global_normalized_loss": values[
                                "global_normalized_loss"
                            ],
                            "global_valid_count": values["global_valid_count"],
                            "globally_active": values["globally_active"],
                        }
                        for objective_id, values in objective_rows.items()
                    },
                    "learning_rates": root_step["learning_rates"],
                    "maximum_primary_step_seconds_across_ranks": max(
                        float(row["timing_seconds"][
                            "primary_input_to_synchronized_optimizer_completion"
                        ])
                        for row in gathered_step
                    ),
                    "timing_interval_role": root_step["timing_interval_role"],
                }
                progress_record_sha256 = _append_progress_journal(
                    progress_journal,
                    progress_payload,
                    previous_record_sha256=progress_record_sha256,
                )
                print(
                    "M2E_STEP_PROGRESS "
                    + json.dumps(progress_payload, sort_keys=True),
                    flush=True,
                )
            if global_step + 1 == end_step:
                _require_stage_gradient_module_coverage(
                    stage_gradient_module_coverage,
                    executed_gradient_roots,
                )
            if resume_phase == "save_half" and global_step + 1 == checkpoint_split:
                sampler_state = _sampler_checkpoint_state(
                    next_global_step=global_step + 1,
                    component_occurrences=dict(occurrences),
                    mixture_state=dict(
                        scheduler_draws.state_dict(global_step=global_step + 1)
                    ),
                    state_cache=state_cache,
                )
                state_cache, checkpoint_record = _checkpoint_and_reload(
                    checkpoint_root=arguments.checkpoint_root,
                    run_id=contract.run_id,
                    rank=rank,
                    world_size=contract.world_size,
                    gathered_topology=runtime.gathered_topology,
                    git=git,
                    progress=TrainingProgress(global_step + 1, global_step + 1, global_step + 1, 0),
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    sampler_state=sampler_state,
                    ownership_state=ownership_state,
                    state_cache=state_cache,
                    ledger_config=model.world_ledger.config,
                    device=device,
                )
            if contract.mode == "stability" and (
                (global_step + 1) % STABILITY_CHECKPOINT_INTERVAL_STEPS == 0
                or global_step + 1 == end_step
            ):
                assert stability_checkpoint_root is not None
                stability_sampler_state = dict(
                    _sampler_checkpoint_state(
                        next_global_step=global_step + 1,
                        component_occurrences=dict(occurrences),
                        mixture_state=dict(
                            scheduler_draws.state_dict(
                                global_step=global_step + 1
                            )
                        ),
                        state_cache=state_cache,
                    )
                )
                stability_sampler_state["rank_validation_continuation"] = (
                    _rank_validation_continuation(
                        rank=rank,
                        world_size=contract.world_size,
                        step_records=step_records,
                        objective_diagnostic_components_seen=(
                            objective_diagnostic_components_seen
                        ),
                        acos_diagnostic_completed=acos_diagnostic_completed,
                        memory_module_diagnostic_completed=(
                            memory_module_diagnostic_completed
                        ),
                        stage_gradient_module_coverage=(
                            stage_gradient_module_coverage
                        ),
                        executed_gradient_roots=executed_gradient_roots,
                        initial_boundary=initial_validation_boundary,
                    )
                )
                state_cache, periodic_checkpoint_record = _checkpoint_and_reload(
                    checkpoint_root=stability_checkpoint_root,
                    run_id=contract.run_id,
                    rank=rank,
                    world_size=contract.world_size,
                    gathered_topology=runtime.gathered_topology,
                    git=git,
                    progress=TrainingProgress(
                        global_step + 1, global_step + 1, global_step + 1, 0
                    ),
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    sampler_state=stability_sampler_state,
                    ownership_state=ownership_state,
                    state_cache=state_cache,
                    ledger_config=model.world_ledger.config,
                    device=device,
                    checkpoint_id=_stability_checkpoint_attempt_id(
                        global_step + 1
                    ),
                )
                latest_stability_checkpoint_record = periodic_checkpoint_record
                removed_checkpoint_count = 0
                if rank == 0:
                    removed_checkpoint_count = (
                        _prune_superseded_stability_checkpoints(
                            stability_checkpoint_root,
                            run_id=contract.run_id,
                            retained_manifest_relative_path=str(
                                periodic_checkpoint_record[
                                    "manifest_relative_path"
                                ]
                            ),
                            active_restart_source_manifest_relative_path=(
                                str(
                                    stability_resume_binding[
                                        "manifest_relative_path"
                                    ]
                                )
                                if stability_resume_binding is not None
                                else None
                            ),
                        )
                    )
                runtime.barrier()
                if rank == 0:
                    checkpoint_progress_payload = {
                        "event": "restart_checkpoint_committed",
                        "run_id": contract.run_id,
                        "completed_optimizer_steps": global_step + 1,
                        "checkpoint_id": periodic_checkpoint_record[
                            "checkpoint_id"
                        ],
                        "manifest_relative_path": periodic_checkpoint_record[
                            "manifest_relative_path"
                        ],
                        "manifest_sha256": periodic_checkpoint_record[
                            "manifest_sha256"
                        ],
                        "superseded_complete_checkpoints_removed": (
                            removed_checkpoint_count
                        ),
                    }
                    progress_record_sha256 = _append_progress_journal(
                        progress_journal,
                        checkpoint_progress_payload,
                        previous_record_sha256=progress_record_sha256,
                    )
                    print(
                        "M2E_CHECKPOINT_PROGRESS "
                        + json.dumps(
                            checkpoint_progress_payload, sort_keys=True
                        ),
                        flush=True,
                    )

        if contract.mode == "stability":
            _require_stage_gradient_module_coverage(
                stage_gradient_module_coverage,
                executed_gradient_roots,
            )
            if start_step == end_step and stability_resume_binding is not None:
                assert stability_checkpoint_root is not None
                if rank == 0:
                    _prune_superseded_stability_checkpoints(
                        stability_checkpoint_root,
                        run_id=contract.run_id,
                        retained_manifest_relative_path=str(
                            stability_resume_binding["manifest_relative_path"]
                        ),
                        active_restart_source_manifest_relative_path=str(
                            stability_resume_binding["manifest_relative_path"]
                        ),
                    )
                runtime.barrier()

        equivalence_oracle_binding: Mapping[str, object] | None = None
        equivalence_observed_bundle_binding: Mapping[str, object] | None = None
        equivalence_full_scan_evidence: Mapping[str, object] | None = None
        if exact:
            if (
                arguments.equivalence_oracle_output is None
                or not equivalence_prediction_tensors
                or not equivalence_prediction_identity
                or not equivalence_global_sample_uids
            ):
                raise ContractValidationError(
                    "Exact equivalence did not capture its full post-step tensor surface"
                )
            bundle_tensors, bundle_metadata = _equivalence_tensor_bundle(
                model,
                optimizer,
                prediction_tensors=equivalence_prediction_tensors,
                prediction_identity_by_sample=equivalence_prediction_identity,
                global_sample_uids=equivalence_global_sample_uids,
            )
            own_bundle_binding = _write_equivalence_bundle(
                arguments.equivalence_oracle_output,
                tensors=bundle_tensors,
                metadata=bundle_metadata,
                artifact_contract=artifact_contract,
                producer_identity=producer_identity,
                bundle_role=(
                    "w1_reference"
                    if contract.mode == "reference"
                    else "w2_observed"
                ),
                rank=rank,
                world_size=contract.world_size,
                device=device,
            )
            if contract.mode == "reference":
                if comparison_reference_payload is not None:
                    raise ContractValidationError(
                        "W1 reference cannot inherit an equivalence oracle"
                    )
                equivalence_oracle_binding = own_bundle_binding
            else:
                if not isinstance(comparison_reference_payload, Mapping):
                    raise ContractValidationError(
                        "W2 equivalence lacks its reverified W1 global result"
                    )
                reference_binding = comparison_reference_payload.get(
                    "equivalence_oracle_binding"
                )
                if not isinstance(reference_binding, Mapping):
                    raise ContractValidationError(
                        "W1 reference lacks its immutable equivalence oracle binding"
                    )
                if comparison_reference_payload.get(
                    "equivalence_observed_bundle_binding"
                ) is not None or comparison_reference_payload.get(
                    "equivalence_full_scan_evidence"
                ) is not None:
                    raise ContractValidationError(
                        "W1 reference carries impossible observed/full-scan evidence"
                    )
                equivalence_oracle_binding = dict(reference_binding)
                equivalence_observed_bundle_binding = own_bundle_binding
                equivalence_full_scan_evidence = _compare_equivalence_oracle(
                    reference_binding=equivalence_oracle_binding,
                    observed_binding=equivalence_observed_bundle_binding,
                )
            for label, value in (
                ("equivalence_oracle_binding", equivalence_oracle_binding),
                (
                    "equivalence_observed_bundle_binding",
                    equivalence_observed_bundle_binding,
                ),
                ("equivalence_full_scan_evidence", equivalence_full_scan_evidence),
            ):
                assert_rank_digest_consensus(
                    canonical_sha256(value), label=label, device=device
                )
            del bundle_tensors
            equivalence_prediction_tensors.clear()

        if rank == 0:
            print(
                "M2E_FINALIZATION_PROGRESS "
                + json.dumps(
                    {
                        "event": "full_state_digest_started",
                        "run_id": contract.run_id,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        final_parameter = sampled_parameter_digest(model)
        comparison_evidence = exact or contract.mode == "resume"
        final_parameter_numeric = (
            _numeric_tensor_summary(
                (name, parameter)
                for name, parameter in model.named_parameters()
                if parameter.requires_grad
            )
            if comparison_evidence
            else None
        )
        final_optimizer = (
            _optimizer_summary(optimizer) if comparison_evidence else None
        )
        final_full_trainable_state = _full_tensor_state_digest(
            {
                name: parameter
                for name, parameter in model.named_parameters()
                if parameter.requires_grad
            },
            state_kind="model_trainable_parameters",
        )
        final_checkpoint_model_state, _final_checkpoint_model_identity = (
            _checkpoint_model_state(model)
        )
        final_full_checkpoint_model_state = _full_tensor_state_digest(
            final_checkpoint_model_state,
            state_kind="checkpoint_mutable_model_state",
        )
        del final_checkpoint_model_state
        final_full_optimizer_state = _full_tensor_state_digest(
            optimizer.state_dict(), state_kind="optimizer_state"
        )
        final_scheduler = scheduler.state_dict()
        for label, value in (
            ("final_full_trainable_state", final_full_trainable_state),
            (
                "final_full_checkpoint_model_state",
                final_full_checkpoint_model_state,
            ),
            ("final_full_optimizer_state", final_full_optimizer_state),
        ):
            assert_rank_digest_consensus(
                str(value["canonical_sha256"]), label=label, device=device
            )
        assert_rank_digest_consensus(
            canonical_sha256(final_scheduler),
            label="final_scheduler_state",
            device=device,
        )
        if rank == 0:
            print(
                "M2E_FINALIZATION_PROGRESS "
                + json.dumps(
                    {
                        "event": "full_state_digest_consensus_completed",
                        "run_id": contract.run_id,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        final_state_cache = _state_cache_summary(
            state_cache,
            ledger_config=model.world_ledger.config,
            device=device,
        )
        final_rng_envelope = capture_rng_state()
        final_rng = _rng_state_digest(final_rng_envelope)
        final_rank_local_rng_state_digest = (
            distributed_rank_local_rng_state_digest(
                final_rng_envelope,
                topology=_checkpoint_topology(runtime.gathered_topology),
                rank=rank,
            )
        )
        final_sampler = _sampler_checkpoint_state(
            next_global_step=end_step,
            component_occurrences=dict(occurrences),
            mixture_state=dict(scheduler_draws.state_dict(global_step=end_step)),
            state_cache=state_cache,
        )
        measured_workload_schedule_evidence = (
            _measured_workload_schedule_evidence(
                gathered_step_records,
                mode=contract.mode,
            )
        )
        if resume_phase == "save_half":
            if not isinstance(checkpoint_record, Mapping):
                raise ContractValidationError(
                    "Resume save-half did not publish its checkpoint record"
                )
            mode_gate_evidence = {
                **dict(mode_gate_evidence),
                "checkpoint_binding": _checkpoint_manifest_binding(
                    checkpoint_root=arguments.checkpoint_root,
                    checkpoint_record=checkpoint_record,
                ),
            }
        assert_rank_digest_consensus(
            canonical_sha256(mode_gate_evidence),
            label="mode_gate_evidence",
            device=device,
        )
        assert_rank_digest_consensus(
            canonical_sha256(measured_workload_schedule_evidence),
            label="measured_workload_schedule_evidence",
            device=device,
        )
        optimizer_steps_executed = len(step_records)
        logical_launch_optimizer_steps = (
            optimizer_steps_executed
            if loaded_validation_continuation is not None
            else end_step - start_step
        )
        physical_optimizer_steps_this_process = end_step - start_step
        resumed_checkpoint_lineage: Mapping[str, object] | None = None
        if contract.mode == "stability" and stability_resume_binding is not None:
            if stability_checkpoint_root is None:
                raise ContractValidationError(
                    "Stability restart lacks its checkpoint root"
                )
            saved_topology = stability_resume_binding.get("saved_topology")
            migration_attestation = stability_resume_binding.get(
                "migration_attestation"
            )
            if not isinstance(saved_topology, Mapping) or (
                migration_attestation is not None
                and not isinstance(migration_attestation, Mapping)
            ):
                raise ContractValidationError(
                    "Stability restart checkpoint lineage is malformed"
                )
            resumed_checkpoint_lineage = {
                "checkpoint_root_repository_relative_path": (
                    _repository_relative_artifact_path(
                        stability_checkpoint_root,
                        label="Stability checkpoint root",
                    )
                ),
                "completed_global_steps": int(
                    stability_resume_binding["completed_global_steps"]
                ),
                "checkpoint_id": str(stability_resume_binding["checkpoint_id"]),
                "manifest_relative_path": str(
                    stability_resume_binding["manifest_relative_path"]
                ),
                "manifest_sha256": str(
                    stability_resume_binding["manifest_sha256"]
                ),
                "saved_topology": dict(saved_topology),
                "migration_attestation": (
                    dict(migration_attestation)
                    if isinstance(migration_attestation, Mapping)
                    else None
                ),
            }
        stability_restart_lineage: Mapping[str, object] | None = None
        if contract.mode == "stability":
            if (
                stability_checkpoint_root is None
                or latest_stability_checkpoint_record is None
            ):
                raise ContractValidationError(
                    "Stability finalization lacks its latest checkpoint closure"
                )
            checkpoint_root_relative = _repository_relative_artifact_path(
                stability_checkpoint_root,
                label="Stability checkpoint root",
            )
            latest_progress = latest_stability_checkpoint_record.get(
                "restored_progress"
            )
            if (
                not isinstance(latest_progress, Mapping)
                or latest_progress.get("global_step") != end_step
            ):
                raise ContractValidationError(
                    "Stability latest checkpoint progress differs from the run end"
                )
            retained_by_path: dict[str, dict[str, object]] = {}

            def retain_checkpoint(
                *,
                completed_global_steps: int,
                checkpoint_id: str,
                manifest_relative_path: str,
                manifest_sha256: str,
                role: str,
            ) -> None:
                row = retained_by_path.setdefault(
                    manifest_relative_path,
                    {
                        "completed_global_steps": completed_global_steps,
                        "checkpoint_id": checkpoint_id,
                        "manifest_relative_path": manifest_relative_path,
                        "manifest_sha256": manifest_sha256,
                        "roles": [],
                    },
                )
                if any(
                    row[field] != expected
                    for field, expected in (
                        ("completed_global_steps", completed_global_steps),
                        ("checkpoint_id", checkpoint_id),
                        ("manifest_sha256", manifest_sha256),
                    )
                ):
                    raise ContractValidationError(
                        "Stability retained checkpoint identity is inconsistent"
                    )
                roles = row["roles"]
                assert isinstance(roles, list)
                roles.append(role)
                roles[:] = sorted(set(roles))

            retain_checkpoint(
                completed_global_steps=end_step,
                checkpoint_id=str(
                    latest_stability_checkpoint_record["checkpoint_id"]
                ),
                manifest_relative_path=str(
                    latest_stability_checkpoint_record["manifest_relative_path"]
                ),
                manifest_sha256=str(
                    latest_stability_checkpoint_record["manifest_sha256"]
                ),
                role="latest_complete",
            )
            if resumed_checkpoint_lineage is not None:
                retain_checkpoint(
                    completed_global_steps=start_step,
                    checkpoint_id=str(
                        resumed_checkpoint_lineage["checkpoint_id"]
                    ),
                    manifest_relative_path=str(
                        resumed_checkpoint_lineage["manifest_relative_path"]
                    ),
                    manifest_sha256=str(
                        resumed_checkpoint_lineage["manifest_sha256"]
                    ),
                    role="active_restart_source",
                )
            stability_restart_lineage = {
                "resumed": stability_resume_binding is not None,
                "process_start_global_step": start_step,
                "process_end_global_step": end_step,
                "checkpoint_interval_steps": STABILITY_CHECKPOINT_INTERVAL_STEPS,
                "checkpoint_root_policy": STABILITY_CHECKPOINT_ROOT_POLICY_ID,
                "checkpoint_root_repository_relative_path": (
                    checkpoint_root_relative
                ),
                "process_start_state_boundaries_by_rank": [
                    dict(value)
                    for value in process_start_state_boundaries_by_rank
                ],
                "retained_checkpoints": sorted(
                    retained_by_path.values(),
                    key=lambda row: (
                        int(row["completed_global_steps"]),
                        str(row["checkpoint_id"]),
                    ),
                ),
                "resumed_checkpoint": resumed_checkpoint_lineage,
            }
        rank_exposure_summary = _rank_exposure_summary(
            step_records,
            nominal_local_batch_capacity=contract.per_rank_microbatch_size,
        )
        timing_selection_policy = {
            "policy": "first_completed_scale_or_stability_step_warmup_v1",
            "warmup_step_count": sum(
                row["timing_interval_role"] == "warmup_interval"
                for row in step_records
            ),
            "measured_scaling_step_count": sum(
                row["timing_interval_role"] == "measured_scaling_interval"
                for row in step_records
            ),
            "correctness_only_step_count": sum(
                row["timing_interval_role"] == "correctness_only_not_throughput"
                for row in step_records
            ),
            "memory_diagnostic_step_count": sum(
                row["timing_interval_role"]
                == "memory_diagnostic_primary_interval_not_scaling_throughput"
                for row in step_records
            ),
            "all_steps_retained_for_correctness": True,
            "one_step_reference_equivalence_throughput_claimed": False,
        }
        rank_payload = _attach_payload_digest(
            {
                "format_id": FORMAT_ID,
                "artifact_kind": "rank_result",
                "run_id": contract.run_id,
                "scaling_study_id": contract.scaling_study_id,
                "rank": rank,
                "world_size": contract.world_size,
                "topology_digest": topology_digest,
                "topology_digest_scheme": TOPOLOGY_DIGEST_SCHEME,
                "optimizer_steps_executed": optimizer_steps_executed,
                "outcome": "pass",
                "contract": artifact_contract,
                "resume_phase": resume_phase,
                "producer_identity": producer_identity,
                "runner_invocation_identity": runner_invocation_identity,
                "mode_gate_evidence": mode_gate_evidence,
                "equivalence_oracle_binding": equivalence_oracle_binding,
                "equivalence_observed_bundle_binding": (
                    equivalence_observed_bundle_binding
                ),
                "equivalence_full_scan_evidence": equivalence_full_scan_evidence,
                "measured_workload_schedule_evidence": (
                    measured_workload_schedule_evidence
                ),
                "runtime": runtime_evidence,
                "persistence_stream_evidence": persistence_stream_evidence,
                "optimizer_steps_executed_this_launch": logical_launch_optimizer_steps,
                "physical_optimizer_steps_executed_this_process": (
                    physical_optimizer_steps_this_process
                ),
                "stability_restart_lineage": stability_restart_lineage,
                "optimizer_progress_after_launch": end_step,
                "conditional_predecessor": predecessor,
                "topology": runtime.topology.to_dict(),
                "catalogs": {key: value.preparation for key, value in catalogs.items()},
                "mixture_schedule_evidence": mixture_schedule_evidence,
                "exposure_summary": rank_exposure_summary,
                "timing_selection_policy": timing_selection_policy,
                "initial_parameter_digest": initial_parameter,
                "initial_full_trainable_state_digest": (
                    initial_full_trainable_state
                ),
                "initial_full_checkpoint_model_state_digest": (
                    initial_full_checkpoint_model_state
                ),
                "initial_full_optimizer_state_digest": (
                    initial_full_optimizer_state
                ),
                "initial_scheduler_state": initial_scheduler_state,
                "initial_rng_state": initial_rng_state,
                "initial_rank_local_rng_state_digest": (
                    initial_rank_local_rng_state_digest
                ),
                "initial_sampler_state": initial_sampler_state,
                "final_parameter_digest": final_parameter,
                "final_parameter_numeric_summary": final_parameter_numeric,
                "final_optimizer_state_summary": final_optimizer,
                "final_full_trainable_state_digest": final_full_trainable_state,
                "final_full_checkpoint_model_state_digest": (
                    final_full_checkpoint_model_state
                ),
                "final_full_optimizer_state_digest": final_full_optimizer_state,
                "final_scheduler_state": final_scheduler,
                "final_sequence_state_cache": list(final_state_cache),
                "final_rng_state": final_rng,
                "final_rank_local_rng_state_digest": (
                    final_rank_local_rng_state_digest
                ),
                "final_sampler_state": final_sampler,
                "final_ownership_state": ownership_state,
                "steps": step_records,
                "checkpoint": checkpoint_record,
                "camera_backbone": camera_identity,
                "siglip2_frozen": True,
                "parameter_group_identity": list(group_identity),
                "model_mode_policy": model_mode_policy,
                "pretraining_campaign_started": False,
                "dataset_mutation": False,
                "scientific_policy_changed": False,
            }
        )
        rank_output = arguments.rank_output_dir / f"rank-{rank:05d}.json"
        _write_artifact(rank_output, rank_payload)
        summary = _bounded_collective_payload({
            "rank": rank,
            "rank_payload_sha256": rank_payload["canonical_payload_sha256"],
            "initial_sampler_state": initial_sampler_state,
            "initial_full_trainable_state_digest": initial_full_trainable_state,
            "initial_full_checkpoint_model_state_digest": (
                initial_full_checkpoint_model_state
            ),
            "initial_full_optimizer_state_digest": initial_full_optimizer_state,
            "initial_scheduler_state": initial_scheduler_state,
            "initial_rng_state": initial_rng_state,
            "initial_rank_local_rng_state_digest": (
                initial_rank_local_rng_state_digest
            ),
            "final_parameter_digest": final_parameter,
            "final_parameter_numeric_summary": final_parameter_numeric,
            "final_optimizer_state_summary": final_optimizer,
            "final_full_trainable_state_digest": final_full_trainable_state,
            "final_full_checkpoint_model_state_digest": (
                final_full_checkpoint_model_state
            ),
            "final_full_optimizer_state_digest": final_full_optimizer_state,
            "final_scheduler_state": final_scheduler,
            "final_sequence_state_cache": list(final_state_cache),
            "final_rng_state": final_rng,
            "final_rank_local_rng_state_digest": (
                final_rank_local_rng_state_digest
            ),
            "final_sampler_state": final_sampler,
            "final_ownership_state": ownership_state,
            "checkpoint": checkpoint_record,
        }, label="rank_completion_summary")
        gathered_summaries = all_gather_canonical_json(summary, device=device)
        runtime.barrier()
        _validate_rank_global_step_consensus(gathered_step_records)
        if rank == 0:
            print(
                "M2E_FINALIZATION_PROGRESS "
                + json.dumps(
                    {
                        "event": "rank_artifacts_and_summaries_verified",
                        "rank_count": len(gathered_summaries),
                        "run_id": contract.run_id,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            aggregate_checkpoint = _aggregate_checkpoint_records(
                gathered_summaries,
                world_size=contract.world_size,
            )
            global_steps = []
            for local_index, gathered_record in enumerate(gathered_step_records):
                rank_records = list(gathered_record)
                if not rank_records:
                    raise ContractValidationError(
                        "Global step reconstruction lacks rank evidence"
                    )
                global_step = int(rank_records[0]["global_step"])
                global_objective_rows = [
                    _global_objective_accounting_projection(
                        row["objective_accounting"]
                    )
                    for row in rank_records
                ]
                objective_digests = {
                    canonical_sha256(row) for row in global_objective_rows
                }
                total_losses = {float(row["total_loss"]) for row in rank_records}
                global_batches = {
                    tuple(row["global_batch_sample_uids"]) for row in rank_records
                }
                seeds = {int(row["rank_independent_model_seed"]) for row in rank_records}
                timing_roles = {str(row["timing_interval_role"]) for row in rank_records}
                if (
                    len(objective_digests) != 1
                    or len(total_losses) != 1
                    or len(global_batches) != 1
                    or len(seeds) != 1
                ):
                    raise ContractValidationError(
                        "Rank-global objective/batch/seed accounting lacks consensus"
                    )
                primary_rank_seconds = [
                    float(
                        row["timing_seconds"][
                            "primary_input_to_synchronized_optimizer_completion"
                        ]
                    )
                    for row in rank_records
                ]
                primary_global_seconds = max(primary_rank_seconds)
                memory_role = (
                    "memory_diagnostic_primary_interval_not_scaling_throughput"
                )
                non_memory_roles = timing_roles - {memory_role}
                if len(non_memory_roles) > 1:
                    raise ContractValidationError(
                        "Rank timing interval roles are inconsistent"
                    )
                timing_role = (
                    memory_role
                    if memory_role in timing_roles
                    else next(iter(non_memory_roles))
                )
                global_steps.append(
                    {
                        "global_step": global_step,
                        "timing_interval_role": timing_role,
                        "component_id": rank_records[0]["component_id"],
                        "root_type": rank_records[0]["root_type"],
                        "draw_digest": rank_records[0]["draw_digest"],
                        "objective_accounting": global_objective_rows[0],
                        "objective_accounting_by_rank": [
                            row["objective_accounting"] for row in rank_records
                        ],
                        "objective_accounting_rank_consensus": True,
                        "objective_accounting_digest": next(iter(objective_digests)),
                        "total_loss": rank_records[0]["total_loss"],
                        "global_batch_sample_uids": list(next(iter(global_batches))),
                        "nominal_global_batch_capacity": contract.global_batch_size,
                        "realized_global_batch_size": len(
                            next(iter(global_batches))
                        ),
                        "rank_realized_sample_counts": [
                            len(row["sample_uids"]) for row in rank_records
                        ],
                        "active_rank_ids": [
                            rank_index
                            for rank_index, row in enumerate(rank_records)
                            if row["sample_uids"]
                        ],
                        "empty_rank_ids": [
                            rank_index
                            for rank_index, row in enumerate(rank_records)
                            if not row["sample_uids"]
                        ],
                        "rank_independent_model_seed": next(iter(seeds)),
                        "rank_sample_uids": [row["sample_uids"] for row in rank_records],
                        "rank_prediction_summary": [
                            row["prediction_summary"] for row in rank_records
                        ],
                        "per_sample_target_free_prediction_summary": sorted(
                            (
                                prediction
                                for row in rank_records
                                for prediction in row[
                                    "per_sample_target_free_prediction_summary"
                                ]
                            ),
                            key=lambda item: str(item["sample_uid"]),
                        ),
                        "supervision_by_rank": [
                            row["supervision_identity"] for row in rank_records
                        ],
                        "target_inference_separation_by_rank": [
                            row["target_inference_separation"]
                            for row in rank_records
                        ],
                        "per_sample_world_state": sorted(
                            (
                                state
                                for row in rank_records
                                for state in row["per_sample_world_state"]
                            ),
                            key=lambda item: (
                                str(item["persistence_stream_key"]["dataset_id"]),
                                str(item["persistence_stream_key"]["product_id"]),
                                str(item["persistence_stream_key"]["split"]),
                                str(
                                    item["persistence_stream_key"][
                                        "native_sequence_uid"
                                    ]
                                ),
                                str(
                                    item["persistence_stream_key"][
                                        "training_component_id"
                                    ]
                                ),
                                str(
                                    item["persistence_stream_key"][
                                        "observation_profile_id"
                                    ]
                                ),
                            ),
                        ),
                        "world_ledger_capacity_and_archive_by_rank": [
                            row["world_ledger_capacity_and_archive"]
                            for row in rank_records
                        ],
                        "active_graph_parameter_reachability_by_rank": [
                            row["active_graph_parameter_reachability"]
                            for row in rank_records
                        ],
                        "gradient_numeric_summary_by_rank": [
                            row["gradient_numeric_summary"] for row in rank_records
                        ],
                        "parameter_numeric_summary_after_step_by_rank": [
                            row["parameter_numeric_summary_after_step"]
                            for row in rank_records
                        ],
                        "optimizer_state_summary_by_rank": [
                            row["optimizer_state_summary"] for row in rank_records
                        ],
                        "scheduler_state_by_rank": [
                            row["scheduler_state"] for row in rank_records
                        ],
                        "learning_rates_by_rank": [
                            row["learning_rates"] for row in rank_records
                        ],
                        "rank_timing_seconds": [row["timing_seconds"] for row in rank_records],
                        "rank_input_pipeline": [
                            row["input_pipeline"] for row in rank_records
                        ],
                        "rank_communication": [
                            row["communication"] for row in rank_records
                        ],
                        "rank_input_exposure": [
                            row["input_exposure"] for row in rank_records
                        ],
                        "rank_route_input_state_availability": [
                            row["route_input_state_availability"]
                            for row in rank_records
                        ],
                        "rank_supervision_exposure": [
                            row["supervision_exposure"] for row in rank_records
                        ],
                        "primary_synchronized_global_step_seconds": primary_global_seconds,
                        "primary_global_samples_per_second": (
                            (
                                len(next(iter(global_batches)))
                                / max(primary_global_seconds, 1.0e-12)
                            )
                            if timing_role == "measured_scaling_interval"
                            else None
                        ),
                        "primary_global_steps_per_second": (
                            1.0 / max(primary_global_seconds, 1.0e-12)
                            if timing_role == "measured_scaling_interval"
                            else None
                        ),
                        "throughput_timing_policy": (
                            "max_rank_input_boundary_to_synchronized_optimizer_completion_v1"
                        ),
                        "rank_memory": [row["memory"] for row in rank_records],
                        "rank_acos_fallback": [row["acos_fallback"] for row in rank_records],
                        "rank_fixed_weight_objective_gradient_diagnostic": [
                            row["fixed_weight_objective_gradient_diagnostic"]
                            for row in rank_records
                        ],
                    }
                )
            print(
                "M2E_FINALIZATION_PROGRESS "
                + json.dumps(
                    {
                        "event": "global_step_reconstruction_completed",
                        "global_step_count": len(global_steps),
                        "run_id": contract.run_id,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            global_exposure_summary = _global_exposure_summary(
                gathered_step_records,
                world_size=contract.world_size,
                nominal_global_batch_capacity=contract.global_batch_size,
            )
            if contract.mode == "stability":
                objective_exposure = global_exposure_summary["objective_exposure"]
                if not isinstance(objective_exposure, Mapping) or set(
                    objective_exposure
                ) != set(model.objectives.declarations):
                    raise ContractValidationError(
                        "Stability objective exposure does not cover the registry"
                    )
                coverage = global_exposure_summary.get(
                    "objective_coverage_requirement"
                )
                coverage_by_objective = (
                    coverage.get("by_objective")
                    if isinstance(coverage, Mapping)
                    else None
                )
                missing_coverage = sorted(
                    objective_id
                    for objective_id in model.objectives.declarations
                    if not isinstance(coverage_by_objective, Mapping)
                    or not isinstance(coverage_by_objective.get(objective_id), Mapping)
                    or coverage_by_objective[objective_id].get("satisfied") is not True
                )
                if missing_coverage:
                    raise ContractValidationError(
                        "Stability lacks required objective coverage: "
                        + ", ".join(missing_coverage)
                    )
            global_timing_selection_policy = {
                **timing_selection_policy,
                "warmup_step_count": sum(
                    row["timing_interval_role"] == "warmup_interval"
                    for row in global_steps
                ),
                "measured_scaling_step_count": sum(
                    row["timing_interval_role"] == "measured_scaling_interval"
                    for row in global_steps
                ),
                "correctness_only_step_count": sum(
                    row["timing_interval_role"]
                    == "correctness_only_not_throughput"
                    for row in global_steps
                ),
                "memory_diagnostic_step_count": sum(
                    row["timing_interval_role"]
                    == "memory_diagnostic_primary_interval_not_scaling_throughput"
                    for row in global_steps
                ),
                "global_role_uses_most_conservative_rank_interval": True,
            }
            global_payload: dict[str, object] = {
                "format_id": FORMAT_ID,
                "artifact_kind": "global_result",
                "run_id": contract.run_id,
                "scaling_study_id": contract.scaling_study_id,
                "rank": 0,
                "world_size": contract.world_size,
                "topology_digest": topology_digest,
                "topology_digest_scheme": TOPOLOGY_DIGEST_SCHEME,
                "optimizer_steps_executed": optimizer_steps_executed,
                "outcome": "pass",
                "contract": artifact_contract,
                "resume_phase": resume_phase,
                "producer_identity": producer_identity,
                "runner_invocation_identity": runner_invocation_identity,
                "mode_gate_evidence": mode_gate_evidence,
                "equivalence_oracle_binding": equivalence_oracle_binding,
                "equivalence_observed_bundle_binding": (
                    equivalence_observed_bundle_binding
                ),
                "equivalence_full_scan_evidence": equivalence_full_scan_evidence,
                "measured_workload_schedule_evidence": (
                    measured_workload_schedule_evidence
                ),
                "persistence_stream_evidence": persistence_stream_evidence,
                "optimizer_steps_executed_this_launch": logical_launch_optimizer_steps,
                "physical_optimizer_steps_executed_this_process": (
                    physical_optimizer_steps_this_process
                ),
                "stability_restart_lineage": stability_restart_lineage,
                "optimizer_progress_after_launch": end_step,
                "conditional_predecessor": predecessor,
                "implementation": git,
                "runtime": runtime_evidence,
                "model_mode_policy": model_mode_policy,
                "mixture_schedule_evidence": mixture_schedule_evidence,
                "exposure_summary": global_exposure_summary,
                "timing_selection_policy": global_timing_selection_policy,
                "batch_cardinality": {
                    "last_batch_policy": last_batch_policy.value,
                    "nominal_global_batch_capacity": contract.global_batch_size,
                    "realized_global_batch_sizes": global_exposure_summary[
                        "realized_global_batch_size_by_step"
                    ],
                    "sample_count_semantics": (
                        "globally_unique_sample_uids_after_owner_affine_partition_v1"
                    ),
                    "padding_repetition_or_migration_allowed": False,
                },
                "topology": list(runtime.gathered_topology),
                "global_step_records": global_steps,
                "rank_result_payload_sha256": [
                    row["rank_payload_sha256"] for row in gathered_summaries
                ],
                "initial_parameter_digest": initial_parameter,
                "initial_full_trainable_state_digest_by_rank": [
                    row["initial_full_trainable_state_digest"]
                    for row in gathered_summaries
                ],
                "initial_full_checkpoint_model_state_digest_by_rank": [
                    row["initial_full_checkpoint_model_state_digest"]
                    for row in gathered_summaries
                ],
                "initial_full_optimizer_state_digest_by_rank": [
                    row["initial_full_optimizer_state_digest"]
                    for row in gathered_summaries
                ],
                "initial_scheduler_state_by_rank": [
                    row["initial_scheduler_state"] for row in gathered_summaries
                ],
                "initial_rng_state_by_rank": [
                    row["initial_rng_state"] for row in gathered_summaries
                ],
                "initial_rank_local_rng_state_digest_by_rank": [
                    row["initial_rank_local_rng_state_digest"]
                    for row in gathered_summaries
                ],
                "initial_sampler_state_by_rank": [
                    row["initial_sampler_state"] for row in gathered_summaries
                ],
                "final_parameter_digest": final_parameter,
                "final_parameter_numeric_summary": final_parameter_numeric,
                "final_optimizer_state_summary_by_rank": [
                    row["final_optimizer_state_summary"] for row in gathered_summaries
                ],
                "final_full_trainable_state_digest_by_rank": [
                    row["final_full_trainable_state_digest"]
                    for row in gathered_summaries
                ],
                "final_full_checkpoint_model_state_digest_by_rank": [
                    row["final_full_checkpoint_model_state_digest"]
                    for row in gathered_summaries
                ],
                "final_full_optimizer_state_digest_by_rank": [
                    row["final_full_optimizer_state_digest"]
                    for row in gathered_summaries
                ],
                "final_scheduler_state_by_rank": [
                    row["final_scheduler_state"] for row in gathered_summaries
                ],
                "final_sequence_state_cache_by_rank": [
                    row["final_sequence_state_cache"] for row in gathered_summaries
                ],
                "final_rng_state_by_rank": [
                    row["final_rng_state"] for row in gathered_summaries
                ],
                "final_rank_local_rng_state_digest_by_rank": [
                    row["final_rank_local_rng_state_digest"]
                    for row in gathered_summaries
                ],
                "final_sampler_state_by_rank": [
                    row["final_sampler_state"] for row in gathered_summaries
                ],
                "final_ownership_state_by_rank": [
                    row["final_ownership_state"] for row in gathered_summaries
                ],
                "collective_payload_bounds_by_rank": [
                    row["collective_payload_bound"] for row in gathered_summaries
                ],
                "checkpoint": aggregate_checkpoint,
                "pretraining_campaign_started": False,
                "dataset_mutation": False,
                "scientific_policy_changed": False,
                "nonclaims": {
                    "pretraining_campaign": False,
                    "accuracy": False,
                    "vlm": False,
                    "verifier": False,
                    "fsdp": False,
                },
            }
            if comparison_reference_payload is not None:
                if resume_phase == "load_half":
                    global_payload["resume_equivalence"] = _compare_numeric_summaries(
                        comparison_reference_payload, global_payload
                    )
                else:
                    global_payload["equivalence"] = _compare_reference(
                        comparison_reference_payload,
                        global_payload,
                        full_tensor_evidence=equivalence_full_scan_evidence,
                    )
            global_payload = _attach_payload_digest(global_payload)
            _write_artifact(arguments.output, global_payload)
            topology_payload = _attach_payload_digest(
                {
                    "format_id": FORMAT_ID,
                    "artifact_kind": "topology_result",
                    "run_id": contract.run_id,
                    "scaling_study_id": contract.scaling_study_id,
                    "rank": 0,
                    "world_size": contract.world_size,
                    "topology_digest": topology_digest,
                    "topology_digest_scheme": TOPOLOGY_DIGEST_SCHEME,
                    "optimizer_steps_executed": optimizer_steps_executed,
                    "outcome": "pass",
                    "contract": artifact_contract,
                    "resume_phase": resume_phase,
                    "producer_identity": producer_identity,
                    "runner_invocation_identity": runner_invocation_identity,
                    "mode_gate_evidence": mode_gate_evidence,
                    "equivalence_oracle_binding": equivalence_oracle_binding,
                    "equivalence_observed_bundle_binding": (
                        equivalence_observed_bundle_binding
                    ),
                    "equivalence_full_scan_evidence": (
                        equivalence_full_scan_evidence
                    ),
                    "measured_workload_schedule_evidence": (
                        measured_workload_schedule_evidence
                    ),
                    "persistence_stream_evidence": persistence_stream_evidence,
                    "runtime": global_payload["runtime"],
                    "initial_sampler_state_by_rank": [
                        row["initial_sampler_state"]
                        for row in gathered_summaries
                    ],
                    "topology": list(runtime.gathered_topology),
                    "conditional_predecessor": predecessor,
                    "pretraining_campaign_started": False,
                    "dataset_mutation": False,
                    "scientific_policy_changed": False,
                }
            )
            _write_artifact(arguments.topology_output, topology_payload)
            completion_payload = {
                "event": "validation_completed",
                "run_id": contract.run_id,
                "completed_optimizer_steps": optimizer_steps_executed,
                "contract_optimizer_steps": contract.optimizer_steps,
                "global_result": str(arguments.output),
                "topology_result": str(arguments.topology_output),
                "outcome": "pass",
            }
            progress_record_sha256 = _append_progress_journal(
                progress_journal,
                completion_payload,
                previous_record_sha256=progress_record_sha256,
            )
            print(
                "M2E_PROGRESS "
                + json.dumps(completion_payload, sort_keys=True),
                flush=True,
            )
            print(
                json.dumps(
                    {
                        "output": str(arguments.output),
                        "topology_output": str(arguments.topology_output),
                        "world_size": contract.world_size,
                        "optimizer_steps_executed": optimizer_steps_executed,
                        "pretraining_campaign_started": False,
                    },
                    sort_keys=True,
                )
            )
        runtime.barrier()
    finally:
        runtime.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--scaling-study-id", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--topology-output", type=Path, required=True)
    parser.add_argument("--rank-output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--equivalence-oracle-output", type=Path)
    parser.add_argument("--equivalence-reference-manifest", type=Path)
    parser.add_argument("--resume-correctness-predecessor-manifest", type=Path)
    parser.add_argument("--resume-uninterrupted-manifest", type=Path)
    parser.add_argument("--resume-save-manifest", type=Path)
    parser.add_argument(
        "--resume-phase",
        choices=("uninterrupted", "save_half", "load_half"),
    )
    parser.add_argument(
        "--mode",
        choices=("reference", "equivalence", "scale", "stability", "resume"),
        required=True,
    )
    parser.add_argument(
        "--root-family", choices=("physical", "trajectory", "mixed"), required=True
    )
    parser.add_argument(
        "--scaling-semantics",
        choices=("correctness", "strong_scaling", "scaled_batch", "bounded_stability"),
        required=True,
    )
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--optimizer-steps", type=int, required=True)
    parser.add_argument("--per-rank-microbatch-size", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "xpu"), default="xpu")
    parser.add_argument("--backend", choices=("gloo", "xccl"))
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    parser.add_argument(
        "--camera-backbone", choices=("siglip2", "interface-smoke"), default="siglip2"
    )
    parser.add_argument("--siglip2-cache-dir", type=Path)
    parser.add_argument("--siglip2-local-files-only", action="store_true")
    parser.add_argument("--allow-interface-smoke-fallback", action="store_true")
    parser.add_argument("--conditional-scale-approval-id")
    parser.add_argument("--conditional-predecessor-manifest", type=Path)
    parser.add_argument("--scaling-reference-manifest", type=Path)
    parser.add_argument("--scale-predecessor-manifest", type=Path)
    parser.add_argument("--stability-physical-predecessor-manifest", type=Path)
    parser.add_argument("--stability-trajectory-predecessor-manifest", type=Path)
    parser.add_argument(
        "--stability-checkpoint-migration-only", action="store_true"
    )
    parser.add_argument("--stability-migration-source-checkpoint-root", type=Path)
    parser.add_argument("--stability-migration-source-run-id")
    parser.add_argument("--stability-migration-source-checkpoint-id")
    parser.add_argument("--stability-migration-source-manifest-relative-path")
    parser.add_argument("--stability-migration-source-manifest-sha256")
    parser.add_argument("--stability-migration-source-git-commit-sha")
    parser.add_argument(
        "--allow-dirty-test-candidate",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser


def _validate_cli_arguments(arguments: argparse.Namespace) -> None:
    if arguments.mode in {"reference", "equivalence"}:
        if arguments.equivalence_oracle_output is None:
            raise ContractValidationError(
                "Reference/equivalence mode requires an immutable full tensor "
                "bundle output"
            )
    elif arguments.equivalence_oracle_output is not None:
        raise ContractValidationError(
            "Equivalence tensor bundle output is reserved for W1/W2 exact mode"
        )
    if arguments.mode == "resume":
        if arguments.resume_phase is None:
            raise ContractValidationError("Resume mode requires an explicit fresh-process phase")
        if arguments.resume_phase in {"save_half", "load_half"}:
            if arguments.checkpoint_root is None:
                raise ContractValidationError("Resume save/load phases require a checkpoint root")
        elif arguments.checkpoint_root is not None:
            raise ContractValidationError(
                "Uninterrupted resume reference cannot publish checkpoint artifacts"
            )
        if arguments.resume_phase == "uninterrupted":
            if arguments.resume_correctness_predecessor_manifest is None or any(
                value is not None
                for value in (
                    arguments.resume_uninterrupted_manifest,
                    arguments.resume_save_manifest,
                )
            ):
                raise ContractValidationError(
                    "Uninterrupted resume requires exactly its stage-correctness "
                    "predecessor manifest"
                )
        if arguments.resume_phase == "save_half" and (
            arguments.resume_uninterrupted_manifest is None
            or arguments.resume_save_manifest is not None
            or arguments.resume_correctness_predecessor_manifest is not None
        ):
            raise ContractValidationError(
                "Save-half requires exactly the uninterrupted predecessor manifest"
            )
        if arguments.resume_phase == "load_half" and (
            arguments.resume_uninterrupted_manifest is None
            or arguments.resume_save_manifest is None
            or arguments.resume_correctness_predecessor_manifest is not None
        ):
            raise ContractValidationError(
                "Load-half requires exact uninterrupted and save-half manifests"
            )
    else:
        if arguments.resume_phase is not None or any(
            value is not None
            for value in (
                arguments.resume_uninterrupted_manifest,
                arguments.resume_save_manifest,
                arguments.resume_correctness_predecessor_manifest,
            )
        ):
            raise ContractValidationError("Resume phase arguments require resume mode")
        if arguments.checkpoint_root is not None:
            raise ContractValidationError("Checkpoint root is reserved for resume validation")
        if arguments.mode == "equivalence" and (
            arguments.equivalence_reference_manifest is None
            or arguments.optimizer_steps != 1
        ):
            raise ContractValidationError(
                "Equivalence mode requires the exact one-step W1 reference manifest"
            )
        if (
            arguments.mode != "equivalence"
            and arguments.equivalence_reference_manifest is not None
        ):
            raise ContractValidationError(
                "The W1 reference manifest is reserved for W2 equivalence"
            )
    if arguments.mode == "resume" and arguments.equivalence_reference_manifest is not None:
        raise ContractValidationError(
            "Resume cannot claim an equivalence reference manifest"
        )
    stability_paths = (
        arguments.stability_physical_predecessor_manifest,
        arguments.stability_trajectory_predecessor_manifest,
    )
    migration_values = tuple(
        getattr(arguments, name, None)
        for name in (
            "stability_migration_source_checkpoint_root",
            "stability_migration_source_run_id",
            "stability_migration_source_checkpoint_id",
            "stability_migration_source_manifest_relative_path",
            "stability_migration_source_manifest_sha256",
            "stability_migration_source_git_commit_sha",
        )
    )
    stability_checkpoint_migration_only = bool(
        getattr(arguments, "stability_checkpoint_migration_only", False)
    )
    if stability_checkpoint_migration_only:
        if (
            arguments.mode != "stability"
            or arguments.root_family != "mixed"
            or arguments.scaling_semantics != "bounded_stability"
            or arguments.world_size != 12
            or arguments.optimizer_steps != 100
            or arguments.per_rank_microbatch_size != 1
            or any(value is None for value in migration_values)
        ):
            raise ContractValidationError(
                "Checkpoint migration is reserved for the exact W12-B1 mixed "
                "100-step bounded-stability recovery contract"
            )
    elif any(value is not None for value in migration_values):
        raise ContractValidationError(
            "Stability migration source arguments require migration-only mode"
        )
    if arguments.mode == "stability":
        if any(path is None for path in stability_paths):
            raise ContractValidationError(
                "Stability requires distinct physical and trajectory W12 correctness "
                "predecessor manifests"
            )
        if stability_paths[0].resolve() == stability_paths[1].resolve():
            raise ContractValidationError(
                "Stability physical and trajectory predecessor manifests must be "
                "distinct artifacts"
            )
    elif any(path is not None for path in stability_paths):
        raise ContractValidationError(
            "Only stability may claim W12 correctness predecessor manifests"
        )
    if arguments.reference_root is None:
        raise ContractValidationError(
            "Every M2E launch requires the approved reference root for the complete "
            "17-component persistence collision census"
        )
    conditional = arguments.world_size in CONDITIONAL_WORLD_SIZES
    if conditional:
        if (
            arguments.conditional_scale_approval_id is None
            or arguments.conditional_predecessor_manifest is None
        ):
            raise ContractValidationError(
                "48/96-XPU validation requires an explicit approval ID and passing "
                "predecessor manifest"
            )
    elif (
        arguments.conditional_scale_approval_id is not None
        or arguments.conditional_predecessor_manifest is not None
    ):
        raise ContractValidationError(
            "Non-conditional M2E stages cannot claim a conditional scale approval"
        )
    staged_scale = arguments.mode == "scale" and arguments.world_size in {1, 2, 12}
    if staged_scale:
        if arguments.scale_predecessor_manifest is None:
            raise ContractValidationError(
                "W1/W2/W12 scale validation requires its exact passing reference "
                "or equivalence predecessor manifest"
            )
        if arguments.optimizer_steps < 3:
            raise ContractValidationError(
                "W1/W2/W12 scale validation requires one excluded warmup plus at least "
                "two measured intervals"
            )
    elif arguments.scale_predecessor_manifest is not None:
        raise ContractValidationError(
            "The reference/equivalence predecessor manifest is reserved for "
            "W1/W2/W12 scale"
        )
    measured_scale = arguments.mode == "scale" and arguments.world_size >= 24
    if measured_scale:
        if arguments.scaling_semantics != "scaled_batch":
            raise ContractValidationError(
                "W24+ scale validation must use scaled_batch semantics"
            )
        if arguments.scaling_reference_manifest is None:
            raise ContractValidationError(
                "W>=24 scale validation requires an artifact-bound lower-world-size "
                "scaling reference manifest"
            )
        if arguments.optimizer_steps < 3:
            raise ContractValidationError(
                "W>=24 measured scale validation requires one excluded warmup plus at "
                "least two measured intervals"
            )
    elif arguments.scaling_reference_manifest is not None:
        raise ContractValidationError(
            "A scaling reference manifest is accepted only for W>=24 scale validation"
        )


def main() -> None:
    arguments = _parser().parse_args()
    _validate_cli_arguments(arguments)
    run(arguments)


if __name__ == "__main__":
    main()
