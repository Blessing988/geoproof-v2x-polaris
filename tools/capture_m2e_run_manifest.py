"""Publish one immutable, representation-labeled M2E run manifest.

The run manifest is distinct from the distributed checkpoint manifest.  It
binds the complete rank topology, bounded workload, result artifacts, frozen
interfaces, and clean candidate identity.  Publication is exclusive and
publish-last: an existing manifest is never replaced, even when its bytes are
identical.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence


_MODULE_REPOSITORY_ROOT = Path(__file__).parents[1]
ROOT = _MODULE_REPOSITORY_ROOT
sys.path.insert(0, str(ROOT))

from geoproof.exceptions import ContractValidationError  # noqa: E402
from geoproof.training.persistence_stream import (  # noqa: E402
    PERSISTENCE_COLLISION_AUDIT_POLICY_ID,
    PERSISTENCE_COLLISION_AUDIT_VERSION,
    PERSISTENCE_OCCURRENCE_REFERENCE_SCHEME,
    PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID,
    PERSISTENCE_STREAM_CURSOR_POLICY_ID,
    PERSISTENCE_STREAM_KEY_SCHEME,
    PERSISTENCE_STREAM_KEY_VERSION,
    PERSISTENCE_STREAM_POLICY_ID,
    PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME,
    PersistenceStreamCursor,
    PersistenceStreamKey,
    PersistenceOccurrenceRef,
    persistence_stream_owner_assignment_digest,
)
from geoproof.training.distributed_sampling import (  # noqa: E402
    DistributedSampleRef,
    DistributedSamplingDiagnostics,
    LastBatchPolicy,
    OWNER_RANK_SCHEME,
    deterministic_intervention_seed,
    draw_global_component,
    stable_owner_rank,
)
from geoproof.training.mixture import TypedRootMixtureScheduler  # noqa: E402
from geoproof.task_heads.types import BatchRootType  # noqa: E402
from geoproof.neural.camera import (  # noqa: E402
    SIGLIP2_MODEL_ID,
    SIGLIP2_REVISION,
    SIGLIP2_WEIGHT_SHA256,
    SIGLIP2_WEIGHT_SIZE_BYTES,
)


FORMAT_ID = "geoproof-distributed-training-run-manifest-canonical-json-v1"
RESULT_FORMAT_ID = "geoproof.m2e.distributed_validation.v0.1"
MANIFEST_VERSION = "0.1.0"
MANIFEST_DIGEST_SCHEME = "canonical_json_line_self_null_v1"
RAW_CHECKOUT_SHA256_SCHEME = "sha256_raw_checkout_file_bytes_v1"
PER_STEP_REQUIRED_POSITIVE_GRADIENT_MODULE_GROUPS = ("M2A", "M2B")
STAGE_REQUIRED_POSITIVE_GRADIENT_MODULE_GROUPS = ("M2A", "M2B", "M2C")
STAGE_AGGREGATED_SELECTION_DEPENDENT_GRADIENT_MODULE_GROUPS = ("M2C",)
RAW_ARTIFACT_SHA256_SCHEME = "sha256_raw_artifact_file_bytes_v1"
RAW_MANIFEST_SHA256_SCHEME = "sha256_raw_manifest_file_bytes_v1"
RAW_CHECKPOINT_MANIFEST_SHA256_SCHEME = (
    "sha256_raw_distributed_checkpoint_manifest_file_bytes_v1"
)
CANONICAL_JSON_SHA256_SCHEME = (
    "sha256_canonical_json_utf8_sorted_keys_compact_no_final_lf_v1"
)
DECLARED_PAYLOAD_SHA256_SCHEME = "canonical_json_compact_utf8_self_null_v1"
TOPOLOGY_DIGEST_SCHEME = "canonical_json_compact_utf8_v1"
PREDECESSOR_TAG = "milestone-2d-training-readiness"
PREDECESSOR_REPORT = "812ea6aee6db343225f189e2fc1349c856c7708d"
PREDECESSOR_IMPLEMENTATION = "94a8ae64bd14986bcc5c95bae2b7d268c4f9ce86"
AUTHORIZED_WORLD_SIZES = frozenset({1, 2, 12, 24, 48, 96})
CONDITIONAL_PREDECESSOR_WORLD_SIZE = {48: 24, 96: 48}
MAX_WORLD_SIZE = 96
MAX_OPTIMIZER_STEPS = 100
XPU_TILES_PER_NODE = 12
STABILITY_CHECKPOINT_INTERVAL_STEPS = 20
STABILITY_CHECKPOINT_ROOT_POLICY_ID = (
    "study_scoped_run_id_latest_complete_plus_active_restart_source_v1"
)
DISTRIBUTED_RANK_LOCAL_RNG_DIGEST_SCHEME = (
    "canonical_rank_local_host_cpu_and_owned_xpu_rng_raw_tensor_sha256_v1"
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
FIXED_LAST_BATCH_POLICIES = frozenset(
    {"drop_synchronized_unique_tail_v1", "error_on_incomplete_v1"}
)
UNEVEN_LAST_BATCH_POLICY = "exact_denominator_aware_unique_uneven_v1"
AUTHORIZED_LAST_BATCH_POLICIES = FIXED_LAST_BATCH_POLICIES | {
    UNEVEN_LAST_BATCH_POLICY
}
EXPECTED_RUNTIME_VERSION = "0.1.0"
EXPECTED_TOPOLOGY_POLICY_ID = (
    "geoproof-m2e-contiguous-ranks-one-process-per-device-v1"
)
SEQUENCE_OWNERSHIP_POLICY_ID = OWNER_RANK_SCHEME
PERSISTENCE_OWNER_SEED = 8_102_026
PERSISTENCE_ORDER_SEED = 8_112_026
MIXTURE_SEED = 2_026
OBJECTIVE_REDUCTION_POLICY_ID = (
    "sum_rank_numerators_over_sum_rank_denominators_ddp_average_corrected_v1"
)
OBJECTIVE_GRADIENT_SHARED_PARAMETER_NAMES = (
    "world_ledger.association.evidence_projection.0.weight",
    "world_ledger.association.evidence_projection.0.bias",
    "world_ledger.hypothesis_update.evidence_projection.0.weight",
    "world_ledger.hypothesis_update.evidence_projection.0.bias",
    "world_ledger.context_memory_update.0.weight",
    "world_ledger.context_memory_update.0.bias",
)
FOUNDATION_OBJECTIVE_IDS = (
    "conflict_preservation",
    "cross_agent_world_consistency",
    "cross_modal_local_consistency",
    "evidence_strength_learning",
    "evidence_support_consistency",
    "full_partial_world_consistency",
    "learned_uncertainty_nll",
    "masked_evidence_reconstruction",
    "semantic_classification",
    "temporal_world_prediction",
    "tracking_persistence",
    "trajectory_forecasting",
    "world_detection",
    "world_state_denoising",
)
FROZEN_PRETRAINING_OBJECTIVES_PATH = (
    ROOT / "configs/training/geoproof_pretraining_objectives_v0_1.yaml"
)
SCALING_MEASUREMENT_POLICY_ID = (
    "aggregate_realized_samples_over_primary_synchronized_measured_intervals_v1"
)
CONDITIONAL_SCALE_POLICY_ID = (
    "explicit_approval_after_measured_comparable_predecessor_efficiency_v1"
)
MINIMUM_MEASURED_SCALING_INTERVALS = 2
SCALING_COMPARABLE_FIELDS = (
    "git_commit_sha",
    "root_family",
    "scaling_semantics",
    "per_rank_microbatch_size",
    "precision",
    "backbone_candidate",
    "last_batch_policy",
    "persistence_stream_policy_id",
    "objective_reduction_policy_id",
    "optimizer_steps_executed",
    "measured_interval_count",
    "measured_workload_schedule_sha256",
)
COLLECTIVE_JSON_PAYLOAD_BYTES_MAXIMUM = 1_048_576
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
_RANK_TIMING_FIELDS = {
    "pre_step_barrier_idle",
    "primary_input_to_synchronized_optimizer_completion",
    "input_pipeline_total",
    "host_to_device",
    "forward_including_global_objective_collectives",
    "backward_including_ddp_collectives",
    "ddp_sum_bucket_completion_latency",
    "ddp_first_hook_to_last_callback_span",
    "optimizer_scheduler",
    "excluded_gradient_diagnostics",
    "post_step_barrier_idle",
}
_INPUT_PIPELINE_FIELDS = {
    "input_pipeline_total_seconds",
    "current_batch_preparation_seconds",
    "prior_state_preparation_seconds",
    "prior_state_preparation_scope",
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
    "host_to_device_seconds",
    "data_wait_seconds",
    "data_wait_measurement_status",
    "forward_measurement_includes_encoder_payload_io",
    "catalog_preparation_repeated_per_step",
}
PRIOR_STATE_PREPARATION_SCOPE = (
    "sequence_boundary_validation_and_host_snapshot_deserialize_to_"
    "step_device_synchronized_v1"
)
_COMMUNICATION_FIELDS = {
    "ddp_bucket_collective_calls",
    "ddp_bucket_bytes",
    "ddp_bucket_bytes_interpretation",
    "network_wire_bytes_estimated",
    "sum_bucket_completion_latency_seconds",
    "first_hook_start_to_last_callback_end_span_seconds",
    "backward_wall_seconds",
    "callbacks_synchronized_before_read",
    "overlap_observability",
    "ddp_logging",
    "forward_objective_collectives",
}
_PAYLOAD_TIMING_STAGES = {
    "canonical_collation",
    "camera_sensor_path_open",
    "lidar_sensor_path_open",
    "other_file_path_open",
    "camera_raw_file_hash_read",
    "lidar_raw_file_hash_read",
    "other_raw_file_hash_read",
    "camera_verify",
    "camera_decode",
    "camera_preprocess",
    "lidar_pcd_decode",
    "lidar_bin_decode",
}
ARTIFACT_CONTRACT_DIGEST_SCHEME = CANONICAL_JSON_SHA256_SCHEME
PERSISTENCE_EVIDENCE_DIGEST_SCHEME = CANONICAL_JSON_SHA256_SCHEME
PRODUCER_IDENTITY_DIGEST_SCHEME = CANONICAL_JSON_SHA256_SCHEME
MODE_GATE_EVIDENCE_DIGEST_SCHEME = CANONICAL_JSON_SHA256_SCHEME
REPOSITORY_IDENTITY = "GeoProof-V2X"
RUNNER_INVOCATION_IDENTITY_SCHEME = (
    "canonical_compact_json_runner_sys_argv_tail_sha256_v1"
)
MEASURED_WORKLOAD_SCHEDULE_SCHEME = (
    "ordered_post_warmup_measured_component_root_intervals_v1"
)
MANIFEST_TOP_LEVEL_FIELDS = {
    "format_id",
    "manifest_version",
    "run_id",
    "scaling_study_id",
    "created_utc",
    "outcome",
    "manifest_digest_scheme",
    "manifest_digest",
    "implementation",
    "artifact_producer_identity",
    "runner_invocation_identity",
    "runtime",
    "topology",
    "conditional_scale_gate",
    "scaling_evidence",
    "mode_gate_evidence",
    "mode_gate_evidence_sha256",
    "mode_gate_evidence_sha256_scheme",
    "measured_workload_schedule_evidence",
    "measured_workload_schedule_evidence_sha256",
    "measured_workload_schedule_evidence_sha256_scheme",
    "equivalence_oracle_binding",
    "equivalence_observed_bundle_binding",
    "equivalence_full_scan_evidence",
    "distributed_checkpoint_closure",
    "persistence_stream",
    "policies",
    "workload",
    "identity_files",
    "frozen_interfaces",
    "siglip2_identity",
    "topology_result_artifact",
    "result_artifacts",
    "rank_result_artifacts",
    "nonclaims",
}
EQUIVALENCE_ORACLE_FORMAT_ID = "geoproof.m2e.full_tensor_equivalence_oracle.v1"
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
EQUIVALENCE_PREDICTION_CAPTURE_PHASE = (
    "post_optimizer_step_no_grad_eval_with_rng_and_buffers_restored_v1"
)
EQUIVALENCE_FORECAST_QUERY_CLASSIFICATION = (
    "invariant_input_query_not_prediction_surface_v1"
)
EQUIVALENCE_ABSOLUTE_TOLERANCE = 1.0e-5
EQUIVALENCE_RELATIVE_TOLERANCE = 5.0e-5
EQUIVALENCE_RELATIVE_DENOMINATOR_EPSILON = 1.0e-12
EQUIVALENCE_COMPARISON_CHUNK_ELEMENTS = 1_048_576
_EQUIVALENCE_DTYPE_WIDTHS = {
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "int16": 2,
    "int32": 4,
    "int64": 8,
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float64": 8,
}
EXPECTED_SIGLIP2_IDENTITY = (
    "google/siglip2-so400m-patch14-384",
    "e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
    "9f4f4a49f908ef0c979bce8ff5a5c0e88882dc6c5dc4304387cbbd152558e2c2",
    4_544_143_072,
)
FROZEN_MIXTURE_PATH = ROOT / "configs/training/geoproof_dataset_mixture_v0_1.yaml"
FROZEN_DISTRIBUTED_TRAINING_PATH = (
    ROOT / "configs/training/geoproof_distributed_training_v0_1.yaml"
)
PRODUCER_TOOL_PATHS = (
    "tools/validate_m2e_distributed_training.py",
    "jobs/aurora/m2e_distributed_training.pbs",
)

IDENTITY_PATHS = (
    "configs/training/geoproof_distributed_training_v0_1.yaml",
    "configs/training/geoproof_distributed_checkpoint_v0_1.yaml",
    "configs/training/geoproof_dataset_mixture_v0_1.yaml",
    "configs/training/geoproof_pretraining_objectives_v0_1.yaml",
    "configs/training/geoproof_task_availability_v0_1.yaml",
    "schemas/geoproof_dataset_contract_v1_5.schema.json",
    "schemas/geoproof_model_input_v1_0_1.schema.json",
    "schemas/geoproof_model_input_v1_0_2.schema.json",
    "schemas/geoproof_evidence_token_interface_v0_1_1.schema.json",
    "schemas/geoproof_composed_evidence_interface_v0_1.schema.json",
    "schemas/geoproof_world_ledger_interface_v0_1_1.schema.json",
    "schemas/geoproof_world_ledger_snapshot_v0_1_1.schema.json",
    "schemas/geoproof_task_head_interface_v0_1.schema.json",
    "schemas/geoproof_objective_registry_v0_1.schema.json",
    "schemas/geoproof_training_checkpoint_v0_1.schema.json",
    "schemas/geoproof_distributed_training_manifest_v0_1.schema.json",
    "schemas/geoproof_distributed_checkpoint_manifest_v0_1.schema.json",
    "schemas/geoproof_distributed_checkpoint_v0_1.schema.json",
    "geoproof/training/persistence_stream.py",
    "geoproof/training/distributed_sampling.py",
    "tools/capture_m2e_run_manifest.py",
)

# Canonical semantic identities are platform-independent.  Raw checkout-byte
# identities are computed at capture time and deliberately remain distinct.
FROZEN_INTERFACES: Mapping[str, tuple[str, str, str]] = {
    "dataset_contract": (
        "1.5",
        "schemas/geoproof_dataset_contract_v1_5.schema.json",
        "384954a32f0e153952eabc5938e241c1a9cbaca43509edbe9185f49b2262f149",
    ),
    "model_input_interface": (
        "1.0.2",
        "schemas/geoproof_model_input_v1_0_2.schema.json",
        "8eb54338a820f97ca60f1cc1196bc0f3f62782a4862407f2f4f235f37fac4504",
    ),
    "evidence_token_interface": (
        "0.1.1",
        "schemas/geoproof_evidence_token_interface_v0_1_1.schema.json",
        "4a113e78c160b1760a75822e03fb33b3d2f455160bed2476e006f33221aadc71",
    ),
    "composed_evidence_interface": (
        "0.1.0",
        "schemas/geoproof_composed_evidence_interface_v0_1.schema.json",
        "8556b9ec7993b924926f278ad2d3ed18ef690399cb293623b36cba896c021e74",
    ),
    "world_ledger_interface": (
        "0.1.1",
        "schemas/geoproof_world_ledger_interface_v0_1_1.schema.json",
        "2dc2e6df81765ebfce60da2f92f514df8ba5d5c24566444751b553bbf944e784",
    ),
    "world_ledger_snapshot": (
        "0.1.1",
        "schemas/geoproof_world_ledger_snapshot_v0_1_1.schema.json",
        "6c5b7e25b25a50fb37bc25f8aecc4b5eedcf9383b2aea03e096f92e5e731a287",
    ),
    "task_head_interface": (
        "0.1.0",
        "schemas/geoproof_task_head_interface_v0_1.schema.json",
        "a2c625ad2f7bf5b6a1e273a1596ec6c26f7f3caa3a328c52fdd940f725342981",
    ),
    "objective_registry": (
        "0.1.0",
        "schemas/geoproof_objective_registry_v0_1.schema.json",
        "268c990eb8dfc6ad74eb9746eb3df70ffed1f65641c22e08485676620580659c",
    ),
    "training_checkpoint": (
        "0.1.0",
        "schemas/geoproof_training_checkpoint_v0_1.schema.json",
        "da91a3cfcfc3b113cfbc008d6ab6b3967a49bbbcc4e098ca4d2e7d24b1a00cf0",
    ),
}

_RANK_TOPOLOGY_FIELDS = frozenset(
    {
        "runtime_version",
        "topology_policy_id",
        "backend",
        "rank",
        "world_size",
        "local_rank",
        "local_world_size",
        "hostname",
        "device_type",
        "device_index",
        "device_name",
        "device_uuid",
        "ze_flat_device_hierarchy",
        "oneapi_device_selector",
    }
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_STABLE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/+-]{0,255}$")
_RUN_STUDY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _reject_nonfinite(value: str) -> object:
    raise ContractValidationError(f"Non-finite JSON constant {value!r} is forbidden")


def _parse_json(path: Path, *, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(f"Cannot read {label} as UTF-8 JSON: {path}") from error
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} root must be a JSON object")
    return value


def _canonical_compact_bytes(value: object) -> bytes:
    try:
        text = json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as error:
        raise ContractValidationError("M2E value is not finite canonical JSON") from error
    return text.encode("utf-8")


def _canonical_compact_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_compact_bytes(value)).hexdigest()


def _canonical_json_semantically_equal(left: object, right: object) -> bool:
    """Compare checkpoint-native and decoded-JSON representations exactly."""

    return _canonical_compact_bytes(left) == _canonical_compact_bytes(right)


def _canonical_line(value: object) -> bytes:
    return _canonical_compact_bytes(value) + b"\n"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_digest(value: Mapping[str, Any]) -> str:
    if value.get("manifest_digest") is not None:
        raise ContractValidationError("Manifest digest preimage must retain null self-field")
    return hashlib.sha256(_canonical_line(value)).hexdigest()


def verify_manifest_digest(value: Mapping[str, Any]) -> str:
    recorded = value.get("manifest_digest")
    if not isinstance(recorded, str) or not _SHA256_RE.fullmatch(recorded):
        raise ContractValidationError("M2E manifest digest is absent or malformed")
    if value.get("manifest_digest_scheme") != MANIFEST_DIGEST_SCHEME:
        raise ContractValidationError("M2E manifest digest scheme is not exact")
    preimage = dict(value)
    preimage["manifest_digest"] = None
    observed = _manifest_digest(preimage)
    if observed != recorded:
        raise ContractValidationError("M2E manifest self-null digest mismatch")
    return observed


def _validate_manifest_json_schema(value: Mapping[str, Any]) -> None:
    try:
        from jsonschema import Draft202012Validator
    except ImportError as error:
        raise ContractValidationError(
            "Draft 2020-12 manifest schema validator is unavailable"
        ) from error
    schema_path = (
        _MODULE_REPOSITORY_ROOT
        / "schemas/geoproof_distributed_training_manifest_v0_1.schema.json"
    )
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(value)
    except Exception as error:
        raise ContractValidationError(
            "M2E manifest fails the Draft 2020-12 schema"
        ) from error


def _git(*arguments: str) -> str:
    try:
        completed = subprocess.run(
            ("git", *arguments),
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ContractValidationError("Cannot establish exact M2E Git identity") from error
    return completed.stdout.strip()


def _git_identity() -> Mapping[str, object]:
    status = _git("status", "--porcelain=v1", "--untracked-files=all")
    if status:
        raise ContractValidationError("Final M2E manifests require a clean Git worktree")
    commit = _git("rev-parse", "--verify", "HEAD^{commit}")
    if not _GIT_SHA_RE.fullmatch(commit):
        raise ContractValidationError("M2E Git commit identity is malformed")
    peeled_predecessor = _git(
        "rev-parse", "--verify", f"{PREDECESSOR_TAG}^{{commit}}"
    )
    if peeled_predecessor != PREDECESSOR_REPORT:
        raise ContractValidationError("M2D closure tag no longer peels to the reviewed report")
    return {
        "git_commit_sha": commit,
        "git_dirty": False,
        "changed_paths": [],
        "untracked_paths": [],
        "predecessor_m2d_tag": PREDECESSOR_TAG,
        "predecessor_m2d_report_commit": PREDECESSOR_REPORT,
        "predecessor_m2d_implementation_commit": PREDECESSOR_IMPLEMENTATION,
    }


def _validate_relative_identity(identity: str) -> None:
    posix = PurePosixPath(identity)
    raw_parts = identity.split("/")
    if (
        not identity
        or PurePosixPath(identity).is_absolute()
        or PureWindowsPath(identity).is_absolute()
        or "\\" in identity
        or "//" in identity
        or identity.endswith("/")
        or any(part in {"", ".", ".."} for part in raw_parts)
        or any(ord(character) < 32 for character in identity)
    ):
        raise ContractValidationError(f"M2E path is not portable and relative: {identity!r}")


def _relative_path(path: Path) -> tuple[Path, str]:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ContractValidationError(
            f"M2E artifact must remain under the repository: {path}"
        ) from error
    identity = relative.as_posix()
    _validate_relative_identity(identity)
    return resolved, identity


def _checkout_file_identity(path: Path) -> dict[str, object]:
    resolved, identity = _relative_path(path)
    if not resolved.is_file():
        raise ContractValidationError(f"Required M2E identity file is missing: {identity}")
    record: dict[str, object] = {
        "path": identity,
        "size_bytes": resolved.stat().st_size,
        "raw_checkout_sha256": _file_sha256(resolved),
        "raw_checkout_sha256_scheme": RAW_CHECKOUT_SHA256_SCHEME,
    }
    if resolved.suffix.lower() in {".json", ".yaml"}:
        payload = _parse_json(resolved, label="M2E identity file")
        record.update(
            {
                "content_kind": "canonical_json",
                "canonical_json_sha256": _canonical_compact_sha256(payload),
                "canonical_json_sha256_scheme": CANONICAL_JSON_SHA256_SCHEME,
            }
        )
    else:
        record.update(
            {
                "content_kind": "opaque_file",
                "canonical_json_sha256": None,
                "canonical_json_sha256_scheme": None,
            }
        )
    return record


def _verify_declared_payload_digest(payload: Mapping[str, Any], *, label: str) -> None:
    digest = payload.get("canonical_payload_sha256")
    scheme = payload.get("canonical_payload_sha256_scheme")
    if digest is None and scheme is None:
        return
    if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
        raise ContractValidationError(f"{label} declared payload digest is malformed")
    if scheme != DECLARED_PAYLOAD_SHA256_SCHEME:
        raise ContractValidationError(f"{label} declared payload digest scheme is ambiguous")
    preimage = dict(payload)
    preimage["canonical_payload_sha256"] = None
    if _canonical_compact_sha256(preimage) != digest:
        raise ContractValidationError(f"{label} declared payload digest mismatch")


def _validate_rank_payload_digest_binding(
    global_payloads: Sequence[Mapping[str, Any]],
    rank_payloads: Sequence[Mapping[str, Any]],
) -> None:
    if len(global_payloads) != 1:
        raise ContractValidationError(
            "M2E run requires exactly one global result for rank-payload binding"
        )
    expected: list[str] = []
    for rank, payload in enumerate(rank_payloads):
        digest = payload.get("canonical_payload_sha256")
        if (
            payload.get("canonical_payload_sha256_scheme")
            != DECLARED_PAYLOAD_SHA256_SCHEME
            or not isinstance(digest, str)
            or not _SHA256_RE.fullmatch(digest)
        ):
            raise ContractValidationError(
                f"Rank {rank} lacks its verified canonical payload digest"
            )
        expected.append(digest)
    if global_payloads[0].get("rank_result_payload_sha256") != expected:
        raise ContractValidationError(
            "Global rank_result_payload_sha256 differs from bound rank order/digests"
        )


_GLOBAL_OBJECTIVE_FIELDS = (
    "global_numerator",
    "global_denominator",
    "global_normalized_loss",
    "global_valid_count",
    "globally_active",
    "active_disposition",
    "configured_weight",
    "weighted_loss",
)
_GLOBAL_OBJECTIVE_FLOAT_FIELDS = {
    "global_numerator",
    "global_denominator",
    "global_normalized_loss",
    "configured_weight",
    "weighted_loss",
}
_PRIMARY_STEP_SECONDS_FIELD = (
    "primary_input_to_synchronized_optimizer_completion"
)
_PRIMARY_STEP_TIMING_POLICY = (
    "max_rank_input_boundary_to_synchronized_optimizer_completion_v1"
)


def _canonical_global_objective_value(field: str, value: object) -> object:
    if (
        field in _GLOBAL_OBJECTIVE_FLOAT_FIELDS
        and not isinstance(value, bool)
        and isinstance(value, (int, float))
        and float(value) == 0.0
    ):
        return 0.0
    return value


def _global_objective_projection(
    payload: object, *, label: str
) -> Mapping[str, object]:
    if not isinstance(payload, Mapping):
        raise ContractValidationError(f"{label} objective accounting is malformed")
    projection: dict[str, object] = {}
    for objective_id, raw_row in sorted(payload.items()):
        if not isinstance(objective_id, str) or not isinstance(raw_row, Mapping):
            raise ContractValidationError(
                f"{label} objective accounting row is malformed"
            )
        if any(field not in raw_row for field in _GLOBAL_OBJECTIVE_FIELDS):
            raise ContractValidationError(
                f"{label} objective accounting row is incomplete"
            )
        projection[objective_id] = {
            field: _canonical_global_objective_value(field, raw_row[field])
            for field in _GLOBAL_OBJECTIVE_FIELDS
        }
    if not projection:
        raise ContractValidationError(f"{label} objective accounting is empty")
    return projection


def _rank_objective_collective_projection(
    payload: object, *, label: str
) -> Mapping[str, object]:
    """Reconstruct the runner's bounded rank-to-global objective projection.

    Complete rank artifacts retain ``objective_id`` and every
    ``local_consumed_uids`` entry.  Those potentially large identity lists are
    validated directly from the immutable rank artifacts and are intentionally
    not duplicated through the cross-rank JSON collective or global artifact.
    """

    if not isinstance(payload, Mapping):
        raise ContractValidationError(f"{label} objective accounting is malformed")
    compact_fields = (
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
    projection: dict[str, object] = {}
    for objective_id, raw_row in sorted(payload.items()):
        if (
            not isinstance(objective_id, str)
            or not isinstance(raw_row, Mapping)
            or any(field not in raw_row for field in compact_fields)
        ):
            raise ContractValidationError(
                f"{label} objective accounting row is incomplete"
            )
        projection[objective_id] = {
            field: raw_row[field] for field in compact_fields
        }
    return projection


def _recompute_global_objective_accounting(
    payloads: Sequence[object],
    *,
    sample_uids_by_rank: Sequence[Sequence[str]],
) -> tuple[Mapping[str, object], float]:
    try:
        registry = json.loads(
            FROZEN_PRETRAINING_OBJECTIVES_PATH.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(
            "Frozen pretraining-objective registry is unavailable or malformed"
        ) from error
    objective_rows = registry.get("objectives") if isinstance(registry, Mapping) else None
    if not isinstance(objective_rows, list):
        raise ContractValidationError(
            "Frozen pretraining-objective registry lacks objective rows"
        )
    frozen_weights: dict[str, float] = {}
    for row in objective_rows:
        objective_id = row.get("objective_id") if isinstance(row, Mapping) else None
        weight = row.get("default_weight") if isinstance(row, Mapping) else None
        if (
            not isinstance(objective_id, str)
            or not objective_id
            or objective_id in frozen_weights
            or isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(float(weight))
            or float(weight) < 0.0
        ):
            raise ContractValidationError(
                "Frozen pretraining-objective registry has invalid default weights"
            )
        frozen_weights[objective_id] = float(weight)
    if tuple(sorted(frozen_weights)) != tuple(sorted(FOUNDATION_OBJECTIVE_IDS)):
        raise ContractValidationError(
            "Frozen pretraining-objective registry differs from the 14-objective surface"
        )
    expected_row_fields = {
        "objective_id",
        "global_numerator",
        "global_denominator",
        "global_normalized_loss",
        "global_valid_count",
        "globally_active",
        "weighted_loss",
        "local_numerator",
        "local_denominator",
        "local_valid_count",
        "local_disposition",
        "local_consumed_uids",
        "configured_weight",
        "active_disposition",
    }
    allowed_dispositions = {
        "active",
        "no_valid_target",
        "native_unavailable",
        "training_mask_required",
        "input_type_unavailable",
    }
    if (
        not payloads
        or len(sample_uids_by_rank) != len(payloads)
        or any(
        not isinstance(payload, Mapping)
        or tuple(sorted(payload)) != tuple(sorted(FOUNDATION_OBJECTIVE_IDS))
        for payload in payloads
        )
    ):
        raise ContractValidationError(
            "Rank objective accounting does not contain the exact 14-objective surface"
        )

    def finite(value: object, *, label: str) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ContractValidationError(f"{label} is not a finite scalar")
        return float(value)

    def close(
        left: float, right: float, *, scale: float, term_count: int
    ) -> bool:
        # The producer reductions are FP32 and a backend may use a sequential
        # or ring order.  Higham's forward-error bound gamma_(n-1)*sum(|x|)
        # therefore scales with the exact number of reduced rank-local terms.
        # Two additional unit roundoffs cover scalar serialization and one
        # following FP32 arithmetic operation; exact integer counts remain
        # independently required.
        unit_roundoff = 2.0**-24
        operations = max(0, term_count - 1)
        denominator = 1.0 - operations * unit_roundoff
        gamma = (
            operations * unit_roundoff / denominator
            if denominator > 0.0
            else math.inf
        )
        tolerance = max(
            1.0e-7,
            (gamma + 2.0 * unit_roundoff) * max(1.0, scale),
        )
        return math.isclose(left, right, rel_tol=0.0, abs_tol=tolerance)

    projection: dict[str, object] = {}
    total_weighted = 0.0
    configured_weights: dict[str, float] = {}
    for objective_id in FOUNDATION_OBJECTIVE_IDS:
        rows = [payload[objective_id] for payload in payloads]  # type: ignore[index]
        if any(
            not isinstance(row, Mapping)
            or set(row) != expected_row_fields
            or row.get("objective_id") != objective_id
            for row in rows
        ):
            raise ContractValidationError(
                f"Objective {objective_id} rank accounting field shape is not exact"
            )
        local_numerators: list[float] = []
        local_denominators: list[float] = []
        local_valid_counts: list[int] = []
        for rank, row in enumerate(rows):
            numerator = finite(
                row["local_numerator"],
                label=f"Rank {rank} {objective_id} local numerator",
            )
            denominator = finite(
                row["local_denominator"],
                label=f"Rank {rank} {objective_id} local denominator",
            )
            valid_count = row.get("local_valid_count")
            disposition = row.get("local_disposition")
            consumed = row.get("local_consumed_uids")
            if (
                denominator < 0.0
                or isinstance(valid_count, bool)
                or not isinstance(valid_count, int)
                or valid_count < 0
                or disposition not in allowed_dispositions
                or not isinstance(consumed, list)
                or consumed != sorted(set(consumed))
                or any(not isinstance(uid, str) or not uid for uid in consumed)
                or (
                    denominator > 0.0
                    and (valid_count <= 0 or disposition != "active")
                )
                or (
                    denominator == 0.0
                    and (
                        numerator != 0.0
                        or valid_count != 0
                        or disposition == "active"
                    )
                )
            ):
                raise ContractValidationError(
                    f"Rank {rank} {objective_id} local accounting semantics differ"
                )
            if not sample_uids_by_rank[rank] and (
                numerator != 0.0
                or denominator != 0.0
                or valid_count != 0
                or disposition != "input_type_unavailable"
                or consumed != []
            ):
                raise ContractValidationError(
                    f"Rank {rank} empty local objective {objective_id} is not exact"
                )
            local_numerators.append(numerator)
            local_denominators.append(denominator)
            local_valid_counts.append(valid_count)
        global_numerator = math.fsum(local_numerators)
        global_denominator = math.fsum(local_denominators)
        global_valid_count = sum(local_valid_counts)
        first = rows[0]
        for field in _GLOBAL_OBJECTIVE_FIELDS:
            if any(row.get(field) != first.get(field) for row in rows[1:]):
                raise ContractValidationError(
                    f"Objective {objective_id} global {field} lacks rank consensus"
                )
        claimed_numerator = finite(
            first["global_numerator"], label=f"{objective_id} global numerator"
        )
        claimed_denominator = finite(
            first["global_denominator"], label=f"{objective_id} global denominator"
        )
        claimed_normalized = finite(
            first["global_normalized_loss"],
            label=f"{objective_id} global normalized loss",
        )
        configured_weight = finite(
            first["configured_weight"], label=f"{objective_id} configured weight"
        )
        claimed_weighted = finite(
            first["weighted_loss"], label=f"{objective_id} weighted loss"
        )
        claimed_count = first.get("global_valid_count")
        active = global_denominator > 0.0
        expected_normalized = (
            global_numerator / global_denominator if active else 0.0
        )
        expected_weighted = expected_normalized * configured_weight
        if (
            claimed_denominator < 0.0
            or configured_weight < 0.0
            or configured_weight != frozen_weights[objective_id]
            or isinstance(claimed_count, bool)
            or not isinstance(claimed_count, int)
            or claimed_count != global_valid_count
            or first.get("globally_active") is not active
            or first.get("active_disposition")
            != ("globally_active" if active else "globally_inactive")
            or (active and global_valid_count <= 0)
            or (
                not active
                and (
                    global_valid_count != 0
                    or global_numerator != 0.0
                    or claimed_numerator != 0.0
                )
            )
            or not close(
                claimed_numerator,
                global_numerator,
                scale=math.fsum(abs(value) for value in local_numerators),
                term_count=len(local_numerators),
            )
            or not close(
                claimed_denominator,
                global_denominator,
                scale=math.fsum(abs(value) for value in local_denominators),
                term_count=len(local_denominators),
            )
            or not close(
                claimed_normalized,
                expected_normalized,
                scale=max(abs(expected_normalized), abs(claimed_normalized)),
                term_count=len(rows) + 1,
            )
            or not close(
                claimed_weighted,
                expected_weighted,
                scale=max(abs(expected_normalized), abs(configured_weight)),
                term_count=2,
            )
        ):
            raise ContractValidationError(
                f"Objective {objective_id} global accounting is not rank-derived"
            )
        configured_weights[objective_id] = configured_weight
        total_weighted += claimed_weighted
        projection[objective_id] = {
            field: _canonical_global_objective_value(field, first[field])
            for field in _GLOBAL_OBJECTIVE_FIELDS
        }
    if len(configured_weights) != 14:
        raise ContractValidationError("Objective configured-weight surface is incomplete")
    return projection, total_weighted


def _validate_target_inference_separation(
    row: Mapping[str, Any], *, rank: int
) -> None:
    evidence = row.get("target_inference_separation")
    supervision = row.get("supervision_identity")
    sample_uids = row.get("sample_uids")
    root_type = row.get("root_type")
    model_input_exposure = row.get("input_exposure")
    loss_side_exposure = row.get("loss_side_supervision_exposure")
    local_rank_empty = bool(row.get("local_rank_empty", not sample_uids))
    if local_rank_empty:
        expected_empty_fields = {
            "model_input_interface_version",
            "root_type",
            "sample_uids",
            "target_free_projection_applied_inside_frozen_model",
            "supervision_sidecar_is_separate_from_model_input",
            "ground_truth_identity_used_as_inference_or_association_input",
            "future_target_rows_entering_m2a",
            "policy",
        }
        if (
            sample_uids != []
            or not isinstance(evidence, Mapping)
            or set(evidence) != expected_empty_fields
            or evidence.get("model_input_interface_version") != "1.0.2"
            or evidence.get("root_type") != root_type
            or evidence.get("sample_uids") != []
            or evidence.get(
                "target_free_projection_applied_inside_frozen_model"
            )
            != "not_applicable_explicit_empty_owner_rank"
            or evidence.get("supervision_sidecar_is_separate_from_model_input")
            is not True
            or evidence.get(
                "ground_truth_identity_used_as_inference_or_association_input"
            )
            is not False
            or evidence.get("future_target_rows_entering_m2a") != 0
            or evidence.get("policy")
            != "explicit_empty_owner_rank_no_local_model_input_v1"
            or not isinstance(supervision, Mapping)
            or set(supervision)
            != {"root_type", "samples", "identity_digest", "local_rank_empty"}
            or supervision.get("root_type") != root_type
            or supervision.get("samples") != []
            or supervision.get("identity_digest")
            != _canonical_compact_sha256([])
            or supervision.get("local_rank_empty") is not True
        ):
            raise ContractValidationError(
                f"Rank {rank} explicit empty target boundary is invalid"
            )
        return
    expected_supervision_fields = {"root_type", "samples", "identity_digest"}
    supervision_samples = (
        supervision.get("samples") if isinstance(supervision, Mapping) else None
    )
    if (
        not isinstance(supervision, Mapping)
        or set(supervision) != expected_supervision_fields
        or not isinstance(supervision_samples, list)
        or supervision.get("identity_digest")
        != _canonical_compact_sha256(supervision_samples)
    ):
        raise ContractValidationError(
            f"Rank {rank} supervision identity envelope/digest is invalid"
        )
    observed_supervision_uids: list[str] = []
    for sample in supervision_samples:
        if not isinstance(sample, Mapping) or set(sample) != {
            "sample_uid",
            "objectives",
        }:
            raise ContractValidationError(
                f"Rank {rank} supervision sample identity is not exact"
            )
        sample_uid = sample.get("sample_uid")
        objectives = sample.get("objectives")
        if (
            not isinstance(sample_uid, str)
            or not sample_uid
            or not isinstance(objectives, Mapping)
            or set(objectives) != set(FOUNDATION_OBJECTIVE_IDS)
        ):
            raise ContractValidationError(
                f"Rank {rank} supervision objective identity is not exact"
            )
        observed_supervision_uids.append(sample_uid)
        for objective_id in FOUNDATION_OBJECTIVE_IDS:
            codes = objectives[objective_id]
            if (
                not isinstance(codes, Mapping)
                or set(codes)
                != {"native_availability_code", "training_mask_code"}
                or isinstance(codes.get("native_availability_code"), bool)
                or not isinstance(codes.get("native_availability_code"), int)
                or int(codes["native_availability_code"]) not in range(1, 8)
                or isinstance(codes.get("training_mask_code"), bool)
                or not isinstance(codes.get("training_mask_code"), int)
                or int(codes["training_mask_code"]) not in {0, 1}
            ):
                raise ContractValidationError(
                    f"Rank {rank} supervision codes for {objective_id} are invalid"
                )
    if observed_supervision_uids != sample_uids or len(set(sample_uids)) != len(
        sample_uids
    ):
        raise ContractValidationError(
            f"Rank {rank} supervision sample order/identity differs"
        )
    if (
        not isinstance(evidence, Mapping)
        or not isinstance(supervision, Mapping)
        or not isinstance(sample_uids, list)
        or evidence.get("sample_uids") != sample_uids
        or evidence.get("root_type") != root_type
        or supervision.get("root_type") != root_type
        or [
            item.get("sample_uid") if isinstance(item, Mapping) else None
            for item in supervision.get("samples", [])
        ]
        != sample_uids
        or evidence.get("model_input_interface_version") != "1.0.2"
        or evidence.get("target_free_projection_applied_inside_frozen_model")
        is not True
        or evidence.get("supervision_sidecar_is_separate_from_model_input")
        is not True
        or evidence.get(
            "ground_truth_identity_used_as_inference_or_association_input"
        )
        is not False
        or evidence.get("future_target_rows_entering_m2a") != 0
    ):
        raise ContractValidationError(
            f"Rank {rank} target/inference separation evidence is not pass-valid"
        )
    if root_type == "cooperative_physical":
        expected_fields = {
            "model_input_interface_version",
            "root_type",
            "sample_uids",
            "target_free_projection_applied_inside_frozen_model",
            "full_batch_target_object_row_count",
            "projected_inference_object_row_count",
            "projected_observed_ontology_mapping_count",
            "loss_side_detection_target_count",
            "supervision_sidecar_is_separate_from_model_input",
            "ground_truth_identity_used_as_inference_or_association_input",
            "future_target_rows_entering_m2a",
            "policy",
        }
        if (
            set(evidence) != expected_fields
            or evidence.get("projected_inference_object_row_count") != 0
            or evidence.get("projected_observed_ontology_mapping_count") != 0
            or evidence.get("policy")
            != "model_input_v1_0_2_target_free_projection_v1"
            or any(
                isinstance(evidence.get(field), bool)
                or not isinstance(evidence.get(field), int)
                or int(evidence[field]) < 0
                for field in (
                    "full_batch_target_object_row_count",
                    "loss_side_detection_target_count",
                )
            )
            or not isinstance(model_input_exposure, Mapping)
            or not isinstance(loss_side_exposure, Mapping)
            or evidence.get("full_batch_target_object_row_count")
            != loss_side_exposure.get("full_annotated_batch_object_count")
            or evidence.get("loss_side_detection_target_count")
            != loss_side_exposure.get("detection_target_count")
            or model_input_exposure.get("canonical_input_object_count") != 0
            or model_input_exposure.get("canonical_input_track_count") != 0
        ):
            raise ContractValidationError(
                f"Rank {rank} physical target-free projection is invalid"
            )
    elif root_type == "trajectory_native":
        expected_fields = {
            "model_input_interface_version",
            "root_type",
            "sample_uids",
            "target_free_projection_applied_inside_frozen_model",
            "history_only_factory_marker_version",
            "selected_history_timestamp_count",
            "excluded_future_timestamp_count",
            "future_target_rows_entering_m2a",
            "loss_side_forecast_target_count",
            "supervision_sidecar_is_separate_from_model_input",
            "ground_truth_identity_used_as_inference_or_association_input",
            "policy",
        }
        if (
            set(evidence) != expected_fields
            or not isinstance(evidence.get("history_only_factory_marker_version"), str)
            or not evidence.get("history_only_factory_marker_version")
            or evidence.get("policy")
            != "history_only_trajectory_capability_boundary_v1"
            or any(
                isinstance(evidence.get(field), bool)
                or not isinstance(evidence.get(field), int)
                or int(evidence[field]) < 0
                for field in (
                    "selected_history_timestamp_count",
                    "excluded_future_timestamp_count",
                    "loss_side_forecast_target_count",
                )
            )
            or not isinstance(model_input_exposure, Mapping)
            or not isinstance(loss_side_exposure, Mapping)
            or evidence.get("loss_side_forecast_target_count")
            != loss_side_exposure.get("forecast_target_count")
            or model_input_exposure.get("canonical_input_object_count") != 0
        ):
            raise ContractValidationError(
                f"Rank {rank} trajectory history-only projection is invalid"
            )
    else:
        raise ContractValidationError(
            f"Rank {rank} target/inference root type is unsupported"
        )


def _validate_world_ledger_capacity_and_archive(
    row: Mapping[str, Any], *, rank: int
) -> None:
    evidence = row.get("world_ledger_capacity_and_archive")
    keys = row.get("persistence_stream_keys")
    model_input = row.get("input_exposure")
    top_fields = {
        "sequences",
        "sequence_count",
        "maximum_nonterminated_slot_count",
        "minimum_headroom_to_capacity",
        "approaching_sequence_count",
        "total_retired_archive_entities",
        "total_slot_reuse_count",
        "maximum_slot_generation",
        "capacity_gate",
    }
    sequence_fields = {
        "dataset_id",
        "split",
        "sequence_uid",
        "step_index",
        "world_slot_capacity",
        "approach_fraction",
        "approach_threshold_slots",
        "valid_slot_count",
        "nonterminated_slot_count",
        "headroom_to_capacity",
        "headroom_to_approach_threshold",
        "approaches_capacity",
        "valid_hypothesis_count",
        "terminated_hypothesis_count",
        "retired_generation_count",
        "retired_archive_entity_count",
        "slot_reuse_count",
        "maximum_slot_generation",
        "support_evidence_lineage_count",
        "support_association_edge_count",
        "support_update_event_count",
        "consumed_evidence_uid_count",
        "generation_safe_archive_identity_unique",
    }
    if (
        not isinstance(evidence, Mapping)
        or set(evidence) != top_fields
        or not isinstance(keys, list)
        or not isinstance(model_input, Mapping)
        or evidence.get("capacity_gate") != "pass"
    ):
        raise ContractValidationError(
            f"Rank {rank} World Ledger capacity/archive evidence is not exact"
        )
    sequences = evidence.get("sequences")
    if not isinstance(sequences, list) or len(sequences) != len(keys):
        raise ContractValidationError(
            f"Rank {rank} World Ledger sequence evidence cardinality differs"
        )
    expected_native = sorted(
        (
            PersistenceStreamKey.from_payload(key).dataset_id,
            PersistenceStreamKey.from_payload(key).split,
            PersistenceStreamKey.from_payload(key).native_sequence_uid,
        )
        for key in keys
    )
    observed_native: list[tuple[str, str, str]] = []
    for sequence in sequences:
        integer_fields = sequence_fields - {
            "dataset_id",
            "split",
            "sequence_uid",
            "approach_fraction",
            "approaches_capacity",
            "generation_safe_archive_identity_unique",
        } if isinstance(sequence, Mapping) else set()
        if (
            not isinstance(sequence, Mapping)
            or set(sequence) != sequence_fields
            or any(
                isinstance(sequence.get(field), bool)
                or not isinstance(sequence.get(field), int)
                or int(sequence[field]) < 0
                for field in integer_fields
            )
            or sequence.get("world_slot_capacity") != 512
            or sequence.get("approach_fraction") != 0.8
            or sequence.get("approach_threshold_slots") != 410
            or int(sequence["valid_slot_count"]) > 512
            or int(sequence["nonterminated_slot_count"])
            > int(sequence["valid_slot_count"])
            or int(sequence["valid_hypothesis_count"])
            < int(sequence["nonterminated_slot_count"])
            or sequence.get("headroom_to_capacity")
            != 512 - int(sequence["nonterminated_slot_count"])
            or sequence.get("headroom_to_approach_threshold")
            != 410 - int(sequence["nonterminated_slot_count"])
            or sequence.get("approaches_capacity") is not False
            or int(sequence["nonterminated_slot_count"]) >= 410
            or sequence.get("retired_generation_count")
            != sequence.get("retired_archive_entity_count")
            or (
                int(sequence["slot_reuse_count"]) > 0
                and int(sequence["maximum_slot_generation"]) <= 0
            )
            or sequence.get("generation_safe_archive_identity_unique") is not True
            or not all(
                isinstance(sequence.get(field), str) and sequence.get(field)
                for field in ("dataset_id", "split", "sequence_uid")
            )
        ):
            raise ContractValidationError(
                f"Rank {rank} World Ledger capacity/archive sequence differs"
            )
        observed_native.append(
            (
                str(sequence["dataset_id"]),
                str(sequence["split"]),
                str(sequence["sequence_uid"]),
            )
        )
    if sorted(observed_native) != expected_native:
        raise ContractValidationError(
            f"Rank {rank} World Ledger native sequence provenance differs"
        )
    integer_top_fields = top_fields - {"sequences", "capacity_gate"}
    if any(
        isinstance(evidence.get(field), bool)
        or not isinstance(evidence.get(field), int)
        or int(evidence[field]) < 0
        for field in integer_top_fields
    ):
        raise ContractValidationError(
            f"Rank {rank} World Ledger aggregate counts are invalid"
        )
    expected_aggregates = {
        "sequence_count": len(sequences),
        "maximum_nonterminated_slot_count": max(
            (int(item["nonterminated_slot_count"]) for item in sequences),
            default=0,
        ),
        "minimum_headroom_to_capacity": min(
            (int(item["headroom_to_capacity"]) for item in sequences),
            default=512,
        ),
        "approaching_sequence_count": 0,
        "total_retired_archive_entities": sum(
            int(item["retired_archive_entity_count"]) for item in sequences
        ),
        "total_slot_reuse_count": sum(
            int(item["slot_reuse_count"]) for item in sequences
        ),
        "maximum_slot_generation": max(
            (int(item["maximum_slot_generation"]) for item in sequences),
            default=0,
        ),
    }
    if any(evidence.get(field) != value for field, value in expected_aggregates.items()):
        raise ContractValidationError(
            f"Rank {rank} World Ledger aggregate capacity/archive counts differ"
        )
    if model_input.get("world_ledger_consumed_evidence_uid_count") != sum(
        int(item["consumed_evidence_uid_count"]) for item in sequences
    ):
        raise ContractValidationError(
            f"Rank {rank} World Ledger consumed-evidence exposure differs"
        )


def _validate_acos_fallback(row: Mapping[str, Any], *, rank: int) -> None:
    value = row.get("acos_fallback")
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"Rank {rank} acos evidence is absent")
    status = value.get("status")
    common_fields = {
        "status",
        "call_count",
        "measured_synchronized_seconds",
        "callers",
        "excluded_from_scaling_throughput",
        "instrumentation_changes_math",
    }
    if status in {
        "not_applicable_explicit_empty_owner_rank",
        "not_repeated_bounded_first_locally_active_step_only",
    }:
        if (
            set(value) != common_fields
            or value.get("call_count") is not None
            or value.get("measured_synchronized_seconds") is not None
            or value.get("callers") != {}
            or value.get("excluded_from_scaling_throughput") is not True
            or value.get("instrumentation_changes_math") is not False
            or (
                status == "not_applicable_explicit_empty_owner_rank"
                and row.get("local_rank_empty") is not True
            )
            or (
                status == "not_repeated_bounded_first_locally_active_step_only"
                and row.get("local_rank_empty") is not False
            )
        ):
            raise ContractValidationError(
                f"Rank {rank} unmeasured acos disposition differs"
            )
        return
    measured_fields = common_fields | {
        "diagnostic_total_seconds",
        "ran_outside_ddp_and_optimizer_step",
        "model_buffers_and_rng_restored_exactly",
        "monitored_acos_seconds_over_actual_forward_seconds",
        "monitored_acos_seconds_over_primary_training_step_seconds",
        "fraction_interpretation",
    }
    timing = row.get("timing_seconds")
    callers = value.get("callers")
    calls = value.get("call_count")
    measured = value.get("measured_synchronized_seconds")
    total = value.get("diagnostic_total_seconds")
    if (
        status != "measured_bounded_first_executed_step"
        or set(value) != measured_fields
        or row.get("local_rank_empty") is not False
        or isinstance(calls, bool)
        or not isinstance(calls, int)
        or calls < 0
        or not isinstance(callers, Mapping)
        or any(
            not isinstance(name, str)
            or not name
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count <= 0
            for name, count in callers.items()
        )
        or sum(int(count) for count in callers.values()) != calls
        or not isinstance(timing, Mapping)
        or value.get("instrumentation_changes_math") is not False
        or value.get("excluded_from_scaling_throughput") is not True
        or value.get("ran_outside_ddp_and_optimizer_step") is not True
        or value.get("model_buffers_and_rng_restored_exactly") is not True
        or value.get("fraction_interpretation")
        != (
            "instrumentation_synchronized_post_step_eval_upper_bound; "
            "not an exact hot_path fraction"
        )
    ):
        raise ContractValidationError(f"Rank {rank} measured acos evidence differs")
    measured_number = _nonnegative_finite_number(
        measured, label=f"Rank {rank} measured acos seconds"
    )
    total_number = _nonnegative_finite_number(
        total, label=f"Rank {rank} acos diagnostic total seconds"
    )
    forward = _positive_finite_number(
        timing.get("forward_including_global_objective_collectives"),
        label=f"Rank {rank} forward seconds",
    )
    primary = _positive_finite_number(
        timing.get(_PRIMARY_STEP_SECONDS_FIELD),
        label=f"Rank {rank} primary step seconds",
    )
    forward_ratio = _nonnegative_finite_number(
        value.get("monitored_acos_seconds_over_actual_forward_seconds"),
        label=f"Rank {rank} acos/forward ratio",
    )
    primary_ratio = _nonnegative_finite_number(
        value.get("monitored_acos_seconds_over_primary_training_step_seconds"),
        label=f"Rank {rank} acos/primary ratio",
    )
    if (
        total_number < measured_number
        or not math.isclose(
            forward_ratio,
            measured_number / max(forward, 1.0e-12),
            rel_tol=1.0e-12,
            abs_tol=1.0e-12,
        )
        or not math.isclose(
            primary_ratio,
            measured_number / max(primary, 1.0e-12),
            rel_tol=1.0e-12,
            abs_tol=1.0e-12,
        )
    ):
        raise ContractValidationError(
            f"Rank {rank} acos timing ratios are not derived"
        )


def _validate_step_persistence_occurrences(
    row: Mapping[str, Any],
    *,
    rank: int,
    component_binding: Mapping[str, object],
    cursor_by_stream: dict[str, int],
    expected_root_type: str,
    world_size: int,
) -> None:
    sample_uids = row.get("sample_uids")
    native_uids = row.get("native_sequence_uids")
    raw_keys = row.get("persistence_stream_keys")
    boundaries = row.get("sequence_state_boundaries")
    if not all(
        isinstance(value, list)
        for value in (sample_uids, native_uids, raw_keys, boundaries)
    ) or not (
        len(sample_uids) == len(native_uids) == len(raw_keys) == len(boundaries)
    ):
        raise ContractValidationError(
            f"Rank {rank} persistence occurrence lists are not cardinality-aligned"
        )
    if not sample_uids:
        if any((native_uids, raw_keys, boundaries)):
            raise ContractValidationError(
                f"Rank {rank} empty occurrence carries persistence evidence"
            )
        return
    if row.get("root_type") != expected_root_type:
        raise ContractValidationError(
            f"Rank {rank} step root differs from its frozen component binding"
        )
    expected_boundary_fields = {
        "native_sequence_identity",
        "persistence_stream_key",
        "sample_uid",
        "chronological_index",
        "action",
        "previous_chronological_index",
        "prior_present",
        "prior_persistence_stream_key",
        "prior_current_stream_match",
        "implicit_profile_switch_reset",
    }
    for sample_uid, native_uid, raw_key, boundary in zip(
        sample_uids, native_uids, raw_keys, boundaries, strict=True
    ):
        key = PersistenceStreamKey.from_payload(raw_key)
        if (
            not isinstance(sample_uid, str)
            or not sample_uid
            or not isinstance(native_uid, str)
            or not native_uid
            or key.native_sequence_uid != native_uid
            or key.training_component_id != row.get("component_id")
            or key.dataset_id != component_binding.get("dataset_id")
            or key.product_id != component_binding.get("product_id")
            or key.split != component_binding.get("split")
            or key.observation_profile_id
            != component_binding.get("observation_profile_id")
            or not isinstance(boundary, Mapping)
            or set(boundary) != expected_boundary_fields
            or boundary.get("sample_uid") != sample_uid
            or boundary.get("native_sequence_identity")
            != key.native_sequence_key.canonical_payload()
            or boundary.get("persistence_stream_key") != key.canonical_payload()
            or boundary.get("implicit_profile_switch_reset") is not False
        ):
            raise ContractValidationError(
                f"Rank {rank} persistence occurrence identity is contradictory"
            )
        if stable_owner_rank(
            key, world_size=world_size, owner_seed=PERSISTENCE_OWNER_SEED
        ) != rank:
            raise ContractValidationError(
                f"Rank {rank} persistence stream owner rank differs"
            )
        chronological_index = boundary.get("chronological_index")
        if (
            isinstance(chronological_index, bool)
            or not isinstance(chronological_index, int)
            or chronological_index < 0
        ):
            raise ContractValidationError(
                f"Rank {rank} persistence chronology is malformed"
            )
        stream_json = key.canonical_json()
        previous = cursor_by_stream.get(stream_json)
        action = boundary.get("action")
        if action == "reset":
            valid = (
                previous is None
                and boundary.get("previous_chronological_index") is None
                and boundary.get("prior_present") is False
                and boundary.get("prior_persistence_stream_key") is None
                and boundary.get("prior_current_stream_match") is False
            )
        elif action == "continue":
            valid = (
                previous is not None
                and chronological_index > previous
                and boundary.get("previous_chronological_index") == previous
                and boundary.get("prior_present") is True
                and boundary.get("prior_persistence_stream_key")
                == key.canonical_payload()
                and boundary.get("prior_current_stream_match") is True
            )
        else:
            valid = False
        if not valid:
            raise ContractValidationError(
                f"Rank {rank} persistence RESET/CONTINUE transition is invalid"
            )
        cursor_by_stream[stream_json] = chronological_index


def _frozen_component_bindings() -> dict[str, Mapping[str, object]]:
    """Load the lightweight frozen M2D mixture without importing the runner."""

    try:
        payload = json.loads(FROZEN_MIXTURE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractValidationError("Cannot read the frozen M2D mixture") from error
    rows = payload.get("components")
    if not isinstance(rows, list) or len(rows) != 17:
        raise ContractValidationError("Frozen M2D mixture component set is incomplete")
    result: dict[str, Mapping[str, object]] = {}
    for row in rows:
        sequence = row.get("sequence_requirements") if isinstance(row, Mapping) else None
        root_type = row.get("root_type") if isinstance(row, Mapping) else None
        component_id = row.get("component_id") if isinstance(row, Mapping) else None
        if (
            not isinstance(component_id, str)
            or not component_id
            or component_id in result
            or root_type not in {"CooperativeScene", "TrajectoryScene"}
            or not isinstance(sequence, Mapping)
            or not isinstance(sequence.get("sequence_capable"), bool)
        ):
            raise ContractValidationError("Frozen M2D mixture binding is malformed")
        result[component_id] = {
            "dataset_id": row.get("dataset_id"),
            "product_id": row.get("product"),
            "split": "train",
            "observation_profile_id": row.get("profile"),
            "sequence_capable": sequence["sequence_capable"],
            "root_type": (
                "cooperative_physical"
                if root_type == "CooperativeScene"
                else "trajectory_native"
            ),
        }
    return result


def _initial_sampler_stream_cursors(
    value: object, *, rank: int, resume_phase: str | None
) -> dict[str, int]:
    expected_fields = {
        "next_global_step",
        "component_occurrences",
        "mixture_state",
        "persistence_stream_policy_id",
        "cursor_policy_id",
        "checkpoint_policy_id",
        "stream_cursors",
        "world_ledger_snapshot_stream_order",
        "world_ledger_snapshot_stream_binding_scheme",
        "world_ledger_snapshot_stream_bindings",
    }
    if not isinstance(value, Mapping) or set(value) != expected_fields:
        raise ContractValidationError(
            f"Rank {rank} initial sampler state is not exact"
        )
    next_step = value.get("next_global_step")
    raw_cursors = value.get("stream_cursors")
    order = value.get("world_ledger_snapshot_stream_order")
    bindings = value.get("world_ledger_snapshot_stream_bindings")
    if (
        isinstance(next_step, bool)
        or not isinstance(next_step, int)
        or next_step < 0
        or not isinstance(value.get("component_occurrences"), Mapping)
        or not isinstance(value.get("mixture_state"), Mapping)
        or value.get("persistence_stream_policy_id")
        != PERSISTENCE_STREAM_POLICY_ID
        or value.get("cursor_policy_id") != PERSISTENCE_STREAM_CURSOR_POLICY_ID
        or value.get("checkpoint_policy_id")
        != PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID
        or value.get("world_ledger_snapshot_stream_binding_scheme")
        != PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME
        or not isinstance(raw_cursors, list)
        or not isinstance(order, list)
        or not isinstance(bindings, list)
        or len(raw_cursors) != len(order)
        or len(raw_cursors) != len(bindings)
    ):
        raise ContractValidationError(
            f"Rank {rank} initial sampler persistence state is malformed"
        )
    _validate_mixture_state(value["mixture_state"], expected_global_step=next_step)
    cursors: dict[str, int] = {}
    parsed_keys: list[PersistenceStreamKey] = []
    for raw_cursor, raw_binding in zip(raw_cursors, bindings, strict=True):
        cursor = PersistenceStreamCursor.from_payload(raw_cursor)
        key = cursor.persistence_stream_key
        if (
            cursor.last_chronological_index is None
            or not isinstance(raw_binding, Mapping)
            or set(raw_binding) != {
                "persistence_stream_key",
                "canonical_singular_snapshot_sha256",
                "canonical_singular_snapshot_size_bytes",
            }
            or raw_binding.get("persistence_stream_key") != key.canonical_payload()
            or not isinstance(raw_binding.get("canonical_singular_snapshot_sha256"), str)
            or not _SHA256_RE.fullmatch(
                str(raw_binding["canonical_singular_snapshot_sha256"])
            )
            or isinstance(raw_binding.get("canonical_singular_snapshot_size_bytes"), bool)
            or not isinstance(raw_binding.get("canonical_singular_snapshot_size_bytes"), int)
            or int(raw_binding["canonical_singular_snapshot_size_bytes"]) <= 0
        ):
            raise ContractValidationError(
                f"Rank {rank} initial sampler snapshot/cursor binding differs"
            )
        identity = key.canonical_json()
        if identity in cursors:
            raise ContractValidationError(
                f"Rank {rank} initial persistence cursor is duplicated"
            )
        cursors[identity] = cursor.last_chronological_index
        parsed_keys.append(key)
    if (
        parsed_keys != sorted(parsed_keys)
        or order != [key.canonical_json() for key in parsed_keys]
        or (resume_phase != "load_half" and (next_step != 0 or cursors))
        or (resume_phase == "load_half" and (next_step <= 0 or not cursors))
    ):
        raise ContractValidationError(
            f"Rank {rank} initial sampler chronology is invalid for its phase"
        )
    return cursors


def _frozen_mixture_contract() -> Mapping[str, object]:
    try:
        mixture = json.loads(FROZEN_MIXTURE_PATH.read_text(encoding="utf-8"))
        training = json.loads(
            FROZEN_DISTRIBUTED_TRAINING_PATH.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(
            "Frozen mixture/distributed-training configuration is unavailable"
        ) from error
    scheduler = mixture.get("scheduler") if isinstance(mixture, Mapping) else None
    components = mixture.get("components") if isinstance(mixture, Mapping) else None
    sampling = training.get("sampling") if isinstance(training, Mapping) else None
    if (
        not isinstance(scheduler, Mapping)
        or not isinstance(components, list)
        or not isinstance(sampling, Mapping)
        or sampling.get("owner_seed") != PERSISTENCE_OWNER_SEED
        or sampling.get("order_seed") != PERSISTENCE_ORDER_SEED
        or sampling.get("mixture_seed") != MIXTURE_SEED
    ):
        raise ContractValidationError(
            "Frozen mixture/distributed-training sampling policy differs"
        )
    component_ids = [
        row.get("component_id") if isinstance(row, Mapping) else None
        for row in components
    ]
    if (
        not component_ids
        or any(not isinstance(value, str) or not value for value in component_ids)
        or len(component_ids) != len(set(component_ids))
        or not isinstance(mixture.get("mixture_version"), str)
        or not isinstance(scheduler.get("default_policy_id"), str)
    ):
        raise ContractValidationError("Frozen mixture component surface is malformed")
    return {
        "mixture_version": mixture["mixture_version"],
        "policy_id": scheduler["default_policy_id"],
        "deterministic_seed": MIXTURE_SEED,
        "temperature": 2.0,
        "component_ids": component_ids,
    }


def _validate_mixture_state(value: object, *, expected_global_step: int) -> None:
    frozen = _frozen_mixture_contract()
    expected = {
        **frozen,
        "global_step": expected_global_step,
    }
    if not isinstance(value, Mapping) or dict(value) != expected:
        raise ContractValidationError(
            "Persistence sampler mixture state differs from the frozen scheduler"
        )


def _validate_final_ownership_state(
    payload: Mapping[str, Any],
    *,
    rank: int,
    world_size: int,
    final_keys: Sequence[PersistenceStreamKey],
) -> None:
    ownership = payload.get("final_ownership_state")
    fields = {
        "persistence_stream_policy_id",
        "ownership_policy_id",
        "owner_seed",
        "order_seed",
        "world_size",
        "catalog_digests",
        "stream_owners",
        "stream_owner_assignment_digest",
    }
    if not isinstance(ownership, Mapping) or set(ownership) != fields:
        raise ContractValidationError(
            f"Rank {rank} final ownership state field shape is not exact"
        )
    catalogs = ownership.get("catalog_digests")
    rows = ownership.get("stream_owners")
    frozen_bindings = _frozen_component_bindings()
    if (
        ownership.get("persistence_stream_policy_id")
        != PERSISTENCE_STREAM_POLICY_ID
        or ownership.get("ownership_policy_id") != SEQUENCE_OWNERSHIP_POLICY_ID
        or ownership.get("owner_seed") != PERSISTENCE_OWNER_SEED
        or ownership.get("order_seed") != PERSISTENCE_ORDER_SEED
        or ownership.get("world_size") != world_size
        or not isinstance(catalogs, Mapping)
        or not catalogs
        or any(
            component not in frozen_bindings
            or not isinstance(digest, str)
            or not _SHA256_RE.fullmatch(digest)
            for component, digest in catalogs.items()
        )
        or not isinstance(rows, list)
    ):
        raise ContractValidationError(
            f"Rank {rank} final ownership policy/catalog evidence differs"
        )
    parsed_keys: list[PersistenceStreamKey] = []
    owner_by_key: dict[str, int] = {}
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != {
            "persistence_stream_key",
            "owner_rank",
        }:
            raise ContractValidationError(
                f"Rank {rank} stream-owner row is not exact"
            )
        key = PersistenceStreamKey.from_payload(row["persistence_stream_key"])
        owner = row.get("owner_rank")
        identity = key.canonical_json()
        if (
            key.training_component_id not in catalogs
            or isinstance(owner, bool)
            or not isinstance(owner, int)
            or not 0 <= owner < world_size
            or owner
            != stable_owner_rank(
                key,
                world_size=world_size,
                owner_seed=PERSISTENCE_OWNER_SEED,
            )
            or identity in owner_by_key
        ):
            raise ContractValidationError(
                f"Rank {rank} stream-owner assignment differs"
            )
        parsed_keys.append(key)
        owner_by_key[identity] = owner
    if (
        parsed_keys != sorted(parsed_keys)
        or len(parsed_keys) != len(set(parsed_keys))
        or ownership.get("stream_owner_assignment_digest")
        != persistence_stream_owner_assignment_digest(rows)
    ):
        raise ContractValidationError(
            f"Rank {rank} stream-owner order/digest differs"
        )
    for key in final_keys:
        if owner_by_key.get(key.canonical_json()) != rank:
            raise ContractValidationError(
                f"Rank {rank} final stream is absent from its ownership partition"
            )
    persistence = payload.get("persistence_stream_evidence")
    if (
        not isinstance(persistence, Mapping)
        or persistence.get("ownership_state_sha256")
        != _canonical_compact_sha256(ownership)
    ):
        raise ContractValidationError(
            f"Rank {rank} ownership state digest differs from persistence evidence"
        )


def _validate_final_persistence_stream_state(
    payload: Mapping[str, Any],
    steps: Sequence[Mapping[str, Any]],
    *,
    rank: int,
    world_size: int,
    derived_last_chronology: Mapping[str, int],
) -> None:
    initial = payload.get("initial_sampler_state")
    final = payload.get("final_sampler_state")
    cache_rows = payload.get("final_sequence_state_cache")
    sampler_fields = {
        "next_global_step",
        "component_occurrences",
        "mixture_state",
        "persistence_stream_policy_id",
        "cursor_policy_id",
        "checkpoint_policy_id",
        "stream_cursors",
        "world_ledger_snapshot_stream_order",
        "world_ledger_snapshot_stream_binding_scheme",
        "world_ledger_snapshot_stream_bindings",
    }
    if (
        not isinstance(initial, Mapping)
        or set(initial) != sampler_fields
        or not isinstance(final, Mapping)
        or set(final) != sampler_fields
        or not isinstance(cache_rows, list)
    ):
        raise ContractValidationError(
            f"Rank {rank} final persistence sampler/cache shape is not exact"
        )

    initial_cursor_by_key: dict[str, int] = {}
    for raw in initial["stream_cursors"]:
        cursor = PersistenceStreamCursor.from_payload(raw)
        initial_cursor_by_key[cursor.persistence_stream_key.canonical_json()] = (
            cursor.current_cursor
        )
    occurrence_counts: Counter[str] = Counter()
    key_by_json: dict[str, PersistenceStreamKey] = {}
    component_occurrences: Counter[str] = Counter()
    for step in steps:
        component_occurrences[str(step["component_id"])] += 1
        for raw in step["persistence_stream_keys"]:
            key = PersistenceStreamKey.from_payload(raw)
            identity = key.canonical_json()
            occurrence_counts[identity] += 1
            key_by_json[identity] = key
    for raw in initial["stream_cursors"]:
        key = PersistenceStreamCursor.from_payload(raw).persistence_stream_key
        key_by_json[key.canonical_json()] = key
    expected_keys = sorted(key_by_json)
    if set(derived_last_chronology) != set(expected_keys):
        raise ContractValidationError(
            f"Rank {rank} derived persistence cursor set differs from executed streams"
        )
    raw_final_cursors = final.get("stream_cursors")
    raw_order = final.get("world_ledger_snapshot_stream_order")
    raw_bindings = final.get("world_ledger_snapshot_stream_bindings")
    if (
        not isinstance(raw_final_cursors, list)
        or not isinstance(raw_order, list)
        or not isinstance(raw_bindings, list)
        or len(raw_final_cursors) != len(expected_keys)
        or len(raw_bindings) != len(expected_keys)
        or raw_order != expected_keys
        or final.get("persistence_stream_policy_id") != PERSISTENCE_STREAM_POLICY_ID
        or final.get("cursor_policy_id") != PERSISTENCE_STREAM_CURSOR_POLICY_ID
        or final.get("checkpoint_policy_id")
        != PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID
        or final.get("world_ledger_snapshot_stream_binding_scheme")
        != PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME
        or not isinstance(final.get("component_occurrences"), Mapping)
        or not isinstance(final.get("mixture_state"), Mapping)
    ):
        raise ContractValidationError(
            f"Rank {rank} final persistence sampler policy/order differs"
        )
    expected_components = Counter(initial.get("component_occurrences", {}))
    expected_components.update(component_occurrences)
    if dict(final["component_occurrences"]) != dict(expected_components):
        raise ContractValidationError(
            f"Rank {rank} final component occurrence cursors differ"
        )
    expected_next_step = max(int(step["global_step"]) for step in steps) + 1
    if final.get("next_global_step") != expected_next_step:
        raise ContractValidationError(
            f"Rank {rank} final sampler next step differs from execution"
        )
    _validate_mixture_state(
        final["mixture_state"], expected_global_step=expected_next_step
    )

    final_cursor_by_key: dict[str, PersistenceStreamCursor] = {}
    for raw in raw_final_cursors:
        cursor = PersistenceStreamCursor.from_payload(raw)
        identity = cursor.persistence_stream_key.canonical_json()
        if identity in final_cursor_by_key:
            raise ContractValidationError(
                f"Rank {rank} final persistence cursor repeats"
            )
        final_cursor_by_key[identity] = cursor
    if list(final_cursor_by_key) != expected_keys:
        raise ContractValidationError(
            f"Rank {rank} final persistence cursors are not sorted/exact"
        )
    for identity in expected_keys:
        cursor = final_cursor_by_key[identity]
        if (
            cursor.current_cursor
            != initial_cursor_by_key.get(identity, 0) + occurrence_counts[identity]
            or cursor.last_chronological_index
            != derived_last_chronology[identity]
            or stable_owner_rank(
                cursor.persistence_stream_key,
                world_size=world_size,
                owner_seed=PERSISTENCE_OWNER_SEED,
            )
            != rank
        ):
            raise ContractValidationError(
                f"Rank {rank} final persistence cursor/owner differs"
            )

    binding_fields = {
        "persistence_stream_key",
        "canonical_singular_snapshot_sha256",
        "canonical_singular_snapshot_size_bytes",
    }
    binding_by_key: dict[str, Mapping[str, object]] = {}
    for raw in raw_bindings:
        if not isinstance(raw, Mapping) or set(raw) != binding_fields:
            raise ContractValidationError(
                f"Rank {rank} final snapshot binding fields are not exact"
            )
        key = PersistenceStreamKey.from_payload(raw["persistence_stream_key"])
        identity = key.canonical_json()
        if (
            identity in binding_by_key
            or not isinstance(raw.get("canonical_singular_snapshot_sha256"), str)
            or not _SHA256_RE.fullmatch(
                str(raw["canonical_singular_snapshot_sha256"])
            )
            or isinstance(raw.get("canonical_singular_snapshot_size_bytes"), bool)
            or not isinstance(raw.get("canonical_singular_snapshot_size_bytes"), int)
            or int(raw["canonical_singular_snapshot_size_bytes"]) <= 0
        ):
            raise ContractValidationError(
                f"Rank {rank} final snapshot binding is invalid"
            )
        binding_by_key[identity] = raw
    if list(binding_by_key) != expected_keys:
        raise ContractValidationError(
            f"Rank {rank} final snapshot bindings are not sorted/exact"
        )

    cache_fields = {
        "persistence_stream_key",
        "persistence_stream_sha256",
        "native_sequence_identity",
        "native_sequence_uid_rewritten",
        "current_cursor",
        "last_chronological_index",
        "canonical_snapshot_sha256",
        "canonical_snapshot_size_bytes",
        "active_ledger_tensor_bytes",
        "archive_bytes",
        "consumed_evidence_uid_count",
        "consumed_evidence_uid_canonical_sha256",
        "qualified_occurrence_reference_count_by_kind",
        "qualified_occurrence_reference_sha256",
        "qualified_occurrence_reference_examples",
        "qualified_occurrence_reference_example_limit",
        "occurrence_reference_scheme",
        "native_entity_track_and_evidence_uids_rewritten",
    }
    cache_by_key: dict[str, Mapping[str, object]] = {}
    for raw in cache_rows:
        if not isinstance(raw, Mapping) or set(raw) != cache_fields:
            raise ContractValidationError(
                f"Rank {rank} final sequence-cache fields are not exact"
            )
        key = PersistenceStreamKey.from_payload(raw["persistence_stream_key"])
        identity = key.canonical_json()
        cursor = final_cursor_by_key.get(identity)
        binding = binding_by_key.get(identity)
        occurrence_counts_raw = raw.get(
            "qualified_occurrence_reference_count_by_kind"
        )
        occurrence_examples_raw = raw.get(
            "qualified_occurrence_reference_examples"
        )
        integer_fields = (
            "current_cursor",
            "last_chronological_index",
            "canonical_snapshot_size_bytes",
            "active_ledger_tensor_bytes",
            "archive_bytes",
            "consumed_evidence_uid_count",
        )
        if (
            identity in cache_by_key
            or cursor is None
            or binding is None
            or raw.get("persistence_stream_sha256") != key.semantic_sha256
            or raw.get("native_sequence_identity")
            != key.native_sequence_key.canonical_payload()
            or raw.get("native_sequence_uid_rewritten") is not False
            or raw.get("native_entity_track_and_evidence_uids_rewritten") is not False
            or raw.get("occurrence_reference_scheme")
            != PERSISTENCE_OCCURRENCE_REFERENCE_SCHEME
            or any(
                isinstance(raw.get(field), bool)
                or not isinstance(raw.get(field), int)
                or int(raw[field]) < (1 if field == "canonical_snapshot_size_bytes" else 0)
                for field in integer_fields
            )
            or raw.get("current_cursor") != cursor.current_cursor
            or raw.get("last_chronological_index")
            != cursor.last_chronological_index
            or raw.get("canonical_snapshot_sha256")
            != binding["canonical_singular_snapshot_sha256"]
            or raw.get("canonical_snapshot_size_bytes")
            != binding["canonical_singular_snapshot_size_bytes"]
            or not isinstance(occurrence_counts_raw, Mapping)
            or set(occurrence_counts_raw)
            - {"world_entity", "hypothesis", "native_track", "evidence"}
            or any(
                isinstance(count, bool)
                or not isinstance(count, int)
                or count < 0
                for count in occurrence_counts_raw.values()
            )
            or not isinstance(occurrence_examples_raw, list)
            or raw.get("qualified_occurrence_reference_example_limit") != 8
            or len(occurrence_examples_raw) > 8
            or any(
                not isinstance(raw.get(field), str)
                or not _SHA256_RE.fullmatch(str(raw[field]))
                for field in (
                    "canonical_snapshot_sha256",
                    "consumed_evidence_uid_canonical_sha256",
                    "qualified_occurrence_reference_sha256",
                )
            )
        ):
            raise ContractValidationError(
                f"Rank {rank} final sequence cache is not bound to its stream/cursor/snapshot"
            )
        occurrence_examples = [
            PersistenceOccurrenceRef.from_payload(item)
            for item in occurrence_examples_raw
        ]
        occurrence_payloads = [
            item.canonical_payload() for item in occurrence_examples
        ]
        total_occurrences = sum(int(value) for value in occurrence_counts_raw.values())
        if (
            occurrence_examples != sorted(set(occurrence_examples))
            or any(item.persistence_stream_key != key for item in occurrence_examples)
            or len(occurrence_examples) != min(8, total_occurrences)
            or any(
                sum(
                    int(item.reference_kind.value == kind)
                    for item in occurrence_examples
                )
                > int(count)
                for kind, count in occurrence_counts_raw.items()
            )
            or raw.get("consumed_evidence_uid_count")
            != int(occurrence_counts_raw.get("evidence", 0))
            or (
                total_occurrences <= 8
                and raw.get("qualified_occurrence_reference_sha256")
                != _canonical_compact_sha256(occurrence_payloads)
            )
        ):
            raise ContractValidationError(
                f"Rank {rank} qualified persistence occurrence evidence differs"
            )
        cache_by_key[identity] = raw
    if list(cache_by_key) != expected_keys:
        raise ContractValidationError(
            f"Rank {rank} final sequence cache stream set/order differs"
        )
    _validate_final_ownership_state(
        payload,
        rank=rank,
        world_size=world_size,
        final_keys=[key_by_json[identity] for identity in expected_keys],
    )


_WORLD_STATE_ROW_FIELDS = {
    "persistence_stream_key",
    "persistence_stream_sha256",
    "native_sequence_identity",
    "native_sequence_uid_rewritten",
    "current_cursor",
    "last_chronological_index",
    "canonical_snapshot_sha256",
    "canonical_snapshot_size_bytes",
    "active_ledger_tensor_bytes",
    "archive_bytes",
    "consumed_evidence_uid_count",
    "consumed_evidence_uid_canonical_sha256",
    "qualified_occurrence_reference_count_by_kind",
    "qualified_occurrence_reference_sha256",
    "qualified_occurrence_reference_examples",
    "qualified_occurrence_reference_example_limit",
    "occurrence_reference_scheme",
    "native_entity_track_and_evidence_uids_rewritten",
}


def _validate_active_world_state_rows(
    row: Mapping[str, Any],
    *,
    rank: int,
    world_size: int,
    current_cursor_by_stream: Mapping[str, int],
) -> Mapping[str, Mapping[str, object]]:
    """Bind each post-step state row to the exact distinct active stream."""

    raw_keys = row.get("persistence_stream_keys")
    raw_boundaries = row.get("sequence_state_boundaries")
    raw_states = row.get("per_sample_world_state")
    if (
        not isinstance(raw_keys, list)
        or not isinstance(raw_boundaries, list)
        or not isinstance(raw_states, list)
    ):
        raise ContractValidationError(f"Rank {rank} active world-state evidence is absent")
    expected_keys: dict[str, PersistenceStreamKey] = {}
    expected_last: dict[str, int] = {}
    for raw_key, boundary in zip(raw_keys, raw_boundaries, strict=True):
        key = PersistenceStreamKey.from_payload(raw_key)
        identity = key.canonical_json()
        expected_keys[identity] = key
        if not isinstance(boundary, Mapping):
            raise ContractValidationError(f"Rank {rank} sequence boundary is malformed")
        expected_last[identity] = max(
            expected_last.get(identity, -1), int(boundary["chronological_index"])
        )
    states_by_key: dict[str, Mapping[str, object]] = {}
    for state in raw_states:
        if not isinstance(state, Mapping) or set(state) != _WORLD_STATE_ROW_FIELDS:
            raise ContractValidationError(
                f"Rank {rank} active world-state row fields are not exact"
            )
        key = PersistenceStreamKey.from_payload(state["persistence_stream_key"])
        identity = key.canonical_json()
        counts = state.get("qualified_occurrence_reference_count_by_kind")
        examples = state.get("qualified_occurrence_reference_examples")
        if (
            identity not in expected_keys
            or identity in states_by_key
            or stable_owner_rank(
                key,
                world_size=world_size,
                owner_seed=PERSISTENCE_OWNER_SEED,
            )
            != rank
            or state.get("persistence_stream_sha256") != key.semantic_sha256
            or state.get("native_sequence_identity")
            != key.native_sequence_key.canonical_payload()
            or state.get("native_sequence_uid_rewritten") is not False
            or state.get("native_entity_track_and_evidence_uids_rewritten") is not False
            or state.get("current_cursor") != current_cursor_by_stream.get(identity)
            or state.get("last_chronological_index") != expected_last[identity]
            or state.get("occurrence_reference_scheme")
            != PERSISTENCE_OCCURRENCE_REFERENCE_SCHEME
            or state.get("qualified_occurrence_reference_example_limit") != 8
            or not isinstance(counts, Mapping)
            or set(counts) - {"world_entity", "hypothesis", "native_track", "evidence"}
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in counts.values()
            )
            or not isinstance(examples, list)
            or len(examples) > 8
        ):
            raise ContractValidationError(
                f"Rank {rank} active world-state stream/cursor identity differs"
            )
        for field, minimum in (
            ("current_cursor", 1),
            ("last_chronological_index", 0),
            ("canonical_snapshot_size_bytes", 1),
            ("active_ledger_tensor_bytes", 0),
            ("archive_bytes", 0),
            ("consumed_evidence_uid_count", 0),
        ):
            value = state.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ContractValidationError(
                    f"Rank {rank} active world-state {field} is invalid"
                )
        for field in (
            "canonical_snapshot_sha256",
            "consumed_evidence_uid_canonical_sha256",
            "qualified_occurrence_reference_sha256",
        ):
            if not isinstance(state.get(field), str) or not _SHA256_RE.fullmatch(
                str(state[field])
            ):
                raise ContractValidationError(
                    f"Rank {rank} active world-state {field} is invalid"
                )
        parsed_examples = [PersistenceOccurrenceRef.from_payload(item) for item in examples]
        total = sum(int(value) for value in counts.values())
        if (
            parsed_examples != sorted(set(parsed_examples))
            or any(item.persistence_stream_key != key for item in parsed_examples)
            or len(parsed_examples) != min(8, total)
            or state.get("consumed_evidence_uid_count")
            != int(counts.get("evidence", 0))
            or (
                total <= 8
                and state.get("qualified_occurrence_reference_sha256")
                != _canonical_compact_sha256(
                    [item.canonical_payload() for item in parsed_examples]
                )
            )
        ):
            raise ContractValidationError(
                f"Rank {rank} active world-state occurrence references differ"
            )
        states_by_key[identity] = state
    if set(states_by_key) != set(expected_keys):
        raise ContractValidationError(
            f"Rank {rank} world-state rows do not cover exact active streams"
        )
    return states_by_key


def _world_state_sort_key(value: Mapping[str, object]) -> tuple[str, ...]:
    key = value.get("persistence_stream_key")
    if not isinstance(key, Mapping):
        raise ContractValidationError("World-state row lacks PersistenceStreamKey")
    return tuple(
        str(key.get(field))
        for field in (
            "dataset_id",
            "product_id",
            "split",
            "native_sequence_uid",
            "training_component_id",
            "observation_profile_id",
        )
    )


def _positive_finite_number(value: object, *, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ContractValidationError(f"{label} is not a positive finite number")
    return float(value)


def _nonnegative_finite_number(value: object, *, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ContractValidationError(f"{label} is not finite/nonnegative")
    return float(value)


def _validate_rank_timing_communication(
    row: Mapping[str, Any], *, rank: int, world_size: int
) -> None:
    timing = row.get("timing_seconds")
    pipeline = row.get("input_pipeline")
    communication = row.get("communication")
    if (
        not isinstance(timing, Mapping)
        or set(timing) != _RANK_TIMING_FIELDS
        or not isinstance(pipeline, Mapping)
        or set(pipeline) != _INPUT_PIPELINE_FIELDS
        or not isinstance(communication, Mapping)
        or set(communication) != _COMMUNICATION_FIELDS
    ):
        raise ContractValidationError(
            f"Rank {rank} timing/input/communication field contract is not exact"
        )
    timing_values = {
        field: _nonnegative_finite_number(
            timing[field], label=f"Rank {rank} timing {field}"
        )
        for field in _RANK_TIMING_FIELDS
    }
    pipeline_duration_fields = (
        "input_pipeline_total_seconds",
        "current_batch_preparation_seconds",
        "prior_state_preparation_seconds",
        "main_process_cpu_seconds",
        "main_process_cpu_utilization_ratio_over_input_wall",
        "logical_flare_hash_read_seconds",
        "host_to_device_seconds",
    )
    pipeline_values = {
        field: _nonnegative_finite_number(
            pipeline[field], label=f"Rank {rank} input pipeline {field}"
        )
        for field in pipeline_duration_fields
    }
    communication_duration_fields = (
        "sum_bucket_completion_latency_seconds",
        "first_hook_start_to_last_callback_end_span_seconds",
        "backward_wall_seconds",
    )
    communication_values = {
        field: _nonnegative_finite_number(
            communication[field], label=f"Rank {rank} communication {field}"
        )
        for field in communication_duration_fields
    }
    for field in ("data_loader_worker_count", "logical_flare_hash_read_bytes"):
        value = pipeline.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ContractValidationError(
                f"Rank {rank} input pipeline {field} is invalid"
            )
    for field in ("ddp_bucket_collective_calls", "ddp_bucket_bytes"):
        value = communication.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ContractValidationError(
                f"Rank {rank} communication {field} is invalid"
            )
    if (
        pipeline.get("prior_state_preparation_scope")
        != PRIOR_STATE_PREPARATION_SCOPE
        or not math.isclose(
            pipeline_values["input_pipeline_total_seconds"],
            pipeline_values["current_batch_preparation_seconds"]
            + pipeline_values["prior_state_preparation_seconds"],
            rel_tol=1.0e-12,
            abs_tol=1.0e-12,
        )
        or not math.isclose(
            pipeline_values["main_process_cpu_utilization_ratio_over_input_wall"],
            pipeline_values["main_process_cpu_seconds"]
            / max(pipeline_values["input_pipeline_total_seconds"], 1.0e-12),
            rel_tol=1.0e-12,
            abs_tol=1.0e-12,
        )
        or pipeline.get("prefetch_enabled") is not False
        or pipeline.get("persistent_workers_enabled") is not False
        or pipeline.get("data_wait_seconds") is not None
        or pipeline.get("data_wait_measurement_status")
        != "bounded_synchronous_loader_has_no_prefetch_wait_boundary"
        or pipeline.get("forward_measurement_includes_encoder_payload_io") is not False
        or pipeline.get("catalog_preparation_repeated_per_step") is not False
        or communication.get("network_wire_bytes_estimated") is not False
        or communication.get("callbacks_synchronized_before_read") is not True
        or not isinstance(communication.get("ddp_logging"), Mapping)
    ):
        raise ContractValidationError(
            f"Rank {rank} timing None/measurement semantics differ"
        )
    snapshot = pipeline.get("payload_and_collation_stage_timing")
    stages = snapshot.get("stages") if isinstance(snapshot, Mapping) else None
    if (
        not isinstance(snapshot, Mapping)
        or set(snapshot) != {
            "format",
            "clock",
            "duration_semantics",
            "stages",
            "decoded_payload_count",
            "raw_file_hash_bytes_read",
        }
        or snapshot.get("format") != "geoproof-payload-timing-v0.1"
        or snapshot.get("clock") != "time.perf_counter_ns"
        or snapshot.get("duration_semantics") != "exclusive_self_time_ns"
        or not isinstance(stages, Mapping)
        or set(stages) != _PAYLOAD_TIMING_STAGES
    ):
        raise ContractValidationError(f"Rank {rank} payload timing snapshot is invalid")
    for stage_name, stage in stages.items():
        if not isinstance(stage, Mapping) or set(stage) != {
            "calls",
            "succeeded",
            "failed",
            "duration_ns",
            "bytes_read",
        }:
            raise ContractValidationError(
                f"Rank {rank} payload timing stage {stage_name} is malformed"
            )
        values = tuple(stage[field] for field in stage)
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in values
        ) or stage["calls"] != stage["succeeded"] + stage["failed"]:
            raise ContractValidationError(
                f"Rank {rank} payload timing stage {stage_name} is invalid"
            )
    decoded = snapshot.get("decoded_payload_count")
    raw_hash = snapshot.get("raw_file_hash_bytes_read")
    if (
        not isinstance(decoded, Mapping)
        or set(decoded) != {"camera", "lidar"}
        or not isinstance(raw_hash, Mapping)
        or set(raw_hash) != {"camera", "lidar"}
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in (*decoded.values(), *raw_hash.values())
        )
    ):
        raise ContractValidationError(
            f"Rank {rank} payload timing count evidence is invalid"
        )
    hash_bytes = sum(int(stages[name]["bytes_read"]) for name in (
        "camera_raw_file_hash_read",
        "lidar_raw_file_hash_read",
    ))
    hash_seconds = sum(int(stages[name]["duration_ns"]) for name in (
        "camera_raw_file_hash_read",
        "lidar_raw_file_hash_read",
    )) / 1.0e9
    throughput = pipeline.get("logical_flare_hash_read_bytes_per_second")
    expected_throughput = hash_bytes / hash_seconds if hash_seconds > 0.0 else None
    if (
        raw_hash != {
            "camera": stages["camera_raw_file_hash_read"]["bytes_read"],
            "lidar": stages["lidar_raw_file_hash_read"]["bytes_read"],
        }
        or pipeline.get("logical_flare_hash_read_bytes") != hash_bytes
        or pipeline_values["logical_flare_hash_read_seconds"] != hash_seconds
        or (
            expected_throughput is None
            and throughput is not None
        )
        or (
            expected_throughput is not None
            and _nonnegative_finite_number(
                throughput, label=f"Rank {rank} logical hash throughput"
            )
            != expected_throughput
        )
    ):
        raise ContractValidationError(
            f"Rank {rank} input pipeline timing derivation differs"
        )
    alias_pairs = (
        (timing_values["input_pipeline_total"], pipeline_values["input_pipeline_total_seconds"]),
        (timing_values["host_to_device"], pipeline_values["host_to_device_seconds"]),
        (
            timing_values["ddp_sum_bucket_completion_latency"],
            communication_values["sum_bucket_completion_latency_seconds"],
        ),
        (
            timing_values["ddp_first_hook_to_last_callback_span"],
            communication_values["first_hook_start_to_last_callback_end_span_seconds"],
        ),
        (
            timing_values["backward_including_ddp_collectives"],
            communication_values["backward_wall_seconds"],
        ),
    )
    if any(left != right for left, right in alias_pairs):
        raise ContractValidationError(
            f"Rank {rank} timing duplicated aliases differ"
        )
    nonoverlapping = sum(
        timing_values[field]
        for field in (
            "input_pipeline_total",
            "host_to_device",
            "forward_including_global_objective_collectives",
            "backward_including_ddp_collectives",
            "optimizer_scheduler",
        )
    )
    if (
        timing_values["primary_input_to_synchronized_optimizer_completion"]
        + 1.0e-12
        < nonoverlapping
        or communication_values["first_hook_start_to_last_callback_end_span_seconds"]
        > communication_values["backward_wall_seconds"] + 1.0e-12
        or (
            world_size > 1
            and (
                int(communication["ddp_bucket_collective_calls"]) <= 0
                or int(communication["ddp_bucket_bytes"]) <= 0
            )
        )
    ):
        raise ContractValidationError(
            f"Rank {rank} primary/communication timing bounds are impossible"
        )


def _validate_rank_memory(
    row: Mapping[str, Any],
    *,
    rank: int,
    active_stream_count: int,
    device_type: str,
) -> None:
    memory = row.get("memory")
    expected_fields = {
        "host_current_rss_bytes",
        "host_current_rss_measurement",
        "host_peak_rss_bytes",
        "host_peak_rss_measurement",
        "device",
        "host_measurement_taken_after_persistence_cache_materialization",
        "captured_before_post_step_acos_diagnostic",
        "category_accounting",
        "persistence_state_cache",
    }
    cache_fields = {
        "state_cache_policy_id",
        "active_persistence_stream_count",
        "resident_ledger_tensor_bytes",
        "archive_bytes",
        "state_cache_canonical_snapshot_bytes",
        "resident_stream_count_by_component",
        "host_rss_bytes_at_measurement",
        "transient_xpu_prior_tensor_bytes",
        "xpu_resident_persistent_state_bytes_between_steps",
        "residency_semantics",
        "semantic_eviction_performed",
    }
    if not isinstance(memory, Mapping) or set(memory) != expected_fields:
        raise ContractValidationError(f"Rank {rank} memory evidence is not exact")
    if (
        memory.get("host_measurement_taken_after_persistence_cache_materialization")
        is not True
        or memory.get("captured_before_post_step_acos_diagnostic") is not True
    ):
        raise ContractValidationError(
            f"Rank {rank} host-memory measurement boundary differs"
        )
    current_rss = memory.get("host_current_rss_bytes")
    current_scheme = memory.get("host_current_rss_measurement")
    peak_rss = memory.get("host_peak_rss_bytes")
    peak_scheme = memory.get("host_peak_rss_measurement")
    current_schemes = {
        "psutil_process_memory_info_rss_bytes_v1",
        "linux_proc_self_statm_resident_pages_bytes_v1",
    }
    if (
        (current_rss is None) != (current_scheme is None)
        or (peak_rss is None) != (peak_scheme is None)
        or (
            current_rss is not None
            and (
                isinstance(current_rss, bool)
                or not isinstance(current_rss, int)
                or current_rss < 0
                or current_scheme not in current_schemes
            )
        )
        or (
            peak_rss is not None
            and (
                isinstance(peak_rss, bool)
                or not isinstance(peak_rss, int)
                or peak_rss < 0
                or peak_scheme
                != "resource_getrusage_ru_maxrss_normalized_bytes_v1"
            )
        )
        or (
            current_rss is not None
            and peak_rss is not None
            and peak_rss < current_rss
        )
    ):
        raise ContractValidationError(f"Rank {rank} host memory evidence is invalid")
    device = memory.get("device")
    if not isinstance(device, Mapping) or device.get("available") not in {True, False}:
        raise ContractValidationError(f"Rank {rank} device memory evidence is invalid")
    if device["available"] is False:
        if set(device) != {"available", "allocated_bytes", "reserved_bytes"} or any(
            device.get(field) is not None
            for field in ("allocated_bytes", "reserved_bytes")
        ):
            raise ContractValidationError(
                f"Rank {rank} unavailable device memory None semantics differ"
            )
    else:
        if set(device) != {
            "available",
            "allocated_bytes",
            "reserved_bytes",
            "max_allocated_bytes",
            "max_reserved_bytes",
        } or any(
            isinstance(device.get(field), bool)
            or not isinstance(device.get(field), int)
            or int(device[field]) < 0
            for field in (
                "allocated_bytes",
                "reserved_bytes",
                "max_allocated_bytes",
                "max_reserved_bytes",
            )
        ):
            raise ContractValidationError(
                f"Rank {rank} available device memory evidence is invalid"
            )
        if (
            int(device["allocated_bytes"]) > int(device["reserved_bytes"])
            or int(device["allocated_bytes"]) > int(device["max_allocated_bytes"])
            or int(device["reserved_bytes"]) > int(device["max_reserved_bytes"])
            or int(device["max_allocated_bytes"])
            > int(device["max_reserved_bytes"])
        ):
            raise ContractValidationError(
                f"Rank {rank} device memory current/peak bounds are impossible"
            )
    if (
        (
            device_type == "xpu"
            and (
                device.get("available") is not True
                or current_rss is None
                or peak_rss is None
            )
        )
        or (device_type == "cpu" and device.get("available") is not False)
        or device_type not in {"cpu", "xpu"}
    ):
        raise ContractValidationError(
            f"Rank {rank} device/host memory availability differs from runtime"
        )

    category = memory.get("category_accounting")
    category_fields = {
        "parameter_storage",
        "gradient_storage",
        "module_parameter_and_gradient_logical_bytes",
        "optimizer_tensor_state",
        "model_input_tensors",
        "loss_side_supervision_tensors",
        "forecast_query_tensors",
        "m2a_m2b_activation_state",
        "m2c_world_state",
        "task_head_and_objective_state",
        "provenance_and_support_state",
        "temporary_workspace",
        "additivity",
        "allocator_total_is_reported_separately",
        "module_hook_instrumentation",
    }

    def exact_nonnegative_ints(
        value: object, *, fields: set[str], label: str
    ) -> Mapping[str, object]:
        if not isinstance(value, Mapping) or not fields <= set(value):
            raise ContractValidationError(f"Rank {rank} {label} fields are incomplete")
        if any(
            isinstance(value.get(field), bool)
            or not isinstance(value.get(field), int)
            or int(value[field]) < 0
            for field in fields
        ):
            raise ContractValidationError(f"Rank {rank} {label} bytes are invalid")
        return value

    def logical_storage(
        value: object, *, byte_field: str, measurement: str, label: str
    ) -> None:
        if (
            not isinstance(value, Mapping)
            or set(value) != {byte_field, "measurement"}
            or value.get("measurement") != measurement
        ):
            raise ContractValidationError(
                f"Rank {rank} {label} category semantics differ"
            )
        exact_nonnegative_ints(value, fields={byte_field}, label=label)

    if not isinstance(category, Mapping) or set(category) != category_fields:
        raise ContractValidationError(
            f"Rank {rank} memory category accounting is not exact"
        )
    parameter = category.get("parameter_storage")
    if (
        not isinstance(parameter, Mapping)
        or set(parameter) != {"trainable_bytes", "frozen_bytes", "measurement"}
        or parameter.get("measurement") != "exact_tensor_logical_storage_bytes"
    ):
        raise ContractValidationError(
            f"Rank {rank} parameter memory category semantics differ"
        )
    exact_nonnegative_ints(
        parameter,
        fields={"trainable_bytes", "frozen_bytes"},
        label="parameter memory",
    )
    logical_storage(
        category.get("gradient_storage"),
        byte_field="materialized_bytes",
        measurement="exact_materialized_gradient_tensor_logical_bytes",
        label="gradient memory",
    )
    logical_storage(
        category.get("optimizer_tensor_state"),
        byte_field="materialized_bytes",
        measurement="exact_optimizer_state_tensor_logical_bytes",
        label="optimizer memory",
    )
    for field, measurement in (
        (
            "model_input_tensors",
            "deduplicated_logical_tensor_bytes_neural_entry_view",
        ),
        (
            "loss_side_supervision_tensors",
            "deduplicated_logical_tensor_bytes_separate_sidecar",
        ),
        ("forecast_query_tensors", "deduplicated_logical_tensor_bytes"),
    ):
        logical_storage(
            category.get(field),
            byte_field="logical_bytes",
            measurement=measurement,
            label=field.replace("_", " "),
        )
    module_storage = category.get("module_parameter_and_gradient_logical_bytes")
    if (
        not isinstance(module_storage, Mapping)
        or set(module_storage) != {"M2A", "M2B", "M2C", "task_heads", "objectives"}
    ):
        raise ContractValidationError(
            f"Rank {rank} module parameter/gradient categories are not exact"
        )
    for name, value in module_storage.items():
        if not isinstance(value, Mapping) or set(value) != {
            "parameter_bytes",
            "gradient_bytes",
        }:
            raise ContractValidationError(
                f"Rank {rank} {name} parameter/gradient memory fields are not exact"
            )
        exact_nonnegative_ints(
            value,
            fields={"parameter_bytes", "gradient_bytes"},
            label=f"{name} parameter/gradient memory",
        )
    if (
        int(parameter["trainable_bytes"]) + int(parameter["frozen_bytes"])
        != sum(int(value["parameter_bytes"]) for value in module_storage.values())
        or int(category["gradient_storage"]["materialized_bytes"])
        != sum(int(value["gradient_bytes"]) for value in module_storage.values())
    ):
        raise ContractValidationError(
            f"Rank {rank} model module parameter/gradient partition differs from totals"
        )

    def module_output(value: object, *, label: str) -> None:
        if not isinstance(value, Mapping) or set(value) != {
            "call_count",
            "sum_output_logical_tensor_bytes",
            "maximum_output_logical_tensor_bytes",
        }:
            raise ContractValidationError(
                f"Rank {rank} {label} output-memory fields are not exact"
            )
        exact_nonnegative_ints(
            value,
            fields={
                "call_count",
                "sum_output_logical_tensor_bytes",
                "maximum_output_logical_tensor_bytes",
            },
            label=label,
        )
        assert isinstance(value, Mapping)
        if (
            int(value["call_count"]) == 0
            and (
                int(value["sum_output_logical_tensor_bytes"]) != 0
                or int(value["maximum_output_logical_tensor_bytes"]) != 0
            )
        ) or int(value["maximum_output_logical_tensor_bytes"]) > int(
            value["sum_output_logical_tensor_bytes"]
        ):
            raise ContractValidationError(
                f"Rank {rank} {label} output-memory counts are impossible"
            )

    activation = category.get("m2a_m2b_activation_state")
    if (
        not isinstance(activation, Mapping)
        or set(activation) != {"M2A", "M2B", "measurement"}
        or activation.get("measurement")
        != (
            "bounded_forward_hook_logical_output_tensor_bytes; not allocator "
            "or saved_for_backward bytes"
        )
    ):
        raise ContractValidationError(
            f"Rank {rank} M2A/M2B activation memory semantics differ"
        )
    module_output(activation["M2A"], label="M2A")
    module_output(activation["M2B"], label="M2B")
    m2c = category.get("m2c_world_state")
    if (
        not isinstance(m2c, Mapping)
        or set(m2c) != {"canonical_snapshot_bytes", "bounded_forward_output", "measurement"}
        or m2c.get("measurement")
        != (
            "forward-hook logical output plus serialized canonical snapshot; "
            "neither is a live allocator attribution"
        )
        or isinstance(m2c.get("canonical_snapshot_bytes"), bool)
        or not isinstance(m2c.get("canonical_snapshot_bytes"), int)
        or int(m2c["canonical_snapshot_bytes"]) < 0
        or m2c.get("canonical_snapshot_bytes") != row.get("world_snapshot_size_bytes")
    ):
        raise ContractValidationError(
            f"Rank {rank} M2C world-state memory semantics differ"
        )
    module_output(m2c["bounded_forward_output"], label="M2C")
    task = category.get("task_head_and_objective_state")
    if (
        not isinstance(task, Mapping)
        or set(task) != {"task_heads", "objectives", "measurement"}
        or task.get("measurement")
        != "bounded_forward_hook_logical_output_tensor_bytes; nonadditive"
    ):
        raise ContractValidationError(
            f"Rank {rank} task/objective memory semantics differ"
        )
    module_output(task["task_heads"], label="task head")
    module_output(task["objectives"], label="objective")
    for field, measurement in (
        (
            "provenance_and_support_state",
            "included_in_input_and_canonical_snapshot_but_not_separably_encoded",
        ),
        (
            "temporary_workspace",
            "allocator_peak_residual_not_safely_attributable_to_one_module",
        ),
    ):
        value = category.get(field)
        if (
            not isinstance(value, Mapping)
            or set(value) != {"bytes", "measurement"}
            or value.get("bytes") is not None
            or value.get("measurement") != measurement
        ):
            raise ContractValidationError(
                f"Rank {rank} {field} None/measurement semantics differ"
            )
    hook = category.get("module_hook_instrumentation")
    if (
        category.get("additivity")
        != (
            "logical and serialized categories overlap and must not be summed into RSS "
            "or XPU allocator peaks"
        )
        or category.get("allocator_total_is_reported_separately") is not True
        or not isinstance(hook, Mapping)
        or set(hook) != {"status", "retained_tensor_or_graph_references"}
        or hook.get("status")
        not in {"measured_without_tensor_retention", "not_measured_on_this_step"}
        or hook.get("retained_tensor_or_graph_references") is not False
    ):
        raise ContractValidationError(
            f"Rank {rank} memory category nonadditivity/instrumentation differs"
        )
    cache = memory.get("persistence_state_cache")
    if not isinstance(cache, Mapping) or set(cache) != cache_fields:
        raise ContractValidationError(
            f"Rank {rank} persistence-cache memory evidence is not exact"
        )
    integer_fields = (
        "active_persistence_stream_count",
        "resident_ledger_tensor_bytes",
        "archive_bytes",
        "state_cache_canonical_snapshot_bytes",
        "transient_xpu_prior_tensor_bytes",
        "xpu_resident_persistent_state_bytes_between_steps",
    )
    if any(
        isinstance(cache.get(field), bool)
        or not isinstance(cache.get(field), int)
        or int(cache[field]) < 0
        for field in integer_fields
    ):
        raise ContractValidationError(
            f"Rank {rank} persistence-cache byte/count evidence is invalid"
        )
    cache_rss = cache.get("host_rss_bytes_at_measurement")
    counts = cache.get("resident_stream_count_by_component")
    if (
        (cache_rss is not None and (
            isinstance(cache_rss, bool)
            or not isinstance(cache_rss, int)
            or cache_rss < 0
        ))
        or cache_rss != current_rss
        or not isinstance(counts, Mapping)
        or any(
            not isinstance(component, str)
            or not component
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count <= 0
            for component, count in counts.items()
        )
        or sum(int(count) for count in counts.values())
        != cache.get("active_persistence_stream_count")
        or cache.get("active_persistence_stream_count") != active_stream_count
        or cache.get("state_cache_policy_id")
        != "resident_host_canonical_snapshot_per_persistence_stream_v1"
        or cache.get("xpu_resident_persistent_state_bytes_between_steps") != 0
        or cache.get("residency_semantics")
        != "host_canonical_snapshot_cache_with_transient_current_step_xpu_prior_v1"
        or cache.get("semantic_eviction_performed") is not False
        or memory.get("captured_before_post_step_acos_diagnostic") is not True
    ):
        raise ContractValidationError(
            f"Rank {rank} persistence-cache memory semantics/counts differ"
        )


def _validate_candidate_a_identity(
    rank_payloads: Sequence[Mapping[str, Any]],
) -> None:
    expected_camera = {
        "kind": "pinned-siglip2-vision",
        "pretrained": True,
        "artifact_verified": True,
        "model_id": SIGLIP2_MODEL_ID,
        "revision": SIGLIP2_REVISION,
        "weight_sha256": SIGLIP2_WEIGHT_SHA256,
        "weight_size_bytes": SIGLIP2_WEIGHT_SIZE_BYTES,
    }
    expected_group_hyperparameters = {
        "backbone": (2.0e-5, 0.05),
        "new_heads": (2.0e-4, 0.05),
        "base": (1.0e-4, 0.05),
    }
    camera_rows: list[Mapping[str, object]] = []
    group_rows: list[list[object]] = []
    for rank, payload in enumerate(rank_payloads):
        camera = payload.get("camera_backbone")
        groups = payload.get("parameter_group_identity")
        if (
            not isinstance(camera, Mapping)
            or set(camera) != {*expected_camera, "artifact_path"}
            or any(camera.get(field) != value for field, value in expected_camera.items())
            or not isinstance(camera.get("artifact_path"), str)
            or not camera.get("artifact_path")
            or payload.get("siglip2_frozen") is not True
            or not isinstance(groups, list)
            or len(groups) != 3
        ):
            raise ContractValidationError(
                f"Rank {rank} Candidate-A SigLIP2/optimizer identity differs"
            )
        seen_names: set[str] = set()
        for index, (group, group_id) in enumerate(
            zip(groups, ("backbone", "new_heads", "base"), strict=True)
        ):
            fields = {
                "group_id",
                "learning_rate",
                "weight_decay",
                "parameter_names",
                "parameter_count",
                "tensor_count",
            }
            names = group.get("parameter_names") if isinstance(group, Mapping) else None
            if (
                not isinstance(group, Mapping)
                or set(group) != fields
                or group.get("group_id") != group_id
                or not isinstance(names, list)
                or any(
                    not isinstance(name, str)
                    or not name
                    or name in seen_names
                    for name in names
                )
                or (
                    float(group.get("learning_rate", -1.0)),
                    float(group.get("weight_decay", -1.0)),
                )
                != expected_group_hyperparameters[group_id]
                or any(
                    isinstance(group.get(field), bool)
                    or not isinstance(group.get(field), int)
                    or int(group[field]) < 0
                    for field in ("parameter_count", "tensor_count")
                )
                or group.get("tensor_count") != len(names)
                or any(
                    not math.isfinite(float(group.get(field)))
                    or float(group[field]) < 0.0
                    for field in ("learning_rate", "weight_decay")
                    if not isinstance(group.get(field), bool)
                    and isinstance(group.get(field), (int, float))
                )
                or any(
                    isinstance(group.get(field), bool)
                    or not isinstance(group.get(field), (int, float))
                    for field in ("learning_rate", "weight_decay")
                )
                or (
                    index == 0
                    and (names != [] or group.get("parameter_count") != 0)
                )
                or any(
                    name == "local_encoders.camera.backbone"
                    or name.startswith("local_encoders.camera.backbone.")
                    for name in names
                )
            ):
                raise ContractValidationError(
                    f"Rank {rank} Candidate-A parameter group {group_id} differs"
                )
            seen_names.update(names)
        if not seen_names:
            raise ContractValidationError(
                f"Rank {rank} Candidate-A optimizer has no trainable parameters"
            )
        camera_rows.append(dict(camera))
        group_rows.append(groups)
    if any(row != camera_rows[0] for row in camera_rows[1:]) or any(
        row != group_rows[0] for row in group_rows[1:]
    ):
        raise ContractValidationError(
            "Candidate-A backbone/parameter-group identity lacks rank consensus"
        )


def _expected_scheduler_state(completed_steps: int) -> Mapping[str, object]:
    base_lrs = [2.0e-5, 2.0e-4, 1.0e-4]
    next_step = min(max(completed_steps, 0), 100_000)
    if next_step < 1_000:
        factor = float(next_step + 1) / 1_000.0
    else:
        progress = float(min(next_step - 1_000, 99_000)) / 99_000.0
        factor = 0.05 + 0.95 * (0.5 * (1.0 + math.cos(math.pi * progress)))
    return {
        "state_version": "0.1.0",
        "scheduler_id": "geoproof-warmup-cosine-total-step-v1",
        "schedule": "warmup_cosine",
        "warmup_steps": 1_000,
        "total_steps": 100_000,
        "minimum_learning_rate_ratio": 0.05,
        "base_lrs": base_lrs,
        "completed_steps": completed_steps,
        "last_lrs": [value * factor for value in base_lrs],
    }


def _validate_scheduler_identity(
    rank_payloads: Sequence[Mapping[str, Any]],
    rank_step_lists: Sequence[Sequence[object]],
    *,
    expected_end: int,
) -> None:
    """Pin the unchanged M2D optimizer schedule and exact per-step progress."""

    for rank, (payload, steps) in enumerate(
        zip(rank_payloads, rank_step_lists, strict=True)
    ):
        final = payload.get("final_scheduler_state")
        expected_final = _expected_scheduler_state(expected_end)
        if final != expected_final:
            raise ContractValidationError(
                f"Rank {rank} final scheduler differs from frozen warmup/cosine policy"
            )
        for step in steps:
            if not isinstance(step, Mapping):
                raise ContractValidationError(f"Rank {rank} scheduler step is malformed")
            completed = int(step["global_step"]) + 1
            expected = _expected_scheduler_state(completed)
            if step.get("learning_rates") != expected["last_lrs"]:
                raise ContractValidationError(
                    f"Rank {rank} learning rates differ from frozen scheduler"
                )
            state = step.get("scheduler_state")
            if state is not None and state != expected:
                raise ContractValidationError(
                    f"Rank {rank} step scheduler state differs from frozen policy"
                )


def _validate_rank_exposure(row: Mapping[str, Any], *, rank: int) -> None:
    sample_uids = row.get("sample_uids")
    local_rank_empty = row.get("local_rank_empty")
    model_input = row.get("input_exposure")
    loss_side = row.get("loss_side_supervision_exposure")
    projected_supervision = row.get("supervision_exposure")
    if (
        not isinstance(sample_uids, list)
        or local_rank_empty is not (not sample_uids)
        or not isinstance(model_input, Mapping)
        or not isinstance(loss_side, Mapping)
        or projected_supervision != loss_side
    ):
        raise ContractValidationError(
            f"Rank {rank} input/loss-side exposure boundary is malformed"
        )

    def validate_counts(
        value: Mapping[str, object], fields: set[str], *, label: str
    ) -> None:
        for field in fields:
            count = value.get(field)
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ContractValidationError(
                    f"Rank {rank} {label} {field} is not a nonnegative integer"
                )
        if int(value["boolean_true_elements"]) > int(value["tensor_elements"]):
            raise ContractValidationError(
                f"Rank {rank} {label} Boolean element count exceeds tensor elements"
            )

    tensor_fields = {"tensor_count", "tensor_elements", "boolean_true_elements"}
    if not sample_uids:
        expected_input_fields = {
            *tensor_fields,
            "component_batch_count",
            *SEMANTIC_EXPOSURE_COUNT_FIELDS,
            "evidence_token_count_interpretation",
        }
        expected_loss_fields = {
            *tensor_fields,
            *LOSS_SIDE_EXPOSURE_COUNT_FIELDS,
            "supervision_sidecar_is_never_a_neural_input",
            "ground_truth_identity_used_for_association",
            "local_rank_empty",
        }
        if (
            set(model_input) != expected_input_fields
            or set(loss_side) != expected_loss_fields
        ):
            raise ContractValidationError(
                f"Rank {rank} explicit-empty exposure field shape is not exact"
            )
        validate_counts(
            model_input,
            tensor_fields | {"component_batch_count", *SEMANTIC_EXPOSURE_COUNT_FIELDS},
            label="empty model-input exposure",
        )
        validate_counts(
            loss_side,
            tensor_fields | set(LOSS_SIDE_EXPOSURE_COUNT_FIELDS),
            label="empty loss-side exposure",
        )
        if (
            any(
                model_input[field] != 0
                for field in tensor_fields | set(SEMANTIC_EXPOSURE_COUNT_FIELDS)
            )
            or model_input.get("component_batch_count") != 1
            or any(
                loss_side[field] != 0
                for field in tensor_fields | set(LOSS_SIDE_EXPOSURE_COUNT_FIELDS)
            )
            or loss_side.get("supervision_sidecar_is_never_a_neural_input") is not True
            or loss_side.get("ground_truth_identity_used_for_association") is not False
            or loss_side.get("local_rank_empty") is not True
            or model_input.get("evidence_token_count_interpretation")
            != "explicit empty owner rank consumed no local evidence"
        ):
            raise ContractValidationError(
                f"Rank {rank} explicit-empty exposure semantics differ"
            )
        return

    expected_input_fields = {
        *tensor_fields,
        *MODEL_INPUT_EXPOSURE_COUNT_FIELDS,
        "model_boundary",
        "physical_target_rows_projected_before_m2a_m2b_m2c",
        "future_trajectory_rows_projected_before_m2a_m2b_m2c",
        "evidence_token_count_interpretation",
    }
    expected_loss_fields = {
        *tensor_fields,
        *LOSS_SIDE_EXPOSURE_COUNT_FIELDS,
        "supervision_sidecar_is_never_a_neural_input",
        "ground_truth_identity_used_for_association",
    }
    if set(model_input) != expected_input_fields or set(loss_side) != expected_loss_fields:
        raise ContractValidationError(
            f"Rank {rank} nonempty exposure field shape is not exact"
        )
    validate_counts(
        model_input,
        tensor_fields | set(MODEL_INPUT_EXPOSURE_COUNT_FIELDS),
        label="model-input exposure",
    )
    validate_counts(
        loss_side,
        tensor_fields | set(LOSS_SIDE_EXPOSURE_COUNT_FIELDS),
        label="loss-side exposure",
    )
    if (
        model_input.get("sample_count") != len(sample_uids)
        or model_input.get("model_boundary")
        != "GeoProofFoundationModel._encode_and_align_validated_inference_view_v1"
        or model_input.get("physical_target_rows_projected_before_m2a_m2b_m2c")
        is not True
        or model_input.get("future_trajectory_rows_projected_before_m2a_m2b_m2c")
        is not True
        or model_input.get("canonical_input_object_count") != 0
        or loss_side.get("supervision_sidecar_is_never_a_neural_input") is not True
        or loss_side.get("ground_truth_identity_used_for_association") is not False
        or not isinstance(model_input.get("evidence_token_count_interpretation"), str)
        or not model_input.get("evidence_token_count_interpretation")
    ):
        raise ContractValidationError(
            f"Rank {rank} model-input/loss-side exposure semantics differ"
        )


def _capture_rank_exposure_summary(
    records: Sequence[Mapping[str, object]],
    *,
    nominal_local_batch_capacity: int,
) -> Mapping[str, object]:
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
        sample_uids = record.get("sample_uids")
        if not isinstance(sample_uids, list):
            raise ContractValidationError(
                "Rank exposure sample identities are malformed"
            )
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
        boundaries = record.get("sequence_state_boundaries")
        if not isinstance(boundaries, list):
            raise ContractValidationError("Rank persistence boundaries are malformed")
        for boundary in boundaries:
            if not isinstance(boundary, Mapping):
                raise ContractValidationError("Rank persistence boundary is malformed")
            boundary_counts[str(boundary["action"])] += 1
        exposure = record.get("input_exposure")
        loss_side = record.get("loss_side_supervision_exposure")
        if not isinstance(exposure, Mapping) or not isinstance(loss_side, Mapping):
            raise ContractValidationError("Rank input/loss-side exposure is malformed")
        for field in SEMANTIC_EXPOSURE_COUNT_FIELDS:
            exposure_totals[field] += int(exposure.get(field, 0))
        for field in LOSS_SIDE_EXPOSURE_COUNT_FIELDS:
            loss_side_totals[field] += int(loss_side.get(field, 0))
        accounting = record.get("objective_accounting")
        if not isinstance(accounting, Mapping):
            raise ContractValidationError("Rank objective exposure is malformed")
        for objective_id, value in accounting.items():
            if not isinstance(value, Mapping):
                raise ContractValidationError(
                    "Rank objective exposure row is malformed"
                )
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
            dispositions = row["local_disposition_count"]
            if not isinstance(dispositions, Counter):
                raise ContractValidationError(
                    "Objective disposition counter is malformed"
                )
            dispositions[str(value["local_disposition"])] += 1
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
        "distinct_persistence_stream_key_sha256": _canonical_compact_sha256(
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


def _capture_global_exposure_summary(
    gathered_steps: Sequence[Sequence[Mapping[str, object]]],
    *,
    world_size: int,
    nominal_global_batch_capacity: int,
) -> Mapping[str, object]:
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
        batches = {tuple(row["global_batch_sample_uids"]) for row in rank_rows}
        if len(components) != 1 or len(batches) != 1:
            raise ContractValidationError(
                "Global exposure component/batch differs across ranks"
            )
        component_counts[next(iter(components))] += 1
        global_batch = next(iter(batches))
        local_samples = [
            str(uid) for row in rank_rows for uid in row["sample_uids"]
        ]
        if (
            len(local_samples) != len(set(local_samples))
            or set(local_samples) != set(global_batch)
            or not 1 <= len(global_batch) <= nominal_global_batch_capacity
        ):
            raise ContractValidationError(
                "Rank samples do not partition an authorized global batch"
            )
        realized.append(len(global_batch))
        for rank, row in enumerate(rank_rows):
            if row["sample_uids"]:
                active_by_rank[rank] += 1
            else:
                empty_by_rank[rank] += 1
            flattened.append(row)
        accounting = rank_rows[0].get("objective_accounting")
        if not isinstance(accounting, Mapping):
            raise ContractValidationError("Global objective exposure is malformed")
        for objective_id, value in accounting.items():
            if not isinstance(value, Mapping):
                raise ContractValidationError(
                    "Global objective exposure row is malformed"
                )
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
    rank_occurrences = _capture_rank_exposure_summary(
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
        first_probe = diagnostics[0].get("controlled_conflict_gradient_probe")
        rank_probes = [
            value.get("controlled_conflict_gradient_probe")
            for value in diagnostics
        ]
        if any(value != first_probe for value in rank_probes[1:]):
            raise ContractValidationError(
                "Controlled conflict proof lacks exact rank consensus"
            )
        if isinstance(first_probe, Mapping):
            if (
                first_probe.get("policy")
                != "registry_authorized_controlled_conflict_gradient_probe_v1"
                or first_probe.get("objective_id") != "conflict_preservation"
                or first_probe.get("finite_positive_loss_and_input_gradients")
                is not True
                or first_probe.get(
                    "synthetic_conflict_inserted_into_training_or_ledger"
                )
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


def _capture_bounded_collective_payload(
    payload: Mapping[str, object], *, label: str
) -> Mapping[str, object]:
    value = dict(payload)
    value["collective_payload_bound"] = {
        "policy_id": "canonical_json_per_rank_payload_maximum_v1",
        "maximum_bytes": COLLECTIVE_JSON_PAYLOAD_BYTES_MAXIMUM,
        "canonical_size_bytes": 0,
        "label": label,
    }
    for _ in range(4):
        size = len(_canonical_compact_bytes(value))
        evidence = dict(value["collective_payload_bound"])
        if evidence["canonical_size_bytes"] == size:
            break
        evidence["canonical_size_bytes"] = size
        value["collective_payload_bound"] = evidence
    final_size = len(_canonical_compact_bytes(value))
    if (
        value["collective_payload_bound"]["canonical_size_bytes"] != final_size
        or final_size > COLLECTIVE_JSON_PAYLOAD_BYTES_MAXIMUM
    ):
        raise ContractValidationError(
            f"{label} collective-payload bound is invalid"
        )
    return value


def _capture_aggregate_checkpoint_records(
    summaries: Sequence[Mapping[str, object]], *, world_size: int
) -> Mapping[str, object] | None:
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
    phases = {record.get("phase") for record in typed_records}
    if phases not in (
        {"save_half_then_same_process_serialization_round_trip_smoke"},
        {"load_half_fresh_process"},
    ):
        raise ContractValidationError("Checkpoint rank phase is unsupported/inconsistent")
    phase = next(iter(phases))
    common_fields = {
        "phase",
        "checkpoint_id",
        "manifest_relative_path",
        "manifest_sha256",
        "manifest_digest",
        "rank_shard_sha256",
        "rank_shard_size_bytes",
        "mutable_model_state",
        "io_timing",
        "io_bytes",
        "collective_load_verify_rank_shard_bytes_per_second",
        "same_world_size",
        "restored_progress",
        "publish_global_manifest_last",
        "sampler_state_restored_exactly",
        "ownership_state_restored_exactly",
        "persistence_stream_policy_id",
        "persistence_stream_checkpoint_policy_id",
        "restored_persistence_stream_count",
        "restored_persistence_stream_key_sha256",
        "native_sequence_uid_rewritten",
        "profile_state_restored_into_another_stream",
    }
    save_only = {
        "rank_shard_write_bytes_per_second",
        "archive_binding_semantics",
        "snapshot_archive_raw_bytes_identical",
        "fresh_process_resume_claimed",
    }
    load_only = {
        "rng_restored_from_rank_shard",
        "fresh_process_required",
    }
    expected_record_fields = common_fields | (
        save_only
        if phase == "save_half_then_same_process_serialization_round_trip_smoke"
        else load_only
    )
    for rank, record in enumerate(typed_records):
        if set(record) != expected_record_fields:
            raise ContractValidationError(
                f"Checkpoint rank {rank} phase-specific fields are not exact"
            )
        if phase == "save_half_then_same_process_serialization_round_trip_smoke":
            if (
                record.get("fresh_process_resume_claimed") is not False
                or record.get("snapshot_archive_raw_bytes_identical") is not True
                or record.get("archive_binding_semantics")
                != (
                    "byte-identical canonical v0.1.1 full snapshot containing the "
                    "generation-safe retired-entity archive; not a bare archive encoding"
                )
            ):
                raise ContractValidationError(
                    f"Checkpoint rank {rank} save-phase semantics differ"
                )
        elif (
            record.get("rng_restored_from_rank_shard") is not True
            or record.get("fresh_process_required") is not True
        ):
            raise ContractValidationError(
                f"Checkpoint rank {rank} fresh-load semantics differ"
            )
    exact_checkpoint_flags = {
        "native_sequence_uid_rewritten": False,
        "profile_state_restored_into_another_stream": False,
        "same_world_size": True,
        "publish_global_manifest_last": True,
        "sampler_state_restored_exactly": True,
        "ownership_state_restored_exactly": True,
    }
    for rank, record in enumerate(typed_records):
        for field, expected in exact_checkpoint_flags.items():
            if record.get(field) is not expected:
                raise ContractValidationError(
                    f"Checkpoint rank {rank} {field} differs from the exact policy"
                )
        for field in (
            "checkpoint_id",
            "manifest_relative_path",
            "manifest_sha256",
            "manifest_digest",
            "rank_shard_sha256",
            "restored_persistence_stream_key_sha256",
        ):
            value = record.get(field)
            if not isinstance(value, str) or not value:
                raise ContractValidationError(
                    f"Checkpoint rank {rank} {field} is malformed"
                )
        for field in (
            "manifest_sha256",
            "manifest_digest",
            "rank_shard_sha256",
            "restored_persistence_stream_key_sha256",
        ):
            if not _SHA256_RE.fullmatch(str(record[field])):
                raise ContractValidationError(
                    f"Checkpoint rank {rank} {field} is not SHA-256"
                )
        for field in ("rank_shard_size_bytes", "restored_persistence_stream_count"):
            value = record.get(field)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ContractValidationError(
                    f"Checkpoint rank {rank} {field} must be a positive integer"
                )
        mutable = record.get("mutable_model_state")
        if (
            not isinstance(mutable, Mapping)
            or set(mutable)
            != {
                "encoding",
                "included_key_count",
                "included_key_set_sha256",
                "excluded_reconstructible_frozen_parameter_key_count",
                "excluded_reconstructible_frozen_parameter_key_set_sha256",
                "excluded_reconstructible_nonpersistent_buffer_key_count",
                "excluded_reconstructible_nonpersistent_buffer_key_set_sha256",
                "logical_tensor_bytes",
                "rank_logical_bytes_maximum",
                "frozen_siglip_reconstruction_binding",
            }
            or mutable.get("encoding")
            != "all_trainable_parameters_plus_all_persistent_model_buffers_v1"
            or mutable.get("rank_logical_bytes_maximum") != 8 * 1024**3
            or any(
                isinstance(mutable.get(field), bool)
                or not isinstance(mutable.get(field), int)
                or int(mutable[field]) < 0
                for field in (
                    "included_key_count",
                    "excluded_reconstructible_frozen_parameter_key_count",
                    "excluded_reconstructible_nonpersistent_buffer_key_count",
                    "logical_tensor_bytes",
                )
            )
            or any(
                not isinstance(mutable.get(field), str)
                or not _SHA256_RE.fullmatch(str(mutable[field]))
                for field in (
                    "included_key_set_sha256",
                    "excluded_reconstructible_frozen_parameter_key_set_sha256",
                    "excluded_reconstructible_nonpersistent_buffer_key_set_sha256",
                )
            )
            or mutable.get("frozen_siglip_reconstruction_binding")
            != {
                "model_id": SIGLIP2_MODEL_ID,
                "revision": SIGLIP2_REVISION,
                "weight_sha256": SIGLIP2_WEIGHT_SHA256,
                "weight_size_bytes": SIGLIP2_WEIGHT_SIZE_BYTES,
            }
        ):
            raise ContractValidationError(
                f"Checkpoint rank {rank} mutable-model state is malformed"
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
        if len({_canonical_compact_bytes(value) for value in values}) != 1:
            raise ContractValidationError(
                f"Checkpoint rank records disagree on {field}"
            )
        consensus[field] = values[0]
    rank_rows: list[Mapping[str, object]] = []
    total_shard_bytes = total_snapshot_bytes = total_archive_bytes = 0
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
        expected_timing_fields = (
            {
                "snapshot_write_seconds",
                "archive_redundant_snapshot_write_seconds",
                "rank_shard_write_seconds",
                "global_manifest_publish_seconds_rank0",
                "collective_load_and_verify_seconds",
                "snapshot_and_archive_read_seconds",
                "excluded_from_primary_optimizer_throughput",
            }
            if phase == "save_half_then_same_process_serialization_round_trip_smoke"
            else {
                "collective_load_and_verify_seconds",
                "snapshot_and_archive_read_seconds",
                "excluded_from_primary_optimizer_throughput",
            }
        )
        expected_byte_fields = {
            "snapshot_bytes",
            "archive_redundant_snapshot_bytes",
            "rank_shard_file_bytes",
            "global_manifest_file_bytes",
            "byte_semantics",
        }
        if (
            set(timing) != expected_timing_fields
            or set(byte_counts) != expected_byte_fields
            or
            timing.get("excluded_from_primary_optimizer_throughput") is not True
            or byte_counts.get("byte_semantics")
            != "immutable_artifact_file_bytes_not_network_wire_bytes"
        ):
            raise ContractValidationError(
                "Checkpoint rank timing/byte semantics differ"
            )
        numeric_bytes = {
            field: byte_counts.get(field)
            for field in expected_byte_fields
            if field != "byte_semantics"
        }
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in numeric_bytes.values()
        ):
            raise ContractValidationError(
                "Checkpoint artifact byte counts must be strict positive integers"
            )
        shard_bytes = int(byte_counts["rank_shard_file_bytes"])
        snapshot_bytes = int(byte_counts["snapshot_bytes"])
        archive_bytes = int(byte_counts["archive_redundant_snapshot_bytes"])
        if min(shard_bytes, snapshot_bytes, archive_bytes) <= 0:
            raise ContractValidationError(
                "Checkpoint artifact byte counts must be positive"
            )
        if record.get("rank_shard_size_bytes") != shard_bytes:
            raise ContractValidationError(
                "Checkpoint rank shard result size differs from IO bytes"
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
        load_seconds = float(timing["collective_load_and_verify_seconds"])
        load_rate = record.get("collective_load_verify_rank_shard_bytes_per_second")
        if (
            isinstance(load_rate, bool)
            or not isinstance(load_rate, (int, float))
            or not math.isfinite(float(load_rate))
            or float(load_rate) <= 0.0
            or not math.isclose(
                float(load_rate),
                shard_bytes / max(load_seconds, 1.0e-12),
                rel_tol=1.0e-12,
                abs_tol=1.0e-12,
            )
        ):
            raise ContractValidationError(
                "Checkpoint collective-load byte rate is inconsistent"
            )
        if phase == "save_half_then_same_process_serialization_round_trip_smoke":
            write_seconds = float(timing["rank_shard_write_seconds"])
            write_rate = record.get("rank_shard_write_bytes_per_second")
            if (
                isinstance(write_rate, bool)
                or not isinstance(write_rate, (int, float))
                or not math.isfinite(float(write_rate))
                or float(write_rate) <= 0.0
                or not math.isclose(
                    float(write_rate),
                    shard_bytes / max(write_seconds, 1.0e-12),
                    rel_tol=1.0e-12,
                    abs_tol=1.0e-12,
                )
            ):
                raise ContractValidationError(
                    "Checkpoint rank-write byte rate is inconsistent"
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
            "byte_semantics": "actual_immutable_files; global_manifest_counted_once_v1",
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


def _validate_sampled_tensor_digest(value: object, *, label: str) -> None:
    """Validate the ordinary bounded tensor digest without trusting its digest."""

    expected_fields = {
        "policy_id",
        "values_per_tensor_maximum",
        "tensor_count",
        "digest",
        "records",
    }
    if not isinstance(value, Mapping) or set(value) != expected_fields:
        raise ContractValidationError(f"{label} sampled-tensor digest is not exact")
    records = value.get("records")
    if (
        value.get("policy_id")
        != "geoproof-m2e-sorted-parameter-prefix-suffix-v1"
        or value.get("values_per_tensor_maximum") != 64
        or not isinstance(records, list)
        or value.get("tensor_count") != len(records)
    ):
        raise ContractValidationError(f"{label} sampled-tensor policy differs")
    names: list[str] = []
    aggregate = hashlib.sha256()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping) or set(record) != {
            "name",
            "shape",
            "dtype",
            "sampled_value_count",
            "sample_sha256",
        }:
            raise ContractValidationError(f"{label} tensor record {index} is malformed")
        name = record.get("name")
        shape = record.get("shape")
        count = record.get("sampled_value_count")
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(shape, list)
            or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in shape)
            or not isinstance(record.get("dtype"), str)
            or not str(record["dtype"]).startswith("torch.")
            or isinstance(count, bool)
            or not isinstance(count, int)
            or not 0 <= count <= 64
            or not isinstance(record.get("sample_sha256"), str)
            or not _SHA256_RE.fullmatch(str(record["sample_sha256"]))
        ):
            raise ContractValidationError(f"{label} tensor record {index} is invalid")
        element_count = math.prod(shape)
        if count != min(64, element_count):
            raise ContractValidationError(f"{label} sampled tensor cardinality differs")
        names.append(name)
        encoded = _canonical_compact_bytes(record)
        aggregate.update(len(encoded).to_bytes(8, "big"))
        aggregate.update(encoded)
    if names != sorted(names) or len(names) != len(set(names)):
        raise ContractValidationError(f"{label} tensor records are not uniquely sorted")
    if value.get("digest") != aggregate.hexdigest():
        raise ContractValidationError(f"{label} sampled-tensor digest does not recompute")


def _validate_gradient_execution_evidence(
    rank_rows: Sequence[Mapping[str, Any]], *, world_size: int
) -> None:
    """Recompute the post-backward gradient/reachability evidence on every rank."""

    if len(rank_rows) != world_size:
        raise ContractValidationError("Gradient execution rank cardinality differs")
    gradient_digests: list[object] = []
    parameter_digests: list[object] = []
    consensus_diagnostics: list[object] = []
    consensus_routes: list[object] = []
    consensus_modules: list[object] = []
    consensus_reachability: list[object] = []
    known_objectives = set(FOUNDATION_OBJECTIVE_IDS)
    task_groups = {
        "detection_readout": {
            "world_detection",
            "learned_uncertainty_nll",
        },
        "semantic_readout": {"semantic_classification"},
        "tracking_readout": {"tracking_persistence"},
        "forecasting_readout": {"trajectory_forecasting"},
    }
    expected_collective_ids = [
        "objective_active_parameter_usage_union",
        "root_family_consensus",
        "objective_numerator_denominator_sum",
        "objective_valid_count_weight_consensus",
    ]
    channel_exposure_fields = {
        "sample": "sample_count",
        "camera": "camera_payload_count",
        "lidar": "lidar_payload_count",
        "trajectory": "trajectory_state_count",
        "map": "map_feature_record_count",
        "traffic_signal": "traffic_signal_record_count",
    }
    global_input_channel_record_counts = {
        channel: sum(
            int(row["input_exposure"][exposure_field])
            for row in rank_rows
            if isinstance(row.get("input_exposure"), Mapping)
        )
        for channel, exposure_field in channel_exposure_fields.items()
    }
    global_prior_state_sample_count = sum(
        boundary.get("prior_present") is True
        for row in rank_rows
        for boundary in row.get("sequence_state_boundaries", [])
        if isinstance(boundary, Mapping)
    )
    route_availability_by_rank: list[Mapping[str, object]] = []
    for rank, row in enumerate(rank_rows):
        exposure = row.get("input_exposure")
        if not isinstance(exposure, Mapping):
            raise ContractValidationError(
                f"Rank {rank} route input exposure is absent"
            )
        local_input_counts = {
            channel: int(exposure[exposure_field])
            for channel, exposure_field in channel_exposure_fields.items()
        }
        local_prior_count = sum(
            boundary.get("prior_present") is True
            for boundary in row.get("sequence_state_boundaries", [])
            if isinstance(boundary, Mapping)
        )
        availability = row.get("route_input_state_availability")
        if (
            not isinstance(availability, Mapping)
            or set(availability)
            != {
                "input_channel_record_counts",
                "prior_state_sample_count",
                "dynamic_evidence_count",
            }
            or availability.get("input_channel_record_counts")
            != local_input_counts
            or availability.get("prior_state_sample_count") != local_prior_count
            or isinstance(availability.get("dynamic_evidence_count"), bool)
            or not isinstance(availability.get("dynamic_evidence_count"), int)
            or int(availability["dynamic_evidence_count"]) < 0
            or (
                local_input_counts["sample"] == 0
                and availability.get("dynamic_evidence_count") != 0
            )
        ):
            raise ContractValidationError(
                f"Rank {rank} route input/state availability differs"
            )
        route_availability_by_rank.append(availability)
    global_dynamic_evidence_count = sum(
        int(row["dynamic_evidence_count"])
        for row in route_availability_by_rank
    )
    for rank, row in enumerate(rank_rows):
        gradient_digest = row.get("gradient_digest")
        parameter_digest = row.get("parameter_digest_after_step")
        _validate_sampled_tensor_digest(
            gradient_digest, label=f"Rank {rank} gradient"
        )
        _validate_sampled_tensor_digest(
            parameter_digest, label=f"Rank {rank} post-step parameter"
        )
        gradient_digests.append(gradient_digest)
        parameter_digests.append(parameter_digest)

        diagnostics = row.get("gradient_diagnostics")
        diagnostic_fields = {
            "rank",
            "world_size",
            "gradient_present_rank_count",
            "nonfinite_gradient_rank_count",
            "globally_unused_parameters",
            "partially_present_parameters",
            "nonfinite_parameters",
        }
        if not isinstance(diagnostics, Mapping) or set(diagnostics) != diagnostic_fields:
            raise ContractValidationError(f"Rank {rank} gradient diagnostics are not exact")
        present = diagnostics.get("gradient_present_rank_count")
        nonfinite = diagnostics.get("nonfinite_gradient_rank_count")
        if (
            diagnostics.get("rank") != rank
            or diagnostics.get("world_size") != world_size
            or not isinstance(present, Mapping)
            or not present
            or not isinstance(nonfinite, Mapping)
            or set(present) != set(nonfinite)
            or any(
                not isinstance(name, str)
                or not name
                or isinstance(count, bool)
                or not isinstance(count, int)
                or not 0 <= count <= world_size
                for name, count in present.items()
            )
            or any(
                isinstance(count, bool)
                or not isinstance(count, int)
                or count != 0
                for count in nonfinite.values()
            )
        ):
            raise ContractValidationError(f"Rank {rank} gradient diagnostics are invalid")
        unused = sorted(name for name, count in present.items() if count == 0)
        partial = sorted(name for name, count in present.items() if 0 < count < world_size)
        if (
            diagnostics.get("globally_unused_parameters") != unused
            or diagnostics.get("partially_present_parameters") != partial
            or diagnostics.get("nonfinite_parameters") != []
            or partial
        ):
            raise ContractValidationError(f"Rank {rank} gradient presence is inconsistent")
        consensus_diagnostics.append(
            {key: diagnostics[key] for key in diagnostic_fields - {"rank"}}
        )

        accounting = row.get("objective_accounting")
        active_objectives = sorted(
            objective_id
            for objective_id in FOUNDATION_OBJECTIVE_IDS
            if isinstance(accounting, Mapping)
            and isinstance(accounting.get(objective_id), Mapping)
            and accounting[objective_id].get("globally_active") is True
        )
        route = row.get("route_gradient_coverage")
        route_fields = {
            "root_type",
            "globally_active_objective_ids",
            "globally_inactive_objective_ids",
            "expected_active_task_head_groups",
            "global_input_channel_record_counts",
            "global_prior_state_sample_count",
            "global_dynamic_evidence_count",
            "route_inactive_allowed_prefixes",
            "input_and_state_inactive_allowed_prefixes",
            "data_dependent_inactive_allowed_prefixes",
            "objective_and_task_inactive_allowed_prefixes",
            "route_inactive_parameters",
            "unexpected_globally_unused_parameters",
            "partially_present_parameters",
            "per_step_required_positive_gradient_module_groups",
            "stage_required_positive_gradient_module_groups",
            "stage_aggregated_selection_dependent_gradient_module_groups",
            "policy",
        }
        expected_task_groups = [
            group for group, objectives in task_groups.items() if objectives & set(active_objectives)
        ]
        root_type = row.get("root_type")
        expected_route_prefixes = (
            ["local_encoders.trajectory.", "evidence_composer.trajectory."]
            if root_type == "cooperative_physical"
            else [
                "local_encoders.camera.",
                "local_encoders.lidar.",
                "evidence_composer.physical.",
            ]
        )
        channel_prefixes = {
            "camera": "local_encoders.camera.",
            "lidar": "local_encoders.lidar.",
            "trajectory": "local_encoders.trajectory.",
            "map": "local_encoders.map.",
            "traffic_signal": "local_encoders.traffic_signal.",
        }
        # The producer's context-memory projection is persisted state only:
        # current objectives do not consume it and serialized continuation
        # state cannot retain an autograd graph across optimizer steps.
        expected_conditional_prefixes = [
            "world_ledger.context_memory_update.",
            *(
                prefix
                for channel, prefix in channel_prefixes.items()
                if global_input_channel_record_counts[channel] == 0
            ),
        ]
        if global_prior_state_sample_count == 0:
            expected_conditional_prefixes.append("world_ledger.association.")
        if global_dynamic_evidence_count == 0:
            expected_conditional_prefixes.append("world_ledger.association.")
            expected_conditional_prefixes.append(
                "evidence_composer.physical.heads."
                if root_type == "cooperative_physical"
                else "evidence_composer.trajectory.temporal_heads."
            )
        if "semantic_classification" not in active_objectives:
            expected_conditional_prefixes.extend(
                (
                    ("evidence_composer.physical.heads.semantic.",)
                    if root_type == "cooperative_physical"
                    else (
                        "evidence_composer.trajectory.temporal_heads.semantic.",
                        "evidence_composer.trajectory.scene_heads.semantic.",
                    )
                )
            )
        elif root_type == "trajectory_native":
            expected_conditional_prefixes.append(
                "evidence_composer.trajectory.scene_heads.semantic."
            )
        if "learned_uncertainty_nll" not in active_objectives:
            expected_conditional_prefixes.extend(
                (
                    ("evidence_composer.physical.heads.uncertainty.",)
                    if root_type == "cooperative_physical"
                    else (
                        "evidence_composer.trajectory.temporal_heads.uncertainty.",
                        "evidence_composer.trajectory.scene_heads.uncertainty.",
                    )
                )
            )
        expected_data_dependent_prefixes = [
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
            expected_data_dependent_prefixes.append(
                "evidence_composer.physical.heads.semantic."
                if root_type == "cooperative_physical"
                else "evidence_composer.trajectory.temporal_heads.semantic."
            )
        if "masked_evidence_reconstruction" in active_objectives:
            expected_data_dependent_prefixes.append(
                "objectives.objectives.masked_evidence_reconstruction.geometry_decoder."
            )
        if "temporal_world_prediction" in active_objectives:
            expected_data_dependent_prefixes.extend(
                (
                    "objectives.objectives.temporal_world_prediction.precise_timing.",
                    "objectives.objectives.temporal_world_prediction.ordinal_timing.",
                    "objectives.objectives.temporal_world_prediction.geometry_predictor.",
                )
            )
        if "world_state_denoising" in active_objectives:
            expected_data_dependent_prefixes.append(
                "objectives.objectives.world_state_denoising.geometry_decoder."
            )
        expected_conditional_prefixes = list(
            dict.fromkeys(
                prefix
                for prefix in expected_conditional_prefixes
                if prefix not in expected_route_prefixes
            )
        )
        inactive_objective_prefixes = [
            f"objectives.objectives.{objective_id}."
            for objective_id in sorted(known_objectives - set(active_objectives))
        ]
        inactive_task_prefixes = [
            prefix
            for group, prefixes in {
                "detection_readout": (
                    "task_heads.objectness.",
                    "task_heads.center_residual.",
                    "task_heads.dimensions.",
                    "task_heads.orientation.",
                ),
                "semantic_readout": (
                    "task_heads.semantic_projection.",
                    "task_heads.semantic_classifier.",
                ),
                "tracking_readout": (
                    "task_heads.tracking_projection.",
                    "task_heads.persistence.",
                    "task_heads.lifecycle.",
                ),
                "forecasting_readout": (
                    "task_heads.time_basis_embedding.",
                    "task_heads.horizon_projection.",
                    "task_heads.forecast_decoder.",
                    "task_heads.trajectory_mode.",
                ),
            }.items()
            if group not in expected_task_groups
            for prefix in prefixes
        ]
        if not expected_task_groups:
            inactive_task_prefixes.append("task_heads.world_trunk.")
        expected_objective_task_prefixes = [
            *inactive_objective_prefixes,
            *inactive_task_prefixes,
        ]
        all_allowed_prefixes = (
            *expected_route_prefixes,
            *expected_conditional_prefixes,
            *expected_data_dependent_prefixes,
            *expected_objective_task_prefixes,
        )
        expected_inactive_parameters = [
            name
            for name in unused
            if any(name.startswith(prefix) for prefix in all_allowed_prefixes)
        ]
        if (
            not isinstance(route, Mapping)
            or set(route) != route_fields
            or route.get("root_type") != row.get("root_type")
            or route.get("globally_active_objective_ids") != active_objectives
            or route.get("globally_inactive_objective_ids")
            != sorted(known_objectives - set(active_objectives))
            or route.get("expected_active_task_head_groups") != expected_task_groups
            or route.get("global_input_channel_record_counts")
            != dict(sorted(global_input_channel_record_counts.items()))
            or route.get("global_prior_state_sample_count")
            != global_prior_state_sample_count
            or route.get("global_dynamic_evidence_count")
            != global_dynamic_evidence_count
            or route.get("route_inactive_allowed_prefixes")
            != expected_route_prefixes
            or route.get("input_and_state_inactive_allowed_prefixes")
            != expected_conditional_prefixes
            or route.get("data_dependent_inactive_allowed_prefixes")
            != expected_data_dependent_prefixes
            or route.get("objective_and_task_inactive_allowed_prefixes")
            != expected_objective_task_prefixes
            or route.get("route_inactive_parameters")
            != expected_inactive_parameters
            or route.get("unexpected_globally_unused_parameters") != []
            or route.get("partially_present_parameters") != []
            or route.get("per_step_required_positive_gradient_module_groups")
            != list(PER_STEP_REQUIRED_POSITIVE_GRADIENT_MODULE_GROUPS)
            or route.get("stage_required_positive_gradient_module_groups")
            != list(STAGE_REQUIRED_POSITIVE_GRADIENT_MODULE_GROUPS)
            or route.get(
                "stage_aggregated_selection_dependent_gradient_module_groups"
            )
            != list(STAGE_AGGREGATED_SELECTION_DEPENDENT_GRADIENT_MODULE_GROUPS)
            or route.get("policy")
            != "resolved_objective_root_input_prior_dynamic_persistence_selection_match_data_dependent_per_step_and_stage_gradient_groups_v9"
        ):
            raise ContractValidationError(f"Rank {rank} route gradient coverage differs")
        consensus_routes.append(route)

        modules = row.get("gradient_module_accounting")
        if not isinstance(modules, Mapping) or set(modules) != {
            "M2A",
            "M2B",
            "M2C",
            "task_heads",
            "objectives",
        }:
            raise ContractValidationError(f"Rank {rank} gradient module accounting differs")
        module_fields = {
            "gradient_tensor_count",
            "gradient_bytes",
            "parameters_without_materialized_gradient",
            "nonfinite_gradient_values",
            "gradient_l2_norm_fp32_accounting",
        }
        for module_name, module in modules.items():
            if not isinstance(module, Mapping) or set(module) != module_fields:
                raise ContractValidationError(
                    f"Rank {rank} {module_name} gradient accounting is not exact"
                )
            integer_fields = module_fields - {"gradient_l2_norm_fp32_accounting"}
            if any(
                isinstance(module[field], bool)
                or not isinstance(module[field], int)
                or int(module[field]) < 0
                for field in integer_fields
            ) or module.get("nonfinite_gradient_values") != 0:
                raise ContractValidationError(
                    f"Rank {rank} {module_name} gradient accounting is invalid"
                )
            norm = module.get("gradient_l2_norm_fp32_accounting")
            if (
                isinstance(norm, bool)
                or not isinstance(norm, (int, float))
                or not math.isfinite(float(norm))
                or float(norm) < 0.0
            ):
                raise ContractValidationError(
                    f"Rank {rank} {module_name} gradient norm is invalid"
                )
            if module_name in set(
                PER_STEP_REQUIRED_POSITIVE_GRADIENT_MODULE_GROUPS
            ) and (
                int(module["gradient_tensor_count"]) <= 0
                or int(module["gradient_bytes"]) <= 0
                or float(norm) <= 0.0
            ):
                raise ContractValidationError(
                    f"Rank {rank} active route lacks {module_name} gradient coverage"
                )
        consensus_modules.append(modules)

        reachability = row.get("active_graph_parameter_reachability")
        reachability_fields = {
            "canonical_rank_count_map_sha256",
            "trainable_parameter_tensor_count",
            "globally_reachable_parameter_tensor_count",
            "globally_unreachable_parameter_tensor_count",
            "active_rank_count_histogram",
            "module_tensor_count_summary",
            "bounded_name_sample",
            "reachable_parameters_have_all_rank_finite_gradient_presence",
            "unreachable_parameters_have_no_materialized_optimizer_gradient",
            "forward_objective_collectives",
            "full_parameter_name_map_repeated_in_step_artifact",
            "policy",
        }
        parameter_count = len(present)
        reachable_count = sum(int(value) > 0 for value in present.values())
        names = sorted(present)
        bounded = list(dict.fromkeys([*names[:8], *names[-8:]]))
        module_summary: dict[str, Counter[str]] = defaultdict(Counter)
        for name, count in present.items():
            module_name = name.split(".", 1)[0]
            module_summary[module_name]["parameter_tensor_count"] += 1
            module_summary[module_name][
                "globally_reachable_parameter_tensor_count"
                if int(count) > 0
                else "globally_unreachable_parameter_tensor_count"
            ] += 1
        collectives = (
            reachability.get("forward_objective_collectives")
            if isinstance(reachability, Mapping)
            else None
        )
        events = collectives.get("events") if isinstance(collectives, Mapping) else None
        active_rank_count_histogram = (
            reachability.get("active_rank_count_histogram")
            if isinstance(reachability, Mapping)
            else None
        )
        valid_histogram = isinstance(active_rank_count_histogram, Mapping)
        parsed_histogram: dict[int, int] = {}
        if valid_histogram:
            for raw_count, raw_frequency in active_rank_count_histogram.items():
                try:
                    count = int(raw_count)
                except (TypeError, ValueError):
                    valid_histogram = False
                    break
                if (
                    not isinstance(raw_count, str)
                    or raw_count != str(count)
                    or not 0 <= count <= world_size
                    or isinstance(raw_frequency, bool)
                    or not isinstance(raw_frequency, int)
                    or raw_frequency <= 0
                ):
                    valid_histogram = False
                    break
                parsed_histogram[count] = raw_frequency
        if valid_histogram:
            valid_histogram = (
                sum(parsed_histogram.values()) == parameter_count
                and parsed_histogram.get(0, 0) == parameter_count - reachable_count
                and sum(
                    frequency
                    for count, frequency in parsed_histogram.items()
                    if count > 0
                )
                == reachable_count
            )
        bounded_name_sample = (
            reachability.get("bounded_name_sample")
            if isinstance(reachability, Mapping)
            else None
        )
        valid_bounded_sample = (
            isinstance(bounded_name_sample, list)
            and len(bounded_name_sample) == len(bounded)
        )
        sampled_counts: Counter[int] = Counter()
        if valid_bounded_sample:
            for item, name in zip(bounded_name_sample, bounded, strict=True):
                count = item.get("active_rank_count") if isinstance(item, Mapping) else None
                if (
                    not isinstance(item, Mapping)
                    or set(item) != {"name", "active_rank_count"}
                    or item.get("name") != name
                    or isinstance(count, bool)
                    or not isinstance(count, int)
                    or not 0 <= count <= world_size
                    or (count > 0) != (int(present[name]) > 0)
                ):
                    valid_bounded_sample = False
                    break
                sampled_counts[count] += 1
        if valid_bounded_sample:
            valid_bounded_sample = all(
                sampled_frequency <= parsed_histogram.get(count, 0)
                for count, sampled_frequency in sampled_counts.items()
            )
        if (
            not isinstance(reachability, Mapping)
            or set(reachability) != reachability_fields
            or not isinstance(reachability.get("canonical_rank_count_map_sha256"), str)
            or _SHA256_RE.fullmatch(
                str(reachability.get("canonical_rank_count_map_sha256"))
            )
            is None
            or reachability.get("trainable_parameter_tensor_count") != parameter_count
            or reachability.get("globally_reachable_parameter_tensor_count") != reachable_count
            or reachability.get("globally_unreachable_parameter_tensor_count")
            != parameter_count - reachable_count
            or not valid_histogram
            or reachability.get("module_tensor_count_summary")
            != {
                name: dict(sorted(values.items()))
                for name, values in sorted(module_summary.items())
            }
            or not valid_bounded_sample
            or reachability.get("reachable_parameters_have_all_rank_finite_gradient_presence")
            is not True
            or reachability.get("unreachable_parameters_have_no_materialized_optimizer_gradient")
            is not True
            or reachability.get("full_parameter_name_map_repeated_in_step_artifact")
            is not False
            or reachability.get("policy")
            != "synchronized_exact_objective_graph_parameter_union_v1"
            or not isinstance(collectives, Mapping)
            or not isinstance(events, list)
            or [event.get("collective_id") for event in events if isinstance(event, Mapping)]
            != expected_collective_ids
        ):
            raise ContractValidationError(f"Rank {rank} active-graph reachability differs")
        event_fields = {
            "collective_id",
            "reduction",
            "dtype",
            "element_count",
            "payload_bytes_per_rank",
            "world_size",
            "executed",
            "host_blocking_seconds",
        }
        expected_payloads = [8 * parameter_count, 8, 28 * 4, 28 * 8]
        for event, expected_bytes in zip(events, expected_payloads, strict=True):
            if (
                not isinstance(event, Mapping)
                or set(event) != event_fields
                or event.get("reduction") != "sum"
                or event.get("world_size") != world_size
                or event.get("executed") is not (world_size > 1)
                or event.get("payload_bytes_per_rank") != expected_bytes
            ):
                raise ContractValidationError(
                    f"Rank {rank} forward collective accounting differs"
                )
            _nonnegative_finite_number(
                event.get("host_blocking_seconds"),
                label=f"Rank {rank} forward collective seconds",
            )
        if (
            collectives.get("executed_collective_call_count")
            != (4 if world_size > 1 else 0)
            or collectives.get("local_tensor_payload_bytes")
            != (sum(expected_payloads) if world_size > 1 else 0)
            or collectives.get("sum_host_blocking_seconds")
            != sum(float(event["host_blocking_seconds"]) for event in events if event["executed"])
            or collectives.get("enclosing_synchronized_forward_seconds")
            != row.get("timing_seconds", {}).get(
                "forward_including_global_objective_collectives"
            )
            or collectives.get("exclusive_collective_timing_available") is not False
        ):
            raise ContractValidationError(
                f"Rank {rank} forward collective summary differs"
            )
        consensus_reachability.append(
            {
                key: value
                for key, value in reachability.items()
                if key != "forward_objective_collectives"
            }
        )

    for label, values in (
        ("gradient digest", gradient_digests),
        ("parameter digest", parameter_digests),
        ("gradient diagnostics", consensus_diagnostics),
        ("route gradient coverage", consensus_routes),
        ("gradient module accounting", consensus_modules),
        ("active graph reachability", consensus_reachability),
    ):
        if any(value != values[0] for value in values[1:]):
            raise ContractValidationError(f"Rank {label} lacks exact consensus")


def _record_stage_gradient_module_coverage(
    rank_rows: Sequence[Mapping[str, Any]],
    stage_coverage: dict[str, set[str]],
) -> None:
    """Accumulate rank-consensus positive module coverage for one optimizer step."""

    if not rank_rows:
        raise ContractValidationError("Gradient stage coverage lacks rank rows")
    root_type = rank_rows[0].get("root_type")
    modules = rank_rows[0].get("gradient_module_accounting")
    if root_type not in {"cooperative_physical", "trajectory_native"} or not isinstance(
        modules, Mapping
    ):
        raise ContractValidationError("Gradient stage coverage evidence is malformed")
    positive = {
        module_name
        for module_name in STAGE_REQUIRED_POSITIVE_GRADIENT_MODULE_GROUPS
        if isinstance(modules.get(module_name), Mapping)
        and int(modules[module_name]["gradient_tensor_count"]) > 0
        and int(modules[module_name]["gradient_bytes"]) > 0
        and float(modules[module_name]["gradient_l2_norm_fp32_accounting"]) > 0.0
    }
    stage_coverage.setdefault(str(root_type), set()).update(positive)


def _require_stage_gradient_module_coverage(
    stage_coverage: Mapping[str, set[str]], executed_roots: Sequence[str]
) -> None:
    """Require every executed root to exercise M2A/M2B/M2C within the stage."""

    required = set(STAGE_REQUIRED_POSITIVE_GRADIENT_MODULE_GROUPS)
    roots = set(executed_roots)
    if not roots:
        raise ContractValidationError("Bounded stage executed no gradient-bearing root")
    for root_type in sorted(roots):
        missing = required - set(stage_coverage.get(root_type, set()))
        if missing:
            raise ContractValidationError(
                f"Bounded {root_type} stage lacks finite nonzero aggregate gradient "
                "coverage for required backbone module(s): "
                + ", ".join(sorted(missing))
            )


def _domain_digest(domain: str, payload: object) -> str:
    return hashlib.sha256(
        _canonical_compact_bytes({"domain": domain, "payload": payload})
    ).hexdigest()


def _validate_frozen_draw_sampler_and_seed(
    rank_rows: Sequence[Mapping[str, Any]],
    *,
    draw: object,
    world_size: int,
    per_rank_microbatch_size: int,
    last_batch_policy: str,
    ownership_state: Mapping[str, object],
) -> None:
    """Recompute the frozen draw, model seed, and sampler-plan policy surface."""

    if len(rank_rows) != world_size or not hasattr(draw, "draw_digest"):
        raise ContractValidationError("Frozen draw rank evidence is incomplete")
    component_id = str(getattr(draw, "component_id"))
    root_type = str(getattr(draw, "root_type").value)
    global_step = int(getattr(draw, "global_step"))
    anchors = [row.get("rank_independent_seed_anchor_sample_uid") for row in rank_rows]
    if any(anchor != anchors[0] for anchor in anchors[1:]):
        raise ContractValidationError("Rank-independent seed anchor lacks consensus")
    all_occurrences: list[tuple[str, Mapping[str, object], Mapping[str, object]]] = []
    for rank, row in enumerate(rank_rows):
        if (
            row.get("component_id") != component_id
            or row.get("root_type") != root_type
            or row.get("draw_digest") != getattr(draw, "draw_digest")
            or row.get("global_step") != global_step
        ):
            raise ContractValidationError(
                f"Rank {rank} component/root/draw differs from frozen scheduler"
            )
        samples = row.get("sample_uids")
        keys = row.get("persistence_stream_keys")
        boundaries = row.get("sequence_state_boundaries")
        if not isinstance(samples, list) or not isinstance(keys, list) or not isinstance(boundaries, list):
            raise ContractValidationError(f"Rank {rank} seed occurrence evidence is absent")
        for sample_uid, key, boundary in zip(samples, keys, boundaries, strict=True):
            if not isinstance(key, Mapping) or not isinstance(boundary, Mapping):
                raise ContractValidationError(f"Rank {rank} seed occurrence is malformed")
            all_occurrences.append((str(sample_uid), key, boundary))
    if not all_occurrences:
        raise ContractValidationError("Frozen global step has no sample occurrence")
    anchor_uid = min(value[0] for value in all_occurrences)
    anchor_rows = [value for value in all_occurrences if value[0] == anchor_uid]
    if len(anchor_rows) != 1 or anchors != [anchor_uid] * world_size:
        raise ContractValidationError("Rank-independent seed anchor is not exact")
    _, raw_key, boundary = anchor_rows[0]
    key = PersistenceStreamKey.from_payload(raw_key)
    sample = DistributedSampleRef(
        component_id=component_id,
        root_type=getattr(draw, "root_type"),
        dataset_id=key.dataset_id,
        product_id=key.product_id,
        observation_profile_id=key.observation_profile_id,
        split=key.split,
        sequence_uid=key.native_sequence_uid,
        sample_uid=anchor_uid,
        chronological_index=int(boundary["chronological_index"]),
    )
    expected_seed = deterministic_intervention_seed(
        base_seed=MIXTURE_SEED,
        draw=draw,
        sample=sample,
        intervention_id="m2e-training-mask-and-denoising",
    )
    if any(row.get("rank_independent_model_seed") != expected_seed for row in rank_rows):
        raise ContractValidationError("Rank-independent model seed differs from frozen input")

    owner_rows = ownership_state.get("stream_owners")
    if not isinstance(owner_rows, list):
        raise ContractValidationError("Sampler validation lacks stream-owner catalog")
    component_owner_rows = [
        item
        for item in owner_rows
        if isinstance(item, Mapping)
        and isinstance(item.get("persistence_stream_key"), Mapping)
        and item["persistence_stream_key"].get("training_component_id") == component_id
    ]
    expected_assignment_digest = _domain_digest(
        "geoproof.m2e.owner_assignment.v1", component_owner_rows
    )
    owner_sequence_counts = [0] * world_size
    for item in component_owner_rows:
        owner = item.get("owner_rank")
        if isinstance(owner, bool) or not isinstance(owner, int) or not 0 <= owner < world_size:
            raise ContractValidationError("Sampler owner catalog rank is malformed")
        owner_sequence_counts[owner] += 1
    diagnostics_rows: list[object] = []
    for rank, row in enumerate(rank_rows):
        diagnostics = row.get("sampler_diagnostics")
        if not isinstance(diagnostics, Mapping):
            raise ContractValidationError(f"Rank {rank} sampler diagnostics are absent")
        required = {
            "sampling_version",
            "sampling_policy_id",
            "component_id",
            "root_type",
            "global_step",
            "epoch",
            "world_size",
            "local_batch_size",
            "last_batch_policy",
            "catalog_sample_count",
            "catalog_sequence_count",
            "rank_owned_sample_counts",
            "rank_owned_sequence_counts",
            "rank_candidate_local_batch_counts",
            "rank_used_sample_counts",
            "rank_structural_tail_sample_counts",
            "rank_synchronization_drop_sample_counts",
            "rank_dropped_sample_counts",
            "synchronized_local_batch_count",
            "used_unique_sample_count",
            "dropped_unique_sample_count",
            "empty_owner_rank_count",
            "min_owned_samples",
            "max_owned_samples",
            "owned_sample_spread",
            "max_to_min_owned_sample_ratio",
            "catalog_digest",
            "owner_assignment_digest",
            "ordered_partition_digest",
            "used_sample_digest",
            "dropped_sample_digest",
            "plan_digest",
            "measured_performance",
        }
        uneven_fields = {
            "rank_empty_local_batch_counts",
            "empty_local_batch_occurrence_count",
            "active_local_batch_occurrence_count",
            "nominal_global_sample_count",
            "realized_global_sample_count",
            "active_rank_counts_by_occurrence",
            "empty_rank_counts_by_occurrence",
            "realized_global_sample_counts_by_occurrence",
        }
        expected_fields = required | (
            uneven_fields if last_batch_policy == UNEVEN_LAST_BATCH_POLICY else set()
        )
        if (
            set(diagnostics) != expected_fields
            or diagnostics.get("component_id") != component_id
            or diagnostics.get("root_type") != root_type
            or diagnostics.get("global_step") != global_step
            or diagnostics.get("epoch") != 0
            or diagnostics.get("world_size") != world_size
            or diagnostics.get("local_batch_size") != per_rank_microbatch_size
            or diagnostics.get("last_batch_policy") != last_batch_policy
            or diagnostics.get("catalog_sequence_count") != len(component_owner_rows)
            or diagnostics.get("rank_owned_sequence_counts") != owner_sequence_counts
            or diagnostics.get("owner_assignment_digest") != expected_assignment_digest
            or diagnostics.get("measured_performance") is not False
            or row.get("sampler_plan_digest") != diagnostics.get("plan_digest")
            or row.get("sampler_catalog_digest") != diagnostics.get("catalog_digest")
            or row.get("sampler_owner_assignment_digest")
            != diagnostics.get("owner_assignment_digest")
        ):
            raise ContractValidationError(f"Rank {rank} sampler diagnostics differ")
        plan_payload: dict[str, object] = {
            "sampling_version": diagnostics["sampling_version"],
            "sampling_policy_id": diagnostics["sampling_policy_id"],
            "draw_digest": getattr(draw, "draw_digest"),
            "component_id": component_id,
            "root_type": root_type,
            "epoch": 0,
            "world_size": world_size,
            "local_batch_size": per_rank_microbatch_size,
            "owner_seed": PERSISTENCE_OWNER_SEED,
            "order_seed": PERSISTENCE_ORDER_SEED,
            "last_batch_policy": last_batch_policy,
            "catalog_digest": diagnostics["catalog_digest"],
            "owner_assignment_digest": diagnostics["owner_assignment_digest"],
            "ordered_partition_digest": diagnostics["ordered_partition_digest"],
            "synchronized_local_batch_count": diagnostics["synchronized_local_batch_count"],
            "used_sample_digest": diagnostics["used_sample_digest"],
            "dropped_sample_digest": diagnostics["dropped_sample_digest"],
        }
        if last_batch_policy == UNEVEN_LAST_BATCH_POLICY:
            plan_payload.update(
                {
                    field: diagnostics[field]
                    for field in (
                        "rank_empty_local_batch_counts",
                        "empty_local_batch_occurrence_count",
                        "nominal_global_sample_count",
                        "realized_global_sample_count",
                        "active_rank_counts_by_occurrence",
                        "empty_rank_counts_by_occurrence",
                        "realized_global_sample_counts_by_occurrence",
                    )
                }
            )
        if diagnostics.get("plan_digest") != _domain_digest(
            "geoproof.m2e.rank_epoch_plan.v1", plan_payload
        ):
            raise ContractValidationError(f"Rank {rank} sampler plan digest differs")
        diagnostics_rows.append(diagnostics)
    if any(value != diagnostics_rows[0] for value in diagnostics_rows[1:]):
        raise ContractValidationError("Sampler diagnostics lack exact rank consensus")


def _validate_fixed_weight_objective_gradient_diagnostic(
    rank_rows: Sequence[Mapping[str, Any]],
    *,
    component_id: str,
    global_step: int,
    world_size: int,
    first_component_occurrence: bool,
) -> None:
    rows = [row.get("fixed_weight_objective_gradient_diagnostic") for row in rank_rows]
    if any(not isinstance(value, Mapping) for value in rows):
        raise ContractValidationError(
            "Fixed-weight objective-gradient diagnostic is absent"
        )
    typed = [value for value in rows if isinstance(value, Mapping)]
    if not first_component_occurrence:
        expected = {
            "status": "not_repeated_for_component",
            "component_id": component_id,
            "global_step": global_step,
            "frequency_policy": "first_executed_occurrence_per_component_v1",
            "excluded_from_primary_step_timing_and_scaling_throughput": True,
        }
        if any(dict(value) != expected for value in typed):
            raise ContractValidationError(
                "Repeated component objective-gradient diagnostic is not exact"
            )
        return
    expected_fields = {
        "policy",
        "shared_parameter_subset_scheme",
        "shared_parameter_names",
        "shared_parameter_tensor_count",
        "shared_parameter_element_count",
        "world_size",
        "active_by_objective",
        "zero_valid_by_objective",
        "weighted_loss_by_objective",
        "global_gradient_l2_norm_by_objective",
        "global_gradient_cosine_by_canonical_unordered_pair",
        "gradient_source",
        "optimizer_weights_changed",
        "component_id",
        "global_step",
        "global_valid_count_by_objective",
        "local_rank_empty",
        "frequency_policy",
        "diagnostic_total_seconds",
        "excluded_from_primary_step_timing_and_scaling_throughput",
        "post_optimizer_parameter_point",
        "model_training_mode_preserved",
        "rng_buffers_parameters_and_live_gradients_restored_or_unchanged",
        "controlled_conflict_gradient_probe",
    }
    expected_pairs = {
        f"{left}|{right}"
        for left_index, left in enumerate(FOUNDATION_OBJECTIVE_IDS)
        for right in FOUNDATION_OBJECTIVE_IDS[left_index + 1 :]
    }
    consensus_fields = expected_fields - {"local_rank_empty", "diagnostic_total_seconds"}
    first = typed[0]
    for rank, (value, step) in enumerate(zip(typed, rank_rows, strict=True)):
        accounting = step.get("objective_accounting")
        active = value.get("active_by_objective")
        zero = value.get("zero_valid_by_objective")
        weighted = value.get("weighted_loss_by_objective")
        valid = value.get("global_valid_count_by_objective")
        norms = value.get("global_gradient_l2_norm_by_objective")
        cosines = value.get("global_gradient_cosine_by_canonical_unordered_pair")
        controlled_conflict = value.get("controlled_conflict_gradient_probe")
        controlled_fields = {
            "policy",
            "objective_id",
            "validity_source",
            "fixture_semantics",
            "active_rank_count",
            "valid_relation_count",
            "global_mean_fixed_weight_loss",
            "global_world_embedding_input_gradient_l2_norm",
            "global_unsupported_objectness_input_gradient_l2_norm",
            "uses_post_optimizer_target_free_model_outputs",
            "synthetic_conflict_inserted_into_training_or_ledger",
            "optimizer_weights_changed",
            "finite_positive_loss_and_input_gradients",
        }
        expected_active_ranks = sum(
            not bool(rank_step.get("local_rank_empty")) for rank_step in rank_rows
        )
        if (
            set(value) != expected_fields
            or value.get("policy")
            != "fixed_configured_weight_ddp_corrected_shared_m2c_subset_v1"
            or value.get("shared_parameter_subset_scheme")
            != "pinned_association_update_context_m2c_layernorm_parameters_v1"
            or value.get("shared_parameter_names")
            != list(OBJECTIVE_GRADIENT_SHARED_PARAMETER_NAMES)
            or value.get("shared_parameter_tensor_count") != 6
            or isinstance(value.get("shared_parameter_element_count"), bool)
            or not isinstance(value.get("shared_parameter_element_count"), int)
            or int(value["shared_parameter_element_count"]) <= 0
            or value.get("world_size") != world_size
            or value.get("component_id") != component_id
            or value.get("global_step") != global_step
            or value.get("local_rank_empty") is not bool(step.get("local_rank_empty"))
            or value.get("frequency_policy")
            != "first_executed_occurrence_per_component_v1"
            or value.get("optimizer_weights_changed") is not False
            or value.get("excluded_from_primary_step_timing_and_scaling_throughput")
            is not True
            or value.get("post_optimizer_parameter_point") is not True
            or value.get("model_training_mode_preserved") is not True
            or value.get(
                "rng_buffers_parameters_and_live_gradients_restored_or_unchanged"
            )
            is not True
            or not isinstance(accounting, Mapping)
            or any(
                not isinstance(mapping, Mapping)
                or set(mapping) != set(FOUNDATION_OBJECTIVE_IDS)
                for mapping in (active, zero, weighted, valid, norms)
            )
            or not isinstance(cosines, Mapping)
            or set(cosines) != expected_pairs
            or not isinstance(controlled_conflict, Mapping)
            or set(controlled_conflict) != controlled_fields
            or controlled_conflict.get("policy")
            != "registry_authorized_controlled_conflict_gradient_probe_v1"
            or controlled_conflict.get("objective_id") != "conflict_preservation"
            or controlled_conflict.get("validity_source")
            != "controlled_fixture_or_native_conflict_valid"
            or controlled_conflict.get("fixture_semantics")
            != (
                "two_inside_margin_conflict_alternatives_plus_one_"
                "unsupported_capacity_v1"
            )
            or controlled_conflict.get("active_rank_count")
            != expected_active_ranks
            or controlled_conflict.get("valid_relation_count")
            != 2 * expected_active_ranks
            or controlled_conflict.get(
                "uses_post_optimizer_target_free_model_outputs"
            )
            is not True
            or controlled_conflict.get(
                "synthetic_conflict_inserted_into_training_or_ledger"
            )
            is not False
            or controlled_conflict.get("optimizer_weights_changed") is not False
            or controlled_conflict.get(
                "finite_positive_loss_and_input_gradients"
            )
            is not True
        ):
            raise ContractValidationError(
                f"Rank {rank} fixed-weight objective-gradient diagnostic differs"
            )
        _nonnegative_finite_number(
            value.get("diagnostic_total_seconds"),
            label=f"Rank {rank} objective-gradient diagnostic seconds",
        )
        for field in (
            "global_mean_fixed_weight_loss",
            "global_world_embedding_input_gradient_l2_norm",
            "global_unsupported_objectness_input_gradient_l2_norm",
        ):
            if (
                _nonnegative_finite_number(
                    controlled_conflict[field],
                    label=f"Rank {rank} controlled conflict {field}",
                )
                <= 0.0
            ):
                raise ContractValidationError(
                    f"Rank {rank} controlled conflict probe lacks positive coverage"
                )
        # This excluded diagnostic is intentionally evaluated after
        # optimizer.step(). Trajectory matching and hypothesis selection can
        # therefore change valid counts at the updated parameter point. Bind
        # the post-step maps internally; do not equate them to pre-step
        # objective accounting.
        for objective_id in FOUNDATION_OBJECTIVE_IDS:
            diagnostic_weighted = weighted[objective_id]
            diagnostic_valid = valid[objective_id]
            diagnostic_active = active[objective_id]
            diagnostic_zero = zero[objective_id]
            diagnostic_norm = norms[objective_id]
            if (
                isinstance(diagnostic_valid, bool)
                or not isinstance(diagnostic_valid, int)
                or diagnostic_valid < 0
                or not isinstance(diagnostic_active, bool)
                or not isinstance(diagnostic_zero, bool)
                or diagnostic_active is not (diagnostic_valid > 0)
                or diagnostic_zero is not (diagnostic_valid == 0)
                or isinstance(diagnostic_weighted, bool)
                or not isinstance(diagnostic_weighted, (int, float))
                or not math.isfinite(float(diagnostic_weighted))
                or (diagnostic_zero and float(diagnostic_weighted) != 0.0)
                or _nonnegative_finite_number(
                    diagnostic_norm,
                    label=f"Rank {rank} {objective_id} diagnostic gradient norm",
                )
                < 0.0
                or (diagnostic_zero and float(diagnostic_norm) != 0.0)
            ):
                raise ContractValidationError(
                    f"Rank {rank} fixed-weight objective-gradient maps differ"
                )
        if any(
            not math.isfinite(float(value)) or not -1.0 <= float(value) <= 1.0
            for value in cosines.values()
            if not isinstance(value, bool) and isinstance(value, (int, float))
        ) or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in cosines.values()
        ):
            raise ContractValidationError(
                f"Rank {rank} objective-gradient cosine evidence is invalid"
            )
        if any(value.get(field) != first.get(field) for field in consensus_fields):
            raise ContractValidationError(
                "Fixed-weight objective-gradient diagnostic lacks rank consensus"
            )


def _validate_selected_inventory_ownership_binding(
    persistence: Mapping[str, object],
    *,
    global_payload: Mapping[str, Any],
    rank_payloads: Sequence[Mapping[str, Any]],
) -> None:
    complete = persistence.get("complete_collision_census")
    selected_audit = persistence.get("selected_catalog_collision_audit")
    if not isinstance(complete, Mapping) or not isinstance(selected_audit, Mapping):
        raise ContractValidationError(
            "Selected-catalog persistence evidence is unavailable"
        )
    selected_census = selected_audit.get("complete_component_collision_census")
    complete_inventories = complete.get("component_inventory_summaries")
    selected_inventories = (
        selected_census.get("component_inventory_summaries")
        if isinstance(selected_census, Mapping)
        else None
    )
    if not isinstance(complete_inventories, list) or not isinstance(
        selected_inventories, list
    ):
        raise ContractValidationError(
            "Selected-catalog inventory evidence is unavailable"
        )
    complete_by_component = {
        str(row["component_id"]): row
        for row in complete_inventories
        if isinstance(row, Mapping) and isinstance(row.get("component_id"), str)
    }
    selected_by_component = {
        str(row["component_id"]): row
        for row in selected_inventories
        if isinstance(row, Mapping) and isinstance(row.get("component_id"), str)
    }
    selected_component_ids = sorted(selected_by_component)
    if len(selected_by_component) != len(selected_inventories):
        raise ContractValidationError(
            "Selected-catalog inventory component set is not exact"
        )

    for payload in (global_payload, *rank_payloads):
        mixture = payload.get("mixture_schedule_evidence")
        if (
            not isinstance(mixture, Mapping)
            or mixture.get("selected_catalog_collision_audit") != selected_audit
        ):
            raise ContractValidationError(
                "Selected-catalog audit differs from the executed mixture evidence "
                f"for {payload.get('artifact_kind')} rank {payload.get('rank')}: "
                f"persistence={_canonical_compact_sha256(selected_audit)} "
                f"mixture={_canonical_compact_sha256(mixture.get('selected_catalog_collision_audit')) if isinstance(mixture, Mapping) else 'absent'}"
            )

    ownership_states = [
        payload.get("final_ownership_state") for payload in rank_payloads
    ]
    if (
        not ownership_states
        or any(not isinstance(state, Mapping) for state in ownership_states)
        or any(state != ownership_states[0] for state in ownership_states[1:])
    ):
        raise ContractValidationError(
            "Selected-catalog ownership state lacks exact rank consensus"
        )
    ownership = ownership_states[0]
    assert isinstance(ownership, Mapping)
    catalog_digests = ownership.get("catalog_digests")
    raw_owner_rows = ownership.get("stream_owners")
    if (
        not isinstance(catalog_digests, Mapping)
        or sorted(catalog_digests) != selected_component_ids
        or not isinstance(raw_owner_rows, list)
    ):
        raise ContractValidationError(
            "Selected-catalog ownership inventory differs"
        )
    native_uids_by_component: dict[str, set[str]] = defaultdict(set)
    for raw in raw_owner_rows:
        if not isinstance(raw, Mapping):
            raise ContractValidationError(
                "Selected-catalog owner row is malformed"
            )
        key = PersistenceStreamKey.from_payload(raw.get("persistence_stream_key"))
        if key.training_component_id not in selected_by_component:
            raise ContractValidationError(
                "Selected-catalog owner row names an unselected component"
            )
        native_uids_by_component[key.training_component_id].add(
            key.native_sequence_uid
        )

    for rank, payload in enumerate(rank_payloads):
        catalogs = payload.get("catalogs")
        if not isinstance(catalogs, Mapping) or sorted(catalogs) != selected_component_ids:
            raise ContractValidationError(
                f"Rank {rank} selected catalog set differs from collision evidence"
            )

    for component_id, inventory in selected_by_component.items():
        complete_inventory = complete_by_component[component_id]
        is_bounded = (
            inventory.get("native_sequence_count")
            != complete_inventory.get("native_sequence_count")
            or inventory.get("native_sequence_uid_canonical_sha256")
            != complete_inventory.get("native_sequence_uid_canonical_sha256")
        )
        if not is_bounded:
            continue
        native_uids = sorted(native_uids_by_component.get(component_id, set()))
        if (
            inventory.get("native_sequence_count") != len(native_uids)
            or inventory.get("native_sequence_uid_canonical_sha256")
            != _canonical_compact_sha256(native_uids)
        ):
            raise ContractValidationError(
                f"Selected-catalog inventory {component_id} differs from ownership"
            )
        for rank, payload in enumerate(rank_payloads):
            catalogs = payload["catalogs"]
            preparation = catalogs.get(component_id)
            if (
                not isinstance(preparation, Mapping)
                or preparation.get("global_catalog_sequence_count")
                != len(native_uids)
            ):
                raise ContractValidationError(
                    f"Rank {rank} selected catalog {component_id} count differs"
                )

def _validate_stability_restart_lineage(
    payloads: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    phase_count: int,
    contract_steps: int,
    rank_payloads: Sequence[Mapping[str, Any]],
    global_payload: Mapping[str, Any],
) -> Mapping[str, object] | None:
    """Bind logical N-step evidence to work executed by this OS process."""

    physical_counts = [
        payload.get("physical_optimizer_steps_executed_this_process")
        for payload in payloads
    ]
    lineages = [payload.get("stability_restart_lineage") for payload in payloads]
    if mode != "stability":
        if physical_counts != [phase_count] * len(payloads) or any(
            lineage is not None for lineage in lineages
        ):
            raise ContractValidationError(
                "Non-stability physical execution/restart evidence differs"
            )
        return None

    lineage = lineages[0]
    lineage_fields = {
        "resumed",
        "process_start_global_step",
        "process_end_global_step",
        "checkpoint_interval_steps",
        "checkpoint_root_policy",
        "checkpoint_root_repository_relative_path",
        "process_start_state_boundaries_by_rank",
        "retained_checkpoints",
        "resumed_checkpoint",
    }
    state_fields = {
        "full_trainable_state_digest",
        "full_checkpoint_model_state_digest",
        "full_optimizer_state_digest",
        "scheduler_state",
        "rank_local_rng_state_digest",
        "sampler_state_sha256",
        "ownership_state_sha256",
        "persistence_state_cache_sha256",
    }
    if (
        not isinstance(lineage, Mapping)
        or set(lineage) != lineage_fields
        or any(value != lineage for value in lineages[1:])
    ):
        raise ContractValidationError(
            "Stability restart lineage lacks exact artifact consensus"
        )
    start = lineage.get("process_start_global_step")
    end = lineage.get("process_end_global_step")
    resumed = lineage.get("resumed")
    state_boundaries = lineage.get("process_start_state_boundaries_by_rank")
    if (
        isinstance(start, bool)
        or not isinstance(start, int)
        or isinstance(end, bool)
        or not isinstance(end, int)
        or not 0 <= start <= end == contract_steps
        or resumed is not (start > 0)
        or physical_counts != [end - start] * len(payloads)
        or lineage.get("checkpoint_interval_steps")
        != STABILITY_CHECKPOINT_INTERVAL_STEPS
        or lineage.get("checkpoint_root_policy")
        != STABILITY_CHECKPOINT_ROOT_POLICY_ID
        or not isinstance(state_boundaries, list)
        or len(state_boundaries) != len(rank_payloads)
        or any(
            not isinstance(state_boundary, Mapping)
            or set(state_boundary) != state_fields
            for state_boundary in state_boundaries
        )
    ):
        raise ContractValidationError(
            "Stability physical execution boundary is malformed"
        )
    for state_boundary in state_boundaries:
        assert isinstance(state_boundary, Mapping)
        for field in (
            "full_trainable_state_digest",
            "full_checkpoint_model_state_digest",
            "full_optimizer_state_digest",
        ):
            value = state_boundary.get(field)
            if (
                not isinstance(value, Mapping)
                or not _SHA256_RE.fullmatch(
                    str(value.get("canonical_sha256", ""))
                )
            ):
                raise ContractValidationError(
                    "Stability process-start full-state digest is malformed"
                )
        rng_digest = state_boundary.get("rank_local_rng_state_digest")
        if (
            not isinstance(state_boundary.get("scheduler_state"), Mapping)
            or not isinstance(rng_digest, Mapping)
            or rng_digest.get("scheme")
            != DISTRIBUTED_RANK_LOCAL_RNG_DIGEST_SCHEME
            or not _SHA256_RE.fullmatch(str(rng_digest.get("digest", "")))
            or any(
                not _SHA256_RE.fullmatch(str(state_boundary.get(field, "")))
                for field in (
                    "sampler_state_sha256",
                    "ownership_state_sha256",
                    "persistence_state_cache_sha256",
                )
            )
        ):
            raise ContractValidationError(
                "Stability process-start scheduler/RNG evidence is malformed"
            )
    final_rank_local_rng = [
        payload.get("final_rank_local_rng_state_digest")
        for payload in rank_payloads
    ]
    if (
        global_payload.get("final_rank_local_rng_state_digest_by_rank")
        != final_rank_local_rng
        or any(
            not isinstance(value, Mapping)
            or value.get("scheme")
            != DISTRIBUTED_RANK_LOCAL_RNG_DIGEST_SCHEME
            or not _SHA256_RE.fullmatch(str(value.get("digest", "")))
            for value in final_rank_local_rng
        )
    ):
        raise ContractValidationError(
            "Stability final rank-local RNG evidence is malformed"
        )

    root_relative = lineage.get("checkpoint_root_repository_relative_path")
    if not isinstance(root_relative, str):
        raise ContractValidationError("Stability checkpoint root path is absent")
    _validate_relative_identity(root_relative)
    if ":" in root_relative.split("/", 1)[0]:
        raise ContractValidationError("Stability checkpoint root path is not canonical")

    retained = lineage.get("retained_checkpoints")
    retained_fields = {
        "completed_global_steps",
        "checkpoint_id",
        "manifest_relative_path",
        "manifest_sha256",
        "roles",
    }
    allowed_roles = {"active_restart_source", "latest_complete"}
    expected_retained_count = 1 if start in {0, end} else 2
    if (
        not isinstance(retained, list)
        or len(retained) != expected_retained_count
        or any(not isinstance(row, Mapping) or set(row) != retained_fields for row in retained)
        or any(
            isinstance(row.get("completed_global_steps"), bool)
            or not isinstance(row.get("completed_global_steps"), int)
            or not 0 <= int(row["completed_global_steps"]) <= end
            or not isinstance(row.get("checkpoint_id"), str)
            or not row.get("checkpoint_id")
            or row.get("manifest_relative_path")
            != f"manifests/{row.get('checkpoint_id')}.json"
            or not _SHA256_RE.fullmatch(str(row.get("manifest_sha256", "")))
            or not isinstance(row.get("roles"), list)
            or row["roles"] != sorted(set(row["roles"]))
            or not row["roles"]
            or not set(row["roles"]).issubset(allowed_roles)
            for row in retained
        )
        or retained != sorted(
            retained,
            key=lambda row: (
                int(row["completed_global_steps"]),
                str(row["checkpoint_id"]),
            ),
        )
    ):
        raise ContractValidationError(
            "Stability retained-checkpoint lineage is malformed"
        )
    latest_rows = [row for row in retained if "latest_complete" in row["roles"]]
    source_rows = [
        row for row in retained if "active_restart_source" in row["roles"]
    ]
    if (
        len(latest_rows) != 1
        or latest_rows[0]["completed_global_steps"] != end
        or (start == 0 and source_rows)
        or (start > 0 and len(source_rows) != 1)
        or (start > 0 and source_rows[0]["completed_global_steps"] != start)
    ):
        raise ContractValidationError(
            "Stability retained-checkpoint roles differ from execution"
        )

    checkpoint = lineage.get("resumed_checkpoint")
    if start == 0:
        if checkpoint is not None:
            raise ContractValidationError(
                "Fresh stability run unexpectedly binds a resumed checkpoint"
            )
        for rank, (state_boundary, rank_payload) in enumerate(
            zip(state_boundaries, rank_payloads, strict=True)
        ):
            expected_initial = {
                "full_trainable_state_digest": rank_payload.get(
                    "initial_full_trainable_state_digest"
                ),
                "full_checkpoint_model_state_digest": rank_payload.get(
                    "initial_full_checkpoint_model_state_digest"
                ),
                "full_optimizer_state_digest": rank_payload.get(
                    "initial_full_optimizer_state_digest"
                ),
                "scheduler_state": rank_payload.get("initial_scheduler_state"),
            }
            if any(
                state_boundary.get(field) != value
                for field, value in expected_initial.items()
            ) or state_boundary.get("sampler_state_sha256") != (
                _canonical_compact_sha256(rank_payload.get("initial_sampler_state"))
            ) or state_boundary.get("ownership_state_sha256") != (
                _canonical_compact_sha256(rank_payload.get("final_ownership_state"))
            ) or state_boundary.get("persistence_state_cache_sha256") != (
                _canonical_compact_sha256([])
            ):
                raise ContractValidationError(
                    f"Fresh stability process-start state differs for rank {rank}"
                )
        global_fields = {
            "full_trainable_state_digest": global_payload.get(
                "initial_full_trainable_state_digest_by_rank"
            ),
            "full_checkpoint_model_state_digest": global_payload.get(
                "initial_full_checkpoint_model_state_digest_by_rank"
            ),
            "full_optimizer_state_digest": global_payload.get(
                "initial_full_optimizer_state_digest_by_rank"
            ),
            "scheduler_state": global_payload.get("initial_scheduler_state_by_rank"),
        }
        if any(
            values
            != [state_boundary[field] for state_boundary in state_boundaries]
            for field, values in global_fields.items()
        ):
            raise ContractValidationError(
                "Fresh stability process-start state differs from global evidence"
            )
        return lineage

    checkpoint_fields = {
        "checkpoint_root_repository_relative_path",
        "completed_global_steps",
        "checkpoint_id",
        "manifest_relative_path",
        "manifest_sha256",
        "saved_topology",
        "migration_attestation",
    }
    if (
        not isinstance(checkpoint, Mapping)
        or set(checkpoint) != checkpoint_fields
        or checkpoint.get("completed_global_steps") != start
        or not isinstance(checkpoint.get("checkpoint_id"), str)
        or not checkpoint.get("checkpoint_id")
        or not isinstance(checkpoint.get("saved_topology"), Mapping)
        or not _SHA256_RE.fullmatch(str(checkpoint.get("manifest_sha256", "")))
        or checkpoint.get("checkpoint_root_repository_relative_path")
        != root_relative
    ):
        raise ContractValidationError(
            "Stability resumed-checkpoint lineage is malformed"
        )
    for field in (
        "checkpoint_root_repository_relative_path",
        "manifest_relative_path",
    ):
        value = checkpoint.get(field)
        if not isinstance(value, str):
            raise ContractValidationError(
                "Stability resumed-checkpoint path is absent"
            )
        _validate_relative_identity(value)
        if ":" in value.split("/", 1)[0]:
            raise ContractValidationError(
                "Stability resumed-checkpoint path is not canonical"
            )
    migration = checkpoint.get("migration_attestation")
    migrated = "-migrated-" in str(checkpoint["checkpoint_id"])
    if (migrated and not isinstance(migration, Mapping)) or (
        not migrated and migration is not None
    ):
        raise ContractValidationError(
            "Stability migrated-checkpoint attestation presence differs"
        )
    source_row = source_rows[0]
    if any(
        source_row[field] != checkpoint[field]
        for field in (
            "completed_global_steps",
            "checkpoint_id",
            "manifest_relative_path",
            "manifest_sha256",
        )
    ):
        raise ContractValidationError(
            "Stability active restart source differs from checkpoint lineage"
        )
    return lineage


def _validate_global_rank_step_reconciliation(
    global_payloads: Sequence[Mapping[str, Any]],
    rank_payloads: Sequence[Mapping[str, Any]],
    *,
    topology_payload: Mapping[str, Any],
    world_size: int,
    nominal_global_batch_capacity: int,
    per_rank_microbatch_size: int,
    last_batch_policy: str,
    root_family: str,
    mode: str,
    resume_phase: str | None,
) -> None:
    """Rebuild security-critical global step facts from immutable rank artifacts."""

    if len(global_payloads) != 1 or len(rank_payloads) != world_size:
        raise ContractValidationError(
            "M2E step reconciliation requires one global and every rank artifact"
        )
    persistence = rank_payloads[0].get("persistence_stream_evidence")
    if not isinstance(persistence, Mapping):
        raise ContractValidationError(
            "Rank artifacts lack persistence-stream evidence"
        )
    _validate_selected_inventory_ownership_binding(
        persistence,
        global_payload=global_payloads[0],
        rank_payloads=rank_payloads,
    )
    global_steps = global_payloads[0].get("global_step_records")
    if not isinstance(global_steps, list) or not global_steps:
        raise ContractValidationError("Global optimizer-step records are absent")
    if root_family not in {"physical", "trajectory", "mixed"}:
        raise ContractValidationError("M2E step reconciliation root family is invalid")
    frozen_component_bindings = _frozen_component_bindings()
    rank_step_lists: list[list[object]] = []
    component_bindings_by_rank: list[dict[str, Mapping[str, object]]] = []
    persistence_cursors_by_rank: list[dict[str, int]] = []
    persistence_current_cursors_by_rank: list[dict[str, int]] = []
    for rank, payload in enumerate(rank_payloads):
        if payload.get("rank") != rank:
            raise ContractValidationError(
                "Rank artifact order differs from its declared rank identity"
            )
        steps = payload.get("steps")
        if not isinstance(steps, list) or len(steps) != len(global_steps):
            raise ContractValidationError(
                f"Rank {rank} optimizer-step records are absent or incomplete"
            )
        rank_step_lists.append(steps)
        persistence_cursors_by_rank.append(
            _initial_sampler_stream_cursors(
                payload.get("initial_sampler_state"),
                rank=rank,
                resume_phase=resume_phase,
            )
        )
        initial_sampler = payload.get("initial_sampler_state")
        persistence_current_cursors_by_rank.append(
            {
                cursor.persistence_stream_key.canonical_json(): cursor.current_cursor
                for cursor in (
                    PersistenceStreamCursor.from_payload(raw)
                    for raw in (
                        initial_sampler.get("stream_cursors", [])
                        if isinstance(initial_sampler, Mapping)
                        else []
                    )
                )
            }
        )
        persistence = payload.get("persistence_stream_evidence")
        bindings = (
            persistence.get("component_profile_bindings")
            if isinstance(persistence, Mapping)
            else None
        )
        if not isinstance(bindings, list) or not bindings:
            raise ContractValidationError(
                f"Rank {rank} component/profile persistence bindings are absent"
            )
        by_component: dict[str, Mapping[str, object]] = {}
        for binding in bindings:
            component_id = (
                binding.get("training_component_id")
                if isinstance(binding, Mapping)
                else None
            )
            if (
                not isinstance(component_id, str)
                or not component_id
                or component_id in by_component
            ):
                raise ContractValidationError(
                    f"Rank {rank} component/profile persistence binding is ambiguous"
                )
            by_component[component_id] = binding
        component_bindings_by_rank.append(by_component)

    ownership_states = [
        payload.get("final_ownership_state") for payload in rank_payloads
    ]
    if any(value != ownership_states[0] for value in ownership_states[1:]):
        raise ContractValidationError(
            "Final persistence-stream ownership state lacks rank consensus"
        )
    _validate_candidate_a_identity(rank_payloads)

    global_payload = global_payloads[0]
    phase_count = global_payload.get("optimizer_steps_executed")
    contracts = [payload.get("contract") for payload in rank_payloads]
    if (
        isinstance(phase_count, bool)
        or not isinstance(phase_count, int)
        or len(global_steps) != phase_count
        or any(not isinstance(contract, Mapping) for contract in contracts)
    ):
        raise ContractValidationError(
            "Optimizer phase step-list cardinality differs from artifact contract"
        )
    contract_steps = int(contracts[0]["optimizer_steps"])
    expected_model_mode = (
        "equivalence_only_eval_no_dropout_with_gradients_v1"
        if contracts[0].get("mode") in {"reference", "equivalence"}
        else "normal_train_mode_v1"
    )
    rank_model_modes = [payload.get("model_mode_policy") for payload in rank_payloads]
    if (
        rank_model_modes != [expected_model_mode] * world_size
        or global_payload.get("model_mode_policy") != expected_model_mode
    ):
        raise ContractValidationError(
            "Model-mode policy differs from the exact execution mode"
        )
    split = max(1, contract_steps // 2)
    expected_start, expected_end = {
        None: (0, contract_steps),
        "uninterrupted": (0, contract_steps),
        "save_half": (0, split),
        "load_half": (split, contract_steps),
    }[resume_phase]
    scheduler_draws = TypedRootMixtureScheduler.from_config(
        FROZEN_MIXTURE_PATH,
        deterministic_seed=MIXTURE_SEED,
    )
    mode = str(contracts[0]["mode"])
    eligible_component_ids = {
        "physical": (
            "opv2v_multimodal_train",
        )
        if mode in {"reference", "equivalence", "resume"}
        else ("dair_c_multimodal_train",),
        "trajectory": ("tfd_single_infrastructure_train",),
        "mixed": tuple(frozen_component_bindings),
    }[root_family]
    expected_draws = tuple(
        draw_global_component(
            scheduler_draws,
            step,
            eligible_component_ids=eligible_component_ids,
        )
        for step in range(contract_steps)
    )
    if (
        phase_count != expected_end - expected_start
        or any(contract != contracts[0] for contract in contracts[1:])
        or any(
            payload.get("optimizer_steps_executed_this_launch") != phase_count
            or payload.get("optimizer_progress_after_launch") != expected_end
            for payload in [global_payload, *rank_payloads]
        )
    ):
        raise ContractValidationError(
            "Optimizer phase launch/progress evidence differs from exact range"
        )
    _validate_stability_restart_lineage(
        [global_payload, *rank_payloads],
        mode=mode,
        phase_count=phase_count,
        contract_steps=contract_steps,
        rank_payloads=rank_payloads,
        global_payload=global_payload,
    )
    _validate_scheduler_identity(
        rank_payloads,
        rank_step_lists,
        expected_end=expected_end,
    )
    initial_steps = [
        state.get("next_global_step") if isinstance(state, Mapping) else None
        for state in (
            payload.get("initial_sampler_state") for payload in rank_payloads
        )
    ]
    if initial_steps != [expected_start] * world_size:
        raise ContractValidationError(
            "Initial sampler progress differs from optimizer phase boundary"
        )
    if [row.get("global_step") for row in global_steps if isinstance(row, Mapping)] != list(
        range(expected_start, expected_end)
    ):
        raise ContractValidationError(
            "Global optimizer-step range differs from exact resume phase"
        )
    expected_policy = (
        UNEVEN_LAST_BATCH_POLICY
        if root_family == "mixed"
        else "drop_synchronized_unique_tail_v1"
    )
    if (
        last_batch_policy != expected_policy
        or (root_family == "mixed" and per_rank_microbatch_size != 1)
    ):
        raise ContractValidationError(
            "Last-batch policy/microbatch differs from frozen root-family contract"
        )

    # The producer executes one synchronized optimizer/scheduler transition on
    # every rank.  These small state projections therefore have exact rank
    # consensus; retaining only a global rank array without checking consensus
    # would allow a self-consistent but scientifically divergent rank payload.
    for rank_field in ("scheduler_state", "learning_rates"):
        for step_index in range(len(global_steps)):
            values = [
                steps[step_index].get(rank_field)
                for steps in rank_step_lists
                if isinstance(steps[step_index], Mapping)
            ]
            if len(values) != world_size or any(
                value != values[0] for value in values[1:]
            ):
                raise ContractValidationError(
                    f"Rank optimizer-step {rank_field} lacks exact consensus"
                )
    final_scalar_bindings = {
        "initial_parameter_digest": "initial_parameter_digest",
        "final_parameter_digest": "final_parameter_digest",
    }
    for global_field, rank_field in final_scalar_bindings.items():
        if global_field not in global_payload and not any(
            rank_field in payload for payload in rank_payloads
        ):
            continue
        values = [payload.get(rank_field) for payload in rank_payloads]
        if (
            any(value != values[0] for value in values[1:])
            or global_payload.get(global_field) != values[0]
        ):
            raise ContractValidationError(
                f"Global {global_field} differs from rank artifacts"
            )
    if "final_parameter_numeric_summary" in global_payload or any(
        "final_parameter_numeric_summary" in payload for payload in rank_payloads
    ):
        rank_values = [
            payload.get("final_parameter_numeric_summary") for payload in rank_payloads
        ]
        if global_payload.get("final_parameter_numeric_summary") != rank_values[0]:
            raise ContractValidationError(
                "Global final parameter numeric summary differs from rank 0"
            )
    final_array_bindings = {
        "initial_sampler_state_by_rank": "initial_sampler_state",
        "initial_full_trainable_state_digest_by_rank": (
            "initial_full_trainable_state_digest"
        ),
        "initial_full_checkpoint_model_state_digest_by_rank": (
            "initial_full_checkpoint_model_state_digest"
        ),
        "initial_full_optimizer_state_digest_by_rank": (
            "initial_full_optimizer_state_digest"
        ),
        "initial_scheduler_state_by_rank": "initial_scheduler_state",
        "initial_rng_state_by_rank": "initial_rng_state",
        "initial_rank_local_rng_state_digest_by_rank": (
            "initial_rank_local_rng_state_digest"
        ),
        "final_optimizer_state_summary_by_rank": "final_optimizer_state_summary",
        "final_full_trainable_state_digest_by_rank": (
            "final_full_trainable_state_digest"
        ),
        "final_full_checkpoint_model_state_digest_by_rank": (
            "final_full_checkpoint_model_state_digest"
        ),
        "final_full_optimizer_state_digest_by_rank": (
            "final_full_optimizer_state_digest"
        ),
        "final_scheduler_state_by_rank": "final_scheduler_state",
        "final_sequence_state_cache_by_rank": "final_sequence_state_cache",
        "final_rng_state_by_rank": "final_rng_state",
        "final_rank_local_rng_state_digest_by_rank": (
            "final_rank_local_rng_state_digest"
        ),
        "final_sampler_state_by_rank": "final_sampler_state",
        "final_ownership_state_by_rank": "final_ownership_state",
    }
    required_complete_state_arrays = {
        "initial_full_trainable_state_digest_by_rank",
        "initial_full_checkpoint_model_state_digest_by_rank",
        "initial_full_optimizer_state_digest_by_rank",
        "initial_scheduler_state_by_rank",
        "initial_rng_state_by_rank",
        "initial_rank_local_rng_state_digest_by_rank",
        "final_full_trainable_state_digest_by_rank",
        "final_full_checkpoint_model_state_digest_by_rank",
        "final_full_optimizer_state_digest_by_rank",
        "final_scheduler_state_by_rank",
        "final_rng_state_by_rank",
        "final_rank_local_rng_state_digest_by_rank",
    }
    for global_field, rank_field in final_array_bindings.items():
        if global_field not in required_complete_state_arrays and global_field not in global_payload and not any(
            rank_field in payload for payload in rank_payloads
        ):
            continue
        expected = [payload.get(rank_field) for payload in rank_payloads]
        if global_payload.get(global_field) != expected:
            raise ContractValidationError(
                f"Global {global_field} differs from rank artifacts"
            )
        if (
            global_field == "initial_sampler_state_by_rank"
            and topology_payload.get(global_field) != expected
        ):
            raise ContractValidationError(
                "Topology initial sampler state differs from rank artifacts"
            )
    full_state_kinds = {
        "initial_full_trainable_state_digest": "model_trainable_parameters",
        "initial_full_checkpoint_model_state_digest": (
            "checkpoint_mutable_model_state"
        ),
        "initial_full_optimizer_state_digest": "optimizer_state",
        "final_full_trainable_state_digest": "model_trainable_parameters",
        "final_full_checkpoint_model_state_digest": (
            "checkpoint_mutable_model_state"
        ),
        "final_full_optimizer_state_digest": "optimizer_state",
    }
    for field, expected_state_kind in full_state_kinds.items():
        values = [payload.get(field) for payload in rank_payloads]
        expected_digest_fields = {
            "scheme",
            "state_kind",
            "canonical_sha256",
            "tensor_count",
            "tensor_bytes",
            "full_tensor_scan_performed",
            "frozen_siglip_parameter_bytes_included",
        }
        if any(
            not isinstance(value, Mapping)
            or set(value) != expected_digest_fields
            or value.get("scheme")
            != "canonical_structure_with_every_tensor_full_raw_bytes_sha256_v1"
            or value.get("state_kind") != expected_state_kind
            or not isinstance(value.get("canonical_sha256"), str)
            or not _SHA256_RE.fullmatch(str(value["canonical_sha256"]))
            or any(
                isinstance(value.get(count_field), bool)
                or not isinstance(value.get(count_field), int)
                or int(value[count_field]) < 0
                for count_field in ("tensor_count", "tensor_bytes")
            )
            or value.get("full_tensor_scan_performed") is not True
            or value.get("frozen_siglip_parameter_bytes_included") is not False
            for value in values
        ) or any(value != values[0] for value in values[1:]):
            raise ContractValidationError(
                f"Rank {field} lacks exact full-state consensus"
            )
    for field in ("initial_scheduler_state", "final_scheduler_state"):
        values = [payload.get(field) for payload in rank_payloads]
        if (
            any(not isinstance(value, Mapping) for value in values)
            or any(value != values[0] for value in values[1:])
        ):
            raise ContractValidationError(
                f"Rank {field} lacks exact scheduler-state consensus"
            )
    for field in ("initial_rng_state", "final_rng_state"):
        for value in (payload.get(field) for payload in rank_payloads):
            if (
                not isinstance(value, Mapping)
                or set(value) != {"scheme", "digest"}
                or value.get("scheme")
                != "canonical_rng_envelope_with_raw_tensor_sha256_v1"
                or not isinstance(value.get("digest"), str)
                or not _SHA256_RE.fullmatch(str(value["digest"]))
            ):
                raise ContractValidationError(
                    f"Rank {field} is not an exact portable RNG digest"
                )
    for field in (
        "initial_rank_local_rng_state_digest",
        "final_rank_local_rng_state_digest",
    ):
        for value in (payload.get(field) for payload in rank_payloads):
            if (
                not isinstance(value, Mapping)
                or set(value) != {"scheme", "digest"}
                or value.get("scheme")
                != DISTRIBUTED_RANK_LOCAL_RNG_DIGEST_SCHEME
                or not _SHA256_RE.fullmatch(str(value.get("digest", "")))
            ):
                raise ContractValidationError(
                    f"Rank {field} is not an exact rank-local RNG digest"
                )

    seen_global_steps: set[int] = set()
    locally_active_diagnostic_seen = [False] * world_size
    objective_diagnostic_components_seen: set[str] = set()
    stage_gradient_module_coverage: dict[str, set[str]] = {}
    executed_gradient_roots: list[str] = []
    latest_world_state_by_rank: list[dict[str, Mapping[str, object]]] = [
        {} for _ in range(world_size)
    ]
    for step_index, global_row_raw in enumerate(global_steps):
        if not isinstance(global_row_raw, Mapping):
            raise ContractValidationError("Global optimizer-step record is malformed")
        global_row = global_row_raw
        rank_rows: list[Mapping[str, Any]] = []
        for rank, steps in enumerate(rank_step_lists):
            raw = steps[step_index]
            if not isinstance(raw, Mapping):
                raise ContractValidationError(
                    f"Rank {rank} optimizer-step record is malformed"
                )
            rank_rows.append(raw)
        for rank, row in enumerate(rank_rows):
            _validate_rank_timing_communication(
                row, rank=rank, world_size=world_size
            )
            _validate_acos_fallback(row, rank=rank)
            _validate_target_inference_separation(row, rank=rank)
            component_id = row.get("component_id")
            binding = component_bindings_by_rank[rank].get(str(component_id))
            if binding is None:
                raise ContractValidationError(
                    f"Rank {rank} step component lacks a frozen persistence binding"
                )
            frozen_binding = frozen_component_bindings.get(str(component_id))
            if frozen_binding is None or any(
                binding.get(field) != frozen_binding[field]
                for field in (
                    "dataset_id",
                    "product_id",
                    "split",
                    "observation_profile_id",
                    "sequence_capable",
                )
            ):
                raise ContractValidationError(
                    f"Rank {rank} step component/profile binding differs from frozen mixture"
                )
            expected_root_type = str(frozen_binding["root_type"])
            if (
                (root_family == "physical" and expected_root_type != "cooperative_physical")
                or (
                    root_family == "trajectory"
                    and expected_root_type != "trajectory_native"
                )
            ):
                raise ContractValidationError(
                    f"Rank {rank} step root is not authorized by manifest root family"
                )
            _validate_step_persistence_occurrences(
                row,
                rank=rank,
                component_binding=binding,
                cursor_by_stream=persistence_cursors_by_rank[rank],
                expected_root_type=expected_root_type,
                world_size=world_size,
            )
            for raw_key in row.get("persistence_stream_keys", []):
                key = PersistenceStreamKey.from_payload(raw_key)
                identity = key.canonical_json()
                persistence_current_cursors_by_rank[rank][identity] = (
                    persistence_current_cursors_by_rank[rank].get(identity, 0) + 1
                )
            latest_world_state_by_rank[rank].update(
                _validate_active_world_state_rows(
                    row,
                    rank=rank,
                    world_size=world_size,
                    current_cursor_by_stream=(
                        persistence_current_cursors_by_rank[rank]
                    ),
                )
            )
            _validate_rank_exposure(row, rank=rank)
            _validate_world_ledger_capacity_and_archive(row, rank=rank)
            _validate_rank_memory(
                row,
                rank=rank,
                active_stream_count=len(persistence_cursors_by_rank[rank]),
                device_type=str(rank_payloads[rank].get("contract", {}).get("device_type")),
            )
            active = bool(row.get("sample_uids"))
            hook = row.get("memory", {}).get("category_accounting", {}).get(
                "module_hook_instrumentation"
            ) if isinstance(row.get("memory"), Mapping) else None
            acos = row.get("acos_fallback")
            if not isinstance(hook, Mapping) or not isinstance(acos, Mapping):
                raise ContractValidationError(
                    f"Rank {rank} local diagnostic evidence is absent"
                )
            if not active:
                expected_acos = "not_applicable_explicit_empty_owner_rank"
                expected_hook = "not_measured_on_this_step"
            elif not locally_active_diagnostic_seen[rank]:
                expected_acos = "measured_bounded_first_executed_step"
                expected_hook = "measured_without_tensor_retention"
                locally_active_diagnostic_seen[rank] = True
            else:
                expected_acos = "not_repeated_bounded_first_locally_active_step_only"
                expected_hook = "not_measured_on_this_step"
            if (
                acos.get("status") != expected_acos
                or hook.get("status") != expected_hook
            ):
                raise ContractValidationError(
                    f"Rank {rank} first-locally-active diagnostic schedule differs"
                )

        _validate_gradient_execution_evidence(rank_rows, world_size=world_size)
        _record_stage_gradient_module_coverage(
            rank_rows,
            stage_gradient_module_coverage,
        )
        executed_gradient_roots.append(str(rank_rows[0].get("root_type")))
        step_identity = rank_rows[0].get("global_step")
        if isinstance(step_identity, bool) or not isinstance(step_identity, int):
            raise ContractValidationError("Rank optimizer-step identity is invalid")
        _validate_frozen_draw_sampler_and_seed(
            rank_rows,
            draw=expected_draws[step_identity],
            world_size=world_size,
            per_rank_microbatch_size=per_rank_microbatch_size,
            last_batch_policy=last_batch_policy,
            ownership_state=ownership_states[0],
        )
        component_id_for_diagnostic = str(rank_rows[0].get("component_id"))
        first_component_occurrence = (
            component_id_for_diagnostic not in objective_diagnostic_components_seen
        )
        _validate_fixed_weight_objective_gradient_diagnostic(
            rank_rows,
            component_id=component_id_for_diagnostic,
            global_step=int(rank_rows[0].get("global_step", -1)),
            world_size=world_size,
            first_component_occurrence=first_component_occurrence,
        )
        objective_diagnostic_components_seen.add(component_id_for_diagnostic)

        consensus_fields = (
            "global_step",
            "component_id",
            "root_type",
            "draw_digest",
            "rank_independent_model_seed",
        )
        for field in consensus_fields:
            values = [row.get(field) for row in rank_rows]
            if any(value != values[0] for value in values[1:]):
                raise ContractValidationError(
                    f"Rank optimizer-step {field} lacks exact consensus"
                )
            if global_row.get(field) != values[0]:
                raise ContractValidationError(
                    f"Global optimizer-step {field} differs from rank evidence"
                )
        global_step = global_row.get("global_step")
        if (
            isinstance(global_step, bool)
            or not isinstance(global_step, int)
            or global_step in seen_global_steps
        ):
            raise ContractValidationError(
                "Global optimizer-step order/identity is malformed"
            )
        if seen_global_steps and global_step != max(seen_global_steps) + 1:
            raise ContractValidationError(
                "Global optimizer-step records are not consecutive and ordered"
            )
        seen_global_steps.add(global_step)

        timing_roles = {str(row.get("timing_interval_role")) for row in rank_rows}
        memory_role = "memory_diagnostic_primary_interval_not_scaling_throughput"
        non_memory_roles = timing_roles - {memory_role}
        if not timing_roles or len(non_memory_roles) > 1:
            raise ContractValidationError(
                "Rank optimizer-step timing roles lack exact consensus"
            )
        if memory_role in timing_roles:
            reconstructed_role = memory_role
        elif mode in {"scale", "stability"}:
            reconstructed_role = (
                "warmup_interval"
                if int(rank_rows[0]["global_step"]) == expected_start
                else "measured_scaling_interval"
            )
        else:
            reconstructed_role = "correctness_only_not_throughput"
        if any(
            role not in {reconstructed_role, memory_role} for role in timing_roles
        ):
            raise ContractValidationError(
                "Rank optimizer-step timing roles differ from phase/diagnostic semantics"
            )
        if global_row.get("timing_interval_role") != reconstructed_role:
            raise ContractValidationError(
                "Global optimizer-step timing role differs from rank evidence"
            )

        rank_global_batches: list[list[object]] = []
        local_batches: list[list[object]] = []
        for rank, row in enumerate(rank_rows):
            global_batch = row.get("global_batch_sample_uids")
            local_batch = row.get("sample_uids")
            if not isinstance(global_batch, list) or not isinstance(local_batch, list):
                raise ContractValidationError(
                    f"Rank {rank} optimizer-step sample identities are malformed"
                )
            if any(not isinstance(uid, str) or not uid for uid in global_batch + local_batch):
                raise ContractValidationError(
                    f"Rank {rank} optimizer-step sample UID is malformed"
                )
            if len(local_batch) != len(set(local_batch)):
                raise ContractValidationError(
                    f"Rank {rank} optimizer-step repeats a local sample UID"
                )
            rank_global_batches.append(global_batch)
            local_batches.append(local_batch)
        if any(batch != rank_global_batches[0] for batch in rank_global_batches[1:]):
            raise ContractValidationError(
                "Rank optimizer-step global batch identities lack exact consensus"
            )
        global_batch = rank_global_batches[0]
        if (
            len(global_batch) != len(set(global_batch))
            or not 1 <= len(global_batch) <= nominal_global_batch_capacity
        ):
            raise ContractValidationError(
                "Global optimizer-step batch cardinality/uniqueness is invalid"
            )
        flattened = [uid for local_batch in local_batches for uid in local_batch]
        if len(flattened) != len(set(flattened)) or set(flattened) != set(global_batch):
            raise ContractValidationError(
                "Rank-local sample UIDs do not uniquely partition the global batch"
            )
        local_counts = [len(batch) for batch in local_batches]
        if (
            last_batch_policy in FIXED_LAST_BATCH_POLICIES
            and (
                local_counts != [per_rank_microbatch_size] * world_size
                or len(global_batch) != nominal_global_batch_capacity
            )
        ) or (
            last_batch_policy == UNEVEN_LAST_BATCH_POLICY
            and any(count > per_rank_microbatch_size for count in local_counts)
        ):
            raise ContractValidationError(
                "Rank-local batch cardinality differs from last-batch policy"
            )
        realized = [len(batch) for batch in local_batches]
        active = [rank for rank, count in enumerate(realized) if count]
        empty = [rank for rank, count in enumerate(realized) if not count]
        batch_expectations = {
            "global_batch_sample_uids": global_batch,
            "nominal_global_batch_capacity": nominal_global_batch_capacity,
            "realized_global_batch_size": len(global_batch),
            "rank_realized_sample_counts": realized,
            "active_rank_ids": active,
            "empty_rank_ids": empty,
            "rank_sample_uids": local_batches,
        }
        for field, expected in batch_expectations.items():
            if global_row.get(field) != expected:
                raise ContractValidationError(
                    f"Global optimizer-step {field} differs from rank evidence"
                )
        for rank, row in enumerate(rank_rows):
            shared_expectations = {
                "nominal_global_batch_capacity": nominal_global_batch_capacity,
                "realized_global_batch_size": len(global_batch),
                "rank_realized_sample_counts": realized,
                "active_rank_ids": active,
                "empty_rank_ids": empty,
            }
            for field, expected in shared_expectations.items():
                if row.get(field) != expected:
                    raise ContractValidationError(
                        f"Rank {rank} optimizer-step {field} is inconsistent"
                    )

        full_objectives = [row.get("objective_accounting") for row in rank_rows]
        projection, recomputed_total_loss = _recompute_global_objective_accounting(
            full_objectives,
            sample_uids_by_rank=local_batches,
        )
        projection_digest = _canonical_compact_sha256(projection)
        total_losses = [row.get("total_loss") for row in rank_rows]
        if (
            any(value != total_losses[0] for value in total_losses[1:])
            or isinstance(total_losses[0], bool)
            or not isinstance(total_losses[0], (int, float))
            or not math.isfinite(float(total_losses[0]))
            or not math.isclose(
                float(total_losses[0]),
                recomputed_total_loss,
                rel_tol=0.0,
                abs_tol=max(
                    1.0e-7,
                    8.0
                    * (2.0**-23)
                    * max(1.0, abs(recomputed_total_loss)),
                ),
            )
        ):
            raise ContractValidationError(
                "Rank optimizer-step total loss is not the 14-objective weighted sum"
            )
        objective_expectations = {
            "objective_accounting": projection,
            "objective_accounting_by_rank": [
                _rank_objective_collective_projection(
                    value, label=f"Rank {rank} compact"
                )
                for rank, value in enumerate(full_objectives)
            ],
            "objective_accounting_rank_consensus": True,
            "objective_accounting_digest": projection_digest,
            "total_loss": total_losses[0],
        }
        for field, expected in objective_expectations.items():
            if global_row.get(field) != expected:
                raise ContractValidationError(
                    f"Global optimizer-step {field} differs from rank evidence"
                )

        rank_projection_fields = {
            "rank_prediction_summary": "prediction_summary",
            "supervision_by_rank": "supervision_identity",
            "gradient_numeric_summary_by_rank": "gradient_numeric_summary",
            "parameter_numeric_summary_after_step_by_rank": (
                "parameter_numeric_summary_after_step"
            ),
            "optimizer_state_summary_by_rank": "optimizer_state_summary",
            "scheduler_state_by_rank": "scheduler_state",
            "learning_rates_by_rank": "learning_rates",
            "world_ledger_capacity_and_archive_by_rank": (
                "world_ledger_capacity_and_archive"
            ),
            "target_inference_separation_by_rank": (
                "target_inference_separation"
            ),
            "active_graph_parameter_reachability_by_rank": (
                "active_graph_parameter_reachability"
            ),
            "rank_input_pipeline": "input_pipeline",
            "rank_communication": "communication",
            "rank_input_exposure": "input_exposure",
            "rank_route_input_state_availability": (
                "route_input_state_availability"
            ),
            "rank_supervision_exposure": "supervision_exposure",
            "rank_memory": "memory",
            "rank_acos_fallback": "acos_fallback",
            "rank_fixed_weight_objective_gradient_diagnostic": (
                "fixed_weight_objective_gradient_diagnostic"
            ),
        }
        for global_field, rank_field in rank_projection_fields.items():
            expected = [row.get(rank_field) for row in rank_rows]
            if any(rank_field not in row for row in rank_rows):
                raise ContractValidationError(
                    f"Rank optimizer-step {rank_field} evidence is absent"
                )
            if global_row.get(global_field) != expected:
                raise ContractValidationError(
                    f"Global optimizer-step {global_field} differs from rank evidence"
                )
        prediction_rows: list[Mapping[str, object]] = []
        world_state_rows: list[Mapping[str, object]] = []
        for rank, row in enumerate(rank_rows):
            predictions = row.get("per_sample_target_free_prediction_summary")
            states = row.get("per_sample_world_state")
            if not isinstance(predictions, list) or not all(
                isinstance(item, Mapping) for item in predictions
            ):
                raise ContractValidationError(
                    f"Rank {rank} per-sample prediction evidence is malformed"
                )
            if not isinstance(states, list) or not all(
                isinstance(item, Mapping) for item in states
            ):
                raise ContractValidationError(
                    f"Rank {rank} per-sample world-state evidence is malformed"
                )
            prediction_rows.extend(predictions)
            world_state_rows.extend(states)
        expected_predictions = sorted(
            prediction_rows, key=lambda item: str(item.get("sample_uid"))
        )
        expected_states = sorted(world_state_rows, key=_world_state_sort_key)
        if global_row.get(
            "per_sample_target_free_prediction_summary"
        ) != expected_predictions:
            raise ContractValidationError(
                "Global per-sample predictions differ from rank evidence"
            )
        if global_row.get("per_sample_world_state") != expected_states:
            raise ContractValidationError(
                "Global per-sample world states differ from rank evidence"
            )

        timing_rows: list[Mapping[str, object]] = []
        rank_seconds: list[float] = []
        for rank, row in enumerate(rank_rows):
            timing = row.get("timing_seconds")
            if not isinstance(timing, Mapping):
                raise ContractValidationError(
                    f"Rank {rank} optimizer-step timing evidence is malformed"
                )
            timing_rows.append(timing)
            rank_seconds.append(
                _positive_finite_number(
                    timing.get(_PRIMARY_STEP_SECONDS_FIELD),
                    label=f"Rank {rank} primary synchronized step seconds",
                )
            )
        primary_seconds = max(rank_seconds)
        if global_row.get("rank_timing_seconds") != timing_rows:
            raise ContractValidationError(
                "Global optimizer-step rank timing rows differ from rank evidence"
            )
        observed_seconds = global_row.get(
            "primary_synchronized_global_step_seconds"
        )
        if (
            isinstance(observed_seconds, bool)
            or not isinstance(observed_seconds, (int, float))
            or not math.isclose(
                float(observed_seconds), primary_seconds, rel_tol=0.0, abs_tol=0.0
            )
            or global_row.get("throughput_timing_policy")
            != _PRIMARY_STEP_TIMING_POLICY
        ):
            raise ContractValidationError(
                "Global primary synchronized step timing differs from rank evidence"
            )
        expected_samples_per_second = (
            len(global_batch) / max(primary_seconds, 1.0e-12)
            if reconstructed_role == "measured_scaling_interval"
            else None
        )
        expected_steps_per_second = (
            1.0 / max(primary_seconds, 1.0e-12)
            if reconstructed_role == "measured_scaling_interval"
            else None
        )
        for field, expected in (
            ("primary_global_samples_per_second", expected_samples_per_second),
            ("primary_global_steps_per_second", expected_steps_per_second),
        ):
            observed = global_row.get(field)
            if expected is None:
                valid = observed is None
            else:
                valid = (
                    not isinstance(observed, bool)
                    and isinstance(observed, (int, float))
                    and math.isfinite(float(observed))
                    and math.isclose(
                        float(observed), expected, rel_tol=1.0e-12, abs_tol=1.0e-12
                    )
                )
            if not valid:
                raise ContractValidationError(
                    f"Global optimizer-step {field} differs from rank-derived timing"
                )

    _require_stage_gradient_module_coverage(
        stage_gradient_module_coverage,
        executed_gradient_roots,
    )

    for rank, (payload, steps) in enumerate(
        zip(rank_payloads, rank_step_lists, strict=True)
    ):
        _validate_final_persistence_stream_state(
            payload,
            [step for step in steps if isinstance(step, Mapping)],
            rank=rank,
            world_size=world_size,
            derived_last_chronology=persistence_cursors_by_rank[rank],
        )
        final_rows = payload.get("final_sequence_state_cache")
        if not isinstance(final_rows, list):
            raise ContractValidationError(
                f"Rank {rank} final sequence-state cache is absent"
            )
        final_by_key = {
            PersistenceStreamKey.from_payload(item["persistence_stream_key"]).canonical_json(): item
            for item in final_rows
            if isinstance(item, Mapping)
        }
        if any(
            final_by_key.get(identity) != state
            for identity, state in latest_world_state_by_rank[rank].items()
        ):
            raise ContractValidationError(
                f"Rank {rank} final cache differs from its last active world-state row"
            )

    per_rank_microbatch = int(
        global_payload.get("contract", {}).get("per_rank_microbatch_size", 0)
    ) if isinstance(global_payload.get("contract"), Mapping) else 0
    if per_rank_microbatch <= 0:
        raise ContractValidationError(
            "Global artifact lacks the per-rank microbatch contract"
        )
    reconstructed_rank_exposure: list[Mapping[str, object]] = []
    reconstructed_rank_timing: list[Mapping[str, object]] = []
    for rank, (payload, steps) in enumerate(zip(rank_payloads, rank_step_lists, strict=True)):
        exposure = _capture_rank_exposure_summary(
            steps, nominal_local_batch_capacity=per_rank_microbatch
        )
        reconstructed_rank_exposure.append(exposure)
        if payload.get("exposure_summary") != exposure:
            raise ContractValidationError(
                f"Rank {rank} exposure summary differs from bound step evidence"
            )
        roles = [
            str(row.get("timing_interval_role"))
            for row in steps
            if isinstance(row, Mapping)
        ]
        timing = {
            "policy": "first_completed_scale_or_stability_step_warmup_v1",
            "warmup_step_count": roles.count("warmup_interval"),
            "measured_scaling_step_count": roles.count(
                "measured_scaling_interval"
            ),
            "correctness_only_step_count": roles.count(
                "correctness_only_not_throughput"
            ),
            "memory_diagnostic_step_count": roles.count(
                "memory_diagnostic_primary_interval_not_scaling_throughput"
            ),
            "all_steps_retained_for_correctness": True,
            "one_step_reference_equivalence_throughput_claimed": False,
        }
        reconstructed_rank_timing.append(timing)
        if payload.get("timing_selection_policy") != timing:
            raise ContractValidationError(
                f"Rank {rank} timing selection differs from bound step evidence"
            )
    step_major = [
        [rank_step_lists[rank][step] for rank in range(world_size)]
        for step in range(len(global_steps))
    ]
    global_exposure = _capture_global_exposure_summary(
        step_major,
        world_size=world_size,
        nominal_global_batch_capacity=nominal_global_batch_capacity,
    )
    if global_payload.get("exposure_summary") != global_exposure:
        raise ContractValidationError(
            "Global exposure summary differs from bound rank steps"
        )
    if mode == "stability":
        coverage = global_exposure.get("objective_coverage_requirement")
        by_objective = (
            coverage.get("by_objective")
            if isinstance(coverage, Mapping)
            else None
        )
        missing = sorted(
            objective_id
            for objective_id in FOUNDATION_OBJECTIVE_IDS
            if not isinstance(by_objective, Mapping)
            or not isinstance(by_objective.get(objective_id), Mapping)
            or by_objective[objective_id].get("satisfied") is not True
        )
        if (
            not isinstance(coverage, Mapping)
            or coverage.get("all_objectives_satisfied") is not True
            or missing
        ):
            raise ContractValidationError(
                "Stability lacks required objective coverage: "
                + ", ".join(missing)
            )
    realized_sizes = [
        int(row["realized_global_batch_size"]) for row in global_steps
    ]
    batch_cardinality = global_payload.get("batch_cardinality")
    if (
        not isinstance(batch_cardinality, Mapping)
        or batch_cardinality.get("last_batch_policy") != last_batch_policy
        or batch_cardinality.get("nominal_global_batch_capacity")
        != nominal_global_batch_capacity
        or batch_cardinality.get("realized_global_batch_sizes") != realized_sizes
        or batch_cardinality.get("sample_count_semantics")
        != "globally_unique_sample_uids_after_owner_affine_partition_v1"
        or batch_cardinality.get("padding_repetition_or_migration_allowed") is not False
        or global_exposure.get("realized_global_batch_size_by_step") != realized_sizes
    ):
        raise ContractValidationError(
            "Global batch-cardinality record differs from rank-derived execution"
        )
    global_roles = [str(row["timing_interval_role"]) for row in global_steps]
    global_timing = {
        **reconstructed_rank_timing[0],
        "warmup_step_count": global_roles.count("warmup_interval"),
        "measured_scaling_step_count": global_roles.count(
            "measured_scaling_interval"
        ),
        "correctness_only_step_count": global_roles.count(
            "correctness_only_not_throughput"
        ),
        "memory_diagnostic_step_count": global_roles.count(
            "memory_diagnostic_primary_interval_not_scaling_throughput"
        ),
        "global_role_uses_most_conservative_rank_interval": True,
    }
    if global_payload.get("timing_selection_policy") != global_timing:
        raise ContractValidationError(
            "Global timing selection differs from bound rank steps"
        )

    rank_completion_summaries: list[Mapping[str, object]] = []
    collective_bounds: list[object] = []
    for rank, payload in enumerate(rank_payloads):
        summary = _capture_bounded_collective_payload(
                {
                    "rank": rank,
                    "rank_payload_sha256": payload["canonical_payload_sha256"],
                    "initial_sampler_state": payload.get("initial_sampler_state"),
                    "initial_full_trainable_state_digest": payload.get(
                        "initial_full_trainable_state_digest"
                    ),
                    "initial_full_checkpoint_model_state_digest": payload.get(
                        "initial_full_checkpoint_model_state_digest"
                    ),
                    "initial_full_optimizer_state_digest": payload.get(
                        "initial_full_optimizer_state_digest"
                    ),
                    "initial_scheduler_state": payload.get(
                        "initial_scheduler_state"
                    ),
                        "initial_rng_state": payload.get("initial_rng_state"),
                        "initial_rank_local_rng_state_digest": payload.get(
                            "initial_rank_local_rng_state_digest"
                        ),
                    "final_parameter_digest": payload.get("final_parameter_digest"),
                "final_parameter_numeric_summary": payload.get(
                    "final_parameter_numeric_summary"
                ),
                "final_optimizer_state_summary": payload.get(
                    "final_optimizer_state_summary"
                ),
                    "final_full_trainable_state_digest": payload.get(
                        "final_full_trainable_state_digest"
                    ),
                    "final_full_checkpoint_model_state_digest": payload.get(
                        "final_full_checkpoint_model_state_digest"
                    ),
                "final_full_optimizer_state_digest": payload.get(
                    "final_full_optimizer_state_digest"
                ),
                "final_scheduler_state": payload.get("final_scheduler_state"),
                "final_sequence_state_cache": payload.get(
                    "final_sequence_state_cache"
                ),
                    "final_rng_state": payload.get("final_rng_state"),
                    "final_rank_local_rng_state_digest": payload.get(
                        "final_rank_local_rng_state_digest"
                    ),
                "final_sampler_state": payload.get("final_sampler_state"),
                "final_ownership_state": payload.get("final_ownership_state"),
                "checkpoint": payload.get("checkpoint"),
            },
            label="rank_completion_summary",
        )
        rank_completion_summaries.append(summary)
        collective_bounds.append(summary["collective_payload_bound"])
    if global_payload.get("collective_payload_bounds_by_rank") != collective_bounds:
        raise ContractValidationError(
            "Global collective-payload bounds differ from rank artifacts"
        )
    checkpoint = _capture_aggregate_checkpoint_records(
        rank_completion_summaries, world_size=world_size
    )
    if global_payload.get("checkpoint") != checkpoint:
        raise ContractValidationError(
            "Global checkpoint aggregate differs from rank checkpoint records"
        )


def _reject_ambiguous_sequence_id(value: object, *, label: str) -> None:
    """Forbid the native/stream-ambiguous field name in M2E execution evidence."""

    if isinstance(value, Mapping):
        if "sequence_id" in value:
            raise ContractValidationError(
                f"{label} uses forbidden ambiguous sequence_id; use native_sequence_uid "
                "or persistence_stream identity"
            )
        for key, item in value.items():
            _reject_ambiguous_sequence_id(item, label=f"{label}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_ambiguous_sequence_id(item, label=f"{label}[{index}]")


def _json_artifact_identity(
    path: Path, *, require_run_artifact: bool = True
) -> tuple[dict[str, object], Mapping[str, Any]]:
    resolved, identity = _relative_path(path)
    if not resolved.is_file():
        raise ContractValidationError(f"Required M2E artifact is missing: {identity}")
    payload = _parse_json(resolved, label="M2E result artifact")
    _verify_declared_payload_digest(payload, label=identity)
    payload_schema_id = payload.get("schema_version", payload.get("format_id"))
    if not isinstance(payload_schema_id, str) or not _STABLE_ID_RE.fullmatch(
        payload_schema_id
    ):
        raise ContractValidationError(
            f"M2E JSON artifact lacks a stable schema/format identity: {identity}"
        )
    record: dict[str, object] = {
        "path": identity,
        "payload_schema_id": payload_schema_id,
        "size_bytes": resolved.stat().st_size,
        "raw_artifact_sha256": _file_sha256(resolved),
        "raw_artifact_sha256_scheme": RAW_ARTIFACT_SHA256_SCHEME,
        "canonical_json_sha256": _canonical_compact_sha256(payload),
        "canonical_json_sha256_scheme": CANONICAL_JSON_SHA256_SCHEME,
    }
    if require_run_artifact:
        _reject_ambiguous_sequence_id(payload, label=identity)
        artifact_kind = payload.get("artifact_kind")
        contract = payload.get("contract")
        persistence_evidence = payload.get("persistence_stream_evidence")
        producer_identity = payload.get("producer_identity")
        mode_gate_evidence = payload.get("mode_gate_evidence")
        measured_schedule_evidence = payload.get(
            "measured_workload_schedule_evidence"
        )
        resume_phase = payload.get("resume_phase")
        if not isinstance(artifact_kind, str) or not _STABLE_ID_RE.fullmatch(
            artifact_kind
        ):
            raise ContractValidationError(
                f"M2E result artifact_kind is absent or malformed: {identity}"
            )
        if not isinstance(contract, Mapping):
            raise ContractValidationError(
                f"M2E result artifact contract is absent: {identity}"
            )
        if not isinstance(persistence_evidence, Mapping):
            raise ContractValidationError(
                f"M2E persistence-stream evidence is absent: {identity}"
            )
        if not isinstance(producer_identity, Mapping):
            raise ContractValidationError(
                f"M2E artifact producer identity is absent: {identity}"
            )
        if not isinstance(mode_gate_evidence, Mapping):
            raise ContractValidationError(
                f"M2E artifact mode-gate evidence is absent: {identity}"
            )
        if not isinstance(measured_schedule_evidence, Mapping):
            raise ContractValidationError(
                f"M2E measured workload schedule evidence is absent: {identity}"
            )
        if resume_phase is not None and (
            not isinstance(resume_phase, str)
            or resume_phase not in {"uninterrupted", "save_half", "load_half"}
        ):
            raise ContractValidationError(
                f"M2E result resume phase is malformed: {identity}"
            )
        record.update(
            {
                "artifact_kind": artifact_kind,
                "artifact_contract_sha256": _canonical_compact_sha256(contract),
                "artifact_contract_sha256_scheme": ARTIFACT_CONTRACT_DIGEST_SCHEME,
                "resume_phase": resume_phase,
                "persistence_stream_evidence_sha256": _canonical_compact_sha256(
                    persistence_evidence
                ),
                "persistence_stream_evidence_sha256_scheme": (
                    PERSISTENCE_EVIDENCE_DIGEST_SCHEME
                ),
                "producer_identity_sha256": _canonical_compact_sha256(
                    producer_identity
                ),
                "producer_identity_sha256_scheme": PRODUCER_IDENTITY_DIGEST_SCHEME,
                "mode_gate_evidence_sha256": _canonical_compact_sha256(
                    mode_gate_evidence
                ),
                "mode_gate_evidence_sha256_scheme": MODE_GATE_EVIDENCE_DIGEST_SCHEME,
                "measured_workload_schedule_evidence_sha256": (
                    _canonical_compact_sha256(measured_schedule_evidence)
                ),
                "measured_workload_schedule_evidence_sha256_scheme": (
                    CANONICAL_JSON_SHA256_SCHEME
                ),
            }
        )
    return record, payload


def _rank_spec(value: str) -> tuple[int, Path]:
    rank_text, separator, path_text = value.partition(":")
    if not separator or not rank_text.isdigit() or not path_text:
        raise argparse.ArgumentTypeError("rank result must be RANK:PATH")
    return int(rank_text), Path(path_text)


def _require_integer(value: object, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractValidationError(f"{label} must be an exact integer")
    return value


def _topology(
    payload: Mapping[str, Any],
    *,
    world_size: int,
    node_count: int,
    ppn: int,
    backend: str,
) -> Mapping[str, object]:
    if isinstance(world_size, bool) or not isinstance(world_size, int) or not (
        1 <= world_size <= MAX_WORLD_SIZE
    ):
        raise ContractValidationError("M2E topology world size is outside 1..96")
    if isinstance(ppn, bool) or not isinstance(ppn, int) or not (
        1 <= ppn <= XPU_TILES_PER_NODE
    ):
        raise ContractValidationError("M2E processes-per-node is outside 1..12")
    if (
        isinstance(node_count, bool)
        or not isinstance(node_count, int)
        or not 1 <= node_count <= 8
        or node_count * ppn != world_size
    ):
        raise ContractValidationError("M2E nodes times processes-per-node must equal world size")
    if backend == "xccl" and (
        (world_size < XPU_TILES_PER_NODE and (node_count, ppn) != (1, world_size))
        or (
            world_size >= XPU_TILES_PER_NODE
            and (ppn != XPU_TILES_PER_NODE or node_count != world_size // ppn)
        )
    ):
        raise ContractValidationError("M2E XCCL topology must fill authorized Aurora XPU tiles")
    rows = payload.get("topology")
    if not isinstance(rows, list) or len(rows) != world_size:
        raise ContractValidationError("M2E result topology is incomplete")
    normalized_rows: list[Mapping[str, object]] = []
    for expected_rank, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ContractValidationError("M2E topology row is malformed")
        missing = _RANK_TOPOLOGY_FIELDS - set(row)
        extra = set(row) - _RANK_TOPOLOGY_FIELDS
        if missing or extra:
            raise ContractValidationError(
                f"M2E topology row fields differ (missing={sorted(missing)}, extra={sorted(extra)})"
            )
        rank = _require_integer(row["rank"], label="topology rank")
        row_world = _require_integer(row["world_size"], label="topology world size")
        local_rank = _require_integer(row["local_rank"], label="topology local rank")
        local_world = _require_integer(
            row["local_world_size"], label="topology local world size"
        )
        if rank != expected_rank or row_world != world_size:
            raise ContractValidationError("M2E topology ranks/world sizes are not exact")
        if local_world != ppn or not 0 <= local_rank < ppn:
            raise ContractValidationError("M2E topology local rank/world size differs")
        if row["backend"] != backend:
            raise ContractValidationError("M2E topology backend differs from the run backend")
        if (
            row["runtime_version"] != EXPECTED_RUNTIME_VERSION
            or row["topology_policy_id"] != EXPECTED_TOPOLOGY_POLICY_ID
        ):
            raise ContractValidationError("M2E topology runtime/policy identity differs")
        if not isinstance(row["hostname"], str) or not row["hostname"]:
            raise ContractValidationError("M2E topology hostname is absent")
        expected_device = "xpu" if backend == "xccl" else "cpu"
        if row["device_type"] != expected_device:
            raise ContractValidationError("M2E topology backend/device type is inconsistent")
        if backend == "xccl":
            device_index = _require_integer(
                row["device_index"], label="topology XPU device index"
            )
            if not 0 <= device_index < XPU_TILES_PER_NODE:
                raise ContractValidationError("M2E XPU device index is outside 0..11")
            if (
                row["oneapi_device_selector"] != "level_zero:gpu"
                or row["ze_flat_device_hierarchy"] != "FLAT"
            ):
                raise ContractValidationError("M2E rank XPU runtime policy differs")
        elif (
            row["device_index"] is not None
            or row["oneapi_device_selector"] is not None
            or row["ze_flat_device_hierarchy"] is not None
        ):
            raise ContractValidationError("M2E CPU topology must not claim XPU placement")
        if not isinstance(row["device_name"], str) or not row["device_name"]:
            raise ContractValidationError("M2E topology device name is absent")
        normalized_rows.append(dict(row))

    hosts = {str(row["hostname"]) for row in normalized_rows}
    if len(hosts) != node_count:
        raise ContractValidationError("M2E topology node count differs")
    for host in hosts:
        host_rows = [row for row in normalized_rows if row["hostname"] == host]
        if len(host_rows) != ppn or sorted(int(row["local_rank"]) for row in host_rows) != list(
            range(ppn)
        ):
            raise ContractValidationError("M2E host-local ranks are not contiguous and complete")
        if backend == "xccl" and len(
            {int(row["device_index"]) for row in host_rows}
        ) != ppn:
            raise ContractValidationError("M2E XPU device binding is duplicated")

    return {
        "world_size": world_size,
        "node_count": node_count,
        "processes_per_node": ppn,
        "one_process_per_xpu": backend == "xccl",
        "contiguous_global_ranks": True,
        "unique_local_ranks": True,
        "unique_device_bindings": True,
        "device_binding_scope": (
            "physical_xpu_tile" if backend == "xccl" else "logical_cpu_process"
        ),
        "ranks": normalized_rows,
        "topology_digest": _canonical_compact_sha256(normalized_rows),
        "topology_digest_scheme": TOPOLOGY_DIGEST_SCHEME,
    }


def _runtime_identity(
    payload: Mapping[str, Any],
    *,
    backend: str,
    launcher_policy_id: str,
    bind_environment: bool = True,
) -> Mapping[str, object]:
    raw = payload.get("runtime")
    if not isinstance(raw, Mapping):
        raise ContractValidationError("M2E result runtime identity is absent")
    required = {
        "torch_version",
        "torch_xpu_build",
        "backend",
        "device_type",
        "launcher_runtime",
        "launcher_policy_id",
        "rendezvous",
        "oneapi_device_selector",
        "ze_flat_device_hierarchy",
        "pbs_job_id",
        "pbs_queue",
        "pbs_select",
        "pbs_place",
        "cpu_binding",
    }
    if not required.issubset(raw):
        raise ContractValidationError("M2E result runtime identity is incomplete")
    if not isinstance(raw["torch_version"], str) or not raw["torch_version"]:
        raise ContractValidationError("M2E result torch version is absent")
    if raw["torch_xpu_build"] is not None and not isinstance(
        raw["torch_xpu_build"], str
    ):
        raise ContractValidationError("M2E result torch XPU build identity is malformed")
    if raw["backend"] != backend:
        raise ContractValidationError("M2E runtime backend differs from CLI identity")
    expected_device_type = "xpu" if backend == "xccl" else "cpu"
    if raw["device_type"] != expected_device_type:
        raise ContractValidationError("M2E runtime device type differs from backend")
    launcher_runtime = raw["launcher_runtime"]
    if not isinstance(launcher_runtime, str) or not _STABLE_ID_RE.fullmatch(
        launcher_runtime
    ):
        raise ContractValidationError("M2E runner-recorded launcher identity is malformed")
    if raw["launcher_policy_id"] != launcher_policy_id:
        raise ContractValidationError(
            "M2E runner-recorded launcher policy differs from capture policy"
        )
    if backend == "xccl" and (
        launcher_runtime != "pmi_mpiexec"
        or launcher_policy_id != "mpiexec_pals_one_process_per_xpu_tile_v1"
    ):
        raise ContractValidationError("M2E Aurora launcher identity differs")
    if backend == "gloo" and launcher_runtime != "torchrun_or_spawn":
        raise ContractValidationError("M2E local launcher runtime differs")
    rendezvous = raw["rendezvous"]
    rendezvous_fields = {
        "backend",
        "init_method",
        "master_addr",
        "master_port",
        "master_addr_source",
        "master_port_policy_id",
    }
    if not isinstance(rendezvous, Mapping) or set(rendezvous) != rendezvous_fields:
        raise ContractValidationError("M2E rendezvous identity is incomplete or inexact")
    master_addr = rendezvous.get("master_addr")
    master_port = rendezvous.get("master_port")
    if (
        rendezvous.get("backend") != backend
        or rendezvous.get("init_method") != "env://"
        or not isinstance(master_addr, str)
        or not master_addr
        or isinstance(master_port, bool)
        or not isinstance(master_port, int)
        or not 1 <= master_port <= 65535
    ):
        raise ContractValidationError("M2E rendezvous identity is malformed or differs")
    if backend == "xccl" and (
        rendezvous.get("master_addr_source") != "pbs_nodefile_first_hostname_v1"
        or rendezvous.get("master_port_policy_id")
        != "pbs_job_numeric_tail_plus_phase_steps_v1"
    ):
        raise ContractValidationError("M2E Aurora rendezvous policy differs")
    if backend == "gloo" and any(
        not isinstance(rendezvous.get(field), str) or not rendezvous.get(field)
        for field in ("master_addr_source", "master_port_policy_id")
    ):
        raise ContractValidationError("M2E local rendezvous policy is malformed")
    selector = raw["oneapi_device_selector"]
    hierarchy = raw["ze_flat_device_hierarchy"]
    pbs_job_id = raw["pbs_job_id"]
    allocation = {
        "pbs_queue": raw["pbs_queue"],
        "pbs_select": raw["pbs_select"],
        "pbs_place": raw["pbs_place"],
        "cpu_binding": raw["cpu_binding"],
    }
    if any(
        value is not None
        and (not isinstance(value, str) or not value)
        for value in (pbs_job_id, *allocation.values())
    ):
        raise ContractValidationError(
            "M2E result allocation/CPU binding identity is malformed"
        )
    if backend == "xccl":
        if selector != "level_zero:gpu" or hierarchy != "FLAT":
            raise ContractValidationError("M2E XCCL Level Zero runtime policy differs")
        if not isinstance(pbs_job_id, str) or not pbs_job_id or any(
            not isinstance(value, str) or not value
            for value in allocation.values()
        ):
            raise ContractValidationError(
                "M2E XCCL result must bind its PBS allocation and CPU binding"
            )
    elif selector is not None or hierarchy is not None:
        raise ContractValidationError("M2E CPU result must not claim an XPU selector")
    environment_bindings = {
        "pbs_job_id": os.environ.get("PBS_JOBID"),
        "pbs_queue": os.environ.get("GEOPROOF_PBS_QUEUE"),
        "pbs_select": os.environ.get("GEOPROOF_PBS_SELECT"),
        "pbs_place": os.environ.get("GEOPROOF_PBS_PLACE"),
        "cpu_binding": os.environ.get("GEOPROOF_CPU_BINDING"),
    }
    if bind_environment:
        if backend == "xccl" and any(
            value is None for value in environment_bindings.values()
        ):
            raise ContractValidationError(
                "M2E XCCL capture environment lacks authoritative allocation binding"
            )
        for field, environment_value in environment_bindings.items():
            if environment_value is not None and raw[field] != environment_value:
                raise ContractValidationError(
                    f"M2E result {field} differs from the capture environment"
                )
        for field, environment_value, observed in (
            ("MASTER_ADDR", os.environ.get("MASTER_ADDR"), master_addr),
            ("MASTER_PORT", os.environ.get("MASTER_PORT"), str(master_port)),
        ):
            if environment_value is not None and environment_value != observed:
                raise ContractValidationError(
                    f"M2E result rendezvous {field} differs from the capture environment"
                )
    return {
        "torch_version": raw["torch_version"],
        "torch_xpu_build": raw["torch_xpu_build"],
        "backend": backend,
        "device_type": expected_device_type,
        "launcher_runtime": launcher_runtime,
        "launcher_policy_id": launcher_policy_id,
        "rendezvous": dict(rendezvous),
        "pbs_job_id": pbs_job_id,
        **allocation,
        "oneapi_device_selector": selector,
        "ze_flat_device_hierarchy": hierarchy,
    }


def _contract_optimizer_steps(arguments: argparse.Namespace) -> int:
    value = getattr(arguments, "contract_optimizer_steps", None)
    return arguments.optimizer_steps if value is None else value


def _conditional_scale_approval_id(arguments: argparse.Namespace) -> str | None:
    return getattr(arguments, "conditional_scale_approval_id", None)


def _resume_phase(arguments: argparse.Namespace) -> str | None:
    return getattr(arguments, "resume_phase", None)


def _artifact_contract(arguments: argparse.Namespace) -> Mapping[str, object]:
    return {
        "run_id": arguments.run_id,
        "scaling_study_id": arguments.scaling_study_id,
        "mode": arguments.mode,
        "root_family": arguments.root_family,
        "scaling_semantics": arguments.scaling_semantics,
        "world_size": arguments.world_size,
        "optimizer_steps": _contract_optimizer_steps(arguments),
        "per_rank_microbatch_size": arguments.per_rank_microbatch_size,
        "device_type": "xpu" if arguments.backend == "xccl" else "cpu",
        "backend": arguments.backend,
        "precision": (
            "bf16"
            if arguments.precision == "bf16_with_declared_fp32_islands"
            else arguments.precision
        ),
        "resume_phase": _resume_phase(arguments),
        "conditional_scale_approval_id": _conditional_scale_approval_id(arguments),
        "persistence_stream_policy_id": PERSISTENCE_STREAM_POLICY_ID,
        "persistence_stream_key_version": PERSISTENCE_STREAM_KEY_VERSION,
        "persistence_stream_key_scheme": PERSISTENCE_STREAM_KEY_SCHEME,
        "sequence_ownership_policy_id": SEQUENCE_OWNERSHIP_POLICY_ID,
        "persistence_stream_cursor_policy_id": PERSISTENCE_STREAM_CURSOR_POLICY_ID,
        "persistence_stream_checkpoint_policy_id": (
            PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID
        ),
        "persistence_occurrence_reference_scheme": (
            PERSISTENCE_OCCURRENCE_REFERENCE_SCHEME
        ),
        "objective_reduction_policy_id": OBJECTIVE_REDUCTION_POLICY_ID,
    }


def _validate_collision_census(value: object, *, label: str) -> Mapping[str, object]:
    canonical_fields = {
        "audit_version",
        "audit_policy_id",
        "persistence_stream_policy_id",
        "component_count",
        "stateful_component_count",
        "stateless_component_count",
        "stateful_native_identity_count",
        "stateful_persistence_stream_count",
        "collision_native_identity_count",
        "independent_profile_collision_count",
        "owner_review_collision_count",
        "safe_for_training",
        "component_inventory_summaries",
        "collision_record_sha256",
        "collision_record_examples",
        "collision_record_examples_truncated",
    }
    complete_fields = {
        *canonical_fields,
        "complete_collision_records",
        "complete_collision_record_count",
        "complete_collision_records_sha256",
        "complete_collision_records_embedded",
        "coverage",
        "metadata_only_no_scene_tensorization",
        "expected_component_ids",
        "ambiguous_sequence_id_field_present",
    }
    if not isinstance(value, Mapping) or set(value) != complete_fields:
        raise ContractValidationError(f"{label} complete collision census is not exact")
    bindings = _frozen_component_bindings()
    expected_ids = list(bindings)
    count_fields = {
        "component_count",
        "stateful_component_count",
        "stateless_component_count",
        "stateful_native_identity_count",
        "stateful_persistence_stream_count",
        "collision_native_identity_count",
        "independent_profile_collision_count",
        "owner_review_collision_count",
    }
    if (
        value.get("audit_version") != PERSISTENCE_COLLISION_AUDIT_VERSION
        or value.get("audit_policy_id") != PERSISTENCE_COLLISION_AUDIT_POLICY_ID
        or value.get("persistence_stream_policy_id") != PERSISTENCE_STREAM_POLICY_ID
        or value.get("component_count") != 17
        or value.get("expected_component_ids") != expected_ids
        or value.get("coverage")
        != "complete_frozen_17_component_mixture_including_zero_draw_v1"
        or value.get("metadata_only_no_scene_tensorization") is not True
        or value.get("ambiguous_sequence_id_field_present") is not False
        or value.get("safe_for_training") is not True
        or value.get("owner_review_collision_count") != 0
        or any(
            isinstance(value.get(field), bool)
            or not isinstance(value.get(field), int)
            or int(value[field]) < 0
            for field in count_fields
        )
        or int(value["stateful_native_identity_count"]) <= 0
        or int(value["stateful_persistence_stream_count"]) <= 0
        or int(value["stateful_component_count"])
        + int(value["stateless_component_count"])
        != 17
        or int(value["independent_profile_collision_count"])
        + int(value["owner_review_collision_count"])
        != int(value["collision_native_identity_count"])
    ):
        raise ContractValidationError(f"{label} complete collision census counts differ")
    inventories = value.get("component_inventory_summaries")
    inventory_fields = {
        "component_id",
        "dataset_id",
        "product_id",
        "observation_profile_id",
        "split",
        "sequence_capable",
        "native_sequence_count",
        "native_sequence_uid_canonical_sha256",
    }
    if not isinstance(inventories, list) or len(inventories) != 17:
        raise ContractValidationError(f"{label} collision inventory coverage differs")
    expected_inventory_ids = sorted(expected_ids)
    total_streams = 0
    for component_id, inventory in zip(
        expected_inventory_ids, inventories, strict=True
    ):
        binding = bindings[component_id]
        if (
            not isinstance(inventory, Mapping)
            or set(inventory) != inventory_fields
            or inventory.get("component_id") != component_id
            or any(
                inventory.get(field) != binding[field]
                for field in (
                    "dataset_id",
                    "product_id",
                    "observation_profile_id",
                    "split",
                    "sequence_capable",
                )
            )
            or isinstance(inventory.get("native_sequence_count"), bool)
            or not isinstance(inventory.get("native_sequence_count"), int)
            or int(inventory["native_sequence_count"])
            < (1 if binding["sequence_capable"] else 0)
            or not isinstance(inventory.get("native_sequence_uid_canonical_sha256"), str)
            or not _SHA256_RE.fullmatch(
                str(inventory["native_sequence_uid_canonical_sha256"])
            )
        ):
            raise ContractValidationError(
                f"{label} collision inventory {component_id} differs"
            )
        if binding["sequence_capable"]:
            total_streams += int(inventory["native_sequence_count"])
    if total_streams != int(value["stateful_persistence_stream_count"]):
        raise ContractValidationError(
            f"{label} collision inventory stream count does not reconcile"
        )
    examples = value.get("collision_record_examples")
    complete_records = value.get("complete_collision_records")
    collision_count = int(value["collision_native_identity_count"])
    if (
        not isinstance(complete_records, list)
        or len(complete_records) != collision_count
        or value.get("complete_collision_record_count") != collision_count
        or value.get("complete_collision_records_embedded") is not True
        or value.get("complete_collision_records_sha256")
        != _canonical_compact_sha256(complete_records)
        or value.get("complete_collision_records_sha256")
        != value.get("collision_record_sha256")
        or
        not isinstance(examples, list)
        or len(examples) != min(16, collision_count)
        or value.get("collision_record_examples_truncated") is not (collision_count > 16)
        or not isinstance(value.get("collision_record_sha256"), str)
        or not _SHA256_RE.fullmatch(str(value["collision_record_sha256"]))
    ):
        raise ContractValidationError(f"{label} collision examples/count differ")
    canonical_record_bytes: list[bytes] = []
    for record in complete_records:
        if not isinstance(record, Mapping) or set(record) != {
            "native_sequence_key",
            "persistence_stream_keys",
            "category",
            "rationale",
        }:
            raise ContractValidationError(f"{label} collision example is malformed")
        native = record.get("native_sequence_key")
        streams = record.get("persistence_stream_keys")
        if (
            not isinstance(native, Mapping)
            or set(native) != {"dataset_id", "split", "native_sequence_uid"}
            or not isinstance(streams, list)
            or len(streams) < 2
            or record.get("category")
            != "B_independent_training_observation_profiles"
            or not isinstance(record.get("rationale"), str)
            or not record.get("rationale")
        ):
            raise ContractValidationError(f"{label} collision classification differs")
        parsed = [PersistenceStreamKey.from_payload(item) for item in streams]
        if parsed != sorted(set(parsed)) or any(
            key.native_sequence_key.canonical_payload() != native for key in parsed
        ):
            raise ContractValidationError(f"{label} collision stream identities differ")
        if (
            record.get("rationale")
            != "owner-approved independent V2X-Real IC/I2I/VC/V2V observation profiles"
            or any(
                key.dataset_id != "V2X-Real"
                or key.product_id != "full_lidar_cameras"
                or (
                    key.training_component_id,
                    key.observation_profile_id,
                )
                not in {
                    ("v2x_real_ic_train", "ic_multimodal"),
                    ("v2x_real_i2i_train", "i2i_multimodal"),
                    ("v2x_real_vc_train", "vc_multimodal"),
                    ("v2x_real_v2v_train", "v2v_multimodal"),
                }
                for key in parsed
            )
        ):
            raise ContractValidationError(
                f"{label} collision category/rationale is not independently justified"
            )
        canonical_record_bytes.append(_canonical_compact_bytes(record))
    if canonical_record_bytes != sorted(canonical_record_bytes):
        raise ContractValidationError(f"{label} complete collision records are unordered")
    if examples != complete_records[:16]:
        raise ContractValidationError(f"{label} bounded collision examples differ")
    if value.get("collision_record_sha256") != _canonical_compact_sha256(complete_records):
        raise ContractValidationError(f"{label} collision record digest differs")
    return {field: value[field] for field in canonical_fields}


def _validate_selected_collision_census(
    value: object,
    *,
    complete_census: Mapping[str, object],
    label: str,
) -> Mapping[str, object]:
    canonical_fields = {
        "audit_version",
        "audit_policy_id",
        "persistence_stream_policy_id",
        "component_count",
        "stateful_component_count",
        "stateless_component_count",
        "stateful_native_identity_count",
        "stateful_persistence_stream_count",
        "collision_native_identity_count",
        "independent_profile_collision_count",
        "owner_review_collision_count",
        "safe_for_training",
        "component_inventory_summaries",
        "collision_record_sha256",
        "collision_record_examples",
        "collision_record_examples_truncated",
    }
    inventory_fields = {
        "component_id",
        "dataset_id",
        "product_id",
        "observation_profile_id",
        "split",
        "sequence_capable",
        "native_sequence_count",
        "native_sequence_uid_canonical_sha256",
    }
    if not isinstance(value, Mapping) or set(value) != canonical_fields:
        raise ContractValidationError(
            f"{label} selected-catalog collision census is not exact"
        )
    complete_inventories = complete_census.get("component_inventory_summaries")
    selected_inventories = value.get("component_inventory_summaries")
    if (
        not isinstance(complete_inventories, list)
        or not isinstance(selected_inventories, list)
        or not 1 <= len(selected_inventories) <= len(complete_inventories)
    ):
        raise ContractValidationError(
            f"{label} selected-catalog collision inventory coverage differs"
        )
    complete_by_component = {
        row["component_id"]: row
        for row in complete_inventories
        if isinstance(row, Mapping) and isinstance(row.get("component_id"), str)
    }
    selected_component_ids: list[str] = []
    bounded_component_ids: set[str] = set()
    for inventory in selected_inventories:
        component_id = (
            inventory.get("component_id") if isinstance(inventory, Mapping) else None
        )
        complete_inventory = (
            complete_by_component.get(component_id)
            if isinstance(component_id, str)
            else None
        )
        if (
            not isinstance(inventory, Mapping)
            or set(inventory) != inventory_fields
            or not isinstance(component_id, str)
            or not isinstance(complete_inventory, Mapping)
            or any(
                inventory.get(field) != complete_inventory.get(field)
                for field in (
                    "component_id",
                    "dataset_id",
                    "product_id",
                    "observation_profile_id",
                    "split",
                    "sequence_capable",
                )
            )
            or isinstance(inventory.get("native_sequence_count"), bool)
            or not isinstance(inventory.get("native_sequence_count"), int)
            or int(inventory["native_sequence_count"]) < 0
            or int(inventory["native_sequence_count"])
            > int(complete_inventory["native_sequence_count"])
            or not isinstance(
                inventory.get("native_sequence_uid_canonical_sha256"), str
            )
            or not _SHA256_RE.fullmatch(
                str(inventory["native_sequence_uid_canonical_sha256"])
            )
        ):
            raise ContractValidationError(
                f"{label} selected-catalog collision inventory differs"
            )
        if (
            inventory["native_sequence_count"]
            == complete_inventory["native_sequence_count"]
        ):
            if (
                inventory["native_sequence_uid_canonical_sha256"]
                != complete_inventory["native_sequence_uid_canonical_sha256"]
            ):
                raise ContractValidationError(
                    f"{label} selected-catalog complete inventory digest differs"
                )
        else:
            bounded_component_ids.add(component_id)
        selected_component_ids.append(component_id)
    if selected_component_ids != sorted(set(selected_component_ids)):
        raise ContractValidationError(
            f"{label} selected-catalog collision inventory order differs"
        )

    if bounded_component_ids and len(selected_component_ids) != 1:
        raise ContractValidationError(
            f"{label} bounded selected-catalog inventory must name one component"
        )

    selected_components = set(selected_component_ids)
    projected_records: list[dict[str, object]] = []
    complete_records = complete_census.get("complete_collision_records")
    if not isinstance(complete_records, list):
        raise ContractValidationError(
            f"{label} complete collision records are unavailable"
        )
    for record in (complete_records if not bounded_component_ids else []):
        if not isinstance(record, Mapping):
            raise ContractValidationError(
                f"{label} complete collision record is malformed"
            )
        raw_streams = record.get("persistence_stream_keys")
        if not isinstance(raw_streams, list):
            raise ContractValidationError(
                f"{label} complete collision record streams are malformed"
            )
        streams = [
            stream
            for stream in raw_streams
            if isinstance(stream, Mapping)
            and stream.get("training_component_id") in selected_components
        ]
        if len(streams) < 2:
            continue
        projected_records.append(
            {
                "native_sequence_key": record["native_sequence_key"],
                "persistence_stream_keys": streams,
                "category": record["category"],
                "rationale": record["rationale"],
            }
        )

    stateful_inventories = [
        row for row in selected_inventories if row["sequence_capable"] is True
    ]
    total_streams = sum(
        int(row["native_sequence_count"]) for row in stateful_inventories
    )
    unique_native_identities = total_streams - sum(
        len(record["persistence_stream_keys"]) - 1 for record in projected_records
    )
    expected = {
        "audit_version": PERSISTENCE_COLLISION_AUDIT_VERSION,
        "audit_policy_id": PERSISTENCE_COLLISION_AUDIT_POLICY_ID,
        "persistence_stream_policy_id": PERSISTENCE_STREAM_POLICY_ID,
        "component_count": len(selected_inventories),
        "stateful_component_count": len(stateful_inventories),
        "stateless_component_count": len(selected_inventories)
        - len(stateful_inventories),
        "stateful_native_identity_count": unique_native_identities,
        "stateful_persistence_stream_count": total_streams,
        "collision_native_identity_count": len(projected_records),
        "independent_profile_collision_count": len(projected_records),
        "owner_review_collision_count": 0,
        "safe_for_training": True,
        "component_inventory_summaries": selected_inventories,
        "collision_record_sha256": _canonical_compact_sha256(projected_records),
        "collision_record_examples": projected_records[:16],
        "collision_record_examples_truncated": len(projected_records) > 16,
    }
    if dict(value) != expected:
        raise ContractValidationError(
            f"{label} selected-catalog collision census differs"
        )
    return dict(value)


def _validate_persistence_stream_evidence(
    value: object, *, label: str, world_size: int, optimizer_steps: int
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} persistence-stream evidence is absent")
    _reject_ambiguous_sequence_id(value, label=f"{label}.persistence_stream_evidence")
    expected_fields = {
        "policy_id",
        "key_version",
        "key_scheme",
        "key_fields",
        "native_sequence_identity_fields",
        "ambiguous_sequence_id_field_present",
        "native_sequence_uid_rewritten",
        "component_profile_bindings",
        "component_profile_binding_sha256",
        "complete_collision_census",
        "selected_catalog_collision_audit",
        "schedule_preflight_by_rank",
        "schedule_preflight_by_rank_sha256",
        "sequence_ownership_policy_id",
        "ownership_state_sha256",
        "cursor_policy_id",
        "checkpoint_policy_id",
        "persistence_stream_snapshot_binding_scheme",
        "state_cache_policy_id",
        "occurrence_reference_scheme",
        "objective_temporal_transition_policy_id",
        "objective_reduction_policy_id",
        "consumed_evidence_scope_policy_id",
        "same_model_parameters_shared_across_streams",
        "persistence_stream_key_enters_neural_input",
        "implicit_profile_switch_reset",
        "cross_profile_mutable_ledger_sharing",
    }
    if set(value) != expected_fields:
        raise ContractValidationError(
            f"{label} persistence-stream evidence fields are not exact"
        )
    expected_constants = {
        "policy_id": PERSISTENCE_STREAM_POLICY_ID,
        "key_version": PERSISTENCE_STREAM_KEY_VERSION,
        "key_scheme": PERSISTENCE_STREAM_KEY_SCHEME,
        "sequence_ownership_policy_id": SEQUENCE_OWNERSHIP_POLICY_ID,
        "cursor_policy_id": PERSISTENCE_STREAM_CURSOR_POLICY_ID,
        "checkpoint_policy_id": PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID,
        "persistence_stream_snapshot_binding_scheme": (
            PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME
        ),
        "occurrence_reference_scheme": PERSISTENCE_OCCURRENCE_REFERENCE_SCHEME,
        "objective_reduction_policy_id": OBJECTIVE_REDUCTION_POLICY_ID,
        "state_cache_policy_id": (
            "resident_host_canonical_snapshot_per_persistence_stream_v1"
        ),
        "objective_temporal_transition_policy_id": (
            "same_persistence_stream_only_fail_closed_v1"
        ),
        "consumed_evidence_scope_policy_id": (
            "generation_safe_dedup_within_one_persistence_stream_v1"
        ),
    }
    for field, expected in expected_constants.items():
        if value.get(field) != expected:
            raise ContractValidationError(
                f"{label} persistence-stream {field} differs from approved policy"
            )
    if value.get("key_fields") != [
        "dataset_id",
        "product_id",
        "split",
        "native_sequence_uid",
        "training_component_id",
        "observation_profile_id",
    ] or value.get("native_sequence_identity_fields") != [
        "dataset_id",
        "split",
        "native_sequence_uid",
    ]:
        raise ContractValidationError(
            f"{label} native versus persistence-stream identity fields differ"
        )
    expected_booleans = {
        "ambiguous_sequence_id_field_present": False,
        "native_sequence_uid_rewritten": False,
        "same_model_parameters_shared_across_streams": True,
        "persistence_stream_key_enters_neural_input": False,
        "implicit_profile_switch_reset": False,
        "cross_profile_mutable_ledger_sharing": False,
    }
    if any(value.get(field) is not expected for field, expected in expected_booleans.items()):
        raise ContractValidationError(
            f"{label} persistence-stream native/state separation evidence differs"
        )
    bindings = value.get("component_profile_bindings")
    binding_fields = {
        "training_component_id",
        "dataset_id",
        "product_id",
        "split",
        "observation_profile_id",
        "sequence_capable",
    }
    expected_bindings = [
        {
            field: component_id if field == "training_component_id" else row[field]
            for field in binding_fields
        }
        for component_id, row in _frozen_component_bindings().items()
    ]
    if (
        not isinstance(bindings, list)
        or bindings != expected_bindings
        or any(not isinstance(row, Mapping) or set(row) != binding_fields for row in bindings)
        or any(
            any(
                not isinstance(row.get(field), str) or not row.get(field)
                for field in (
                    "training_component_id",
                    "dataset_id",
                    "product_id",
                    "split",
                    "observation_profile_id",
                )
            )
            or not isinstance(row.get("sequence_capable"), bool)
            for row in bindings
        )
        or len({row["training_component_id"] for row in bindings}) != len(bindings)
        or value.get("component_profile_binding_sha256")
        != _canonical_compact_sha256(bindings)
    ):
        raise ContractValidationError(
            f"{label} component/profile binding evidence is malformed"
        )
    census = value.get("complete_collision_census")
    _validate_collision_census(census, label=label)
    selected_audit = value.get("selected_catalog_collision_audit")
    selected_fields = {
        "audit_policy_id",
        "persistence_stream_policy_id",
        "state_cache_key_fields",
        "native_sequence_identity_fields",
        "native_sequence_uid_rewritten",
        "component_profile_scopes_mutable_state_only",
        "implicit_reset_added",
        "complete_component_collision_census",
        "selected_cross_component_shared_native_identity_count",
        "selected_cross_component_shared_native_identity_digest",
        "selected_collision_examples",
        "selected_collision_example_limit",
        "all_selected_native_collisions_have_distinct_streams",
        "safe_for_component_profile_scoped_state_cache",
        "owner_policy_review_required",
    }
    if not isinstance(selected_audit, Mapping) or set(selected_audit) != selected_fields:
        raise ContractValidationError(
            f"{label} selected-catalog persistence audit is malformed"
        )
    selected_census = _validate_selected_collision_census(
        selected_audit.get("complete_component_collision_census"),
        complete_census=census,
        label=label,
    )
    selected_count = selected_audit.get(
        "selected_cross_component_shared_native_identity_count"
    )
    selected_examples = selected_audit.get("selected_collision_examples")
    selected_digest = selected_audit.get(
        "selected_cross_component_shared_native_identity_digest"
    )
    if (
        selected_audit.get("audit_policy_id")
        != PERSISTENCE_COLLISION_AUDIT_POLICY_ID
        or selected_audit.get("persistence_stream_policy_id")
        != PERSISTENCE_STREAM_POLICY_ID
        or selected_audit.get("state_cache_key_fields")
        != value.get("key_fields")
        or selected_audit.get("native_sequence_identity_fields")
        != value.get("native_sequence_identity_fields")
        or selected_audit.get("safe_for_component_profile_scoped_state_cache")
        is not True
        or selected_audit.get("owner_policy_review_required") is not False
        or selected_audit.get("native_sequence_uid_rewritten") is not False
        or selected_audit.get("all_selected_native_collisions_have_distinct_streams")
        is not True
        or selected_audit.get("component_profile_scopes_mutable_state_only") is not True
        or selected_audit.get("implicit_reset_added") is not False
        or selected_audit.get("selected_collision_example_limit") != 16
        or isinstance(selected_count, bool)
        or not isinstance(selected_count, int)
        or selected_count < 0
        or selected_count > int(selected_census["collision_native_identity_count"])
        or not isinstance(selected_examples, list)
        or len(selected_examples) != min(16, selected_count)
        or not isinstance(selected_digest, str)
        or not _SHA256_RE.fullmatch(selected_digest)
        or (
            selected_count <= 16
            and selected_digest != _canonical_compact_sha256(selected_examples)
        )
    ):
        raise ContractValidationError(
            f"{label} selected-catalog persistence audit is malformed"
        )
    preflight = value.get("schedule_preflight_by_rank")
    preflight_fields = {
        "guard_policy_id",
        "optimizer_step_count",
        "local_transition_count",
        "distinct_local_persistence_stream_count",
        "local_transition_count_by_component",
        "transition_canonical_sha256",
        "bounded_transition_examples",
        "bounded_transition_example_limit",
        "all_stateful_schedule_transitions_resolve_exactly_one_stream",
        "prior_current_persistence_stream_mismatch_count",
        "profile_switch_causes_implicit_reset",
        "neural_input_contains_persistence_stream_key",
    }
    if (
        not isinstance(preflight, list)
        or len(preflight) != world_size
        or any(
            not isinstance(row, Mapping)
            or set(row) != preflight_fields
            or row.get("guard_policy_id")
            != "fail_closed_exact_persistence_stream_transition_preflight_v1"
            or row.get("optimizer_step_count") != optimizer_steps
            or isinstance(row.get("local_transition_count"), bool)
            or not isinstance(row.get("local_transition_count"), int)
            or int(row["local_transition_count"]) < 0
            or isinstance(row.get("distinct_local_persistence_stream_count"), bool)
            or not isinstance(row.get("distinct_local_persistence_stream_count"), int)
            or int(row["distinct_local_persistence_stream_count"]) < 0
            or not isinstance(row.get("local_transition_count_by_component"), Mapping)
            or sum(int(count) for count in row["local_transition_count_by_component"].values())
            != int(row["local_transition_count"])
            or row.get("bounded_transition_example_limit") != 32
            or not isinstance(row.get("bounded_transition_examples"), list)
            or len(row["bounded_transition_examples"])
            != min(32, int(row["local_transition_count"]))
            or not isinstance(row.get("transition_canonical_sha256"), str)
            or not _SHA256_RE.fullmatch(str(row["transition_canonical_sha256"]))
            or row.get("all_stateful_schedule_transitions_resolve_exactly_one_stream")
            is not True
            or row.get("prior_current_persistence_stream_mismatch_count") != 0
            or row.get("profile_switch_causes_implicit_reset") is not False
            or row.get("neural_input_contains_persistence_stream_key") is not False
            for row in preflight
        )
        or value.get("schedule_preflight_by_rank_sha256")
        != _canonical_compact_sha256(preflight)
    ):
        raise ContractValidationError(
            f"{label} persistence schedule preflight is incomplete"
        )
    for field in (
        "component_profile_binding_sha256",
        "schedule_preflight_by_rank_sha256",
        "ownership_state_sha256",
    ):
        digest = value.get(field)
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise ContractValidationError(f"{label} persistence {field} is malformed")
    return dict(value)


def _validate_mode_gate_evidence_shape(
    value: object, *, label: str
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} mode-gate evidence is absent")
    expected_fields = {
        "gate_kind",
        "required",
        "artifact_closure_reverified",
        "reference_manifests",
        "reference_global_results",
        "checkpoint_binding",
    }
    if set(value) != expected_fields:
        raise ContractValidationError(f"{label} mode-gate evidence fields are not exact")
    if value.get("gate_kind") not in {
        "none",
        "equivalence_reference",
        "resume_uninterrupted",
        "resume_save_half",
        "resume_load_half",
        "stability_correctness",
        "scale_stage_predecessor",
    }:
        raise ContractValidationError(f"{label} mode-gate kind is invalid")
    if not isinstance(value.get("required"), bool) or not isinstance(
        value.get("artifact_closure_reverified"), bool
    ):
        raise ContractValidationError(f"{label} mode-gate disposition is malformed")
    manifest_fields = {
        "role",
        "path",
        "size_bytes",
        "raw_artifact_sha256",
        "raw_artifact_sha256_scheme",
        "manifest_digest",
        "manifest_digest_scheme",
        "run_id",
        "scaling_study_id",
        "world_size",
        "mode",
        "resume_phase",
    }
    global_fields = {
        "role",
        "path",
        "payload_schema_id",
        "artifact_kind",
        "size_bytes",
        "raw_artifact_sha256",
        "raw_artifact_sha256_scheme",
        "canonical_json_sha256",
        "canonical_json_sha256_scheme",
        "run_id",
        "scaling_study_id",
        "world_size",
        "mode",
        "resume_phase",
    }
    for collection_name, fields in (
        ("reference_manifests", manifest_fields),
        ("reference_global_results", global_fields),
    ):
        rows = value.get(collection_name)
        if not isinstance(rows, list):
            raise ContractValidationError(
                f"{label} mode-gate {collection_name} is malformed"
            )
        roles: set[str] = set()
        paths: set[str] = set()
        for row in rows:
            if not isinstance(row, Mapping) or set(row) != fields:
                raise ContractValidationError(
                    f"{label} mode-gate {collection_name} row is not exact"
                )
            role = row.get("role")
            path = row.get("path")
            if (
                not isinstance(role, str)
                or not _STABLE_ID_RE.fullmatch(role)
                or role in roles
                or not isinstance(path, str)
                or path in paths
            ):
                raise ContractValidationError(
                    f"{label} mode-gate {collection_name} identity is invalid"
                )
            _validate_relative_identity(path)
            roles.add(role)
            paths.add(path)
            size = row.get("size_bytes")
            world_size = row.get("world_size")
            if (
                isinstance(size, bool)
                or not isinstance(size, int)
                or size <= 0
                or isinstance(world_size, bool)
                or not isinstance(world_size, int)
                or world_size not in AUTHORIZED_WORLD_SIZES
                or row.get("raw_artifact_sha256_scheme")
                != RAW_ARTIFACT_SHA256_SCHEME
                or not isinstance(row.get("raw_artifact_sha256"), str)
                or not _SHA256_RE.fullmatch(str(row["raw_artifact_sha256"]))
                or not isinstance(row.get("run_id"), str)
                or not _STABLE_ID_RE.fullmatch(str(row["run_id"]))
                or not isinstance(row.get("scaling_study_id"), str)
                or not _STABLE_ID_RE.fullmatch(str(row["scaling_study_id"]))
                or row.get("mode")
                not in {"reference", "equivalence", "scale", "stability", "resume"}
                or row.get("resume_phase")
                not in {None, "uninterrupted", "save_half", "load_half"}
            ):
                raise ContractValidationError(
                    f"{label} mode-gate {collection_name} provenance is malformed"
                )
            if collection_name == "reference_manifests":
                if (
                    row.get("manifest_digest_scheme") != MANIFEST_DIGEST_SCHEME
                    or not isinstance(row.get("manifest_digest"), str)
                    or not _SHA256_RE.fullmatch(str(row["manifest_digest"]))
                ):
                    raise ContractValidationError(
                        f"{label} referenced manifest digest is malformed"
                    )
            elif (
                row.get("artifact_kind") != "global_result"
                or not isinstance(row.get("payload_schema_id"), str)
                or not _STABLE_ID_RE.fullmatch(str(row["payload_schema_id"]))
                or row.get("canonical_json_sha256_scheme")
                != CANONICAL_JSON_SHA256_SCHEME
                or not isinstance(row.get("canonical_json_sha256"), str)
                or not _SHA256_RE.fullmatch(str(row["canonical_json_sha256"]))
            ):
                raise ContractValidationError(
                    f"{label} referenced global-result identity is malformed"
                )
    checkpoint = value.get("checkpoint_binding")
    if checkpoint is not None:
        checkpoint_fields = {
            "repository_relative_path",
            "size_bytes",
            "raw_artifact_sha256",
            "raw_artifact_sha256_scheme",
            "manifest_digest",
            "manifest_digest_scheme",
            "checkpoint_id",
        }
        if not isinstance(checkpoint, Mapping) or set(checkpoint) != checkpoint_fields:
            raise ContractValidationError(
                f"{label} checkpoint mode-gate binding is not exact"
            )
        path = checkpoint.get("repository_relative_path")
        if not isinstance(path, str):
            raise ContractValidationError(f"{label} checkpoint path is absent")
        _validate_relative_identity(path)
        size = checkpoint.get("size_bytes")
        if (
            isinstance(size, bool)
            or not isinstance(size, int)
            or size <= 0
            or checkpoint.get("raw_artifact_sha256_scheme")
            != RAW_CHECKPOINT_MANIFEST_SHA256_SCHEME
            or checkpoint.get("manifest_digest_scheme") != MANIFEST_DIGEST_SCHEME
            or not isinstance(checkpoint.get("raw_artifact_sha256"), str)
            or not _SHA256_RE.fullmatch(str(checkpoint["raw_artifact_sha256"]))
            or not isinstance(checkpoint.get("manifest_digest"), str)
            or not _SHA256_RE.fullmatch(str(checkpoint["manifest_digest"]))
            or not isinstance(checkpoint.get("checkpoint_id"), str)
            or not _STABLE_ID_RE.fullmatch(str(checkpoint["checkpoint_id"]))
        ):
            raise ContractValidationError(
                f"{label} checkpoint mode-gate provenance is malformed"
            )
    gate_kind = str(value["gate_kind"])
    manifest_roles = [str(row["role"]) for row in value["reference_manifests"]]
    global_roles = [str(row["role"]) for row in value["reference_global_results"]]
    exact_semantics: dict[str, tuple[bool, bool, list[str], bool]] = {
        "none": (False, False, [], False),
        "equivalence_reference": (
            True,
            True,
            ["equivalence_w1_reference"],
            False,
        ),
        "resume_save_half": (
            True,
            True,
            ["resume_uninterrupted_reference"],
            True,
        ),
        "resume_load_half": (
            True,
            True,
            ["resume_uninterrupted_reference", "resume_save_half_predecessor"],
            True,
        ),
        "stability_correctness": (
            True,
            True,
            [
                "stability_w12_physical_correctness_predecessor",
                "stability_w12_trajectory_correctness_predecessor",
            ],
            False,
        ),
    }
    if gate_kind == "resume_uninterrupted":
        allowed_roles = {
            "resume_w1_reference_predecessor",
            "resume_w2_equivalence_predecessor",
            "resume_w12_physical_correctness_predecessor",
        }
        if len(manifest_roles) != 1 or manifest_roles[0] not in allowed_roles:
            raise ContractValidationError(
                f"{label} uninterrupted-resume predecessor role/cardinality is invalid"
            )
        expected = (True, True, manifest_roles, False)
    elif gate_kind == "scale_stage_predecessor":
        if manifest_roles not in (
            ["scale_w1_reference_predecessor"],
            ["scale_w2_equivalence_predecessor"],
            ["scale_lower_world_reference"],
        ):
            raise ContractValidationError(
                f"{label} scale mode-gate role/cardinality is invalid"
            )
        expected = (True, True, manifest_roles, False)
    else:
        expected = exact_semantics[gate_kind]
    expected_required, expected_reverified, expected_roles, expects_checkpoint = expected
    if (
        value["required"] is not expected_required
        or value["artifact_closure_reverified"] is not expected_reverified
        or manifest_roles != expected_roles
        or global_roles != expected_roles
        or (checkpoint is not None) is not expects_checkpoint
    ):
        raise ContractValidationError(
            f"{label} mode-gate semantics/cardinality differ from gate kind"
        )
    return dict(value)


def _validate_measured_schedule_evidence_shape(
    value: object, *, label: str
) -> Mapping[str, object]:
    expected_fields = {
        "scheme",
        "measured_interval_count",
        "ordered_intervals",
        "canonical_json_sha256",
    }
    if not isinstance(value, Mapping) or set(value) != expected_fields:
        raise ContractValidationError(
            f"{label} measured workload schedule evidence is not exact"
        )
    count = value.get("measured_interval_count")
    rows = value.get("ordered_intervals")
    if (
        value.get("scheme") != MEASURED_WORKLOAD_SCHEDULE_SCHEME
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count < 0
        or not isinstance(rows, list)
        or len(rows) != count
    ):
        raise ContractValidationError(
            f"{label} measured workload schedule count/scheme differs"
        )
    prior_step = -1
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != {
            "global_step",
            "component_id",
            "root_type",
        }:
            raise ContractValidationError(
                f"{label} measured workload schedule row is not exact"
            )
        step = row.get("global_step")
        component = row.get("component_id")
        if (
            isinstance(step, bool)
            or not isinstance(step, int)
            or step <= prior_step
            or not isinstance(component, str)
            or not _STABLE_ID_RE.fullmatch(component)
            or row.get("root_type")
            not in {"cooperative_physical", "trajectory_native"}
        ):
            raise ContractValidationError(
                f"{label} measured workload schedule row is malformed/unordered"
            )
        prior_step = step
    digest = value.get("canonical_json_sha256")
    if (
        not isinstance(digest, str)
        or not _SHA256_RE.fullmatch(digest)
        or digest != _canonical_compact_sha256(rows)
    ):
        raise ContractValidationError(
            f"{label} measured workload schedule digest differs"
        )
    return dict(value)


def _validate_stability_measured_schedule(
    arguments: argparse.Namespace, evidence: Mapping[str, object]
) -> None:
    if arguments.mode != "stability":
        return
    intervals = evidence.get("ordered_intervals")
    roots = {
        row.get("root_type")
        for row in intervals
        if isinstance(intervals, list) and isinstance(row, Mapping)
    }
    components = {
        row.get("component_id")
        for row in intervals
        if isinstance(intervals, list) and isinstance(row, Mapping)
    }
    if (
        not {"cooperative_physical", "trajectory_native"} <= roots
        or len(components) < 2
    ):
        raise ContractValidationError(
            "Bounded stability must measure both roots and at least two components"
        )


def _validate_result_binding(
    payload: Mapping[str, Any],
    *,
    label: str,
    arguments: argparse.Namespace,
    implementation: Mapping[str, object],
    artifact_kind: str,
    topology_digest: str,
    rank: int,
    expected_persistence_evidence: Mapping[str, object] | None = None,
    expected_mode_gate_evidence: Mapping[str, object] | None = None,
    expected_measured_schedule_evidence: Mapping[str, object] | None = None,
    expected_runtime: Mapping[str, object] | None = None,
) -> tuple[
    str,
    Mapping[str, object],
    Mapping[str, object],
    Mapping[str, object],
]:
    if payload.get("format_id") != RESULT_FORMAT_ID:
        raise ContractValidationError(
            f"{label} format_id differs from the frozen M2E runner format"
        )
    for field in (
        "pretraining_campaign_started",
        "dataset_mutation",
        "scientific_policy_changed",
    ):
        if payload.get(field) is not False:
            raise ContractValidationError(
                f"{label} no-action evidence {field} differs"
            )
    expected: dict[str, object] = {
        "artifact_kind": artifact_kind,
        "run_id": arguments.run_id,
        "scaling_study_id": arguments.scaling_study_id,
        "world_size": arguments.world_size,
        "topology_digest": topology_digest,
        "topology_digest_scheme": TOPOLOGY_DIGEST_SCHEME,
        "optimizer_steps_executed": arguments.optimizer_steps,
        "rank": rank,
        "resume_phase": _resume_phase(arguments),
    }
    for field, value in expected.items():
        observed = payload.get(field)
        if field in {"rank", "world_size", "optimizer_steps_executed"}:
            observed = _require_integer(observed, label=f"{label} {field}")
        if observed != value:
            raise ContractValidationError(
                f"{label} {field} does not bind the exact M2E run identity"
            )
    contract = payload.get("contract")
    expected_contract = _artifact_contract(arguments)
    if not isinstance(contract, Mapping) or dict(contract) != dict(expected_contract):
        raise ContractValidationError(
            f"{label} artifact contract does not exactly bind mode/root/scaling/"
            "microbatch/backend/precision/resume and persistence policies"
        )
    persistence_evidence = _validate_persistence_stream_evidence(
        payload.get("persistence_stream_evidence"),
        label=label,
        world_size=arguments.world_size,
        optimizer_steps=_contract_optimizer_steps(arguments),
    )
    if expected_persistence_evidence is not None and dict(
        persistence_evidence
    ) != dict(expected_persistence_evidence):
        raise ContractValidationError(
            f"{label} persistence-stream evidence differs across run artifacts"
        )
    producer_identity = payload.get("producer_identity")
    expected_producer_identity = {
        "repository_identity": REPOSITORY_IDENTITY,
        "git_commit_sha": implementation.get("git_commit_sha"),
        "git_dirty": False,
    }
    if (
        not isinstance(producer_identity, Mapping)
        or set(producer_identity) != set(expected_producer_identity)
        or dict(producer_identity) != expected_producer_identity
        or not isinstance(producer_identity.get("git_commit_sha"), str)
        or not _GIT_SHA_RE.fullmatch(str(producer_identity["git_commit_sha"]))
    ):
        raise ContractValidationError(
            f"{label} producer Git identity differs from the capture-time clean candidate"
        )
    runner_invocation_identity = payload.get("runner_invocation_identity")
    expected_runner_invocation_identity = _validate_workload_runner_contract(
        _normalized_workload_command(arguments.workload_command),
        arguments=arguments,
    )
    if (
        not isinstance(runner_invocation_identity, Mapping)
        or dict(runner_invocation_identity) != dict(expected_runner_invocation_identity)
    ):
        raise ContractValidationError(
            f"{label} runner argv identity differs from the stored workload command"
        )
    mode_gate_evidence = _validate_mode_gate_evidence_shape(
        payload.get("mode_gate_evidence"), label=label
    )
    if expected_mode_gate_evidence is not None and dict(
        mode_gate_evidence
    ) != dict(expected_mode_gate_evidence):
        raise ContractValidationError(
            f"{label} mode-gate evidence differs across run artifacts"
        )
    measured_schedule_evidence = _validate_measured_schedule_evidence_shape(
        payload.get("measured_workload_schedule_evidence"), label=label
    )
    if expected_measured_schedule_evidence is not None and dict(
        measured_schedule_evidence
    ) != dict(expected_measured_schedule_evidence):
        raise ContractValidationError(
            f"{label} measured workload schedule differs across run artifacts"
        )
    artifact_runtime = payload.get("runtime")
    if not isinstance(artifact_runtime, Mapping):
        raise ContractValidationError(f"{label} runtime evidence is absent")
    if expected_runtime is not None and dict(artifact_runtime) != dict(
        expected_runtime
    ):
        raise ContractValidationError(
            f"{label} runtime evidence differs across run artifacts"
        )
    outcome = payload.get("outcome")
    if outcome not in {"pass", "fail"}:
        raise ContractValidationError(f"{label} outcome is absent or invalid")
    return (
        str(outcome),
        persistence_evidence,
        mode_gate_evidence,
        measured_schedule_evidence,
    )


def _frozen_interface_identities(
    identity_by_path: Mapping[str, Mapping[str, object]],
) -> Mapping[str, object]:
    result: dict[str, object] = {}
    for name, (version, path, expected_canonical_sha256) in FROZEN_INTERFACES.items():
        identity = identity_by_path.get(path)
        if identity is None:
            raise ContractValidationError(f"Frozen M2E interface identity is absent: {path}")
        if identity.get("canonical_json_sha256") != expected_canonical_sha256:
            raise ContractValidationError(
                f"Frozen M2E interface semantic identity changed: {path}"
            )
        result[name] = {
            "version": version,
            "path": path,
            "raw_checkout_sha256": identity["raw_checkout_sha256"],
            "raw_checkout_sha256_scheme": identity[
                "raw_checkout_sha256_scheme"
            ],
            "canonical_json_sha256": expected_canonical_sha256,
            "canonical_json_sha256_scheme": CANONICAL_JSON_SHA256_SCHEME,
        }
    return result


def _manifest_arguments(manifest: Mapping[str, Any]) -> argparse.Namespace:
    topology = manifest.get("topology")
    workload = manifest.get("workload")
    runtime = manifest.get("runtime")
    policies = manifest.get("policies")
    gate = manifest.get("conditional_scale_gate")
    topology_artifact = manifest.get("topology_result_artifact")
    mode_gate = manifest.get("mode_gate_evidence")
    scaling = manifest.get("scaling_evidence")
    if not all(
        isinstance(value, Mapping)
        for value in (
            topology,
            workload,
            runtime,
            policies,
            gate,
            topology_artifact,
            mode_gate,
            scaling,
        )
    ):
        raise ContractValidationError("Bound M2E manifest structure is incomplete")
    references = mode_gate.get("reference_manifests")
    if not isinstance(references, list):
        raise ContractValidationError("Bound M2E mode-gate references are incomplete")
    role_paths: dict[str, Path] = {}
    for row in references:
        if not isinstance(row, Mapping) or not isinstance(row.get("role"), str) or not isinstance(
            row.get("path"), str
        ):
            raise ContractValidationError("Bound M2E mode-gate reference is malformed")
        role_paths[str(row["role"])] = ROOT / str(row["path"])
    predecessor_path = gate.get("predecessor_manifest_path")
    scaling_path = scaling.get("reference_manifest_path")
    declared_results = manifest.get("result_artifacts")
    result_paths = (
        [
            ROOT / str(row["path"])
            for row in declared_results
            if isinstance(row, Mapping) and isinstance(row.get("path"), str)
        ]
        if isinstance(declared_results, list)
        else []
    )
    declared_ranks = manifest.get("rank_result_artifacts")
    rank_paths = (
        [
            (int(row["rank"]), ROOT / str(row["path"]))
            for row in declared_ranks
            if isinstance(row, Mapping)
            and isinstance(row.get("rank"), int)
            and not isinstance(row.get("rank"), bool)
            and isinstance(row.get("path"), str)
        ]
        if isinstance(declared_ranks, list)
        else []
    )
    return argparse.Namespace(
        run_id=manifest.get("run_id"),
        scaling_study_id=manifest.get("scaling_study_id"),
        world_size=topology.get("world_size"),
        nodes=topology.get("node_count"),
        processes_per_node=topology.get("processes_per_node"),
        backend=runtime.get("backend"),
        launcher_policy_id=runtime.get("launcher_policy_id"),
        mode=workload.get("mode"),
        root_family=workload.get("root_family"),
        scaling_semantics=workload.get("scaling_semantics"),
        global_batch_size=workload.get("nominal_global_batch_capacity"),
        per_rank_microbatch_size=workload.get("per_rank_microbatch_size"),
        last_batch_policy=policies.get("last_batch_policy"),
        optimizer_steps=workload.get("optimizer_steps_executed"),
        contract_optimizer_steps=workload.get("optimizer_steps_planned"),
        optimizer_steps_maximum=workload.get("optimizer_steps_maximum"),
        precision=workload.get("precision"),
        resume_phase=topology_artifact.get("resume_phase"),
        conditional_scale_approval_id=gate.get("approval_id"),
        conditional_predecessor_manifest=(
            ROOT / str(predecessor_path)
            if isinstance(predecessor_path, str)
            else None
        ),
        scaling_reference_manifest=(
            ROOT / str(scaling_path) if isinstance(scaling_path, str) else None
        ),
        equivalence_reference_manifest=role_paths.get(
            "equivalence_w1_reference"
        ),
        scale_predecessor_manifest=(
            role_paths.get("scale_w1_reference_predecessor")
            or role_paths.get("scale_w2_equivalence_predecessor")
        ),
        stability_physical_predecessor_manifest=role_paths.get(
            "stability_w12_physical_correctness_predecessor"
        ),
        stability_trajectory_predecessor_manifest=role_paths.get(
            "stability_w12_trajectory_correctness_predecessor"
        ),
        resume_uninterrupted_manifest=role_paths.get(
            "resume_uninterrupted_reference"
        ),
        resume_save_manifest=role_paths.get("resume_save_half_predecessor"),
        resume_correctness_predecessor_manifest=(
            role_paths.get("resume_w1_reference_predecessor")
            or role_paths.get("resume_w2_equivalence_predecessor")
            or role_paths.get("resume_w12_physical_correctness_predecessor")
        ),
        artifact_mode_gate_evidence=dict(mode_gate),
        topology_result=ROOT / str(topology_artifact.get("path")),
        result=result_paths,
        rank_result=rank_paths,
        workload_command=workload.get("command"),
    )


def _verify_declared_artifact(
    declared: object,
    *,
    arguments: argparse.Namespace,
    implementation: Mapping[str, object],
    artifact_kind: str,
    topology_digest: str,
    rank: int,
    expected_persistence_evidence: Mapping[str, object] | None,
    expected_mode_gate_evidence: Mapping[str, object] | None,
    expected_measured_schedule_evidence: Mapping[str, object] | None,
    expected_runtime: Mapping[str, object] | None,
    claimed_paths: set[str],
) -> tuple[
    Mapping[str, Any],
    Mapping[str, object],
    Mapping[str, object],
    Mapping[str, object],
]:
    expected_fields = {
        "path",
        "payload_schema_id",
        "artifact_kind",
        "artifact_contract_sha256",
        "artifact_contract_sha256_scheme",
        "resume_phase",
        "persistence_stream_evidence_sha256",
        "persistence_stream_evidence_sha256_scheme",
        "producer_identity_sha256",
        "producer_identity_sha256_scheme",
        "mode_gate_evidence_sha256",
        "mode_gate_evidence_sha256_scheme",
        "measured_workload_schedule_evidence_sha256",
        "measured_workload_schedule_evidence_sha256_scheme",
        "size_bytes",
        "raw_artifact_sha256",
        "raw_artifact_sha256_scheme",
        "canonical_json_sha256",
        "canonical_json_sha256_scheme",
    }
    is_rank_record = artifact_kind == "rank_result"
    if is_rank_record:
        expected_fields.add("rank")
    if (
        not isinstance(declared, Mapping)
        or set(declared) != expected_fields
        or not isinstance(declared.get("path"), str)
        or (is_rank_record and declared.get("rank") != rank)
    ):
        raise ContractValidationError(
            f"Bound M2E {artifact_kind} artifact record is malformed"
        )
    identity = str(declared["path"])
    if identity in claimed_paths:
        raise ContractValidationError("Bound M2E artifact path is duplicated")
    claimed_paths.add(identity)
    observed, payload = _json_artifact_identity(ROOT / identity)
    if any(declared.get(field) != observed.get(field) for field in observed):
        raise ContractValidationError(
            f"Bound M2E {artifact_kind} artifact binding differs"
        )
    (
        outcome,
        persistence_evidence,
        mode_gate_evidence,
        measured_schedule_evidence,
    ) = _validate_result_binding(
        payload,
        label=f"bound {artifact_kind}",
        arguments=arguments,
        implementation=implementation,
        artifact_kind=artifact_kind,
        topology_digest=topology_digest,
        rank=rank,
        expected_persistence_evidence=expected_persistence_evidence,
        expected_mode_gate_evidence=expected_mode_gate_evidence,
        expected_measured_schedule_evidence=(
            expected_measured_schedule_evidence
        ),
        expected_runtime=expected_runtime,
    )
    if outcome != "pass":
        raise ContractValidationError(f"Bound M2E {artifact_kind} artifact did not pass")
    return (
        payload,
        persistence_evidence,
        mode_gate_evidence,
        measured_schedule_evidence,
    )


def _verify_manifest_closure(
    path: Path,
    *,
    implementation: Mapping[str, object],
    scaling_study_id: str,
    expected_world_size: int,
    _verification_stack: frozenset[str] = frozenset(),
) -> tuple[
    Mapping[str, object],
    Mapping[str, Any],
    argparse.Namespace,
    list[Mapping[str, Any]],
]:
    _resolved_manifest, manifest_identity = _relative_path(path)
    if manifest_identity in _verification_stack:
        raise ContractValidationError("M2E manifest predecessor chain is cyclic")
    verification_stack = _verification_stack | {manifest_identity}
    record, manifest = _json_artifact_identity(path, require_run_artifact=False)
    verify_manifest_digest(manifest)
    _validate_manifest_json_schema(manifest)
    if (
        set(manifest) != MANIFEST_TOP_LEVEL_FIELDS
        or manifest.get("format_id") != FORMAT_ID
        or manifest.get("manifest_version") != MANIFEST_VERSION
        or manifest.get("outcome") != "pass"
        or manifest.get("scaling_study_id") != scaling_study_id
    ):
        raise ContractValidationError("Bound M2E manifest identity/outcome differs")
    candidate = manifest.get("implementation")
    expected_candidate_fields = {
        "git_commit_sha",
        "git_dirty",
        "changed_paths",
        "untracked_paths",
        "predecessor_m2d_tag",
        "predecessor_m2d_report_commit",
        "predecessor_m2d_implementation_commit",
    }
    if (
        not isinstance(implementation, Mapping)
        or set(implementation) != expected_candidate_fields
        or not isinstance(candidate, Mapping)
        or set(candidate) != expected_candidate_fields
        or dict(candidate) != dict(implementation)
        or not isinstance(candidate.get("git_commit_sha"), str)
        or not _GIT_SHA_RE.fullmatch(str(candidate["git_commit_sha"]))
        or candidate.get("git_dirty") is not False
        or candidate.get("changed_paths") != []
        or candidate.get("untracked_paths") != []
        or candidate.get("predecessor_m2d_tag") != PREDECESSOR_TAG
        or candidate.get("predecessor_m2d_report_commit") != PREDECESSOR_REPORT
        or candidate.get("predecessor_m2d_implementation_commit")
        != PREDECESSOR_IMPLEMENTATION
    ):
        raise ContractValidationError("Bound M2E manifest implementation candidate differs")
    arguments = _manifest_arguments(manifest)
    # Reapply the complete public mode/stage contract to every reopened closure;
    # artifact hashes alone cannot make an unauthorized argument tuple valid.
    _validate_argument_semantics(arguments)
    if arguments.world_size != expected_world_size:
        raise ContractValidationError("Bound M2E manifest world size differs")
    topology = manifest.get("topology")
    if not isinstance(topology, Mapping):
        raise ContractValidationError("Bound M2E manifest topology is absent")
    rows = topology.get("ranks")
    topology_digest = topology.get("topology_digest")
    if (
        not isinstance(rows, list)
        or len(rows) != expected_world_size
        or [row.get("rank") if isinstance(row, Mapping) else None for row in rows]
        != list(range(expected_world_size))
        or not isinstance(topology_digest, str)
        or not _SHA256_RE.fullmatch(topology_digest)
    ):
        raise ContractValidationError("Bound M2E manifest topology is incomplete")
    policies = manifest.get("policies")
    if (
        not isinstance(policies, Mapping)
        or policies.get("distributed_config_id")
        != "geoproof-m2e-ddp-xccl-persistence-stream-affine-v0.1.0"
        or policies.get("sequence_ownership_policy") != SEQUENCE_OWNERSHIP_POLICY_ID
        or policies.get("persistence_stream_policy_id")
        != PERSISTENCE_STREAM_POLICY_ID
        or policies.get("persistence_stream_cursor_policy_id")
        != PERSISTENCE_STREAM_CURSOR_POLICY_ID
        or policies.get("persistence_stream_checkpoint_policy_id")
        != PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID
        or policies.get("objective_reduction_policy")
        != OBJECTIVE_REDUCTION_POLICY_ID
    ):
        raise ContractValidationError("Bound M2E manifest policy identity differs")
    workload = manifest.get("workload")
    command = workload.get("command") if isinstance(workload, Mapping) else None
    if (
        not isinstance(command, list)
        or not command
        or command[0] == "--"
        or any(not isinstance(item, str) or not item for item in command)
    ):
        raise ContractValidationError("Bound M2E workload command is not executable")
    runner_invocation_identity = _validate_workload_runner_contract(
        command, arguments=arguments
    )
    if manifest.get("runner_invocation_identity") != runner_invocation_identity:
        raise ContractValidationError(
            "Bound M2E runner argv identity differs from workload command"
        )

    claimed_paths: set[str] = set()
    (
        topology_payload,
        persistence_evidence,
        artifact_mode_gate_evidence,
        artifact_measured_schedule_evidence,
    ) = (
        _verify_declared_artifact(
        manifest.get("topology_result_artifact"),
        arguments=arguments,
        implementation=candidate,
        artifact_kind="topology_result",
        topology_digest=topology_digest,
        rank=0,
        expected_persistence_evidence=None,
        expected_mode_gate_evidence=None,
        expected_measured_schedule_evidence=None,
        expected_runtime=None,
        claimed_paths=claimed_paths,
        )
    )
    reconstructed_topology = _topology(
        topology_payload,
        world_size=expected_world_size,
        node_count=arguments.nodes,
        ppn=arguments.processes_per_node,
        backend=arguments.backend,
    )
    if dict(reconstructed_topology) != dict(topology):
        raise ContractValidationError("Bound M2E topology artifact differs from manifest")
    reconstructed_runtime = _runtime_identity(
        topology_payload,
        backend=arguments.backend,
        launcher_policy_id=arguments.launcher_policy_id,
        bind_environment=False,
    )
    if dict(reconstructed_runtime) != dict(manifest.get("runtime", {})):
        raise ContractValidationError("Bound M2E runtime artifact differs from manifest")

    declared_globals = manifest.get("result_artifacts")
    if not isinstance(declared_globals, list) or not declared_globals:
        raise ContractValidationError("Bound M2E global result artifacts are incomplete")
    global_payloads: list[Mapping[str, Any]] = []
    for declared in declared_globals:
        payload, _, _, _ = _verify_declared_artifact(
            declared,
            arguments=arguments,
            implementation=candidate,
            artifact_kind="global_result",
            topology_digest=topology_digest,
            rank=0,
            expected_persistence_evidence=persistence_evidence,
            expected_mode_gate_evidence=artifact_mode_gate_evidence,
            expected_measured_schedule_evidence=(
                artifact_measured_schedule_evidence
            ),
            expected_runtime=reconstructed_runtime,
            claimed_paths=claimed_paths,
        )
        global_payloads.append(payload)
    declared_ranks = manifest.get("rank_result_artifacts")
    if not isinstance(declared_ranks, list) or len(declared_ranks) != expected_world_size:
        raise ContractValidationError("Bound M2E rank result artifacts are incomplete")
    rank_payloads: list[Mapping[str, Any]] = []
    for rank, declared in enumerate(declared_ranks):
        rank_payload, _, _, _ = _verify_declared_artifact(
            declared,
            arguments=arguments,
            implementation=candidate,
            artifact_kind="rank_result",
            topology_digest=topology_digest,
            rank=rank,
            expected_persistence_evidence=persistence_evidence,
            expected_mode_gate_evidence=artifact_mode_gate_evidence,
            expected_measured_schedule_evidence=(
                artifact_measured_schedule_evidence
            ),
            expected_runtime=reconstructed_runtime,
            claimed_paths=claimed_paths,
        )
        rank_payloads.append(rank_payload)

    _validate_rank_payload_digest_binding(global_payloads, rank_payloads)
    _validate_global_rank_step_reconciliation(
        global_payloads,
        rank_payloads,
        topology_payload=topology_payload,
        world_size=expected_world_size,
        nominal_global_batch_capacity=arguments.global_batch_size,
        per_rank_microbatch_size=arguments.per_rank_microbatch_size,
        last_batch_policy=_last_batch_policy(arguments),
        root_family=arguments.root_family,
        mode=arguments.mode,
        resume_phase=_resume_phase(arguments),
    )
    (
        reconstructed_oracle_binding,
        reconstructed_observed_bundle_binding,
        reconstructed_full_scan_evidence,
    ) = _capture_equivalence_artifact_closure(
        arguments,
        [topology_payload, *global_payloads, *rank_payloads],
    )
    if (
        manifest.get("equivalence_oracle_binding")
        != reconstructed_oracle_binding
        or manifest.get("equivalence_observed_bundle_binding")
        != reconstructed_observed_bundle_binding
        or manifest.get("equivalence_full_scan_evidence")
        != reconstructed_full_scan_evidence
    ):
        raise ContractValidationError(
            "Bound M2E full-tensor equivalence closure differs"
        )

    reconstructed_schedule = _measured_workload_schedule_evidence(global_payloads)
    _validate_stability_measured_schedule(arguments, reconstructed_schedule)
    if (
        dict(reconstructed_schedule) != dict(artifact_measured_schedule_evidence)
        or manifest.get("measured_workload_schedule_evidence")
        != reconstructed_schedule
        or manifest.get("measured_workload_schedule_evidence_sha256")
        != _canonical_compact_sha256(reconstructed_schedule)
        or manifest.get("measured_workload_schedule_evidence_sha256_scheme")
        != CANONICAL_JSON_SHA256_SCHEME
    ):
        raise ContractValidationError(
            "Bound M2E measured workload schedule closure differs"
        )
    reconstructed_mode_gate = _mode_gate_evidence(
        arguments,
        global_payloads,
        implementation=candidate,
        declared_evidence=artifact_mode_gate_evidence,
        verification_stack=verification_stack,
    )
    if (
        manifest.get("mode_gate_evidence") != reconstructed_mode_gate
        or manifest.get("mode_gate_evidence_sha256")
        != _canonical_compact_sha256(reconstructed_mode_gate)
        or manifest.get("mode_gate_evidence_sha256_scheme")
        != MODE_GATE_EVIDENCE_DIGEST_SCHEME
    ):
        raise ContractValidationError("Bound M2E mode-gate closure differs")
    reconstructed_checkpoint_closure = _distributed_checkpoint_closure(
        arguments,
        mode_gate=reconstructed_mode_gate,
        global_payload=global_payloads[0],
        rank_payloads=rank_payloads,
        topology_payload=topology_payload,
        implementation=candidate,
    )
    if manifest.get("distributed_checkpoint_closure") != (
        reconstructed_checkpoint_closure
    ):
        raise ContractValidationError(
            "Bound M2E distributed checkpoint closure differs"
        )

    batch_cardinality = _batch_cardinality_evidence(arguments, global_payloads)
    expected_policies = {
        "distributed_config_id": (
            "geoproof-m2e-ddp-xccl-persistence-stream-affine-v0.1.0"
        ),
        "objective_reduction_policy": OBJECTIVE_REDUCTION_POLICY_ID,
        "root_family_policy": "all_ranks_same_root_family_and_component_v1",
        "mixture_draw_policy": "m2d_typed_root_mixture_global_step_draw_v1",
        "sequence_ownership_policy": SEQUENCE_OWNERSHIP_POLICY_ID,
        "persistence_stream_policy_id": PERSISTENCE_STREAM_POLICY_ID,
        "persistence_stream_cursor_policy_id": PERSISTENCE_STREAM_CURSOR_POLICY_ID,
        "persistence_stream_checkpoint_policy_id": (
            PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID
        ),
        "persistence_occurrence_reference_scheme": (
            PERSISTENCE_OCCURRENCE_REFERENCE_SCHEME
        ),
        "chronology_policy": "strict_authoritative_sequence_order_v1",
        "sample_uniqueness_policy": "canonical_sample_occurrence_global_unique_v1",
        "last_batch_policy": batch_cardinality["last_batch_policy"],
        "rank_batch_cardinality_policy": batch_cardinality[
            "rank_batch_cardinality_policy"
        ],
        "checkpoint_policy": (
            "immutable_rank_artifacts_then_atomic_global_manifest_v1"
        ),
        "same_world_size_resume_only": True,
        "learning_rate_scaling": "none_during_m2e_validation",
    }
    if manifest.get("policies") != expected_policies:
        raise ContractValidationError("Bound M2E full policy projection differs")
    expected_workload = {
        "mode": arguments.mode,
        "root_family": arguments.root_family,
        "scaling_semantics": arguments.scaling_semantics,
        "nominal_global_batch_capacity": batch_cardinality[
            "nominal_global_batch_capacity"
        ],
        "realized_global_batch_min": batch_cardinality[
            "realized_global_batch_min"
        ],
        "realized_global_batch_max": batch_cardinality[
            "realized_global_batch_max"
        ],
        "realized_global_batch_sizes": batch_cardinality[
            "realized_global_batch_sizes"
        ],
        "realized_global_batch_size_source": batch_cardinality[
            "realized_global_batch_size_source"
        ],
        "per_rank_microbatch_size": arguments.per_rank_microbatch_size,
        "optimizer_steps_planned": _contract_optimizer_steps(arguments),
        "optimizer_steps_executed": arguments.optimizer_steps,
        "optimizer_steps_maximum": arguments.optimizer_steps_maximum,
        "precision": arguments.precision,
        "backbone_candidate": "A_frozen_default",
        "resume_phase": _resume_phase(arguments),
        "command": _normalized_workload_command(arguments.workload_command),
    }
    if manifest.get("workload") != expected_workload:
        raise ContractValidationError(
            "Bound M2E workload/cardinality reconstruction differs"
        )
    expected_persistence = {
        "policy_id": PERSISTENCE_STREAM_POLICY_ID,
        "key_version": PERSISTENCE_STREAM_KEY_VERSION,
        "key_scheme": PERSISTENCE_STREAM_KEY_SCHEME,
        "key_payload_fields": [
            "policy_id",
            "key_version",
            "key_scheme",
            "dataset_id",
            "product_id",
            "split",
            "native_sequence_uid",
            "training_component_id",
            "observation_profile_id",
        ],
        "native_provenance_payload_fields": [
            "dataset_id",
            "split",
            "native_sequence_uid",
        ],
        "ambiguous_sequence_id_field_forbidden": True,
        "persistence_stream_snapshot_binding_scheme": (
            PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME
        ),
        "runner_evidence": dict(persistence_evidence),
        "runner_evidence_sha256": _canonical_compact_sha256(
            persistence_evidence
        ),
        "runner_evidence_sha256_scheme": PERSISTENCE_EVIDENCE_DIGEST_SCHEME,
    }
    if manifest.get("persistence_stream") != expected_persistence:
        raise ContractValidationError(
            "Bound M2E persistence-stream manifest projection differs"
        )
    expected_nonclaims = {
        "full_pretraining_campaign": False,
        "foundation_model_accuracy": False,
        "benchmark_results": False,
        "vlm_or_language_integration": False,
        "verifier_work": False,
        "fsdp_default": False,
        "dataset_mutation": False,
    }
    if manifest.get("nonclaims") != expected_nonclaims:
        raise ContractValidationError("Bound M2E nonclaims differ")

    declared_identities = manifest.get("identity_files")
    if not isinstance(declared_identities, list):
        raise ContractValidationError("Bound M2E identity-file inventory is absent")
    declared_paths = [
        row.get("path") if isinstance(row, Mapping) else None
        for row in declared_identities
    ]
    mandatory_tools = {
        path for path in PRODUCER_TOOL_PATHS if (ROOT / path).is_file()
    }
    expected_identity_paths = set(IDENTITY_PATHS) | mandatory_tools
    if (
        any(not isinstance(path, str) for path in declared_paths)
        or declared_paths != sorted(set(declared_paths))
        or set(declared_paths) != expected_identity_paths
    ):
        raise ContractValidationError(
            "Bound M2E identity-file inventory is incomplete/ambiguous"
        )
    rebuilt_identities = [
        _checkout_file_identity(ROOT / str(path)) for path in declared_paths
    ]
    if declared_identities != rebuilt_identities:
        raise ContractValidationError(
            "Bound M2E identity-file raw/canonical bytes differ from checkout"
        )
    reconstructed_scaling = _scaling_evidence(
        arguments,
        global_payloads,
        implementation=candidate,
        verification_stack=verification_stack,
    )
    if manifest.get("scaling_evidence") != reconstructed_scaling:
        raise ContractValidationError("Bound M2E scaling evidence closure differs")
    reconstructed_conditional = _conditional_scale_gate(
        arguments,
        implementation=candidate,
        scaling_evidence=reconstructed_scaling,
        verification_stack=verification_stack,
    )
    if manifest.get("conditional_scale_gate") != reconstructed_conditional:
        raise ContractValidationError(
            "Bound M2E conditional scale-gate closure differs"
        )
    expected_producer = {
        "repository_identity": REPOSITORY_IDENTITY,
        "git_commit_sha": candidate["git_commit_sha"],
        "git_dirty": False,
    }
    if manifest.get("artifact_producer_identity") != expected_producer:
        raise ContractValidationError(
            "Bound M2E artifact producer identity differs from implementation"
        )

    frozen = manifest.get("frozen_interfaces")
    if not isinstance(frozen, Mapping) or set(frozen) != set(FROZEN_INTERFACES):
        raise ContractValidationError("Bound M2E frozen interface set differs")
    for name, (version, identity, canonical_digest) in FROZEN_INTERFACES.items():
        interface = frozen.get(name)
        checkout_identity = _checkout_file_identity(ROOT / identity)
        if (
            not isinstance(interface, Mapping)
            or set(interface)
            != {
                "version",
                "path",
                "raw_checkout_sha256",
                "raw_checkout_sha256_scheme",
                "canonical_json_sha256",
                "canonical_json_sha256_scheme",
            }
            or interface.get("version") != version
            or interface.get("path") != identity
            or interface.get("raw_checkout_sha256")
            != checkout_identity["raw_checkout_sha256"]
            or interface.get("canonical_json_sha256") != canonical_digest
            or interface.get("canonical_json_sha256_scheme")
            != CANONICAL_JSON_SHA256_SCHEME
            or interface.get("raw_checkout_sha256_scheme")
            != RAW_CHECKOUT_SHA256_SCHEME
        ):
            raise ContractValidationError(f"Bound M2E frozen interface differs: {name}")
    siglip = manifest.get("siglip2_identity")
    if siglip != {
        "model_id": SIGLIP2_MODEL_ID,
        "revision": SIGLIP2_REVISION,
        "weight_sha256": SIGLIP2_WEIGHT_SHA256,
        "weight_sha256_scheme": "sha256_raw_model_weight_file_bytes_v1",
        "weight_size_bytes": SIGLIP2_WEIGHT_SIZE_BYTES,
        "frozen": True,
    }:
        raise ContractValidationError("Bound M2E SigLIP2 identity differs")
    return record, manifest, arguments, global_payloads


def _mode_reference_bundle(
    path: Path,
    *,
    role: str,
    implementation: Mapping[str, object],
    scaling_study_id: str,
    expected_world_size: int,
    verification_stack: frozenset[str],
) -> tuple[
    Mapping[str, object],
    Mapping[str, object],
    argparse.Namespace,
    Mapping[str, Any],
]:
    record, manifest, arguments, global_payloads = _verify_manifest_closure(
        path,
        implementation=implementation,
        scaling_study_id=scaling_study_id,
        expected_world_size=expected_world_size,
        _verification_stack=verification_stack,
    )
    declared_globals = manifest.get("result_artifacts")
    if (
        not isinstance(declared_globals, list)
        or len(declared_globals) != 1
        or len(global_payloads) != 1
        or not isinstance(declared_globals[0], Mapping)
    ):
        raise ContractValidationError(
            f"Mode-gate reference {role} requires exactly one global result"
        )
    declared_global = declared_globals[0]
    manifest_row = {
        "role": role,
        "path": record["path"],
        "size_bytes": record["size_bytes"],
        "raw_artifact_sha256": record["raw_artifact_sha256"],
        "raw_artifact_sha256_scheme": record["raw_artifact_sha256_scheme"],
        "manifest_digest": manifest["manifest_digest"],
        "manifest_digest_scheme": manifest["manifest_digest_scheme"],
        "run_id": manifest["run_id"],
        "scaling_study_id": manifest["scaling_study_id"],
        "world_size": arguments.world_size,
        "mode": arguments.mode,
        "resume_phase": arguments.resume_phase,
    }
    global_row = {
        "role": role,
        "path": declared_global["path"],
        "payload_schema_id": declared_global["payload_schema_id"],
        "artifact_kind": declared_global["artifact_kind"],
        "size_bytes": declared_global["size_bytes"],
        "raw_artifact_sha256": declared_global["raw_artifact_sha256"],
        "raw_artifact_sha256_scheme": declared_global[
            "raw_artifact_sha256_scheme"
        ],
        "canonical_json_sha256": declared_global["canonical_json_sha256"],
        "canonical_json_sha256_scheme": declared_global[
            "canonical_json_sha256_scheme"
        ],
        "run_id": manifest["run_id"],
        "scaling_study_id": manifest["scaling_study_id"],
        "world_size": arguments.world_size,
        "mode": arguments.mode,
        "resume_phase": arguments.resume_phase,
    }
    return manifest_row, global_row, arguments, global_payloads[0]


def _checkpoint_mode_binding(
    proposed: object,
    *,
    global_payload: Mapping[str, Any],
    expected_world_size: int,
    expected_run_id: str,
) -> Mapping[str, object]:
    if not isinstance(proposed, Mapping):
        raise ContractValidationError("Resume mode requires a checkpoint binding")
    checkpoint = global_payload.get("checkpoint")
    if not isinstance(checkpoint, Mapping):
        raise ContractValidationError("Resume global result lacks checkpoint evidence")
    repository_path = proposed.get("repository_relative_path")
    if not isinstance(repository_path, str):
        raise ContractValidationError("Resume checkpoint repository path is absent")
    resolved, identity = _relative_path(ROOT / repository_path)
    relative = checkpoint.get("manifest_relative_path")
    if (
        not isinstance(relative, str)
        or not identity.endswith(f"/resume-checkpoint/{relative}")
    ):
        raise ContractValidationError(
            "Resume checkpoint path differs from the save-global binding"
        )
    raw = resolved.read_bytes() if resolved.is_file() else b""
    if not raw:
        raise ContractValidationError("Resume checkpoint manifest is missing")
    manifest = _parse_json(resolved, label="distributed checkpoint manifest")
    if raw != _canonical_line(manifest):
        raise ContractValidationError(
            "Distributed checkpoint manifest bytes are not canonical"
        )
    recorded_digest = manifest.get("manifest_digest")
    digest_preimage = dict(manifest)
    digest_preimage["manifest_digest"] = None
    if (
        manifest.get("format_id")
        != "geoproof-distributed-checkpoint-manifest-canonical-json-v1"
        or manifest.get("manifest_version") != "0.1.0"
        or manifest.get("manifest_digest_scheme") != MANIFEST_DIGEST_SCHEME
        or not isinstance(recorded_digest, str)
        or not _SHA256_RE.fullmatch(recorded_digest)
        or _manifest_digest(digest_preimage) != recorded_digest
        or manifest.get("checkpoint_id") != checkpoint.get("checkpoint_id")
        or manifest.get("run_id") != expected_run_id
        or not isinstance(manifest.get("topology"), Mapping)
        or manifest["topology"].get("world_size") != expected_world_size
    ):
        raise ContractValidationError(
            "Distributed checkpoint manifest identity/digest differs"
        )
    raw_sha256 = hashlib.sha256(raw).hexdigest()
    if (
        checkpoint.get("manifest_sha256") != raw_sha256
        or checkpoint.get("manifest_digest") != recorded_digest
    ):
        raise ContractValidationError(
            "Resume global result checkpoint hashes differ from the immutable manifest"
        )
    return {
        "repository_relative_path": identity,
        "size_bytes": len(raw),
        "raw_artifact_sha256": raw_sha256,
        "raw_artifact_sha256_scheme": RAW_CHECKPOINT_MANIFEST_SHA256_SCHEME,
        "manifest_digest": recorded_digest,
        "manifest_digest_scheme": MANIFEST_DIGEST_SCHEME,
        "checkpoint_id": manifest["checkpoint_id"],
    }


def _capture_checkpoint_identity(
    implementation: Mapping[str, object],
) -> object:
    """Rebuild the executable checkpoint identity from the current checkout.

    Imports stay checkpoint-only so ordinary manifest inspection does not load
    Torch or the training runner on login nodes.
    """

    from geoproof.training.checkpoint import TrainingCheckpointIdentity
    from geoproof.training.distributed_checkpoint import (
        DistributedCheckpointIdentity,
    )
    from geoproof.training.provenance import (
        PretrainedArtifactIdentity,
        SchemaIdentity,
    )
    from geoproof.training.types import (
        DATASET_MIXTURE_VERSION,
        OBJECTIVE_REGISTRY_VERSION,
        TRAINING_INTERFACE_VERSION,
    )

    interface_rows = (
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
    interfaces = tuple(
        SchemaIdentity(
            name=name,
            version=version,
            schema_repository_relative_path=path,
            schema_sha256=_file_sha256(ROOT / path),
        )
        for name, version, path in interface_rows
    )
    training_path = "configs/training/geoproof_distributed_training_v0_1.yaml"
    objective_path = "configs/training/geoproof_pretraining_objectives_v0_1.yaml"
    mixture_path = "configs/training/geoproof_dataset_mixture_v0_1.yaml"
    checkpoint_path = "configs/training/geoproof_distributed_checkpoint_v0_1.yaml"
    training = TrainingCheckpointIdentity(
        architecture_config_repository_relative_path=training_path,
        architecture_config_sha256=_file_sha256(ROOT / training_path),
        training_interface_version=TRAINING_INTERFACE_VERSION,
        precision_policy_id="geoproof-m2e-xpu-bf16-fp32-islands-v1",
        interfaces=interfaces,
        objective_registry_version=OBJECTIVE_REGISTRY_VERSION,
        objective_registry_config_repository_relative_path=objective_path,
        objective_registry_config_sha256=_file_sha256(ROOT / objective_path),
        dataset_mixture_version=DATASET_MIXTURE_VERSION,
        dataset_mixture_config_repository_relative_path=mixture_path,
        dataset_mixture_config_sha256=_file_sha256(ROOT / mixture_path),
        git_commit_sha=str(implementation["git_commit_sha"]),
        git_dirty=False,
        repository_identity=REPOSITORY_IDENTITY,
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
            schema_repository_relative_path=(
                "schemas/geoproof_distributed_training_manifest_v0_1.schema.json"
            ),
            schema_sha256=_file_sha256(
                ROOT / "schemas/geoproof_distributed_training_manifest_v0_1.schema.json"
            ),
        ),
        distributed_training_config_repository_relative_path=training_path,
        distributed_training_config_sha256=_file_sha256(ROOT / training_path),
        distributed_checkpoint_manifest_schema=SchemaIdentity(
            name="distributed_checkpoint_manifest",
            version="0.1.0",
            schema_repository_relative_path=(
                "schemas/geoproof_distributed_checkpoint_manifest_v0_1.schema.json"
            ),
            schema_sha256=_file_sha256(
                ROOT / "schemas/geoproof_distributed_checkpoint_manifest_v0_1.schema.json"
            ),
        ),
        distributed_checkpoint_schema=SchemaIdentity(
            name="distributed_checkpoint",
            version="0.1.0",
            schema_repository_relative_path=(
                "schemas/geoproof_distributed_checkpoint_v0_1.schema.json"
            ),
            schema_sha256=_file_sha256(
                ROOT / "schemas/geoproof_distributed_checkpoint_v0_1.schema.json"
            ),
        ),
        distributed_checkpoint_config_repository_relative_path=checkpoint_path,
        distributed_checkpoint_config_sha256=_file_sha256(ROOT / checkpoint_path),
    )


def _capture_full_tensor_state_digest(
    value: object, *, state_kind: str
) -> Mapping[str, object]:
    """Independently reproduce the runner's complete mutable-state digest."""

    import torch

    tensor_count = 0
    tensor_bytes = 0

    def visit(item: object, path: str) -> object:
        nonlocal tensor_count, tensor_bytes
        if isinstance(item, torch.Tensor):
            tensor = item.detach().contiguous().cpu()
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
                for key, nested in sorted(
                    item.items(), key=lambda pair: str(pair[0])
                )
            }
        if isinstance(item, (tuple, list)):
            return [
                visit(nested, f"{path}.{index}")
                for index, nested in enumerate(item)
            ]
        if isinstance(item, (str, int, float, bool)) or item is None:
            return item
        raise ContractValidationError(
            f"Unsupported checkpoint value in complete {state_kind} digest: "
            f"{type(item).__name__}"
        )

    structure = visit(value, state_kind)
    return {
        "scheme": "canonical_structure_with_every_tensor_full_raw_bytes_sha256_v1",
        "state_kind": state_kind,
        "canonical_sha256": _canonical_compact_sha256(structure),
        "tensor_count": tensor_count,
        "tensor_bytes": tensor_bytes,
        "full_tensor_scan_performed": True,
        "frozen_siglip_parameter_bytes_included": False,
    }


def _capture_rng_state_digest(value: object) -> Mapping[str, object]:
    """Independently reproduce the runner's portable full RNG envelope digest."""

    import torch

    def portable(item: object) -> object:
        if isinstance(item, torch.Tensor):
            tensor = item.detach().contiguous()
            raw = tensor.reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
            return {
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
                "raw_sha256": hashlib.sha256(raw).hexdigest(),
            }
        if isinstance(item, Mapping):
            return {
                str(key): portable(nested)
                for key, nested in sorted(
                    item.items(), key=lambda pair: str(pair[0])
                )
            }
        if isinstance(item, (tuple, list)):
            return [portable(nested) for nested in item]
        if isinstance(item, (str, int, float, bool)) or item is None:
            return item
        raise ContractValidationError(
            "Checkpoint RNG state contains an unsupported value"
        )

    return {
        "scheme": "canonical_rng_envelope_with_raw_tensor_sha256_v1",
        "digest": _canonical_compact_sha256(portable(value)),
    }


def _checkpoint_trainable_parameter_names(
    rank_payload: Mapping[str, Any],
) -> tuple[str, ...]:
    groups = rank_payload.get("parameter_group_identity")
    if not isinstance(groups, list) or len(groups) != 3:
        raise ContractValidationError(
            "Checkpoint rank parameter-group identity is absent"
        )
    names: list[str] = []
    for expected_group, row in zip(
        ("backbone", "new_heads", "base"), groups, strict=True
    ):
        if not isinstance(row, Mapping) or row.get("group_id") != expected_group:
            raise ContractValidationError(
                "Checkpoint rank parameter-group ordering differs"
            )
        row_names = row.get("parameter_names")
        if not isinstance(row_names, list) or any(
            not isinstance(name, str) or not name for name in row_names
        ):
            raise ContractValidationError(
                "Checkpoint rank parameter-name inventory is malformed"
            )
        names.extend(row_names)
    if len(names) != len(set(names)):
        raise ContractValidationError(
            "Checkpoint rank parameter-name inventory repeats"
        )
    return tuple(sorted(names))


def _validate_checkpoint_shard_state_binding(
    shard: Mapping[str, Any],
    rank_payload: Mapping[str, Any],
    *,
    phase: str,
    topology: object | None = None,
    rank: int | None = None,
) -> None:
    """Bind actual decoded shard state to save-final or load-initial evidence."""

    prefix = "final" if phase == "save_half" else "initial"
    model_state = shard.get("model_state")
    optimizer_state = shard.get("optimizer_state")
    scheduler_state = shard.get("scheduler_state")
    rng_state = shard.get("rng_state")
    if not all(
        isinstance(value, Mapping)
        for value in (model_state, optimizer_state, scheduler_state, rng_state)
    ):
        raise ContractValidationError(
            "Decoded distributed checkpoint mutable state is malformed"
        )
    names = _checkpoint_trainable_parameter_names(rank_payload)
    if any(name not in model_state for name in names):
        raise ContractValidationError(
            "Distributed checkpoint omits a declared trainable parameter"
        )
    trainable_state = {name: model_state[name] for name in names}
    expected: dict[str, object] = {
        f"{prefix}_full_trainable_state_digest": (
            _capture_full_tensor_state_digest(
                trainable_state, state_kind="model_trainable_parameters"
            )
        ),
        f"{prefix}_full_checkpoint_model_state_digest": (
            _capture_full_tensor_state_digest(
                model_state, state_kind="checkpoint_mutable_model_state"
            )
        ),
        f"{prefix}_full_optimizer_state_digest": (
            _capture_full_tensor_state_digest(
                optimizer_state, state_kind="optimizer_state"
            )
        ),
        f"{prefix}_scheduler_state": dict(scheduler_state),
    }
    if phase == "save_half":
        expected[f"{prefix}_rng_state"] = _capture_rng_state_digest(rng_state)
    else:
        if topology is None or rank is None:
            raise ContractValidationError(
                "Resume load checkpoint RNG binding lacks rank topology"
            )
        from geoproof.training.distributed_checkpoint import (
            distributed_rank_local_rng_state_digest,
        )

        expected[f"{prefix}_rank_local_rng_state_digest"] = (
            distributed_rank_local_rng_state_digest(
                rng_state,
                topology=topology,
                rank=rank,
            )
        )
    for field, reconstructed in expected.items():
        if rank_payload.get(field) != reconstructed:
            raise ContractValidationError(
                f"Distributed checkpoint shard {field} differs from rank evidence"
            )


def _checkpoint_topology_projection(
    arguments: argparse.Namespace,
    *,
    runtime: Mapping[str, object],
    topology_rows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Reconstruct the checkpoint topology from the bound run evidence."""

    hosts = tuple(sorted({str(row["hostname"]) for row in topology_rows}))
    host_indices = {hostname: index for index, hostname in enumerate(hosts)}
    execution_environment = "pbs" if arguments.backend == "xccl" else "local"
    return {
        "world_size": arguments.world_size,
        "node_count": len(hosts),
        "processes_per_node": arguments.processes_per_node,
        "backend": arguments.backend,
        "device_type": "xpu" if arguments.backend == "xccl" else "cpu",
        "execution_environment": execution_environment,
        "pbs": (
            {
                "job_id": runtime.get("pbs_job_id"),
                "queue": runtime.get("pbs_queue"),
                "select": runtime.get("pbs_select"),
                "place": runtime.get("pbs_place"),
            }
            if execution_environment == "pbs"
            else None
        ),
        "placements": [
            {
                "rank": rank,
                "node_index": host_indices[str(row["hostname"])],
                "local_rank": int(row["local_rank"]),
                "device_index": int(row.get("device_index") or row["local_rank"]),
            }
            for rank, row in enumerate(topology_rows)
        ],
    }


def _logical_checkpoint_topology(value: object) -> Mapping[str, object]:
    """Project checkpoint topology while excluding allocation-specific PBS IDs."""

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
    if not isinstance(value, Mapping) or set(value) != required:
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


def _validate_stability_migration_attestation_closure(
    value: object,
    *,
    checkpoint_root: Path,
    checkpoint_root_identity: str,
    checkpoint: Mapping[str, object],
    arguments: argparse.Namespace,
    implementation: Mapping[str, object],
    rank_payloads: Sequence[Mapping[str, Any]],
) -> None:
    from geoproof.training.checkpoint import TrainingProgress
    from geoproof.training.distributed_checkpoint import (
        DISTRIBUTED_CHECKPOINT_MANIFEST_FORMAT_ID,
        DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION,
        DISTRIBUTED_CHECKPOINT_VERSION,
        MANIFEST_DIGEST_SCHEME as CHECKPOINT_MANIFEST_DIGEST_SCHEME,
        PUBLICATION_POLICY_ID,
        RESUME_POLICY_ID,
        _load_manifest,
        _topology_from_manifest,
    )

    wrapper_fields = {
        "checkpoint_relative_path",
        "file_sha256",
        "canonical_payload_sha256",
        "payload",
    }
    if not isinstance(value, Mapping) or set(value) != wrapper_fields:
        raise ContractValidationError(
            "Stability migration attestation binding is malformed"
        )
    relative = value.get("checkpoint_relative_path")
    if relative != "migration-attestation.json":
        raise ContractValidationError(
            "Stability migration attestation path is not exact"
        )
    attestation_path = (checkpoint_root / str(relative)).resolve()
    try:
        attestation_path.relative_to(checkpoint_root.resolve())
    except ValueError as error:
        raise ContractValidationError(
            "Stability migration attestation escapes its checkpoint root"
        ) from error
    raw = attestation_path.read_bytes() if attestation_path.is_file() else b""
    payload = _parse_json(
        attestation_path, label="stability checkpoint migration attestation"
    )
    if (
        not raw
        or raw != _canonical_line(payload)
        or hashlib.sha256(raw).hexdigest() != value.get("file_sha256")
        or payload != value.get("payload")
    ):
        raise ContractValidationError(
            "Stability migration attestation bytes/binding differ"
        )
    payload_fields = {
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
    digest_input = dict(payload)
    digest_input["canonical_payload_sha256"] = None
    claimed_digest = payload.get("canonical_payload_sha256")
    if (
        set(payload) != payload_fields
        or payload.get("format_id")
        != STABILITY_CHECKPOINT_MIGRATION_ATTESTATION_FORMAT_ID
        or payload.get("migration_policy_id")
        != STABILITY_CHECKPOINT_MIGRATION_POLICY_ID
        or payload.get("canonical_payload_sha256_scheme")
        != DECLARED_PAYLOAD_SHA256_SCHEME
        or claimed_digest != _canonical_compact_sha256(digest_input)
        or claimed_digest != value.get("canonical_payload_sha256")
        or payload.get("target_git_commit_sha")
        != implementation.get("git_commit_sha")
        or not _GIT_SHA_RE.fullmatch(
            str(payload.get("source_git_commit_sha", ""))
        )
        or payload.get("source_git_commit_sha")
        == payload.get("target_git_commit_sha")
        or payload.get("scientific_state_changed") is not False
        or payload.get("pretraining_optimizer_steps_executed") != 0
    ):
        raise ContractValidationError(
            "Stability migration attestation identity/digest differs"
        )

    checkpoint_fields = {
        "checkpoint_root_repository_relative_path",
        "run_id",
        "completed_global_steps",
        "checkpoint_id",
        "manifest_relative_path",
        "manifest_sha256",
    }
    source = payload.get("source_checkpoint")
    target = payload.get("target_checkpoint")
    expected_target = {
        "checkpoint_root_repository_relative_path": checkpoint_root_identity,
        "run_id": arguments.run_id,
        "completed_global_steps": checkpoint["completed_global_steps"],
        "checkpoint_id": checkpoint["checkpoint_id"],
        "manifest_relative_path": checkpoint["manifest_relative_path"],
        "manifest_sha256": checkpoint["manifest_sha256"],
    }
    if (
        not isinstance(source, Mapping)
        or set(source) != checkpoint_fields
        or not isinstance(target, Mapping)
        or set(target) != checkpoint_fields
        or dict(target) != expected_target
        or source.get("completed_global_steps")
        != target.get("completed_global_steps")
    ):
        raise ContractValidationError(
            "Stability migration source/target checkpoint binding differs"
        )
    for row, label in ((source, "source"), (target, "target")):
        for field in (
            "checkpoint_root_repository_relative_path",
            "manifest_relative_path",
        ):
            path = row.get(field)
            if not isinstance(path, str):
                raise ContractValidationError(
                    f"Stability migration {label} path is absent"
                )
            _validate_relative_identity(path)
            if ":" in path.split("/", 1)[0]:
                raise ContractValidationError(
                    f"Stability migration {label} path is not canonical"
                )
        if (
            not isinstance(row.get("run_id"), str)
            or not row.get("run_id")
            or not isinstance(row.get("checkpoint_id"), str)
            or not row.get("checkpoint_id")
            or not _SHA256_RE.fullmatch(str(row.get("manifest_sha256", "")))
            or row.get("manifest_relative_path")
            != f"manifests/{row.get('checkpoint_id')}.json"
        ):
            raise ContractValidationError(
                f"Stability migration {label} checkpoint is malformed"
            )

    source_root, source_root_identity = _relative_path(
        ROOT / str(source["checkpoint_root_repository_relative_path"])
    )
    source_manifest_path = (
        source_root / str(source["manifest_relative_path"])
    ).resolve()
    target_manifest_path = (
        checkpoint_root / str(target["manifest_relative_path"])
    ).resolve()
    try:
        source_manifest_path.relative_to(source_root.resolve())
        target_manifest_path.relative_to(checkpoint_root.resolve())
    except ValueError as error:
        raise ContractValidationError(
            "Stability migration checkpoint manifest escapes its root"
        ) from error
    source_manifest, source_manifest_sha256 = _load_manifest(source_manifest_path)
    target_manifest, target_manifest_sha256 = _load_manifest(target_manifest_path)
    source_identity = source_manifest.get("frozen_identity")
    source_training_identity = (
        source_identity.get("training_checkpoint_identity")
        if isinstance(source_identity, Mapping)
        else None
    )
    source_git_identity = (
        source_training_identity.get("git")
        if isinstance(source_training_identity, Mapping)
        else None
    )
    source_progress = source_manifest.get("progress")
    target_progress = target_manifest.get("progress")
    parsed_source_progress = (
        TrainingProgress.from_dict(source_progress)
        if isinstance(source_progress, Mapping)
        else None
    )
    source_topology = _topology_from_manifest(source_manifest.get("topology"))
    if (
        source_root_identity
        != source.get("checkpoint_root_repository_relative_path")
        or source_manifest_sha256 != source.get("manifest_sha256")
        or target_manifest_sha256 != target.get("manifest_sha256")
        or source_manifest.get("run_id") != source.get("run_id")
        or source_manifest.get("checkpoint_id") != source.get("checkpoint_id")
        or source_manifest.get("format_id")
        != DISTRIBUTED_CHECKPOINT_MANIFEST_FORMAT_ID
        or source_manifest.get("manifest_version")
        != DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION
        or source_manifest.get("checkpoint_version")
        != DISTRIBUTED_CHECKPOINT_VERSION
        or source_manifest.get("manifest_digest_scheme")
        != CHECKPOINT_MANIFEST_DIGEST_SCHEME
        or source_manifest.get("resume_policy") != RESUME_POLICY_ID
        or source_manifest.get("publication_policy") != PUBLICATION_POLICY_ID
        or source_manifest.get("base_seed") != MIXTURE_SEED
        or source_manifest.get("frozen_identity_sha256")
        != hashlib.sha256(_canonical_line(source_identity)).hexdigest()
        or target_manifest.get("run_id") != target.get("run_id")
        or target_manifest.get("checkpoint_id") != target.get("checkpoint_id")
        or not isinstance(source_progress, Mapping)
        or source_progress.get("global_step")
        != source.get("completed_global_steps")
        or parsed_source_progress is None
        or source_manifest.get("progress_sha256")
        != hashlib.sha256(
            _canonical_line(parsed_source_progress.to_dict())
        ).hexdigest()
        or source_manifest.get("topology_sha256")
        != source_topology.semantic_sha256
        or not isinstance(target_progress, Mapping)
        or target_progress.get("global_step")
        != target.get("completed_global_steps")
        or not isinstance(source_git_identity, Mapping)
        or source_git_identity.get("commit_sha")
        != payload.get("source_git_commit_sha")
        or source_git_identity.get("dirty") is not False
    ):
        raise ContractValidationError(
            "Stability migration source/target manifest closure differs"
        )

    git_diff = payload.get("source_to_target_git_diff")
    git_diff_fields = {
        "scheme",
        "source_is_ancestor_of_target",
        "changed_paths",
        "allowed_changed_paths",
        "diff_sha256",
        "diff_size_bytes",
        "frozen_checkpoint_schema_config_model_objective_and_data_modules_changed",
    }
    changed_paths = git_diff.get("changed_paths") if isinstance(git_diff, Mapping) else None
    if (
        not isinstance(git_diff, Mapping)
        or set(git_diff) != git_diff_fields
        or git_diff.get("scheme") != "git_binary_diff_raw_stdout_sha256_v1"
        or git_diff.get("source_is_ancestor_of_target") is not True
        or not isinstance(changed_paths, list)
        or not changed_paths
        or changed_paths != sorted(set(changed_paths))
        or any(not isinstance(path, str) for path in changed_paths)
        or not set(changed_paths).issubset(
            STABILITY_CHECKPOINT_MIGRATION_ALLOWED_CHANGED_PATHS
        )
        or git_diff.get("allowed_changed_paths")
        != sorted(STABILITY_CHECKPOINT_MIGRATION_ALLOWED_CHANGED_PATHS)
        or not _SHA256_RE.fullmatch(str(git_diff.get("diff_sha256", "")))
        or isinstance(git_diff.get("diff_size_bytes"), bool)
        or not isinstance(git_diff.get("diff_size_bytes"), int)
        or int(git_diff["diff_size_bytes"]) <= 0
        or git_diff.get(
            "frozen_checkpoint_schema_config_model_objective_and_data_modules_changed"
        )
        is not False
    ):
        raise ContractValidationError(
            "Stability migration Git-diff evidence is malformed"
        )
    source_git = str(payload["source_git_commit_sha"])
    target_git = str(payload["target_git_commit_sha"])
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", source_git, target_git],
        cwd=ROOT,
        check=False,
        capture_output=True,
    )
    changed_process = subprocess.run(
        [
            "git",
            "diff",
            "--name-only",
            "--diff-filter=ACDMRTUXB",
            source_git,
            target_git,
            "--",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    binary_diff = subprocess.run(
        [
            "git",
            "diff",
            "--binary",
            "--no-ext-diff",
            source_git,
            target_git,
            "--",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout
    recomputed_paths = sorted(
        line for line in changed_process.stdout.splitlines() if line
    )
    if (
        ancestor.returncode != 0
        or recomputed_paths != changed_paths
        or hashlib.sha256(binary_diff).hexdigest()
        != git_diff.get("diff_sha256")
        or len(binary_diff) != git_diff.get("diff_size_bytes")
    ):
        raise ContractValidationError(
            "Stability migration Git evidence differs from repository history"
        )

    rank_rows = payload.get("rank_state_migration")
    rank_fields = {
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
    if (
        not isinstance(rank_rows, list)
        or len(rank_rows) != arguments.world_size
        or [row.get("rank") if isinstance(row, Mapping) else None for row in rank_rows]
        != list(range(arguments.world_size))
        or any(not isinstance(row, Mapping) or set(row) != rank_fields for row in rank_rows)
        or any(
            row.get("source_and_target_scientific_state_equal") is not True
            or not all(
                _SHA256_RE.fullmatch(str(row.get(field, "")))
                for field in (
                    "source_rank_shard_sha256",
                    "target_rank_shard_sha256",
                    "scientific_state_boundary_sha256",
                )
            )
            for row in rank_rows
        )
        or any(
            not isinstance(row.get("collective_payload_bound"), Mapping)
            or set(row["collective_payload_bound"]) != bound_fields
            or row["collective_payload_bound"].get("policy_id")
            != "canonical_json_per_rank_payload_maximum_v1"
            or row["collective_payload_bound"].get("maximum_bytes")
            != COLLECTIVE_JSON_PAYLOAD_BYTES_MAXIMUM
            or row["collective_payload_bound"].get("label")
            != "stability_checkpoint_migration_rank_binding"
            or isinstance(
                row["collective_payload_bound"].get("canonical_size_bytes"),
                bool,
            )
            or not isinstance(
                row["collective_payload_bound"].get("canonical_size_bytes"),
                int,
            )
            or row["collective_payload_bound"]["canonical_size_bytes"]
            != len(_canonical_compact_bytes(row))
            or row["collective_payload_bound"]["canonical_size_bytes"]
            > COLLECTIVE_JSON_PAYLOAD_BYTES_MAXIMUM
            for row in rank_rows
        )
    ):
        raise ContractValidationError(
            "Stability migration rank-state evidence is incomplete"
        )
    source_entries = source_manifest.get("rank_entries")
    target_entries = target_manifest.get("rank_entries")
    if (
        not isinstance(source_entries, list)
        or not isinstance(target_entries, list)
        or len(source_entries) != arguments.world_size
        or len(target_entries) != arguments.world_size
        or any(
            not isinstance(source_entry, Mapping)
            or not isinstance(target_entry, Mapping)
            or not isinstance(source_entry.get("shard"), Mapping)
            or not isinstance(target_entry.get("shard"), Mapping)
            or row["source_rank_shard_sha256"]
            != source_entry["shard"].get("sha256")
            or row["target_rank_shard_sha256"]
            != target_entry["shard"].get("sha256")
            for row, source_entry, target_entry in zip(
                rank_rows, source_entries, target_entries, strict=True
            )
        )
    ):
        raise ContractValidationError(
            "Stability migration rank-shard manifest bindings differ"
        )

    source_identity_for_load = _capture_checkpoint_identity(
        {**implementation, "git_commit_sha": source_git}
    )
    target_identity_for_load = _capture_checkpoint_identity(implementation)
    target_topology = _topology_from_manifest(target_manifest.get("topology"))
    logical_topology = _logical_checkpoint_topology(target_topology.to_dict())
    (
        _deep_source_manifest,
        _deep_source_topology,
        source_closures,
        _deep_source_sha256,
    ) = _deep_verify_stability_checkpoint_manifest(
        checkpoint_root=source_root,
        manifest_path=source_manifest_path,
        expected_run_id=str(source["run_id"]),
        expected_step=int(source["completed_global_steps"]),
        expected_world_size=arguments.world_size,
        expected_identity=source_identity_for_load,
        expected_logical_topology=logical_topology,
        rank_payloads=rank_payloads,
    )
    (
        _deep_target_manifest,
        _deep_target_topology,
        target_closures,
        _deep_target_sha256,
    ) = _deep_verify_stability_checkpoint_manifest(
        checkpoint_root=checkpoint_root,
        manifest_path=target_manifest_path,
        expected_run_id=str(target["run_id"]),
        expected_step=int(target["completed_global_steps"]),
        expected_world_size=arguments.world_size,
        expected_identity=target_identity_for_load,
        expected_logical_topology=logical_topology,
        rank_payloads=rank_payloads,
    )
    if (
        _deep_source_sha256 != source.get("manifest_sha256")
        or _deep_target_sha256 != target.get("manifest_sha256")
        or _deep_source_manifest != source_manifest
        or _deep_target_manifest != target_manifest
    ):
        raise ContractValidationError(
            "Stability migration deep manifest bytes changed after attestation binding"
        )
    deep_source_entries = _deep_source_manifest.get("rank_entries")
    deep_target_entries = _deep_target_manifest.get("rank_entries")
    if (
        deep_source_entries != source_entries
        or deep_target_entries != target_entries
    ):
        raise ContractValidationError(
            "Stability migration deep rank-entry bindings changed"
        )
    for rank, (row, source_closure, target_closure, rank_payload) in enumerate(
        zip(
            rank_rows,
            source_closures,
            target_closures,
            rank_payloads,
            strict=True,
        )
    ):
        source_shard = source_closure.get("shard")
        target_shard = target_closure.get("shard")
        source_snapshot = source_closure.get("snapshot_raw")
        target_snapshot = target_closure.get("snapshot_raw")
        if (
            not isinstance(source_shard, Mapping)
            or not isinstance(target_shard, Mapping)
            or not isinstance(source_snapshot, bytes)
            or not isinstance(target_snapshot, bytes)
        ):
            raise ContractValidationError(
                "Stability migration decoded closure is malformed"
            )
        source_boundary = _capture_stability_checkpoint_scientific_boundary(
            shard=source_shard,
            rank_payload=rank_payload,
            snapshot_raw=source_snapshot,
            topology=_deep_source_topology,
            rank=rank,
        )
        target_boundary = _capture_stability_checkpoint_scientific_boundary(
            shard=target_shard,
            rank_payload=rank_payload,
            snapshot_raw=target_snapshot,
            topology=_deep_target_topology,
            rank=rank,
        )
        if (
            source_boundary != target_boundary
            or source_boundary.get("canonical_boundary_sha256")
            != row.get("scientific_state_boundary_sha256")
        ):
            raise ContractValidationError(
                f"Stability migration scientific state differs for rank {rank}"
            )


def _capture_stability_checkpoint_cache_rows(
    *,
    sampler_state: Mapping[str, object],
    snapshot_raw: bytes,
) -> tuple[list[Mapping[str, object]], object]:
    """Rebuild the canonical rank-local cache boundary from checkpoint bytes."""

    from geoproof.world_ledger.snapshot import (
        load_world_ledger_snapshot,
        serialize_world_ledger_snapshot,
    )
    from geoproof.world_ledger.types import WorldLedgerBatchState, WorldLedgerConfig

    batch = load_world_ledger_snapshot(
        snapshot_raw, WorldLedgerConfig(), device="cpu"
    )
    if serialize_world_ledger_snapshot(batch) != snapshot_raw:
        raise ContractValidationError(
            "Stability checkpoint snapshot is not canonical"
        )
    order = sampler_state.get("world_ledger_snapshot_stream_order")
    cursors = sampler_state.get("stream_cursors")
    bindings = sampler_state.get("world_ledger_snapshot_stream_bindings")
    if (
        not isinstance(order, list)
        or not isinstance(cursors, list)
        or not isinstance(bindings, list)
        or not len(order) == len(cursors) == len(bindings) == len(batch.states)
    ):
        raise ContractValidationError(
            "Stability checkpoint cache/snapshot cardinality differs"
        )
    keys = [PersistenceStreamKey.from_canonical_json(value) for value in order]
    parsed_cursors = [PersistenceStreamCursor.from_payload(value) for value in cursors]
    if keys != sorted(set(keys)) or [
        cursor.persistence_stream_key for cursor in parsed_cursors
    ] != keys:
        raise ContractValidationError(
            "Stability checkpoint cache order/cursor binding differs"
        )

    rows: list[Mapping[str, object]] = []
    for key, cursor, binding, state in zip(
        keys, parsed_cursors, bindings, batch.states, strict=True
    ):
        if not isinstance(binding, Mapping) or set(binding) != {
            "persistence_stream_key",
            "canonical_singular_snapshot_sha256",
            "canonical_singular_snapshot_size_bytes",
        }:
            raise ContractValidationError(
                "Stability checkpoint singular snapshot binding is not exact"
            )
        singular = serialize_world_ledger_snapshot(
            WorldLedgerBatchState(
                interface_version=batch.interface_version,
                states=(state,),
            )
        )
        digest = hashlib.sha256(singular).hexdigest()
        size = len(singular)
        if (
            binding.get("persistence_stream_key") != key.canonical_payload()
            or binding.get("canonical_singular_snapshot_sha256") != digest
            or binding.get("canonical_singular_snapshot_size_bytes") != size
            or (state.dataset_id, state.split, state.sequence_uid)
            != (key.dataset_id, key.split, key.native_sequence_uid)
        ):
            raise ContractValidationError(
                "Stability checkpoint singular cache binding differs"
            )
        rows.append(
            {
                "persistence_stream_key": key.canonical_payload(),
                "current_cursor": cursor.current_cursor,
                "last_chronological_index": cursor.last_chronological_index,
                "canonical_singular_snapshot_sha256": digest,
                "canonical_singular_snapshot_size_bytes": size,
            }
        )
    return rows, batch


def _capture_stability_checkpoint_scientific_boundary(
    *,
    shard: Mapping[str, Any],
    rank_payload: Mapping[str, Any],
    snapshot_raw: bytes,
    topology: object,
    rank: int,
) -> Mapping[str, object]:
    """Independently reproduce migration's rank scientific-state boundary."""

    model_state = shard.get("model_state")
    optimizer_state = shard.get("optimizer_state")
    scheduler_state = shard.get("scheduler_state")
    rng_state = shard.get("rng_state")
    sampler_envelope = shard.get("sampler_state")
    ownership_envelope = shard.get("ownership_state")
    if not all(
        isinstance(value, Mapping)
        for value in (
            model_state,
            optimizer_state,
            scheduler_state,
            rng_state,
            sampler_envelope,
            ownership_envelope,
        )
    ):
        raise ContractValidationError(
            "Stability checkpoint scientific state is malformed"
        )
    sampler_state = sampler_envelope.get("state")
    ownership_state = ownership_envelope.get("state")
    if not isinstance(sampler_state, Mapping) or not isinstance(
        ownership_state, Mapping
    ):
        raise ContractValidationError(
            "Stability checkpoint sampler/ownership state is malformed"
        )
    names = _checkpoint_trainable_parameter_names(rank_payload)
    if any(name not in model_state for name in names):
        raise ContractValidationError(
            "Stability checkpoint omits a declared trainable parameter"
        )
    cache_rows, _batch = _capture_stability_checkpoint_cache_rows(
        sampler_state=sampler_state,
        snapshot_raw=snapshot_raw,
    )
    from geoproof.training.distributed_checkpoint import (
        distributed_rank_local_rng_state_digest,
    )

    value = {
        "full_trainable_state_digest": _capture_full_tensor_state_digest(
            {name: model_state[name] for name in names},
            state_kind="model_trainable_parameters",
        ),
        "full_checkpoint_model_state_digest": _capture_full_tensor_state_digest(
            model_state,
            state_kind="checkpoint_mutable_model_state",
        ),
        "full_optimizer_state_digest": _capture_full_tensor_state_digest(
            optimizer_state,
            state_kind="optimizer_state",
        ),
        "scheduler_state_sha256": _canonical_compact_sha256(scheduler_state),
        "rng_state": distributed_rank_local_rng_state_digest(
            rng_state, topology=topology, rank=rank
        ),
        "sampler_state_sha256": _canonical_compact_sha256(sampler_state),
        "ownership_state_sha256": _canonical_compact_sha256(ownership_state),
        "state_cache": cache_rows,
    }
    return {
        **value,
        "canonical_boundary_sha256": _canonical_compact_sha256(value),
    }


def _deep_verify_stability_checkpoint_manifest(
    *,
    checkpoint_root: Path,
    manifest_path: Path,
    expected_run_id: str,
    expected_step: int,
    expected_world_size: int,
    expected_identity: object,
    expected_logical_topology: Mapping[str, object],
    rank_payloads: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Any], object, list[Mapping[str, object]], str]:
    """Deep-open every shard and referenced artifact in one retained closure."""

    from geoproof.training.checkpoint import TrainingProgress
    from geoproof.training.distributed_checkpoint import (
        DISTRIBUTED_CHECKPOINT_MANIFEST_FORMAT_ID,
        DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION,
        DISTRIBUTED_CHECKPOINT_VERSION,
        DistributedArtifactBinding,
        DistributedRankShardDescriptor,
        MANIFEST_DIGEST_SCHEME as CHECKPOINT_MANIFEST_DIGEST_SCHEME,
        PUBLICATION_POLICY_ID,
        RESUME_POLICY_ID,
        _load_and_validate_shard,
        _load_manifest,
        _rank_state_policy_binding,
        _topology_from_manifest,
    )

    manifest, raw_sha256 = _load_manifest(manifest_path)
    raw = manifest_path.read_bytes()
    progress = TrainingProgress(expected_step, expected_step, expected_step, 0)
    topology = _topology_from_manifest(manifest.get("topology"))
    checkpoint_id = manifest.get("checkpoint_id")
    if (
        raw != _canonical_line(manifest)
        or manifest_path.name != f"{checkpoint_id}.json"
        or manifest.get("format_id")
        != DISTRIBUTED_CHECKPOINT_MANIFEST_FORMAT_ID
        or manifest.get("manifest_version")
        != DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION
        or manifest.get("checkpoint_version") != DISTRIBUTED_CHECKPOINT_VERSION
        or manifest.get("manifest_digest_scheme")
        != CHECKPOINT_MANIFEST_DIGEST_SCHEME
        or manifest.get("run_id") != expected_run_id
        or manifest.get("progress") != progress.to_dict()
        or manifest.get("progress_sha256")
        != hashlib.sha256(_canonical_line(progress.to_dict())).hexdigest()
        or manifest.get("frozen_identity") != expected_identity.to_dict()
        or manifest.get("frozen_identity_sha256")
        != expected_identity.semantic_sha256
        or manifest.get("resume_policy") != RESUME_POLICY_ID
        or manifest.get("publication_policy") != PUBLICATION_POLICY_ID
        or manifest.get("base_seed") != MIXTURE_SEED
        or manifest.get("topology_sha256") != topology.semantic_sha256
        or topology.world_size != expected_world_size
        or _logical_checkpoint_topology(topology.to_dict())
        != expected_logical_topology
        or manifest.get("publication")
        != {
            "complete": True,
            "contiguous_ranks": list(range(expected_world_size)),
            "verified_rank_shard_count": expected_world_size,
            "verified_referenced_artifact_count": 2 * expected_world_size,
            "manifest_published_last": True,
        }
    ):
        raise ContractValidationError(
            "Stability checkpoint retained manifest closure differs"
        )
    entries = manifest.get("rank_entries")
    if not isinstance(entries, list) or len(entries) != expected_world_size:
        raise ContractValidationError(
            "Stability checkpoint retained rank inventory is incomplete"
        )
    rank_state_policies = manifest.get("rank_state_policies")
    all_paths: set[str] = set()
    closures: list[Mapping[str, object]] = []
    for rank, (entry, rank_payload) in enumerate(
        zip(entries, rank_payloads, strict=True)
    ):
        if not isinstance(entry, Mapping) or set(entry) != {
            "rank",
            "shard",
            "world_ledger_snapshot",
            "world_ledger_archive",
        } or entry.get("rank") != rank:
            raise ContractValidationError(
                "Stability checkpoint retained rank entries are not exact"
            )
        descriptor = DistributedRankShardDescriptor.from_dict(entry["shard"])
        snapshot = DistributedArtifactBinding.from_dict(
            entry["world_ledger_snapshot"]
        )
        archive = DistributedArtifactBinding.from_dict(
            entry["world_ledger_archive"]
        )
        expected_paths = (
            f"shards/{checkpoint_id}/rank-{rank:05d}.pt",
            f"artifacts/{checkpoint_id}/rank-{rank:05d}/world-ledger-snapshots.json",
            f"artifacts/{checkpoint_id}/rank-{rank:05d}/world-ledger-archive.json",
        )
        observed_paths = (
            descriptor.checkpoint_relative_path,
            snapshot.checkpoint_relative_path,
            archive.checkpoint_relative_path,
        )
        if observed_paths != expected_paths or any(
            path in all_paths for path in observed_paths
        ):
            raise ContractValidationError(
                "Stability checkpoint retained artifact paths differ"
            )
        all_paths.update(observed_paths)
        (
            shard,
            shard_snapshot,
            shard_archive,
            snapshot_raw,
            archive_raw,
        ) = _load_and_validate_shard(
            checkpoint_root,
            descriptor,
            run_id=expected_run_id,
            checkpoint_id=str(checkpoint_id),
            base_seed=MIXTURE_SEED,
            rank=rank,
            topology=topology,
            identity=expected_identity,
            progress=progress,
        )
        if (
            shard_snapshot != snapshot
            or shard_archive != archive
            or _rank_state_policy_binding(
                shard["sampler_state"], shard["ownership_state"]
            )
            != rank_state_policies
        ):
            raise ContractValidationError(
                "Stability checkpoint retained manifest/shard binding differs"
            )
        if snapshot_raw != archive_raw:
            raise ContractValidationError(
                "Stability checkpoint retained snapshot/archive bytes differ"
            )
        sampler_envelope = shard.get("sampler_state")
        sampler_state = (
            sampler_envelope.get("state")
            if isinstance(sampler_envelope, Mapping)
            else None
        )
        if not isinstance(sampler_state, Mapping):
            raise ContractValidationError(
                "Stability checkpoint retained sampler state is malformed"
            )
        cache_rows, _batch = _capture_stability_checkpoint_cache_rows(
            sampler_state=sampler_state,
            snapshot_raw=snapshot_raw,
        )
        closures.append(
            {
                "shard": shard,
                "snapshot_raw": snapshot_raw,
                "cache_rows": cache_rows,
                "rank_payload": rank_payload,
            }
        )
    return manifest, topology, closures, raw_sha256


def _verify_stability_restart_source_checkpoint(
    arguments: argparse.Namespace,
    *,
    global_payload: Mapping[str, Any],
    rank_payloads: Sequence[Mapping[str, Any]],
    topology_payload: Mapping[str, Any],
    implementation: Mapping[str, object],
) -> None:
    lineage = global_payload.get("stability_restart_lineage")
    if not isinstance(lineage, Mapping) or lineage.get("resumed") is not True:
        return
    checkpoint = lineage.get("resumed_checkpoint")
    state_boundaries = lineage.get("process_start_state_boundaries_by_rank")
    if not isinstance(checkpoint, Mapping) or not isinstance(state_boundaries, list):
        raise ContractValidationError(
            "Stability resumed-checkpoint closure is absent"
        )

    from geoproof.training.checkpoint import TrainingProgress
    from geoproof.training.distributed_checkpoint import (
        DISTRIBUTED_CHECKPOINT_MANIFEST_FORMAT_ID,
        DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION,
        DISTRIBUTED_CHECKPOINT_VERSION,
        DistributedArtifactBinding,
        DistributedRankShardDescriptor,
        MANIFEST_DIGEST_SCHEME as CHECKPOINT_MANIFEST_DIGEST_SCHEME,
        M2E_RANK_VALIDATION_CONTINUATION_DIGEST_SCHEME,
        M2E_RANK_VALIDATION_CONTINUATION_FORMAT_ID,
        PUBLICATION_POLICY_ID,
        RESUME_POLICY_ID,
        _load_and_validate_shard,
        _load_manifest,
        _rank_state_policy_binding,
        _topology_from_manifest,
        distributed_rank_local_rng_state_digest,
    )
    from geoproof.world_ledger.snapshot import (
        load_world_ledger_snapshot,
        serialize_world_ledger_snapshot,
    )
    from geoproof.world_ledger.types import WorldLedgerConfig

    root_relative = str(checkpoint["checkpoint_root_repository_relative_path"])
    checkpoint_root, root_identity = _relative_path(ROOT / root_relative)
    expected_checkpoint_root = (
        arguments.result[0].parent.parent
        / ".m2e-stability-checkpoints"
        / arguments.run_id
    ).resolve()
    if (
        root_identity != root_relative
        or checkpoint_root != expected_checkpoint_root
        or not checkpoint_root.is_dir()
    ):
        raise ContractValidationError(
            "Stability checkpoint root violates the study/run policy"
        )
    manifest_relative = str(checkpoint["manifest_relative_path"])
    expected_manifest_relative = (
        f"manifests/{checkpoint['checkpoint_id']}.json"
    )
    if manifest_relative != expected_manifest_relative:
        raise ContractValidationError(
            "Stability checkpoint manifest path is not checkpoint-derived"
        )
    manifest_path = (checkpoint_root / manifest_relative).resolve()
    try:
        manifest_path.relative_to(checkpoint_root.resolve())
    except ValueError as error:
        raise ContractValidationError(
            "Stability checkpoint manifest escapes its root"
        ) from error
    manifest, raw_sha256 = _load_manifest(manifest_path)
    raw = manifest_path.read_bytes()
    start = int(lineage["process_start_global_step"])
    expected_progress = TrainingProgress(start, start, start, 0)
    expected_identity = _capture_checkpoint_identity(implementation)
    topology = _topology_from_manifest(manifest.get("topology"))
    if (
        raw_sha256 != checkpoint.get("manifest_sha256")
        or raw != _canonical_line(manifest)
        or manifest.get("format_id")
        != DISTRIBUTED_CHECKPOINT_MANIFEST_FORMAT_ID
        or manifest.get("manifest_version")
        != DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION
        or manifest.get("checkpoint_version") != DISTRIBUTED_CHECKPOINT_VERSION
        or manifest.get("manifest_digest_scheme")
        != CHECKPOINT_MANIFEST_DIGEST_SCHEME
        or manifest.get("run_id") != arguments.run_id
        or manifest.get("checkpoint_id") != checkpoint.get("checkpoint_id")
        or manifest.get("progress") != expected_progress.to_dict()
        or manifest.get("progress_sha256")
        != hashlib.sha256(_canonical_line(expected_progress.to_dict())).hexdigest()
        or manifest.get("frozen_identity") != expected_identity.to_dict()
        or manifest.get("frozen_identity_sha256")
        != expected_identity.semantic_sha256
        or manifest.get("resume_policy") != RESUME_POLICY_ID
        or manifest.get("publication_policy") != PUBLICATION_POLICY_ID
        or manifest.get("base_seed") != MIXTURE_SEED
        or manifest.get("topology_sha256") != topology.semantic_sha256
    ):
        raise ContractValidationError(
            "Stability checkpoint manifest identity/state boundary differs"
        )

    runtime = topology_payload.get("runtime")
    topology_rows = topology_payload.get("topology")
    if not isinstance(runtime, Mapping) or not isinstance(topology_rows, list):
        raise ContractValidationError(
            "Stability checkpoint lacks current runtime/topology evidence"
        )
    saved_topology = checkpoint.get("saved_topology")
    current_topology = _checkpoint_topology_projection(
        arguments, runtime=runtime, topology_rows=topology_rows
    )
    if (
        not isinstance(saved_topology, Mapping)
        or dict(saved_topology) != topology.to_dict()
        or _logical_checkpoint_topology(saved_topology)
        != _logical_checkpoint_topology(current_topology)
    ):
        raise ContractValidationError(
            "Stability checkpoint logical topology differs from current run"
        )

    inventory: list[tuple[int, str, Path]] = []
    for candidate_path in sorted((checkpoint_root / "manifests").glob("*.json")):
        candidate, _candidate_sha256 = _load_manifest(candidate_path)
        candidate_progress = TrainingProgress.from_dict(candidate.get("progress"))
        candidate_id = candidate.get("checkpoint_id")
        candidate_topology = _topology_from_manifest(candidate.get("topology"))
        expected_name = (
            f"{candidate_id}.json" if isinstance(candidate_id, str) else ""
        )
        if (
            candidate.get("run_id") != arguments.run_id
            or candidate_path.name != expected_name
            or candidate_progress.global_step > int(lineage["process_end_global_step"])
            or candidate.get("format_id")
            != DISTRIBUTED_CHECKPOINT_MANIFEST_FORMAT_ID
            or candidate.get("manifest_version")
            != DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION
            or candidate.get("checkpoint_version")
            != DISTRIBUTED_CHECKPOINT_VERSION
            or candidate.get("manifest_digest_scheme")
            != CHECKPOINT_MANIFEST_DIGEST_SCHEME
            or candidate.get("resume_policy") != RESUME_POLICY_ID
            or candidate.get("publication_policy") != PUBLICATION_POLICY_ID
            or candidate.get("base_seed") != MIXTURE_SEED
            or candidate.get("frozen_identity") != expected_identity.to_dict()
            or candidate.get("frozen_identity_sha256")
            != expected_identity.semantic_sha256
            or candidate.get("progress_sha256")
            != hashlib.sha256(
                _canonical_line(candidate_progress.to_dict())
            ).hexdigest()
            or candidate.get("topology_sha256")
            != candidate_topology.semantic_sha256
            or _logical_checkpoint_topology(candidate_topology.to_dict())
            != _logical_checkpoint_topology(current_topology)
            or candidate.get("publication")
            != {
                "complete": True,
                "contiguous_ranks": list(range(arguments.world_size)),
                "verified_rank_shard_count": arguments.world_size,
                "verified_referenced_artifact_count": 2 * arguments.world_size,
                "manifest_published_last": True,
            }
            or not isinstance(candidate.get("rank_entries"), list)
            or len(candidate["rank_entries"]) != arguments.world_size
        ):
            raise ContractValidationError(
                "Stability checkpoint inventory violates the retention policy"
            )
        inventory.append(
            (candidate_progress.global_step, str(candidate_id), candidate_path.resolve())
        )
    expected_inventory_count = (
        1
        if int(lineage["process_start_global_step"])
        == int(lineage["process_end_global_step"])
        else 2
    )
    if (
        len(inventory) != expected_inventory_count
        or manifest_path.resolve() not in {row[2] for row in inventory}
        or max(inventory, key=lambda row: (row[0], row[1]))[0]
        != int(lineage["process_end_global_step"])
    ):
        raise ContractValidationError(
            "Stability checkpoint inventory lacks latest/source closure"
        )

    publication = manifest.get("publication")
    entries = manifest.get("rank_entries")
    if publication != {
        "complete": True,
        "contiguous_ranks": list(range(arguments.world_size)),
        "verified_rank_shard_count": arguments.world_size,
        "verified_referenced_artifact_count": 2 * arguments.world_size,
        "manifest_published_last": True,
    } or not isinstance(entries, list) or len(entries) != arguments.world_size:
        raise ContractValidationError(
            "Stability checkpoint publication closure is incomplete"
        )

    rank_state_policies = manifest.get("rank_state_policies")
    all_paths: set[str] = set()
    for rank, (entry, rank_payload) in enumerate(zip(entries, rank_payloads, strict=True)):
        if not isinstance(entry, Mapping) or set(entry) != {
            "rank",
            "shard",
            "world_ledger_snapshot",
            "world_ledger_archive",
        } or entry.get("rank") != rank:
            raise ContractValidationError(
                "Stability checkpoint rank entries are not exact/contiguous"
            )
        descriptor = DistributedRankShardDescriptor.from_dict(entry["shard"])
        snapshot = DistributedArtifactBinding.from_dict(
            entry["world_ledger_snapshot"]
        )
        archive = DistributedArtifactBinding.from_dict(entry["world_ledger_archive"])
        expected_paths = (
            f"shards/{manifest['checkpoint_id']}/rank-{rank:05d}.pt",
            f"artifacts/{manifest['checkpoint_id']}/rank-{rank:05d}/world-ledger-snapshots.json",
            f"artifacts/{manifest['checkpoint_id']}/rank-{rank:05d}/world-ledger-archive.json",
        )
        observed_paths = (
            descriptor.checkpoint_relative_path,
            snapshot.checkpoint_relative_path,
            archive.checkpoint_relative_path,
        )
        if observed_paths != expected_paths or any(
            path in all_paths for path in observed_paths
        ):
            raise ContractValidationError(
                "Stability checkpoint artifact path inventory differs"
            )
        all_paths.update(observed_paths)
        (
            shard,
            shard_snapshot,
            shard_archive,
            snapshot_raw,
            archive_raw,
        ) = _load_and_validate_shard(
            checkpoint_root,
            descriptor,
            run_id=arguments.run_id,
            checkpoint_id=str(manifest["checkpoint_id"]),
            base_seed=MIXTURE_SEED,
            rank=rank,
            topology=topology,
            identity=expected_identity,
            progress=expected_progress,
        )
        if (
            shard_snapshot != snapshot
            or shard_archive != archive
            or _rank_state_policy_binding(
                shard["sampler_state"], shard["ownership_state"]
            )
            != rank_state_policies
        ):
            raise ContractValidationError(
                "Stability checkpoint manifest/shard semantic binding differs"
            )

        sampler_state = shard["sampler_state"]["state"]
        ownership_state = shard["ownership_state"]["state"]
        if not isinstance(sampler_state, Mapping) or not isinstance(
            ownership_state, Mapping
        ):
            raise ContractValidationError(
                "Stability checkpoint sampler/ownership state is malformed"
            )
        if snapshot_raw != archive_raw:
            raise ContractValidationError(
                "Stability checkpoint snapshot/archive bytes differ"
            )
        cache_rows, _decoded = _capture_stability_checkpoint_cache_rows(
            sampler_state=sampler_state,
            snapshot_raw=snapshot_raw,
        )
        model_state = shard["model_state"]
        names = _checkpoint_trainable_parameter_names(rank_payload)
        if any(name not in model_state for name in names):
            raise ContractValidationError(
                "Stability checkpoint omits a declared trainable parameter"
            )
        state_boundaries = lineage.get("process_start_state_boundaries_by_rank")
        if not isinstance(state_boundaries, list):
            raise ContractValidationError(
                "Stability process-start rank boundaries are absent"
            )
        actual_boundary = {
            "full_trainable_state_digest": _capture_full_tensor_state_digest(
                {name: model_state[name] for name in names},
                state_kind="model_trainable_parameters",
            ),
            "full_checkpoint_model_state_digest": _capture_full_tensor_state_digest(
                model_state, state_kind="checkpoint_mutable_model_state"
            ),
            "full_optimizer_state_digest": _capture_full_tensor_state_digest(
                shard["optimizer_state"], state_kind="optimizer_state"
            ),
            "scheduler_state": dict(shard["scheduler_state"]),
            "rank_local_rng_state_digest": (
                distributed_rank_local_rng_state_digest(
                    shard["rng_state"], topology=topology, rank=rank
                )
            ),
            "sampler_state_sha256": _canonical_compact_sha256(sampler_state),
            "ownership_state_sha256": _canonical_compact_sha256(
                ownership_state
            ),
            "persistence_state_cache_sha256": _canonical_compact_sha256(
                cache_rows
            ),
        }
        if actual_boundary != dict(state_boundaries[rank]):
            raise ContractValidationError(
                "Stability loaded checkpoint state differs from process boundary"
            )

        continuation = sampler_state.get("rank_validation_continuation")
        continuation_fields = {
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
        if not isinstance(continuation, Mapping) or set(continuation) != continuation_fields:
            raise ContractValidationError(
                "Stability checkpoint validation continuation is not exact"
            )
        continuation_preimage = dict(continuation)
        continuation_preimage["payload_sha256"] = None
        initial_boundary = {
            "initial_parameter_digest": rank_payload.get("initial_parameter_digest"),
            "initial_full_trainable_state_digest": rank_payload.get(
                "initial_full_trainable_state_digest"
            ),
            "initial_full_checkpoint_model_state_digest": rank_payload.get(
                "initial_full_checkpoint_model_state_digest"
            ),
            "initial_full_optimizer_state_digest": rank_payload.get(
                "initial_full_optimizer_state_digest"
            ),
            "initial_scheduler_state": rank_payload.get("initial_scheduler_state"),
            "initial_rng_state": rank_payload.get("initial_rng_state"),
            "initial_sampler_state": rank_payload.get("initial_sampler_state"),
        }
        rank_steps = rank_payload.get("steps")
        if (
            continuation.get("format_id")
            != M2E_RANK_VALIDATION_CONTINUATION_FORMAT_ID
            or continuation.get("digest_scheme")
            != M2E_RANK_VALIDATION_CONTINUATION_DIGEST_SCHEME
            or continuation.get("payload_sha256")
            != _canonical_compact_sha256(continuation_preimage)
            or continuation.get("rank") != rank
            or continuation.get("world_size") != arguments.world_size
            or continuation.get("completed_global_steps") != start
            or not isinstance(rank_steps, list)
            or not _canonical_json_semantically_equal(
                continuation.get("step_records"), rank_steps[:start]
            )
            or not _canonical_json_semantically_equal(
                continuation.get("initial_boundary"), initial_boundary
            )
            or sampler_state.get("next_global_step") != start
        ):
            raise ContractValidationError(
                "Stability checkpoint continuation/history binding differs"
            )

        if snapshot_raw != archive_raw:
            raise ContractValidationError(
                "Stability checkpoint snapshot/archive bytes differ"
            )
        decoded = load_world_ledger_snapshot(
            snapshot_raw, WorldLedgerConfig(), device="cpu"
        )
        if serialize_world_ledger_snapshot(decoded) != snapshot_raw:
            raise ContractValidationError(
                "Stability checkpoint snapshot is not canonical"
            )

    migration = checkpoint.get("migration_attestation")
    if isinstance(migration, Mapping):
        _validate_stability_migration_attestation_closure(
            migration,
            checkpoint_root=checkpoint_root,
            checkpoint_root_identity=root_identity,
            checkpoint=checkpoint,
            arguments=arguments,
            implementation=implementation,
            rank_payloads=rank_payloads,
        )


def _validate_stability_checkpoint_continuation(
    *,
    sampler_state: Mapping[str, object],
    rank_payload: Mapping[str, Any],
    rank: int,
    world_size: int,
    completed_steps: int,
) -> None:
    from geoproof.training.distributed_checkpoint import (
        M2E_RANK_VALIDATION_CONTINUATION_DIGEST_SCHEME,
        M2E_RANK_VALIDATION_CONTINUATION_FORMAT_ID,
    )

    continuation = sampler_state.get("rank_validation_continuation")
    continuation_fields = {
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
    rank_steps = rank_payload.get("steps")
    initial_boundary = {
        "initial_parameter_digest": rank_payload.get("initial_parameter_digest"),
        "initial_full_trainable_state_digest": rank_payload.get(
            "initial_full_trainable_state_digest"
        ),
        "initial_full_checkpoint_model_state_digest": rank_payload.get(
            "initial_full_checkpoint_model_state_digest"
        ),
        "initial_full_optimizer_state_digest": rank_payload.get(
            "initial_full_optimizer_state_digest"
        ),
        "initial_scheduler_state": rank_payload.get("initial_scheduler_state"),
        "initial_rng_state": rank_payload.get("initial_rng_state"),
        "initial_sampler_state": rank_payload.get("initial_sampler_state"),
    }
    if not isinstance(continuation, Mapping) or set(continuation) != continuation_fields:
        raise ContractValidationError(
            "Stability checkpoint validation continuation is not exact"
        )
    preimage = dict(continuation)
    preimage["payload_sha256"] = None
    if (
        continuation.get("format_id")
        != M2E_RANK_VALIDATION_CONTINUATION_FORMAT_ID
        or continuation.get("digest_scheme")
        != M2E_RANK_VALIDATION_CONTINUATION_DIGEST_SCHEME
        or continuation.get("payload_sha256")
        != _canonical_compact_sha256(preimage)
        or continuation.get("rank") != rank
        or continuation.get("world_size") != world_size
        or continuation.get("completed_global_steps") != completed_steps
        or not isinstance(rank_steps, list)
        or not _canonical_json_semantically_equal(
            continuation.get("step_records"), rank_steps[:completed_steps]
        )
        or not _canonical_json_semantically_equal(
            continuation.get("initial_boundary"), initial_boundary
        )
        or sampler_state.get("next_global_step") != completed_steps
    ):
        raise ContractValidationError(
            "Stability checkpoint continuation/history binding differs"
        )
    diagnostic = continuation.get("diagnostic_state")
    diagnostic_fields = {
        "objective_diagnostic_components_seen",
        "acos_diagnostic_completed",
        "memory_module_diagnostic_completed",
        "stage_gradient_module_coverage",
        "executed_gradient_roots",
    }
    if not isinstance(diagnostic, Mapping) or set(diagnostic) != diagnostic_fields:
        raise ContractValidationError(
            "Stability checkpoint continuation diagnostics are not exact"
        )
    expected_components = sorted(
        {
            str(row["component_id"])
            for row in rank_steps[:completed_steps]
            if isinstance(row, Mapping) and isinstance(row.get("component_id"), str)
        }
    )
    coverage: dict[str, set[str]] = {}
    executed_roots: list[str] = []
    for row in rank_steps[:completed_steps]:
        if not isinstance(row, Mapping):
            raise ContractValidationError(
                "Stability checkpoint continuation step is malformed"
            )
        _record_stage_gradient_module_coverage([row], coverage)
        executed_roots.append(str(row.get("root_type")))
    expected_coverage = {
        root: sorted(names) for root, names in sorted(coverage.items())
    }
    if (
        diagnostic.get("objective_diagnostic_components_seen")
        != expected_components
        or diagnostic.get("stage_gradient_module_coverage")
        != expected_coverage
        or diagnostic.get("executed_gradient_roots")
        != sorted(set(executed_roots))
        or not isinstance(diagnostic.get("acos_diagnostic_completed"), bool)
        or not isinstance(
            diagnostic.get("memory_module_diagnostic_completed"), bool
        )
    ):
        raise ContractValidationError(
            "Stability checkpoint continuation diagnostics differ from history"
        )


def _verify_stability_restart_checkpoint(
    arguments: argparse.Namespace,
    *,
    global_payload: Mapping[str, Any],
    rank_payloads: Sequence[Mapping[str, Any]],
    topology_payload: Mapping[str, Any],
    implementation: Mapping[str, object],
) -> None:
    """Deep-verify every retained stability closure, including fresh runs."""

    lineage = global_payload.get("stability_restart_lineage")
    if not isinstance(lineage, Mapping):
        return
    root_relative = lineage.get("checkpoint_root_repository_relative_path")
    retained = lineage.get("retained_checkpoints")
    if not isinstance(root_relative, str) or not isinstance(retained, list):
        raise ContractValidationError(
            "Stability retained checkpoint closure is absent"
        )
    checkpoint_root, root_identity = _relative_path(ROOT / root_relative)
    expected_root = (
        arguments.result[0].parent.parent
        / ".m2e-stability-checkpoints"
        / arguments.run_id
    ).resolve()
    if (
        root_identity != root_relative
        or checkpoint_root != expected_root
        or not checkpoint_root.is_dir()
    ):
        raise ContractValidationError(
            "Stability checkpoint root violates the study/run policy"
        )
    runtime = topology_payload.get("runtime")
    topology_rows = topology_payload.get("topology")
    if not isinstance(runtime, Mapping) or not isinstance(topology_rows, list):
        raise ContractValidationError(
            "Stability checkpoint lacks current runtime/topology evidence"
        )
    current_topology = _checkpoint_topology_projection(
        arguments,
        runtime=runtime,
        topology_rows=topology_rows,
    )
    expected_logical_topology = _logical_checkpoint_topology(current_topology)
    expected_identity = _capture_checkpoint_identity(implementation)

    claimed_paths: set[Path] = set()
    latest_closure: list[Mapping[str, object]] | None = None
    latest_topology: object | None = None
    for raw_row in retained:
        if not isinstance(raw_row, Mapping):
            raise ContractValidationError(
                "Stability retained checkpoint binding is malformed"
            )
        relative = raw_row.get("manifest_relative_path")
        if not isinstance(relative, str):
            raise ContractValidationError(
                "Stability retained checkpoint path is absent"
            )
        manifest_path = (checkpoint_root / relative).resolve()
        try:
            manifest_path.relative_to(checkpoint_root.resolve())
        except ValueError as error:
            raise ContractValidationError(
                "Stability retained checkpoint manifest escapes its root"
            ) from error
        if manifest_path in claimed_paths:
            raise ContractValidationError(
                "Stability retained checkpoint manifest is repeated"
            )
        claimed_paths.add(manifest_path)
        step = raw_row.get("completed_global_steps")
        if isinstance(step, bool) or not isinstance(step, int):
            raise ContractValidationError(
                "Stability retained checkpoint progress is malformed"
            )
        manifest, _topology, closures, raw_sha256 = (
            _deep_verify_stability_checkpoint_manifest(
                checkpoint_root=checkpoint_root,
                manifest_path=manifest_path,
                expected_run_id=arguments.run_id,
                expected_step=step,
                expected_world_size=arguments.world_size,
                expected_identity=expected_identity,
                expected_logical_topology=expected_logical_topology,
                rank_payloads=rank_payloads,
            )
        )
        if (
            manifest.get("checkpoint_id") != raw_row.get("checkpoint_id")
            or raw_sha256 != raw_row.get("manifest_sha256")
        ):
            raise ContractValidationError(
                "Stability retained checkpoint digest/identity differs"
            )
        roles = raw_row.get("roles")
        if isinstance(roles, list) and "latest_complete" in roles:
            latest_closure = closures
            latest_topology = _topology

    actual_paths = {
        path.resolve()
        for path in (checkpoint_root / "manifests").glob("*.json")
    }
    if (
        actual_paths != claimed_paths
        or latest_closure is None
        or latest_topology is None
    ):
        raise ContractValidationError(
            "Stability retained checkpoint inventory differs from disk"
        )
    for rank, (closure, rank_payload) in enumerate(
        zip(latest_closure, rank_payloads, strict=True)
    ):
        shard = closure.get("shard")
        if not isinstance(shard, Mapping):
            raise ContractValidationError(
                "Stability latest checkpoint shard closure is malformed"
            )
        rng_state = shard.get("rng_state")
        if not isinstance(rng_state, Mapping):
            raise ContractValidationError(
                "Stability latest checkpoint RNG state is malformed"
            )
        from geoproof.training.distributed_checkpoint import (
            distributed_rank_local_rng_state_digest,
        )

        if distributed_rank_local_rng_state_digest(
            rng_state,
            topology=latest_topology,
            rank=rank,
        ) != rank_payload.get("final_rank_local_rng_state_digest"):
            raise ContractValidationError(
                f"Stability latest rank-local RNG differs for rank {rank}"
            )
        if int(lineage["process_start_global_step"]) < int(
            lineage["process_end_global_step"]
        ):
            _validate_checkpoint_shard_state_binding(
                shard,
                rank_payload,
                phase="save_half",
            )
        else:
            model_state = shard.get("model_state")
            optimizer_state = shard.get("optimizer_state")
            scheduler_state = shard.get("scheduler_state")
            if not all(
                isinstance(value, Mapping)
                for value in (model_state, optimizer_state, scheduler_state)
            ):
                raise ContractValidationError(
                    "Stability zero-step latest mutable state is malformed"
                )
            names = _checkpoint_trainable_parameter_names(rank_payload)
            if any(name not in model_state for name in names):
                raise ContractValidationError(
                    "Stability zero-step latest omits a trainable parameter"
                )
            zero_step_expected = {
                "final_full_trainable_state_digest": (
                    _capture_full_tensor_state_digest(
                        {name: model_state[name] for name in names},
                        state_kind="model_trainable_parameters",
                    )
                ),
                "final_full_checkpoint_model_state_digest": (
                    _capture_full_tensor_state_digest(
                        model_state,
                        state_kind="checkpoint_mutable_model_state",
                    )
                ),
                "final_full_optimizer_state_digest": (
                    _capture_full_tensor_state_digest(
                        optimizer_state,
                        state_kind="optimizer_state",
                    )
                ),
                "final_scheduler_state": dict(scheduler_state),
            }
            if any(
                rank_payload.get(field) != value
                for field, value in zero_step_expected.items()
            ):
                raise ContractValidationError(
                    "Stability zero-step latest mutable state differs"
                )
        sampler_envelope = shard.get("sampler_state")
        ownership_envelope = shard.get("ownership_state")
        sampler_state = (
            sampler_envelope.get("state")
            if isinstance(sampler_envelope, Mapping)
            else None
        )
        ownership_state = (
            ownership_envelope.get("state")
            if isinstance(ownership_envelope, Mapping)
            else None
        )
        if not isinstance(sampler_state, Mapping) or not isinstance(
            ownership_state, Mapping
        ):
            raise ContractValidationError(
                "Stability latest sampler/ownership state is malformed"
            )
        comparable_sampler = dict(sampler_state)
        comparable_sampler.pop("rank_validation_continuation", None)
        final_cache = rank_payload.get("final_sequence_state_cache")
        cache_rows = closure.get("cache_rows")
        if not isinstance(final_cache, list) or not isinstance(cache_rows, list):
            raise ContractValidationError(
                "Stability latest checkpoint cache evidence is malformed"
            )
        expected_cache_rows: list[Mapping[str, object]] = []
        for row in final_cache:
            if not isinstance(row, Mapping):
                raise ContractValidationError(
                    "Stability final cache row is malformed"
                )
            expected_cache_rows.append(
                {
                    "persistence_stream_key": row.get(
                        "persistence_stream_key"
                    ),
                    "current_cursor": row.get("current_cursor"),
                    "last_chronological_index": row.get(
                        "last_chronological_index"
                    ),
                    "canonical_singular_snapshot_sha256": row.get(
                        "canonical_snapshot_sha256"
                    ),
                    "canonical_singular_snapshot_size_bytes": row.get(
                        "canonical_snapshot_size_bytes"
                    ),
                }
            )
        final_sampler_state = rank_payload.get("final_sampler_state")
        if (
            not isinstance(final_sampler_state, Mapping)
            or not _canonical_json_semantically_equal(
                comparable_sampler, final_sampler_state
            )
        ):
            raise ContractValidationError(
                f"Stability latest checkpoint sampler state differs for rank {rank}"
            )
        final_ownership_state = rank_payload.get("final_ownership_state")
        if (
            not isinstance(final_ownership_state, Mapping)
            or not _canonical_json_semantically_equal(
                ownership_state, final_ownership_state
            )
        ):
            raise ContractValidationError(
                f"Stability latest checkpoint ownership state differs for rank {rank}"
            )
        if not _canonical_json_semantically_equal(cache_rows, expected_cache_rows):
            raise ContractValidationError(
                f"Stability latest checkpoint cache state differs for rank {rank}"
            )
        _validate_stability_checkpoint_continuation(
            sampler_state=sampler_state,
            rank_payload=rank_payload,
            rank=rank,
            world_size=arguments.world_size,
            completed_steps=int(lineage["process_end_global_step"]),
        )

    if lineage.get("resumed") is True:
        _verify_stability_restart_source_checkpoint(
            arguments,
            global_payload=global_payload,
            rank_payloads=rank_payloads,
            topology_payload=topology_payload,
            implementation=implementation,
        )


def _distributed_checkpoint_closure(
    arguments: argparse.Namespace,
    *,
    mode_gate: Mapping[str, object],
    global_payload: Mapping[str, Any],
    rank_payloads: Sequence[Mapping[str, Any]],
    topology_payload: Mapping[str, Any],
    implementation: Mapping[str, object],
) -> Mapping[str, object] | None:
    """Offline-verify every immutable file in a save/load checkpoint closure."""

    phase = _resume_phase(arguments)
    if arguments.mode == "stability":
        _verify_stability_restart_checkpoint(
            arguments,
            global_payload=global_payload,
            rank_payloads=rank_payloads,
            topology_payload=topology_payload,
            implementation=implementation,
        )
        return None
    if arguments.mode != "resume" or phase == "uninterrupted":
        return None
    binding = mode_gate.get("checkpoint_binding")
    if not isinstance(binding, Mapping):
        raise ContractValidationError("Resume checkpoint closure binding is absent")

    # These imports are intentionally checkpoint-only.  Ordinary capture help,
    # non-resume publication, and manifest inspection remain runner/Torch free.
    from geoproof.training.checkpoint import TrainingProgress
    from geoproof.training.distributed_checkpoint import (
        DistributedArtifactBinding,
        DistributedRankShardDescriptor,
        M2E_SHARED_CONTINUATION_STATE_DIGEST_SCHEME,
        PUBLICATION_POLICY_ID,
        RESUME_POLICY_ID,
        _load_and_validate_shard,
        _load_manifest,
        _rank_state_policy_binding,
        _topology_from_manifest,
    )
    from geoproof.training.distributed_sampling import (
        DISTRIBUTED_SAMPLING_POLICY_ID,
    )
    from geoproof.world_ledger.snapshot import (
        load_world_ledger_snapshot,
        serialize_world_ledger_snapshot,
    )
    from geoproof.world_ledger.types import WorldLedgerBatchState, WorldLedgerConfig

    repository_path = binding.get("repository_relative_path")
    if not isinstance(repository_path, str):
        raise ContractValidationError("Resume checkpoint closure path is absent")
    manifest_path, manifest_identity = _relative_path(ROOT / repository_path)
    manifest, raw_sha256 = _load_manifest(manifest_path)
    raw = manifest_path.read_bytes()
    if (
        manifest_identity != repository_path
        or raw_sha256 != binding.get("raw_artifact_sha256")
        or len(raw) != binding.get("size_bytes")
        or manifest.get("manifest_digest") != binding.get("manifest_digest")
    ):
        raise ContractValidationError(
            "Resume checkpoint closure manifest differs from mode binding"
        )
    relative_manifest = global_payload.get("checkpoint", {}).get(
        "manifest_relative_path"
    )
    if not isinstance(relative_manifest, str):
        raise ContractValidationError(
            "Resume global checkpoint manifest-relative path is absent"
        )
    parts = PurePosixPath(relative_manifest).parts
    if (
        not parts
        or PurePosixPath(relative_manifest).is_absolute()
        or "\\" in relative_manifest
        or any(part in {"", ".", ".."} for part in parts)
    ):
        raise ContractValidationError(
            "Resume checkpoint manifest-relative path is unsafe"
        )
    checkpoint_root = manifest_path
    for _ in parts:
        checkpoint_root = checkpoint_root.parent
    if (checkpoint_root / relative_manifest).resolve() != manifest_path.resolve():
        raise ContractValidationError(
            "Resume checkpoint root/manifest relationship differs"
        )

    expected_identity = _capture_checkpoint_identity(implementation)
    if (
        manifest.get("frozen_identity") != expected_identity.to_dict()
        or manifest.get("frozen_identity_sha256")
        != expected_identity.semantic_sha256
        or manifest.get("resume_policy") != RESUME_POLICY_ID
        or manifest.get("publication_policy") != PUBLICATION_POLICY_ID
        or manifest.get("run_id") != arguments.run_id
        or manifest.get("checkpoint_id") != binding.get("checkpoint_id")
        or manifest.get("base_seed") != MIXTURE_SEED
    ):
        raise ContractValidationError(
            "Distributed checkpoint frozen/run/policy identity differs"
        )

    topology = _topology_from_manifest(manifest.get("topology"))
    runtime = topology_payload.get("runtime")
    topology_rows = topology_payload.get("topology")
    if not isinstance(runtime, Mapping) or not isinstance(topology_rows, list):
        raise ContractValidationError(
            "Checkpoint closure lacks bound runtime/topology evidence"
        )
    expected_topology = _checkpoint_topology_projection(
        arguments,
        runtime=runtime,
        topology_rows=topology_rows,
    )
    if topology.to_dict() != expected_topology:
        raise ContractValidationError(
            "Distributed checkpoint topology differs from bound run topology"
        )

    contract_steps = _contract_optimizer_steps(arguments)
    boundary = contract_steps // 2
    progress = TrainingProgress(boundary, boundary, boundary, 0)
    if (
        manifest.get("progress") != progress.to_dict()
        or manifest.get("progress_sha256")
        != hashlib.sha256(_canonical_line(progress.to_dict())).hexdigest()
        or manifest.get("checkpoint_id") != f"step-{boundary:06d}"
        or relative_manifest != f"manifests/step-{boundary:06d}.json"
        or manifest.get("topology_sha256") != topology.semantic_sha256
    ):
        raise ContractValidationError(
            "Distributed checkpoint progress/topology binding differs"
        )
    publication = manifest.get("publication")
    if publication != {
        "complete": True,
        "contiguous_ranks": list(range(arguments.world_size)),
        "verified_rank_shard_count": arguments.world_size,
        "verified_referenced_artifact_count": 2 * arguments.world_size,
        "manifest_published_last": True,
    }:
        raise ContractValidationError(
            "Distributed checkpoint publication closure is incomplete"
        )
    entries = manifest.get("rank_entries")
    if not isinstance(entries, list) or len(entries) != arguments.world_size:
        raise ContractValidationError(
            "Distributed checkpoint rank-entry closure is incomplete"
        )
    rank_state_policies = manifest.get("rank_state_policies")
    expected_policy_fields = {
        "sampler_policy_id",
        "ownership_policy_id",
        "persistence_stream_policy_id",
        "cursor_policy_id",
        "checkpoint_policy_id",
        "stream_owner_assignment_digest",
        "persistence_stream_snapshot_binding_scheme",
        "shared_continuation_state_digest_scheme",
        "shared_continuation_state_sha256",
    }
    if (
        not isinstance(rank_state_policies, Mapping)
        or set(rank_state_policies) != expected_policy_fields
        or rank_state_policies.get("sampler_policy_id")
        != DISTRIBUTED_SAMPLING_POLICY_ID
        or rank_state_policies.get("ownership_policy_id")
        != SEQUENCE_OWNERSHIP_POLICY_ID
        or rank_state_policies.get("persistence_stream_policy_id")
        != PERSISTENCE_STREAM_POLICY_ID
        or rank_state_policies.get("cursor_policy_id")
        != PERSISTENCE_STREAM_CURSOR_POLICY_ID
        or rank_state_policies.get("checkpoint_policy_id")
        != PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID
        or rank_state_policies.get("persistence_stream_snapshot_binding_scheme")
        != PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME
        or rank_state_policies.get("shared_continuation_state_digest_scheme")
        != M2E_SHARED_CONTINUATION_STATE_DIGEST_SCHEME
    ):
        raise ContractValidationError(
            "Distributed checkpoint rank-state policy closure differs"
        )

    all_paths: set[str] = set()
    closure_rows: list[Mapping[str, object]] = []
    for rank, entry in enumerate(entries):
        if not isinstance(entry, Mapping) or set(entry) != {
            "rank",
            "shard",
            "world_ledger_snapshot",
            "world_ledger_archive",
        } or entry.get("rank") != rank:
            raise ContractValidationError(
                "Distributed checkpoint rank entry is not exact/contiguous"
            )
        descriptor = DistributedRankShardDescriptor.from_dict(entry["shard"])
        snapshot = DistributedArtifactBinding.from_dict(
            entry["world_ledger_snapshot"]
        )
        archive = DistributedArtifactBinding.from_dict(
            entry["world_ledger_archive"]
        )
        expected_paths = (
            f"shards/{manifest['checkpoint_id']}/rank-{rank:05d}.pt",
            f"artifacts/{manifest['checkpoint_id']}/rank-{rank:05d}/world-ledger-snapshots.json",
            f"artifacts/{manifest['checkpoint_id']}/rank-{rank:05d}/world-ledger-archive.json",
        )
        observed_paths = (
            descriptor.checkpoint_relative_path,
            snapshot.checkpoint_relative_path,
            archive.checkpoint_relative_path,
        )
        if observed_paths != expected_paths or any(
            path in all_paths for path in observed_paths
        ):
            raise ContractValidationError(
                "Distributed checkpoint artifact path inventory differs"
            )
        all_paths.update(observed_paths)
        (
            shard,
            shard_snapshot,
            shard_archive,
            snapshot_raw,
            archive_raw,
        ) = _load_and_validate_shard(
            checkpoint_root,
            descriptor,
            run_id=arguments.run_id,
            checkpoint_id=str(manifest["checkpoint_id"]),
            base_seed=MIXTURE_SEED,
            rank=rank,
            topology=topology,
            identity=expected_identity,
            progress=progress,
        )
        if (
            shard_snapshot != snapshot
            or shard_archive != archive
            or _rank_state_policy_binding(
                shard["sampler_state"], shard["ownership_state"]
            )
            != rank_state_policies
        ):
            raise ContractValidationError(
                "Distributed checkpoint manifest/shard semantic binding differs"
            )
        _validate_checkpoint_shard_state_binding(
            shard,
            rank_payloads[rank],
            phase=phase,
            topology=topology,
            rank=rank,
        )
        if snapshot_raw != archive_raw:
            raise ContractValidationError(
                "Distributed checkpoint snapshot/archive bytes differ"
            )
        batch = load_world_ledger_snapshot(
            snapshot_raw, WorldLedgerConfig(), device="cpu"
        )
        if serialize_world_ledger_snapshot(batch) != snapshot_raw:
            raise ContractValidationError(
                "Distributed checkpoint snapshot is not canonical v0.1.1"
            )
        sampler_state = shard["sampler_state"]["state"]
        order = sampler_state.get("world_ledger_snapshot_stream_order")
        cursors = sampler_state.get("stream_cursors")
        bindings = sampler_state.get("world_ledger_snapshot_stream_bindings")
        if (
            not isinstance(order, list)
            or not isinstance(cursors, list)
            or not isinstance(bindings, list)
            or not len(order) == len(cursors) == len(bindings) == len(batch.states)
        ):
            raise ContractValidationError(
                "Distributed checkpoint snapshot/stream cardinality differs"
            )
        keys = [PersistenceStreamKey.from_canonical_json(value) for value in order]
        if keys != sorted(set(keys)):
            raise ContractValidationError(
                "Distributed checkpoint stream order is not sorted/unique"
            )
        parsed_cursors = [PersistenceStreamCursor.from_payload(value) for value in cursors]
        if [cursor.persistence_stream_key for cursor in parsed_cursors] != keys:
            raise ContractValidationError(
                "Distributed checkpoint cursor order differs from stream order"
            )
        for key, state, singular in zip(keys, batch.states, bindings, strict=True):
            if (
                not isinstance(singular, Mapping)
                or set(singular)
                != {
                    "persistence_stream_key",
                    "canonical_singular_snapshot_sha256",
                    "canonical_singular_snapshot_size_bytes",
                }
                or singular.get("persistence_stream_key") != key.canonical_payload()
                or (state.dataset_id, state.split, state.sequence_uid)
                != (key.dataset_id, key.split, key.native_sequence_uid)
            ):
                raise ContractValidationError(
                    "Distributed checkpoint singular stream binding differs"
                )
            singular_raw = serialize_world_ledger_snapshot(
                WorldLedgerBatchState(
                    interface_version=batch.interface_version,
                    states=(state,),
                )
            )
            if (
                hashlib.sha256(singular_raw).hexdigest()
                != singular.get("canonical_singular_snapshot_sha256")
                or len(singular_raw)
                != singular.get("canonical_singular_snapshot_size_bytes")
            ):
                raise ContractValidationError(
                    "Distributed checkpoint singular snapshot digest/size differs"
                )
        expected_sampler = (
            rank_payloads[rank].get("final_sampler_state")
            if phase == "save_half"
            else rank_payloads[rank].get("initial_sampler_state")
        )
        if (
            not isinstance(expected_sampler, Mapping)
            or not _canonical_json_semantically_equal(sampler_state, expected_sampler)
        ):
            raise ContractValidationError(
                "Distributed checkpoint sampler state differs from bound rank evidence"
            )
        expected_ownership = rank_payloads[rank].get("final_ownership_state")
        if (
            not isinstance(expected_ownership, Mapping)
            or not _canonical_json_semantically_equal(
                shard["ownership_state"]["state"], expected_ownership
            )
        ):
            raise ContractValidationError(
                "Distributed checkpoint ownership state differs from bound rank evidence"
            )
        rank_record = rank_payloads[rank].get("checkpoint")
        if (
            not isinstance(rank_record, Mapping)
            or rank_record.get("rank_shard_sha256") != descriptor.sha256
            or rank_record.get("rank_shard_size_bytes") != descriptor.size_bytes
            or rank_record.get("manifest_sha256") != raw_sha256
            or rank_record.get("manifest_digest") != manifest["manifest_digest"]
        ):
            raise ContractValidationError(
                "Distributed checkpoint rank result differs from verified artifacts"
            )
        mutable_identity = rank_record.get("mutable_model_state")
        model_state = shard.get("model_state")
        if not isinstance(mutable_identity, Mapping) or not isinstance(
            model_state, Mapping
        ):
            raise ContractValidationError(
                "Distributed checkpoint mutable-model identity is absent"
            )
        model_keys = sorted(str(key) for key in model_state)
        import torch

        logical_bytes = sum(
            int(value.numel()) * int(value.element_size())
            for value in model_state.values()
            if isinstance(value, torch.Tensor)
        )
        if (
            mutable_identity.get("included_key_count") != len(model_keys)
            or mutable_identity.get("included_key_set_sha256")
            != _canonical_compact_sha256(model_keys)
            or mutable_identity.get("logical_tensor_bytes") != logical_bytes
        ):
            raise ContractValidationError(
                "Distributed checkpoint mutable-model inventory differs from shard"
            )
        closure_rows.append(
            {
                "rank": rank,
                "rank_shard_path": descriptor.checkpoint_relative_path,
                "rank_shard_size_bytes": descriptor.size_bytes,
                "rank_shard_raw_sha256": descriptor.sha256,
                "snapshot_path": snapshot.checkpoint_relative_path,
                "snapshot_size_bytes": snapshot.size_bytes,
                "snapshot_raw_sha256": snapshot.sha256,
                "archive_path": archive.checkpoint_relative_path,
                "archive_size_bytes": archive.size_bytes,
                "archive_raw_sha256": archive.sha256,
                "snapshot_archive_raw_bytes_identical": True,
                "decoded_persistence_stream_count": len(keys),
                "decoded_persistence_stream_key_sha256": _canonical_compact_sha256(
                    [key.canonical_payload() for key in keys]
                ),
                "rank_state_bound_to_result": True,
            }
        )
    closure: dict[str, object] = {
        "policy_id": "complete_offline_distributed_checkpoint_artifact_closure_v1",
        "checkpoint_id": manifest["checkpoint_id"],
        "manifest_repository_relative_path": repository_path,
        "manifest_size_bytes": len(raw),
        "manifest_raw_sha256": raw_sha256,
        "manifest_digest": manifest["manifest_digest"],
        "world_size": arguments.world_size,
        "rank_closure": closure_rows,
        "all_rank_shards_and_referenced_artifacts_offline_verified": True,
        "snapshot_archive_raw_bytes_identical_all_ranks": True,
        "state_binding_verified_all_ranks": True,
        "closure_digest_scheme": CANONICAL_JSON_SHA256_SCHEME,
        "closure_digest": None,
    }
    closure["closure_digest"] = _canonical_compact_sha256(closure)
    return closure


def _require_mode_reference_compatibility(
    current: argparse.Namespace,
    reference: argparse.Namespace,
    *,
    fields: Sequence[str],
    label: str,
) -> None:
    for field in fields:
        if getattr(current, field) != getattr(reference, field):
            raise ContractValidationError(
                f"{label} mode-gate reference differs for {field}"
            )


def _validate_stability_predecessor_contract(
    reference: argparse.Namespace, *, root_family: str
) -> None:
    if (
        reference.mode != "scale"
        or reference.root_family != root_family
        or reference.scaling_semantics != "correctness"
        or reference.resume_phase is not None
        or reference.optimizer_steps != reference.contract_optimizer_steps
        or not 3 <= reference.optimizer_steps <= 10
    ):
        raise ContractValidationError(
            f"Stability predecessor is not W12 {root_family} correctness"
        )


def _measured_workload_schedule_evidence(
    result_payloads: Sequence[Mapping[str, Any]],
) -> Mapping[str, object]:
    if len(result_payloads) != 1:
        raise ContractValidationError(
            "M2E manifest requires exactly one global result for measured schedule binding"
        )
    payload = result_payloads[0]
    steps = payload.get("global_step_records")
    if not isinstance(steps, list):
        steps = []
    intervals: list[Mapping[str, object]] = []
    for row in steps:
        if not isinstance(row, Mapping):
            raise ContractValidationError("Global step record is malformed")
        if row.get("timing_interval_role") != "measured_scaling_interval":
            continue
        intervals.append(
            {
                "global_step": row.get("global_step"),
                "component_id": row.get("component_id"),
                "root_type": row.get("root_type"),
            }
        )
    evidence = {
        "scheme": MEASURED_WORKLOAD_SCHEDULE_SCHEME,
        "measured_interval_count": len(intervals),
        "ordered_intervals": intervals,
        "canonical_json_sha256": _canonical_compact_sha256(intervals),
    }
    return _validate_measured_schedule_evidence_shape(
        evidence, label="reconstructed global result"
    )


def _capture_equivalence_surface_counts(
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


def _capture_equivalence_bundle_binding(
    path: Path, index: Mapping[str, object]
) -> Mapping[str, object]:
    members = index.get("members")
    if not isinstance(members, list):
        raise ContractValidationError("Equivalence bundle index lacks members")
    _resolved, relative = _relative_path(path)
    return {
        "format_id": EQUIVALENCE_ORACLE_FORMAT_ID,
        "policy_id": EQUIVALENCE_ORACLE_POLICY_ID,
        "run_id": index["run_id"],
        "scaling_study_id": index["scaling_study_id"],
        "bundle_role": index["bundle_role"],
        "producer_identity": dict(index["producer_identity"]),
        "artifact_contract": dict(index["artifact_contract"]),
        "producer_tool_repository_relative_path": index[
            "producer_tool_repository_relative_path"
        ],
        "world_size": index["world_size"],
        "optimizer_steps": index["optimizer_steps"],
        "captured_global_steps": list(index["captured_global_steps"]),
        "repository_relative_index_path": relative,
        "index_size_bytes": path.stat().st_size,
        "index_raw_sha256": _file_sha256(path),
        "index_raw_sha256_scheme": EQUIVALENCE_ORACLE_INDEX_RAW_SHA256_SCHEME,
        "index_canonical_sha256": _canonical_compact_sha256(index),
        "index_canonical_sha256_scheme": "canonical_json_compact_utf8_v1",
        "member_count": len(members),
        "member_element_count": sum(int(row["element_count"]) for row in members),
        "member_total_size_bytes": sum(int(row["size_bytes"]) for row in members),
        "member_inventory_canonical_sha256": _canonical_compact_sha256(members),
        "member_inventory_canonical_sha256_scheme": (
            "canonical_json_compact_utf8_v1"
        ),
        "surface_counts": dict(index["surface_counts"]),
        "loader_policy_id": EQUIVALENCE_ORACLE_LOADER_POLICY_ID,
        "raw_tensor_encoding_scheme": EQUIVALENCE_ORACLE_RAW_TENSOR_ENCODING_SCHEME,
        "frozen_siglip2_excluded": True,
        "siglip2_identity": dict(index["siglip2_identity"]),
    }


def _capture_validate_equivalence_optimizer_structure(
    value: object,
    *,
    trainable_names: set[str],
    optimizer_logical_ids: set[str],
) -> None:
    def portable(item: object) -> object:
        if isinstance(item, float) and not math.isfinite(item):
            raise ContractValidationError(
                "Equivalence optimizer structure contains a non-finite scalar"
            )
        if isinstance(item, (str, int, float, bool)) or item is None:
            return item
        if isinstance(item, list):
            return [portable(nested) for nested in item]
        if isinstance(item, Mapping):
            return {
                str(key): portable(nested)
                for key, nested in sorted(item.items())
            }
        raise ContractValidationError(
            "Equivalence optimizer structure contains a non-portable value"
        )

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
            str(key): portable(item)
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
            not isinstance(row, Mapping) or portable(row) != row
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
            != _canonical_compact_bytes(
                {
                    "surface": "optimizer",
                    "sample_uid": None,
                    "tensor_name": tensor_name,
                }
            ).decode("utf-8")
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
    if state_structure != {
        "param_groups": packed_groups,
        "state": expected_state,
    }:
        raise ContractValidationError(
            "Equivalence optimizer exact state-dict structure differs"
        )


def _capture_validate_equivalence_bundle_index(
    path: Path, index: Mapping[str, object]
) -> None:
    expected_index_fields = {
        "format_id",
        "policy_id",
        "index_version",
        "loader_policy_id",
        "raw_tensor_encoding_scheme",
        "run_id",
        "scaling_study_id",
        "bundle_role",
        "producer_identity",
        "artifact_contract",
        "producer_tool_repository_relative_path",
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
        or index.get("index_version") != EQUIVALENCE_ORACLE_INDEX_VERSION
        or index.get("loader_policy_id") != EQUIVALENCE_ORACLE_LOADER_POLICY_ID
        or index.get("raw_tensor_encoding_scheme")
        != EQUIVALENCE_ORACLE_RAW_TENSOR_ENCODING_SCHEME
        or not isinstance(index.get("run_id"), str)
        or not _STABLE_ID_RE.fullmatch(str(index["run_id"]))
        or not isinstance(index.get("scaling_study_id"), str)
        or not _STABLE_ID_RE.fullmatch(str(index["scaling_study_id"]))
        or index.get("bundle_role") not in {"w1_reference", "w2_observed"}
        or not isinstance(index.get("producer_identity"), Mapping)
        or not isinstance(index.get("artifact_contract"), Mapping)
        or index.get("producer_tool_repository_relative_path")
        != "tools/validate_m2e_distributed_training.py"
        or index.get("optimizer_steps") != 1
        or index.get("captured_global_steps") != [0]
        or index.get("forecast_query_classification")
        != EQUIVALENCE_FORECAST_QUERY_CLASSIFICATION
        or index.get("prediction_capture_phase")
        != EQUIVALENCE_PREDICTION_CAPTURE_PHASE
        or index.get("frozen_siglip2_excluded") is not True
        or index.get("member_inventory_canonical_sha256_scheme")
        != "canonical_json_compact_utf8_v1"
    ):
        raise ContractValidationError("Equivalence bundle index is malformed")
    world_size = index.get("world_size")
    global_uids = index.get("global_sample_uids")
    prediction_identity = index.get("prediction_identity_by_sample")
    members = index.get("members")
    gradient_presence = index.get("gradient_presence")
    absent = index.get("absent_gradient_parameter_names")
    optimizer_structure = index.get("optimizer_structure")
    siglip = index.get("siglip2_identity")
    if (
        isinstance(world_size, bool)
        or not isinstance(world_size, int)
        or world_size not in {1, 2}
        or not isinstance(global_uids, list)
        or not global_uids
        or global_uids != sorted(global_uids)
        or len(set(global_uids)) != len(global_uids)
        or not all(isinstance(uid, str) and uid for uid in global_uids)
        or not isinstance(prediction_identity, list)
        or [
            row.get("sample_uid") if isinstance(row, Mapping) else None
            for row in prediction_identity
        ]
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
        raise ContractValidationError("Equivalence bundle semantic metadata is malformed")
    _capture_validate_equivalence_optimizer_structure(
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

    def portable_scalar_count(value: object) -> int:
        if isinstance(value, list):
            return sum(portable_scalar_count(item) for item in value)
        if isinstance(value, (str, int, float, bool)) or value is None:
            if isinstance(value, float) and not math.isfinite(value):
                raise ContractValidationError(
                    "Equivalence forecast-query value is non-finite"
                )
            return 1
        raise ContractValidationError(
            "Equivalence forecast-query value is not portable JSON"
        )
    for identity in prediction_identity:
        query_rows = identity.get("forecast_query_tensors") if isinstance(identity, Mapping) else None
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
            != EQUIVALENCE_FORECAST_QUERY_CLASSIFICATION
            or not isinstance(query_rows, Mapping)
            or set(query_rows) != {"horizon_values", "horizon_valid", "time_basis"}
        ):
            raise ContractValidationError(
                "Equivalence non-tensor prediction identity is malformed"
            )
        for query_row in query_rows.values():
            shape = query_row.get("shape") if isinstance(query_row, Mapping) else None
            count = query_row.get("element_count") if isinstance(query_row, Mapping) else None
            canonical_values = (
                query_row.get("canonical_values")
                if isinstance(query_row, Mapping)
                else None
            )
            if (
                not isinstance(query_row, Mapping)
                or set(query_row) != forecast_tensor_fields
                or query_row.get("dtype") not in _EQUIVALENCE_DTYPE_WIDTHS
                or not isinstance(shape, list)
                or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in shape)
                or isinstance(count, bool)
                or not isinstance(count, int)
                or count < 0
                or math.prod(shape) != count
                or portable_scalar_count(canonical_values) != count
                or not isinstance(query_row.get("raw_sha256"), str)
                or not _SHA256_RE.fullmatch(str(query_row["raw_sha256"]))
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
    composite_ids: list[tuple[int, str, int]] = []
    paths: list[str] = []
    prediction_names: dict[str, set[str]] = defaultdict(set)
    gradient_names: set[str] = set()
    parameter_names: set[str] = set()
    shared_sources: dict[str, set[int]] = defaultdict(set)
    prediction_sources: dict[str, set[int]] = defaultdict(set)
    _resolved_index, relative_index = _relative_path(path)
    members_root = Path(f"{path}.members").resolve()
    for row in members:
        if not isinstance(row, Mapping) or set(row) != expected_member_fields:
            raise ContractValidationError("Equivalence tensor member row is malformed")
        logical_id = row.get("logical_id")
        source_rank = row.get("source_rank")
        surface = row.get("surface")
        sample_uid = row.get("sample_uid")
        tensor_name = row.get("tensor_name")
        dtype_name = row.get("dtype")
        shape = row.get("shape")
        count = row.get("element_count")
        size = row.get("size_bytes")
        relative = row.get("repository_relative_path")
        try:
            logical_payload = json.loads(logical_id) if isinstance(logical_id, str) else None
        except json.JSONDecodeError as error:
            raise ContractValidationError("Equivalence logical tensor identity is malformed") from error
        if (
            not isinstance(logical_payload, Mapping)
            or set(logical_payload) != {"surface", "sample_uid", "tensor_name"}
            or logical_id != _canonical_compact_bytes(logical_payload).decode("utf-8")
            or logical_payload.get("surface") != surface
            or logical_payload.get("sample_uid") != sample_uid
            or logical_payload.get("tensor_name") != tensor_name
            or isinstance(source_rank, bool)
            or not isinstance(source_rank, int)
            or not 0 <= source_rank < world_size
            or row.get("global_step") != 0
            or surface not in {"predictions", "gradients", "parameters", "optimizer"}
            or not isinstance(tensor_name, str)
            or not tensor_name
            or dtype_name not in _EQUIVALENCE_DTYPE_WIDTHS
            or not isinstance(shape, list)
            or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in shape)
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
            or math.prod(shape) != count
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size != count * _EQUIVALENCE_DTYPE_WIDTHS[str(dtype_name)]
            or not isinstance(relative, str)
            or row.get("raw_sha256_scheme")
            != EQUIVALENCE_ORACLE_MEMBER_RAW_SHA256_SCHEME
            or not isinstance(row.get("raw_sha256"), str)
            or not _SHA256_RE.fullmatch(str(row["raw_sha256"]))
        ):
            raise ContractValidationError("Equivalence tensor member metadata is malformed")
        try:
            _validate_relative_identity(str(relative))
        except ContractValidationError as error:
            raise ContractValidationError(
                "Equivalence tensor member path is not portable"
            ) from error
        expected_member_relative = (
            f"{relative_index}.members/rank-{source_rank:05d}/"
            f"step-{int(row['global_step']):05d}-tensor-"
            f"{hashlib.sha256(str(logical_id).encode('utf-8')).hexdigest()[:32]}.bin"
        )
        if relative != expected_member_relative:
            raise ContractValidationError(
                "Equivalence tensor member path differs from its deterministic identity"
            )
        if surface == "predictions":
            if sample_uid not in global_uids:
                raise ContractValidationError(
                    "Equivalence prediction member is outside the global batch"
                )
            prediction_names[str(sample_uid)].add(str(tensor_name))
            prediction_sources[str(logical_id)].add(source_rank)
        else:
            if sample_uid is not None:
                raise ContractValidationError(
                    "Shared equivalence tensor member has a sample identity"
                )
            shared_sources[str(logical_id)].add(source_rank)
        if surface == "gradients":
            gradient_names.add(str(tensor_name))
        if surface == "parameters":
            parameter_names.add(str(tensor_name))
        member_path, member_relative = _relative_path(ROOT / str(relative))
        try:
            member_path.relative_to(members_root)
        except ValueError as error:
            raise ContractValidationError(
                "Equivalence tensor member escapes its bound bundle namespace"
            ) from error
        if (
            not member_path.is_file()
            or member_path.stat().st_size != size
            or _file_sha256(member_path) != row["raw_sha256"]
        ):
            raise ContractValidationError("Equivalence tensor member raw binding differs")
        composite_ids.append((0, str(logical_id), source_rank))
        paths.append(member_relative)
    if (
        composite_ids != sorted(composite_ids)
        or len(composite_ids) != len(set(composite_ids))
        or len(paths) != len(set(paths))
        or set(prediction_names) != set(global_uids)
        or len({tuple(sorted(names)) for names in prediction_names.values()}) != 1
        or any(len(sources) != 1 for sources in prediction_sources.values())
        or any(sources != set(range(world_size)) for sources in shared_sources.values())
        or parameter_names != set(gradient_presence)
        or gradient_names
        != {name for name, present in gradient_presence.items() if present}
        or index.get("surface_counts") != _capture_equivalence_surface_counts(members)
        or index.get("member_inventory_canonical_sha256")
        != _canonical_compact_sha256(members)
    ):
        raise ContractValidationError(
            "Equivalence bundle tensor inventory is incomplete or noncanonical"
        )


def _capture_load_equivalence_bundle(
    binding: object, *, expected_world_size: int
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
    relative = binding.get("repository_relative_index_path") if isinstance(binding, Mapping) else None
    if (
        not isinstance(binding, Mapping)
        or set(binding) != expected_binding_fields
        or binding.get("format_id") != EQUIVALENCE_ORACLE_FORMAT_ID
        or binding.get("policy_id") != EQUIVALENCE_ORACLE_POLICY_ID
        or binding.get("bundle_role")
        != ("w1_reference" if expected_world_size == 1 else "w2_observed")
        or not isinstance(binding.get("producer_identity"), Mapping)
        or not isinstance(binding.get("artifact_contract"), Mapping)
        or binding.get("producer_tool_repository_relative_path")
        != "tools/validate_m2e_distributed_training.py"
        or binding.get("world_size") != expected_world_size
        or binding.get("optimizer_steps") != 1
        or binding.get("captured_global_steps") != [0]
        or binding.get("index_raw_sha256_scheme")
        != EQUIVALENCE_ORACLE_INDEX_RAW_SHA256_SCHEME
        or binding.get("index_canonical_sha256_scheme")
        != "canonical_json_compact_utf8_v1"
        or binding.get("member_inventory_canonical_sha256_scheme")
        != "canonical_json_compact_utf8_v1"
        or binding.get("loader_policy_id") != EQUIVALENCE_ORACLE_LOADER_POLICY_ID
        or binding.get("raw_tensor_encoding_scheme")
        != EQUIVALENCE_ORACLE_RAW_TENSOR_ENCODING_SCHEME
        or binding.get("frozen_siglip2_excluded") is not True
        or not isinstance(relative, str)
    ):
        raise ContractValidationError("Equivalence bundle binding is malformed")
    path, _identity = _relative_path(ROOT / relative)
    raw = path.read_bytes() if path.is_file() else b""
    if (
        not raw
        or path.stat().st_size != binding.get("index_size_bytes")
        or hashlib.sha256(raw).hexdigest() != binding.get("index_raw_sha256")
    ):
        raise ContractValidationError("Equivalence bundle index raw binding differs")
    try:
        index = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ContractValidationError("Equivalence bundle index is unreadable") from error
    if not isinstance(index, Mapping) or raw != _canonical_line(index):
        raise ContractValidationError("Equivalence bundle index bytes are not canonical")
    _capture_validate_equivalence_bundle_index(path, index)
    if dict(_capture_equivalence_bundle_binding(path, index)) != dict(binding):
        raise ContractValidationError("Equivalence bundle semantic binding differs")
    return path, index


def _capture_decode_equivalence_chunk(raw: bytes, dtype_name: str):
    try:
        import numpy as np
    except ImportError as error:  # pragma: no cover - project runtime requires NumPy
        raise ContractValidationError(
            "NumPy is required for independent equivalence bundle verification"
        ) from error
    dtype_map = {
        "bool": np.dtype("?"),
        "uint8": np.dtype("u1"),
        "int8": np.dtype("i1"),
        "int16": np.dtype("<i2"),
        "int32": np.dtype("<i4"),
        "int64": np.dtype("<i8"),
        "float16": np.dtype("<f2"),
        "float32": np.dtype("<f4"),
        "float64": np.dtype("<f8"),
    }
    if dtype_name == "bfloat16":
        words = np.frombuffer(raw, dtype=np.dtype("<u2"))
        return (words.astype(np.uint32) << 16).view(np.float32)
    return np.frombuffer(raw, dtype=dtype_map[dtype_name])


def _capture_compare_equivalence_members(
    expected: Mapping[str, object], observed: Mapping[str, object]
) -> tuple[float, float, int]:
    for field in (
        "logical_id",
        "global_step",
        "surface",
        "sample_uid",
        "tensor_name",
        "dtype",
        "shape",
        "element_count",
    ):
        if expected.get(field) != observed.get(field):
            raise ContractValidationError(
                f"Full equivalence tensor inventory differs for {field}"
            )
    dtype_name = str(expected["dtype"])
    width = _EQUIVALENCE_DTYPE_WIDTHS[dtype_name]
    left_path, _ = _relative_path(ROOT / str(expected["repository_relative_path"]))
    right_path, _ = _relative_path(ROOT / str(observed["repository_relative_path"]))
    floating = dtype_name in {"float16", "bfloat16", "float32", "float64"}
    maximum_absolute = 0.0
    maximum_relative = 0.0
    violation_count = 0
    remaining = int(expected["element_count"])
    with left_path.open("rb") as left_stream, right_path.open("rb") as right_stream:
        while remaining:
            count = min(remaining, EQUIVALENCE_COMPARISON_CHUNK_ELEMENTS)
            left_raw = left_stream.read(count * width)
            right_raw = right_stream.read(count * width)
            if len(left_raw) != count * width or len(right_raw) != count * width:
                raise ContractValidationError(
                    "Full equivalence tensor member ended before its declared size"
                )
            left = _capture_decode_equivalence_chunk(left_raw, dtype_name)
            right = _capture_decode_equivalence_chunk(right_raw, dtype_name)
            if floating:
                import numpy as np

                left_numeric = left.astype(np.float64)
                right_numeric = right.astype(np.float64)
                if not np.isfinite(left_numeric).all() or not np.isfinite(right_numeric).all():
                    raise ContractValidationError(
                        "Full equivalence tensor contains non-finite values"
                    )
                absolute = np.abs(left_numeric - right_numeric)
                denominator = np.maximum(
                    np.maximum(np.abs(left_numeric), np.abs(right_numeric)),
                    EQUIVALENCE_RELATIVE_DENOMINATOR_EPSILON,
                )
                relative = absolute / denominator
                if absolute.size:
                    maximum_absolute = max(maximum_absolute, float(absolute.max()))
                    maximum_relative = max(maximum_relative, float(relative.max()))
                    violation_count += int(
                        np.count_nonzero(
                            (absolute > EQUIVALENCE_ABSOLUTE_TOLERANCE)
                            & (relative > EQUIVALENCE_RELATIVE_TOLERANCE)
                        )
                    )
            else:
                import numpy as np

                count_different = int(np.count_nonzero(left != right))
                violation_count += count_different
                if count_different:
                    maximum_absolute = max(maximum_absolute, 1.0)
                    maximum_relative = max(maximum_relative, 1.0)
            remaining -= count
        if left_stream.read(1) or right_stream.read(1):
            raise ContractValidationError(
                "Full equivalence tensor member exceeds its declared size"
            )
    return maximum_absolute, maximum_relative, violation_count


def _capture_sampled_tensor_digest_from_members(
    members: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    """Rebuild the runner's bounded prefix/suffix digest from full raw members."""

    records: list[Mapping[str, object]] = []
    aggregate = hashlib.sha256()
    for member in sorted(members, key=lambda row: str(row["tensor_name"])):
        count = min(64, int(member["element_count"]))
        width = _EQUIVALENCE_DTYPE_WIDTHS[str(member["dtype"])]
        path, _ = _relative_path(ROOT / str(member["repository_relative_path"]))
        raw = path.read_bytes()
        if count == 0:
            sampled = b""
        elif int(member["element_count"]) <= count:
            sampled = raw
        else:
            prefix = count // 2
            suffix = count - prefix
            sampled = raw[: prefix * width] + raw[-suffix * width :]
        record = {
            "name": member["tensor_name"],
            "shape": member["shape"],
            "dtype": f"torch.{member['dtype']}",
            "sampled_value_count": count,
            "sample_sha256": hashlib.sha256(sampled).hexdigest(),
        }
        encoded = _canonical_compact_bytes(record)
        aggregate.update(len(encoded).to_bytes(8, "big"))
        aggregate.update(encoded)
        records.append(record)
    return {
        "policy_id": "geoproof-m2e-sorted-parameter-prefix-suffix-v1",
        "values_per_tensor_maximum": 64,
        "tensor_count": len(records),
        "digest": aggregate.hexdigest(),
        "records": records,
    }


def _capture_full_state_digest_from_equivalence_index(
    index: Mapping[str, object], *, source_rank: int, state_kind: str
) -> Mapping[str, object]:
    """Bridge raw oracle members to the runner's complete mutable-state digest."""

    members = [
        row
        for row in index.get("members", [])
        if isinstance(row, Mapping) and row.get("source_rank") == source_rank
    ]

    def tensor_descriptor(member: Mapping[str, object], *, path: str) -> object:
        return {
            "path": path,
            "dtype": f"torch.{member['dtype']}",
            "shape": member["shape"],
            "raw_tensor_sha256": member["raw_sha256"],
            "size_bytes": member["size_bytes"],
        }

    if state_kind == "model_trainable_parameters":
        parameter_members = sorted(
            (row for row in members if row.get("surface") == "parameters"),
            key=lambda row: str(row["tensor_name"]),
        )
        structure = {
            str(row["tensor_name"]): tensor_descriptor(
                row,
                path=f"model_trainable_parameters.{row['tensor_name']}",
            )
            for row in parameter_members
        }
        tensor_count = len(parameter_members)
        tensor_bytes = sum(int(row["size_bytes"]) for row in parameter_members)
    elif state_kind == "optimizer_state":
        optimizer = index.get("optimizer_structure")
        if not isinstance(optimizer, Mapping) or set(optimizer) != {
            "parameter_groups",
            "non_tensor_state",
            "state_dict_parameter_id_by_name",
            "state_dict_param_groups",
            "state_dict_structure",
        }:
            raise ContractValidationError(
                "Equivalence optimizer structure cannot bridge rank state"
            )
        optimizer_members = [
            row for row in members if row.get("surface") == "optimizer"
        ]
        member_by_logical_id = {
            str(row["logical_id"]): row for row in optimizer_members
        }
        if len(member_by_logical_id) != len(optimizer_members):
            raise ContractValidationError(
                "Equivalence optimizer member identity is ambiguous"
            )
        used_logical_ids: set[str] = set()

        def resolve(item: object, path: str) -> object:
            if isinstance(item, Mapping) and set(item) == {
                "optimizer_member_logical_id"
            }:
                logical_id = item["optimizer_member_logical_id"]
                member = member_by_logical_id.get(str(logical_id))
                if (
                    not isinstance(logical_id, str)
                    or logical_id in used_logical_ids
                    or member is None
                ):
                    raise ContractValidationError(
                        "Equivalence optimizer structure member reference is invalid"
                    )
                used_logical_ids.add(logical_id)
                return tensor_descriptor(member, path=path)
            if isinstance(item, Mapping):
                return {
                    str(key): resolve(nested, f"{path}.{key}")
                    for key, nested in sorted(
                        item.items(), key=lambda pair: str(pair[0])
                    )
                }
            if isinstance(item, list):
                return [
                    resolve(nested, f"{path}.{index}")
                    for index, nested in enumerate(item)
                ]
            if isinstance(item, (str, int, float, bool)) or item is None:
                return item
            raise ContractValidationError(
                "Equivalence optimizer exact structure is not portable"
            )

        structure = resolve(
            optimizer["state_dict_structure"], "optimizer_state"
        )
        if used_logical_ids != set(member_by_logical_id):
            raise ContractValidationError(
                "Equivalence optimizer structure does not cover every member"
            )
        tensor_count = len(optimizer_members)
        tensor_bytes = sum(int(row["size_bytes"]) for row in optimizer_members)
    else:
        raise ContractValidationError("Unsupported equivalence state bridge")
    return {
        "scheme": "canonical_structure_with_every_tensor_full_raw_bytes_sha256_v1",
        "state_kind": state_kind,
        "canonical_sha256": _canonical_compact_sha256(structure),
        "tensor_count": tensor_count,
        "tensor_bytes": tensor_bytes,
        "full_tensor_scan_performed": True,
        "frozen_siglip_parameter_bytes_included": False,
    }


def _capture_compare_equivalence_bundles(
    reference_binding: object, observed_binding: object
) -> Mapping[str, object]:
    _reference_path, reference = _capture_load_equivalence_bundle(
        reference_binding, expected_world_size=1
    )
    _observed_path, observed = _capture_load_equivalence_bundle(
        observed_binding, expected_world_size=2
    )
    for field in (
        "optimizer_structure",
        "gradient_presence",
        "absent_gradient_parameter_names",
        "global_sample_uids",
        "prediction_identity_by_sample",
        "forecast_query_classification",
        "prediction_capture_phase",
        "siglip2_identity",
    ):
        if reference.get(field) != observed.get(field):
            raise ContractValidationError(
                "Full equivalence structure, gradient presence, or sample identity differs"
            )
    reference_by_logical: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    observed_by_logical: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in reference["members"]:
        reference_by_logical[str(row["logical_id"])].append(row)
    for row in observed["members"]:
        observed_by_logical[str(row["logical_id"])].append(row)
    if set(reference_by_logical) != set(observed_by_logical):
        raise ContractValidationError("Full equivalence logical coverage differs")
    surfaces: dict[str, Mapping[str, object]] = {}
    for surface in ("predictions", "gradients", "parameters", "optimizer"):
        identities = sorted(
            logical_id
            for logical_id, rows in reference_by_logical.items()
            if rows[0]["surface"] == surface
        )
        maximum_absolute = 0.0
        maximum_relative = 0.0
        violations = 0
        reference_tensors = 0
        reference_elements = 0
        observed_tensors = 0
        observed_elements = 0
        comparison_tensors = 0
        comparison_elements = 0
        for logical_id in identities:
            left_rows = reference_by_logical[logical_id]
            right_rows = observed_by_logical[logical_id]
            if len(left_rows) != 1 or left_rows[0].get("source_rank") != 0:
                raise ContractValidationError(
                    "W1 equivalence tensor does not have one rank-0 source"
                )
            expected_sources = {int(row["source_rank"]) for row in right_rows}
            if (
                len(right_rows) != (1 if surface == "predictions" else 2)
                or (surface != "predictions" and expected_sources != {0, 1})
                or (
                    surface != "predictions"
                    and len({str(row["raw_sha256"]) for row in right_rows}) != 1
                )
            ):
                raise ContractValidationError(
                    f"W2 equivalence {surface} rank coverage/consensus differs"
                )
            left = left_rows[0]
            reference_tensors += 1
            reference_elements += int(left["element_count"])
            observed_tensors += len(right_rows)
            observed_elements += sum(int(row["element_count"]) for row in right_rows)
            for right in right_rows:
                absolute, relative, count = _capture_compare_equivalence_members(
                    left, right
                )
                maximum_absolute = max(maximum_absolute, absolute)
                maximum_relative = max(maximum_relative, relative)
                violations += count
                comparison_tensors += 1
                comparison_elements += int(left["element_count"])
        surfaces[surface] = {
            "reference_tensor_count": reference_tensors,
            "reference_element_count": reference_elements,
            "observed_tensor_count": observed_tensors,
            "observed_element_count": observed_elements,
            "comparison_tensor_count": comparison_tensors,
            "comparison_element_count": comparison_elements,
            "violation_count": violations,
            "maximum_absolute_error": maximum_absolute,
            "maximum_relative_error": maximum_relative,
            "passed": violations == 0,
        }
        if violations:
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
        "prediction_capture_phase": EQUIVALENCE_PREDICTION_CAPTURE_PHASE,
        "optimizer_structure_equal": True,
        "gradient_presence_equal": True,
        "frozen_siglip2_excluded": True,
        "raw_tensor_encoding_scheme": EQUIVALENCE_ORACLE_RAW_TENSOR_ENCODING_SCHEME,
        "comparison_chunk_element_maximum": EQUIVALENCE_COMPARISON_CHUNK_ELEMENTS,
        "absolute_tolerance": EQUIVALENCE_ABSOLUTE_TOLERANCE,
        "relative_tolerance": EQUIVALENCE_RELATIVE_TOLERANCE,
        "relative_denominator_epsilon": EQUIVALENCE_RELATIVE_DENOMINATOR_EPSILON,
        "relative_denominator_policy": "max_abs_expected_observed_or_epsilon_v1",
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


def _capture_equivalence_artifact_closure(
    arguments: argparse.Namespace,
    payloads: Sequence[Mapping[str, Any]],
) -> tuple[object, object, object]:
    fields = (
        "equivalence_oracle_binding",
        "equivalence_observed_bundle_binding",
        "equivalence_full_scan_evidence",
    )
    if not payloads or any(field not in payload for payload in payloads for field in fields):
        raise ContractValidationError(
            "M2E artifacts lack exact full-tensor equivalence fields"
        )
    values = tuple(payloads[0][field] for field in fields)
    if any(tuple(payload[field] for field in fields) != values for payload in payloads[1:]):
        raise ContractValidationError(
            "Full-tensor equivalence evidence differs across run artifacts"
        )
    reference_binding, observed_binding, declared = values
    producer_identity = payloads[0].get("producer_identity")
    artifact_contract = payloads[0].get("contract")

    def validate_prediction_owner_binding(
        binding: object, *, expected_world_size: int
    ) -> None:
        _path, index = _capture_load_equivalence_bundle(
            binding, expected_world_size=expected_world_size
        )
        ranks = sorted(
            (
                payload
                for payload in payloads
                if payload.get("artifact_kind") == "rank_result"
            ),
            key=lambda payload: int(payload.get("rank", -1)),
        )
        if (
            len(ranks) != expected_world_size
            or [payload.get("rank") for payload in ranks]
            != list(range(expected_world_size))
        ):
            raise ContractValidationError(
                "Equivalence bundle cannot bind prediction owners without every rank"
            )
        owner_by_occurrence: dict[tuple[int, str], int] = {}
        rank_prediction_members: dict[
            tuple[int, int, str, str], Mapping[str, object]
        ] = {}
        for rank, payload in enumerate(ranks):
            steps = payload.get("steps")
            if not isinstance(steps, list):
                raise ContractValidationError(
                    "Equivalence rank lacks prediction-owner step evidence"
                )
            for step in steps:
                sample_uids = step.get("sample_uids") if isinstance(step, Mapping) else None
                global_step = step.get("global_step") if isinstance(step, Mapping) else None
                if (
                    isinstance(global_step, bool)
                    or not isinstance(global_step, int)
                    or not isinstance(sample_uids, list)
                    or any(not isinstance(uid, str) or not uid for uid in sample_uids)
                ):
                    raise ContractValidationError(
                        "Equivalence prediction-owner step evidence is malformed"
                    )
                for uid in sample_uids:
                    occurrence = (global_step, uid)
                    if occurrence in owner_by_occurrence:
                        raise ContractValidationError(
                            "Equivalence sample occurrence appears on multiple ranks"
                        )
                    owner_by_occurrence[occurrence] = rank
                predictions = step.get("per_sample_target_free_prediction_summary")
                if not isinstance(predictions, list):
                    raise ContractValidationError(
                        "Equivalence rank lacks per-sample prediction evidence"
                    )
                for sample in predictions:
                    tensor_rows = sample.get("tensors") if isinstance(sample, Mapping) else None
                    uid = sample.get("sample_uid") if isinstance(sample, Mapping) else None
                    if (
                        not isinstance(sample, Mapping)
                        or sample.get("target_side_input_used") is not False
                        or uid not in sample_uids
                        or not isinstance(tensor_rows, list)
                    ):
                        raise ContractValidationError(
                            "Equivalence rank per-sample prediction evidence is malformed"
                        )
                    for tensor in tensor_rows:
                        name = tensor.get("name") if isinstance(tensor, Mapping) else None
                        dtype = tensor.get("dtype") if isinstance(tensor, Mapping) else None
                        shape = tensor.get("shape") if isinstance(tensor, Mapping) else None
                        count = tensor.get("element_count") if isinstance(tensor, Mapping) else None
                        raw_sha = tensor.get("raw_tensor_sha256") if isinstance(tensor, Mapping) else None
                        key = (rank, global_step, str(uid), str(name))
                        if (
                            not isinstance(tensor, Mapping)
                            or not isinstance(name, str)
                            or not name
                            or not isinstance(dtype, str)
                            or not dtype
                            or not isinstance(shape, list)
                            or any(
                                isinstance(value, bool)
                                or not isinstance(value, int)
                                or value < 0
                                for value in shape
                            )
                            or isinstance(count, bool)
                            or not isinstance(count, int)
                            or count < 0
                            or math.prod(shape) != count
                            or tensor.get("finite") is not True
                            or not isinstance(raw_sha, str)
                            or not _SHA256_RE.fullmatch(raw_sha)
                            or key in rank_prediction_members
                        ):
                            raise ContractValidationError(
                                "Equivalence rank prediction tensor evidence is malformed"
                            )
                        rank_prediction_members[key] = tensor
        bundle_prediction_members: dict[
            tuple[int, int, str, str], Mapping[str, object]
        ] = {}
        for member in index["members"]:
            if member.get("surface") != "predictions":
                continue
            occurrence = (int(member["global_step"]), str(member["sample_uid"]))
            if owner_by_occurrence.get(occurrence) != member.get("source_rank"):
                raise ContractValidationError(
                    "Equivalence prediction member source rank differs from sample ownership"
                )
            key = (
                int(member["source_rank"]),
                int(member["global_step"]),
                str(member["sample_uid"]),
                str(member["tensor_name"]),
            )
            rank_tensor = rank_prediction_members.get(key)
            normalized_dtype = (
                str(rank_tensor.get("dtype")).removeprefix("torch.")
                if isinstance(rank_tensor, Mapping)
                else None
            )
            if (
                key in bundle_prediction_members
                or rank_tensor is None
                or member.get("dtype") != normalized_dtype
                or member.get("shape") != rank_tensor.get("shape")
                or member.get("element_count") != rank_tensor.get("element_count")
                or member.get("raw_sha256")
                != rank_tensor.get("raw_tensor_sha256")
            ):
                raise ContractValidationError(
                    "Equivalence prediction bundle differs from bound rank tensor evidence"
                )
            bundle_prediction_members[key] = member
        if set(bundle_prediction_members) != set(rank_prediction_members):
            raise ContractValidationError(
                "Equivalence prediction bundle coverage differs from rank artifacts"
            )

        # Gradient members are complete raw tensors, so independently derive
        # the runner's bounded sampled digest and bind it to each immutable rank
        # step.  This prevents a self-consistent replacement oracle from
        # floating free of the execution artifact that produced it.
        gradient_by_rank: dict[int, list[Mapping[str, object]]] = defaultdict(list)
        for member in index["members"]:
            if member.get("surface") == "gradients":
                gradient_by_rank[int(member["source_rank"])].append(member)
        for rank, payload in enumerate(ranks):
            steps = payload.get("steps")
            if not isinstance(steps, list) or len(steps) != 1:
                raise ContractValidationError(
                    "Exact equivalence rank must contain one captured optimizer step"
                )
            claimed = steps[0].get("gradient_digest")
            rebuilt = _capture_sampled_tensor_digest_from_members(
                gradient_by_rank.get(rank, [])
            )
            if claimed != rebuilt:
                raise ContractValidationError(
                    "Equivalence gradient bundle differs from bound rank digest"
                )
            for field, state_kind in (
                ("final_full_trainable_state_digest", "model_trainable_parameters"),
                ("final_full_optimizer_state_digest", "optimizer_state"),
            ):
                rebuilt_state = _capture_full_state_digest_from_equivalence_index(
                    index, source_rank=rank, state_kind=state_kind
                )
                if payload.get(field) != rebuilt_state:
                    raise ContractValidationError(
                        f"Equivalence bundle differs from bound rank {field}"
                    )

    def validate_parent_binding(
        binding: object, *, role: str, exact_current_contract: bool
    ) -> None:
        if not isinstance(binding, Mapping):
            raise ContractValidationError("Equivalence bundle parent binding is absent")
        contract = binding.get("artifact_contract")
        if (
            binding.get("bundle_role") != role
            or binding.get("scaling_study_id") != arguments.scaling_study_id
            or binding.get("producer_identity") != producer_identity
            or binding.get("producer_tool_repository_relative_path")
            != "tools/validate_m2e_distributed_training.py"
            or not isinstance(contract, Mapping)
            or contract.get("run_id") != binding.get("run_id")
            or contract.get("scaling_study_id") != binding.get("scaling_study_id")
            or (exact_current_contract and contract != artifact_contract)
        ):
            raise ContractValidationError(
                "Equivalence bundle provenance differs from its parent artifact"
            )
        if role == "w1_reference" and (
            contract.get("mode") != "reference"
            or contract.get("world_size") != 1
            or contract.get("optimizer_steps") != 1
            or contract.get("per_rank_microbatch_size") != 2
        ):
            raise ContractValidationError(
                "Equivalence W1 bundle contract provenance is invalid"
            )

    if arguments.mode == "reference":
        validate_parent_binding(
            reference_binding, role="w1_reference", exact_current_contract=True
        )
        validate_prediction_owner_binding(reference_binding, expected_world_size=1)
        if observed_binding is not None or declared is not None:
            raise ContractValidationError(
                "W1 reference carries impossible W2 equivalence evidence"
            )
    elif arguments.mode == "equivalence":
        validate_parent_binding(
            reference_binding, role="w1_reference", exact_current_contract=False
        )
        validate_parent_binding(
            observed_binding, role="w2_observed", exact_current_contract=True
        )
        validate_prediction_owner_binding(observed_binding, expected_world_size=2)
        recomputed = _capture_compare_equivalence_bundles(
            reference_binding, observed_binding
        )
        if declared != recomputed:
            raise ContractValidationError(
                "Declared full-tensor equivalence differs from capture recomputation"
            )
    elif any(value is not None for value in values):
        raise ContractValidationError(
            "Non-equivalence run carries full-tensor equivalence evidence"
        )
    return values


def _comparison_sampled_summary_errors(
    expected: object, observed: object, *, label: str
) -> tuple[float, float]:
    if not isinstance(expected, Mapping) or not isinstance(observed, Mapping):
        raise ContractValidationError(f"{label} tensor summary is absent")
    if expected.get("scheme") != observed.get("scheme"):
        raise ContractValidationError(f"{label} tensor summary scheme differs")
    left_rows = expected.get("tensors")
    right_rows = observed.get("tensors")
    if not isinstance(left_rows, list) or not isinstance(right_rows, list):
        raise ContractValidationError(f"{label} tensor summary rows are malformed")
    left = {
        str(row["name"]): row for row in left_rows if isinstance(row, Mapping)
    }
    right = {
        str(row["name"]): row for row in right_rows if isinstance(row, Mapping)
    }
    if len(left) != len(left_rows) or len(right) != len(right_rows) or set(left) != set(right):
        raise ContractValidationError(f"{label} tensor identities differ")
    maximum_absolute = 0.0
    maximum_relative = 0.0
    for name, left_row in left.items():
        right_row = right[name]
        for field in (
            "element_count",
            "sampled_element_count",
            "sample_indices",
            "finite",
        ):
            if left_row.get(field) != right_row.get(field):
                raise ContractValidationError(
                    f"{label} tensor metadata differs for {name}:{field}"
                )
        left_values = left_row.get("sample_values_fp64")
        right_values = right_row.get("sample_values_fp64")
        if (
            not isinstance(left_values, list)
            or not isinstance(right_values, list)
            or len(left_values) != len(right_values)
        ):
            raise ContractValidationError(
                f"{label} tensor values are malformed for {name}"
            )
        for left_raw, right_raw in zip(left_values, right_values, strict=True):
            left_value = float(left_raw)
            right_value = float(right_raw)
            if not math.isfinite(left_value) or not math.isfinite(right_value):
                raise ContractValidationError(f"{label} tensor value is non-finite")
            absolute = abs(left_value - right_value)
            relative = absolute / max(abs(left_value), abs(right_value), 1.0e-12)
            maximum_absolute = max(maximum_absolute, absolute)
            maximum_relative = max(maximum_relative, relative)
    return maximum_absolute, maximum_relative


def _comparison_flatten_supervision(rows: object) -> Mapping[str, object]:
    if not isinstance(rows, list):
        raise ContractValidationError("Equivalence supervision records are absent")
    flattened: dict[str, object] = {}
    for row in rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("samples"), list):
            raise ContractValidationError("Equivalence supervision record is malformed")
        for sample in row["samples"]:
            if not isinstance(sample, Mapping):
                raise ContractValidationError(
                    "Equivalence supervision sample is malformed"
                )
            uid = str(sample.get("sample_uid"))
            if not uid or uid in flattened or "objectives" not in sample:
                raise ContractValidationError(
                    "Equivalence supervision sample identity is invalid"
                )
            flattened[uid] = sample["objectives"]
    return flattened


def _comparison_prediction_errors(
    expected_rows: object, observed_rows: object
) -> tuple[float, float]:
    if not isinstance(expected_rows, list) or not isinstance(observed_rows, list):
        raise ContractValidationError("Per-sample prediction summaries are absent")
    expected = {
        str(row["sample_uid"]): row
        for row in expected_rows
        if isinstance(row, Mapping) and "sample_uid" in row
    }
    observed = {
        str(row["sample_uid"]): row
        for row in observed_rows
        if isinstance(row, Mapping) and "sample_uid" in row
    }
    if (
        len(expected) != len(expected_rows)
        or len(observed) != len(observed_rows)
        or set(expected) != set(observed)
    ):
        raise ContractValidationError("Per-sample prediction identities differ")
    maximum_absolute = 0.0
    maximum_relative = 0.0
    for uid, left_sample in expected.items():
        right_sample = observed[uid]
        left_rows = left_sample.get("tensors")
        right_rows = right_sample.get("tensors")
        if not isinstance(left_rows, list) or not isinstance(right_rows, list):
            raise ContractValidationError("Per-sample prediction tensors are absent")
        left_tensors = {
            str(row["name"]): row
            for row in left_rows
            if isinstance(row, Mapping) and "name" in row
        }
        right_tensors = {
            str(row["name"]): row
            for row in right_rows
            if isinstance(row, Mapping) and "name" in row
        }
        if (
            len(left_tensors) != len(left_rows)
            or len(right_tensors) != len(right_rows)
            or set(left_tensors) != set(right_tensors)
        ):
            raise ContractValidationError(
                "Per-sample prediction tensor identities differ"
            )
        for name, left_tensor in left_tensors.items():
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
            if (
                not isinstance(left_values, list)
                or not isinstance(right_values, list)
                or len(left_values) != len(right_values)
            ):
                raise ContractValidationError(
                    f"Per-sample prediction values are malformed for {uid}:{name}"
                )
            for left_raw, right_raw in zip(left_values, right_values, strict=True):
                left_value = float(left_raw)
                right_value = float(right_raw)
                if not math.isfinite(left_value) or not math.isfinite(right_value):
                    raise ContractValidationError(
                        "Per-sample prediction value is non-finite"
                    )
                absolute = abs(left_value - right_value)
                relative = absolute / max(
                    abs(left_value), abs(right_value), 1.0e-12
                )
                maximum_absolute = max(maximum_absolute, absolute)
                maximum_relative = max(maximum_relative, relative)
    return maximum_absolute, maximum_relative


def _recompute_equivalence_comparison(
    reference: Mapping[str, Any], current: Mapping[str, Any]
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
    if (
        not isinstance(reference_steps, list)
        or not isinstance(current_steps, list)
        or len(reference_steps) != len(current_steps)
    ):
        raise ContractValidationError("Equivalence step records/count differ")
    full_tensor_evidence = current.get("equivalence_full_scan_evidence")
    tensor_surfaces = (
        full_tensor_evidence.get("surfaces")
        if isinstance(full_tensor_evidence, Mapping)
        else None
    )
    if (
        not isinstance(full_tensor_evidence, Mapping)
        or full_tensor_evidence.get("status") != "pass"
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
    objective_absolute = objective_relative = 0.0
    objective_scalar_comparison_count = 0
    objective_scalar_violation_count = 0

    def scalar_errors(expected: object, observed: object) -> tuple[float, float, int]:
        if isinstance(expected, bool) or isinstance(observed, bool):
            raise ContractValidationError(
                "Equivalence objective accounting contains a Boolean scalar"
            )
        try:
            left = float(expected)
            right = float(observed)
        except (TypeError, ValueError) as error:
            raise ContractValidationError(
                "Equivalence objective accounting contains a malformed scalar"
            ) from error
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
        if _comparison_flatten_supervision(
            expected.get("supervision_by_rank")
        ) != _comparison_flatten_supervision(observed.get("supervision_by_rank")):
            raise ContractValidationError(
                "Equivalence native availability/training masks differ"
            )
        if expected.get("per_sample_world_state") != observed.get(
            "per_sample_world_state"
        ):
            raise ContractValidationError("Equivalence per-sample world states differ")
        expected_objectives = expected.get("objective_accounting")
        observed_objectives = observed.get("objective_accounting")
        if (
            not isinstance(expected_objectives, Mapping)
            or not isinstance(observed_objectives, Mapping)
            or set(expected_objectives) != set(observed_objectives)
        ):
            raise ContractValidationError("Equivalence objective identities differ")
        for objective_id, expected_objective in expected_objectives.items():
            observed_objective = observed_objectives[objective_id]
            if not isinstance(expected_objective, Mapping) or not isinstance(
                observed_objective, Mapping
            ):
                raise ContractValidationError(
                    "Equivalence objective accounting row is malformed"
                )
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
                errors = scalar_errors(
                    expected_objective[field], observed_objective[field]
                )
                objective_absolute = max(objective_absolute, errors[0])
                objective_relative = max(objective_relative, errors[1])
                objective_scalar_comparison_count += 1
                objective_scalar_violation_count += errors[2]
        total_errors = scalar_errors(expected["total_loss"], observed["total_loss"])
        objective_absolute = max(objective_absolute, total_errors[0])
        objective_relative = max(objective_relative, total_errors[1])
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
        raise ContractValidationError(
            "One-process and two-process objective accounting differs"
        )
    return {
        "status": "pass",
        "objective_maximum_absolute_error": objective_absolute,
        "objective_maximum_relative_error": objective_relative,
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
        "equivalence_model_mode_policy": expected_mode,
    }


def _recompute_resume_comparison(
    uninterrupted: Mapping[str, Any], resumed: Mapping[str, Any]
) -> Mapping[str, object]:
    maximum_absolute, maximum_relative = _comparison_sampled_summary_errors(
        uninterrupted.get("final_parameter_numeric_summary"),
        resumed.get("final_parameter_numeric_summary"),
        label="resume final parameter",
    )
    if not (maximum_absolute <= 1.0e-7 or maximum_relative <= 1.0e-6):
        raise ContractValidationError(
            "Fresh resumed and uninterrupted parameters differ"
        )
    for field in (
        "final_full_trainable_state_digest_by_rank",
        "final_full_checkpoint_model_state_digest_by_rank",
        "final_full_optimizer_state_digest_by_rank",
        "final_scheduler_state_by_rank",
        "final_sequence_state_cache_by_rank",
        "final_rank_local_rng_state_digest_by_rank",
        "final_sampler_state_by_rank",
        "final_ownership_state_by_rank",
    ):
        if uninterrupted.get(field) != resumed.get(field):
            raise ContractValidationError(
                f"Fresh resumed and uninterrupted {field} differ"
            )
    left_optimizer = uninterrupted.get("final_optimizer_state_summary_by_rank")
    right_optimizer = resumed.get("final_optimizer_state_summary_by_rank")
    if (
        not isinstance(left_optimizer, list)
        or not isinstance(right_optimizer, list)
        or len(left_optimizer) != len(right_optimizer)
        or not left_optimizer
    ):
        raise ContractValidationError("Resume optimizer summaries are malformed")
    optimizer_absolute = optimizer_relative = 0.0
    for left_rank, right_rank in zip(left_optimizer, right_optimizer, strict=True):
        if (
            not isinstance(left_rank, Mapping)
            or not isinstance(right_rank, Mapping)
            or left_rank.get("structure_digest")
            != right_rank.get("structure_digest")
        ):
            raise ContractValidationError("Resume optimizer structure differs")
        errors = _comparison_sampled_summary_errors(
            left_rank.get("sampled_tensor_summary"),
            right_rank.get("sampled_tensor_summary"),
            label="resume optimizer",
        )
        optimizer_absolute = max(optimizer_absolute, errors[0])
        optimizer_relative = max(optimizer_relative, errors[1])
    if not (
        optimizer_absolute <= 1.0e-7 or optimizer_relative <= 1.0e-6
    ):
        raise ContractValidationError("Resume optimizer tensor state differs")
    reference_steps = uninterrupted.get("global_step_records")
    current_steps = resumed.get("global_step_records")
    if not isinstance(reference_steps, list) or not isinstance(current_steps, list):
        raise ContractValidationError("Resume comparison lacks step records")
    reference_by_step = {
        int(row["global_step"]): row
        for row in reference_steps
        if isinstance(row, Mapping) and "global_step" in row
    }
    if len(reference_by_step) != len(reference_steps):
        raise ContractValidationError("Uninterrupted resume step identities repeat")
    for current in current_steps:
        if not isinstance(current, Mapping) or "global_step" not in current:
            raise ContractValidationError("Resume step record is malformed")
        expected = reference_by_step.get(int(current["global_step"]))
        if expected is None:
            raise ContractValidationError(
                "Resume step is absent from uninterrupted run"
            )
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
            if expected.get(field) != current.get(field):
                raise ContractValidationError(
                    f"Fresh resume step differs from uninterrupted for {field}"
                )
        if _canonical_compact_sha256(
            expected.get("objective_accounting")
        ) != _canonical_compact_sha256(current.get("objective_accounting")):
            raise ContractValidationError("Fresh resume objective accounting differs")
        if float(expected["total_loss"]) != float(current["total_loss"]):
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


def _recompute_resume_step_prefix_comparison(
    uninterrupted: Mapping[str, Any], save_half: Mapping[str, Any]
) -> Mapping[str, object]:
    """Prove the checkpoint-producing first half matches uninterrupted execution."""

    reference_steps = uninterrupted.get("global_step_records")
    save_steps = save_half.get("global_step_records")
    if not isinstance(reference_steps, list) or not isinstance(save_steps, list):
        raise ContractValidationError("Save-half comparison lacks step records")
    reference_by_step = {
        int(row["global_step"]): row
        for row in reference_steps
        if isinstance(row, Mapping) and "global_step" in row
    }
    if len(reference_by_step) != len(reference_steps) or not save_steps:
        raise ContractValidationError(
            "Uninterrupted/save-half step identities are malformed"
        )
    compared_steps: list[int] = []
    for current in save_steps:
        if not isinstance(current, Mapping) or "global_step" not in current:
            raise ContractValidationError("Save-half step record is malformed")
        step = int(current["global_step"])
        expected = reference_by_step.get(step)
        if expected is None:
            raise ContractValidationError(
                "Save-half step is absent from uninterrupted run"
            )
        for field in (
            "component_id",
            "root_type",
            "draw_digest",
            "global_batch_sample_uids",
            "rank_independent_model_seed",
            "supervision_by_rank",
            "rank_prediction_summary",
            "per_sample_world_state",
            "world_ledger_capacity_and_archive_by_rank",
            "scheduler_state_by_rank",
            "learning_rates_by_rank",
        ):
            if expected.get(field) != current.get(field):
                raise ContractValidationError(
                    f"Save-half step differs from uninterrupted for {field}"
                )
        if _canonical_compact_sha256(
            expected.get("objective_accounting")
        ) != _canonical_compact_sha256(current.get("objective_accounting")):
            raise ContractValidationError(
                "Save-half objective accounting differs from uninterrupted"
            )
        if float(expected["total_loss"]) != float(current["total_loss"]):
            raise ContractValidationError(
                "Save-half total loss differs from uninterrupted"
            )
        compared_steps.append(step)
    expected_prefix = list(range(len(save_steps)))
    if compared_steps != expected_prefix:
        raise ContractValidationError(
            "Save-half steps are not the exact uninterrupted prefix"
        )
    return {
        "status": "pass",
        "comparison": "save_half_step_mask_objective_prefix_vs_uninterrupted_v1",
        "compared_global_steps": compared_steps,
        "supervision_masks_match_exactly": True,
        "prediction_and_world_state_match_exactly": True,
        "objective_accounting_matches_exactly": True,
        "scheduler_and_learning_rates_match_exactly": True,
    }


def _mode_gate_evidence(
    arguments: argparse.Namespace,
    result_payloads: Sequence[Mapping[str, Any]],
    *,
    implementation: Mapping[str, object],
    declared_evidence: Mapping[str, object],
    verification_stack: frozenset[str] = frozenset(),
) -> Mapping[str, object]:
    declared = _validate_mode_gate_evidence_shape(
        declared_evidence, label="M2E run artifacts"
    )
    manifests: list[Mapping[str, object]] = []
    globals_: list[Mapping[str, object]] = []
    reference_arguments: dict[str, argparse.Namespace] = {}
    reference_payloads: dict[str, Mapping[str, Any]] = {}

    def add_reference(path: Path | None, *, role: str, world_size: int) -> None:
        if path is None:
            raise ContractValidationError(f"Mode gate requires explicit {role} manifest")
        manifest_row, global_row, ref_arguments, global_payload = (
            _mode_reference_bundle(
                path,
                role=role,
                implementation=implementation,
                scaling_study_id=arguments.scaling_study_id,
                expected_world_size=world_size,
                verification_stack=verification_stack,
            )
        )
        manifests.append(manifest_row)
        globals_.append(global_row)
        reference_arguments[role] = ref_arguments
        reference_payloads[role] = global_payload

    mode = arguments.mode
    phase = _resume_phase(arguments)
    gate_kind = "none"
    required = False
    checkpoint_binding: Mapping[str, object] | None = None
    if mode == "equivalence":
        gate_kind = "equivalence_reference"
        required = True
        role = "equivalence_w1_reference"
        add_reference(
            getattr(arguments, "equivalence_reference_manifest", None),
            role=role,
            world_size=1,
        )
        reference = reference_arguments[role]
        if (
            reference.mode != "reference"
            or reference.optimizer_steps != 1
            or reference.contract_optimizer_steps != 1
            or reference.per_rank_microbatch_size != 2
            or reference.scaling_semantics != "strong_scaling"
            or reference.resume_phase is not None
        ):
            raise ContractValidationError(
                "Equivalence mode does not reference the exact one-step W1-B2 oracle"
            )
        _require_mode_reference_compatibility(
            arguments,
            reference,
            fields=("root_family", "backend", "precision"),
            label="equivalence",
        )
        if len(result_payloads) != 1:
            raise ContractValidationError(
                "Equivalence result requires exactly one global artifact"
            )
        if (
            result_payloads[0].get("equivalence_oracle_binding")
            != reference_payloads[role].get("equivalence_oracle_binding")
        ):
            raise ContractValidationError(
                "W2 equivalence oracle binding differs from reverified W1 closure"
            )
        recomputed_equivalence = _recompute_equivalence_comparison(
            reference_payloads[role], result_payloads[0]
        )
        if result_payloads[0].get("equivalence") != recomputed_equivalence:
            raise ContractValidationError(
                "Declared equivalence evidence differs from capture recomputation"
            )
    elif mode == "scale":
        gate_kind = "scale_stage_predecessor"
        required = True
        if arguments.world_size in {2, 12}:
            role = "scale_w2_equivalence_predecessor"
            add_reference(
                getattr(arguments, "scale_predecessor_manifest", None),
                role=role,
                world_size=2,
            )
            reference = reference_arguments[role]
            if (
                reference.mode != "equivalence"
                or reference.optimizer_steps != 1
                or reference.contract_optimizer_steps != 1
                or reference.per_rank_microbatch_size != 1
                or reference.scaling_semantics != "strong_scaling"
                or reference.resume_phase is not None
            ):
                raise ContractValidationError(
                    "W2/W12 scale predecessor is not the exact passing W2 equivalence gate"
                )
            _require_mode_reference_compatibility(
                arguments,
                reference,
                fields=("root_family", "backend", "precision"),
                label="W2/W12 scale",
            )
        elif arguments.world_size == 1:
            role = "scale_w1_reference_predecessor"
            add_reference(
                getattr(arguments, "scale_predecessor_manifest", None),
                role=role,
                world_size=1,
            )
            reference = reference_arguments[role]
            if (
                reference.mode != "reference"
                or reference.optimizer_steps != 1
                or reference.contract_optimizer_steps != 1
                or reference.per_rank_microbatch_size != 2
                or reference.scaling_semantics != "strong_scaling"
                or reference.resume_phase is not None
            ):
                raise ContractValidationError(
                    "W1 scale predecessor is not the exact passing W1 reference gate"
                )
            _require_mode_reference_compatibility(
                arguments,
                reference,
                fields=("root_family", "backend", "precision"),
                label="W1 scale",
            )
        else:
            role = "scale_lower_world_reference"
            add_reference(
                getattr(arguments, "scaling_reference_manifest", None),
                role=role,
                world_size=arguments.world_size // 2,
            )
            reference = reference_arguments[role]
            if (
                reference.mode != "scale"
                or reference.resume_phase is not None
                or reference.scaling_semantics != arguments.scaling_semantics
            ):
                raise ContractValidationError(
                    "Scale mode predecessor is not the exact lower-world-size scale run"
                )
            _require_mode_reference_compatibility(
                arguments,
                reference,
                fields=(
                    "root_family",
                    "backend",
                    "precision",
                    "per_rank_microbatch_size",
                    "last_batch_policy",
                    "contract_optimizer_steps",
                ),
                label="scale",
            )
            conditional = getattr(arguments, "conditional_predecessor_manifest", None)
            if arguments.world_size in CONDITIONAL_PREDECESSOR_WORLD_SIZE and (
                conditional is None
                or Path(conditional).resolve()
                != Path(arguments.scaling_reference_manifest).resolve()
            ):
                raise ContractValidationError(
                    "Conditional scale predecessor differs from scaling reference"
                )
    elif mode == "stability":
        gate_kind = "stability_correctness"
        required = True
        for role, path, root_family in (
            (
                "stability_w12_physical_correctness_predecessor",
                getattr(arguments, "stability_physical_predecessor_manifest", None),
                "physical",
            ),
            (
                "stability_w12_trajectory_correctness_predecessor",
                getattr(arguments, "stability_trajectory_predecessor_manifest", None),
                "trajectory",
            ),
        ):
            add_reference(path, role=role, world_size=12)
            reference = reference_arguments[role]
            _validate_stability_predecessor_contract(
                reference, root_family=root_family
            )
            _require_mode_reference_compatibility(
                arguments,
                reference,
                fields=("backend", "precision", "per_rank_microbatch_size"),
                label="stability",
            )
        if manifests[0]["path"] == manifests[1]["path"]:
            raise ContractValidationError(
                "Stability physical and trajectory predecessor paths must be distinct"
            )
    elif mode == "resume":
        if phase == "uninterrupted":
            gate_kind = "resume_uninterrupted"
            required = True
            predecessor_by_world = {
                1: ("resume_w1_reference_predecessor", "reference"),
                2: ("resume_w2_equivalence_predecessor", "equivalence"),
                12: ("resume_w12_physical_correctness_predecessor", "scale"),
            }
            role, expected_mode = predecessor_by_world[arguments.world_size]
            add_reference(
                getattr(
                    arguments,
                    "resume_correctness_predecessor_manifest",
                    None,
                ),
                role=role,
                world_size=arguments.world_size,
            )
            predecessor = reference_arguments[role]
            if expected_mode == "reference":
                valid = (
                    predecessor.mode == "reference"
                    and predecessor.optimizer_steps == 1
                    and predecessor.contract_optimizer_steps == 1
                    and predecessor.per_rank_microbatch_size == 2
                    and predecessor.scaling_semantics == "strong_scaling"
                    and predecessor.resume_phase is None
                )
            elif expected_mode == "equivalence":
                valid = (
                    predecessor.mode == "equivalence"
                    and predecessor.optimizer_steps == 1
                    and predecessor.contract_optimizer_steps == 1
                    and predecessor.per_rank_microbatch_size == 1
                    and predecessor.scaling_semantics == "strong_scaling"
                    and predecessor.resume_phase is None
                )
            else:
                valid = (
                    predecessor.mode == "scale"
                    and predecessor.root_family == "physical"
                    and predecessor.scaling_semantics == "correctness"
                    and predecessor.resume_phase is None
                    and predecessor.per_rank_microbatch_size == 1
                    and predecessor.optimizer_steps
                    == predecessor.contract_optimizer_steps
                    and 3 <= predecessor.optimizer_steps <= 10
                )
            if not valid:
                raise ContractValidationError(
                    "Uninterrupted resume predecessor is not the exact passing correctness gate"
                )
            _require_mode_reference_compatibility(
                arguments,
                predecessor,
                fields=("root_family", "backend", "precision"),
                label="resume correctness",
            )
        elif phase in {"save_half", "load_half"}:
            required = True
            gate_kind = f"resume_{phase}"
            uninterrupted_role = "resume_uninterrupted_reference"
            add_reference(
                getattr(arguments, "resume_uninterrupted_manifest", None),
                role=uninterrupted_role,
                world_size=arguments.world_size,
            )
            uninterrupted = reference_arguments[uninterrupted_role]
            if uninterrupted.mode != "resume" or uninterrupted.resume_phase != "uninterrupted":
                raise ContractValidationError(
                    "Resume phase lacks the exact uninterrupted reference"
                )
            _require_mode_reference_compatibility(
                arguments,
                uninterrupted,
                fields=(
                    "run_id",
                    "root_family",
                    "scaling_semantics",
                    "backend",
                    "precision",
                    "per_rank_microbatch_size",
                    "contract_optimizer_steps",
                ),
                label="resume uninterrupted",
            )
            checkpoint_source = result_payloads[0] if len(result_payloads) == 1 else None
            if phase == "save_half":
                if len(result_payloads) != 1:
                    raise ContractValidationError(
                        "Resume save-half requires exactly one global result"
                    )
                _recompute_resume_step_prefix_comparison(
                    reference_payloads[uninterrupted_role], result_payloads[0]
                )
            if phase == "load_half":
                save_role = "resume_save_half_predecessor"
                add_reference(
                    getattr(arguments, "resume_save_manifest", None),
                    role=save_role,
                    world_size=arguments.world_size,
                )
                save = reference_arguments[save_role]
                if save.mode != "resume" or save.resume_phase != "save_half":
                    raise ContractValidationError(
                        "Resume load lacks the exact save-half predecessor"
                    )
                _require_mode_reference_compatibility(
                    arguments,
                    save,
                    fields=(
                        "run_id",
                        "root_family",
                        "scaling_semantics",
                        "backend",
                        "precision",
                        "per_rank_microbatch_size",
                        "contract_optimizer_steps",
                    ),
                    label="resume save",
                )
                checkpoint_source = reference_payloads[save_role]
                _recompute_resume_step_prefix_comparison(
                    reference_payloads[uninterrupted_role], checkpoint_source
                )
                if len(result_payloads) != 1:
                    raise ContractValidationError(
                        "Resume load requires exactly one global result"
                    )
                recomputed_resume = _recompute_resume_comparison(
                    reference_payloads[uninterrupted_role], result_payloads[0]
                )
                if result_payloads[0].get("initial_sampler_state_by_rank") != (
                    checkpoint_source.get("final_sampler_state_by_rank")
                ):
                    raise ContractValidationError(
                        "Resume load initial sampler state differs from save-half final state"
                    )
                if result_payloads[0].get("resume_equivalence") != recomputed_resume:
                    raise ContractValidationError(
                        "Declared resume equivalence differs from capture recomputation"
                    )
            if not isinstance(checkpoint_source, Mapping):
                raise ContractValidationError(
                    "Resume phase requires exactly one checkpoint-bearing global result"
                )
            checkpoint_binding = _checkpoint_mode_binding(
                declared.get("checkpoint_binding"),
                global_payload=checkpoint_source,
                expected_world_size=arguments.world_size,
                expected_run_id=arguments.run_id,
            )
            if phase == "load_half":
                current_checkpoint = result_payloads[0].get("checkpoint")
                source_checkpoint = checkpoint_source.get("checkpoint")
                for field in (
                    "checkpoint_id",
                    "manifest_relative_path",
                    "manifest_sha256",
                    "manifest_digest",
                ):
                    if (
                        not isinstance(current_checkpoint, Mapping)
                        or not isinstance(source_checkpoint, Mapping)
                        or current_checkpoint.get(field) != source_checkpoint.get(field)
                    ):
                        raise ContractValidationError(
                            "Resume load checkpoint differs from save-half predecessor"
                        )
        else:
            raise ContractValidationError("Resume mode phase is invalid")

    expected = {
        "gate_kind": gate_kind,
        "required": required,
        "artifact_closure_reverified": bool(manifests),
        "reference_manifests": manifests,
        "reference_global_results": globals_,
        "checkpoint_binding": checkpoint_binding,
    }
    _validate_mode_gate_evidence_shape(expected, label="reconstructed mode gate")
    if dict(declared) != expected:
        raise ContractValidationError(
            "Artifact mode-gate evidence differs from independently reconstructed closure"
        )
    return expected


def _measured_scaling_summary(payload: Mapping[str, Any], *, label: str) -> Mapping[str, object]:
    rows = payload.get("global_step_records")
    selection = payload.get("timing_selection_policy")
    if not isinstance(rows, list) or not isinstance(selection, Mapping):
        raise ContractValidationError(f"{label} measured scaling records are absent")
    measured = [row for row in rows if isinstance(row, Mapping) and row.get("timing_interval_role") == "measured_scaling_interval"]
    if selection.get("measured_scaling_step_count") != len(measured):
        raise ContractValidationError(f"{label} measured scaling count differs")
    samples: list[int] = []
    seconds: list[float] = []
    for row in measured:
        sample_count = row.get("realized_global_batch_size")
        elapsed = row.get("primary_synchronized_global_step_seconds")
        rate = row.get("primary_global_samples_per_second")
        if (
            isinstance(sample_count, bool)
            or not isinstance(sample_count, int)
            or sample_count <= 0
            or isinstance(elapsed, bool)
            or not isinstance(elapsed, (int, float))
            or not math.isfinite(float(elapsed))
            or float(elapsed) <= 0.0
            or isinstance(rate, bool)
            or not isinstance(rate, (int, float))
            or not math.isfinite(float(rate))
            or float(rate) <= 0.0
            or not math.isclose(
                float(rate), sample_count / float(elapsed), rel_tol=1.0e-12, abs_tol=1.0e-12
            )
            or row.get("throughput_timing_policy")
            != "max_rank_input_boundary_to_synchronized_optimizer_completion_v1"
        ):
            raise ContractValidationError(f"{label} measured scaling interval is not honest")
        samples.append(sample_count)
        seconds.append(float(elapsed))
    total_samples = sum(samples)
    total_seconds = math.fsum(seconds)
    throughput = total_samples / total_seconds if total_seconds > 0.0 else 0.0
    if not math.isfinite(throughput) or throughput <= 0.0:
        raise ContractValidationError(f"{label} aggregate scaling throughput is invalid")
    return {
        "measured_interval_count": len(measured),
        "realized_sample_count": total_samples,
        "measured_seconds": total_seconds,
        "samples_per_second": throughput,
    }


def _scaling_comparability(
    arguments: argparse.Namespace,
    implementation: Mapping[str, object],
    measured_schedule: Mapping[str, object],
) -> Mapping[str, object]:
    comparison = {
        "git_commit_sha": implementation.get("git_commit_sha"),
        "root_family": arguments.root_family,
        "scaling_semantics": arguments.scaling_semantics,
        "per_rank_microbatch_size": arguments.per_rank_microbatch_size,
        "precision": arguments.precision,
        "backbone_candidate": "A_frozen_default",
        "last_batch_policy": _last_batch_policy(arguments),
        "persistence_stream_policy_id": PERSISTENCE_STREAM_POLICY_ID,
        "objective_reduction_policy_id": OBJECTIVE_REDUCTION_POLICY_ID,
        "optimizer_steps_executed": arguments.optimizer_steps,
        "measured_interval_count": measured_schedule["measured_interval_count"],
        "measured_workload_schedule_sha256": measured_schedule[
            "canonical_json_sha256"
        ],
    }
    if tuple(comparison) != SCALING_COMPARABLE_FIELDS:
        raise ContractValidationError(
            "Scaling comparability field order/identity differs from policy"
        )
    return comparison


def _scaling_evidence(
    arguments: argparse.Namespace,
    result_payloads: Sequence[Mapping[str, Any]],
    *,
    implementation: Mapping[str, object],
    verification_stack: frozenset[str] = frozenset(),
) -> Mapping[str, object]:
    reference_path = getattr(arguments, "scaling_reference_manifest", None)
    requires_comparison = arguments.mode == "scale" and arguments.world_size >= 24
    scaling_payloads = [
        value for value in result_payloads if value.get("artifact_kind") == "global_result"
    ]
    if arguments.mode == "scale" and len(scaling_payloads) != 1:
        raise ContractValidationError("Scale manifest requires exactly one global result")
    current_summary = (
        _measured_scaling_summary(scaling_payloads[0], label="current run")
        if arguments.mode == "scale" and scaling_payloads
        else None
    )
    current_schedule = _measured_workload_schedule_evidence(scaling_payloads)
    if arguments.mode == "scale" and (
        current_summary is None
        or current_summary["measured_interval_count"] < MINIMUM_MEASURED_SCALING_INTERVALS
    ):
        raise ContractValidationError(
            "Scale evidence requires at least two measured intervals after warmup"
        )
    if not requires_comparison:
        if reference_path is not None:
            raise ContractValidationError(
                "This M2E stage must not claim a scaling reference manifest"
            )
        return {
            "comparison_required": False,
            "comparable": False,
            "measurement_policy_id": SCALING_MEASUREMENT_POLICY_ID,
            "minimum_measured_intervals": MINIMUM_MEASURED_SCALING_INTERVALS,
            "current_world_size": arguments.world_size,
            "reference_world_size": None,
            "reference_manifest_path": None,
            "reference_manifest_raw_sha256": None,
            "reference_manifest_raw_sha256_scheme": None,
            "reference_manifest_digest": None,
            "current_measurement": current_summary,
            "reference_measurement": None,
            "current_measured_workload_schedule_sha256": current_schedule[
                "canonical_json_sha256"
            ],
            "reference_measured_workload_schedule_sha256": None,
            "measured_workload_schedule_equal": False,
            "speedup": None,
            "parallel_efficiency": None,
            "comparability": None,
        }
    if reference_path is None:
        raise ContractValidationError(
            "Scale stage requires an explicit lower-world-size reference manifest"
        )
    expected_reference_world = arguments.world_size // 2
    record, reference, reference_arguments, reference_payloads = _verify_manifest_closure(
        reference_path,
        implementation=implementation,
        scaling_study_id=arguments.scaling_study_id,
        expected_world_size=expected_reference_world,
        _verification_stack=verification_stack,
    )
    if (
        arguments.backend != "xccl"
        or arguments.mode != "scale"
        or arguments.scaling_semantics != "scaled_batch"
        or reference_arguments.backend != "xccl"
        or reference_arguments.mode != "scale"
        or reference_arguments.scaling_semantics != "scaled_batch"
    ):
        raise ContractValidationError("Scaling comparison is not an exact XCCL scale workload")
    reference_scaling_payloads = [
        value for value in reference_payloads if value.get("artifact_kind") == "global_result"
    ]
    if len(reference_scaling_payloads) != 1:
        raise ContractValidationError("Scaling reference requires exactly one global result")
    reference_summary = _measured_scaling_summary(
        reference_scaling_payloads[0], label="reference run"
    )
    reference_schedule = _measured_workload_schedule_evidence(
        reference_scaling_payloads
    )
    if (
        current_summary is None
        or current_summary["measured_interval_count"] < MINIMUM_MEASURED_SCALING_INTERVALS
        or reference_summary["measured_interval_count"]
        < MINIMUM_MEASURED_SCALING_INTERVALS
    ):
        raise ContractValidationError(
            "Scaling comparison cannot use one warmup or fewer than two measured intervals"
        )
    if dict(current_schedule) != dict(reference_schedule):
        raise ContractValidationError(
            "Scaling reference measured component/root schedule is not exact"
        )
    current_comparability = _scaling_comparability(
        arguments, implementation, current_schedule
    )
    reference_comparability = _scaling_comparability(
        reference_arguments,
        reference.get("implementation", {}),
        reference_schedule,
    )
    if dict(current_comparability) != dict(reference_comparability):
        raise ContractValidationError("Scaling reference workload is not comparable")
    speedup = current_summary["samples_per_second"] / reference_summary["samples_per_second"]
    efficiency = speedup / (arguments.world_size / expected_reference_world)
    if not math.isfinite(speedup) or not math.isfinite(efficiency) or speedup <= 0.0 or efficiency <= 0.0:
        raise ContractValidationError("Scaling comparison efficiency is not finite and positive")
    return {
        "comparison_required": True,
        "comparable": True,
        "measurement_policy_id": SCALING_MEASUREMENT_POLICY_ID,
        "minimum_measured_intervals": MINIMUM_MEASURED_SCALING_INTERVALS,
        "current_world_size": arguments.world_size,
        "reference_world_size": expected_reference_world,
        "reference_manifest_path": record["path"],
        "reference_manifest_raw_sha256": record["raw_artifact_sha256"],
        "reference_manifest_raw_sha256_scheme": record["raw_artifact_sha256_scheme"],
        "reference_manifest_digest": reference["manifest_digest"],
        "current_measurement": current_summary,
        "reference_measurement": reference_summary,
        "current_measured_workload_schedule_sha256": current_schedule[
            "canonical_json_sha256"
        ],
        "reference_measured_workload_schedule_sha256": reference_schedule[
            "canonical_json_sha256"
        ],
        "measured_workload_schedule_equal": True,
        "speedup": speedup,
        "parallel_efficiency": efficiency,
        "comparability": current_comparability,
    }


def _conditional_scale_gate(
    arguments: argparse.Namespace,
    *,
    implementation: Mapping[str, object],
    scaling_evidence: Mapping[str, object],
    verification_stack: frozenset[str] = frozenset(),
) -> Mapping[str, object]:
    expected_predecessor = CONDITIONAL_PREDECESSOR_WORLD_SIZE.get(arguments.world_size)
    predecessor_path = getattr(arguments, "conditional_predecessor_manifest", None)
    approval_id = _conditional_scale_approval_id(arguments)
    if expected_predecessor is None:
        if approval_id is not None or predecessor_path is not None:
            raise ContractValidationError(
                "Non-conditional M2E stages must not claim scale-continuation approval"
            )
        return {
            "policy_id": CONDITIONAL_SCALE_POLICY_ID,
            "required": False,
            "approved": False,
            "approval_id": None,
            "predecessor_world_size": None,
            "predecessor_manifest_path": None,
            "predecessor_manifest_raw_sha256": None,
            "predecessor_manifest_raw_sha256_scheme": None,
            "predecessor_manifest_digest": None,
            "predecessor_scaling_evidence_sha256": None,
            "predecessor_measured_interval_count": None,
            "predecessor_reference_measured_interval_count": None,
            "predecessor_parallel_efficiency": None,
        }
    if (
        not isinstance(approval_id, str)
        or not _STABLE_ID_RE.fullmatch(approval_id)
        or predecessor_path is None
    ):
        raise ContractValidationError(
            "48/96-XPU continuation requires an explicit approval ID and predecessor manifest"
        )
    record, predecessor, predecessor_arguments, predecessor_payloads = _verify_manifest_closure(
        predecessor_path,
        implementation=implementation,
        scaling_study_id=arguments.scaling_study_id,
        expected_world_size=expected_predecessor,
        _verification_stack=verification_stack,
    )
    stored_evidence = predecessor.get("scaling_evidence")
    if not isinstance(stored_evidence, Mapping):
        raise ContractValidationError("Conditional predecessor scaling evidence is absent")
    reference_identity = stored_evidence.get("reference_manifest_path")
    if not isinstance(reference_identity, str):
        raise ContractValidationError("Conditional predecessor lacks measured lower-W evidence")
    predecessor_arguments.scaling_reference_manifest = ROOT / reference_identity
    recomputed_evidence = _scaling_evidence(
        predecessor_arguments,
        predecessor_payloads,
        implementation=implementation,
        verification_stack=verification_stack,
    )
    if dict(stored_evidence) != dict(recomputed_evidence):
        raise ContractValidationError("Conditional predecessor scaling evidence differs")
    current_reference_digest = scaling_evidence.get("reference_manifest_digest")
    if current_reference_digest != predecessor.get("manifest_digest"):
        raise ContractValidationError(
            "Conditional predecessor and current scaling reference are not identical"
        )
    predecessor_current = recomputed_evidence.get("current_measurement")
    predecessor_reference = recomputed_evidence.get("reference_measurement")
    efficiency = recomputed_evidence.get("parallel_efficiency")
    if (
        recomputed_evidence.get("comparison_required") is not True
        or recomputed_evidence.get("comparable") is not True
        or not isinstance(predecessor_current, Mapping)
        or not isinstance(predecessor_reference, Mapping)
        or predecessor_current.get("measured_interval_count", 0)
        < MINIMUM_MEASURED_SCALING_INTERVALS
        or predecessor_reference.get("measured_interval_count", 0)
        < MINIMUM_MEASURED_SCALING_INTERVALS
        or isinstance(efficiency, bool)
        or not isinstance(efficiency, (int, float))
        or not math.isfinite(float(efficiency))
        or float(efficiency) <= 0.0
    ):
        raise ContractValidationError(
            "Conditional predecessor lacks comparable measured efficiency evidence"
        )
    if expected_predecessor == 48:
        nested_gate = predecessor.get("conditional_scale_gate")
        if not isinstance(nested_gate, Mapping) or not isinstance(
            nested_gate.get("predecessor_manifest_path"), str
        ):
            raise ContractValidationError("48-XPU predecessor lacks its verified 24-XPU gate")
        predecessor_arguments.conditional_predecessor_manifest = (
            ROOT / str(nested_gate["predecessor_manifest_path"])
        )
        predecessor_arguments.conditional_scale_approval_id = nested_gate.get("approval_id")
        recomputed_gate = _conditional_scale_gate(
            predecessor_arguments,
            implementation=implementation,
            scaling_evidence=recomputed_evidence,
            verification_stack=verification_stack,
        )
        if dict(nested_gate) != dict(recomputed_gate):
            raise ContractValidationError("48-XPU predecessor 24-XPU gate binding differs")
    return {
        "policy_id": CONDITIONAL_SCALE_POLICY_ID,
        "required": True,
        "approved": True,
        "approval_id": approval_id,
        "predecessor_world_size": expected_predecessor,
        "predecessor_manifest_path": record["path"],
        "predecessor_manifest_raw_sha256": record["raw_artifact_sha256"],
        "predecessor_manifest_raw_sha256_scheme": record["raw_artifact_sha256_scheme"],
        "predecessor_manifest_digest": predecessor["manifest_digest"],
        "predecessor_scaling_evidence_sha256": _canonical_compact_sha256(
            recomputed_evidence
        ),
        "predecessor_measured_interval_count": predecessor_current[
            "measured_interval_count"
        ],
        "predecessor_reference_measured_interval_count": predecessor_reference[
            "measured_interval_count"
        ],
        "predecessor_parallel_efficiency": efficiency,
    }


def _validate_argument_semantics(arguments: argparse.Namespace) -> None:
    for label, value in (
        ("run ID", arguments.run_id),
        ("scaling study ID", arguments.scaling_study_id),
    ):
        if not isinstance(value, str) or not _RUN_STUDY_ID_RE.fullmatch(value):
            raise ContractValidationError(f"M2E {label} is not a stable identifier")
    if (
        not isinstance(arguments.launcher_policy_id, str)
        or not _STABLE_ID_RE.fullmatch(arguments.launcher_policy_id)
    ):
        raise ContractValidationError("M2E launcher policy ID is not a stable identifier")
    if (
        isinstance(arguments.world_size, bool)
        or not isinstance(arguments.world_size, int)
        or arguments.world_size not in AUTHORIZED_WORLD_SIZES
    ):
        raise ContractValidationError("M2E world size is outside the authorized ladder")
    if arguments.mode not in {
        "reference",
        "equivalence",
        "scale",
        "stability",
        "resume",
    }:
        raise ContractValidationError("M2E validation mode is unsupported")
    if arguments.root_family not in {"physical", "trajectory", "mixed"}:
        raise ContractValidationError("M2E root family is unsupported")
    if arguments.scaling_semantics not in {
        "correctness",
        "strong_scaling",
        "scaled_batch",
        "bounded_stability",
    }:
        raise ContractValidationError("M2E scaling semantics are unsupported")
    if arguments.backend not in {"gloo", "xccl"}:
        raise ContractValidationError("M2E distributed backend is unsupported")
    if arguments.precision not in {
        "fp32",
        "bf16_with_declared_fp32_islands",
    } or (
        arguments.backend == "gloo"
        and arguments.precision != "fp32"
    ):
        raise ContractValidationError("M2E backend/precision pairing is invalid")
    nominal_capacity = _nominal_global_batch_capacity(arguments)
    last_batch_policy = _last_batch_policy(arguments)
    contract_steps = _contract_optimizer_steps(arguments)
    derived_step_maximum = 100 if arguments.mode == "stability" else 10
    for label, value, minimum, maximum in (
        ("nominal global batch capacity", nominal_capacity, 1, 2**31 - 1),
        ("per-rank microbatch size", arguments.per_rank_microbatch_size, 1, 4),
        ("optimizer steps", arguments.optimizer_steps, 1, derived_step_maximum),
        ("contract optimizer steps", contract_steps, 1, derived_step_maximum),
        (
            "optimizer-step maximum",
            arguments.optimizer_steps_maximum,
            derived_step_maximum,
            derived_step_maximum,
        ),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise ContractValidationError(f"M2E {label} is outside its authorized bound")
    if (
        arguments.mode == "scale"
        and (arguments.optimizer_steps < 3 or contract_steps < 3)
    ):
        raise ContractValidationError(
            "Scale validation requires at least three bounded optimizer steps"
        )
    if (
        arguments.mode == "scale"
        and arguments.world_size >= 24
        and arguments.scaling_semantics != "scaled_batch"
    ):
        raise ContractValidationError(
            "W24+ scale validation must use scaled_batch semantics"
        )
    if (
        arguments.mode == "scale"
        and arguments.world_size >= 12
        and arguments.scaling_semantics == "strong_scaling"
    ):
        raise ContractValidationError(
            "Growing-batch W12+ scale cannot claim strong_scaling"
        )
    if arguments.mode != "stability" and (
        arguments.scaling_semantics == "bounded_stability"
    ):
        raise ContractValidationError(
            "Bounded-stability semantics require stability mode"
        )
    if arguments.root_family == "mixed" and (
        arguments.per_rank_microbatch_size != 1
    ):
        raise ContractValidationError("Mixed validation requires B=1 per rank")
    phase = _resume_phase(arguments)
    if arguments.mode == "resume":
        if phase not in {"uninterrupted", "save_half", "load_half"}:
            raise ContractValidationError("Resume manifest requires an exact resume phase")
        if contract_steps < 2 or contract_steps % 2:
            raise ContractValidationError("Resume logical optimizer-step count must be even")
        expected_execution = contract_steps if phase == "uninterrupted" else contract_steps // 2
        if arguments.optimizer_steps != expected_execution:
            raise ContractValidationError(
                "Resume phase executed steps differ from the full logical contract"
            )
    elif phase is not None or arguments.optimizer_steps != contract_steps:
        raise ContractValidationError(
            "Non-resume manifest cannot claim a phase or split logical step contract"
        )
    if arguments.mode in {"reference", "equivalence"}:
        expected_world = 1 if arguments.mode == "reference" else 2
        expected_microbatch = 2 if arguments.mode == "reference" else 1
        if (
            arguments.world_size != expected_world
            or arguments.per_rank_microbatch_size != expected_microbatch
            or arguments.optimizer_steps != 1
            or contract_steps != 1
            or arguments.scaling_semantics != "strong_scaling"
            or arguments.root_family == "mixed"
        ):
            raise ContractValidationError(
                "Reference/equivalence requires exact one-step W1-B2/W2-B1 strong-scaling fixtures"
            )
    if arguments.mode == "stability" and (
        arguments.world_size != 12
        or arguments.root_family != "mixed"
        or arguments.scaling_semantics != "bounded_stability"
        or arguments.per_rank_microbatch_size != 1
        or arguments.optimizer_steps < 3
        or contract_steps < 3
    ):
        raise ContractValidationError(
            "Bounded stability requires the exact W12 mixed B1 contract"
        )
    if arguments.mode == "resume" and (
        arguments.root_family != "physical"
        or arguments.per_rank_microbatch_size != 1
        or arguments.world_size not in {1, 2, 12}
    ):
        raise ContractValidationError(
            "Resume validation requires the authorized W1/W2/W12 physical B1 contract"
        )
    if nominal_capacity != (
        arguments.world_size * arguments.per_rank_microbatch_size
    ):
        raise ContractValidationError(
            "M2E nominal global batch capacity must equal world size times per-rank microbatch"
        )
    if last_batch_policy not in AUTHORIZED_LAST_BATCH_POLICIES:
        raise ContractValidationError("M2E last-batch policy is not authorized")
    command = _normalized_workload_command(arguments.workload_command)
    if not command:
        raise ContractValidationError("M2E workload command is absent")
    _validate_workload_runner_contract(command, arguments=arguments)
    conditional = arguments.world_size in CONDITIONAL_PREDECESSOR_WORLD_SIZE
    approval_id = _conditional_scale_approval_id(arguments)
    predecessor_path = getattr(arguments, "conditional_predecessor_manifest", None)
    if conditional and arguments.mode != "scale":
        raise ContractValidationError("W48/W96 authorization is scale-mode only")
    if conditional and (
        not isinstance(approval_id, str)
        or not _STABLE_ID_RE.fullmatch(approval_id)
        or predecessor_path is None
    ):
        raise ContractValidationError(
            "Conditional scale stage requires explicit approval ID and predecessor"
        )
    if not conditional and (approval_id is not None or predecessor_path is not None):
        raise ContractValidationError(
            "Non-conditional stage must not claim scale approval/predecessor"
        )
    reference_path = getattr(arguments, "scaling_reference_manifest", None)
    if arguments.mode == "scale" and arguments.world_size >= 24:
        if reference_path is None:
            raise ContractValidationError(
                "Scale stage requires an explicit lower-W reference manifest"
            )
    elif reference_path is not None:
        raise ContractValidationError(
            "Only scale stages at W>=24 may bind a scaling reference manifest"
        )
    equivalence_reference = getattr(
        arguments, "equivalence_reference_manifest", None
    )
    scale_predecessor = getattr(arguments, "scale_predecessor_manifest", None)
    stability_physical = getattr(
        arguments, "stability_physical_predecessor_manifest", None
    )
    stability_trajectory = getattr(
        arguments, "stability_trajectory_predecessor_manifest", None
    )
    resume_uninterrupted = getattr(arguments, "resume_uninterrupted_manifest", None)
    resume_save = getattr(arguments, "resume_save_manifest", None)
    resume_correctness = getattr(
        arguments, "resume_correctness_predecessor_manifest", None
    )
    if arguments.mode == "equivalence":
        if equivalence_reference is None:
            raise ContractValidationError(
                "Equivalence requires the exact W1 reference manifest"
            )
    elif equivalence_reference is not None:
        raise ContractValidationError(
            "Equivalence reference manifest is reserved for equivalence mode"
        )
    if arguments.mode == "scale" and arguments.world_size in {1, 2, 12}:
        if scale_predecessor is None:
            raise ContractValidationError(
                "W1/W2/W12 scale requires its exact passing correctness predecessor manifest"
            )
    elif scale_predecessor is not None:
        raise ContractValidationError(
            "Scale predecessor manifest is reserved for W1/W2/W12 scale"
        )
    if arguments.mode == "stability":
        if stability_physical is None or stability_trajectory is None:
            raise ContractValidationError(
                "Stability requires distinct W12 physical and trajectory correctness manifests"
            )
        if Path(stability_physical).resolve() == Path(stability_trajectory).resolve():
            raise ContractValidationError(
                "Stability predecessor manifests must be distinct"
            )
    elif stability_physical is not None or stability_trajectory is not None:
        raise ContractValidationError(
            "Stability predecessor manifests are reserved for stability mode"
        )
    if arguments.mode == "resume":
        if phase == "uninterrupted" and (
            resume_correctness is None
            or resume_uninterrupted is not None
            or resume_save is not None
        ):
            raise ContractValidationError(
                "Uninterrupted resume requires only its exact correctness predecessor manifest"
            )
        if phase == "save_half" and (
            resume_uninterrupted is None
            or resume_save is not None
            or resume_correctness is not None
        ):
            raise ContractValidationError(
                "Resume save-half requires only the uninterrupted manifest"
            )
        if phase == "load_half" and (
            resume_uninterrupted is None
            or resume_save is None
            or resume_correctness is not None
        ):
            raise ContractValidationError(
                "Resume load-half requires uninterrupted and save-half manifests"
            )
    elif (
        resume_uninterrupted is not None
        or resume_save is not None
        or resume_correctness is not None
    ):
        raise ContractValidationError(
            "Resume predecessor manifests are reserved for resume mode"
        )


def _validate_arguments(arguments: argparse.Namespace) -> None:
    _validate_argument_semantics(arguments)
    if not getattr(arguments, "result", None):
        raise ContractValidationError("M2E requires at least one global result artifact")


def _normalized_workload_command(value: object) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ContractValidationError("M2E workload command must be an exact string list")
    command = list(value)
    if command and command[0] == "--":
        command = command[1:]
    if not command or not command[0] or command[0] == "--":
        return []
    return command


def _validate_workload_runner_contract(
    command: Sequence[str], *, arguments: argparse.Namespace
) -> Mapping[str, object]:
    """Bind the stored workload command to the frozen Candidate-A runner flags."""

    normalized = list(command)
    if any(not value or "\x00" in value for value in normalized):
        raise ContractValidationError("M2E workload command contains an invalid token")
    runner_script = "tools/validate_m2e_distributed_training.py"
    try:
        runner_index = normalized.index(runner_script)
    except ValueError as error:
        raise ContractValidationError(
            "M2E workload command does not invoke the frozen distributed runner"
        ) from error
    if normalized.count(runner_script) != 1 or runner_index != 1:
        raise ContractValidationError(
            "M2E workload command must be exactly Python followed by the frozen runner"
        )
    executable_names = {
        PurePosixPath(normalized[0]).name.lower(),
        PureWindowsPath(normalized[0]).name.lower(),
    }
    if not any(
        re.fullmatch(r"python(?:3(?:\.\d+)?)?(?:\.exe)?", name)
        for name in executable_names
    ):
        raise ContractValidationError(
            "M2E workload command Python executable identity is invalid"
        )
    tokens = normalized[runner_index + 1 :]
    value_options = {
        "--run-id",
        "--scaling-study-id",
        "--dataset-root",
        "--reference-root",
        "--output",
        "--topology-output",
        "--rank-output-dir",
        "--checkpoint-root",
        "--equivalence-oracle-output",
        "--equivalence-reference-manifest",
        "--resume-correctness-predecessor-manifest",
        "--resume-uninterrupted-manifest",
        "--resume-save-manifest",
        "--resume-phase",
        "--mode",
        "--root-family",
        "--scaling-semantics",
        "--world-size",
        "--optimizer-steps",
        "--per-rank-microbatch-size",
        "--device",
        "--backend",
        "--precision",
        "--camera-backbone",
        "--siglip2-cache-dir",
        "--conditional-scale-approval-id",
        "--conditional-predecessor-manifest",
        "--scaling-reference-manifest",
        "--scale-predecessor-manifest",
        "--stability-physical-predecessor-manifest",
        "--stability-trajectory-predecessor-manifest",
    }
    boolean_options = {
        "--siglip2-local-files-only",
        "--allow-interface-smoke-fallback",
        "--allow-dirty-test-candidate",
    }
    parsed: dict[str, str] = {}
    booleans: set[str] = set()
    index = 0
    while index < len(tokens):
        name = tokens[index]
        if "=" in name or not name.startswith("--"):
            raise ContractValidationError(
                f"M2E workload contains an unsupported positional/equals token: {name}"
            )
        if name in boolean_options:
            if name in booleans:
                raise ContractValidationError(f"M2E workload {name} is duplicated")
            booleans.add(name)
            index += 1
            continue
        if name not in value_options:
            raise ContractValidationError(f"M2E workload option is unknown: {name}")
        if name in parsed:
            raise ContractValidationError(
                f"M2E workload {name} is duplicated and may override the bound value"
            )
        if index + 1 >= len(tokens) or tokens[index + 1].startswith("--"):
            raise ContractValidationError(f"M2E workload {name} has no value")
        parsed[name] = tokens[index + 1]
        index += 2

    required = {
        "--run-id",
        "--scaling-study-id",
        "--dataset-root",
        "--reference-root",
        "--output",
        "--topology-output",
        "--rank-output-dir",
        "--mode",
        "--root-family",
        "--scaling-semantics",
        "--world-size",
        "--optimizer-steps",
        "--per-rank-microbatch-size",
        "--device",
        "--backend",
        "--precision",
        "--camera-backbone",
        "--siglip2-cache-dir",
    }
    if not required.issubset(parsed):
        missing = sorted(required - set(parsed))
        raise ContractValidationError(
            "M2E workload omits required runner options: " + ", ".join(missing)
        )

    expected = {
        "--run-id": str(arguments.run_id),
        "--scaling-study-id": str(arguments.scaling_study_id),
        "--mode": str(arguments.mode),
        "--root-family": str(arguments.root_family),
        "--scaling-semantics": str(arguments.scaling_semantics),
        "--world-size": str(arguments.world_size),
        "--optimizer-steps": str(_contract_optimizer_steps(arguments)),
        "--per-rank-microbatch-size": str(arguments.per_rank_microbatch_size),
        "--device": "xpu" if arguments.backend == "xccl" else "cpu",
        "--backend": str(arguments.backend),
        "--precision": (
            "bf16"
            if arguments.precision == "bf16_with_declared_fp32_islands"
            else str(arguments.precision)
        ),
        "--camera-backbone": "siglip2",
    }
    if any(parsed.get(name) != expected_value for name, expected_value in expected.items()):
        raise ContractValidationError(
            "M2E workload command differs from the artifact contract/Candidate A"
        )
    if "--siglip2-local-files-only" not in booleans:
        raise ContractValidationError(
            "M2E workload --siglip2-local-files-only is absent or duplicated"
        )
    if booleans & {"--allow-interface-smoke-fallback", "--allow-dirty-test-candidate"}:
        raise ContractValidationError(
            "M2E workload must use the clean local-only pinned SigLIP2 candidate"
        )

    def require_path(flag_name: str, expected_path: Path | None) -> None:
        observed = parsed.get(flag_name)
        if expected_path is None:
            if observed is not None:
                raise ContractValidationError(
                    f"M2E workload {flag_name} is mode-inapplicable"
                )
            return
        if observed is None or Path(observed).resolve() != Path(expected_path).resolve():
            raise ContractValidationError(
                f"M2E workload {flag_name} differs from the bound artifact path"
            )

    results = list(getattr(arguments, "result", []))
    if len(results) != 1:
        raise ContractValidationError("M2E workload requires one bound global result")
    require_path("--output", Path(results[0]))
    require_path("--topology-output", Path(arguments.topology_result))
    rank_pairs = list(getattr(arguments, "rank_result", []))
    rank_parents = {Path(path).resolve().parent for _rank, path in rank_pairs}
    if len(rank_parents) != 1:
        raise ContractValidationError("M2E rank artifacts lack one exact output directory")
    require_path("--rank-output-dir", next(iter(rank_parents)))

    for flag_name, attribute in (
        ("--equivalence-reference-manifest", "equivalence_reference_manifest"),
        (
            "--resume-correctness-predecessor-manifest",
            "resume_correctness_predecessor_manifest",
        ),
        ("--resume-uninterrupted-manifest", "resume_uninterrupted_manifest"),
        ("--resume-save-manifest", "resume_save_manifest"),
        ("--conditional-predecessor-manifest", "conditional_predecessor_manifest"),
        ("--scaling-reference-manifest", "scaling_reference_manifest"),
        ("--scale-predecessor-manifest", "scale_predecessor_manifest"),
        (
            "--stability-physical-predecessor-manifest",
            "stability_physical_predecessor_manifest",
        ),
        (
            "--stability-trajectory-predecessor-manifest",
            "stability_trajectory_predecessor_manifest",
        ),
    ):
        value = getattr(arguments, attribute, None)
        require_path(flag_name, None if value is None else Path(value))

    phase = _resume_phase(arguments)
    if parsed.get("--resume-phase") != phase:
        if parsed.get("--resume-phase") is not None or phase is not None:
            raise ContractValidationError(
                "M2E workload resume phase differs from the artifact contract"
            )
    expected_approval = _conditional_scale_approval_id(arguments)
    if parsed.get("--conditional-scale-approval-id") != expected_approval:
        if parsed.get("--conditional-scale-approval-id") is not None or expected_approval is not None:
            raise ContractValidationError(
                "M2E workload conditional approval differs from the artifact contract"
            )
    oracle_present = "--equivalence-oracle-output" in parsed
    if oracle_present != (arguments.mode in {"reference", "equivalence"}):
        raise ContractValidationError(
            "M2E workload equivalence bundle output is mode-inapplicable or absent"
        )
    checkpoint_present = "--checkpoint-root" in parsed
    if checkpoint_present != (
        arguments.mode == "resume" and phase in {"save_half", "load_half"}
    ):
        raise ContractValidationError(
            "M2E workload checkpoint root is phase-inapplicable or absent"
        )
    return {
        "scheme": RUNNER_INVOCATION_IDENTITY_SCHEME,
        "argv_sha256": _canonical_compact_sha256(tokens),
        "argument_count": len(tokens),
    }


def _last_batch_policy(arguments: argparse.Namespace) -> str:
    return str(
        getattr(
            arguments,
            "last_batch_policy",
            "drop_synchronized_unique_tail_v1",
        )
    )


def _nominal_global_batch_capacity(arguments: argparse.Namespace) -> int:
    value = getattr(arguments, "nominal_global_batch_capacity", None)
    if value is None:
        value = getattr(arguments, "global_batch_size", None)
    return value


def _batch_cardinality_evidence(
    arguments: argparse.Namespace,
    result_payloads: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    """Resolve fixed or artifact-bound uneven global sample cardinality."""

    policy = _last_batch_policy(arguments)
    nominal = _nominal_global_batch_capacity(arguments)
    steps = arguments.optimizer_steps
    if policy in FIXED_LAST_BATCH_POLICIES:
        realized = [nominal] * steps
        source = "derived_world_times_microbatch_v1"
        cardinality_policy = "fixed_world_times_microbatch_v1"
    else:
        records = [
            payload["batch_cardinality"]
            for payload in result_payloads
            if isinstance(payload.get("batch_cardinality"), Mapping)
        ]
        if len(records) != 1:
            raise ContractValidationError(
                "Uneven M2E manifest requires exactly one bound global batch-cardinality record"
            )
        record = records[0]
        expected_fields = {
            "last_batch_policy",
            "nominal_global_batch_capacity",
            "realized_global_batch_sizes",
            "sample_count_semantics",
            "padding_repetition_or_migration_allowed",
        }
        if set(record) != expected_fields:
            raise ContractValidationError(
                "Uneven M2E batch-cardinality record fields are not exact"
            )
        realized_value = record.get("realized_global_batch_sizes")
        if (
            record.get("last_batch_policy") != UNEVEN_LAST_BATCH_POLICY
            or record.get("nominal_global_batch_capacity") != nominal
            or record.get("sample_count_semantics")
            != "globally_unique_sample_uids_after_owner_affine_partition_v1"
            or record.get("padding_repetition_or_migration_allowed") is not False
            or not isinstance(realized_value, list)
            or len(realized_value) != steps
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 1 <= value <= nominal
                for value in realized_value
            )
        ):
            raise ContractValidationError(
                "Uneven M2E batch-cardinality evidence is inconsistent"
            )
        realized = list(realized_value)
        source = "bound_global_result_batch_cardinality_v1"
        cardinality_policy = (
            "exact_denominator_aware_realized_unique_samples_v1"
        )
    return {
        "last_batch_policy": policy,
        "rank_batch_cardinality_policy": cardinality_policy,
        "nominal_global_batch_capacity": nominal,
        "realized_global_batch_min": min(realized) if realized else None,
        "realized_global_batch_max": max(realized) if realized else None,
        "realized_global_batch_sizes": realized,
        "realized_global_batch_size_source": source,
    }


def build_manifest(arguments: argparse.Namespace) -> dict[str, object]:
    _validate_arguments(arguments)
    if len(arguments.rank_result) != arguments.world_size:
        raise ContractValidationError("M2E requires exactly one result artifact per rank")
    if any(
        isinstance(rank, bool) or not isinstance(rank, int)
        for rank, _ in arguments.rank_result
    ):
        raise ContractValidationError("M2E rank result IDs must be exact integers")
    rank_pairs = sorted(arguments.rank_result)
    if [rank for rank, _ in rank_pairs] != list(range(arguments.world_size)):
        raise ContractValidationError("M2E rank result IDs are not contiguous")
    declared_input_paths = [
        _relative_path(arguments.topology_result)[1],
        *(_relative_path(path)[1] for path in arguments.result),
        *(_relative_path(path)[1] for _, path in rank_pairs),
    ]
    if len(declared_input_paths) != len(set(declared_input_paths)):
        raise ContractValidationError("M2E artifact path is duplicated")

    implementation = _git_identity()
    topology_record, topology_payload = _json_artifact_identity(
        arguments.topology_result
    )
    topology = _topology(
        topology_payload,
        world_size=arguments.world_size,
        node_count=arguments.nodes,
        ppn=arguments.processes_per_node,
        backend=arguments.backend,
    )
    runtime = _runtime_identity(
        topology_payload,
        backend=arguments.backend,
        launcher_policy_id=arguments.launcher_policy_id,
    )
    topology_digest = str(topology["topology_digest"])

    artifact_paths: set[str] = set()

    def claim_artifact_path(record: Mapping[str, object]) -> None:
        path = str(record["path"])
        if path in artifact_paths:
            raise ContractValidationError(f"M2E artifact path is duplicated: {path}")
        artifact_paths.add(path)

    claim_artifact_path(topology_record)
    (
        topology_outcome,
        persistence_evidence,
        artifact_mode_gate_evidence,
        artifact_measured_schedule_evidence,
    ) = (
        _validate_result_binding(
        topology_payload,
        label="topology result",
        arguments=arguments,
        implementation=implementation,
        artifact_kind="topology_result",
        topology_digest=topology_digest,
        rank=0,
        expected_runtime=runtime,
        )
    )
    outcomes = [topology_outcome]

    result_records: list[Mapping[str, object]] = []
    result_payloads: list[Mapping[str, object]] = []
    for path in arguments.result:
        record, payload = _json_artifact_identity(path)
        claim_artifact_path(record)
        outcome, _, _, _ = _validate_result_binding(
            payload,
            label=str(record["path"]),
            arguments=arguments,
            implementation=implementation,
            artifact_kind="global_result",
            topology_digest=topology_digest,
            rank=0,
            expected_persistence_evidence=persistence_evidence,
            expected_mode_gate_evidence=artifact_mode_gate_evidence,
            expected_measured_schedule_evidence=(
                artifact_measured_schedule_evidence
            ),
            expected_runtime=runtime,
        )
        outcomes.append(outcome)
        result_records.append(record)
        result_payloads.append(payload)

    rank_records: list[Mapping[str, object]] = []
    rank_payloads: list[Mapping[str, Any]] = []
    for rank, path in rank_pairs:
        record, payload = _json_artifact_identity(path)
        claim_artifact_path(record)
        outcome, _, _, _ = _validate_result_binding(
            payload,
            label=str(record["path"]),
            arguments=arguments,
            implementation=implementation,
            artifact_kind="rank_result",
            topology_digest=topology_digest,
            rank=rank,
            expected_persistence_evidence=persistence_evidence,
            expected_mode_gate_evidence=artifact_mode_gate_evidence,
            expected_measured_schedule_evidence=(
                artifact_measured_schedule_evidence
            ),
            expected_runtime=runtime,
        )
        outcomes.append(outcome)
        rank_record = dict(record)
        rank_record["rank"] = rank
        rank_records.append(rank_record)
        rank_payloads.append(payload)

    _validate_rank_payload_digest_binding(result_payloads, rank_payloads)
    _validate_global_rank_step_reconciliation(
        result_payloads,
        rank_payloads,
        topology_payload=topology_payload,
        world_size=arguments.world_size,
        nominal_global_batch_capacity=arguments.global_batch_size,
        per_rank_microbatch_size=arguments.per_rank_microbatch_size,
        last_batch_policy=_last_batch_policy(arguments),
        root_family=arguments.root_family,
        mode=arguments.mode,
        resume_phase=_resume_phase(arguments),
    )
    (
        equivalence_oracle_binding,
        equivalence_observed_bundle_binding,
        equivalence_full_scan_evidence,
    ) = _capture_equivalence_artifact_closure(
        arguments,
        [topology_payload, *result_payloads, *rank_payloads],
    )

    reconstructed_measured_schedule_evidence = (
        _measured_workload_schedule_evidence(result_payloads)
    )
    _validate_stability_measured_schedule(
        arguments, reconstructed_measured_schedule_evidence
    )
    if dict(artifact_measured_schedule_evidence) != dict(
        reconstructed_measured_schedule_evidence
    ):
        raise ContractValidationError(
            "Artifact measured workload schedule differs from global result records"
        )
    reconstructed_mode_gate_evidence = _mode_gate_evidence(
        arguments,
        result_payloads,
        implementation=implementation,
        declared_evidence=artifact_mode_gate_evidence,
    )
    distributed_checkpoint_closure = _distributed_checkpoint_closure(
        arguments,
        mode_gate=reconstructed_mode_gate_evidence,
        global_payload=result_payloads[0],
        rank_payloads=rank_payloads,
        topology_payload=topology_payload,
        implementation=implementation,
    )

    derived_outcome = "pass" if all(value == "pass" for value in outcomes) else "fail"
    if arguments.outcome != derived_outcome:
        raise ContractValidationError("M2E manifest outcome differs from bound artifacts")

    identities = [_checkout_file_identity(ROOT / path) for path in IDENTITY_PATHS]
    identities.extend(_checkout_file_identity(path) for path in arguments.tool)
    identity_by_path: dict[str, Mapping[str, object]] = {}
    for identity in identities:
        path = str(identity["path"])
        if path in identity_by_path:
            raise ContractValidationError(f"M2E identity path is duplicated: {path}")
        identity_by_path[path] = identity
    identities = [identity_by_path[path] for path in sorted(identity_by_path)]
    frozen_interfaces = _frozen_interface_identities(identity_by_path)

    observed_siglip = (
        SIGLIP2_MODEL_ID,
        SIGLIP2_REVISION,
        SIGLIP2_WEIGHT_SHA256,
        SIGLIP2_WEIGHT_SIZE_BYTES,
    )
    if observed_siglip != EXPECTED_SIGLIP2_IDENTITY:
        raise ContractValidationError("Pinned SigLIP2 identity differs from M2E policy")

    batch_cardinality = _batch_cardinality_evidence(arguments, result_payloads)
    runner_invocation_identity = _validate_workload_runner_contract(
        _normalized_workload_command(arguments.workload_command),
        arguments=arguments,
    )
    scaling_evidence = _scaling_evidence(
        arguments, result_payloads, implementation=implementation
    )
    persistence_record = {
        "policy_id": PERSISTENCE_STREAM_POLICY_ID,
        "key_version": PERSISTENCE_STREAM_KEY_VERSION,
        "key_scheme": PERSISTENCE_STREAM_KEY_SCHEME,
        "key_payload_fields": [
            "policy_id",
            "key_version",
            "key_scheme",
            "dataset_id",
            "product_id",
            "split",
            "native_sequence_uid",
            "training_component_id",
            "observation_profile_id",
        ],
        "native_provenance_payload_fields": [
            "dataset_id",
            "split",
            "native_sequence_uid",
        ],
        "ambiguous_sequence_id_field_forbidden": True,
        "persistence_stream_snapshot_binding_scheme": (
            PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME
        ),
        "runner_evidence": dict(persistence_evidence),
        "runner_evidence_sha256": _canonical_compact_sha256(persistence_evidence),
        "runner_evidence_sha256_scheme": PERSISTENCE_EVIDENCE_DIGEST_SCHEME,
    }
    manifest: dict[str, object] = {
        "format_id": FORMAT_ID,
        "manifest_version": MANIFEST_VERSION,
        "run_id": arguments.run_id,
        "scaling_study_id": arguments.scaling_study_id,
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "outcome": arguments.outcome,
        "manifest_digest_scheme": MANIFEST_DIGEST_SCHEME,
        "manifest_digest": None,
        "implementation": implementation,
        "artifact_producer_identity": {
            "repository_identity": REPOSITORY_IDENTITY,
            "git_commit_sha": implementation["git_commit_sha"],
            "git_dirty": False,
        },
        "runner_invocation_identity": runner_invocation_identity,
        "runtime": runtime,
        "topology": topology,
        "conditional_scale_gate": _conditional_scale_gate(
            arguments,
            implementation=implementation,
            scaling_evidence=scaling_evidence,
        ),
        "scaling_evidence": scaling_evidence,
        "mode_gate_evidence": reconstructed_mode_gate_evidence,
        "mode_gate_evidence_sha256": _canonical_compact_sha256(
            reconstructed_mode_gate_evidence
        ),
        "mode_gate_evidence_sha256_scheme": MODE_GATE_EVIDENCE_DIGEST_SCHEME,
        "measured_workload_schedule_evidence": (
            reconstructed_measured_schedule_evidence
        ),
        "measured_workload_schedule_evidence_sha256": (
            _canonical_compact_sha256(reconstructed_measured_schedule_evidence)
        ),
        "measured_workload_schedule_evidence_sha256_scheme": (
            CANONICAL_JSON_SHA256_SCHEME
        ),
        "equivalence_oracle_binding": equivalence_oracle_binding,
        "equivalence_observed_bundle_binding": (
            equivalence_observed_bundle_binding
        ),
        "equivalence_full_scan_evidence": equivalence_full_scan_evidence,
        "distributed_checkpoint_closure": distributed_checkpoint_closure,
        "persistence_stream": persistence_record,
        "policies": {
            "distributed_config_id": "geoproof-m2e-ddp-xccl-persistence-stream-affine-v0.1.0",
            "objective_reduction_policy": OBJECTIVE_REDUCTION_POLICY_ID,
            "root_family_policy": "all_ranks_same_root_family_and_component_v1",
            "mixture_draw_policy": "m2d_typed_root_mixture_global_step_draw_v1",
            "sequence_ownership_policy": SEQUENCE_OWNERSHIP_POLICY_ID,
            "persistence_stream_policy_id": PERSISTENCE_STREAM_POLICY_ID,
            "persistence_stream_cursor_policy_id": PERSISTENCE_STREAM_CURSOR_POLICY_ID,
            "persistence_stream_checkpoint_policy_id": (
                PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID
            ),
            "persistence_occurrence_reference_scheme": (
                PERSISTENCE_OCCURRENCE_REFERENCE_SCHEME
            ),
            "chronology_policy": "strict_authoritative_sequence_order_v1",
            "sample_uniqueness_policy": "canonical_sample_occurrence_global_unique_v1",
            "last_batch_policy": batch_cardinality["last_batch_policy"],
            "rank_batch_cardinality_policy": batch_cardinality[
                "rank_batch_cardinality_policy"
            ],
            "checkpoint_policy": "immutable_rank_artifacts_then_atomic_global_manifest_v1",
            "same_world_size_resume_only": True,
            "learning_rate_scaling": "none_during_m2e_validation",
        },
        "workload": {
            "mode": arguments.mode,
            "root_family": arguments.root_family,
            "scaling_semantics": arguments.scaling_semantics,
            "nominal_global_batch_capacity": batch_cardinality[
                "nominal_global_batch_capacity"
            ],
            "realized_global_batch_min": batch_cardinality[
                "realized_global_batch_min"
            ],
            "realized_global_batch_max": batch_cardinality[
                "realized_global_batch_max"
            ],
            "realized_global_batch_sizes": batch_cardinality[
                "realized_global_batch_sizes"
            ],
            "realized_global_batch_size_source": batch_cardinality[
                "realized_global_batch_size_source"
            ],
            "per_rank_microbatch_size": arguments.per_rank_microbatch_size,
            "optimizer_steps_planned": _contract_optimizer_steps(arguments),
            "optimizer_steps_executed": arguments.optimizer_steps,
            "optimizer_steps_maximum": arguments.optimizer_steps_maximum,
            "precision": arguments.precision,
            "backbone_candidate": "A_frozen_default",
            "resume_phase": _resume_phase(arguments),
            "command": _normalized_workload_command(arguments.workload_command),
        },
        "identity_files": identities,
        "frozen_interfaces": frozen_interfaces,
        "siglip2_identity": {
            "model_id": SIGLIP2_MODEL_ID,
            "revision": SIGLIP2_REVISION,
            "weight_sha256": SIGLIP2_WEIGHT_SHA256,
            "weight_sha256_scheme": "sha256_raw_model_weight_file_bytes_v1",
            "weight_size_bytes": SIGLIP2_WEIGHT_SIZE_BYTES,
            "frozen": True,
        },
        "topology_result_artifact": topology_record,
        "result_artifacts": result_records,
        "rank_result_artifacts": rank_records,
        "nonclaims": {
            "full_pretraining_campaign": False,
            "foundation_model_accuracy": False,
            "benchmark_results": False,
            "vlm_or_language_integration": False,
            "verifier_work": False,
            "fsdp_default": False,
            "dataset_mutation": False,
        },
    }
    _reject_ambiguous_sequence_id(manifest, label="M2E run manifest")
    manifest["manifest_digest"] = _manifest_digest(manifest)
    verify_manifest_digest(manifest)
    _validate_manifest_json_schema(manifest)
    return manifest


def write_manifest(path: Path, manifest: Mapping[str, object]) -> None:
    """Publish a durable manifest without ever replacing an existing path."""

    verify_manifest_digest(manifest)
    _validate_manifest_json_schema(manifest)
    output, _ = _relative_path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical_line(manifest)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=output.parent, prefix=f".{output.name}.", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, output)
        except FileExistsError as error:
            raise ContractValidationError(
                f"M2E manifest publication refuses to overwrite: {output}"
            ) from error
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--scaling-study-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--topology-result", type=Path, required=True)
    parser.add_argument("--result", type=Path, action="append", required=True)
    parser.add_argument("--rank-result", type=_rank_spec, action="append", required=True)
    parser.add_argument("--tool", type=Path, action="append", default=[])
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--processes-per-node", type=int, required=True)
    parser.add_argument("--backend", choices=("xccl", "gloo"), required=True)
    parser.add_argument(
        "--launcher-policy-id",
        default="mpiexec_pals_one_process_per_xpu_tile_v1",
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
    parser.add_argument(
        "--nominal-global-batch-capacity",
        dest="global_batch_size",
        type=int,
        required=True,
    )
    parser.add_argument("--per-rank-microbatch-size", type=int, required=True)
    parser.add_argument(
        "--last-batch-policy",
        choices=tuple(sorted(AUTHORIZED_LAST_BATCH_POLICIES)),
        default="drop_synchronized_unique_tail_v1",
    )
    parser.add_argument("--optimizer-steps", type=int, required=True)
    parser.add_argument("--contract-optimizer-steps", type=int)
    parser.add_argument("--optimizer-steps-maximum", type=int, required=True)
    parser.add_argument(
        "--precision", choices=("fp32", "bf16_with_declared_fp32_islands"), required=True
    )
    parser.add_argument("--outcome", choices=("pass", "fail"), required=True)
    parser.add_argument(
        "--resume-phase", choices=("uninterrupted", "save_half", "load_half")
    )
    parser.add_argument("--conditional-scale-approval-id")
    parser.add_argument("--conditional-predecessor-manifest", type=Path)
    parser.add_argument("--scaling-reference-manifest", type=Path)
    parser.add_argument("--equivalence-reference-manifest", type=Path)
    parser.add_argument("--scale-predecessor-manifest", type=Path)
    parser.add_argument(
        "--stability-physical-predecessor-manifest", type=Path
    )
    parser.add_argument(
        "--stability-trajectory-predecessor-manifest", type=Path
    )
    parser.add_argument("--resume-uninterrupted-manifest", type=Path)
    parser.add_argument("--resume-save-manifest", type=Path)
    parser.add_argument("--resume-correctness-predecessor-manifest", type=Path)
    parser.add_argument("workload_command", nargs=argparse.REMAINDER)
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    manifest = build_manifest(arguments)
    write_manifest(arguments.output, manifest)
    print(
        json.dumps(
            {
                "manifest_path": _relative_path(arguments.output)[1],
                "manifest_file_sha256": _file_sha256(arguments.output),
                "manifest_file_sha256_scheme": RAW_MANIFEST_SHA256_SCHEME,
                "manifest_digest": manifest["manifest_digest"],
                "manifest_digest_scheme": MANIFEST_DIGEST_SCHEME,
                "git_sha": manifest["implementation"]["git_commit_sha"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
