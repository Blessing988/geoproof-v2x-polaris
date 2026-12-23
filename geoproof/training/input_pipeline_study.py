"""Bounded Milestone 2E input-pipeline study contract.

This module contains policy and validation only.  It deliberately does not
import the distributed training runner and it never constructs a model,
optimizer, cache, or mutable dataset-side artifact.  The executable study is
implemented by ``tools/run_m2e_input_pipeline_study.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

from geoproof.contracts.serialization import canonical_sha256
from geoproof.exceptions import ContractValidationError
from geoproof.task_heads.types import BatchRootType
from geoproof.training.distributed_sampling import DistributedSampleRef
from geoproof.training.distributed_sampling import OWNER_RANK_SCHEME


INPUT_PIPELINE_STUDY_FORMAT = "geoproof-m2e-input-pipeline-study-v0.1"
INPUT_PIPELINE_STUDY_POLICY_ID = (
    "geoproof-m2e-bounded-physical-trajectory-input-study-v1"
)
INPUT_PIPELINE_VARIANT_MATRIX_ID = "geoproof-m2e-loader-matrix-6-v1"
INPUT_PIPELINE_SAMPLE_PLAN_ID = "owner-local-ordered-no-padding-study-plan-v1"
INPUT_PIPELINE_PROCESS_POLICY = "torch-data-loader-explicit-spawn-v1"
INPUT_PIPELINE_RAW_SAFETY_POLICY = "python-audit-deny-raw-tree-mutation-v1"
INPUT_PIPELINE_TIMING_POLICY = "warmup-epoch-excluded-two-measured-epochs-v1"
INPUT_PIPELINE_CONTENT_IDENTITY_SCHEME = (
    "typed_length_framed_recursive_full_tensor_bytes_v1"
)
INPUT_PIPELINE_TRANSFER_INVENTORY_POLICY = (
    "production_h2d_cpu_batch_supervision_query_logical_tensor_bytes_v1"
)
INPUT_PIPELINE_CLOSURE_DEVICE_POLICY = "aurora_xpu_only_cpu_development_nonclosure_v1"
INPUT_PIPELINE_STUDY_WORLD_SIZE = 1
INPUT_PIPELINE_STUDY_RANK = 0
INPUT_PIPELINE_OWNER_SEED = 8_102_026

# One warmup epoch is fully consumed before any measured observation.  A new
# iterator is then created for each measured epoch.  That makes the persistent
# worker contrast real: non-persistent workers respawn while persistent workers
# survive the iterator boundary.
WARMUP_EPOCHS = 1
MEASURED_EPOCHS = 2
BATCHES_PER_EPOCH = 4
MAX_LOCAL_BATCH_SIZE = 4
STALL_THRESHOLD_SECONDS = 0.250

# Two representatives per route prevent selecting a loader policy against one
# fixture.  The physical representatives cover the audited open-family and M1C
# routes; the trajectory representatives cover cooperative and single-side TFD.
PHYSICAL_STUDY_COMPONENT_IDS = (
    "opv2v_multimodal_train",
    "tumtraf_multimodal_train",
)
TRAJECTORY_STUDY_COMPONENT_IDS = (
    "tfd_cooperative_train",
    "tfd_single_vehicle_train",
)

PAGEABLE_SYNCHRONOUS = "pageable_synchronous"
PINNED_STAGED_NONBLOCKING_XPU = "pinned_staged_nonblocking_xpu"


@dataclass(frozen=True, slots=True)
class InputPipelineVariant:
    """One exact point in the bounded loader study matrix."""

    variant_id: str
    worker_count: int
    prefetch_factor: int | None
    persistent_workers: bool
    host_buffer_disposition: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.worker_count, bool)
            or not isinstance(self.worker_count, int)
            or self.worker_count < 0
            or self.worker_count > 4
        ):
            raise ContractValidationError("Study worker count must be in [0, 4]")
        if self.worker_count == 0:
            if self.prefetch_factor is not None or self.persistent_workers:
                raise ContractValidationError(
                    "Synchronous study variant cannot prefetch or persist workers"
                )
        elif self.prefetch_factor not in {2, 4}:
            raise ContractValidationError(
                "Worker study variants use only prefetch factors 2 or 4"
            )
        if self.host_buffer_disposition not in {
            PAGEABLE_SYNCHRONOUS,
            PINNED_STAGED_NONBLOCKING_XPU,
        }:
            raise ContractValidationError("Unknown host-buffer disposition")

    def canonical_payload(self) -> dict[str, object]:
        return {
            "variant_id": self.variant_id,
            "worker_count": self.worker_count,
            "prefetch_factor": self.prefetch_factor,
            "persistent_workers": self.persistent_workers,
            "host_buffer_disposition": self.host_buffer_disposition,
        }


INPUT_PIPELINE_VARIANTS = (
    InputPipelineVariant(
        "w0_sync_pageable",
        0,
        None,
        False,
        PAGEABLE_SYNCHRONOUS,
    ),
    InputPipelineVariant(
        "w2_p2_ephemeral_pageable",
        2,
        2,
        False,
        PAGEABLE_SYNCHRONOUS,
    ),
    InputPipelineVariant(
        "w4_p2_ephemeral_pageable",
        4,
        2,
        False,
        PAGEABLE_SYNCHRONOUS,
    ),
    InputPipelineVariant(
        "w2_p4_ephemeral_pageable",
        2,
        4,
        False,
        PAGEABLE_SYNCHRONOUS,
    ),
    InputPipelineVariant(
        "w2_p2_persistent_pageable",
        2,
        2,
        True,
        PAGEABLE_SYNCHRONOUS,
    ),
    InputPipelineVariant(
        "w2_p2_persistent_pinned_xpu",
        2,
        2,
        True,
        PINNED_STAGED_NONBLOCKING_XPU,
    ),
)


@dataclass(frozen=True, slots=True)
class InputPipelineBatchPlan:
    component_id: str
    root_type: str
    sample_uids: tuple[str, ...]

    def canonical_payload(self) -> dict[str, object]:
        return {
            "component_id": self.component_id,
            "root_type": self.root_type,
            "sample_uids": list(self.sample_uids),
        }


@dataclass(frozen=True, slots=True)
class InputPipelineSamplePlan:
    route: str
    local_batch_size: int
    batches: tuple[InputPipelineBatchPlan, ...]
    canonical_sha256: str

    def canonical_payload(self) -> dict[str, object]:
        return {
            "sample_plan_id": INPUT_PIPELINE_SAMPLE_PLAN_ID,
            "route": self.route,
            "local_batch_size": self.local_batch_size,
            "batches": [batch.canonical_payload() for batch in self.batches],
        }


def route_component_ids(route: str) -> tuple[str, ...]:
    if route == "physical":
        return PHYSICAL_STUDY_COMPONENT_IDS
    if route == "trajectory":
        return TRAJECTORY_STUDY_COMPONENT_IDS
    raise ContractValidationError("Input-pipeline route must be physical or trajectory")


def route_root_type(route: str) -> BatchRootType:
    if route == "physical":
        return BatchRootType.COOPERATIVE_PHYSICAL
    if route == "trajectory":
        return BatchRootType.TRAJECTORY_NATIVE
    raise ContractValidationError("Input-pipeline route must be physical or trajectory")


def required_samples_per_component(local_batch_size: int) -> int:
    """Return the exact owner-local materialization cap for one component."""

    _require_local_batch_size(local_batch_size)
    occurrences = BATCHES_PER_EPOCH // 2
    return occurrences * local_batch_size


def _require_local_batch_size(value: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
        or value > MAX_LOCAL_BATCH_SIZE
    ):
        raise ContractValidationError(
            f"Study local batch size must be in [1, {MAX_LOCAL_BATCH_SIZE}]"
        )
    return value


def build_input_pipeline_sample_plan(
    route: str,
    catalogs: Mapping[str, Sequence[DistributedSampleRef]],
    *,
    local_batch_size: int,
) -> InputPipelineSamplePlan:
    """Freeze one alternating, owner-local sample plan reused by every variant."""

    batch_size = _require_local_batch_size(local_batch_size)
    components = route_component_ids(route)
    expected_root = route_root_type(route)
    if tuple(catalogs) != components:
        raise ContractValidationError(
            "Study catalogs must use the exact route component order"
        )
    required = required_samples_per_component(batch_size)
    selected: dict[str, tuple[DistributedSampleRef, ...]] = {}
    for component_id in components:
        refs = tuple(catalogs[component_id])
        if len(refs) != required:
            raise ContractValidationError(
                "Study component materialization differs from the exact bounded cap"
            )
        if any(
            ref.component_id != component_id or ref.root_type is not expected_root
            for ref in refs
        ):
            raise ContractValidationError("Study catalog route/component identity differs")
        identities = tuple(ref.sample_uid for ref in refs)
        if len(identities) != len(set(identities)):
            raise ContractValidationError("Study sample identities are duplicated")
        selected[component_id] = refs

    positions = {component_id: 0 for component_id in components}
    batches: list[InputPipelineBatchPlan] = []
    for batch_index in range(BATCHES_PER_EPOCH):
        component_id = components[batch_index % len(components)]
        start = positions[component_id]
        stop = start + batch_size
        refs = selected[component_id][start:stop]
        if len(refs) != batch_size:
            raise ContractValidationError("Study sample plan is underfilled")
        positions[component_id] = stop
        batches.append(
            InputPipelineBatchPlan(
                component_id=component_id,
                root_type=expected_root.value,
                sample_uids=tuple(ref.sample_uid for ref in refs),
            )
        )
    if any(positions[item] != required for item in components):
        raise ContractValidationError("Study sample-plan accounting differs")

    payload = {
        "sample_plan_id": INPUT_PIPELINE_SAMPLE_PLAN_ID,
        "route": route,
        "local_batch_size": batch_size,
        "batches": [batch.canonical_payload() for batch in batches],
    }
    return InputPipelineSamplePlan(
        route=route,
        local_batch_size=batch_size,
        batches=tuple(batches),
        canonical_sha256=canonical_sha256(payload),
    )


def require_exact_observed_plan(
    plan: InputPipelineSamplePlan,
    observed: Sequence[Mapping[str, object]],
) -> None:
    """Fail closed on any order, identity, route, or content drift."""

    if len(observed) != len(plan.batches):
        raise ContractValidationError("Observed study epoch has wrong batch count")
    for expected, row in zip(plan.batches, observed, strict=True):
        if (
            row.get("component_id") != expected.component_id
            or row.get("root_type") != expected.root_type
            or row.get("sample_uids") != list(expected.sample_uids)
        ):
            raise ContractValidationError(
                "Observed study sample identity/order/content differs from the plan"
            )


def require_nonnegative_finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractValidationError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ContractValidationError(f"{label} must be finite and nonnegative")
    return result


def study_policy_payload() -> dict[str, object]:
    """Return the complete immutable policy/configuration identity."""

    return {
        "format": INPUT_PIPELINE_STUDY_FORMAT,
        "policy_id": INPUT_PIPELINE_STUDY_POLICY_ID,
        "variant_matrix_id": INPUT_PIPELINE_VARIANT_MATRIX_ID,
        "process_policy": INPUT_PIPELINE_PROCESS_POLICY,
        "raw_safety_policy": INPUT_PIPELINE_RAW_SAFETY_POLICY,
        "timing_policy": INPUT_PIPELINE_TIMING_POLICY,
        "content_identity_scheme": INPUT_PIPELINE_CONTENT_IDENTITY_SCHEME,
        "transfer_inventory_policy": INPUT_PIPELINE_TRANSFER_INVENTORY_POLICY,
        "closure_device_policy": INPUT_PIPELINE_CLOSURE_DEVICE_POLICY,
        "study_world_size": INPUT_PIPELINE_STUDY_WORLD_SIZE,
        "study_rank": INPUT_PIPELINE_STUDY_RANK,
        "owner_seed": INPUT_PIPELINE_OWNER_SEED,
        "owner_rank_scheme": OWNER_RANK_SCHEME,
        "warmup_epochs": WARMUP_EPOCHS,
        "measured_epochs": MEASURED_EPOCHS,
        "batches_per_epoch": BATCHES_PER_EPOCH,
        "maximum_local_batch_size": MAX_LOCAL_BATCH_SIZE,
        "stall_threshold_seconds": STALL_THRESHOLD_SECONDS,
        "route_components": {
            "physical": list(PHYSICAL_STUDY_COMPONENT_IDS),
            "trajectory": list(TRAJECTORY_STUDY_COMPONENT_IDS),
        },
        "variants": [item.canonical_payload() for item in INPUT_PIPELINE_VARIANTS],
        "model_constructed": False,
        "optimizer_constructed": False,
        "pretraining_campaign_started": False,
        "generated_cache_used": False,
    }


INPUT_PIPELINE_STUDY_CONFIG_SHA256 = (
    "19ae602896f9ecfce3bc5ae5d7f6cb63a78e066395c20b620371b2e154d708ca"
)
if canonical_sha256(study_policy_payload()) != INPUT_PIPELINE_STUDY_CONFIG_SHA256:
    raise RuntimeError("Frozen M2E input-pipeline study configuration changed")


__all__ = [
    "BATCHES_PER_EPOCH",
    "INPUT_PIPELINE_PROCESS_POLICY",
    "INPUT_PIPELINE_CONTENT_IDENTITY_SCHEME",
    "INPUT_PIPELINE_TRANSFER_INVENTORY_POLICY",
    "INPUT_PIPELINE_CLOSURE_DEVICE_POLICY",
    "INPUT_PIPELINE_RAW_SAFETY_POLICY",
    "INPUT_PIPELINE_SAMPLE_PLAN_ID",
    "INPUT_PIPELINE_STUDY_CONFIG_SHA256",
    "INPUT_PIPELINE_STUDY_FORMAT",
    "INPUT_PIPELINE_STUDY_RANK",
    "INPUT_PIPELINE_STUDY_WORLD_SIZE",
    "INPUT_PIPELINE_STUDY_POLICY_ID",
    "INPUT_PIPELINE_OWNER_SEED",
    "INPUT_PIPELINE_TIMING_POLICY",
    "INPUT_PIPELINE_VARIANT_MATRIX_ID",
    "INPUT_PIPELINE_VARIANTS",
    "InputPipelineBatchPlan",
    "InputPipelineSamplePlan",
    "InputPipelineVariant",
    "MAX_LOCAL_BATCH_SIZE",
    "MEASURED_EPOCHS",
    "PAGEABLE_SYNCHRONOUS",
    "PHYSICAL_STUDY_COMPONENT_IDS",
    "PINNED_STAGED_NONBLOCKING_XPU",
    "STALL_THRESHOLD_SECONDS",
    "TRAJECTORY_STUDY_COMPONENT_IDS",
    "WARMUP_EPOCHS",
    "build_input_pipeline_sample_plan",
    "require_exact_observed_plan",
    "require_nonnegative_finite",
    "required_samples_per_component",
    "route_component_ids",
    "route_root_type",
    "study_policy_payload",
]
