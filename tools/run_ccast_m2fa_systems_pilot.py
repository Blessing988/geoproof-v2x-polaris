#!/usr/bin/env python3
"""Run a bounded CCAST H100 M2F-A production-systems pilot.

The pilot is an independent CUDA/NCCL lineage.  It executes the frozen
100-step Pilot-A component schedule with a fail-closed execution profile and
one optimizer update per schedule step.  Three separately launched
``torchrun`` processes exercise authenticated restore at steps 40 and 80.
It never loads an Aurora checkpoint and never authorizes full training.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from types import MappingProxyType
from typing import Mapping, Sequence

import torch
from torch.nn.parallel import DistributedDataParallel

try:
    import resource
except ImportError:  # pragma: no cover - CCAST executes on Linux.
    resource = None


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geoproof.contracts.serialization import canonical_json_bytes, file_sha256
from geoproof.exceptions import ContractValidationError
from geoproof.model_input import (
    build_cooperative_batch,
    move_tensors,
    validate_batch,
)
from geoproof.model_input.types import (
    MODEL_INPUT_VERSION_V1_0_2,
    MODEL_INPUT_VERSION_V1_1_0,
)
from geoproof.task_heads.types import BatchRootType
from geoproof.training.camera_eligibility import (
    camera_training_model_input_config,
    camera_training_component_policy,
    load_camera_training_eligibility_policy,
    materialize_camera_training_windows,
)
from geoproof.training.distributed import (
    CanonicalMicrobatchForward,
    DistributedObjectiveModel,
    distributed_gradient_diagnostics,
    objective_ddp_kwargs,
)
from geoproof.training.distributed_runtime import (
    all_gather_canonical_json,
    assert_rank_digest_consensus,
    initialize_distributed_runtime,
    prepare_distributed_runtime,
    sampled_parameter_digest,
    synchronize_device,
)
from geoproof.training.filesystem_rendezvous import filesystem_rank_rendezvous
from geoproof.training.m2fa import (
    M2FA_MODEL_SEED,
    M2FA_PERSISTENCE_OWNER_SEED,
    load_m2fa_profile,
)
from geoproof.training.m2fa_diagnostics import functional_diagnostic_pass
from geoproof.training.optimizer import build_adamw
from geoproof.training.persistence_stream import PersistenceStreamKey
from geoproof.training.production_catalog import (
    DEFAULT_MIXTURE_PATH,
    PRODUCTION_COMPONENT_BINDINGS,
    PreparedProductionCatalog,
    prepare_owned_training_component,
)
from geoproof.training.provenance import capture_rng_state, restore_rng_state, seed_reproducibly
from geoproof.training.schedule import build_scheduler
from geoproof.training.types import OptimizerConfig, ScheduleConfig, TrainingMaskUnit
from geoproof.world_ledger.snapshot import load_world_ledger_snapshot
from geoproof.world_ledger.types import WorldLedgerConfig
from tools.run_ccast_m2fa_calibration import (
    DATASET_GATE_SHA256,
    _load_authenticated_manifest,
    _validate_dataset_gate,
)
from tools.validate_camera_training_distributed import (
    _named_trainable_state,
    _publish_json,
    _snapshot_state,
)
from tools.validate_camera_training_preflight import _build_model, _git_identity, _json_safe
from tools.validate_m2e1_training import (
    _checkpoint_snapshot_bytes,
    _prepare_inputs,
    _rank_local_batch,
)
from tools.validate_m2e_distributed_training import (
    CachedPersistenceState,
    _prepare_prior_state,
    _restore_persistence_cache,
    _sampler_checkpoint_state,
    _update_sequence_cache,
)


FORMAT_ID = "geoproof.ccast_m2fa_systems_pilot.v0.1"
_EXECUTION_PROFILES = MappingProxyType(
    {
        (1, 24, 1): "ccast-cuda-nccl-w1-b1-ga24-systems-pilot-v1",
        (1, 12, 2): "polaris-cuda-nccl-w1-b2-ga12-systems-pilot-v1",
        (1, 6, 4): "polaris-cuda-nccl-w1-b4-ga6-systems-pilot-v1",
        (1, 8, 4): "polaris-cuda-nccl-w1-b4-ga8-systems-pilot-v1",
        (1, 3, 8): "polaris-cuda-nccl-w1-b8-ga3-systems-pilot-v1",
        (1, 4, 6): "polaris-cuda-nccl-w1-b6-ga4-systems-pilot-v1",
        (2, 12, 1): "ccast-cuda-nccl-w2-b1-ga12-systems-pilot-v1",
        (2, 6, 2): "polaris-cuda-nccl-w2-b2-ga6-systems-pilot-v1",
        (2, 4, 4): "polaris-cuda-nccl-w2-b4-ga4-systems-pilot-v1",
        (3, 8, 1): "polaris-cuda-nccl-w3-b1-ga8-systems-pilot-v1",
        (4, 6, 1): "polaris-cuda-nccl-w4-b1-ga6-systems-pilot-v1",
        (4, 3, 2): "polaris-cuda-nccl-w4-b2-ga3-systems-pilot-v1",
        (4, 2, 4): "polaris-cuda-nccl-w4-b4-ga2-systems-pilot-v1",
        (8, 3, 1): "polaris-cuda-nccl-w8-b1-ga3-systems-pilot-v1",
        (8, 2, 2): "polaris-cuda-nccl-w8-b2-ga2-systems-pilot-v1",
        (8, 1, 4): "polaris-cuda-nccl-w8-b4-ga1-systems-pilot-v1",
    }
)
WORLD_SIZE = int(os.environ.get("GEOPROOF_SYSTEMS_PILOT_WORLD_SIZE", "2"))
MICROSTEPS = int(os.environ.get("GEOPROOF_SYSTEMS_PILOT_MICROSTEPS", "12"))
RANK_LOCAL_MICROBATCH_SIZE = int(
    os.environ.get("GEOPROOF_SYSTEMS_PILOT_RANK_LOCAL_MICROBATCH_SIZE", "1")
)
BOUNDED_OWNER_WORLD_SIZE = int(
    os.environ.get("GEOPROOF_BOUNDED_OWNER_WORLD_SIZE", str(WORLD_SIZE))
)
BOUNDED_OWNER_REPLICA_FACTOR = int(
    os.environ.get("GEOPROOF_BOUNDED_OWNER_REPLICA_FACTOR", "1")
)
if (
    BOUNDED_OWNER_WORLD_SIZE <= 0
    or BOUNDED_OWNER_REPLICA_FACTOR <= 0
    or BOUNDED_OWNER_WORLD_SIZE * BOUNDED_OWNER_REPLICA_FACTOR != WORLD_SIZE
):
    raise RuntimeError("Invalid bounded systems-pilot rank-stripe layout")
try:
    POLICY_ID = _EXECUTION_PROFILES[
        (WORLD_SIZE, MICROSTEPS, RANK_LOCAL_MICROBATCH_SIZE)
    ]
except KeyError as error:
    raise RuntimeError("Unsupported CCAST systems-pilot execution profile") from error
CHECKPOINT_FORMAT_ID = "geoproof.ccast_m2fa_systems_rank_checkpoint.v0.2"
MANIFEST_FORMAT_ID = "geoproof.ccast_m2fa_systems_checkpoint_manifest.v0.1"
PHASE_FORMAT_ID = "geoproof.ccast_m2fa_systems_phase.v0.1"
CHECKPOINT_PICKLE_PROTOCOL = 2
CHECKPOINT_BYTES_CHUNK_SIZE = 1 << 30
OPTIMIZER_STEPS = 100
CHECKPOINT_STEPS = tuple(range(5, OPTIMIZER_STEPS + 1, 5))
RESUME_STEPS = (40, 80)
PHASES = MappingProxyType(
    {
        "steps-000-to-040": (0, 40),
        "steps-040-to-080": (40, 80),
        "steps-080-to-100": (80, 100),
    }
)
WORLD_LEDGER_CAPACITY_PROFILES = (
    "fixed-512-v1",
    "deterministic-growth-512-to-1024-v1",
)

_SYSTEMS_INPUT_BINDING_KEYS = frozenset(
    {
        "policy_id",
        "interface_version",
        "world_size",
        "gradient_accumulation_steps",
        "model_call_microbatch_size",
        "m2e1_stage_binding_required",
        "full_training_authorized",
    }
)


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _world_ledger_config(profile_id: str) -> WorldLedgerConfig:
    base = WorldLedgerConfig()
    if profile_id == "fixed-512-v1":
        return base
    if profile_id == "deterministic-growth-512-to-1024-v1":
        return replace(
            base,
            world_slot_capacity_ceiling=1_024,
            capacity_growth_policy=(
                "deterministic_double_to_strict_ceiling_v1"
            ),
        )
    raise ContractValidationError(
        "Systems-pilot world-ledger capacity profile is not approved"
    )


def _world_ledger_capacity_evidence(
    profile_id: str,
    config: WorldLedgerConfig,
) -> Mapping[str, object]:
    return MappingProxyType(
        {
            "profile_id": profile_id,
            "initial_world_slot_capacity": config.world_slot_capacity,
            "strict_world_slot_capacity_ceiling": (
                config.effective_world_slot_capacity_ceiling
            ),
            "growth_policy": config.capacity_growth_policy,
            "strict_overflow_at_ceiling": True,
            "silent_drop_eviction_or_truncation_allowed": False,
        }
    )


def _require_pbs_run_count() -> int:
    raw = os.environ.get("GEOPROOF_PBS_RUN_COUNT")
    if raw is None or not raw.isdecimal():
        raise ContractValidationError(
            "CCAST systems pilot requires an authenticated PBS run count"
        )
    value = int(raw)
    if value <= 0:
        raise ContractValidationError(
            "CCAST systems pilot PBS run count must be positive"
        )
    return value


def _require_runtime(arguments: argparse.Namespace) -> tuple[int, int, int]:
    if not os.environ.get("PBS_JOBID"):
        raise ContractValidationError("CCAST systems pilot requires PBS execution")
    if os.environ.get("NCCL_P2P_DISABLE") != "1":
        raise ContractValidationError("CCAST systems pilot requires NCCL_P2P_DISABLE=1")
    if os.environ.get("NCCL_CUMEM_ENABLE") != "0":
        raise ContractValidationError("CCAST systems pilot requires NCCL_CUMEM_ENABLE=0")
    if os.environ.get("WORLD_SIZE") != str(WORLD_SIZE):
        raise ContractValidationError(
            f"CCAST systems pilot requires exactly {WORLD_SIZE} ranks"
        )
    if os.environ.get("GEOPROOF_LOCAL_WORLD_SIZE") != str(WORLD_SIZE):
        raise ContractValidationError(
            f"CCAST systems pilot requires {WORLD_SIZE} local CUDA ranks"
        )
    if arguments.backend != "nccl" or arguments.device != "cuda":
        raise ContractValidationError("CCAST systems pilot requires NCCL/CUDA")
    if arguments.precision != "bf16" or not arguments.siglip2_local_files_only:
        raise ContractValidationError("CCAST systems pilot requires offline BF16 SigLIP2")
    expected = PHASES.get(arguments.phase)
    if expected is None or expected != (arguments.start_step, arguments.stop_step):
        raise ContractValidationError("CCAST systems-pilot phase boundary differs")
    if arguments.start_step == 0:
        if arguments.resume_mode != "fresh" or arguments.expected_resume_step is not None:
            raise ContractValidationError("Initial systems-pilot phase must be fresh")
    elif (
        arguments.resume_mode != "require-exact"
        or arguments.expected_resume_step != arguments.start_step
        or arguments.start_step not in RESUME_STEPS
    ):
        raise ContractValidationError("Resumed systems-pilot phase is not exact")
    return (*expected, _require_pbs_run_count())


def _phase_schedule(schedule: Sequence[str], start: int, stop: int) -> tuple[str, ...]:
    if len(schedule) != OPTIMIZER_STEPS or not 0 <= start < stop <= len(schedule):
        raise ContractValidationError("Systems-pilot schedule boundary is invalid")
    return tuple(schedule[start:stop])


def _load_systems_schedule(profile: object) -> tuple[tuple[str, ...], str]:
    schedule = tuple(profile.pilot_a.schedule)
    schedule_sha256 = profile.pilot_a.schedule_sha256
    if (
        len(schedule) != OPTIMIZER_STEPS
        or schedule_sha256
        != "3f985a900750bbe1ac8615948a952997f073482b6c76eba7c044a3e7bf01dc68"
    ):
        raise ContractValidationError("Systems-pilot schedule identity differs")
    return schedule, schedule_sha256


def _component_sample_requirements(schedule: Sequence[str]) -> Mapping[str, int]:
    counts = Counter(schedule)
    if len(counts) != 16 or sum(counts.values()) != OPTIMIZER_STEPS:
        raise ContractValidationError("Systems-pilot component coverage differs")
    return MappingProxyType(
        {
            component_id: count * MICROSTEPS * RANK_LOCAL_MICROBATCH_SIZE
            for component_id, count in sorted(counts.items())
        }
    )


def _load_bounded_subset_selection(
    *,
    selected_samples_manifest: Path | None,
    transfer_manifest: Path | None,
    gate: Mapping[str, object],
    required_components: Sequence[str],
) -> tuple[
    Mapping[str, tuple[tuple[object, ...], ...]] | None,
    Mapping[str, object],
]:
    bounded = gate.get("bounded_subset") is True
    if not bounded:
        if selected_samples_manifest is not None or transfer_manifest is not None:
            raise ContractValidationError(
                "Full-release systems pilot cannot accept a subset selection manifest"
            )
        return None, MappingProxyType(
            {
                "bounded_subset": False,
                "full_release_sampler_used": True,
                "owner_local_sample_reuse_allowed": False,
            }
        )
    if gate.get("full_release_sampler_allowed") is not False:
        raise ContractValidationError("Bounded dataset gate permits a full-release sampler")
    if selected_samples_manifest is None or transfer_manifest is None:
        raise ContractValidationError(
            "Bounded systems pilot requires transfer and selected-sample manifests"
        )
    selected_path = selected_samples_manifest.resolve()
    transfer_path = transfer_manifest.resolve()
    try:
        transfer = json.loads(transfer_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ContractValidationError("Dataset transfer manifest is not valid JSON") from error
    selected_sha256 = file_sha256(selected_path)
    expected_count = gate.get("selected_component_sample_count")
    if (
        transfer.get("schema") != "geoproof.polaris_dataset_transfer.v1"
        or transfer.get("status") != "PREPARED"
        or transfer.get("samples_manifest_sha256") != selected_sha256
        or transfer.get("selected_component_sample_count") != expected_count
        or transfer.get("source_code_sha") != gate.get("source_code_sha")
    ):
        raise ContractValidationError("Bounded transfer/selection manifest binding differs")

    by_component: dict[str, list[tuple[object, ...]]] = {}
    line_count = 0
    try:
        with selected_path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    raise ContractValidationError(
                        f"Selected-sample manifest contains an empty line: {line_number}"
                    )
                row = json.loads(line)
                if not isinstance(row, Mapping):
                    raise ContractValidationError("Selected-sample row is not an object")
                component_id = row.get("component_id")
                native_key = row.get("native_key")
                if (
                    not isinstance(component_id, str)
                    or not component_id
                    or row.get("split") != "train"
                    or not isinstance(native_key, list)
                    or not native_key
                    or any(
                        isinstance(value, bool) or not isinstance(value, (str, int))
                        for value in native_key
                    )
                ):
                    raise ContractValidationError("Selected-sample row contract differs")
                by_component.setdefault(component_id, []).append(tuple(native_key))
                line_count += 1
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ContractValidationError("Selected-sample manifest cannot be decoded") from error
    if line_count != expected_count:
        raise ContractValidationError("Selected-sample manifest row count differs")

    declared_counts = {
        str(row["component_id"]): int(row["selected_samples"])
        for row in transfer.get("components", ())
        if isinstance(row, Mapping)
    }
    observed_counts = {key: len(value) for key, value in by_component.items()}
    if observed_counts != declared_counts:
        raise ContractValidationError("Selected-sample component counts differ")
    for component_id, keys in by_component.items():
        if len(keys) != len(set(keys)):
            raise ContractValidationError(
                f"Selected-sample native keys are duplicated: {component_id}"
            )
    required = set(required_components)
    if not required or not required.issubset(by_component):
        raise ContractValidationError("Systems schedule is absent from bounded selection")
    selection = MappingProxyType(
        {component_id: tuple(keys) for component_id, keys in sorted(by_component.items())}
    )
    evidence = MappingProxyType(
        {
            "bounded_subset": True,
            "full_release_sampler_used": False,
            "selection_policy": "exact_verified_selected_samples_native_keys_v1",
            "selected_samples_manifest": selected_path.as_posix(),
            "selected_samples_manifest_sha256": selected_sha256,
            "transfer_manifest": transfer_path.as_posix(),
            "transfer_manifest_sha256": file_sha256(transfer_path),
            "selected_component_sample_count": line_count,
            "selected_component_count": len(by_component),
            "owner_local_sample_reuse_allowed": True,
            "owner_local_sample_reuse_policy": (
                "cycle_unique_owner_catalog_reset_on_nonmonotonic_v1"
            ),
        }
    )
    return selection, evidence


def _systems_input_binding() -> Mapping[str, object]:
    return MappingProxyType(
        {
            "policy_id": POLICY_ID,
            "interface_version": MODEL_INPUT_VERSION_V1_1_0,
            "world_size": WORLD_SIZE,
            "gradient_accumulation_steps": MICROSTEPS,
            "model_call_microbatch_size": RANK_LOCAL_MICROBATCH_SIZE,
            "m2e1_stage_binding_required": False,
            "full_training_authorized": False,
        }
    )


def _require_systems_input_binding(prepared: object) -> Mapping[str, object]:
    preparation = dict(prepared.preparation)
    binding = preparation.get("ccast_systems_input_binding")
    expected = dict(_systems_input_binding())
    if (
        not isinstance(binding, Mapping)
        or set(binding) != _SYSTEMS_INPUT_BINDING_KEYS
        or dict(binding) != expected
        or preparation.get("materialization_purpose")
        != "ccast_m2fa_systems_pilot"
        or preparation.get("training_eligible") is not True
        or preparation.get("ccast_systems_policy_id") != POLICY_ID
        or preparation.get("ccast_world_size") != WORLD_SIZE
        or preparation.get("ccast_gradient_accumulation_steps") != MICROSTEPS
    ):
        raise ContractValidationError(
            "Prepared catalog has no exact CCAST systems input binding"
        )
    return MappingProxyType(dict(binding))


def _build_systems_cooperative_batch(
    prepared: object,
    *,
    dataset_roots: Mapping[object, Path],
    sample_uids: Sequence[str],
) -> object:
    _require_systems_input_binding(prepared)
    if prepared.root_type is not BatchRootType.COOPERATIVE_PHYSICAL:
        raise ContractValidationError(
            "CCAST systems cooperative builder received a non-physical catalog"
        )
    selected = tuple(str(value) for value in sample_uids)
    if not selected or len(selected) != len(set(selected)):
        raise ContractValidationError(
            "CCAST systems physical batch identities are invalid"
        )
    try:
        windows = tuple(prepared.local_rows[uid] for uid in selected)
    except KeyError as error:
        raise ContractValidationError(
            "CCAST systems physical batch requested a foreign row"
        ) from error
    batch = build_cooperative_batch(
        windows,
        dataset_roots=dataset_roots,
        config=camera_training_model_input_config(),
    )
    validate_batch(batch)
    if batch.identity.interface_version != MODEL_INPUT_VERSION_V1_1_0:
        raise ContractValidationError(
            "CCAST systems physical batch is not Model Input 1.1"
        )
    return batch


def _validate_prepared_input_bindings(
    prepared_by_component: Mapping[str, PreparedProductionCatalog],
    schedule: Sequence[str],
) -> None:
    expected_components = set(schedule)
    if set(prepared_by_component) != expected_components:
        raise ContractValidationError(
            "Systems-pilot prepared component surface differs"
        )
    for component_id in sorted(expected_components):
        prepared = prepared_by_component[component_id]
        if prepared.component_id != component_id or not prepared.local_refs:
            raise ContractValidationError(
                "Systems-pilot prepared catalog binding is incomplete"
            )
        if prepared.root_type is BatchRootType.COOPERATIVE_PHYSICAL:
            _require_systems_input_binding(prepared)
        elif prepared.root_type is not BatchRootType.TRAJECTORY_NATIVE:
            raise ContractValidationError(
                "Systems-pilot prepared catalog root type is unsupported"
            )


def _prepare_component(
    component_id: str,
    *,
    dataset_root: Path,
    reference_root: Path,
    rank: int,
    required_samples: int,
    native_keys: Sequence[Sequence[object]] | None = None,
) -> PreparedProductionCatalog:
    binding = next(
        (item for item in PRODUCTION_COMPONENT_BINDINGS if item.component_id == component_id),
        None,
    )
    if binding is None:
        raise ContractValidationError("Systems-pilot component is not registered")
    policy = load_camera_training_eligibility_policy()
    component_policy = camera_training_component_policy(component_id)
    if not component_policy.component_training_eligible:
        raise ContractValidationError("Systems-pilot selected an ineligible component")
    bounded_replica_factor = (
        BOUNDED_OWNER_REPLICA_FACTOR if native_keys is not None else 1
    )
    owner_world_size = (
        BOUNDED_OWNER_WORLD_SIZE if native_keys is not None else WORLD_SIZE
    )
    owner_rank = rank % owner_world_size
    owner_required_samples = required_samples * bounded_replica_factor
    prepared = prepare_owned_training_component(
        component_id,
        dataset_root=dataset_root,
        reference_root=reference_root,
        rank=owner_rank,
        world_size=owner_world_size,
        required_local_samples=owner_required_samples,
        local_batch_size=RANK_LOCAL_MICROBATCH_SIZE,
        owner_seed=M2FA_PERSISTENCE_OWNER_SEED,
        mixture_path=DEFAULT_MIXTURE_PATH,
        allow_uneven_owner_partition=native_keys is not None,
        selection_horizon_local_samples=owner_required_samples,
        native_key_allowlist=native_keys,
        balanced_bounded_owner_partition=native_keys is not None,
        _physical_interface_version=MODEL_INPUT_VERSION_V1_0_2,
    )
    refs = prepared.local_refs
    rows = prepared.local_rows
    preparation = dict(prepared.preparation)
    if binding.root_type is BatchRootType.COOPERATIVE_PHYSICAL:
        source_windows = tuple(rows[reference.sample_uid] for reference in refs)
        materialized = materialize_camera_training_windows(component_id, source_windows)
        if len(materialized.windows) != len(refs):
            raise ContractValidationError("Camera materialization changed row count")
        refs = tuple(
            replace(reference, sample_uid=window.sample_uid)
            for reference, window in zip(refs, materialized.windows, strict=True)
        )
        rows = MappingProxyType(
            {window.sample_uid: window for window in materialized.windows}
        )
        if len(rows) != len(materialized.windows):
            raise ContractValidationError("Camera materialization duplicated identity")
        preparation.update(materialized.evidence_payload())
        preparation["source_sample_identity_interface_version"] = MODEL_INPUT_VERSION_V1_0_2
        preparation["sample_identity_interface_version"] = MODEL_INPUT_VERSION_V1_1_0
    source_objectives = tuple(str(value) for value in preparation.get("enabled_objectives", ()))
    disabled = set(component_policy.disabled_objectives)
    preparation.update(
        {
            "materialization_purpose": "ccast_m2fa_systems_pilot",
            "training_eligible": True,
            "camera_training_eligibility_policy_id": policy.policy_id,
            "camera_training_eligibility_policy_sha256": policy.canonical_json_sha256,
            "camera_training_preprocessing_policy_id": policy.preprocessing_policy_id,
            "camera_training_component_action": component_policy.camera_action,
            "camera_training_component_reason": component_policy.reason,
            "camera_training_required_lidar": component_policy.required_lidar_for_training,
            "camera_training_disabled_objectives": list(component_policy.disabled_objectives),
            "source_mixture_enabled_objectives": list(source_objectives),
            "enabled_objectives": [value for value in source_objectives if value not in disabled],
            "ccast_systems_policy_id": POLICY_ID,
            "ccast_world_size": WORLD_SIZE,
            "ccast_gradient_accumulation_steps": MICROSTEPS,
            "m2fa_persistence_owner_seed": M2FA_PERSISTENCE_OWNER_SEED,
            "ccast_systems_input_binding": dict(_systems_input_binding()),
            "full_training_authorized": False,
            "bounded_catalog_unique_sample_count": len(refs),
            "bounded_catalog_logical_samples_required": required_samples,
            "bounded_owner_world_size": owner_world_size,
            "bounded_owner_rank": owner_rank,
            "bounded_owner_replica_factor": bounded_replica_factor,
            "bounded_owner_replica_lane": rank // owner_world_size,
            "bounded_rank_striping_enabled": bounded_replica_factor > 1,
            "bounded_rank_striping_policy_id": (
                "stress_only_disjoint_sample_rank_stripes_v1"
                if bounded_replica_factor > 1
                else None
            ),
            "global_single_rank_stream_ownership_relaxed": (
                bounded_replica_factor > 1
            ),
            "rank_local_stream_chronology_preserved": True,
            "full_training_rank_striping_allowed": False,
            "bounded_catalog_reuse_required": (
                native_keys is not None
                and len(refs) < owner_required_samples
            ),
        }
    )
    if len(rows) != len(refs) or not refs:
        raise ContractValidationError("Systems-pilot owner catalog is invalid")
    if native_keys is None and len(refs) != required_samples:
        raise ContractValidationError("Systems-pilot owner catalog is underfilled")
    if (
        native_keys is not None
        and len(refs)
        < (
            MICROSTEPS
            * RANK_LOCAL_MICROBATCH_SIZE
            * bounded_replica_factor
        )
    ):
        raise ContractValidationError(
            "Bounded systems-pilot owner catalog cannot supply one optimizer step"
        )
    return PreparedProductionCatalog(
        component_id=prepared.component_id,
        root_type=prepared.root_type,
        local_refs=refs,
        local_rows=rows,
        preparation=MappingProxyType(preparation),
        collision_inventory=prepared.collision_inventory,
    )


def _prepare_catalogs(
    *,
    dataset_root: Path,
    reference_root: Path,
    rank: int,
    schedule: Sequence[str],
    selected_native_keys: Mapping[str, tuple[tuple[object, ...], ...]] | None = None,
) -> Mapping[str, PreparedProductionCatalog]:
    requirements = _component_sample_requirements(schedule)
    return MappingProxyType(
        {
            component_id: _prepare_component(
                component_id,
                dataset_root=dataset_root,
                reference_root=reference_root,
                rank=rank,
                required_samples=required,
                native_keys=(
                    None
                    if selected_native_keys is None
                    else selected_native_keys[component_id]
                ),
            )
            for component_id, required in requirements.items()
        }
    )


def _select_systems_references(
    prepared: PreparedProductionCatalog,
    *,
    cursor: int,
    count: int,
    allow_owner_local_reuse: bool,
    replica_lane: int = 0,
    replica_factor: int = 1,
) -> tuple[tuple[object, ...], int]:
    refs = prepared.local_refs
    if (
        isinstance(replica_lane, bool)
        or not isinstance(replica_lane, int)
        or isinstance(replica_factor, bool)
        or not isinstance(replica_factor, int)
        or replica_factor <= 0
        or not 0 <= replica_lane < replica_factor
    ):
        raise ContractValidationError(
            "Bounded systems-pilot rank stripe is invalid"
        )
    striped_cursor = cursor * replica_factor + replica_lane * count
    if striped_cursor + count <= len(refs):
        return tuple(refs[striped_cursor : striped_cursor + count]), 0
    if not allow_owner_local_reuse:
        raise ContractValidationError("Systems-pilot component catalog exhausted")
    if len(refs) < count:
        raise ContractValidationError(
            "Bounded systems-pilot catalog cannot supply a unique microstep group"
        )
    selected = tuple(
        refs[(striped_cursor + offset) % len(refs)] for offset in range(count)
    )
    if len({reference.sample_uid for reference in selected}) != count:
        raise ContractValidationError(
            "Bounded systems-pilot reuse duplicated a sample within an optimizer step"
        )
    reused = sum(
        striped_cursor + offset >= len(refs) for offset in range(count)
    )
    return selected, reused


def _group_systems_references(
    references: Sequence[object],
) -> tuple[tuple[object, ...], ...]:
    """Form true microbatches without violating per-stream chronology."""

    expected = MICROSTEPS * RANK_LOCAL_MICROBATCH_SIZE
    if len(references) != expected:
        raise ContractValidationError(
            "Systems-pilot optimizer-step sample count differs"
        )
    pending_by_stream: dict[object, list[object]] = {}
    stream_order: dict[object, int] = {}
    for position, reference in enumerate(references):
        stream = reference.persistence_stream_key
        pending_by_stream.setdefault(stream, []).append(reference)
        stream_order.setdefault(stream, position)
    if max(len(queue) for queue in pending_by_stream.values()) > MICROSTEPS:
        raise ContractValidationError(
            "Systems-pilot cannot form a stream-distinct true microbatch"
        )
    groups: list[tuple[object, ...]] = []
    for _ in range(MICROSTEPS):
        active_streams = sorted(
            (stream for stream, queue in pending_by_stream.items() if queue),
            key=lambda stream: (
                -len(pending_by_stream[stream]),
                stream_order[stream],
            ),
        )
        selected_streams = active_streams[:RANK_LOCAL_MICROBATCH_SIZE]
        if len(selected_streams) != RANK_LOCAL_MICROBATCH_SIZE:
            raise ContractValidationError(
                "Systems-pilot cannot form a stream-distinct true microbatch"
            )
        group = tuple(pending_by_stream[stream].pop(0) for stream in selected_streams)
        groups.append(group)
    if len(groups) != MICROSTEPS:
        raise ContractValidationError(
            "Systems-pilot true-microbatch group count differs"
        )
    for group in groups:
        if len({item.persistence_stream_key for item in group}) != len(group):
            raise ContractValidationError(
                "Systems-pilot true microbatch duplicates a persistence stream"
            )
    return tuple(groups)


def _cpu_clone(value: object) -> object:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, Mapping):
        return {key: _cpu_clone(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_clone(item) for item in value)
    if isinstance(value, list):
        return [_cpu_clone(item) for item in value]
    return value


def _atomic_torch_save(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ContractValidationError("Systems-pilot checkpoint shard is immutable")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        # Keep protocol 2 for compatibility with PyTorch's restricted
        # ``weights_only`` loader.  Oversized byte payloads are chunked before
        # they reach this boundary.
        torch.save(
            dict(payload),
            temporary,
            pickle_protocol=CHECKPOINT_PICKLE_PROTOCOL,
        )
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _chunk_checkpoint_bytes(
    value: bytes,
    *,
    chunk_size: int = CHECKPOINT_BYTES_CHUNK_SIZE,
) -> tuple[bytes, ...]:
    if not isinstance(value, bytes):
        raise ContractValidationError("Checkpoint byte payload is malformed")
    if chunk_size <= 0 or chunk_size >= 1 << 32:
        raise ContractValidationError("Checkpoint byte chunk size is unsafe")
    if not value:
        return (b"",)
    return tuple(
        value[offset : offset + chunk_size]
        for offset in range(0, len(value), chunk_size)
    )


def _restore_checkpoint_bytes(
    chunks: object,
    *,
    expected_size_bytes: object,
    expected_sha256: object,
) -> bytes:
    if (
        not isinstance(chunks, (list, tuple))
        or not chunks
        or not isinstance(expected_size_bytes, int)
        or expected_size_bytes < 0
        or not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64
    ):
        raise ContractValidationError("Checkpoint byte-chunk contract is malformed")
    digest = hashlib.sha256()
    total = 0
    parts: list[bytes] = []
    for chunk in chunks:
        if not isinstance(chunk, bytes) or len(chunk) > CHECKPOINT_BYTES_CHUNK_SIZE:
            raise ContractValidationError("Checkpoint byte chunk is malformed")
        digest.update(chunk)
        total += len(chunk)
        parts.append(chunk)
    if total != expected_size_bytes or digest.hexdigest() != expected_sha256:
        raise ContractValidationError("Checkpoint byte chunks failed authentication")
    return b"".join(parts)


def _checkpoint_paths(checkpoint_root: Path, step: int, rank: int) -> tuple[Path, Path]:
    directory = checkpoint_root / f"step-{step:06d}"
    return directory / f"rank-{rank:05d}.pt", checkpoint_root / f"step-{step:06d}.manifest.json"


def _state_digest(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> tuple[str, str]:
    model_digest = str(
        _snapshot_state(_named_trainable_state(model, gradients=False))["evidence"]["aggregate_sha256"]
    )
    optimizer_digest = str(
        _snapshot_state(optimizer.state_dict())["evidence"]["aggregate_sha256"]
    )
    return model_digest, optimizer_digest


def _prefix_occurrences(schedule: Sequence[str], completed: int) -> Mapping[str, int]:
    counts = Counter(schedule[:completed])
    return MappingProxyType({key: int(counts.get(key, 0)) for key in sorted(set(schedule))})


def _save_checkpoint(
    *,
    checkpoint_root: Path,
    publication_journal: Path,
    completed_step: int,
    rank: int,
    device: torch.device,
    git: Mapping[str, object],
    schedule: Sequence[str],
    schedule_sha256: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: object,
    state_cache: Mapping[PersistenceStreamKey, CachedPersistenceState],
    component_cursors: Mapping[str, int],
    telemetry_path: Path,
    world_ledger_capacity: Mapping[str, object],
) -> Mapping[str, object]:
    started = time.perf_counter()
    model_digest, optimizer_digest = _state_digest(model, optimizer)
    assert_rank_digest_consensus(model_digest, label=f"systems_model_{completed_step}", device=device)
    assert_rank_digest_consensus(optimizer_digest, label=f"systems_optimizer_{completed_step}", device=device)
    sampler_state = _sampler_checkpoint_state(
        next_global_step=completed_step,
        component_occurrences=_prefix_occurrences(schedule, completed_step),
        mixture_state={
            "policy_id": POLICY_ID,
            "schedule_sha256": schedule_sha256,
            "completed_optimizer_steps": completed_step,
            "component_cursors": dict(component_cursors),
            "microsteps_per_optimizer_step": MICROSTEPS,
            "rank_local_microbatch_size": RANK_LOCAL_MICROBATCH_SIZE,
        },
        state_cache=state_cache,
    )
    world_snapshot = _checkpoint_snapshot_bytes(
        state_cache,
        ledger_config=model.world_ledger.config,
        device=device,
    )
    world_snapshot_size_bytes = len(world_snapshot)
    world_snapshot_sha256 = hashlib.sha256(world_snapshot).hexdigest()
    world_snapshot_chunks = _chunk_checkpoint_bytes(world_snapshot)
    del world_snapshot
    shard_path, manifest_path = _checkpoint_paths(checkpoint_root, completed_step, rank)
    payload = {
        "format_id": CHECKPOINT_FORMAT_ID,
        "policy_id": POLICY_ID,
        "git_commit": git["commit_sha"],
        "pbs_job_id": os.environ["PBS_JOBID"],
        "pbs_run_count": _require_pbs_run_count(),
        "rank": rank,
        "world_size": WORLD_SIZE,
        "completed_optimizer_steps": completed_step,
        "schedule_sha256": schedule_sha256,
        "microsteps_per_optimizer_step": MICROSTEPS,
        "rank_local_microbatch_size": RANK_LOCAL_MICROBATCH_SIZE,
        "component_cursors": dict(component_cursors),
        "model_state": _cpu_clone(model.state_dict()),
        "optimizer_state": _cpu_clone(optimizer.state_dict()),
        "scheduler_state": _cpu_clone(scheduler.state_dict()),
        "rng_state": capture_rng_state(),
        "sampler_state": dict(sampler_state),
        "world_ledger_snapshot_chunks": world_snapshot_chunks,
        "world_ledger_snapshot_size_bytes": world_snapshot_size_bytes,
        "world_ledger_snapshot_sha256": world_snapshot_sha256,
        "world_ledger_capacity": dict(world_ledger_capacity),
        "model_state_sha256": model_digest,
        "optimizer_state_sha256": optimizer_digest,
        "telemetry_sha256": file_sha256(telemetry_path),
        "raw_dataset_mutation": False,
        "aurora_checkpoint_loaded": False,
        "full_training_authorized": False,
    }
    _atomic_torch_save(shard_path, payload)
    descriptor = {
        "rank": rank,
        "relative_path": shard_path.relative_to(checkpoint_root).as_posix(),
        "sha256": file_sha256(shard_path),
        "size_bytes": shard_path.stat().st_size,
        "model_state_sha256": model_digest,
        "optimizer_state_sha256": optimizer_digest,
        "telemetry_sha256": payload["telemetry_sha256"],
    }
    descriptors = all_gather_canonical_json(descriptor, device=device)
    if [int(row["rank"]) for row in descriptors] != list(range(WORLD_SIZE)):
        raise ContractValidationError("Systems checkpoint shard gather is incomplete")
    if rank == 0:
        _publish_json(
            manifest_path,
            {
                "format_id": MANIFEST_FORMAT_ID,
                "policy_id": POLICY_ID,
                "git_commit": git["commit_sha"],
                "pbs_job_id": os.environ["PBS_JOBID"],
                "pbs_run_count": _require_pbs_run_count(),
                "world_size": WORLD_SIZE,
                "completed_optimizer_steps": completed_step,
                "schedule_sha256": schedule_sha256,
                "microsteps_per_optimizer_step": MICROSTEPS,
                "rank_local_microbatch_size": RANK_LOCAL_MICROBATCH_SIZE,
                "nominal_global_batch_capacity": (
                    WORLD_SIZE * MICROSTEPS * RANK_LOCAL_MICROBATCH_SIZE
                ),
                "world_ledger_capacity": dict(world_ledger_capacity),
                "rank_shards": list(descriptors),
                "publication_order": "rank_shards_then_global_manifest_last",
                "raw_dataset_mutation": False,
                "aurora_checkpoint_loaded": False,
                "full_training_authorized": False,
            },
        )
    torch.distributed.barrier()
    manifest = _load_authenticated_manifest(manifest_path)
    manifest_sha = file_sha256(manifest_path)
    assert_rank_digest_consensus(manifest_sha, label=f"systems_manifest_{completed_step}", device=device)
    record = {
        "completed_optimizer_steps": completed_step,
        "manifest_path": manifest_path.as_posix(),
        "manifest_sha256": manifest_sha,
        "manifest_payload_sha256": manifest["payload_sha256"],
        "rank_shard": descriptor,
        "save_seconds": time.perf_counter() - started,
    }
    if rank == 0:
        with publication_journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    return record


def _restore_checkpoint(
    *,
    checkpoint_root: Path,
    expected_step: int,
    rank: int,
    git: Mapping[str, object],
    schedule_sha256: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: object,
    device: torch.device,
    source_job_id: str | None = None,
    source_pbs_run_count: int | None = None,
    source_git_commit: str | None = None,
    source_policy_id: str | None = None,
    source_microsteps_per_optimizer_step: int | None = None,
    expected_source_manifest_sha256: str | None = None,
) -> tuple[dict[PersistenceStreamKey, CachedPersistenceState], Mapping[str, int], Mapping[str, object]]:
    started = time.perf_counter()
    shard_path, manifest_path = _checkpoint_paths(checkpoint_root, expected_step, rank)
    manifest_sha256 = file_sha256(manifest_path)
    if (
        expected_source_manifest_sha256 is not None
        and manifest_sha256 != expected_source_manifest_sha256
    ):
        raise ContractValidationError("Systems checkpoint source manifest identity differs")
    expected_job_id = source_job_id or os.environ["PBS_JOBID"]
    expected_pbs_run_count = source_pbs_run_count or _require_pbs_run_count()
    expected_git_commit = source_git_commit or str(git["commit_sha"])
    expected_policy_id = source_policy_id or POLICY_ID
    expected_source_microsteps = (
        source_microsteps_per_optimizer_step
        if source_microsteps_per_optimizer_step is not None
        else MICROSTEPS
    )
    manifest = _load_authenticated_manifest(manifest_path)
    shards = manifest.get("rank_shards")
    if (
        manifest.get("format_id") != MANIFEST_FORMAT_ID
        or manifest.get("policy_id") != expected_policy_id
        or manifest.get("git_commit") != expected_git_commit
        or manifest.get("pbs_job_id") != expected_job_id
        or manifest.get("pbs_run_count") != expected_pbs_run_count
        or manifest.get("world_size") != WORLD_SIZE
        or manifest.get("completed_optimizer_steps") != expected_step
        or manifest.get("schedule_sha256") != schedule_sha256
        or manifest.get("microsteps_per_optimizer_step")
        != expected_source_microsteps
        or not isinstance(shards, list)
        or [row.get("rank") for row in shards if isinstance(row, Mapping)] != list(range(WORLD_SIZE))
        or manifest.get("raw_dataset_mutation") is not False
        or manifest.get("aurora_checkpoint_loaded") is not False
        or manifest.get("full_training_authorized") is not False
    ):
        raise ContractValidationError("Systems checkpoint manifest contract differs")
    descriptor = shards[rank]
    if shard_path != checkpoint_root / str(descriptor["relative_path"]):
        raise ContractValidationError("Systems checkpoint shard path differs")
    if file_sha256(shard_path) != descriptor.get("sha256") or shard_path.stat().st_size != descriptor.get("size_bytes"):
        raise ContractValidationError("Systems checkpoint shard identity differs")
    payload = torch.load(shard_path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, Mapping)
        or payload.get("format_id") != CHECKPOINT_FORMAT_ID
        or payload.get("policy_id") != expected_policy_id
        or payload.get("git_commit") != expected_git_commit
        or payload.get("pbs_job_id") != expected_job_id
        or payload.get("pbs_run_count") != expected_pbs_run_count
        or payload.get("rank") != rank
        or payload.get("world_size") != WORLD_SIZE
        or payload.get("completed_optimizer_steps") != expected_step
        or payload.get("schedule_sha256") != schedule_sha256
        or payload.get("microsteps_per_optimizer_step")
        != expected_source_microsteps
        or payload.get("raw_dataset_mutation") is not False
        or payload.get("aurora_checkpoint_loaded") is not False
        or payload.get("full_training_authorized") is not False
    ):
        raise ContractValidationError("Systems checkpoint shard contract differs")
    model.load_state_dict(payload["model_state"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state"])
    scheduler.load_state_dict(payload["scheduler_state"])
    restore_rng_state(payload["rng_state"])
    if scheduler.completed_steps != expected_step:
        raise ContractValidationError("Restored scheduler step differs")
    model_digest, optimizer_digest = _state_digest(model, optimizer)
    if model_digest != payload.get("model_state_sha256") or optimizer_digest != payload.get("optimizer_state_sha256"):
        raise ContractValidationError("Restored model or optimizer identity differs")
    world_snapshot = _restore_checkpoint_bytes(
        payload.get("world_ledger_snapshot_chunks"),
        expected_size_bytes=payload.get("world_ledger_snapshot_size_bytes"),
        expected_sha256=payload.get("world_ledger_snapshot_sha256"),
    )
    sampler_state = payload.get("sampler_state")
    cursors = payload.get("component_cursors")
    if not isinstance(sampler_state, Mapping) or not isinstance(cursors, Mapping):
        raise ContractValidationError("Restored sampler/world state is malformed")
    batch = load_world_ledger_snapshot(world_snapshot, model.world_ledger.config, device=device)
    state_cache = _restore_persistence_cache(batch, sampler_state)
    restored_cursors = {str(key): int(value) for key, value in cursors.items()}
    return state_cache, restored_cursors, {
        "restored_completed_optimizer_steps": expected_step,
        "manifest_sha256": manifest_sha256,
        "rank_shard_sha256": descriptor["sha256"],
        "restored_model_state_sha256": model_digest,
        "restored_optimizer_state_sha256": optimizer_digest,
        "source_job_id": expected_job_id,
        "source_pbs_run_count": expected_pbs_run_count,
        "source_git_commit": expected_git_commit,
        "source_policy_id": expected_policy_id,
        "source_microsteps_per_optimizer_step": expected_source_microsteps,
        "cross_job_recovery": expected_job_id != os.environ["PBS_JOBID"],
        "restore_seconds": time.perf_counter() - started,
    }


def _plain_json_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {
            str(key): _plain_json_value(item)
            for key, item in value.items()
        }
    if isinstance(value, tuple):
        return [_plain_json_value(item) for item in value]
    if isinstance(value, list):
        return [_plain_json_value(item) for item in value]
    return value


def _append_jsonl(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                _plain_json_value(payload),
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())


def _append_observation_jsonl(
    path: Path, payload: Mapping[str, object]
) -> None:
    """Flush lightweight rank-local timing without a filesystem-wide fsync."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                _plain_json_value(payload),
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        )
        stream.flush()


def _host_peak_rss_bytes() -> int:
    if resource is None:
        return 0
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value * 1024


def _pilot_step_seed(step_index: int, microstep: int, sample_uids: Sequence[str]) -> int:
    if not sample_uids:
        raise ContractValidationError("Systems-pilot microstep has no samples")
    payload = {
        "policy_id": "geoproof.ccast_m2fa_systems_rank_independent_seed.v1",
        "step_index": step_index,
        "microstep": microstep,
        "global_sample_uids": sorted(sample_uids),
    }
    return int.from_bytes(hashlib.sha256(canonical_json_bytes(payload)).digest()[:8], "big") & ((1 << 63) - 1)


def run(arguments: argparse.Namespace) -> Mapping[str, object] | None:
    start_step, stop_step, pbs_run_count = _require_runtime(arguments)
    git = _git_identity()
    gate = _validate_dataset_gate(arguments.dataset_gate_receipt)
    profile = load_m2fa_profile()
    schedule, schedule_sha256 = _load_systems_schedule(profile)
    _phase_schedule(schedule, start_step, stop_step)
    source_fields = (
        arguments.resume_source_checkpoint_root,
        arguments.resume_source_job_id,
        arguments.resume_source_pbs_run_count,
        arguments.resume_source_git_commit,
        arguments.resume_source_policy_id,
        arguments.expected_source_manifest_sha256,
    )
    external_checkpoint_recovery = any(value is not None for value in source_fields)
    if external_checkpoint_recovery and not all(value is not None for value in source_fields):
        raise ContractValidationError(
            "External systems recovery requires the complete authenticated source lineage"
        )
    if external_checkpoint_recovery and start_step == 0:
        raise ContractValidationError(
            "External systems recovery requires a nonzero checkpoint step"
        )
    if external_checkpoint_recovery and (
        int(arguments.resume_source_pbs_run_count) <= 0
        or len(str(arguments.resume_source_git_commit)) != 40
        or len(str(arguments.expected_source_manifest_sha256)) != 64
        or not arguments.resume_source_checkpoint_root.is_dir()
    ):
        raise ContractValidationError(
            "External systems recovery source identity is malformed"
        )
    if (
        arguments.resume_source_microsteps_per_optimizer_step is not None
        and (
            not external_checkpoint_recovery
            or arguments.resume_source_microsteps_per_optimizer_step <= 0
        )
    ):
        raise ContractValidationError(
            "External systems recovery source microstep count is malformed"
        )
    if arguments.resume_repack_local_microbatches and (
        not external_checkpoint_recovery
        or RANK_LOCAL_MICROBATCH_SIZE <= 1
        or arguments.resume_source_microsteps_per_optimizer_step == MICROSTEPS
    ):
        raise ContractValidationError(
            "Systems microbatch repack requires a changed external batch geometry"
        )
    if (
        external_checkpoint_recovery
        and arguments.resume_source_microsteps_per_optimizer_step is not None
        and arguments.resume_source_microsteps_per_optimizer_step != MICROSTEPS
        and not arguments.resume_repack_local_microbatches
    ):
        raise ContractValidationError(
            "Changed recovery microsteps require an explicit local-microbatch repack"
        )
    selected_native_keys, dataset_selection = _load_bounded_subset_selection(
        selected_samples_manifest=arguments.selected_samples_manifest,
        transfer_manifest=arguments.transfer_manifest,
        gate=gate,
        required_components=tuple(sorted(set(schedule))),
    )
    ledger_config = _world_ledger_config(
        arguments.world_ledger_capacity_profile
    )
    world_ledger_capacity = _world_ledger_capacity_evidence(
        arguments.world_ledger_capacity_profile,
        ledger_config,
    )
    output_root = arguments.output_root.resolve()
    checkpoint_root = arguments.checkpoint_root.resolve()
    for selected, label in ((output_root, "output"), (checkpoint_root, "checkpoint")):
        try:
            selected.relative_to(ROOT.resolve())
        except ValueError as error:
            raise ContractValidationError(f"Systems-pilot {label} root escapes repository") from error
    output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root.mkdir(parents=True, exist_ok=True)

    topology, device = prepare_distributed_runtime(
        backend="nccl", device_type="cuda", expected_world_size=WORLD_SIZE
    )
    rank = topology.rank
    bounded_owner_replica_lane = rank // BOUNDED_OWNER_WORLD_SIZE
    phase_root = output_root / "phases" / arguments.phase
    phase_root.mkdir(parents=True, exist_ok=True)
    telemetry_path = output_root / f"rank-{rank:05d}-telemetry.jsonl"
    microstep_telemetry_path = (
        output_root / f"rank-{rank:05d}-microsteps.jsonl"
    )
    publication_journal = output_root / "checkpoint-publications.jsonl"
    bootstrap_started = time.perf_counter()
    local_error: BaseException | None = None
    prepared_by_component: Mapping[str, PreparedProductionCatalog] = {}
    model = None
    optimizer = None
    scheduler = None
    camera_identity = None
    construction = None
    state_cache: dict[PersistenceStreamKey, CachedPersistenceState] = {}
    component_cursors = {component_id: 0 for component_id in sorted(set(schedule))}
    restore_evidence: Mapping[str, object] | None = None
    try:
        prepared_by_component = _prepare_catalogs(
            dataset_root=arguments.dataset_root.resolve(),
            reference_root=arguments.reference_root.resolve(),
            rank=rank,
            schedule=schedule,
            selected_native_keys=selected_native_keys,
        )
        _validate_prepared_input_bindings(prepared_by_component, schedule)
        seed_reproducibly(M2FA_MODEL_SEED)
        model, camera_identity, construction = _build_model(
            device=device,
            camera_backbone_kind="siglip2",
            siglip2_cache_dir=arguments.siglip2_cache_dir,
            siglip2_local_files_only=True,
            allow_interface_smoke_fallback=False,
            world_ledger_config=ledger_config,
        )
        if construction["fallback"]["used"]:
            raise ContractValidationError("Systems pilot cannot use a camera fallback")
        model.evidence_composer.set_activation_checkpointing(
            arguments.activation_checkpointing
        )
        if (
            model.evidence_composer.activation_checkpointing_enabled
            != arguments.activation_checkpointing
        ):
            raise ContractValidationError(
                "Systems-pilot activation-checkpoint configuration differs"
            )
        if any(parameter.requires_grad for parameter in model.local_encoders.camera.backbone.parameters()):
            raise ContractValidationError("Pinned SigLIP2 must remain frozen")
        model.train()
        optimizer = build_adamw(model, OptimizerConfig()).optimizer
        scheduler = build_scheduler(optimizer, ScheduleConfig())
        if start_step:
            restore_root = (
                arguments.resume_source_checkpoint_root.resolve()
                if external_checkpoint_recovery
                else checkpoint_root
            )
            state_cache, component_cursors, restore_evidence = _restore_checkpoint(
                checkpoint_root=restore_root,
                expected_step=start_step,
                rank=rank,
                git=git,
                schedule_sha256=schedule_sha256,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                source_job_id=arguments.resume_source_job_id,
                source_pbs_run_count=arguments.resume_source_pbs_run_count,
                source_git_commit=arguments.resume_source_git_commit,
                source_policy_id=arguments.resume_source_policy_id,
                source_microsteps_per_optimizer_step=(
                    arguments.resume_source_microsteps_per_optimizer_step
                ),
                expected_source_manifest_sha256=(
                    arguments.expected_source_manifest_sha256
                ),
            )
            if arguments.resume_repack_local_microbatches:
                restored_stream_count = len(state_cache)
                state_cache = {}
                restore_evidence = MappingProxyType(
                    {
                        **dict(restore_evidence),
                        "local_microbatch_repacked": True,
                        "restored_persistence_stream_count_before_reset": (
                            restored_stream_count
                        ),
                        "persistence_cache_reset_for_microbatch_repack": True,
                        "sampler_cursor_interpretation": (
                            "same_component_local_sample_ordinal_new_batch_geometry_v1"
                        ),
                    }
                )
        expected_cursors = {
            component_id: count * MICROSTEPS * RANK_LOCAL_MICROBATCH_SIZE
            for component_id, count in _prefix_occurrences(schedule, start_step).items()
        }
        if component_cursors != expected_cursors:
            raise ContractValidationError("Systems-pilot restored component cursors differ")
    except BaseException as error:
        local_error = error

    bootstrap = filesystem_rank_rendezvous(
        phase_root / "bootstrap-rendezvous",
        phase_id=f"ccast-systems-{arguments.phase}",
        rank=rank,
        world_size=WORLD_SIZE,
        binding={
            "pbs_job_id": os.environ["PBS_JOBID"],
            "pbs_run_count": pbs_run_count,
            "git_commit": git["commit_sha"],
            "phase": arguments.phase,
            "start_step": start_step,
            "stop_step": stop_step,
            "schedule_sha256": schedule_sha256,
            "world_size": WORLD_SIZE,
            "microsteps": MICROSTEPS,
            "rank_local_microbatch_size": RANK_LOCAL_MICROBATCH_SIZE,
            "world_ledger_capacity": dict(world_ledger_capacity),
        },
        local_payload={
            "rank": rank,
            "hostname": topology.hostname,
            "prepared_component_count": len(prepared_by_component),
            "restored_step": start_step if restore_evidence is not None else None,
            "bootstrap_seconds": time.perf_counter() - bootstrap_started,
        },
        local_error=local_error,
        timeout_seconds=7200.0,
    )
    if local_error is not None:
        raise local_error
    if model is None or optimizer is None or scheduler is None or camera_identity is None or construction is None:
        raise ContractValidationError("Systems-pilot bootstrap state is incomplete")

    runtime = initialize_distributed_runtime(
        backend="nccl",
        device_type="cuda",
        expected_world_size=WORLD_SIZE,
        timeout_seconds=float(arguments.distributed_timeout_seconds),
    )
    if runtime.topology.rank != rank or runtime.device != device:
        runtime.close()
        raise ContractValidationError("Systems-pilot topology changed after bootstrap")
    phase_started = time.perf_counter()
    try:
        adapter = DistributedObjectiveModel(model, profile.objective_weights)
        ddp = DistributedDataParallel(
            adapter,
            **objective_ddp_kwargs(),
            gradient_as_bucket_view=True,
            broadcast_buffers=True,
            device_ids=[runtime.topology.local_rank],
            output_device=runtime.topology.local_rank,
        )
        initial_model_digest, initial_optimizer_digest = _state_digest(model, optimizer)
        assert_rank_digest_consensus(initial_model_digest, label=f"systems_phase_{start_step}_model", device=device)
        assert_rank_digest_consensus(initial_optimizer_digest, label=f"systems_phase_{start_step}_optimizer", device=device)
        previous_indices = {key: value.chronological_index for key, value in state_cache.items()}
        diagnosed_components: set[str] = set()
        phase_steps: list[Mapping[str, object]] = []
        checkpoint_records: list[Mapping[str, object]] = []
        for step_index in range(start_step, stop_step):
            component_id = schedule[step_index]
            prepared = prepared_by_component[component_id]
            cursor = component_cursors[component_id]
            references, reused_sample_count = _select_systems_references(
                prepared,
                cursor=cursor,
                count=MICROSTEPS * RANK_LOCAL_MICROBATCH_SIZE,
                allow_owner_local_reuse=(
                    dataset_selection.get("owner_local_sample_reuse_allowed") is True
                ),
                replica_lane=bounded_owner_replica_lane,
                replica_factor=BOUNDED_OWNER_REPLICA_FACTOR,
            )
            reference_groups = _group_systems_references(references)
            component_cursors[component_id] = (
                cursor + MICROSTEPS * RANK_LOCAL_MICROBATCH_SIZE
            )
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats(device)
            step_started = time.perf_counter()
            input_seconds = 0.0
            forward_seconds = 0.0
            backward_seconds = 0.0
            collective_seconds = 0.0
            losses: list[float] = []
            objective_valid_counts: Counter[str] = Counter()
            diagnostic: Mapping[str, object] | None = None
            local_sample_uids: list[str] = []
            reuse_sequence_reset_count = 0
            for microstep, microbatch_references in enumerate(reference_groups):
                microstep_started = time.perf_counter()
                microstep_started_unix_time_ns = time.time_ns()
                microbatch_sample_uids = [
                    reference.sample_uid for reference in microbatch_references
                ]
                _append_observation_jsonl(
                    microstep_telemetry_path,
                    {
                        "format_id": "geoproof.systems_pilot.microstep_timing.v1",
                        "event": "start",
                        "pbs_job_id": os.environ["PBS_JOBID"],
                        "phase": arguments.phase,
                        "rank": rank,
                        "optimizer_step": step_index + 1,
                        "microstep_index": microstep,
                        "microstep_ordinal": microstep + 1,
                        "component_id": component_id,
                        "sample_uids": microbatch_sample_uids,
                        "rank_local_microbatch_size": (
                            RANK_LOCAL_MICROBATCH_SIZE
                        ),
                        "unix_time_ns": microstep_started_unix_time_ns,
                        "distributed_timeout_seconds": (
                            arguments.distributed_timeout_seconds
                        ),
                    },
                )
                for reference in microbatch_references:
                    persistence_key = reference.persistence_stream_key
                    previous_index = previous_indices.get(persistence_key)
                    if (
                        reused_sample_count
                        and previous_index is not None
                        and int(reference.chronological_index) <= previous_index
                    ):
                        state_cache.pop(persistence_key, None)
                        previous_indices.pop(persistence_key, None)
                        reuse_sequence_reset_count += 1
                local_batch = _rank_local_batch(
                    batch_index=step_index * MICROSTEPS + microstep,
                    references=microbatch_references,
                    previous_indices=previous_indices,
                )
                input_started = time.perf_counter()
                batch, descriptors, supervision, query, _input_evidence = _prepare_inputs(
                    prepared,
                    microbatch_references,
                    dataset_root=arguments.dataset_root.resolve(),
                    objective_ids=tuple(sorted(model.objectives.declarations)),
                    physical_batch_builder=_build_systems_cooperative_batch,
                )
                prior, proofs, _boundaries = _prepare_prior_state(
                    local_batch,
                    state_cache,
                    ledger_config=model.world_ledger.config,
                    device=device,
                )
                device_call = CanonicalMicrobatchForward(
                    args=(
                        move_tensors(batch, device),
                        descriptors,
                        move_tensors(supervision, device),
                        move_tensors(query, device),
                    ),
                    kwargs={
                        "prior": prior,
                        "ordinal_cross_call_proofs": proofs,
                        "mask_unit": TrainingMaskUnit.EVIDENCE_TOKEN,
                        "mask_fraction": 0.25,
                        "deterministic_seed": 0,
                        "bf16": True,
                    },
                )
                input_before_collective_seconds = (
                    time.perf_counter() - input_started
                )
                sample_rows_started = time.perf_counter()
                sample_rows = all_gather_canonical_json(
                    {"rank": rank, "sample_uids": microbatch_sample_uids},
                    device=device,
                )
                microstep_collective_seconds = (
                    time.perf_counter() - sample_rows_started
                )
                collective_seconds += microstep_collective_seconds
                global_uids = tuple(
                    str(sample_uid)
                    for row in sample_rows
                    for sample_uid in row["sample_uids"]
                )
                expected_global_samples = WORLD_SIZE * RANK_LOCAL_MICROBATCH_SIZE
                if (
                    len(global_uids) != expected_global_samples
                    or len(set(global_uids)) != expected_global_samples
                ):
                    raise ContractValidationError("Systems-pilot microstep samples differ")
                kwargs = dict(device_call.kwargs)
                kwargs["deterministic_seed"] = _pilot_step_seed(step_index, microstep, global_uids)
                device_call = CanonicalMicrobatchForward(args=device_call.args, kwargs=kwargs)
                microstep_input_seconds = time.perf_counter() - input_started
                input_seconds += microstep_input_seconds
                context = ddp.no_sync() if microstep < MICROSTEPS - 1 else nullcontext()
                forward_started = time.perf_counter()
                with context:
                    loss = ddp(*device_call.args, **dict(device_call.kwargs))
                    synchronize_device(device)
                    microstep_forward_seconds = (
                        time.perf_counter() - forward_started
                    )
                    forward_seconds += microstep_forward_seconds
                    if not bool(torch.isfinite(loss.detach()).item()):
                        raise ContractValidationError("Systems-pilot loss is non-finite")
                    snapshot = adapter.consume_world_snapshot_bytes()
                    _update_sequence_cache(
                        snapshot,
                        microbatch_references,
                        state_cache,
                        ledger_config=model.world_ledger.config,
                        device=device,
                    )
                    accounting = adapter.last_accounting
                    for objective_id, value in accounting.objectives.items():
                        objective_valid_counts[objective_id] += int(value.global_valid_count)
                    losses.append(float(loss.detach().to(torch.float32).cpu().item()))
                    if (
                        not arguments.skip_functional_diagnostics
                        and component_id not in diagnosed_components
                        and microstep == 0
                    ):
                        saved_rng = capture_rng_state()
                        try:
                            diagnostic = functional_diagnostic_pass(
                                model,
                                args=None,
                                kwargs=None,
                                microbatches=(device_call,),
                                root_type=prepared.root_type,
                                objective_weights=profile.objective_weights,
                                device=device,
                            )
                        finally:
                            restore_rng_state(saved_rng)
                    backward_started = time.perf_counter()
                    (loss / float(MICROSTEPS)).backward()
                    synchronize_device(device)
                    microstep_backward_seconds = (
                        time.perf_counter() - backward_started
                    )
                    backward_seconds += microstep_backward_seconds
                _append_observation_jsonl(
                    microstep_telemetry_path,
                    {
                        "format_id": "geoproof.systems_pilot.microstep_timing.v1",
                        "event": "complete",
                        "pbs_job_id": os.environ["PBS_JOBID"],
                        "phase": arguments.phase,
                        "rank": rank,
                        "optimizer_step": step_index + 1,
                        "microstep_index": microstep,
                        "microstep_ordinal": microstep + 1,
                        "component_id": component_id,
                        "sample_uids": microbatch_sample_uids,
                        "rank_local_microbatch_size": (
                            RANK_LOCAL_MICROBATCH_SIZE
                        ),
                        "started_unix_time_ns": microstep_started_unix_time_ns,
                        "completed_unix_time_ns": time.time_ns(),
                        "timing_seconds": {
                            "full_microstep": (
                                time.perf_counter() - microstep_started
                            ),
                            "input_and_prior_before_collective": (
                                input_before_collective_seconds
                            ),
                            "input_and_prior_total": microstep_input_seconds,
                            "sample_identity_collective": (
                                microstep_collective_seconds
                            ),
                            "forward": microstep_forward_seconds,
                            "backward": microstep_backward_seconds,
                        },
                        "loss": losses[-1],
                        "loss_finite": math.isfinite(losses[-1]),
                        "memory": {
                            "cuda_allocated_bytes": int(
                                torch.cuda.memory_allocated(device)
                            ),
                            "cuda_reserved_bytes": int(
                                torch.cuda.memory_reserved(device)
                            ),
                            "step_peak_allocated_bytes": int(
                                torch.cuda.max_memory_allocated(device)
                            ),
                            "step_peak_reserved_bytes": int(
                                torch.cuda.max_memory_reserved(device)
                            ),
                        },
                        "activation_checkpointing": (
                            arguments.activation_checkpointing
                        ),
                        "distributed_timeout_seconds": (
                            arguments.distributed_timeout_seconds
                        ),
                    },
                )
                local_sample_uids.extend(microbatch_sample_uids)
            diagnosed_components.add(component_id)
            gradient_health = distributed_gradient_diagnostics(model)
            if gradient_health.nonfinite_parameters or gradient_health.partially_present_parameters:
                raise ContractValidationError("Systems-pilot gradients diverged")
            optimizer_started = time.perf_counter()
            optimizer.step()
            scheduler.step()
            synchronize_device(device)
            optimizer_seconds = time.perf_counter() - optimizer_started
            completed_step = step_index + 1
            parameter_digest = sampled_parameter_digest(model)
            assert_rank_digest_consensus(
                str(parameter_digest["digest"]),
                label=f"systems_parameters_{completed_step}",
                device=device,
            )
            step_payload = {
                "format_id": FORMAT_ID,
                "policy_id": POLICY_ID,
                "pbs_job_id": os.environ["PBS_JOBID"],
                "pbs_run_count": pbs_run_count,
                "phase": arguments.phase,
                "rank": rank,
                "optimizer_step": completed_step,
                "component_id": component_id,
                "root_type": prepared.root_type.value,
                "microsteps": MICROSTEPS,
                "rank_local_microbatch_size": RANK_LOCAL_MICROBATCH_SIZE,
                "rank_local_sample_count": len(local_sample_uids),
                "nominal_global_batch_capacity": (
                    WORLD_SIZE * MICROSTEPS * RANK_LOCAL_MICROBATCH_SIZE
                ),
                "bounded_subset_reused_sample_count": reused_sample_count,
                "bounded_subset_reuse_sequence_reset_count": (
                    reuse_sequence_reset_count
                ),
                "owner_local_unique_catalog_samples": len(prepared.local_refs),
                "owner_partition_policy": prepared.preparation.get(
                    "owner_partition_policy"
                ),
                "world_ledger_capacity": dict(world_ledger_capacity),
                "local_sample_uids_sha256": _canonical_sha256(local_sample_uids),
                "mean_microstep_loss": sum(losses) / len(losses),
                "losses_finite": all(math.isfinite(value) for value in losses),
                "objective_global_valid_counts": dict(sorted(objective_valid_counts.items())),
                "objective_gradient_diagnostic": diagnostic,
                "activation_checkpointing": {
                    "enabled": arguments.activation_checkpointing,
                    "implementation": (
                        "geoproof.composed_evidence.targeted_non_reentrant_tensor_blocks_v2"
                        if arguments.activation_checkpointing
                        else None
                    ),
                    "preserve_rng_state": arguments.activation_checkpointing,
                },
                "functional_diagnostics_skipped": (
                    arguments.skip_functional_diagnostics
                ),
                "distributed_timeout_seconds": (
                    arguments.distributed_timeout_seconds
                ),
                "gradient_health": {
                    "globally_unused_parameters": list(gradient_health.globally_unused_parameters),
                    "partially_present_parameters": list(gradient_health.partially_present_parameters),
                    "nonfinite_parameters": list(gradient_health.nonfinite_parameters),
                },
                "sampled_parameter_digest": dict(parameter_digest),
                "scheduler_completed_steps": scheduler.completed_steps,
                "learning_rates_for_next_step": scheduler.get_last_lr(),
                "timing_seconds": {
                    "full_step": time.perf_counter() - step_started,
                    "input_and_prior": input_seconds,
                    "forward": forward_seconds,
                    "backward": backward_seconds,
                    "sample_identity_collectives": collective_seconds,
                    "optimizer_and_scheduler": optimizer_seconds,
                },
                "memory": {
                    "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                    "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                    "host_peak_rss_bytes": _host_peak_rss_bytes(),
                },
                "raw_dataset_mutation": False,
                "aurora_checkpoint_loaded": False,
                "pretraining_campaign_started": False,
                "full_training_authorized": False,
            }
            _append_jsonl(telemetry_path, step_payload)
            phase_steps.append(step_payload)
            if completed_step in CHECKPOINT_STEPS:
                checkpoint = _save_checkpoint(
                    checkpoint_root=checkpoint_root,
                    publication_journal=publication_journal,
                    completed_step=completed_step,
                    rank=rank,
                    device=device,
                    git=git,
                    schedule=schedule,
                    schedule_sha256=schedule_sha256,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    state_cache=state_cache,
                    component_cursors=component_cursors,
                    telemetry_path=telemetry_path,
                    world_ledger_capacity=world_ledger_capacity,
                )
                checkpoint_records.append(checkpoint)
                if rank == 0:
                    print(
                        "CCAST_M2FA_SYSTEMS_CHECKPOINT "
                        + json.dumps(
                            {
                                "completed_optimizer_steps": completed_step,
                                "manifest_sha256": checkpoint["manifest_sha256"],
                                "full_training_authorized": False,
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
        expected_cursors = {
            component_id: count * MICROSTEPS * RANK_LOCAL_MICROBATCH_SIZE
            for component_id, count in _prefix_occurrences(schedule, stop_step).items()
        }
        if component_cursors != expected_cursors or scheduler.completed_steps != stop_step:
            raise ContractValidationError("Systems-pilot phase terminal state differs")
        final_model_digest, final_optimizer_digest = _state_digest(model, optimizer)
        assert_rank_digest_consensus(final_model_digest, label=f"systems_terminal_model_{stop_step}", device=device)
        assert_rank_digest_consensus(final_optimizer_digest, label=f"systems_terminal_optimizer_{stop_step}", device=device)
        rank_payload = {
            "format_id": PHASE_FORMAT_ID,
            "policy_id": POLICY_ID,
            "outcome": "pass",
            "phase": arguments.phase,
            "pbs_job_id": os.environ["PBS_JOBID"],
            "pbs_run_count": pbs_run_count,
            "git": dict(git),
            "dataset_gate": dict(gate),
            "dataset_selection": dict(dataset_selection),
            "catalog_owner_evidence": {
                component_id: {
                    "owner_partition_policy": prepared.preparation.get(
                        "owner_partition_policy"
                    ),
                    "local_selected_sample_count": len(prepared.local_refs),
                    "local_selected_distinct_persistence_stream_count": (
                        prepared.preparation.get(
                            "local_selected_distinct_persistence_stream_count"
                        )
                    ),
                    "owner_partition_empty": prepared.preparation.get(
                        "owner_partition_empty"
                    ),
                    "owner_partition_underfilled": prepared.preparation.get(
                        "owner_partition_underfilled"
                    ),
                }
                for component_id, prepared in sorted(
                    prepared_by_component.items()
                )
            },
            "rank": rank,
            "topology": runtime.topology.to_dict(),
            "start_step": start_step,
            "stop_step": stop_step,
            "completed_optimizer_steps": stop_step,
            "new_optimizer_updates": stop_step - start_step,
            "microsteps_executed": (stop_step - start_step) * MICROSTEPS,
            "rank_local_microbatch_size": RANK_LOCAL_MICROBATCH_SIZE,
            "rank_local_samples_executed": (
                (stop_step - start_step)
                * MICROSTEPS
                * RANK_LOCAL_MICROBATCH_SIZE
            ),
            "schedule_sha256": schedule_sha256,
            "components_exercised": sorted({str(row["component_id"]) for row in phase_steps}),
            "checkpoint_publications": checkpoint_records,
            "restore_evidence": restore_evidence,
            "fresh_process_checkpoint_restore_verified": start_step in RESUME_STEPS,
            "model_state_sha256": final_model_digest,
            "optimizer_state_sha256": final_optimizer_digest,
            "telemetry_path": telemetry_path.as_posix(),
            "telemetry_sha256": file_sha256(telemetry_path),
            "microstep_telemetry_path": microstep_telemetry_path.as_posix(),
            "microstep_telemetry_sha256": file_sha256(
                microstep_telemetry_path
            ),
            "bootstrap_rendezvous_wait_seconds": bootstrap.wait_seconds,
            "elapsed_seconds": time.perf_counter() - phase_started,
            "camera_backbone": _json_safe(camera_identity),
            "transport": {
                "backend": "nccl",
                "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE"),
                "nccl_cumem_enable": os.environ.get("NCCL_CUMEM_ENABLE"),
                "pytorch_cuda_alloc_conf": os.environ.get(
                    "PYTORCH_CUDA_ALLOC_CONF"
                ),
            },
            "activation_checkpointing": arguments.activation_checkpointing,
            "functional_diagnostics_skipped": arguments.skip_functional_diagnostics,
            "distributed_timeout_seconds": arguments.distributed_timeout_seconds,
            "world_ledger_capacity": dict(world_ledger_capacity),
            "raw_dataset_mutation": False,
            "aurora_checkpoint_loaded": False,
            "pretraining_campaign_started": False,
            "full_training_authorized": False,
        }
        rank_binding = _publish_json(phase_root / f"rank-{rank:05d}.json", rank_payload)
        gathered = all_gather_canonical_json(rank_payload, device=device)
        bindings = all_gather_canonical_json({"rank": rank, "binding": rank_binding}, device=device)
        if (
            [int(row["rank"]) for row in gathered] != list(range(WORLD_SIZE))
            or len({row["model_state_sha256"] for row in gathered}) != 1
            or len({row["optimizer_state_sha256"] for row in gathered}) != 1
            or any(row["outcome"] != "pass" for row in gathered)
        ):
            raise ContractValidationError("Systems-pilot phase rank consensus differs")
        global_payload: Mapping[str, object] | None = None
        if rank == 0:
            global_payload = {
                "format_id": PHASE_FORMAT_ID,
                "policy_id": POLICY_ID,
                "outcome": "pass",
                "phase": arguments.phase,
                "pbs_job_id": os.environ["PBS_JOBID"],
                "pbs_run_count": pbs_run_count,
                "git": dict(git),
                "world_size": WORLD_SIZE,
                "start_step": start_step,
                "stop_step": stop_step,
                "completed_optimizer_steps": stop_step,
                "new_optimizer_updates": stop_step - start_step,
                "microsteps_per_rank": (stop_step - start_step) * MICROSTEPS,
                "rank_local_microbatch_size": RANK_LOCAL_MICROBATCH_SIZE,
                "rank_local_samples_per_rank": (
                    (stop_step - start_step)
                    * MICROSTEPS
                    * RANK_LOCAL_MICROBATCH_SIZE
                ),
                "schedule_sha256": schedule_sha256,
                "rank_state_consensus": True,
                "rank_bindings": list(bindings),
                "rank_evidence": list(gathered),
                "fresh_process_checkpoint_restore_verified": start_step in RESUME_STEPS,
                "activation_checkpointing": arguments.activation_checkpointing,
                "functional_diagnostics_skipped": (
                    arguments.skip_functional_diagnostics
                ),
                "distributed_timeout_seconds": (
                    arguments.distributed_timeout_seconds
                ),
                "world_ledger_capacity": dict(world_ledger_capacity),
                "raw_dataset_mutation": False,
                "aurora_checkpoint_loaded": False,
                "pretraining_campaign_started": False,
                "full_training_authorized": False,
            }
            _publish_json(phase_root / "global.json", global_payload)
        runtime.barrier()
        assert_rank_digest_consensus(
            file_sha256(phase_root / "global.json"),
            label=f"systems_phase_global_{stop_step}",
            device=device,
        )
        if rank == 0:
            print(
                "CCAST_M2FA_SYSTEMS_PHASE_PASS "
                + json.dumps(
                    {
                        "phase": arguments.phase,
                        "completed_optimizer_steps": stop_step,
                        "fresh_process_checkpoint_restore_verified": start_step in RESUME_STEPS,
                        "full_training_authorized": False,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        return global_payload
    finally:
        runtime.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--dataset-gate-receipt", type=Path, required=True)
    parser.add_argument("--selected-samples-manifest", type=Path)
    parser.add_argument("--transfer-manifest", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--phase", choices=tuple(PHASES), required=True)
    parser.add_argument("--start-step", type=int, required=True)
    parser.add_argument("--stop-step", type=int, required=True)
    parser.add_argument("--resume-mode", choices=("fresh", "require-exact"), required=True)
    parser.add_argument("--expected-resume-step", type=int)
    parser.add_argument("--device", choices=("cuda",), required=True)
    parser.add_argument("--backend", choices=("nccl",), required=True)
    parser.add_argument("--precision", choices=("bf16",), required=True)
    parser.add_argument("--siglip2-cache-dir", type=Path, required=True)
    parser.add_argument("--siglip2-local-files-only", action="store_true")
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument(
        "--world-ledger-capacity-profile",
        choices=WORLD_LEDGER_CAPACITY_PROFILES,
        default="fixed-512-v1",
    )
    parser.add_argument("--skip-functional-diagnostics", action="store_true")
    parser.add_argument("--resume-source-checkpoint-root", type=Path)
    parser.add_argument("--resume-source-job-id")
    parser.add_argument("--resume-source-pbs-run-count", type=int)
    parser.add_argument("--resume-source-git-commit")
    parser.add_argument("--resume-source-policy-id")
    parser.add_argument(
        "--resume-source-microsteps-per-optimizer-step", type=int
    )
    parser.add_argument("--resume-repack-local-microbatches", action="store_true")
    parser.add_argument("--expected-source-manifest-sha256")
    parser.add_argument(
        "--distributed-timeout-seconds", type=int, default=600
    )
    return parser


if __name__ == "__main__":
    run(_parser().parse_args())
