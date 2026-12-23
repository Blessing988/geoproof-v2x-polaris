#!/usr/bin/env python3
"""Run restartable four-A100 segments over the stratified 10% all-family pool."""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from geoproof.contracts.serialization import canonical_json_bytes, file_sha256
from geoproof.exceptions import ContractValidationError
from tools import run_ccast_m2fa_systems_pilot as systems


FORMAT_ID = "geoproof.polaris_m2fa_10pct_all_family.v1"
POLICY_ID_PREFIX = "polaris-cuda-nccl-tenpct-all8-segmented"
VALIDATION_SHA256 = "10c9a246a5dcd4fae6123f8ccd1b9528522ec6fbc000aee1f519ceacb7ca3489"
MANIFEST_SHA256 = "9b6e3dfa1ca8615ece76a31df2462c27b37501bbf3004a92f8d4a1ed37e71b2c"
SELECTION_SHA256 = "d3c12112593851d492b9941556f611facaa9d648a79414f70b504b68aa137135"
PARENT_VALIDATION_SHA256 = "eb35b3f16f22727572e7872a89dd37c380d759a32c343088ed54bd033d67ab7d"
SOURCE_CODE_SHA = "34196fe5652ffa93fc56d8426be631e512cfd0a6"
SELECTED_ALL_COMPONENT_SAMPLES = 17277
SELECTED_TRAINING_SAMPLES = 16942
REPRESENTED_ALL_COMPONENT_SAMPLES = 172698
REPRESENTED_TRAINING_SAMPLES = 169349
REFERENCE_GLOBAL_BATCH = 24
GEOMETRIES = MappingProxyType(
    {
        "w1-b1-ga24": (1, 1, 24, 24),
        "w1-b2-ga12": (1, 2, 12, 24),
        "w1-b4-ga6": (1, 4, 6, 24),
        "w1-b4-ga8": (1, 4, 8, 32),
        "w1-b8-ga3": (1, 8, 3, 24),
        "w1-b6-ga4": (1, 6, 4, 24),
        "w2-b1-ga12": (2, 1, 12, 24),
        "w2-b2-ga6": (2, 2, 6, 24),
        "w2-b4-ga4": (2, 4, 4, 32),
        "w4-b1-ga6": (4, 1, 6, 24),
        "w4-b2-ga3": (4, 2, 3, 24),
        "w4-b4-ga2": (4, 4, 2, 32),
        "w8-b1-ga3": (8, 1, 3, 24),
        "w8-b2-ga2": (8, 2, 2, 32),
        "w8-b4-ga1": (8, 4, 1, 32),
    }
)
MEMORY_PROFILES = MappingProxyType(
    {
        "ac-on-es-on": (True, True),
        "ac-off-es-on": (False, True),
        "ac-on-es-off": (True, False),
        "ac-off-es-off": (False, False),
    }
)
WORLD_LEDGER_CAPACITY_PROFILE_BY_WORLD_SIZE = MappingProxyType(
    {
        1: "fixed-512-v1",
        2: "fixed-512-v1",
        4: "deterministic-growth-512-to-1024-v1",
        8: "deterministic-growth-512-to-1024-v1",
    }
)


def _world_ledger_capacity_profile(geometry_id: str) -> str:
    world_size, microbatch_size, _, global_batch = GEOMETRIES[geometry_id]
    if microbatch_size == 4 and global_batch == 32:
        return WORLD_LEDGER_CAPACITY_PROFILE_BY_WORLD_SIZE[4]
    return WORLD_LEDGER_CAPACITY_PROFILE_BY_WORLD_SIZE[world_size]

TRAINING_SAMPLE_QUOTAS = MappingProxyType(
    {
        "dair_c_lidar_train": 483,
        "dair_c_multimodal_train": 335,
        "dair_i_multimodal_train": 505,
        "dair_v_multimodal_train": 1117,
        "opv2v_multimodal_train": 638,
        "spd_multimodal_train": 745,
        "tfd_cooperative_train": 2558,
        "tfd_single_infrastructure_train": 3943,
        "tfd_single_vehicle_train": 3996,
        "tumtraf_multimodal_train": 80,
        "v2v4real_lidar_train": 696,
        "v2x_real_i2i_train": 303,
        "v2x_real_ic_train": 302,
        "v2x_real_v2v_train": 309,
        "v2x_real_vc_train": 309,
        "v2xset_multimodal_train": 623,
    }
)
SCHEDULE_ORDER = (
    "dair_c_multimodal_train",
    "opv2v_multimodal_train",
    "spd_multimodal_train",
    "tumtraf_multimodal_train",
    "v2v4real_lidar_train",
    "v2x_real_vc_train",
    "v2xset_multimodal_train",
    "tfd_cooperative_train",
    "dair_c_lidar_train",
    "dair_i_multimodal_train",
    "dair_v_multimodal_train",
    "tfd_single_infrastructure_train",
    "tfd_single_vehicle_train",
    "v2x_real_i2i_train",
    "v2x_real_ic_train",
    "v2x_real_v2v_train",
)

def _step_quotas(global_batch: int) -> Mapping[str, int]:
    return MappingProxyType(
        {
            component_id: (sample_count + global_batch - 1) // global_batch
            for component_id, sample_count in TRAINING_SAMPLE_QUOTAS.items()
        }
    )


def _build_schedule(step_quotas: Mapping[str, int]) -> tuple[str, ...]:
    used = {component_id: 0 for component_id in SCHEDULE_ORDER}
    schedule: list[str] = []
    total_steps = sum(step_quotas.values())
    for _ in range(total_steps):
        candidates = [
            component_id
            for component_id in SCHEDULE_ORDER
            if used[component_id] < step_quotas[component_id]
        ]
        if not candidates:
            raise RuntimeError("10% schedule exhausted before its declared length")
        component_id = min(
            candidates,
            key=lambda item: (
                Fraction(used[item], step_quotas[item]),
                SCHEDULE_ORDER.index(item),
            ),
        )
        schedule.append(component_id)
        used[component_id] += 1
    if used != dict(step_quotas):
        raise RuntimeError("10% schedule does not satisfy component quotas")
    return tuple(schedule)


STEP_QUOTAS = _step_quotas(REFERENCE_GLOBAL_BATCH)
TEN_PERCENT_SCHEDULE = _build_schedule(STEP_QUOTAS)
TOTAL_OPTIMIZER_STEPS = len(TEN_PERCENT_SCHEDULE)
SCHEDULE_SHA256 = hashlib.sha256(
    canonical_json_bytes(list(TEN_PERCENT_SCHEDULE))
).hexdigest()


def _active_schedule() -> tuple[tuple[str, ...], str]:
    geometry_id = _validated_geometry_id()
    global_batch = GEOMETRIES[geometry_id][3]
    if os.environ.get("GEOPROOF_POOL") == "50pct":
        if geometry_id != "w8-b4-ga1":
            raise ContractValidationError("Polaris 50% endurance geometry differs")
        counts = (1675, 3196, 3735, 404, 3489, 1548, 3117, 12787,
                  2412, 2521, 5582, 19714, 19980, 1516, 1515, 1548)
        if sum(counts) != 84739:
            raise ContractValidationError("Polaris 50% component counts differ")
        schedule = _build_schedule({
            name: (count + global_batch - 1) // global_batch
            for name, count in zip(SCHEDULE_ORDER, counts, strict=True)
        })[:100]
    else:
        schedule = _build_schedule(_step_quotas(global_batch))
    schedule_sha256 = hashlib.sha256(
        canonical_json_bytes(list(schedule))
    ).hexdigest()
    return schedule, schedule_sha256


def _load_schedule(_profile: object) -> tuple[tuple[str, ...], str]:
    schedule, schedule_sha256 = _active_schedule()
    if (
        len(schedule) not in {100, 536, 713}
        or set(schedule) != set(TRAINING_SAMPLE_QUOTAS)
        or sum(TRAINING_SAMPLE_QUOTAS.values()) != SELECTED_TRAINING_SAMPLES
    ):
        raise ContractValidationError("Polaris 10% schedule identity differs")
    return schedule, schedule_sha256


def _validate_gate(path: Path) -> Mapping[str, object]:
    resolved = path.resolve()
    if os.environ.get("GEOPROOF_POOL") == "50pct":
        if file_sha256(resolved) != PARENT_VALIDATION_SHA256:
            raise ContractValidationError("Polaris 50% validation receipt changed")
        return MappingProxyType({
            "path": resolved.as_posix(),
            "sha256": PARENT_VALIDATION_SHA256,
            "source_code_sha": SOURCE_CODE_SHA,
            "selected_component_sample_count": 86414,
            "selected_training_sample_count": 84739,
            "represented_training_sample_count": REPRESENTED_TRAINING_SAMPLES,
            "training_fraction_percent": 100.0 * 84739 / REPRESENTED_TRAINING_SAMPLES,
            "bounded_subset": True,
            "full_release_sampler_allowed": False,
        })
    if file_sha256(resolved) != VALIDATION_SHA256:
        raise ContractValidationError("Polaris 10% validation receipt changed")
    receipt = json.loads(resolved.read_text(encoding="utf-8"))
    components = {
        str(row["component_id"]): int(row["canonical_scenes_verified"])
        for row in receipt.get("components", ())
        if isinstance(row, Mapping)
    }
    derivation = receipt.get("derivation")
    if (
        receipt.get("status") != "VERIFIED"
        or receipt.get("all_source_sha256_matched") is not True
        or receipt.get("all_selected_canonical_scenes_loaded") is not True
        or receipt.get("selected_component_sample_count")
        != SELECTED_ALL_COMPONENT_SAMPLES
        or receipt.get("source_code_sha") != SOURCE_CODE_SHA
        or not isinstance(derivation, Mapping)
        or derivation.get("derived_manifest_sha256") != MANIFEST_SHA256
        or derivation.get("derived_selection_sha256") != SELECTION_SHA256
        or derivation.get("parent_validation_sha256")
        != PARENT_VALIDATION_SHA256
        or derivation.get("verification_inherited_from_parent_subset") is not True
        or any(components.get(key) != value for key, value in TRAINING_SAMPLE_QUOTAS.items())
    ):
        raise ContractValidationError("Polaris 10% validation contract differs")
    return MappingProxyType(
        {
            "path": resolved.as_posix(),
            "sha256": VALIDATION_SHA256,
            "source_code_sha": SOURCE_CODE_SHA,
            "selected_component_sample_count": SELECTED_ALL_COMPONENT_SAMPLES,
            "selected_training_sample_count": SELECTED_TRAINING_SAMPLES,
            "represented_training_sample_count": REPRESENTED_TRAINING_SAMPLES,
            "training_fraction_percent": (
                100.0 * SELECTED_TRAINING_SAMPLES / REPRESENTED_TRAINING_SAMPLES
            ),
            "bounded_subset": True,
            "full_release_sampler_allowed": False,
        }
    )


def _source_fields(arguments: argparse.Namespace) -> tuple[object, ...]:
    return (
        arguments.resume_source_checkpoint_root,
        arguments.resume_source_job_id,
        arguments.resume_source_pbs_run_count,
        arguments.resume_source_git_commit,
        arguments.resume_source_policy_id,
        arguments.expected_source_manifest_sha256,
    )


def _validated_geometry_id() -> str:
    geometry_id = os.environ.get("GEOPROOF_GEOMETRY_ID", "")
    geometry = GEOMETRIES.get(geometry_id)
    if geometry is None:
        raise ContractValidationError("Polaris 10% geometry is not approved")
    world_size, microbatch_size, microsteps, effective_global_batch = geometry
    expected_local_world_size = min(world_size, 4)
    if (
        systems.WORLD_SIZE != world_size
        or systems.RANK_LOCAL_MICROBATCH_SIZE != microbatch_size
        or systems.MICROSTEPS != microsteps
        or world_size * microbatch_size * microsteps != effective_global_batch
        or os.environ.get("WORLD_SIZE") != str(world_size)
        or os.environ.get("GEOPROOF_LOCAL_WORLD_SIZE")
        != str(expected_local_world_size)
    ):
        raise ContractValidationError(
            "Polaris 10% runtime differs from its approved matched geometry"
        )
    return geometry_id


def _validated_memory_profile_id() -> str:
    memory_profile_id = os.environ.get("GEOPROOF_MEMORY_PROFILE_ID", "")
    if memory_profile_id not in MEMORY_PROFILES:
        raise ContractValidationError("Polaris memory profile is not approved")
    return memory_profile_id


def _policy_id(
    geometry_id: str,
    memory_profile_id: str = "ac-on-es-on",
) -> str:
    if geometry_id == "w4-b1-ga6":
        base = "polaris-cuda-nccl-w4-b1-ga6-tenpct-all8-segmented"
    else:
        base = f"{POLICY_ID_PREFIX}-{geometry_id}"
    memory_suffix = (
        "" if memory_profile_id == "ac-on-es-on" else f"-{memory_profile_id}"
    )
    if _world_ledger_capacity_profile(geometry_id) != "fixed-512-v1":
        return f"{base}{memory_suffix}-rank-safe-capacity-growth-v2"
    return f"{base}{memory_suffix}-v1"


def _require_runtime(arguments: argparse.Namespace) -> tuple[int, int, int]:
    if not os.environ.get("PBS_JOBID"):
        raise ContractValidationError("Polaris 10% traversal requires PBS execution")
    _schedule, _schedule_sha256 = _active_schedule()
    if os.environ.get("NCCL_P2P_DISABLE") is not None or os.environ.get("NCCL_CUMEM_ENABLE") is not None:
        raise ContractValidationError("CCAST NCCL workarounds leaked into Polaris")
    if arguments.backend != "nccl" or arguments.device != "cuda":
        raise ContractValidationError("Polaris 10% traversal requires NCCL/CUDA")
    if arguments.precision != "bf16" or not arguments.siglip2_local_files_only:
        raise ContractValidationError("Polaris 10% traversal requires offline BF16 SigLIP2")
    if (
        not 0 <= arguments.start_step < arguments.stop_step <= len(_schedule)
        or arguments.stop_step - arguments.start_step > 20
        or arguments.phase
        != f"tenpct-steps-{arguments.start_step:03d}-to-{arguments.stop_step:03d}"
    ):
        raise ContractValidationError("Polaris 10% segment boundary differs")
    fields = _source_fields(arguments)
    if arguments.start_step == 0:
        if (
            arguments.resume_mode != "fresh"
            or arguments.expected_resume_step is not None
            or any(value is not None for value in fields)
        ):
            raise ContractValidationError("Initial Polaris 10% segment must be fresh")
    elif (
        arguments.resume_mode != "require-exact"
        or arguments.expected_resume_step != arguments.start_step
        or not all(value is not None for value in fields)
        or arguments.resume_source_job_id == os.environ["PBS_JOBID"]
        or arguments.resume_source_microsteps_per_optimizer_step is not None
        or arguments.resume_repack_local_microbatches
    ):
        raise ContractValidationError("Resumed Polaris 10% segment lineage differs")
    memory_profile_id = _validated_memory_profile_id()
    geometry_id = _validated_geometry_id()
    expected_checkpointing, expected_expandable_segments = MEMORY_PROFILES[
        memory_profile_id
    ]
    expected_allocator = (
        "expandable_segments:True" if expected_expandable_segments else None
    )
    if (
        arguments.activation_checkpointing is not expected_checkpointing
        or not arguments.skip_functional_diagnostics
        or arguments.distributed_timeout_seconds != 2700
        or os.environ.get("PYTORCH_CUDA_ALLOC_CONF") != expected_allocator
        or arguments.world_ledger_capacity_profile
        != _world_ledger_capacity_profile(geometry_id)
    ):
        raise ContractValidationError("Polaris 10% memory controls differ")
    return arguments.start_step, arguments.stop_step, systems._require_pbs_run_count()


def _bind_phase(start_step: int, stop_step: int) -> None:
    systems.PHASES = MappingProxyType(
        {
            f"tenpct-steps-{start_step:03d}-to-{stop_step:03d}": (
                start_step,
                stop_step,
            )
        }
    )


def main() -> None:
    geometry_id = _validated_geometry_id()
    memory_profile_id = _validated_memory_profile_id()
    schedule, _schedule_sha256 = _active_schedule()
    systems.OPTIMIZER_STEPS = len(schedule)
    systems.RESUME_STEPS = tuple(range(1, len(schedule)))
    systems.FORMAT_ID = FORMAT_ID
    systems.CHECKPOINT_FORMAT_ID = "geoproof.polaris_m2fa_10pct_rank_checkpoint.v1"
    systems.MANIFEST_FORMAT_ID = "geoproof.polaris_m2fa_10pct_checkpoint_manifest.v1"
    systems.PHASE_FORMAT_ID = "geoproof.polaris_m2fa_10pct_phase.v1"
    systems.POLICY_ID = _policy_id(geometry_id, memory_profile_id)
    systems._require_runtime = _require_runtime
    systems._validate_dataset_gate = _validate_gate
    systems._load_systems_schedule = _load_schedule
    boundary_parser = argparse.ArgumentParser(add_help=False)
    boundary_parser.add_argument("--start-step", type=int, required=True)
    boundary_parser.add_argument("--stop-step", type=int, required=True)
    boundaries, _ = boundary_parser.parse_known_args()
    _bind_phase(boundaries.start_step, boundaries.stop_step)
    arguments = systems._parser().parse_args()
    if os.environ.get("GEOPROOF_POOL") == "50pct":
        for path, digest in (
            (arguments.selected_samples_manifest, "4c20f0d060c123898d4e52fe62ac713fd6632cb168627e2ea43153b4b590175a"),
            (arguments.transfer_manifest, "d40b14d2fc6a9260c72db94f5e5d66357117f880527069a1786e0daf96af16d2"),
        ):
            if path is None or file_sha256(path) != digest:
                raise ContractValidationError("Polaris 50% selection identity differs")
        systems.POLICY_ID = f"{systems.POLICY_ID}-50pct-endurance"
    midpoint = arguments.start_step + (arguments.stop_step - arguments.start_step) // 2
    systems.CHECKPOINT_STEPS = tuple(
        sorted(
            {
                *([arguments.start_step] if arguments.start_step else []),
                midpoint,
                arguments.stop_step,
            }
        )
    )
    systems.run(arguments)


if __name__ == "__main__":
    main()
