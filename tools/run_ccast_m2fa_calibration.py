#!/usr/bin/env python3
"""Bounded two-H100 calibration of the real GeoProof M2F-A training stack.

This is a CCAST execution-lineage qualification, not an Aurora checkpoint
continuation and not a pretraining campaign.  It executes the production
camera-eligible catalog, full GeoProof model, registered objectives, DDP, and
AdamW on two CUDA ranks.  A fresh process then authenticates and restores the
rank-local checkpoint before executing the second optimizer update.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import MappingProxyType
from typing import Mapping

import torch
from torch.nn.parallel import DistributedDataParallel


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geoproof.contracts.serialization import file_sha256
from geoproof.exceptions import ContractValidationError
from geoproof.model_input import build_cooperative_batch, move_tensors, validate_batch
from geoproof.model_input.types import MODEL_INPUT_VERSION_V1_0_2, MODEL_INPUT_VERSION_V1_1_0
from geoproof.task_heads.supervision import (
    build_physical_task_supervision,
    empty_forecast_query,
)
from geoproof.task_heads.types import BatchRootType
from geoproof.training.availability import resolve_objective_masks
from geoproof.training.camera_eligibility import (
    camera_training_component_policy,
    camera_training_model_input_config,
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
    synchronize_device,
)
from geoproof.training.m2fa import M2FA_MODEL_SEED, M2FA_PERSISTENCE_OWNER_SEED
from geoproof.training.optimizer import build_adamw
from geoproof.training.production_catalog import (
    PRODUCTION_COMPONENT_BINDINGS,
    PreparedProductionCatalog,
    prepare_owned_training_component,
)
from geoproof.training.provenance import (
    capture_rng_state,
    restore_rng_state,
    seed_reproducibly,
)
from geoproof.training.types import OptimizerConfig, TrainingMaskUnit
from geoproof.world_ledger.frame import build_cooperative_ledger_descriptors
from tools.validate_camera_training_distributed import (
    WORLD_SIZE,
    _named_trainable_state,
    _objective_weights,
    _publish_json,
    _snapshot_state,
)
from tools.validate_camera_training_preflight import (
    MIXTURE_CONFIG,
    INTENTIONALLY_MASKED_OBJECTIVES,
    OBJECTIVE_CONFIG,
    TASK_MATRIX,
    _build_model,
    _git_identity,
    _gradient_summary,
    _json_safe,
    _payload_root,
    _post_update_parameter_summary,
)


FORMAT_ID = "geoproof.ccast_m2fa_2xh100_calibration.v0.1"
POLICY_ID = "ccast-cuda-nccl-real-m2fa-save1-fresh-resume-update2-v1"
DATASET_GATE_FORMAT_ID = "geoproof-ccast-m2fa-catalog-replay-terminal-v1"
DATASET_GATE_SHA256 = (
    "a26c5765b4f89ad7c0c896d2c6b28a47c4160f6073eae1f3a817e444bc69e12e"
)
CHECKPOINT_FORMAT_ID = "geoproof.ccast_m2fa_rank_checkpoint.v0.1"
MANIFEST_FORMAT_ID = "geoproof.ccast_m2fa_checkpoint_manifest.v0.1"
COMPONENT_ID = "v2xset_multimodal_train"


def _require_ccast_runtime() -> None:
    if not os.environ.get("PBS_JOBID"):
        raise ContractValidationError("CCAST calibration requires PBS execution")
    if os.environ.get("NCCL_P2P_DISABLE") != "1":
        raise ContractValidationError("CCAST calibration requires NCCL_P2P_DISABLE=1")
    if os.environ.get("NCCL_CUMEM_ENABLE") != "0":
        raise ContractValidationError("CCAST calibration requires NCCL_CUMEM_ENABLE=0")
    if os.environ.get("WORLD_SIZE") != str(WORLD_SIZE):
        raise ContractValidationError("CCAST calibration requires exactly two ranks")
    if os.environ.get("GEOPROOF_LOCAL_WORLD_SIZE") != str(WORLD_SIZE):
        raise ContractValidationError(
            "CCAST calibration requires two rank-local CUDA devices"
        )


def _load_json(path: Path, *, label: str) -> Mapping[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(f"{label} is not valid JSON") from error
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} must be a JSON object")
    return value


def _validate_dataset_gate(path: Path) -> Mapping[str, object]:
    resolved = path.resolve()
    if file_sha256(resolved) != DATASET_GATE_SHA256:
        raise ContractValidationError("CCAST dataset-gate receipt identity differs")
    receipt = _load_json(resolved, label="CCAST dataset-gate receipt")
    if (
        receipt.get("format_id") != DATASET_GATE_FORMAT_ID
        or receipt.get("status") != "pass"
        or receipt.get("eligible_physical_component_count") != 13
        or receipt.get("eligible_trajectory_component_count") != 3
        or receipt.get("excluded_components") != ["dair_c_camera_train"]
        or receipt.get("source_physical_training_blocker_count") != 172
        or receipt.get("camera_training_physical_training_blocker_count") != 0
        or receipt.get("camera_training_physical_training_ready") is not True
        or receipt.get("camera_training_physical_raw_error_count") != 76
        or receipt.get("camera_training_policy_dispositioned_error_count") != 76
        or receipt.get("camera_training_policy_residual_error_count") != 0
        or receipt.get("camera_training_qualified_outcome") != "pass"
        or receipt.get("raw_dataset_mutation") is not False
        or receipt.get("full_training_authorized") is not False
    ):
        raise ContractValidationError("CCAST dataset-gate receipt contract differs")
    return {
        "path": resolved.as_posix(),
        "sha256": DATASET_GATE_SHA256,
        "pbs_job_id": receipt.get("pbs_job_id"),
        "git_commit": receipt.get("git_commit"),
        "git_tree": receipt.get("git_tree"),
        "post_policy_training_blocker_count": 0,
        "post_policy_residual_error_count": 0,
    }


def _prepare_ccast_component(
    *,
    dataset_root: Path,
    reference_root: Path,
    rank: int,
    local_batch_size: int = 1,
) -> PreparedProductionCatalog:
    """Build the active camera-eligible catalog under a CCAST-only W2 gate.

    The historical camera-validation ladder is intentionally not rewritten:
    it binds the older World-Ledger 0.1.1 interface and Aurora W1/W2/W12
    stages.  This separate calibration lineage instead binds the current
    production catalog, current camera policy, M2F-A persistence-owner seed,
    and the independently authenticated CCAST dataset receipt.
    """

    if (
        isinstance(local_batch_size, bool)
        or not isinstance(local_batch_size, int)
        or local_batch_size <= 0
    ):
        raise ContractValidationError(
            "CCAST calibration local batch size must be a positive integer"
        )
    policy = load_camera_training_eligibility_policy()
    component = camera_training_component_policy(COMPONENT_ID)
    binding = next(
        (
            item
            for item in PRODUCTION_COMPONENT_BINDINGS
            if item.component_id == COMPONENT_ID
        ),
        None,
    )
    if (
        not component.component_training_eligible
        or binding is None
        or binding.root_type is not BatchRootType.COOPERATIVE_PHYSICAL
    ):
        raise ContractValidationError(
            "CCAST calibration component is not camera-training eligible"
        )
    prepared = prepare_owned_training_component(
        COMPONENT_ID,
        dataset_root=dataset_root,
        reference_root=reference_root,
        rank=rank,
        world_size=WORLD_SIZE,
        required_local_samples=local_batch_size,
        local_batch_size=local_batch_size,
        owner_seed=M2FA_PERSISTENCE_OWNER_SEED,
        mixture_path=MIXTURE_CONFIG,
        allow_uneven_owner_partition=False,
        _physical_interface_version=MODEL_INPUT_VERSION_V1_0_2,
    )
    source_windows = tuple(
        prepared.local_rows[reference.sample_uid]
        for reference in prepared.local_refs
    )
    materialized = materialize_camera_training_windows(
        COMPONENT_ID, source_windows
    )
    if len(materialized.windows) != len(prepared.local_refs):
        raise ContractValidationError(
            "CCAST camera materialization changed the catalog row count"
        )
    refs = tuple(
        replace(reference, sample_uid=window.sample_uid)
        for reference, window in zip(
            prepared.local_refs, materialized.windows, strict=True
        )
    )
    rows = MappingProxyType(
        {window.sample_uid: window for window in materialized.windows}
    )
    if len(rows) != len(materialized.windows):
        raise ContractValidationError(
            "CCAST camera materialization duplicated a sample identity"
        )
    preparation = dict(prepared.preparation)
    source_objectives = tuple(
        str(item) for item in preparation.get("enabled_objectives", ())
    )
    disabled = set(component.disabled_objectives)
    preparation.update(materialized.evidence_payload())
    preparation.update(
        {
            "materialization_purpose": "ccast_m2fa_cuda_calibration",
            "training_eligible": True,
            "source_sample_identity_interface_version": MODEL_INPUT_VERSION_V1_0_2,
            "sample_identity_interface_version": MODEL_INPUT_VERSION_V1_1_0,
            "camera_training_eligibility_policy_id": policy.policy_id,
            "camera_training_eligibility_policy_sha256": (
                policy.canonical_json_sha256
            ),
            "camera_training_preprocessing_policy_id": (
                policy.preprocessing_policy_id
            ),
            "camera_training_component_action": component.camera_action,
            "camera_training_component_reason": component.reason,
            "camera_training_required_lidar": (
                component.required_lidar_for_training
            ),
            "camera_training_disabled_objectives": list(
                component.disabled_objectives
            ),
            "source_mixture_enabled_objectives": list(source_objectives),
            "enabled_objectives": [
                objective for objective in source_objectives if objective not in disabled
            ],
            "ccast_calibration_policy_id": POLICY_ID,
            "ccast_calibration_world_size": WORLD_SIZE,
            "ccast_calibration_local_batch_size": local_batch_size,
            "m2fa_persistence_owner_seed": M2FA_PERSISTENCE_OWNER_SEED,
            "full_training_authorized": False,
        }
    )
    return PreparedProductionCatalog(
        component_id=prepared.component_id,
        root_type=prepared.root_type,
        local_refs=refs,
        local_rows=rows,
        preparation=MappingProxyType(preparation),
        collision_inventory=prepared.collision_inventory,
    )


def _ccast_cpu_forward_inputs(
    prepared: PreparedProductionCatalog,
    *,
    dataset_root: Path,
    local_batch_size: int = 1,
) -> tuple[object, object, object, object, str]:
    if (
        isinstance(local_batch_size, bool)
        or not isinstance(local_batch_size, int)
        or local_batch_size <= 0
    ):
        raise ContractValidationError(
            "CCAST calibration local batch size must be a positive integer"
        )
    if len(prepared.local_refs) != local_batch_size:
        raise ContractValidationError(
            "CCAST calibration sample count differs from the local batch size"
        )
    preparation = dict(prepared.preparation)
    policy = load_camera_training_eligibility_policy()
    if (
        prepared.root_type is not BatchRootType.COOPERATIVE_PHYSICAL
        or preparation.get("materialization_purpose")
        != "ccast_m2fa_cuda_calibration"
        or preparation.get("training_eligible") is not True
        or preparation.get("camera_training_eligibility_policy_id")
        != policy.policy_id
        or preparation.get("camera_training_eligibility_policy_sha256")
        != policy.canonical_json_sha256
        or preparation.get("camera_training_preprocessing_policy_id")
        != policy.preprocessing_policy_id
        or preparation.get("ccast_calibration_policy_id") != POLICY_ID
        or preparation.get("ccast_calibration_world_size") != WORLD_SIZE
        or preparation.get("ccast_calibration_local_batch_size")
        != local_batch_size
        or preparation.get("m2fa_persistence_owner_seed")
        != M2FA_PERSISTENCE_OWNER_SEED
        or preparation.get("full_training_authorized") is not False
    ):
        raise ContractValidationError(
            "CCAST catalog is not bound to the calibration policy"
        )
    references = tuple(prepared.local_refs)
    windows = tuple(prepared.local_rows[reference.sample_uid] for reference in references)
    splits = {reference.split for reference in references}
    if len(splits) != 1:
        raise ContractValidationError("CCAST calibration local batch mixes splits")
    dataset_roots = {}
    for window in windows:
        scene = next(scene for scene in reversed(window.scenes) if scene is not None)
        dataset_id = scene.provenance.dataset.dataset_id
        dataset_roots[dataset_id] = _payload_root(COMPONENT_ID, dataset_root)
    batch = build_cooperative_batch(
        windows,
        dataset_roots=dataset_roots,
        config=camera_training_model_input_config(),
    )
    validate_batch(batch)
    descriptors = build_cooperative_ledger_descriptors(windows, batch)
    sample_uids = tuple(reference.sample_uid for reference in references)
    masks = resolve_objective_masks(
        task_matrix_path=TASK_MATRIX,
        mixture_path=MIXTURE_CONFIG,
        objective_registry_path=OBJECTIVE_CONFIG,
        component_id=COMPONENT_ID,
        split=references[0].split,
        sample_uids=sample_uids,
        intentionally_masked_objectives=INTENTIONALLY_MASKED_OBJECTIVES,
    )
    supervision = build_physical_task_supervision(
        batch,
        descriptors,
        windows=windows,
        native_availability=masks.native_availability,
        training_mask=masks.training_mask,
    )
    return (
        batch,
        descriptors,
        supervision,
        empty_forecast_query(batch_size=local_batch_size),
        (
            sample_uids[0]
            if local_batch_size == 1
            else "geoproof-local-batch-v1:"
            + hashlib.sha256(
                json.dumps(sample_uids, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
        ),
    )


def _ccast_device_forward(
    cpu_forward: tuple[object, object, object, object, str],
    device: torch.device,
) -> CanonicalMicrobatchForward:
    batch, descriptors, supervision, query, _sample_uid = cpu_forward
    return CanonicalMicrobatchForward(
        args=(
            move_tensors(batch, device),
            descriptors,
            move_tensors(supervision, device),
            move_tensors(query, device),
        ),
        kwargs={
            "prior": None,
            "ordinal_cross_call_proofs": (),
            "mask_unit": TrainingMaskUnit.EVIDENCE_TOKEN,
            "mask_fraction": 0.25,
            "deterministic_seed": M2FA_MODEL_SEED,
            "bf16": True,
        },
    )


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
        raise ContractValidationError("CCAST calibration checkpoint is immutable")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(dict(payload), temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_authenticated_manifest(path: Path) -> Mapping[str, object]:
    manifest = dict(_load_json(path, label="CCAST calibration checkpoint manifest"))
    claimed = manifest.pop("payload_sha256", None)
    from tools.validate_camera_training_distributed import _canonical_sha256

    if claimed != _canonical_sha256(manifest):
        raise ContractValidationError("CCAST checkpoint manifest self-digest differs")
    manifest["payload_sha256"] = claimed
    return manifest


def _checkpoint_shard_path(checkpoint_root: Path, rank: int) -> Path:
    return checkpoint_root / "step-000001" / f"rank-{rank:05d}.pt"


def _save_checkpoint(
    *,
    checkpoint_root: Path,
    rank: int,
    device: torch.device,
    git: Mapping[str, object],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    model_digest: str,
    optimizer_digest: str,
    sample_uid: str,
) -> Mapping[str, object]:
    shard_path = _checkpoint_shard_path(checkpoint_root, rank)
    payload = {
        "format_id": CHECKPOINT_FORMAT_ID,
        "git_commit": git["commit_sha"],
        "rank": rank,
        "world_size": WORLD_SIZE,
        "completed_optimizer_steps": 1,
        "component_id": COMPONENT_ID,
        "sample_uid": sample_uid,
        "model_state": _cpu_clone(model.state_dict()),
        "optimizer_state": _cpu_clone(optimizer.state_dict()),
        "rng_state": capture_rng_state(),
        "model_state_sha256": model_digest,
        "optimizer_state_sha256": optimizer_digest,
        "raw_dataset_mutation": False,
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
    }
    descriptors = all_gather_canonical_json(descriptor, device=device)
    if [int(row["rank"]) for row in descriptors] != list(range(WORLD_SIZE)):
        raise ContractValidationError("CCAST checkpoint shard gather is incomplete")
    manifest_path = checkpoint_root / "step-000001.manifest.json"
    if rank == 0:
        _publish_json(
            manifest_path,
            {
                "format_id": MANIFEST_FORMAT_ID,
                "policy_id": POLICY_ID,
                "git_commit": git["commit_sha"],
                "world_size": WORLD_SIZE,
                "completed_optimizer_steps": 1,
                "component_id": COMPONENT_ID,
                "rank_shards": list(descriptors),
                "publication_order": "rank_shards_then_global_manifest_last",
                "raw_dataset_mutation": False,
                "full_training_authorized": False,
            },
        )
    torch.distributed.barrier()
    manifest = _load_authenticated_manifest(manifest_path)
    assert_rank_digest_consensus(
        file_sha256(manifest_path),
        label="ccast_m2fa_checkpoint_manifest_file",
        device=device,
    )
    return {
        "manifest_path": manifest_path.as_posix(),
        "manifest_sha256": file_sha256(manifest_path),
        "payload_sha256": manifest["payload_sha256"],
        "rank_shard": descriptor,
    }


def _restore_checkpoint(
    *,
    checkpoint_root: Path,
    rank: int,
    device: torch.device,
    git: Mapping[str, object],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> Mapping[str, object]:
    manifest_path = checkpoint_root / "step-000001.manifest.json"
    manifest = _load_authenticated_manifest(manifest_path)
    shards = manifest.get("rank_shards")
    if (
        manifest.get("format_id") != MANIFEST_FORMAT_ID
        or manifest.get("policy_id") != POLICY_ID
        or manifest.get("git_commit") != git["commit_sha"]
        or manifest.get("world_size") != WORLD_SIZE
        or manifest.get("completed_optimizer_steps") != 1
        or not isinstance(shards, list)
        or [row.get("rank") for row in shards if isinstance(row, Mapping)]
        != list(range(WORLD_SIZE))
        or manifest.get("raw_dataset_mutation") is not False
        or manifest.get("full_training_authorized") is not False
    ):
        raise ContractValidationError("CCAST checkpoint manifest contract differs")
    descriptor = shards[rank]
    shard_path = checkpoint_root / str(descriptor["relative_path"])
    if (
        file_sha256(shard_path) != descriptor.get("sha256")
        or shard_path.stat().st_size != descriptor.get("size_bytes")
    ):
        raise ContractValidationError("CCAST checkpoint shard identity differs")
    payload = torch.load(shard_path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, Mapping)
        or payload.get("format_id") != CHECKPOINT_FORMAT_ID
        or payload.get("git_commit") != git["commit_sha"]
        or payload.get("rank") != rank
        or payload.get("world_size") != WORLD_SIZE
        or payload.get("completed_optimizer_steps") != 1
        or payload.get("component_id") != COMPONENT_ID
    ):
        raise ContractValidationError("CCAST checkpoint shard contract differs")
    model.load_state_dict(payload["model_state"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state"])
    restore_rng_state(payload["rng_state"])
    model_digest = str(
        _snapshot_state(_named_trainable_state(model, gradients=False))["evidence"][
            "aggregate_sha256"
        ]
    )
    optimizer_digest = str(
        _snapshot_state(optimizer.state_dict())["evidence"]["aggregate_sha256"]
    )
    if (
        model_digest != payload.get("model_state_sha256")
        or optimizer_digest != payload.get("optimizer_state_sha256")
    ):
        raise ContractValidationError("CCAST restored checkpoint state differs")
    assert_rank_digest_consensus(
        model_digest, label="ccast_m2fa_restored_model", device=device
    )
    assert_rank_digest_consensus(
        optimizer_digest, label="ccast_m2fa_restored_optimizer", device=device
    )
    return {
        "restored_completed_optimizer_steps": 1,
        "manifest_sha256": file_sha256(manifest_path),
        "rank_shard_sha256": descriptor["sha256"],
        "restored_model_state_sha256": model_digest,
        "restored_optimizer_state_sha256": optimizer_digest,
    }


def run(arguments: argparse.Namespace) -> Mapping[str, object] | None:
    _require_ccast_runtime()
    if arguments.backend != "nccl" or arguments.device != "cuda":
        raise ContractValidationError("CCAST calibration requires NCCL/CUDA")
    if arguments.precision != "bf16" or not arguments.siglip2_local_files_only:
        raise ContractValidationError("CCAST calibration requires offline BF16 SigLIP2")
    if arguments.component != COMPONENT_ID:
        raise ContractValidationError("CCAST calibration component differs")
    if arguments.phase not in {"save-step-1", "resume-step-1"}:
        raise ContractValidationError("CCAST calibration phase differs")

    git = _git_identity()
    gate = _validate_dataset_gate(arguments.dataset_gate_receipt)
    output_root = arguments.output_root.resolve()
    checkpoint_root = arguments.checkpoint_root.resolve()
    for selected, label in (
        (output_root, "output"),
        (checkpoint_root, "checkpoint"),
    ):
        try:
            selected.relative_to(ROOT.resolve())
        except ValueError as error:
            raise ContractValidationError(
                f"CCAST calibration {label} root must remain inside the repository"
            ) from error

    runtime = initialize_distributed_runtime(
        backend="nccl", device_type="cuda", expected_world_size=WORLD_SIZE
    )
    rank = runtime.topology.rank
    device = runtime.device
    started = time.perf_counter()
    try:
        prepared = _prepare_ccast_component(
            dataset_root=arguments.dataset_root.resolve(),
            reference_root=arguments.reference_root.resolve(),
            rank=rank,
        )
        cpu_forward = _ccast_cpu_forward_inputs(
            prepared, dataset_root=arguments.dataset_root.resolve()
        )
        sample_uid = str(cpu_forward[4])
        samples = all_gather_canonical_json(
            {"rank": rank, "sample_uid": sample_uid}, device=device
        )
        if (
            [int(row["rank"]) for row in samples] != list(range(WORLD_SIZE))
            or len({str(row["sample_uid"]) for row in samples}) != WORLD_SIZE
        ):
            raise ContractValidationError("CCAST calibration samples are not unique")

        seed_reproducibly(M2FA_MODEL_SEED)
        model, camera_identity, construction = _build_model(
            device=device,
            camera_backbone_kind="siglip2",
            siglip2_cache_dir=arguments.siglip2_cache_dir,
            siglip2_local_files_only=True,
            allow_interface_smoke_fallback=False,
        )
        if construction["fallback"]["used"]:
            raise ContractValidationError("CCAST calibration cannot use fallback")
        if any(
            parameter.requires_grad
            for parameter in model.local_encoders.camera.backbone.parameters()
        ):
            raise ContractValidationError("Pinned SigLIP2 must remain frozen")
        model.train()
        adapter = DistributedObjectiveModel(model, _objective_weights(model))
        ddp = DistributedDataParallel(
            adapter,
            **objective_ddp_kwargs(),
            gradient_as_bucket_view=True,
            broadcast_buffers=True,
            device_ids=[runtime.topology.local_rank],
            output_device=runtime.topology.local_rank,
        )
        optimizer = build_adamw(model, OptimizerConfig()).optimizer

        restored: Mapping[str, object] | None = None
        completed_before = 0
        if arguments.phase == "resume-step-1":
            restored = _restore_checkpoint(
                checkpoint_root=checkpoint_root,
                rank=rank,
                device=device,
                git=git,
                model=model,
                optimizer=optimizer,
            )
            completed_before = 1

        optimizer.zero_grad(set_to_none=True)
        forward = _ccast_device_forward(cpu_forward, device)
        loss = ddp(*forward.args, **dict(forward.kwargs))
        synchronize_device(device)
        if not bool(torch.isfinite(loss).item()):
            raise ContractValidationError("CCAST calibration loss is non-finite")
        loss.backward()
        synchronize_device(device)
        gradients = _gradient_summary(model)
        distributed_gradients = distributed_gradient_diagnostics(model)
        if (
            distributed_gradients.nonfinite_parameters
            or distributed_gradients.partially_present_parameters
        ):
            raise ContractValidationError("CCAST calibration gradients diverged")
        optimizer.step()
        synchronize_device(device)

        completed_steps = completed_before + 1
        model_state = _snapshot_state(
            _named_trainable_state(model, gradients=False)
        )["evidence"]
        optimizer_state = _snapshot_state(optimizer.state_dict())["evidence"]
        model_digest = str(model_state["aggregate_sha256"])
        optimizer_digest = str(optimizer_state["aggregate_sha256"])
        assert_rank_digest_consensus(
            model_digest,
            label=f"ccast_m2fa_model_step_{completed_steps}",
            device=device,
        )
        assert_rank_digest_consensus(
            optimizer_digest,
            label=f"ccast_m2fa_optimizer_step_{completed_steps}",
            device=device,
        )

        checkpoint: Mapping[str, object] | None = None
        if arguments.phase == "save-step-1":
            checkpoint = _save_checkpoint(
                checkpoint_root=checkpoint_root,
                rank=rank,
                device=device,
                git=git,
                model=model,
                optimizer=optimizer,
                model_digest=model_digest,
                optimizer_digest=optimizer_digest,
                sample_uid=sample_uid,
            )

        properties = torch.cuda.get_device_properties(device)
        rank_payload = {
            "format_id": FORMAT_ID,
            "policy_id": POLICY_ID,
            "outcome": "pass",
            "phase": arguments.phase,
            "git": dict(git),
            "dataset_gate": dict(gate),
            "rank": rank,
            "topology": runtime.topology.to_dict(),
            "component_id": COMPONENT_ID,
            "sample_uid": sample_uid,
            "completed_optimizer_steps": completed_steps,
            "new_optimizer_updates": 1,
            "loss": float(loss.detach().to(torch.float32).cpu().item()),
            "gradient_summary": dict(gradients),
            "parameter_summary": dict(_post_update_parameter_summary(model)),
            "model_state_sha256": model_digest,
            "optimizer_state_sha256": optimizer_digest,
            "objective_accounting": asdict(adapter.last_accounting),
            "camera_backbone": _json_safe(camera_identity),
            "model_construction": _json_safe(construction),
            "checkpoint": dict(checkpoint) if checkpoint is not None else None,
            "restored_checkpoint": dict(restored) if restored is not None else None,
            "cuda": {
                "device_name": runtime.topology.device_name,
                "device_uuid": runtime.topology.device_uuid,
                "compute_capability": [properties.major, properties.minor],
                "total_memory_bytes": int(properties.total_memory),
                "bf16_supported": torch.cuda.is_bf16_supported(),
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            },
            "transport": {
                "backend": "nccl",
                "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE"),
                "nccl_cumem_enable": os.environ.get("NCCL_CUMEM_ENABLE"),
            },
            "elapsed_seconds": time.perf_counter() - started,
            "raw_dataset_mutation": False,
            "aurora_checkpoint_loaded": False,
            "pretraining_campaign_started": False,
            "full_training_authorized": False,
        }
        gathered = all_gather_canonical_json(rank_payload, device=device)
        if (
            [int(row["rank"]) for row in gathered] != list(range(WORLD_SIZE))
            or len({row["model_state_sha256"] for row in gathered}) != 1
            or len({row["optimizer_state_sha256"] for row in gathered}) != 1
            or any(row["outcome"] != "pass" for row in gathered)
        ):
            raise ContractValidationError("CCAST calibration rank consensus differs")
        rank_binding = _publish_json(
            output_root / f"rank-{rank:05d}.json", rank_payload
        )
        bindings = all_gather_canonical_json(
            {"rank": rank, "binding": rank_binding}, device=device
        )
        global_payload: Mapping[str, object] | None = None
        if rank == 0:
            global_payload = {
                "format_id": FORMAT_ID,
                "policy_id": POLICY_ID,
                "outcome": "pass",
                "phase": arguments.phase,
                "git": dict(git),
                "dataset_gate": dict(gate),
                "world_size": WORLD_SIZE,
                "component_id": COMPONENT_ID,
                "completed_optimizer_steps": completed_steps,
                "new_optimizer_updates": 1,
                "rank_state_consensus": True,
                "rank_bindings": list(bindings),
                "rank_evidence": list(gathered),
                "fresh_process_checkpoint_restore_verified": (
                    arguments.phase == "resume-step-1"
                ),
                "raw_dataset_mutation": False,
                "aurora_checkpoint_loaded": False,
                "pretraining_campaign_started": False,
                "full_training_authorized": False,
            }
            _publish_json(output_root / "global.json", global_payload)
        runtime.barrier()
        global_path = output_root / "global.json"
        assert_rank_digest_consensus(
            file_sha256(global_path),
            label=f"ccast_m2fa_{arguments.phase}_global",
            device=device,
        )
        if rank == 0:
            print(
                "CCAST_M2FA_CALIBRATION_PHASE_PASS "
                + json.dumps(
                    {
                        "phase": arguments.phase,
                        "completed_optimizer_steps": completed_steps,
                        "output": global_path.as_posix(),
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
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--phase", choices=("save-step-1", "resume-step-1"), required=True)
    parser.add_argument("--component", default=COMPONENT_ID)
    parser.add_argument("--device", choices=("cuda",), required=True)
    parser.add_argument("--backend", choices=("nccl",), required=True)
    parser.add_argument("--precision", choices=("bf16",), required=True)
    parser.add_argument("--siglip2-cache-dir", type=Path, required=True)
    parser.add_argument("--siglip2-local-files-only", action="store_true")
    return parser


if __name__ == "__main__":
    run(_parser().parse_args())
