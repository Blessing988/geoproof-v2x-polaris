"""Bounded two-rank active-camera partition-equivalence validation.

This runner is deliberately separate from frozen Milestone 2E.  It proves one
fresh-parameter W2 optimizer step against a same-process canonical two-sample
reference, publishes only JSON evidence, and cannot publish a checkpoint or
start a pretraining campaign.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Mapping, Sequence

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geoproof.contracts.serialization import canonical_json_bytes, file_sha256  # noqa: E402
from geoproof.exceptions import ContractValidationError  # noqa: E402
from geoproof.model_input import move_tensors  # noqa: E402
from geoproof.task_heads.supervision import (  # noqa: E402
    build_physical_task_supervision,
    empty_forecast_query,
)
from geoproof.training.availability import resolve_objective_masks  # noqa: E402
from geoproof.training.camera_eligibility import (  # noqa: E402
    build_camera_eligible_cooperative_batch,
    camera_training_component_policy,
    prepare_camera_eligible_training_component,
)
from geoproof.training.camera_validation import (  # noqa: E402
    load_camera_training_validation_profile,
)
from geoproof.training.distributed import (  # noqa: E402
    CanonicalMicrobatchForward,
    DistributedObjectiveModel,
    objective_ddp_kwargs,
)
from geoproof.training.distributed_runtime import (  # noqa: E402
    all_gather_canonical_json,
    assert_rank_digest_consensus,
    initialize_distributed_runtime,
    synchronize_device,
)
from geoproof.training.optimizer import build_adamw  # noqa: E402
from geoproof.training.provenance import seed_reproducibly  # noqa: E402
from geoproof.training.types import OptimizerConfig, TrainingMaskUnit  # noqa: E402
from geoproof.world_ledger.frame import build_cooperative_ledger_descriptors  # noqa: E402
from tools.validate_camera_training_preflight import (  # noqa: E402
    BASE_SEED,
    CAMERA_EXERCISING_ACTIONS,
    INTENTIONALLY_MASKED_OBJECTIVES,
    MIXTURE_CONFIG,
    OBJECTIVE_CONFIG,
    OWNER_SEED,
    TASK_MATRIX,
    _build_model,
    _git_identity,
    _gradient_summary,
    _json_safe,
    _payload_root,
    _post_update_parameter_summary,
    _validate_predecessor_evidence,
)


FORMAT_ID = "geoproof.camera_training_distributed_validation.v0.1"
POLICY_ID = "w1-b2-vs-w2-b1-full-state-partition-equivalence-v1"
STAGE_ID = "aurora_w2_partition_equivalence"
WORLD_SIZE = 2
ABSOLUTE_TOLERANCE = 1.0e-5
RELATIVE_TOLERANCE = 5.0e-5
RELATIVE_DENOMINATOR_EPSILON = 1.0e-12


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _portable_key(value: object) -> str:
    if isinstance(value, str):
        payload = ["str", value]
    elif isinstance(value, int) and not isinstance(value, bool):
        payload = ["int", value]
    else:
        raise ContractValidationError(
            "Distributed camera state contains an unsupported mapping key"
        )
    return canonical_json_bytes(payload).decode("utf-8")


def _portable_leaf(value: object) -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractValidationError(
                "Distributed camera state contains a non-finite scalar"
            )
        return value
    raise ContractValidationError(
        "Distributed camera state contains an unsupported scalar"
    )


def _raw_tensor_sha256(value: torch.Tensor) -> str:
    flattened = value.detach().contiguous().reshape(-1)
    raw = flattened.view(torch.uint8).cpu().numpy().tobytes(order="C")
    return hashlib.sha256(raw).hexdigest()


def _snapshot_state(value: object) -> Mapping[str, object]:
    """Capture a CPU tensor snapshot plus canonical non-tensor structure."""

    structure: list[Mapping[str, object]] = []
    tensors: dict[str, torch.Tensor] = {}

    def walk(candidate: object, path: tuple[str, ...]) -> None:
        identity = canonical_json_bytes(list(path)).decode("utf-8")
        if isinstance(candidate, torch.Tensor):
            tensor = candidate.detach().contiguous().cpu().clone()
            tensors[identity] = tensor
            structure.append(
                {
                    "path": list(path),
                    "kind": "tensor",
                    "dtype": str(tensor.dtype),
                    "shape": list(tensor.shape),
                }
            )
            return
        if isinstance(candidate, Mapping):
            keyed = sorted(
                ((_portable_key(key), item) for key, item in candidate.items()),
                key=lambda row: row[0],
            )
            if len({key for key, _item in keyed}) != len(keyed):
                raise ContractValidationError(
                    "Distributed camera state mapping keys are ambiguous"
                )
            structure.append(
                {
                    "path": list(path),
                    "kind": "mapping",
                    "keys": [key for key, _item in keyed],
                }
            )
            for key, item in keyed:
                walk(item, (*path, f"key:{key}"))
            return
        if isinstance(candidate, (list, tuple)):
            kind = "tuple" if isinstance(candidate, tuple) else "list"
            structure.append(
                {
                    "path": list(path),
                    "kind": kind,
                    "length": len(candidate),
                }
            )
            for index, item in enumerate(candidate):
                walk(item, (*path, f"index:{index}"))
            return
        structure.append(
            {
                "path": list(path),
                "kind": "scalar",
                "value": _portable_leaf(candidate),
            }
        )

    walk(value, ("root",))
    tensor_rows = [
        {
            "path_identity": identity,
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "element_count": tensor.numel(),
            "raw_sha256": _raw_tensor_sha256(tensor),
        }
        for identity, tensor in sorted(tensors.items())
    ]
    evidence = {
        "scheme": "canonical_structure_and_every_full_raw_tensor_sha256_v1",
        "structure": structure,
        "tensors": tensor_rows,
    }
    return {
        "structure": tuple(structure),
        "tensors": tensors,
        "evidence": {
            **evidence,
            "aggregate_sha256": _canonical_sha256(evidence),
        },
    }


def _named_trainable_state(model: torch.nn.Module, *, gradients: bool) -> object:
    rows: dict[str, object] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        rows[name] = parameter.grad if gradients else parameter
    if not rows:
        raise ContractValidationError("Distributed camera model has no trainables")
    return rows


def _compare_snapshots(
    reference: Mapping[str, object],
    observed: Mapping[str, object],
    *,
    surface: str,
) -> Mapping[str, object]:
    if reference.get("structure") != observed.get("structure"):
        raise ContractValidationError(
            f"Camera partition equivalence {surface} structure differs"
        )
    reference_tensors = reference.get("tensors")
    observed_tensors = observed.get("tensors")
    if not isinstance(reference_tensors, Mapping) or not isinstance(
        observed_tensors, Mapping
    ) or set(reference_tensors) != set(observed_tensors):
        raise ContractValidationError(
            f"Camera partition equivalence {surface} tensor coverage differs"
        )
    maximum_absolute = 0.0
    maximum_relative = 0.0
    violation_count = 0
    element_count = 0
    for identity in sorted(reference_tensors):
        left = reference_tensors[identity]
        right = observed_tensors[identity]
        if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
            raise ContractValidationError(
                f"Camera partition equivalence {surface} snapshot is malformed"
            )
        if left.dtype != right.dtype or left.shape != right.shape:
            raise ContractValidationError(
                f"Camera partition equivalence {surface} tensor metadata differs"
            )
        left_flat = left.reshape(-1)
        right_flat = right.reshape(-1)
        element_count += left_flat.numel()
        if left.is_floating_point():
            for start in range(0, left_flat.numel(), 1_048_576):
                stop = min(start + 1_048_576, left_flat.numel())
                left_chunk = left_flat[start:stop].to(torch.float64)
                right_chunk = right_flat[start:stop].to(torch.float64)
                if not bool(torch.isfinite(left_chunk).all().item()) or not bool(
                    torch.isfinite(right_chunk).all().item()
                ):
                    raise ContractValidationError(
                        f"Camera partition equivalence {surface} has non-finite values"
                    )
                absolute = (left_chunk - right_chunk).abs()
                relative = absolute / torch.maximum(
                    torch.maximum(left_chunk.abs(), right_chunk.abs()),
                    torch.full_like(
                        absolute, RELATIVE_DENOMINATOR_EPSILON
                    ),
                )
                if absolute.numel():
                    maximum_absolute = max(
                        maximum_absolute, float(absolute.max().item())
                    )
                    maximum_relative = max(
                        maximum_relative, float(relative.max().item())
                    )
                    violation_count += int(
                        (
                            (absolute > ABSOLUTE_TOLERANCE)
                            & (relative > RELATIVE_TOLERANCE)
                        )
                        .sum()
                        .item()
                    )
        else:
            violation_count += int((left_flat != right_flat).sum().item())
    if violation_count:
        raise ContractValidationError(
            f"Camera partition equivalence failed for {surface}"
        )
    return {
        "surface": surface,
        "tensor_count": len(reference_tensors),
        "element_count": element_count,
        "maximum_absolute_error": maximum_absolute,
        "maximum_relative_error": maximum_relative,
        "violation_count": violation_count,
        "absolute_tolerance": ABSOLUTE_TOLERANCE,
        "relative_tolerance": RELATIVE_TOLERANCE,
        "passed": True,
    }


def _scalar_errors(left: object, right: object) -> tuple[float, float, int]:
    expected = float(left)
    observed = float(right)
    if not math.isfinite(expected) or not math.isfinite(observed):
        raise ContractValidationError(
            "Camera partition equivalence objective scalar is non-finite"
        )
    absolute = abs(expected - observed)
    relative = absolute / max(
        abs(expected), abs(observed), RELATIVE_DENOMINATOR_EPSILON
    )
    return (
        absolute,
        relative,
        int(
            absolute > ABSOLUTE_TOLERANCE
            and relative > RELATIVE_TOLERANCE
        ),
    )


def _compare_accounting(reference: object, observed: object) -> Mapping[str, object]:
    if set(reference.objectives) != set(observed.objectives):
        raise ContractValidationError(
            "Camera partition equivalence objective coverage differs"
        )
    maximum_absolute = 0.0
    maximum_relative = 0.0
    comparison_count = 0
    violation_count = 0
    for objective_id in sorted(reference.objectives):
        left = reference.objectives[objective_id]
        right = observed.objectives[objective_id]
        for field in (
            "global_valid_count",
            "globally_active",
        ):
            if getattr(left, field) != getattr(right, field):
                raise ContractValidationError(
                    f"Camera partition objective {objective_id} differs for {field}"
                )
        for field in (
            "global_numerator",
            "global_denominator",
            "global_normalized_loss",
            "weighted_loss",
        ):
            errors = _scalar_errors(getattr(left, field), getattr(right, field))
            maximum_absolute = max(maximum_absolute, errors[0])
            maximum_relative = max(maximum_relative, errors[1])
            comparison_count += 1
            violation_count += errors[2]
    total_errors = _scalar_errors(reference.total_loss, observed.total_loss)
    maximum_absolute = max(maximum_absolute, total_errors[0])
    maximum_relative = max(maximum_relative, total_errors[1])
    comparison_count += 1
    violation_count += total_errors[2]
    if violation_count:
        raise ContractValidationError(
            "Camera partition equivalence objective accounting differs"
        )
    return {
        "scalar_comparison_count": comparison_count,
        "maximum_absolute_error": maximum_absolute,
        "maximum_relative_error": maximum_relative,
        "violation_count": violation_count,
        "passed": True,
    }


def _cpu_forward_inputs(
    prepared: object,
    *,
    component_id: str,
    dataset_root: Path,
) -> tuple[object, object, object, object, str]:
    if len(prepared.local_refs) != 1:
        raise ContractValidationError(
            "W2 camera equivalence requires exactly one sample per owner rank"
        )
    reference = prepared.local_refs[0]
    window = prepared.local_rows[reference.sample_uid]
    scene = next(scene for scene in reversed(window.scenes) if scene is not None)
    dataset_id = scene.provenance.dataset.dataset_id
    batch = build_camera_eligible_cooperative_batch(
        prepared,
        dataset_roots={dataset_id: _payload_root(component_id, dataset_root)},
        sample_uids=(reference.sample_uid,),
    )
    descriptors = build_cooperative_ledger_descriptors((window,), batch)
    masks = resolve_objective_masks(
        task_matrix_path=TASK_MATRIX,
        mixture_path=MIXTURE_CONFIG,
        objective_registry_path=OBJECTIVE_CONFIG,
        component_id=component_id,
        split=reference.split,
        sample_uids=(reference.sample_uid,),
        intentionally_masked_objectives=INTENTIONALLY_MASKED_OBJECTIVES,
    )
    supervision = build_physical_task_supervision(
        batch,
        descriptors,
        windows=(window,),
        native_availability=masks.native_availability,
        training_mask=masks.training_mask,
    )
    return (
        batch,
        descriptors,
        supervision,
        empty_forecast_query(batch_size=1),
        reference.sample_uid,
    )


def _device_forward(
    cpu_forward: Sequence[object], device: torch.device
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
            "deterministic_seed": BASE_SEED,
            "bf16": True,
        },
    )


def _objective_weights(model: object) -> Mapping[str, float]:
    return {
        key: value.default_weight
        for key, value in model.objectives.declarations.items()
    }


def _publish_json(path: Path, payload: Mapping[str, object]) -> Mapping[str, object]:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ContractValidationError(
            "Distributed camera evidence must remain inside the repository"
        ) from error
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if resolved.exists():
        raise ContractValidationError(
            "Distributed camera evidence path is immutable"
        )
    complete = dict(payload)
    complete["payload_sha256"] = _canonical_sha256(complete)
    encoded = (
        json.dumps(complete, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    temporary = resolved.with_name(f".{resolved.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, resolved)
    finally:
        temporary.unlink(missing_ok=True)
    reopened = json.loads(resolved.read_text(encoding="utf-8"))
    claimed = reopened.pop("payload_sha256", None)
    if claimed != _canonical_sha256(reopened):
        raise ContractValidationError(
            "Distributed camera evidence failed self-verification"
        )
    return {"raw_sha256": file_sha256(resolved), "payload_sha256": claimed}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--optimizer-steps", type=int, required=True)
    parser.add_argument("--component", default="v2xset_multimodal_train")
    parser.add_argument("--device", choices=("xpu",), required=True)
    parser.add_argument("--backend", choices=("xccl",), required=True)
    parser.add_argument("--precision", choices=("bf16",), required=True)
    parser.add_argument("--camera-backbone", choices=("siglip2",), required=True)
    parser.add_argument("--siglip2-cache-dir", type=Path, required=True)
    parser.add_argument("--siglip2-local-files-only", action="store_true")
    parser.add_argument("--predecessor-evidence", type=Path, required=True)
    return parser


def run(arguments: argparse.Namespace) -> Mapping[str, object] | None:
    profile = load_camera_training_validation_profile()
    stage = profile.require_stage(
        STAGE_ID,
        world_size=WORLD_SIZE,
        optimizer_steps=arguments.optimizer_steps,
    )
    if (
        profile.full_pretraining_allowed
        or stage.world_size != WORLD_SIZE
        or arguments.optimizer_steps != 1
        or arguments.device != "xpu"
        or arguments.backend != "xccl"
        or arguments.precision != "bf16"
        or arguments.camera_backbone != "siglip2"
        or not arguments.siglip2_local_files_only
    ):
        raise ContractValidationError(
            "W2 camera validation requires exact XCCL/XPU BF16 one-step bounds"
        )
    component_policy = camera_training_component_policy(arguments.component)
    if component_policy.camera_action not in CAMERA_EXERCISING_ACTIONS:
        raise ContractValidationError(
            "W2 camera validation must exercise an admitted camera route"
        )
    git = _git_identity()
    predecessor = _validate_predecessor_evidence(
        arguments.predecessor_evidence,
        profile=profile,
        stage_id=STAGE_ID,
        commit_sha=str(git["commit_sha"]),
    )
    runtime = initialize_distributed_runtime(
        backend="xccl", device_type="xpu", expected_world_size=WORLD_SIZE
    )
    rank = runtime.topology.rank
    device = runtime.device
    output_root = arguments.output_root.resolve()
    try:
        output_root.relative_to(ROOT.resolve())
    except ValueError as error:
        runtime.close()
        raise ContractValidationError(
            "W2 camera output root must remain inside the repository"
        ) from error
    started = time.perf_counter()
    try:
        dataset_root = arguments.dataset_root.resolve()
        reference_root = arguments.reference_root.resolve()
        owner_catalogs = tuple(
            prepare_camera_eligible_training_component(
                arguments.component,
                dataset_root=dataset_root,
                reference_root=reference_root,
                rank=owner_rank,
                world_size=WORLD_SIZE,
                required_local_samples=1,
                local_batch_size=1,
                owner_seed=OWNER_SEED,
                mixture_path=MIXTURE_CONFIG,
                allow_uneven_owner_partition=False,
                validation_stage_id=STAGE_ID,
                validation_optimizer_steps=arguments.optimizer_steps,
            )
            for owner_rank in range(WORLD_SIZE)
        )
        cpu_forwards = tuple(
            _cpu_forward_inputs(
                prepared,
                component_id=arguments.component,
                dataset_root=dataset_root,
            )
            for prepared in owner_catalogs
        )
        global_sample_uids = tuple(str(row[4]) for row in cpu_forwards)
        if len(set(global_sample_uids)) != WORLD_SIZE:
            raise ContractValidationError(
                "W2 camera owner partitions selected duplicate samples"
            )
        sample_rows = all_gather_canonical_json(
            {
                "rank": rank,
                "global_sample_uids": list(global_sample_uids),
                "local_sample_uid": global_sample_uids[rank],
            },
            device=device,
        )
        if any(
            row["global_sample_uids"] != list(global_sample_uids)
            or row["local_sample_uid"] != global_sample_uids[index]
            for index, row in enumerate(sample_rows)
        ):
            raise ContractValidationError(
                "W2 camera sample partition differs across ranks"
            )

        singleton_groups = tuple(
            dist.new_group(ranks=[owner_rank], backend="xccl")
            for owner_rank in range(WORLD_SIZE)
        )
        local_group = singleton_groups[rank]

        seed_reproducibly(BASE_SEED)
        reference_model, camera_identity, construction = _build_model(
            device=device,
            camera_backbone_kind="siglip2",
            siglip2_cache_dir=arguments.siglip2_cache_dir,
            siglip2_local_files_only=True,
            allow_interface_smoke_fallback=False,
        )
        if construction["fallback"]["used"]:
            raise ContractValidationError(
                "W2 camera reference cannot use a backbone fallback"
            )
        if any(
            parameter.requires_grad
            for parameter in reference_model.local_encoders.camera.backbone.parameters()
        ):
            raise ContractValidationError("Pinned SigLIP2 must remain frozen")
        reference_model.eval()
        reference_adapter = DistributedObjectiveModel(
            reference_model,
            _objective_weights(reference_model),
            process_group=local_group,
        )
        reference_optimizer = build_adamw(
            reference_model, OptimizerConfig()
        ).optimizer
        reference_optimizer.zero_grad(set_to_none=True)
        reference_microbatches = tuple(
            _device_forward(row, device) for row in cpu_forwards
        )
        reference_loss = reference_adapter(
            canonical_microbatches=reference_microbatches
        )
        synchronize_device(device)
        if not bool(torch.isfinite(reference_loss).item()):
            raise ContractValidationError("W1-B2 reference loss is non-finite")
        reference_loss.backward()
        synchronize_device(device)
        reference_gradient_summary = _gradient_summary(reference_model)
        reference_gradients = _snapshot_state(
            _named_trainable_state(reference_model, gradients=True)
        )
        reference_accounting = reference_adapter.last_accounting
        reference_optimizer.step()
        synchronize_device(device)
        reference_parameter_summary = _post_update_parameter_summary(
            reference_model
        )
        reference_parameters = _snapshot_state(
            _named_trainable_state(reference_model, gradients=False)
        )
        reference_optimizer_state = _snapshot_state(
            reference_optimizer.state_dict()
        )
        reference_loss_value = float(
            reference_loss.detach().to(torch.float32).cpu().item()
        )
        del reference_loss
        del reference_microbatches
        del reference_optimizer
        del reference_adapter
        del reference_model
        torch.xpu.empty_cache()
        runtime.barrier()

        seed_reproducibly(BASE_SEED)
        model, observed_camera_identity, observed_construction = _build_model(
            device=device,
            camera_backbone_kind="siglip2",
            siglip2_cache_dir=arguments.siglip2_cache_dir,
            siglip2_local_files_only=True,
            allow_interface_smoke_fallback=False,
        )
        if (
            observed_camera_identity != camera_identity
            or observed_construction != construction
        ):
            raise ContractValidationError(
                "W2 camera reference and observed model construction differ"
            )
        model.eval()
        adapter = DistributedObjectiveModel(model, _objective_weights(model))
        ddp_kwargs: dict[str, object] = {
            **objective_ddp_kwargs(),
            "gradient_as_bucket_view": True,
            "broadcast_buffers": True,
            "device_ids": [runtime.topology.local_rank],
            "output_device": runtime.topology.local_rank,
        }
        ddp = DistributedDataParallel(adapter, **ddp_kwargs)
        optimizer = build_adamw(model, OptimizerConfig()).optimizer
        initial_parameters = _snapshot_state(
            _named_trainable_state(model, gradients=False)
        )
        assert_rank_digest_consensus(
            str(initial_parameters["evidence"]["aggregate_sha256"]),
            label="camera_w2_initial_parameters",
            device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        local_forward = _device_forward(cpu_forwards[rank], device)
        observed_loss = ddp(*local_forward.args, **dict(local_forward.kwargs))
        synchronize_device(device)
        if not bool(torch.isfinite(observed_loss).item()):
            raise ContractValidationError("W2 distributed loss is non-finite")
        observed_loss.backward()
        synchronize_device(device)
        observed_gradient_summary = _gradient_summary(model)
        observed_gradients = _snapshot_state(
            _named_trainable_state(model, gradients=True)
        )
        observed_accounting = adapter.last_accounting
        optimizer.step()
        synchronize_device(device)
        observed_parameter_summary = _post_update_parameter_summary(model)
        observed_parameters = _snapshot_state(
            _named_trainable_state(model, gradients=False)
        )
        observed_optimizer_state = _snapshot_state(optimizer.state_dict())
        observed_loss_value = float(
            observed_loss.detach().to(torch.float32).cpu().item()
        )

        comparisons = {
            "gradients": _compare_snapshots(
                reference_gradients, observed_gradients, surface="gradients"
            ),
            "parameters": _compare_snapshots(
                reference_parameters, observed_parameters, surface="parameters"
            ),
            "optimizer": _compare_snapshots(
                reference_optimizer_state,
                observed_optimizer_state,
                surface="optimizer",
            ),
            "objective_accounting": _compare_accounting(
                reference_accounting, observed_accounting
            ),
        }
        loss_errors = _scalar_errors(reference_loss_value, observed_loss_value)
        if loss_errors[2]:
            raise ContractValidationError(
                "W1-B2 and W2-B1 camera total losses differ"
            )
        comparisons["total_loss"] = {
            "reference": reference_loss_value,
            "observed": observed_loss_value,
            "absolute_error": loss_errors[0],
            "relative_error": loss_errors[1],
            "violation_count": loss_errors[2],
            "passed": True,
        }
        observed_digests = {
            surface: str(snapshot["evidence"]["aggregate_sha256"])
            for surface, snapshot in (
                ("gradients", observed_gradients),
                ("parameters", observed_parameters),
                ("optimizer", observed_optimizer_state),
            )
        }
        reference_digests = {
            surface: str(snapshot["evidence"]["aggregate_sha256"])
            for surface, snapshot in (
                ("gradients", reference_gradients),
                ("parameters", reference_parameters),
                ("optimizer", reference_optimizer_state),
            )
        }
        for surface, digest in observed_digests.items():
            assert_rank_digest_consensus(
                digest, label=f"camera_w2_{surface}", device=device
            )

        rank_payload: dict[str, object] = {
            "format_id": FORMAT_ID,
            "policy_id": POLICY_ID,
            "outcome": "pass",
            "git": dict(git),
            "validation_profile": profile.evidence_payload(),
            "selected_stage": {
                "stage_id": stage.stage_id,
                "world_size": stage.world_size,
                "optimizer_steps": arguments.optimizer_steps,
            },
            "predecessor_evidence": predecessor,
            "rank": rank,
            "topology": runtime.topology.to_dict(),
            "component_id": arguments.component,
            "global_sample_uids": list(global_sample_uids),
            "local_sample_uid": global_sample_uids[rank],
            "model_mode_policy": (
                "equivalence_only_eval_no_dropout_with_gradients_v1"
            ),
            "camera_backbone": _json_safe(camera_identity),
            "model_construction": _json_safe(construction),
            "reference_loss": reference_loss_value,
            "observed_loss": observed_loss_value,
            "reference_gradient_summary": dict(reference_gradient_summary),
            "observed_gradient_summary": dict(observed_gradient_summary),
            "reference_parameter_summary": dict(reference_parameter_summary),
            "observed_parameter_summary": dict(observed_parameter_summary),
            "reference_full_state_digests": reference_digests,
            "observed_full_state_digests": observed_digests,
            "comparisons": comparisons,
            "reference_objective_accounting": asdict(reference_accounting),
            "observed_objective_accounting": asdict(observed_accounting),
            "elapsed_seconds": time.perf_counter() - started,
            "pretraining_campaign_started": False,
            "checkpoint_published": False,
            "legacy_checkpoint_loaded": False,
            "full_pretraining_allowed": False,
        }
        gathered = all_gather_canonical_json(rank_payload, device=device)
        if tuple(int(row["rank"]) for row in gathered) != tuple(range(WORLD_SIZE)):
            raise ContractValidationError("W2 camera rank evidence is incomplete")
        if any(
            row["outcome"] != "pass"
            or row["observed_full_state_digests"] != observed_digests
            or row["global_sample_uids"] != list(global_sample_uids)
            or row["pretraining_campaign_started"] is not False
            or row["checkpoint_published"] is not False
            for row in gathered
        ):
            raise ContractValidationError(
                "W2 camera rank evidence lacks exact consensus"
            )
        rank_binding = _publish_json(
            output_root / f"rank-{rank:05d}.json", rank_payload
        )
        binding_rows = all_gather_canonical_json(
            {"rank": rank, "binding": rank_binding}, device=device
        )
        global_payload: Mapping[str, object] | None = None
        if rank == 0:
            global_payload = {
                "format_id": FORMAT_ID,
                "policy_id": POLICY_ID,
                "outcome": "pass",
                "git": dict(git),
                "validation_profile": profile.evidence_payload(),
                "selected_stage": rank_payload["selected_stage"],
                "predecessor_evidence": predecessor,
                "component_id": arguments.component,
                "global_sample_uids": list(global_sample_uids),
                "rank_count": WORLD_SIZE,
                "rank_bindings": list(binding_rows),
                "rank_evidence": list(gathered),
                "full_tensor_surfaces_compared": [
                    "gradients",
                    "parameters",
                    "optimizer",
                ],
                "objective_accounting_compared": True,
                "rank_state_consensus": True,
                "elapsed_seconds_maximum": max(
                    float(row["elapsed_seconds"]) for row in gathered
                ),
                "pretraining_campaign_started": False,
                "checkpoint_published": False,
                "legacy_checkpoint_loaded": False,
                "full_pretraining_allowed": False,
            }
            _publish_json(output_root / "global.json", global_payload)
        runtime.barrier()
        global_path = output_root / "global.json"
        if not global_path.is_file():
            raise ContractValidationError("W2 camera global evidence is missing")
        assert_rank_digest_consensus(
            file_sha256(global_path),
            label="camera_w2_global_evidence_file",
            device=device,
        )
        if rank == 0:
            print(
                "CAMERA_TRAINING_W2_PARTITION_EQUIVALENCE_PASS "
                + json.dumps(
                    {
                        "output": str(global_path),
                        "world_size": WORLD_SIZE,
                        "optimizer_steps": arguments.optimizer_steps,
                        "global_sample_uids": list(global_sample_uids),
                        "pretraining_campaign_started": False,
                        "checkpoint_published": False,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        return global_payload
    finally:
        runtime.close()


def main() -> None:
    run(_parser().parse_args())


if __name__ == "__main__":
    main()
