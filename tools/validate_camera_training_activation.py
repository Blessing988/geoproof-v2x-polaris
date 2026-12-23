"""Bounded twelve-rank active-camera training activation preflight.

This runner is deliberately separate from frozen Milestone 2E and from the
one-step W2 partition-equivalence proof.  It executes exactly three fresh-
parameter DDP optimizer steps on twelve Aurora XPU ranks, publishes JSON
evidence only, and has no checkpoint or pretraining entry point.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Mapping, Sequence

import torch
from torch.nn.parallel import DistributedDataParallel


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geoproof.contracts.serialization import file_sha256  # noqa: E402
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
    DEFAULT_CAMERA_TRAINING_VALIDATION_PATH,
    load_camera_training_validation_profile,
)
from geoproof.training.distributed import (  # noqa: E402
    DistributedObjectiveModel,
    distributed_gradient_diagnostics,
    objective_ddp_kwargs,
)
from geoproof.training.distributed_runtime import (  # noqa: E402
    all_gather_canonical_json,
    assert_rank_digest_consensus,
    ddp_logging_data,
    initialize_distributed_runtime,
    synchronize_device,
)
from geoproof.training.optimizer import build_adamw  # noqa: E402
from geoproof.training.provenance import seed_reproducibly  # noqa: E402
from geoproof.training.types import OptimizerConfig, TrainingMaskUnit  # noqa: E402
from geoproof.world_ledger.frame import build_cooperative_ledger_descriptors  # noqa: E402
from tools.validate_camera_training_distributed import (  # noqa: E402
    FORMAT_ID as W2_FORMAT_ID,
    POLICY_ID as W2_POLICY_ID,
    STAGE_ID as W2_STAGE_ID,
    _canonical_sha256,
    _named_trainable_state,
    _objective_weights,
    _publish_json,
    _snapshot_state,
)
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
)


FORMAT_ID = "geoproof.camera_training_activation_preflight.v0.2"
POLICY_ID = "fresh-w12-three-step-camera-activation-no-checkpoint-v2"
STAGE_ID = "aurora_w12_activation_preflight"
WORLD_SIZE = 12
OPTIMIZER_STEPS = 3
REQUIRED_ACTIVE_OBJECTIVES = frozenset({"cross_modal_local_consistency"})
W12_COMPONENT_ID = "v2xset_multimodal_train"
# The frozen M2E owner seed leaves rank 5 empty for the 32-sequence V2XSet
# train population at W12.  This validation-only seed is the first seed at or
# above that frozen seed whose exact production partition gives every rank at
# least one sequence and at least three native rows.  It does not change M2E,
# checkpoint ownership, or production-training ownership.
W12_OWNER_SEED = 8_102_031
W12_SUPERSEDED_OWNER_SEED = OWNER_SEED
W12_EXPECTED_OWNER_SEQUENCE_COUNTS = (1, 3, 2, 3, 1, 2, 4, 4, 3, 3, 2, 4)
W12_EXPECTED_OWNER_NATIVE_ROW_COUNTS = (
    103,
    401,
    176,
    441,
    68,
    301,
    1325,
    675,
    899,
    379,
    148,
    1307,
)


def _validate_w12_rank_sample_rows(
    rows: Sequence[Mapping[str, object]],
) -> list[str]:
    """Validate the exact frozen W12 owner partition and sample surface."""

    if len(rows) != WORLD_SIZE:
        raise ContractValidationError("W12 camera rank sample evidence is incomplete")
    expected_fields = {
        "rank",
        "component_id",
        "owner_seed",
        "owner_sequence_count",
        "owner_native_row_count",
        "sample_uids",
    }
    global_sample_uids: list[str] = []
    for expected_rank, row in enumerate(rows):
        if not isinstance(row, Mapping) or set(row) != expected_fields:
            raise ContractValidationError(
                "W12 camera rank owner evidence fields differ"
            )
        sample_uids = row["sample_uids"]
        if (
            row["rank"] != expected_rank
            or row["component_id"] != W12_COMPONENT_ID
            or row["owner_seed"] != W12_OWNER_SEED
            or row["owner_sequence_count"]
            != W12_EXPECTED_OWNER_SEQUENCE_COUNTS[expected_rank]
            or row["owner_native_row_count"]
            != W12_EXPECTED_OWNER_NATIVE_ROW_COUNTS[expected_rank]
            or not isinstance(sample_uids, list)
            or len(sample_uids) != OPTIMIZER_STEPS
            or any(not isinstance(uid, str) or not uid for uid in sample_uids)
        ):
            raise ContractValidationError(
                "W12 camera owner partition differs from the audited population"
            )
        global_sample_uids.extend(sample_uids)
    if (
        len(global_sample_uids) != WORLD_SIZE * OPTIMIZER_STEPS
        or len(set(global_sample_uids)) != len(global_sample_uids)
    ):
        raise ContractValidationError(
            "W12 camera owner partitions are incomplete or duplicate"
        )
    return global_sample_uids


def _validate_w2_predecessor(
    path: Path,
    *,
    profile: object,
    commit_sha: str,
    root: Path = ROOT,
) -> Mapping[str, object]:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise ContractValidationError(
            "W12 camera predecessor must remain inside the repository"
        ) from error
    if not resolved.is_file():
        raise ContractValidationError("W12 camera predecessor evidence is missing")
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(
            "W12 camera predecessor is not valid JSON"
        ) from error
    if not isinstance(raw, Mapping):
        raise ContractValidationError("W12 camera predecessor must be a JSON object")
    payload = dict(raw)
    claimed = payload.pop("payload_sha256", None)
    selected = payload.get("selected_stage")
    validation_profile = payload.get("validation_profile")
    git = payload.get("git")
    if (
        not isinstance(claimed, str)
        or claimed != _canonical_sha256(payload)
        or payload.get("format_id") != W2_FORMAT_ID
        or payload.get("policy_id") != W2_POLICY_ID
        or payload.get("outcome") != "pass"
        or not isinstance(selected, Mapping)
        or selected.get("stage_id") != W2_STAGE_ID
        or selected.get("world_size") != 2
        or not isinstance(selected.get("optimizer_steps"), int)
        or not isinstance(validation_profile, Mapping)
        or validation_profile.get("camera_training_validation_profile_sha256")
        != profile.canonical_json_sha256
        or not isinstance(git, Mapping)
        or git.get("commit_sha") != commit_sha
        or git.get("tracked_worktree_clean") is not True
        or payload.get("pretraining_campaign_started") is not False
        or payload.get("checkpoint_published") is not False
        or payload.get("legacy_checkpoint_loaded") is not False
        or payload.get("full_pretraining_allowed") is not False
    ):
        raise ContractValidationError("W12 camera predecessor contract differs")
    profile.require_stage(
        W2_STAGE_ID,
        world_size=2,
        optimizer_steps=selected["optimizer_steps"],
    )
    return {
        "repository_relative_path": relative,
        "raw_sha256": file_sha256(resolved),
        "payload_sha256": claimed,
        "stage_id": W2_STAGE_ID,
        "git_commit_sha": commit_sha,
    }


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


def _compact_full_state_evidence(value: object) -> Mapping[str, object]:
    evidence = _snapshot_state(value)["evidence"]
    tensors = evidence.get("tensors")
    structure = evidence.get("structure")
    if not isinstance(tensors, list) or not isinstance(structure, list):
        raise ContractValidationError("W12 full-state evidence is malformed")
    return {
        "scheme": evidence["scheme"],
        "aggregate_sha256": evidence["aggregate_sha256"],
        "tensor_count": len(tensors),
        "structure_row_count": len(structure),
    }


def _objective_rows(accounting: object) -> Mapping[str, object]:
    objectives = getattr(accounting, "objectives", None)
    if not isinstance(objectives, Mapping):
        raise ContractValidationError("W12 objective accounting is unavailable")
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


def _forward_inputs(
    prepared: object,
    *,
    reference: object,
    component_id: str,
    dataset_root: Path,
    device: torch.device,
    deterministic_seed: int,
) -> tuple[tuple[object, ...], Mapping[str, object], Mapping[str, object]]:
    sample_uid = str(reference.sample_uid)
    window = prepared.local_rows[sample_uid]
    scene = next(scene for scene in reversed(window.scenes) if scene is not None)
    dataset_id = scene.provenance.dataset.dataset_id
    batch = build_camera_eligible_cooperative_batch(
        prepared,
        dataset_roots={dataset_id: _payload_root(component_id, dataset_root)},
        sample_uids=(sample_uid,),
    )
    descriptors = build_cooperative_ledger_descriptors((window,), batch)
    masks = resolve_objective_masks(
        task_matrix_path=TASK_MATRIX,
        mixture_path=MIXTURE_CONFIG,
        objective_registry_path=OBJECTIVE_CONFIG,
        component_id=component_id,
        split=reference.split,
        sample_uids=(sample_uid,),
        intentionally_masked_objectives=INTENTIONALLY_MASKED_OBJECTIVES,
    )
    supervision = build_physical_task_supervision(
        batch,
        descriptors,
        windows=(window,),
        native_availability=masks.native_availability,
        training_mask=masks.training_mask,
    )
    args = (
        move_tensors(batch, device),
        descriptors,
        move_tensors(supervision, device),
        move_tensors(empty_forecast_query(batch_size=1), device),
    )
    kwargs = {
        "prior": None,
        "ordinal_cross_call_proofs": (),
        "mask_unit": TrainingMaskUnit.EVIDENCE_TOKEN,
        "mask_fraction": 0.25,
        "deterministic_seed": deterministic_seed,
        "bf16": True,
    }
    identity = {
        "sample_uid": sample_uid,
        "batch_uid": batch.identity.batch_uid,
        "model_input_interface_version": batch.identity.interface_version,
        "preprocessing_policy_id": batch.identity.preprocessing_policy_id,
    }
    return args, kwargs, identity


def run(arguments: argparse.Namespace) -> Mapping[str, object] | None:
    profile = load_camera_training_validation_profile()
    stage = profile.require_stage(
        STAGE_ID,
        world_size=WORLD_SIZE,
        optimizer_steps=arguments.optimizer_steps,
    )
    if (
        profile.full_pretraining_allowed
        or arguments.optimizer_steps != OPTIMIZER_STEPS
        or stage.world_size != WORLD_SIZE
        or arguments.device != "xpu"
        or arguments.backend != "xccl"
        or arguments.precision != "bf16"
        or arguments.camera_backbone != "siglip2"
        or not arguments.siglip2_local_files_only
    ):
        raise ContractValidationError(
            "W12 camera activation requires exact XCCL/XPU BF16 three-step bounds"
        )
    if arguments.component != W12_COMPONENT_ID:
        raise ContractValidationError(
            "W12 camera activation component differs from the audited owner partition"
        )
    component_policy = camera_training_component_policy(arguments.component)
    if component_policy.camera_action not in CAMERA_EXERCISING_ACTIONS:
        raise ContractValidationError(
            "W12 camera activation must exercise an admitted camera route"
        )
    git = _git_identity()
    predecessor = _validate_w2_predecessor(
        arguments.predecessor_evidence,
        profile=profile,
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
            "W12 camera output root must remain inside the repository"
        ) from error

    started = time.perf_counter()
    try:
        dataset_root = arguments.dataset_root.resolve()
        reference_root = arguments.reference_root.resolve()
        prepared = prepare_camera_eligible_training_component(
            arguments.component,
            dataset_root=dataset_root,
            reference_root=reference_root,
            rank=rank,
            world_size=WORLD_SIZE,
            required_local_samples=OPTIMIZER_STEPS,
            local_batch_size=1,
            owner_seed=W12_OWNER_SEED,
            mixture_path=MIXTURE_CONFIG,
            allow_uneven_owner_partition=False,
            validation_stage_id=STAGE_ID,
            validation_optimizer_steps=OPTIMIZER_STEPS,
        )
        references = tuple(prepared.local_refs[:OPTIMIZER_STEPS])
        if len(references) != OPTIMIZER_STEPS:
            raise ContractValidationError(
                "W12 camera catalog lacks three samples on every rank"
            )
        local_sample_uids = [str(reference.sample_uid) for reference in references]
        preparation = dict(prepared.preparation)
        owner_sequence_count = preparation.get(
            "owner_train_native_sequence_count"
        )
        owner_native_row_count = preparation.get("owner_train_native_row_count")
        if (
            isinstance(owner_sequence_count, bool)
            or not isinstance(owner_sequence_count, int)
            or isinstance(owner_native_row_count, bool)
            or not isinstance(owner_native_row_count, int)
        ):
            raise ContractValidationError(
                "W12 camera catalog owner evidence is unavailable"
            )
        sample_rows = all_gather_canonical_json(
            {
                "rank": rank,
                "component_id": arguments.component,
                "owner_seed": W12_OWNER_SEED,
                "owner_sequence_count": owner_sequence_count,
                "owner_native_row_count": owner_native_row_count,
                "sample_uids": local_sample_uids,
            },
            device=device,
        )
        global_sample_uids = _validate_w12_rank_sample_rows(sample_rows)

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
            raise ContractValidationError("W12 camera activation cannot use fallback")
        if any(
            parameter.requires_grad
            for parameter in model.local_encoders.camera.backbone.parameters()
        ):
            raise ContractValidationError("Pinned SigLIP2 must remain frozen")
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

        initial_state = _compact_full_state_evidence(
            _named_trainable_state(model, gradients=False)
        )
        assert_rank_digest_consensus(
            str(initial_state["aggregate_sha256"]),
            label="camera_w12_initial_trainable_state",
            device=device,
        )
        step_rows: list[Mapping[str, object]] = []
        cumulative_active: set[str] = set()
        for step_index, reference in enumerate(references):
            optimizer.zero_grad(set_to_none=True)
            forward_args, forward_kwargs, identity = _forward_inputs(
                prepared,
                reference=reference,
                component_id=arguments.component,
                dataset_root=dataset_root,
                device=device,
                deterministic_seed=BASE_SEED + step_index,
            )
            loss = ddp(*forward_args, **dict(forward_kwargs))
            synchronize_device(device)
            if not bool(torch.isfinite(loss).item()):
                raise ContractValidationError("W12 camera activation loss is non-finite")
            loss.backward()
            synchronize_device(device)
            gradients = _gradient_summary(model)
            diagnostics = distributed_gradient_diagnostics(model)
            if diagnostics.nonfinite_parameters or diagnostics.partially_present_parameters:
                raise ContractValidationError(
                    "W12 camera activation gradient ranks are inconsistent"
                )
            accounting = adapter.last_accounting
            objectives = _objective_rows(accounting)
            active = {
                objective_id
                for objective_id, row in objectives.items()
                if row["globally_active"] is True
            }
            cumulative_active.update(active)
            optimizer.step()
            synchronize_device(device)
            parameters = _post_update_parameter_summary(model)
            parameter_state = _compact_full_state_evidence(
                _named_trainable_state(model, gradients=False)
            )
            assert_rank_digest_consensus(
                str(parameter_state["aggregate_sha256"]),
                label=f"camera_w12_step_{step_index + 1}_trainable_state",
                device=device,
            )
            step_rows.append(
                {
                    "optimizer_step": step_index + 1,
                    **identity,
                    "total_loss": float(loss.detach().to(torch.float32).cpu().item()),
                    "active_objective_ids": sorted(active),
                    "objective_accounting": objectives,
                    "gradients": dict(gradients),
                    "gradient_diagnostics": {
                        "globally_unused_parameter_count": len(
                            diagnostics.globally_unused_parameters
                        ),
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
                    "post_update_parameters": dict(parameters),
                    "post_update_trainable_state": dict(parameter_state),
                }
            )

        if not REQUIRED_ACTIVE_OBJECTIVES.issubset(cumulative_active):
            raise ContractValidationError(
                "W12 camera activation did not expose required camera objectives"
            )
        final_trainable_state = _compact_full_state_evidence(
            _named_trainable_state(model, gradients=False)
        )
        final_optimizer_state = _compact_full_state_evidence(optimizer.state_dict())
        assert_rank_digest_consensus(
            str(final_trainable_state["aggregate_sha256"]),
            label="camera_w12_final_trainable_state",
            device=device,
        )
        assert_rank_digest_consensus(
            str(final_optimizer_state["aggregate_sha256"]),
            label="camera_w12_final_optimizer_state",
            device=device,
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
                "optimizer_steps": OPTIMIZER_STEPS,
            },
            "predecessor_evidence": predecessor,
            "rank": rank,
            "topology": runtime.topology.to_dict(),
            "component_id": arguments.component,
            "owner_partition": {
                "owner_seed": W12_OWNER_SEED,
                "superseded_owner_seed": W12_SUPERSEDED_OWNER_SEED,
                "owner_sequence_count": owner_sequence_count,
                "owner_native_row_count": owner_native_row_count,
                "expected_owner_sequence_count": (
                    W12_EXPECTED_OWNER_SEQUENCE_COUNTS[rank]
                ),
                "expected_owner_native_row_count": (
                    W12_EXPECTED_OWNER_NATIVE_ROW_COUNTS[rank]
                ),
            },
            "local_sample_uids": local_sample_uids,
            "global_sample_uid_count": len(global_sample_uids),
            "camera_backbone": _json_safe(camera_identity),
            "model_construction": _json_safe(construction),
            "required_active_objectives": sorted(REQUIRED_ACTIVE_OBJECTIVES),
            "cumulative_active_objective_ids": sorted(cumulative_active),
            "initial_trainable_state": dict(initial_state),
            "final_trainable_state": dict(final_trainable_state),
            "final_optimizer_state": dict(final_optimizer_state),
            "steps": step_rows,
            "ddp_logging": ddp_logging_data(ddp),
            "elapsed_seconds": time.perf_counter() - started,
            "pretraining_campaign_started": False,
            "checkpoint_published": False,
            "legacy_checkpoint_loaded": False,
            "full_pretraining_allowed": False,
            "source_sha256": {
                path.relative_to(ROOT).as_posix(): file_sha256(path)
                for path in (
                    DEFAULT_CAMERA_TRAINING_VALIDATION_PATH,
                    ROOT
                    / "configs/training/geoproof_camera_training_eligibility_v0_1.yaml",
                    ROOT / "tools/validate_camera_training_distributed.py",
                    ROOT / "jobs/aurora/camera_training_validation_w12.pbs",
                    Path(__file__).resolve(),
                )
            },
        }
        gathered = all_gather_canonical_json(rank_payload, device=device)
        if (
            [int(row["rank"]) for row in gathered] != list(range(WORLD_SIZE))
            or any(row["outcome"] != "pass" for row in gathered)
            or len(
                {
                    row["final_trainable_state"]["aggregate_sha256"]
                    for row in gathered
                }
            )
            != 1
            or len(
                {
                    row["final_optimizer_state"]["aggregate_sha256"]
                    for row in gathered
                }
            )
            != 1
        ):
            raise ContractValidationError("W12 camera rank evidence lacks consensus")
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
                "owner_partition": {
                    "owner_seed": W12_OWNER_SEED,
                    "superseded_owner_seed": W12_SUPERSEDED_OWNER_SEED,
                    "owner_sequence_counts_by_rank": list(
                        W12_EXPECTED_OWNER_SEQUENCE_COUNTS
                    ),
                    "owner_native_row_counts_by_rank": list(
                        W12_EXPECTED_OWNER_NATIVE_ROW_COUNTS
                    ),
                    "minimum_owner_sequence_count": min(
                        W12_EXPECTED_OWNER_SEQUENCE_COUNTS
                    ),
                    "minimum_owner_native_row_count": min(
                        W12_EXPECTED_OWNER_NATIVE_ROW_COUNTS
                    ),
                },
                "rank_count": WORLD_SIZE,
                "optimizer_steps": OPTIMIZER_STEPS,
                "global_sample_uid_count": len(global_sample_uids),
                "global_sample_uids_sha256": hashlib.sha256(
                    json.dumps(
                        global_sample_uids,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest(),
                "rank_bindings": list(binding_rows),
                "rank_evidence": list(gathered),
                "required_active_objectives": sorted(REQUIRED_ACTIVE_OBJECTIVES),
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
            raise ContractValidationError("W12 camera global evidence is missing")
        assert_rank_digest_consensus(
            file_sha256(global_path),
            label="camera_w12_global_evidence_file",
            device=device,
        )
        if rank == 0:
            print(
                "CAMERA_TRAINING_W12_ACTIVATION_PREFLIGHT_PASS "
                + json.dumps(
                    {
                        "output": str(global_path),
                        "world_size": WORLD_SIZE,
                        "optimizer_steps": OPTIMIZER_STEPS,
                        "global_sample_uid_count": len(global_sample_uids),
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
