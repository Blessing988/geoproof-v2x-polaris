"""Bounded active-camera training preflight.

This is intentionally separate from the frozen Milestone 2E runner.  It runs
only a profile-authorized validation stage on a fresh model, publishes no
checkpoint, and never starts a pretraining campaign.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Mapping

import torch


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
    DEFAULT_CAMERA_TRAINING_VALIDATION_PATH,
    load_camera_training_validation_profile,
)
from geoproof.training.distributed_runtime import synchronize_device  # noqa: E402
from geoproof.training.optimizer import build_adamw  # noqa: E402
from geoproof.training.provenance import seed_reproducibly  # noqa: E402
from geoproof.training.types import OptimizerConfig, TrainingMaskUnit  # noqa: E402
from geoproof.world_ledger.frame import build_cooperative_ledger_descriptors  # noqa: E402
from tools.measure_m2d_training_profiles import _build_model, _json_safe  # noqa: E402


TASK_MATRIX = ROOT / "configs/training/geoproof_task_availability_v0_1.yaml"
MIXTURE_CONFIG = ROOT / "configs/training/geoproof_dataset_mixture_v0_1.yaml"
OBJECTIVE_CONFIG = (
    ROOT / "configs/training/geoproof_pretraining_objectives_v0_1.yaml"
)
OWNER_SEED = 8_102_026
BASE_SEED = 2_026
INTENTIONALLY_MASKED_OBJECTIVES = (
    "masked_evidence_reconstruction",
    "full_partial_world_consistency",
)
FORMAT_ID = "geoproof.camera_training_preflight.v0.1"
POLICY_ID = "fresh-validation-only-no-checkpoint-no-pretraining-v1"
CAMERA_EXERCISING_ACTIONS = frozenset(
    {
        "include_pinhole_ready",
        "include_qa_accepted_dair_full_subset",
        "include_qa_accepted_se3_subset",
        "include_qa_accepted_tumtraf_direct_p_subset",
    }
)


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _git_identity() -> Mapping[str, object]:
    commit = subprocess.run(
        ["git", "-c", f"safe.directory={ROOT.as_posix()}", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    tracked_dirty = subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={ROOT.as_posix()}",
            "diff-index",
            "--quiet",
            "HEAD",
            "--",
        ],
        cwd=ROOT,
        check=False,
    ).returncode
    if len(commit) != 40 or tracked_dirty != 0:
        raise ContractValidationError(
            "Camera-training preflight requires a clean tracked Git candidate"
        )
    return {"commit_sha": commit, "tracked_worktree_clean": True}


def _payload_root(component_id: str, dataset_root: Path) -> Path:
    if component_id == "v2xset_multimodal_train":
        return dataset_root / "V2XSet"
    if component_id == "opv2v_multimodal_train":
        return dataset_root / "OPV2V"
    if component_id == "v2v4real_lidar_train":
        return dataset_root / "V2V4Real"
    if component_id.startswith("v2x_real_"):
        return dataset_root / "V2X-Real-Lidar-Cameras"
    if component_id.startswith("dair_c_"):
        return dataset_root / "DAIR-V2X/DAIR-V2X-C/Full Dataset (train&val)"
    if component_id == "dair_i_multimodal_train":
        return dataset_root / "DAIR-V2X/DAIR-V2X-I/Full Dataset (train&val)"
    if component_id == "dair_v_multimodal_train":
        return dataset_root / "DAIR-V2X/DAIR-V2X-V/Full Dataset (train&val)"
    if component_id == "spd_multimodal_train":
        return (
            dataset_root
            / "V2X-Seq/Sequential-Perception-Dataset/Full Dataset (train & val)"
        )
    if component_id == "tumtraf_multimodal_train":
        return dataset_root / "TUMTraf-V2X"
    raise ContractValidationError(
        f"Camera preflight has no physical payload root for {component_id!r}"
    )


def _gradient_summary(model: torch.nn.Module) -> Mapping[str, object]:
    trainable = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    materialized = [
        (name, parameter.grad)
        for name, parameter in trainable
        if parameter.grad is not None
    ]
    nonfinite = [
        name
        for name, gradient in materialized
        if not bool(torch.isfinite(gradient).all().item())
    ]
    nonzero = [
        name
        for name, gradient in materialized
        if bool(gradient.abs().sum().item() > 0.0)
    ]
    camera_nonzero = [
        name for name in nonzero if name.startswith("local_encoders.camera.")
    ]
    if nonfinite or not materialized or not nonzero or not camera_nonzero:
        raise ContractValidationError(
            "Camera preflight lacks finite nonzero model/camera gradients"
        )
    squared_norm = sum(
        float(gradient.detach().to(torch.float32).square().sum().cpu().item())
        for _name, gradient in materialized
    )
    return {
        "trainable_parameter_tensor_count": len(trainable),
        "materialized_gradient_tensor_count": len(materialized),
        "nonzero_gradient_tensor_count": len(nonzero),
        "nonzero_camera_gradient_tensor_count": len(camera_nonzero),
        "nonfinite_gradient_parameter_names": nonfinite,
        "gradient_l2_norm_fp32_accounting": squared_norm**0.5,
    }


def _post_update_parameter_summary(model: torch.nn.Module) -> Mapping[str, object]:
    trainable = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    nonfinite = [
        name
        for name, parameter in trainable
        if not bool(torch.isfinite(parameter).all().item())
    ]
    if nonfinite or not trainable:
        raise ContractValidationError(
            "Camera preflight produced non-finite or absent trainable parameters"
        )
    squared_norm = sum(
        float(parameter.detach().to(torch.float32).square().sum().cpu().item())
        for _name, parameter in trainable
    )
    return {
        "trainable_parameter_tensor_count": len(trainable),
        "nonfinite_parameter_names": nonfinite,
        "parameter_l2_norm_fp32_accounting": squared_norm**0.5,
    }


def _validate_predecessor_evidence(
    path: Path | None,
    *,
    profile: object,
    stage_id: str,
    commit_sha: str | None,
    root: Path = ROOT,
) -> Mapping[str, object] | None:
    stage_ids = tuple(stage.stage_id for stage in profile.stages)
    try:
        stage_index = stage_ids.index(stage_id)
    except ValueError as error:
        raise ContractValidationError(
            f"Unknown camera-validation stage {stage_id!r}"
        ) from error
    if stage_index == 0:
        if path is not None:
            raise ContractValidationError(
                "The first camera-validation stage cannot claim a predecessor"
            )
        return None
    if path is None:
        raise ContractValidationError(
            "Ordered camera validation requires immediate predecessor evidence"
        )
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise ContractValidationError(
            "Camera-validation predecessor must remain inside the repository"
        ) from error
    if not resolved.is_file():
        raise ContractValidationError(
            "Camera-validation predecessor evidence is missing"
        )
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(
            "Camera-validation predecessor is not valid JSON"
        ) from error
    if not isinstance(raw, Mapping):
        raise ContractValidationError(
            "Camera-validation predecessor must be a JSON object"
        )
    payload = dict(raw)
    claimed_payload_sha256 = payload.pop("payload_sha256", None)
    if (
        not isinstance(claimed_payload_sha256, str)
        or claimed_payload_sha256 != _canonical_sha256(payload)
    ):
        raise ContractValidationError(
            "Camera-validation predecessor self-digest differs"
        )
    previous = profile.stages[stage_index - 1]
    selected = payload.get("selected_stage")
    validation_profile = payload.get("validation_profile")
    git = payload.get("git")
    if (
        payload.get("format_id") != FORMAT_ID
        or payload.get("policy_id") != POLICY_ID
        or payload.get("outcome") != "pass"
        or not isinstance(selected, Mapping)
        or selected.get("stage_id") != previous.stage_id
        or selected.get("world_size") != previous.world_size
        or not isinstance(selected.get("optimizer_steps"), int)
        or not isinstance(validation_profile, Mapping)
        or validation_profile.get("camera_training_validation_profile_sha256")
        != profile.canonical_json_sha256
        or not isinstance(git, Mapping)
        or git.get("tracked_worktree_clean") is not True
        or payload.get("pretraining_campaign_started") is not False
        or payload.get("checkpoint_published") is not False
        or payload.get("legacy_checkpoint_loaded") is not False
        or payload.get("full_pretraining_allowed") is not False
    ):
        raise ContractValidationError(
            "Camera-validation predecessor contract differs"
        )
    profile.require_stage(
        previous.stage_id,
        world_size=previous.world_size,
        optimizer_steps=selected["optimizer_steps"],
    )
    if commit_sha is not None and git.get("commit_sha") != commit_sha:
        raise ContractValidationError(
            "Camera-validation predecessor Git commit differs"
        )
    return {
        "repository_relative_path": relative,
        "raw_sha256": file_sha256(resolved),
        "payload_sha256": claimed_payload_sha256,
        "stage_id": previous.stage_id,
        "git_commit_sha": git.get("commit_sha"),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage-id", required=True)
    parser.add_argument("--optimizer-steps", type=int, required=True)
    parser.add_argument(
        "--component", default="v2xset_multimodal_train"
    )
    parser.add_argument("--device", choices=("cpu", "xpu"), required=True)
    parser.add_argument("--precision", choices=("fp32", "bf16"), required=True)
    parser.add_argument(
        "--camera-backbone", choices=("siglip2", "interface-smoke"), required=True
    )
    parser.add_argument("--siglip2-cache-dir", type=Path)
    parser.add_argument("--siglip2-local-files-only", action="store_true")
    parser.add_argument("--predecessor-evidence", type=Path)
    return parser


def run(arguments: argparse.Namespace) -> Mapping[str, object]:
    profile = load_camera_training_validation_profile()
    stage = profile.require_stage(
        arguments.stage_id,
        world_size=1,
        optimizer_steps=arguments.optimizer_steps,
    )
    if profile.full_pretraining_allowed or stage.world_size != 1:
        raise ContractValidationError(
            "This preflight tool accepts only bounded one-process validation"
        )
    if arguments.stage_id not in {
        "local_cpu_forward_backward",
        "aurora_w1_forward_backward",
    }:
        raise ContractValidationError(
            "W2/W12 require the distributed camera-validation runner"
        )
    if (
        arguments.stage_id == "local_cpu_forward_backward"
        and (arguments.device != "cpu" or arguments.precision != "fp32")
    ):
        raise ContractValidationError("Local camera preflight must be CPU FP32")
    if (
        arguments.stage_id == "aurora_w1_forward_backward"
        and (
            arguments.device != "xpu"
            or arguments.precision != "bf16"
            or arguments.camera_backbone != "siglip2"
            or not arguments.siglip2_local_files_only
        )
    ):
        raise ContractValidationError(
            "Aurora W1 requires XPU BF16 and the pinned local SigLIP2"
        )
    component_policy = camera_training_component_policy(arguments.component)
    if component_policy.camera_action not in CAMERA_EXERCISING_ACTIONS:
        raise ContractValidationError(
            "Camera preflight must select a component that exercises camera training"
        )
    git = _git_identity()
    predecessor = _validate_predecessor_evidence(
        arguments.predecessor_evidence,
        profile=profile,
        stage_id=arguments.stage_id,
        commit_sha=str(git["commit_sha"]),
    )
    dataset_root = arguments.dataset_root.resolve()
    reference_root = arguments.reference_root.resolve()
    device = torch.device(arguments.device)
    seed_reproducibly(BASE_SEED)
    prepared = prepare_camera_eligible_training_component(
        arguments.component,
        dataset_root=dataset_root,
        reference_root=reference_root,
        rank=0,
        world_size=1,
        required_local_samples=arguments.optimizer_steps,
        local_batch_size=1,
        owner_seed=OWNER_SEED,
        mixture_path=MIXTURE_CONFIG,
        allow_uneven_owner_partition=False,
        validation_stage_id=arguments.stage_id,
        validation_optimizer_steps=arguments.optimizer_steps,
    )
    if len(prepared.local_refs) < arguments.optimizer_steps:
        raise ContractValidationError(
            "Camera preflight catalog is smaller than the requested step count"
        )
    model, camera_identity, construction = _build_model(
        device=device,
        camera_backbone_kind=arguments.camera_backbone,
        siglip2_cache_dir=arguments.siglip2_cache_dir,
        siglip2_local_files_only=arguments.siglip2_local_files_only,
        allow_interface_smoke_fallback=False,
    )
    model.train()
    if construction["fallback"]["used"]:
        raise ContractValidationError("Camera preflight cannot use a backbone fallback")
    if any(
        parameter.requires_grad
        for parameter in model.local_encoders.camera.backbone.parameters()
    ):
        raise ContractValidationError("Pinned SigLIP2 must remain frozen")
    optimizer = build_adamw(model, OptimizerConfig()).optimizer
    step_rows: list[Mapping[str, object]] = []
    started = time.perf_counter()
    for step_index, reference in enumerate(
        prepared.local_refs[: arguments.optimizer_steps]
    ):
        optimizer.zero_grad(set_to_none=True)
        window = prepared.local_rows[reference.sample_uid]
        scene = next(scene for scene in reversed(window.scenes) if scene is not None)
        dataset_id = scene.provenance.dataset.dataset_id
        batch = build_camera_eligible_cooperative_batch(
            prepared,
            dataset_roots={
                dataset_id: _payload_root(arguments.component, dataset_root)
            },
            sample_uids=(reference.sample_uid,),
        )
        descriptors = build_cooperative_ledger_descriptors((window,), batch)
        masks = resolve_objective_masks(
            task_matrix_path=TASK_MATRIX,
            mixture_path=MIXTURE_CONFIG,
            objective_registry_path=OBJECTIVE_CONFIG,
            component_id=arguments.component,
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
        query = empty_forecast_query(batch_size=1)
        result = model(
            move_tensors(batch, device),
            descriptors,
            move_tensors(supervision, device),
            move_tensors(query, device),
            mask_unit=TrainingMaskUnit.EVIDENCE_TOKEN,
            mask_fraction=0.25,
            deterministic_seed=BASE_SEED + step_index,
            bf16=arguments.precision == "bf16",
        )
        synchronize_device(device)
        if not bool(torch.isfinite(result.total_loss).item()):
            raise ContractValidationError("Camera preflight loss is non-finite")
        result.total_loss.backward()
        synchronize_device(device)
        gradients = _gradient_summary(model)
        optimizer.step()
        synchronize_device(device)
        parameters = _post_update_parameter_summary(model)
        step_rows.append(
            {
                "optimizer_step": step_index + 1,
                "component_id": arguments.component,
                "sample_uid": reference.sample_uid,
                "batch_uid": batch.identity.batch_uid,
                "model_input_interface_version": batch.identity.interface_version,
                "preprocessing_policy_id": batch.identity.preprocessing_policy_id,
                "total_loss": float(
                    result.total_loss.detach().to(torch.float32).cpu().item()
                ),
                "objective_disposition": {
                    objective_id: objective.disposition.value
                    for objective_id, objective in sorted(
                        result.objective_results.items()
                    )
                },
                "gradients": dict(gradients),
                "post_update_parameters": dict(parameters),
            }
        )
    payload: dict[str, object] = {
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
        "component_id": arguments.component,
        "device": str(device),
        "precision": arguments.precision,
        "camera_backbone": _json_safe(camera_identity),
        "model_construction": _json_safe(construction),
        "parameter_shape_digest": _canonical_sha256(
            {
                name: list(parameter.shape)
                for name, parameter in model.named_parameters()
            }
        ),
        "steps": step_rows,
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
                Path(__file__).resolve(),
            )
        },
    }
    payload["payload_sha256"] = _canonical_sha256(payload)
    return payload


def main() -> None:
    arguments = _parser().parse_args()
    result = run(arguments)
    output = arguments.output.resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ContractValidationError(
            "Camera preflight output must remain inside the repository"
        ) from error
    output.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    reopened = json.loads(output.read_text(encoding="utf-8"))
    claimed = reopened.pop("payload_sha256", None)
    if claimed != _canonical_sha256(reopened):
        raise ContractValidationError(
            "Published camera-preflight evidence failed self-verification"
        )
    print(
        "CAMERA_TRAINING_PREFLIGHT_PASS "
        + json.dumps(
            {
                "output": str(output),
                "payload_sha256": result["payload_sha256"],
                "stage_id": arguments.stage_id,
                "optimizer_steps": arguments.optimizer_steps,
                "pretraining_campaign_started": False,
                "checkpoint_published": False,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
