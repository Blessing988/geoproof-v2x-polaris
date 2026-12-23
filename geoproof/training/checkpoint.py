"""Atomic, portable, full-state checkpoints for bounded Milestone 2D runs."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import tempfile
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from geoproof.exceptions import ContractValidationError
from geoproof.training.provenance import (
    DETERMINISM_POLICY_ID,
    PretrainedArtifactIdentity,
    SchemaIdentity,
    canonical_sha256,
    capture_rng_state,
    reject_machine_absolute_identity,
    restore_rng_state,
    validate_git_sha,
    validate_repository_relative_posix_path,
    validate_sha256,
)
from geoproof.training.schedule import WarmupCosineScheduler
from geoproof.training.types import TRAINING_CHECKPOINT_VERSION


CHECKPOINT_FORMAT_ID = "geoproof-training-checkpoint-torch-weights-only-v1"
REQUIRED_INTERFACE_IDENTITIES = (
    "dataset_contract",
    "model_input_interface",
    "evidence_token_interface",
    "composed_evidence_interface",
    "world_ledger_interface",
    "world_ledger_snapshot",
    "task_head_interface",
    "objective_registry_interface",
    "training_checkpoint",
)


@dataclass(frozen=True, slots=True)
class TrainingCheckpointIdentity:
    """Stable semantic identities required to interpret a checkpoint."""

    architecture_config_repository_relative_path: str
    architecture_config_sha256: str
    training_interface_version: str
    precision_policy_id: str
    interfaces: tuple[SchemaIdentity, ...]
    objective_registry_version: str
    objective_registry_config_repository_relative_path: str
    objective_registry_config_sha256: str
    dataset_mixture_version: str
    dataset_mixture_config_repository_relative_path: str
    dataset_mixture_config_sha256: str
    git_commit_sha: str
    git_dirty: bool
    repository_identity: str
    pretrained_artifacts: tuple[PretrainedArtifactIdentity, ...]
    checkpoint_version: str = TRAINING_CHECKPOINT_VERSION

    def __post_init__(self) -> None:
        if self.checkpoint_version != TRAINING_CHECKPOINT_VERSION:
            raise ContractValidationError("Training checkpoint version is unsupported")
        validate_repository_relative_posix_path(
            self.architecture_config_repository_relative_path,
            field="architecture config path",
        )
        validate_sha256(self.architecture_config_sha256, field="architecture config digest")
        if not self.training_interface_version or not self.precision_policy_id:
            raise ContractValidationError("Training interface/precision identity is incomplete")
        names = tuple(item.name for item in self.interfaces)
        if names != REQUIRED_INTERFACE_IDENTITIES:
            raise ContractValidationError(
                "Checkpoint interface identities are missing, duplicated, or out of canonical order"
            )
        if not self.objective_registry_version or not self.dataset_mixture_version:
            raise ContractValidationError("Objective registry/dataset mixture version is incomplete")
        validate_repository_relative_posix_path(
            self.objective_registry_config_repository_relative_path,
            field="objective registry config path",
        )
        validate_sha256(
            self.objective_registry_config_sha256,
            field="objective registry config digest",
        )
        validate_repository_relative_posix_path(
            self.dataset_mixture_config_repository_relative_path,
            field="dataset mixture config path",
        )
        validate_sha256(
            self.dataset_mixture_config_sha256,
            field="dataset mixture config digest",
        )
        validate_git_sha(self.git_commit_sha)
        reject_machine_absolute_identity(self.repository_identity, field="repository identity")
        artifact_ids = [item.artifact_id for item in self.pretrained_artifacts]
        if len(artifact_ids) != len(set(artifact_ids)):
            raise ContractValidationError("Checkpoint contains duplicate pretrained artifact IDs")

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_version": self.checkpoint_version,
            "architecture": {
                "config_repository_relative_path": self.architecture_config_repository_relative_path,
                "config_sha256": self.architecture_config_sha256,
                "training_interface_version": self.training_interface_version,
                "precision_policy_id": self.precision_policy_id,
            },
            "interfaces": [item.to_dict() for item in self.interfaces],
            "objective_registry": {
                "version": self.objective_registry_version,
                "config_repository_relative_path": (
                    self.objective_registry_config_repository_relative_path
                ),
                "config_sha256": self.objective_registry_config_sha256,
            },
            "dataset_mixture": {
                "version": self.dataset_mixture_version,
                "config_repository_relative_path": (
                    self.dataset_mixture_config_repository_relative_path
                ),
                "config_sha256": self.dataset_mixture_config_sha256,
            },
            "git": {
                "commit_sha": self.git_commit_sha,
                "dirty": self.git_dirty,
                "repository_identity": self.repository_identity,
            },
            "pretrained_artifacts": [item.to_dict() for item in self.pretrained_artifacts],
        }

    @property
    def semantic_sha256(self) -> str:
        return canonical_sha256(self.to_dict())


@dataclass(frozen=True, slots=True)
class TrainingProgress:
    global_step: int
    optimizer_step: int
    scheduler_step: int
    epoch_or_pass: int
    gradient_accumulation_position: int = 0

    def __post_init__(self) -> None:
        for name in (
            "global_step",
            "optimizer_step",
            "scheduler_step",
            "epoch_or_pass",
            "gradient_accumulation_position",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ContractValidationError(f"Training progress {name} must be nonnegative")
        if self.scheduler_step != self.optimizer_step:
            raise ContractValidationError("Bounded runtime requires scheduler/optimizer step equality")
        if self.optimizer_step > self.global_step:
            raise ContractValidationError("Optimizer step cannot exceed global step")

    def to_dict(self) -> dict[str, int]:
        return {
            "global_step": self.global_step,
            "optimizer_step": self.optimizer_step,
            "scheduler_step": self.scheduler_step,
            "epoch_or_pass": self.epoch_or_pass,
            "gradient_accumulation_position": self.gradient_accumulation_position,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TrainingProgress":
        required = {
            "global_step",
            "optimizer_step",
            "scheduler_step",
            "epoch_or_pass",
            "gradient_accumulation_position",
        }
        if set(value) != required:
            raise ContractValidationError("Checkpoint progress fields are not exact")
        return cls(**{name: value[name] for name in required})


@dataclass(frozen=True, slots=True)
class CheckpointSaveResult:
    execution_path: Path
    sha256: str
    size_bytes: int
    identity_sha256: str


@dataclass(frozen=True, slots=True)
class LoadedTrainingCheckpoint:
    progress: TrainingProgress
    sampler_state: Mapping[str, Any]
    component_draw_counts: Mapping[str, int]
    identity_sha256: str
    file_sha256: str


def _portable_copy(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, Mapping):
        return {key: _portable_copy(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_portable_copy(item) for item in value)
    if isinstance(value, list):
        return [_portable_copy(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise ContractValidationError(
        f"Checkpoint state contains unsupported value {type(value).__name__}"
    )


def _reject_absolute_strings(value: Any, *, field: str) -> None:
    if isinstance(value, str):
        if "://" not in value and (
            "\\" in value
            or PurePosixPath(value).is_absolute()
            or PureWindowsPath(value).is_absolute()
        ):
            raise ContractValidationError(f"{field} contains an absolute machine path")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _reject_absolute_strings(key, field=field)
            _reject_absolute_strings(item, field=field)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _reject_absolute_strings(item, field=field)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(dict(payload), temporary)
        # Windows requires a writable descriptor for ``fsync`` even though no
        # further bytes are changed here; POSIX accepts the same mode.
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            temporary.unlink(missing_ok=True)
        finally:
            raise


def save_training_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineScheduler,
    identity: TrainingCheckpointIdentity,
    progress: TrainingProgress,
    optimizer_config: Mapping[str, Any],
    parameter_group_identity: Sequence[Mapping[str, Any]],
    sampler_state: Mapping[str, Any],
    component_draw_counts: Mapping[str, int],
    rng_state: Mapping[str, Any] | None = None,
) -> CheckpointSaveResult:
    """Atomically publish a complete weights-only-loadable checkpoint."""

    destination = Path(path)
    if destination.exists() and destination.is_dir():
        raise ContractValidationError("Checkpoint destination is a directory")
    if scheduler.optimizer is not optimizer:
        raise ContractValidationError("Checkpoint scheduler does not own the supplied optimizer")
    if scheduler.completed_steps != progress.scheduler_step:
        raise ContractValidationError("Checkpoint progress and scheduler state disagree")
    if progress.optimizer_step != progress.scheduler_step:
        raise ContractValidationError("Checkpoint optimizer/scheduler progress disagrees")
    if len(parameter_group_identity) != len(optimizer.param_groups):
        raise ContractValidationError("Checkpoint parameter-group declaration count disagrees")
    counts: dict[str, int] = {}
    for key, value in component_draw_counts.items():
        if not isinstance(key, str) or not key:
            raise ContractValidationError("Dataset-mixture component identity is invalid")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ContractValidationError("Dataset-mixture draw counts must be nonnegative")
        counts[key] = value

    semantic = {
        "identity": identity.to_dict(),
        "optimizer_config": _portable_copy(optimizer_config),
        "parameter_group_identity": _portable_copy(list(parameter_group_identity)),
        "sampler_state": _portable_copy(sampler_state),
        "component_draw_counts": counts,
    }
    _reject_absolute_strings(semantic, field="checkpoint semantic content")
    captured_rng = capture_rng_state() if rng_state is None else _portable_copy(rng_state)
    payload = {
        "format_id": CHECKPOINT_FORMAT_ID,
        "checkpoint_version": TRAINING_CHECKPOINT_VERSION,
        "identity": semantic["identity"],
        "identity_sha256": identity.semantic_sha256,
        "progress": progress.to_dict(),
        "model_state": _portable_copy(model.state_dict()),
        "optimizer_state": _portable_copy(optimizer.state_dict()),
        "optimizer_config": semantic["optimizer_config"],
        "parameter_group_identity": semantic["parameter_group_identity"],
        "scheduler_state": _portable_copy(scheduler.state_dict()),
        "rng_state": captured_rng,
        "sampler_state": semantic["sampler_state"],
        "component_draw_counts": counts,
        "determinism_policy": DETERMINISM_POLICY_ID,
    }
    _atomic_torch_save(payload, destination)
    return CheckpointSaveResult(
        execution_path=destination,
        sha256=_file_sha256(destination),
        size_bytes=destination.stat().st_size,
        identity_sha256=identity.semantic_sha256,
    )


def load_training_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineScheduler,
    expected_identity: TrainingCheckpointIdentity,
    expected_parameter_group_identity: Sequence[Mapping[str, Any]],
    expected_sha256: str | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> LoadedTrainingCheckpoint:
    """Load a checkpoint after digest/interface checks, then restore full state."""

    source = Path(path)
    if not source.is_file():
        raise ContractValidationError("Checkpoint file is missing")
    file_digest = _file_sha256(source)
    if expected_sha256 is not None:
        validate_sha256(expected_sha256, field="expected checkpoint digest")
        if file_digest != expected_sha256:
            raise ContractValidationError("Checkpoint file digest mismatch")
    try:
        payload = torch.load(source, map_location=map_location, weights_only=True)
    except Exception as error:
        raise ContractValidationError("Checkpoint is corrupt or not weights-only loadable") from error
    required = {
        "format_id",
        "checkpoint_version",
        "identity",
        "identity_sha256",
        "progress",
        "model_state",
        "optimizer_state",
        "optimizer_config",
        "parameter_group_identity",
        "scheduler_state",
        "rng_state",
        "sampler_state",
        "component_draw_counts",
        "determinism_policy",
    }
    if not isinstance(payload, Mapping) or set(payload) != required:
        raise ContractValidationError("Checkpoint envelope fields are not exact")
    if (
        payload["format_id"] != CHECKPOINT_FORMAT_ID
        or payload["checkpoint_version"] != TRAINING_CHECKPOINT_VERSION
        or payload["determinism_policy"] != DETERMINISM_POLICY_ID
    ):
        raise ContractValidationError("Checkpoint format/version/policy is unsupported")
    expected_identity_dict = expected_identity.to_dict()
    if payload["identity"] != expected_identity_dict:
        raise ContractValidationError("Checkpoint frozen identity or schema digest mismatch")
    if (
        payload["identity_sha256"] != expected_identity.semantic_sha256
        or canonical_sha256(payload["identity"]) != payload["identity_sha256"]
    ):
        raise ContractValidationError("Checkpoint semantic identity digest mismatch")
    if payload["parameter_group_identity"] != list(expected_parameter_group_identity):
        raise ContractValidationError("Checkpoint optimizer parameter-group identity mismatch")
    if scheduler.optimizer is not optimizer:
        raise ContractValidationError("Resume scheduler does not own the supplied optimizer")

    progress = TrainingProgress.from_dict(payload["progress"])
    model.load_state_dict(payload["model_state"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state"])
    scheduler.load_state_dict(payload["scheduler_state"])
    if scheduler.completed_steps != progress.scheduler_step:
        raise ContractValidationError("Restored scheduler and progress disagree")
    draw_counts = payload["component_draw_counts"]
    if not isinstance(draw_counts, Mapping) or any(
        not isinstance(key, str)
        or not key
        or isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        for key, value in draw_counts.items()
    ):
        raise ContractValidationError("Checkpoint component draw counts are malformed")
    sampler_state = payload["sampler_state"]
    if not isinstance(sampler_state, Mapping):
        raise ContractValidationError("Checkpoint sampler state is malformed")
    if restore_rng:
        restore_rng_state(payload["rng_state"])
    return LoadedTrainingCheckpoint(
        progress=progress,
        sampler_state=sampler_state,
        component_draw_counts=draw_counts,
        identity_sha256=payload["identity_sha256"],
        file_sha256=file_digest,
    )


__all__ = [
    "CHECKPOINT_FORMAT_ID",
    "CheckpointSaveResult",
    "LoadedTrainingCheckpoint",
    "REQUIRED_INTERFACE_IDENTITIES",
    "TrainingCheckpointIdentity",
    "TrainingProgress",
    "load_training_checkpoint",
    "save_training_checkpoint",
]
