"""Portable RNG and run-provenance records for bounded Milestone 2D studies.

The records in this module deliberately contain stable identities rather than
execution-specific filesystem paths.  Absolute working, cache, and output paths
belong in an external run manifest and never in checkpoint semantic content.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import PurePosixPath, PureWindowsPath
import random
import re
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from geoproof.exceptions import ContractValidationError


RUN_PROVENANCE_VERSION = "0.1.0"
DETERMINISM_POLICY_ID = "geoproof-bounded-resume-determinism-v1"
RNG_STATE_FORMAT_VERSION = "0.2.0"

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")


def validate_sha256(value: str, *, field: str) -> str:
    """Return a validated lowercase SHA-256 identity."""

    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ContractValidationError(f"{field} must be a lowercase SHA-256")
    return value


def validate_git_sha(value: str) -> str:
    """Return a validated full Git object identity."""

    if not isinstance(value, str) or _GIT_SHA.fullmatch(value) is None:
        raise ContractValidationError("Git commit identity must be 40 lowercase hex digits")
    return value


def validate_repository_relative_posix_path(value: str, *, field: str) -> str:
    """Validate a stable repository-relative POSIX artifact reference.

    This rejects drive-qualified paths, UNC paths, backslashes, empty segments,
    dot segments, traversal, and NULs.  The check is intentionally stricter than
    ``Path.is_absolute`` so the same result is obtained on Windows and Linux.
    """

    if not isinstance(value, str) or not value or "\x00" in value:
        raise ContractValidationError(f"{field} is not a repository-relative path")
    if "\\" in value or PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute():
        raise ContractValidationError(f"{field} contains a machine-specific absolute path")
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ContractValidationError(f"{field} contains an empty, dot, or traversal segment")
    if ":" in parts[0]:
        raise ContractValidationError(f"{field} contains a drive or URI-like prefix")
    return value


def reject_machine_absolute_identity(value: str, *, field: str) -> str:
    """Reject machine paths while permitting stable non-path identifiers/URLs."""

    if not isinstance(value, str) or not value or "\x00" in value:
        raise ContractValidationError(f"{field} must be a non-empty stable identity")
    if "://" not in value and (
        "\\" in value
        or PurePosixPath(value).is_absolute()
        or PureWindowsPath(value).is_absolute()
    ):
        raise ContractValidationError(f"{field} cannot contain an absolute machine path")
    return value


def canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    """Encode finite canonical JSON used for semantic digests."""

    try:
        text = json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as error:
        raise ContractValidationError("Run provenance is not finite canonical JSON") from error
    return (text + "\n").encode("utf-8")


def canonical_sha256(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def seed_reproducibly(seed: int, *, deterministic_algorithms: bool = True) -> None:
    """Seed supported portable generators for a bounded reproducibility run."""

    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ContractValidationError("Training seed must be an integer in [0, 2^63)")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if deterministic_algorithms:
        torch.use_deterministic_algorithms(True)


def _xpu_rng_states() -> list[torch.Tensor]:
    xpu = getattr(torch, "xpu", None)
    if xpu is None or not xpu.is_available():
        return []
    get_all = getattr(xpu, "get_rng_state_all", None)
    if get_all is None:
        return []
    return [state.detach().cpu().clone() for state in get_all()]


def _cuda_rng_states() -> list[torch.Tensor]:
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not cuda.is_available():
        return []
    get_all = getattr(cuda, "get_rng_state_all", None)
    if get_all is None:
        return []
    return [state.detach().cpu().clone() for state in get_all()]


def capture_rng_state() -> dict[str, Any]:
    """Capture host, CPU Torch, and available accelerator RNG state safely.

    NumPy's unsigned array is represented as a Torch int64 tensor, keeping the
    complete payload compatible with ``torch.load(..., weights_only=True)``.
    """

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    return {
        "format_version": RNG_STATE_FORMAT_VERSION,
        "determinism_policy": DETERMINISM_POLICY_ID,
        "python_state": {
            "version": int(python_state[0]),
            "internal": [int(value) for value in python_state[1]],
            "gauss_next": python_state[2],
        },
        "numpy_state": {
            "bit_generator": str(numpy_state[0]),
            "keys": torch.from_numpy(numpy_state[1].astype(np.int64, copy=True)),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu_state": torch.get_rng_state().detach().cpu().clone(),
        "torch_xpu_states_by_rank": _xpu_rng_states(),
        "torch_cuda_states_by_rank": _cuda_rng_states(),
    }


def _validate_rng_state(state: Mapping[str, Any]) -> None:
    legacy_required = {
        "format_version",
        "determinism_policy",
        "python_state",
        "numpy_state",
        "torch_cpu_state",
        "torch_xpu_states_by_rank",
    }
    current_required = legacy_required | {"torch_cuda_states_by_rank"}
    fields = set(state)
    version = state.get("format_version")
    if not (
        (fields == legacy_required and version == "0.1.0")
        or (fields == current_required and version == RNG_STATE_FORMAT_VERSION)
    ):
        raise ContractValidationError("Checkpoint RNG state envelope is unsupported")
    if state["determinism_policy"] != DETERMINISM_POLICY_ID:
        raise ContractValidationError("Checkpoint determinism policy is unsupported")
    python_state = state["python_state"]
    numpy_state = state["numpy_state"]
    if not isinstance(python_state, Mapping) or set(python_state) != {
        "version",
        "internal",
        "gauss_next",
    }:
        raise ContractValidationError("Checkpoint Python RNG state is malformed")
    if not isinstance(python_state["internal"], list) or not all(
        isinstance(value, int) and not isinstance(value, bool)
        for value in python_state["internal"]
    ):
        raise ContractValidationError("Checkpoint Python RNG internals are malformed")
    if not isinstance(numpy_state, Mapping) or set(numpy_state) != {
        "bit_generator",
        "keys",
        "position",
        "has_gauss",
        "cached_gaussian",
    }:
        raise ContractValidationError("Checkpoint NumPy RNG state is malformed")
    keys = numpy_state["keys"]
    cpu_state = state["torch_cpu_state"]
    xpu_states = state["torch_xpu_states_by_rank"]
    cuda_states = state.get("torch_cuda_states_by_rank", [])
    if not isinstance(keys, torch.Tensor) or keys.device.type != "cpu" or keys.ndim != 1:
        raise ContractValidationError("Checkpoint NumPy RNG key tensor is malformed")
    if not isinstance(cpu_state, torch.Tensor) or cpu_state.device.type != "cpu":
        raise ContractValidationError("Checkpoint CPU Torch RNG state is malformed")
    if not isinstance(xpu_states, list) or not all(
        isinstance(item, torch.Tensor) and item.device.type == "cpu" for item in xpu_states
    ):
        raise ContractValidationError("Checkpoint XPU RNG states are malformed")
    if not isinstance(cuda_states, list) or not all(
        isinstance(item, torch.Tensor) and item.device.type == "cpu"
        for item in cuda_states
    ):
        raise ContractValidationError("Checkpoint CUDA RNG states are malformed")


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore all captured generators, failing closed when hardware differs."""

    _validate_rng_state(state)
    python_state = state["python_state"]
    random.setstate(
        (
            int(python_state["version"]),
            tuple(int(value) for value in python_state["internal"]),
            python_state["gauss_next"],
        )
    )
    numpy_state = state["numpy_state"]
    keys = numpy_state["keys"].detach().cpu().numpy().astype(np.uint32, copy=True)
    np.random.set_state(
        (
            str(numpy_state["bit_generator"]),
            keys,
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch.set_rng_state(state["torch_cpu_state"].detach().cpu())
    xpu_states = state["torch_xpu_states_by_rank"]
    if xpu_states:
        xpu = getattr(torch, "xpu", None)
        if xpu is None or not xpu.is_available() or not hasattr(xpu, "set_rng_state_all"):
            raise ContractValidationError(
                "Checkpoint contains XPU RNG state but no compatible XPU is available"
            )
        xpu.set_rng_state_all([item.detach().cpu() for item in xpu_states])
    cuda_states = state.get("torch_cuda_states_by_rank", [])
    if cuda_states:
        cuda = getattr(torch, "cuda", None)
        if cuda is None or not cuda.is_available() or not hasattr(cuda, "set_rng_state_all"):
            raise ContractValidationError(
                "Checkpoint contains CUDA RNG state but no compatible CUDA device is available"
            )
        cuda.set_rng_state_all([item.detach().cpu() for item in cuda_states])


@dataclass(frozen=True, slots=True)
class SchemaIdentity:
    name: str
    version: str
    schema_repository_relative_path: str
    schema_sha256: str

    def __post_init__(self) -> None:
        if not self.name or not self.version:
            raise ContractValidationError("Schema identity name/version is incomplete")
        validate_repository_relative_posix_path(
            self.schema_repository_relative_path,
            field=f"schema {self.name} path",
        )
        validate_sha256(self.schema_sha256, field=f"schema {self.name} digest")

    def to_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "version": self.version,
            "schema_repository_relative_path": self.schema_repository_relative_path,
            "schema_sha256": self.schema_sha256,
        }


@dataclass(frozen=True, slots=True)
class PretrainedArtifactIdentity:
    artifact_id: str
    revision: str
    content_sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        reject_machine_absolute_identity(self.artifact_id, field="pretrained artifact ID")
        if not self.revision:
            raise ContractValidationError("Pretrained artifact revision is required")
        validate_sha256(self.content_sha256, field="pretrained artifact digest")
        if isinstance(self.size_bytes, bool) or self.size_bytes < 0:
            raise ContractValidationError("Pretrained artifact size must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "revision": self.revision,
            "content_sha256": self.content_sha256,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True, slots=True)
class RunProvenanceRecord:
    run_id: str
    seed: int
    architecture_config_sha256: str
    interfaces: tuple[SchemaIdentity, ...]
    objective_registry_version: str
    dataset_mixture_version: str
    git_commit_sha: str
    git_dirty: bool
    repository_identity: str
    pretrained_artifacts: tuple[PretrainedArtifactIdentity, ...]
    device_type: str
    precision_policy_id: str
    distributed_enabled: bool = False
    provenance_version: str = RUN_PROVENANCE_VERSION

    def __post_init__(self) -> None:
        if not self.run_id or not self.objective_registry_version or not self.dataset_mixture_version:
            raise ContractValidationError("Run/objective/mixture identity is incomplete")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ContractValidationError("Run seed must be a nonnegative integer")
        validate_sha256(self.architecture_config_sha256, field="architecture digest")
        validate_git_sha(self.git_commit_sha)
        reject_machine_absolute_identity(self.repository_identity, field="repository identity")
        if not self.device_type or not self.precision_policy_id:
            raise ContractValidationError("Run device/precision policy is incomplete")
        if self.distributed_enabled:
            raise ContractValidationError("Milestone 2D bounded runtime is single-process only")
        names = [item.name for item in self.interfaces]
        if len(names) != len(set(names)):
            raise ContractValidationError("Run provenance contains duplicate interface identities")

    def to_dict(self) -> dict[str, Any]:
        return {
            "provenance_version": self.provenance_version,
            "run_id": self.run_id,
            "seed": self.seed,
            "determinism_policy": DETERMINISM_POLICY_ID,
            "architecture_config_sha256": self.architecture_config_sha256,
            "interfaces": [item.to_dict() for item in self.interfaces],
            "objective_registry_version": self.objective_registry_version,
            "dataset_mixture_version": self.dataset_mixture_version,
            "git": {
                "commit_sha": self.git_commit_sha,
                "dirty": self.git_dirty,
                "repository_identity": self.repository_identity,
            },
            "pretrained_artifacts": [item.to_dict() for item in self.pretrained_artifacts],
            "execution": {
                "device_type": self.device_type,
                "precision_policy_id": self.precision_policy_id,
                "distributed_enabled": self.distributed_enabled,
            },
        }

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


__all__ = [
    "DETERMINISM_POLICY_ID",
    "PretrainedArtifactIdentity",
    "RUN_PROVENANCE_VERSION",
    "RunProvenanceRecord",
    "SchemaIdentity",
    "canonical_json_bytes",
    "canonical_sha256",
    "capture_rng_state",
    "reject_machine_absolute_identity",
    "restore_rng_state",
    "seed_reproducibly",
    "validate_git_sha",
    "validate_repository_relative_posix_path",
    "validate_sha256",
]
