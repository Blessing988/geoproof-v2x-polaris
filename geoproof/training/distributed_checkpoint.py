"""Fail-closed distributed checkpoint publication and exact-rank resume.

This interface is independent from :mod:`geoproof.training.checkpoint`.  A
distributed checkpoint consists of immutable rank shards and immutable ledger
and archive artifacts.  The canonical global manifest is published last only
after every rank and artifact binding has been verified.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.distributed as dist

from geoproof.exceptions import ContractValidationError
from geoproof.neural.camera import (
    SIGLIP2_MODEL_ID,
    SIGLIP2_REVISION,
    SIGLIP2_WEIGHT_SHA256,
    SIGLIP2_WEIGHT_SIZE_BYTES,
)
from geoproof.training.checkpoint import TrainingCheckpointIdentity, TrainingProgress
from geoproof.training.distributed_sampling import (
    DISTRIBUTED_SAMPLING_POLICY_ID,
    OWNER_RANK_SCHEME,
    stable_owner_rank,
)
from geoproof.training.filesystem_rendezvous import filesystem_rank_rendezvous
from geoproof.training.persistence_stream import (
    PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID,
    PERSISTENCE_STREAM_CURSOR_POLICY_ID,
    PERSISTENCE_STREAM_POLICY_ID,
    PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME,
    PersistenceStreamCursor,
    PersistenceStreamKey,
    persistence_stream_owner_assignment_digest,
)
from geoproof.training.provenance import (
    DETERMINISM_POLICY_ID,
    SchemaIdentity,
    capture_rng_state,
    restore_rng_state,
    validate_repository_relative_posix_path,
    validate_sha256,
)


DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION = "0.1.0"
DISTRIBUTED_CHECKPOINT_VERSION = "0.1.0"
DISTRIBUTED_TRAINING_RUN_MANIFEST_VERSION = "0.1.0"
DISTRIBUTED_TRAINING_CONFIG_VERSION = "0.1.0"
DISTRIBUTED_CHECKPOINT_CONFIG_VERSION = "0.1.0"
M2E1_DISTRIBUTED_TRAINING_RUN_MANIFEST_VERSION = "0.2.0"
M2E1_DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION = "0.2.0"
M2E1_DISTRIBUTED_TRAINING_CONFIG_VERSION = "0.2.0"
M2E1_DISTRIBUTED_CHECKPOINT_CONFIG_VERSION = "0.2.0"
M2FA_DISTRIBUTED_TRAINING_RUN_MANIFEST_VERSION = "0.1.0"
M2FA_DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION = "0.2.0"
M2FA_DISTRIBUTED_TRAINING_CONFIG_VERSION = "0.1.0"
M2FA_DISTRIBUTED_CHECKPOINT_CONFIG_VERSION = "0.1.0"
DISTRIBUTED_CHECKPOINT_MANIFEST_FORMAT_ID = (
    "geoproof-distributed-checkpoint-manifest-canonical-json-v1"
)
DISTRIBUTED_RANK_SHARD_FORMAT_ID = (
    "geoproof-distributed-checkpoint-torch-weights-only-v1"
)
MANIFEST_DIGEST_SCHEME = "canonical_json_line_self_null_v1"
RANK_SHARD_ENCODING = "torch_state_dict_zip_weights_only"
RESUME_POLICY_ID = "exact_same_world_size_and_rank_v1"
PUBLICATION_POLICY_ID = "immutable_rank_artifacts_then_atomic_global_manifest_v1"
RAW_CHECKOUT_SHA256_SCHEME = "sha256_raw_checkout_file_bytes_v1"
M2E_SHARED_CONTINUATION_STATE_DIGEST_SCHEME = (
    "canonical_json_line_m2e_shared_continuation_state_v1"
)
M2E_RANK_VALIDATION_CONTINUATION_FORMAT_ID = (
    "geoproof-m2e-rank-validation-continuation-v1"
)
M2E_SEGMENTED_RANK_VALIDATION_CONTINUATION_FORMAT_ID = (
    "geoproof-m2e-segmented-rank-validation-continuation-v2"
)
M2E_RANK_VALIDATION_CONTINUATION_DIGEST_SCHEME = (
    "canonical_compact_json_self_null_sha256_v1"
)
DISTRIBUTED_RANK_LOCAL_RNG_DIGEST_SCHEME = (
    "canonical_rank_local_host_cpu_and_owned_xpu_rng_raw_tensor_sha256_v1"
)
DISTRIBUTED_RANK_LOCAL_CUDA_RNG_DIGEST_SCHEME = (
    "canonical_rank_local_host_cpu_and_owned_cuda_rng_raw_tensor_sha256_v1"
)
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_CURRENT_INTERFACE_IDENTITIES = {
    "dataset_contract": (
        "1.5",
        "schemas/geoproof_dataset_contract_v1_5.schema.json",
    ),
    "model_input_interface": (
        "1.0.2",
        "schemas/geoproof_model_input_v1_0_2.schema.json",
    ),
    "evidence_token_interface": (
        "0.1.1",
        "schemas/geoproof_evidence_token_interface_v0_1_1.schema.json",
    ),
    "composed_evidence_interface": (
        "0.1.0",
        "schemas/geoproof_composed_evidence_interface_v0_1.schema.json",
    ),
    "world_ledger_interface": (
        "0.1.1",
        "schemas/geoproof_world_ledger_interface_v0_1_1.schema.json",
    ),
    "world_ledger_snapshot": (
        "0.1.1",
        "schemas/geoproof_world_ledger_snapshot_v0_1_1.schema.json",
    ),
    "task_head_interface": (
        "0.1.0",
        "schemas/geoproof_task_head_interface_v0_1.schema.json",
    ),
    "objective_registry_interface": (
        "0.1.0",
        "schemas/geoproof_objective_registry_v0_1.schema.json",
    ),
    "training_checkpoint": (
        "0.1.0",
        "schemas/geoproof_training_checkpoint_v0_1.schema.json",
    ),
}
_M2E1_INTERFACE_IDENTITIES = {
    **_CURRENT_INTERFACE_IDENTITIES,
    "model_input_interface": (
        "1.1.0",
        "schemas/geoproof_model_input_v1_1_0.schema.json",
    ),
    "world_ledger_interface": (
        "0.1.2",
        "schemas/geoproof_world_ledger_interface_v0_1_2.schema.json",
    ),
    "world_ledger_snapshot": (
        "0.1.2",
        "schemas/geoproof_world_ledger_snapshot_v0_1_2.schema.json",
    ),
}
_FROZEN_INTERFACE_IDENTITY_PROFILES = (
    _CURRENT_INTERFACE_IDENTITIES,
    _M2E1_INTERFACE_IDENTITIES,
)


def _validate_nonnegative_int(value: object, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractValidationError(f"{field} must be a nonnegative integer")
    return value


def _validate_seed(value: object, *, field: str) -> int:
    seed = _validate_nonnegative_int(value, field=field)
    if seed >= 2**63:
        raise ContractValidationError(f"{field} must be smaller than 2^63")
    return seed


def _validate_identifier(value: str, *, field: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ContractValidationError(f"{field} is not a stable identifier")
    return value


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    try:
        text = json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as error:
        raise ContractValidationError(
            "Distributed manifest is not finite canonical JSON"
        ) from error
    return (text + "\n").encode("utf-8")


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _canonical_compact_sha256(value: Mapping[str, Any]) -> str:
    try:
        encoded = json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ContractValidationError(
            "Distributed continuation is not finite canonical JSON"
        ) from error
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_verified_bytes(
    path: Path,
    *,
    expected_size_bytes: int,
    expected_sha256: str,
    field: str,
) -> bytes:
    """Read an immutable checkpoint input once and verify that exact buffer.

    A size/hash check over one open followed by a second open for decoding leaves
    a check-then-reread window.  This helper deliberately keeps the verified
    bytes in memory: both the integrity verdict and every downstream decoder
    must consume this same buffer.
    """

    if not path.is_file():
        raise ContractValidationError(f"{field} is missing")
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise ContractValidationError(f"{field} cannot be read") from error
    if (
        len(payload) != expected_size_bytes
        or hashlib.sha256(payload).hexdigest() != expected_sha256
    ):
        raise ContractValidationError(f"{field} digest/size mismatch")
    return payload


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
        f"Distributed checkpoint contains unsupported {type(value).__name__}"
    )


def _is_semantic_path_field(value: str) -> bool:
    normalized = value.lower().replace("-", "_")
    return normalized in {
        "path",
        "file",
        "files",
        "directory",
        "directories",
        "root",
        "roots",
        "paths",
        "checkpoint_relative_path",
        "repository_relative_path",
    } or normalized.endswith(
        (
            "_path",
            "_paths",
            "_file",
            "_files",
            "_directory",
            "_directories",
            "_dir",
            "_root",
            "_roots",
        )
    )


def _validate_semantic_relative_path(value: str, *, field: str) -> None:
    if (
        not value
        or value.startswith(("/", "\\"))
        or "\\" in value
        or re.match(r"^[A-Za-z]:", value)
        or any(part in {"", ".", ".."} for part in value.split("/"))
        or any(ord(character) < 32 for character in value)
    ):
        raise ContractValidationError(
            f"{field} contains an unsafe machine or traversal path"
        )


def _reject_machine_paths(
    value: Any,
    *,
    field: str,
    path_context: bool = False,
) -> None:
    """Reject only values carried by explicit path fields.

    Native dataset identities are opaque strings and may legitimately begin
    with ``/`` (the frozen TUMTraf singleton ``/p`` is the motivating case).
    Treating every string as a path would corrupt that accepted identity.  Path
    policy is therefore selected by the containing field name; explicit
    checkpoint/repository paths still receive their stricter validators.
    """

    if isinstance(value, str):
        if path_context:
            _validate_semantic_relative_path(value, field=field)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            is_path = isinstance(key, str) and _is_semantic_path_field(key)
            if path_context and isinstance(key, str):
                _validate_semantic_relative_path(
                    key,
                    field=f"{field}.<mapping-key>",
                )
            _reject_machine_paths(
                item,
                field=f"{field}.{key}",
                path_context=path_context or is_path,
            )
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _reject_machine_paths(
                item,
                field=f"{field}[{index}]",
                path_context=path_context,
            )


def _checkpoint_path(root: Path, relative_path: str, *, field: str) -> Path:
    validate_repository_relative_posix_path(relative_path, field=field)
    resolved_root = root.resolve()
    candidate = (resolved_root / Path(*relative_path.split("/"))).resolve()
    if not candidate.is_relative_to(resolved_root):
        raise ContractValidationError(f"{field} escapes the checkpoint root")
    return candidate


def _fsync_parent(path: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_temp_immutably(temporary: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(temporary, destination)
    except FileExistsError as error:
        raise ContractValidationError(
            "Distributed checkpoint artifact is immutable and already exists"
        ) from error
    except OSError as error:
        raise ContractValidationError(
            "Atomic immutable checkpoint publication is unavailable"
        ) from error
    finally:
        temporary.unlink(missing_ok=True)
    _fsync_parent(destination)


def _write_immutable_bytes(payload: bytes, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        available_bytes = shutil.disk_usage(destination.parent).free
    except OSError as error:
        raise ContractValidationError(
            f"Checkpoint storage capacity cannot be inspected for {destination.parent}"
        ) from error
    # Keep enough headroom for filesystem metadata and the final directory
    # publication.  The distributed runner performs a stronger collective
    # whole-checkpoint reservation before any rank starts writing; this local
    # guard also protects every standalone writer call.
    required_bytes = len(payload) + 64 * 1024 * 1024
    if available_bytes < required_bytes:
        raise ContractValidationError(
            "Checkpoint storage capacity is insufficient before immutable write: "
            f"destination={destination}, payload_bytes={len(payload)}, "
            f"required_bytes={required_bytes}, available_bytes={available_bytes}"
        )
    descriptor, name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            written = stream.write(payload)
            if written != len(payload):
                raise ContractValidationError(
                    "Checkpoint write was short before publication: "
                    f"destination={destination}, expected_bytes={len(payload)}, "
                    f"written_bytes={written}"
                )
            stream.flush()
            os.fsync(stream.fileno())
        observed_bytes = temporary.stat().st_size
        if observed_bytes != len(payload):
            raise ContractValidationError(
                "Checkpoint temporary size differs before publication: "
                f"destination={destination}, expected_bytes={len(payload)}, "
                f"observed_bytes={observed_bytes}"
            )
        _publish_temp_immutably(temporary, destination)
    except ContractValidationError:
        temporary.unlink(missing_ok=True)
        raise
    except (OSError, RuntimeError) as error:
        temporary.unlink(missing_ok=True)
        try:
            available_after_error = shutil.disk_usage(destination.parent).free
        except OSError:
            available_after_error = -1
        raise ContractValidationError(
            "Checkpoint immutable write or fsync failed: "
            f"destination={destination}, payload_bytes={len(payload)}, "
            f"available_bytes_after_error={available_after_error}, "
            f"cause={type(error).__name__}: {error}"
        ) from error


def _write_immutable_torch(payload: Mapping[str, Any], destination: Path) -> None:
    try:
        serialized = io.BytesIO()
        torch.save(dict(payload), serialized)
        payload_bytes = serialized.getvalue()
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise ContractValidationError(
            "Checkpoint rank shard serialization failed before touching storage: "
            f"destination={destination}, cause={type(error).__name__}: {error}"
        ) from error
    _write_immutable_bytes(payload_bytes, destination)


@dataclass(frozen=True, slots=True)
class DistributedArtifactBinding:
    """Digest-bound checkpoint-relative immutable artifact."""

    kind: str
    checkpoint_relative_path: str
    sha256: str
    size_bytes: int
    encoding: str

    def __post_init__(self) -> None:
        _validate_identifier(self.kind, field="distributed artifact kind")
        validate_repository_relative_posix_path(
            self.checkpoint_relative_path,
            field="distributed artifact path",
        )
        validate_sha256(self.sha256, field="distributed artifact digest")
        _validate_nonnegative_int(self.size_bytes, field="distributed artifact size")
        _validate_identifier(self.encoding, field="distributed artifact encoding")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "checkpoint_relative_path": self.checkpoint_relative_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "encoding": self.encoding,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DistributedArtifactBinding":
        required = {
            "kind",
            "checkpoint_relative_path",
            "sha256",
            "size_bytes",
            "encoding",
        }
        if not isinstance(value, Mapping) or set(value) != required:
            raise ContractValidationError("Distributed artifact binding fields are not exact")
        return cls(**{name: value[name] for name in required})


@dataclass(frozen=True, slots=True)
class DistributedRankShardDescriptor:
    rank: int
    checkpoint_relative_path: str
    sha256: str
    size_bytes: int
    encoding: str = RANK_SHARD_ENCODING

    def __post_init__(self) -> None:
        _validate_nonnegative_int(self.rank, field="distributed shard rank")
        validate_repository_relative_posix_path(
            self.checkpoint_relative_path,
            field="distributed shard path",
        )
        validate_sha256(self.sha256, field="distributed shard digest")
        _validate_nonnegative_int(self.size_bytes, field="distributed shard size")
        if self.encoding != RANK_SHARD_ENCODING:
            raise ContractValidationError("Distributed shard encoding is unsupported")

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "checkpoint_relative_path": self.checkpoint_relative_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "encoding": self.encoding,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DistributedRankShardDescriptor":
        required = {
            "rank",
            "checkpoint_relative_path",
            "sha256",
            "size_bytes",
            "encoding",
        }
        if not isinstance(value, Mapping) or set(value) != required:
            raise ContractValidationError("Distributed shard descriptor fields are not exact")
        return cls(**{name: value[name] for name in required})


@dataclass(frozen=True, slots=True)
class DistributedRankPlacement:
    rank: int
    node_index: int
    local_rank: int
    device_index: int

    def __post_init__(self) -> None:
        for name in ("rank", "node_index", "local_rank", "device_index"):
            _validate_nonnegative_int(getattr(self, name), field=f"placement {name}")

    def to_dict(self) -> dict[str, int]:
        return {
            "rank": self.rank,
            "node_index": self.node_index,
            "local_rank": self.local_rank,
            "device_index": self.device_index,
        }


@dataclass(frozen=True, slots=True)
class DistributedTopology:
    """Stable PBS allocation and exact process placement identity."""

    world_size: int
    node_count: int
    processes_per_node: int
    backend: str
    device_type: str
    execution_environment: str
    pbs_job_id: str | None
    pbs_queue: str | None
    pbs_select: str | None
    pbs_place: str | None
    placements: tuple[DistributedRankPlacement, ...]

    def __post_init__(self) -> None:
        if (
            _validate_nonnegative_int(self.world_size, field="world size") < 1
            or _validate_nonnegative_int(self.node_count, field="node count") < 1
            or _validate_nonnegative_int(
                self.processes_per_node, field="processes per node"
            )
            < 1
        ):
            raise ContractValidationError("Distributed topology requires at least one rank")
        if self.node_count * self.processes_per_node != self.world_size:
            raise ContractValidationError("PBS topology does not multiply to world size")
        if (self.backend, self.device_type) not in {
            ("gloo", "cpu"),
            ("xccl", "xpu"),
            ("nccl", "cuda"),
        }:
            raise ContractValidationError(
                "Distributed checkpoint backend/device pairing is unsupported"
            )
        if self.execution_environment not in {"pbs", "local"}:
            raise ContractValidationError(
                "Distributed topology execution environment is unsupported"
            )
        pbs_values = (self.pbs_job_id, self.pbs_queue, self.pbs_select, self.pbs_place)
        if self.execution_environment == "pbs":
            if not all(isinstance(value, str) and value for value in pbs_values):
                raise ContractValidationError(
                    "PBS distributed topology requires exact job/queue/select/place"
                )
        elif any(value is not None for value in pbs_values):
            raise ContractValidationError(
                "Local distributed topology must not fabricate PBS provenance"
            )
        if self.backend in {"xccl", "nccl"} and self.execution_environment != "pbs":
            raise ContractValidationError(
                "Accelerator checkpoint topology requires PBS execution"
            )
        if tuple(item.rank for item in self.placements) != tuple(range(self.world_size)):
            raise ContractValidationError("Distributed rank placements are not contiguous")
        occupied: set[tuple[int, int]] = set()
        devices: set[tuple[int, int]] = set()
        for item in self.placements:
            if item.node_index >= self.node_count:
                raise ContractValidationError("Distributed placement node is out of range")
            if item.local_rank >= self.processes_per_node:
                raise ContractValidationError("Distributed local rank is out of range")
            slot = (item.node_index, item.local_rank)
            if slot in occupied:
                raise ContractValidationError("Distributed placement duplicates a process slot")
            occupied.add(slot)
            device = (item.node_index, item.device_index)
            if device in devices:
                raise ContractValidationError("Distributed placement duplicates a device")
            devices.add(device)

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_size": self.world_size,
            "node_count": self.node_count,
            "processes_per_node": self.processes_per_node,
            "backend": self.backend,
            "device_type": self.device_type,
            "execution_environment": self.execution_environment,
            "pbs": (
                {
                    "job_id": self.pbs_job_id,
                    "queue": self.pbs_queue,
                    "select": self.pbs_select,
                    "place": self.pbs_place,
                }
                if self.execution_environment == "pbs"
                else None
            ),
            "placements": [item.to_dict() for item in self.placements],
        }

    @property
    def semantic_sha256(self) -> str:
        return _canonical_sha256(self.to_dict())


@dataclass(frozen=True, slots=True)
class DistributedCheckpointIdentity:
    """All frozen interfaces/configs required to interpret distributed state."""

    training: TrainingCheckpointIdentity
    distributed_training_manifest_schema: SchemaIdentity
    distributed_training_config_repository_relative_path: str
    distributed_training_config_sha256: str
    distributed_checkpoint_manifest_schema: SchemaIdentity
    distributed_checkpoint_schema: SchemaIdentity
    distributed_checkpoint_config_repository_relative_path: str
    distributed_checkpoint_config_sha256: str
    distributed_training_config_version: str = DISTRIBUTED_TRAINING_CONFIG_VERSION
    distributed_checkpoint_config_version: str = DISTRIBUTED_CHECKPOINT_CONFIG_VERSION
    raw_checkout_sha256_scheme: str = RAW_CHECKOUT_SHA256_SCHEME

    def __post_init__(self) -> None:
        observed = {
            item.name: (item.version, item.schema_repository_relative_path)
            for item in self.training.interfaces
        }
        if observed not in _FROZEN_INTERFACE_IDENTITY_PROFILES:
            raise ContractValidationError(
                "Distributed checkpoint requires one exact frozen interface profile: "
                "the accepted Model Input v1.0.2 profile or the separately versioned "
                "M2E.1 Model Input v1.1.0 profile"
            )
        m2fa_profile = (
            self.distributed_training_config_repository_relative_path
            == "configs/training/geoproof_m2fa_pilot_v0_1.yaml"
        )
        m2fa_pilot_b_profile = (
            self.distributed_training_config_repository_relative_path
            == "configs/training/geoproof_m2fa_pilot_b_v0_1.yaml"
        )
        m2fa_full_training_profile = (
            self.distributed_training_config_repository_relative_path
            in {
                "configs/training/geoproof_m2fa_full_training_v0_1.yaml",
                (
                    "configs/training/"
                    "geoproof_m2fa_full_training_w24_b1_fallback_v0_1.yaml"
                ),
            }
        )
        m2fa_recovery_b_profile = (
            self.distributed_training_config_repository_relative_path
            in {
                "configs/training/geoproof_m2fa_pilot_b_recovery_b_v0_1.yaml",
                "configs/training/geoproof_m2fa_pilot_b_recovery_b_v0_2.yaml",
                "configs/training/geoproof_m2fa_pilot_b_recovery_b_v0_3.yaml",
                "configs/training/geoproof_m2fa_pilot_b_recovery_b_v0_4.yaml",
            }
        )
        if observed == _CURRENT_INTERFACE_IDENTITIES:
            expected_manifest_schemas = (
                DISTRIBUTED_TRAINING_RUN_MANIFEST_VERSION,
                "schemas/geoproof_distributed_training_manifest_v0_1.schema.json",
                DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION,
                "schemas/geoproof_distributed_checkpoint_manifest_v0_1.schema.json",
            )
            expected_config_versions = (
                DISTRIBUTED_TRAINING_CONFIG_VERSION,
                DISTRIBUTED_CHECKPOINT_CONFIG_VERSION,
            )
            expected_config_paths = (
                "configs/training/geoproof_distributed_training_v0_1.yaml",
                "configs/training/geoproof_distributed_checkpoint_v0_1.yaml",
            )
        elif (
            m2fa_pilot_b_profile
            or m2fa_recovery_b_profile
            or m2fa_full_training_profile
        ):
            expected_manifest_schemas = (
                M2FA_DISTRIBUTED_TRAINING_RUN_MANIFEST_VERSION,
                "schemas/geoproof_m2fa_pilot_b_training_manifest_v0_1.schema.json",
                M2FA_DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION,
                "schemas/geoproof_distributed_checkpoint_manifest_v0_2.schema.json",
            )
            expected_config_versions = (
                M2FA_DISTRIBUTED_TRAINING_CONFIG_VERSION,
                M2FA_DISTRIBUTED_CHECKPOINT_CONFIG_VERSION,
            )
            if m2fa_full_training_profile:
                expected_config_paths = (
                    self.distributed_training_config_repository_relative_path,
                    (
                        "configs/training/"
                        "geoproof_m2fa_full_training_"
                        "distributed_checkpoint_v0_1.yaml"
                    ),
                )
            elif m2fa_recovery_b_profile:
                recovery_checkpoint_version = (
                    "v0_2"
                    if self.distributed_training_config_repository_relative_path.endswith(
                        ("_v0_3.yaml", "_v0_4.yaml")
                    )
                    else "v0_1"
                )
                expected_config_paths = (
                    self.distributed_training_config_repository_relative_path,
                    (
                        "configs/training/"
                        "geoproof_m2fa_pilot_b_recovery_b_"
                        f"distributed_checkpoint_{recovery_checkpoint_version}.yaml"
                    ),
                )
            else:
                expected_config_paths = (
                    "configs/training/geoproof_m2fa_pilot_b_v0_1.yaml",
                    (
                        "configs/training/"
                        "geoproof_m2fa_pilot_b_distributed_checkpoint_v0_1.yaml"
                    ),
                )
        elif m2fa_profile:
            expected_manifest_schemas = (
                M2FA_DISTRIBUTED_TRAINING_RUN_MANIFEST_VERSION,
                "schemas/geoproof_m2fa_training_manifest_v0_1.schema.json",
                M2FA_DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION,
                "schemas/geoproof_distributed_checkpoint_manifest_v0_2.schema.json",
            )
            expected_config_versions = (
                M2FA_DISTRIBUTED_TRAINING_CONFIG_VERSION,
                M2FA_DISTRIBUTED_CHECKPOINT_CONFIG_VERSION,
            )
            expected_config_paths = (
                "configs/training/geoproof_m2fa_pilot_v0_1.yaml",
                "configs/training/geoproof_m2fa_distributed_checkpoint_v0_1.yaml",
            )
        else:
            expected_manifest_schemas = (
                M2E1_DISTRIBUTED_TRAINING_RUN_MANIFEST_VERSION,
                "schemas/geoproof_m2e1_training_manifest_v0_2.schema.json",
                M2E1_DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION,
                "schemas/geoproof_distributed_checkpoint_manifest_v0_2.schema.json",
            )
            expected_config_versions = (
                M2E1_DISTRIBUTED_TRAINING_CONFIG_VERSION,
                M2E1_DISTRIBUTED_CHECKPOINT_CONFIG_VERSION,
            )
            expected_config_paths = (
                "configs/training/geoproof_m2e1_multinode_qualification_v0_2.yaml",
                "configs/training/geoproof_m2e1_distributed_checkpoint_v0_2.yaml",
            )
        if (
            self.distributed_training_manifest_schema.name
            != "distributed_training_manifest"
            or self.distributed_training_manifest_schema.version
            != expected_manifest_schemas[0]
            or self.distributed_training_manifest_schema.schema_repository_relative_path
            != expected_manifest_schemas[1]
            or self.distributed_checkpoint_manifest_schema.name
            != "distributed_checkpoint_manifest"
            or self.distributed_checkpoint_manifest_schema.version
            != expected_manifest_schemas[2]
            or self.distributed_checkpoint_manifest_schema.schema_repository_relative_path
            != expected_manifest_schemas[3]
            or self.distributed_checkpoint_schema.name != "distributed_checkpoint"
            or self.distributed_checkpoint_schema.version
            != DISTRIBUTED_CHECKPOINT_VERSION
            or self.distributed_checkpoint_schema.schema_repository_relative_path
            != "schemas/geoproof_distributed_checkpoint_v0_1.schema.json"
        ):
            raise ContractValidationError("Distributed schema identities are unsupported")
        for path, digest, field in (
            (
                self.distributed_training_config_repository_relative_path,
                self.distributed_training_config_sha256,
                "distributed training config",
            ),
            (
                self.distributed_checkpoint_config_repository_relative_path,
                self.distributed_checkpoint_config_sha256,
                "distributed checkpoint config",
            ),
        ):
            validate_repository_relative_posix_path(path, field=f"{field} path")
            validate_sha256(digest, field=f"{field} digest")
        if (
            (
                self.distributed_training_config_version,
                self.distributed_checkpoint_config_version,
            )
            != expected_config_versions
            or self.raw_checkout_sha256_scheme != RAW_CHECKOUT_SHA256_SCHEME
        ):
            raise ContractValidationError(
                "Distributed config version/digest scheme is unsupported"
            )
        if (
            self.distributed_training_config_repository_relative_path,
            self.distributed_checkpoint_config_repository_relative_path,
        ) != expected_config_paths:
            raise ContractValidationError("Distributed config path is unsupported")
        if self.training.objective_registry_config_repository_relative_path != (
            "configs/training/geoproof_pretraining_objectives_v0_1.yaml"
        ) or self.training.dataset_mixture_config_repository_relative_path != (
            "configs/training/geoproof_dataset_mixture_v0_1.yaml"
        ):
            raise ContractValidationError("Frozen training config path is unsupported")
        pinned_siglip2 = (
            SIGLIP2_MODEL_ID,
            SIGLIP2_REVISION,
            SIGLIP2_WEIGHT_SHA256,
            SIGLIP2_WEIGHT_SIZE_BYTES,
        )
        observed_artifacts = {
            (
                item.artifact_id,
                item.revision,
                item.content_sha256,
                item.size_bytes,
            )
            for item in self.training.pretrained_artifacts
        }
        if pinned_siglip2 not in observed_artifacts:
            raise ContractValidationError("Pinned SigLIP2 artifact identity is absent")

    def to_dict(self) -> dict[str, Any]:
        def schema_identity(value: SchemaIdentity) -> dict[str, Any]:
            return {
                **value.to_dict(),
                "schema_sha256_scheme": self.raw_checkout_sha256_scheme,
            }

        return {
            "training_checkpoint_identity": self.training.to_dict(),
            "training_checkpoint_identity_digest_schemes": {
                "architecture_config_sha256": self.raw_checkout_sha256_scheme,
                "interface_schema_sha256": self.raw_checkout_sha256_scheme,
                "objective_registry_config_sha256": self.raw_checkout_sha256_scheme,
                "dataset_mixture_config_sha256": self.raw_checkout_sha256_scheme,
            },
            "distributed_training_manifest_schema": (
                schema_identity(self.distributed_training_manifest_schema)
            ),
            "distributed_training_config": {
                "version": self.distributed_training_config_version,
                "repository_relative_path": (
                    self.distributed_training_config_repository_relative_path
                ),
                "sha256": self.distributed_training_config_sha256,
                "sha256_scheme": self.raw_checkout_sha256_scheme,
            },
            "distributed_checkpoint_manifest_schema": (
                schema_identity(self.distributed_checkpoint_manifest_schema)
            ),
            "distributed_checkpoint_schema": schema_identity(
                self.distributed_checkpoint_schema
            ),
            "distributed_checkpoint_config": {
                "version": self.distributed_checkpoint_config_version,
                "repository_relative_path": (
                    self.distributed_checkpoint_config_repository_relative_path
                ),
                "sha256": self.distributed_checkpoint_config_sha256,
                "sha256_scheme": self.raw_checkout_sha256_scheme,
            },
        }

    @property
    def semantic_sha256(self) -> str:
        return _canonical_sha256(self.to_dict())


@dataclass(frozen=True, slots=True)
class DistributedRankShardSaveResult:
    descriptor: DistributedRankShardDescriptor
    world_ledger_snapshot: DistributedArtifactBinding
    world_ledger_archive: DistributedArtifactBinding


@dataclass(frozen=True, slots=True)
class PublishedDistributedCheckpointManifest:
    execution_path: Path
    sha256: str
    size_bytes: int
    manifest_digest: str
    world_size: int


@dataclass(frozen=True, slots=True)
class LoadedDistributedCheckpoint:
    rank: int
    world_size: int
    progress: TrainingProgress
    model_state: Mapping[str, Any]
    optimizer_state: Mapping[str, Any]
    scheduler_state: Mapping[str, Any]
    rng_state: Mapping[str, Any]
    sampler_state: Mapping[str, Any]
    ownership_state: Mapping[str, Any]
    world_ledger_snapshot: DistributedArtifactBinding
    world_ledger_archive: DistributedArtifactBinding
    world_ledger_snapshot_bytes: bytes
    world_ledger_archive_bytes: bytes
    shard_sha256: str
    shard_size_bytes: int
    manifest_sha256: str
    manifest_size_bytes: int
    manifest_digest: str


def write_immutable_distributed_artifact(
    checkpoint_root: str | Path,
    checkpoint_relative_path: str,
    payload: bytes,
    *,
    kind: str,
    encoding: str,
) -> DistributedArtifactBinding:
    """Publish one immutable ledger/archive artifact and return its binding."""

    if not isinstance(payload, bytes):
        raise ContractValidationError("Distributed artifact payload must be bytes")
    destination = _checkpoint_path(
        Path(checkpoint_root), checkpoint_relative_path, field="distributed artifact path"
    )
    _write_immutable_bytes(payload, destination)
    return DistributedArtifactBinding(
        kind=kind,
        checkpoint_relative_path=checkpoint_relative_path,
        sha256=_file_sha256(destination),
        size_bytes=destination.stat().st_size,
        encoding=encoding,
    )


def write_immutable_distributed_artifact_pair(
    checkpoint_root: str | Path,
    primary_checkpoint_relative_path: str,
    alias_checkpoint_relative_path: str,
    payload: bytes,
    *,
    primary_kind: str,
    primary_encoding: str,
    alias_kind: str,
    alias_encoding: str,
) -> tuple[DistributedArtifactBinding, DistributedArtifactBinding]:
    """Publish one immutable extent under two manifest-bound artifact paths.

    Recovery checkpoints intentionally bind both a ledger snapshot and an
    archive.  When those payloads are byte-identical, publishing the archive
    as a hard link preserves both immutable paths without allocating the very
    large ledger buffer twice.
    """

    if not isinstance(payload, bytes):
        raise ContractValidationError("Distributed artifact payload must be bytes")
    root = Path(checkpoint_root)
    primary = _checkpoint_path(
        root,
        primary_checkpoint_relative_path,
        field="primary distributed artifact path",
    )
    alias = _checkpoint_path(
        root,
        alias_checkpoint_relative_path,
        field="alias distributed artifact path",
    )
    if primary == alias:
        raise ContractValidationError(
            "Distributed artifact primary and alias paths must differ"
        )

    _write_immutable_bytes(payload, primary)
    alias.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(primary, alias)
        _fsync_parent(alias)
    except OSError as error:
        # Keep the immutable primary extent as diagnostic evidence.  No
        # checkpoint manifest can be published until both bindings exist.
        raise ContractValidationError(
            "Checkpoint artifact alias publication failed: "
            f"primary={primary}, alias={alias}, cause={type(error).__name__}: {error}"
        ) from error

    primary_stat = primary.stat()
    alias_stat = alias.stat()
    if primary_stat.st_size != len(payload) or alias_stat.st_size != len(payload):
        raise ContractValidationError(
            "Checkpoint artifact pair size validation failed before manifest publication: "
            f"primary={primary}, alias={alias}, expected_bytes={len(payload)}, "
            f"primary_bytes={primary_stat.st_size}, alias_bytes={alias_stat.st_size}"
        )
    if (
        primary_stat.st_dev != alias_stat.st_dev
        or primary_stat.st_ino != alias_stat.st_ino
    ):
        raise ContractValidationError(
            "Checkpoint artifact alias does not reference the primary extent: "
            f"primary={primary}, alias={alias}"
        )
    digest = _file_sha256(primary)
    return (
        DistributedArtifactBinding(
            kind=primary_kind,
            checkpoint_relative_path=primary_checkpoint_relative_path,
            sha256=digest,
            size_bytes=primary_stat.st_size,
            encoding=primary_encoding,
        ),
        DistributedArtifactBinding(
            kind=alias_kind,
            checkpoint_relative_path=alias_checkpoint_relative_path,
            sha256=digest,
            size_bytes=alias_stat.st_size,
            encoding=alias_encoding,
        ),
    )


def _verify_artifact(root: Path, binding: DistributedArtifactBinding) -> bytes:
    """Return the exact immutable artifact buffer bound by ``binding``."""

    path = _checkpoint_path(
        root,
        binding.checkpoint_relative_path,
        field=f"{binding.kind} artifact path",
    )
    return _read_verified_bytes(
        path,
        expected_size_bytes=binding.size_bytes,
        expected_sha256=binding.sha256,
        field=f"{binding.kind} artifact",
    )


def _validate_rank_state_wrapper(
    value: object,
    *,
    name: str,
    rank: int,
    world_size: int,
) -> Mapping[str, Any]:
    required = {"rank", "world_size", "policy_id", "state"}
    if not isinstance(value, Mapping) or set(value) != required:
        raise ContractValidationError(f"Distributed {name} state envelope is not exact")
    if value["rank"] != rank or value["world_size"] != world_size:
        raise ContractValidationError(f"Distributed {name} rank/world-size binding mismatch")
    _validate_identifier(value["policy_id"], field=f"distributed {name} policy")
    if not isinstance(value["state"], Mapping):
        raise ContractValidationError(f"Distributed {name} payload is malformed")
    _reject_machine_paths(value, field=f"distributed {name} state")
    return value


def validate_profile_scoped_checkpoint_state(
    sampler: Mapping[str, Any],
    ownership: Mapping[str, Any],
    *,
    rank: int,
    world_size: int,
) -> tuple[PersistenceStreamCursor, ...]:
    """Validate exact stream-scoped cursor/ownership state for M2E resume."""

    sampler_required = {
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
    ownership_required = {
        "persistence_stream_policy_id",
        "ownership_policy_id",
        "owner_seed",
        "order_seed",
        "world_size",
        "catalog_digests",
        "stream_owners",
        "stream_owner_assignment_digest",
    }
    optional_sampler_fields = {"rank_validation_continuation"}
    if frozenset(sampler) not in {
        frozenset(sampler_required),
        frozenset(sampler_required | optional_sampler_fields),
    }:
        raise ContractValidationError(
            "Profile-scoped sampler checkpoint state is not exact"
        )
    if set(ownership) != ownership_required:
        raise ContractValidationError(
            "Profile-scoped ownership checkpoint state is not exact"
        )
    if (
        sampler["persistence_stream_policy_id"] != PERSISTENCE_STREAM_POLICY_ID
        or ownership["persistence_stream_policy_id"]
        != PERSISTENCE_STREAM_POLICY_ID
        or sampler["cursor_policy_id"] != PERSISTENCE_STREAM_CURSOR_POLICY_ID
        or sampler["checkpoint_policy_id"]
        != PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID
        or sampler["world_ledger_snapshot_stream_binding_scheme"]
        != PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME
        or ownership["ownership_policy_id"] != OWNER_RANK_SCHEME
    ):
        raise ContractValidationError(
            "Profile-scoped checkpoint policy identity differs"
        )
    _validate_nonnegative_int(
        sampler["next_global_step"], field="checkpoint next global step"
    )
    occurrences = sampler["component_occurrences"]
    mixture_state = sampler["mixture_state"]
    if not isinstance(occurrences, Mapping) or not isinstance(
        mixture_state, Mapping
    ):
        raise ContractValidationError(
            "Profile-scoped sampler progress state is malformed"
        )
    for component, count in occurrences.items():
        _validate_identifier(component, field="checkpoint component occurrence")
        _validate_nonnegative_int(
            count, field="checkpoint component occurrence count"
        )
    continuation = sampler.get("rank_validation_continuation")
    if continuation is not None:
        legacy_continuation_fields = {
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
        segmented_continuation_fields = legacy_continuation_fields | {
            "step_records_start_optimizer_step"
        }
        if not isinstance(continuation, Mapping) or frozenset(continuation) not in {
            frozenset(legacy_continuation_fields),
            frozenset(segmented_continuation_fields),
        }:
            raise ContractValidationError(
                "Rank validation continuation envelope is not exact"
            )
        segmented = "step_records_start_optimizer_step" in continuation
        expected_format_id = (
            M2E_SEGMENTED_RANK_VALIDATION_CONTINUATION_FORMAT_ID
            if segmented
            else M2E_RANK_VALIDATION_CONTINUATION_FORMAT_ID
        )
        if (
            continuation["format_id"] != expected_format_id
            or continuation["digest_scheme"]
            != M2E_RANK_VALIDATION_CONTINUATION_DIGEST_SCHEME
            or continuation["rank"] != rank
            or continuation["world_size"] != world_size
        ):
            raise ContractValidationError(
                "Rank validation continuation identity differs"
            )
        completed = _validate_nonnegative_int(
            continuation["completed_global_steps"],
            field="rank validation completed global steps",
        )
        records = continuation["step_records"]
        records_start = (
            _validate_nonnegative_int(
                continuation["step_records_start_optimizer_step"],
                field="rank validation step-record start optimizer step",
            )
            if segmented
            else 1
        )
        expected_record_count = completed - records_start + 1
        if (
            completed != sampler["next_global_step"]
            or records_start < 1
            or records_start > completed
            or not isinstance(records, list)
            or len(records) != expected_record_count
            or not all(isinstance(item, Mapping) for item in records)
            or not isinstance(continuation["diagnostic_state"], Mapping)
            or not isinstance(continuation["initial_boundary"], Mapping)
        ):
            raise ContractValidationError(
                "Rank validation continuation progress/history is malformed"
            )
        if segmented:
            observed_optimizer_steps = [
                item.get("optimizer_step") for item in records
            ]
            if observed_optimizer_steps != list(
                range(records_start, completed + 1)
            ):
                raise ContractValidationError(
                    "Rank validation continuation optimizer-step sequence differs"
                )
        validate_sha256(
            continuation["payload_sha256"],
            field="rank validation continuation digest",
        )
        digest_input = dict(continuation)
        digest_input["payload_sha256"] = None
        if continuation["payload_sha256"] != _canonical_compact_sha256(
            digest_input
        ):
            raise ContractValidationError(
                "Rank validation continuation digest differs"
            )
    cursors_raw = sampler["stream_cursors"]
    if not isinstance(cursors_raw, list):
        raise ContractValidationError(
            "Profile-scoped stream cursors must be a list"
        )
    cursors = tuple(
        PersistenceStreamCursor.from_payload(value) for value in cursors_raw
    )
    cursor_keys = tuple(value.persistence_stream_key for value in cursors)
    if cursor_keys != tuple(sorted(set(cursor_keys))):
        raise ContractValidationError(
            "Profile-scoped stream cursors must be sorted and unique"
        )
    snapshot_order = sampler["world_ledger_snapshot_stream_order"]
    expected_order = [value.canonical_json() for value in cursor_keys]
    if not isinstance(snapshot_order, list) or snapshot_order != expected_order:
        raise ContractValidationError(
            "World-ledger snapshot stream order differs from stream cursors"
        )
    snapshot_bindings = sampler["world_ledger_snapshot_stream_bindings"]
    if not isinstance(snapshot_bindings, list):
        raise ContractValidationError(
            "World-ledger snapshot stream bindings must be a list"
        )
    binding_keys: list[PersistenceStreamKey] = []
    for binding in snapshot_bindings:
        if not isinstance(binding, Mapping) or set(binding) != {
            "persistence_stream_key",
            "canonical_singular_snapshot_sha256",
            "canonical_singular_snapshot_size_bytes",
        }:
            raise ContractValidationError(
                "World-ledger snapshot stream binding is not exact"
            )
        binding_keys.append(
            PersistenceStreamKey.from_payload(binding["persistence_stream_key"])
        )
        validate_sha256(
            binding["canonical_singular_snapshot_sha256"],
            field="canonical singular stream snapshot digest",
        )
        if (
            _validate_nonnegative_int(
                binding["canonical_singular_snapshot_size_bytes"],
                field="canonical singular stream snapshot size",
            )
            < 1
        ):
            raise ContractValidationError(
                "Canonical singular stream snapshot must be nonempty"
            )
    if tuple(binding_keys) != cursor_keys:
        raise ContractValidationError(
            "World-ledger snapshot stream bindings differ from stream cursors"
        )

    if ownership["world_size"] != world_size:
        raise ContractValidationError(
            "Profile-scoped ownership state world size differs"
        )
    owner_seed = _validate_seed(
        ownership["owner_seed"], field="persistence-stream owner seed"
    )
    _validate_seed(ownership["order_seed"], field="persistence-stream order seed")
    catalog_digests = ownership["catalog_digests"]
    if not isinstance(catalog_digests, Mapping):
        raise ContractValidationError(
            "Profile-scoped catalog digests are malformed"
        )
    for component, digest in catalog_digests.items():
        _validate_identifier(component, field="checkpoint catalog component")
        validate_sha256(digest, field="checkpoint catalog digest")

    owner_rows = ownership["stream_owners"]
    if not isinstance(owner_rows, list):
        raise ContractValidationError(
            "Profile-scoped stream owners must be a list"
        )
    owner_keys: list[PersistenceStreamKey] = []
    owners: dict[PersistenceStreamKey, int] = {}
    for row in owner_rows:
        if not isinstance(row, Mapping) or set(row) != {
            "persistence_stream_key",
            "owner_rank",
        }:
            raise ContractValidationError(
                "Profile-scoped stream-owner row is not exact"
            )
        key = PersistenceStreamKey.from_payload(row["persistence_stream_key"])
        owner = _validate_nonnegative_int(
            row["owner_rank"], field="persistence-stream owner rank"
        )
        if owner >= world_size or owner != stable_owner_rank(
            key, world_size=world_size, owner_seed=owner_seed
        ):
            raise ContractValidationError(
                "Profile-scoped stream owner assignment differs"
            )
        owner_keys.append(key)
        owners[key] = owner
    if tuple(owner_keys) != tuple(sorted(set(owner_keys))):
        raise ContractValidationError(
            "Profile-scoped stream-owner rows must be sorted and unique"
        )
    validate_sha256(
        ownership["stream_owner_assignment_digest"],
        field="persistence-stream owner assignment digest",
    )
    if ownership["stream_owner_assignment_digest"] != (
        persistence_stream_owner_assignment_digest(owner_rows)
    ):
        raise ContractValidationError(
            "Profile-scoped stream-owner assignment digest differs"
        )
    if any(key not in owners or owners[key] != rank for key in cursor_keys):
        raise ContractValidationError(
            "Rank checkpoint contains a cursor for a foreign persistence stream"
        )
    return cursors


def _validate_m2e_checkpoint_policy_pair(
    sampler: Mapping[str, Any],
    ownership: Mapping[str, Any],
    *,
    rank: int,
    world_size: int,
) -> None:
    sampler_policy = sampler["policy_id"]
    ownership_policy = ownership["policy_id"]
    is_m2e_sampler = sampler_policy == DISTRIBUTED_SAMPLING_POLICY_ID
    is_m2e_ownership = ownership_policy == OWNER_RANK_SCHEME
    if is_m2e_sampler != is_m2e_ownership:
        raise ContractValidationError(
            "M2E sampler/ownership checkpoint policies are not paired"
        )
    if is_m2e_sampler:
        validate_profile_scoped_checkpoint_state(
            sampler["state"],
            ownership["state"],
            rank=rank,
            world_size=world_size,
        )


def _rank_state_policy_binding(
    sampler: Mapping[str, Any],
    ownership: Mapping[str, Any],
) -> dict[str, Any]:
    m2e = sampler["policy_id"] == DISTRIBUTED_SAMPLING_POLICY_ID
    if m2e:
        sampler_state = sampler["state"]
        # Stream cursors and their positional snapshot order are rank-local by
        # construction.  Every other sampler field and the complete ownership
        # state are shared continuation identity and must agree across ranks.
        # Keeping this exclusion explicit makes a future state-field addition
        # shared (and therefore fail-closed) unless the checkpoint contract is
        # deliberately versioned to classify it as rank-local.
        shared_sampler_state = {
            key: value
            for key, value in sampler_state.items()
            if key
            not in {
                "stream_cursors",
                "world_ledger_snapshot_stream_order",
                "world_ledger_snapshot_stream_bindings",
                "rank_validation_continuation",
            }
        }
        continuation_payload = {
            "digest_scheme": M2E_SHARED_CONTINUATION_STATE_DIGEST_SCHEME,
            "shared_sampler_state": shared_sampler_state,
            "shared_ownership_state": ownership["state"],
        }
        _reject_machine_paths(
            continuation_payload,
            field="M2E shared continuation state",
        )
        continuation_digest = _canonical_sha256(continuation_payload)
    else:
        continuation_digest = None
    return {
        "sampler_policy_id": sampler["policy_id"],
        "ownership_policy_id": ownership["policy_id"],
        "persistence_stream_policy_id": (
            sampler["state"]["persistence_stream_policy_id"] if m2e else None
        ),
        "cursor_policy_id": sampler["state"]["cursor_policy_id"] if m2e else None,
        "checkpoint_policy_id": (
            sampler["state"]["checkpoint_policy_id"] if m2e else None
        ),
        "stream_owner_assignment_digest": (
            ownership["state"]["stream_owner_assignment_digest"] if m2e else None
        ),
        "persistence_stream_snapshot_binding_scheme": (
            PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME if m2e else None
        ),
        "shared_continuation_state_digest_scheme": (
            M2E_SHARED_CONTINUATION_STATE_DIGEST_SCHEME if m2e else None
        ),
        "shared_continuation_state_sha256": continuation_digest,
    }


def _validate_rng_state(
    state: object,
    *,
    topology: DistributedTopology,
    rank: int,
) -> Mapping[str, Any]:
    legacy_required = {
        "format_version",
        "determinism_policy",
        "python_state",
        "numpy_state",
        "torch_cpu_state",
        "torch_xpu_states_by_rank",
    }
    current_required = legacy_required | {"torch_cuda_states_by_rank"}
    if not isinstance(state, Mapping):
        raise ContractValidationError("Distributed rank RNG state is not exact")
    fields = set(state)
    version = state.get("format_version")
    if not (
        (fields == legacy_required and version == "0.1.0")
        or (fields == current_required and version == "0.2.0")
    ) or state["determinism_policy"] != DETERMINISM_POLICY_ID:
        raise ContractValidationError("Distributed rank RNG policy is unsupported")
    cpu = state["torch_cpu_state"]
    xpu = state["torch_xpu_states_by_rank"]
    cuda = state.get("torch_cuda_states_by_rank", [])
    if not isinstance(cpu, torch.Tensor) or cpu.device.type != "cpu":
        raise ContractValidationError("Distributed rank CPU RNG state is malformed")
    if not isinstance(xpu, list) or not all(
        isinstance(item, torch.Tensor) and item.device.type == "cpu" for item in xpu
    ):
        raise ContractValidationError("Distributed rank XPU RNG state is malformed")
    if not isinstance(cuda, list) or not all(
        isinstance(item, torch.Tensor) and item.device.type == "cpu" for item in cuda
    ):
        raise ContractValidationError("Distributed rank CUDA RNG state is malformed")
    placement = topology.placements[rank]
    if topology.device_type == "xpu":
        if placement.device_index >= len(xpu):
            raise ContractValidationError(
                "Distributed XPU RNG state does not cover the rank device placement"
            )
        if cuda:
            raise ContractValidationError(
                "Distributed XPU checkpoint cannot contain CUDA RNG state"
            )
    elif topology.device_type == "cuda":
        if placement.device_index >= len(cuda):
            raise ContractValidationError(
                "Distributed CUDA RNG state does not cover the rank device placement"
            )
        if xpu:
            raise ContractValidationError(
                "Distributed CUDA checkpoint cannot contain XPU RNG state"
            )
    elif xpu or cuda:
        raise ContractValidationError(
            "Distributed CPU checkpoint cannot contain accelerator RNG state"
        )
    if not isinstance(state["python_state"], Mapping) or not isinstance(
        state["numpy_state"], Mapping
    ):
        raise ContractValidationError("Distributed host RNG state is malformed")
    return state


def distributed_rank_local_rng_state_digest(
    state: Mapping[str, Any],
    *,
    topology: DistributedTopology,
    rank: int,
) -> Mapping[str, object]:
    """Digest only the RNG state a distributed rank is allowed to restore."""

    validated = _validate_rng_state(state, topology=topology, rank=rank)

    def portable(value: object) -> object:
        if isinstance(value, torch.Tensor):
            contiguous = (
                value.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
            )
            raw = contiguous.numpy().tobytes()
            return {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "raw_sha256": hashlib.sha256(raw).hexdigest(),
            }
        if isinstance(value, Mapping):
            return {
                str(key): portable(item)
                for key, item in sorted(value.items(), key=lambda item: str(item[0]))
            }
        if isinstance(value, (tuple, list)):
            return [portable(item) for item in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        raise ContractValidationError(
            "Distributed rank RNG digest contains an unsupported value"
        )

    placement = topology.placements[rank]
    xpu_states = validated["torch_xpu_states_by_rank"]
    cuda_states = validated.get("torch_cuda_states_by_rank", [])
    owned_xpu_state = (
        xpu_states[placement.device_index]
        if topology.device_type == "xpu"
        else None
    )
    owned_cuda_state = (
        cuda_states[placement.device_index]
        if topology.device_type == "cuda"
        else None
    )
    payload = {
        "format_version": validated["format_version"],
        "determinism_policy": validated["determinism_policy"],
        "rank": rank,
        "device_type": topology.device_type,
        "owned_device_index": (
            placement.device_index
            if topology.device_type in {"xpu", "cuda"}
            else None
        ),
        "python_state": portable(validated["python_state"]),
        "numpy_state": portable(validated["numpy_state"]),
        "torch_cpu_state": portable(validated["torch_cpu_state"]),
        "owned_xpu_state": portable(owned_xpu_state),
        "owned_cuda_state": portable(owned_cuda_state),
    }
    return {
        "scheme": (
            DISTRIBUTED_RANK_LOCAL_CUDA_RNG_DIGEST_SCHEME
            if topology.device_type == "cuda"
            else DISTRIBUTED_RANK_LOCAL_RNG_DIGEST_SCHEME
        ),
        "digest": _canonical_sha256(payload),
    }


def _restore_distributed_rank_rng(
    state: Mapping[str, Any],
    *,
    topology: DistributedTopology,
    rank: int,
) -> None:
    """Restore host generators and only this process's owned accelerator RNG.

    The frozen single-process helper intentionally restores every captured XPU
    device.  That behavior is not safe when every Aurora rank sees all twelve
    FLAT tiles: one process must never mutate another rank's device generator.
    Restore the historical host/CPU envelope with an empty XPU list, then set
    exactly the device recorded for this rank.
    """

    validated = _validate_rng_state(state, topology=topology, rank=rank)
    setter: Any = None
    state_field: str | None = None
    device_index: int | None = None
    if topology.device_type == "xpu":
        xpu = getattr(torch, "xpu", None)
        setter = None if xpu is None else getattr(xpu, "set_rng_state", None)
        if xpu is None or not xpu.is_available() or setter is None:
            raise ContractValidationError(
                "Distributed checkpoint contains XPU RNG state but rank-local restore is unavailable"
            )
        device_index = topology.placements[rank].device_index
        state_field = "torch_xpu_states_by_rank"
    elif topology.device_type == "cuda":
        cuda = getattr(torch, "cuda", None)
        setter = None if cuda is None else getattr(cuda, "set_rng_state", None)
        if cuda is None or not cuda.is_available() or setter is None:
            raise ContractValidationError(
                "Distributed checkpoint contains CUDA RNG state but rank-local restore is unavailable"
            )
        device_index = topology.placements[rank].device_index
        state_field = "torch_cuda_states_by_rank"
    host_state = dict(validated)
    host_state["torch_xpu_states_by_rank"] = []
    if "torch_cuda_states_by_rank" in host_state:
        host_state["torch_cuda_states_by_rank"] = []
    restore_rng_state(host_state)
    if setter is not None and device_index is not None and state_field is not None:
        setter(
            validated[state_field][device_index].detach().cpu(),
            device=device_index,
        )


def save_distributed_rank_shard(
    checkpoint_root: str | Path,
    checkpoint_relative_path: str,
    *,
    run_id: str,
    checkpoint_id: str,
    base_seed: int,
    rank: int,
    topology: DistributedTopology,
    identity: DistributedCheckpointIdentity,
    progress: TrainingProgress,
    model_state: Mapping[str, Any],
    optimizer_state: Mapping[str, Any],
    scheduler_state: Mapping[str, Any],
    sampler_policy_id: str,
    sampler_state: Mapping[str, Any],
    ownership_policy_id: str,
    ownership_state: Mapping[str, Any],
    world_ledger_snapshot: DistributedArtifactBinding,
    world_ledger_archive: DistributedArtifactBinding,
    rng_state: Mapping[str, Any] | None = None,
) -> DistributedRankShardSaveResult:
    """Publish one immutable, weights-only-loadable rank shard."""

    _validate_identifier(run_id, field="distributed run ID")
    _validate_identifier(checkpoint_id, field="distributed checkpoint ID")
    _validate_seed(base_seed, field="distributed base seed")
    if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < topology.world_size:
        raise ContractValidationError("Distributed rank is out of range")
    if world_ledger_snapshot.kind != "world_ledger_snapshot":
        raise ContractValidationError("Rank shard requires a world-ledger snapshot binding")
    if world_ledger_archive.kind != "world_ledger_archive":
        raise ContractValidationError("Rank shard requires a world-ledger archive binding")
    root = Path(checkpoint_root)
    _verify_artifact(root, world_ledger_snapshot)
    _verify_artifact(root, world_ledger_archive)
    if rng_state is None:
        captured_rng = capture_rng_state()
        if topology.device_type == "cpu":
            # RNG capture reflects every accelerator visible to the process,
            # while a distributed checkpoint is scoped to its declared
            # topology.  A CPU job running on an accelerator-capable host must
            # not accidentally bind ambient XPU generators into its shard.
            captured_rng["torch_xpu_states_by_rank"] = []
            captured_rng["torch_cuda_states_by_rank"] = []
    else:
        captured_rng = _portable_copy(rng_state)
    _validate_rng_state(captured_rng, topology=topology, rank=rank)
    sampler = {
        "rank": rank,
        "world_size": topology.world_size,
        "policy_id": _validate_identifier(
            sampler_policy_id, field="distributed sampler policy"
        ),
        "state": _portable_copy(sampler_state),
    }
    ownership = {
        "rank": rank,
        "world_size": topology.world_size,
        "policy_id": _validate_identifier(
            ownership_policy_id, field="distributed ownership policy"
        ),
        "state": _portable_copy(ownership_state),
    }
    _validate_rank_state_wrapper(
        sampler,
        name="sampler",
        rank=rank,
        world_size=topology.world_size,
    )
    _validate_rank_state_wrapper(
        ownership,
        name="ownership",
        rank=rank,
        world_size=topology.world_size,
    )
    _validate_m2e_checkpoint_policy_pair(
        sampler,
        ownership,
        rank=rank,
        world_size=topology.world_size,
    )
    payload: dict[str, Any] = {
        "format_id": DISTRIBUTED_RANK_SHARD_FORMAT_ID,
        "checkpoint_version": DISTRIBUTED_CHECKPOINT_VERSION,
        "run_id": run_id,
        "checkpoint_id": checkpoint_id,
        "base_seed": base_seed,
        "rank": rank,
        "world_size": topology.world_size,
        "topology_sha256": topology.semantic_sha256,
        "frozen_identity_sha256": identity.semantic_sha256,
        "progress": progress.to_dict(),
        "progress_sha256": _canonical_sha256(progress.to_dict()),
        "model_state": _portable_copy(model_state),
        "optimizer_state": _portable_copy(optimizer_state),
        "scheduler_state": _portable_copy(scheduler_state),
        "rng_state": captured_rng,
        "sampler_state": sampler,
        "ownership_state": ownership,
        "world_ledger_snapshot": world_ledger_snapshot.to_dict(),
        "world_ledger_archive": world_ledger_archive.to_dict(),
        "determinism_policy": DETERMINISM_POLICY_ID,
        "resume_policy": RESUME_POLICY_ID,
    }
    _reject_machine_paths(payload, field="distributed rank checkpoint semantic content")
    destination = _checkpoint_path(
        root, checkpoint_relative_path, field="distributed rank shard path"
    )
    _write_immutable_torch(payload, destination)
    descriptor = DistributedRankShardDescriptor(
        rank=rank,
        checkpoint_relative_path=checkpoint_relative_path,
        sha256=_file_sha256(destination),
        size_bytes=destination.stat().st_size,
    )
    return DistributedRankShardSaveResult(
        descriptor=descriptor,
        world_ledger_snapshot=world_ledger_snapshot,
        world_ledger_archive=world_ledger_archive,
    )


_SHARD_FIELDS = {
    "format_id",
    "checkpoint_version",
    "run_id",
    "checkpoint_id",
    "base_seed",
    "rank",
    "world_size",
    "topology_sha256",
    "frozen_identity_sha256",
    "progress",
    "progress_sha256",
    "model_state",
    "optimizer_state",
    "scheduler_state",
    "rng_state",
    "sampler_state",
    "ownership_state",
    "world_ledger_snapshot",
    "world_ledger_archive",
    "determinism_policy",
    "resume_policy",
}


def _load_and_validate_shard(
    root: Path,
    descriptor: DistributedRankShardDescriptor,
    *,
    run_id: str,
    checkpoint_id: str,
    base_seed: int,
    rank: int,
    topology: DistributedTopology,
    identity: DistributedCheckpointIdentity,
    progress: TrainingProgress,
) -> tuple[
    Mapping[str, Any],
    DistributedArtifactBinding,
    DistributedArtifactBinding,
    bytes,
    bytes,
]:
    path = _checkpoint_path(
        root, descriptor.checkpoint_relative_path, field="distributed rank shard path"
    )
    raw_shard = _read_verified_bytes(
        path,
        expected_size_bytes=descriptor.size_bytes,
        expected_sha256=descriptor.sha256,
        field="Distributed rank shard",
    )
    try:
        payload = torch.load(
            io.BytesIO(raw_shard), map_location="cpu", weights_only=True
        )
    except Exception as error:
        raise ContractValidationError(
            "Distributed rank shard is corrupt or not weights-only loadable"
        ) from error
    if not isinstance(payload, Mapping) or set(payload) != _SHARD_FIELDS:
        raise ContractValidationError("Distributed rank shard fields are not exact")
    if (
        payload["format_id"] != DISTRIBUTED_RANK_SHARD_FORMAT_ID
        or payload["checkpoint_version"] != DISTRIBUTED_CHECKPOINT_VERSION
        or payload["run_id"] != run_id
        or payload["checkpoint_id"] != checkpoint_id
        or payload["base_seed"] != base_seed
        or payload["rank"] != rank
        or descriptor.rank != rank
        or payload["world_size"] != topology.world_size
        or payload["topology_sha256"] != topology.semantic_sha256
        or payload["frozen_identity_sha256"] != identity.semantic_sha256
        or payload["determinism_policy"] != DETERMINISM_POLICY_ID
        or payload["resume_policy"] != RESUME_POLICY_ID
    ):
        raise ContractValidationError("Distributed rank shard identity binding mismatch")
    observed_progress = TrainingProgress.from_dict(payload["progress"])
    if observed_progress != progress or payload["progress_sha256"] != _canonical_sha256(
        progress.to_dict()
    ):
        raise ContractValidationError("Distributed rank shard progress binding mismatch")
    for field in ("model_state", "optimizer_state", "scheduler_state"):
        if not isinstance(payload[field], Mapping):
            raise ContractValidationError(f"Distributed {field} is malformed")
    _validate_rng_state(payload["rng_state"], topology=topology, rank=rank)
    _validate_rank_state_wrapper(
        payload["sampler_state"],
        name="sampler",
        rank=rank,
        world_size=topology.world_size,
    )
    _validate_rank_state_wrapper(
        payload["ownership_state"],
        name="ownership",
        rank=rank,
        world_size=topology.world_size,
    )
    _validate_m2e_checkpoint_policy_pair(
        payload["sampler_state"],
        payload["ownership_state"],
        rank=rank,
        world_size=topology.world_size,
    )
    ledger = DistributedArtifactBinding.from_dict(payload["world_ledger_snapshot"])
    archive = DistributedArtifactBinding.from_dict(payload["world_ledger_archive"])
    if ledger.kind != "world_ledger_snapshot" or archive.kind != "world_ledger_archive":
        raise ContractValidationError("Distributed ledger/archive artifact kind mismatch")
    ledger_bytes = _verify_artifact(root, ledger)
    if (
        archive.sha256 == ledger.sha256
        and archive.size_bytes == ledger.size_bytes
    ):
        archive_path = _checkpoint_path(
            root,
            archive.checkpoint_relative_path,
            field=f"{archive.kind} artifact path",
        )
        try:
            archive_size = archive_path.stat().st_size
        except OSError as error:
            raise ContractValidationError(
                f"{archive.kind} artifact cannot be read"
            ) from error
        try:
            ledger_stat = _checkpoint_path(
                root,
                ledger.checkpoint_relative_path,
                field=f"{ledger.kind} artifact path",
            ).stat()
            archive_stat = archive_path.stat()
        except OSError as error:
            raise ContractValidationError(
                f"{archive.kind} artifact cannot be read"
            ) from error
        same_immutable_extent = (
            ledger_stat.st_dev == archive_stat.st_dev
            and ledger_stat.st_ino == archive_stat.st_ino
        )
        if (
            not archive_path.is_file()
            or archive_size != archive.size_bytes
            or (
                not same_immutable_extent
                and _file_sha256(archive_path) != archive.sha256
            )
        ):
            raise ContractValidationError(
                f"{archive.kind} artifact digest/size mismatch"
            )
        # SHA-256 plus size is the checkpoint's content-identity scheme. The
        # A hard-linked alias is the already-authenticated immutable snapshot
        # extent and needs no second multi-gigabyte read.  Relocated
        # checkpoints that did not preserve hard links still stream and hash
        # the second path independently above.
        archive_bytes = ledger_bytes
    else:
        archive_bytes = _verify_artifact(root, archive)
    _reject_machine_paths(payload, field="distributed rank checkpoint semantic content")
    return payload, ledger, archive, ledger_bytes, archive_bytes


def publish_distributed_checkpoint_manifest(
    checkpoint_root: str | Path,
    manifest_checkpoint_relative_path: str,
    *,
    run_id: str,
    checkpoint_id: str,
    base_seed: int,
    topology: DistributedTopology,
    identity: DistributedCheckpointIdentity,
    progress: TrainingProgress,
    rank_shards: Sequence[DistributedRankShardDescriptor],
) -> PublishedDistributedCheckpointManifest:
    """Verify every rank/artifact and atomically publish the global manifest last."""

    _validate_identifier(run_id, field="distributed run ID")
    _validate_identifier(checkpoint_id, field="distributed checkpoint ID")
    _validate_seed(base_seed, field="distributed base seed")
    ordered = tuple(sorted(rank_shards, key=lambda item: item.rank))
    if tuple(item.rank for item in ordered) != tuple(range(topology.world_size)):
        raise ContractValidationError("Distributed manifest rank shards are not contiguous")
    paths = [item.checkpoint_relative_path for item in ordered]
    if len(paths) != len(set(paths)):
        raise ContractValidationError("Distributed manifest reuses a rank-shard path")
    root = Path(checkpoint_root)
    rank_entries: list[dict[str, Any]] = []
    artifact_paths: set[str] = set()
    sampler_policies: set[str] = set()
    ownership_policies: set[str] = set()
    rank_state_policy_bindings: list[dict[str, Any]] = []
    for rank, descriptor in enumerate(ordered):
        payload, ledger, archive, _ledger_bytes, _archive_bytes = (
            _load_and_validate_shard(
                root,
                descriptor,
                run_id=run_id,
                checkpoint_id=checkpoint_id,
                base_seed=base_seed,
                rank=rank,
                topology=topology,
                identity=identity,
                progress=progress,
            )
        )
        for binding in (ledger, archive):
            if binding.checkpoint_relative_path in artifact_paths:
                raise ContractValidationError(
                    "Distributed manifest reuses a rank artifact path"
                )
            artifact_paths.add(binding.checkpoint_relative_path)
        sampler_policies.add(payload["sampler_state"]["policy_id"])
        ownership_policies.add(payload["ownership_state"]["policy_id"])
        rank_state_policy_bindings.append(
            _rank_state_policy_binding(
                payload["sampler_state"], payload["ownership_state"]
            )
        )
        rank_entries.append(
            {
                "rank": rank,
                "shard": descriptor.to_dict(),
                "world_ledger_snapshot": ledger.to_dict(),
                "world_ledger_archive": archive.to_dict(),
            }
        )
    if len(sampler_policies) != 1 or len(ownership_policies) != 1:
        raise ContractValidationError("Distributed rank policy identities disagree")
    if any(
        value != rank_state_policy_bindings[0]
        for value in rank_state_policy_bindings[1:]
    ):
        raise ContractValidationError(
            "Distributed rank persistence policy bindings disagree"
        )
    manifest: dict[str, Any] = {
        "format_id": DISTRIBUTED_CHECKPOINT_MANIFEST_FORMAT_ID,
        "manifest_version": identity.distributed_checkpoint_manifest_schema.version,
        "checkpoint_version": DISTRIBUTED_CHECKPOINT_VERSION,
        "manifest_digest": None,
        "manifest_digest_scheme": MANIFEST_DIGEST_SCHEME,
        "run_id": run_id,
        "checkpoint_id": checkpoint_id,
        "base_seed": base_seed,
        "resume_policy": RESUME_POLICY_ID,
        "publication_policy": PUBLICATION_POLICY_ID,
        "rank_state_policies": rank_state_policy_bindings[0],
        "frozen_identity": identity.to_dict(),
        "frozen_identity_sha256": identity.semantic_sha256,
        "progress": progress.to_dict(),
        "progress_sha256": _canonical_sha256(progress.to_dict()),
        "topology": topology.to_dict(),
        "topology_sha256": topology.semantic_sha256,
        "rank_entries": rank_entries,
        "publication": {
            "complete": True,
            "contiguous_ranks": list(range(topology.world_size)),
            "verified_rank_shard_count": topology.world_size,
            "verified_referenced_artifact_count": 2 * topology.world_size,
            "manifest_published_last": True,
        },
    }
    manifest["manifest_digest"] = _canonical_sha256(manifest)
    destination = _checkpoint_path(
        root,
        manifest_checkpoint_relative_path,
        field="distributed global manifest path",
    )
    _write_immutable_bytes(_canonical_bytes(manifest), destination)
    return PublishedDistributedCheckpointManifest(
        execution_path=destination,
        sha256=_file_sha256(destination),
        size_bytes=destination.stat().st_size,
        manifest_digest=manifest["manifest_digest"],
        world_size=topology.world_size,
    )


_MANIFEST_FIELDS = {
    "format_id",
    "manifest_version",
    "checkpoint_version",
    "manifest_digest",
    "manifest_digest_scheme",
    "run_id",
    "checkpoint_id",
    "base_seed",
    "resume_policy",
    "publication_policy",
    "rank_state_policies",
    "frozen_identity",
    "frozen_identity_sha256",
    "progress",
    "progress_sha256",
    "topology",
    "topology_sha256",
    "rank_entries",
    "publication",
}


def _load_manifest(path: Path) -> tuple[Mapping[str, Any], str]:
    if not path.is_file():
        raise ContractValidationError("Distributed global manifest is missing")
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:
        raise ContractValidationError("Distributed manifest is not canonical LF UTF-8")
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ContractValidationError("Distributed manifest JSON is corrupt") from error
    if not isinstance(manifest, Mapping) or set(manifest) != _MANIFEST_FIELDS:
        raise ContractValidationError("Distributed manifest fields are not exact")
    if raw != _canonical_bytes(manifest):
        raise ContractValidationError("Distributed manifest bytes are not canonical")
    recorded = manifest["manifest_digest"]
    digest_input = dict(manifest)
    digest_input["manifest_digest"] = None
    if not isinstance(recorded, str) or recorded != _canonical_sha256(digest_input):
        raise ContractValidationError("Distributed manifest digest mismatch")
    return manifest, hashlib.sha256(raw).hexdigest()


def _topology_from_manifest(value: object) -> DistributedTopology:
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
        raise ContractValidationError("Distributed manifest topology fields are not exact")
    pbs = value["pbs"]
    execution_environment = value["execution_environment"]
    if execution_environment == "pbs":
        if not isinstance(pbs, Mapping) or set(pbs) != {
            "job_id",
            "queue",
            "select",
            "place",
        }:
            raise ContractValidationError("Distributed manifest PBS topology is not exact")
    elif execution_environment == "local":
        if pbs is not None:
            raise ContractValidationError("Local manifest topology must not claim PBS")
        pbs = {"job_id": None, "queue": None, "select": None, "place": None}
    else:
        raise ContractValidationError(
            "Distributed manifest execution environment is unsupported"
        )
    placements_raw = value["placements"]
    if not isinstance(placements_raw, list):
        raise ContractValidationError("Distributed manifest placements are malformed")
    placements: list[DistributedRankPlacement] = []
    for item in placements_raw:
        if not isinstance(item, Mapping) or set(item) != {
            "rank",
            "node_index",
            "local_rank",
            "device_index",
        }:
            raise ContractValidationError("Distributed manifest placement is not exact")
        placements.append(DistributedRankPlacement(**dict(item)))
    return DistributedTopology(
        world_size=value["world_size"],
        node_count=value["node_count"],
        processes_per_node=value["processes_per_node"],
        backend=value["backend"],
        device_type=value["device_type"],
        execution_environment=execution_environment,
        pbs_job_id=pbs["job_id"],
        pbs_queue=pbs["queue"],
        pbs_select=pbs["select"],
        pbs_place=pbs["place"],
        placements=tuple(placements),
    )


def _normalized_backend(process_group: dist.ProcessGroup) -> str:
    return str(dist.get_backend(group=process_group)).lower().rsplit(".", 1)[-1]


def _collective_verification_device(
    topology: DistributedTopology,
    *,
    rank: int,
) -> torch.device:
    if topology.device_type == "cpu":
        return torch.device("cpu")
    if topology.device_type == "cuda":
        if not torch.cuda.is_available():
            raise ContractValidationError(
                "Collective NCCL checkpoint verification requires an available CUDA device"
            )
        device_index = topology.placements[rank].device_index
        if torch.cuda.current_device() != device_index:
            raise ContractValidationError(
                "Collective checkpoint verification rank is not on its recorded CUDA device"
            )
        return torch.device("cuda", device_index)
    if not torch.xpu.is_available():
        raise ContractValidationError(
            "Collective XCCL checkpoint verification requires an available XPU"
        )
    device_index = topology.placements[rank].device_index
    if torch.xpu.current_device() != device_index:
        raise ContractValidationError(
            "Collective checkpoint verification rank is not on its recorded XPU"
        )
    return torch.device("xpu", device_index)


def load_distributed_checkpoint(
    checkpoint_root: str | Path,
    manifest_checkpoint_relative_path: str,
    *,
    expected_world_size: int,
    expected_rank: int,
    expected_identity: DistributedCheckpointIdentity,
    expected_run_id: str,
    expected_checkpoint_id: str,
    expected_base_seed: int,
    expected_manifest_sha256: str,
    restore_rank_rng: bool = True,
    verification_process_group: dist.ProcessGroup | None = None,
    verification_rendezvous_directory: str | Path | None = None,
    verification_rendezvous_phase_id: str = (
        "distributed-checkpoint-local-verification"
    ),
    verification_rendezvous_timeout_seconds: float = 3600.0,
    verification_phase_observer: (
        Callable[[Mapping[str, object]], None] | None
    ) = None,
) -> LoadedDistributedCheckpoint:
    """Validate the complete global checkpoint, then return exactly one rank.

    World-size and rank checks precede rank-shard loading and RNG restoration, so
    a topology mismatch cannot partially mutate resumed state.
    """

    _validate_nonnegative_int(expected_world_size, field="expected world size")
    _validate_nonnegative_int(expected_rank, field="expected rank")
    _validate_identifier(expected_run_id, field="expected run ID")
    _validate_identifier(expected_checkpoint_id, field="expected checkpoint ID")
    _validate_seed(expected_base_seed, field="expected base seed")
    root = Path(checkpoint_root)
    manifest_path = _checkpoint_path(
        root,
        manifest_checkpoint_relative_path,
        field="distributed global manifest path",
    )
    manifest, manifest_file_sha256 = _load_manifest(manifest_path)
    validate_sha256(expected_manifest_sha256, field="expected manifest digest")
    if manifest_file_sha256 != expected_manifest_sha256:
        raise ContractValidationError("Distributed manifest file digest mismatch")
    if (
        manifest["format_id"] != DISTRIBUTED_CHECKPOINT_MANIFEST_FORMAT_ID
        or manifest["manifest_version"]
        != expected_identity.distributed_checkpoint_manifest_schema.version
        or manifest["checkpoint_version"] != DISTRIBUTED_CHECKPOINT_VERSION
        or manifest["manifest_digest_scheme"] != MANIFEST_DIGEST_SCHEME
        or manifest["resume_policy"] != RESUME_POLICY_ID
        or manifest["publication_policy"] != PUBLICATION_POLICY_ID
    ):
        raise ContractValidationError("Distributed manifest version/policy is unsupported")
    rank_state_policies = manifest["rank_state_policies"]
    policy_fields = {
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
    if not isinstance(rank_state_policies, Mapping) or set(
        rank_state_policies
    ) != policy_fields:
        raise ContractValidationError(
            "Distributed manifest rank-state policies are not exact"
        )
    _validate_identifier(
        rank_state_policies["sampler_policy_id"],
        field="manifest sampler policy",
    )
    _validate_identifier(
        rank_state_policies["ownership_policy_id"],
        field="manifest ownership policy",
    )
    manifest_m2e = (
        rank_state_policies["sampler_policy_id"]
        == DISTRIBUTED_SAMPLING_POLICY_ID
    )
    if manifest_m2e:
        if rank_state_policies != {
            "sampler_policy_id": DISTRIBUTED_SAMPLING_POLICY_ID,
            "ownership_policy_id": OWNER_RANK_SCHEME,
            "persistence_stream_policy_id": PERSISTENCE_STREAM_POLICY_ID,
            "cursor_policy_id": PERSISTENCE_STREAM_CURSOR_POLICY_ID,
            "checkpoint_policy_id": PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID,
            "stream_owner_assignment_digest": rank_state_policies[
                "stream_owner_assignment_digest"
            ],
            "persistence_stream_snapshot_binding_scheme": (
                PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME
            ),
            "shared_continuation_state_digest_scheme": (
                M2E_SHARED_CONTINUATION_STATE_DIGEST_SCHEME
            ),
            "shared_continuation_state_sha256": rank_state_policies[
                "shared_continuation_state_sha256"
            ],
        }:
            raise ContractValidationError(
                "Distributed manifest persistence policies differ"
            )
        validate_sha256(
            rank_state_policies["stream_owner_assignment_digest"],
            field="manifest stream-owner assignment digest",
        )
        validate_sha256(
            rank_state_policies["shared_continuation_state_sha256"],
            field="manifest shared continuation-state digest",
        )
    elif any(
        rank_state_policies[field] is not None
        for field in (
            "persistence_stream_policy_id",
            "cursor_policy_id",
            "checkpoint_policy_id",
            "stream_owner_assignment_digest",
            "persistence_stream_snapshot_binding_scheme",
            "shared_continuation_state_digest_scheme",
            "shared_continuation_state_sha256",
        )
    ):
        raise ContractValidationError(
            "Legacy rank-state policy cannot claim persistence-stream bindings"
        )
    topology = _topology_from_manifest(manifest["topology"])
    if topology.world_size != expected_world_size:
        raise ContractValidationError(
            "Distributed resume requires the exact same world size"
        )
    if expected_rank >= expected_world_size:
        raise ContractValidationError("Distributed resume rank is out of range")
    if manifest["topology_sha256"] != topology.semantic_sha256:
        raise ContractValidationError("Distributed manifest topology digest mismatch")
    if (
        manifest["run_id"] != expected_run_id
        or manifest["checkpoint_id"] != expected_checkpoint_id
        or manifest["base_seed"] != expected_base_seed
    ):
        raise ContractValidationError("Distributed run/checkpoint/seed identity mismatch")
    if (
        manifest["frozen_identity"] != expected_identity.to_dict()
        or manifest["frozen_identity_sha256"] != expected_identity.semantic_sha256
        or _canonical_sha256(manifest["frozen_identity"])
        != manifest["frozen_identity_sha256"]
    ):
        raise ContractValidationError("Distributed frozen schema/config identity mismatch")
    progress = TrainingProgress.from_dict(manifest["progress"])
    if manifest["progress_sha256"] != _canonical_sha256(progress.to_dict()):
        raise ContractValidationError("Distributed global progress digest mismatch")
    publication = manifest["publication"]
    if not isinstance(publication, Mapping) or publication != {
        "complete": True,
        "contiguous_ranks": list(range(expected_world_size)),
        "verified_rank_shard_count": expected_world_size,
        "verified_referenced_artifact_count": 2 * expected_world_size,
        "manifest_published_last": True,
    }:
        raise ContractValidationError("Distributed checkpoint publication is incomplete")
    entries = manifest["rank_entries"]
    if not isinstance(entries, list) or len(entries) != expected_world_size:
        raise ContractValidationError("Distributed manifest rank entries are incomplete")
    parsed_entries: list[
        tuple[
            DistributedRankShardDescriptor,
            DistributedArtifactBinding,
            DistributedArtifactBinding,
        ]
    ] = []
    all_paths: set[str] = set()
    for rank, entry in enumerate(entries):
        if not isinstance(entry, Mapping) or set(entry) != {
            "rank",
            "shard",
            "world_ledger_snapshot",
            "world_ledger_archive",
        }:
            raise ContractValidationError("Distributed manifest rank entry is not exact")
        if entry["rank"] != rank:
            raise ContractValidationError("Distributed manifest rank entries are not contiguous")
        descriptor = DistributedRankShardDescriptor.from_dict(entry["shard"])
        ledger = DistributedArtifactBinding.from_dict(entry["world_ledger_snapshot"])
        archive = DistributedArtifactBinding.from_dict(entry["world_ledger_archive"])
        if descriptor.rank != rank or ledger.kind != "world_ledger_snapshot" or (
            archive.kind != "world_ledger_archive"
        ):
            raise ContractValidationError("Distributed manifest rank binding mismatch")
        for path in (
            descriptor.checkpoint_relative_path,
            ledger.checkpoint_relative_path,
            archive.checkpoint_relative_path,
        ):
            if path in all_paths:
                raise ContractValidationError("Distributed manifest reuses an artifact path")
            all_paths.add(path)
        parsed_entries.append((descriptor, ledger, archive))
    verified: tuple[
        Mapping[str, Any],
        DistributedArtifactBinding,
        DistributedArtifactBinding,
        bytes,
        bytes,
    ] | None = None

    def verify_rank(
        rank: int,
    ) -> tuple[
        Mapping[str, Any],
        DistributedArtifactBinding,
        DistributedArtifactBinding,
        bytes,
        bytes,
    ]:
        descriptor, manifest_ledger, manifest_archive = parsed_entries[rank]
        (
            payload,
            shard_ledger,
            shard_archive,
            ledger_bytes,
            archive_bytes,
        ) = _load_and_validate_shard(
            root,
            descriptor,
            run_id=expected_run_id,
            checkpoint_id=expected_checkpoint_id,
            base_seed=expected_base_seed,
            rank=rank,
            topology=topology,
            identity=expected_identity,
            progress=progress,
        )
        if shard_ledger != manifest_ledger or shard_archive != manifest_archive:
            raise ContractValidationError(
                "Distributed manifest/shard artifact binding mismatch"
            )
        if _rank_state_policy_binding(
            payload["sampler_state"], payload["ownership_state"]
        ) != rank_state_policies:
            raise ContractValidationError(
                "Distributed manifest/shard rank-state policy binding mismatch"
            )
        return payload, shard_ledger, shard_archive, ledger_bytes, archive_bytes

    if verification_process_group is None:
        if verification_rendezvous_directory is None:
            # Offline inspection has no peer rendezvous with which to establish
            # that every rank checked its own immutable state.  Verify every
            # referenced shard and artifact locally before exposing one rank.
            for rank in range(expected_world_size):
                rank_verified = verify_rank(rank)
                if rank == expected_rank:
                    verified = rank_verified
        else:
            # The production resume bootstrap intentionally verifies rank-local
            # checkpoint payloads before XCCL exists.  Immutable filesystem
            # verdicts provide the all-rank fail-closed gate without keeping
            # background oneCCL/MPI requests alive during skewed shared-storage
            # I/O.  No rank restores RNG or exposes state until all peers pass.
            local_error: Exception | None = None
            started = time.perf_counter()
            if verification_phase_observer is not None:
                verification_phase_observer(
                    {
                        "phase": "rank_local_checkpoint_verification",
                        "event": "start",
                        "rank": expected_rank,
                        "unix_time_ns": time.time_ns(),
                    }
                )
            try:
                verified = verify_rank(expected_rank)
            except Exception as error:
                local_error = error
                if verification_phase_observer is not None:
                    verification_phase_observer(
                        {
                            "phase": "rank_local_checkpoint_verification",
                            "event": "error",
                            "rank": expected_rank,
                            "unix_time_ns": time.time_ns(),
                            "duration_seconds": time.perf_counter() - started,
                            "error_type": type(error).__name__,
                            "error": str(error)[:2048],
                        }
                    )
            else:
                if verification_phase_observer is not None:
                    verification_phase_observer(
                        {
                            "phase": "rank_local_checkpoint_verification",
                            "event": "complete",
                            "rank": expected_rank,
                            "unix_time_ns": time.time_ns(),
                            "duration_seconds": time.perf_counter() - started,
                        }
                    )
            try:
                filesystem_rank_rendezvous(
                    verification_rendezvous_directory,
                    phase_id=verification_rendezvous_phase_id,
                    rank=expected_rank,
                    world_size=expected_world_size,
                    binding={
                        "run_id": expected_run_id,
                        "checkpoint_id": expected_checkpoint_id,
                        "manifest_sha256": expected_manifest_sha256,
                        "frozen_identity_sha256": expected_identity.semantic_sha256,
                        "world_size": expected_world_size,
                        "transport": "immutable_filesystem_pre_xccl",
                    },
                    local_error=local_error,
                    timeout_seconds=verification_rendezvous_timeout_seconds,
                )
            except ContractValidationError as error:
                raise ContractValidationError(
                    "Distributed pre-XCCL complete-checkpoint verification "
                    f"failed before RNG restore: {error}"
                ) from (local_error or error)
    else:
        if not dist.is_available() or not dist.is_initialized():
            raise ContractValidationError(
                "Collective checkpoint verification requires an initialized process group"
            )
        group_world_size = dist.get_world_size(group=verification_process_group)
        group_rank = dist.get_rank(group=verification_process_group)
        group_backend = _normalized_backend(verification_process_group)
        if group_world_size != expected_world_size or group_backend != topology.backend:
            raise ContractValidationError(
                "Checkpoint verification process group topology/backend differs"
            )
        device = _collective_verification_device(topology, rank=group_rank)
        rank_matches = torch.tensor(
            int(group_rank == expected_rank), dtype=torch.int32, device=device
        )
        dist.all_reduce(
            rank_matches,
            op=dist.ReduceOp.MIN,
            group=verification_process_group,
        )
        if int(rank_matches.item()) != 1:
            raise ContractValidationError(
                "Checkpoint verification process-group rank binding differs"
            )

        def observe_verification_phase(
            phase: str,
            event: str,
            *,
            duration_seconds: float | None = None,
            error: BaseException | None = None,
        ) -> None:
            if verification_phase_observer is None:
                return
            descriptor, ledger, archive = parsed_entries[expected_rank]
            row: dict[str, object] = {
                "phase": phase,
                "event": event,
                "rank": group_rank,
                "unix_time_ns": time.time_ns(),
                "rank_shard_size_bytes": descriptor.size_bytes,
                "world_ledger_snapshot_size_bytes": ledger.size_bytes,
                "world_ledger_archive_size_bytes": archive.size_bytes,
            }
            if duration_seconds is not None:
                row["duration_seconds"] = duration_seconds
            if error is not None:
                row["error_type"] = type(error).__name__
                row["error"] = str(error)[:2048]
            verification_phase_observer(row)

        local_error: Exception | None = None
        observe_verification_phase("rank_local_checkpoint_verification", "start")
        local_verification_started = time.perf_counter()
        try:
            verified = verify_rank(expected_rank)
        except Exception as error:  # every rank must still enter the verdict collective
            local_error = error
            observe_verification_phase(
                "rank_local_checkpoint_verification",
                "error",
                duration_seconds=time.perf_counter() - local_verification_started,
                error=error,
            )
        else:
            observe_verification_phase(
                "rank_local_checkpoint_verification",
                "complete",
                duration_seconds=time.perf_counter() - local_verification_started,
            )
        if verification_rendezvous_directory is not None:
            # Rank-local shard and World-Ledger payload sizes can differ by
            # tens of GiB.  Publish immutable local verdicts before asking
            # XCCL for a global verdict so fast ranks never hold an MPI request
            # while slower ranks are still performing shared-filesystem I/O.
            observe_verification_phase("filesystem_verdict_rendezvous", "start")
            rendezvous_started = time.perf_counter()
            try:
                filesystem_rank_rendezvous(
                    verification_rendezvous_directory,
                    phase_id=verification_rendezvous_phase_id,
                    rank=group_rank,
                    world_size=group_world_size,
                    binding={
                        "run_id": expected_run_id,
                        "checkpoint_id": expected_checkpoint_id,
                        "manifest_sha256": expected_manifest_sha256,
                        "frozen_identity_sha256": expected_identity.semantic_sha256,
                        "world_size": expected_world_size,
                    },
                    local_error=local_error,
                    timeout_seconds=verification_rendezvous_timeout_seconds,
                )
            except ContractValidationError as error:
                observe_verification_phase(
                    "filesystem_verdict_rendezvous",
                    "error",
                    duration_seconds=time.perf_counter() - rendezvous_started,
                    error=error,
                )
                raise ContractValidationError(
                    "Distributed complete-checkpoint verification failed before "
                    f"RNG restore: {error}"
                ) from (local_error or error)
            observe_verification_phase(
                "filesystem_verdict_rendezvous",
                "complete",
                duration_seconds=time.perf_counter() - rendezvous_started,
            )
        success = torch.tensor(
            int(local_error is None), dtype=torch.int32, device=device
        )
        dist.all_reduce(
            success,
            op=dist.ReduceOp.MIN,
            group=verification_process_group,
        )
        if int(success.item()) != 1:
            raise ContractValidationError(
                "Distributed complete-checkpoint verification failed before RNG restore"
            ) from local_error

    assert verified is not None
    payload, shard_ledger, shard_archive, ledger_bytes, archive_bytes = verified
    if restore_rank_rng:
        _restore_distributed_rank_rng(
            payload["rng_state"], topology=topology, rank=expected_rank
        )
    return LoadedDistributedCheckpoint(
        rank=expected_rank,
        world_size=expected_world_size,
        progress=progress,
        model_state=payload["model_state"],
        optimizer_state=payload["optimizer_state"],
        scheduler_state=payload["scheduler_state"],
        rng_state=payload["rng_state"],
        sampler_state=payload["sampler_state"]["state"],
        ownership_state=payload["ownership_state"]["state"],
        world_ledger_snapshot=shard_ledger,
        world_ledger_archive=shard_archive,
        world_ledger_snapshot_bytes=ledger_bytes,
        world_ledger_archive_bytes=archive_bytes,
        shard_sha256=parsed_entries[expected_rank][0].sha256,
        shard_size_bytes=parsed_entries[expected_rank][0].size_bytes,
        manifest_sha256=manifest_file_sha256,
        manifest_size_bytes=len(_canonical_bytes(manifest)),
        manifest_digest=manifest["manifest_digest"],
    )


__all__ = [
    "DISTRIBUTED_CHECKPOINT_VERSION",
    "DISTRIBUTED_CHECKPOINT_CONFIG_VERSION",
    "DISTRIBUTED_TRAINING_CONFIG_VERSION",
    "M2E1_DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION",
    "M2E1_DISTRIBUTED_TRAINING_RUN_MANIFEST_VERSION",
    "M2E1_DISTRIBUTED_CHECKPOINT_CONFIG_VERSION",
    "M2E1_DISTRIBUTED_TRAINING_CONFIG_VERSION",
    "M2FA_DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION",
    "M2FA_DISTRIBUTED_TRAINING_RUN_MANIFEST_VERSION",
    "M2FA_DISTRIBUTED_CHECKPOINT_CONFIG_VERSION",
    "M2FA_DISTRIBUTED_TRAINING_CONFIG_VERSION",
    "M2E_RANK_VALIDATION_CONTINUATION_FORMAT_ID",
    "M2E_SEGMENTED_RANK_VALIDATION_CONTINUATION_FORMAT_ID",
    "M2E_RANK_VALIDATION_CONTINUATION_DIGEST_SCHEME",
    "M2E_SHARED_CONTINUATION_STATE_DIGEST_SCHEME",
    "PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME",
    "DISTRIBUTED_RANK_SHARD_FORMAT_ID",
    "DISTRIBUTED_CHECKPOINT_MANIFEST_FORMAT_ID",
    "DISTRIBUTED_CHECKPOINT_MANIFEST_VERSION",
    "DISTRIBUTED_TRAINING_RUN_MANIFEST_VERSION",
    "DISTRIBUTED_RANK_LOCAL_RNG_DIGEST_SCHEME",
    "RAW_CHECKOUT_SHA256_SCHEME",
    "DistributedArtifactBinding",
    "DistributedCheckpointIdentity",
    "DistributedRankPlacement",
    "DistributedRankShardDescriptor",
    "DistributedRankShardSaveResult",
    "DistributedTopology",
    "LoadedDistributedCheckpoint",
    "PublishedDistributedCheckpointManifest",
    "load_distributed_checkpoint",
    "distributed_rank_local_rng_state_digest",
    "publish_distributed_checkpoint_manifest",
    "save_distributed_rank_shard",
    "validate_profile_scoped_checkpoint_state",
    "write_immutable_distributed_artifact",
    "write_immutable_distributed_artifact_pair",
]
