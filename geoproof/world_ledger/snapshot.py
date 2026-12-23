"""Deterministic, independently versioned world-ledger snapshots."""

from __future__ import annotations

import base64
from dataclasses import fields, is_dataclass
from enum import Enum
import hashlib
import json
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

import torch

from geoproof.exceptions import ContractValidationError
from geoproof.world_ledger.state import validate_world_ledger_state
from geoproof.world_ledger.types import (
    WORLD_LEDGER_INTERFACE_VERSION,
    WORLD_LEDGER_SNAPSHOT_VERSION,
    AssociationEdgeRecord,
    AssignmentRouteCode,
    CandidateRelationCode,
    ConflictStateCode,
    ContextKindCode,
    ContextMemoryRecord,
    EvidenceLineageRecord,
    EvidenceOriginCode,
    HypothesisLifecycleCode,
    LeafSourceLineage,
    LedgerFrameSource,
    MotionOriginCode,
    MotionTimeBasisCode,
    RetiredWorldEntity,
    RetiredWorldHypothesis,
    TypedWorldGeometry,
    UpdateEventCode,
    UpdateLineageRecord,
    WorldContextMemory,
    WorldLedgerBatchState,
    WorldLedgerConfig,
    WorldLedgerState,
    WorldSupportGraph,
)


_DATACLASSES = {
    value.__name__: value
    for value in (
        AssociationEdgeRecord,
        ContextMemoryRecord,
        EvidenceLineageRecord,
        LeafSourceLineage,
        RetiredWorldEntity,
        RetiredWorldHypothesis,
        TypedWorldGeometry,
        UpdateLineageRecord,
        WorldContextMemory,
        WorldLedgerBatchState,
        WorldLedgerState,
        WorldSupportGraph,
    )
}
_ENUMS = {
    value.__name__: value
    for value in (
        AssignmentRouteCode,
        CandidateRelationCode,
        ConflictStateCode,
        ContextKindCode,
        EvidenceOriginCode,
        HypothesisLifecycleCode,
        LedgerFrameSource,
        MotionOriginCode,
        MotionTimeBasisCode,
        UpdateEventCode,
    )
}
_DTYPE_BY_NAME = {
    str(value).removeprefix("torch."): value
    for value in (
        torch.bool,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    )
}


def _tensor_bytes(value: torch.Tensor) -> bytes:
    contiguous = value.detach().contiguous().view(torch.uint8).reshape(-1).cpu()
    return contiguous.numpy().tobytes()


def _encode(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        dtype = str(value.dtype).removeprefix("torch.")
        if dtype not in _DTYPE_BY_NAME:
            raise ContractValidationError(f"Snapshot does not support dtype {dtype}")
        return {
            "__tensor__": True,
            "dtype": dtype,
            "shape": list(value.shape),
            "bytes_b64": base64.b64encode(_tensor_bytes(value)).decode("ascii"),
        }
    if isinstance(value, Enum):
        return {
            "__enum__": type(value).__name__,
            "value": value.value,
        }
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "__type__": type(value).__name__,
            **{item.name: _encode(getattr(value, item.name)) for item in fields(value)},
        }
    if isinstance(value, tuple):
        return {"__tuple__": [_encode(item) for item in value]}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise ContractValidationError(
        f"Snapshot cannot encode value of type {type(value).__name__}"
    )


def _decode(value: Any, *, device: torch.device) -> Any:
    if isinstance(value, list):
        return [_decode(item, device=device) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get("__tensor__") is True:
        dtype_name = value.get("dtype")
        if dtype_name not in _DTYPE_BY_NAME:
            raise ContractValidationError("Snapshot tensor dtype is unsupported")
        shape = value.get("shape")
        if not isinstance(shape, list) or any(
            not isinstance(item, int) or item < 0 for item in shape
        ):
            raise ContractValidationError("Snapshot tensor shape is malformed")
        try:
            raw = base64.b64decode(value["bytes_b64"], validate=True)
        except Exception as error:
            raise ContractValidationError("Snapshot tensor bytes are malformed") from error
        expected = 1
        for dimension in shape:
            expected *= dimension
        tensor = (
            torch.empty((0,), dtype=_DTYPE_BY_NAME[dtype_name])
            if expected == 0
            else torch.frombuffer(
                bytearray(raw), dtype=_DTYPE_BY_NAME[dtype_name]
            ).clone()
        )
        if tensor.numel() != expected:
            raise ContractValidationError("Snapshot tensor byte count disagrees with shape")
        return tensor.reshape(tuple(shape)).to(device=device)
    enum_name = value.get("__enum__")
    if enum_name is not None:
        if enum_name not in _ENUMS:
            raise ContractValidationError(f"Unknown snapshot enum {enum_name!r}")
        return _ENUMS[enum_name](value["value"])
    if "__tuple__" in value:
        if set(value) != {"__tuple__"} or not isinstance(value["__tuple__"], list):
            raise ContractValidationError("Snapshot tuple encoding is malformed")
        return tuple(_decode(item, device=device) for item in value["__tuple__"])
    type_name = value.get("__type__")
    if type_name is not None:
        cls = _DATACLASSES.get(type_name)
        if cls is None:
            raise ContractValidationError(f"Unknown snapshot record {type_name!r}")
        expected = {item.name for item in fields(cls)} | {"__type__"}
        if set(value) != expected:
            raise ContractValidationError(
                f"Snapshot fields for {type_name} are not exact"
            )
        return cls(
            **{
                item.name: _decode(value[item.name], device=device)
                for item in fields(cls)
            }
        )
    raise ContractValidationError("Snapshot object has no recognized type marker")


def _looks_machine_absolute(value: str) -> bool:
    if "://" in value:
        return False
    return PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute()


def _validate_snapshot_paths(batch: WorldLedgerBatchState) -> None:
    for state in batch.states:
        for lineage in state.support_graph.evidence_lineage:
            for leaf in lineage.leaf_sources:
                if any(_looks_machine_absolute(value) for value in leaf.raw_artifacts):
                    raise ContractValidationError(
                        "Canonical world snapshot cannot contain machine-specific absolute paths"
                    )
        for entity in state.retired_entities:
            archive_identities = (
                entity.entity_uid,
                entity.sequence_uid,
                *entity.supporting_evidence_uids,
                *entity.source_agent_uids,
                *entity.update_event_uids,
                *(
                    value
                    for hypothesis in entity.hypotheses
                    for value in (
                        hypothesis.hypothesis_uid,
                        hypothesis.native_track_uid,
                        *hypothesis.supporting_evidence_uids,
                        *hypothesis.source_agent_uids,
                        *hypothesis.update_event_uids,
                    )
                    if value is not None
                ),
            )
            if any(_looks_machine_absolute(value) for value in archive_identities):
                raise ContractValidationError(
                    "Canonical retirement archive cannot contain machine-specific absolute paths"
                )


def serialize_world_ledger_snapshot(batch: WorldLedgerBatchState) -> bytes:
    if batch.interface_version != WORLD_LEDGER_INTERFACE_VERSION:
        raise ContractValidationError("Cannot snapshot an unknown ledger interface")
    _validate_snapshot_paths(batch)
    payload = {
        "snapshot_version": WORLD_LEDGER_SNAPSHOT_VERSION,
        "world_ledger_interface_version": WORLD_LEDGER_INTERFACE_VERSION,
        "serialization": "geoproof-world-ledger-json-tensor-bytes-v1.2",
        "state": _encode(batch),
    }
    text = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    return (text + "\n").encode("utf-8")


def load_world_ledger_snapshot(
    payload: bytes,
    config: WorldLedgerConfig,
    *,
    device: torch.device | str = "cpu",
) -> WorldLedgerBatchState:
    if payload.startswith(b"\xef\xbb\xbf") or b"\r" in payload:
        raise ContractValidationError("Snapshot requires BOM-free UTF-8 with LF endings")
    try:
        decoded = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ContractValidationError("World-ledger snapshot JSON is malformed") from error
    if not isinstance(decoded, dict) or set(decoded) != {
        "snapshot_version",
        "world_ledger_interface_version",
        "serialization",
        "state",
    }:
        raise ContractValidationError("World-ledger snapshot envelope is not exact")
    if (
        decoded["snapshot_version"] != WORLD_LEDGER_SNAPSHOT_VERSION
        or decoded["world_ledger_interface_version"]
        != WORLD_LEDGER_INTERFACE_VERSION
        or decoded["serialization"]
        != "geoproof-world-ledger-json-tensor-bytes-v1.2"
    ):
        raise ContractValidationError("World-ledger snapshot version is unsupported")
    state = _decode(decoded["state"], device=torch.device(device))
    if not isinstance(state, WorldLedgerBatchState):
        raise ContractValidationError("Snapshot root is not WorldLedgerBatchState")
    _validate_snapshot_paths(state)
    for item in state.states:
        validate_world_ledger_state(item, config)
    if serialize_world_ledger_snapshot(state) != payload:
        raise ContractValidationError("Snapshot bytes are not canonical deterministic form")
    return state


def world_ledger_snapshot_sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def world_ledger_active_tensor_bytes(state: WorldLedgerState) -> int:
    """Bytes in fixed-capacity active-state tensors, excluding history/archive."""

    direct = sum(
        value.numel() * value.element_size()
        for item in fields(state)
        if isinstance((value := getattr(state, item.name)), torch.Tensor)
    )
    geometry = sum(
        value.numel() * value.element_size()
        for item in fields(state.geometry)
        if isinstance((value := getattr(state.geometry, item.name)), torch.Tensor)
    )
    return direct + geometry


def world_ledger_archive_bytes(state: WorldLedgerState) -> int:
    """Canonical UTF-8 size of the sequence-dependent immutable archive."""

    text = json.dumps(
        _encode(state.retired_entities),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    return len(text.encode("utf-8"))


def world_ledger_snapshot_bytes(batch: WorldLedgerBatchState) -> int:
    """Canonical serialized snapshot size, including history and archive."""

    return len(serialize_world_ledger_snapshot(batch))


__all__ = [
    "load_world_ledger_snapshot",
    "serialize_world_ledger_snapshot",
    "world_ledger_active_tensor_bytes",
    "world_ledger_archive_bytes",
    "world_ledger_snapshot_bytes",
    "world_ledger_snapshot_sha256",
]
