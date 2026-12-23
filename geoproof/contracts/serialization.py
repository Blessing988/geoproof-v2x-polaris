"""Canonical JSON serialization, validation, and digest utilities."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, TypeVar

from pydantic import TypeAdapter, ValidationError

from geoproof.contracts.v1_4_1 import CONTRACT_VERSION, CooperativeScene
from geoproof.exceptions import ContractValidationError

T = TypeVar("T")
CONTRACT_SCHEMA_ID = "urn:geoproof-v2x:dataset-contract:1.4.1"


def to_primitive(value: Any) -> Any:
    """Convert a contract value to deterministic JSON-compatible primitives."""

    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: to_primitive(getattr(value, item.name))
            for item in fields(value)
        }
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {
            str(key): to_primitive(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [to_primitive(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractValidationError("Canonical JSON forbids NaN and infinity")
        return value
    raise ContractValidationError(
        f"Cannot serialize contract value of type {type(value).__name__}"
    )


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize with stable key ordering and no insignificant whitespace."""

    return json.dumps(
        to_primitive(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def file_sha256(path: str | Path, *, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_contract_json(
    payload: str | bytes,
    target: type[T],
    *,
    source_contract_version: str | None = None,
) -> T:
    """Validate JSON into a versioned contract dataclass."""

    if target is CooperativeScene:
        if source_contract_version is None:
            raise ContractValidationError(
                "CooperativeScene validation requires an explicit source contract "
                "version; implicit v1.4 to v1.4.1 migration is forbidden"
            )
        if source_contract_version != CONTRACT_VERSION:
            raise ContractValidationError(
                f"Cannot validate {source_contract_version!r} as Dataset Contract "
                f"{CONTRACT_VERSION}; re-adapt from raw data or perform the documented "
                "evidence-bearing migration"
            )

    try:
        return TypeAdapter(target).validate_json(payload)
    except (ValidationError, ValueError, TypeError) as error:
        raise ContractValidationError(str(error)) from error


def contract_json_schema(target: type[Any] = CooperativeScene) -> dict[str, Any]:
    """Return the machine-validatable JSON Schema for a contract root type."""

    schema = TypeAdapter(target).json_schema(mode="validation")
    schema["$id"] = CONTRACT_SCHEMA_ID
    schema["title"] = "GeoProof-V2X Dataset Contract v1.4.1 CooperativeScene"
    schema["x-geoproof-contract-version"] = CONTRACT_VERSION
    return schema


def write_contract_json_schema(path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    schema = contract_json_schema()
    destination.write_text(
        json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
